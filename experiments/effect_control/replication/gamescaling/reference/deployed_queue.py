"""Resume a third policy on the exact 250 already accepted MCU scenes."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from experiments.effect_control.replication.mcu_gamescaling_smoke import MODEL, REVISION
from experiments.effect_control.replication.mcu_subset_protocol import TASKS, VERSION, DeathTracker, EventScorer, seed_for
from experiments.effect_control.replication.mcu_subset_rounds import initial_state_failure


PLAN = 'gamescaling-mcu50-fixed-scenes-v1'
REFERENCE_HASH = 'e118e46bafed72db846507467c6068a6e80cde44f91fd0834aafdebab353d2ae'
PROTOCOL_HASH = 'f7802336dbf9dbad082933e8abad977af58341769cf527542eb66b6bd0575e16'
BASE = Path('/opt/mcu-pilot/results')
REF = BASE / 'subset-v1-batch20/evaluation'
SMOKE = BASE / 'gamescaling-smoke-v1'
OUT = BASE / 'gamescaling-mcu50-v1'
MODELS = ('steve', 'jarvis', MODEL)
RATE_UPPER = .90
BUDGET = 40.
EPISODE_TIMEOUT = 3150


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def reference():
    listing = REF / 'round-state.json'
    assert hashlib.sha256(listing.read_bytes()).hexdigest() == REFERENCE_HASH
    assert hashlib.sha256((REF / 'protocol.json').read_bytes()).hexdigest() == PROTOCOL_HASH
    data = read(listing)
    rounds = {int(key): rows for key, rows in data['rounds'].items()}
    assert set(rounds) == set(range(1, 51))
    assert all(len(v) == 5 and {r['task'] for r in v} == set(TASKS) for v in rounds.values())
    all_rows = {r['scene_id']: r for v in rounds.values() for r in v}
    assert len(all_rows) == 250 and not (all_rows.keys() & data['excluded'].keys())
    baseline = {(r['scene_id'], r['model']): r['success'] for r in read(REF / 'results-v2.json')['paired']}
    assert set(baseline) == {(scene, model) for scene in all_rows for model in MODELS[:2]}
    for scene, row in all_rows.items():
        assert read(REF / 'manifest' / (scene + '.json')) == row
        assert all((REF / 'scenes' / scene / f).is_file() for f in ('scene.json', 'base-world.zip'))
    return rounds, baseline


def verify_scene(folder, row):
    summary = read(folder / 'summary.json')
    assert summary['status'] == 'completed', folder.name
    attempt = summary['attempts'][summary['selected_attempt']]
    evidence = folder / attempt['directory'] / 'episode'
    result = read(evidence / 'result.json')
    scene_id, task = row['scene_id'], row['task']
    assert result == attempt['worker_result'] and result['status'] == 'completed'
    assert result['scene_id'] == scene_id and result['task_id'] == task and result['model'] == MODEL
    assert result['version'] == VERSION and result['revision'] == REVISION
    assert result['policy_seed'] == seed_for('policy', task, row['index'], MODEL)
    assert result['world_seed'] == read(REF / 'scenes' / scene_id / 'scene.json')['world_seed']
    assert result['steps'] == 300 and result['decisions'] == 75
    assert read(evidence / 'scene_match.json')['matched'] is True
    assert (evidence / 'trajectory.mp4').stat().st_size > 0
    decisions = [json.loads(line) for line in (evidence / 'decisions.jsonl').read_text().splitlines()]
    assert [r['from_step'] for r in decisions] == list(range(0, 300, 4))
    assert all(len(r['actions']) == 4 for r in decisions)
    assert sum(not r['valid'] for r in decisions) == result['invalid_generations'] < 75
    initial = read(evidence / 'initial_telemetry.json')
    scorer, deaths = EventScorer(task, initial), DeathTracker(initial)
    with (evidence / 'telemetry.jsonl').open() as log:
        for step, line in enumerate(log, 1):
            logged = json.loads(line)
            assert step == logged['step']
            _, respawn = deaths.update(logged['info'])
            scored = scorer.update(logged['info'], step, respawn=respawn)
            assert scored == logged['score'], (scene_id, step)
    assert step == 300 and scored == result['score'] and result['deaths'] == deaths.total
    return {**result, 'evidence': str(evidence), 'attempts': len(summary['attempts'])}


def scoreboard(results, baseline):
    table = {}
    for task in (*TASKS, 'overall'):
        rows = [r for r in results if r['task_id'] == task or task == 'overall']
        wins = {m: sum(r['success'] if m == MODEL else baseline[r['scene_id'], m] for r in rows) for m in MODELS}
        table[task] = {m: {'successes': n, 'n': len(rows), 'rate': n / len(rows) if rows else None}
                       for m, n in wins.items()}
    return table


class Cost:
    def __init__(self):
        self.path = OUT / 'cost_ledger.json'
        self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        self.data = read(self.path) if self.path.exists() else {'boots': {}, 'interruption_reserve_seconds': 0}
        self.data['boots'].setdefault(self.boot, 0)
        self.update()

    def update(self):
        self.data['boots'][self.boot] = float(Path('/proc/uptime').read_text().split()[0])
        hours = (sum(self.data['boots'].values()) + self.data['interruption_reserve_seconds']) / 3600
        self.data.update(at=timestamp(), rate_upper=RATE_UPPER, budget=BUDGET, compute_usd_upper=hours * RATE_UPPER)
        write(self.path, self.data)
        return self.data['compute_usd_upper']


def publish(rounds, done, baseline, cost):
    scores = [done[row['scene_id']] for n, rows in sorted(rounds.items()) for row in rows if row['scene_id'] in done]
    report = {'plan': PLAN, 'at': timestamp(), 'reported_scenes': len(scores), 'total_scenes': 250,
              'paired_scores': scoreboard(scores, baseline), 'compute_usd_upper': cost.update()}
    write(OUT / 'report.json', report)
    write(OUT / 'results.json', scores)
    for n, rows in sorted(rounds.items()):
        key = OUT / 'round-reports' / f'round-{n:03d}.json'
        if not all(row['scene_id'] in done for row in rows) or key.exists():
            continue
        upto = [done[r['scene_id']] for i, rr in sorted(rounds.items()) if i <= n for r in rr if r['scene_id'] in done]
        write(key, {**report, 'round': n, 'imported_smoke': n == 1,
                    'results': [done[r['scene_id']] for r in rows], 'paired_scores': scoreboard(upto, baseline)})
    return report


def evaluate(n, row, heartbeat, cost):
    scene = row['scene_id']
    folder = OUT / 'episodes' / scene
    if folder.exists():
        interrupted = OUT / 'interrupted' / f'{scene}-{time.time_ns()}'
        interrupted.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(interrupted)
    write(heartbeat, {'plan': PLAN, 'at': timestamp(), 'boot': cost.boot, 'round': n, 'scene': scene})
    try:
        subprocess.run([sys.executable, '-m', 'experiments.effect_control.replication.mcu_gamescaling_smoke',
                        '--scene-file', str(REF / 'manifest' / (scene + '.json')),
                        '--scene-dir', str(REF / 'scenes' / scene), '--output', str(folder)],
                       check=True, timeout=EPISODE_TIMEOUT)
    except subprocess.CalledProcessError:
        reasons = initial_state_failure(folder)
        if not reasons:
            raise
        return None, reasons
    return verify_scene(folder, row), None


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / (name + '.json')).exists() for name in ('ALL_COMPLETE', 'NEEDS_REVIEW', 'BUDGET_STOP')):
        return
    rounds, baseline = reference()
    cost = Cost()
    heartbeat = OUT / 'RUNNING.json'
    deferred_path = OUT / 'deferred.json'
    deferred = read(deferred_path) if deferred_path.exists() else {}
    if heartbeat.exists():
        previous = read(heartbeat)
        if previous['boot'] != cost.boot and previous.get('scene'):
            cost.data['interruption_reserve_seconds'] += EPISODE_TIMEOUT
            cost.update()
    write(heartbeat, {'plan': PLAN, 'at': timestamp(), 'boot': cost.boot, 'scene': None})
    done = {row['scene_id']: verify_scene(SMOKE / 'episodes' / row['scene_id'], row) for row in rounds[1]}
    for n in range(2, 51):
        for row in rounds[n]:
            scene = row['scene_id']
            proof = OUT / 'verified' / (scene + '.json')
            folder = OUT / 'episodes' / scene
            if proof.exists():
                done[scene] = read(proof)
            elif (folder / 'summary.json').exists() and read(folder / 'summary.json')['status'] == 'completed':
                done[scene] = verify_scene(folder, row)
                write(proof, done[scene])
    publish(rounds, done, baseline, cost)

    schedule = [(n, row) for n in range(2, 51) for row in rounds[n]]
    for attempt_pass in (0, 1):
        for n, row in schedule:
            scene = row['scene_id']
            failures = deferred.get(scene, [])
            if scene in done or len(failures) != attempt_pass:
                continue
            if cost.update() + EPISODE_TIMEOUT / 3600 * RATE_UPPER > BUDGET:
                write(OUT / 'BUDGET_STOP.json', {'at': timestamp(), 'round': n, 'scene': scene, 'cost': cost.data})
                return
            if shutil.disk_usage(OUT).free < 8 * 1024**3:
                raise RuntimeError('Free space fell below 8 GiB')
            result, reasons = evaluate(n, row, heartbeat, cost)
            if result is None:
                deferred[scene] = failures + [{'at': timestamp(), 'reasons': reasons}]
                write(deferred_path, deferred)
                continue
            done[scene] = result
            write(OUT / 'verified' / (scene + '.json'), result)
            publish(rounds, done, baseline, cost)
    remaining = [row['scene_id'] for _, row in schedule if row['scene_id'] not in done]
    if remaining:
        write(OUT / 'NEEDS_REVIEW.json', {'at': timestamp(), 'plan': PLAN, 'scenes': remaining,
                                         'error': 'Archived initial state did not match on retries'})
        return
    assert len(done) == 250 and Counter(r['task_id'] for r in done.values()) == {t: 50 for t in TASKS}
    write(OUT / 'ALL_COMPLETE.json', {'at': timestamp(), 'plan': PLAN, 'scenes': 250, 'rounds': 50})


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        write(OUT / 'NEEDS_REVIEW.json', {'at': timestamp(), 'plan': PLAN, 'error': repr(error)})
        raise
