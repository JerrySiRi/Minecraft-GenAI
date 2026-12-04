"""Verify original deployment scoring/decoding plus opt2 prefixes and branch costs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.effect_control.replication.gamescaling import verify
from experiments.effect_control.replication.mcu_subset_protocol import EventScorer, DeathTracker


def read(path): return json.loads(path.read_text())
def lines(path): return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def verify_run(folder, archive, gpu_path=None):
    summary = read(folder/'summary.json')
    assert summary['status'] == 'completed', folder
    ep = folder/f"attempt-{summary['selected_attempt']:02d}"/'episode'
    meta, method = read(ep/'metadata.json'), read(ep/'method.json')
    seed, row = meta['policy_seed'], meta['scene']
    with patch.object(verify, 'seed_for', lambda *parts: seed):
        result = verify.verify_episode(folder, row, archive)
    controls = verify.verify_decoder(ep)
    decisions = lines(ep/'decisions.jsonl')
    groups = []
    for path in sorted((ep/'guidance').glob('exploration-*/group.json')):
        group = read(path)
        tick = group['source_tick']
        expected = [a for r in decisions if r['from_step'] < tick for a in r['actions']]
        assert len(expected) == tick
        branches = []
        for i, b in enumerate(group['results']):
            request = read(path.parent/f'request-{i}.json')
            prefix = [a for r in request['executed'] for a in r['ticks']]
            assert prefix == expected
            be = Path(b['directory'])
            checked = 0
            if (be/'initial_telemetry.json').exists():
                initial = read(be/'initial_telemetry.json')
                scorer, deaths = EventScorer(row['task'], initial), DeathTracker(initial)
                for checked, r in enumerate(lines(be/'telemetry.jsonl'), 1):
                    assert r['step'] == checked
                    _, respawn = deaths.update(r['info'])
                    assert scorer.update(r['info'], checked, respawn=respawn) == r['score']
                accounted = b.get('replay_ticks', 0) + b.get('branch_ticks', 0)
                if b.get('status') == 'completed' or b.get('status') == 'origin_mismatch':
                    assert checked == accounted
                else:
                    # A killed process may have completed env.step before its
                    # corresponding telemetry append; never certify that tail.
                    assert checked <= accounted
            n = verify.verify_decoder(be) if (be/'decisions.jsonl').exists() else 0
            if b.get('eligible'):
                assert read(be/'scene_match.json')['matched']
                assert read(be/'origin-audit.json')['matched']
                assert b['replay_ticks'] == tick and b['branch_ticks'] == request['horizon'] == n
                assert b['model_calls'] == n//4
            branches.append({'id': i, 'status': b['status'], 'eligible': b.get('eligible', False),
                'replay_and_branch_scores_verified': checked, 'native_branch_controls_verified': n,
                'audit': read(be/'origin-audit.json') if (be/'origin-audit.json').exists() else None,
                'origin_score': b.get('origin_score'), 'end_score': b.get('end_score')})
        evidence = path.parent/'learner-evidence.json'
        if evidence.exists():
            content = read(evidence)
            assert all(p['type'] in ('text', 'image') for p in content)
            text = ' '.join(p.get('text', '') for p in content)
            for forbidden in ('end_score', 'origin_score', 'first_success_step', 'voxel_sha256', 'SECRET'):
                assert forbidden not in text
        groups.append({'source_tick': tick, 'usable': group['usable'],
                       'wall_seconds': group['wall_seconds'], 'branches': branches})
    waits = [r['policy_seconds'] for r in decisions]
    gpu = []
    if gpu_path:
        import csv
        start, end = datetime.fromisoformat(meta['started_at']), datetime.fromisoformat(result['finished_at'])
        with gpu_path.open() as f:
            for r in csv.reader(f):
                try:
                    # nvidia-smi uses the host local timezone; datetime.astimezone
                    # attaches the local offset before conversion to aware UTC.
                    timestamp = datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f').astimezone(timezone.utc)
                    if start <= timestamp <= end:
                        gpu.append([float(v) for v in r[1:4]])
                except (ValueError, IndexError): pass
    mc = read(ep/'method-config.json')
    record = {'name': folder.name, 'episode': str(ep), 'opt': mc['opt'], 'synchronous': mc['synchronous'],
        'seed': seed, 'scene': row['scene_id'], 'result': result, 'method': method,
        'supervised_wall_seconds': summary['attempts'][summary['selected_attempt']]['elapsed_seconds'],
        'deployment_steps_verified': result['steps'], 'native_controls_verified': controls,
        'initial_guidance_sha256': mc['initial_guidance_sha256'],
        'prefix48_sha256': hashlib.sha256(json.dumps([a for r in decisions[:12] for a in r['actions']], sort_keys=True).encode()).hexdigest(),
        'policy_wait_seconds': {'mean': float(np.mean(waits)), 'median': float(np.median(waits)),
                               'p95': float(np.percentile(waits, 95)), 'max': max(waits)},
        'gpu': {'samples': len(gpu), 'mean_util_percent': float(np.mean([x[0] for x in gpu])),
                'peak_memory_mib': max(x[1] for x in gpu), 'mean_power_w': float(np.mean([x[2] for x in gpu]))} if gpu else None,
        'groups': groups, 'publication': lines(ep/'guidance/publication.jsonl'),
        'result_sha256': hashlib.sha256((ep/'result.json').read_bytes()).hexdigest()}
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=Path)
    args = p.parse_args()
    records = [verify_run(path, args.archive, args.gpu) for path in args.runs]
    args.output.write_text(json.dumps(records, indent=2))
    print(json.dumps([{k: r[k] for k in ('name', 'deployment_steps_verified', 'native_controls_verified',
        'supervised_wall_seconds', 'policy_wait_seconds', 'gpu')} for r in records], indent=2))


if __name__ == '__main__': main()
