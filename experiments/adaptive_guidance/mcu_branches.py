"""Opt2: isolated, approximate MCU branches with explicit replay/cost audits.

The deployment simulator is never reset or read from a background thread.
Only RGB + controls from eligible trials enter the learner; scorer/fingerprint
fields are used by Python for auditing and reconstruction eligibility only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.frozen_guidance.client import image_part, text_part
from experiments.frozen_guidance.process_reward import compact_controls


def add_branch_arguments(parser):
    parser.add_argument('--opt', choices=['opt1', 'opt2'], default='opt1',
        help='opt1: observed trajectory refresh; opt2: isolated multi-branch refresh')
    parser.add_argument('--approximate-pilot', action='store_true',
        help='Acknowledge that archive+action replay is not an exact hidden-state clone')
    parser.add_argument('--asynchronous', action='store_true',
        help='Opt2 only: overlap isolated branches with deployment (default opt2 waits; opt1 is already async)')
    parser.add_argument('--branch-width', type=int, default=2)
    parser.add_argument('--branch-horizon', type=int, default=12)
    parser.add_argument('--branch-ticks', type=int, default=96,
        help='Reserved total exploration steps, excluding setup/replay/deployment')
    parser.add_argument('--branch-parallelism', type=int, default=2)
    parser.add_argument('--branch-timeout', type=float, default=240.)


def validate_options(args, parser):
    if getattr(args, 'asynchronous', False) and getattr(args, 'synchronous', False):
        parser.error('Choose either --synchronous or --asynchronous')
    if args.opt != 'opt2':
        return
    # Cold archive replay is much longer than ordinary rubric generation. Make
    # the working, same-state branch update the opt2 default; async is explicit.
    args.synchronous = not getattr(args, 'asynchronous', False)
    if args.mode in ('baseline', 'fixed'):
        parser.error('opt2 requires an updating schedule: periodic/model/hybrid')
    if not args.approximate_pilot:
        parser.error('opt2 currently requires --approximate-pilot (archive + action replay)')
    import math
    if (not 2 <= args.branch_width <= 4 or args.branch_horizon < 4 or args.branch_horizon % 4
        or args.branch_ticks < args.branch_width * args.branch_horizon
        or not 1 <= args.branch_parallelism <= args.branch_width
        or not math.isfinite(args.branch_timeout) or args.branch_timeout <= 0):
        parser.error('Use width 2-4, horizon multiple of 4, sufficient tick budget, parallelism 1-width and positive timeout')


def source_info(episode, tick):
    if tick == 0:
        return json.loads((episode / 'initial_telemetry.json').read_text())
    # The original recorder closes the file after each complete step; never use
    # a future/live observation, even when the deployment has moved on.
    with (episode / 'telemetry.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['step'] == tick:
                return row['info']
    raise RuntimeError(f'Missing immutable deployment observation at tick {tick}')


def validate_prefix(executed, tick):
    cursor = 0
    for entry in executed:
        if entry['start_tick'] != cursor or len(entry['ticks']) != 4 or not entry.get('packet'):
            raise ValueError('Branch reconstruction requires a contiguous native-packet prefix')
        cursor += 4
    if cursor != tick:
        raise ValueError('Branch prefix must end exactly at its source tick')


def replay_fingerprint(info):
    """Available telemetry only; querying extra voxels would advance the live world."""
    from experiments.effect_control.tasks.evaluators import inventory_counts
    from experiments.effect_control.evaluation.runner import json_value
    return json_value({'position': info['player_pos'], 'inventory': inventory_counts(info.get('inventory')),
        **{key: info.get(key) for key in ('health', 'life_stats', 'equipped_items', 'mine_block',
                                         'pickup', 'use_item', 'kill_entity')},
        'local_blocks_verified': False})


def compare_replay(reference, actual):
    errors = []
    for key in ('x', 'y', 'z', 'pitch', 'yaw'):
        if abs(float(reference['position'][key])-float(actual['position'][key])) > .05:
            errors.append('player_' + key)
    for key in ('inventory', 'health', 'life_stats', 'equipped_items', 'mine_block', 'pickup', 'use_item', 'kill_entity'):
        if reference[key] != actual[key]:
            errors.append(key)
    return {'matched': not errors, 'errors': errors, 'position_tolerance': .05,
            'local_blocks_verified': False, 'hidden_state_verified': False}


def run_isolated(request_path, directory, assets, stop, timeout):
    """Bounded owned subprocess; cancel without waiting for a fresh JVM to boot."""
    import psutil
    from experiments.effect_control.launch import isolated_environment, stop_owned_processes
    directory.mkdir()
    if stop.is_set():
        result = {'status': 'cancelled', 'eligible': False, 'branch_ticks': 0, 'replay_ticks': 0,
                  'setup_ticks': 0, 'directory': str(directory / 'episode'), 'process_seconds': 0.,
                  'cleanup_remaining': []}
        (directory / 'outcome.json').write_text(json.dumps(result, indent=2))
        return result
    environment = isolated_environment(directory, assets)
    started = time.monotonic()
    owned = {}
    reason = None
    with (directory / 'worker.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-u', '-m', __name__, '--request', str(request_path),
            '--output', str(directory / 'episode')], env=environment, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        root = psutil.Process(process.pid)
        try:
            while process.poll() is None:
                try:
                    for child in root.children(recursive=True):
                        owned[child.pid] = child.create_time()
                except psutil.NoSuchProcess:
                    pass
                if stop.is_set():
                    reason = 'cancelled'
                    break
                if time.monotonic() - started > timeout:
                    reason = 'timeout'
                    break
                time.sleep(.1)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            remaining = stop_owned_processes(owned)
    result_path = directory / 'episode/branch-result.json'
    progress = directory / 'episode/cost-progress.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else (
        json.loads(progress.read_text()) if progress.exists() else {})
    if reason or process.returncode != 0 or remaining or not result_path.exists():
        result.update(status=reason or 'infrastructure_error', eligible=False,
                      error=result.get('error', 'Branch worker failed or was stopped'))
    result.update(process_seconds=time.monotonic() - started, exit_code=process.returncode,
                  cleanup_remaining=remaining, directory=str(directory / 'episode'))
    (directory / 'outcome.json').write_text(json.dumps(result, indent=2))
    if remaining:
        raise RuntimeError(f'Branch child processes could not be cleaned up: {remaining}')
    return result


def aggregate_content(results):
    """Whitelist evidence fields; never serialize complete result/audit objects."""
    eligible = [r for r in results if r.get('eligible') and r.get('status') == 'completed']
    if len(eligible) < 2:
        return None
    content = [text_part('Compare ALL following alternative trials, not a sequence of transitions. '
        'They start from archive+action replay approximations of the SAME earlier deployment state; '
        'hidden state may differ. No trial is selected as a winner. Use before/after views and '
        'executed controls to keep supported advice and revise contradicted advice. If trials '
        'do not distinguish options, preserve uncertainty; do not invent a successful branch.')]
    for index, result in enumerate(results):
        if result not in eligible:
            content.append(text_part(f'Trial {index}: unavailable; no usable visual evidence.'))
            continue
        folder = Path(result['directory'])
        controls = [a for line in (folder / 'decisions.jsonl').read_text().splitlines()
                    for a in json.loads(line)['actions']]
        content += [text_part(json.dumps({'trial': index, 'duration': len(controls),
                                         'executed_controls': compact_controls(controls)})),
                    text_part('Trial BEFORE:'), image_part(folder / 'before.png'),
                    text_part('Trial AFTER:'), image_part(folder / 'after.png')]
    return content


class IsolatedBranchExplorer:
    isolated = True

    def __init__(self, args, seed):
        from experiments.effect_control.runtime import runtime_root
        self.args, self.seed, self.assets = args, seed, runtime_root()
        self.configuration = {key: getattr(args, key) for key in
            ('branch_width', 'branch_horizon', 'branch_ticks', 'branch_parallelism', 'branch_timeout')}
        self.reserved_ticks = 0
        self.groups = []

    def stats(self):
        results = [r for g in self.groups for r in g['results']]
        return {'exact_restore': False, 'isolated_from_deployment': True,
            'partial_costs_lower_bound': any(r.get('status') != 'completed' for r in results),
            'setup_tick_scope': 'observed_env_step_calls_excludes_reset_internal_ticks',
            'reserved_branch_ticks': self.reserved_ticks, 'groups': len(self.groups),
            'usable_groups': sum(g['usable'] for g in self.groups),
            **{key: sum(r.get(key, 0) for r in results) for key in
               ('branch_ticks', 'replay_ticks', 'setup_ticks', 'model_calls', 'input_tokens',
                'output_tokens', 'model_seconds', 'process_seconds')},
            'exploration_wall_seconds': sum(g['wall_seconds'] for g in self.groups),
            'eligible_branches': sum(bool(r.get('eligible')) for r in results),
            'branch_workers': len(results)}

    def explore(self, tick, guidance, output, image, executed, stop):
        from PIL import Image
        from experiments.effect_control.replication.mcu_subset_protocol import seed_for
        a = self.args
        reservation = a.branch_width * a.branch_horizon
        if self.reserved_ticks + reservation > a.branch_ticks or stop.is_set():
            return None
        validate_prefix(executed, tick)
        self.reserved_ticks += reservation
        output.mkdir(parents=True)
        Image.fromarray(image).save(output / 'source.png')
        # Used only for replay eligibility and the audit; never sent to a model.
        reference = replay_fingerprint(source_info(a.output, tick))
        request = {'scene_file': str(a.scene_file), 'scene_dir': str(a.scene_dir), 'source_tick': tick,
            'source_image': str(output / 'source.png'), 'reference_fingerprint': reference,
            'executed': executed, 'guidance': guidance, 'horizon': a.branch_horizon, 'url': a.url}
        paths = []
        for index in range(a.branch_width):
            path = output / f'request-{index}.json'
            path.write_text(json.dumps({**request, 'branch_id': index,
                'seed': seed_for('rubric-branch', self.seed, tick, index)}, indent=2))
            paths.append(path)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=a.branch_parallelism, thread_name_prefix='branch-simulator') as pool:
            futures = [pool.submit(run_isolated, path, output / f'branch-{i}', self.assets, stop,
                                   a.branch_timeout) for i, path in enumerate(paths)]
            results = [future.result() for future in futures]
        content = aggregate_content(results) if not stop.is_set() else None
        group = {'source_tick': tick, 'width': a.branch_width, 'horizon': a.branch_horizon,
            'exact_restore': False, 'live_deployment_untouched': True, 'oracle_selection': False,
            'usable': content is not None, 'wall_seconds': time.monotonic()-started, 'results': results}
        self.groups.append(group)
        (output / 'group.json').write_text(json.dumps(group, indent=2))
        (a.output / 'exploration-costs.json').write_text(json.dumps(self.stats(), indent=2))
        if content is not None:
            content += [text_part('Source deployment view at this refresh request. Revise guidance for '
                                  'this view, not for the final state of a trial.'), image_part(output / 'source.png')]
            # Save the exact whitelisted input so label leakage can be audited.
            (output / 'learner-evidence.json').write_text(json.dumps(content, indent=2))
        return content


def branch_worker(request_path, output):
    from collections import deque
    import numpy as np
    import yaml
    from PIL import Image
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import CameraConfig
    from experiments.effect_control.runtime import prepare_runtime, runtime_root
    from experiments.effect_control.evaluation.runner import EpisodeRecorder
    from experiments.effect_control.replication.mcu_gamescaling_smoke import ENGINE_SHA, snapshot
    from experiments.effect_control.replication.mcu_subset import select_and_restore
    from experiments.effect_control.replication.mcu_subset_protocol import CONFIG_DIR, EventScorer, DeathTracker
    from experiments.effect_control.replication.gamescaling.vendor.action_mapping import GuiActionTokenizer
    from experiments.frozen_guidance.client import Client
    from .mcu import HERE, encode_frame, native_action

    request = json.loads(request_path.read_text())
    validate_prefix(request['executed'], request['source_tick'])
    row = json.loads(Path(request['scene_file']).read_text())
    config = yaml.safe_load((CONFIG_DIR / (row['task'] + '.yaml')).read_text())
    prepare_runtime()
    if hashlib.sha256((runtime_root() / 'engine/build/libs/mcprec-6.13.jar').read_bytes()).hexdigest() != ENGINE_SHA:
        raise RuntimeError('Branch simulator engine hash changed')
    recorder = EpisodeRecorder(output)
    costs = {'setup_ticks': 0, 'replay_ticks': 0, 'branch_ticks': 0, 'model_calls': 0,
             'input_tokens': 0, 'output_tokens': 0, 'model_seconds': 0.}
    started = time.monotonic()
    env = MinecraftSim(action_type='env', seed=row['candidate_seed'], obs_size=(128, 128),
                       render_size=(640, 360), camera_config=CameraConfig(camera_binsize=1, camera_mu=20))
    phase = 'setup_ticks'
    original_step = env.step
    def counted_step(action):
        result = original_step(action)
        costs[phase] += 1
        recorder.write_json('cost-progress.json', costs)
        return result
    env.step = counted_step
    try:
        info, _ = select_and_restore(env, row, Path(request['scene_dir']), config, recorder)
        recorder.write_json('initial_telemetry.json', snapshot(info))
        scorer, deaths = EventScorer(row['task'], info), DeathTracker(info)
        frames, history = deque(maxlen=3), deque(maxlen=2)
        done = dead = False
        step = 0
        def execute(action):
            nonlocal info, done, dead, step
            if dead or done:
                env.env.done = False
                env.env.has_finished = {name: False for name in env.env.task.agent_names}
            env.info = {}
            _, _, done, _, info = env.step(action)
            if 'error' in info:
                raise RuntimeError('Branch transport error: ' + str(info['error']))
            dead, respawn = deaths.update(info)
            if done and not (dead or respawn):
                raise RuntimeError('Unexpected branch environment termination')
            step += 1
            score = scorer.update(info, step, respawn=respawn)
            recorder.append('telemetry.jsonl', {'phase': phase, 'step': step, 'info': snapshot(info), 'score': score})
            return score
        phase = 'replay_ticks'
        for entry in request['executed']:
            frames.append(encode_frame(info['pov']))
            history.append(entry['packet'])
            for action in entry['ticks']:
                execute(action)
        actual = replay_fingerprint(info)
        match = compare_replay(request['reference_fingerprint'], actual)
        source = np.asarray(Image.open(request['source_image']).convert('RGB'))
        audit = {**match, 'actual': actual, 'reference': request['reference_fingerprint'],
                 'exact_restore': False, 'source_tick': request['source_tick'],
                 'rgb_equal': bool(np.array_equal(source, info['pov'])),
                 'rgb_mean_absolute_error': float(np.mean(np.abs(source.astype(float)-info['pov'].astype(float))))}
        recorder.write_json('origin-audit.json', audit)
        Image.fromarray(info['pov']).save(output / 'before.png')
        if not match['matched']:
            recorder.write_json('branch-result.json', {**costs, 'status': 'origin_mismatch', 'eligible': False,
                'error': 'Observable replay state did not match source; no trial executed',
                'wall_seconds': time.monotonic()-started})
            return
        origin_score = scorer.update(info, step)
        phase = 'branch_ticks'
        client = Client('gamescaling', request['url'])
        codec = GuiActionTokenizer(yaw_scale=.192, pitch_scale=.108, resample_substeps=True)
        system = (HERE / 'prompt.txt').read_text().strip()
        for local in range(0, request['horizon'], 4):
            frames.append(encode_frame(info['pov']))
            actions, packet, generation, valid, raw = native_action(client, codec, system, config['text'].strip(),
                frames, history, request['guidance'], request['seed']+local, priority=10)
            costs['model_calls'] += 1
            costs['input_tokens'] += raw.get('input_tokens', 0)
            costs['output_tokens'] += raw.get('output_tokens', 0)
            costs['model_seconds'] += raw.get('seconds', 0.)
            recorder.append('model-calls.jsonl', {'from_step': local, **raw})
            recorder.append('decisions.jsonl', {'from_step': local, 'actions': actions,
                                               'generation': generation, 'valid': valid})
            history.append(packet)
            for action in actions:
                score = execute(action)
        Image.fromarray(info['pov']).save(output / 'after.png')
        recorder.write_json('branch-result.json', {**costs, 'status': 'completed', 'eligible': True,
            'exact_restore': False, 'seed': request['seed'], 'origin_score': origin_score,
            'end_score': score, 'wall_seconds': time.monotonic()-started})
    except Exception as exc:
        recorder.write_json('branch-result.json', {**costs, 'status': 'infrastructure_error',
                                                 'eligible': False, 'error': repr(exc)})
        raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    branch_worker(args.request, args.output)


if __name__ == '__main__': main()
