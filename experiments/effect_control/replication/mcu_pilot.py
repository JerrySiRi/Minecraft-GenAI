"""Frozen, native-action MCU pilot; paired seeds, audited counters, bounded retries."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from ..tasks.evaluators import inventory_counts, item_counts, TelemetryError

TASKS = {
    'collect_wood': ('collection', 'oak_log', 'collect wood', 'wooden_axe'),
    'collect_dirt': ('collection', 'dirt', 'collect dirt', 'wooden_shovel'),
    'hunt_pigs': ('kill_entity', 'pig', 'kill a pig', 'iron_sword'),
    'mine_iron_ore': ('mine_block', 'iron_ore', 'mine iron ore', 'stone_pickaxe'),
    'combat_spiders': ('kill_entity', 'spider', 'kill a spider', 'diamond_sword'),
}
CONFIG_DIR = Path(__file__).with_name('mcu_tasks')
MCU_REVISION = '9321ac9e4d1f4b23e1f444b65567ababcf79985c'
ENGINE_SHA = 'ec966a21a7bfc82ce56c4980649dc351254d4bb4d69ab08f5f836f1aa02afe30'
COMMON_COMMANDS = [
    '/gamerule sendCommandFeedback false', '/gamerule doDaylightCycle false',
    '/gamerule doWeatherCycle false', '/gamerule doMobSpawning false',
    '/weather clear', '/time set 6000', '/difficulty normal', '/clear @s',
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def snapshot(info):
    return {key: info.get(key) for key in (
        'player_pos', 'inventory', 'equipped_items', 'mine_block', 'kill_entity',
        'pickup', 'use_item', 'damage_dealt', 'life_stats', 'health', 'custom', 'mobs', 'voxels')}


class Scorer:
    """Task success from native counters; initial supplies never count as collection."""
    def __init__(self, task, info):
        self.kind, self.target, _, _ = TASKS[task]
        self.base = self.read(info)
        self.previous = self.base
        self.first_success = None
        self.first_progress = None

    def read(self, info):
        if self.kind != 'collection':
            return {'event': item_counts(info.get(self.kind)).get(self.target, 0)}
        mined = item_counts(info.get('mine_block'))
        # Grass blocks drop dirt with the supplied non-Silk-Touch shovel.
        mined_count = mined.get(self.target, 0)
        if self.target == 'dirt':
            mined_count += mined.get('grass_block', 0)
        return {
            'mined': mined_count,
            'pickup': item_counts(info.get('pickup')).get(self.target, 0),
            'placed': item_counts(info.get('use_item')).get(self.target, 0),
            'inventory': inventory_counts(info.get('inventory')).get(self.target, 0),
        }

    def update(self, info, step):
        current = self.read(info)
        for key in current.keys() - {'inventory'}:
            if current[key] < self.previous[key]:
                raise TelemetryError('Cumulative counter regressed: ' + key)
        delta = {key: current[key] - self.base[key] for key in current}
        if self.kind == 'collection':
            count = max(0, min(delta['mined'] - delta['placed'],
                               delta['pickup'] - delta['placed'], delta['inventory']))
            progress = delta['mined'] > delta['placed']
        else:
            count = delta['event']
            progress = count > 0
        if progress and self.first_progress is None:
            self.first_progress = step
        if count >= 1 and self.first_success is None:
            self.first_success = step
        self.previous = current
        return {'success': self.first_success is not None, 'count': count,
                'delta': delta, 'first_success_step': self.first_success,
                'first_progress_step': self.first_progress}


class SteveNative:
    def __init__(self, seed, instruction, cond_scale=6.0):
        import torch
        from transformers import AutoTokenizer
        from minestudio.models.steve_one.body import SteveOnePolicy
        from minestudio.utils.mineclip_lib.mineclip import tokenization
        self.torch = torch
        torch.manual_seed(seed)
        self.model = SteveOnePolicy.from_pretrained(os.environ['STEVE_MODEL_PATH']).to('cuda').eval()
        tokenizer = AutoTokenizer.from_pretrained(os.environ['STEVE_TOKENIZER_PATH'], local_files_only=True)
        tokenization.get_tokenizer = lambda *args, **kwargs: tokenizer
        with torch.inference_mode():
            self.condition = self.model.prepare_condition({'text': instruction, 'cond_scale': cond_scale})
        self.memory = None
        self.metadata = {'checkpoint': 'CraftJarvis/MineStudio_STEVE-1.official',
            'revision': '34e18c2fd00058deb371b6c34b183eb52de8166c',
            'condition_scale': cond_scale, 'image_size': [128, 128], 'frozen': True,
            'dtype': str(next(self.model.parameters()).dtype), 'recurrent_stride': 1}

    def action(self, rgb, env):
        import cv2
        pixels = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_LINEAR)
        image = self.torch.from_numpy(pixels).to('cuda')[None, None]
        with self.torch.inference_mode():
            output, self.memory = self.model.get_action(
                {'image': image, 'condition': self.condition}, self.memory, deterministic=False)
        packed = {key: value.reshape(1, 1).cpu().numpy() for key, value in output.items()}
        return env.agent_action_to_env_action(packed), {'packed': packed}


def execute_command(env, command):
    raw, _, done, info = env.env.execute_cmd(command)
    if done:
        raise RuntimeError('Environment ended during setup: ' + command)
    env.info = {}
    return env._wrap_obs_info(raw, info)[1]


def verify_spider_presence(env, recorder):
    """The pinned engine's mobs query enumerates AnimalEntity, not hostile mobs.

    A conditional, temporary inventory marker verifies a nearby spider on the
    game server. Remove the marker before recording the policy's initial state.
    """
    command = ('/execute if entity @e[type=minecraft:spider,distance=..16,limit=1] '
               'run give @s minecraft:barrier 1')
    info = execute_command(env, command)
    for _ in range(5):
        env.info = {}
        _, _, done, _, info = env.step(env.noop_action())
        if done:
            raise RuntimeError('Environment ended during spider presence query')
    count = inventory_counts(info.get('inventory')).get('barrier', 0)
    recorder.write_json('spider_presence_check.json', {
        'command': command, 'temporary_marker_count': count,
        'method': 'server entity selector; marker removed before policy observation'})
    info = execute_command(env, '/clear @s minecraft:barrier')
    for _ in range(5):
        env.info = {}
        _, _, done, _, info = env.step(env.noop_action())
        if done:
            raise RuntimeError('Environment ended while removing setup marker')
    if inventory_counts(info.get('inventory')).get('barrier', 0) != 0:
        raise RuntimeError('Temporary spider presence marker not removed')
    if count != 1:
        raise RuntimeError('No nearby spider found by the server entity selector')
    return info


def run_worker(args):
    import numpy as np
    import torch
    import yaml
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import CameraConfig
    from ..evaluation.runner import EpisodeRecorder, source_metadata
    from ..runtime import prepare_runtime, runtime_root

    started = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    config_path = CONFIG_DIR / (args.task + '.yaml')
    config = yaml.safe_load(config_path.read_text())
    instruction = TASKS[args.task][2] if args.model == 'steve' else config['text'].strip()
    if args.model == 'steve':
        policy = SteveNative(args.seed, instruction)
        camera = CameraConfig()
    else:
        from .local_jarvis import LocalPolicy
        temperature = .9 if TASKS[args.task][0] == 'kill_entity' else .6
        policy = LocalPolicy(SimpleNamespace(variant='native', precision='fp16',
                                             temperature=temperature, seed=args.seed))
        policy.use_proposals = False
        devices = {str(v) for v in policy.model.hf_device_map.values()}
        if devices - {'0', 'cuda:0'}:
            raise RuntimeError('Jarvis must fit on GPU without offload: ' + str(devices))
        policy.metadata.update(history=2, max_new_tokens=64, top_p=.99, top_k=0,
                               decoding='transformers.generate', action_chunk=1)
        camera = CameraConfig(camera_binsize=1, camera_mu=20)
    prepare_runtime()
    jar = runtime_root() / 'engine/build/libs/mcprec-6.13.jar'
    if hashlib.sha256(jar.read_bytes()).hexdigest() != ENGINE_SHA:
        raise RuntimeError('Simulator engine hash mismatch')
    recorder = EpisodeRecorder(args.output)
    recorder.write_json('metadata.json', {
        'protocol': 'mcu-native-pilot-v2-300steps', 'purpose': 'pilot_not_paper_score_reproduction',
        'started_at': utc_now(), 'model': args.model, 'task': args.task, 'seed': args.seed,
        'instruction': instruction, 'policy': policy.metadata, 'max_steps': args.steps,
        'action_repeat': 1, 'render_size': [640, 360], 'spawn_biome': 'plains',
        'post_command_settle_steps': 20,
        'spider_presence_query': 'server selector with temporary barrier marker, removed before step zero',
        'spider_presence_query_extra_setup_steps': 12,
        'common_commands': COMMON_COMMANDS, 'mcu_config': config, 'mcu_commit': MCU_REVISION,
        'mcu_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'engine_sha256': ENGINE_SHA, 'camera_config': camera.__dict__,
        'scoring': 'collection: newly mined AND picked up AND inventory gain >=1; event: delta>=1',
        'gpu': torch.cuda.get_device_name(), **source_metadata(),
    })
    env = MinecraftSim(action_type='env', seed=args.seed, obs_size=(128, 128),
                       render_size=(640, 360), preferred_spawn_biome='plains', camera_config=camera)
    buttons = Counter()
    latencies = []
    invalid = 0
    try:
        _, info = env.reset()
        for command in COMMON_COMMANDS:
            info = execute_command(env, command)
        # Let loading/chat overlays fade before creating the actual task targets.
        for _ in range(220):
            _, _, done, _, info = env.step(env.noop_action())
            if done:
                raise RuntimeError('Environment ended before task initialization')
        for command in config['custom_init_commands']:
            info = execute_command(env, command)
            recorder.append('setup_commands.jsonl', {'command': command, 'info': snapshot(info)})
        # Commands are queued by the game; their returned observation can precede
        # the inventory/block update. This is setup time, not a policy action.
        for _ in range(20):
            env.info = {}
            _, _, done, _, info = env.step(env.noop_action())
            if done:
                raise RuntimeError('Environment ended while synchronizing task commands')
        if args.task == 'combat_spiders':
            info = verify_spider_presence(env, recorder)
        action = env.noop_action()
        action['voxels'] = [-6, 7, -4, 12, -6, 7]
        action['mobs'] = [-8, 9, -4, 8, -8, 9]
        env.info = {}
        _, _, done, _, info = env.step(action)
        if done:
            raise RuntimeError('Environment ended at task initialization')
        recorder.write_json('setup_telemetry.json', snapshot(info))
        recorder.frame(0, info['pov'])
        inventory = inventory_counts(info.get('inventory'))
        required = TASKS[args.task][3]
        if inventory.get(required, 0) < 1:
            raise RuntimeError('Missing MCU tool: ' + required)
        if args.task == 'collect_dirt' and inventory.get('dirt', 0) != 64:
            raise RuntimeError('MCU initial dirt supply not observed')
        if args.task in {'collect_wood', 'mine_iron_ore'}:
            blocks = info.get('voxels')
            if not isinstance(blocks, list) or not any(
                    block.get('type', '').removeprefix('minecraft:') == TASKS[args.task][1]
                    for block in blocks):
                raise RuntimeError('MCU target blocks not observed in initial voxel query')
        if args.task == 'hunt_pigs':
            mobs = info.get('mobs')
            expected = TASKS[args.task][1] + 'entity'
            if not isinstance(mobs, list) or not any(m.get('name', '').lower() == expected for m in mobs):
                raise RuntimeError('MCU target mob not observed: ' + str(mobs))
        scorer = Scorer(args.task, info)
        recorder.write_json('initial_telemetry.json', snapshot(info))
        recorder.frame(0, info['pov'])
        stop_reason = 'step_limit'
        score = scorer.update(info, 0)
        for step in range(1, args.steps + 1):
            tick = time.monotonic()
            if args.model == 'steve':
                action, trace = policy.action(info['pov'], env)
            else:
                action, trace = policy.native_action(info['pov'], instruction, args.seed + step - 1)
                packed = policy.codec.codec.decode(trace['token_ids'])[0]
                checked = env.agent_action_to_env_action(packed)
                if action.keys() != checked.keys() or any(
                        not np.array_equal(action[key], checked[key]) for key in action):
                    raise RuntimeError('Official action decoder and simulator mapping disagree')
                codec = policy.codec.codec
                trace['valid_action_delimiters'] = (codec.act_beg_id in trace['token_ids']
                                                    and codec.act_end_id in trace['token_ids'])
                invalid += int(not trace['valid_action_delimiters'])
            latency = time.monotonic() - tick
            latencies.append(latency)
            buttons.update(key for key, value in action.items() if key != 'camera' and np.any(value))
            recorder.append('decisions.jsonl', {'step': step, 'action': action,
                                               'inference_seconds': latency, **trace})
            env.info = {}
            _, reward, done, truncated, info = env.step(action)
            score = scorer.update(info, step)
            recorder.append('telemetry.jsonl', {'step': step, 'info': snapshot(info), 'score': score})
            life = info.get('life_stats') or {}
            dead = float(info.get('health', life.get('life', 20))) <= 0
            if step % 20 == 0 or score['success'] or done or truncated or dead:
                recorder.frame(step, info['pov'])
            if step % 50 == 0:
                print(json.dumps({'model': args.model, 'task': args.task, 'seed': args.seed,
                                  'step': step, 'score': score, 'seconds': time.monotonic()-started}), flush=True)
            if score['success'] or done or truncated or dead:
                stop_reason = 'success' if score['success'] else 'death' if dead else 'environment_end'
                break
        recorder.frame(step, info['pov'])
        result = {'status': 'completed', 'success': score['success'],
            'success_at_300': scorer.first_success is not None and scorer.first_success <= 300,
            'first_success_step': scorer.first_success, 'first_progress_step': scorer.first_progress,
            'model': args.model, 'task_id': args.task, 'seed': args.seed, 'steps': step,
            'stop_reason': stop_reason, 'score': score, 'button_counts': dict(buttons),
            'invalid_generations': invalid, 'mean_inference_seconds': float(np.mean(latencies)),
            'p95_inference_seconds': float(np.percentile(latencies, 95)),
            'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'elapsed_seconds': time.monotonic() - started, 'finished_at': utc_now()}
        recorder.write_json('result.json', result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['steve', 'jarvis'], required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.steps <= 300:
        parser.error('This protocol permits only 1..300 game steps')
    if args.worker:
        run_worker(args)
        return 0
    from ..launch import isolated_environment, supervise
    from ..runtime import runtime_root
    source_assets = runtime_root()
    def command(episode):
        return [sys.executable, '-u', '-m', __spec__.name, '--worker', '--model', args.model,
                '--task', args.task, '--seed', str(args.seed), '--steps', str(args.steps),
                '--output', str(episode)]
    summary = supervise(command, args.output, max_attempts=2, startup_timeout=360,
                        episode_timeout=1800,
                        environment_factory=lambda directory: isolated_environment(directory, source_assets))
    return int(summary['status'] != 'completed')


if __name__ == '__main__':
    raise SystemExit(main())
