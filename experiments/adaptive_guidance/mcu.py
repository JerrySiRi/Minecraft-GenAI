"""Rubric ablations using the unchanged MCU restore, decoder and 300-step scorer.

Only the policy factory in the imported worker is replaced in this process.
The hashed deployed worker/inference/prompt/codec files remain untouched.
"""
import argparse
from collections import deque
from io import BytesIO
import json
from pathlib import Path
import re
import time
import hashlib
from dataclasses import asdict

from experiments.effect_control.replication import mcu_gamescaling_smoke as worker
from experiments.frozen_guidance.client import Client, image_part, text_part
from .controller import Controller
from .run import add_arguments, configuration
from .async_controller import AsyncController

HERE = Path(__file__).resolve().parents[1] / 'effect_control/replication/gamescaling'


def encode_frame(rgb):
    import cv2
    from PIL import Image
    frame = BytesIO()
    Image.fromarray(cv2.resize(rgb, (448, 252), interpolation=cv2.INTER_LINEAR)).save(frame, 'JPEG', quality=90)
    return Image.open(BytesIO(frame.getvalue())).convert('RGB')


def native_action(client, codec, system, task, frames, history, guide, seed, priority=0):
    import numpy as np
    raw = client.call(actor_messages(system, task, frames, history, guide),
        seed=seed, max_new_tokens=128, temperature=.9, top_p=.99, top_k=0, priority=priority,
        stop_strings=['<|action_end|>'], prefill='<think>\n\n</think>\n\n')
    if raw.get('top_p') != .99 or raw.get('top_k') != 0 or raw.get('stop_strings') != ['<|action_end|>']:
        raise RuntimeError('Restart the backend with the adaptive-guidance version before MCU evaluation')
    generation = re.sub(r'^<think>\s*</think>\s*', '', raw['text'].removesuffix('<|im_end|>').strip(), count=1)
    valid = worker.PACKET.fullmatch(generation) is not None
    packet = generation if valid else worker.NOOP
    actions = codec.decode(packet)
    if len(actions) != worker.TICKS or any(not np.isfinite(a['camera']).all() for a in actions):
        raise RuntimeError('Native decoder failed')
    return actions, packet, generation, valid, raw


def actor_messages(system, task, frames, actions, guidance):
    """Replicate the deployed conversation; inject guidance in the current user turn."""
    messages = [{'role': 'system', 'content': [text_part(system)]}]
    for i, frame in enumerate(frames):
        prefix = f'\nYour current task is: {task}\n' if i == 0 else ''
        content = [text_part(prefix + 'current game screen\n'), image_part(frame)]
        if i == len(frames) - 1 and guidance:
            content.append(text_part('\nCurrent control rubrics (apply only when supported by this view):\n' + guidance))
        messages.append({'role': 'user', 'content': content})
        if i < len(actions):
            messages.append({'role': 'assistant', 'content': [text_part(actions[i])]})
    return messages


class Policy:
    def __init__(self, seed, instruction, args):
        from experiments.effect_control.replication.gamescaling.vendor.action_mapping import GuiActionTokenizer
        self.started = time.monotonic()
        self.seed, self.instruction = seed, instruction
        self.frames, self.history = deque(maxlen=3), deque(maxlen=2)
        self.executed = []
        self.client = Client('gamescaling', args.url)
        self.system = (HERE / 'prompt.txt').read_text().strip()
        self.codec = GuiActionTokenizer(yaw_scale=.192, pitch_scale=.108, resample_substeps=True)
        self.opt = getattr(args, 'opt', 'opt1')
        self.explorer = None
        if self.opt == 'opt2' and args.mode not in ('baseline', 'fixed'):
            from .mcu_branches import IsolatedBranchExplorer
            self.explorer = IsolatedBranchExplorer(args, seed)
        config = {'opt': self.opt, 'mode': args.mode, 'synchronous': getattr(args, 'synchronous', False),
                  'branch_configuration': self.explorer.configuration if self.explorer else None,
                  'rubric_profile': getattr(args, 'rubric_profile', 'legacy'),
                  'effective_policy_seed': seed,
                  'configuration': asdict(configuration(args)) if args.mode != 'baseline' else None,
                  'initial_guidance': str(args.initial_guidance) if args.initial_guidance else None,
                  'initial_guidance_sha256': hashlib.sha256(args.initial_guidance.read_bytes()).hexdigest()
                    if args.initial_guidance else None,
                  'sources': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in Path(__file__).parent.glob('*.py')}}
        (args.output / 'method-config.json').write_text(json.dumps(config, indent=2))
        from .stable import StableController
        controller_type = StableController if getattr(args, 'rubric_profile', 'legacy') == 'stable' else Controller
        self.controller = None if args.mode == 'baseline' else controller_type(
            self.client, instruction, args.output / 'guidance', configuration(args),
            initial=json.loads(args.initial_guidance.read_text()) if args.initial_guidance else None,
            explorer=self.explorer)
        if self.controller is not None and not args.synchronous:
            self.controller = AsyncController(self.controller, args.max_staleness_ticks)
        self.output = args.output
        self.mode = args.mode

    def predict(self, rgb, step):
        prediction_started = time.monotonic()
        from experiments.frozen_guidance.arena import jsonable
        self.frames.append(encode_frame(rgb))
        guide = self.controller.update(step, rgb, self.executed) if self.controller else ''
        actions, packet, generation, valid, raw = native_action(self.client, self.codec, self.system,
            self.instruction, self.frames, self.history, guide, self.seed + step)
        self.history.append(packet)
        self.executed.append({'start_tick': step, 'ticks': jsonable(actions), 'packet': packet})
        with (self.output / 'model-calls.jsonl').open('a') as f:
            f.write(json.dumps({'from_step': step, **raw}) + '\n')
        return actions, {'valid': valid, 'generation': generation, 'completion_tokens': raw['output_tokens'],
                         'policy_seconds': time.monotonic()-prediction_started,
                         'guidance_version': self.controller.version if self.controller else 0,
                         'guidance_sha256': self.controller.digest if self.controller else None}

    def close(self):
        gameplay_seconds = time.monotonic() - self.started
        drain_started = time.monotonic()
        if isinstance(self.controller, AsyncController): self.controller.close()
        doc = {'opt': self.opt, 'mode': self.mode, 'frozen_weights': True, 'actor_settings': 'MCU native recipe',
               'exploration_costs': self.explorer.stats() if self.explorer else None,
               'guidance_costs': self.controller.stats() if self.controller else None,
               'gameplay_seconds': gameplay_seconds,
               'background_drain_seconds': time.monotonic()-drain_started,
               'scope': 'single_scene_pilot_not_250_scene_benchmark'}
        (self.output / 'method.json').write_text(json.dumps(doc, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--scene-file', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--policy-seed', type=int, help='Explicit sampling repeat; does not change the archived scene')
    from .mcu_branches import add_branch_arguments, validate_options
    add_branch_arguments(p)
    a = p.parse_args()
    validate_options(a, p)
    if a.mode != 'baseline': configuration(a)
    for key in ('scene_file', 'scene_dir', 'output'):
        setattr(a, key, getattr(a, key).resolve())
    if a.initial_guidance:
        a.initial_guidance = a.initial_guidance.resolve()
        initial = json.loads(a.initial_guidance.read_text())
        row = json.loads(a.scene_file.read_text())
        if row['scene_id'] in initial.get('exploration_scenes', []):
            p.error('Initial exploration and MCU deployment scenes overlap')
    if a.worker:
        original = worker.Policy
        original_restore = worker.select_and_restore
        original_seed = worker.seed_for
        def audited_restore(env, row, scene_dir, config, recorder):
            try:
                return original_restore(env, row, scene_dir, config, recorder)
            except Exception:
                # Preserve evidence for restoration failures without relaxing the
                # existing checks or modifying the archived reference state.
                recorder.write_json('initial-mismatch-telemetry.json', worker.snapshot(env.info))
                raise
        worker.Policy = lambda seed, instruction: Policy(seed, instruction, a)
        worker.select_and_restore = audited_restore
        if a.policy_seed is not None:
            worker.seed_for = lambda *parts: a.policy_seed if parts[0] == 'policy' else original_seed(*parts)
        try:
            worker.run(a)
        finally:
            worker.Policy = original
            worker.select_and_restore = original_restore
            worker.seed_for = original_seed
        return
    import sys
    from experiments.effect_control.launch import isolated_environment, supervise
    from experiments.effect_control.runtime import runtime_root, exclusive_runtime
    def command(directory):
        cmd = [sys.executable, '-u', '-m', __spec__.name, '--worker', '--scene-file', str(a.scene_file),
               '--scene-dir', str(a.scene_dir), '--output', str(directory), '--mode', a.mode, '--url', a.url]
        for key in ('refresh_ticks', 'monitor_ticks', 'cooldown_ticks', 'stall_patience',
                    'max_refreshes', 'max_calls', 'rule_tokens', 'rubrics_per_refresh'):
            cmd += ['--' + key.replace('_', '-'), str(getattr(a, key))]
        cmd += ['--max-staleness-ticks', str(a.max_staleness_ticks)]
        cmd += ['--rubric-profile', a.rubric_profile]
        cmd += ['--opt', a.opt]
        for key in ('branch_width', 'branch_horizon', 'branch_ticks', 'branch_parallelism', 'branch_timeout'):
            cmd += ['--' + key.replace('_', '-'), str(getattr(a, key))]
        if a.approximate_pilot: cmd.append('--approximate-pilot')
        if a.synchronous: cmd.append('--synchronous')
        elif a.opt == 'opt2': cmd.append('--asynchronous')
        if a.initial_guidance: cmd += ['--initial-guidance', str(a.initial_guidance)]
        if a.policy_seed is not None: cmd += ['--policy-seed', str(a.policy_seed)]
        return cmd
    assets = runtime_root()
    with exclusive_runtime():
        outcome = supervise(command, a.output, max_attempts=1, startup_timeout=450, episode_timeout=2400,
                            environment_factory=lambda directory: isolated_environment(directory, assets))
    if outcome['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__': main()
