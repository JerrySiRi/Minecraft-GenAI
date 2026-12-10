"""Matched development-fixture ablations; optional approximate online branches."""
import argparse
import json
from pathlib import Path
import random

from experiments.frozen_guidance.arena import Arena, TASK_TEXT
from experiments.frozen_guidance.client import Client, image_part, text_part
from experiments.frozen_guidance.rollout import episode
from .controller import Config, Controller
from .async_controller import AsyncController


def add_arguments(parser):
    parser.add_argument('--mode', choices=['baseline', 'fixed', 'periodic', 'model', 'hybrid'], default='hybrid')
    parser.add_argument('--refresh-ticks', type=int, default=40)
    parser.add_argument('--monitor-ticks', type=int, default=16)
    parser.add_argument('--cooldown-ticks', type=int, default=16)
    parser.add_argument('--stall-patience', type=int, default=2)
    parser.add_argument('--max-refreshes', type=int, default=6)
    parser.add_argument('--max-calls', type=int, default=80)
    parser.add_argument('--rule-tokens', type=int, default=80)
    parser.add_argument('--rubrics-per-refresh', type=int, default=2)
    parser.add_argument('--synchronous', action='store_true', help='Block deployment while generating guidance')
    parser.add_argument('--max-staleness-ticks', type=int, default=80)
    parser.add_argument('--initial-guidance', type=Path,
                        help='Reuse a prelearned rubric artifact; preserve its exact initial text')
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--rubric-profile', choices=['legacy', 'stable'], default='legacy')


def configuration(args, mode=None):
    return Config(**{key: (mode or args.mode) if key == 'mode' else getattr(args, key)
                     for key in Config.__dataclass_fields__})


class BranchExplorer:
    """Explicit approximate pilot: branch, learn, restore origin, then act online.

    No evaluator fields or oracle-selected outcome enter the rubric learner.
    Every branch and reconstruction tick is separately charged. These costs are
    additional to deployment ticks and must not be pooled with trajectory-only runs.
    """
    def __init__(self, arena, client, width, horizon, max_ticks):
        self.arena, self.client = arena, client
        self.width, self.horizon, self.max_ticks = width, horizon, max_ticks
        self.ticks = self.replay_ticks = self.calls = 0

    def __call__(self, tick, guidance, output):
        from experiments.frozen_guidance.branching import collect_group
        from experiments.frozen_guidance.learning import sampled_proposals
        from experiments.frozen_guidance.process_reward import compact_controls
        if self.ticks + self.width * self.horizon > self.max_ticks:
            return [text_part('No new branch evidence: separate exploration tick budget exhausted.')]
        output.mkdir(parents=True, exist_ok=False)
        origin = self.arena.snapshot()
        candidates, raw = sampled_proposals(self.client, TASK_TEXT[self.arena.task], self.arena.history[-1:],
            guidance, self.width, self.horizon, self.arena.seed * 10000 + tick, self.arena.executed[-2:])
        (output / 'proposals.json').write_text(json.dumps(raw, indent=2))
        self.calls += raw['call_count']
        if len(candidates) != self.width:
            raise RuntimeError('Insufficient distinct online branch proposals; inspect saved calls')
        group = collect_group(self.arena, candidates, output / 'group', f't{tick}', approximate=True,
                              client=self.client, guidance=guidance)
        restored = self.arena.restore(origin)
        self.ticks += group['branch_ticks']
        self.replay_ticks += group['replay_ticks'] + len(origin['prefix'])
        calls = raw['calls'] + [c for b in group['branches'] for c in b['continuation_calls']]
        self.calls += sum(len(b['continuation_calls']) for b in group['branches'])
        audit = {'deployment_origin_tick': tick, 'exact_restore': False, 'restored': restored,
                 'original': origin['signature'], 'branch_ticks_total': self.ticks,
                 'replay_ticks_total': self.replay_ticks, 'model_calls_total': self.calls,
                 'input_tokens_this_refresh': sum(c.get('input_tokens', 0) for c in calls),
                 'output_tokens_this_refresh': sum(c.get('output_tokens', 0) for c in calls),
                 'generation_seconds_this_refresh': sum(c.get('seconds', 0) for c in calls)}
        (output / 'restore-audit.json').write_text(json.dumps(audit, indent=2))
        content = [text_part('Additional trials from approximately reconstructed origins. Hidden states may differ. '
                            'Compare all trials tentatively; they are alternatives, not sequential transitions.')]
        for branch in group['branches']:
            content += [text_part(json.dumps({'id': branch['id'], 'duration': branch['duration'],
                'controls': compact_controls(branch['executed_controls']), 'execution_error': branch['error']})),
                text_part('Trial before'), image_part(branch['before']),
                text_part('Trial after'), image_part(branch['after'])]
        from PIL import Image
        current = output / 'restored-current.png'
        Image.fromarray(self.arena.obs['image']).save(current)
        content += [text_part('CURRENT deployment view after approximate origin restoration; '
                              'condition the revised guidance on this view.'), image_part(current)]
        return content


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--conditions', nargs='+', choices=['baseline', 'fixed', 'periodic', 'model', 'hybrid'])
    p.add_argument('--task', choices=TASK_TEXT, default='mine_oak')
    p.add_argument('--seeds', type=int, nargs='+', default=[1101])
    p.add_argument('--steps', type=int, default=120)
    p.add_argument('--frames', type=int, choices=[1, 3, 16], default=3)
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--sampling-seed', type=int)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--exploration', choices=['trajectory', 'branches'], default='trajectory')
    p.add_argument('--approximate-pilot', action='store_true')
    p.add_argument('--width', type=int, default=2)
    p.add_argument('--horizon', type=int, default=8)
    p.add_argument('--exploration-ticks', type=int, default=96)
    a = p.parse_args()
    initial = json.loads(a.initial_guidance.read_text()) if a.initial_guidance else None
    if initial:
        from experiments.frozen_guidance.arena import layout_id
        if initial['task'] != TASK_TEXT[a.task] or initial['model'] != 'gamescaling':
            p.error('Initial guidance task/model mismatch')
        explored = {layout_id(a.task, seed) for seed in initial.get('exploration_seeds', [])}
        if any(layout_id(a.task, seed) in explored for seed in a.seeds):
            p.error('Initial exploration and deployment layouts overlap')
    conditions = a.conditions or [a.mode]
    if len(set(conditions)) != len(conditions) or len(set(a.seeds)) != len(a.seeds):
        p.error('Conditions and seeds must be unique')
    if not 1 <= a.steps <= 600 or a.width < 2 or a.horizon < 4 or a.horizon % 4 or a.exploration_ticks < 0:
        p.error('Invalid deployment or branch budget')
    for mode in conditions:
        if mode != 'baseline': configuration(a, mode)
    if a.exploration == 'branches' and not a.approximate_pilot:
        p.error('Current branch backend requires explicit --approximate-pilot')
    if a.exploration == 'branches' and not a.synchronous:
        p.error('Shared-world branches require --synchronous; async mode uses observed trajectory windows')
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'manifest.json').write_text(json.dumps({**vars(a), 'output': str(a.output),
        'initial_guidance': str(a.initial_guidance) if a.initial_guidance else None,
        'conditions': conditions, 'scope': 'development_fixture', 'frozen_weights': True,
        'comparison': 'equal deployment tick and actor token budgets; guidance/exploration costs are additional'}, indent=2))
    from experiments.effect_control.runtime import exclusive_runtime
    results = []
    with exclusive_runtime():
        arena = None
        try:
            arena = Arena(a.task, a.seeds[0], a.output)
            client = Client('gamescaling', a.url)
            for seed in a.seeds:
                order = list(conditions)
                random.Random(seed).shuffle(order)
                for mode in order:
                    arena.reset(seed)
                    folder = a.output / f'{seed}-{mode}'
                    controller = explorer = None
                    if mode != 'baseline':
                        if a.exploration == 'branches' and mode != 'fixed':
                            explorer = BranchExplorer(arena, client, a.width, a.horizon, a.exploration_ticks)
                        from .stable import StableController
                        controller_type = StableController if a.rubric_profile == 'stable' else Controller
                        controller = controller_type(client, TASK_TEXT[a.task], folder / 'guidance',
                                                configuration(a, mode), explorer=explorer, initial=initial)
                        if not a.synchronous:
                            controller = AsyncController(controller, a.max_staleness_ticks)
                    try:
                        result = episode(arena, client, folder / 'episode', steps=a.steps, frames=a.frames,
                            temperature=a.temperature, sampling_seed=a.sampling_seed, controller=controller)
                    finally:
                        if isinstance(controller, AsyncController): controller.close()
                    if controller:
                        result['guidance_costs'] = controller.stats()
                        (folder / 'episode/result.json').write_text(json.dumps(result, indent=2))
                    if explorer:
                        result['exploration_costs'] = {'branch_ticks': explorer.ticks, 'replay_ticks': explorer.replay_ticks,
                                                       'model_calls': explorer.calls, 'exact_restore': False}
                    results.append({'condition': mode, **result})
                    (a.output / 'summary.json').write_text(json.dumps(results, indent=2))
        except Exception as exc:
            (a.output / 'failure.json').write_text(json.dumps({'status': 'infrastructure_error',
                'success': None, 'error': repr(exc)}, indent=2))
            raise
        finally:
            if arena is not None: arena.close()


if __name__ == '__main__': main()
