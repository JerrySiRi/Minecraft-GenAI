import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
import numpy as np

from .mcu_branches import (aggregate_content, validate_prefix, add_branch_arguments, validate_options,
                           source_info, replay_fingerprint, compare_replay)
from .controller import Controller, Config
from .async_controller import AsyncController
from .test_controller import FakeClient


class BranchTests(unittest.TestCase):
    def test_replay_gate_uses_available_state_and_does_not_claim_voxel_identity(self):
        info = {'player_pos': dict(x=0, y=64, z=0, pitch=0, yaw=0),
                'inventory': {'0': {'type': 'stone_pickaxe', 'quantity': 1}}}
        reference = replay_fingerprint(info)
        match = compare_replay(reference, replay_fingerprint(info))
        self.assertTrue(match['matched'])
        self.assertFalse(match['local_blocks_verified'])
        moved = replay_fingerprint({**info, 'player_pos': {**info['player_pos'], 'x': 1}})
        self.assertFalse(compare_replay(reference, moved)['matched'])
        mined = {**reference, 'mine_block': {'iron_ore': 1}}
        self.assertIn('mine_block', compare_replay(reference, mined)['errors'])

    def test_prefix_must_be_exact_and_contiguous(self):
        prefix = [{'start_tick': 0, 'ticks': [{}, {}, {}, {}], 'packet': 'native'}]
        validate_prefix(prefix, 4)
        for bad, tick in ((prefix, 8), (prefix, 0), ([{**prefix[0], 'start_tick': 4}], 8),
                          ([{**prefix[0], 'packet': ''}], 4)):
            with self.assertRaises(ValueError): validate_prefix(bad, tick)

    def test_source_observation_is_read_at_request_tick_not_latest_tick(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p/'telemetry.jsonl').write_text('\n'.join(json.dumps({'step': i, 'info': {'x': i}}) for i in (4, 8)))
            self.assertEqual(source_info(p, 4), {'x': 4})
            with self.assertRaises(RuntimeError): source_info(p, 12)

    def test_all_eligible_trials_are_supplied_and_evaluator_is_not_leaked(self):
        with tempfile.TemporaryDirectory() as root:
            results = []
            for i in range(2):
                p = Path(root)/str(i)
                p.mkdir()
                (p/'decisions.jsonl').write_text(json.dumps({'actions': [{'attack': 1, 'camera': [0, 0]}]}))
                results.append({'status': 'completed', 'eligible': True, 'directory': str(p),
                                'origin_score': 'SECRET_SCORE', 'end_score': 'SECRET_SCORE',
                                'reference_fingerprint': 'SECRET_POSITION', 'winner': 'SECRET_WINNER'})
            content = aggregate_content(results)
            serialized = json.dumps(content)
            self.assertNotIn('SECRET', serialized)
            self.assertEqual(sum(x['type'] == 'image' for x in content), 4)
            # A failed branch is retained as unavailable, never an oracle-selected winner.
            self.assertIn('unavailable', json.dumps(aggregate_content(results+[{'status': 'origin_mismatch'}])))
            self.assertIsNone(aggregate_content(results[:1]))

    def test_failed_branch_refresh_keeps_previous_guide_without_learner_call(self):
        class Explorer:
            def explore(self, *args): return None
        with tempfile.TemporaryDirectory() as root:
            c = Controller(FakeClient(), 'Mine.', Path(root)/'guide',
                           Config(mode='periodic', refresh_ticks=4), explorer=Explorer())
            before = c.update(0, np.zeros((8, 8, 3), dtype=np.uint8), [])
            calls = c.calls
            after = c.update(4, np.zeros((8, 8, 3), dtype=np.uint8), [])
            self.assertEqual(before, after)
            self.assertEqual(c.calls, calls)
            self.assertEqual(c.refreshes, 1)
            self.assertEqual(c.version, 1)

    def test_async_allows_only_explicitly_isolated_branches(self):
        with tempfile.TemporaryDirectory() as root:
            c = Controller(FakeClient(), 'Mine.', Path(root)/'guide', explorer=SimpleNamespace())
            with self.assertRaises(ValueError): AsyncController(c)
            c.explorer.isolated = True
            wrapped = AsyncController(c)
            wrapped.close()

    def test_options_preserve_default_and_require_explicit_approximation(self):
        p = argparse.ArgumentParser()
        add_branch_arguments(p)
        self.assertEqual(p.parse_args([]).opt, 'opt1')
        args = p.parse_args(['--opt', 'opt2', '--approximate-pilot'])
        args.mode = 'hybrid'
        validate_options(args, p)
        self.assertTrue(args.synchronous)
        args.branch_horizon = 5
        with self.assertRaises(SystemExit): validate_options(args, p)

    def test_opt2_async_is_explicit_and_conflicting_flags_fail(self):
        p = argparse.ArgumentParser()
        p.add_argument('--synchronous', action='store_true')
        add_branch_arguments(p)
        args = p.parse_args(['--opt', 'opt2', '--approximate-pilot', '--asynchronous'])
        args.mode = 'periodic'
        validate_options(args, p)
        self.assertFalse(args.synchronous)
        args.synchronous = True
        with self.assertRaises(SystemExit): validate_options(args, p)


if __name__ == '__main__': unittest.main()
