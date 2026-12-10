import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .controller import Config, Controller, RUBRICS, usable_rule


class FakeClient:
    model = 'gamescaling'

    def __init__(self, labels=(), invalid=False):
        self.labels = iter(labels)
        self.invalid = invalid
        self.requests = []

    def call(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        text = next(self.labels) if 'choices' in kwargs else (
            '<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>' if self.invalid else
            f'If the current target is visible, check its relation to the crosshair. Evidence window {len(self.requests)}.')
        return {'text': text + '<|im_end|>', 'input_tokens': 30, 'output_tokens': 20, 'seconds': .1}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'guidance'
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)

    def make(self, client=None, **kwargs):
        kwargs.setdefault('rubrics_per_refresh', 5)
        return Controller(client or FakeClient(), 'Mine the log.', self.output, Config(**kwargs))

    def update(self, c, tick):
        return c.update(tick, self.image, [])

    def test_fixed_never_changes_with_time(self):
        c = self.make(mode='fixed')
        initial = self.update(c, 0)
        self.assertEqual(len(c.pool), 5)
        self.assertEqual(self.update(c, 200), initial)
        self.assertEqual(c.calls, 5)
        self.assertEqual(c.refreshes, 0)

    def test_periodic_uses_primitive_ticks_and_revision_precedes_action(self):
        c = self.make(mode='periodic', refresh_ticks=10)
        self.update(c, 0)
        self.update(c, 8)
        self.assertEqual(c.version, 1)
        self.update(c, 12)
        self.assertEqual(c.version, 2)
        doc = json.loads((self.output / 'guidance-v002.json').read_text())
        self.assertEqual(doc['tick'], 12)
        self.assertEqual(doc['reason'], 'interval')

    def test_state_change_refreshes_but_unknown_does_not(self):
        c = self.make(FakeClient(['UNKNOWN', 'STATE_CHANGED']), mode='model', monitor_ticks=4, cooldown_ticks=4)
        self.update(c, 0)
        self.update(c, 4)
        self.assertEqual(c.refreshes, 0)
        self.update(c, 8)
        self.assertEqual(c.refreshes, 1)
        self.assertEqual(c.calls, 12)

    def test_stall_requires_consecutive_evidence_and_resets_after_refresh(self):
        c = self.make(FakeClient(['SUSPECTED_STALL', 'UNKNOWN', 'SUSPECTED_STALL', 'SUSPECTED_STALL']),
                      mode='model', monitor_ticks=4, cooldown_ticks=4, stall_patience=2)
        self.update(c, 0)
        for tick in (4, 8, 12):
            self.update(c, tick)
            self.assertEqual(c.refreshes, 0)
        self.update(c, 16)
        self.assertEqual(c.refreshes, 1)
        self.assertEqual(c.stall_count, 0)

    def test_cooldown_blocks_frequent_state_change(self):
        c = self.make(FakeClient(['STATE_CHANGED', 'STATE_CHANGED']), mode='model', monitor_ticks=4, cooldown_ticks=8)
        self.update(c, 0)
        self.update(c, 4)
        self.assertEqual(c.refreshes, 0)
        self.update(c, 8)
        self.assertEqual(c.refreshes, 1)

    def test_hybrid_deadline_refreshes_even_when_monitor_uncertain(self):
        c = self.make(FakeClient(['UNKNOWN']), mode='hybrid', refresh_ticks=8, monitor_ticks=8)
        self.update(c, 0)
        self.update(c, 8)
        self.assertEqual(c.refreshes, 1)

    def test_budget_does_not_partially_rewrite_pool(self):
        c = self.make(mode='periodic', refresh_ticks=4, max_calls=9)
        initial = self.update(c, 0)
        self.assertEqual(self.update(c, 4), initial)
        self.assertEqual(c.calls, 5)

    def test_refresh_limit_stops_monitor_costs(self):
        c = self.make(FakeClient(['STATE_CHANGED']), mode='model', monitor_ticks=4, cooldown_ticks=4, max_refreshes=1)
        self.update(c, 0)
        self.update(c, 4)
        calls = c.calls
        self.update(c, 200)
        self.assertEqual(c.calls, calls)

    def test_invalid_revision_retains_previous_and_is_logged(self):
        client = FakeClient()
        c = self.make(client, mode='periodic', refresh_ticks=4)
        initial = self.update(c, 0)
        client.invalid = True
        self.assertEqual(self.update(c, 4), initial)
        self.assertEqual(c.invalid_revisions, 5)
        doc = json.loads((self.output / 'guidance-v002.json').read_text())
        self.assertEqual(doc['rejected'], list(RUBRICS))

    def test_controller_has_no_evaluator_input_and_records_exact_duration(self):
        client = FakeClient()
        c = self.make(client, mode='periodic', refresh_ticks=4)
        self.update(c, 0)
        c.update(4, self.image, [{'start_tick': 0, 'ticks': [{'attack': 1, 'camera': [0., 0.]}] * 4}])
        prompt = json.dumps(client.requests[-1][0])
        self.assertIn('\\"ticks\\": 4', prompt)
        self.assertNotIn('mine_block', prompt)
        self.assertNotIn('player_pos', prompt)
        self.assertEqual(c.stats()['output_tokens'], 200)

    def test_rejects_trajectory_rewind(self):
        c = self.make(mode='fixed')
        self.update(c, 4)
        with self.assertRaises(ValueError): self.update(c, 0)

    def test_rotating_subset_preserves_unselected_dimensions(self):
        c = self.make(mode='periodic', refresh_ticks=4, rubrics_per_refresh=2)
        self.update(c, 0)
        original = {axis: rule['text'] for axis, rule in c.pool.items()}
        self.update(c, 4)
        self.assertEqual(c.calls, 7)
        for axis in ('range', 'progress', 'next_action'):
            self.assertEqual(c.pool[axis]['text'], original[axis])
        self.update(c, 8)
        self.assertEqual(c.pool['range']['updated_tick'], 8)
        self.assertEqual(c.pool['progress']['updated_tick'], 8)
        self.assertEqual(c.pool['next_action']['updated_tick'], 0)

    def test_prelearned_pool_is_not_regenerated(self):
        initial = {'task': 'Mine.', 'model': 'gamescaling',
                   'rubrics': {axis: {'text': 'If the target moves, check its position.'} for axis in RUBRICS}}
        c = Controller(FakeClient(), 'Mine.', self.output, Config(mode='fixed'), initial=initial)
        text = c.text
        self.assertEqual(self.update(c, 0), text)
        self.assertEqual(self.update(c, 200), text)
        self.assertEqual(c.calls, 0)

    def test_rejects_bad_configuration_and_unclosed_thinking(self):
        for kwargs in ({'refresh_ticks': 0}, {'max_refreshes': -1}, {'mode': 'bad'}):
            with self.assertRaises(ValueError): Config(**kwargs)
        self.assertIsNone(usable_rule('<think>Unfinished reasoning with imagined actions.'))
        self.assertEqual(usable_rule('<think>x</think>If visible, observe again.<|im_end|>'), 'If visible, observe again.')


if __name__ == '__main__': unittest.main()
