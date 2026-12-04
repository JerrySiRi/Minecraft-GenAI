from collections import deque
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from .mcu import Policy, actor_messages


class MCUTests(unittest.TestCase):
    def test_guidance_only_changes_current_user_turn(self):
        frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 3
        actions = ['old-action-1', 'old-action-2']
        baseline = actor_messages('original system', 'Mine.', frames, actions, '')
        guided = actor_messages('original system', 'Mine.', frames, actions, 'Aim: check target.')
        self.assertEqual(baseline[:-1], guided[:-1])
        self.assertEqual([m['role'] for m in baseline],
                         ['system', 'user', 'assistant', 'user', 'assistant', 'user'])
        self.assertIn('Aim: check target.', guided[-1]['content'][-1]['text'])
        self.assertEqual(baseline[1]['content'][0]['text'], '\nYour current task is: Mine.\ncurrent game screen\n')

    def test_native_settings_seed_and_invalid_action_history(self):
        class FakeClient:
            model = 'gamescaling'
            def __init__(self, *args): self.requests = []
            def call(self, messages, **kwargs):
                self.requests.append((messages, kwargs))
                return {'text': 'invalid response', 'output_tokens': 2, 'top_p': .99,
                        'top_k': 0, 'stop_strings': ['<|action_end|>']}
        with tempfile.TemporaryDirectory() as tmp, patch('experiments.adaptive_guidance.mcu.Client', FakeClient):
            args = SimpleNamespace(mode='baseline', url='unused', output=Path(tmp), initial_guidance=None)
            policy = Policy(17, 'Mine.', args)
            actions, trace = policy.predict(np.zeros((360, 640, 3), dtype=np.uint8), 8)
            self.assertFalse(trace['valid'])
            self.assertEqual(len(actions), 4)
            self.assertEqual(len(policy.executed[0]['ticks']), 4)
            self.assertTrue(all(not any(a['camera']) and not a['attack'] for a in actions))
            kwargs = policy.client.requests[0][1]
            self.assertEqual(kwargs['seed'], 25)
            self.assertEqual(kwargs['max_new_tokens'], 128)
            self.assertEqual(kwargs['temperature'], .9)
            self.assertEqual(kwargs['top_p'], .99)
            self.assertEqual(kwargs['top_k'], 0)
            self.assertEqual(policy.frames[0].size, (448, 252))
            policy.close()


if __name__ == '__main__': unittest.main()
