import tempfile
from pathlib import Path
import unittest
import numpy as np
from .stable import StableController, bounded_rule
from .controller import Config


class StableTests(unittest.TestCase):
    def test_rejects_narration_unclosed_sentence_and_hud(self):
        for text in ['The target is close. Keep attacking.',
                     'If the target is close, keep attacking and',
                     'If an advancement appears, move closer.',
                     'If 0 is the iron ore, hold attack.',
                     '<think>Unfinished thought about moving.']:
            self.assertIsNone(bounded_rule(text)[0])

    def test_keeps_complete_generated_sentence_without_inventing_suffix(self):
        rule, reason = bounded_rule('If the target is aligned, keep the view steady. Another unfinished sentence')
        self.assertEqual(rule, 'If the target is aligned, keep the view steady.')
        self.assertEqual(reason, 'accepted_complete_sentence')

    def test_raw_continuation_preserved_and_prefix_is_explicit(self):
        class Client:
            model = 'gamescaling'
            def call(self, messages, **kwargs):
                self.prefill = kwargs['prefill']
                return {'text': 'is aligned, hold attack and recheck the view.<|im_end|>',
                        'output_tokens': 15, 'input_tokens': 30, 'seconds': .1, 'prefill': self.prefill}
        with tempfile.TemporaryDirectory() as tmp:
            client = Client()
            c = StableController(client, 'Mine.', Path(tmp)/'g', Config(mode='fixed'))
            c.update(0, np.zeros((8,8,3),dtype=np.uint8), [])
            self.assertEqual(len(c.pool), 5)
            self.assertTrue(client.prefill.endswith('If the target '))
            self.assertTrue(all(r['text'].startswith('If the target') for r in c.pool.values()))
            self.assertIn('"text": "is aligned', (Path(tmp)/'g/0001-rule-action_history.json').read_text())


if __name__ == '__main__': unittest.main()
