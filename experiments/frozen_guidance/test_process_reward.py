import json
from pathlib import Path
import tempfile
import unittest

from .process_reward import parse_judgment, judge_branch
from .semantic import translate, SemanticClient
from .native import gamescaling
from .backend import choice_constraint


class ProcessRewardTests(unittest.TestCase):
    def test_choice_constraint_allows_only_complete_declared_labels(self):
        import numpy as np
        class Tokenizer:
            eos_token_id=99
            def encode(self,text,**kwargs): return {'A':[1],'AB':[1,2],'B':[3]}[text]
        fn,limit=choice_constraint(Tokenizer(),['A','AB','B'],2)
        self.assertEqual(limit,3)
        self.assertEqual(fn(0,np.array([7,7])),[1,3])
        self.assertEqual(fn(0,np.array([7,7,1])),[2,99])
        self.assertEqual(fn(0,np.array([7,7,1,2])),[99])
        with self.assertRaises(ValueError): fn(0,np.array([7,7,8]))

    def test_native_output_cannot_bypass_semantic_choice_validation(self):
        client=SemanticClient.__new__(SemanticClient)
        client.call=lambda *args,**kwargs: {'text':'<|action_start|>0 0 0 ; LB ; LB ; LB ; LB ; LB ; LB<|action_end|>'}
        result=client.act('Mine oak',[])
        self.assertFalse(gamescaling(result['text']).valid)
        self.assertIn('<|action_start|>',result['generated_text'])

    def test_semantic_translation_preserves_magnitude_and_rejects_ambiguous_text(self):
        label,text=translate('Turn_RIGHT. Target is on the right.')
        self.assertEqual(label,'TURN_RIGHT')
        decoded=gamescaling(text)
        self.assertTrue(decoded.valid)
        self.assertAlmostEqual(sum(t['camera'][1] for t in decoded.ticks),5.)
        self.assertEqual(sum(t['attack'] for t in decoded.ticks),0)
        self.assertEqual(translate('Perhaps turn right.'),(None,None))

    def test_unknown_and_invalid_are_not_no_progress(self):
        unknown = parse_judgment('<think></think>UNKNOWN. The target is occluded.<|im_end|>', 'effect')
        self.assertTrue(unknown['valid']); self.assertIsNone(unknown['reward'])
        invalid = parse_judgment('I think the player completed it.', 'effect')
        self.assertFalse(invalid['valid']); self.assertIsNone(invalid['reward'])
        self.assertEqual(parse_judgment('NONE. No visible change.', 'effect')['reward'], 0)

    def test_rewards_are_model_predictions_not_verified_events(self):
        x = parse_judgment('COMPLETED. The log disappeared.', 'effect')
        self.assertEqual(x['reward'], 2)
        self.assertFalse(x['verified'])

    def test_judge_does_not_receive_evaluator_outcomes(self):
        class FakeClient:
            def __init__(self): self.messages = []
            def call(self, messages, **kwargs):
                self.messages.append(messages)
                return {'text': ['UNCHANGED. No change.', 'UNCHANGED. No change.',
                                 'NONE. No visible effect.'][len(self.messages)-1]}
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'before.png').write_bytes(b'fake image fixture')
            b = {'id':'test/b0', 'before':str(root/'before.png'), 'after':str(root/'before.png'),
                 'executed_controls':[{'camera':[0.,0.], 'attack':1}]*4,
                 'success':True, 'progress_delta':999, 'selected':True,
                 'candidate':{'reason':'forbidden secret'}, 'initial_telemetry':{'hidden':'secret'}}
            result = judge_branch(client, 'mine_oak', b, root/'judge')
            self.assertEqual(result['reward_vector']['effect'], 0)
            prompt = json.dumps(client.messages)
            for text in ['progress_delta','initial_telemetry','forbidden secret','verified_success','999']:
                self.assertNotIn(text, prompt)


if __name__ == '__main__': unittest.main()
