import unittest
import copy
import tempfile
from pathlib import Path
import numpy as np
from .native import gamescaling,jarvis
from .learning import validate_guidance,parse_json
from .branching import require_restore_capability,collect_group
from .metrics import compare


class NativeTests(unittest.TestCase):
    def test_camera_units_and_temporal_resampling(self):
        d=gamescaling('<|action_start|>100 -100 0 ; W ; LB ; A ; D ; Space ; RB<|action_end|>')
        self.assertTrue(d.valid)
        self.assertEqual(len(d.ticks),4)
        self.assertAlmostEqual(sum(a['camera'][0] for a in d.ticks),-10.8)
        self.assertAlmostEqual(sum(a['camera'][1] for a in d.ticks),19.2)
        self.assertEqual(d.ticks[0]['forward'],1)
        self.assertEqual(d.ticks[0]['attack'],1)
        self.assertEqual(d.ticks[1]['left'],1)
        self.assertEqual(d.ticks[2]['right'],1)
        self.assertEqual(d.ticks[3]['jump'],1)
        self.assertEqual(d.ticks[3]['use'],1)

    def test_no_action_executed_from_unclosed_thinking(self):
        d=gamescaling('<think>Perhaps <|action_start|>0 0 0 ; LB ; LB ; LB ; LB ; LB ; LB<|action_end|>')
        self.assertFalse(d.valid)
        self.assertEqual(sum(a['attack'] for a in d.ticks),0)

    def test_nonfinite_or_incomplete_is_budget_consuming_wait(self):
        for text in ['<|action_start|>nan 0 0 ; W ; ; ; ; ; <|action_end|>',
                     '<|action_start|>0 0 0 ; W<|action_end|>']:
            d=gamescaling(text)
            self.assertFalse(d.valid); self.assertEqual(len(d.ticks),4)

    def test_jarvis_mu_law_and_special_tokens(self):
        d=jarvis(''.join(f'<|reserved_special_token_{x}|>' for x in [178,204,181,229,230,179]))
        self.assertTrue(d.valid)
        self.assertAlmostEqual(sum(a['camera'][0] for a in d.ticks),10)
        self.assertAlmostEqual(sum(a['camera'][1] for a in d.ticks),-10)
        self.assertEqual(sum(a['attack'] for a in d.ticks),4)
        self.assertEqual(sum(a['hotbar.1'] for a in d.ticks),1)
        self.assertFalse(jarvis('I would attack').valid)


class ValidityTests(unittest.TestCase):
    def test_approximate_restore_cannot_enter_exact_mode(self):
        class Backend: exact_restore=False
        with self.assertRaises(RuntimeError): require_restore_capability(Backend,False)
        require_restore_capability(Backend,True)

    def test_fabricated_citations_rejected_and_evidence_not_deployed(self):
        entry=dict(applicability='aligned log',do='hold attack',avoid='premature turn',
            expected_effect='block disappears',observe_ticks=40,recovery='reaim if displaced',
            limitations='one scene',evidence=['r0s0/b1'])
        records=[{'branches':[{'id':'r0s0/b1'}]}]
        text=validate_guidance({'entries':[entry]},records)
        self.assertNotIn('r0s0/b1',text)
        entry['evidence']=['invented']
        with self.assertRaises(ValueError): validate_guidance({'entries':[entry]},records)

    def test_json_after_thinking_only(self):
        self.assertEqual(parse_json('<think>{"fake":1}</think>```json\n{"real":2}\n```<|im_end|>'),{'real':2})

    def test_metrics_keep_failures_and_require_matched_budgets(self):
        def row(success):
            return {'status':'completed','success':success,'steps_budget':600,
                    'ticks_to_success':40 if success else None,'invalid_outputs':0}
        a={('oak',1):row(True),('oak',2):row(False)}
        b={('oak',1):row(True),('oak',2):row(True)}
        report=compare(a,b)['tasks']['oak']
        self.assertEqual(report['baseline_success'],.5)
        self.assertEqual(report['paired_difference'],.5)
        self.assertEqual(report['mean_success_ticks_baseline'],40)
        b[('oak',2)]['steps_budget']=120
        with self.assertRaises(ValueError): compare(a,b)
        b[('oak',2)]['steps_budget']=600
        b[('oak',2)]['max_new_tokens']=128
        with self.assertRaises(ValueError): compare(a,b)


class BranchTests(unittest.TestCase):
    def test_discarded_failure_is_retained_and_success_continues(self):
        class FakeArena:
            exact_restore=True
            restore_scope='unit_test_state_machine_not_minecraft'
            task='mine_oak'; seed=1; world_seed=1
            def __init__(self):
                self.value=0; self.step_index=0; self.prefix=[]; self.executed=[]; self.info={}
                self.obs={'image':np.zeros((8,8,3),dtype=np.uint8)}
            def signature(self):
                return {'observable_sha256':str(self.value),'rgb_sha256':str(self.value)}
            def snapshot(self):
                return dict(seed=self.seed,prefix=copy.deepcopy(self.prefix),value=self.value,
                            tick=self.step_index,signature=self.signature())
            def restore(self,s):
                self.value=s['value']; self.step_index=s['tick']; self.prefix=copy.deepcopy(s['prefix']); self.executed=[]
                return self.signature()
            def step(self,a):
                self.step_index+=1; self.prefix.append(a); self.value+=a['attack']
            def score(self):
                return dict(success=self.value>0,progress=self.value,stop=None,ticks=self.step_index)
        arena=FakeArena()
        candidates=[{'actions':['wait'],'ticks':[{'attack':0}]*4},
                    {'actions':['attack'],'ticks':[{'attack':1}]*4}]
        with tempfile.TemporaryDirectory() as directory:
            group=collect_group(arena,candidates,Path(directory)/'group','test')
            self.assertEqual(len(group['branches']),2)
            self.assertEqual(group['branches'][0]['outcome_kind'],'no_verified_progress')
            self.assertEqual(group['branches'][1]['duration'],1)
            self.assertEqual(group['selected_id'],'test/b1')
            self.assertEqual(group['branch_ticks'],5)
            self.assertEqual(arena.value,1)

if __name__=='__main__': unittest.main()
