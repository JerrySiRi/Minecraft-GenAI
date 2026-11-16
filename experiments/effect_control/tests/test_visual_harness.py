import unittest
from experiments.effect_control.policies.visual_harness import parse_grounding, grounding_to_action


class VisualHarnessTests(unittest.TestCase):
    def test_missing_target_scans_without_forward_motion(self):
        action, phase = grounding_to_action({'target':'none','point':None})
        self.assertEqual((action.move, action.yaw, phase), ('none',20,'search'))

    def test_centered_block_mines_and_drop_approaches(self):
        action, phase = grounding_to_action({'target':'block','point':[224,126]})
        self.assertTrue(action.attack)
        self.assertEqual((action.move,phase), ('none','mine'))
        action, phase = grounding_to_action({'target':'drop','point':[224,126]})
        self.assertEqual((action.move,phase), ('forward','pickup'))
        self.assertFalse(action.use)

    def test_target_above_right_turns_up_right_without_blind_mining(self):
        action, phase = grounding_to_action({'target':'block','point':[340,40]})
        self.assertLess(action.pitch,0)
        self.assertGreater(action.yaw,0)
        self.assertFalse(action.attack)
        self.assertEqual(phase,'aim')

    def test_reject_invalid_points_and_ambiguous_schema(self):
        for point in ('[1,2]', [True,2], [448,2], [3,-1], [float('nan'),3]):
            import json
            text=json.dumps({'target':'block','point':point,'effect':'uncertain','note':'test'})
            with self.subTest(point=point), self.assertRaises(ValueError):
                parse_grounding(text)
        with self.assertRaises(ValueError):
            parse_grounding('{"target":"none","point":[1,2],"effect":"uncertain","note":"test"}')


if __name__ == '__main__':
    unittest.main()
