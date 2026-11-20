import json
import unittest
from experiments.effect_control.policies.visual_harness import VisualHarnessPolicy, parse_grounding, grounding_to_action
from experiments.effect_control.actions import parse_output
from experiments.effect_control.contracts import Action, ExecutedAction
from experiments.effect_control.history import HistoryBuffer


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
            text=json.dumps({'target':'block','point':point,'effect':'uncertain','note':'test'})
            with self.subTest(point=point), self.assertRaises(ValueError):
                parse_grounding(text)
        with self.assertRaises(ValueError):
            parse_grounding('{"target":"none","point":[1,2],"effect":"uncertain","note":"test"}')

    def test_grounded_roles_temporal_alignment_and_invalid_wait(self):
        class FakeModel:
            metadata = {}
            last_metrics = {}
            answer = json.dumps(dict(intent="mine", target="block", point=[500, 240],
                                     effect="uncertain", note="Brown block above the crosshair."))

            def generate(self, frames, messages, **kwargs):
                self.frames, self.messages = frames, messages
                return self.answer

        model = FakeModel()
        policy = VisualHarnessPolicy(model)
        history = HistoryBuffer(primitive_history=True)
        history.reset(0)
        first = policy.predict(history.build_input("collect dirt", "G16"))
        self.assertEqual(model.frames, [0])
        self.assertTrue(first.valid)
        self.assertLess(first.action.pitch, 0)
        for start in range(0, 16, 4):
            history.append(ExecutedAction(Action(pitch=-5), start, 4), start+4, range(start+1, start+4))
        model.answer = "invalid"
        result = parse_output(policy.predict(history.build_input("collect dirt", "G16")), "G16")
        self.assertEqual(model.frames, list(range(1, 17)))
        self.assertEqual([m["role"] for m in model.messages], ["system", "user"])
        context = json.loads(model.messages[1]["content"][0]["text"])
        self.assertEqual(len(context["executed"]), 4)
        self.assertEqual(context["last_prediction"]["intent"], "mine")
        self.assertFalse(result.valid)
        self.assertEqual(result.action, Action())
        self.assertEqual(policy.last_metrics["model_calls"], 1)

    def test_inconsistent_intent_and_target_is_invalid(self):
        with self.assertRaises(ValueError):
            parse_grounding(json.dumps(dict(intent="pickup", target="block", point=[700, 300],
                                             effect="uncertain", note="A block.")), model_output=True)

    def test_pickup_can_walk_while_lowering_view(self):
        action, phase = grounding_to_action(dict(target="drop", intent="pickup", point=[222, 194]))
        self.assertEqual((action.move, phase), ("forward", "pickup"))
        self.assertGreater(action.pitch, 0)

    def test_thinking_leaves_room_for_the_final_answer(self):
        import torch
        from experiments.effect_control.policies.qwen_policy import ThinkingBudget
        budget = ThinkingBudget(prompt_length=2, budget=1, end_token=2)
        scores = torch.zeros((1, 4))
        self.assertIs(budget(torch.tensor([[0, 0]]), scores), scores)
        forced = budget(torch.tensor([[0, 0, 1]]), scores)
        self.assertTrue(budget.forced)
        self.assertEqual(torch.isfinite(forced).sum().item(), 1)
        self.assertEqual(forced.argmax().item(), 2)
        self.assertIs(budget(torch.tensor([[0, 0, 1, 2]]), scores), scores)


if __name__ == '__main__':
    unittest.main()
