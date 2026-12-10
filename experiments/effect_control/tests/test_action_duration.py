"""One-tick actions share camera values and timing with the model prompt."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.effect_control.contracts import Action
from experiments.effect_control.executor import ActionExecutor
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.policies.qwen_policy import QwenPolicy, prompt_for
from experiments.effect_control.tasks.definitions import TASKS
from experiments.effect_control.tests.test_protocol import FakeEnv


class ActionDurationTests(unittest.TestCase):
    def test_qwen_predict_uses_configured_duration_with_main_generate_interface(self):
        from experiments.effect_control.history import HistoryBuffer
        policy = QwenPolicy.__new__(QwenPolicy)
        policy.action_steps = 1
        calls = []
        policy.generate = lambda frames, messages: calls.append((frames, messages)) or "action"
        history = HistoryBuffer()
        history.reset([0])
        value = history.build_input("Collect dirt", "B0")
        self.assertEqual(policy.predict(value), "action")
        frames, messages = calls[0]
        self.assertEqual(frames, value.images)
        self.assertIn("one simulator step", messages[0]["content"][-1]["text"])

    def test_one_tick_preserves_camera_hotbar_and_held_attack(self):
        env = FakeEnv()
        executor = ActionExecutor(env, action_steps=1)
        executor.execute(Action(pitch=0.15, yaw=1.5, attack=True, hotbar=2), [0], 0, 3)
        executor.execute(Action(attack=True), [1], 1, 2)
        self.assertEqual([a["camera"] for a in env.actions], [[0.15, 1.5], [0, 0]])
        self.assertEqual([a["attack"] for a in env.actions], [1, 1])
        self.assertEqual([a["hotbar.2"] for a in env.actions], [1, 0])

    def test_runner_prompt_execution_and_recorded_duration_agree(self):
        prompts = []

        class Policy:
            action_steps = 1

            def predict(self, value):
                prompts.append(prompt_for(value, action_steps=self.action_steps))
                return Action(pitch=0.15, yaw=1.5).to_text()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "episode"
            env = FakeEnv()
            result = run_episode(env, Policy(), TASKS["collect_oak_logs"], max_steps=3,
                                 output=output, action_steps=1,
                                 frame_writer=lambda image, target: target.write_text(str(image)))
            self.assertEqual((result["status"], result["steps"], result["decisions"]), ("completed", 3, 3))
            self.assertEqual([a["camera"] for a in env.actions], [[0.15, 1.5]] * 3)
            self.assertIn("one simulator step", prompts[-1])
            self.assertIn("TOTAL across one step", prompts[-1])
            self.assertIn("continuous numbers", prompts[-1])
            self.assertIn("executed_steps=1", prompts[-1])
            self.assertEqual(json.loads((output / "metadata.json").read_text())["action_steps"], 1)

    def test_duration_mismatch_and_invalid_duration_fail_before_running(self):
        class Policy:
            action_steps = 4

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "episode"
            for duration in (1, True, 2):
                with self.subTest(duration=duration), self.assertRaises(ValueError):
                    run_episode(FakeEnv(), Policy(), TASKS["collect_dirt"], output=output,
                                action_steps=duration)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
