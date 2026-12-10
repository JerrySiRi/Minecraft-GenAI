from copy import deepcopy
from dataclasses import asdict, fields
import json
from pathlib import Path
import tempfile
import unittest

from experiments.effect_control.actions import parse_output, step_action
from experiments.effect_control.contracts import Action, ExecutedAction, PolicyInput
from experiments.effect_control.executor import ActionExecutor
from experiments.effect_control.history import HistoryBuffer
from experiments.effect_control.env_factory import read_telemetry, VOXEL_BOUNDS
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.run import WaitPolicy
from experiments.effect_control.tasks.definitions import TASKS
from experiments.effect_control.tasks.evaluators import (
    CollectionEvaluator, DigFillEvaluator, Telemetry, TelemetryError,
)


def state(mined=0, pickup=0, placed=0, inventory=0, item="dirt", blocks=None):
    return Telemetry({item: mined}, {item: pickup}, {item: placed}, {item: inventory}, blocks or {})


def info_for(step):
    return {"mine_block": {}, "pickup": {}, "use_item": {}, "inventory": {}, "secret": 999}


class FakeEnv:
    action_type = "env"

    def __init__(self, terminate_at=None, truncate_at=None, crash_at=None, mutate=False):
        self.terminate_at, self.truncate_at, self.crash_at = terminate_at, truncate_at, crash_at
        self.mutate = mutate
        self.step_count = 0
        self.actions = []

    def reset(self):
        self.step_count = 0
        return {"image": [0]}, info_for(0)

    def noop_action(self):
        return {"camera": [0, 0], "forward": 0, "attack": 0, "use": 0, "jump": 0}

    def step(self, action):
        self.step_count += 1
        if self.step_count == self.crash_at:
            raise RuntimeError("engine disconnected")
        self.actions.append(deepcopy(action))
        if self.mutate:
            action["camera"][0] = 999
        return ({"image": [self.step_count]}, 0, self.step_count == self.terminate_at,
                self.step_count == self.truncate_at, info_for(self.step_count))


class ProtocolTests(unittest.TestCase):
    def test_round_trip_all_controls(self):
        action = Action("forward_left", -20, 5, True, False, True, 9)
        self.assertEqual(parse_output(action.to_text(), "B2").action, action)
        self.assertEqual(parse_output("effect: progress\n" + action.to_text(), "M").effect, "progress")

    def test_invalid_output_consumes_wait(self):
        for text in ("", "```\n" + Action().to_text() + "\n```", Action().to_text() + "\nexplanation",
                     Action().to_text().replace("pitch=0", "pitch=nan"),
                     Action().to_text().replace("attack=0; use=0", "attack=1; use=1"),
                     Action().to_text().replace("yaw=0", "yaw=181")):
            with self.subTest(text=text):
                parsed = parse_output(text, "B0")
                self.assertFalse(parsed.valid)
                self.assertEqual(parsed.action, Action())

    def test_effect_required_only_for_m(self):
        self.assertFalse(parse_output(Action().to_text(), "M").valid)
        self.assertFalse(parse_output("effect: progress\n" + Action().to_text(), "B2").valid)

    def test_continuous_camera_numbers_round_trip(self):
        for pitch, yaw in (("0.15", "-1.5"), (".125", "+17."), ("1e-7", "-2E-4"),
                           ("180", "-180"), ("0", "90")):
            text = Action().to_text().replace("pitch=0; yaw=0", f"pitch={pitch}; yaw={yaw}")
            with self.subTest(text=text):
                parsed = parse_output(text, "B0")
                self.assertTrue(parsed.valid)
                self.assertEqual((parsed.action.pitch, parsed.action.yaw), (float(pitch), float(yaw)))
                self.assertEqual(parse_output(parsed.action.to_text(), "B0").action, parsed.action)

    def test_invalid_camera_numbers_fail_closed(self):
        for value in ("nan", "inf", "-inf", "1e999", "180.0001", "-181", "True", "1.2.3"):
            with self.subTest(value=value):
                parsed = parse_output(Action().to_text().replace("yaw=0", f"yaw={value}"), "B0")
                self.assertFalse(parsed.valid)
                self.assertEqual(parsed.action, Action())
        for value in (True, "1.5", float("nan"), float("inf"), 181):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Action(pitch=value)

    def test_decimal_camera_totals_reach_the_executor(self):
        env = FakeEnv()
        action = Action(pitch=0.15, yaw=-1.5)
        ActionExecutor(env).execute(parse_output(action.to_text(), "B0").action, [0], 0, 4)
        self.assertEqual(len(env.actions), 4)
        self.assertAlmostEqual(sum(a["camera"][0] for a in env.actions), action.pitch)
        self.assertAlmostEqual(sum(a["camera"][1] for a in env.actions), action.yaw)

    def test_four_steps_camera_total_and_hotbar_pulse(self):
        env = FakeEnv()
        result = ActionExecutor(env).execute(Action(yaw=20, hotbar=2), [0], 0, 600)
        self.assertEqual(result.executed.executed_steps, 4)
        self.assertEqual(sum(a["camera"][1] for a in env.actions), 20)
        self.assertEqual([a["hotbar.2"] for a in env.actions], [1, 0, 0, 0])

    def test_budget_tail_does_not_speed_up_camera(self):
        env = FakeEnv()
        result = ActionExecutor(env).execute(Action(pitch=20), [0], 598, 2)
        self.assertEqual(result.stop_reason, "step_limit")
        self.assertEqual(sum(a["camera"][0] for a in env.actions), 10)
        self.assertEqual([t.step_index for t in result.transitions], [598, 599])

    def test_terminal_and_truncated_stop_immediately(self):
        for kwargs, reason in (({"terminate_at": 2}, "environment_terminated"),
                               ({"truncate_at": 2}, "environment_truncated")):
            env = FakeEnv(**kwargs)
            result = ActionExecutor(env).execute(Action(), [0], 0, 600)
            self.assertEqual(env.step_count, 2)
            self.assertEqual(result.stop_reason, reason)

    def test_success_observer_stops_inside_action(self):
        env = FakeEnv()
        result = ActionExecutor(env).execute(Action(), [0], 0, 600, lambda t: t.step_index == 1)
        self.assertEqual(env.step_count, 2)
        self.assertEqual(result.stop_reason, "success")

    def test_continuous_attack_has_no_hidden_release(self):
        env = FakeEnv()
        executor = ActionExecutor(env)
        executor.execute(Action(attack=True), [0], 0, 8)
        executor.execute(Action(attack=True), [4], 4, 4)
        self.assertEqual([a["attack"] for a in env.actions], [1] * 8)

    def test_mutating_environment_does_not_change_record(self):
        result = ActionExecutor(FakeEnv(mutate=True)).execute(Action(pitch=20), [0], 0, 4)
        self.assertEqual([t.action["camera"][0] for t in result.transitions], [5] * 4)

    def test_exhausted_budget_makes_no_call(self):
        env = FakeEnv()
        with self.assertRaises(ValueError):
            ActionExecutor(env).execute(Action(), [0], 600, 0)
        self.assertEqual(env.step_count, 0)

    def test_primitive_history_padding_and_rolling_window(self):
        history = HistoryBuffer(primitive_history=True)
        history.reset(0)
        for start in range(0, 24, 4):
            value = history.build_input("task", "T16")
            real = list(range(max(0, start - 15), start + 1))
            padding = 16 - len(real)
            self.assertEqual(list(value.images), [0] * padding + real)
            self.assertEqual(value.images, value.frame_steps)
            self.assertEqual(list(value.frame_valid), [False] * padding + [True] * len(real))
            history.append(ExecutedAction(Action(), start, 4), start + 4, range(start + 1, start + 4))

    def test_initial_history_padding(self):
        history = HistoryBuffer()
        history.reset([0])
        value = history.build_input("task", "M")
        self.assertEqual(value.frame_steps, (0, 0, 0))
        self.assertEqual(value.frame_valid, (False, False, True))
        self.assertEqual(value.action_valid, (False, False))

    def test_history_is_finite_and_aligned(self):
        history = HistoryBuffer()
        history.reset([0])
        for k in range(5):
            history.append(ExecutedAction(Action(yaw=5), 4 * k, 4), [4 * k + 4])
        value = history.build_input("task", "B2")
        self.assertEqual(value.frame_steps, (12, 16, 20))
        self.assertEqual([a.start_step for a in value.previous_actions], [12, 16])
        one = history.build_input("task", "B1")
        self.assertEqual(one.frame_steps, (20,))
        self.assertEqual(value.previous_actions, one.previous_actions)

    def test_history_rejects_gaps_and_resets(self):
        history = HistoryBuffer()
        history.reset([0])
        with self.assertRaises(ValueError):
            history.append(ExecutedAction(Action(), 4, 4), [8])
        history.append(ExecutedAction(Action(), 0, 4), [4])
        history.reset([100])
        self.assertEqual(history.build_input("task", "B2").images, ([100], [100], [100]))
        self.assertEqual(history.build_input("task", "B2").action_valid, (False, False))

    def test_policy_contract_has_no_privileged_fields(self):
        self.assertEqual({f.name for f in fields(PolicyInput)}, {
            "task_text", "condition", "images", "frame_steps", "frame_valid", "previous_actions", "action_valid", "window_actions"})

    def test_inventory_is_not_new_collection(self):
        evaluator = CollectionEvaluator("dirt", state(inventory=64))
        self.assertFalse(evaluator.update(state(inventory=64)).success)
        self.assertFalse(evaluator.update(state(mined=4, inventory=64)).success)
        self.assertTrue(evaluator.update(state(mined=4, pickup=4, inventory=68)).success)

    def test_placement_recycling_and_wrong_items_do_not_count(self):
        evaluator = CollectionEvaluator("dirt", state(inventory=64))
        self.assertFalse(evaluator.update(state(mined=4, pickup=4, placed=4, inventory=64)).success)
        evaluator = CollectionEvaluator("oak_log", state(item="oak_log"))
        self.assertFalse(evaluator.update(state(mined=4, pickup=4, inventory=4, item="birch_log")).success)

    def test_counter_regression_is_data_error(self):
        evaluator = CollectionEvaluator("dirt", state())
        evaluator.update(state(mined=2))
        with self.assertRaises(TelemetryError):
            evaluator.update(state(mined=1))

    def test_dig_requires_excavation_before_correct_geometry(self):
        column = TASKS["dig3_fill1"].target_column
        def snapshot(values):
            return state(blocks=dict(zip(column, values)))
        evaluator = DigFillEvaluator(column, snapshot(["dirt"] * 3))
        self.assertFalse(evaluator.update(snapshot(["air", "air", "dirt"])).success)
        evaluator.update(snapshot(["air"] * 3))
        self.assertFalse(evaluator.update(snapshot(["air", "air", "stone"])).success)
        self.assertFalse(evaluator.update(snapshot(["dirt", "air", "dirt"])).success)
        self.assertTrue(evaluator.update(snapshot(["air", "air", "dirt"])).success)

    def test_missing_voxels_are_not_air_or_cached_success(self):
        column = TASKS["dig3_fill1"].target_column
        evaluator = DigFillEvaluator(column, state(blocks=dict.fromkeys(column, "dirt")))
        evaluator.update(state(blocks=dict.fromkeys(column, "air")))
        result = evaluator.update(state())
        self.assertFalse(result.available)
        self.assertFalse(result.success)

    def test_missing_raw_telemetry_fails_closed(self):
        with self.assertRaises(TelemetryError):
            read_telemetry({})
        info = info_for(0)
        info["inventory"] = {0: {"type": "minecraft:dirt", "quantity": 4}}
        self.assertEqual(read_telemetry(info).inventory, {"dirt": 4})
        info["mine_block"] = {"dirt": float("nan")}
        with self.assertRaises(TelemetryError):
            read_telemetry(info)

    def test_sparse_voxels_use_floored_origin_and_known_coverage(self):
        info = {**info_for(0), "player_pos": {"x": -0.1, "y": 100.7, "z": 2.5},
                "effect_control_voxel_bounds": list(VOXEL_BOUNDS),
                "voxels": [{"x": 0, "y": -1, "z": 0, "type": "minecraft:dirt"}]}
        blocks = read_telemetry(info, require_blocks=True).blocks
        self.assertEqual(blocks[(-1, 99, 2)], "dirt")
        self.assertEqual(blocks[(-1, 98, 2)], "air")
        self.assertNotIn((6, 100, 2), blocks)  # Upper bounds are exclusive.
        del info["effect_control_voxel_bounds"]
        with self.assertRaises(TelemetryError):
            read_telemetry(info, require_blocks=True)

    def test_sparse_voxel_response_cannot_silently_exceed_query(self):
        info = {**info_for(0), "player_pos": {"x": 0, "y": 100, "z": 0},
                "effect_control_voxel_bounds": list(VOXEL_BOUNDS),
                "voxels": [{"x": 7, "y": 0, "z": 0, "type": "stone"}]}
        with self.assertRaises(TelemetryError):
            read_telemetry(info, require_blocks=True)
        info["voxels"] = [{"x": 0, "y": 0, "z": 0, "type": "stone"}] * 2
        with self.assertRaises(TelemetryError):
            read_telemetry(info, require_blocks=True)

    def test_runner_budget_and_durable_failure_records(self):
        def frame_writer(image, path):
            path.write_text(str(image))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "episode"
            result = run_episode(FakeEnv(), WaitPolicy(), TASKS["collect_dirt"],
                                 max_steps=6, output=output, frame_writer=frame_writer)
            self.assertEqual((result["steps"], result["decisions"]), (6, 2))
            self.assertEqual(result["status"], "completed")
            self.assertFalse(result["success"])
            self.assertEqual(len((output / "transitions.jsonl").read_text().splitlines()), 6)
            self.assertEqual(len(list((output / "frames").iterdir())), 7)
            with self.assertRaises(FileExistsError):
                run_episode(FakeEnv(), WaitPolicy(), TASKS["collect_dirt"], output=output,
                            frame_writer=frame_writer)

    def test_engine_fault_is_not_game_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "crash"
            result = run_episode(FakeEnv(crash_at=2), WaitPolicy(), TASKS["collect_dirt"],
                                 output=output, frame_writer=lambda im, path: path.write_text(str(im)))
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertIsNone(result["success"])
            self.assertEqual(result["steps"], 1)
            self.assertTrue((output / "decisions.jsonl").exists())
            self.assertEqual(json.loads((output / "result.json").read_text())["status"], "infrastructure_error")

    def test_full_episode_budget_is_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            env = FakeEnv()
            result = run_episode(env, WaitPolicy(), TASKS["collect_dirt"],
                                 max_steps=600, output=Path(folder) / "full-budget",
                                 frame_writer=lambda im, path: None)
            self.assertEqual((result["steps"], result["decisions"], env.step_count), (600, 150, 600))
            self.assertEqual(result["stop_reason"], "step_limit")

    def test_initialization_fault_retains_diagnostic_telemetry(self):
        class BadSpawnEnv(FakeEnv):
            info = {"player_pos": {"y": 88}, "pov": "not_json_image_data"}
            def reset(self):
                raise RuntimeError("Spawn verification failed")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "bad-spawn"
            result = run_episode(BadSpawnEnv(), WaitPolicy(), TASKS["collect_dirt"],
                                 output=output, frame_writer=lambda im, path: None)
            diagnostic = json.loads((output / "failed_initialization_telemetry.json").read_text())
            self.assertEqual(diagnostic, {"player_pos": {"y": 88}})
            self.assertEqual(result["steps"], 0)
            self.assertIsNone(result["success"])

    def test_malformed_model_output_consumes_budget_without_retry(self):
        class InvalidPolicy:
            def predict(self, value):
                return "I will mine some dirt now."
        with tempfile.TemporaryDirectory() as folder:
            env = FakeEnv()
            result = run_episode(env, InvalidPolicy(), TASKS["collect_dirt"],
                                 max_steps=5, output=Path(folder) / "invalid",
                                 frame_writer=lambda im, path: None)
            self.assertEqual((result["steps"], result["decisions"], result["invalid_outputs"]), (5, 2, 2))
            self.assertTrue(all(a["attack"] == a["forward"] == 0 for a in env.actions))


if __name__ == "__main__":
    unittest.main()
