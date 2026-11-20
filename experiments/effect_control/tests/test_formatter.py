"""Check supervision boundaries, lossless action formatting, and a real decode."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from experiments.effect_control.actions import parse_output
from experiments.effect_control.preprocessing.actions import noop
from experiments.effect_control.preprocessing.bundle import build_bundle
from experiments.effect_control.preprocessing.dataset import TrajectoryDataset
from experiments.effect_control.preprocessing.formatter import (
    action_text, format_example, format_input, load_config, load_images,
)
from experiments.effect_control.tests.test_preprocessing import raw_row


def sample_fixture():
    return {
        "id": "fixture:10", "context_id": "fixture-context",
        "input": {
            "task_text": "Collect logs.",
            "images": [{"video": "source.mp4", "index": i} for i in range(3)],
            "frame_ticks": [8, 9, 10], "frame_valid": [True] * 3,
            "previous_actions": [
                {"action": {**noop(), "forward": 1, "camera": [0.15, 1.5]},
                 "start_tick": tick, "duration_ticks": 1} for tick in (8, 9)
            ],
            "action_valid": [True, True],
        },
        "target": {"action": {**noop(), "attack": 1, "camera": [0.15, 1.5]},
                   "duration_ticks": 1, "loss_mask": {"action": True}},
        "source": {"recording_id": "audit-only-recording"},
    }


class FormatterTests(unittest.TestCase):
    def test_target_is_separate_history_is_exact_and_source_does_not_leak(self):
        sample = sample_fixture()
        sample["input"]["inventory"] = "hidden-inventory"
        sample["target"]["reasoning"] = "teacher-answer"
        original = deepcopy(sample)
        result = format_example(sample)
        prompt = json.dumps(result["messages"])
        for secret in ("hidden-inventory", "audit-only-recording", "teacher-answer", result["target_text"]):
            self.assertNotIn(secret, prompt)
        self.assertIn("pitch=0.15; yaw=1.5", prompt)
        action = parse_output(result["target_text"], "B0").action
        self.assertEqual((action.pitch, action.yaw, action.attack), (0.15, 1.5, True))
        self.assertEqual(result["duration_ticks"], 1)
        self.assertEqual(sample, original)
        sample["target"]["action"] = noop()
        self.assertEqual(format_example(sample)["messages"], result["messages"])
        result["images"][0]["index"] = 99
        self.assertEqual(sample["input"]["images"][0]["index"], 0)

    def test_input_formatter_needs_no_target_and_orders_image_labels(self):
        sample = sample_fixture()
        self.assertEqual(format_input(sample["input"])["messages"], format_example(sample)["messages"])
        blocks = format_example(sample)["messages"][1]["content"]
        self.assertEqual([b["type"] for b in blocks], ["text", "image"] * 3 + ["text"])
        self.assertIn("tick 10 (+0 ticks", blocks[4]["text"])

    def test_fractional_camera_deltas_reach_the_executor_parser_unchanged(self):
        for camera in ([0.15, 1.5], [-0.123456789, 3.141592653589793], [2.5, 100]):
            native = {**noop(), "camera": camera, "hotbar.4": 1}
            parsed = parse_output(action_text(native), "B0")
            self.assertTrue(parsed.valid)
            self.assertEqual([parsed.action.pitch, parsed.action.yaw], camera)
            self.assertEqual(parsed.action.hotbar, 4)

    def test_unrepresentable_controls_are_rejected_without_silently_dropping_them(self):
        for controls in ({"sprint": 1}, {"forward": 1, "back": 1},
                         {"attack": 1, "use": 1}, {"hotbar.1": 1, "hotbar.2": 1}):
            native = {**noop(), **controls}
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                action_text(native)

    def test_malformed_native_actions_still_fail(self):
        for native in ({"attack": 1}, {**noop(), "attack": 2},
                       {**noop(), "camera": [float("nan"), 0]},
                       {**noop(), "camera": [0, float("inf")]}, {**noop(), "made_up_button": 1}):
            with self.subTest(native=native), self.assertRaises(ValueError):
                action_text(native)
        self.assertTrue(parse_output(action_text(noop()), "B0").valid)

    def test_padding_is_not_presented_as_observed_history(self):
        sample = sample_fixture()
        sample["input"]["frame_valid"] = [False, False, True]
        sample["input"]["action_valid"] = [False, False]
        result = format_example(sample)
        self.assertEqual(result["images"], [sample["input"]["images"][-1]])
        self.assertIn("No previous actions supplied", json.dumps(result["messages"]))

    def test_invalid_timing_masks_or_supervision_fail(self):
        for modify in (
            lambda s: s["target"].update(duration_ticks=4),
            lambda s: s["target"]["loss_mask"].update(action=False),
            lambda s: s["input"].update(frame_valid=[True]),
            lambda s: s["input"].update(frame_ticks=[8, 10, 9]),
            lambda s: s["input"]["previous_actions"][0].update(start_tick=10),
            lambda s: s["input"]["previous_actions"][0].update(duration_ticks=4),
        ):
            sample = sample_fixture()
            modify(sample)
            with self.assertRaises(ValueError):
                format_example(sample)

    def test_prompt_config_resolves_relative_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "system.txt").write_text("Custom system.")
            (root / "user.txt").write_text("Goal: $task\n$history\n$action_contract")
            (root / "config.json").write_text(json.dumps({
                "system_prompt_file": "system.txt", "user_prompt_file": "user.txt",
                "image_size": [32, 16],
            }))
            result = format_example(sample_fixture(), load_config(root / "config.json"))
            self.assertEqual(result["image_size"], [32, 16])
            self.assertIn("Custom system.", json.dumps(result["messages"]))
            self.assertIn("Goal: Collect logs.", json.dumps(result["messages"]))
        with self.assertRaises(ValueError):
            replace(load_config(), user_template="$task only")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_synthetic_bundle_through_formatter_decode_and_preview(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow required for model images")
        from experiments.effect_control.examples.format_training_sample import write_preview
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pixels = b"".join(bytes([i * 30, 20, 40]) * 16 * 16 for i in range(6))
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "16x16", "-r", "20", "-i", "-", "-c:v", "ffv1", "-threads", "1",
                str(root / "video.mkv")], input=pixels, check=True)
            (root / "raw.jsonl").write_text("".join(json.dumps(raw_row(i)) + "\n" for i in range(6)))
            spec = {
                "tasks": [{"task_id": "wood", "description": "Collect logs."}],
                "sources": [{"id": "fixture", "format": "vpt", "episode": "fixture",
                             "split_group": "fixture", "split": "train",
                             "video": "video.mkv", "actions": "raw.jsonl"}],
                "segments": [{"segment_id": "clip", "recording_id": "fixture", "task_id": "wood",
                              "start_step": 0, "end_step_exclusive": 5, "review_status": "accepted"}],
            }
            (root / "build.json").write_text(json.dumps(spec))
            build_bundle(root / "build.json", root / "dataset")
            dataset = TrajectoryDataset(root / "dataset")
            sample = dataset[0]
            formatted = format_example(sample, replace(load_config(), image_size=(16, 16)))
            images = load_images(dataset.root, formatted)
            self.assertEqual([im.getpixel((0, 0)) for im in images], [(0, 20, 40), (30, 20, 40), (60, 20, 40)])
            parsed = parse_output(formatted["target_text"], "B0")
            self.assertTrue(parsed.valid)
            self.assertEqual([parsed.action.pitch, parsed.action.yaw], sample["target"]["action"]["camera"])
            write_preview(sample, formatted, images, root / "preview")
            self.assertEqual((root / "preview/preview.html").read_text().count("data:image/png;base64,"), 3)
            self.assertEqual(json.loads((root / "preview/formatted.json").read_text()), formatted)


if __name__ == "__main__":
    unittest.main()
