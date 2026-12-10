"""End-to-end synthetic fixtures for portable storage and configurable loading."""

from dataclasses import asdict
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
import unittest

from experiments.effect_control.actions import parse_output
from experiments.effect_control.preprocessing.actions import noop, project_controls, GroupingConfig
from experiments.effect_control.preprocessing.bundle import build_bundle, read_json, sha256, validate_bundle
from experiments.effect_control.preprocessing.dataset import TrajectoryDataset, ViewConfig, decode_rgb, write_annotation_run
from experiments.effect_control.tests.test_preprocessing import raw_row


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class TrajectoryDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        pixels = b"".join(bytes([i*10,20,30])*16*16 for i in range(16))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "16x16", "-r", "20", "-i", "-", "-c:v", "ffv1", "-threads", "1",
            str(self.root / "video.mkv")], input=pixels, check=True)
        self.raw = [raw_row(i) for i in range(16)]
        self.raw[3]["keyboard"]["keys"] = ["key.keyboard.left.control", "key.keyboard.q"]
        self.raw[3]["mouse"]["dx"] = 1.37
        self.source = {"id": "source-a", "format": "vpt", "episode": "original-episode",
                       "split_group": "original-session", "split": "train",
                       "video": "video.mkv", "actions": "raw.jsonl"}
        self.spec = {"tasks": [{"task_id": "wood", "description": "Collect {count} additional logs."}],
                     "sources": [self.source],
                     "segments": [{"segment_id": "clip-a", "recording_id": "source-a", "task_id": "wood",
                                   "task_parameters": {"count": 4}, "start_step": 1, "end_step_exclusive": 14,
                                   "review_status": "accepted"}]}
        self.output = self.root / "dataset"

    def tearDown(self):
        self.temp.cleanup()

    def build(self):
        (self.root / "raw.jsonl").write_text("".join(json.dumps(row)+"\n" for row in self.raw))
        manifest = self.root / "build.json"
        manifest.write_text(json.dumps(self.spec))
        return build_bundle(manifest, self.output)

    def native_source(self, *, timing):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy needed for native MineStudio fixtures")
        actions = {key: np.array([noop()[key]]*16) for key in noop() if key not in ("ESC", "swapHands", "pickItem")}
        actions["attack"][:] = 1
        metadata = [{"isGuiOpen": False, "inventory": [{"type": "secret_inventory", "quantity": np.int32(i)}],
                     "events": {"minecraft.mine_block:minecraft.oak_log": np.int64(i == 3)}} for i in range(16)]
        (self.root / "actions.pkl").write_bytes(pickle.dumps(actions))
        (self.root / "metadata.pkl").write_bytes(pickle.dumps(metadata))
        self.source.update(format="minestudio_chunks", chunks=[{"start_frame": 0, "video": "video.mkv",
            "actions": "actions.pkl", "metadata": "metadata.pkl"}])
        if timing:
            mapping = [{"frame_index": i, "tick": 100+i+(i >= 6), "server_tick": 100+i+(i >= 6)} for i in range(16)]
            (self.root / "timing.json").write_text(json.dumps(mapping))
            self.source.update(timing_map="timing.json", timing_verified=True, timing_evidence="synthetic gap fixture")

    def test_roundtrip_preserves_native_actions_metadata_and_original_files(self):
        report = self.build()
        data = validate_bundle(self.output)
        rows = data["steps"]["source-a"]
        self.assertEqual(report["steps"], 16)
        self.assertEqual(rows[3]["metadata"]["inventory"], self.raw[3]["inventory"])
        self.assertEqual(rows[3]["action"]["sprint"], 1)
        self.assertEqual(rows[3]["action"]["drop"], 1)
        self.assertAlmostEqual(rows[3]["action"]["camera"][1], 1.37*.15)
        original = next(p for p in data["recordings"]["source-a"]["original_files"] if p.endswith("raw.jsonl"))
        self.assertEqual(sha256(self.output / original), sha256(self.root / "raw.jsonl"))
        self.assertIsNone(rows[15]["timing"]["action_duration_ticks"])
        self.assertEqual(rows[14]["timing"]["action_duration_ticks"], 1)

    def test_training_view_alignment_and_no_telemetry_or_future_input(self):
        self.build()
        dataset = TrajectoryDataset(self.output)
        self.assertEqual(len(dataset), 11)
        sample = dataset[0]
        self.assertEqual(sample["input"]["task_text"], "Collect 4 additional logs.")
        self.assertEqual([i["index"] for i in sample["input"]["images"]], [1,2,3])
        self.assertEqual([a["start_tick"] for a in sample["input"]["previous_actions"]], [1,2])
        self.assertEqual(sample["target"]["action"]["drop"], 1)
        self.assertTrue(all(a["action"]["drop"] == 0 for a in sample["input"]["previous_actions"]))
        serialized = json.dumps(sample)
        self.assertNotIn("secret_inventory", serialized)
        self.assertNotIn("secret_stat", serialized)
        self.assertNotIn("task_progress", sample["input"])
        self.assertIsNone(sample["target"]["reasoning"])
        self.assertFalse(sample["target"]["loss_mask"]["effect_label"])
        # Returned objects cannot mutate the backing recording.
        sample["target"]["action"]["drop"] = 0
        self.assertEqual(dataset[0]["target"]["action"]["drop"], 1)

    def test_plain_task_and_minimal_segment_load_without_planning_fields(self):
        self.spec["tasks"][0]["description"] = "Collect 4 additional logs."
        del self.spec["segments"][0]["task_parameters"]
        self.build()
        dataset = TrajectoryDataset(self.output)
        self.assertEqual(len(dataset), 11)
        self.assertEqual(dataset[0]["input"]["task_text"], "Collect 4 additional logs.")
        self.assertEqual(set(dataset.data["tasks"]["wood"]), {"task_id", "description"})
        self.assertNotIn("revision", dataset.data["recordings"]["source-a"])
        self.assertNotIn("unresolved", dataset.data["manifest"])
        self.assertIsNone(dataset[0]["target"]["reasoning"])

    def test_configurable_history_and_stride_do_not_group_or_quantize_actions(self):
        self.build()
        dataset = TrajectoryDataset(self.output, ViewConfig(frame_offsets=(-4,0), previous_action_count=1, decision_stride=2))
        self.assertEqual(dataset[0]["source"]["step_id"], 5)
        self.assertEqual([r["index"] for r in dataset[0]["input"]["images"]], [1,5])
        self.assertEqual(dataset[0]["target"]["duration_ticks"], 1)
        self.assertEqual(len(dataset[0]["input"]["previous_actions"]), 1)
        self.assertEqual(len(TrajectoryDataset(self.output, split="validation")), 0)

    def test_rgb_decode_and_portability(self):
        self.build()
        moved = self.root / "relocated"
        self.output.rename(moved)
        dataset = TrajectoryDataset(moved)
        frame = dataset[0]["input"]["images"][-1]
        rgb = decode_rgb(moved, frame, (8,8))
        self.assertEqual(len(rgb), 8*8*3)
        self.assertEqual(list(rgb[:3]), [30,20,30])
        self.assertFalse(Path(frame["video"]).is_absolute())

    def test_unknown_minestudio_timing_is_retained_but_not_used_for_training(self):
        self.native_source(timing=False)
        self.build()
        data = validate_bundle(self.output)
        row = data["steps"]["source-a"][3]
        self.assertEqual(row["metadata"]["events"]["minecraft.mine_block:minecraft.oak_log"], 1)
        self.assertNotIn("ESC", row["action"])
        self.assertIsNone(row["timing"]["source_tick"])
        self.assertIsNone(row["timing"]["action_duration_ticks"])
        dataset = TrajectoryDataset(self.output)
        self.assertEqual(len(dataset), 0)
        self.assertEqual(dataset.rejections["unknown_original_timing"], 13)

    def test_verified_idle_gap_never_becomes_held_action_or_stitched_history(self):
        self.native_source(timing=True)
        self.build()
        data = validate_bundle(self.output)
        rows = data["steps"]["source-a"]
        self.assertIsNone(rows[5]["timing"]["action_duration_ticks"])
        self.assertIn("source_tick_discontinuity", rows[6]["validity"]["gap_reasons"])
        dataset = TrajectoryDataset(self.output)
        steps = [dataset[i]["source"]["step_id"] for i in range(len(dataset))]
        self.assertNotIn(5, steps)
        self.assertNotIn(6, steps)
        self.assertNotIn(7, steps)
        self.assertIn(8, steps)

    def test_gui_steps_remain_in_storage_but_default_view_excludes_them(self):
        self.raw[7]["isGuiOpen"] = True
        self.build()
        self.assertTrue(validate_bundle(self.output)["steps"]["source-a"][7]["metadata"]["isGuiOpen"])
        dataset = TrajectoryDataset(self.output)
        self.assertTrue({7,8,9}.isdisjoint({s[1] for s in dataset.index}))
        self.assertEqual(len(TrajectoryDataset(self.output, ViewConfig(exclude_gui=False))), 11)

    def test_same_frames_under_different_tasks_have_different_teacher_contexts(self):
        self.spec["tasks"].append({"task_id": "move", "version": "1", "description": "Move toward a tree."})
        original = self.spec["segments"][0]
        self.spec["segments"].append({**original, "segment_id": "other-task", "task_id": "move"})
        self.spec["segments"].append({**original, "segment_id": "not-reviewed", "review_status": "unreviewed"})
        self.build()
        dataset = TrajectoryDataset(self.output)
        samples = [sample for sample in dataset if sample["source"]["step_id"] == 3]
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["input"]["images"], samples[1]["input"]["images"])
        self.assertNotEqual(samples[0]["context_id"], samples[1]["context_id"])

    def test_group_split_leakage_fails_atomically(self):
        other = {**self.source, "id": "copy", "split": "validation"}
        self.spec["sources"].append(other)
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            self.build()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".dataset-*")))

    def test_missing_task_parameters_and_unknown_task_fail(self):
        del self.spec["segments"][0]["task_parameters"]["count"]
        with self.assertRaisesRegex(ValueError, "Missing task parameter"):
            self.build()
        self.spec["segments"][0]["task_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "unknown task"):
            self.build()

    def test_checksums_and_no_overwrite(self):
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        manifest = read_json(self.output / "manifest.json")
        source = read_json(self.output / manifest["recordings"][0]["source_file"])
        with (self.output / source["steps"]).open("a") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            validate_bundle(self.output)

    def test_annotations_bind_context_and_keep_progress_out_of_model_input(self):
        self.build()
        dataset = TrajectoryDataset(self.output)
        sample = dataset[0]
        config = {"dataset_id": dataset.data["manifest"]["dataset_id"], "teacher_model": "synthetic-test-only",
                  "prompt_template": "Describe the observed effect using only the provided history.",
                  "view": asdict(dataset.view)}
        label = {"example_id": sample["id"], "context_id": sample["context_id"], "review_status": "accepted",
                 "reasoning": "Synthetic fixture label.", "action_description": "breaking block",
                 "task_progress": {"collected": 99}}
        write_annotation_run(self.output, "fixture", config, [label])
        annotated = TrajectoryDataset(self.output, annotation_run="fixture")[0]
        self.assertEqual(annotated["target"]["reasoning"], label["reasoning"])
        self.assertTrue(annotated["target"]["loss_mask"]["reasoning"])
        self.assertNotIn("collected", json.dumps(annotated))
        self.assertIsNone(annotated["target"]["effect_label"])
        # Labels can't silently follow a change in history or image resolution.
        with self.assertRaisesRegex(ValueError, "dataset/view"):
            TrajectoryDataset(self.output, ViewConfig(image_size=(8,8)), annotation_run="fixture")
        with self.assertRaisesRegex(ValueError, "different context"):
            write_annotation_run(self.output, "wrong", config, [{**label, "context_id": "wrong"}])
        with self.assertRaises(FileExistsError):
            write_annotation_run(self.output, "fixture", config, [label])
        write_annotation_run(self.output, "pending", config, [{**label, "review_status": "unreviewed"}])
        pending = TrajectoryDataset(self.output, annotation_run="pending")[0]
        self.assertIsNone(pending["target"]["reasoning"])
        self.assertEqual(pending["annotation_status"], "unreviewed")

    def test_native_actions_can_still_project_through_existing_evaluation_parser(self):
        for row in self.raw:
            row["keyboard"]["keys"] = ["key.keyboard.w"]
            row["mouse"]["dx"] = 5/.15
            row["mouse"]["dy"] = 1.25/.15
            row["hotbar"] = 2
        self.build()
        rows = validate_bundle(self.output)["steps"]["source-a"]
        projected = project_controls([rows[i]["action"] for i in range(4)], GroupingConfig(0,0))
        self.assertTrue(projected["accepted"])
        action = parse_output(projected["action_text"], "B2")
        self.assertTrue(action.valid)
        self.assertEqual((action.action.move, action.action.pitch, action.action.yaw, action.action.hotbar),
                         ("forward", 5, 20, 3))


if __name__ == "__main__":
    unittest.main()
