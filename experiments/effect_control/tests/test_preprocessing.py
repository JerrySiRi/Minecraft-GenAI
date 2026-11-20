from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
import tempfile
import unittest

from experiments.effect_control.actions import parse_output, step_action
from experiments.effect_control.contracts import Action
from experiments.effect_control.policies.qwen_policy import prompt_for
from experiments.effect_control.preprocessing.actions import GroupingConfig, noop, project_controls
from experiments.effect_control.preprocessing.pipeline import convert_manifest, convert_window, to_policy_input
from experiments.effect_control.preprocessing.sources import Tick, load_source, read_chunk, vpt_ticks


SOURCE = {"id": "test", "episode": "recording", "split_group": "session", "split": "train", "format": "vpt"}


def trajectory(length=24):
    return [Tick(i,i,i,1000+i*50,{**noop(),"attack":1},False,"fixture.mkv",i) for i in range(length)]


def window(start=0, end=24):
    return {"id":"clip", "task_text":"Collect logs.", "start_frame":start, "end_frame_exclusive":end}


def raw_row(index):
    return {"tick":index, "serverTick":index, "milli":1000+index*50, "isGuiOpen":False,
            "hotbar":0, "keyboard":{"keys":[]},
            "mouse":{"dx":0.,"dy":0.,"buttons":[0],"newButtons":[]},
            "inventory":[{"type":"secret_inventory","quantity":999}], "stats":{"secret_stat":999}}


class ProjectionTests(unittest.TestCase):
    def test_exact_executor_roundtrip_and_hotbar_pulse(self):
        action = Action("forward_left",5,-20,True,False,True,3)
        rows = [step_action(action,noop(),i) for i in range(4)]
        result = project_controls(rows,GroupingConfig(0,0))
        self.assertTrue(result["accepted"])
        self.assertEqual(parse_output(result["action_text"],"B2").action, action)
        self.assertEqual(result["quality"]["kind"],"exact_controls")

    def test_camera_endpoint_alone_cannot_establish_equivalence(self):
        rows = [noop() for _ in range(4)]
        rows[0]["camera"][1] = 5
        rejected = project_controls(rows)
        self.assertFalse(rejected["accepted"])
        self.assertEqual(rejected["quality"]["camera_final_error_degrees"],[0.,0.])
        self.assertEqual(rejected["quality"]["camera_path_error_degrees"],3.75)
        accepted = project_controls(rows,GroupingConfig(4,0))
        self.assertEqual(accepted["quality"]["kind"],"approximate_controls")

    def test_only_three_of_four_joint_movements_can_be_approximated(self):
        rows = [{**noop(),"forward":1} for _ in range(4)]
        rows[3]["forward"] = 0
        self.assertTrue(project_controls(rows)["accepted"])
        self.assertFalse(project_controls(rows,GroupingConfig(2.5,0))["accepted"])
        rows[2]["forward"] = 0
        self.assertFalse(project_controls(rows)["accepted"])

    def test_interactions_hotbar_and_unsupported_controls_are_not_majority_voted(self):
        for key in ("attack","use","jump","hotbar.2","sprint","drop","ESC","swapHands","pickItem"):
            rows = [noop() for _ in range(4)]
            rows[2][key] = 1
            with self.subTest(key=key):
                self.assertFalse(project_controls(rows)["accepted"])

    def test_bad_controls_and_invalid_tolerance_fail(self):
        rows = [noop() for _ in range(4)]
        rows[0]["camera"] = [float("nan"),0]
        with self.assertRaises(ValueError): project_controls(rows)
        with self.assertRaises(ValueError): GroupingConfig(float("inf"),0)
        self.assertFalse(project_controls([noop()]*3)["accepted"])


class SamplingTests(unittest.TestCase):
    def test_boundaries_history_target_and_whitelisted_prompt(self):
        samples, _ = convert_window(trajectory(),SOURCE,window())
        first = samples[0]
        self.assertEqual(first["input"]["frame_steps"],[0,4,8])
        self.assertEqual(first["timing"]["target_start_tick"],8)
        self.assertEqual(first["audit"]["target_group"]["source_frames"],[8,9,10,11])
        self.assertEqual([g["start_step"] for g in first["input"]["previous_actions"]],[0,4])
        self.assertFalse(first["target"]["loss_mask"]["effect"])
        value = to_policy_input(first,lambda path:path)
        prompt = prompt_for(value)
        self.assertNotIn("original_controls",prompt)
        self.assertNotIn("split_group",prompt)
        self.assertEqual(len(to_policy_input(first,lambda path:path,condition="B1").images),1)
        self.assertEqual(len(value.images),3)

    def test_padding_only_at_explicit_true_episode_start(self):
        samples,_ = convert_window(trajectory(),SOURCE,window(),episode_start_tick=0)
        self.assertEqual(samples[0]["input"]["frame_valid"],[False,False,True])
        self.assertEqual(samples[1]["input"]["action_valid"],[False,True])
        cropped,_ = convert_window(trajectory(),SOURCE,window(4,24),episode_start_tick=0)
        self.assertEqual(cropped[0]["input"]["frame_steps"],[0,4,8])
        self.assertEqual(cropped[0]["timing"]["frame_ticks"],[4,8,12])
        self.assertTrue(all(cropped[0]["input"]["frame_valid"]))

    def test_rejected_group_breaks_history_without_stitching(self):
        rows = trajectory(32)
        rows[9] = replace(rows[9],action={**noop(),"inventory":1})
        samples,_ = convert_window(rows,SOURCE,window(0,32))
        starts = [s["timing"]["target_start_tick"] for s in samples]
        self.assertNotIn(8,starts); self.assertNotIn(12,starts); self.assertNotIn(16,starts)
        self.assertIn(20,starts)

    def test_missing_tick_menu_and_server_discontinuity_are_rejected(self):
        rows = trajectory(32)
        missing = [r for r in rows if r.tick != 9]
        samples,report = convert_window(missing,SOURCE,window(0,32))
        self.assertIn("missing_tick_or_partial_window_tail",report["rejection_reason_counts"])
        self.assertNotIn(16,[s["timing"]["target_start_tick"] for s in samples])
        rows[10] = replace(rows[10],gui_open=True)
        _,report = convert_window(rows,SOURCE,window(0,32))
        self.assertIn("menu_open",report["rejection_reason_counts"])
        # Each group is internally contiguous; the join is not.
        rows = [replace(r,server_tick=r.tick+(4 if r.tick>=8 else 0)) for r in trajectory(32)]
        samples,_ = convert_window(rows,SOURCE,window(0,32))
        self.assertNotIn(8,[s["timing"]["target_start_tick"] for s in samples])
        self.assertIn(16,[s["timing"]["target_start_tick"] for s in samples])

    def test_partial_tail_never_becomes_shorter_decision(self):
        samples,report = convert_window(trajectory(15),SOURCE,window(0,15))
        self.assertEqual([s["timing"]["target_start_tick"] for s in samples],[8])
        self.assertEqual(report["rejected_action_groups"][-1]["start_tick"],12)

    def test_vpt_stuck_attack_camera_and_hotbar_conversion(self):
        rows = [raw_row(i) for i in range(4)]
        rows[0]["mouse"]["newButtons"] = [0]
        rows[2]["mouse"]["newButtons"] = [0]
        rows[2]["mouse"]["dx"] = 1
        rows[2]["mouse"]["dy"] = -2
        rows[2]["hotbar"] = rows[3]["hotbar"] = 8
        ticks = vpt_ticks(rows,"unused.mp4")
        self.assertEqual([r.action["attack"] for r in ticks],[0,0,1,1])
        self.assertEqual(ticks[2].action["camera"],[-.3,.15])
        self.assertEqual([r.action["hotbar.9"] for r in ticks],[0,0,1,0])
        self.assertNotIn("inventory",ticks[0].__dict__)  # No telemetry passthrough.

    def test_missing_minestudio_timing_and_unsafe_pickle_fail_closed(self):
        spec = {**SOURCE,"format":"minestudio_chunks"}
        with self.assertRaisesRegex(ValueError,"verified timing"): load_source(spec,Path("."))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"unsafe.pkl"; path.write_bytes(pickle.dumps(Path("anything")))
            with self.assertRaises(pickle.UnpicklingError): read_chunk(path)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required for RGB export integration")
class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        pixels = b"".join(bytes([i*10,20,30])*16*16 for i in range(12))
        subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","16x16","-r","20",
            "-i","-","-c:v","ffv1","-threads","1",str(self.root/"video.mkv")],input=pixels,check=True)
        (self.root/"actions.jsonl").write_text("".join(json.dumps(raw_row(i))+"\n" for i in range(12)))
        self.spec = {**SOURCE,"video":"video.mkv","actions":"actions.jsonl","windows":[window(0,12)]}

    def tearDown(self): self.temp.cleanup()

    def test_real_rgb_files_match_the_three_input_boundaries(self):
        manifest = self.root/"manifest.json"; manifest.write_text(json.dumps({"sources":[self.spec]}))
        out = self.root/"dataset"
        report = convert_manifest(manifest,out)
        self.assertEqual(report["samples"],1)
        sample = json.loads((out/"samples.jsonl").read_text())
        self.assertEqual(sample["input"]["frame_steps"],[0,4,8])
        for image,index in zip(sample["input"]["images"],(0,4,8)):
            path = out/image["path"]
            self.assertEqual(struct.unpack(">II",path.read_bytes()[16:24]),(448,252))
            rgb = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-f","rawvideo","-pix_fmt","rgb24","-threads","1","-"])
            self.assertEqual(list(rgb[:3]),[index*10,20,30])
        self.assertNotIn("secret_inventory",(out/"samples.jsonl").read_text())
        with self.assertRaises(FileExistsError): convert_manifest(manifest,out)

    def test_split_leakage_fails_before_export(self):
        other = {**self.spec,"id":"other","split":"validation"}
        path = self.root/"manifest.json"; path.write_text(json.dumps({"sources":[self.spec,other]}))
        with self.assertRaisesRegex(ValueError,"multiple splits"): convert_manifest(path,self.root/"out")
        self.assertFalse((self.root/"out").exists())

    def test_minestudio_native_chunk_adapter_exports_same_boundaries(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for MineStudio arrays")
        actions = {key: np.array([row.action[key] for row in trajectory(12)]) for key in noop() if key not in ("ESC","swapHands","pickItem")}
        (self.root/"native.pkl").write_bytes(pickle.dumps(actions))
        (self.root/"metadata.pkl").write_bytes(pickle.dumps([{"isGuiOpen":False,"inventory":"DO_NOT_TRAIN_ON_THIS"}]*12))
        (self.root/"timing.json").write_text(json.dumps([{"frame_index":i,"tick":i,"server_tick":i,"wall_time_ms":1000+50*i} for i in range(12)]))
        spec = {**SOURCE,"format":"minestudio_chunks","timing_verified":True,"timing_evidence":"synthetic_fixture",
                "timing_map":"timing.json","chunks":[{"start_frame":0,"video":"video.mkv","actions":"native.pkl","metadata":"metadata.pkl"}],"windows":[window(0,12)]}
        manifest = self.root/"manifest.json"; manifest.write_text(json.dumps({"sources":[spec]}))
        report = convert_manifest(manifest,self.root/"out")
        self.assertEqual(report["samples"],1)
        serialized = (self.root/"out/samples.jsonl").read_text()
        self.assertNotIn("DO_NOT_TRAIN_ON_THIS",serialized)
        self.assertEqual(json.loads(serialized)["input"]["frame_steps"],[0,4,8])


if __name__ == "__main__":
    unittest.main()
