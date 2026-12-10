"""Evaluate one frozen GameScaling policy on an archived MCU scene."""

import argparse
import base64
from collections import Counter, deque
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .mcu_pilot import ENGINE_SHA, snapshot, utc_now
from .mcu_subset import select_and_restore
from .mcu_subset_protocol import CONFIG_DIR, MAX_STEPS, VERSION, DeathTracker, EventScorer, seed_for


MODEL = "gamescaling-2b-s1"
REVISION = "bac02003713b7f800e03780404108f7d1b72472b"
TICKS = 4
PACKET = re.compile(r"<\|action_start\|>\s*-?\d+\s+-?\d+\s+-?\d+\s*(?:;[^;<>]*){6}<\|action_end\|>\s*")
NOOP = "<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>"


class Policy:
    def __init__(self, seed, instruction):
        from action_mapping import GuiActionTokenizer

        self.seed = seed
        self.instruction = instruction
        self.frames = deque(maxlen=3)
        self.history = deque(maxlen=2)
        self.codec = GuiActionTokenizer(yaw_scale=.192, pitch_scale=.108, resample_substeps=True)
        self.process = subprocess.Popen(
            [sys.executable, "-u", os.environ["GAME_SCALING_INFERENCE"], "s1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            env={**os.environ, "PYTHONPATH": os.environ["GAME_SCALING_HF5"] + ":" + os.environ.get("PYTHONPATH", "")},
        )

    def predict(self, rgb, step):
        import cv2
        import numpy as np
        from PIL import Image

        frame = BytesIO()
        Image.fromarray(cv2.resize(rgb, (448, 252), interpolation=cv2.INTER_LINEAR)).save(frame, "JPEG", quality=90)
        self.frames.append(base64.b64encode(frame.getvalue()).decode("ascii"))
        req = {"frames": list(self.frames), "actions": list(self.history),
               "task": self.instruction, "seed": self.seed + step}
        self.process.stdin.write(json.dumps(req) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"GameScaling subprocess ended ({self.process.poll()})")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError(out["error"])
        generation = re.sub(r"^<think>\s*</think>\s*", "", out["generation"].strip(), count=1)
        valid = PACKET.fullmatch(generation) is not None
        action_packet = generation if valid else NOOP
        actions = self.codec.decode(action_packet)
        if len(actions) != TICKS or any(not np.isfinite(a["camera"]).all() for a in actions):
            raise RuntimeError("Upstream decoder did not yield four finite native steps")
        self.history.append(action_packet)
        return actions, {"valid": valid, "generation": out["generation"],
                         "completion_tokens": out["completion_tokens"]}

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def run(args):
    import cv2
    import numpy as np
    import yaml
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import CameraConfig
    from ..evaluation.runner import EpisodeRecorder
    from ..runtime import prepare_runtime, runtime_root

    start = time.monotonic()
    row = json.loads(args.scene_file.read_text())
    scene_id, task = row["scene_id"], row["task"]
    seed = seed_for("policy", task, row["index"], MODEL)
    config = yaml.safe_load((CONFIG_DIR / (task + ".yaml")).read_text())
    instruction = config["text"].strip()
    if not all((args.scene_dir / filename).is_file() for filename in ("scene.json", "base-world.zip")):
        raise RuntimeError(f"Missing archived snapshot {scene_id}")
    prepare_runtime()
    engine = runtime_root() / "engine/build/libs/mcprec-6.13.jar"
    if hashlib.sha256(engine.read_bytes()).hexdigest() != ENGINE_SHA:
        raise RuntimeError("Simulator engine hash changed")

    recorder = EpisodeRecorder(args.output)
    recorder.write_json("metadata.json", {"model": MODEL, "revision": REVISION, "scene": row,
                                           "version": VERSION, "instruction": instruction,
                                           "engine_sha256": ENGINE_SHA, "ticks_per_packet": TICKS,
                                           "policy_seed": seed, "started_at": utc_now()})
    env = MinecraftSim(action_type="env", seed=row["candidate_seed"], obs_size=(128, 128),
                       render_size=(640, 360), camera_config=CameraConfig(camera_binsize=1, camera_mu=20))
    video = None
    policy = None
    try:
        info, scene = select_and_restore(env, row, args.scene_dir, config, recorder)
        recorder.write_json("initial_telemetry.json", snapshot(info))
        recorder.frame(0, info["pov"])
        scorer = EventScorer(task, info)
        deaths = DeathTracker(info)
        video = cv2.VideoWriter(str(args.output / "trajectory.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20., (640, 360))
        if not video.isOpened():
            raise RuntimeError("Video encoder unavailable")
        policy = Policy(seed, instruction)
        timings, buttons = [], Counter()
        done = dead = False
        invalid = 0
        step = 0
        while step < MAX_STEPS:
            before = time.monotonic()
            actions, trace = policy.predict(info["pov"], step)
            timings.append(time.monotonic() - before)
            invalid += not trace["valid"]
            recorder.append("decisions.jsonl", {"from_step": step, "actions": actions, **trace})
            for action in actions:
                step += 1
                buttons.update(k for k, v in action.items() if k != "camera" and v)
                if dead or done:
                    env.env.done = False
                    env.env.has_finished = {name: False for name in env.env.task.agent_names}
                env.info = {}
                _, _, done, _, info = env.step(action)
                if "error" in info:
                    raise RuntimeError("Simulator transport error: " + str(info["error"]))
                dead, respawn = deaths.update(info)
                if done and not (dead or respawn):
                    raise RuntimeError("Unexpected non-death environment termination")
                score = scorer.update(info, step, respawn=respawn)
                video.write(cv2.cvtColor(info["pov"], cv2.COLOR_RGB2BGR))
                recorder.append("telemetry.jsonl", {"step": step, "info": snapshot(info), "score": score})
                if step % 25 == 0 or dead or step == scorer.first_success:
                    recorder.frame(step, info["pov"])
                if step % 50 == 0:
                    print(json.dumps({"scene": scene_id, "step": step, "score": score}), flush=True)
        result = {"status": "completed", "scene_id": scene_id, "task_id": task, "model": MODEL,
                  "revision": REVISION, "version": VERSION, "world_seed": scene["world_seed"],
                  "policy_seed": seed, "steps": step, "decisions": len(timings), "success": score["success"],
                  "score": score, "button_counts": dict(buttons), "deaths": deaths.total,
                  "invalid_generations": invalid, "mean_inference_seconds": float(np.mean(timings)),
                  "elapsed_seconds": time.monotonic() - start, "finished_at": utc_now()}
        recorder.write_json("result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        if video is not None:
            video.release()
        if policy is not None:
            policy.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-file", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run(args)
        return 0
    from ..launch import isolated_environment, supervise
    from ..runtime import runtime_root

    def command(directory):
        return [sys.executable, "-u", "-m", __spec__.name, "--worker", "--scene-file", str(args.scene_file),
                "--scene-dir", str(args.scene_dir), "--output", str(directory)]

    assets = runtime_root()
    outcome = supervise(command, args.output, max_attempts=2, startup_timeout=450, episode_timeout=1100,
                        environment_factory=lambda directory: isolated_environment(directory, assets))
    return int(outcome["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
