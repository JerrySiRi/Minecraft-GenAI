"""Query GameScaling at decision boundaries and give MCU one action per tick."""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from native import gamescaling
from training_client import Client


HERE = Path(__file__).resolve().parent
BASE = "THUSI-Lab/GameScaling-2B-S1"
REVISION = "e7d3a73d8a4878c14d6d5a29b223e5ffb580cfa7"


class GameScalingPolicy(Client):
    def __init__(self, task_id, instruction, *, tuned):
        self.model = "gamescaling"
        self.system = (HERE / "system.txt").read_text()
        self.instruction = instruction
        selection = os.environ.get("MCU_GS_GUIDE", "included")
        if selection == "included":
            self.guide = json.loads((HERE / "guides.json").read_text())[task_id]
        elif selection == "none":
            self.guide = ""
        else:
            self.guide = Path(selection).read_text().strip()
        self.tuned = tuned
        self.process = None
        self.peak_gpu_bytes = 0
        self.metadata = dict(base=BASE, revision=REVISION, adapter="action-sft-pilot-001" if tuned else None,
                             guide=self.guide, guide_sha256=hashlib.sha256(self.guide.encode()).hexdigest(),
                             frame_sampling="decision_boundaries", native_action_ticks=4, max_new_tokens=160,
                             decoding="greedy", policy_device=os.environ.get("MCU_GS_DEVICE", "cuda"))
        self.reset_history()

    def reset_history(self):
        self.frames = deque(maxlen=3)
        self.executed = deque(maxlen=2)
        self.pending = deque()

    def call(self, messages, **kwargs):
        if self.process is None:
            python = os.environ["MCU_GS_PYTHON"]
            args = [python, "-u", str(HERE / "model_worker.py")]
            if not self.tuned:
                args.append("--base-only")
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.process.stdin.write(json.dumps(messages) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("GameScaling worker exited without an answer. See its stderr in worker.log.")
        reply = json.loads(line)
        self.peak_gpu_bytes = max(self.peak_gpu_bytes, reply["peak_gpu_bytes"])
        return reply

    def tick_action(self, tick, pov):
        queried = not self.pending
        if queried:
            self.frames.append((tick, pov.copy()))
            ticks, images = zip(*self.frames)
            previous = list(self.executed)
            if [r["start_tick"] for r in previous] != list(ticks[:-1]) or any(
                r["start_tick"] + len(r["ticks"]) != end for r, end in zip(previous, ticks[1:])
            ):
                raise ValueError("Stored controls and decision frames disagree")
            reply = self.act(self.instruction, images, previous, self.guide, feedback=True, frame_steps=ticks)
            parsed = gamescaling(reply["text"])
            self.pending.extend(parsed.ticks)
            self.executed.append({"start_tick": tick, "ticks": []})
            trace = dict(model_queried=True, decision_tick=tick, frame_ticks=list(ticks),
                         answer=reply["text"], valid=parsed.valid and not parsed.dropped_keys,
                         error=parsed.error, dropped_keys=parsed.dropped_keys)
        else:
            trace = dict(model_queried=False, decision_tick=self.executed[-1]["start_tick"])
        control = self.pending.popleft()
        self.executed[-1]["ticks"].append(control)
        action = control.copy()
        action["camera"] = np.asarray(control["camera"], dtype=np.float32)
        return action, trace

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait(timeout=30)
