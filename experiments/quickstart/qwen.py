"""Frozen Qwen B0 inference and a proposal-aligned Minecraft GUI demonstration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import time

import torch

from experiments.effect_control.actions import parse_output
from experiments.effect_control.history import HistoryBuffer
from experiments.effect_control.policies.qwen_policy import QwenPolicy
from experiments.effect_control.tasks.definitions import TASKS


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


class ResponsivePolicy:
    """Keep GUI events on the main thread while the model generates an action."""

    def __init__(self, policy, display, output):
        self.policy, self.display, self.output = policy, display, output
        self.metadata = policy.metadata
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.count = 0

    def predict(self, value):
        if self.display:
            self.display.phase = "Thinking..."
        start = time.perf_counter()
        future = self.pool.submit(self.policy.predict, value)
        while not future.done():
            if self.display:
                self.display.pump()
            time.sleep(0.05)
        text = future.result()
        elapsed = time.perf_counter() - start
        self.last_metrics = dict(self.policy.last_metrics)
        self.count += 1
        parsed = parse_output(text, value.condition)
        print(f"DECISION {self.count}; {elapsed:.2f}s; valid={parsed.valid}; {text}", flush=True)
        if self.display:
            self.display.action = parsed.action
            self.display.phase = "Executing" if parsed.valid else "Invalid output: wait"
            self.display.latency = elapsed
        write_json(self.output / "progress.json", {
            "status": "running", "decisions": self.count, "start_step": value.frame_steps[-1],
            "raw_text": text, "valid": parsed.valid, "latency_seconds": elapsed,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        })
        return text

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def make_display(task):
    from minestudio.simulator.callbacks import MinecraftCallback
    from minestudio.simulator.utils import MinecraftGUI

    class Display(MinecraftCallback):
        """Display only: never modifies actions or exposes telemetry to the policy."""

        def __init__(self):
            self.gui = MinecraftGUI(show_chat=False)
            self.gui.window.set_caption("MineStudio | Qwen2.5-VL-3B-Instruct | B0 frozen | " + task.task_id)
            self.gui.capture_mouse = False
            self.gui.window.set_exclusive_mouse(False)
            self.info = None
            self.steps, self.latency = 0, 0.0
            self.phase, self.action = "Starting Minecraft...", None

        def pump(self):
            self.gui.window.dispatch_events()
            if self.gui.window.has_exit:
                raise KeyboardInterrupt("GUI closed")
            if self.info is not None:
                a = self.action
                action = (f"Move: {a.move} | Pitch: {a.pitch} | Yaw: {a.yaw}" if a else "Waiting for first action")
                buttons = (f"Attack: {int(a.attack)} | Use: {int(a.use)} | Jump: {int(a.jump)} | Slot: {a.hotbar}" if a else "")
                self.gui._update_image(self.info, message=[
                    [f"B0 frozen | Step: {self.steps} | {self.phase}"],
                    [task.text], [action], [f"{buttons} | Inference: {self.latency:.2f}s"],
                ])

        def after_reset(self, sim, obs, info):
            self.info, self.steps = info, 0
            self.pump()
            return obs, info

        def before_step(self, sim, action):
            self.pump()
            return action

        def after_step(self, sim, obs, reward, terminated, truncated, info):
            self.info = info
            self.steps += 1
            self.pump()
            return obs, reward, terminated, truncated, info

    return Display()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("QWEN_MODEL", str(Path(os.environ.get("MODEL_ROOT", "/models")) / "Qwen2.5-VL-3B-Instruct"))))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-image", type=Path, help="Run one-image inference without starting Minecraft")
    parser.add_argument("--task", choices=TASKS, default="collect_dirt")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-gui", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 600:
        parser.error("Use 1 to 600 simulator steps as specified in the proposal")
    if args.hold_gui and not args.gui:
        parser.error("--hold-gui requires --gui")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    start = time.perf_counter()
    policy = QwenPolicy(str(args.model), dtype=dtype, local_files_only=True)
    torch.cuda.synchronize()
    report = {"model": policy.metadata, "parameters": sum(p.numel() for p in policy.model.parameters()),
              "load_seconds": time.perf_counter()-start, "device": torch.cuda.get_device_name(),
              "purpose": "frozen_B0_development_inference_not_a_trained_M_result"}
    write_json(args.output / "deployment.json", report)
    print(f"Loaded Qwen: {report}", flush=True)

    if args.probe_image:
        from PIL import Image
        history = HistoryBuffer()
        history.reset(Image.open(args.probe_image).convert("RGB").resize((448, 252)))
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        text = policy.predict(history.build_input(TASKS[args.task].text, "B0"))
        torch.cuda.synchronize()
        report.update(status="completed", source_image=str(args.probe_image),
                      seconds=time.perf_counter()-start, raw_text=text,
                      parsed=asdict(parse_output(text, "B0")),
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(), **policy.last_metrics)
        write_json(args.output / "result.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return

    from experiments.effect_control.env_factory import make_env
    from experiments.effect_control.evaluation.runner import run_episode
    from experiments.effect_control.runtime import exclusive_runtime
    display, env, responsive = None, None, None

    def stop(*_):
        raise KeyboardInterrupt("Stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with exclusive_runtime():
        try:
            display = make_display(TASKS[args.task]) if args.gui else None
            responsive = ResponsivePolicy(policy, display, args.output)
            env = make_env(TASKS[args.task], args.seed)
            if display:
                env.callbacks.append(display)
            print("Starting proposal development arena...", flush=True)
            result = run_episode(env, responsive, TASKS[args.task], condition="B0",
                                 seed=args.seed, max_steps=args.steps, output=args.output / "episode")
            result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
            write_json(args.output / "result.json", result)
            print(json.dumps(result, indent=2), flush=True)
            if display and args.hold_gui and result["status"] == "completed":
                display.phase = f"Finished | Success: {result['success']}"
                while True:
                    display.pump()
                    time.sleep(0.1)
            if result["status"] != "completed":
                raise RuntimeError(f"Episode failed: {result['error']}")
        except KeyboardInterrupt:
            if not (args.output / "result.json").exists():
                write_json(args.output / "result.json", {"status": "interrupted", "success": None,
                    "steps": display.steps if display else None,
                    "decisions": responsive.count if responsive else 0})
        except Exception as exc:
            if not (args.output / "result.json").exists():
                write_json(args.output / "result.json", {"status": "infrastructure_error", "success": None,
                    "error": f"{type(exc).__name__}: {exc}", "steps": display.steps if display else 0})
            raise
        finally:
            if responsive:
                responsive.close()
            if env:
                env.close()
            if display:
                display.gui.window.close()


if __name__ == "__main__":
    main()
