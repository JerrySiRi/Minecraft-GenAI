"""Frozen Qwen Minecraft inference with a single image or 16 consecutive frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import tempfile
import time

import torch

from experiments.effect_control.actions import parse_output
from experiments.effect_control.policies.visual_harness import VisualHarnessPolicy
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
            self.display.phase = self.last_metrics.get("harness_phase", "Executing") if parsed.valid else "Invalid output: wait"
            self.display.grounding = self.last_metrics.get("grounding")
            self.display.source_step = value.frame_steps[-1]
            self.display.latency = elapsed
        write_json(self.output / "progress.json", {
            "status": "running", "decisions": self.count, "start_step": value.frame_steps[-1],
            "raw_text": parsed.raw_text, "valid": parsed.valid, "latency_seconds": elapsed,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        })
        return text

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def make_display(task, model_name, condition):
    from minestudio.simulator.callbacks import MinecraftCallback
    from minestudio.simulator.utils import MinecraftGUI

    class Display(MinecraftCallback):
        """Display only: never modifies actions or exposes telemetry to the policy."""

        def __init__(self):
            self.gui = MinecraftGUI(show_chat=False)
            self.gui.window.set_caption(f"MineStudio | {model_name} | {condition} frozen | " + task.task_id)
            self.gui.capture_mouse = False
            self.gui.window.set_exclusive_mouse(False)
            self.info = None
            self.grounding, self.source_step = None, None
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
                info = self.info
                if self.grounding and self.steps == self.source_step and self.grounding["point"] is not None:
                    import cv2
                    pov = info["pov"].copy()
                    x, y = self.grounding["point"]
                    center = (round(x * (pov.shape[1]-1) / 447), round(y * (pov.shape[0]-1) / 251))
                    cv2.circle(pov, center, 7, (30, 255, 210), 2)
                    info = {**info, "pov": pov}
                self.gui._update_image(info, message=[
                    [f"{condition} frozen | Step: {self.steps} | {self.phase}"],
                    [f"Prior effect: {self.grounding['effect']} | {self.grounding['note']}" if self.grounding else task.text], [action], [f"{buttons} | Inference: {self.latency:.2f}s"],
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
    parser.add_argument("--output", type=Path, help="New run directory (default: unique directory under outputs/minecraft/runs)")
    parser.add_argument("--probe-image", type=Path, help="Run one-image inference without starting Minecraft")
    parser.add_argument("--task", choices=TASKS, default="collect_dirt")
    parser.add_argument("--strategy", choices=("direct", "grounded"), default="direct")
    parser.add_argument("--grounded-format", choices=("schema", "prompt"), default="schema")
    parser.add_argument("--reasoning", choices=("brief", "native"), default="brief",
                        help="Grounded Qwen3.5 can use a bounded native thinking phase before its JSON answer")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-frames", type=int, choices=(1, 16),
                        help="Consecutive observations per decision (direct defaults to 1, grounded to 16)")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-gui", action="store_true")
    args = parser.parse_args()
    if args.history_frames is None:
        args.history_frames = 16 if args.strategy == "grounded" else 1
    condition = "T16" if args.history_frames == 16 else "B0"
    if args.reasoning == "native" and args.strategy != "grounded":
        parser.error("--reasoning native requires --strategy grounded")
    if args.strategy == "grounded":
        condition = "G16" if args.history_frames == 16 else "G1"
    if not 1 <= args.steps <= 600:
        parser.error("Use 1 to 600 simulator steps as specified in the proposal")
    if args.hold_gui and not args.gui:
        parser.error("--hold-gui requires --gui")
    if args.output is None:
        default_root = Path(__file__).resolve().parents[2] / "outputs/minecraft"
        runs = Path(os.environ.get("QUICKSTART_OUTPUT", default_root)) / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix=f"{args.model.name}-{args.task}-", dir=runs))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {args.output.resolve()}", flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    start = time.perf_counter()
    base = QwenPolicy(str(args.model), dtype=dtype, local_files_only=True,
                      max_new_tokens=768 if args.reasoning == "native" else 128)
    policy = base
    if args.strategy == "grounded":
        policy = VisualHarnessPolicy(base, native_thinking=args.reasoning == "native",
                                     constrain=args.grounded_format == "schema")
    policy.metadata.update(history_frames=args.history_frames, display_label=args.model.name, strategy=args.strategy)
    torch.cuda.synchronize()
    report = {"model": policy.metadata, "parameters": sum(p.numel() for p in base.model.parameters()),
              "load_seconds": time.perf_counter()-start, "device": torch.cuda.get_device_name(),
              "purpose": f"frozen_{condition}_development_inference_not_a_trained_M_result"}
    write_json(args.output / "deployment.json", report)
    print(f"Loaded Qwen: {report}", flush=True)

    if args.probe_image:
        from PIL import Image
        history = HistoryBuffer(primitive_history=args.history_frames == 16)
        with Image.open(args.probe_image) as source:
            history.reset(source.convert("RGB").resize((448, 252)))
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        text = policy.predict(history.build_input(TASKS[args.task].text, condition))
        torch.cuda.synchronize()
        parsed = parse_output(text, condition)
        report.update(status="completed", source_image=str(args.probe_image),
                      seconds=time.perf_counter()-start, raw_text=parsed.raw_text,
                      parsed=asdict(parsed),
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
            display = make_display(TASKS[args.task], args.model.name, condition) if args.gui else None
            responsive = ResponsivePolicy(policy, display, args.output)
            env = make_env(TASKS[args.task], args.seed)
            if display:
                env.callbacks.append(display)
            print("Starting proposal development arena...", flush=True)
            result = run_episode(env, responsive, TASKS[args.task], condition=condition,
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
