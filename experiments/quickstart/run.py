"""Run a pretrained VPT in Minecraft, optionally with the native GUI."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import time

import av
import numpy as np
from PIL import Image
import torch


def load_policy(path):
    from minestudio.models import VPTPolicy
    return VPTPolicy.from_pretrained(str(path)).eval().to("cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_model = Path(os.environ.get("MODEL_ROOT", "/models")) / ("vpt-" + os.environ.get("VPT_VARIANT", "3x"))
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-gui", action="store_true")
    parser.add_argument("--policy", choices=["vpt", "wait"], default="vpt")
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("VPT_MODEL", default_model)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.policy == "vpt" and not torch.cuda.is_available():
        raise RuntimeError("This quick run requires a CUDA GPU. Check the GPU allocation.")

    from experiments.effect_control.runtime import exclusive_runtime, prepare_runtime
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import PlayCallback
    from functools import partial

    started = time.monotonic()
    provenance_path = args.model / "provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    model_label = provenance.get("repo", args.model.name).split(".")[-1]
    result = {"status": "starting", "seed": args.seed, "policy": args.policy,
              "model": str(args.model), "requested_steps": args.steps, "steps": 0,
              "gui": args.gui, "model_repo": provenance.get("repo"),
              "model_revision": provenance.get("revision"), "precision": "float32"}
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    sim = None
    gui = None
    video = None
    frames, actions, latencies = [], [], []
    with exclusive_runtime():
        prepare_runtime()
        try:
            policy = None
            if args.gui:
                generator = partial(load_policy, args.model) if args.policy == "vpt" else None
                gui = PlayCallback(agent_generator=generator)
                gui.gui.window.set_caption(f"MineStudio | VPT {model_label} | Esc then L: human/agent")
                gui.switch = "agent" if args.policy == "vpt" else "human"
                policy = gui.agent
            elif args.policy == "vpt":
                policy = load_policy(args.model)
            if policy is not None:
                result["parameters"] = sum(p.numel() for p in policy.parameters())
                result["device"] = torch.cuda.get_device_name()
            print("Starting Minecraft...", flush=True)
            sim = MinecraftSim(action_type="env", obs_size=(128, 128), render_size=(640, 360),
                               seed=args.seed, preferred_spawn_biome="forest",
                               callbacks=[gui] if gui else [])
            obs, info = sim.reset()
            Image.fromarray(info["pov"]).save(args.output / "initial.png")
            result["startup_seconds"] = time.monotonic() - started
            result["status"] = "running"
            (args.output / "result.json").write_text(json.dumps(result, indent=2))
            print(f"READY: {obs['image'].shape}; startup={result['startup_seconds']:.2f}s", flush=True)
            video = av.open(str(args.output / "rollout.mp4"), "w")
            stream = video.add_stream("libx264", rate=20)
            stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
            memory = None
            rollout_start = time.monotonic()
            with (args.output / "actions.jsonl").open("w") as action_log, torch.inference_mode():
                for step in range(args.steps):
                    if stop:
                        break
                    before = obs["image"].copy()
                    t0 = time.monotonic()
                    if gui:
                        proposed = None
                    elif policy:
                        agent_action, memory = policy.get_action({"image": before}, memory, input_shape="*")
                        proposed = sim.agent_action_to_env_action(agent_action)
                    else:
                        proposed = sim.noop_action()
                    captured = deepcopy(proposed)
                    obs, reward, terminated, truncated, info = sim.step(proposed)
                    duration = time.monotonic() - t0
                    taken = deepcopy(gui.last_action) if gui else captured
                    row = {k: np.asarray(v).tolist() for k, v in taken.items() if k != "chat"}
                    action_log.write(json.dumps({"step": step, "action": row, "terminated": bool(terminated),
                                                 "truncated": bool(truncated), "seconds": duration}) + "\n")
                    action_log.flush()
                    # Keep only a short aligned sample: image before action t, actual action t.
                    if len(frames) < 256:
                        frames.append(before)
                        actions.append(row)
                    latencies.append(duration)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(info["pov"], format="rgb24")):
                        video.mux(packet)
                    result["steps"] = step + 1
                    if (step + 1) % 64 == 0:
                        print(f"STEP {step+1}/{args.steps}; {len(latencies)/(time.monotonic()-rollout_start):.2f} FPS", flush=True)
                        (args.output / "result.json").write_text(json.dumps(result, indent=2))
                    if terminated or truncated:
                        result["stop_reason"] = "terminated" if terminated else "truncated"
                        break
            for packet in stream.encode():
                video.mux(packet)
            video.close()
            video = None
            Image.fromarray(info["pov"]).save(args.output / "final.png")
            if frames:
                np.savez_compressed(args.output / "sample.npz", images=np.stack(frames))
                (args.output / "sample-actions.json").write_text(json.dumps(actions))
            result.update(status="completed", elapsed_seconds=time.monotonic()-started,
                          rollout_seconds=time.monotonic()-rollout_start,
                          mean_step_seconds=float(np.mean(latencies)) if latencies else None,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated() if policy else 0,
                          stop_reason=result.get("stop_reason", "interrupted" if stop else "step_limit"))
            (args.output / "result.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2), flush=True)
            if gui and args.hold_gui and not stop:
                print("Holding final GUI frame. Close the window or press Ctrl+C to exit.", flush=True)
                while not stop and not gui.gui.window.has_exit:
                    gui.gui.window.dispatch_events()
                    time.sleep(0.05)
        except BaseException as exc:
            import traceback
            result.update(status="error", error=repr(exc))
            (args.output / "exception.txt").write_text(traceback.format_exc())
            (args.output / "result.json").write_text(json.dumps(result, indent=2))
            raise
        finally:
            if video is not None:
                video.close()
            if sim is not None:
                sim.close()
            if gui is not None:
                gui.gui.window.close()


if __name__ == "__main__":
    main()
