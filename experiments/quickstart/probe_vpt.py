"""Measure single-frame VPT inference using recorded Minecraft observations."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.quickstart.run import load_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    frames = np.load(args.episode / "sample.npz")["images"]
    assert len(frames) >= 32
    start = time.perf_counter()
    policy = load_policy(args.model)
    torch.cuda.synchronize()
    loading = time.perf_counter() - start
    durations = []
    with torch.inference_mode():
        memory = None
        for frame in frames[:8]:
            _, memory = policy.get_action({"image": frame}, memory, input_shape="*")
        torch.cuda.synchronize()
        memory = None
        torch.cuda.reset_peak_memory_stats()
        for frame in frames:
            torch.cuda.synchronize()
            start = time.perf_counter()
            action, memory = policy.get_action({"image": frame}, memory, input_shape="*")
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            assert int(action["buttons"].item()) in range(8641)
            assert int(action["camera"].item()) in range(121)
    result = {
        "status": "completed", "model": str(args.model),
        "provenance": json.loads((args.model / "provenance.json").read_text()),
        "parameters": sum(p.numel() for p in policy.parameters()),
        "precision": str(next(policy.parameters()).dtype), "device": torch.cuda.get_device_name(),
        "batch_size": 1, "image_shape": list(frames.shape[1:]), "frames": len(frames),
        "load_seconds": loading, "mean_inference_ms": float(np.mean(durations)*1000),
        "p50_inference_ms": float(np.percentile(durations,50)*1000),
        "p95_inference_ms": float(np.percentile(durations,95)*1000),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "note": "Recorded RGB inputs with recurrent memory; includes input transfer and action sampling. "
                "Excludes simulator, GUI, video recording; not a task-performance evaluation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
