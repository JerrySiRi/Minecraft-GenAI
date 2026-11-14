"""Measure one/three-frame inference on recorded images, without claiming trained performance."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from .actions import parse_output
from .contracts import Action, ExecutedAction
from .history import HistoryBuffer
from .policies.qwen_policy import QwenPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    from PIL import Image
    import torch
    metadata = json.loads((args.episode / "metadata.json").read_text())
    executions = [json.loads(line) for line in (args.episode / "executions.jsonl").read_text().splitlines()]
    if len(executions) < 2:
        parser.error("Record at least two completed decisions before probing the model")
    history = HistoryBuffer()
    history.reset(Image.open(args.episode / "frames/000000.png").convert("RGB"))
    for record in executions[:2]:
        executed = ExecutedAction(Action(**record["action"]), record["start_step"], record["executed_steps"])
        step = executed.start_step + executed.executed_steps
        history.append(executed, Image.open(args.episode / f"frames/{step:06d}.png").convert("RGB"))
    report = {"purpose": "untrained_inference_shape_probe_not_a_B2_or_M_result",
              "source_episode": str(args.episode), "status": "started", "measurements": []}
    try:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        policy = QwenPolicy(args.model)
        torch.cuda.synchronize()
        report.update(model=policy.metadata, load_seconds=time.perf_counter() - started,
                      load_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        for condition in ("B0", "M"):
            value = history.build_input(metadata["task"]["text"], condition)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = policy.predict(value)
            torch.cuda.synchronize()
            report["measurements"].append({
                "prompt_condition": condition, "frame_count": len(value.images),
                "seconds": time.perf_counter() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "raw_text": output, "parsed": asdict(parse_output(output, condition)),
                **policy.last_metrics,
            })
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
