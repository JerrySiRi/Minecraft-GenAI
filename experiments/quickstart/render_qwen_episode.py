"""Encode actual Qwen-driven Minecraft observations and an annotated replay."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def encode(path, frames, size, fps):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        count = sum(1 for _ in container.decode(video=0))
    return {"file": path.name, "frames": count, "fps": fps,
            "duration_seconds": count / fps, "width": size[0], "height": size[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--annotated-only", action="store_true", help="Write just annotated.mp4")
    args = parser.parse_args()
    root, episode = args.run, args.run / "episode"
    if args.fps < 1:
        parser.error("fps must be positive")
    if (root / "rollout.mp4").exists() or (root / "annotated.mp4").exists():
        parser.error("Video output already exists")
    result = json.loads((root / "result.json").read_text())
    deployment = json.loads((root / "deployment.json").read_text())
    metadata = json.loads((episode / "metadata.json").read_text())
    decisions = read_rows(episode / "decisions.jsonl")
    transitions = read_rows(episode / "transitions.jsonl")
    executions = read_rows(episode / "executions.jsonl")
    steps = result["steps"]
    paths = [episode / "frames" / f"{i:06d}.png" for i in range(steps + 1)]
    assert result["status"] == "completed", result
    assert len(transitions) == steps and all(p.is_file() for p in paths)
    assert len(decisions) == result["decisions"] == len(executions)
    assert [t["step_index"] for t in transitions] == list(range(steps))
    assert sum(e["executed_steps"] for e in executions) == steps
    by_step = {}
    for decision, execution in zip(decisions, executions):
        assert decision["decision_index"] == execution["decision_index"]
        for step in range(execution["start_step"] + 1, execution["start_step"] + execution["executed_steps"] + 1):
            assert step not in by_step
            by_step[step] = decision
    assert len(by_step) == steps
    font = ImageFont.truetype("DejaVuSans.ttf", 18)

    source_decisions = {row["start_step"]: row for row in decisions}
    grounded = metadata["policy"].get("strategy") == "grounded"
    canvas_size = (896, 752 if grounded else 672)

    def annotate(index):
        with Image.open(paths[index]) as source:
            canvas = Image.new("RGB", canvas_size, "#111827")
            canvas.paste(source.convert("RGB").resize((896, 504)), (0, 36))
        decision = by_step.get(index)
        if decision:
            action = decision["action"]
            description = (f"Decision {decision['decision_index'] + 1} | move={action['move']} | "
                           f"pitch={action['pitch']} | yaw={action['yaw']} (4-step command)")
            buttons = f"attack={int(action['attack'])} | use={int(action['use'])} | jump={int(action['jump'])} | hotbar={action['hotbar']}"
            latency = f"Inference: {decision['latency_seconds']:.2f}s | Output valid: {decision['parse_error'] is None}"
        else:
            description, buttons, latency = "Initial observation before the first model action", "", ""
        draw = ImageDraw.Draw(canvas)
        label = metadata['policy'].get('display_label') or Path(metadata['policy'].get('model', 'Qwen2.5-VL-3B-Instruct')).name
        window = metadata["policy"].get("history_frames")
        context = f" | {window}-frame input" if window else ""
        lines = [(8, f"{label}{context} | Step {index}/{steps}"),
                 (546, f"Task: {metadata['task']['text']}"), (571, description),
                 (596, buttons), (621, latency),
                 (646, f"Actual executed rollout | {args.fps} FPS replay; model thinking pauses omitted")]
        if grounded:
            issued = source_decisions.get(index)
            active = issued or decision
            metrics = active["model_metrics"]
            grounding = metrics.get("grounding") or {}
            point = grounding.get("point")
            if issued and point:
                x, y = point[0] * 2, 36 + point[1] * 2
                draw.ellipse((x-7, y-7, x+7, y+7), outline="#31ffcc", width=3)
            timing = f"Decision from frame {active['start_step']}"
            lines.extend([(673, f"{timing} | phase={metrics['harness_phase']} | target={grounding.get('target')} | point={point}"),
                          (698, f"Prior effect: {grounding.get('effect')} | {grounding.get('note', metrics.get('grounding_error') or '')}"[:88])])
        for y, text in lines:
            draw.text((12, y), text, font=font, fill="white")
        return canvas

    def raw_frames():
        for path in paths:
            with Image.open(path) as source:
                yield source.convert("RGB")

    if args.annotated_only:
        video = encode(root / "annotated.mp4", (annotate(i) for i in range(steps + 1)), canvas_size, args.fps)
        assert video["frames"] == steps + 1
        print(json.dumps(video))
        return
    videos = [encode(root / "rollout.mp4", raw_frames(), (448, 252), args.fps),
              encode(root / "annotated.mp4", (annotate(i) for i in range(steps + 1)), canvas_size, args.fps)]
    assert all(v["frames"] == steps + 1 for v in videos)
    annotate(0).save(root / "preview.png")
    shutil.copy2(paths[0], root / "initial.png")
    shutil.copy2(paths[-1], root / "final.png")
    shutil.copy2(__file__, root / "render_qwen_episode.py")
    latencies = np.array(result["latencies_seconds"])
    summary = {
        "status": "completed", "model": deployment, "task_id": result["task_id"],
        "condition": result["condition"], "seed": result["seed"], "steps": steps,
        "decisions": result["decisions"], "task_success": result["success"],
        "stop_reason": result["stop_reason"], "metrics": result["metrics"],
        "invalid_outputs": result["invalid_outputs"], "elapsed_seconds": result["elapsed_seconds"],
        "mean_decision_seconds": float(latencies.mean()), "p50_decision_seconds": float(np.percentile(latencies, 50)),
        "p95_decision_seconds": float(np.percentile(latencies, 95)), "peak_cuda_bytes": result["peak_cuda_bytes"],
        "image_shape": [252, 448, 3],
        "images_per_decision": sorted({d.get('model_metrics', {}).get('image_count', len(d['frame_steps'])) for d in decisions}),
        "policy_experiment": metadata['policy'].get('experiment', metadata['condition']),
        "previous_executed_actions": 2,
        "steps_per_decision_max": 4, "video": videos, "frame_action_alignment_verified": True,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "accelerate", "av", "Pillow")},
        "note": "Fresh closed-loop rollout: model actions were executed in the simulator. Video is a fixed-FPS replay of every saved observation, omitting model thinking pauses. Frozen base model, no Minecraft finetuning; this run is not a benchmark.",
    }
    (root / "recording_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
