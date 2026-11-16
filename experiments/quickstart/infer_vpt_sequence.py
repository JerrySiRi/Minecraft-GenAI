"""Compare causal VPT sequence inference on recorded, pre-action RGB frames."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from experiments.quickstart.run import load_policy


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def panel(frame, row, summary, font):
    canvas = Image.new("RGB", (640, 480), "#111827")
    canvas.paste(Image.fromarray(frame).resize((320, 320)), (160, 36))
    draw = ImageDraw.Draw(canvas)
    active = [k for k, v in row["env_action"].items() if k != "camera" and v]
    camera = row["env_action"]["camera"]
    lines = [
        (8, f"VPT 3x | T={summary['sequence_length']} | frame {row['frame_index']:03d}"),
        (362, f"Chunk {row['chunk_index']:03d} | position {row['position_in_chunk']} | retained memory"),
        (386, "Buttons: " + (", ".join(active) or "none")),
        (410, f"Camera pitch/yaw: {camera[0]:.3f}, {camera[1]:.3f} deg"),
        (434, f"Mean {summary['mean_chunk_ms']:.2f} ms/chunk | {summary['amortized_ms_per_frame']:.2f} ms/frame"),
        (458, "OFFLINE predictions; actions NOT executed in this video"),
    ]
    for y, text in lines:
        draw.text((12, y), text, font=font, fill="white")
    return canvas


def write_video(path, frames, fps, width, height):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as video:
        return sum(1 for _ in video.decode(video=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/10623_GenAI/models/vpt-3x"))
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-chunks", type=int, default=3)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()
    images = np.load(args.episode / "sample.npz")["images"]
    if args.repeats < 1 or args.warmup_chunks < 1 or args.fps < 1:
        parser.error("repeats, warmup-chunks and fps must be positive")
    if len(set(args.lengths)) != len(args.lengths) or any(t <= 0 or len(images) % t for t in args.lengths):
        parser.error("lengths must be unique positive divisors of the frame count")
    if images.dtype != np.uint8 or images.shape[1:] != (128, 128, 3):
        parser.error("Expected uint8 RGB images with shape [N,128,128,3]")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "infer_vpt_sequence.py")
    shutil.copy2(args.episode / "sample.npz", args.output / "input_frames.npz")
    shutil.copy2(args.model / "config.json", args.output / "model_config.json")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    started = time.perf_counter()
    policy = load_policy(args.model)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping
    from minestudio.utils.vpt_lib.actions import ActionTransformer
    from minestudio.utils.vpt_lib.masked_attention import MaskedAttention
    mapper = CameraHierarchicalMapping(n_camera_bins=11)
    camera_config = dict(camera_binsize=2, camera_maxval=10, camera_mu=10.0, camera_quantization_scheme="mu_law")
    transformer = ActionTransformer(**camera_config)
    attention = [m for m in policy.modules() if isinstance(m, MaskedAttention)]
    provenance = json.loads((args.model / "provenance.json").read_text())
    for name, expected in provenance["files"].items():
        if sha256(args.model / name) != expected:
            raise ValueError(f"Model checksum mismatch: {name}")
    settings = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "mode": "offline_recorded_sequence_inference",
        "model": str(args.model.resolve()), "model_provenance": provenance, "model_checksums_verified": True,
        "source_episode": str(args.episode.resolve()), "source_result": json.loads((args.episode / "result.json").read_text()),
        "input_sha256": sha256(args.output / "input_frames.npz"), "input_frames": len(images),
        "input_dtype": str(images.dtype), "input_layout": "B,T,H,W,C", "image_shape": list(images.shape[1:]),
        "batch_size": 1, "sequence_lengths": args.lengths, "precision": str(next(policy.parameters()).dtype),
        "parameters": sum(p.numel() for p in policy.parameters()), "device": torch.cuda.get_device_name(),
        "torch_cuda_version": torch.version.cuda, "load_seconds": load_seconds,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "av", "Pillow", "huggingface-hub", "safetensors")},
        "seed": 42, "deterministic_action_selection": True, "temperature": json.loads((args.model / "config.json").read_text())["temperature"],
        "inference_mode": True, "torch_threads": torch.get_num_threads(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "memory_policy": "reset before each repeat; carry across consecutive non-overlapping chunks; warmup memory discarded",
        "attention_layers": len(attention), "cache_keep_len": attention[0].orc_block.cache_keep_len,
        "direct_attention_positions_including_current": attention[0].maxlen, "camera_decoder": camera_config,
        "repeats": args.repeats, "warmup_chunks": args.warmup_chunks, "video_fps": args.fps,
        "timing": "CUDA synchronized wall time; includes CPU-to-GPU input transfer and get_action; excludes loading, output copy, decoding, JSON, video and simulator",
        "interpretation": "T is frames processed per call, not a history limit. Videos show exact pre-action model inputs upscaled and offline predictions; predicted actions are not executed. No task-success evaluation. Video playback FPS is not inference throughput.",
        "gpu_processes_at_start": subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], text=True).strip(),
    }
    save_json(args.output / "parameters.json", settings)
    reports, all_rows, predictions = [], {}, {}
    with torch.inference_mode():
        for length in args.lengths:
            directory = args.output / f"frames-{length:02d}"
            directory.mkdir()
            warmup = torch.from_numpy(images[:length]).unsqueeze(0).to("cuda")
            memory = None
            for _ in range(args.warmup_chunks):
                action, memory = policy.get_action({"image": warmup}, memory, deterministic=True, input_shape="BT*")
            del warmup, memory, action
            policy.cache_latents = None
            policy.vpred = None
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            timings, rows, repeat_actions = [], [], []
            for repeat in range(args.repeats):
                memory = None
                collected = []
                for start in range(0, len(images), length):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    batch = torch.from_numpy(images[start:start+length]).unsqueeze(0).to("cuda")
                    action, memory = policy.get_action({"image": batch}, memory, deterministic=True, input_shape="BT*")
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - begin) * 1000
                    action_np = {k: v[0].cpu().numpy() for k, v in action.items()}
                    assert all(v.shape == (length, 1) for v in action_np.values())
                    assert np.all((action_np["buttons"] >= 0) & (action_np["buttons"] < 8641))
                    assert np.all((action_np["camera"] >= 0) & (action_np["camera"] < 121))
                    assert all(torch.isfinite(v).all() for v in policy.cache_latents["pi_logits"].values())
                    collected.append(np.concatenate([action_np["buttons"], action_np["camera"]], axis=1))
                    timings.append({"repeat": repeat, "chunk_index": start // length, "start_frame": start, "frames": length, "inference_ms": elapsed_ms})
                    if repeat == 0:
                        decoded = transformer.policy2env(mapper.to_factored(action_np))
                        values = policy.vpred[0].cpu().numpy().reshape(length, -1)
                        assert np.isfinite(values).all()
                        for offset in range(length):
                            rows.append({"frame_index": start + offset, "chunk_index": start // length,
                                         "position_in_chunk": offset, "input_frame_start": start, "input_frame_end": start + length - 1,
                                         "buttons_id": int(action_np["buttons"][offset, 0]), "camera_id": int(action_np["camera"][offset, 0]),
                                         "env_action": {k: np.asarray(v[offset]).tolist() for k, v in decoded.items()},
                                         "value_prediction": values[offset].tolist(), "chunk_inference_ms": elapsed_ms,
                                         "action_executed": False})
                repeat_actions.append(np.concatenate(collected))
            durations = np.array([row["inference_ms"] for row in timings])
            report = {
                "status": "completed", "sequence_length": length, "input_shape_per_call": [1, length, 128, 128, 3],
                "output_shape_per_head": [1, length, 1], "unique_frames": len(images),
                "repeats": args.repeats, "chunks_per_repeat": len(images) // length, "measured_calls": len(timings),
                "mean_chunk_ms": float(durations.mean()), "p50_chunk_ms": float(np.percentile(durations, 50)),
                "p95_chunk_ms": float(np.percentile(durations, 95)), "amortized_ms_per_frame": float(durations.mean() / length),
                "inference_frames_per_second": float(length * 1000 / durations.mean()),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "repeat_mean_chunk_ms": [float(np.mean([t['inference_ms'] for t in timings if t['repeat'] == r])) for r in range(args.repeats)],
                "repeat_actions_identical": all(np.array_equal(repeat_actions[0], a) for a in repeat_actions[1:]),
                "action_range_and_finite_logits_verified": True, "memory_shapes": [list(v.shape) for v in memory],
            }
            with (directory / "actions.jsonl").open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            with (directory / "timings.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(timings[0]))
                writer.writeheader()
                writer.writerows(timings)
            np.savez_compressed(directory / "outputs.npz", actions=np.stack(repeat_actions), value_predictions=np.array([r['value_prediction'] for r in rows]))
            save_json(directory / "result.json", report)
            predictions[length], all_rows[length] = repeat_actions[0], rows
            reports.append(report)
            print(json.dumps(report), flush=True)
            del batch, action, memory
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    for report in reports:
        length = report["sequence_length"]
        directory = args.output / f"frames-{length:02d}"
        rendered = (panel(frame, row, report, font) for frame, row in zip(images, all_rows[length]))
        count = write_video(directory / "predictions.mp4", rendered, args.fps, 640, 480)
        assert count == len(images)
        report["video_frames_verified"] = count
        panel(images[0], all_rows[length][0], report, font).save(directory / "preview.png")
        save_json(directory / "result.json", report)
    def comparison_frames():
        for index, frame in enumerate(images):
            canvas = Image.new("RGB", (1280, 480 * ((len(reports) + 1) // 2)))
            for j, report in enumerate(reports):
                canvas.paste(panel(frame, all_rows[report['sequence_length']][index], report, font), ((j % 2) * 640, (j // 2) * 480))
            yield canvas
    assert write_video(args.output / "comparison.mp4", comparison_frames(), args.fps, 1280, 480 * ((len(reports)+1)//2)) == len(images)
    agreement = {f"{a}_vs_{b}": float(np.mean(np.all(predictions[a] == predictions[b], axis=1)))
                 for i, a in enumerate(args.lengths) for b in args.lengths[i+1:]}
    save_json(args.output / "summary.json", {"status": "completed", "experiments": reports, "pairwise_action_agreement": agreement,
                                           "interpretation": settings["interpretation"]})
    columns = ["sequence_length", "mean_chunk_ms", "p50_chunk_ms", "p95_chunk_ms", "amortized_ms_per_frame", "inference_frames_per_second", "peak_allocated_bytes", "repeat_actions_identical"]
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)
    print(json.dumps({"status": "completed", "output": str(args.output), "pairwise_action_agreement": agreement}), flush=True)


if __name__ == "__main__":
    main()
