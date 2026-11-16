"""Evaluate frozen Qwen with matched causal history windows on recorded frames."""

import argparse
import csv
from dataclasses import asdict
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

from experiments.effect_control.actions import parse_output
from experiments.effect_control.contracts import Action, ExecutedAction, PolicyInput
from experiments.effect_control.policies.qwen_policy import QwenPolicy, prompt_for


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode(path, frames, size, fps=2):
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    with av.open(str(path)) as video:
        return sum(1 for _ in video.decode(video=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/10623_GenAI/models/Qwen2.5-VL-3B-Instruct"))
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2, 4, 8, 16])
    args = parser.parse_args()
    if any(t < 1 or t > 16 for t in args.lengths) or len(set(args.lengths)) != len(args.lengths):
        parser.error("Use unique lengths between 1 and 16")
    decisions = load_rows(args.episode / "decisions.jsonl")
    cases = [d for d in decisions if d["start_step"] >= max(args.lengths) - 1]
    if not cases:
        parser.error("No decision points with sufficient real history")
    metadata = json.loads((args.episode / "metadata.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "probe_qwen_multiframe.py")
    shutil.copy2(args.episode / "decisions.jsonl", args.output / "source_decisions.jsonl")
    save_json(args.output / "source_metadata.json", metadata)
    images = {}
    needed = sorted({s for d in cases for s in range(d['start_step'] - max(args.lengths) + 1, d['start_step'] + 1)})
    source_frames = args.output / "input_frames"
    source_frames.mkdir()
    checksums = {}
    for step in needed:
        name = f"{step:06d}.png"
        source = args.episode / "frames" / name
        shutil.copy2(source, source_frames / name)
        checksums[name] = sha256(source)
        with Image.open(source) as image:
            images[step] = image.convert("RGB")
        assert images[step].size == (448, 252)
    save_json(args.output / "input_checksums.json", checksums)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    begin = time.perf_counter()
    policy = QwenPolicy(str(args.model), local_files_only=True, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - begin
    settings = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "experiment": "frozen_qwen_custom_multiframe_offline",
        "model": policy.metadata, "model_provenance": json.loads((args.model / "provenance.json").read_text()),
        "parameters": sum(p.numel() for p in policy.model.parameters()), "load_seconds": load_seconds,
        "source_episode": str(args.episode.resolve()), "task": metadata["task"], "source_condition": metadata["condition"],
        "lengths": args.lengths, "decision_points": [d['start_step'] for d in cases], "cases_per_length": len(cases),
        "batch_size": 1, "image_size_width_height": [448, 252], "frame_stride_simulator_steps": 1,
        "history_window": "T real consecutive frames ending at the current decision point; no padding; no future frames",
        "action_history": "same two actually executed source actions for every length; offline predictions are not fed back",
        "protocol_format": "B0 action-only prompt/parser reused; this custom multi-image test is not the original single-image B0 condition",
        "cross_request_memory": "none; each generation receives its complete image and text context; generation KV cache is not carried between calls",
        "output": "one next-action text per multi-image request, not one action per input frame",
        "seed": 42, "repeats": 1, "warmup_calls_per_length": 1,
        "device": torch.cuda.get_device_name(), "torch_cuda_version": torch.version.cuda,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "accelerate", "Pillow", "av")},
        "timing": "CUDA synchronized wall time around policy.predict; includes processor, input transfer, full autoregressive generation and text decoding; excludes file I/O, parse checks and video encoding",
        "gpu_processes_at_start": subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], text=True).strip(),
        "video_fps": 2, "video_note": "each video frame is one evaluated decision point; fixed 2 FPS presentation, not real-time inference or a new executed rollout",
    }
    save_json(args.output / "parameters.json", settings)

    def make_input(case, length):
        end = case["start_step"]
        steps = tuple(range(end - length + 1, end + 1))
        previous = tuple(ExecutedAction(Action(**a['action']), a['start_step'], a['executed_steps']) for a in case['previous_actions'])
        assert len(previous) == 2 and len(steps) == length and max(steps) == end
        assert all(a.start_step + a.executed_steps <= end for a in previous)
        return PolicyInput(metadata['task']['text'], 'B0', tuple(images[s] for s in steps), steps,
                           (True,) * length, previous, tuple(case['action_valid']))

    results, all_outputs = [], {}
    for length in args.lengths:
        folder = args.output / f"frames-{length:02d}"
        folder.mkdir()
        policy.predict(make_input(cases[0], length))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        outputs = []
        with (folder / "predictions.jsonl").open("w") as log:
            for index, case in enumerate(cases):
                value = make_input(case, length)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                text = policy.predict(value)
                torch.cuda.synchronize()
                latency = time.perf_counter() - start
                metrics = dict(policy.last_metrics)
                assert len(metrics['image_grid_thw']) == length
                parsed = parse_output(text, 'B0')
                row = {
                    "case_index": index, "source_decision_index": case['decision_index'], "current_step": case['start_step'],
                    "frames": length, "frame_steps": list(value.frame_steps), "frame_valid": list(value.frame_valid),
                    "previous_actions": case['previous_actions'], "action_valid": list(value.action_valid),
                    "prompt": prompt_for(value), "raw_text": text, "valid": parsed.valid, "parse_error": parsed.error,
                    "parsed_action": asdict(parsed.action), "latency_seconds": latency,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    **metrics, "action_executed": False,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                outputs.append(row)
                save_json(args.output / "progress.json", {"status": "running", "frames": length, "completed_cases": index+1,
                                                          "total_cases": len(cases), "last_latency_seconds": latency})
                if (index+1) % 10 == 0:
                    print(f"T={length} cases={index+1}/{len(cases)} latency={latency:.3f}s valid={parsed.valid}", flush=True)
        latencies = np.array([r['latency_seconds'] for r in outputs])
        report = {
            "status": "completed", "frames": length, "cases": len(outputs), "mean_seconds_per_decision": float(latencies.mean()),
            "p50_seconds_per_decision": float(np.percentile(latencies, 50)), "p95_seconds_per_decision": float(np.percentile(latencies, 95)),
            "min_seconds_per_decision": float(latencies.min()), "max_seconds_per_decision": float(latencies.max()),
            "decisions_per_second": float(1 / latencies.mean()), "valid_outputs": sum(r['valid'] for r in outputs),
            "invalid_outputs": sum(not r['valid'] for r in outputs), "peak_allocated_bytes": max(r['peak_allocated_bytes'] for r in outputs),
            "peak_reserved_bytes": max(r['peak_reserved_bytes'] for r in outputs),
            "mean_input_tokens": float(np.mean([r['input_tokens'] for r in outputs])),
            "mean_generated_tokens": float(np.mean([r['generated_tokens'] for r in outputs])),
            "unique_valid_actions": len({json.dumps(r['parsed_action'], sort_keys=True) for r in outputs if r['valid']}),
            "actual_input_image_counts_verified": True,
        }
        save_json(folder / "result.json", report)
        columns = ['case_index','current_step','frames','latency_seconds','input_tokens','generated_tokens','peak_allocated_bytes','peak_reserved_bytes','valid','parse_error']
        with (folder / "timings.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(outputs)
        all_outputs[length] = outputs
        results.append(report)
        print(json.dumps(report), flush=True)

    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)

    def panel(row):
        canvas = Image.new('RGB', (896, 480), '#111827')
        canvas.paste(images[row['current_step']], (0, 54))
        draw = ImageDraw.Draw(canvas)
        for j, step in enumerate(row['frame_steps']):
            x, y = 448 + (j % 4) * 112, 54 + (j // 4) * 63
            canvas.paste(images[step].resize((112, 63)), (x, y))
            draw.rectangle((x, y, x+52, y+19), fill='black')
            draw.text((x+2, y), str(step), font=font, fill='white')
        action = row['parsed_action']
        lines = [(8, f"Qwen2.5-VL-3B | T={row['frames']} | source step {row['current_step']}"),
                 (32, 'Current observation                              Input history: oldest to newest'),
                 (318, f"move={action['move']} | pitch={action['pitch']} | yaw={action['yaw']} | valid={row['valid']}"),
                 (344, f"attack={int(action['attack'])} | use={int(action['use'])} | jump={int(action['jump'])} | hotbar={action['hotbar']}"),
                 (370, f"Latency {row['latency_seconds']:.3f}s | tokens: input {row['input_tokens']}, output {row['generated_tokens']}"),
                 (396, f"Process peak allocated: {row['peak_allocated_bytes']/1024**3:.2f} GiB | BF16, greedy"),
                 (422, 'One next action per request; actual source action history supplied'),
                 (448, 'OFFLINE predictions; actions NOT executed | presentation at 2 FPS')]
        for y, text in lines:
            draw.text((12,y), text, font=font, fill='white')
        return canvas

    for report in results:
        length = report['frames']
        folder = args.output / f'frames-{length:02d}'
        assert encode(folder/'predictions.mp4', (panel(r) for r in all_outputs[length]), (896,480)) == len(cases)
        panel(all_outputs[length][0]).save(folder/'preview.png')
        report['video_frames_verified'] = len(cases)
        save_json(folder/'result.json', report)

    def comparison():
        for index in range(len(cases)):
            canvas = Image.new('RGB',(1792,480*((len(args.lengths)+1)//2)))
            for j, length in enumerate(args.lengths):
                canvas.paste(panel(all_outputs[length][index]), ((j%2)*896,(j//2)*480))
            yield canvas

    assert encode(args.output/'comparison.mp4', comparison(), (1792,480*((len(args.lengths)+1)//2))) == len(cases)
    agreements = {}
    for i, a in enumerate(args.lengths):
        for b in args.lengths[i+1:]:
            paired = [(x,y) for x,y in zip(all_outputs[a],all_outputs[b]) if x['valid'] and y['valid']]
            agreements[f'{a}_vs_{b}'] = {'valid_pairs':len(paired), 'action_agreement':
                                       sum(x['parsed_action']==y['parsed_action'] for x,y in paired)/len(paired) if paired else None}
    save_json(args.output/'summary.json', {'status':'completed','experiments':results,'pairwise_action_agreement':agreements,
                                          'note':'Offline multi-image next-action generation. No task-success measurement or execution of predicted actions.'})
    columns = ['frames','cases','mean_seconds_per_decision','p50_seconds_per_decision','p95_seconds_per_decision',
               'mean_input_tokens','mean_generated_tokens','peak_allocated_bytes','valid_outputs','invalid_outputs','unique_valid_actions']
    with (args.output/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    save_json(args.output/'progress.json', {'status':'completed','output':str(args.output)})
    print(json.dumps({'status':'completed','output':str(args.output),'agreement':agreements}),flush=True)


if __name__ == '__main__':
    main()
