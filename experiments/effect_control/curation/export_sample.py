"""Export validated decision manifests and a file:// compatible before/after viewer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from filter_windows import filter_source
from inventory import ROOT
from scan import cache_file

TASKS = {
    "collect_oak_logs": "Mine and collect four new oak logs.",
    "collect_dirt": "Mine and collect four new dirt blocks.",
    "dig3_fill1": "Dig three blocks straight down in the column beneath you, then fill only the bottom cell with dirt. Leave the upper two cells empty.",
}


def write_jsonl(path, records):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_js(path, variable, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "window."
        + variable
        + "="
        + json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        + ";\n",
        encoding="utf8",
    )


def context(start, end, length):
    return max(0, start - 80), min(length, end + 80)


def poster(dest, video, ident, frame, ffmpeg):
    if not ffmpeg or not video.get("preview_url"):
        return None
    relative = f"posters/{ident:02}-{frame}.jpg"
    path = dest / relative
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                str(frame / 20),
                "-i",
                str(dest / video["preview_url"]),
                "-frames:v",
                "1",
                "-q:v",
                "5",
                str(path),
            ],
            check=True,
            timeout=25,
        )
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("Poster extraction failed")
    return relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--ffmpeg", default=shutil.which("ffmpeg"), help="Also generate local before/after posters"
    )
    args = parser.parse_args()
    dest = args.out
    selection = json.loads(args.manifest.read_bytes())
    scan = json.loads((dest / "scan.json").read_bytes())
    media = {r["source"]: r for r in json.loads((dest / "media.json").read_bytes())}
    visual_exclusions = json.loads(Path(__file__).with_name("visual_exclusions.json").read_bytes())
    gallery = {t: [] for t in TASKS}
    decisions = {"train": [], "val": []}
    rejected = []
    coverage = []
    for ident, source in enumerate(selection["sources"], 1):
        name = source["source"]
        result = scan[name]
        video = media[name]
        frames = result["frames"]
        if result["id"] != ident or video["id"] != ident:
            raise ValueError("Source order mismatch")
        aligned = (
            result["status"] == "ok"
            and not video.get("error")
            and video["source_fps"] == 20
            and video["frames"] in (frames, frames + 1)
        )
        cov = {
            "source": name,
            "batch": source["batch"],
            "split": source["split"],
            "stratum": source["stratum"],
            "action_frames": frames,
            "video_frames": video.get("frames"),
            "aligned": aligned,
            "clips": 0,
            "samples": 0,
        }
        coverage.append(cov)
        basic = {
            "source": name,
            "split": source["split"],
            "batch": source["batch"],
            "group": source["group"],
            "video_url": ROOT + "data/" + name + ".mp4",
            "actions_url": ROOT + "data/" + name + ".jsonl",
            "source_frames": frames,
            "preview_url": video.get("preview_url"),
        }
        if not aligned:
            limit = min(frames, video.get("frames", 0))
            rejected.append(
                {
                    **basic,
                    "task": "background",
                    "before_start": 0,
                    "before_end": min(100, limit),
                    "reason": f"Cannot verify frame alignment ({frames} actions, {video.get('frames')} video frames).",
                }
            )
            continue
        clips, exclusions = [], []
        reviewed = visual_exclusions.get(name)
        if reviewed and reviewed["actions_sha256"] == result["sha256"]:
            cov["visual_exclusion"] = reviewed["reason"]
            exclusions = [(reviewed["task"], 0, min(120, frames), reviewed["reason"])]
        elif result["active"]:
            with np.load(cache_file(dest, ident)) as resource:
                clips, exclusions = filter_source(dict(resource))
        if not clips and not exclusions:
            exclusions = [
                (
                    "background",
                    max(0, frames // 2 - 40),
                    min(frames, frames // 2 + 40),
                    "No supported collection sequence or dirt placement in this recording.",
                )
            ]
        for clip in clips:
            task = clip["task"]
            start, end = clip["start"], clip["end"]
            before_start, before_end = context(start, end, frames)
            cid = f"{ident:02}-{task}-{start}-{end}"
            windows = clip["windows"]
            approach = clip["approach"]
            nav = [w for w in windows if w["phase"] == "approach"]
            gallery[task].append(
                {
                    **basic,
                    "id": cid,
                    "task": task,
                    "start": start,
                    "end": end,
                    "before_start": before_start,
                    "before_end": before_end,
                    "before_poster": poster(dest, video, ident, before_start, args.ffmpeg),
                    "after_poster": poster(
                        dest, video, ident, start if approach else clip["pairs"][0][0], args.ffmpeg
                    ),
                    "approach": approach,
                    "approach_frames": [w["frame"] for w in nav],
                    "approach_count": len(nav),
                    "tier": clip["tier"],
                    "samples": len(windows),
                    "evidence": clip["evidence"],
                    "pairs": clip["pairs"],
                    "kept_frames": [w["frame"] for w in windows],
                }
            )
            for w in windows:
                decisions[source["split"]].append(
                    {
                        "clip_id": cid,
                        "source": name,
                        "source_group": source["group"],
                        "task": task,
                        "task_text": TASKS[task],
                        "video_url": basic["video_url"],
                        "images": w["frame_indices"],
                        "previous_actions": w["history"],
                        "target_frame": w["frame"],
                        "phase": w["phase"],
                        "action_target": w["action"],
                        "primitive_steps": 4,
                        "effect_label": None,
                        "effect_loss_mask": 0,
                    }
                )
            cov["clips"] += 1
            cov["samples"] += len(windows)
        for task, lo, hi, why in exclusions:
            if hi > lo:
                rejected.append(
                    {**basic, "task": task, "before_start": lo, "before_end": hi, "reason": why}
                )
                rejected[-1]["before_poster"] = poster(dest, video, ident, lo, args.ffmpeg)
    page_size = 100
    stats = {}
    for task, rows in gallery.items():
        rows.sort(key=lambda r: -(r["approach"] or {}).get("max_supervised_distance_blocks", 0))
        splits = {}
        for split in decisions:
            selected = [r for r in rows if r["split"] == split]
            splits[split] = {
                "clips": len(selected),
                "samples": sum(r["samples"] for r in selected),
                "approach_clips": sum(bool(r["approach"]) for r in selected),
                "approach_samples": sum(r["approach_count"] for r in selected),
            }
        stats[task] = {
            "clips": len(rows),
            "samples": sum(r["samples"] for r in rows),
            "splits": splits,
            "tiers": dict(Counter(r["tier"] for r in rows)),
            "approach_clips": sum(bool(r["approach"]) for r in rows),
            "approach_samples": sum(r["approach_count"] for r in rows),
        }
        for index in range(0, len(rows), page_size):
            page = index // page_size
            write_js(
                dest / "data" / "pages" / task / f"{page}.js",
                "VPT_PAGE",
                {"task": task, "page": page, "clips": rows[index : index + page_size]},
            )
    summary = {
        "total": len(coverage),
        "scanned": sum(r["status"] == "ok" for r in scan.values()),
        "aligned": sum(r["aligned"] for r in coverage),
        "frames": sum(r["action_frames"] for r in coverage),
        "tasks": stats,
        "page_size": page_size,
        "rejections": len(rejected),
        "sample_seed": selection["seed"],
    }
    write_js(dest / "data" / "summary.js", "VPT_SUMMARY", summary)
    write_js(dest / "data" / "rejections.js", "VPT_REJECTIONS", rejected)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    (dest / "sample_sources.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf8"
    )
    for split, records in decisions.items():
        write_jsonl(dest / (split + ".jsonl"), records)
    write_jsonl(dest / "clips.jsonl", [r for rows in gallery.values() for r in rows])
    write_jsonl(dest / "excluded.jsonl", rejected)
    write_jsonl(dest / "coverage.jsonl", coverage)
    template = Path(__file__).resolve().parent.parent / "curation_gallery.html"
    shutil.copyfile(template, dest / "index.html")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
