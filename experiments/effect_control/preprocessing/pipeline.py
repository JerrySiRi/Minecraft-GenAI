"""Build finite-history samples without joining across invalid intervals."""

from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from ..contracts import ACTION_STEPS, Action, ExecutedAction, PolicyInput
from .. import PROTOCOL_VERSION
from ..actions import parse_output
from ..policies.qwen_policy import prompt_for
from . import SCHEMA_VERSION
from .actions import GroupingConfig, project_controls
from .sources import integer, load_source, sha256


def image_ref(row):
    key = hashlib.sha256(f"{row.video}:{row.video_frame}".encode()).hexdigest()[:24]
    return {"path": f"images/{key}.png", "source_video": row.video,
            "video_frame": row.video_frame, "source_frame": row.frame_index, "source_tick": row.tick}


def convert_window(ticks, source, window, config=GroupingConfig(), *, tick_origin=0, episode_start_tick=None):
    start = integer(window["start_frame"], "start_frame")
    end = integer(window["end_frame_exclusive"], "end_frame_exclusive")
    integer(tick_origin, "tick_origin")
    if episode_start_tick is not None and episode_start_tick != tick_origin:
        raise ValueError("Episode-start padding must use the true tick origin")
    if not window.get("id") or not isinstance(window.get("task_text"), str) or not window["task_text"].strip():
        raise ValueError("Window needs an ID and nonempty task text")
    if not ticks or start >= end or start < ticks[0].frame_index or end > ticks[-1].frame_index+1:
        raise ValueError("Invalid source-frame window")
    selected = [row for row in ticks if start <= row.frame_index < end]
    by_tick = {row.tick: row for row in selected}
    if len(by_tick) != len(selected):
        raise ValueError("Duplicate source tick")
    # Model-facing step numbers start at the first decision boundary of this
    # task clip; original ticks remain in timing/source audit fields. Rebasing
    # does not make a mid-recording clip eligible for episode-start padding.
    boundaries = [t for t in by_tick if t >= tick_origin and (t-tick_origin) % ACTION_STEPS == 0]
    step_origin = min(boundaries) if boundaries else tick_origin
    groups, rejected, reasons = {}, [], Counter()
    for t in sorted(by_tick):
        if t < tick_origin or (t-tick_origin) % ACTION_STEPS:
            continue
        rows = [by_tick.get(t+i) for i in range(ACTION_STEPS)]
        errors = []
        if any(row is None for row in rows):
            errors.append("missing_tick_or_partial_window_tail")
        else:
            if any(b.frame_index != a.frame_index+1 for a,b in zip(rows,rows[1:])):
                errors.append("nonconsecutive_source_frames")
            server_ticks = [row.server_tick for row in rows]
            if any(v is not None for v in server_ticks) and (any(v is None for v in server_ticks) or
                    any(b != a+1 for a,b in zip(server_ticks,server_ticks[1:]))):
                errors.append("nonconsecutive_server_ticks")
            if any(row.gui_open for row in rows):
                errors.append("menu_open")
        projection = project_controls([row.action for row in rows], config) if not errors else None
        if projection is not None and not projection["accepted"]:
            errors.extend(projection["reasons"])
        if errors:
            rejected.append({"start_tick": t, "reasons": errors})
            reasons.update(errors)
            continue
        groups[t] = {"start_tick": t, "start_step": t-step_origin, "duration_steps": ACTION_STEPS,
                     "source_frames": [row.frame_index for row in rows],
                     "wall_time_ms": [row.wall_time_ms for row in rows],
                     "server_ticks": [row.server_tick for row in rows], **projection}
    samples, history_rejected = [], 0
    for t, target in sorted(groups.items()):
        frame_rows, frame_valid, previous, action_valid, history_audit = [], [], [], [], []
        valid = True
        for prior in (t-8, t-4):
            if prior in groups:
                group = groups[prior]
                frame_rows.append(by_tick[prior]); frame_valid.append(True)
                previous.append({"action": group["action"], "action_text": group["action_text"],
                                 "start_step": group["start_step"], "executed_steps": ACTION_STEPS})
                action_valid.append(True)
                history_audit.append(group)
            elif episode_start_tick is not None and prior < episode_start_tick and episode_start_tick in by_tick:
                frame_rows.append(by_tick[episode_start_tick]); frame_valid.append(False)
                previous.append({"action": asdict(Action()), "action_text": Action().to_text(), "start_step": 0, "executed_steps": 0})
                action_valid.append(False)
                history_audit.append(None)
            else:
                valid = False
                break
        if not valid:
            history_rejected += 1
            continue
        # Check joins too: individually contiguous groups can still straddle a
        # dropped frame or server-tick discontinuity at a decision boundary.
        context = [group for group in history_audit if group is not None] + [target]
        context_frames = [f for group in context for f in group["source_frames"]]
        context_server = [s for group in context for s in group["server_ticks"]]
        if (any(b != a+1 for a,b in zip(context_frames,context_frames[1:])) or
            (all(s is not None for s in context_server) and any(b != a+1 for a,b in zip(context_server,context_server[1:])))):
            history_rejected += 1
            continue
        frame_rows.append(by_tick[t]); frame_valid.append(True)
        sample = {
            "schema_version": SCHEMA_VERSION,
            "id": f"{source['id']}:{window['id']}:{t}",
            "input": {"task_text": window["task_text"], "images": [image_ref(row) for row in frame_rows],
                      "frame_steps": [row.tick-step_origin for row in frame_rows], "frame_valid": frame_valid,
                      "previous_actions": previous, "action_valid": action_valid},
            "target": {"action": target["action"], "action_text": target["action_text"],
                       "duration_steps": ACTION_STEPS, "effect": None,
                       "loss_mask": {"action": True, "effect": False}},
            "timing": {"nominal_fps": 20, "tick_origin": step_origin, "decision_grid_origin_tick": tick_origin,
                       "frame_ticks": [row.tick for row in frame_rows],
                       "target_start_tick": t, "target_end_tick_exclusive": t+ACTION_STEPS,
                       "target_duration_nominal_seconds": ACTION_STEPS/20,
                       "frame_wall_time_ms": [row.wall_time_ms for row in frame_rows]},
            "source": {"id": source["id"], "episode": source["episode"], "split_group": source["split_group"],
                       "split": source["split"], "format": source["format"], "candidate_id": window["id"],
                       "window_frames": [start,end]},
            "audit": {"previous_groups": history_audit, "target_group": target,
                      "history_semantics": "Projected demonstration actions; not a simulator replay.",
                      "image_semantics": "Original observations; approximation can change the resulting game state."},
        }
        validate_sample(sample)
        samples.append(sample)
    return samples, {"candidate_id": window["id"], "source_frames": len(selected),
                     "accepted_action_groups": len(groups), "rejected_action_groups": rejected,
                     "rejection_reason_counts": dict(reasons), "groups_without_valid_history": history_rejected,
                     "samples": len(samples),
                     "target_quality_counts": dict(Counter(s["audit"]["target_group"]["quality"]["kind"] for s in samples)),
                     "samples_with_any_approximation": sum(any(g and g["quality"]["kind"] != "exact_controls" for g in
                         s["audit"]["previous_groups"]+[s["audit"]["target_group"]]) for s in samples)}


def validate_sample(sample):
    value, target = sample["input"], sample["target"]
    if len(value["images"]) != 3 or len(value["previous_actions"]) != 2 or len(value["action_valid"]) != 2:
        raise ValueError("Expected three images and two previous actions")
    if len(value["frame_valid"]) != 3 or len(value["frame_steps"]) != 3 or not value["frame_valid"][-1]:
        raise ValueError("Invalid image masks")
    parsed = parse_output(target["action_text"], "B2")
    if not parsed.valid or asdict(parsed.action) != target["action"] or target["duration_steps"] != ACTION_STEPS:
        raise ValueError("Target does not match the evaluation parser/executor")
    for i, (record, valid) in enumerate(zip(value["previous_actions"], value["action_valid"])):
        parsed = parse_output(record["action_text"], "B2")
        if not parsed.valid or asdict(parsed.action) != record["action"]:
            raise ValueError("Invalid previous-action text")
        if valid:
            if record["executed_steps"] != ACTION_STEPS or record["start_step"] != value["frame_steps"][i] or record["start_step"]+ACTION_STEPS != value["frame_steps"][i+1]:
                raise ValueError("Previous action does not connect adjacent observations")
        elif record["executed_steps"] != 0 or record["action"] != asdict(Action()) or value["frame_valid"][i]:
            raise ValueError("Invalid history padding")
    if value["frame_steps"][-1] != sample["timing"]["target_start_tick"]-sample["timing"]["tick_origin"]:
        raise ValueError("Target timing does not match the current image")
    if sample["timing"]["target_end_tick_exclusive"]-sample["timing"]["target_start_tick"] != ACTION_STEPS:
        raise ValueError("Invalid target duration")
    if target["effect"] is None and target["loss_mask"]["effect"]:
        raise ValueError("Missing effect cannot contribute an effect loss")


def to_policy_input(sample, image_loader, *, condition="B2"):
    """Whitelist model fields. image_loader maps a relative PNG path to RGB/PIL.

    No source metadata, original future controls, or audit fields enter prompts.
    B1/B0 use the current image; B2/M use three. Unlabelled effects are not targets.
    """
    validate_sample(sample)
    if condition not in ("B0", "B1", "B2", "M"):
        raise ValueError("Unknown model condition")
    item = sample["input"]
    indexes = [-1] if condition in ("B0", "B1") else [0,1,2]
    return PolicyInput(item["task_text"], condition,
        tuple(image_loader(item["images"][i]["path"]) for i in indexes),
        tuple(item["frame_steps"][i] for i in indexes), tuple(item["frame_valid"][i] for i in indexes),
        tuple(ExecutedAction(Action(**record["action"]), record["start_step"], record["executed_steps"]) for record in item["previous_actions"]),
        tuple(item["action_valid"]))


def export_images(samples, output):
    videos = defaultdict(dict)
    for sample in samples:
        for ref in sample["input"]["images"]:
            videos[ref["source_video"]][ref["video_frame"]] = ref["path"]
    (output/"images").mkdir()
    for video, mapping in videos.items():
        frames = sorted(mapping)
        # Bound filter length for larger data; the pilot uses a single batch.
        for offset in range(0,len(frames),500):
            batch = frames[offset:offset+500]
            with tempfile.TemporaryDirectory(dir=output) as temp:
                select = "+".join(f"eq(n,{i})" for i in batch)
                subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", video,
                    "-vf", f"select='{select}',scale=448:252:flags=bilinear", "-fps_mode", "passthrough",
                    "-an", "-pix_fmt", "rgb24", "-threads", "1", "-start_number", "0",
                    str(Path(temp)/"%06d.png")], check=True)
                files = sorted(Path(temp).glob("*.png"))
                if len(files) != len(batch):
                    raise ValueError("Could not extract every requested boundary image")
                for frame, path in zip(batch,files):
                    path.rename(output/mapping[frame])
    return sum(len(mapping) for mapping in videos.values())


def convert_manifest(manifest_path, output):
    path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing datasets are not overwritten")
    manifest = json.loads(path.read_text())
    config = GroupingConfig(**manifest.get("grouping", {}))
    samples, reports, provenance, groups, episodes, targets, source_ids = [], [], [], {}, {}, set(), set()
    for spec in manifest["sources"]:
        if spec["id"] in source_ids:
            raise ValueError("Duplicate source ID")
        source_ids.add(spec["id"])
        group, split = spec["split_group"], spec["split"]
        if group in groups and groups[group] != split:
            raise ValueError("One source group cannot occur in multiple splits")
        if spec["episode"] in episodes and episodes[spec["episode"]] != group:
            raise ValueError("The same episode cannot have different split groups")
        groups[group], episodes[spec["episode"]] = split, group
        ticks, source = load_source(spec, path.parent)
        provenance.append(source)
        for window in spec["windows"]:
            result, report = convert_window(ticks, source, window, config,
                tick_origin=spec.get("tick_origin",0), episode_start_tick=spec.get("episode_start_tick"))
            for sample in result:
                key = (sample["source"]["episode"], sample["timing"]["target_start_tick"])
                if key in targets:
                    raise ValueError("Overlapping source windows would duplicate targets")
                targets.add(key)
            samples.extend(result); reports.append(report)
    if not samples:
        raise ValueError(f"No valid samples under this configuration: {reports}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        images = export_images(samples, staging)
        (staging/"samples.jsonl").write_text("".join(json.dumps(s)+"\n" for s in samples))
        (staging/"sources.json").write_text(json.dumps(provenance,indent=2)+"\n")
        (staging/"conversion_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        code_dir = Path(__file__).resolve().parent
        report = {"schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_VERSION,
                  "implementation_sha256": {p.name: sha256(p) for p in sorted(code_dir.glob("*.py"))},
                  "samples": len(samples), "unique_images": images,
                  "grouping": asdict(config), "source_groups": groups, "windows": reports,
                  "effect_labels": "absent; effect loss masked",
                  "limitations": ["Projected controls and original images; no simulator replay performed.",
                                  "A single source group cannot provide independent training/validation data.",
                                  "Pilot approximation tolerances require downstream validation."]}
        (staging/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        (staging/"example.json").write_text(json.dumps(samples[0],indent=2)+"\n")
        (staging/"example_prompt.txt").write_text(prompt_for(to_policy_input(samples[0],lambda p:p))+"\n")
        staging.rename(output)
        return report
    except BaseException:
        shutil.rmtree(staging)
        raise
