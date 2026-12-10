"""Portable source trajectories, independent of any policy prompt or action repeat.

Build with an explicit task/segment manifest. Original files are copied unchanged;
steps retain native controls and telemetry. No synthetic ticks or labels are added.
"""

import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from .actions import BUTTONS, normalize_native
from .sources import integer, probe_video, read_chunk, sha256, vpt_ticks

SCHEMA = "effect-control-trajectories-v1"


def json_value(value):
    """Convert NumPy scalars/arrays in trusted, restricted-unpickled metadata."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return value


def encoded(value):
    return json.dumps(json_value(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def write_json(path, value):
    # These are small files people inspect/edit; keep them readable. JSONL stays compact.
    text = json.dumps(json_value(value), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(encoded(row) + "\n")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid portable ID: {value!r}")
    return value


def relative_file(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Dataset references must be relative and remain inside the bundle")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError(f"Missing or external dataset file: {value}")
    return result


def unique(rows, key):
    result = {}
    for row in rows:
        value = identifier(row[key])
        if value in result:
            raise ValueError(f"Duplicate {key}: {value}")
        result[value] = row
    return result


def task_text(task, segment):
    # Templates support named scalar parameters, never executable expressions.
    from string import Formatter
    parameters = segment.get("task_parameters", {})
    if not isinstance(parameters, dict) or any(type(v) not in (str, int, float, bool) for v in parameters.values()):
        raise ValueError("Task parameters must be a mapping of scalar values")
    for _, field, spec, conversion in Formatter().parse(task["description"]):
        if field is not None and (not field.isidentifier() or spec or conversion):
            raise ValueError("Task templates support only plain named parameters")
    try:
        return task["description"].format_map(parameters)
    except KeyError as exc:
        raise ValueError(f"Missing task parameter: {exc}") from exc


def continuity(previous, current):
    if previous is None:
        return ["recording_or_excerpt_start"]
    reasons = []
    if current["step_id"] != previous["step_id"] + 1:
        reasons.append("source_frame_gap")
    for key in ("source_tick", "server_tick"):
        a, b = previous["timing"][key], current["timing"][key]
        if key == "source_tick" and (a is None or b is None):
            reasons.append("unknown_original_timing")
        elif (a is None) != (b is None) or (a is not None and b != a + 1):
            reasons.append(f"{key}_discontinuity")
    return reasons


def step_validity(previous, current):
    """Shared by the writer and validator so timing flags have one definition."""
    reasons = continuity(previous, current)
    return {
        "frame": True,
        "action": True,
        "original_timing_known": current["timing"]["source_tick"] is not None,
        "continuous_from_previous": not reasons,
        "gap_reasons": reasons,
    }


def finish_steps(rows):
    """Add timing flags; validate_bundle checks the complete result before saving."""
    for index, row in enumerate(rows):
        previous = rows[index - 1] if index else None
        row["validity"] = step_validity(previous, row)
        # Only an adjacent original tick establishes the action's interval.
        # Gaps and the final unverified tail keep an unknown duration.
        row["timing"]["action_duration_ticks"] = None
        if index + 1 < len(rows) and not continuity(row, rows[index + 1]):
            row["timing"]["action_duration_ticks"] = 1
    return rows


def import_recording(spec, base, root):
    recording_id = identifier(spec["id"])
    folder = root / "recordings" / recording_id
    folder.mkdir(parents=True)
    copied, assets = {}, {}

    def copy(value):
        source = (base / value).resolve()
        if source not in copied:
            # Numbered names avoid collisions between chunks from different directories.
            name = f"{len(copied):03d}-{source.name}"
            destination = folder / name
            shutil.copyfile(source, destination)
            copied[source] = destination.relative_to(root).as_posix()
        return copied[source]

    def video(value):
        path = copy(value)
        if path not in assets:
            assets[path] = probe_video(str(root / path))
        return path

    def step(index, video_path, video_index, action, timing, metadata):
        return {"step_id": index, "frame": {"video": video_path, "index": video_index},
                "action": action, "timing": timing, "metadata": json_value(metadata)}

    rows = []
    if spec["format"] == "vpt":
        video_path, raw_path = video(spec["video"]), copy(spec["actions"])
        raw = list(read_lines(root / raw_path))
        if assets[video_path]["frames"] not in (len(raw), len(raw) + 1):
            raise ValueError("VPT frame/action counts disagree")
        for tick, record in zip(vpt_ticks(raw, video_path), raw):
            metadata = {k: v for k, v in record.items() if k not in
                        ("mouse", "keyboard", "tick", "milli", "serverTick")}
            rows.append(step(tick.frame_index, video_path, tick.video_frame, tick.action,
                {"source_tick": tick.tick, "server_tick": tick.server_tick,
                 "wall_time_ms": tick.wall_time_ms}, metadata))
    elif spec["format"] == "minestudio_chunks":
        mapping = {}
        if spec.get("timing_map"):
            if spec.get("timing_verified") is not True or not spec.get("timing_evidence"):
                raise ValueError("A timing map requires explicit verification and evidence")
            for entry in read_json(root / copy(spec["timing_map"])):
                index = integer(entry["frame_index"], "frame_index")
                if index in mapping:
                    raise ValueError("Duplicate timing-map frame")
                mapping[index] = entry
        for chunk in sorted(spec["chunks"], key=lambda item: item["start_frame"]):
            start = integer(chunk["start_frame"], "start_frame")
            video_path = video(chunk["video"])
            actions = read_chunk(root / copy(chunk["actions"]))
            metadata = read_chunk(root / copy(chunk["metadata"]))
            required = (set(BUTTONS) - {"ESC", "swapHands", "pickItem"}) | {"camera"}
            if not isinstance(actions, dict) or not required.issubset(actions):
                raise ValueError("Incomplete native env_action arrays")
            length = len(metadata)
            if assets[video_path]["frames"] != length or any(len(a) != length for a in actions.values()):
                raise ValueError("MineStudio modality lengths disagree")
            for offset in range(length):
                native = json_value({key: array[offset] for key, array in actions.items()})
                normalize_native(native)  # Validate without filling omitted source controls.
                if not isinstance(metadata[offset], dict):
                    raise ValueError("Expected a per-frame metadata object")
                original = mapping.get(start + offset, {})
                rows.append(step(start + offset, video_path, offset, native,
                    {"source_tick": original.get("tick"), "server_tick": original.get("server_tick"),
                     "wall_time_ms": original.get("wall_time_ms")}, metadata[offset]))
    else:
        raise ValueError("Unsupported source format")
    finish_steps(rows)
    info = {"recording_id": recording_id, "episode": spec["episode"],
            "split_group": spec["split_group"], "split": spec["split"], "format": spec["format"],
            "videos": assets, "original_files": list(copied.values()),
            "steps": (folder / "steps.jsonl").relative_to(root).as_posix()}
    for field in ("source", "revision", "timing_evidence"):
        if spec.get(field):
            info[field] = spec[field]
    write_json(folder / "source.json", info)
    write_lines(folder / "steps.jsonl", rows)
    return {"recording_id": recording_id,
            "source_file": (folder / "source.json").relative_to(root).as_posix()}


def validate_bundle(path, *, verify_hashes=True):
    root = Path(path).resolve()
    manifest = read_json(root / "manifest.json")
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("Unknown trajectory schema")
    if manifest["dataset_id"] != digest({k: v for k, v in manifest.items() if k != "dataset_id"}):
        raise ValueError("Dataset manifest fingerprint mismatch")
    for name, expected in manifest["files"].items():
        file = relative_file(root, name)
        if verify_hashes and sha256(file) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    def checked_file(name):
        if name not in manifest["files"]:
            raise ValueError(f"Referenced file is absent from the checksum manifest: {name}")
        return relative_file(root, name)
    tasks = unique(read_json(checked_file(manifest["tasks"])), "task_id")
    for task in tasks.values():
        if not isinstance(task.get("description"), str) or not task["description"].strip():
            raise ValueError("Each task needs a nonempty description")
    recordings, all_steps, groups, episodes, video_groups = {}, {}, {}, {}, {}
    for entry in unique(manifest["recordings"], "recording_id").values():
        source = read_json(checked_file(entry["source_file"]))
        rid, group, split = source["recording_id"], source["split_group"], source["split"]
        if rid != entry["recording_id"] or not group or split not in ("train", "validation", "test"):
            raise ValueError("Invalid recording identity or split")
        if group in groups and groups[group] != split:
            raise ValueError("One source group cannot occur in multiple splits")
        if source["episode"] in episodes and episodes[source["episode"]] != group:
            raise ValueError("One original episode cannot have different source groups")
        groups[group], episodes[source["episode"]] = split, group
        for video, info in source["videos"].items():
            checked_file(video)
            checksum = manifest["files"][video]
            if checksum in video_groups and video_groups[checksum] != group:
                raise ValueError("Identical source video assigned to different source groups")
            video_groups[checksum] = group
        for name in source["original_files"]:
            checked_file(name)
        rows = list(read_lines(checked_file(source["steps"])))
        if not rows:
            raise ValueError("Empty recording")
        previous = None
        for index, row in enumerate(rows):
            integer(row["step_id"], "step_id")
            if previous is not None and row["step_id"] <= previous["step_id"]:
                raise ValueError("Duplicate or unordered steps")
            ref = row["frame"]
            if ref["video"] not in source["videos"] or integer(ref["index"], "video index") >= source["videos"][ref["video"]]["frames"]:
                raise ValueError("Invalid frame reference")
            normalize_native(row["action"])
            if not isinstance(row["metadata"], dict):
                raise ValueError("Metadata must be an object")
            for key in ("source_tick", "server_tick", "wall_time_ms"):
                if row["timing"][key] is not None:
                    integer(row["timing"][key], key)
            if row["validity"] != step_validity(previous, row):
                raise ValueError("Invalid continuity flags")
            duration = 1 if index + 1 < len(rows) and not continuity(row, rows[index + 1]) else None
            if row["timing"]["action_duration_ticks"] != duration:
                raise ValueError("Duration does not match observed original continuity")
            previous = row
        recordings[rid], all_steps[rid] = source, {r["step_id"]: r for r in rows}
    segments = unique(read_lines(checked_file(manifest["segments"])), "segment_id")
    for segment in segments.values():
        if segment["task_id"] not in tasks or segment["recording_id"] not in recordings:
            raise ValueError("Segment references an unknown task or recording")
        steps = all_steps[segment["recording_id"]]
        start, end = integer(segment["start_step"], "start_step"), integer(segment["end_step_exclusive"], "end_step")
        if start not in steps or end <= start or end > max(steps) + 1:
            raise ValueError("Invalid segment boundaries")
        if segment.get("goal_anchor_step", start) not in steps:
            raise ValueError("Unknown goal anchor")
        if segment.get("review_status") not in ("accepted", "rejected", "unreviewed"):
            raise ValueError("Segment needs an explicit review status")
        task_text(tasks[segment["task_id"]], segment)
    return {"manifest": manifest, "tasks": tasks, "recordings": recordings,
            "steps": all_steps, "segments": segments}


def build_bundle(manifest_path, output):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new dataset directory")
    spec = read_json(manifest_path)
    unique(spec["tasks"], "task_id")
    unique(spec["segments"], "segment_id")
    sources = unique(spec["sources"], "id")
    if not sources:
        raise ValueError("At least one source is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Bound local-copy disk usage before creating any large output.
    inputs = set()
    for source in sources.values():
        parts = [source] if source["format"] == "vpt" else source["chunks"]
        for part in parts:
            for key in ("video", "actions", "metadata"):
                if part.get(key):
                    inputs.add((manifest_path.parent / part[key]).resolve())
        if source.get("timing_map"):
            inputs.add((manifest_path.parent / source["timing_map"]).resolve())
    estimated = sum(p.stat().st_size for p in inputs) * 3 + 64 * 1024 * 1024
    if shutil.disk_usage(output.parent).free < estimated:
        raise OSError(f"Insufficient free space for conservative {estimated}-byte estimate")
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        write_json(staging / "tasks.json", spec["tasks"])
        write_lines(staging / "segments.jsonl", spec["segments"])
        entries = [import_recording(source, manifest_path.parent, staging) for source in sources.values()]
        (staging / "annotations").mkdir()
        files = {p.relative_to(staging).as_posix(): sha256(p) for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {"schema_version": SCHEMA, "tasks": "tasks.json", "segments": "segments.jsonl",
                    "recordings": entries, "files": files,
                    "builder_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
        manifest["dataset_id"] = digest(manifest)
        write_json(staging / "manifest.json", manifest)
        data = validate_bundle(staging)
        counts = {"dataset_id": manifest["dataset_id"], "recordings": len(entries),
                  "steps": sum(len(v) for v in data["steps"].values()), "segments": len(data["segments"]),
                  "steps_with_unknown_duration": sum(r["timing"]["action_duration_ticks"] is None
                      for rows in data["steps"].values() for r in rows.values()),
                  "splits_by_group": {s["split_group"]: s["split"] for s in data["recordings"].values()}}
        staging.rename(output)
        return counts
    except BaseException:
        shutil.rmtree(staging)
        raise
