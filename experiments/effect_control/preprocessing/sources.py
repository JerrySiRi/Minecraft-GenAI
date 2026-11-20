"""Adapters for original VPT and extracted, native MineStudio chunks.

MineStudio's generated timestamps are not original ticks. That adapter requires
an explicit, verified per-frame mapping; absent ticks stay absent.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import pickle
import subprocess

from .actions import BUTTONS, KEYS, normalize_native, noop


@dataclass(frozen=True)
class Tick:
    frame_index: int
    tick: int
    server_tick: int | None
    wall_time_ms: int | None
    action: dict
    gui_open: bool
    video: str
    video_frame: int


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=32)
def probe_video(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(cmd))["streams"]
    if len(streams) != 1 or streams[0]["r_frame_rate"] != "20/1":
        raise ValueError("Expected a 20 FPS source video")
    info = streams[0]
    if info.get("nb_frames", "N/A") == "N/A":
        data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
            "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)]))
        info["nb_frames"] = data["streams"][0]["nb_read_frames"]
    return {"width": int(info["width"]), "height": int(info["height"]), "frames": int(info["nb_frames"]), "fps": 20}


def vpt_ticks(rows, video):
    result, stuck, last_hotbar = [], False, 0
    for index, row in enumerate(rows):
        mouse, keyboard = row["mouse"], row["keyboard"]
        if index == 0 and mouse["newButtons"] == [0]:
            stuck = True
        elif stuck and 0 in mouse["newButtons"]:
            stuck = False
        buttons = [b for b in mouse["buttons"] if not (stuck and b == 0)]
        action = noop()
        for key in keyboard["keys"]:
            key = key.removeprefix("key.keyboard.")
            if key in KEYS:
                action[KEYS[key]] = 1
        action["camera"] = [float(mouse["dy"])*.15, float(mouse["dx"])*.15]
        action.update(attack=int(0 in buttons), use=int(1 in buttons), pickItem=int(2 in buttons))
        slot = integer(row["hotbar"], "hotbar")
        if slot > 8:
            raise ValueError("VPT hotbar must be zero-based 0..8")
        if slot != last_hotbar:
            action[f"hotbar.{slot+1}"] = 1
        last_hotbar = slot
        if type(row["isGuiOpen"]) is not bool:
            raise ValueError("Missing/invalid VPT GUI flag")
        result.append(Tick(index, integer(row["tick"], "tick"),
                           integer(row["serverTick"], "serverTick") if "serverTick" in row else None,
                           integer(row["milli"], "milli") if "milli" in row else None,
                           normalize_native(action), row["isGuiOpen"], str(video), index))
    return result


class ArrayUnpickler(pickle.Unpickler):
    """Permit only primitives and NumPy arrays used by MineStudio chunks."""
    def find_class(self, module, name):
        import numpy as np
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            from importlib import import_module
            return getattr(import_module("numpy.core.multiarray"), name)
        raise pickle.UnpicklingError(f"Forbidden pickle global {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent IDs forbidden")


def read_chunk(path):
    raw = Path(path).read_bytes()
    if len(raw) > 8*1024*1024:
        raise ValueError("Action/metadata chunk exceeds 8 MiB")
    return ArrayUnpickler(io.BytesIO(raw)).load()


def load_source(spec, base):
    resolve = lambda value: (base / value).resolve()
    required = ("id", "episode", "split_group", "split", "format")
    if any(not isinstance(spec.get(k), str) or not spec[k] for k in required):
        raise ValueError(f"Source requires {required}")
    files = []
    if spec["format"] == "vpt":
        video, action_file = resolve(spec["video"]), resolve(spec["actions"])
        rows = [json.loads(line) for line in action_file.read_text().splitlines() if line.strip()]
        info = probe_video(str(video))
        if info["frames"] not in (len(rows), len(rows)+1):
            raise ValueError("VPT video/action frame counts disagree")
        ticks = vpt_ticks(rows, video)
        files = [video, action_file]
        notes = ["No idle-frame filtering; original controls and ticks retained.",
                 "Initial stuck-attack correction and hotbar change pulses follow the VPT converter."]
    elif spec["format"] == "minestudio_chunks":
        if spec.get("timing_verified") is not True or not spec.get("timing_evidence"):
            raise ValueError("MineStudio source needs verified timing and evidence")
        map_path = resolve(spec["timing_map"])
        mapping = json.loads(map_path.read_text())
        by_frame = {}
        for item in mapping:
            frame = integer(item["frame_index"], "frame_index")
            if frame in by_frame:
                raise ValueError("Duplicate timing-map frame")
            by_frame[frame] = item
        files = [map_path]
        ticks = []
        # Local episode indices can differ between modalities; the extraction
        # manifest must identify the joined episode and each chunk's frame start.
        for chunk in sorted(spec["chunks"], key=lambda c: c["start_frame"]):
            start = integer(chunk["start_frame"], "start_frame")
            video, action_file, meta_file = [resolve(chunk[k]) for k in ("video", "actions", "metadata")]
            actions, metadata = read_chunk(action_file), read_chunk(meta_file)
            required_keys = set(BUTTONS) - {"ESC", "swapHands", "pickItem"}
            if not required_keys.issubset(actions) or "camera" not in actions:
                raise ValueError("Incomplete native env_action fields")
            length = len(metadata)
            if any(len(a) != length for a in actions.values()) or probe_video(str(video))["frames"] != length:
                raise ValueError("MineStudio modality lengths disagree")
            for offset in range(length):
                frame = start+offset
                if frame not in by_frame:
                    raise ValueError(f"Missing original timing for converted frame {frame}")
                item, meta = by_frame[frame], metadata[offset]
                if type(meta.get("isGuiOpen")) is not bool:
                    raise ValueError("Missing/invalid MineStudio GUI flag")
                native = {key: array[offset].tolist() for key,array in actions.items()}
                ticks.append(Tick(frame, integer(item["tick"], "tick"),
                    integer(item["server_tick"], "server_tick") if item.get("server_tick") is not None else None,
                    integer(item["wall_time_ms"], "wall_time_ms") if item.get("wall_time_ms") is not None else None,
                    normalize_native(native), meta["isGuiOpen"], str(video), offset))
            files.extend((video, action_file, meta_file))
        notes = ["Original idle frames may be absent; gaps are rejected, never filled.",
                 "Public native action conversion omits ESC/swapHands/pickItem; exactness is relative to retained controls."]
    else:
        raise ValueError("Unknown trajectory format")
    if not ticks or any(b.tick <= a.tick or b.frame_index <= a.frame_index for a,b in zip(ticks,ticks[1:])):
        raise ValueError("Trajectory must have unique, increasing frame indices and ticks")
    provenance = {k: spec[k] for k in required}
    provenance.update(timing_evidence=spec.get("timing_evidence", "original_vpt_tick_fields"),
                      revision=spec.get("revision"), notes=notes,
                      files=[{"path": str(p), "sha256": sha256(p)} for p in dict.fromkeys(files)])
    return ticks, provenance
