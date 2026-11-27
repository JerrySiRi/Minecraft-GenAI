"""Stream original 20 Hz JSONL; checkpoint task-specific counters and action evidence per recording."""
import hashlib
import time
from pathlib import Path
from struct import Struct

import numpy as np
import requests

try:
    import ujson as decoder
except ImportError:
    import json as decoder

from inventory import ROOT, client
from boundaries import STAT_KEYS

# Fields are channel-major on disk so stable counters and held controls compress well.
NAMES = [
    "tick",
    "server",
    "control",
    "slot",
    "select",
    "dx",
    "dy",
    "x",
    "y",
    "z",
    "pitch",
    "oak_inv",
    "dirt_inv",
    "oak_mine",
    "oak_pick",
    "oak_use",
    "oak_drop",
    "dirt_mine",
    "dirt_pick",
    "dirt_use",
    "dirt_drop",
    "grass_mine",
    "gui",
    "interactions",
]
TYPES = (
    ["i4", "i4", "u2", "i2", "i2", "f4", "f4", "f4", "f4", "f4", "f4", "i4", "i4"]
    + ["i4"] * 9
    + ["u1", "i4"]
)
DT = np.dtype(list(zip(NAMES, TYPES)))
PACK = Struct("<iiHhhffffff" + "i" * 11 + "Bi")
assert PACK.size == DT.itemsize
FIELDS = STAT_KEYS + ("minecraft.mine_block:minecraft.grass_block",)
MOVES = {"w": 1, "s": 2, "a": 4, "d": 8, "space": 16}
ATTACK, USE, INVALID = 32, 64, 128
HOT = {str(n): n for n in range(1, 10)}
COMPETING = tuple(
    "minecraft.mine_block:minecraft." + name
    for name in ("dirt_path", "grass_path", "mycelium", "podzol", "farmland")
)


def cache_file(out, ident):
    return out / "records" / f"{ident//500:03}" / f"{ident}.npz"


def compact(row, correction):
    mouse = row["mouse"]
    keyboard = row["keyboard"]
    keys = [k.removeprefix("key.keyboard.") for k in keyboard["keys"]]
    new = [k.removeprefix("key.keyboard.") for k in keyboard.get("newKeys", [])]
    buttons = mouse["buttons"]
    first_click = 0 in mouse.get("newButtons", [])
    if correction is None:
        correction = buttons == [0] and first_click
    elif first_click:
        correction = False
    ctrl = (ATTACK if 0 in buttons and not correction else 0) | (USE if 1 in buttons else 0)
    for k in keys:
        ctrl |= MOVES.get(k, 0)
    # Also exclude unknown held keybindings: rebinding cannot be reconstructed here.
    if (
        row["isGuiOpen"]
        or mouse.get("dwheel", 0)
        or any(b not in (0, 1) for b in buttons)
        or any(k not in MOVES and k not in HOT for k in keys)
        or (ctrl & 3) == 3
        or (ctrl & 12) == 12
    ):
        ctrl |= INVALID
    selections = [HOT[k] for k in new if k in HOT]
    if len(selections) > 1:
        ctrl |= INVALID
    inv = [0, 0]
    for item in row["inventory"]:
        name = item["type"].removeprefix("minecraft:")
        if name == "oak_log":
            inv[0] += item["quantity"]
        elif name == "dirt":
            inv[1] += item["quantity"]
    stats = row["stats"]
    vals = [stats.get(k, 0) for k in FIELDS]
    vals[-1] += sum(stats.get(k, 0) for k in COMPETING)
    interactions = sum(
        v
        for k, v in stats.items()
        if k.startswith(
            (
                "minecraft.mine_block:",
                "minecraft.craft_item:",
                "minecraft.use_item:",
                "minecraft.kill_entity:",
                "minecraft.drop:",
                "minecraft.pickup:",
            )
        )
    )
    result = PACK.pack(
        row["tick"],
        row["serverTick"],
        ctrl,
        row["hotbar"],
        selections[0] if selections else 0,
        mouse["dx"],
        mouse["dy"],
        row["xpos"],
        row["ypos"],
        row["zpos"],
        row["pitch"],
        *inv,
        *vals,
        row["isGuiOpen"],
        interactions,
    )
    return result, correction


def project(lines):
    data = bytearray()
    correction = None
    for n, line in enumerate(lines):
        if not line:
            raise ValueError(f"Empty action record at row {n}")
        entry = decoder.loads(line)
        packed, correction = compact(entry, correction)
        data.extend(packed)
    if not data:
        raise ValueError("No action records")
    return np.frombuffer(data, dtype=DT)


def scan(item):
    ident, source, requested_size, etag, out_path = item
    out = Path(out_path)
    path = cache_file(out, ident)
    last_error = ""
    for retry in range(3):
        try:
            url = ROOT + "data/" + source + ".jsonl"
            resp = client().get(
                url, headers={"If-Match": etag} if etag else {}, stream=True, timeout=(15, 70)
            )
            with resp:
                resp.raise_for_status()
                size = int(resp.headers["Content-Length"])
                if size != requested_size:
                    raise ValueError("Source size changed since inventory")
                digest = hashlib.sha256()
                processed = 0

                def chunks():
                    nonlocal processed
                    pending = b""
                    for chunk in resp.iter_content(512 * 1024):
                        processed += len(chunk)
                        digest.update(chunk)
                        lines = (pending + chunk).split(b"\n")
                        pending = lines.pop()
                        yield from lines
                    if pending:
                        yield pending

                rows = project(chunks())
                if processed != size:
                    raise ValueError("Incomplete action body")
            active = any(
                np.any(np.diff(rows[name].astype(np.int64)) > 0)
                for name in ("oak_mine", "oak_pick", "dirt_mine", "dirt_pick", "dirt_use")
            )
            if active:
                path.parent.mkdir(exist_ok=True, parents=True)
                temp = path.with_suffix(".working")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **{name: rows[name] for name in NAMES})
                temp.replace(path)
            return ident, "ok", len(rows), size, int(active), digest.hexdigest(), None
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return ident, "invalid", 0, 0, None, None, repr(exc)[:500]
        except (OSError, requests.RequestException) as exc:
            last_error = repr(exc)[:500]
            time.sleep(1 + retry)
    return ident, "error", 0, 0, None, None, last_error
