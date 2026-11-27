"""Event evidence and four-tick action reconstruction on the unfiltered original timeline."""
from collections import Counter, deque

import numpy as np

from approach import approach_windows, route_boundaries
from scan import ATTACK, INVALID, USE

FPS = 20
PAIR_GAP = 60
LEAD = 40
TAIL = 4
MERGE_GAP = 100
HORIZON = 600
ANGLE_BINS = np.array([-20.0, -5.0, 0.0, 5.0, 20.0])
MOVE_NAMES = {
    0: "none",
    1: "forward",
    2: "back",
    4: "left",
    8: "right",
    5: "forward_left",
    9: "forward_right",
    6: "back_left",
    10: "back_right",
}


def delta(series):
    return np.diff(series.astype(np.int64), prepend=int(series[0]))


def timeline(data):
    ticks = delta(data["tick"])
    clock = delta(data["server"])
    breaks = (ticks != 1) | (clock < 0)
    for name in (
        "oak_mine",
        "oak_pick",
        "oak_use",
        "oak_drop",
        "dirt_mine",
        "dirt_pick",
        "dirt_use",
        "dirt_drop",
        "grass_mine",
    ):
        breaks |= delta(data[name]) < 0
    breaks[0] = True
    return np.cumsum(breaks)


def camera(values):
    path = np.cumsum(values.astype(np.float64) * 0.15)
    if not np.isfinite(path).all():
        return None
    target = ANGLE_BINS[np.argmin(np.abs(ANGLE_BINS - path[-1]))]
    if np.max(np.abs(path - target * np.arange(1, 5) / 4)) > 1.0:
        return None
    return int(target)


def action(data, t, epoch):
    if t < 1 or t + 4 >= len(epoch) or epoch[t - 1] != epoch[t + 4]:
        return None
    view = slice(t, t + 4)
    ctrl = data["control"][view]
    held = int(ctrl[0])
    if held & INVALID or held & ATTACK and held & USE or not np.all(ctrl == held):
        return None
    move = MOVE_NAMES.get(held & 15)
    if move is None:
        return None
    slots = data["slot"][view]
    selected = data["select"][view]
    if not (0 <= slots[0] <= 8 and np.all(slots == slots[0]) and np.all(selected[1:] == 0)):
        return None
    if selected[0] and selected[0] != slots[0] + 1:
        return None
    slot = int(slots[0] + 1) if selected[0] or slots[0] != data["slot"][t - 1] else None
    pitch, yaw = camera(data["dy"][view]), camera(data["dx"][view])
    if pitch is None or yaw is None:
        return None
    return {
        "move": move,
        "pitch": pitch,
        "yaw": yaw,
        "attack": bool(held & ATTACK),
        "use": bool(held & USE),
        "jump": bool(held & 16),
        "hotbar": slot,
    }


def clean_pairs(data, item, epoch):
    mined, picked, used, dropped = (
        delta(data[item + "_" + kind]) for kind in ("mine", "pick", "use", "drop")
    )
    grass = delta(data["grass_mine"]) if item == "dirt" else np.zeros_like(mined)
    inventory = data[item + "_inv"]
    barrier = (used > 0) | (dropped > 0) | (grass > 0)
    barrier |= (data["control"] & INVALID) != 0
    # Keep an ambiguous pickup from being reused for a later match in the same region.
    reasons = Counter()
    examples = {}

    def reject(reason, quantity, frame):
        reasons[reason] += quantity
        examples.setdefault(reason, frame)

    unmatched = deque()
    pairs = []
    last_competing = -PAIR_GAP - 1
    for t in np.flatnonzero(
        (mined != 0) | (picked != 0) | barrier | np.r_[True, np.diff(epoch) != 0]
    ):
        t = int(t)
        if t == 0 or epoch[t] != epoch[t - 1]:
            unmatched.clear()
            last_competing = -PAIR_GAP - 1
            continue
        if barrier[t]:
            unmatched.clear()
            if grass[t] > 0 or used[t] > 0 or dropped[t] > 0:
                last_competing = t
            if picked[t] > 0:
                reject("competing_event_or_unsupported_control", int(picked[t]), t)
            continue
        while unmatched and t - unmatched[0] > PAIR_GAP:
            unmatched.popleft()
        if mined[t] > 0:
            unmatched.extend([t] * min(64, int(mined[t])))
        quantity = int(picked[t])
        if quantity <= 0:
            continue
        if len(unmatched) < quantity or t - last_competing <= PAIR_GAP:
            reject("ambiguous_or_unmatched_pickup", quantity, t)
            unmatched.clear()
            continue
        origins = [unmatched.popleft() for _ in range(quantity)]
        start = origins[0]
        if inventory[t] - inventory[max(0, start - 1)] < quantity:
            reject("inventory_gain_unconfirmed", quantity, t)
            continue
        for origin in origins:
            attack_start = max(0, origin - 10)
            if not np.any(data["control"][attack_start : origin + 1] & ATTACK):
                reject("no_recent_attack", 1, t)
                continue
            pairs.append((origin, t))
    return pairs, barrier, reasons, examples


def groups_for(pairs, barrier, epoch):
    groups = []
    for mine, pick in pairs:
        if groups:
            first = groups[-1][0][0]
            prev = groups[-1][-1][1]
            if (
                epoch[first] == epoch[pick]
                and mine - prev <= MERGE_GAP
                and pick - first + 1 <= HORIZON
                and not np.any(barrier[min(prev, mine) : max(prev, mine) + 1])
            ):
                groups[-1].append((mine, pick))
                continue
        groups.append([(mine, pick)])
    return groups


def clipped_bounds(group, barrier, epoch):
    first, last = group[0][0], group[-1][1]
    lo = max(0, first - LEAD, last + 1 - HORIZON)
    hi = min(len(epoch), last + 1 + TAIL, lo + HORIZON)
    while lo < first and (epoch[lo] != epoch[first] or np.any(barrier[lo:first])):
        lo += 1
    while hi > last + 1 and (epoch[hi - 1] != epoch[last] or np.any(barrier[last + 1 : hi])):
        hi -= 1
    return lo, hi


def filter_source(data):
    epoch = timeline(data)
    cuts = route_boundaries(data, epoch) if "gui" in data and "interactions" in data else None
    memo = {}

    def mapped(t):
        if t not in memo:
            memo[t] = action(data, t, epoch)
        return memo[t]

    clips = []
    rejects = []
    for item, task in (("oak", "collect_oak_logs"), ("dirt", "collect_dirt")):
        pairs, barriers, reasons, examples = clean_pairs(data, item, epoch)
        seen = set()
        for group in groups_for(pairs, barriers, epoch):
            # An evaluation episode stops on its fourth newly collected item.
            # Keep simultaneous pickups together and omit the rest of this bout.
            if len(group) >= 4:
                fourth_tick = group[3][1]
                group = [pair for pair in group if pair[1] <= fourth_tick]
            start, end = clipped_bounds(group, barriers, epoch)
            if len(group) >= 4:
                end = min(end, group[-1][1] + 1)
            accepted = []
            for t in range(((start + 8 + 3) // 4) * 4, end - 3, 4):
                if any(f in seen for f in range(t, t + 4)):
                    continue
                # Train only actions near a supported mine/pick pair, including immediate approaches.
                relevant = [(m, p) for m, p in group if m - LEAD <= t < p]
                if not relevant:
                    continue
                target = mapped(t)
                if target is None or target["use"]:
                    continue
                if target["attack"] and not any(t <= m for m, p in relevant):
                    continue
                if not any(
                    [
                        target["move"] != "none",
                        target["pitch"],
                        target["yaw"],
                        target["attack"],
                        target["jump"],
                        target["hotbar"],
                    ]
                ):
                    continue
                history = [mapped(t - 8), mapped(t - 4)]
                if None in history:
                    continue
                accepted.append(
                    {
                        "frame": t,
                        "frame_indices": [t - 8, t - 4, t],
                        "history": history,
                        "action": target,
                        "phase": "collection",
                    }
                )
                seen.update(range(t, t + 4))
            mine = group[0][0]
            travel = (
                approach_windows(data, mine, max(0, end - HORIZON), cuts, mapped, seen)
                if cuts is not None
                else None
            )
            if travel:
                start = min(start, travel["start"])
                for w in travel["windows"]:
                    seen.update(range(w["frame"], w["frame"] + 4))
                accepted = sorted([*accepted, *travel.pop("windows")], key=lambda w: w["frame"])
            if not accepted:
                rejects.append(
                    (
                        task,
                        start,
                        end,
                        "No compatible four-tick target with two compatible history actions.",
                    )
                )
                continue
            count = len(group)
            first, last = group[0][0], group[-1][1]
            mined = int(data[item + "_mine"][last] - data[item + "_mine"][max(0, first - 1)])
            pickups = int(data[item + "_pick"][last] - data[item + "_pick"][max(0, first - 1)])
            gain = int(data[item + "_inv"][last] - data[item + "_inv"][max(0, first - 1)])
            strong = count >= 4 and pickups == count and mined >= count and gain >= 4
            clips.append(
                {
                    "task": task,
                    "start": start,
                    "end": end,
                    "tier": "four_item_evidence" if strong else "collection_subskill",
                    "pairs": group,
                    "windows": accepted,
                    "approach": travel,
                    "evidence": f"{count} paired mining/pickup unit(s); inventory change {gain:+d}. "
                    + ("Four-item collection evidence." if strong else "Collection subskill."),
                }
            )
        for reason, t in examples.items():
            rejects.append(
                (
                    task,
                    max(0, t - LEAD),
                    min(len(epoch), t + 21),
                    f"Pickup at frame {t}: {reason.replace('_',' ')}. {reasons[reason]} affected item(s) in this source.",
                )
            )
    placements = np.flatnonzero(delta(data["dirt_use"]) > 0)
    if len(placements):
        t = int(placements[0])
        rejects.append(
            (
                "dig3_fill1",
                max(0, t - 60),
                min(len(epoch), t + 21),
                f"{len(placements)} dirt-use event tick(s). No designated-column voxel history to verify three empty cells and bottom-only refill.",
            )
        )
    return clips, rejects
