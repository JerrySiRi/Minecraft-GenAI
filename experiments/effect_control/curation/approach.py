"""Select travel leading to a verified collection site on the original tick timeline."""
import numpy as np

from scan import USE


def route_boundaries(data, epoch):
    # A sprint may be useful context even though the executor cannot supervise it.
    # A menu or a different mining, crafting, pickup, placement or combat event ends a route.
    jumps = np.hypot(np.diff(data["x"]), np.diff(data["z"])) > 2
    jumps |= np.abs(np.diff(data["y"])) > 3
    cuts = np.r_[True, (np.diff(epoch) != 0) | (np.diff(data["interactions"]) != 0) | jumps]
    return cuts | data["gui"].astype(bool) | ((data["control"] & USE) != 0)


def approach_windows(data, mine, floor, cuts, mapped, occupied):
    """Only retain long approaches with actual reconstructable decisions away from the site."""
    breaks = np.flatnonzero(cuts[floor:mine])
    if len(breaks):
        floor += int(breaks[-1]) + 1
    if mine - floor < 12:
        return None
    x, z = data["x"][floor : mine + 1], data["z"][floor : mine + 1]
    distance = np.hypot(x - x[-1], z - z[-1])
    step = np.hypot(np.diff(x), np.diff(z))
    remaining_walk = np.r_[np.cumsum(step[::-1], dtype=float)[::-1], 0]
    starts = np.flatnonzero((distance >= 6) & (distance >= 0.5 * remaining_walk))
    if not len(starts):
        return None
    # Allow a brief look around at the beginning of the walk.
    furthest = distance[starts].max()
    first = int(starts[np.flatnonzero(distance[starts] >= furthest - 0.5)[0]])
    start = floor + first
    best = []
    for offset in range(4):
        windows = []
        first_target = start + 8 + (offset - start) % 4
        for t in range(first_target, mine - 3, 4):
            i = t - floor
            if distance[i] < 4 or any(f in occupied for f in range(t, t + 4)):
                continue
            # Permit turns and short detours when the subsequent two seconds close the gap.
            if distance[i] - distance[i : i + 41].min() < 0.3:
                continue
            target = mapped(t)
            if not target or target["attack"] or target["use"]:
                continue
            advancing = (
                target["move"] != "none" and np.hypot(x[i + 4] - x[i], z[i + 4] - z[i]) >= 0.05
            )
            if not (advancing or target["yaw"] or target["pitch"]):
                continue
            history = [mapped(t - 8), mapped(t - 4)]
            if None in history:
                continue
            windows.append(
                {
                    "frame": t,
                    "frame_indices": [t - 8, t - 4, t],
                    "history": history,
                    "action": target,
                    "phase": "approach",
                    "site_distance_blocks": round(float(distance[i]), 2),
                }
            )
        # One grid per route, so shifting the starting tick cannot duplicate a target.
        if len(windows) > len(best):
            best = windows
    if not best:
        return None
    return {
        "start": start,
        "site_frame": mine,
        "start_distance_blocks": round(float(distance[first]), 2),
        "max_supervised_distance_blocks": max(w["site_distance_blocks"] for w in best),
        "windows": best,
    }
