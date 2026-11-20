"""Project four native controls into the evaluation action vocabulary."""

from collections import Counter
from dataclasses import dataclass, asdict
import math

from ..actions import parse_output, step_action
from ..contracts import ACTION_STEPS, ANGLES, MOVES, Action

BUTTONS = ("forward", "back", "left", "right", "attack", "use", "jump",
           "sprint", "sneak", "inventory", "drop", "ESC", "swapHands", "pickItem") + tuple(f"hotbar.{i}" for i in range(1, 10))
UNSUPPORTED = ("sprint", "sneak", "inventory", "drop", "ESC", "swapHands", "pickItem")
KEYS = {"w": "forward", "s": "back", "a": "left", "d": "right", "space": "jump",
        "left.shift": "sneak", "left.control": "sprint", "e": "inventory",
        "q": "drop", "escape": "ESC", "f": "swapHands"}
KEYS.update({str(i): f"hotbar.{i}" for i in range(1, 10)})


def noop():
    return {**dict.fromkeys(BUTTONS, 0), "camera": [0., 0.]}


def normalize_native(action):
    """Validate supplied controls; adapters check their required source fields."""
    result = noop()
    if "camera" not in action:
        raise ValueError("Missing camera control")
    for key, value in action.items():
        if key == "camera":
            if len(value) != 2 or any(not math.isfinite(float(v)) for v in value):
                raise ValueError("Camera must contain two finite values")
            result[key] = [float(v) for v in value]
        elif key in BUTTONS:
            if value not in (0, 1):
                raise ValueError(f"Nonbinary control: {key}")
            result[key] = int(value)
        else:
            raise ValueError(f"Unrecognized native control: {key}")
    return result


@dataclass(frozen=True)
class GroupingConfig:
    # Pilot tolerances, not a claim of equivalent game outcomes.
    camera_path_error_degrees: float = 2.5
    movement_mismatch_steps: int = 1

    def __post_init__(self):
        if not math.isfinite(self.camera_path_error_degrees) or self.camera_path_error_degrees < 0:
            raise ValueError("Camera tolerance must be finite and nonnegative")
        if type(self.movement_mismatch_steps) is not int or self.movement_mismatch_steps not in (0, 1):
            raise ValueError("Movement tolerance must be zero or one tick")


def project_controls(controls, config=GroupingConfig()):
    if len(controls) != ACTION_STEPS:
        return {"accepted": False, "reasons": ["incomplete_four_tick_group"]}
    rows = [normalize_native(row) for row in controls]
    reasons = []
    if any(row[key] for row in rows for key in UNSUPPORTED):
        reasons.append("unsupported_control")
    if any(row[key] != rows[0][key] for row in rows for key in ("attack", "use", "jump")):
        reasons.append("interaction_button_change")
    if any(row["attack"] and row["use"] for row in rows):
        reasons.append("simultaneous_attack_and_use")
    move_names = {frozenset(keys): name for name, keys in MOVES.items()}
    moves = [move_names.get(frozenset(k for k in ("forward", "back", "left", "right") if row[k])) for row in rows]
    if None in moves:
        reasons.append("contradictory_movement")
    move, frequency = Counter(moves).most_common(1)[0]
    if ACTION_STEPS - frequency > config.movement_mismatch_steps:
        reasons.append("movement_change_exceeds_tolerance")
    slots = [i for i in range(1, 10) if rows[0][f"hotbar.{i}"]]
    if len(slots) > 1 or any(row[f"hotbar.{i}"] for row in rows[1:] for i in range(1, 10)):
        reasons.append("hotbar_not_first_tick_pulse")
    totals = [sum(row["camera"][axis] for row in rows) for axis in range(2)]
    angles = [min(ANGLES, key=lambda a: (abs(a-total), abs(a), a)) for total in totals]
    cumulative, errors = [0., 0.], []
    for index, row in enumerate(rows):
        cumulative = [cumulative[a] + row["camera"][a] for a in range(2)]
        errors.append([cumulative[a] - angles[a] * (index+1) / ACTION_STEPS for a in range(2)])
    max_error = max(abs(v) for error in errors for v in error)
    if max_error > config.camera_path_error_degrees + 1e-8:
        reasons.append("camera_path_error_exceeds_tolerance")
    quality = {"movement_mismatch_steps": ACTION_STEPS-frequency,
               "camera_path_error_degrees": max_error, "camera_final_error_degrees": errors[-1]}
    if reasons:
        return {"accepted": False, "reasons": reasons, "quality": quality}
    action = Action(move, *angles, bool(rows[0]["attack"]), bool(rows[0]["use"]), bool(rows[0]["jump"]), slots[0] if slots else None)
    parsed = parse_output(action.to_text(), "B2")
    if not parsed.valid or parsed.action != action:
        raise AssertionError("Projected action failed the evaluation parser")
    # Expansion uses the real executor mapping, including hotbar and durations.
    expanded = [step_action(action, noop(), i) for i in range(ACTION_STEPS)]
    exact = all(all(abs(a-b) <= 1e-8 for a,b in zip(row["camera"], expected["camera"]))
                and all(row[k] == expected[k] for k in BUTTONS) for row,expected in zip(rows,expanded))
    quality["kind"] = "exact_controls" if exact else "approximate_controls"
    return {"accepted": True, "reasons": [], "action": asdict(action),
            "action_text": action.to_text(), "quality": quality, "original_controls": rows}
