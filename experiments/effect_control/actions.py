"""Strict text parsing and the shared decision-to-step action mapping."""

import re
from .contracts import ACTION_STEPS, ROLLOUT_CONDITIONS, EFFECTS, MOVES, Action, ParsedOutput

_ACTION = re.compile(
    r"action: move=(\w+); pitch=(-?\d+); yaw=(-?\d+); "
    r"attack=([01]); use=([01]); jump=([01]); hotbar=(none|[1-9])"
)


def parse_output(text: str | ParsedOutput, condition: str) -> ParsedOutput:
    if condition not in ROLLOUT_CONDITIONS:
        raise ValueError("Unknown experimental condition")
    if isinstance(text, ParsedOutput):
        return text
    lines = text.strip().splitlines()
    effect = None
    if condition == "M":
        if len(lines) != 2 or lines[0] not in {f"effect: {e}" for e in EFFECTS}:
            return ParsedOutput(text, Action(), error="invalid_effect_format")
        effect = lines[0][8:]
    elif len(lines) != 1:
        return ParsedOutput(text, Action(), error="invalid_action_format")
    match = _ACTION.fullmatch(lines[-1]) if lines else None
    if not match:
        return ParsedOutput(text, Action(), effect, "invalid_action_format")
    move, pitch, yaw, attack, use, jump, hotbar = match.groups()
    try:
        action = Action(move, int(pitch), int(yaw), attack == "1", use == "1",
                        jump == "1", None if hotbar == "none" else int(hotbar))
    except ValueError as exc:
        return ParsedOutput(text, Action(), effect, str(exc))
    return ParsedOutput(text, action, effect)


def step_action(action: Action, noop: dict, offset: int) -> dict:
    """Camera angles are totals over four steps; hotbar selection is a pulse."""
    from copy import deepcopy
    if not 0 <= offset < ACTION_STEPS:
        raise ValueError("Invalid action offset")
    result = deepcopy(noop)
    for key in ("forward", "back", "left", "right", "sneak", "sprint", "inventory",
                "attack", "use", "jump", "drop", "ESC"):
        if key in result:
            result[key] = 0
    for key in MOVES[action.move]:
        result[key] = 1
    result.update(attack=int(action.attack), use=int(action.use), jump=int(action.jump))
    result["camera"] = [action.pitch / ACTION_STEPS, action.yaw / ACTION_STEPS]
    for slot in range(1, 10):
        result[f"hotbar.{slot}"] = int(offset == 0 and action.hotbar == slot)
    return result
