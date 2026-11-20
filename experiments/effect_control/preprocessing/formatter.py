"""Small, model-independent bridge from a dataset sample to chat messages.

Read format_example first. This example supervises the next action only; teacher
annotations stay in the dataset until their output protocol is agreed. It does
not implement token-level loss masks, batching, training, or simulator execution.
"""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from string import Template

from ..contracts import MOVES, Action
from .actions import UNSUPPORTED, normalize_native
from .dataset import decode_rgb


@dataclass(frozen=True)
class FormatterConfig:
    system_prompt: str
    user_template: str
    image_size: tuple = (448, 252)

    def __post_init__(self):
        size = tuple(self.image_size)
        if len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
            raise ValueError("image_size must be positive width/height")
        object.__setattr__(self, "image_size", size)
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ValueError("A nonempty system prompt is required")
        template = Template(self.user_template)
        names = set()
        for match in template.pattern.finditer(self.user_template):
            if match.group("invalid") is not None:
                raise ValueError("Invalid user template")
            name = match.group("named") or match.group("braced")
            if name:
                names.add(name)
        if names != {"task", "history", "action_contract"}:
            raise ValueError("User template needs exactly task, history, action_contract placeholders")


def load_config(path=None):
    """Prompt paths are relative to the JSON config, not the current directory."""
    path = Path(path) if path else Path(__file__).with_name("prompts") / "example.json"
    data = json.loads(path.read_text())
    system = path.parent / data.pop("system_prompt_file")
    user = path.parent / data.pop("user_prompt_file")
    return FormatterConfig(system.read_text().strip(), user.read_text().strip(), **data)


def action_text(native):
    """Use the existing executor format, keeping camera deltas unrounded."""
    native = normalize_native(native)
    unsupported = [key for key in UNSUPPORTED if native[key]]
    if unsupported:
        raise ValueError(f"Controls not supported by the executor: {', '.join(unsupported)}")
    pressed = {key for key in ("forward", "back", "left", "right") if native[key]}
    move = next((name for name, keys in MOVES.items() if set(keys) == pressed), None)
    if move is None:
        raise ValueError("Contradictory movement cannot be represented by move")
    slots = [i for i in range(1, 10) if native[f"hotbar.{i}"]]
    if len(slots) > 1:
        raise ValueError("Multiple hotbar selections cannot be represented by hotbar")
    return Action(move, *native["camera"], bool(native["attack"]), bool(native["use"]),
                  bool(native["jump"]), slots[0] if slots else None).to_text()


def format_input(model_input, config=None):
    """Format only observable input; the target and source metadata aren't read.

    Both offline and live callers can use this function after supplying the same
    input structure. Image placeholders match the returned image references.
    """
    config = config or load_config()
    refs, ticks, valid = (model_input[key] for key in ("images", "frame_ticks", "frame_valid"))
    previous, action_valid = (model_input[key] for key in ("previous_actions", "action_valid"))
    if not refs or not len(refs) == len(ticks) == len(valid) or len(previous) != len(action_valid):
        raise ValueError("Image/history lengths do not match their masks")
    if any(type(v) is not bool for v in [*valid, *action_valid]) or not valid[-1]:
        raise ValueError("Masks must be boolean and the current frame must be valid")
    selected = [(ref, tick) for ref, tick, ok in zip(refs, ticks, valid) if ok]
    frame_ticks = [tick for _, tick in selected]
    if any(type(t) is not int for t in frame_ticks) or frame_ticks != sorted(set(frame_ticks)):
        raise ValueError("Valid frames need increasing original ticks")
    task = model_input["task_text"]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Task text is required")
    history = []
    for record, ok in zip(previous, action_valid):
        if not ok:
            continue
        start, duration = record["start_tick"], record["duration_ticks"]
        if type(start) is not int or type(duration) is not int or duration != 1 or start >= ticks[-1]:
            raise ValueError("Previous actions must be known one-tick actions before the current frame")
        history.append(f"tick {start}, duration 1 tick: {action_text(record['action'])}")
    if [r["start_tick"] for r, ok in zip(previous, action_valid) if ok] != sorted(
            set(r["start_tick"] for r, ok in zip(previous, action_valid) if ok)):
        raise ValueError("Previous actions must have increasing ticks")
    contract = (
        "Choose one next action lasting exactly 1 simulator tick.\n"
        "Output exactly one line in this format, substituting allowed values:\n"
        + Action().to_text() + "\n"
        + "move: " + ", ".join(MOVES) + ".\n"
        "pitch and yaw: continuous numbers from -180 to 180 degrees over that one tick. "
        "Positive pitch looks down; positive yaw turns right. "
        "attack, use and jump: 0 or 1; do not combine attack and use. hotbar: none or 1 through 9.\n"
        "No explanation or additional fields."
    )
    content = []
    for i, (_, tick) in enumerate(selected):
        content.extend([
            {"type": "text", "text": f"Screenshot {i + 1}: tick {tick} ({tick - ticks[-1]:+d} ticks from current)."},
            {"type": "image"},
        ])
    content.append({"type": "text", "text": Template(config.user_template).substitute(
        task=task, history="\n".join(history) if history else "No previous actions supplied.",
        action_contract=contract)})
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": config.system_prompt}]},
            {"role": "user", "content": content},
        ],
        "images": deepcopy([ref for ref, _ in selected]),
        "image_size": list(config.image_size),
    }


def format_example(sample, config=None):
    """Dataset sample -> input messages/images and a separate executor-format target."""
    config = config or load_config()
    target = sample["target"]
    if type(target["duration_ticks"]) is not int or target["duration_ticks"] != 1:
        raise ValueError("This example formatter requires one-tick targets")
    if target["loss_mask"].get("action") is not True:
        raise ValueError("No valid action supervision for this sample")
    return {
        **format_input(sample["input"], config),
        "target_text": action_text(target["action"]),
        "duration_ticks": 1,
        "sample_id": sample["id"],
        "context_id": sample["context_id"],
        "source": deepcopy(sample["source"]),
    }


def load_images(root, formatted):
    """Decode ordered PIL RGB images for a model processor or the preview."""
    from PIL import Image
    size = tuple(formatted["image_size"])
    return [Image.frombytes("RGB", size, decode_rgb(root, ref, size)) for ref in formatted["images"]]
