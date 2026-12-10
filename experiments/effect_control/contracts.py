"""Shared contracts. PolicyInput deliberately excludes environment telemetry."""

from dataclasses import dataclass, field
from typing import Any

MOVES = {
    "none": (), "forward": ("forward",), "back": ("back",),
    "left": ("left",), "right": ("right",),
    "forward_left": ("forward", "left"),
    "forward_right": ("forward", "right"),
    "back_left": ("back", "left"), "back_right": ("back", "right"),
}
# Retained for the legacy four-tick exporter, not a parser restriction.
ANGLES = (-20, -5, 0, 5, 20)
CONDITIONS = ("B0", "B1", "B2", "M")
ROLLOUT_CONDITIONS = (*CONDITIONS, "T16", "G1", "G16")
EFFECTS = ("progress", "stalled", "uncertain")
ACTION_STEPS = 4
MAX_STEPS = 600


@dataclass(frozen=True)
class Action:
    move: str = "none"
    pitch: float = 0
    yaw: float = 0
    attack: bool = False
    use: bool = False
    jump: bool = False
    hotbar: int | None = None

    def __post_init__(self):
        if self.move not in MOVES:
            raise ValueError("Unknown movement")
        # Match MineRL's native camera range; decimals are not quantized.
        if any(type(v) not in (int, float) or not -180 <= v <= 180 for v in (self.pitch, self.yaw)):
            raise ValueError("Camera angles must be finite numbers between -180 and 180 degrees")
        if any(type(v) is not bool for v in (self.attack, self.use, self.jump)):
            raise ValueError("Button values must be booleans")
        if self.attack and self.use:
            raise ValueError("Attack and use cannot be combined")
        if self.hotbar is not None and (type(self.hotbar) is not int or not 1 <= self.hotbar <= 9):
            raise ValueError("Hotbar must be None or an integer from 1 to 9")

    def to_text(self) -> str:
        slot = "none" if self.hotbar is None else str(self.hotbar)
        # Keep old integer spellings while preserving full decimal precision.
        pitch, yaw = (str(int(v)) if v == int(v) else str(v) for v in (self.pitch, self.yaw))
        return (f"action: move={self.move}; pitch={pitch}; yaw={yaw}; "
                f"attack={int(self.attack)}; use={int(self.use)}; "
                f"jump={int(self.jump)}; hotbar={slot}")


@dataclass(frozen=True)
class ParsedOutput:
    raw_text: str
    action: Action
    effect: str | None = None
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class ExecutedAction:
    action: Action
    start_step: int
    executed_steps: int


@dataclass(frozen=True)
class PolicyInput:
    task_text: str
    condition: str
    images: tuple[Any, ...]
    frame_steps: tuple[int, ...]
    frame_valid: tuple[bool, ...]
    previous_actions: tuple[ExecutedAction, ExecutedAction]
    action_valid: tuple[bool, bool]
    window_actions: tuple[ExecutedAction, ...] = ()


@dataclass(frozen=True)
class Transition:
    step_index: int  # Zero-based action index; after_image is at step_index + 1.
    before_image: Any
    action: dict[str, Any]
    after_image: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class ExecutionResult:
    executed: ExecutedAction
    transitions: tuple[Transition, ...]
    stop_reason: str | None

    @property
    def last_image(self):
        return self.transitions[-1].after_image


@dataclass(frozen=True)
class Evaluation:
    success: bool
    available: bool = True
    reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
