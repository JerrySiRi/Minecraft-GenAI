"""Finite history with explicit padding and no privileged observation fields."""

from collections import deque
from copy import deepcopy
from .contracts import ROLLOUT_CONDITIONS, Action, ExecutedAction, PolicyInput


class HistoryBuffer:
    def __init__(self, *, primitive_history=False):
        self.primitive_history = primitive_history
        self.frames = deque(maxlen=16 if primitive_history else 3)
        self.actions = deque(maxlen=16 if primitive_history else 2)

    def reset(self, image):
        self.frames.clear()
        self.actions.clear()
        self.frames.append((0, deepcopy(image)))

    def append(self, executed: ExecutedAction, image, intermediate_images=()):
        if not self.frames or executed.start_step != self.frames[-1][0]:
            raise ValueError("History must contain contiguous executed actions")
        if not 1 <= executed.executed_steps <= 4:
            raise ValueError("Invalid executed action length")
        if self.primitive_history:
            if len(intermediate_images) != executed.executed_steps - 1:
                raise ValueError("Primitive history requires every intermediate observation")
            for offset, frame in enumerate(intermediate_images, 1):
                self.frames.append((executed.start_step + offset, deepcopy(frame)))
        self.actions.append(executed)
        self.frames.append((executed.start_step + executed.executed_steps, deepcopy(image)))

    def build_input(self, task_text: str, condition: str) -> PolicyInput:
        if condition not in ROLLOUT_CONDITIONS or not self.frames:
            raise ValueError("Reset history and supply a valid condition first")
        if (condition in ("T16", "G16")) != self.primitive_history:
            raise ValueError("The frame window and primitive-step history must agree")
        frames = list(self.frames)
        missing = self.frames.maxlen - len(frames)
        validity = [False] * missing + [True] * len(frames)
        frames = [frames[0]] * missing + frames
        window_actions = ()
        if condition == "G16":
            first_step = frames[0][0]
            window_actions = tuple(a for a in self.actions if a.start_step + a.executed_steps > first_step)
        actions = list(self.actions)[-2:]
        action_valid = tuple([False] * (2 - len(actions)) + [True] * len(actions))
        actions = [ExecutedAction(Action(), 0, 0)] * (2 - len(actions)) + actions
        if condition in ("B0", "B1", "G1"):
            frames, validity = frames[-1:], validity[-1:]
        return PolicyInput(task_text, condition, tuple(deepcopy(f[1]) for f in frames),
                           tuple(f[0] for f in frames), tuple(validity),
                           tuple(actions), action_valid, window_actions)
