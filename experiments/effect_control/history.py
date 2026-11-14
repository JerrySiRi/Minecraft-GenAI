"""Finite history with explicit padding and no privileged observation fields."""

from collections import deque
from copy import deepcopy
from .contracts import CONDITIONS, Action, ExecutedAction, PolicyInput


class HistoryBuffer:
    def __init__(self):
        self.frames = deque(maxlen=3)
        self.actions = deque(maxlen=2)

    def reset(self, image):
        self.frames.clear()
        self.actions.clear()
        self.frames.append((0, deepcopy(image)))

    def append(self, executed: ExecutedAction, image):
        if not self.frames or executed.start_step != self.frames[-1][0]:
            raise ValueError("History must contain contiguous executed actions")
        if not 1 <= executed.executed_steps <= 4:
            raise ValueError("Invalid executed action length")
        self.actions.append(executed)
        self.frames.append((executed.start_step + executed.executed_steps, deepcopy(image)))

    def build_input(self, task_text: str, condition: str) -> PolicyInput:
        if condition not in CONDITIONS or not self.frames:
            raise ValueError("Reset history and supply a valid condition first")
        frames = list(self.frames)
        missing = 3 - len(frames)
        validity = [False] * missing + [True] * len(frames)
        frames = [frames[0]] * missing + frames
        actions = list(self.actions)
        action_valid = tuple([False] * (2 - len(actions)) + [True] * len(actions))
        actions = [ExecutedAction(Action(), 0, 0)] * (2 - len(actions)) + actions
        if condition in ("B0", "B1"):
            frames, validity = frames[-1:], validity[-1:]
        return PolicyInput(task_text, condition, tuple(deepcopy(f[1]) for f in frames),
                           tuple(f[0] for f in frames), tuple(validity),
                           tuple(actions), action_valid)
