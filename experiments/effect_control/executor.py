"""Execute bounded actions without hidden recovery or extra no-ops."""

from copy import deepcopy
from typing import Callable
from .actions import step_action
from .contracts import ACTION_STEPS, Action, ExecutedAction, ExecutionResult, Transition


class ActionExecutor:
    def __init__(self, env, *, action_steps=ACTION_STEPS):
        if getattr(env, "action_type", "env") != "env":
            raise ValueError("The executor requires the native env action space")
        self.env = env
        if type(action_steps) is not int or action_steps not in (1, 4):
            raise ValueError("Action duration must be one or four simulator steps")
        self.action_steps = action_steps

    def execute(self, action: Action, image, start_step: int, remaining_steps: int,
                observer: Callable[[Transition], bool | str] | None = None) -> ExecutionResult:
        if type(start_step) is not int or start_step < 0:
            raise ValueError("start_step must be a nonnegative integer")
        if type(remaining_steps) is not int or remaining_steps <= 0:
            raise ValueError("There must be at least one remaining simulator step")
        transitions = []
        before = deepcopy(image)
        reason = None
        for offset in range(min(self.action_steps, remaining_steps)):
            submitted = step_action(action, self.env.noop_action(), offset,
                                    action_steps=self.action_steps)
            snapshot = deepcopy(submitted)
            obs, reward, terminated, truncated, info = self.env.step(submitted)
            after = deepcopy(obs["image"])
            transition = Transition(start_step + offset, before, snapshot, after,
                                    float(reward), bool(terminated), bool(truncated),
                                    deepcopy(info))
            transitions.append(transition)
            observation_result = observer(transition) if observer else False
            before = deepcopy(after)
            if isinstance(observation_result, str) and observation_result:
                reason = observation_result
            elif observation_result:
                reason = "success"
            elif terminated:
                reason = "environment_terminated"
            elif truncated:
                reason = "environment_truncated"
            elif offset + 1 == remaining_steps:
                reason = "step_limit"
            if reason:
                break
        executed = ExecutedAction(action, start_step, len(transitions))
        return ExecutionResult(executed, tuple(transitions), reason)
