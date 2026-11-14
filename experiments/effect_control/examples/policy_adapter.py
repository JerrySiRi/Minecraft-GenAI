"""Runnable interface example; no model, Minecraft, GPU, or third-party package required.

This neutral policy demonstrates formatting only. Replace predict() with your
model call, preserving the shared PolicyInput and text-output contracts.
"""

import json

from .. import PROTOCOL_VERSION
from ..actions import parse_output
from ..contracts import Action, CONDITIONS, ExecutedAction, PolicyInput
from ..history import HistoryBuffer


class ExamplePolicy:
    metadata = {"name": "neutral_interface_example", "is_research_baseline": False}

    def predict(self, value: PolicyInput) -> str:
        # A real adapter consumes value.images and the valid history fields here.
        action_text = Action().to_text()
        if value.condition == "M":
            return "effect: uncertain\n" + action_text
        return action_text


def check_interface():
    policy, history = ExamplePolicy(), HistoryBuffer()
    # Sentinels test ordering and masks only; they are not simulator RGB images.
    history.reset("frame-0")
    checks = []
    for decision in range(3):
        for condition in CONDITIONS:
            value = history.build_input("Mine and collect four new dirt blocks.", condition)
            output = policy.predict(value)
            if not parse_output(output, condition).valid:
                raise AssertionError(f"Invalid {condition} adapter output")
            expected_steps = ((0, 0, 0), (0, 0, 4), (0, 4, 8))[decision]
            expected_valid = ((False, False, True), (False, True, True), (True, True, True))[decision]
            if condition in ("B0", "B1"):
                expected_steps, expected_valid = expected_steps[-1:], expected_valid[-1:]
            if value.frame_steps != expected_steps or value.frame_valid != expected_valid:
                raise AssertionError("Unexpected frame alignment")
            if value.action_valid != ((False, False), (False, True), (True, True))[decision]:
                raise AssertionError("Unexpected action padding")
            checks.append({"condition": condition, "frame_steps": value.frame_steps,
                           "frame_valid": value.frame_valid, "action_valid": value.action_valid})
        if decision < 2:
            history.append(ExecutedAction(Action(), decision * 4, 4), f"frame-{(decision + 1) * 4}")
    return {"protocol": PROTOCOL_VERSION, "passed_cases": len(checks), "cases": checks}


if __name__ == "__main__":
    print(json.dumps(check_interface(), indent=2))
