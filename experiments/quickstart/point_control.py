"""Exercise the grounded controller with operator-selected full-frame pixels."""

import argparse
import json
from pathlib import Path

from experiments.effect_control.contracts import ParsedOutput
from experiments.effect_control.env_factory import make_env
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.policies.visual_harness import grounding_to_action
from experiments.effect_control.runtime import exclusive_runtime
from experiments.effect_control.tasks.definitions import TASKS


class PointPolicy:
    def __init__(self, output):
        self.output = output
        self.metadata = {"strategy": "operator_points", "display_label": "Visual point control"}

    def predict(self, value):
        step = value.frame_steps[-1]
        frame = self.output / "frames" / f"{step:06d}.png"
        while True:
            print(f"Inspect {frame}", flush=True)
            parts = input("mine/pickup/approach X Y or wait/search > ").strip().split()
            if parts in (["wait"], ["search"]):
                intent, point = parts[0], None
                break
            try:
                intent, x, y = parts
                point = [int(x), int(y)]
                if intent in ("mine", "pickup", "approach") and 0 <= point[0] < 448 and 0 <= point[1] < 252:
                    break
            except ValueError:
                pass
            print("Enter an intent and a pixel in the 448 x 252 frame.")
        target = "drop" if intent == "pickup" else "block" if point else "none"
        choice = {"target": target, "point": point, "intent": intent}
        action, phase = grounding_to_action(choice)
        self.last_metrics = {"grounding": choice, "harness_phase": phase}
        return ParsedOutput(json.dumps(choice), action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    task = TASKS["collect_dirt"]
    with exclusive_runtime():
        env = make_env(task, args.seed)
        try:
            result = run_episode(env, PointPolicy(args.output), task, condition="G16",
                                 seed=args.seed, max_steps=args.steps, output=args.output)
        finally:
            env.close()
    print(json.dumps(result))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
