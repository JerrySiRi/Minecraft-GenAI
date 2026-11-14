"""Run one real Minecraft development episode, with wait or Qwen control."""

import argparse
import json
from pathlib import Path
from .contracts import Action, CONDITIONS, MAX_STEPS
from .env_factory import make_env
from .evaluation.runner import run_episode
from .tasks.definitions import TASKS


class WaitPolicy:
    metadata = {"name": "wait_smoke_test", "is_research_baseline": False}

    def predict(self, value):
        return ("effect: uncertain\n" if value.condition == "M" else "") + Action().to_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="collect_dirt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--condition", choices=CONDITIONS, default="B0")
    parser.add_argument("--policy", choices=("wait", "qwen"), default="wait")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= MAX_STEPS:
        parser.error(f"Steps must be between 1 and {MAX_STEPS}")
    if args.output.exists():
        parser.error("Output already exists; select a new attempt directory")
    if args.policy == "qwen" and ((args.condition == "B0" and args.adapter) or
                                 (args.condition != "B0" and not args.adapter)):
        parser.error("B0 must be frozen; B1/B2/M require a trained adapter")
    from .runtime import exclusive_runtime
    with exclusive_runtime():
        return execute(args)


def execute(args):
    if args.policy == "qwen":
        from .policies.qwen_policy import QwenPolicy
        policy = QwenPolicy(args.model, adapter=args.adapter)
    else:
        policy = WaitPolicy()
    env = make_env(TASKS[args.task], args.seed)
    try:
        result = run_episode(env, policy, TASKS[args.task], condition=args.condition,
                             seed=args.seed, max_steps=args.steps, output=args.output)
    finally:
        env.close()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
