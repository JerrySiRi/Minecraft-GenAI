"""Execute a fixed development recipe through the real experiment executor."""

import argparse
import json
from pathlib import Path
from ..env_factory import make_env
from ..evaluation.runner import run_episode
from ..runtime import exclusive_runtime
from ..tasks.definitions import TASKS
from .recipes import RecipePolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    policy = RecipePolicy(args.task)
    with exclusive_runtime():
        env = make_env(TASKS[args.task], args.seed)
        try:
            result = run_episode(env, policy, TASKS[args.task], seed=args.seed,
                                 max_steps=min(600, len(policy.actions) * 4), output=args.output)
        finally:
            env.close()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
