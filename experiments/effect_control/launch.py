"""Bounded isolated attempts; completed task failures are never retried."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .runtime import exclusive_runtime, runtime_root
from .tasks.definitions import TASKS


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def stop_owned_processes(owned):
    """Only processes observed under this worker, with PID-reuse protection."""
    import psutil
    live = []
    for pid, created in owned.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE:
                live.append(process)
                process.terminate()
        except psutil.NoSuchProcess:
            pass
    def wait_for_exit(processes, timeout):
        # Some WSL kernels reject pidfd_open for exiting descendants. Poll procfs
        # instead of psutil.wait_procs, retaining identity and zombie checks.
        deadline = time.monotonic() + timeout
        while True:
            remaining = []
            for process in processes:
                try:
                    if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                        remaining.append(process)
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    remaining.append(process)
            if not remaining or time.monotonic() >= deadline:
                return remaining
            processes = remaining
            time.sleep(0.05)
    remaining = wait_for_exit(live, 2)
    for process in remaining:
        try:
            process.kill()
        except psutil.Error:
            pass
    remaining = wait_for_exit(remaining, 2)
    return [process.pid for process in remaining]


def run_attempt(command, directory, environment, *, startup_timeout, episode_timeout):
    import psutil
    started = time.monotonic()
    ready_at = None
    owned = {}
    timeout_kind = None
    cleanup_error = None
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
        root = psutil.Process(process.pid)
        owned[root.pid] = root.create_time()
        try:
            while process.poll() is None:
                try:
                    for child in root.children(recursive=True):
                        owned[child.pid] = child.create_time()
                except psutil.Error:
                    pass
                now = time.monotonic()
                if ready_at is None and (directory / "episode/initial_telemetry.json").exists():
                    ready_at = now
                if ready_at is None and now - started > startup_timeout:
                    timeout_kind = "startup_timeout"
                    break
                if ready_at is not None and now - ready_at > episode_timeout:
                    timeout_kind = "episode_timeout"
                    break
                time.sleep(0.1)
        finally:
            # Let Popen reap its own child; psutil must not consume that exit status.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            owned.pop(process.pid, None)
            try:
                cleanup_remaining = stop_owned_processes(owned)
            except (OSError, psutil.Error) as exc:
                cleanup_error = f"{type(exc).__name__}: {exc}"
                cleanup_remaining = list(owned)
    result_path = directory / "episode/result.json"
    result = None
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text())
        except (ValueError, OSError):
            pass
    completed = (not timeout_kind and not cleanup_error and not cleanup_remaining
                 and process.returncode == 0 and isinstance(result, dict)
                 and result.get("status") == "completed" and type(result.get("success")) is bool)
    outcome = {
        "status": "completed" if completed else "infrastructure_error",
        "task_success": result["success"] if completed else None,
        "reason": timeout_kind or ("cleanup_failed" if cleanup_error or cleanup_remaining else
                                    None if completed else "worker_failed_or_invalid_result"),
        "exit_code": process.returncode, "elapsed_seconds": time.monotonic() - started,
        "startup_seconds": ready_at - started if ready_at is not None else None,
        "worker_result": result, "owned_processes": list(owned),
        "cleanup_remaining": cleanup_remaining, "cleanup_error": cleanup_error,
    }
    write_json(directory / "attempt.json", outcome)
    return outcome


def isolated_environment(directory, source_assets):
    # Every attempt gets separate MineRL locks, reset bookkeeping, and temporary worlds.
    assets = directory / "assets"
    assets.mkdir()
    (assets / "engine").symlink_to(source_assets / "engine", target_is_directory=True)
    if (source_assets / "runtime").exists():
        shutil.copytree(source_assets / "runtime", assets / "runtime")
    return {**os.environ, "MINESTUDIO_DIR": str(assets),
            "MINESTUDIO_DIAGNOSTICS_DIR": str(directory / "diagnostics"),
            "MALMO_MINECRAFT_OUTPUT_LOGDIR": str(directory)}


def supervise(command_factory, output, *, max_attempts=3, startup_timeout=180,
              episode_timeout=1800, environment_factory=None):
    if not 1 <= max_attempts <= 3 or any(not isfinite(t) or t <= 0 for t in (startup_timeout, episode_timeout)):
        raise ValueError("Use 1-3 attempts and positive deadlines")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    attempts = []
    summary = {"status": "infrastructure_error", "task_success": None, "attempts": attempts,
               "startup_timeout": startup_timeout, "episode_timeout": episode_timeout,
               "max_attempts": max_attempts}
    for index in range(max_attempts):
        directory = output / f"attempt-{index:02d}"
        directory.mkdir()
        environment = environment_factory(directory) if environment_factory else os.environ.copy()
        outcome = run_attempt(command_factory(directory / "episode"), directory, environment,
                              startup_timeout=startup_timeout, episode_timeout=episode_timeout)
        attempts.append({"directory": directory.name, **outcome})
        if outcome["status"] == "completed":
            summary.update(status="completed", task_success=outcome["task_success"], selected_attempt=index)
        write_json(output / "summary.json", summary)
        print(json.dumps({"attempt": index, "status": outcome["status"],
                          "task_success": outcome["task_success"], "reason": outcome["reason"]}), flush=True)
        if outcome["status"] == "completed" or outcome["cleanup_remaining"] or outcome["cleanup_error"]:
            break
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", choices=("wait", "qwen", "recipe"), default="wait")
    parser.add_argument("--condition", choices=("B0", "B1", "B2", "M"), default="B0")
    parser.add_argument("--steps", type=int, help="Wait/Qwen budget (default: 20); recipes use their action-list length")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--episode-timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.policy == "recipe" and args.steps is not None:
        parser.error("Recipe budgets are fixed by their action lists; omit --steps")
    if args.steps is None:
        args.steps = 20
    if args.output.exists() or not 1 <= args.steps <= 600:
        parser.error("Use a new output directory and a 1-600 step budget")
    if not 1 <= args.max_attempts <= 3 or any(not isfinite(t) or t <= 0 for t in (args.startup_timeout, args.episode_timeout)):
        parser.error("Use 1-3 attempts and positive deadlines")
    if args.policy == "recipe" and (args.condition != "B0" or args.adapter):
        parser.error("Recipes are validation only and cannot represent trained conditions")
    if args.policy == "qwen" and ((args.condition == "B0" and args.adapter) or
                                  (args.condition != "B0" and not args.adapter)):
        parser.error("B0 must be frozen; B1/B2/M require a trained adapter")
    def command(episode):
        module = "validation.run" if args.policy == "recipe" else "run"
        result = [sys.executable, "-u", "-m", f"experiments.effect_control.{module}",
                  "--task", args.task, "--seed", str(args.seed), "--output", str(episode)]
        if args.policy != "recipe":
            result += ["--policy", args.policy, "--condition", args.condition, "--steps", str(args.steps),
                       "--model", args.model]
            if args.adapter:
                result += ["--adapter", args.adapter]
        return result
    assets = runtime_root()
    with exclusive_runtime():
        summary = supervise(command, args.output, max_attempts=args.max_attempts,
                            startup_timeout=args.startup_timeout, episode_timeout=args.episode_timeout,
                            environment_factory=lambda path: isolated_environment(path, assets))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
