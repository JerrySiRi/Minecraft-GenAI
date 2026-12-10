"""A sequential development runner with explicit budgets and durable logs."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback

from .. import PROTOCOL_VERSION
from ..actions import parse_output
from ..contracts import ACTION_STEPS, ROLLOUT_CONDITIONS, MAX_STEPS
from ..env_factory import read_telemetry
from ..executor import ActionExecutor
from ..history import HistoryBuffer
from ..tasks.evaluators import make_evaluator
from .episode_guard import EpisodeGuard


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def save_png(image, path):
    from PIL import Image
    (image if isinstance(image, Image.Image) else Image.fromarray(image)).save(path)


def source_metadata():
    root = Path(__file__).resolve().parents[3]
    if (root / ".git").exists():
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
        revision = commit.stdout.strip() if commit.returncode == 0 else None
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    else:
        commit_path, status_path = root / ".source-commit", root / ".source-status"
        revision = commit_path.read_text().strip() if commit_path.exists() else None
        dirty = bool(status_path.read_text().strip()) if status_path.exists() else None
    digest = hashlib.sha256()
    for path in sorted((root / "experiments" / "effect_control").rglob("*")):
        if path.is_file() and path.suffix in {".py", ".sh", ".txt"}:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return {"code_commit": revision, "code_dirty": dirty,
            "protocol_source_sha256": digest.hexdigest()}


class EpisodeRecorder:
    def __init__(self, output: Path, frame_writer=save_png):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "frames").mkdir()
        self.frame_writer = frame_writer

    def write_json(self, name, value):
        # Atomic replacement prevents a partially written result from looking complete.
        path = self.output / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    def append(self, name, value):
        with (self.output / name).open("a", encoding="utf-8") as file:
            file.write(json.dumps(json_value(value), allow_nan=False) + "\n")

    def frame(self, step, image):
        name = f"frames/{step:06d}.png"
        self.frame_writer(image, self.output / name)
        return name


def trajectory_turn(index, metrics, decision, execution):
    """Reconstruct the chat with episode-relative RGB paths and append observed consequences."""
    messages = []
    frames = iter(metrics["history_frame_steps"])
    for message in metrics["messages"]:
        content = message["content"]
        if isinstance(content, list):
            content = [({**part, "image": f"frames/{next(frames):06d}.png"}
                        if part["type"] == "image" else part) for part in content]
        messages.append({**message, "content": content})
    messages.append({"role": "assistant", "content": decision.raw_text})
    generation = {k: metrics[k] for k in ("model_calls", "input_tokens", "generated_tokens", "final_tokens",
                                         "reasoning_tokens", "reasoning_complete", "reasoning_forced_close")
                  if k in metrics}
    record = execution.executed
    end = record.start_step + record.executed_steps
    return {"decision_index": index, "start_step": record.start_step, "messages": messages,
            "valid": decision.valid, "error": decision.error, "generation": generation,
            "grounding_pixels": metrics["grounding"],
            "phase": metrics["harness_phase"], "executed": asdict(record),
            "primitive_actions": [t.action for t in execution.transitions],
            "next_step": end, "next_image": f"frames/{end:06d}.png", "stop_reason": execution.stop_reason}


def run_episode(env, policy, task, *, condition="B0", seed=0, max_steps=MAX_STEPS,
                output: Path, frame_writer=save_png, action_steps=ACTION_STEPS):
    if condition not in ROLLOUT_CONDITIONS or type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("Invalid condition or step budget")
    if type(action_steps) is not int or action_steps not in (1, 4):
        raise ValueError("Action duration must be one or four simulator steps")
    if getattr(policy, "action_steps", action_steps) != action_steps:
        raise ValueError("Policy prompt and executor action durations disagree")
    recorder = EpisodeRecorder(output, frame_writer)
    config = {"task": asdict(task), "condition": condition, "seed": seed,
              "max_steps": max_steps, "protocol": PROTOCOL_VERSION,
              "action_steps": action_steps,
              "runtime": getattr(env, "effect_control_runtime", {}),
              "policy": getattr(policy, "metadata", {"class": type(policy).__name__}),
              "episode_guard": "v1: death, unexpected relocation, development-arena exit"}
    canonical = json.dumps(config, sort_keys=True)
    recorder.write_json("metadata.json", {
        **config, "config_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        **source_metadata(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "development_validation_not_benchmark",
    })
    started = time.perf_counter()
    steps, decisions, invalid = 0, 0, 0
    latencies = []
    evaluator = None
    history = HistoryBuffer(primitive_history=condition in ("T16", "G16"))
    reason = "step_limit"
    status, error = "completed", None
    try:
        obs, info = env.reset()
        baseline = read_telemetry(info, require_blocks=bool(task.target_column))
        evaluator = make_evaluator(task, baseline)
        episode_guard = EpisodeGuard(info, task)
        recorder.frame(0, obs["image"])
        recorder.write_json("initial_telemetry.json", {k: v for k, v in info.items() if k != "pov"})
        history.reset(obs["image"])
        executor = ActionExecutor(env, action_steps=action_steps)

        def observe(transition):
            nonlocal steps
            steps = transition.step_index + 1
            image_path = recorder.frame(steps, transition.after_image)
            recorder.append("transitions.jsonl", {
                "step_index": transition.step_index,
                "before_image": f"frames/{transition.step_index:06d}.png",
                "after_image": image_path, "action": transition.action,
                "reward": transition.reward, "terminated": transition.terminated,
                "truncated": transition.truncated,
            })
            telemetry = {k: v for k, v in transition.info.items() if k != "pov"}
            recorder.append("telemetry.jsonl", {"step": steps, "info": telemetry})
            boundary = episode_guard.check(transition.info)
            if boundary:
                recorder.append("boundaries.jsonl", {"step": steps, "reason": boundary})
                return boundary
            evaluation = evaluator.update(read_telemetry(transition.info, require_blocks=bool(task.target_column)))
            recorder.append("evaluator.jsonl", {"step": steps, **asdict(evaluation)})
            return evaluation.success

        while steps < max_steps:
            value = history.build_input(task.text, condition)
            tick = time.perf_counter()
            text = policy.predict(value)
            elapsed = time.perf_counter() - tick
            latencies.append(elapsed)
            parsed = parse_output(text, condition)
            invalid += int(not parsed.valid)
            start_step = steps
            # Save the decision before execution so an engine crash retains its trigger.
            recorder.append("decisions.jsonl", {
                "decision_index": decisions, "start_step": start_step,
                "frame_steps": value.frame_steps, "frame_valid": value.frame_valid,
                "previous_actions": [asdict(a) for a in value.previous_actions],
                "action_valid": value.action_valid, "raw_text": parsed.raw_text, "effect": parsed.effect,
                "parse_error": parsed.error, "action": asdict(parsed.action), "latency_seconds": elapsed,
                "model_metrics": getattr(policy, "last_metrics", {}),
            })
            decisions += 1
            execution = executor.execute(parsed.action, obs["image"], start_step,
                                         max_steps - steps, observe)
            recorder.append("executions.jsonl", {
                "decision_index": decisions - 1, **asdict(execution.executed),
                "stop_reason": execution.stop_reason,
            })
            metrics = getattr(policy, "last_metrics", {})
            if "messages" in metrics and "grounding" in metrics:
                recorder.append("trajectory.jsonl", trajectory_turn(decisions - 1, metrics, parsed, execution))
            intermediate = [t.after_image for t in execution.transitions[:-1]] if history.primitive_history else ()
            history.append(execution.executed, execution.last_image, intermediate)
            obs = {"image": execution.last_image}
            if execution.stop_reason:
                reason = execution.stop_reason
                break
        if not evaluator.result.available:
            status, reason = "evaluation_unavailable", evaluator.result.reason
    except Exception as exc:
        status, reason, error = "infrastructure_error", "exception", f"{type(exc).__name__}: {exc}"
        recorder.write_json("exception.json", {"error": error, "traceback": traceback.format_exc()})
        if steps == 0 and getattr(env, "info", None):
            try:
                recorder.write_json("failed_initialization_telemetry.json",
                                    {k: v for k, v in env.info.items() if k != "pov"})
            except (OSError, TypeError, ValueError):
                pass  # Preserve the original exception if diagnostic telemetry cannot be serialized.
    result = {
        "status": status, "success": evaluator.result.success if evaluator and status == "completed" else None,
        "stop_reason": reason, "error": error, "task_id": task.task_id,
        "condition": condition, "seed": seed, "steps": steps, "decisions": decisions,
        "policy": config["policy"],
        "invalid_outputs": invalid, "latencies_seconds": latencies,
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": evaluator.result.metrics if evaluator else {},
    }
    recorder.write_json("result.json", result)
    return result
