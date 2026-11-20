# Algorithm Interface and Integration Guide

Implement a Python object with `predict(value: PolicyInput) -> str` to connect an algorithm to the experiment. The runtime owns Minecraft initialization, action execution, finite observation history, success evaluation, and recording. The policy receives the task text, RGB images, and executed-action history, and returns one strictly formatted decision.

Current protocol: **`effect-control-dev-v1`**, defined in [the package entry point](../../experiments/effect_control/__init__.py). This guide describes the implemented development interface. Dataset conversion and training APIs are still planned; the [development plan](effect_control_development_plan.md) defines their research requirements.

## Start without Minecraft

From the repository root, with Python 3.10 or newer:

```bash
python -m experiments.effect_control.examples.policy_adapter
python -m unittest discover -s experiments/effect_control/tests -v
```

The [example adapter](../../experiments/effect_control/examples/policy_adapter.py) checks 12 combinations of experimental condition and history warm-up state using only the standard library. Its frame sentinels test alignment and masks; they do not validate image preprocessing or model inference. It always returns a neutral action and is not a research baseline. The test suite runs portable protocol checks on Windows and additional process-supervision checks on Linux. For these additional checks, use the installed Linux environment with `psutil` available.

## Policy entry point and lifecycle

```python
from experiments.effect_control.contracts import Action, PolicyInput

class MyPolicy:
    metadata = {"name": "my_policy", "checkpoint": "describe-your-checkpoint"}

    def predict(self, value: PolicyInput) -> str:
        # Replace this neutral decision with model inference.
        action = Action().to_text()
        return "effect: uncertain\n" + action if value.condition == "M" else action
```

The runner calls `predict` synchronously once per decision. Return a Python string, not an `Action`, dictionary, token array, or coroutine. An optional JSON-serializable `metadata` dictionary is saved once per episode; an optional `last_metrics` dictionary is saved per decision. Include model/checkpoint identity and inference settings in metadata. Model loading is the policy constructor's responsibility.

The runner resets its own history and evaluator before each episode. It does **not** call a policy `reset()` method: instantiate a fresh adapter or explicitly clear its state before passing it to a new episode. Do not retain additional conversational, recurrent, or KV-cache history across calls for the finite-history experiment. The adapter may cache model weights and preprocessing constants.

## Input contract

The authoritative dataclasses are in [contracts.py](../../experiments/effect_control/contracts.py); history assembly is in [history.py](../../experiments/effect_control/history.py).

| `PolicyInput` field | Type and meaning |
| --- | --- |
| `task_text` | `str`; natural-language goal |
| `condition` | `B0`, `B1`, `B2`, or `M` |
| `images` | Tuple of RGB frames, oldest first; live simulator arrays have shape `(252, 448, 3)`, `uint8`. The supplied Qwen adapter also accepts PIL images of size `(448, 252)` |
| `frame_steps` | Tuple of primitive simulator-step indices aligned with `images`; initial image is step 0 |
| `frame_valid` | Boolean tuple aligned with `images`; false means repeated padding, not another observation |
| `previous_actions` | Exactly two `ExecutedAction` records, oldest first |
| `action_valid` | Exactly two booleans; false marks a padding action |

Each `ExecutedAction` contains `action: Action`, `start_step: int`, and `executed_steps: int`. Actual execution can be shorter than four steps because of the remaining budget, success, or environment termination. Padding records have a neutral `Action`, `start_step=0`, and `executed_steps=0`; use the mask to distinguish them from a real wait.

| Condition | Images per call | Action history | Output | Model requirement |
| --- | --- | --- | --- | --- |
| B0 | Current image | Last two executed actions | Action | Frozen base model |
| B1 | Current image | Last two executed actions | Action | Trained action adapter |
| B2 | Last three decision-boundary images | Last two executed actions | Action | Trained history-conditioned action adapter |
| M | Same three images as B2 | Same two actions as B2 | Previous-action effect, then action | Trained effect-and-action adapter |

For B2/M at the first three decision boundaries:

| Current step | `frame_steps` | `frame_valid` | `action_valid` |
| --- | --- | --- | --- |
| 0 | `(0, 0, 0)` | `(False, False, True)` | `(False, False)` |
| 4 | `(0, 0, 4)` | `(False, True, True)` | `(False, True)` |
| 8 | `(0, 4, 8)` | `(True, True, True)` | `(True, True)` |

These are decision-boundary images, not three consecutive primitive frames. At step 8, the most recent action starts at step 4 and explains the transition from image 4 to image 8. M predicts that **previous executed action's visible effect**, then chooses the action beginning at step 8. With no valid previous action, use `uncertain`.

Inventory, coordinates, voxels, rewards, task success, and evaluator state are absent from `PolicyInput`. Raw telemetry is recorded for evaluation and auditing only. Do not load those fields into model prompts or use the evaluation files to choose actions. Every condition uses the same full RGB framing, action vocabulary, and execution budget.

## Exact output syntax

B0/B1/B2 return exactly one line, with this field order and spacing:

```text
action: move=forward; pitch=0; yaw=5; attack=0; use=0; jump=0; hotbar=none
```

M returns exactly two lines:

```text
effect: uncertain
action: move=none; pitch=0; yaw=0; attack=1; use=0; jump=0; hotbar=none
```

| Field | Allowed values and semantics |
| --- | --- |
| `move` | `none`, `forward`, `back`, `left`, `right`, `forward_left`, `forward_right`, `back_left`, `back_right`; relative to the current view |
| `pitch` | Continuous numbers from `-180` to `180` degrees total across the action interval; positive looks down |
| `yaw` | Same continuous range; positive turns right |
| `attack`, `use`, `jump` | Text `0` or `1`; `attack=1` and `use=1` cannot be combined |
| `hotbar` | `none` or `1` through `9`; selects a slot with a pulse on the first primitive step |
| `effect` | M only: `progress`, `stalled`, or `uncertain` |

Use `Action(...).to_text()` when producing decisions programmatically. Its Python button fields are booleans and its empty hotbar value is `None`. Do not emit Markdown fences, explanations, reordered fields, extra JSON, or extra lines. The parser strips surrounding whitespace but otherwise requires the schema above. Definitions and validation are in [actions.py](../../experiments/effect_control/actions.py).

`progress` requires visible task progress caused by the previous action; `stalled` requires visible evidence that progress failed; use `uncertain` when evidence is insufficient. The final annotation rubric and training-label pipeline are still pending. They must use the previous-action timing above and the same finite visual context as the model.

## Execution and error behavior

One decision normally executes four primitive steps. Movement and buttons are held throughout them. Camera totals are divided by four; a `yaw=20` decision sends four `+5` degree increments. A two-step budget tail sends only two such increments, not two `+10` increments. Continuous attack across decisions has no inserted release step. Hotbar selection is not repeated on the remaining three steps.

For native one-tick dataset actions, pass `action_steps=1` to `run_episode` (or
`ActionExecutor`) and to `QwenPolicy` when using it. The full camera delta is then
applied in one tick. The runner rejects a declared policy/executor duration mismatch.

The cap is 600 primitive steps, normally 150 decisions. Initialization and settling occur before task step zero and are excluded. Execution stops at first observed success, death/termination, truncation, or budget exhaustion, including inside an action. The [executor](../../experiments/effect_control/executor.py) records the actual duration.

Malformed text becomes a neutral wait, increments `invalid_outputs`, and consumes the ordinary step budget. There is no corrective model re-prompt. An exception from the policy or simulator becomes an infrastructure error. A non-string return violates the API and may raise during parsing; it is not a supported invalid-text fallback.

## Run an adapter in the simulator

The verified local backend uses dedicated Ubuntu 22.04, Python 3.10, Java 8, and the dependencies in [the runtime guide](../../experiments/effect_control/README.md). Host Windows is suitable for protocol development. The provisioning scripts assume the documented dedicated account and `/opt/minestudio-runtime` layout; review that layout before using them on another machine. Engine assets and model weights are not stored in Git.

After provisioning, the existing supervised Qwen entry point is:

```bash
export MINESTUDIO_DIR=/opt/minestudio-runtime/assets
export HF_HOME=/opt/minestudio-runtime/huggingface
python -m experiments.effect_control.launch --task collect_dirt --seed 42 \
  --policy qwen --condition B0 --steps 20 \
  --output /opt/minestudio-runtime/runs/my-b0-check
```

To load a trained adapter, select `--condition B1`, `B2`, or `M` and provide `--adapter /path/to/adapter`. B0 rejects an adapter; the trained conditions require one. Model class, processor, finite prompt, deterministic generation, and LoRA loading are implemented in [qwen_policy.py](../../experiments/effect_control/policies/qwen_policy.py). Preserve B2/M input equivalence when modifying that adapter.

A custom Python policy connects to the same episode runner:

```python
from pathlib import Path
from experiments.effect_control.env_factory import make_env
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.examples.policy_adapter import ExamplePolicy
from experiments.effect_control.runtime import exclusive_runtime
from experiments.effect_control.tasks.definitions import TASKS

# Replace ExamplePolicy with your own adapter. This example intentionally waits.
task = TASKS["collect_dirt"]
with exclusive_runtime():
    policy = ExamplePolicy()
    env = make_env(task, seed=42)
    try:
        result = run_episode(env, policy, task, condition="B0", seed=42,
                             max_steps=20, output=Path("output/my-adapter-check"))
    finally:
        env.close()
print(result["status"], result["success"])
```

Use a new output directory each time. This direct API example has no parent watchdog. `launch.py` currently exposes `wait`, `qwen`, and `recipe`, not an arbitrary plugin path. For a separate model worker, reuse its `supervise(command_factory, output, ...)` and `isolated_environment(directory, source_assets)` functions with the existing lock/deadline/cleanup rules; do not assume `--policy my_policy` exists. The CLI enforces frozen/trained adapter rules; a custom direct caller is responsible for applying the same research conditions. Custom policies should keep `is_research_baseline=False` until their condition and checkpoint provenance have been reviewed.

## Task and result contracts

| Task ID | Success target |
| --- | --- |
| `collect_oak_logs` | Mine and collect at least four new oak logs |
| `collect_dirt` | Mine and collect at least four new dirt blocks |
| `dig3_fill1` | Excavate all three original cells beneath the spawn, then leave only the bottom cell filled with dirt |

Task fixtures and text are in [tasks/definitions.py](../../experiments/effect_control/tasks/definitions.py). These artificial arenas have passed fixed-script checks on seeds 42 and 43. They are not the final held-out terrain distribution. Collection uses a conservative lower bound from mining, pickup, placement/use, and inventory changes. Digging requires observed full excavation before the final geometry. Native cumulative counters can lag physical state; [the validation report](startup_stability_and_task_validation.md) explains the independent placement audit.

| Worker `result.json` status | `success` | Interpretation |
| --- | --- | --- |
| `completed` | `true` | Evaluator observed task success |
| `completed` | `false` | Episode completed without success; remains a task failure |
| `infrastructure_error` | `null` | Policy/runtime exception; inspect `exception.json` and worker logs |
| `evaluation_unavailable` | `null` | Required evidence unavailable; not an ordinary task failure |

The supervisor accepts only a clean worker exit with a `completed` result and boolean success. Other outcomes are retained as infrastructure attempts; it permits at most three attempts and never retries a completed task failure. Its `summary.json` uses `task_success` and identifies the selected attempt. Exit code zero means the run completed, not that the task succeeded.

## Recorded data and algorithm handoff

With the launcher, the episode directory is `attempt-00/episode/`; later infrastructure attempts have separate directories.

| File | Consumer and alignment |
| --- | --- |
| `metadata.json` | Protocol, task/condition/seed/budget, policy identity, source/config hashes |
| `frames/000000.png` | Initial observation; frame `s` is the observation at primitive step `s` |
| `decisions.jsonl` | Decision index, start step, input frame indices/masks, previous executed actions, raw model text, parsed action/effect, parse error, latency |
| `executions.jsonl` | Matching decision index, actual start/duration, stop reason |
| `transitions.jsonl` | Zero-based primitive `step_index`; before frame `s`, native action, after frame `s+1`, termination flags |
| `telemetry.jsonl`, `evaluator.jsonl` | Evaluation-only state at step `s+1`; never policy input |
| `result.json` | Status, nullable success, steps/decisions, invalid-output count, latencies, metrics |

For offline algorithm work, join each decision's recorded `frame_steps` to frames and its decision index to the corresponding execution. Use `executed_steps` and masks from the logs. Do not reconstruct actions from the requested four-step duration or infer M labels from future frames. These raw rollout files are not yet a finalized SFT dataset: converter, grouped splits, effect labels, collator masks/losses, training scripts, manifest scheduling, and metric aggregation remain development work.

An adapter handoff should include its implementation under `experiments/effect_control/policies/`, model/checkpoint identity and processor settings, supported condition, exact output formatting, and an invocation using the shared runner. For a trained condition, provide the reloadable adapter path plus training/split/label provenance. Checkpoints stay outside Git. Run the protocol tests and the hardware-independent example before GPU integration. Changes to image history, action syntax/timing, effect semantics, task success, or budgets require a coordinated protocol-version update and matching parser/executor/recording/tests/documentation changes.
