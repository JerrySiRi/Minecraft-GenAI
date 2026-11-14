# MineStudio Effect Conditioned Visual Control Development Plan

The project asks whether explicitly identifying the visible effect of the previous action improves Minecraft control beyond supplying the same observation history. Qwen2.5-VL-3B-Instruct predicts an effect label and then the next action. MineStudio supplies the simulator, trajectory tools, and baseline integrations; the experiment adds a task protocol, four-step executor, finite history, effect supervision, Qwen training, and evaluation.

The first delivery is a reproducible control loop: initialize a specified task and seed, execute an action for four simulator steps, return correctly aligned images, record the actions actually executed, and evaluate the outcome. Validate this loop before scaling data collection or training.

## Baseline and implementation status

| Item | Value |
| --- | --- |
| Plan date | November 14, 2026, America/New_York |
| Upstream repository | [CraftJarvis/MineStudio](https://github.com/CraftJarvis/MineStudio) |
| Reviewed upstream commit | `278aa8553668d591339dbf30d281594ed06ee882` |
| Declared package version | `1.1.5` |
| Checkout | `GenAI/project/MineStudio` |
| Development branch | `codex/effect-control-plan` |
| Implementation entry point | [Experiment README](../../experiments/effect_control/README.md) |
| Documentation language | English for all project documentation, comments, and run reports |

The checkout is a shallow clone containing all tracked files at the upstream revision. Engine assets, weights, and datasets are separate downloads. The initial implementation covers protocol contracts, strict action parsing, four-step execution, finite history, conservative evaluators, development arenas, a sequential recorder, and a Qwen inference adapter. The README and runtime report distinguish tested behavior from pending integration and research milestones.

The subsequent stability slice adds isolated supervised attempts, durable native diagnostics, fixed feasibility recipes, and independent physical audits. All three development tasks were completed on seeds 42 and 43 through the shared executor; see the [live validation report](startup_stability_and_task_validation.md). This establishes scripted reachability and control calibration, while human demonstration trials and research performance gates remain open.

The research constraints originate in the team's proposal and `Plan.tex`. Development defaults are not completed experiment settings or results. In particular, the fixed development arenas are for integration checks, not the final held-out task distribution.

## Research protocol

| Condition | Backbone and training | Images | Action history | Output |
| --- | --- | --- | --- | --- |
| B0 | Frozen Qwen2.5-VL-3B-Instruct | Current image | Last two executed actions | Next action |
| B1 | Same backbone, BC and LoRA | Current image | Same | Next action |
| B2 | Same backbone, BC and LoRA | Three recent images | Same | Next action |
| M | Same backbone, BC and effect loss with LoRA | Three recent images | Same | Effect, then action |

All conditions share tasks, action vocabulary, executor, image processing, greedy decoding, and episode budget. B1/B2/M share action samples, data-order seeds, and update budgets. Only M receives effect supervision. M versus B2 tests the main hypothesis; B1 versus B0 measures training, and B2 versus B1 measures image history.

- Resize the full frame to width 448 and height 252. Preserve the HUD, crosshair, and hotbar.
- A decision lasts four primitive simulator steps. An episode has a 600-step limit, allowing at most 150 decisions.
- Success, environment termination, or the remaining budget may shorten the last action; record its actual duration.
- Invalid output consumes a wait action. Do not regenerate for free. Pad missing initial history with explicit validity masks.
- The policy receives only task text, RGB frames, and executed-action history. The teacher receives the same information as M.
- Hidden state, coordinates, rewards, and success flags are restricted to initialization and evaluation.
- At deployment, M uses its own predicted effect. Do not add scripted recovery, turning, or phase changes.

The main comparison is four conditions, three tasks, and ten held-out seeds per task: 120 effective episodes. Reserve another 20 episodes for the separate STEVE-1 prompt comparison. Constant-prefix and repeated-current-frame ablations follow the main experiment and replication.

## Change boundaries

Add an independent experiment package and callbacks, using upstream interfaces. Keep simulator internals, VPT, STEVE-1, Ray, and storage implementations unchanged unless a demonstrated integration problem requires a narrow patch. Online RL, an additional planner, and new model scales are outside the initial implementation.

If the existing telemetry cannot reliably expose the designated column, first investigate a small callback or evaluation-only query. Explain the need, affected modules, and validation before broad engine changes or refactoring. Do not mix unrelated cleanup into experiment commits.

## Upstream integration points

| Existing component | Reuse | Adaptation |
| --- | --- | --- |
| [MinecraftSim](../../minestudio/simulator/entry.py) | RGB, native actions, reset and step | Use `action_type="env"`; enforce four-step actions and episode budget |
| [HardResetCallback](../../minestudio/simulator/callbacks/hard_reset.py) | Seed and teleport setup | Choose one explicit episode configuration and verify restored state |
| [FastResetCallback](../../minestudio/simulator/callbacks/fast_reset.py) | Fast relocation | Do not use directly for paired evaluation: placement is randomized and modified blocks persist |
| [Task configurations](../../minestudio/benchmark/task_configs/simple) | Initialization examples | Define project tasks and precise evaluators |
| [RecordCallback](../../minestudio/simulator/callbacks/record.py) and [PlayCallback](../../minestudio/simulator/callbacks/play.py) | Recording and human input | Add decision timestamps and provenance; collect through the same executor |
| [RawDataset](../../minestudio/data/minecraft/dataset_raw.py) and [ActionKernelCallback](../../minestudio/data/minecraft/callbacks/action.py) | Multimodal reading and action conversion | Group original sessions, reconstruct four-step windows, build Qwen inputs |
| [MinePolicy](../../minestudio/models/base_policy.py) and [BC callback](../../minestudio/offline/mine_callbacks/behavior_clone.py) | Action-head training reference | Use a separate text-generation adapter and token losses |
| [MineGenerator](../../minestudio/inference/generator/mine_generator.py) | Rollout reference | Check termination each primitive step; retain failures and retry records |
| [VoxelsCallback](../../minestudio/simulator/callbacks/voxels.py) | Voxel queries | Verify world-coordinate interpretation, freshness, and target coverage |
| [STEVE-1 example](../../minestudio/tutorials/inference/evaluate_steve/main.py) | Text conditioning and weights | Connect the environment, then independently establish the Figure 6 protocol |

Specific interface differences to handle:

1. `MinecraftSim.reset()` does not accept Gymnasium-style `seed=`. Set the seed through the factory/reset callback.
2. `HardResetCallback` randomly chooses an entry. Supply one fixed entry or implement a deterministic callback. Verify x/y/z by reading the resulting position; its coordinate variable names and comments are inconsistent.
3. `_wrap_obs_info` merges cached info. Clear project state at reset and avoid treating a cached voxel list as a fresh observation.
4. `MineGenerator` does not immediately break on termination. The project runner checks every primitive step and records a separate stop reason.
5. `RecordCallback` does not save actions/info by default and appends an empty action on reset. Do not align arrays by index without accounting for the initial observation.
6. `RawDataset` splits its episode list; several episodes can originate from the same original recording session. Group before splitting.
7. `obs_size` is used as OpenCV's `(width, height)` but the upstream declared observation-space shape uses a different ordering. Validate actual image arrays rather than relying on that declaration for rectangular inputs.

## Module structure and interfaces

```text
experiments/effect_control/
  contracts.py              # Public policy input and internal execution records
  actions.py                # Strict output parser and primitive action mapping
  executor.py               # Bounded four-step execution
  history.py                # Three frames and two executed actions
  env_factory.py            # Lazy simulator import and development initialization
  preflight.py              # Read-only dependency and hardware report
  run.py                    # One development episode
  tasks/
    definitions.py          # Development task descriptions and setup commands
    evaluators.py           # Evaluation-only counters and geometry
  policies/
    qwen_policy.py          # Finite-context Qwen inference
  evaluation/
    runner.py               # Recording, budgets, and explicit failure records
  tests/                    # Protocol and integration tests
  data/                     # Planned: collection, conversion, grouping, annotation
  training/                 # Planned: collator, masked losses, LoRA training
  configs/                  # Planned: frozen tasks, methods, split manifests
  replication/              # Planned: STEVE-1 protocol and execution
```

Run modules from the repository root. Keep large weights, raw trajectories, and caches in configurable external storage. Git tracks code, configuration, manifests, and small fixtures, not large generated artifacts.

| Interface | Contract |
| --- | --- |
| `make_env(task, seed)` | Create a development environment; establish task step zero only after setup |
| `HistoryBuffer.build_input(task_text, condition)` | Return a policy input without info, prior effect text, or unbounded dialogue |
| `QwenPolicy.predict(policy_input)` | Generate text using the prescribed visual and action history |
| `ActionExecutor.execute(action, image, start_step, remaining_steps, observer)` | Execute at most four primitive steps, observing each transition |
| `TaskEvaluator.update(telemetry)` | Observe outcome without changing policy actions |
| `run_episode(...)` | Record every decision, primitive transition, evaluation, and final status |

Keep generated text, parsing status, and actual execution separate. A failed parse is an executed wait, not a missing record. An engine exception is an infrastructure failure, not evidence that a task was unsuccessfully attempted for the full budget.

## Environment and task initialization

### Runtime

Use the user-selected dedicated WSL distribution `MineStudio`, stored at `D:\MineStudio-WSL`, rather than repurposing tool-owned distributions. Its base is Ubuntu 22.04, Python 3.10, JDK 8, and Xvfb. The detected GPU is an RTX 4060 Laptop with 8 GB VRAM. Actual simulator and model measurements determine whether this hardware is sufficient for a particular stage.

Follow the [upstream installation guide](../source/overview/installation.md) for rendering. Record Python, Java, PyTorch, CUDA, driver, Transformers, PEFT, image libraries, engine asset hashes, and model revisions after a successful test. Candidate package pins must not be described as a validated lock until installed and checked.

MineStudio has no `dev-full` build profile. Its initial validation is installation, simulator startup, and model inference. Known upstream simulator checks are:

```bash
python -m minestudio.simulator.entry
# Only after configuring VirtualGL:
MINESTUDIO_GPU_RENDER=1 python -m minestudio.simulator.entry
```

Start with one simulator and one model process. Measure one-frame and three-frame VRAM peaks, model latency, simulator-step time, and reset cost. If dependencies conflict, separate model and simulator processes before considering broad upstream changes. Monitor the Windows host drive's free space; a WSL virtual disk's advertised capacity is not the host's available capacity.

### Reproducible initialization

The final episode specification must include task, world seed, explicitly named spawn x/y/z, yaw/pitch, tools and hotbar slots, time/weather, target geometry, protocol versions, and random seeds. Each condition uses the same manifest.

Initialization commands and stabilization are outside the 600-step task budget. Capture the initial image and counter baseline after setup. Every subsequent operation that advances the simulator consumes budget. Prefer passive telemetry; detect if evaluation queries advance game time and move such queries outside the control phase where necessary.

Modify the task area, reset the same specification, and verify blocks, inventory, position, orientation, and counter baselines. A fixed world seed alone does not guarantee identical initial state or pixel-deterministic trajectories.

The initial fixed arenas provide known geometry for debugging. Before formal evaluation, define and validate a task distribution with meaningful held-out variation; different world seeds around an otherwise identical artificial arena are not sufficient evidence of generalization.

### Task success

| Task | Required outcome |
| --- | --- |
| `collect_oak_logs` | Mine and collect at least four new oak logs; exclude initial inventory, other species, and uncollected drops |
| `collect_dirt` | Mine and collect at least four new dirt blocks; exclude initial inventory and item recycling |
| `dig3_fill1` | Excavate all three original cells in the designated column; then place dirt only in the bottom cell while the upper two remain air |

Start development collection tasks with zero target inventory and clear existing drops. The first collection evaluator reports a conservative lower bound using mining, pickup, successful item-use/placement, and net inventory changes. Its assumptions require a sanitized arena, no drop/crafting actions, and validated counter semantics. It is not a general item-provenance oracle. A broader final task distribution requires block-position/placement provenance or equivalent validation; do not claim that aggregate counters alone rule out every recycling path.

Expose the designated digging column through the initial viewpoint or a visible cue. The evaluator must observe its initial solid cells, complete excavation, and correct final geometry. Missing or out-of-range voxels are unknown, not air; stale snapshots are not final state. Verify coordinates with known initial blocks before trusting geometry.

Stop on first complete success, consistently across methods. Define phase-error events separately from effect labels. Thresholds for premature placement and repeated ineffective actions are selected on validation data and frozen before testing; they must never drive scripted policy corrections.

## Action and history protocol

The initial readable action vocabulary uses existing tokenizer tokens. The development format is:

```text
effect: stalled
action: move=none; pitch=0; yaw=-5; attack=0; use=0; jump=0; hotbar=none
```

B0/B1/B2 emit only the action line. M emits exactly an effect line and an action line. Effects are `progress`, `stalled`, or `uncertain`. Movement allows cardinal and diagonal directions, excluding contradictions. Hotbar is `none` or 1 through 9. Attack and use are mutually exclusive. Inventory, drop, chat, and arbitrary commands are outside this initial vocabulary.

Each camera component is selected from `{-20, -5, 0, 5, 20}` degrees and denotes the total change across four steps. The executor sends one quarter each step, including a truncated final action. The native vector is `[delta_pitch, delta_yaw]`. Verify pitch/yaw signs in real Minecraft. Movement/buttons stay held for four steps; slot selection is pulsed on the first step. Confirm these semantics through human trials before freezing the vocabulary.

Consecutive attack decisions must not insert a release/no-op at the decision boundary. Create a new primitive action dictionary each step and snapshot records before the environment can mutate them.

Strict parsing rejects extra text, unknown fields, values, and malformed effects. Invalid output executes wait without another model call. Any future constrained decoding must use the same action constraint across conditions and be recorded as a protocol change.

```text
I_(k-2) -- A_(k-2), four steps --> I_(k-1)
I_(k-1) -- A_(k-1), four steps --> I_k

Input: task, [I_(k-2), I_(k-1), I_k], [A_(k-2), A_(k-1)]
Output: E_k describing the already observed effect of A_(k-1), then A_k
```

The teacher cannot access A_k's resulting image. The BC target may be the demonstrated action taken after I_k. Initial missing frames repeat the first image with false validity masks; missing actions are marked wait placeholders. The first effect target is uncertain because no previous action exists, and these samples are reported separately in label metrics.

All methods retain only this finite history. Do not accumulate earlier generated effects, reasoning text, conversation KV state, or extra policy memory. B0/B1 select the current frame from the same decision window used by B2/M.

## Data and effect annotation

Record raw primitive steps and derive decision windows. A video without an action timeline is insufficient.

| Record | Required contents |
| --- | --- |
| Episode metadata | Episode/source/session IDs, task, seed, initialization, protocol versions, code/model revisions, provenance |
| Primitive transition | Step index, before/after images, actual action, termination flags, evaluation-only telemetry |
| Decision | Decision/start-step indices, executed duration, frame indices/masks, prior actions, raw output, parse status, latency |
| Training sample | Source group, task text, history references, next-action target, effect label, label source, loss masks |
| Audit label | Independent annotations, annotation time, disagreements, adjudication, teacher output |
| Result | Task/condition/seed/attempt, outcome, stop reason, steps, phase errors, latency, resources, log references |

Store privileged telemetry separately. Build model inputs with a field whitelist. Annotation images must not contain debug overlays of coordinates, rewards, or evaluator outcomes.

Prioritize VPT contractor 7xx/8xx wood, dirt, and placement segments. MineStudio-converted and original versions of the same recording are one source. Preserve source-session IDs and original timing.

Group sources and split first; select compatible windows second. Four human-control frames need not equal one action held for four steps. Neither selecting the first action nor setting `skip_frame=4` establishes equivalence. Record quantization/reconstruction errors and rejection rates, and validate by replay. If no-op filtering removed timing information that cannot be restored, exclude the affected windows from strictly aligned data.

Collect approximately 60 supplementary demonstrations, initially 30, covering phase transitions and recovery. Use the same four-step executor for human collection. Retain failed-action history as context and train on corrective next actions; mask uncorrected action targets rather than deleting useful recovery context. Determine public-subset size and task mixture in the pilot. Audit task-text assignment so goals do not leak specific future effects or actions.

Split 80/20 by original recording session and collected world-seed group. Keep audit and test data separate; cuts, re-encodings, and neighboring windows inherit their source group. All trained conditions use the same valid-window manifest, including a common decision about unavailable effect labels.

Use an independent development subset to tune teacher prompts; do not then call that subset an untouched final label test. Freeze teacher prompts and action protocol before final audit reporting. If independent audit groups reduce available training data substantially, collect separate audit sources instead of silently mixing sets.

Effect definitions:

- **progress:** visible evidence that the prior action advanced the task or a necessary intermediate step.
- **stalled:** visible evidence of failed expected progress.
- **uncertain:** insufficient or ambiguous evidence, including changes that cannot be judged at the four-step interval.

Visual change alone is not progress, and an unbroken block alone is not stalled. Report per-class counts and confusion matrices as well as accuracy. Preserve the midway deliverable wording, **double-label 60 observation histories**, as the first subset of the planned 300–500-window independent audit. Complete the rest before final reporting. Do not feed audit labels back into training. Measure teacher inference cost and human annotation time.

## Qwen training and controls

Use one processor, prompt construction path, and parser for all four conditions. Supply chronological frames with indices and validity. Verify actual processed image grids at 448×252; Qwen supports dynamic resizing, so defaults are not sufficient. See the [official model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

B0 loads no adapter. B1/B2/M load their trained adapters. M generates effect and action in one autoregressive sequence; at deployment, do not replace its effect with a teacher or evaluator answer.

LoRA targets language-model query/value attention projections only: rank 8, alpha 16, AdamW learning rate 1e-4, at most three epochs. Save the trainable parameter names and verify that vision projections were not accidentally selected. Freeze other parameters. Do not add tokens that require separately trained embeddings without explicitly revising this constraint.

The collator constructs separate effect/action output-token masks and applies the correct causal shift. Compute the mean NLL over valid action tokens and, separately, valid effect tokens per sample, then aggregate samples:

```text
L_B1 = L_action
L_B2 = L_action
L_M  = L_action + lambda * L_effect
lambda in {0.1, 0.5, 1}
```

Exclude input and padding tokens. Explicitly assign delimiters/newlines/EOS to a mask. Do not substitute an undifferentiated whole-output mean. Training actions follow audited teacher effects; deployment actions follow generated effects, so evaluate the resulting distribution difference online.

Determine batch size, accumulation, precision, checkpointing, and generation limits through memory tests, keeping conditions comparable. Select lambda/checkpoints on common validation seeds and report all selection cost. Never use test seeds for selection.

Train the constant-prefix ablation using the same action data/update budget and report prefix token length. Repeated-current-frame ablation perturbs inputs of frozen B2/M at inference without retraining: replace both historical frames with the current image while retaining action history. This measures temporal dependence and distribution-shift sensitivity; it is not equivalent to training a single-frame model.

Before pilot training, overfit a small fixed batch to validate masks, gradient flow, save/reload behavior, and output decoding. This validates machinery, not research performance.

## Evaluation and artifacts

The final runner reads a frozen `(condition, task, seed, initialization)` manifest. Reset model history and evaluator baselines each episode. Do not add frame skipping outside the executor. Count simulator steps for fairness and report wall time separately; verify whether the game advances while inference is pending.

Deaths, timeouts, and invalid-output-induced failures remain in the success denominator. Engine crashes/OOM are infrastructure faults, retained as attempts and retried with the same episode specification. The planned maximum is two retries, frozen before testing. Do not replace difficult seeds or silently drop unresolved episodes. Include retry cost and report planned/completed/missing counts if fewer than 120 effective episodes finish.

The single-attempt runner refuses to overwrite an existing directory. The development launcher now supervises up to three isolated attempts with separate startup/episode deadlines, persistent native diagnostics, and descendant cleanup. It retries only infrastructure failures and preserves every attempt; a completed game failure is never retried. Manifest scheduling and resume aggregation remain later work. Stream decisions before executing them so a crash retains the triggering output; save raw frames, transitions, telemetry, evaluator states, and final status. See the [startup and task validation report](startup_stability_and_task_validation.md) for live evidence and remaining limitations.

| Metric | Reporting rule |
| --- | --- |
| Per-task success | Successes/effective episodes, n, and 95% Wilson interval |
| Macro success | Equal-weight mean of the three task rates; do not apply a simple binomial Wilson interval to that mean |
| Paired differences | M−B2, B2−B1, B1−B0 on matched task/seed; retain pairs and specify any paired resampling method |
| Phase errors | Frozen event definitions and denominators; distinguish episode and decision rates |
| Effect quality | Teacher/M accuracy, class counts, confusion matrices on independent audit; initial padding samples separate |
| Inference cost | Latency distribution, token count, model/environment/reset time, peak VRAM, including failures |
| Supervision cost | Teacher calls/runtime, annotation minutes, review counts |

Ten seeds may yield wide intervals. Do not presuppose improvement or significance. Accurate effects without better control weaken the hypothesis and motivate analysis of usefulness, conditioning, and recovery data; they do not establish action mapping as the sole bottleneck.

Bind results to code state, model revision/adapter hash, configuration hash, and protocol versions. Raw frames are the source of truth; video export and summary/paired tables can be derived. Video VLM ratings may aid analysis but do not replace exact main-task evaluators.

## STEVE-1 replication

Rui establishes exact Figure 6 prompts, weights/prior, guidance, episode length, tools, spawn rules, quantity definitions, and seeds from the [official code](https://github.com/Shalev-Lifshitz/STEVE-1) and paper. The proposal's 9.2 and 26.7 are reference means to verify, not project results.

MineStudio's `cond_scale=4.0`, 600-step example is not a complete Figure 6 protocol. Do not automatically impose the main experiment's image size, four-step actions, or horizon on replication. Follow the original settings and disclose every porting difference. Provisionally allocate ten episodes to each of two prompts, preferably paired by initial state, subject to checking the original protocol. Two midway episodes validate connectivity, not numerical reproduction.

## Work packages and acceptance gates

Ownership follows the proposal. All members share demonstration collection and result analysis. Implemented code does not imply that its live-environment acceptance gate has passed.

| ID | Owner and work | Dependencies | Acceptance |
| --- | --- | --- | --- |
| P0 | Haoyang: runtime and version lock | None | Simulator launch/step/close and repeat launch; one/three-frame Qwen timing and VRAM |
| P1 | Haoyang: tasks, executor, evaluators; Rui: rules | P0 for live acceptance | Human success/failure examples for all tasks; reset, counterexample and 600-step-budget validation |
| P2 | Haoyang + Andrew: history and B0 loop | P1 | One full B0 episode per task, correct whitelist/timing/wait behavior and replayable logs; B0 need not succeed |
| P3 | Andrew: conversion; Haoyang: collector | P1; can overlap P2 | 30 demonstrations, small public subset, grouped 80/20 split, compatibility/replay report |
| P4 | Rui + Andrew: teacher and audit | First P3 windows | 60 double-labelled windows, class audit, no future leakage, frozen teacher prompt |
| P5 | Andrew: B2/M training; Haoyang: rollouts | P2/P3/P4 | Reloadable adapters and checked losses; B0/B2/M on the same five validation seeds of one task |
| P6 | Andrew: B1/final training; all: data/audit | P5 | About 60 demonstrations, 300–500 audit windows, frozen settings and final checkpoints |
| P7 | Haoyang: test runs; Rui: failures | P6 | 120 effective episodes or explicit missing list, recomputable metrics and cost report |
| R1 | Rui: STEVE-1 | P0 and protocol verification | Two midway episodes, twenty final episodes, prompt comparison and differences |
| A1 | Andrew: ablations | Main P7/R1 deliveries | Separate configurations, budgets, and results |

The team's existing schedule is below; it is not a fresh confirmation of course-platform deadlines.

| Date | Target |
| --- | --- |
| November 14–15 | Review the original November 12 B0 milestone; prioritize P0/P1/P2 |
| November 16 | First data subset, 30 demonstrations, 60-window audit, runtime/memory check; disclose delay if dependencies fail |
| November 17–20 | One-task five-seed pilot and two STEVE-1 episodes; report actual results and failures |
| November 21–30 | Complete data/audit, final settings, 120 main episodes, twenty replication episodes |
| December 2 and 4 | Poster and presentation using completed, verifiable results |
| December 10 | Paper and reproducibility artifacts |

If setup/data slip, preserve a minimal interpretable one-task B0/B2/M pilot and cut optional parallelization/ablations first. Do not silently change the final task definition, backbone, horizon, or evaluation size. Explicitly revise the proposal/manifests if the research scope changes.

## Verification and remaining decisions

Tests should protect research-critical behavior: exact four-step expansion, budget tails, termination during an action, continuous attack, frame/action alignment, episode reset, missing telemetry, initial inventory/recycling, correct excavation/geometry, split isolation, loss masks, and durable failure logs. Use real human trials for camera direction, slot behavior, task feasibility, and counter semantics. Pure document changes do not need implementation-mirroring tests.

| Decision | Freeze by | Evidence |
| --- | --- | --- |
| Runtime, rendering and dependency versions | P0 | Live simulator and three-frame model test |
| Terrain, tools, orientation and visible target cues | P1 | Human completion and evaluator counterexamples |
| Action vocabulary, angles and format policy | P1 | Executor trials and data compatibility |
| Voxel/counter semantics and provenance | P1 | Fresh, timestamped state and adversarial counterexamples |
| Public subset, compatibility threshold, task mixture | P3 | Conversion audit and replay |
| Teacher version and prompt | P4 | Independent development examples and human audit |
| Batch/precision/generation settings, lambda/checkpoint | P5/P6 | Memory tests and validation rollouts |
| Phase-error thresholds and retry policy | Before P7 | Validation logs and explicit failure classification |
| STEVE-1 protocol | Before R1 | Original paper/code |

Principal risks are rendering/dependency failures, an action vocabulary that humans cannot use to finish tasks, unrecoverable VPT timing, ambiguous effects, inference cost, and insufficient recovery demonstrations. Diagnose each through its acceptance gate rather than compensating with hidden scripts or unsupported labels.

At the full horizon, the 120-episode main experiment makes at most 18,000 model calls. Two seconds per call implies about ten serial model-hours; five seconds implies about twenty-five. This excludes training, resets, simulator work, teacher labeling, validation, retries, and ablations. Replace estimates with P0/P5 measurements.

Keep each commit focused on a module or validated loop and include verification evidence. Commit locally by default. Preserve the upstream revision record; pushing or publishing results requires a separate explicit task.
