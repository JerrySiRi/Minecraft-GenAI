# Adaptive rubric guidance with frozen GameScaling

This extension implements the dynamic-guidance proposal in `temp/poster.pdf` with
`/10623_GenAI/models/GameScaling-2B-S1`. The same frozen checkpoint acts, assesses
its guidance and writes revisions. It does not train weights or use the LoRA from
the iron handoff. Run measurements belong in [RESULTS.md](RESULTS.md).

The MCU runner exposes two method options: **`--opt opt1`** (existing trajectory
refresh, default) and **`--opt opt2 --approximate-pilot`** (new isolated branch
exploration at refresh). See [the option comparison and commands](#two-mcu-method-options-opt1--opt2).

The five independently versioned rubrics are **action history, aim, range,
progress, and next action**. Each contains model-generated prose, an update tick,
and provenance. Actor and online learner inputs contain only task text, RGB and
executed controls. Evaluator counters remain in the unchanged scorer. The prompt
asks for conditional advice and explicit uncertainty; semantic accuracy is not
guaranteed by parsing. A generation that reaches its token cap is marked
`possibly_truncated`; increasing `--rule-tokens` trades latency for completeness.
Invalid text retains the previous rubric, with no hidden
human-written replacement.

## Scheduling and GPU tradeoffs

| Mode | Trigger | Purpose |
| --- | --- | --- |
| `baseline` | No guidance calls | Matched native actor control |
| `fixed` | Initialize once | Frozen rubric ablation |
| `periodic` | Primitive tick interval | Predictable refresh cadence |
| `model` | Predicted state change or persistent suspected stall | Evidence-triggered refresh |
| `hybrid` | Either interval or model trigger | Bounded age with earlier adaptation |

The monitor selects WORKING, STATE_CHANGED, SUSPECTED_STALL or UNKNOWN using
categorical decoding. These labels are predictions, not calibrated rewards or
verified progress. UNKNOWN does not mean stall. Two consecutive suspected stalls
and a cooldown are required by default; the interval trigger is independent.

**Asynchronous operation is the opt1 default.** Deployment continues with the last
published pool while one background job inspects an immutable trajectory window.
A whole revision is published at an action boundary. Results older than
`--max-staleness-ticks` are discarded; a pending job is never duplicated. Without
a prelearned pool, early actions have no guidance until initialization completes.
This is an explicit latency/quality tradeoff, including for asynchronous `fixed`.
For a strict fixed-guidance control, use `--synchronous` or `--initial-guidance`.

One GPU holds one model. A priority queue serializes GPU generation: actor
requests have priority 0; background calls have priority 10. An in-flight
background generation cannot be preempted, so an actor can wait for **one bounded
background request**, but not an entire five-rubric revision. CPU simulator work
and background GPU generation can overlap. This is not simultaneous CUDA model
execution, a batching speedup, or a hard real-time latency guarantee. Queue and
service times are logged per request. The model's decoding seed is reset for
every actor call, so background sampling does not consume its random stream.

The default initializes five rubrics and revises two per refresh. Interval
updates rotate through the dimensions; model-triggered updates prioritize aim /
range for changed state, and progress / next action for suspected stall. Increase
`--rubrics-per-refresh` to 5 for full revisions at higher inference cost. Reduce
`--rule-tokens` to cap an individual blocking generation. `--max-calls` and
`--max-refreshes` bound online guidance costs. Background cancellation is checked
between calls when an episode ends; the current request is drained and charged,
and no post-episode update is applied.

A practical initial configuration is:

```
--mode hybrid --refresh-ticks 48 --monitor-ticks 24 --cooldown-ticks 24 \
--rule-tokens 64 --rubrics-per-refresh 2 --max-refreshes 5 --max-calls 40
```

`--synchronous` provides a comparison that blocks for every update. Matched tick
budgets do **not** imply matched inference budgets or wall time; report all three.
Longer refresh intervals and fewer rubric updates reduce overhead but can retain
outdated advice. More frequent monitoring can detect changes earlier but consumes
GPU time even when no revision is warranted. GPU utilization alone is not an
optimization target: episode time and success must be assessed alongside it.

## Runtime

Use the prepared separate simulator and inference environments. Start one service:

```bash
cd /10623_GenAI/Minecraft-GenAI
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
  /10623_GenAI/runtime/vla-env/bin/python -u -m experiments.frozen_guidance.backend \
  --model-path /10623_GenAI/models/GameScaling-2B-S1
```

In a second shell:

```bash
source /10623_GenAI/runtime/activate.sh
export PYTHONPATH=/10623_GenAI/Minecraft-GenAI
export CUDA_VISIBLE_DEVICES=0
```

Outputs must be new directories. The existing activation file points PYTHONPATH
to an older checkout, hence the explicit override above. Minecraft's launcher
provides CPU rendering through Xvfb.

## Archived MCU evaluation

The new runner reuses the original `mcu_gamescaling_smoke.run` function, replacing
only its policy factory in the current process. Archived world/task/engine hashes,
initial-state checks, official decoder, death handling, 300 primitive steps, and
mined + picked-up + inventory success criteria remain intact. The original
hash-pinned worker, inference, prompt and codec files are unchanged.

Actor preprocessing and generation follow the deployed recipe: three decision
frames, 448×252 JPEG quality 90, two preceding action packets, original system
prompt, empty closed thinking prefill, temperature .9, top-p .99, top-k 0,
128 tokens and native action-end stopping. This new local inference service is
not a claim of bit-identical behavior across GPU/software environments.

```bash
archive=/10623_GenAI/data/adaptive-inputs/iron-replay-handoff/mcu-archive
python -m experiments.adaptive_guidance.mcu \
  --scene-file "$archive/manifest/mine_iron_ore-s0001.json" \
  --scene-dir "$archive/scenes/mine_iron_ore-s0001" \
  --mode hybrid --refresh-ticks 48 --monitor-ticks 24 --cooldown-ticks 24 \
  --rule-tokens 64 --rubrics-per-refresh 2 --max-refreshes 5 --max-calls 40 \
  --output /10623_GenAI/data/runs/new-mcu-hybrid
```

Run `--mode baseline`, `--mode fixed --synchronous`, and
`--mode hybrid --synchronous` in separate new outputs for controls. The iron
handoff contains **one scene**, not the full benchmark. An initial-state mismatch
remains an infrastructure failure; it is not scored as task failure or bypassed.

```bash
python -m experiments.adaptive_guidance.analyze \
  /path/to/baseline /path/to/fixed /path/to/sync /path/to/async \
  --output /path/to/comparison.json
```

Each episode retains native decisions, frames/video, evaluator telemetry, complete
model prompts and outputs, monitor labels, all guidance versions, per-decision
guidance hashes, publication/staleness records, token costs, GPU generation time,
queue delay, and background drain time. `model-calls.jsonl` contains actor calls;
`guidance/NNNN-*.json` contains monitor/learner calls. `method.json` includes
post-drain costs. The result file's episode elapsed time excludes final cleanup;
the supervisor's attempt time includes cleanup and draining.

## Exploration and deployment choices

The default explores the **observed trajectory window** through visual assessment
and revision. It generates no counterfactual outcomes. This supports uninterrupted
single-trajectory deployment and asynchronous learning.

For a prelearned rubric pool, reuse actual existing exploration records:

```bash
python -m experiments.adaptive_guidance.learn \
  --groups /path/to/round-0-set-0/group.json --task mine_oak \
  --output /10623_GenAI/data/runs/new-rubric-pool
python -m experiments.adaptive_guidance.run \
  --task mine_oak --seeds 1101 1102 --steps 120 \
  --initial-guidance /10623_GenAI/data/runs/new-rubric-pool/guidance.json \
  --conditions baseline fixed periodic model hybrid \
  --output /10623_GenAI/data/runs/new-adaptive-paired
```

Legacy group files without task/seed metadata additionally require
`--source-guidance /path/to/old/guidance.json`; the learner verifies its task,
seeds, group paths and evidence IDs, and does not use its old prose as new evidence.

The learner sees all branch images and executed controls, with programmatic
group-level attribution. Exploration/deployment layout overlap is rejected. It
never silently converts old prose guidance into rubric fields. Online updates
are within-episode adaptation, not a held-out frozen-guidance evaluation.

Optional counterfactual re-exploration uses the existing development-fixture
branch backend:

```bash
python -m experiments.adaptive_guidance.run \
  --task mine_oak --seeds 1102 --steps 120 --mode periodic \
  --refresh-ticks 32 --max-refreshes 2 --exploration branches \
  --width 2 --horizon 8 --exploration-ticks 32 \
  --approximate-pilot --synchronous \
  --output /10623_GenAI/data/runs/new-online-branch-pilot
```

This temporarily branches from the current trajectory, records all outcomes,
restores the original prefix and resumes deployment with revised rubrics. It uses
native stochastic candidate proposals. It is **approximate reconstruction**, not
exact state restoration; all discarded branch and prefix-replay ticks are charged
separately in `restore-audit.json`. The oracle-selected continuation in the legacy
collector is undone before deployment, and no selection/success labels enter the
rubric learner. Replayed hidden state may still differ.

Concurrent branches in this shared-arena development pilot would require another independently restored Minecraft
instance and a validated transferable snapshot. They cannot safely share the live
deployment arena. Consequently, shared-arena branch mode requires explicit
`--synchronous --approximate-pilot`, is limited to development fixtures, and is
not used by the archived MCU runner. This legacy development pilot can continue
trajectory-based revision after its branch budget is exhausted. The newer MCU
`--opt opt2` below instead uses isolated processes, supports concurrency, and
retains the old guidance when fewer than two usable branches are available.

## Tests

```bash
/10623_GenAI/runtime/env/bin/python -m unittest \
  experiments.adaptive_guidance.test_controller \
  experiments.adaptive_guidance.test_async \
  experiments.adaptive_guidance.test_mcu \
  experiments.frozen_guidance.test_contracts \
  experiments.frozen_guidance.test_process_reward \
  experiments.effect_control.replication.test_mcu_pilot \
  experiments.effect_control.replication.test_mcu_subset -v
```

## Small rubric-format iteration

`--rubric-profile stable` selects the optional V2.1 experiment in `stable.py`.
It keeps five human-designed checks fixed and asks the same model to complete
`If the target ...` with a short conditional rule. The raw response and literal
prefix are recorded separately. Only a complete first sentence is accepted;
HUD narration, overlong output, and unbound numeric conditions are rejected.
Rejected rules retain the previous version. This is a format and basic validity
filter, not a visual-semantic verifier. The original `legacy` profile remains
the default.

A small development probe and paired live tests are documented in
`temp/adaptive_guidance_method_report_zh.pdf`. The initial `If ...` variant
produced meaningless `If 0 ...` rules despite passing its original syntactic
checks; these records are retained. V2.1 removes that failure in the probe but
still exhibits repeated generic advice across dimensions. Do not interpret
format acceptance as control accuracy.

`--policy-seed 1701` explicitly changes the sampling seed for a same-scene repeat.
The scene, world seed, scorer and 300-step limit remain unchanged. Such repeats
must not be counted as different archived scenes. The `probe_stability` module
uses existing trajectory observations without evaluator-counter inputs.

## Two MCU method options (opt1 / opt2)

`python -m experiments.adaptive_guidance.mcu --opt opt1|opt2 ...`

- **opt1 (default, existing method):** refresh from the observed deployment window (RGB and executed controls). No counterfactual environment rollouts. Existing periodic/model/hybrid schedules, stable/legacy rubric profiles, and asynchronous actor-priority publication remain available.
- **opt2 (new method):** at a refresh, independently restore the archived scene in K isolated simulator processes, replay the immutable deployment action prefix, audit the reconstructed origin, execute H native actor ticks per eligible branch, then give **all eligible trials** to the rubric learner. No winning trajectory is selected and the deployment environment is never reset. Initialization still loads/generates a rubric pool; branching begins on subsequent refreshes.

Opt2 currently requires `--approximate-pilot`: archive+action replay has **not** established exact restoration of hidden simulator state, random generators or partial block-breaking progress. The initial archived scene must pass the unchanged full preflight. At a replay origin, available position/view, inventory, health/life, equipment and event fields must match; RGB differences are separately reported. Deployment telemetry does not continuously query local voxels, so local block identity and hidden state are NOT verified at the replay origin. No extra query step is inserted into deployment. Failed origins do not execute trials. Fewer than two eligible trials means **retain the old guidance**, not silently fall back to opt1. A failed or budget-exhausted exploration consumes a scheduled refresh attempt. Failed/cancelled branches stay in the audit.

Opt2 defaults to synchronous operation: deployment waits for branch evidence and the revised guidance, because cold archive startup can exceed a useful asynchronous age window. Opt1 keeps its existing asynchronous default. Independent opt2 branch simulators can run concurrently with deployment using explicit `--asynchronous`; `--synchronous` also explicitly selects the opt2 default. Only one background refresh is pending. Actor calls use GPU queue priority 0, branch actors and learners priority 10. All use one frozen model replica; inference is serialized, not GPU-batched. In-flight generation is not preempted. Episode termination cancels pending branch subprocesses and accounts for partial costs; an in-flight model request can still briefly occupy the server.

### Reproducible MCU example

Use the validated simulator Python and environment from `/10623_GenAI/runtime/activate.sh`, then set `PYTHONPATH` to this repository. Start the shared backend as documented above. Set `ARCHIVE` to the extracted `iron-replay-handoff/mcu-archive` folder and use a fresh output path for every run:

```bash
python -m experiments.adaptive_guidance.mcu \
  --scene-file "$ARCHIVE/manifest/mine_iron_ore-s0001.json" \
  --scene-dir "$ARCHIVE/scenes/mine_iron_ore-s0001" \
  --opt opt2 --approximate-pilot --mode periodic --synchronous \
  --rubric-profile stable --policy-seed 1701 \
  --refresh-ticks 48 --max-refreshes 2 --max-calls 20 \
  --rule-tokens 80 --rubrics-per-refresh 2 \
  --branch-width 2 --branch-horizon 12 --branch-ticks 48 \
  --branch-parallelism 2 --branch-timeout 240 \
  --output /path/to/new-opt2-run
```

For a matched opt1 control, change `--opt opt2` to `--opt opt1`, keeping the rubric initialization, schedule, seed, token limits and synchronous setting equal. For both runs, `--initial-guidance /path/to/the/same/guidance-v001.json` eliminates initial-pool variation. Reusing a same-scene initial observation pool is an online initialization control, **not** evidence of held-out exploration/generalization. Replace `--synchronous` with `--asynchronous` for opt2 to overlap branch work with deployment; separately report the source tick, publication tick, stale/discarded updates and end-of-episode drain. A large staleness allowance may improve publication rates while degrading relevance, so it should not be raised merely to make a run appear successful.

### Budgets and artifacts

`--branch-width` 2–4, `--branch-horizon` a positive multiple of 4, `--branch-parallelism` 1–K. Branch randomness is reproducible from `(policy_seed, source_tick, branch_id)`; distinct seeds do not guarantee distinct trajectories. The native actor prompt, three-frame/two-packet context, JPEG preprocessing, decoder and sampling settings are shared with deployment.

`--branch-ticks` reserves `K*H` ticks per attempted group; setup and replay do not consume this allowance but are explicitly charged. `--max-calls` covers monitor/learner calls, **not** branch actors. Their upper bound is `branch_ticks / 4`. Each worker has a wall-time deadline. Deployment retains the unchanged 300-tick budget and original event scorer; branch scores never count toward deployment success.

Artifacts under `attempt-00/episode/`:

- `method-config.json`: opt, schedule, branch budgets, seed, initial-pool/source hashes.
- `decisions.jsonl`, `telemetry.jsonl`, `trajectory.mp4`, `result.json`: original deployment trajectory and score.
- `guidance/guidance-vNNN.json`: versioned rubric pool; `events.jsonl`: monitors, revisions and skipped refreshes.
- `guidance/publication.jsonl`: async source/publication ticks, age, stale rejection and episode-end discard.
- `guidance/exploration-TTTTTT/`: source image, immutable branch requests, every branch process log and outcome, replay-origin audits, before/after views, native decisions, private evaluation telemetry, `group.json`, and exact whitelisted `learner-evidence.json`.
- `exploration-costs.json`, `method.json`: separate setup/replay/exploration/deployment costs, usable group count and drain time.

Model inputs never contain event scores, inventory counters, coordinates or the oracle's preferred branch. Python uses privileged fingerprints only to reject mismatched replay origins; this is a simulator reconstruction check, and should be disclosed when comparing with RGB-only real-world deployment.
