# Frozen VLA guidance experiments

This package downloads and runs JARVIS-VLA and GameScaling-2B-S1 on one RTX 4090, preserves their native action decoding, and implements branching exploration, guidance learning, and single-trajectory deployment. No model weights are trained. Actual measurements and unresolved limitations belong in [RESULTS.md](RESULTS.md); a runnable component is not evidence that the proposed method improves task success.

For trajectory-dependent rubric updates, model/interval refresh triggers, and
asynchronous deployment with actor-priority inference, see the separate
[adaptive guidance extension](../adaptive_guidance/README.md). Its MCU runner
preserves the original archived-scene scoring and native actor recipe.

The source checkout was fast-forwarded to `origin/main@963ca3f`. The curation package and examples were brought over unchanged from `origin/codex/vpt-curation-samples@9f54164`. New work is on `codex/frozen-branch-guidance`.

## Feasibility order and experimental boundaries

| Priority | Implementation | Feasibility on one 24 GB GPU | Decision |
| --- | --- | --- | --- |
| 1 | Native frozen inference and offline action decoding | High | Run both checkpoints sequentially in BF16; verify against bundled examples and real Minecraft |
| 2 | Single-trajectory control with fixed textual guidance | High | Same checkpoint, executor, task, tick and token budgets; compare user/system injection |
| 3 | Multiple native stochastic proposals, sequential short branches, prose learner | Medium | Avoid requiring the action model to emit a large nested JSON response; count every repeated call and discarded branch |
| 4 | Native proposal plus a fixed camera/movement perturbation grid | Medium | Explicit proposal ablation to overcome low action diversity; this is not eight independently proposed model sequences |
| 5 | One structured response with all candidates and claim-cited structured guidance | Medium/low | Implemented, but the first live probes produced malformed candidate JSON and fabricated evidence placeholders |
| 6 | Longer horizons and 3/16-frame context | Medium | Exposed as experimental controls; increase only when timing or visual ambiguity justifies the extra cost |
| 7 | Arena reconstruction and prefix replay | Practical for a pilot, insufficient for the paper | Compare observable signatures and RGB, retain mismatches, label every record approximate |
| 8 | Exact Minecraft world/entity/controller/RNG restoration | Currently unavailable | Exact mode refuses this backend; engine support must be added and independently validated |
| 9 | Concurrent Minecraft workers sharing a batched VLM server | Lower initial priority | One model replica is sufficient, but a single 4090 does not imply RoboBranch's multi-worker speedups |
| 10 | Process/VM checkpoints, learned world models, or full-episode search | Low for this iteration | More infrastructure or additional modeling assumptions; not substitutes for a validated short-branch baseline |

The exact method described in `temp/10623_GenAI_Project-3.pdf` is **not fully reproduced until restoration is validated**. An identical seed, matching positions, or matching voxels alone does not establish identical stochastic/controller state. `Arena.exact_restore` is false. `branching` refuses to launch without the explicit `--approximate-pilot` flag. Setting that flag does not make the experiment exact.

The three bundled VPT rows are offline interface checks: two training rows from one oak recording and one validation row from a dirt recording. Their bundled WebM frames are downsampled previews with documented source offsets. They cannot measure interactive success or supply counterfactual branches. `prepare_samples` records this provenance. It never passes the target actions or effect labels to the actor. The manuscript's previous capability and 10-layout tables are not re-established by these smoke tests.

## Local runtime

Weights are under `/10623_GenAI/models`; data, images, raw responses, costs and results are under `/10623_GenAI/data`. Model repositories and revisions are pinned in [models.json](models.json). Each downloaded directory also contains `download-manifest.json` with file sizes and SHA-256 hashes.

The existing simulator runs in `/10623_GenAI/runtime/env` (Python 3.10). Inference uses `/10623_GenAI/runtime/vla-env` (Python 3.12, the host CUDA PyTorch, and [requirements-inference.txt](requirements-inference.txt)). This avoids upgrading MineStudio's pinned Transformers installation. CPU rendering uses Xvfb; VLA computation uses only `CUDA_VISIBLE_DEVICES=0`.

```bash
cd /10623_GenAI/Mine
python -m experiments.frozen_guidance.download
python -m experiments.frozen_guidance.prepare_samples

# Run ONE checkpoint service at a time. Stop it before loading the other.
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
  /10623_GenAI/runtime/vla-env/bin/python -u -m experiments.frozen_guidance.backend \
  --model-path /10623_GenAI/models/GameScaling-2B-S1

# Alternative checkpoint:
# --model-path /10623_GenAI/models/JARVIS-VLA
```

The service binds only to `127.0.0.1:8765`; GET reports readiness. All requests are serialized through one frozen model instance. The client verifies the connected checkpoint identity. There is no persistent conversation or KV cache across requests. Native prompts are imported from the pinned GameScaling checkout at `/10623_GenAI/runtime/upstream/GameScaling`; clone the URL and commit in `models.json` when reproducing elsewhere. JARVIS's vocabulary and camera conversion were checked against its pinned official decoder in `/10623_GenAI/runtime/upstream/JarvisVLA`.

## Baseline checks

```bash
python -m experiments.frozen_guidance.offline --model gamescaling \
  --frames 3 --output /10623_GenAI/data/runs/new-gamescaling-offline

source /10623_GenAI/runtime/activate.sh
export CUDA_VISIBLE_DEVICES=0
python -m experiments.frozen_guidance.rollout --model gamescaling \
  --task mine_oak --seeds 1101 --steps 80 \
  --output /10623_GenAI/data/runs/new-gamescaling-oak
```

Use `--model jarvis` with the JARVIS service for its runs. Outputs must be new directories. Each real episode saves initial evaluator state, every primitive image and transition, raw model outputs and prompts, decoded controls, executed durations, latency, and a final result. `status=completed` is not equivalent to success. Infrastructure exceptions have null success and must not be pooled with completed task failures.

Task fixtures:

| Task | Success check | Role |
| --- | --- | --- |
| `mine_oak` | At least one new `mine_block.oak_log` event, wooden axe, four-block trunk | Manuscript-style development fixture; pickup not required |
| `kill_sheep` | At least one new player `kill_entity.sheep` event, iron sword, fenced arena | Manuscript-style moving-target fixture |
| `collect_dirt` | Conservative minimum of mined, picked-up and inventory-gain evidence reaches four | Earlier remote-branch diagnostic |

These are rebuilt development arenas, not the manuscript's original benchmark distribution. Layout seeds determine start position and heading; they do not reset all game RNG. Guidance deployment rejects both repeated exploration seeds and different seeds that generate the same discrete layout. Final held-out worlds must be reserved separately.

GameScaling's six 33 ms key groups are resampled to four 50 ms Minecraft ticks using the official grouping `[0,1], [2], [3], [4,5]`. Aggregate yaw is `X * 0.192` degrees and pitch is `Y * 0.108` degrees. JARVIS retains its 21-bin mu-law vocabulary, then holds the chosen buttons for the experimental four-tick interval while distributing the total camera angle across it. That four-tick JARVIS adapter is an experimental interface, not a claim of unchanged official rollout timing. Consecutive attacks have no inserted release. Invalid output becomes four budget-consuming waits. Source-only GameScaling keys and ignored scroll are recorded.

## Exploration and revision

```bash
python -m experiments.frozen_guidance.branching --task mine_oak \
  --seeds 2101 2103 --width 4 --horizon 40 --sets-per-round 1 \
  --proposal-mode sample --approximate-pilot \
  --output /10623_GenAI/data/runs/new-branch-pilot
```

`--width` is fixed within a run. Native sampling deduplicates **executed controls**, not response text, and fails if it cannot obtain the requested width within six times as many calls. Batch proposal mode is available for comparison. `--proposal-mode perturb --width 8` evaluates a separately labeled fixed perturbation grid; it must not be presented as the manuscript's original proposal distribution.

The default branch starts with a distinct sampled four-tick prefix and then runs the same frozen actor in a closed loop up to the common tick horizon. `--open-loop` instead executes the supplied sequence and repeats its last chunk. Both modes log their actual controls. Success, termination and errors can end a branch early; there is no requirement to complete the whole task. Nonterminal/no-event branches are retained. A short unchanged scene is not automatically labeled stalled.

The selected outcome prioritizes verified success, then progress, with deterministic index tie-breaking. Its continuation is restored/replayed for the next branch set. Every discarded branch remains in `group.json`. Current restoration reconstructs the fixture and replays its prefix, so it both lacks full hidden-state equivalence and incurs additional prefix cost. `costs.py` includes those replay ticks and all saved model calls. No parallel throughput improvement is claimed.

Structured learning uses all grouped records and requires supported branch IDs for every rule. A revision contains applicability, procedure, avoid, expected effect, observation ticks, recovery, limitations, and evidence. Unknown citations are rejected. This is only a syntactic/provenance check; it cannot prove that generated prose interprets evidence correctly.

To iterate the learner without paying for new simulations:

```bash
python -m experiments.frozen_guidance.relearn \
  --groups /path/to/round-0-set-0/group.json --task mine_oak --seeds 2101 \
  --mode prose --output /10623_GenAI/data/runs/new-learner
```

The prose mode reduces formatting demands on the 2B model. It preserves exactly the generated note and records **round-level programmatic attribution**, which is weaker than claim-level model citations. It is an ablation, not silently treated as the structured method. Raw failed responses are preserved. Semantic errors must be reported, not fixed by silently substituting human-written tips and calling them learned guidance.

For consecutive exploration rounds using this simplification, pass `--learner-mode prose` directly to `branching`. The default remains `structured`; a structured failure does not silently fall back to prose. The completed runs reported here used explicit `relearn` calls after the strict learner failures.

## Frozen deployment and prompt placement

```bash
python -m experiments.frozen_guidance.paired \
  --guidance /path/to/guidance.json --seeds 1101 1102 1103 \
  --steps 120 --frames 1 --conditions baseline user system user_feedback \
  --output /10623_GenAI/data/runs/new-paired-pilot
```

The paired runner copies and hashes one guidance artifact before running. It randomizes condition order within each layout. Every condition uses the same per-decision generation cap and primitive tick budget. It never updates guidance, searches alternatives, or backtracks during deployment. Only RGB and executed controls enter the actor; event counters and voxel telemetry remain evaluator/learner information. A native model can spontaneously emit reasoning even when explicit feedback was not requested, so the `feedback` flag describes the prompt intervention, not guaranteed absence of reasoning.

The initial default is **user guidance**, beside the task and current observations, preserving the model's native system formatting. `system` appends the same text to the native system message. Because each request rebuilds a finite context, frozen guidance is supplied at every decision; this is not a learning update. Context modes retain actual available frames (no fabricated padding); 16-frame mode uses consecutive primitive ticks and records timestamps. These prompt placements must be compared empirically; neither is assumed superior.

The pinned GameScaling chat template ignores `enable_thinking`; a request for feedback can still return an empty think block. `--force-feedback` uses the tested native `<think>\n` opening and logs whether nonempty feedback actually appeared. `prefill_baseline` and `prefill_user` are paired controls for separating this intervention from guidance. Prefixing arbitrary words such as `Observed effect:` was tested and produced malformed actions, so that failed prefix is not the default. Even valid generated feedback can be visually false or inconsistent with the chosen action; nonempty text is not a correctness metric.

The primary paper evaluation should use the full 600-tick cap, held-out worlds, and matched 16-frame conditions after choosing the horizon/guidance on development data. Short 80/120-tick runs here are pilots. `metrics.py` reports paired differences and small-sample bootstrap intervals, successes-only timing, and invalid outputs. Recovery remains null until independently audited stalled segments and subsequent progress have been annotated; “no event” is insufficient for its denominator.

## RoboBranch details that affect this implementation

The supplied RoboBranch manuscript (Sections 3–4 and Appendix A) uses local tool/control horizons, not mandatory full-episode branches. It keeps unsuccessful and unselected outcomes, preserves their shared-origin grouping, separates chosen continuation from success, updates guidance once per exploration round, and freezes it before evaluation. Its guidance also includes limitations and conditional recovery rather than universal retry counts. Those distinctions are retained here.

Its one-response proposal generation and parallel simulator/shared-model runtime are separate engineering contributions. A serial one-GPU pilot cannot inherit its reported speedup. It uses a capable general-purpose agent/learner around frozen VLA/tools; a domain-trained 2B action model should not be assumed equally reliable at structured proposal and evidence interpretation. Its actor/evaluation signal interface also includes robot/progress information, whereas this project's actor is restricted to RGB and executed controls. Those are material differences, not prompt details.

References: [official JARVIS implementation](https://github.com/CraftJarvis/JarvisVLA), [official GameScaling implementation](https://github.com/THUSI-Lab/GameScaling), and the two local PDFs supplied for this task.

## Checks

### Model-predicted process rewards

`process_reward` asks the same frozen GameScaling checkpoint to assess alignment,
relative distance and task effect for each recorded branch. The judge receives
before/after RGB and executed controls only. Its signed ordinal reward vector is
an unverified prediction: unknown/invalid answers remain null, and no total scalar
reward is silently manufactured. Evaluator success is supplied separately to the
guidance learner, with the original images, all model assessments and controls.

```bash
python -m experiments.frozen_guidance.process_reward \
  --groups /10623_GenAI/data/runs/branch-perturb-k8-h40/round-0-set-0/group.json \
  --task mine_oak --seeds 2101 \
  --output /10623_GenAI/data/runs/new-process-guidance
```

The initial run produced 21/24 answers in the requested categorical format, but
several distance judgments mistook camera rotation for approaching the stationary
target. Syntactic validity is not process-reward accuracy. Raw generations,
image hashes and an independent consistency audit are preserved under
`/10623_GenAI/data/runs/process-reward-k8`.

Rollouts and `paired` now accept `--temperature`; the default remains 0 for
compatibility with earlier runs. At nonzero temperature, each decision uses
`layout_seed * 10000 + decision_index` as its sampling seed, shared across paired
conditions. The backend uses top-p 0.95. Temperature 1.0 was motivated by the
pinned upstream policy default; this alone does not reproduce its full history,
prefill, token budget, or sampling configuration. Compare guidance conditions at
the same temperature before attributing changes to guidance.

The bounded `batch` runner also accepts a per-case `interface: "semantic"`.
This is an explicitly different control interface: the model chooses TURN_LEFT,
TURN_RIGHT, LOOK_UP, LOOK_DOWN, ATTACK, FORWARD or WAIT; a fixed translator applies
5-degree camera turns over four ticks or the corresponding button. It receives
no evaluator state. A token trie constrains generation to the declared labels;
this avoids inserting waits merely because the model writes a grammatical
variant such as "Attacking ...". This constraint applies only to the semantic
ablation, never to the native policy. The raw semantic choice is saved separately from translated
native-format controls. This ablation isolates visual control selection from
native action-token generation; its results must not be presented as unchanged
native-policy performance. Baseline and guidance share the same translator.

For the additional GPU experiment and its limitations, see
`/10623_GenAI/temp/process_reward_gpu_run_zh.md`.

```bash
python -m unittest experiments.frozen_guidance.test_contracts -v
python -m unittest experiments.frozen_guidance.test_process_reward -v
python -m unittest discover -s experiments/effect_control/tests -v
python -m unittest discover -s experiments/effect_control/curation -p 'test_*.py' -v
python -m compileall -q experiments/frozen_guidance
python -m experiments.frozen_guidance.costs /path/to/branch-run
```

Exact restoration requires a future backend covering world blocks/tile entities, player and entity state, entity AI/RNG, damage/cooldowns, client mining-controller state, held inputs, simulator clocks and relevant rendering state, plus Python history and random state. Validation must include restore/replay of identical action suffixes, not only equality of starting RGB. Until that dependency is resolved, the exact method and its held-out improvement remain unverified.
