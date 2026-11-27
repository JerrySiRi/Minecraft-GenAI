# Frozen Guidance Implementation and Experiments

We implemented and tested training-free guidance adaptation on one local RTX 4090 24GB. GameScaling-2B-S1 serves as the frozen actor, process judge, and learner. The latest pilots show promising improvements under sampled native actions, but do not establish the independent benefit of process rewards or reproduce the full midway-report protocol.

## Changes implemented

- Added separate inference and simulator runtimes, pinned checkpoint downloads, and native action adapters for GameScaling and JARVIS-VLA. Both models passed offline interface checks and a real oak-mining demo.
- Implemented short branching rollouts, retention of all outcomes, guidance revision, frozen deployment, and paired evaluation with raw prompts, controls, images, telemetry, and costs.
- Added model-predicted process assessments for aiming alignment, relative distance, and visible task effect. Unknown or malformed judgments remain null; predictions are not treated as verified rewards.
- Added explicit temperature and sampling-seed controls. Native sampled comparisons use temperature 1.0 and top-p 0.95; greedy decoding remains the default unless overridden.
- Tested a separate constrained semantic-control interface. Its fixed five-degree turns caused oscillation and did not improve performance; it is not the primary method.

Implementation lives in [`experiments/frozen_guidance`](../../experiments/frozen_guidance/README.md). The relevant contract suites contain 15 passing tests.

## Current execution logic

1. **Explore.** Reconstruct a development state and run distinct four-tick prefixes, followed by the frozen actor up to a common local horizon. Trials used K4 native sampling and a separate K8 fixed camera/movement perturbation ablation, with a 40-tick horizon. Success or termination can stop a branch early; full-task completion is not required. Preserve unsuccessful and unselected branches.
2. **Assess process changes.** The same frozen model reads before/after RGB and executed controls. It predicts alignment improvement, distance change, and visible task effect, with natural-language explanations. This judge receives no event counters, world coordinates, or success labels. The implementation records an ordinal reward vector, without combining it into an unvalidated scalar score.
3. **Revise guidance.** A learner prompt supplies all branch records, model assessments, images, and separate verified success labels. The model generates conditional natural-language rules. Structured guidance produced invalid JSON or citations, so the deployed pilot uses prose with round-level evidence attribution. The latest process-guidance revision reused an existing K8 group rather than collecting new branches.
4. **Freeze and deploy.** Supply the fixed guidance in each user request alongside the task, RGB, and recent executed controls, preserving the native system prompt. Deployment follows one trajectory, with no branch execution or guidance updates. Native actions normally execute for four ticks; invalid outputs consume wait ticks. Sampling uses `sampling_seed * 10000 + decision_index`, with the layout seed as the default sampling seed.
5. **Evaluate independently.** Oak success requires a new `mine_block.oak_log` event; pickup is irrelevant. Sheep success requires a player-credited `kill_entity.sheep` event. Event telemetry stays outside the deployment actor. Report success, successful-episode ticks, invalid outputs, and latency. Recovery remains unreported until stalled/recovered segments are audited.

**Restoration is approximate.** The current backend reconstructs the arena and replays controls; it does not restore full world/entity, controller, RNG, or rendering state. Exact mode rejects this backend unless `--approximate-pilot` is explicitly selected. Branch continuation currently prioritizes verified success/progress; unreliable model process scores have not replaced that selection rule.

## Reproduction on the prepared local machine

These commands assume the existing Minecraft assets, pinned upstream checkouts, weights, and Python environments described in the [runtime guide](../../experiments/frozen_guidance/README.md). Run one model service and one simulator job at a time. Output directories must be new. Approximate resets and stochastic execution mean rerunning does not guarantee identical scores.

In terminal A, start the frozen model service:

```bash
cd /10623_GenAI/Mine
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
  /10623_GenAI/runtime/vla-env/bin/python -m experiments.frozen_guidance.backend \
  --model-path /10623_GenAI/models/GameScaling-2B-S1
```

In terminal B, run exploration, process assessment, and a new paired deployment:

```bash
cd /10623_GenAI/Mine
source /10623_GenAI/runtime/activate.sh
export CUDA_VISIBLE_DEVICES=0

python -m experiments.frozen_guidance.branching \
  --model gamescaling --task mine_oak --seeds 2101 \
  --width 8 --horizon 40 --sets-per-round 1 \
  --proposal-mode perturb --learner-mode prose --approximate-pilot \
  --output /10623_GenAI/data/runs/repro-branches

python -m experiments.frozen_guidance.process_reward \
  --groups /10623_GenAI/data/runs/repro-branches/round-0-set-0/group.json \
  --task mine_oak --seeds 2101 \
  --output /10623_GenAI/data/runs/repro-process-guidance

python -m experiments.frozen_guidance.paired \
  --guidance /10623_GenAI/data/runs/repro-process-guidance/guidance.json \
  --seeds 1101 1102 1103 --steps 120 --frames 1 \
  --temperature 1.0 --conditions baseline user \
  --output /10623_GenAI/data/runs/repro-paired
```

To rerun the **recorded comparisons using their original frozen guidance**, use the saved local manifests instead of the newly generated guidance above:

```bash
python -m experiments.frozen_guidance.batch --model gamescaling \
  --cases /10623_GenAI/data/process-sampling-cases.json \
  --output /10623_GenAI/data/runs/repro-recorded-comparison

python -m experiments.frozen_guidance.batch --model gamescaling \
  --cases /10623_GenAI/data/process-repeat-cases.json \
  --output /10623_GenAI/data/runs/repro-recorded-repeats

python /10623_GenAI/temp/analyze_process_batch.py \
  /10623_GenAI/data/runs/repro-recorded-repeats

python -m unittest experiments.frozen_guidance.test_contracts \
  experiments.frozen_guidance.test_process_reward -v
```

The first manifest contains 15 cases, including the separate semantic-interface ablation; the second contains six native-action cases. Stop the inference service with Ctrl-C when finished.

## Current experimental conclusions

The latest extension completed 27 Mine oak episodes: six greedy comparisons, 15 sampling/interface cases, and six additional random repeats. Interrupted diagnostic runs are excluded. These are one-frame, 120-tick development tests, not the planned 600-tick held-out evaluation. No new sheep guidance evaluation was performed.

**Native sampling, three layouts:**

| Guidance | Successes | Mean successful ticks | Episode wall time, total |
| --- | --- | --- | --- |
| None | 3/3 | 59 | 84.97 s |
| Previous prose guidance | 3/3 | 51.67 | 71.27 s |
| New process-assessment guidance | 3/3 | 51 | 67.44 s |

**Additional draws on difficult layout 1102:**

| Sampling seed | No guidance | Previous guidance | New guidance |
| --- | --- | --- | --- |
| 17 | Timeout at 120 ticks | Timeout at 120 ticks | Success at 66 ticks |
| 29 | Timeout at 120 ticks | Success at 55 ticks | Success at 79 ticks |

The new guidance improved completion in these two draws, but was slower than the previous guidance on seed 29. The repeat batch used initial world seed 1102, versus 1101 in the three-layout batch; cross-batch differences cannot be attributed solely to sampling seeds. Do not pool these repeated draws as independent held-out layouts.

Greedy native decoding remained at 2/3 success with or without the new guidance. Both constrained semantic-interface conditions scored 0/3, repeatedly turning without attacking. Explicit feedback generation and moving guidance to the system prompt did not establish gains in earlier pilots.

The process judge still made factual errors: six camera-only branches were labeled as getting closer. A revised distance prompt then labeled every branch unchanged, including the forward-control branch. Moreover, the learner prompt changed alongside the added assessments. Consequently, the results support **further testing of frozen guidance**, not a causal claim that process rewards alone produced the gains. Next priorities are a same-prompt assessment-removal control, calibrated visual process judgments, more isolated layouts/random repeats, and verified state restoration.

Wall times above cover episode loops, excluding startup, arena construction, and exploration/learning costs. The three-layout mean model-generation latency was 1.490 s/decision without guidance and 1.366 s/decision with new guidance; this excludes full request/preprocessing overhead and is not a controlled throughput benchmark.

Local evidence: `/10623_GenAI/data/runs/process-reward-k8`, `process-sampling-and-interface-v2/analysis.json`, and `process-sampling-repeats/analysis.json` under the same run root. Full provenance is in `/10623_GenAI/data/process-reward-experiment-manifest.json`; the detailed Chinese report is `/10623_GenAI/temp/process_reward_gpu_run_zh.md`.
