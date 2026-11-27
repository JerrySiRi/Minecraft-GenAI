# Frozen guidance development results

Subsequent process-guidance experiments are documented in
[/10623_GenAI/temp/process_reward_gpu_run_zh.md](/10623_GenAI/temp/process_reward_gpu_run_zh.md).
With native sampling at temperature 1.0, all three development layouts succeeded;
mean successful ticks were 59 without guidance, 51.67 with the old guidance and
51 with the new process-assessment guidance. Two additional random draws on one
difficult development layout produced 0/2, 1/2 and 2/2 successes respectively.
These are small exploratory signals, not held-out evidence or proof that process
rewards caused the improvement. The judge made factual errors, the learner prompt
also changed, and exact restoration remains unavailable. The measurements below
describe the earlier pilot, predominantly using greedy decoding.

These measurements were collected locally on one NVIDIA RTX 4090 (24 GB), without SFT or other weight updates. Both downloaded policies run successfully. The current branching/guidance implementation is a development pilot: **no deployment improvement has been established**, and the exact shared-state method in the project manuscript remains incomplete because the simulator cannot yet restore its full state.

## Reproducible artifacts

- Working repository: `/10623_GenAI/Mine`, branch `codex/frozen-branch-guidance`; base `origin/main@963ca3f`.
- Evaluation sample source: unchanged curation files from `origin/codex/vpt-curation-samples@9f54164`.
- JARVIS-VLA: `/10623_GenAI/models/JARVIS-VLA`, `CraftJarvis/JarvisVLA-Qwen2-VL-7B@27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971`.
- GameScaling: `/10623_GenAI/models/GameScaling-2B-S1`, `THUSI-Lab/GameScaling-2B-S1@b539c8d20d9167afa90988018c1f6201319b9ad6`.
- Download verification: each model directory contains `download-manifest.json` with SHA-256 file hashes; `/10623_GenAI/data/model-provenance.json` records both downloads.
- Runtime/PDF provenance: `/10623_GenAI/data/reproduction-manifest.json`; completed episode records are indexed in `/10623_GenAI/data/completed-episode-index.json`.
- Run outputs: `/10623_GenAI/data/runs`. Complete commands and implementation choices are in [README.md](README.md).
- Both supplied PDFs were read. This report distinguishes manuscript requirements, RoboBranch design guidance, and the behavior actually measured here.

Inference uses BF16 and SDPA, with one checkpoint loaded at a time. Game rendering is on CPU. The inference and simulator Python environments are separate. No cloud GPU or external model API was used.

## Native model and sample checks

The three remote-branch examples comprise two oak training rows and one dirt validation row. The available bundled WebM previews were decoded with their recorded source offsets into `/10623_GenAI/data/vpt-smoke`. These checks establish valid native action output, **not interactive task success or action accuracy**. Original-resolution source downloads were attempted but did not finish; their partial download/status is under `/10623_GenAI/data/vpt-original`. They were not used as a completed evaluation dataset.

| Checkpoint | Context | Valid outputs | Mean generation time | Peak PyTorch allocation |
| --- | --- | --- | --- | --- |
| GameScaling-2B-S1 | 1 frame | 3/3 | 1.881 s | 5.55 GiB |
| GameScaling-2B-S1 | 3 frames | 3/3 | 1.279 s | 5.55 GiB |
| JARVIS-VLA | 1 frame | 3/3 | 0.499 s | 15.48 GiB |
| JARVIS-VLA | 3 frames | 3/3 | 0.264 s | 15.54 GiB |

Artifacts: `gamescaling-offline-{1f,3f}` and `jarvis-offline-{1f,3f}` under the run root. Tiny samples and warm-up differences make these timing values unsuitable as model speed rankings. GPU values are PyTorch peak allocation, not total board usage. `mean_latency_s` in existing episode records measures the backend generation call, excluding request encoding, image preprocessing and simulation; `wall_seconds` measures the episode loop, excluding simulator startup and arena construction.

Both checkpoints also completed a real Minecraft oak demo on layout seed 1101, with a wooden axe and success verified by a new `mine_block.oak_log` event:

| Checkpoint | Success | Primitive ticks | Decisions | Invalid outputs | Episode wall time |
| --- | --- | --- | --- | --- | --- |
| GameScaling-2B-S1 | Yes | 34 | 9 | 0 | 16.09 s |
| JARVIS-VLA | Yes | 34 | 9 | 0 | 6.81 s |

Artifacts: `gamescaling-oak-smoke/1101` and `jarvis-oak-smoke/1101`, including `rollout.mp4`, frame images, executed controls, prompts, raw generations and evaluator telemetry. The JARVIS adapter holds its native decoded buttons across the experimental four-tick interval; this is not a reproduction of its official timing protocol.

## Exploration and learner iterations

Exploration used seed 2101, a distinct layout from all three deployment layouts. Branches start with a distinct four-tick control prefix, then continue with the frozen actor until local horizon 40 or verified success/termination. Forty ticks is two seconds of simulated time, long enough for the successful stationary oak demo but not justified as an optimal horizon for all tasks.

| Iteration | Proposal source | Width | Outcomes | Learner outcome |
| --- | --- | --- | --- | --- |
| Structured proposal probe | One model response | Requested multiple | Malformed candidate JSON | Rejected; no fabricated candidates substituted |
| `branch-pilot-k4-h40` | Distinct native stochastic samples | 4 | 0/4 verified successes | Structured learner produced placeholder citations; rejected |
| `branch-perturb-k8-h40` | Native proposal plus fixed camera/movement perturbations | 8 | 1/8 success, at 38 ticks | Structured learner produced malformed evidence JSON; rejected |
| `learner-prose-k8` | Reuse all eight saved outcomes | 8 records | No new simulator trials | Same frozen GameScaling checkpoint produced a prose guidance note |

The successful perturbation first turned yaw by -20 degrees over four ticks, then let the actor mine. This is evidence that a control adjustment can solve the development layout. It is not evidence that the actor learned to make that adjustment from textual guidance. The perturbation grid is an explicitly different proposal distribution from eight independent model proposals.

The K=4 run consumed 160 branch ticks plus 40 selected-prefix replay ticks, and 41 recorded model calls (including discarded continuation/learner calls). The K=8 run consumed 318 branch ticks plus 38 replay ticks, and 74 model calls. Their branch-group wall times were approximately 173 s and 326 s respectively. Arena setup/settling work and later independent `relearn` calls are additional costs. There was no parallel rollout speedup.

The prose learner used the grouped outcomes, executed controls and before/after images from all branches. Its frozen note recommends sustained attack, slight re-aiming when the crosshair drifts, checking breaking evidence, and reassessment when progress is absent. It omits the decisive observed directional correction and can overgeneralize. It was deployed as generated, with no human-written replacement presented as learned output. Attribution is programmatically to the whole round, weaker than claim-level model citations. Both strict learner failures and the prose ablation are preserved on disk.

A further **cross-model learner ablation** supplied the same eight GameScaling branch records to frozen JARVIS-VLA (`jarvis-cross-learner-k8`). JARVIS returned its native reserved action tokens instead of the requested structured guidance JSON; validation rejected the response and no guidance was deployed. The call processed 6,098 input tokens, generated 8 tokens in 2.00 s, and used 16.79 GiB peak PyTorch allocation. Increasing checkpoint size by substituting another specialized action policy did not solve the learner interface in this probe. This is distinct from testing a capable general-purpose reasoning model as learner.

### State restoration limitation

Every recorded branch starts from command reconstruction plus replay of the saved prefix. The early K=4/K=8 signatures matched the recorded player/inventory/voxel observables, while **RGB hashes differed in every branch**. These signatures did not establish equality of controller state, entities, RNG, damage cooldowns, rendering state or clocks. Later code expands signature fields and saves each branch primitive transition, but those additions do not retroactively enrich earlier records or make restoration exact.

`Arena.exact_restore=False`; exact mode fails before simulation unless the caller explicitly selects `--approximate-pilot`. The local preflight found neither CRIU nor the required checkpoint/ptrace/admin capabilities. An engine-supported snapshot backend and identical-suffix restore/replay tests are required before labeling any result an exact shared-state experiment. Early branch runs retain before/after images and decision/control records; primitive frame/telemetry capture was added afterwards for subsequent runs.

## Frozen deployment comparisons

The frozen prose note from `learner-prose-k8/guidance.json` was copied and hashed before evaluation. Deployment never branched or revised the note. Conditions had matched token/tick limits, and condition order was randomized within each layout. Layouts were distinct from exploration, but they are only development fixtures, not a held-out benchmark. Command reconstruction is also an imperfect reset for paired trials.

### One-frame context, 120-tick budget, three layouts

| Condition | Successes | Successful tick counts | Invalid outputs | Nonempty generated feedback |
| --- | --- | --- | --- | --- |
| Baseline | 2/3 | 34, 39 | 0/49 decisions | 1/49 |
| Guidance in user prompt | 2/3 | 39, 39 | 0/50 | 1/50 |
| Guidance appended to system prompt | 2/3 | 39, 39 | 0/50 | 1/50 |
| User guidance plus feedback request | 1/3 | 39 | 0/70 | 0/70 |

Artifacts: `paired-k8-prose-1f`, seeds 1101, 1102, 1103. Neither placement improved observed success, and both successful guidance conditions were slower on seed 1101. The feedback-request condition did not actually produce nonempty feedback, so it cannot validate feedback-before-action. A native model may spontaneously emit reasoning without the explicit request.

### Sixteen-frame context, difficult layout 1102, 80-tick budget

Both baseline and user guidance failed at 80 ticks, with 0 invalid outputs in 20 decisions each (`paired-k8-prose-16f`). Consecutive primitive images were actually supplied; later requests processed approximately 5,732 or more input tokens, versus approximately 2,299 with one frame. The additional context did not solve this one development case. This is not a powered comparison of history length.

### Explicit feedback and moving-target diagnostics

The pinned GameScaling chat template ignores `enable_thinking`. A native `<think>\n` prefill produces nonempty feedback, whereas an arbitrary `Observed effect:` prefix produced incomplete native actions in a separate probe. Even valid feedback sometimes claimed that the crosshair was on the log despite the image showing background, or described attacking while outputting no-op controls. Nonempty feedback must therefore be distinguished from accurate feedback and consistent control.

The diagnostic artifacts are under `feedback-and-sheep-diagnostics`. On oak layout 1102 with 16 frames and 80 ticks:

| Condition | Success | Nonempty feedback | Invalid outputs | Mean generation time |
| --- | --- | --- | --- | --- |
| Native think prefill, no guidance | No | 20/20 | 0/20 | 3.650 s |
| Native think prefill, user guidance | No | 20/20 | 4/20 | 3.702 s |

Thus the prefill intervention successfully elicited text but did not recover control on this layout, and guidance introduced malformed action outputs in this run. These results support inspecting feedback correctness and text/action consistency before scaling the experiment.

The GameScaling sheep diagnostic completed 80 ticks with 0/20 invalid outputs and no verified kill. The initial image preceded the sheep's appearance; later images confirmed the spawned sheep. This is retained as an interface diagnostic rather than a clean initial-state comparison. Subsequent code adds 20 setup ticks after summoning to allow the entity to appear before actor step zero. The `mobs` field in this early run was empty because no nonempty mob query was configured; it must not be interpreted as proof of absent entities. Sheep success is evaluated using player kill counters.

JARVIS's subsequent sheep run (`jarvis-sheep-smoke/1101`) used that setup wait, and the saved initial image was manually checked to contain the sheep. It completed 80 ticks with 0/20 invalid outputs and no verified kill, mean generation time 0.333 s and episode wall time 15.43 s. Its frames, controls, telemetry and video are saved. This verifies the moving-target interface, not task-solving competence or a paired comparison with the earlier GameScaling setup.

## Design decisions and remaining work

1. **Feasibility ordering:** native inference and a single-trajectory baseline first; then native multi-call proposals and short serial branches; prose guidance as an explicit simplification; fixed perturbations as a separate proposal ablation; structured multi-candidate generation and exact snapshots only after their contracts pass. The full ranking is in README.
2. **Branch count:** K=4 is a cheaper initial probe; K=8 found one useful outcome only after changing the proposal distribution. These results do not isolate a width effect and do not establish an optimal K.
3. **Branch duration:** use a common local horizon with early stopping for success/error. A branch need not complete the full task. H=40 worked for local oak mining after alignment; longer horizons should be compared on development cases before the manuscript's full 600-tick evaluations.
4. **Revision:** retain the whole shared-origin group, including failures and unselected branches. Update once after the exploration round, using observed effects and trace evidence; reject invalid citations. The 2B checkpoint's structured output and visual interpretation are currently bottlenecks. A stronger separate learner would be a different experimental condition and must be labeled accordingly.
5. **Guidance placement:** the implemented default is in each user request beside the task and RGB observations, preserving the native system prompt. Repeating frozen guidance in a stateless request does not update it. System injection remains an ablation; this pilot found no success advantage for either placement.
6. **RoboBranch implications:** short local branches, preserved unsuccessful outcomes, conditional guidance/recovery, and frozen deployment transfer directly. Its capable general-purpose agent, richer observation interface, one-call proposals, and parallel workers cannot be assumed to transfer to a domain-trained 2B policy and serial 4090 setup.
7. **Evaluation:** resolve exact restoration and reliable evidence interpretation before claiming the manuscript method. Then reserve genuinely held-out worlds, use matched 600-tick conditions and sufficient layouts, account for all exploration cost, and audit stall/recovery annotations. Recovery remains null here. Small-sample/constant-difference bootstrap intervals are suppressed; 2/3 versus 2/3 does not establish equivalence.

## Validation

The new contract suite checks native decoding/resampling, invalid-output waits, JARVIS camera decoding, exact-mode rejection, citation validation, paired budget matching, and retention/selection of branch outcomes. Nine tests passed. The existing effect-control suite (54 tests) and remote-branch curation suite (6 tests) passed. Actual GPU inference and real Minecraft runs provide the integration evidence above; compile and whitespace checks are also run before handoff. Test logs are under `/10623_GenAI/data`.
