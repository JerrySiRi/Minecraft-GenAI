# Startup Stability and Task Feasibility

Date: November 14, 2026. This report follows [the initial local runtime validation](local_runtime_validation.md). All task completions in this report use fixed development recipes; they are not Qwen results, human demonstrations, or evidence of held-out generalization.

## Native crash investigation

The original JVM failure occurred at mission initialization in `liblwjgl_stb.so+0x2ee70`. The Python caller subsequently received an empty socket response. It was previously described broadly as a rendering crash; the STB library also implements audio decoding. The original detailed `hs_err_pid756.log` was removed when MineStudio cleaned its temporary instance directory, so the retained console log cannot identify the Java thread's full stack.

The unchanged runtime completed five ordinary fresh launches and four additional launches with a 10- or 20-second pause before sending the mission. No native crash was reproduced in these nine controls. This does not establish that the original issue disappeared.

Inspection of the exact installed engine shows the following concurrent path:

1. `EnvServer.setGameSetttings` sets master sound volume to zero when a mission arrives.
2. `GameSettings.setSoundLevel` calls `SoundHandler.setSoundLevel`.
3. Zero master volume invokes `SoundHandler.stop`, then `SoundEngine.stopAllSounds`.
4. This restarts the sound executor and releases sound channels while decoding/streaming runs on audio threads.

Concurrent decoder shutdown is a plausible cause. It remains a hypothesis without a reproduced crash stack. The [official LWJGL Vorbis example](https://github.com/LWJGL/lwjgl3/blob/master/modules/samples/src/test/java/org/lwjgl/demo/stb/Vorbis.java) also synchronizes operations on a decoder shared across threads; this supports the concurrency concern, not a diagnosis of this particular engine failure.

## Scoped runtime changes

- Start Minecraft with master and music volume zero in the runtime template, before menu streams can open. The engine already mutes sound at mission start and this experiment consumes RGB only.
- Preserve unrelated options and retain the previous options file. The original engine JAR and upstream Python modules remain unchanged.
- Write JVM fatal-error reports into a persistent diagnostics directory outside disposable instance storage.
- Run each supervised attempt in a fresh assets/bookkeeping directory, sharing only the engine and copying the runtime template. A dead worker cannot leave reset bookkeeping that blocks a later attempt.
- Permit one project worker at a time on the local runtime. Track and terminate only that worker's descendants, including detached JVM/Xvfb processes, with PID-reuse checks.
- Apply separate startup and episode deadlines. Allow at most three attempts and retain every failure. Never retry a completed task failure. Stop if process cleanup is incomplete.

`launch.py` is the recommended entry point. The original `run.py` remains available as a single-attempt worker without a watchdog. `summary.json` identifies the selected completed attempt; native logs, worker output, exit codes, timeout reasons, and cleanup status remain per attempt. No retry can turn an infrastructure fault into a task success without a new recorded episode.

## Startup verification

| Check | Evidence |
| --- | --- |
| Original runtime controls | 5 ordinary + 4 delayed starts completed; old crash not reproduced |
| Hardened startup checks | 5/5 fresh wait episodes, seeds 42-46, completed on their first attempt; startup 71.8-77.9 seconds; no remaining owned processes |
| Task launches | All seven development recipe runs started on the first attempt; six verified successes and one correctly rejected collection failure |
| GPU-loaded startup | Frozen FP16 Qwen B0 loaded, then Minecraft started and completed 4 steps / 1 valid decision on the first attempt; startup including model load 91.3 seconds, inference 3.92 seconds; task success=false |
| Real startup timeout and recovery | Corrected launcher stopped a real startup at the 25-second deadline, recorded `startup_timeout` with `task_success=null`, reported no cleanup error or remaining owned process, then completed a fresh 4-step wait episode on the first attempt |
| Fault injection | Worker exit, startup timeout, episode timeout, detached-child cleanup, and no retry of completed game failure passed under Linux |
| Dependency / engine scope | Same installed packages and engine hash as the initial report |

Finite successful startup samples cannot prove a zero crash rate. The change combines an audio-race mitigation with bounded operational recovery, rather than claiming the bundled native engine is repaired.

The first timeout injected during a real JVM startup exposed an additional WSL compatibility defect: `psutil.wait_procs` called `os.pidfd_open` and raised `OSError: [Errno 22] Invalid argument`. This interrupted supervisor reporting after termination. Process inspection found no surviving processes from that attempt, but its missing summary is retained as a failed diagnostic run. Cleanup now polls process identity/status through procfs, treats zombies as exited, and does not depend on `pidfd_open`. Unexpected cleanup errors are recorded and block further attempts instead of losing the report. A regression test runs cleanup with `pidfd_open` explicitly unavailable.

In total, the hardened development runs completed 14 ordinary first-attempt starts (five wait checks, seven task recipes, one Qwen check, and one post-timeout recovery). The two intentionally interrupted diagnostic starts are counted separately, including the original cleanup-reporting failure. No new native fatal-error report was produced. These are development checks across successive fixes, not a frozen-version reliability benchmark.

## Task validation method

The fixed action recipes run through the existing parser and four-step executor. They use the same initial arena, tools, view, and success evaluator as model episodes. There are no in-episode console commands, teleports, inventory grants, or evaluator-driven action changes. An evaluator may stop execution at first success, exactly as it does for model episodes.

An additional audit reads raw telemetry and independently checks:

- Collection: the four original target blocks were present initially and removed, at least four target blocks were mined and picked up, inventory increased by at least four, and no placement/recycling occurred.
- Digging: all three original cells were observed as air before the final state, the final top-to-bottom geometry is `air, air, dirt`, three blocks were mined, and a recorded use action changed the bottom cell from air to dirt while consuming one dirt item.
- All tasks: no chat command was submitted during task execution, and physical evidence agrees with the runner's completed-success result.

Each failed development recipe remains in the artifact history. Corrected recipes must be replayed in a fresh episode; a failed attempt is never relabelled. The shared task definitions and budgets are retained.

| Task | Seed | Result | Primitive steps | Independent evidence |
| --- | --- | --- | --- | --- |
| Collect four oak logs | 42 | Passed | 199 | Four original cells removed; mined/picked up/inventory gain = 4/4/4; no placement |
| Collect four dirt blocks | 42 | Passed, revised recipe | 133 | Four original cells removed; mined/picked up/inventory gain = 4/4/4; no placement |
| Dig three, fill bottom one | 42 | Passed | 45 | All three cells air at step 24; bottom placed at step 45; inventory 18 to 17; upper two remain air |
| Collect four oak logs | 43 | Passed | 199 | Same independent collection checks |
| Collect four dirt blocks | 43 | Passed, revised recipe | 133 | Same independent collection checks |
| Dig three, fill bottom one | 43 | Passed | 45 | Full excavation at step 24; direct placement and inventory evidence at step 45 |

Two useful development findings were retained:

1. The first dirt recipe ended after 132 steps with four blocks mined but only three items collected. Both the runner and independent audit rejected success. The revised fixed recipe allows a sweep back through the trench and additional pickup time; it is replayed from a fresh initialized world.
2. The first digging audit required an immediately updated placement counter and rejected the otherwise correct final state. At step 45 the bottom cell was dirt, the use action was recorded, and dirt inventory had fallen from 18 to 17, while the cumulative `use_item.dirt` counter was still zero. Mining counters also lagged some observed block removals. The corrected audit verifies the direct placement transition and retains the delayed counter as diagnostic evidence. No extra game step was added after first success and no success-evaluator rule was relaxed. The original rejected audit is saved as `task_audit_initial.json`. Regression checks reject correct-looking geometry without the prior excavation, use action, or item consumption, and reject incomplete transition history.

These fixtures establish that the native controls can reach each goal and that the evaluator agrees with observable state. Human data collection, trained-model performance, the final terrain distribution, and formal 600-step baseline evaluation remain separate work.

Both seeds initialize the same artificial arena geometry. The six successes are repeated integration checks, not an estimate of generalization. The shared four-step executor stopped inside the final action at first success. Across these six trajectories, the maximum observed per-step camera error was approximately `1e-6` degrees. The digging recipe emitted a single hotbar-2 pulse at step 41, then used the dirt item at step 45.

## Checks and saved evidence

The final Linux suite passed all 39 tests, including cleanup without kernel `pidfd` support, preservation of unexpected cleanup failures, and the digging audit counterexamples. Python compilation passed. The Windows suite passed 32 portable tests and skipped the seven Linux process tests; those seven passed in the dedicated runtime. No `dev-full` build target exists in MineStudio.

Artifacts are retained in Linux under `/opt/minestudio-runtime/stability/` and `/opt/minestudio-runtime/validation/`. A Windows copy, including raw frames, telemetry, worker/engine logs, task audits, test output, and MP4 replays, is under `output/effect-control/stability-2026-11-14/evidence/`. Diagnostic scripts and the host test log are in its parent directory. Engine assets and model weights are excluded from this export. Videos play recorded primitive-step frames at 20 FPS and exclude initialization; raw PNGs remain the primary visual record.

Successful seed-42 evidence:

- Oak: `validation/recipe-v1/collect_oak_logs/attempt-00/episode/`.
- Dirt: `validation/recipe-v2/collect_dirt-42/attempt-00/episode/`.
- Digging: `validation/recipe-v1/dig3_fill1/attempt-00/episode/`.

Seed-43 confirmations are under `validation/recipe-v2/<task>-43/attempt-00/episode/`. The failed 132-step dirt run remains under `validation/recipe-v1/collect_dirt/`. Episode metadata records the source revision, dirty state, and experiment source hash used at startup; these development artifacts precede the final commit. `control-calibration.json` records the observed camera and hotbar checks.

## Reproduction

Use the dedicated WSL environment and environment variables described in the initial report. Synchronize source from the Windows checkout, then run from `/opt/minestudio-runtime/source`:

```bash
python -m unittest discover -s experiments/effect_control/tests -v
python -m experiments.effect_control.launch --task collect_dirt --seed 42 \
  --policy wait --steps 4 --max-attempts 1 --startup-timeout 180 --episode-timeout 30 \
  --output /opt/minestudio-runtime/stability/new-start
python -m experiments.effect_control.launch --task collect_oak_logs --seed 42 \
  --policy recipe --max-attempts 1 --output /opt/minestudio-runtime/validation/new-oak
python -m experiments.effect_control.validation.audit \
  /opt/minestudio-runtime/validation/new-oak/attempt-00/episode
```

Use new output directories for every run. Inspect the first-attempt failure count in addition to eventual completion; retry success alone is not a startup reliability measurement.
