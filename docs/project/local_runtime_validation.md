# Local Runtime Validation

Date: November 14, 2026. This report describes development checks, not research results. The fixed arenas are integration fixtures; the final task distribution and human completion trials remain acceptance gates in the [development plan](effect_control_development_plan.md).

Follow-up: [Startup Stability and Task Feasibility](startup_stability_and_task_validation.md) records the subsequent crash investigation, supervised launcher, and real-game task replays. The observations below describe the earlier implementation state.

## Installed environment

| Component | Observed value |
| --- | --- |
| Dedicated WSL distribution | `MineStudio`, Ubuntu 22.04.5, stored at `D:\MineStudio-WSL` |
| Linux account | `minestudio` |
| Virtual environment | `/opt/minestudio-runtime/venv` |
| Runtime source mirror | `/opt/minestudio-runtime/source` |
| Engine assets | `/opt/minestudio-runtime/assets` |
| Model cache | `/opt/minestudio-runtime/huggingface` |
| Episode artifacts | `/opt/minestudio-runtime/runs` |
| Python | 3.10.12 |
| Java | OpenJDK 1.8.0_512 |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8188 MiB, driver 566.07 |
| PyTorch / CUDA wheels | 2.6.0+cu124 / CUDA 12.4 |
| Torchvision | 0.21.0+cu124 |
| Transformers / PEFT / Accelerate | 4.51.3 / 0.15.2 / 1.6.0 |
| NumPy / OpenCV / Pillow | 1.26.4 / 4.8.0.74 / 11.2.1 |
| Rendering | Xvfb and CPU software rendering; VirtualGL GPU rendering was not configured |
| MineStudio package | 1.1.5, upstream commit `278aa8553668d591339dbf30d281594ed06ee882` |
| Qwen snapshot | `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3` |
| Engine JAR SHA-256 | `ec966a21a7bfc82ce56c4980649dc351254d4bb4d69ab08f5f836f1aa02afe30` |

The installed transitive versions are captured in [requirements-linux.lock.txt](../../experiments/effect_control/requirements-linux.lock.txt). The installer uses this file as constraints after installing the CUDA wheels. This records the environment used for these checks; it does not certify every optional upstream training, rendering, or data path. `pip check` reported no broken requirements.

## Verification

| Check | Result |
| --- | --- |
| Host protocol tests | 27 passed, including exact 600-step/150-decision execution, malformed-output waits, diagnostic failure records, and sparse relative voxel conversion |
| Dedicated Linux protocol tests | The same 27 tests passed; Python compilation also passed |
| Upstream simulator | Passed launch, 100 random native steps, and close; its first 50-step timing report averaged 18.53 FPS |
| Repeated simulator launch | Launched again for the project task check |
| Initial project attempt | Correctly rejected an invalid spawn; see the initialization fix below |
| Corrected project arenas | Dirt, oak, and digging wait episodes completed at exactly 20 steps / 5 decisions, without false success |
| Frozen B0 control loop | `dirt-b0-002` completed 20 steps / 5 decisions; 0 invalid outputs; task success=false |
| One/three-frame Qwen inference | `qwen-probe-003` completed both FP16 shape probes on visually checked frames |

Upstream startup emitted Narrator, Realms, and an optional OptiFine texture warning while its simulator check still completed. Task-frame inspection confirmed readable Minecraft output, including the crosshair and hotbar. The upstream timing is a short software-rendering measurement, not a model throughput estimate.

The final dirt initial image contains no setup chat. The vanilla movement tutorial toast remains part of the full game frame. The wait episodes establish connectivity and conservative failure handling, not human task feasibility. The short B0 episode collected zero new dirt; it is not a full 600-step baseline evaluation.

### Local inference measurements

The final probe loaded the frozen model in 9.85 seconds. Each image produced processor grid `[1, 18, 32]`, matching width 448 and height 252 with the model's 14-pixel patches.

| Input / output format | Input tokens | Generated tokens | One measured call | Peak allocated VRAM | Peak reserved VRAM |
| --- | --- | --- | --- | --- | --- |
| One image / B0 | 441 | 31 | 4.49 s | 7,685,209,600 bytes (7.16 GiB) | 7,751,073,792 bytes (7.22 GiB) |
| Three images / untrained M prompt | 790 | 31 | 4.08 s | 7,815,900,160 bytes (7.28 GiB) | 8,011,120,640 bytes (7.46 GiB) |

These are single calls with different prompts and warm-up states, not a comparative latency benchmark. The three-frame call omitted the required effect line and was correctly rejected as `invalid_effect_format`; this confirms tensor/generation connectivity, not valid M behavior. No B1/B2/M adapter has been trained.

The final B0 control episode's five inference calls took 2.91–4.61 seconds each; total episode time including reset/setup and execution was 92.12 seconds, excluding model loading. One local FP16 inference process fits in 8 GB with limited headroom. Training memory requirements remain unmeasured.

## Integration issues addressed

1. **Editable installation on `/mnt/c`:** package metadata creation failed with `Operation not permitted`. The installer now uses a disposable Linux source mirror. Windows remains the canonical development checkout.
2. **Image-library compatibility:** the first Albumentations candidate required a newer OpenCV than upstream's pinned version. The experiment constraints use Albumentations 1.3.1 and NumPy 1.26.4; the upstream dependency declarations remain unchanged.
3. **Windows shell line endings:** the upstream launcher had a CRLF shebang and could not execute on Linux. Synchronization normalizes shell scripts and sets their executable bit in the Linux mirror. Project shell files also have an LF Git attribute.
4. **World edits outside loaded chunks:** the first dirt attempt teleported to an arena whose foundation had not been created. Spawn validation rejected y=87.998 instead of y=100, producing `infrastructure_error` and `success=null` at zero task steps. Setup now relocates in spectator mode, force-loads the arena chunks, waits, builds the fixture, and switches to survival before the verified initial snapshot. These setup steps are outside the task budget.
5. **Source provenance across Windows and WSL:** the mirror records its originating Git revision and dirty status, using CRLF-aware status checks. Each attempt also hashes the experiment source files, so an uncommitted development run is not represented as the previous documentation commit alone.
6. **Sparse relative voxel observations:** the real engine reports offsets from the floored player position, uses half-open query bounds, and omits air cells. This was checked against both a captured snapshot and the installed JAR's `EnvServer.getInfo` implementation. The adapter converts offsets to world positions and fills omitted cells only inside a known fresh query. A missing response, missing origin, duplicate entry, out-of-bounds offset, or absent query coverage is rejected. The arena is force-loaded before checking its targets. The factory rejects a changed engine hash until these semantics are revalidated.
7. **Privileged information in pixels:** visual inspection of the first working dirt fixture revealed setup-command feedback, including teleport coordinates, in the chat overlay. Setup now disables command feedback before issuing other commands. Minecraft still displays command errors, so setup includes a fixed 240-step settling period to let those messages and item-name overlays fade before task step zero. The earlier fixtures and probes are retained as debugging artifacts and excluded from research data. Model shape/memory checks alone do not certify a clean policy input; inspect the actual initial frames.

One digging startup disconnected before task step zero because the JVM crashed in native `liblwjgl_stb.so`. A fresh sequential attempt completed. The cause is not established or fixed; preserve `dig3_fill1-wait-001` and its engine log. Startup robustness and a bounded attempt/retry scheduler remain requirements before bulk experiments. The project recorder now retains Python tracebacks as `exception.json` for infrastructure failures.

No upstream Python modules were modified. Keep inference and training claims separate: a model load or shape probe does not establish task competence or fine-tuning feasibility.

## Reproduce and continue

Enter the dedicated environment from PowerShell with `wsl -d MineStudio -u minestudio`. In Linux, use the Windows checkout to synchronize changes:

```bash
cd /mnt/c/Users/Vicco/Desktop/Aworkshop/cmu/2026Fall/GenAI/project/MineStudio
bash experiments/effect_control/sync_runtime.sh
source /opt/minestudio-runtime/venv/bin/activate
export MINESTUDIO_DIR=/opt/minestudio-runtime/assets
export HF_HOME=/opt/minestudio-runtime/huggingface
cd /opt/minestudio-runtime/source
python -m unittest discover -s experiments/effect_control/tests -v
python -m experiments.effect_control.run --task collect_dirt --seed 42 \
  --steps 20 --policy wait --output /opt/minestudio-runtime/runs/dirt-wait-new
```

Use a new output directory for every attempt. For a model-only shape and memory probe, supply a recorded episode containing at least two complete decisions:

```bash
python -m experiments.effect_control.probe_qwen \
  --episode /opt/minestudio-runtime/runs/dirt-b0-002 \
  --output /opt/minestudio-runtime/qwen-probe-new.json
```

The probe uses the frozen model with one-frame B0 and three-frame M-format prompts. The latter is explicitly an untrained shape probe, not an M result. It records actual image grids, input/output token counts, latency, peak allocated/reserved GPU memory, and raw output.

Local copies of the run directories, model probe reports, preflight report, test log, and Minecraft logs are under `output/effect-control/validation-2026-11-14/` in the Windows checkout. This directory is intentionally ignored by Git. Earlier failed or superseded attempts remain present; use `dirt-b0-002` and `qwen-probe-003.json` for the final clean-input checks. Episode metadata records the uncommitted development source hash; the code was committed after validation.

Before P1/P2 acceptance, complete human task trials, camera/hotbar/counter checks, reset reproducibility checks, and full-budget B0 rollouts for all tasks. Dataset conversion, annotation, LoRA training, grouped splits, evaluation scheduling, and STEVE-1 replication are not implemented in this first slice. Do not infer that 8 GB inference capacity is sufficient for training.
