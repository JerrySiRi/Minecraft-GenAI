# Effect Conditioned Control

This package implements the first development slice of the course project without changing upstream MineStudio behavior. All project documentation is maintained in English. The [development plan](../../docs/project/effect_control_development_plan.md) describes the full research scope and later milestones.

## Available components

- Strict action/effect parsing with invalid output mapped to a budget-consuming wait.
- Four-step execution with camera totals, hotbar pulses, termination, and budget tails.
- Three-frame/two-action history, padding masks, and a policy input without telemetry.
- Conservative collection and digging/backfilling evaluators.
- Clearly labelled development arenas, lazy Minecraft integration, and a Qwen adapter.
- One-episode recording of decisions, primitive transitions, raw frames, telemetry, and outcomes.
- Read-only environment reporting and protocol tests that do not launch Minecraft.

The fixed arenas are integration fixtures, not the final benchmark. Human task completion, robust provenance in broader scenes, dataset conversion, annotation, LoRA training, manifest scheduling/retries, metrics aggregation, and STEVE-1 replication remain later work.

## Protocol checks

From the repository root, using Python 3.10 or later:

```bash
python -m unittest discover -s experiments/effect_control/tests -v
python -m compileall -q experiments/effect_control
python -m experiments.effect_control.preflight --output output/effect-control/preflight.json
```

The upstream project has no `dev-full` build profile. These focused checks replace any unrelated application's build command.

## Dedicated Linux runtime

The local development distribution is named `MineStudio` and stored on the Windows D drive. Use its `minestudio` account and `/opt/minestudio-runtime/venv`, not the host Python or a tool-owned WSL distribution.

`bootstrap_linux.sh` installs Ubuntu 22.04 system dependencies and creates the account/virtual environment. It is intended for root in this dedicated distribution. `install_runtime.sh` installs the experiment pins and captured Linux constraints as the `minestudio` user. Do not rerun provisioning in an unrelated distribution. The runtime report records the paths and versions actually checked.

Example PowerShell entry:

```powershell
wsl -d MineStudio -u minestudio
```

Install from the Windows checkout by running `bash experiments/effect_control/install_runtime.sh` inside Linux. The script synchronizes a disposable source mirror at `/opt/minestudio-runtime/source` before installing it. Direct editable installation under `/mnt/c` failed on file permissions on this machine. After source changes, run `bash experiments/effect_control/sync_runtime.sh` from the Windows checkout in Linux again. The mirror is replaced to match the checkout; keep assets, weights, and run outputs outside it.

Inside Linux, use the source mirror:

```bash
source /opt/minestudio-runtime/venv/bin/activate
export MINESTUDIO_DIR=/opt/minestudio-runtime/assets
export HF_HOME=/opt/minestudio-runtime/huggingface
cd /opt/minestudio-runtime/source
python -m experiments.effect_control.preflight
```

The engine and Qwen weights are separate downloads. The upstream command below explicitly permits the engine download and performs its simulator check:

```bash
python -m minestudio.simulator.entry -y
```

## Development episodes

Once dependencies and engine assets are available, run an integration episode with wait actions:

```bash
python -m experiments.effect_control.run \
  --task collect_dirt --seed 42 --steps 20 --policy wait \
  --output /opt/minestudio-runtime/runs/dirt-wait-001
```

Supported tasks are `collect_dirt`, `collect_oak_logs`, and `dig3_fill1`. Wait control verifies connectivity and recording; it is not B0 performance evidence. Development output is marked `development_validation_not_benchmark`.

For the frozen Qwen B0 model:

```bash
python -m experiments.effect_control.run \
  --task collect_dirt --seed 42 --steps 20 --policy qwen --condition B0 \
  --output /opt/minestudio-runtime/runs/dirt-b0-001
```

B1/B2/M require a trained `--adapter`; B0 rejects one. The output directory must be new, so previous attempts cannot be overwritten. A completed game failure returns success=false; infrastructure errors use a separate status and success=null. An exit code of zero means the run completed, not that the task succeeded.

## Output

Each attempt contains `metadata.json`, raw `frames/`, `decisions.jsonl`, `executions.jsonl`, `transitions.jsonl`, `telemetry.jsonl`, `evaluator.jsonl`, and `result.json`. Metadata includes the checkout revision, dirty status, and a hash of experiment source files. Telemetry is evaluation-only and never included in Qwen prompts. Images are lossless PNGs; video export can be derived later.

The current collection evaluator assumes sanitized development scenes, no drop/craft actions, and valid mined/pickup/use counters. It subtracts possible placement recycling conservatively. Digging evaluation requires known initial solid cells, observed full excavation, and correct final geometry; absent voxel data is not treated as air.

Consult the [runtime report](../../docs/project/local_runtime_validation.md) before claiming live simulator, model, or task success. Unit tests alone do not establish those results.
