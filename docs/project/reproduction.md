# Reproduction guide

[Repository code map](../../README.md#code-structure) · [integration scope](code_integration.md)

All commands run from the repository root. Paths such as `/path/to/...` must point to your local assets. Use new output directories for new runs. The examples below document the integrated entry points; they are not a claim that all final-paper experiments were rerun during consolidation.

## Environment setup

**Simulator and baseline evaluation:** follow [Install on Linux](gamescaling_reproduction.md#install-on-linux). This retains the captured Python 3.10 environment and a separate Transformers inference overlay. Java 8, Xvfb/rendering libraries, FFmpeg, and a suitable NVIDIA GPU are required for live evaluations. The [setup script](../../experiments/effect_control/replication/gamescaling/setup.sh) and [asset downloader](../../experiments/effect_control/replication/gamescaling/prepare_assets.py) preserve the original versions and hashes.

```bash
bash experiments/effect_control/replication/gamescaling/setup.sh
source .venv-gamescaling/bin/activate
export PYTHONPATH="$PWD"
export MINESTUDIO_DIR=/path/to/mcu-assets
export GAME_SCALING_WEIGHTS=/path/to/GameScaling-baseline
export GAME_SCALING_HF5="$PWD/.gamescaling-hf5"
python -m experiments.effect_control.replication.gamescaling.prepare_assets \
  --assets "$MINESTUDIO_DIR" --weights "$GAME_SCALING_WEIGHTS"
```

**Dynamic guidance server:** use a separate CUDA PyTorch environment with matching torchvision and [the recorded inference requirements](../../experiments/frozen_guidance/requirements-inference.txt). The source experiment used PyTorch `2.11.0+cu128`. Do not upgrade the simulator environment with this file.

**Action SFT / its replay worker:** use a separate model environment with matching PyTorch/torchvision, Transformers `5.3.0`, PEFT `0.18.1`, Accelerate `1.x`, and Pillow, as recorded in the [training guide](../../experiments/effect_control/action_sft/README.md). The training run used PyTorch `2.8.0`. Baseline, SFT, and dynamic inference requirements are different recorded environments, not interchangeable lock files.

## External assets

| Asset | Source and use |
| --- | --- |
| Baseline model and simulator engine | The [asset preparation script](../../experiments/effect_control/replication/gamescaling/prepare_assets.py) downloads revisions from [settings.json](../../experiments/effect_control/replication/gamescaling/settings.json). |
| Original five-task MCU archive | [Release `mcu-gamescaling-repro-v1`](https://github.com/JerrySiRi/Minecraft-GenAI/releases/tag/mcu-gamescaling-repro-v1): `MCU-scenes-smoke5.zip` or `MCU-scenes-250.zip`. Obtain and extract these separately. |
| Three-task cases 101–125 | Original published worlds are on [the source branch](https://github.com/JerrySiRi/Minecraft-GenAI/tree/58e78d5f70d389a047860fb44766e6eafc62ff89/benchmarks/mcu-guide-ablation/archive/scenes). Place each scene's `scene.json` and `base-world.zip` under the matching `benchmarks/mcu-guide-ablation/archive/scenes/<scene-id>/`. Only a subset of worlds was published at that commit; missing worlds must be obtained from the benchmark owner. |
| Trained LoRA | [Team checkpoint package](https://drive.google.com/file/d/1raTrcVWgRjj6amPeIhiVrL29Gs-xvkU2/view). For the fixed-guide kit, place `adapter_model.safetensors` next to its [adapter config](../../benchmarks/mcu-guide-ablation/mcu-sparse/adapter/adapter_config.json); its launcher checks hashes. For SFT replay, use the adapter config and weights from the matching SFT package. |
| Training conversations and images | Team-supplied `minecraft-action-sft.zip`. This repository does not contain the archive or a verified public download URL. Obtain it from the data owner. |
| Reviewed oak examples | [Original examples branch](https://github.com/JerrySiRi/Minecraft-GenAI/tree/26eea1ee019e3c6524a37afd45a5cc8ac5161978/examples/oak-sft). Data/provenance reference only; excluded from the code upload. |

Scene-selection manifests, prompts, task YAMLs, and model checksums are kept as execution configuration. They do not contain world bytes, screenshots, training rows, or model tensors. Downloaded/generated data must remain outside the submission ZIP.

## Baseline evaluation

After installing the simulator environment and extracting the five-task archive:

```bash
export MCU_ARCHIVE=/path/to/mcu-archive
python -m experiments.effect_control.replication.gamescaling.run \
  --archive "$MCU_ARCHIVE" --scene mine_iron_ore-s0001 \
  --output runs/base-preflight --check-only
python -m experiments.effect_control.replication.gamescaling.run \
  --archive "$MCU_ARCHIVE" --rounds 1 --output runs/base-round-1
```

`--rounds 1` evaluates one scene from each of the five tasks. `--all` requires the full 250-scene archive. [The runner](../../experiments/effect_control/replication/gamescaling/run.py) checks frozen manifests, model files, engine, and world hashes; it writes results and technical exclusions separately. See [the event protocol](../../experiments/effect_control/replication/mcu_subset_protocol.py) for success scoring.

## Fixed-guide and LoRA evaluation

With the same simulator environment, follow [the ablation guide](../../benchmarks/mcu-guide-ablation/README.md) to install its adapter and external worlds. Ensure its inference overlay has PEFT available for LoRA conditions.

```bash
K="$PWD/benchmarks/mcu-guide-ablation"
python "$K/cases.py" --list
python "$K/selected.py" --archive "$K/archive" --scene hunt_pigs-s0101 \
  --player base --output runs/ablation-preflight --check-only
bash "$K/run_four.sh" runs/ablation-round-101 --rounds 101
```

The last command runs base/LoRA × no-guide/fixed-guide on three tasks, then prints paired counts. Use `python "$K/cases.py" --require-all` before `--all`; missing original worlds are an error, not permission to generate replacement scenes. Keep original task/scene IDs and report coverage along with success.

## Dynamic guidance

In the **dynamic model environment**, start the shared inference server with a full local checkpoint:

```bash
python -m experiments.frozen_guidance.backend --model-path /path/to/GameScaling-2B-S1
```

In the **simulator environment**, set `MINESTUDIO_DIR`, `PYTHONPATH`, and `MCU_ARCHIVE` as above. Run trajectory-only opt1:

```bash
python -m experiments.adaptive_guidance.mcu \
  --scene-file "$MCU_ARCHIVE/manifest/mine_iron_ore-s0001.json" \
  --scene-dir "$MCU_ARCHIVE/scenes/mine_iron_ore-s0001" \
  --opt opt1 --mode periodic --rubric-profile stable \
  --refresh-ticks 48 --monitor-ticks 24 --cooldown-ticks 24 \
  --rule-tokens 80 --rubrics-per-refresh 2 --max-refreshes 2 --max-calls 20 \
  --output runs/dynamic-opt1
```

Opt1 is asynchronous by default; add `--synchronous` for the blocking comparison. For four isolated branches, use:

```bash
python -m experiments.adaptive_guidance.mcu \
  --scene-file "$MCU_ARCHIVE/manifest/mine_iron_ore-s0001.json" \
  --scene-dir "$MCU_ARCHIVE/scenes/mine_iron_ore-s0001" \
  --opt opt2 --approximate-pilot --asynchronous --mode periodic \
  --rubric-profile stable --refresh-ticks 48 --monitor-ticks 24 --cooldown-ticks 24 \
  --rule-tokens 80 --rubrics-per-refresh 2 --max-refreshes 2 --max-calls 20 \
  --branch-width 4 --branch-horizon 12 --branch-ticks 96 \
  --branch-parallelism 4 --branch-timeout 240 \
  --output runs/dynamic-opt2
```

These are explicit example budgets, not recovered final-paper settings. Opt2 is synchronous unless `--asynchronous` is specified. `--approximate-pilot` acknowledges that archive restoration plus prefix replay is approximate. Fewer than two eligible branches retains the old guidance. Log source/publication ticks, rejected updates, branch work, and success; wall time alone does not measure compute cost. [Analysis entry point](../../experiments/adaptive_guidance/analyze.py):

```bash
python -m experiments.adaptive_guidance.analyze \
  runs/dynamic-opt1 runs/dynamic-opt2 --output runs/dynamic-comparison.json
```

The current dynamic server has no LoRA adapter argument. The supported adapter-loading paths are the fixed-guide kit above and the SFT replay worker below. See [reproduction boundaries](code_integration.md#reproduction-boundaries) before comparing recipes.

## SFT training

In the **SFT model environment**, obtain the training archive and the exact base revision recorded in [pilot.json](../../experiments/effect_control/action_sft/pilot.json):

```bash
python experiments/effect_control/action_sft/train_actions.py \
  --base /path/to/GameScaling-training-revision \
  --archive /path/to/minecraft-action-sft.zip \
  --data runs/action-sft/data --output runs/action-sft/adapter \
  --checkpoints runs/action-sft/checkpoints --check-generation
```

The [trainer](../../experiments/effect_control/action_sft/train_actions.py) splits by world seed and trains a language-layer rank-16 LoRA. The [batch builder](../../experiments/effect_control/action_sft/training_batch.py) masks prompt/image inputs and supervises only the assistant explanation/action. `--smoke` performs a gradient sanity check; it does not require a bundled screenshot fixture. Check `finished_epoch` in the output because the training time budget can end the run early.

The optional [SFT MCU replay launcher](../../experiments/effect_control/action_sft/mcu/run_scene.sh) uses greedy explanation-plus-action generation, unlike the sampled direct-action ablation. Its included guides cover pigs and iron. Follow [its README](../../experiments/effect_control/action_sft/README.md) for model-environment paths and adapter placement.

## Data preparation

The [trajectory builder and reference](../../experiments/effect_control/preprocessing/reference.md) accept local video/action sources plus a user-written build manifest:

```bash
python -m experiments.effect_control.preprocessing.dataset build \
  --manifest /path/to/build.json --output /path/to/new-dataset
python -m experiments.effect_control.preprocessing.dataset validate /path/to/new-dataset
python -m experiments.effect_control.examples.format_training_sample \
  /path/to/new-dataset --index 0 --output /path/to/new-preview
```

This generic formatter uses an executor action format. It does not directly output the reviewed GameScaling conversation JSONL required by `train_actions.py`. The VPT [curation tools](../../experiments/effect_control/curation/README.md) are a separate data-inspection workflow; generated galleries and clips are not part of the code submission.
