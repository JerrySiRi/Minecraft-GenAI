# GameScaling action SFT

[Code map](../../../README.md#code-structure) · [environment and assets](../../../docs/project/reproduction.md#sft-training)

This module contains the actual one-epoch language-layer LoRA training used by the project. Its historical branch name includes `pilot`, but the trainer is retained as a core implementation.

## Files

- [train_actions.py](train_actions.py): world-seed train/validation split, rank-16 LoRA (alpha 32), optimizer, checkpointing, and optional decoded-generation checks.
- [training_batch.py](training_batch.py): render multimodal conversations and mask all tokens except the final assistant reply.
- [pilot.json](pilot.json): recorded base revision, hyperparameters, 1,540 training/190 validation decisions, held-out worlds, and 193 optimizer steps. This is run configuration/provenance, not training data.
- [mcu/model_worker.py](mcu/model_worker.py): separate-environment model loading with optional adapter.
- [mcu/mcu_gamescaling.py](mcu/mcu_gamescaling.py): decision history and four-tick native controls for MCU replay.
- [mcu/native.py](mcu/native.py): native packet decoding, also used by the trainer's optional generation check.
- [mcu/run_scene.sh](mcu/run_scene.sh): archived-scene launch wrapper.

## Train

Use a separate CUDA environment with matching PyTorch/torchvision, Transformers 5.3.0, PEFT 0.18.1, Accelerate 1.x, and Pillow. The recorded training run used PyTorch 2.8.0. Download the base revision in [pilot.json](pilot.json), and obtain the team's external `minecraft-action-sft.zip`.

```bash
python experiments/effect_control/action_sft/train_actions.py \
  --base /path/to/GameScaling-2B-S1 \
  --archive /path/to/minecraft-action-sft.zip \
  --data runs/action-sft/data --output runs/action-sft/adapter \
  --checkpoints runs/action-sft/checkpoints --check-generation
```

The extracted directory must contain `action-labels-train.jsonl`. Each row has an `id`, `source.world_seed`, `source.split`, a `label_review` status for oak examples, and `messages`. The final message is the assistant explanation plus native action target. Earlier multimodal messages contain image blocks whose `path` resolves relative to the extracted directory. This is the reviewed conversation schema from the supplied training archive, not the generic preprocessing formatter's output.

Use new directories. `--smoke` runs one gradient/update check on external training data. The training time budget can stop the run early: inspect output `pilot.json` for `finished_epoch`, `seen`, and `optimizer_steps`. The trainer saves adapter tensors, configuration, checkpoints, and development metrics into the output directories; these artifacts do not belong in the code upload.

## Dense and sparse actors in the final report

Both actors saw the same ordered decisions, screenshots and action targets. The sparse preparation step starts with the dense conversation archive and the separately reviewed event labels. It keeps explanations on 234 of 1,540 training decisions and 35 of 190 validation decisions. The prepared archives contain `train.jsonl`, `development.jsonl` and their referenced images.

From the repository root, point `BASE` at the local base model and `DENSE` and `REVIEWS` at the external input ZIPs. Use separate output directories for the two training runs.

```bash
A=experiments/effect_control/action_sft
mkdir -p runs
python "$A/prepare_sparse.py" "$DENSE" "$REVIEWS" runs/sparse.zip
for arm in dense sparse; do
  archive="$DENSE"
  if [ "$arm" = sparse ]; then archive=runs/sparse.zip; fi
  python "$A/train_actions.py" --base "$BASE" --archive "$archive" --prepared-splits \
    --learning-rate 5e-5 --check-generation --data "runs/$arm/data" \
    --output "runs/$arm/adapter" --checkpoints "runs/$arm/checkpoints"
done
```

For the actor validation table, use the same sparse-format prompt for all three checkpoints. The evaluator samples one response per decision, then scores the recorded action twice, with an empty explanation and with the model's own explanation when available. The report used a batch size of 10. Regenerating the table from existing prediction logs only requires Python.

```bash
python "$A/evaluate_decisions.py" --base "$BASE" --dense-data "$DENSE" --sparse-data runs/sparse.zip \
  --dense-adapter runs/dense/adapter --sparse-adapter runs/sparse/adapter --output runs/actor-validation
python "$A/validation_table.py" runs/sparse.zip runs/actor-validation
```

## Replay with the trained adapter

Use the simulator environment for the launcher and the SFT model environment for its child worker. Put matching `adapter_model.safetensors` and `adapter_config.json` in [mcu/adapter/](mcu/adapter/); use the supplied checkpoint package or your trainer's output. Then:

```bash
KIT="$PWD/experiments/effect_control/action_sft/mcu"
export MCU_GS_PYTHON=/path/to/sft-model-env/bin/python
export MCU_GS_BASE=/path/to/GameScaling-training-revision
export MCU_ARCHIVE=/path/to/mcu-archive
export MINESTUDIO_DIR=/path/to/mcu-assets
bash "$KIT/run_scene.sh" mine_iron_ore-s0001 gamescaling runs/sft-iron-guided
MCU_GS_GUIDE=none bash "$KIT/run_scene.sh" mine_iron_ore-s0001 gamescaling runs/sft-iron-unguided
```

`gamescaling-base` selects the base model. Included [guides](mcu/guides.json) cover pigs and iron; for other tasks use `MCU_GS_GUIDE=none` or a text-file path. This worker uses greedy explanation-plus-action generation. The [fixed-guide ablation kit](../../../benchmarks/mcu-guide-ablation/README.md) uses a separate sampled direct-action recipe; do not pool their results as identical conditions.

No screenshots, labels, trained tensors, or generated development reports are included. The actor training and validation sets cover 52 distinct world seeds across both splits. The final report records zero seed overlap with the MCU benchmark archive.
