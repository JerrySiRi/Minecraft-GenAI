# GameScaling action SFT pilot

We fine-tuned GameScaling-2B-S1 to explain its next move and then issue the corresponding Minecraft controls. Most of the demonstrations were pig hunting or iron mining. The game script chose the target controls from the simulator state. A teacher saw the screenshots, recent controls, guide and proposed action and wrote a short explanation. The script could choose the same move with the guide removed.

## Play one benchmark scene

Use the team’s MCU simulator environment from this checkout. In a separate CUDA model environment, install PyTorch and its matching torchvision build, Transformers 5.3.0, PEFT 0.18.1, Accelerate 1.x and Pillow. The pilot used PyTorch 2.8.0. Set the paths below from the repository root. Supply the trained weights from `haoyang-mcu.zip` and the archived scene from the benchmark team.

```bash
KIT="$PWD/experiments/effect_control/action_sft/mcu"
unzip -p /path/to/haoyang-mcu.zip haoyang-mcu/adapter/adapter_model.safetensors > "$KIT/adapter/adapter_model.safetensors"
export MCU_GS_PYTHON=/path/to/model-venv/bin/python
export MCU_ARCHIVE=/path/to/archive-containing-manifest-and-scenes
python "$KIT/smoke_test.py"
bash "$KIT/run_scene.sh" mine_iron_ore-s0001 gamescaling runs/iron-guided
MCU_GS_GUIDE=none bash "$KIT/run_scene.sh" mine_iron_ore-s0001 gamescaling runs/iron-unguided
```

The smoke test uses three saved screenshots and decodes four ticks. The two live runs restore the same archived world. Use a fresh output directory for each run. To compare checkpoints, replace `gamescaling` with `gamescaling-base`. The two default guides live in [mcu/guides.json](mcu/guides.json). The original [MCU evaluation code](../replication/) handles world restoration and scoring.

## Reproduce training

The [recorded training configuration](pilot.json) gives the model revision, eligible task counts, held-out worlds and optimizer settings. Download that exact base revision. In the model environment, run the following from the repository root with the team's `minecraft-action-sft.zip`. Use fresh output and checkpoint directories.

```bash
python experiments/effect_control/action_sft/train_actions.py \
  --base /path/to/GameScaling-2B-S1 \
  --archive /path/to/minecraft-action-sft.zip \
  --data runs/action-sft/data --output runs/action-sft/adapter \
  --checkpoints runs/action-sft/checkpoints --check-generation
```

The archive contains the screenshots, labels and exact guide for each decision. The trainer selects 1,540 training decisions and reserves 190 from separate worlds. One epoch updates a rank-16 LoRA on the language layers. [training_batch.py](training_batch.py) constructs the prompt and masks the inputs so only the explanation and native controls contribute to the loss.

## What the tests showed

On 14 reviewed pig and iron decisions, the tuned player's stated plan matched its controls in all 14. The original model stated a plan on seven and matched it on zero. On saved footage of four new block types, the tuned model held attack before a break and released it afterward on 11 of 11 events, versus 4 of 11 for the original. This check scored only the attack button.

On four paired MCU pig worlds, the tuned player succeeded on all four with either prompt. It collected five ore with either prompt on one archived MCU iron world. The companion results ZIP includes the per-scene outcomes, exact guides and two offline screenshot viewers.
