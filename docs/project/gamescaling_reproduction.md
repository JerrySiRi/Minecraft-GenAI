# GameScaling-2B-S1 on the fixed MCU scenes

This package reproduces the frozen GameScaling-2B-S1 configuration used in our baseline table. The model receives game images, the task instruction, and its recent actions. It uses no LoRA, iron guide, or scorer feedback.

## Files and downloads

- [Runner and configuration](../../experiments/effect_control/replication/gamescaling)
- [Unchanged deployed policy worker](../../experiments/effect_control/replication/mcu_gamescaling_smoke.py)
- [Archived original cloud queue](../../experiments/effect_control/replication/gamescaling/reference/deployed_queue.py); use the portable runner for a new machine.
- [Task setup and success criteria](mcu_evaluation.md)
- [Scene and reference downloads](https://github.com/JerrySiRi/Minecraft-GenAI/releases/tag/mcu-gamescaling-repro-v1)

The release contains `MCU-scenes-smoke5.zip` (five original scenes), `MCU-scenes-250.zip` (the complete fixed scene set), and `gamescaling-reference5.zip` (the original five episodes' decisions, telemetry, and videos). Start with the small scene archive. Both scene archives contain the same frozen manifest and protocol. Extract the complete archive into the same directory when running all 250 scenes.

## Exact configuration

| Component | Value |
| --- | --- |
| Checkpoint | `THUSI-Lab/GameScaling-2B-S1` |
| Revision | `bac02003713b7f800e03780404108f7d1b72472b` |
| Inference | BF16, PyTorch `2.6.0+cu124`, Transformers `5.14.1`, SDPA |
| Tested GPU | NVIDIA L4 |
| Simulator Python | Python 3.10; Transformers 4.51.3 in the simulator environment |
| Inference isolation | Transformers 5.14.1 and its dependencies are loaded only in the inference subprocess |
| Images | 640 x 360 rendered RGB, resized with OpenCV linear interpolation to 448 x 252, JPEG quality 90 |
| Context | Current image plus up to two previous images, with two previous action packets |
| Prompt | Exact `prompt.txt`, task YAML `text`, checkpoint chat template, and an empty closed `<think>` prefill |
| Sampling | `do_sample=True`, temperature 0.9, top-p 0.99, top-k 0, max new tokens 128 |
| Sampling seed | `seed_for('policy', task, scene_index, 'gamescaling-2b-s1') + from_step` |
| Action conversion | Upstream decoder; yaw scale 0.192, pitch scale 0.108, `resample_substeps=True` |
| Duration | 300 native game steps, 75 model queries, no early success termination |

The model emits six 33 ms key slots in a 200 ms packet. The decoder resamples them into four individual 50 ms Minecraft actions. Execute those four actions in order before querying the model again. Invalid packets produce four no-op actions and remain in the decision log.

`settings.json` records these fixed settings and SHA-256 hashes of the deployed worker, inference script, prompt, and decoder. The runner checks the hashes before starting. The cloud originals of these four files are included unchanged.

## Install on Linux

The tested host was Ubuntu 22.04 with Java 8 and an NVIDIA driver supporting CUDA 12.4. From the repository root:

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv openjdk-8-jre-headless \
  xvfb xauth libgl1-mesa-dri libegl1 libglu1-mesa ffmpeg
bash experiments/effect_control/replication/gamescaling/setup.sh
source .venv-gamescaling/bin/activate

export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
export MINESTUDIO_DIR="$PWD/.mcu-assets"
export GAME_SCALING_WEIGHTS="$PWD/.gamescaling-s1"
export GAME_SCALING_HF5="$PWD/.gamescaling-hf5"

python -m experiments.effect_control.replication.gamescaling.prepare_assets \
  --assets "$MINESTUDIO_DIR" --weights "$GAME_SCALING_WEIGHTS"
```

`setup.sh` installs the captured simulator dependency versions into a Python 3.10 virtual environment and the captured inference versions into a separate overlay. Asset preparation downloads the pinned public checkpoint and simulator engine, then checks the engine hash. Existing verified asset directories can also be used through the three environment variables above.

## Replay a scene

Download `MCU-scenes-smoke5.zip` from the release and extract it:

```bash
unzip MCU-scenes-smoke5.zip -d mcu-archive

python -m experiments.effect_control.replication.gamescaling.run \
  --archive mcu-archive --scene mine_iron_ore-s0001 \
  --output runs/gamescaling-iron
```

The scene loader restores the saved base world, replays the frozen setup commands, and verifies the starting state. Each output directory contains `run-config.json`, `results.json`, `report.json`, and per-scene attempt directories. A completed episode contains `decisions.jsonl`, `telemetry.jsonl`, `result.json`, `scene_match.json`, and `trajectory.mp4`.

To run the original five-scene smoke set or the complete benchmark:

```bash
python -m experiments.effect_control.replication.gamescaling.run \
  --archive mcu-archive --rounds 1 --output runs/gamescaling-smoke5

# Extract MCU-scenes-250.zip into mcu-archive before this command.
python -m experiments.effect_control.replication.gamescaling.run \
  --archive mcu-archive --all --output runs/gamescaling-250
```

Use `--rounds 2 3` for selected five-task rounds. Add `--check-only` to verify files and hashes without starting Minecraft. Reusing an output directory verifies and skips completed scenes. As in the original queue, a scene that fails initialization twice is deferred until the other scenes finish, then retried twice on the same saved world. These attempts are preserved under `initialization-retries/`. Other infrastructure errors stop the runner. Inspect and move an incomplete scene directory before explicitly resuming it. Completed gameplay failures are never retried.

## Check results and compare another setup

The tasks start with tools and nearby targets: a wooden axe and logs for wood, a shovel for dirt, a stone pickaxe and eight nearby iron blocks for iron, an iron sword and two pigs for hunting, and diamond equipment with a nearby spider for combat. Target AI is enabled before the first policy action. Collection succeeds after at least one new target item is mined, picked up, and added to inventory; combat succeeds after one target kill. These settings are defined by the shared MCU task YAML and event scorer.

The original five-scene smoke run succeeded on pigs and spiders and failed on wood, dirt, and iron. In particular, the frozen base model failed on `mine_iron_ore-s0001`; the separate guided LoRA test on that scene used a different inference recipe. Use the provided scene and original trace when comparing this configuration with another runner.

After extracting `gamescaling-reference5.zip`, verify all logged steps and regenerate the three-model table:

```bash
python -m experiments.effect_control.replication.gamescaling.verify \
  --archive mcu-archive --reference reference --check-decoder
python -m experiments.effect_control.replication.gamescaling.summarize_reference
```

For a configuration comparison, check the checkpoint revision, initial scene, image resizing, history, empty reasoning prefill, sampling parameters, and four-step action decoding. The per-scene model seed and raw generations are saved with the reference outcomes. `runtime.json` and the two lock files record the exact deployed package versions.

## Handoff validation

[Validation record](../../experiments/effect_control/replication/gamescaling/validation.json): the lock files installed successfully in a fresh Python 3.10 environment; 24 protocol tests passed; all 1,500 original reference actions and step scores were verified; and all 250 scene archives passed preflight checks. The portable runner completed five live 300-step episodes on an L4, with no invalid action packets and the same five success/failure outcomes as the original reference run.
