# MCU guide ablation · cases 101–125

Compare guidance methods on **the same 75 Minecraft scenes**. Each index names three independent episodes, one per task. Four conditions on this split give 300 episodes. A new guidance method on one checkpoint takes 75 episodes.

| Task | First case | Last case | Success within 300 ticks |
| --- | --- | --- | --- |
| Hunt pigs | `hunt_pigs-s0101` | `hunt_pigs-s0125` | The player's pig-kill counter increases by at least one. |
| Mine iron ore | `mine_iron_ore-s0101` | `mine_iron_ore-s0125` | The player mines and picks up iron ore, with a net gain of at least one in inventory. The scorer subtracts placed ore from the mining and pickup counts. |
| Combat spiders | `combat_spiders-s0101` | `combat_spiders-s0125` | The player's spider-kill counter increases by at least one. |

[All 75 case IDs](case_ids.tsv) · [Frozen manifest and seeds](archive/selection.json) · [External world downloads](https://github.com/JerrySiRi/Minecraft-GenAI/tree/58e78d5f70d389a047860fb44766e6eafc62ff89/benchmarks/mcu-guide-ablation/archive/scenes) · [Run protocol](protocol.json) · [Three fixed guides](guides.json)

## Get the cases

```bash
git clone --branch main --single-branch \
  https://github.com/JerrySiRi/Minecraft-GenAI.git
cd Minecraft-GenAI
K="$PWD/benchmarks/mcu-guide-ablation"
python "$K/cases.py" --list
```

The listing prints each case ID and its verified world SHA-256. `pending` means its original world has yet to be published. The cloud run builds one world per task and index, validates a reachable start and the task setup, and saves the base world. Each method restores those same ZIP bytes, replays the task commands and checks the initial state. The ID is our index into this seeded MCU protocol. Each task has its own world seed at that index. [World generation and validation](../../experiments/effect_control/replication/mcu_subset_scene.py) · [Preparation entry point used on the worker](prepare.py)

The code-only main branch does not bundle worlds. Obtain the original `scene.json` and `base-world.zip` files from the linked source branch or the benchmark owner, and place them under `archive/scenes/<scene-id>/`. The pinned source branch contains only a subset of the 75 worlds. Before a full 75-case run, `python "$K/cases.py" --require-all` checks coverage, task definitions and ZIP hashes. For a partial run, pick published case IDs and compare the same IDs across methods.

## Run the four conditions

From the repository root, follow **Install on Linux** in the [GameScaling setup](../../docs/project/gamescaling_reproduction.md#install-on-linux). Activate its environment and export `MINESTUDIO_DIR`, `GAME_SCALING_WEIGHTS` and `GAME_SCALING_HF5`.

The base is `THUSI-Lab/GameScaling-2B-S1`, revision `bac02003713b7f800e03780404108f7d1b72472b`. For the fine-tuned conditions, extract `adapter_model.safetensors` from [Andrew’s checkpoint package](https://drive.google.com/file/d/1raTrcVWgRjj6amPeIhiVrL29Gs-xvkU2/view) into `$K/mcu-sparse/adapter/`, next to the included config. The launcher checks both files. Install PEFT in the inference overlay used by the ablation worker before running the fine-tuned conditions; the base-only lock does not supply it. The weights have SHA-256 `dec3f9198b6aa0138ce09a7321bfacc022e575cca310d19444e0ffde9d611b7d`.

```bash
# Validate the base, engine and first pig world without starting Minecraft.
python "$K/selected.py" --archive "$K/archive" --scene hunt_pigs-s0101 \
  --player base --output runs/pig-preflight --check-only

# Three tasks, first index, all four conditions (12 episodes).
bash "$K/run_four.sh" runs/round-101 --rounds 101

# One condition on one case. Omit --guides for the no-guide condition.
python "$K/selected.py" --archive "$K/archive" --scene mine_iron_ore-s0101 \
  --player sparse --guides "$K/guides.json" --output runs/iron-101/sparse-guide

# Full split once all original archives are available.
python "$K/cases.py" --require-all && bash "$K/run_four.sh" runs/all-101-125 --all
```

The four conditions are the base and Andrew’s sparse LoRA, each with and without a fixed task guide. The pig and iron texts come from Andrew’s package. The spider text is the team’s addition for this run. All conditions use direct-action sampling (temperature 0.9, top-p 0.99, top-k 0, at most 128 new tokens), up to three frames and two previous action packets. Each decision executes four game ticks. The sampling seed is `seed_for("policy", task, index, "gamescaling-2b-s1") + from_step`. The `steve` and `jarvis` entries in the shared manifest are legacy policy seeds. [Inference](mcu-sparse/inference_ablation.py) · [Action decoder and runtime settings](../../experiments/effect_control/replication/gamescaling/settings.json)

## Compare a dynamic guide

Start each method from its own copy of the inference file. The command below creates a method directory for a teammate; the same archive, launcher and checkpoint remain in use.

```bash
M="$PWD/runs/method-a-kit"
mkdir -p "$M/mcu-sparse"
cp "$K/selected.py" "$M/"
cp "$K/mcu-sparse/"{run_ablation,inference_ablation}.py "$M/mcu-sparse/"
ln -s "$K/mcu-sparse/adapter" "$M/mcu-sparse/adapter"
```

In the method copy of `inference_ablation.py`, compute the guide for the current observation inside the `for line in sys.stdin` loop and insert it where the fixed `Task guide` is appended. The worker already saves the rendered prompt per decision. Use the same model, task prompt, input history, sampler, decoder, 300-tick budget and scoring. Record the method revision and any additional guide-generation calls. Run the following from the checkout root with a fresh output directory for each method and checkpoint.

```bash
python "$M/selected.py" --archive "$K/archive" --scene combat_spiders-s0101 \
  --player sparse --guides "$K/guides.json" --output runs/method-a/spider-101
```

Save `run-config.json`, `results.json` and the per-decision log. The launcher records the inference file hash. For comparisons, align task and scene ID, world hash and policy seed. Per task, report successes / jointly completed cases and coverage out of 25. A valid 300-tick episode that misses the goal scores zero. Report technical exclusions separately. The four-condition script prints the paired counts for its selected cases. [Event scorer](../../experiments/effect_control/replication/mcu_subset_protocol.py) · [Episode verifier](../../experiments/effect_control/replication/gamescaling/verify.py)
