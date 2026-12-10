# MCU baseline evaluation

We ran STEVE-1 and JarvisVLA on five MCU tasks, with 50 shared scenes per task. Each episode ran for 300 game steps, with one policy action per step. Both models used their frozen public checkpoints. GameScaling-2B-S1 uses the same scene set and scorer, with four native game steps per model query. Its complete setup and run commands are in [GameScaling reproduction](gamescaling_reproduction.md).

## World generation

We derive a deterministic seed sequence for each task and scene. For each candidate world, we find a nearby walkable starting point, apply the [task configuration](../../experiments/effect_control/replication/mcu_tasks), and check the starting inventory, terrain, and targets. We save the accepted base world and its setup metadata. Both models restore the same snapshot and verify the starting state before acting.

The [final scene list](https://github.com/JerrySiRi/Minecraft-GenAI/blob/a093fe1e7f3ed726e95a07e2bfd3e4c0d3f733cb/experiments/effect_control/replication/mcu_reference/round-state.json) records the 250 accepted scenes. Thirteen scenes that failed setup checks were replaced with the next candidate for the same task.

## Success criteria

- **Collect Wood, Collect Dirt, and Mine Iron Ore:** At least one new target item must be mined, picked up, and added to inventory. The scorer deducts placed items from the mining and pickup counts. Mining grass counts toward dirt when dirt is picked up.
- **Hunt Pigs and Kill Spiders:** The player's kill counter for the target mob must increase by at least one.

The scorer records the first success within 300 steps, and the episode runs to step 300. Completion rate is successful episodes divided by evaluated episodes.

| Task | STEVE-1 | JarvisVLA | GameScaling-2B-S1 |
| --- | ---: | ---: | ---: |
| Collect Wood | 92.0% (46/50) | 40.0% (20/50) | 82.0% (41/50) |
| Collect Dirt | 60.0% (30/50) | 10.0% (5/50) | 20.0% (10/50) |
| Hunt Pigs | 0.0% (0/50) | 32.0% (16/50) | 38.0% (19/50) |
| Mine Iron Ore | 8.0% (4/50) | 60.0% (30/50) | 74.0% (37/50) |
| Combat Spiders | 0.0% (0/50) | 46.0% (23/50) | 34.0% (17/50) |
| Overall | 32.0% (80/250) | 37.6% (94/250) | 49.6% (124/250) |

## Run one archived scene

Use the team's Linux evaluation environment (Python 3.10, Java 8, CUDA, and the pinned MineStudio engine). Set `MINESTUDIO_DIR` to the simulator assets and `STEVE_MODEL_PATH` and `STEVE_TOKENIZER_PATH` to the STEVE-1 assets. For JarvisVLA, put the JarvisVLA source on `PYTHONPATH` and set `JARVIS_MODEL_PATH` to the checkpoint. The checkpoint revisions are `34e18c2fd00058deb371b6c34b183eb52de8166c` (STEVE-1) and `27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971` (JarvisVLA).

Use the `manifest/` records and `scenes/` snapshots from the team's MCU evaluation archive.

```bash
scene=collect_wood-s0001
test -s "$MCU_ARCHIVE/scenes/$scene/scene.json" &&
test -s "$MCU_ARCHIVE/scenes/$scene/base-world.zip" &&
python -m experiments.effect_control.replication.mcu_subset \
  --scene-file "$MCU_ARCHIVE/manifest/$scene.json" \
  --scene-dir "$MCU_ARCHIVE/scenes/$scene" \
  --model steve --output "runs/$scene/steve"
```

Set `MCU_ARCHIVE` to the extracted evaluation directory. Use `--model jarvis` and a separate output directory to replay the same scene with JarvisVLA. The worker writes `summary.json` and per-step logs. The [500 episode outcomes](https://github.com/JerrySiRi/Minecraft-GenAI/blob/a093fe1e7f3ed726e95a07e2bfd3e4c0d3f733cb/experiments/effect_control/replication/mcu_reference/outcomes.json) contain the task, scene, world seed, policy seed, step count, and success flag for each run.
