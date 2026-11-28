# Three oak mining training examples

The task in all three runs was to break one oak log with a wooden axe. Each video starts with GameScaling-2B in control. At the tick shown below, a scripted controller takes over in the same running world and plays until Minecraft credits a mined log. **Each label describes the first decision at that handoff.** The remaining frames show how the two policies reached that state and how the script finished the task.

| Decision | Watch at game speed | Handoff | Guide, images, explanation and action | Raw trajectory |
| --- | --- | --- | --- | --- |
| Walk closer | [Full video](previews/w3-000002.mp4) | 0.60 s (tick 12) | [Labeled sample](labels/w3-000002.json) | [GameScaling](rollouts/w3-000002) / [Script](continuations/w3-000002) |
| Correct the aim | [Full video](previews/w2-000328.mp4) | 1.40 s (tick 28) | [Labeled sample](labels/w2-000328.json) | [GameScaling](rollouts/w2-000328) / [Script](continuations/w2-000328) |
| Keep mining | [Full video](previews/w4-000146.mp4) | 2.80 s (tick 56) | [Labeled sample](labels/w4-000146.json) | [GameScaling](rollouts/w4-000146) / [Script](continuations/w4-000146) |

The videos run at 20 frames per second. On GitHub, use **View raw** if the video opens on a file page.

## What the labels say

**Walk closer.** The tree stays straight ahead across the bare ground despite my swings, so I'll move toward it.

The recorded action was to walk forward for four ticks. [Frame at the decision](continuations/w3-000002/frames/000000.png)

**Correct the aim.** The crosshair is up in the leaves and the exposed trunk is lower and to the right, so I'll look down and right.

The recorded action was to turn right and look down without swinging. [Frame at the decision](continuations/w2-000328/frames/000000.png)

**Keep mining.** The axe is swinging and the crosshair is still on the close-up bark, so I'll keep attacking there.

The recorded action was to hold attack and keep the camera still. [Frame at the decision](continuations/w4-000146/frames/000000.png)

## Reading a raw sample

Open a labeled sample and follow its three `input.frames` paths from **this directory**. The frames are ordered oldest to newest. The input also contains the task, the exact guide and the two previous executed actions. The target contains the native next-action command, its decoded controls for each tick, and a short explanation written by Codex after checking the frames and the scripted action.

Each trajectory has an RGB PNG for every recorded tick, the starting game state in `initial_info.json`, every decision in `decisions.jsonl`, and every executed tick in `transitions.jsonl`. The GameScaling decision log includes its actual prompt and output. The scripted log identifies the chosen controls and the block it targeted. In the continuation folder, local tick 0 is the same observation as the last tick of the GameScaling rollout. The video includes that frame once.

The [guide index](guides.json) links each supplied guide to the original GameScaling guide draft and lists which lines were retained.

The label’s `verification` field and the [per-action checks](audit/action-effects) record evidence from the simulator. Those checks are kept outside the model input. Each trajectory supplies one reviewed explanation here. These three examples were used in the oak pilot and should be excluded from future held-out evaluation.
