# Filtering VPT demonstrations

[Open the three examples](examples/index.html) from a local checkout. Each player uses a short video stored beside the page. Compare an approach to four oak logs, a two-block dirt pickup, and a possible backfill that the log could not verify. The examples include two [training rows](examples/train.jsonl) from the oak clip and one [validation row](examples/val.jsonl) from the dirt clip.

## What the filter kept

| Task | Clips | Clips with four-item evidence | Training actions | Validation actions |
| --- | ---: | ---: | ---: | ---: |
| Collect four oak logs | 39 | 29 | 228 | 0 |
| Collect four dirt blocks | 8 | 3 | 37 | 3 |
| Dig three blocks and refill the bottom cell | 0 | — | 0 | 0 |
| Total | 47 | 32 | 265 | 3 |

One clip can yield several action targets. Of the 268 targets in this pilot, 18 oak and 8 dirt actions cover the approach to the mining site. The others cover collection.

## Recordings and alignment

OpenAI's [7xx](https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_7xx_Apr_6.json) and [8xx](https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_8xx_Jun_29.json) contractor snapshots index 17,886 and 5,096 recordings. We drew three distinct sessions per version **in each** of four groups: oak mining and pickup, dirt mining and pickup, dirt use, and background. We assigned the groups from changes between the first and last action records. The draw used reachable recordings with readable endpoints, and each session stayed in its original train or validation split. The 24 recordings overrepresent target events. Their yield cannot estimate the yield across all 22,982.

Each recording must run at 20 fps with one video frame per action row. One extra trailing video frame is allowed. A missing tick, a backward server clock, or a reset in a tracked event counter starts a new interval. We excluded one recording by hand after the F3 coordinate overlay appeared at every 15-second spot check. The [exclusion record](visual_exclusions.json) identifies the recording and its action-file hash.

## Matching a break to a pickup

For each oak log or dirt pickup, the filter looks for an unused break of the same material in the preceding 60 ticks (3 seconds), including the pickup tick. The player must have pressed or held attack on the break tick or in the preceding 10 ticks. The increase in inventory must account for the items picked up. A pickup without enough matching breaks is discarded.

Using or dropping the target item interrupts matching. Opening a menu or using an unsupported control clears pending breaks. For dirt, digging grass or another block that can drop dirt also makes a subsequent pickup ambiguous. A player who simply walks over a loose log has no matching oak break.

The filter groups clean pairs when the next break follows the previous pickup by at most 100 ticks (5 seconds). A clip can span up to 600 ticks (30 seconds). It normally includes up to 40 ticks before the first break and 4 ticks after the last pickup. At the fourth matched item, the clip ends on the pickup tick, including any items picked up together. The four-item tier requires at least four pairs, every target-item pickup in the interval accounted for, enough recorded breaks, and a net inventory gain of at least four. A smaller verified bout can still teach the collection action. [Collection and action code](filter_windows.py)

## Keeping the walk to the mining site

Within the same 30-second budget, the filter traces the route back from where the player stood at the first verified break. Menus, item use, other logged interactions and timeline breaks end the trace. A one-tick position jump of more than two blocks horizontally or three vertically also ends it.

The route must start at least six horizontal blocks from the mining position. Its straight-line distance to that position must be at least half the distance walked. For an approach action to qualify:

- The player is still at least four blocks out and gets at least 0.3 blocks closer within the next two seconds.
- The player either moves at least 0.05 blocks over four ticks with a movement key held, or turns the camera. Attacking and using an item disqualify the action.
- The action and its two history actions fit the controls described below. The filter tries four tick alignments and keeps the one with the most eligible actions. Their ticks cannot be reused for the same task within the recording.

Coordinates measure horizontal distance to the player's eventual mining position. They are used only during filtering. The recording does not say when the player first saw the tree or dirt block. A clip may start much farther away than its first labeled approach action. [Approach code](approach.py)

## Turning four ticks into one target

At tick `t`, the model sees frames `t-8`, `t-4` and `t`, plus the two preceding four-tick actions. Its target spans `t` through `t+3` (0.2 seconds). All three actions must fit the executor. Movement, jump and mouse-button states must hold steady throughout each action. Hotbar selection can change on its first tick only. Unsupported keys, scrolling, conflicting controls and menus disqualify a window.

Pitch and yaw each map to −20°, −5°, 0°, 5° or 20°. At every tick, the reconstructed camera path must stay within 1° of the recorded path, using 0.15° per mouse unit. Waits can appear in the history. A clip needs at least one non-wait target. Collection targets must start within 40 ticks before a matched break or between that break and pickup, before the pickup tick. The target cannot use an item, and an attack must start by a relevant break. These records supervise actions only. `effect_label` is null and `effect_loss_mask` is zero.

## Why dig and backfill has no positive examples

The task requires the player to clear three cells in a designated column and refill only the bottom one with dirt. A dirt-use count cannot identify the cell or establish that the upper two stayed empty. The filter therefore exports dirt-use candidates as excluded examples. A zero here tells us what the logs can verify.

## Reproduce the pilot

From the MineStudio checkout, run the commands below with Python 3.10+, NumPy, requests and FFmpeg with libx264. The [pinned manifest](sample_sources.json) fixes all 24 sources. If FFmpeg is outside `PATH`, pass `--ffmpeg "path/to/ffmpeg"` to the preview and export commands.

```sh
python experiments/effect_control/curation/sample_sources.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python experiments/effect_control/curation/previews.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python experiments/effect_control/curation/export_sample.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python -m unittest discover -s experiments/effect_control/curation -p "test_*.py"
```

Open `output/vpt-sample/index.html` for the full pilot gallery. Its before view adds up to 80 ticks (4 seconds) of context on either side. The previews use a lower resolution. Training rows reference the original 640×360 video. Frame numbers refer to that source, and end indices in the manifests are exclusive. To locate a frame in a bundled excerpt, subtract the first source frame printed below its player. Divide by 20 to get seconds.

`train.jsonl` and `val.jsonl` hold action targets. `clips.jsonl` gives their clip boundaries and event pairs, `excluded.jsonl` gives examples of rejected intervals, `coverage.jsonl` accounts for each sampled source, and `summary.json` reports the totals. To draw another sample from an existing inventory, pass `--choose-from` and `--seed` to `sample_sources.py` with a new manifest and output directory.
