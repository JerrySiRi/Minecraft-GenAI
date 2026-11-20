# Older four-tick exporter

This describes the first preprocessing experiment. It groups four recorded ticks
into one action and uses the evaluation parser's discrete camera angles. The
current workflow keeps native one-tick actions; start with the [README](README.md).

Keep this exporter for reproducing old results, not for building the new dataset.

## Run it

This command is different from the current `preprocessing.dataset build` command:

```bash
python -m experiments.effect_control.preprocessing \
  --manifest /path/to/legacy-build.json --output /path/to/new-export
```

An example legacy build file:

```json
{
  "grouping": {"camera_path_error_degrees": 2.5, "movement_mismatch_steps": 1},
  "sources": [{
    "id": "recording-a", "format": "vpt", "episode": "original-recording",
    "split_group": "original-session", "split": "train", "tick_origin": 0,
    "video": "recording.mp4", "actions": "recording.jsonl",
    "windows": [{
      "id": "clip-a", "task_text": "Mine and collect four new logs from trees.",
      "start_frame": 250, "end_frame_exclusive": 690
    }]
  }]
}
```

Paths are relative to the build file. The output directory must be new. Python
and FFmpeg are required; MineStudio chunk imports also require NumPy.

## What gets grouped?

| Control | Rule across each group of four ticks |
|---|---|
| Movement | Same joint direction on at least three ticks by default |
| Attack, use, jump | Must stay constant on all four ticks |
| Hotbar | At most one selection, on the first tick only |
| Camera | Sum deltas, round to the nearest allowed angle, then check error at every tick |
| Sprint, sneak, inventory, drop, escape, swap-hands, pick-item | Reject the group if present |

Camera ties round toward zero. The default maximum error is 2.5° per axis at any
tick, not just at the endpoint. Set both grouping tolerances to zero to retain
only exact matches to the controls the executor would send. Neither setting
proves the replay reaches the same game state.

Missing ticks, server-tick jumps, menus, partial groups, and invalid actions are
rejected. A sample needs two adjacent previous groups and one target group.
Rejected intervals are not joined across gaps.

The first two groups of a cropped clip provide history. Padding is only allowed
when `episode_start_tick` explicitly matches `tick_origin`; a clip boundary alone
does not establish an episode start. Model-facing step numbers start at the
clip's first decision boundary. Original timing remains in the audit fields.

## What gets written?

| Output | Contents |
|---|---|
| `samples.jsonl` | Images, previous projected actions, target action, timing, masks, source IDs, conversion audit |
| PNG images | Original video frames resized to 448 × 252 RGB; no replay images |
| `sources.json` | Source paths and file hashes |
| `report.json` | Counts, skipped-group reasons, and conversion errors |

Effects begin as `null` with their loss disabled. There is no target-outcome image
in the model input. Original controls and approximation errors are audit data,
not model input.

`pipeline.to_policy_input(sample, image_loader, condition="B2")` builds the old
policy interface. The image loader receives a relative PNG path and returns a
PIL image or RGB array. The helper also supports B1's current-image view.

For MineStudio sources, use the chunk and verified-timing fields described in
the [reference](reference.md#import-minestudio-chunks). Public conversion can omit
raw controls, so exactness only covers the retained fields. Keep splits separated
by original session, including cuts and re-encoded copies of that session.

```bash
python -m unittest experiments.effect_control.tests.test_preprocessing -v
```
