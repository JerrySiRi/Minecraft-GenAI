# Dataset reference

Start with the [README](README.md) for the overview. This page covers the settings
and commands you need when preparing more data or connecting a trainer.

## Build a dataset

The builder works from already-downloaded recordings. Automatic downloading and
large-scale clip selection are still separate work.

The [wood pilot build file](examples/wood-pilot.build.json) is a concrete example.
To rebuild it, copy that file into a data working directory and place the source
video and log beside it as `recording.mp4` and `recording.jsonl`. Their public
source URLs are recorded in the file. If you have the shared pilot ZIP, simply
extract it and load its `wood-trajectories-v1` folder; rebuilding is unnecessary.

Write a build file like this. Paths are relative to the build file; clip ranges
include `start_step` and exclude `end_step_exclusive`.

```json
{
  "tasks": [{
    "task_id": "collect_logs",
    "description": "Mine and collect 4 additional logs from trees."
  }],
  "sources": [{
    "id": "recording-a", "format": "vpt", "episode": "original-episode",
    "split_group": "original-session", "split": "train",
    "video": "recording.mp4", "actions": "recording.jsonl"
  }],
  "segments": [{
    "segment_id": "wood-a", "recording_id": "recording-a",
    "start_step": 250, "end_step_exclusive": 659,
    "task_id": "collect_logs", "review_status": "accepted"
  }]
}
```

Run from the repository root:

```bash
python -m experiments.effect_control.preprocessing.dataset build \
  --manifest /path/to/build.json --output /path/to/new-dataset
python -m experiments.effect_control.preprocessing.dataset validate /path/to/new-dataset
python -m experiments.effect_control.preprocessing.dataset inspect /path/to/new-dataset --index 0
```

Use a new output directory. The builder checks available disk space and verifies
the files before publishing the folder. Original videos are copied without
transcoding, once per recording. References inside the folder use relative paths
so the dataset can be moved.

The build file is where you maintain tasks and clip selections. Rebuild after
changing them: the generated dataset has checksums that detect manual changes.
Unreviewed or rejected clips are retained but excluded by the loader.

Keep clips from the same recording/session in the same `split_group` and split.
Cuts or re-encoded copies are not independent validation data. The wood pilot's
two clips come from one recording.

## Read source steps

Each `steps.jsonl` row has these fields:

| Field | Meaning |
|---|---|
| `step_id` | Frame index in the source recording; excerpts can start above zero |
| `frame` | Relative video path and frame index within that video |
| `action` | Native buttons and camera deltas |
| `timing` | Original tick, server tick, wall time when available, and action duration |
| `validity` | Whether timing is known and this step follows the previous one continuously |
| `metadata` | Available inventory, events, GUI state, pose, and other source fields |

An action gets duration `1` only when the next observation confirms the next
original tick. Gaps and the unverified recording tail keep an unknown duration.
Those rows stay in storage but cannot become one-tick training examples.

VPT logs are converted to native controls. Their original log files are kept too.
MineStudio controls already use native arrays; omitted source controls remain
omitted in storage.

## Change the training view

```python
from experiments.effect_control.preprocessing.dataset import TrajectoryDataset, ViewConfig

view = ViewConfig(frame_offsets=(-2, -1, 0), previous_action_count=2)
dataset = TrajectoryDataset("/path/to/dataset", view, split="train")
```

| Setting | Default | Meaning |
|---|---|---|
| `frame_offsets` | `(-2, -1, 0)` | Image positions relative to the current original tick |
| `previous_action_count` | `2` | Number of preceding one-tick actions |
| `decision_stride` | `1` | How often to select a target; does not extend action duration |
| `exclude_gui` | `True` | Skip menus and unknown GUI state |
| `image_size` | `None` | Intended view size recorded with annotation context; see below |

History must fit inside the selected clip and contain no timing gaps. Wider image
spacing does not automatically increase the number of actions supplied between
images; choose both settings deliberately.

The loader returns image references, not resized pixels. `decode_rgb` accepts an
explicit size. The example formatter's `image_size` setting controls its decoder
and defaults to 448 × 252. If you add teacher labels, keep that size consistent
with the view recorded for annotation.

`summary()` reports sample counts and skipped-example reasons. The initial loader
keeps recording tables and its index in memory, so use selected recordings rather
than loading an entire 7xx/8xx release. The preview decoder has a small cache;
training will need more efficient video decoding and batching.

## Use the model messages

```python
from experiments.effect_control.preprocessing.formatter import format_example, load_images

formatted = format_example(dataset[0])
images = load_images(dataset.root, formatted)
messages = formatted["messages"]

# Inference, with the chosen model's processor:
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=images, return_tensors="pt")

# Training conversation; the trainer still needs token-level loss masks:
answer = {"role": "assistant", "content": [{"type": "text", "text": formatted["target_text"]}]}
conversation = messages + [answer]
```

`format_input(sample["input"], config)` builds the same input without needing a
training target. A live caller can reuse it after supplying that input structure;
the current harness has not been connected to it yet.

The formatter emits the executor's `action: move=...; pitch=...; yaw=...` format.
Camera values are continuous and unrounded, within the native −180 to 180 degree
range. Unsupported buttons or conflicting combinations raise an error instead
of silently changing the recording. The shared action parser accepts this format;
sharing the full prompt builder with the live harness remains pending.

For one-tick execution, use `action_steps=1` on `ActionExecutor` or `run_episode`.
Set it on `QwenPolicy` too if using that policy, so its prompt agrees. Existing
callers still default to four ticks. This option changes action duration, not
the evaluator's task definitions or success conditions.

Pass `load_config(path)` to the formatter to use different prompt files/settings.
Paths in the config are relative to that file. The preview CLI also accepts
`--config` and `--view`.

## Add teacher annotations later

`annotations.write_annotation_run(root, run_id, config, labels)` saves labels
supplied by another process. It does not call a teacher model.

| File | Required information |
|---|---|
| `annotations/<run>/config.json` | Dataset ID, view settings, teacher model, exact prompt |
| `annotations/<run>/labels.jsonl` | Example ID, context ID, review status, optional labels |

Labels may contain `reasoning`, `action_description`, and `effect_label`. No label
vocabulary has been chosen. `task_progress` can be stored but is not exposed to
the model. Only accepted, nonempty labels enable their loss masks. Missing,
unreviewed, or rejected labels do not become invented answers.

The context ID ties a label to the exact loader input. Changing the task, history,
or view requires matching annotations. Each annotation run is immutable; save
revisions under a new run ID. The action-only example formatter currently ignores
all teacher fields even when they are present in the loader output.

Use `python -m experiments.effect_control.preprocessing.dataset import-annotations --help`
for the file-based import command. The tests in `test_trajectory_dataset.py`
include a complete synthetic annotation example.

## Import MineStudio chunks

Use `format: "minestudio_chunks"` and a `chunks` list instead of VPT's
`video`/`actions` pair. Each chunk needs `start_frame`, `video`, `actions`, and
`metadata` paths. Actions must be native `env_action` arrays; metadata is a
per-frame contractor-info list. Reading these files also requires NumPy.

Join modalities by episode and frame index. Shard names and local episode indices
can differ between video, action, and metadata files.

For training, also supply `timing_map`, `timing_verified: true`, and a nonempty
`timing_evidence`. The map is a JSON list of records with `frame_index` and `tick`,
plus optional `server_tick` and `wall_time_ms`. Here `frame_index` is the converted
index and `tick` is the verified original tick.

Converted FPS, row numbers, and generated timestamps do not establish original
tick continuity. Without a verified map, chunks can be stored but are not used by
the timing-dependent loader. Missing original ticks stay missing.

## Find the code or run checks

| File | Responsibility |
|---|---|
| [bundle.py](bundle.py) | Import recordings, write the dataset, check files and timing |
| [dataset.py](dataset.py) | Select decision points and assemble samples |
| [formatter.py](formatter.py) | Format messages, native actions, and decoded images |
| [annotations.py](annotations.py) | Store and load optional reviewed labels |

```bash
python -m unittest experiments.effect_control.tests.test_trajectory_dataset \
  experiments.effect_control.tests.test_formatter -v
```
