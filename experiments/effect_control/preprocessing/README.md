# Dataset preprocessing

This is Andrew's data workstream: keep the original recordings, select useful
clips, and turn them into examples a model can train on.

```text
Recorded video + actions → dataset folder → sample → model messages + target
```

**Working now:** dataset builder, configurable loader, and an example model
formatter. The local wood pilot has two reviewed clips from one recording,
giving 643 overlapping samples with the default settings. Those are decision
points, not 643 separate demonstrations.

The [wood pilot build file](examples/wood-pilot.build.json) records the source
URLs, task description, and selected clip ranges. The videos and generated
dataset are shared separately; they are not stored in Git.

## What is on disk?

| File | What it is for |
|---|---|
| Original videos and logs | The recordings we started with, kept unchanged |
| `recordings/<id>/steps.jsonl` | One row per source step: image reference, action, timing, and metadata |
| `tasks.json` | Task IDs and descriptions |
| `segments.jsonl` | Which parts of each recording we selected, and their assigned tasks |
| `annotations/` | Optional teacher labels; currently empty in the pilot |
| `manifest.json` and `source.json` | Generated file checks and source information |

We choose task descriptions and clip ranges when building the dataset. Images
stay in the original videos until needed. Inventory and events are kept for
inspection, but are not given to the model.

## What does one sample look like?

At step **252**, the default sample contains:

| Input or target | Contents |
|---|---|
| Task | “Mine and collect 4 additional logs from trees.” |
| Input images | Frames 250, 251, 252 |
| Previous actions | Actions 250 and 251 |
| Training target | Action 252, to take after seeing frame 252 |

Each action lasts one tick: 0.05 seconds of simulated time. The three images
span 0.1 seconds. History length and spacing can be changed in `ViewConfig`.

```python
from experiments.effect_control.preprocessing.dataset import TrajectoryDataset, ViewConfig

dataset = TrajectoryDataset("/path/to/dataset", ViewConfig())
sample = dataset[0]
```

| Field | Contents |
|---|---|
| `sample["input"]` | Task text, image references, frame ticks, previous actions, validity masks |
| `sample["target"]` | Next action, duration, optional teacher annotations, loss masks |
| `sample["source"]` | Recording, clip, task, and step IDs |

The masks say which values are usable. Missing teacher labels are ignored for
training. The loader skips examples with missing history, timing gaps, or menus.

## What does the formatter do?

It builds system/user messages and a separate next-action answer. It also has a
helper to decode the selected images.

```python
from experiments.effect_control.preprocessing.formatter import format_example, load_images

formatted = format_example(sample)
images = load_images(dataset.root, formatted)
messages = formatted["messages"]       # what the model receives
target = formatted["target_text"]      # the answer used for training
```

History and target actions use the executor's existing text format:

```text
action: move=forward; pitch=0.15; yaw=1.5; attack=0; use=0; jump=0; hotbar=none
```

`pitch` and `yaw` are continuous degree values, not rounded to a fixed set.
The parser accepts values from −180 to 180, matching the native camera range.
The action is one tick long. Controls that the executor cannot represent are
rejected by the formatter; original recordings stay unchanged.

Edit the [system prompt](prompts/example_system.txt), [user prompt](prompts/example_user.txt),
or [settings](prompts/example.json) to change the example. The action-format
instructions are generated in [formatter.py](formatter.py).

**Still pending:** teacher labels, task-progress context, training batches/loss
masking, and connecting this formatter to the live harness. The current example
uses action-only targets. It has been checked with synthetic data, the real wood
pilot, and Qwen's processor; it has not trained a model.

## See one complete example

From the repository root, with Python, FFmpeg, and Pillow installed:

```bash
python -m experiments.effect_control.examples.format_training_sample \
  /path/to/dataset --index 0 --output /path/to/new-preview
```

Open `preview.html` in that output folder. It shows the actual images, exact
prompt, and target. This needs no model download, GPU, or Minecraft.

For building a dataset, changing the view, or adding labels, see the
[reference](reference.md). The [old four-tick exporter](legacy-four-tick.md)
is kept for reproducing earlier experiments; it is not the current workflow.
