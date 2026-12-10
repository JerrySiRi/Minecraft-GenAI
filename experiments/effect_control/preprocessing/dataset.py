"""Turn a selected trajectory segment into training examples.

Start with TrajectoryDataset.__getitem__: choose history, build the input, then
attach the recorded target action and any optional teacher labels. Images remain
video references until the caller decodes them. Prompt formatting happens later.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from .annotations import LABEL_FIELDS, load_annotations, write_annotation_run
from .bundle import digest, read_json, read_lines, relative_file, task_text, validate_bundle
from .sources import probe_video


@dataclass(frozen=True)
class ViewConfig:
    # Offsets are original ticks, not row positions in idle-filtered recordings.
    frame_offsets: tuple = (-2, -1, 0)
    previous_action_count: int = 2
    decision_stride: int = 1
    image_size: tuple | None = None  # (width, height); None retains source size.
    exclude_gui: bool = True

    def __post_init__(self):
        offsets = tuple(self.frame_offsets)
        object.__setattr__(self, "frame_offsets", offsets)
        if (not offsets or any(type(v) is not int for v in offsets)
                or offsets[-1] != 0 or tuple(sorted(set(offsets))) != offsets):
            raise ValueError("Frame offsets must be increasing unique nonpositive integers ending at zero")
        if type(self.previous_action_count) is not int or self.previous_action_count < 0:
            raise ValueError("Invalid previous action count")
        if type(self.decision_stride) is not int or self.decision_stride < 1:
            raise ValueError("Invalid decision stride")
        if self.image_size is not None:
            size = tuple(self.image_size)
            if len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
                raise ValueError("Image size must be positive width/height")
            object.__setattr__(self, "image_size", size)
        if type(self.exclude_gui) is not bool:
            raise ValueError("exclude_gui must be boolean")


class TrajectoryDataset:
    """Indexable dataset; PyTorch can wrap this without a runtime dependency here.

    Each item has input, target, and audit IDs. A training adapter consumes only
    input/target, applies the selected action vocabulary and prompt, then collates.
    This initial implementation holds selected recording tables in memory.
    """

    def __init__(self, root, view=None, *, split=None, annotation_run=None, verify_hashes=True):
        self.root = Path(root).resolve()
        self.view = view or ViewConfig()
        if split is not None and split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        self.data = validate_bundle(self.root, verify_hashes=verify_hashes)
        self.index = []
        self.rejections = Counter()
        self.labels = {}
        self._build_index(split)
        if annotation_run is not None:
            self.labels = load_annotations(self, annotation_run)

    def _build_index(self, split):
        """List the (segment, step) pairs that have usable history and timing."""
        for segment in self.data["segments"].values():
            source = self.data["recordings"][segment["recording_id"]]
            if segment["review_status"] != "accepted":
                continue
            if split is not None and source["split"] != split:
                continue
            rows = self.data["steps"][segment["recording_id"]]
            start = segment["start_step"]
            end = segment["end_step_exclusive"]
            origin = rows[start]["timing"]["source_tick"]
            for step_id, row in rows.items():
                if not start <= step_id < end:
                    continue
                tick = row["timing"]["source_tick"]
                if tick is None or origin is None:
                    self.rejections["unknown_original_timing"] += 1
                    continue
                if (tick - origin) % self.view.decision_stride:
                    continue
                reason = self._skip_reason(segment, step_id)
                if reason:
                    self.rejections[reason] += 1
                else:
                    self.index.append((segment["segment_id"], step_id))

    def _skip_reason(self, segment, step_id):
        rows = self.data["steps"][segment["recording_id"]]
        history = max(-self.view.frame_offsets[0], self.view.previous_action_count)
        # Consecutive source indices AND original ticks are required. Never jump gaps.
        if step_id - history < segment["start_step"]:
            return "insufficient_segment_history"
        context = [rows.get(i) for i in range(step_id - history, step_id + 1)]
        if any(r is None for r in context):
            return "source_frame_gap"
        if any(not r["validity"]["continuous_from_previous"] for r in context[1:]):
            return "discontinuous_history"
        if any(r["timing"]["action_duration_ticks"] != 1 for r in context):
            return "unknown_action_duration"
        if self.view.exclude_gui and any(r["metadata"].get("isGuiOpen") is not False for r in context):
            return "gui_open_or_unknown"
        return None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        # 1. Locate the decision and its preceding frames/actions.
        segment_id, step_id = self.index[index]
        segment = self.data["segments"][segment_id]
        recording_id = segment["recording_id"]
        rows = self.data["steps"][recording_id]
        current = rows[step_id]
        frames = [rows[step_id + offset] for offset in self.view.frame_offsets]
        history_start = step_id - self.view.previous_action_count
        previous = [rows[i] for i in range(history_start, step_id)]

        # 2. Explicitly choose model inputs. Inventory/events stay in the recording.
        task = self.data["tasks"][segment["task_id"]]
        model_input = {
            "task_text": task_text(task, segment),
            "images": [row["frame"] for row in frames],
            "frame_ticks": [row["timing"]["source_tick"] for row in frames],
            "frame_valid": [True] * len(frames),
            "previous_actions": [
                {"action": row["action"], "start_tick": row["timing"]["source_tick"], "duration_ticks": 1}
                for row in previous
            ],
            "action_valid": [True] * len(previous),
        }

        # 3. Add reviewed teacher labels, if present for this exact input context.
        example_id = f"{segment_id}:{step_id}"
        context_id = digest({
            "dataset_id": self.data["manifest"]["dataset_id"],
            "example_id": example_id,
            "view": asdict(self.view),
            "input": model_input,
        })
        label = self.labels.get(example_id, {})
        if label and label["context_id"] != context_id:
            raise ValueError("Teacher annotation context mismatch")
        target = {"action": current["action"], "duration_ticks": 1, "loss_mask": {"action": True}}
        for field in LABEL_FIELDS:
            target[field] = label.get(field) if label.get("review_status") == "accepted" else None
            target["loss_mask"][field] = target[field] is not None

        # 4. Return a detached sample so training code cannot modify stored data.
        sample = {
            "id": example_id,
            "context_id": context_id,
            "input": model_input,
            "target": target,
            "source": {
                "recording_id": recording_id,
                "segment_id": segment_id,
                "step_id": step_id,
                "task_id": segment["task_id"],
                "split_group": self.data["recordings"][recording_id]["split_group"],
            },
            "annotation_status": label.get("review_status", "absent"),
        }
        return deepcopy(sample)

    def summary(self):
        return {"dataset_id": self.data["manifest"]["dataset_id"], "examples": len(self),
                "view": asdict(self.view), "rejections": dict(self.rejections),
                "target_format": "native per-tick controls; evaluation adaptation is separate"}


@lru_cache(maxsize=32)
def _decode_rgb(path, index, size):
    info = probe_video(path)
    if type(index) is not int or not 0 <= index < info["frames"]:
        raise ValueError("Frame index outside video")
    width, height = size or (info["width"], info["height"])
    # Accurate decoding by frame number; bounded cache is for previews/smoke tests.
    # A training worker can supply a sequential/batched decoder for throughput.
    filters = f"select=eq(n\\,{index}),scale={width}:{height}:flags=bilinear"
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", path,
        "-vf", filters, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"])
    if len(data) != width * height * 3:
        raise ValueError("Incomplete decoded RGB frame")
    return data


def decode_rgb(root, frame, image_size=None):
    """Return RGB bytes. Caller may wrap with PIL.Image.frombytes / NumPy."""
    view = ViewConfig(image_size=image_size)
    return _decode_rgb(str(relative_file(Path(root).resolve(), frame["video"])), frame["index"], view.image_size)


def main():
    import argparse
    from .bundle import build_bundle
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--manifest", required=True)
    build.add_argument("--output", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("dataset")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("dataset")
    inspect.add_argument("--index", type=int, default=0)
    inspect.add_argument("--view", help="JSON file with ViewConfig fields")
    annotate = commands.add_parser("import-annotations")
    annotate.add_argument("dataset")
    annotate.add_argument("--run", required=True)
    annotate.add_argument("--config", required=True)
    annotate.add_argument("--labels", required=True)
    args = parser.parse_args()
    if args.command == "build":
        result = build_bundle(args.manifest, args.output)
    elif args.command == "import-annotations":
        result = write_annotation_run(args.dataset, args.run, read_json(Path(args.config)), read_lines(Path(args.labels)))
    else:
        view = ViewConfig(**read_json(Path(args.view))) if getattr(args, "view", None) else ViewConfig()
        dataset = TrajectoryDataset(args.dataset, view)
        result = dataset.summary()
        if args.command == "inspect" and len(dataset):
            result["example"] = dataset[args.index]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
