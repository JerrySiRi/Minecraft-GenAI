"""Optional teacher labels. The base dataset works without any annotation files."""

from dataclasses import asdict
from pathlib import Path
import shutil
import tempfile

from .bundle import (digest, identifier, read_json, read_lines, relative_file,
                     write_json, write_lines)
from .sources import sha256

LABEL_FIELDS = ("reasoning", "action_description", "effect_label")


def validate_label(label, contexts):
    if contexts.get(label["example_id"]) != label["context_id"]:
        raise ValueError("Teacher annotation references an unknown or different context")
    if label.get("review_status") not in ("accepted", "rejected", "unreviewed"):
        raise ValueError("Annotation needs an explicit review status")
    for field in LABEL_FIELDS:
        value = label.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} must be nonempty text or null")


def load_annotations(dataset, run):
    """Read a teacher run only when its dataset, view and contexts match."""
    folder = Path("annotations") / identifier(run)
    config = read_json(relative_file(dataset.root, folder / "config.json"))
    labels_file = relative_file(dataset.root, folder / "labels.jsonl")

    if config["schema_version"] != "teacher-annotations-v1":
        raise ValueError("Unknown annotation schema")
    if config["dataset_id"] != dataset.data["manifest"]["dataset_id"]:
        raise ValueError("Annotation run does not match this dataset/view")
    if digest(config["view"]) != digest(asdict(dataset.view)):
        raise ValueError("Annotation run does not match this dataset/view")
    if sha256(labels_file) != config["labels_sha256"]:
        raise ValueError("Annotation checksum mismatch")

    contexts = {sample["id"]: sample["context_id"] for sample in dataset}
    labels = {}
    for label in read_lines(labels_file):
        example_id = label["example_id"]
        # A run may include other train/validation/test splits.
        if example_id not in contexts:
            continue
        if example_id in labels:
            raise ValueError("Duplicate teacher annotation")
        validate_label(label, contexts)
        labels[example_id] = label
    return labels


def write_annotation_run(root, run, config, labels):
    """Save supplied teacher outputs; this function does not call a teacher.

    task_progress can be stored for later experiments. The loader does not expose
    it while the team's progress-observation protocol is undecided.
    """
    # Import here because normal action-only loading doesn't need this writer.
    from .dataset import TrajectoryDataset, ViewConfig

    root = Path(root).resolve()
    output = root / "annotations" / identifier(run)
    if output.exists():
        raise FileExistsError("Annotation runs are immutable; use a new run ID")
    for field in ("teacher_model", "prompt_template"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError("Record the teacher model and exact prompt template")

    dataset = TrajectoryDataset(root, ViewConfig(**config["view"]))
    if config.get("dataset_id") != dataset.data["manifest"]["dataset_id"]:
        raise ValueError("Teacher run must name the exact dataset fingerprint")
    contexts = {sample["id"]: sample["context_id"] for sample in dataset}

    records = {}
    for label in labels:
        validate_label(label, contexts)
        example_id = label["example_id"]
        if example_id in records:
            raise ValueError("Duplicate teacher annotation")
        records[example_id] = {
            "reasoning": None,
            "action_description": None,
            "effect_label": None,
            "task_progress": None,
            **label,
        }

    output.parent.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{run}-", dir=output.parent))
    try:
        write_lines(staging / "labels.jsonl", records.values())
        write_json(staging / "config.json", {
            **config,
            "schema_version": "teacher-annotations-v1",
            "labels_sha256": sha256(staging / "labels.jsonl"),
            "expected_input_policy": "dataset view only; no future frames or hidden metadata",
        })
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return {"run": run, "labels": len(records)}
