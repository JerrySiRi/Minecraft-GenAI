"""Recompute the report table from the three sampled prediction logs and scripted targets."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from zipfile import ZipFile

from mcu.native import gamescaling


def summarize(rows, predictions):
    if [r["id"] for r in predictions] != [r["id"] for r in rows]:
        raise ValueError("Expected one prediction per validation decision, in dataset order")
    buttons = explanations = 0
    camera_errors = []
    for row, result in zip(rows, predictions):
        expected = gamescaling(row["messages"][-1]["content"])
        actual = gamescaling(result["generated"])
        if not expected.valid or expected.dropped_keys:
            raise ValueError(f"Invalid reference action in {row['id']}")
        explanations += result["explained"]
        if not actual.valid or actual.dropped_keys:
            continue
        buttons += all(
            a[key] == b[key] for a, b in zip(actual.ticks, expected.ticks) for key in a if key != "camera"
        )

        def displacement(ticks):
            return [sum(tick["camera"][axis] for tick in ticks) for axis in (0, 1)]

        camera_errors.append(math.dist(displacement(actual.ticks), displacement(expected.ticks)))
    loss = [r["generated_prefix_loss"] for r in predictions if r["generated_prefix_loss"] is not None]
    return {
        "decisions": len(rows),
        "loss_empty": statistics.mean(r["direct"] for r in predictions),
        "loss_with_prefix": statistics.mean(loss) if loss else None,
        "scorable_prefixes": len(loss),
        "explained": explanations,
        "matching_buttons": buttons,
        "valid_actions": len(camera_errors),
        "median_camera_error_degrees": statistics.median(camera_errors) if camera_errors else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sparse_archive", type=Path)
    parser.add_argument("prediction_dir", type=Path)
    args = parser.parse_args()
    with ZipFile(args.sparse_archive) as archive:
        rows = list(map(json.loads, archive.open("development.jsonl")))
    if len(rows) != 190 or len({r["id"] for r in rows}) != 190:
        raise ValueError("Expected the 190 distinct report validation decisions")
    records = []
    for arm in ("base", "dense", "sparse"):
        with (args.prediction_dir / f"{arm}.jsonl").open() as file:
            predictions = [json.loads(line) for line in file]
        records.append({"model": arm, **summarize(rows, predictions)})
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
