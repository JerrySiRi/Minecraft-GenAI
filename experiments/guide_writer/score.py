"""Score the blinded reader's interpretation against the two recorded simulator outcomes."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from .prepare_comparison import CONDITIONS

PROMPT = Path(__file__).with_name("reader_prompt.txt").read_text().rstrip("\n")
GROUPS = {"one": ("A", "B"), "repeat": ("AA", "BB"), "two": ("AB", "BA")}
CLASSES = {"A", "B", "either", "neither", "conditional", "unclear"}


def reader_input(key, guide):
    # Sort independently of display order. The reader sees no outcome or checkpoint IDs.
    options = sorted(zip(key["choices"], key["controls"], strict=True))
    if len(options) != 2 or options[0][0] == options[1][0]:
        raise ValueError("Expected two distinct options")
    payload = {"objective": key["task"], "A": options[0][1], "B": options[1][1], "advice": guide}
    digest = hashlib.sha256((PROMPT + json.dumps(payload, sort_keys=True)).encode()).hexdigest()[:26]
    return digest, payload, [x[0] for x in options]


def compatible(key, choice, order):
    if choice not in CLASSES:
        raise ValueError(f"Unknown reader class {choice!r}")
    if key["success"] is None or any(type(x) is not bool for x in key["success"]):
        raise ValueError("The report compares cases with observed outcomes for both alternatives")
    working = {name for name, ok in zip(key["choices"], key["success"], strict=True) if ok}
    if choice in ("A", "B"):
        return order[int(choice == "B")] in working
    if choice == "either":
        return len(working) == 2
    return choice == "neither" and not working


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keys", type=Path, required=True, help="Original simulator outcomes, keyed by case ID"
    )
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--train", type=Path, required=True, help="Training rows for the seen/unseen task split"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--reader-cache", type=Path, help="Directory of blinded {payload, choice} ratings by hash"
    )
    mode.add_argument(
        "--export-questions", type=Path, help="Export the deduplicated reader inputs for rating"
    )
    args = parser.parse_args()
    keys = json.loads(args.keys.read_text())
    training = json.loads(args.train.read_text())
    seen = {r["objective"] for r in training}
    if {str(r["scene"]) for r in training} & {str(k["world"]) for k in keys.values()}:
        raise ValueError("A test world appears in the training set")
    results = {}
    questions = {}
    for path in args.predictions:
        for row in json.loads(path.read_text())["predictions"]:
            case, arm = row["id"].rsplit("__", 1)
            if arm in ("AB_hidden", "BA_hidden"):  # Additional controls in the archived prediction file.
                continue
            if arm not in CONDITIONS or case not in keys or (case, arm) in results:
                raise ValueError(f"Unexpected or repeated prediction {row['id']}")
            ok = False  # Invalid writer responses count as misses.
            if row["accepted"]:
                key = keys[case]
                digest, payload, order = reader_input(key, row["player_guide"])
                questions[digest] = payload
                if args.reader_cache:
                    rating = json.loads((args.reader_cache / f"{digest}.json").read_text())
                    if rating["payload"] != payload:
                        raise ValueError(f"Reader input mismatch for {row['id']}")
                    ok = compatible(key, rating["choice"], order)
            results[case, arm] = ok
    if not keys or len(results) != len(keys) * len(CONDITIONS):
        raise ValueError("Expected all six responses per case, including invalid generations")
    if args.export_questions:
        args.export_questions.write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")
        return
    table = csv.writer(sys.stdout)
    table.writerow(["tasks", "condition", "cases", "compatible", "responses", "percent"])
    for subset in ("all", "seen", "unseen"):
        cases = [
            case
            for case, key in keys.items()
            if subset == "all" or (key["family"] in seen) == (subset == "seen")
        ]
        for label, arms in GROUPS.items():
            flags = [results[case, arm] for case in cases for arm in arms]
            if flags:
                table.writerow(
                    [subset, label, len(cases), sum(flags), len(flags), f"{100*sum(flags)/len(flags):.1f}"]
                )


if __name__ == "__main__":
    main()
