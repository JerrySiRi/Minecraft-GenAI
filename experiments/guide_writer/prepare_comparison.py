"""Show one recorded attempt, repeat it, or show two alternatives in both orders."""

import argparse
import copy
import json
from pathlib import Path

CONDITIONS = {"A": (0,), "B": (1,), "AA": (0, 0), "BB": (1, 1), "AB": (0, 1), "BA": (1, 0)}


def messages_for(messages, condition):
    messages = copy.deepcopy(messages)
    parts = messages[-1]["content"]
    assert len(parts) == 17
    assert parts[3]["text"].startswith("Compare these alternative trials")
    parts[3]["text"] = "Each recorded attempt starts from this view."
    new_parts = parts[:4]
    for index, position in enumerate(CONDITIONS[condition]):
        start = 4 + 5 * position
        trial = copy.deepcopy(parts[start : start + 5])
        assert trial[1]["text"] == "Trial BEFORE:" and trial[3]["text"] == "Trial AFTER:"
        assert trial[2] == parts[2] and trial[4]["type"] == "image"
        trace = json.loads(trial[0]["text"])
        assert set(trace) == {"trial", "duration", "executed_controls"}
        assert trace["trial"] == position
        assert sum(x["ticks"] for x in trace["executed_controls"]) == trace["duration"]
        # Number the visible attempts consecutively. Neither filenames nor private results are sent.
        trace["trial"] = index
        trial[0]["text"] = json.dumps(trace)
        new_parts.extend(trial)
    messages[-1]["content"] = new_parts + parts[14:]
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="Two original raw-control branches per case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique")
    rows = [
        {"id": case["id"] + "__" + arm, "condition": arm, "messages": messages_for(case["messages"], arm)}
        for arm in CONDITIONS
        for case in cases
    ]
    args.output.write_text(json.dumps(rows, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
