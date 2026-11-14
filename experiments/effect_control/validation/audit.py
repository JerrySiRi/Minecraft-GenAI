"""Recompute task evidence from recorded world cells and inventory/counters."""

import argparse
import json
from pathlib import Path
from ..env_factory import read_telemetry
from ..tasks.definitions import TASKS, initial_target_blocks


def audit_episode(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    reported = json.loads((directory / "result.json").read_text())
    if metadata.get("policy", {}).get("name") != "fixed_action_feasibility_recipe":
        raise ValueError("This feasibility audit accepts fixed recipe episodes only")
    task = TASKS[metadata["task"]["task_id"]]
    initial = read_telemetry(json.loads((directory / "initial_telemetry.json").read_text()), require_blocks=True)
    records = [json.loads(line) for line in (directory / "telemetry.jsonl").read_text().splitlines()]
    snapshots = [(r["step"], read_telemetry(r["info"], require_blocks=True)) for r in records]
    final = snapshots[-1][1]
    transitions = [json.loads(line) for line in (directory / "transitions.jsonl").read_text().splitlines()]
    if (not records or [r["step"] for r in records] != list(range(1, len(records) + 1))
            or [r["step_index"] for r in transitions] != list(range(len(records)))
            or reported.get("steps") != len(records)):
        raise ValueError("Episode records are incomplete or have inconsistent step indices")
    no_commands = all(not r["action"].get("chat") for r in transitions)
    expected = initial_target_blocks(task)
    initial_ok = all(initial.blocks.get(p) == block for p, block in expected.items())
    evidence = {"task": task.task_id, "steps": records[-1]["step"],
                "initial_targets_verified": initial_ok, "no_in_episode_commands": no_commands,
                "final_target_cells": {str(p): final.blocks.get(p) for p in expected},
                "controller": metadata["policy"]["name"], "is_model_result": False,
                "is_human_demonstration": False}
    if task.item:
        item = task.item
        counts = {"mined": final.mined.get(item, 0) - initial.mined.get(item, 0),
                  "picked_up": final.picked_up.get(item, 0) - initial.picked_up.get(item, 0),
                  "used_or_placed": final.placed.get(item, 0) - initial.placed.get(item, 0),
                  "inventory_gain": final.inventory.get(item, 0) - initial.inventory.get(item, 0)}
        removed = sum(final.blocks.get(p) == "air" for p in expected)
        evidence.update(counts, original_targets_removed=removed)
        success = (removed == 4 and min(counts["mined"], counts["picked_up"], counts["inventory_gain"]) >= 4
                   and counts["used_or_placed"] == 0)
    else:
        column = task.target_column
        excavated = next((step for step, state in snapshots
                          if all(state.blocks.get(p) == "air" for p in column)), None)
        geometry = [final.blocks.get(p) for p in column]
        # Native cumulative use counters can lag the first correct world frame.
        # Verify a placement directly, without adding steps after first success.
        previous = initial
        placement = None
        for (step, state), transition in zip(snapshots, transitions):
            if (previous.blocks.get(column[-1]) == "air" and state.blocks.get(column[-1]) == "dirt"
                    and transition["action"].get("use") == 1
                    and previous.inventory.get("dirt", 0) - state.inventory.get("dirt", 0) == 1):
                placement = {"step": step, "inventory_before": previous.inventory["dirt"],
                             "inventory_after": state.inventory["dirt"]}
            previous = state
        evidence.update(first_full_excavation_step=excavated, final_geometry=geometry,
                        dirt_mined=final.mined.get("dirt", 0) - initial.mined.get("dirt", 0),
                        dirt_placed_counter=final.placed.get("dirt", 0) - initial.placed.get("dirt", 0),
                        observed_bottom_placement=placement)
        success = (excavated is not None and excavated < records[-1]["step"]
                   and geometry == ["air", "air", "dirt"]
                   and evidence["dirt_mined"] >= 3 and placement is not None
                   and placement["step"] > excavated)
    evidence["physical_success"] = bool(initial_ok and no_commands and success)
    evidence["evaluator_success"] = reported.get("success")
    evidence["verified_success"] = bool(evidence["physical_success"] and
                                         reported.get("status") == "completed" and reported.get("success") is True)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    result = audit_episode(args.episode)
    (args.episode / "task_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["verified_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
