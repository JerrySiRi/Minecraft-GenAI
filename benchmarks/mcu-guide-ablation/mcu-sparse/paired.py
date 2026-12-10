"""Print completion counts for the intersection of verified scenes in all four arms."""
from collections import defaultdict
import json
from pathlib import Path
import sys

arms = ("base-none", "base-guide", "sparse-none", "sparse-guide")


def compare(root):
    records = {}
    configs = {}
    for arm in arms:
        folder = root / arm
        config = json.loads((folder / "run-config.json").read_text())
        configs[arm] = config
        condition = config["condition"]
        if condition["arm"] != arm or bool(condition["adapter"]) != arm.startswith("sparse"):
            raise ValueError("Wrong player for " + arm)
        if bool(condition["guides"]) != arm.endswith("-guide"):
            raise ValueError("Wrong guide condition for " + arm)
        rows = json.loads((folder / "results.json").read_text())
        if len(set(r["scene_id"] for r in rows)) != len(rows):
            raise ValueError("Duplicate scenes in " + arm)
        for r in rows:
            guide = condition["guides"].get(r["task_id"], "")
            if r["arm"] != arm or r["guide"] != guide or bool(guide) != arm.endswith("-guide"):
                raise ValueError("Wrong condition in " + arm)
        records[arm] = {r["scene_id"]: r for r in rows if r["status"] == "completed"}
    for k in ("reference_settings", "scenes"):
        if any(c[k] != configs[arms[0]][k] for c in configs.values()):
            raise ValueError("Mismatched " + k)
    for k in ("launcher_sha256", "inference_sha256", "prefill"):
        if len({c["condition"][k] for c in configs.values()}) != 1:
            raise ValueError("Mismatched " + k)
    if configs["base-guide"]["condition"]["guides"] != configs["sparse-guide"]["condition"]["guides"]:
        raise ValueError("Different guide text across the players")
    if configs["sparse-none"]["condition"]["adapter"] != configs["sparse-guide"]["condition"]["adapter"]:
        raise ValueError("Different sparse checkpoints")
    scenes = set(configs[arms[0]]["scenes"])
    common = scenes.intersection(*(set(records[a]) for a in arms))
    by_task = defaultdict(list)
    for scene in sorted(common):
        rows = [records[a][scene] for a in arms]
        if len({(r["task_id"], r["world_seed"], r["policy_seed"]) for r in rows}) != 1:
            raise ValueError("Mismatched world or sampling seed in " + scene)
        by_task[rows[0]["task_id"]].append(scene)
    print("task", "maps", *arms, sep="\t")
    for task, ids in sorted(by_task.items()) + [("overall", sorted(common))]:
        print(task, len(ids), *(sum(records[a][i]["success"] for i in ids) for a in arms), sep="\t")
    if scenes - common:
        print("Unmatched scenes excluded:", ", ".join(sorted(scenes - common)), file=sys.stderr)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
