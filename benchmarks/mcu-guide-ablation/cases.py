"""List the frozen cases and verify any original world archives present locally."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from selected import HOME, load_selection

ROOT = HOME.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.effect_control.replication.mcu_subset_protocol import CONFIG_DIR, VERSION, seed_for


def check_world(folder, row):
    meta = json.loads((folder / "scene.json").read_bytes())
    task = row["task"]
    candidate = meta["candidate"]
    if not (0 <= candidate < row["max_candidates"]):
        raise ValueError(f"{folder.name}: invalid candidate index")
    expected = {
        "scene_id": row["scene_id"], "task": task, "version": VERSION,
        "world_seed": seed_for("world", task, row["index"], candidate),
        "task_sha256": hashlib.sha256((CONFIG_DIR / f"{task}.yaml").read_bytes()).hexdigest(),
    }
    if any(meta.get(k) != v for k, v in expected.items()) or meta["validation"]["valid"] is not True:
        raise ValueError(f"{folder.name}: scene metadata differs from the frozen protocol")
    world = folder / "base-world.zip"
    if hashlib.sha256(world.read_bytes()).hexdigest() != meta["archive"]["sha256"]:
        raise ValueError(f"{folder.name}: world SHA-256 mismatch")
    with zipfile.ZipFile(world) as z:
        if z.testzip() or "saves/mcu_scene/level.dat" not in z.namelist():
            raise ValueError(f"{folder.name}: invalid Minecraft world")
    return meta["archive"]["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print every case and its archive status")
    parser.add_argument("--require-all", action="store_true", help="exit nonzero if any original world is pending")
    args = parser.parse_args()
    archive = HOME / "archive"
    rows = {r["scene_id"]: r for group in load_selection(archive / "selection.json").values() for r in group}
    scenes = archive / "scenes"
    known = {p.name for p in scenes.iterdir() if p.is_dir()} if scenes.is_dir() else set()
    if known - rows.keys():
        raise ValueError("Unexpected scene directory: " + ", ".join(sorted(known - rows.keys())))
    ready = 0
    for scene, row in rows.items():
        if json.loads((archive / "manifest" / f"{scene}.json").read_bytes()) != row:
            raise ValueError("Manifest mismatch: " + scene)
        status = "pending"
        if scene in known:
            status = check_world(archive / "scenes" / scene, row)
            ready += 1
        if args.list:
            print(scene, status, sep="\t")
    print(f"{len(rows)} cases, {ready} original worlds verified, {len(rows) - ready} pending")
    return int(args.require_all and ready != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
