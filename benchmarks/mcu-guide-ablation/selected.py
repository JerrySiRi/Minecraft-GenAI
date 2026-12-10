"""Use the new frozen scene list with Andrew's unmodified arm launcher."""
import hashlib
import importlib.util
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
TASKS = ("hunt_pigs", "mine_iron_ore", "combat_spiders")


def load_selection(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "4a91fedf7e3f01ed6e7d8b4fe90c578386f0a323e0b3d9715c05c32e833b5f44":
        raise ValueError("Changed MCU scene selection")
    rounds = json.loads(raw)["rounds"]
    expected = {str(i): [f"{task}-s{i:04d}" for task in TASKS] for i in range(101, 126)}
    found = {n: [row["scene_id"] for row in rows] for n, rows in rounds.items()}
    if expected != found:
        raise ValueError("Incorrect scene indices or tasks")
    return rounds


def load_archive(archive):
    return load_selection(archive / "selection.json")


if __name__ == "__main__":
    path = HOME / "mcu-sparse/run_ablation.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "f1c925dac33891fbee65bc622d1019eeea825fba2141faeb0767f26663997e59":
        raise ValueError("Changed Andrew launcher")
    spec = importlib.util.spec_from_file_location("andrew_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.load_scenes = load_archive
    raise SystemExit(launcher.main())
