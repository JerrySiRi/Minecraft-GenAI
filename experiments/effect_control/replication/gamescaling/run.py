"""Run the deployed GameScaling worker from portable archive and asset paths."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..mcu_subset_protocol import TASKS
from ..mcu_subset_rounds import initial_state_failure
from .verify import verify_episode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_scenes(archive):
    settings = read(HERE / "settings.json")
    for filename, key in (("round-state.json", "manifest_sha256"), ("protocol.json", "protocol_sha256")):
        if hashlib.sha256((archive / filename).read_bytes()).hexdigest() != settings["evaluation"][key]:
            raise ValueError(f"Frozen archive {filename} changed")
    rounds = read(archive / "round-state.json")["rounds"]
    assert set(map(int, rounds)) == set(range(1, 51))
    assert all(len(rows) == 5 and {r['task'] for r in rows} == set(TASKS) for rows in rounds.values())
    assert len({r['scene_id'] for rows in rounds.values() for r in rows}) == 250
    return rounds


def environment(args):
    env = dict(os.environ)
    for key in ("HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LIBGL_ALWAYS_SOFTWARE", "RENDER_DEVICES", "PYTHONUNBUFFERED"):
        env[key] = {"HF_HUB_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false", "OMP_NUM_THREADS":"2", "MKL_NUM_THREADS":"2", "LIBGL_ALWAYS_SOFTWARE":"1", "RENDER_DEVICES":"", "PYTHONUNBUFFERED":"1"}[key]
    env.update(PYTHONPATH=os.pathsep.join((str(ROOT), str(HERE / "vendor"))),
               MINESTUDIO_DIR=str(args.assets), GAME_SCALING_WEIGHTS=str(args.weights),
               GAME_SCALING_HF5=str(args.overlay), GAME_SCALING_PROMPT=str(HERE / "prompt.txt"),
               GAME_SCALING_INFERENCE=str(HERE / "inference.py"))
    return env


def summarize(rows):
    out = {}
    for task in (*TASKS, "overall"):
        group = [r for r in rows if task == "overall" or r["task_id"] == task]
        ok = [r for r in group if r["status"] == "completed"]
        wins = sum(r["success"] for r in ok)
        out[task] = {"completed":len(ok), "technical_errors":len(group)-len(ok), "successes":wins,
                     "success_rate":wins/len(ok) if ok else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=os.environ.get("MINESTUDIO_DIR"))
    parser.add_argument("--weights", type=Path, default=os.environ.get("GAME_SCALING_WEIGHTS"))
    parser.add_argument("--overlay", type=Path, default=os.environ.get("GAME_SCALING_HF5"))
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene")
    group.add_argument("--rounds", type=int, nargs="+")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name in ("archive", "assets", "weights", "overlay", "output"):
        value = getattr(args, name)
        if value is None:
            parser.error(f"--{name} or its documented environment variable is required")
        setattr(args, name, value.expanduser().resolve())
    settings = read(HERE / "settings.json")
    for name, expected in settings["deployment_files"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Deployed file changed: {name}")
    rounds = load_scenes(args.archive)
    if args.rounds and any(str(n) not in rounds for n in args.rounds):
        parser.error("Round numbers must be in 1..50")
    rows = [r for n, group in sorted(rounds.items(), key=lambda x:int(x[0])) for r in group
            if args.all or (args.rounds and int(n) in args.rounds) or (args.scene and r["scene_id"] == args.scene)]
    if not rows:
        parser.error("Scene is not in the frozen 250-scene manifest")
    for row in rows:
        scene = row["scene_id"]
        assert read(args.archive / "manifest" / (scene + ".json")) == row
        folder = args.archive / "scenes" / scene
        metadata = read(folder / "scene.json")
        assert hashlib.sha256((folder / "base-world.zip").read_bytes()).hexdigest() == metadata["archive"]["sha256"], scene
    jar = args.assets / "engine/build/libs/mcprec-6.13.jar"
    assert hashlib.sha256(jar.read_bytes()).hexdigest() == settings["engine"]["jar_sha256"]
    for path in (args.weights / "config.json", args.overlay / "transformers/__init__.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for name, recorded in read(HERE / "runtime.json")["weights"].items():
        if name.endswith((".safetensors", ".json", ".jinja", ".txt")):
            if sha256(args.weights / name) != recorded["sha256"]:
                raise ValueError(f"Checkpoint or processor file changed: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "run-config.json", {"settings":settings, "scenes":[r["scene_id"] for r in rows],
                                            "python":sys.version, "archive":str(args.archive)})
    if args.check_only:
        print(json.dumps({"checked_scenes":len(rows), "engine_and_archives_verified":True}))
        return 0
    results = {}

    def evaluate(row):
        scene = row["scene_id"]
        folder = args.output / scene
        summary = folder / "summary.json"
        if folder.exists() and not (summary.exists() and read(summary)["status"] == "completed"):
            raise RuntimeError(f"Inspect or move the existing incomplete attempt before retrying: {folder}")
        if not summary.exists():
            command = [sys.executable, "-m", "experiments.effect_control.replication.mcu_gamescaling_smoke",
                       "--scene-file", str(args.archive / "manifest" / (scene + ".json")),
                       "--scene-dir", str(args.archive / "scenes" / scene), "--output", str(folder)]
            subprocess.run(command, cwd=ROOT, env=environment(args), check=False)
        if summary.exists() and read(summary)["status"] == "completed":
            result = verify_episode(folder, row, args.archive)
        else:
            result = {"scene_id":scene, "task_id":row["task"], "status":"infrastructure_error", "success":None}
        results[scene] = result
        ordered = [results[r["scene_id"]] for r in rows if r["scene_id"] in results]
        write(args.output / "results.json", ordered)
        report = summarize(ordered)
        write(args.output / "report.json", report)
        print(json.dumps({"scene":scene, "status":result["status"], "success":result["success"], "overall":report["overall"]}), flush=True)
        if result["status"] != "completed" and not initial_state_failure(folder):
            raise RuntimeError(f"Worker infrastructure error; inspect {folder}")
        return result

    deferred = []
    for row in rows:
        if evaluate(row)["status"] != "completed":
            deferred.append(row)
    for row in deferred:
        scene = row["scene_id"]
        folder = args.output / scene
        history = args.output / "initialization-retries" / f"{scene}-{time.time_ns()}"
        history.parent.mkdir(exist_ok=True)
        folder.rename(history)
        evaluate(row)
    return int(any(r["status"] != "completed" for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
