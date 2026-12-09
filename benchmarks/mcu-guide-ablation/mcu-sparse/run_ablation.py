"""Run one arm of the matched MCU ablation from the root of mcu-gamescaling-repro-v1."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

KIT = Path(__file__).resolve().parent
ROOT = Path.cwd()
HERE = ROOT / "experiments/effect_control/replication/gamescaling"
if not (HERE / "settings.json").is_file():
    raise SystemExit("Run from the repository root at mcu-gamescaling-repro-v1 (a093fe1).")
sys.path.insert(0, str(ROOT))
from experiments.effect_control.replication.mcu_subset_protocol import TASKS
from experiments.effect_control.replication.mcu_subset_rounds import initial_state_failure
from experiments.effect_control.replication.gamescaling.verify import verify_episode

ADAPTER_HASHES = {
    "adapter_model.safetensors": "dec3f9198b6aa0138ce09a7321bfacc022e575cca310d19444e0ffde9d611b7d",
    "adapter_config.json": "c70c44d782036195caee3058176249b2c0a3dcd29002bda0ba4e4adc00588330",
}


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


def environment(args, task):
    env = dict(os.environ)
    for key in ("HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LIBGL_ALWAYS_SOFTWARE", "RENDER_DEVICES", "PYTHONUNBUFFERED"):
        env[key] = {"HF_HUB_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false", "OMP_NUM_THREADS":"2", "MKL_NUM_THREADS":"2", "LIBGL_ALWAYS_SOFTWARE":"1", "RENDER_DEVICES":"", "PYTHONUNBUFFERED":"1"}[key]
    env.update(PYTHONPATH=os.pathsep.join((str(ROOT), str(HERE / "vendor"))),
               MINESTUDIO_DIR=str(args.assets), GAME_SCALING_WEIGHTS=str(args.weights),
               GAME_SCALING_HF5=str(args.overlay), GAME_SCALING_PROMPT=str(HERE / "prompt.txt"),
               GAME_SCALING_INFERENCE=str(KIT / "inference_ablation.py"),
               MCU_ABLATION_ADAPTER=str(KIT / "adapter") if args.player == "sparse" else "",
               MCU_ABLATION_GUIDE=args.guide_text[task] if args.guides else "")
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
    parser.add_argument("--player", choices=("base","sparse"), required=True)
    parser.add_argument("--guides", type=Path, help="JSON mapping task IDs to fixed advice. Omit for no guide.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, help="Restrict rounds to the named tasks.")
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
    if args.tasks:
        rows = [r for r in rows if r["task"] in args.tasks]
    if not rows:
        parser.error("No selected scenes in the frozen 250-scene manifest")
    args.guide_text = read(args.guides) if args.guides else {}
    if args.guides:
        if not isinstance(args.guide_text, dict):
            parser.error("Guide file must be a JSON object keyed by task ID")
        for task in sorted({r["task"] for r in rows}):
            value = args.guide_text.get(task)
            if not isinstance(value, str) or not value.strip() or "<|" in value or "\x00" in value:
                parser.error(f"Missing or invalid guide for {task}. Supply the team's fixed guide or restrict --tasks.")
    if args.player == "sparse":
        for name, expected in ADAPTER_HASHES.items():
            if sha256(KIT / "adapter" / name) != expected:
                raise ValueError(f"Unexpected sparse adapter file: {name}")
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
    arm = args.player + ("-guide" if args.guides else "-none")
    condition = dict(arm=arm, adapter=ADAPTER_HASHES if args.player=="sparse" else None,
                     guides=args.guide_text, prefill="direct", release="a093fe1",
                     launcher_sha256=sha256(Path(__file__)), inference_sha256=sha256(KIT / "inference_ablation.py"))
    if args.check_only:
        print(json.dumps({"arm":arm, "checked_scenes":len(rows), "engine_and_archives_verified":True}))
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "run-config.json"
    record = {"reference_settings":settings, "condition":condition,
              "scenes":[r["scene_id"] for r in rows], "python":sys.version, "archive":str(args.archive)}
    if config.exists():
        if read(config) != record:
            raise ValueError("Condition, files or scene selection changed. Use a new output directory.")
    elif any(args.output.iterdir()):
        raise ValueError("Refusing to mix results in an unrecognized output directory.")
    else:
        write(config, record)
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
            subprocess.run(command, cwd=ROOT, env=environment(args, row["task"]), check=False)
        if summary.exists() and read(summary)["status"] == "completed":
            result = verify_episode(folder, row, args.archive)
        else:
            result = {"scene_id":scene, "task_id":row["task"], "status":"infrastructure_error", "success":None}
        result = dict(result, arm=arm, guide=args.guide_text.get(row["task"], ""))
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
