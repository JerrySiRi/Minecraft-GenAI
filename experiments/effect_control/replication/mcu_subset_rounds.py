"""Operational plan v2: fifty paired scenes/task; notify per five-task model round.

The v1 worker, seeds, task configs, policy inputs and scoring remain unchanged.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from .mcu_subset_protocol import VERSION, TASKS, MODELS, batch_manifest, protocol, write_frozen, wilson
from .mcu_subset_batch import write_json, now

PLAN = "mcu-simple5-event-plan-v2-50-round5"
TARGET = 50


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def candidate(task, index):
    return next(r for r in batch_manifest((index-1)//4+1) if r["task"] == task and r["index"] == index)


def initial_state_failure(target):
    """Whitelist only verified pre-policy scene-validation failures, never gameplay."""
    summary = read(target / "summary.json")
    if not summary or summary.get("status") == "completed":
        return None
    attempts = summary.get("attempts", [])
    if not attempts:
        return None
    reasons = []
    for attempt in attempts:
        folder = target / attempt["directory"]
        episode = folder / "episode"
        if any((episode / p).exists() for p in ("initial_telemetry.json", "decisions.jsonl", "result.json")):
            return None
        if attempt.get("cleanup_remaining") or attempt.get("cleanup_error"):
            return None
        log = (folder / "worker.log").read_text(errors="replace") if (folder / "worker.log").exists() else ""
        endings = [line for line in log.splitlines() if line.startswith("RuntimeError:")]
        allowed = ("RuntimeError: Paired scene initial state mismatch:",
                   "RuntimeError: Final preflight failed:",
                   "RuntimeError: No valid scene within fixed 32-candidate budget",
                   "RuntimeError: Target AI release check failed:")
        if not endings or not endings[-1].startswith(allowed):
            return None
        reasons.append(endings[-1])
    return reasons


def completed(root, row, model):
    target = root / "episodes" / row["scene_id"] / model
    summary = read(target / "summary.json")
    if not summary or summary["status"] != "completed":
        return None
    a = summary["attempts"][summary["selected_attempt"]]
    r = a["worker_result"]
    if not (r["version"] == VERSION and r["model"] == model and r["scene_id"] == row["scene_id"]
            and r["task_id"] == row["task"] and r["policy_seed"] == row["policy_seeds"][model]
            and r["steps"] == 300 and type(r["success"]) is bool):
        raise RuntimeError("Invalid completed record: " + str(target))
    match = read(target / a["directory"] / "episode" / "scene_match.json")
    if not match or match.get("matched") is not True:
        raise RuntimeError("Completed record lacks matching initial state: " + str(target))
    return {**r, "launcher_elapsed_seconds": sum(x["elapsed_seconds"] for x in summary["attempts"])}


def new_state():
    return {"plan": PLAN, "rounds": {}, "excluded": {}, "created_at": now()}


def round_rows(state, number):
    key = str(number)
    if key not in state["rounds"]:
        used = {r["scene_id"] for rows in state["rounds"].values() for r in rows}
        rows = []
        for task in TASKS:
            index = 1
            while True:
                row = candidate(task, index)
                if row["scene_id"] not in used and row["scene_id"] not in state["excluded"]:
                    rows.append(row)
                    break
                index += 1
        state["rounds"][key] = rows
    return state["rounds"][key]


def exclude_and_replace(state, number, task, reason):
    rows = state["rounds"][str(number)]
    old = next(r for r in rows if r["task"] == task)
    state["excluded"][old["scene_id"]] = {"at": now(), "round": number, "task": task,
        "reason": reason, "whole_pair_excluded": True, "normal_model_failure": False}
    used = {r["scene_id"] for rs in state["rounds"].values() for r in rs}
    index = old["index"] + 1
    while True:
        replacement = candidate(task, index)
        if replacement["scene_id"] not in used and replacement["scene_id"] not in state["excluded"]:
            break
        index += 1
    rows[rows.index(old)] = replacement
    return replacement


def totals(results):
    output = {}
    for model in MODELS:
        rows = [r for r in results if r["model"] == model]
        n = len(rows); k = sum(r["success"] for r in rows)
        output[model] = {"successes": k, "n": n, "rate": k/n if n else None, "wilson95": wilson(k,n)}
    return output


def publish(root, state, ledger, current_round):
    valid = []; paired = []; pending = []
    for number, rows in state["rounds"].items():
        for row in rows:
            records = [r for model in MODELS if (r := completed(root, row, model))]
            for record in records:
                record["round"] = int(number)
            valid.extend(records)
            (paired if len(records) == 2 else pending).extend(records)
    table = [{"task": t, **totals([r for r in paired if r["task_id"] == t])} for t in TASKS]
    result = {"plan": PLAN, "version": VERSION, "updated_at": now(), "current_round": current_round,
              "target_per_task": TARGET, "paired_scenes": len(paired)//2,
              "model_executions": len(paired), "pending_model_executions": len(pending),
              "excluded_scenes": len(state["excluded"]), "tasks": table, "totals": totals(paired),
              "external_judge_used": False}
    write_json(root / "report.json", result)
    write_json(root / "results-v2.json", {"paired": paired, "pending": pending, "excluded": state["excluded"]})
    report_dir = root / "round-reports"; report_dir.mkdir(exist_ok=True)
    events = root / "round-events.jsonl"
    for number, rows in state["rounds"].items():
        scene_ids = [r["scene_id"] for r in rows]
        for model in MODELS:
            selected = [r for r in valid if r["round"] == int(number) and r["model"] == model]
            previous = sorted(report_dir.glob(f"round-{int(number):03d}-{model}-v*.json"))
            last = read(previous[-1]) if previous else None
            if last and last["scene_ids"] != scene_ids and not (previous[-1].with_suffix(".invalidated.json")).exists():
                # Keep a prior provisional report and explicitly revoke it if its pair is invalidated.
                write_json(previous[-1].with_suffix(".invalidated.json"), {"at": now(), "reason": "paired initial-state rejection", "new_scene_ids": scene_ids})
            if len(selected) != 5 or (last and last["scene_ids"] == scene_ids):
                continue
            before = [r for r in valid if r["round"] <= int(number)]
            before_paired = [r for r in paired if r["round"] <= int(number)]
            value = {"plan": PLAN, "round": int(number), "model": model, "at": now(),
                     "scene_ids": scene_ids, "results": selected, "this_round": totals(selected)[model],
                     "model_cumulative": totals(before)[model], "paired_cumulative": totals(before_paired),
                     "paired_scenes": len(before_paired)//2,
                     "pairing_pending": any(len([r for r in before_paired if r["scene_id"] == sid]) != 2 for sid in scene_ids),
                     "compute_usd_upper": ledger["estimated_compute_usd_upper"],
                     "remaining_budget_after_reserve": 175-ledger["estimated_compute_usd_upper"],
                     "billing_verified": False, "imported_legacy": int(number) <= 4}
            revision = 1 + len([p for p in previous if not p.name.endswith(".invalidated.json")])
            path = report_dir / f"round-{int(number):03d}-{model}-v{revision:02d}.json"
            write_json(path, value)
            with events.open("a") as stream:
                stream.write(json.dumps({"report": path.name, "round": int(number), "model": model, "at": value["at"], "imported_legacy": value["imported_legacy"]})+"\n")
            print(json.dumps({"model_round_complete": str(path), "score": value["this_round"]}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--technical-checks", type=Path, required=True)
    p.add_argument("--compute-rate-upper", type=float, default=.9)
    p.add_argument("--compute-budget", type=float, default=175)
    args = p.parse_args(); root = args.output.resolve()
    checks = read(args.technical_checks)
    if checks.get("version") != VERSION or not all(checks.get(k) is True for k in ("restore_verified","death_verified","action_mapping_verified","event_scoring_verified")):
        raise RuntimeError("Technical checks do not match the frozen worker")
    protocol_sha = write_frozen(root / "protocol.json", protocol())
    plan = {"plan": PLAN, "worker_version": VERSION, "worker_protocol_sha256": protocol_sha,
            "target_per_task": TARGET, "tasks": list(TASKS), "models": list(MODELS),
            "report_unit": "one model completes one scene of each of five tasks",
            "seed_rule_unchanged": True, "action_repeat": 1, "max_steps": 300,
            "skip_policy": "exclude entire pair only on pre-policy initial-state validation failure; replace with next unused deterministic candidate",
            "compute_budget_usd": args.compute_budget, "other_reserve_usd": 15,
            "acceleration": "additional independent GPUs only"}
    write_frozen(root / "execution-plan-v2.json", plan)
    state_path = root / "round-state.json"
    state = read(state_path) or new_state()
    ledger_path = root / "cost_ledger.json"; ledger = read(ledger_path)
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    old_running = read(root / "RUNNING.json")
    if not ledger.get("v2_migration_reserve"):
        # Covers all uncheckpointed recovery work between batch 1 and the explicit pause.
        ledger["compute_seconds"] += 7200
        ledger["v2_migration_reserve"] = {"seconds_upper": 7200, "reason": "conservative allowance for uncheckpointed failure/recovery/idle time before v2; not a billed charge"}
    accounted = sum(s.get("accounted_seconds",0) for s in ledger["sessions"] if s.get("boot_id") == boot_id)
    session = {"started": now(), "boot_id": boot_id, "accounted_seconds": max(0, uptime-accounted)}
    ledger["compute_seconds"] += session["accounted_seconds"]
    ledger["sessions"].append(session)
    if old_running and old_running.get("plan") == PLAN and old_running.get("boot_id") != boot_id:
        reserves = ledger.setdefault("interruption_reserves", [])
        if old_running["at"] not in [r["run_started"] for r in reserves]:
            ledger["compute_seconds"] += 6500
            reserves.append({"run_started": old_running["at"], "seconds_upper": 6500})
    last = time.monotonic()
    def checkpoint():
        nonlocal last
        tick = time.monotonic(); delta = tick-last; last = tick
        ledger["compute_seconds"] += delta; session["accounted_seconds"] += delta
        ledger["estimated_compute_usd_upper"] = ledger["compute_seconds"]/3600*args.compute_rate_upper
        ledger["updated_at"] = now(); write_json(ledger_path, ledger)
        write_json(state_path, state)
    current_round = 1
    try:
        for current_round in range(1, TARGET+1):
            rows = round_rows(state, current_round); checkpoint()
            task_offset = 0
            while task_offset < len(TASKS):
                row = rows[task_offset]; rejected = False
                case = root / "manifest" / (row["scene_id"]+".json")
                write_frozen(case, row)
                for model in row["model_order"]:
                    checkpoint()
                    if completed(root, row, model):
                        continue
                    target = root / "episodes" / row["scene_id"] / model
                    reason = initial_state_failure(target)
                    if reason:
                        exclude_and_replace(state, current_round, row["task"], {"model": model, "errors": reason})
                        checkpoint(); publish(root,state,ledger,current_round); rejected = True; break
                    if (target / "summary.json").exists():
                        raise RuntimeError("Non-scene infrastructure error requires review: " + str(target))
                    if target.exists():
                        if not old_running or old_running.get("boot_id") == boot_id:
                            raise RuntimeError("Uncommitted worker not from an observed reboot: " + str(target))
                        destination = root / "interrupted" / row["scene_id"] / model / (boot_id+"-"+str(time.time_ns()))
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        target.rename(destination)
                        write_json(destination / "interruption.json", {"previous_run": old_running, "same_seeds_retained": True})
                    if ledger["estimated_compute_usd_upper"] + 6500/3600*args.compute_rate_upper > args.compute_budget:
                        write_json(root / "BUDGET_STOP.json", {"at": now(), "ledger": ledger}); return 3
                    if shutil.disk_usage(root).free < 8*1024**3:
                        raise RuntimeError("Less than 8 GiB free; archive before continuing")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_json(root / "RUNNING.json", {"plan": PLAN, "at": now(), "boot_id": boot_id,
                        "round": current_round, "scene": row["scene_id"], "model": model,
                        "protocol_sha256": protocol_sha, "cost": ledger["estimated_compute_usd_upper"]})
                    result = subprocess.run([sys.executable,"-u","-m","experiments.effect_control.replication.mcu_subset",
                        "--scene-file",str(case),"--scene-dir",str(root/"scenes"/row["scene_id"]),
                        "--model",model,"--output",str(target)], timeout=6500)
                    checkpoint()
                    if result.returncode:
                        reason = initial_state_failure(target)
                        if not reason:
                            raise RuntimeError("Worker failed outside scene validation: " + str(target))
                        exclude_and_replace(state,current_round,row["task"],{"model":model,"errors":reason})
                        checkpoint(); rejected=True
                    publish(root,state,ledger,current_round)
                    if rejected: break
                if not rejected: task_offset += 1
            checkpoint(); publish(root,state,ledger,current_round)
        final = publish(root,state,ledger,current_round)
        if final["paired_scenes"] != 250 or final["model_executions"] != 500:
            raise RuntimeError("Final valid paired sample size is wrong")
        write_json(root/"ALL_COMPLETE.json",{"at":now(),"plan":PLAN,"paired_scenes":250,"model_executions":500})
        return 0
    except Exception as exc:
        write_json(root/"NEEDS_REVIEW.json",{"at":now(),"plan":PLAN,"error":repr(exc)}); raise
    finally:
        checkpoint(); publish(root,state,ledger,current_round)


if __name__ == "__main__":
    raise SystemExit(main())
