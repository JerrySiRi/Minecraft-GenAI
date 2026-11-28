"""Execute twenty paired scenes per batch and checkpoint reports after every scene."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from .mcu_subset_protocol import VERSION, TASKS, MODELS, batch_manifest, protocol, write_frozen, wilson

def now():
    return datetime.now(timezone.utc).isoformat()

def write_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)

def gather(root):
    results=[]
    for p in sorted((root/"episodes").glob("*/*/summary.json")):
        data=json.loads(p.read_text())
        if data["status"]=="completed":
            result=data["attempts"][data["selected_attempt"]]["worker_result"]
            if result.get("version")!=VERSION: raise RuntimeError("Mixed result protocol versions")
            result={**result,"launcher_elapsed_seconds":sum(a["elapsed_seconds"] for a in data["attempts"])}
            results.append(result)
    return results

def report(root,results,batch=None):
    table=[]
    for task in TASKS:
        row={"task":task}
        for model in MODELS:
            rows=[r for r in results if r["model"]==model and r["task_id"]==task]
            n=len(rows);successes=sum(r["success"] for r in rows)
            row[model]={"n":n,"successes":successes,"success_rate":successes/n if n else None,
                        "wilson95":wilson(successes,n),"mean_max_count":sum(r["score"]["max_count"] for r in rows)/n if n else None}
        paired={}
        for r in results:
            if r["task_id"]==task: paired.setdefault(r["scene_id"],{})[r["model"]]=r["success"]
        pairs=[v for v in paired.values() if set(v)==set(MODELS)]
        row["paired_n"]=len(pairs)
        row["both_succeed"]=sum(p["steve"] and p["jarvis"] for p in pairs)
        row["steve_only"]=sum(p["steve"] and not p["jarvis"] for p in pairs)
        row["jarvis_only"]=sum(p["jarvis"] and not p["steve"] for p in pairs)
        table.append(row)
    result={"version":VERSION,"updated_at":now(),"current_batch":batch,
            "model_executions":len(results),"paired_scenes":sum(r["paired_n"] for r in table),
            "tasks":table,"external_judge_used":False}
    write_json(root/"report.json",result)
    write_json(root/"results.json",results)
    lines=["# MCU 分批事件评测进度","",
           "协议："+VERSION+"；每批 20 个场景，五任务各 4 个，两模型配对。","",
           f"已完成配对场景：{result['paired_scenes']}；当前批次：{batch}。","",
           "| 任务 | STEVE-1 成功 / 有效 | Jarvis 成功 / 有效 | 完成配对 |",
           "| --- | ---: | ---: | ---: |"]
    for r in table:
        a,b=r["steve"],r["jarvis"]
        lines.append(f"| {r['task']} | {a['successes']} / {a['n']} | {b['successes']} / {b['n']} | {r['paired_n']} |")
    lines+=["","这些是项目事件判据，不是 MCU AutoEval 分数。未完成与基础设施异常不计作模型失败。","",
            "更新时间："+result["updated_at"]]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--through-batch",type=int,default=50)
    parser.add_argument("--compute-rate-upper",type=float,default=1.0)
    parser.add_argument("--compute-budget",type=float,default=175.0)
    parser.add_argument("--technical-checks",type=Path,required=True)
    args=parser.parse_args()
    checks=json.loads(args.technical_checks.read_text())
    if not all(checks.get(k) is True for k in ("restore_verified","death_verified","action_mapping_verified","event_scoring_verified")):
        raise RuntimeError("Technical validation must pass before scored experiments")
    if checks.get("version")!=VERSION: raise RuntimeError("Wrong technical check protocol")
    if not 1<=args.through_batch<=50: raise ValueError("through_batch")
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    for name in ("episodes","scenes","manifest","batches"):
        (root/name).mkdir(exist_ok=True)
    protocol_sha=write_frozen(root/"protocol.json",protocol())
    for batch in range(1,51):
        write_frozen(root/"manifest"/f"batch-{batch:03d}.json",batch_manifest(batch))
    ledger_path=root/"cost_ledger.json"
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {
        "compute_seconds":0,"sessions":[],"compute_rate_upper":args.compute_rate_upper,
        "compute_budget":args.compute_budget,"additional_cloud_reserve_usd":15.0,"external_judge_usd":0}
    # Include VM boot/idle preparation before this first invocation.
    uptime=float(Path("/proc/uptime").read_text().split()[0])
    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    running_path=root/"RUNNING.json"
    prior_running=json.loads(running_path.read_text()) if running_path.exists() else None
    if prior_running and prior_running.get("boot_id")!=boot_id:
        # A preemption may lose the last cost checkpoint. Reserve the full
        # bounded worker timeout for that uncheckpointed interval.
        old_key=prior_running.get("at")
        charged=ledger.setdefault("interruption_reserves",[])
        if old_key not in [r["run_started"] for r in charged]:
            ledger["compute_seconds"]+=6500
            charged.append({"run_started":old_key,"seconds_upper":6500})
    prior_in_boot=sum(s.get("accounted_seconds",0) for s in ledger["sessions"] if s.get("boot_id")==boot_id)
    unaccounted_boot=max(0,uptime-prior_in_boot)
    session={"started":now(),"boot_id":boot_id,"accounted_seconds":unaccounted_boot}
    ledger["compute_seconds"]+=unaccounted_boot
    ledger["sessions"].append(session)
    last=time.monotonic()
    def checkpoint():
        nonlocal last
        current=time.monotonic();delta=current-last;last=current
        ledger["compute_seconds"]+=delta
        session["accounted_seconds"]+=delta
        ledger["estimated_compute_usd_upper"]=ledger["compute_seconds"]/3600*args.compute_rate_upper
        ledger["updated_at"]=now()
        write_json(ledger_path,ledger)
    try:
        results=gather(root)
        for batch in range(1,args.through_batch+1):
            rows=batch_manifest(batch)
            complete=root/"batches"/f"batch-{batch:03d}.complete.json"
            if complete.exists(): continue
            for row in rows:
                checkpoint()
                if ledger["estimated_compute_usd_upper"]+4.0*args.compute_rate_upper>args.compute_budget:
                    write_json(root/"BUDGET_STOP.json",{"at":now(),"ledger":ledger,"next_scene":row["scene_id"]})
                    return 3
                if shutil.disk_usage(root).free<8*1024**3:
                    raise RuntimeError("Less than 8 GiB disk free; archive results before continuing")
                case_path=root/"manifest"/(row["scene_id"]+".json")
                write_frozen(case_path,row)
                for model in row["model_order"]:
                    target=root/"episodes"/row["scene_id"]/model
                    summary=target/"summary.json"
                    if summary.exists():
                        old=json.loads(summary.read_text())
                        if old["status"]=="completed": continue
                        raise RuntimeError("Prior failed attempt requires reviewed recovery: "+str(target))
                    if target.exists():
                        if not prior_running or prior_running.get("boot_id")==boot_id:
                            raise RuntimeError("Uncommitted worker directory requires review: "+str(target))
                        interrupted=root/"interrupted"/row["scene_id"]/model
                        interrupted.mkdir(parents=True,exist_ok=True)
                        destination=interrupted/(prior_running.get("boot_id") or "unknown")
                        target.rename(destination)
                        write_json(destination/"interruption.json",{"reason":"VM reboot before summary commit",
                            "previous_run":prior_running,"same_scene_and_policy_seed_retained":True})
                    target.parent.mkdir(exist_ok=True)
                    write_json(root/"RUNNING.json",{"at":now(),"boot_id":boot_id,"batch":batch,"scene":row["scene_id"],
                        "model":model,"protocol_sha256":protocol_sha,"cost":ledger["estimated_compute_usd_upper"]})
                    print(json.dumps({"batch":batch,"scene":row["scene_id"],"model":model,"started":now()}),flush=True)
                    subprocess.run([sys.executable,"-u","-m","experiments.effect_control.replication.mcu_subset",
                        "--scene-file",str(case_path),"--scene-dir",str(root/"scenes"/row["scene_id"]),
                        "--model",model,"--output",str(target)],check=True,timeout=6500)
                    checkpoint()
                results=gather(root)
                report(root,results,batch)
            selected=[r for r in results if r["batch"]==batch]
            counts=Counter(r["scene_id"] for r in selected)
            if len(counts)!=20 or any(n!=2 for n in counts.values()):
                raise RuntimeError("Incomplete paired batch")
            write_json(complete,{"batch":batch,"paired_scenes":20,"finished_at":now(),
                "compute_usd_upper":ledger["estimated_compute_usd_upper"]})
            print(json.dumps({"batch_complete":batch,"paired_scenes":20,"at":now()}),flush=True)
        write_json(root/"ALL_COMPLETE.json",{"at":now(),"through_batch":args.through_batch})
        return 0
    except Exception as exc:
        write_json(root/"NEEDS_REVIEW.json",{"at":now(),"error":repr(exc)})
        raise
    finally:
        checkpoint()
        report(root,gather(root),batch if 'batch' in locals() else None)

if __name__=="__main__":
    raise SystemExit(main())
