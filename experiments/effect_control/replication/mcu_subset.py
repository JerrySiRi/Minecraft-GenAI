"""Paired MCU subset worker; fixed public weights, validated snapshots, event scores."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from .mcu_subset_protocol import VERSION, TASKS, MAX_STEPS, CONFIG_DIR, seed_for, EventScorer, DeathTracker
from .mcu_pilot import ENGINE_SHA, MCU_REVISION, SteveNative, execute_command, snapshot, utc_now, verify_spider_presence
from .mcu_subset_scene import choose_origin, query, validate_initial, save_world, restore_world, fingerprint, compare_initial, task_commands


def atomic_json(path, value):
    from ..evaluation.runner import json_value
    path=Path(path)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(json_value(value),indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def restart_environment(env):
    """The synchronous engine leaks worlds on repeated loads; use a fresh JVM."""
    spec=env.env.task
    env.close()
    env.env=spec.make()
    env.already_reset=False
    env.info={}


def initialize_restored_scene(env,archive,world_seed,task,config,recorder,origin=None):
    info=restore_world(env,archive,world_seed)
    execute_command(env,"/gamerule sendCommandFeedback false")
    for _ in range(220):
        env.info={};_,_,done,_,info=env.step(env.noop_action())
        if done: raise RuntimeError("Base world ended during initial synchronization")
    info=query(env,large=True)
    if origin is None: origin=choose_origin(info,task)
    if origin is None: return info,None
    x,y,z=origin["position"]
    execute_command(env,f"/tp @s {x} {y} {z} {origin['yaw']} {origin['pitch']}")
    for command in task_commands(config): execute_command(env,command)
    for _ in range(20):
        env.info={};_,_,done,_,info=env.step(env.noop_action())
        if done: raise RuntimeError("World ended during task initialization")
    if task=="combat_spiders": verify_spider_presence(env,recorder)
    info=query(env)
    recorder.write_json("setup_commands.json",{"commands":task_commands(config),
        "target_ai_disabled_during_setup_only":True,"base_world_seed":world_seed})
    return info,origin


def release_targets(env,task,recorder):
    from ..tasks.evaluators import inventory_counts
    expected=2 if task=="hunt_pigs" else 1
    execute_command(env,'/execute as @e[tag=mcu_subset_target] run data merge entity @s {NoAI:0b}')
    # Minecraft omits NoAI from serialized NBT when it is false; absence is
    # therefore active AI too. Test the absence of NoAI:1b, not presence of 0b.
    execute_command(env,'/execute as @e[tag=mcu_subset_target] unless entity @s[nbt={NoAI:1b}] run give @p minecraft:barrier 1')
    for _ in range(5):
        env.info={};_,_,done,_,info=env.step(env.noop_action())
        if done: raise RuntimeError("Environment ended during target AI verification")
    observed=inventory_counts(info.get("inventory")).get("barrier",0)
    execute_command(env,'/clear @s minecraft:barrier')
    for _ in range(5):
        env.info={};_,_,done,_,info=env.step(env.noop_action())
        if done: raise RuntimeError("Environment ended removing target check marker")
    if observed!=expected or inventory_counts(info.get("inventory")).get("barrier",0):
        raise RuntimeError(f"Target AI release check failed: {observed}, expected {expected}")
    recorder.write_json("target_ai_release.json",{"released_before_policy":True,
        "expected_active_targets":expected,"observed_active_targets":observed,"temporary_marker_removed":True})
    return query(env)


def select_and_restore(env,row,scene_dir,config,recorder):
    if env.already_reset: restart_environment(env)
    scene_dir.mkdir(parents=True,exist_ok=True)
    path=scene_dir/"scene.json"
    archive=scene_dir/"base-world.zip"
    if path.exists():
        scene=json.loads(path.read_text())
        if scene["task_sha256"]!=hashlib.sha256((CONFIG_DIR/(row["task"]+".yaml")).read_bytes()).hexdigest():
            raise RuntimeError("Frozen scene task configuration changed")
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=scene["archive"]["sha256"]:
            raise RuntimeError("Frozen world archive hash mismatch")
        info,_=initialize_restored_scene(env,archive,scene["world_seed"],row["task"],config,recorder,scene["origin"])
    else:
        rejects=[]
        if (scene_dir/"rejected.json").exists():
            rejects=json.loads((scene_dir/"rejected.json").read_text())
        for candidate in range(row["max_candidates"]):
            if candidate: restart_environment(env)
            world_seed=seed_for("world",row["task"],row["index"],candidate)
            env.env.task.load_filename=None
            env.env.seed(world_seed)
            env.info={}
            env.reset()
            archive_meta=save_world(env,archive)
            info,origin=initialize_restored_scene(env,archive,world_seed,row["task"],config,recorder)
            if origin is None:
                rejects.append({"candidate":candidate,"seed":world_seed,"reason":"no_safe_reachable_origin_within_radius8"})
                atomic_json(scene_dir/"rejected.json",rejects)
                continue
            valid=validate_initial(row["task"],info)
            if not valid["valid"]:
                rejects.append({"candidate":candidate,"seed":world_seed,"reason":valid["errors"]})
                atomic_json(scene_dir/"rejected.json",rejects)
                continue
            scene={"version":VERSION,"scene_id":row["scene_id"],"task":row["task"],
                   "world_seed":world_seed,"candidate":candidate,"origin":origin,
                   "archive":archive_meta,"task_sha256":hashlib.sha256((CONFIG_DIR/(row["task"]+".yaml")).read_bytes()).hexdigest(),
                   "reference_initial":fingerprint(info),"validation":valid,"rejected_candidates":rejects,
                   "created_at":utc_now()}
            atomic_json(path,scene)
            break
        else:
            raise RuntimeError("No valid scene within fixed 32-candidate budget")
    actual=fingerprint(info)
    match=compare_initial(scene["reference_initial"],actual,row["task"])
    recorder.write_json("scene_match.json",{"scene_id":row["scene_id"],"actual":actual,**match})
    if not match["matched"]:
        raise RuntimeError("Paired scene initial state mismatch: "+str(match))
    valid=validate_initial(row["task"],info)
    if not valid["valid"]: raise RuntimeError("Final preflight failed: "+str(valid))
    if row["task"] in {"hunt_pigs","combat_spiders"}:
        info=release_targets(env,row["task"],recorder)
    return info,scene


def run_worker(args):
    import cv2
    import numpy as np
    import torch
    import yaml
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import CameraConfig
    from ..evaluation.runner import EpisodeRecorder,source_metadata
    from ..runtime import prepare_runtime,runtime_root
    started=time.monotonic()
    row=json.loads(args.scene_file.read_text())
    using_gamescaling=args.model in ("gamescaling","gamescaling-base")
    seed=(seed_for("policy",row["task"],row["index"],"gamescaling")
          if using_gamescaling else row["policy_seeds"][args.model])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2)
    config=yaml.safe_load((CONFIG_DIR/(row["task"]+".yaml")).read_text())
    instruction=config["text"].strip()
    if using_gamescaling:
        from mcu_gamescaling import GameScalingPolicy
        policy=GameScalingPolicy(row["task"],instruction,tuned=args.model=="gamescaling")
        camera=CameraConfig()
    elif args.model=="steve":
        policy=SteveNative(seed,instruction,cond_scale=4.0)
        camera=CameraConfig()
    else:
        from .local_jarvis import LocalPolicy
        temperature=.9 if row["task"] in {"hunt_pigs","combat_spiders"} else .6
        policy=LocalPolicy(SimpleNamespace(variant="native",precision="fp16",temperature=temperature,seed=seed))
        policy.use_proposals=False
        devices={str(v) for v in policy.model.hf_device_map.values()}
        if devices-{"0","cuda:0"}: raise RuntimeError("Unexpected Jarvis offload: "+str(devices))
        camera=CameraConfig(camera_binsize=1,camera_mu=20)
    prepare_runtime()
    if hashlib.sha256((runtime_root()/"engine/build/libs/mcprec-6.13.jar").read_bytes()).hexdigest()!=ENGINE_SHA:
        raise RuntimeError("Simulator engine version changed")
    recorder=EpisodeRecorder(args.output)
    recorder.write_json("metadata.json",{"version":VERSION,"scene":row,"model":args.model,
        "policy":policy.metadata,"instruction":instruction,"max_steps":MAX_STEPS,
        "event_scoring":True,"official_autoeval":False,"mcu_revision":MCU_REVISION,
        "engine_sha256":ENGINE_SHA,"camera":camera.__dict__,"started_at":utc_now(),**source_metadata()})
    env=MinecraftSim(action_type="env",seed=row["candidate_seed"],obs_size=(128,128),
                     render_size=(640,360),camera_config=camera)
    video=None
    try:
        info,scene=select_and_restore(env,row,args.scene_dir,config,recorder)
        scorer=EventScorer(row["task"],info)
        recorder.write_json("initial_telemetry.json",snapshot(info))
        recorder.write_json("scene.json",scene)
        recorder.frame(0,info["pov"])
        video=cv2.VideoWriter(str(args.output/"trajectory.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),20.0,(640,360))
        if not video.isOpened(): raise RuntimeError("Video encoder unavailable")
        # Initialization should not consume the stochastic policy stream.
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        latencies=[];buttons=Counter();invalid=0;death_tracker=DeathTracker(info);was_dead=False;last_done=False
        score=scorer.update(info,0)
        for step in range(1,MAX_STEPS+1):
            tick=time.monotonic()
            if using_gamescaling:
                action,trace=policy.tick_action(step-1,info["pov"])
                invalid+=int(trace.get("valid") is False)
            elif args.model=="steve":
                action,trace=policy.action(info["pov"],env)
            else:
                action,trace=policy.native_action(info["pov"],instruction,None)
                codec=policy.codec.codec
                checked=env.agent_action_to_env_action(codec.decode(trace["token_ids"])[0])
                if action.keys()!=checked.keys() or any(not np.array_equal(action[k],checked[k]) for k in action):
                    raise RuntimeError("Action mapping disagrees with public decoder")
                trace["valid_action_delimiters"]=codec.act_beg_id in trace["token_ids"] and codec.act_end_id in trace["token_ids"]
                invalid+=int(not trace["valid_action_delimiters"])
            latency=time.monotonic()-tick
            latencies.append(latency)
            buttons.update(k for k,v in action.items() if k!="camera" and np.any(v))
            if was_dead or last_done:
                # The engine retains its world and can auto-respawn; clear only Python's terminal latch.
                env.env.done=False
                env.env.has_finished={name:False for name in env.env.task.agent_names}
            env.info={}
            _,_,done,_,info=env.step(action)
            if "error" in info: raise RuntimeError("Simulator transport error: "+str(info["error"]))
            dead,respawn=death_tracker.update(info)
            if using_gamescaling and (respawn or (dead and not was_dead)):
                policy.reset_history()
            if done and not (dead or respawn): raise RuntimeError("Unexpected non-death environment termination")
            score=scorer.update(info,step,respawn=respawn)
            was_dead=dead;last_done=done
            video.write(cv2.cvtColor(info["pov"],cv2.COLOR_RGB2BGR))
            recorder.append("decisions.jsonl",{"step":step,"action":action,"inference_seconds":latency,**trace})
            recorder.append("telemetry.jsonl",{"step":step,"info":snapshot(info),"score":score,"dead":dead})
            if step%25==0 or dead or step==scorer.first_success:
                recorder.frame(step,info["pov"])
            if step%50==0:
                print(json.dumps({"scene":row["scene_id"],"model":args.model,"step":step,"score":score,"seconds":time.monotonic()-started}),flush=True)
        video.release();video=None
        recorder.frame(MAX_STEPS,info["pov"])
        result={"status":"completed","success":bool(score["success"]),"version":VERSION,
                "model":args.model,"task_id":row["task"],"scene_id":row["scene_id"],"batch":row["batch"],
                "world_seed":scene["world_seed"],"policy_seed":seed,"steps":MAX_STEPS,"score":score,
                "deaths":death_tracker.total,"counter_resets":scorer.death_resets,"button_counts":dict(buttons),
                "invalid_generations":invalid,"mean_inference_seconds":float(np.mean(latencies)),
                "p95_inference_seconds":float(np.percentile(latencies,95)),
                "gpu_peak_allocated_bytes":policy.peak_gpu_bytes if using_gamescaling else torch.cuda.max_memory_allocated(),
                "elapsed_seconds":time.monotonic()-started,"finished_at":utc_now()}
        recorder.write_json("result.json",result)
        print(json.dumps(result),flush=True)
    finally:
        if video is not None: video.release()
        env.close()
        if using_gamescaling: policy.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-file",type=Path,required=True)
    parser.add_argument("--scene-dir",type=Path,required=True)
    parser.add_argument("--model",choices=("steve","jarvis","gamescaling","gamescaling-base"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--worker",action="store_true")
    args=parser.parse_args()
    if args.worker:
        run_worker(args);return 0
    from ..launch import supervise,isolated_environment
    from ..runtime import runtime_root
    assets=runtime_root()
    def command(directory):
        return [sys.executable,"-u","-m",__spec__.name,"--worker","--scene-file",str(args.scene_file),
                "--scene-dir",str(args.scene_dir),"--model",args.model,"--output",str(directory)]
    summary=supervise(command,args.output,max_attempts=2,startup_timeout=1200,episode_timeout=1800,
                      environment_factory=lambda directory:isolated_environment(directory,assets))
    return int(summary["status"]!="completed")

if __name__=="__main__":
    raise SystemExit(main())
