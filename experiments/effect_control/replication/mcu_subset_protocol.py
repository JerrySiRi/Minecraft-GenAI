"""Frozen MCU subset: deterministic batches and event-only scoring.

No simulator or model is imported here; manifests can be frozen before GPU use.
"""
import hashlib
import json
import math
from pathlib import Path
from ..tasks.evaluators import inventory_counts, item_counts, TelemetryError

VERSION = "mcu-simple5-event-v1-batch20"
MASTER_SEED = 20261126
TASKS = ("collect_wood", "collect_dirt", "hunt_pigs", "mine_iron_ore", "combat_spiders")
MODELS = ("steve", "jarvis")
MAX_STEPS = 300
SCENES_PER_BATCH = 20
PER_TASK_PER_BATCH = 4
TARGET_PER_TASK = 200
PILOT_BATCHES = 5
GPU_BUDGET_USD = 190.0
COLLECTION = {"collect_wood": "oak_log", "collect_dirt": "dirt", "mine_iron_ore": "iron_ore"}
KILLS = {"hunt_pigs": "pig", "combat_spiders": "spider"}
CONFIG_DIR = Path(__file__).with_name("mcu_tasks")


class DeathTracker:
    """Observe deaths even when the engine respawns between two observations."""
    def __init__(self, info):
        self.last = self.read(info)
        self.total = 0
        self.was_dead = float(info.get("health",20)) <= 0

    @staticmethod
    def read(info):
        custom=info.get("custom")
        if not isinstance(custom,dict): raise TelemetryError("Missing custom death telemetry")
        return int(custom.get("deaths",0))

    def update(self,info):
        current=self.read(info)
        if current<self.last: raise TelemetryError("Death counter regressed")
        added=current-self.last
        dead=float(info.get("health",20))<=0
        respawn=added>0 or (self.was_dead and not dead)
        self.total+=added;self.last=current;self.was_dead=dead
        return dead,respawn


def seed_for(*parts):
    text = ":".join(map(str, (MASTER_SEED, VERSION, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") & 0x7fffffff


def batch_manifest(batch_number):
    if not 1 <= batch_number <= TARGET_PER_TASK // PER_TASK_PER_BATCH:
        raise ValueError("batch_number must be in 1..50")
    scenes = []
    for offset in range(PER_TASK_PER_BATCH):
        index = (batch_number - 1) * PER_TASK_PER_BATCH + offset + 1
        for task_number, task in enumerate(TASKS):
            model_order = list(MODELS if (index + task_number) % 2 else reversed(MODELS))
            scenes.append({
                "scene_id": f"{task}-s{index:04d}", "task": task, "index": index,
                "batch": batch_number, "candidate_seed": seed_for("world", task, index, 0),
                "candidate_seed_rule": "seed_for('world', task, index, candidate_index)",
                "max_candidates": 32, "model_order": model_order,
                "policy_seeds": {m: seed_for("policy", task, index, m) for m in MODELS},
                "max_steps": MAX_STEPS,
            })
    assert len(scenes) == SCENES_PER_BATCH
    return scenes


def protocol():
    return {
        "version": VERSION, "master_seed": MASTER_SEED, "tasks": list(TASKS),
        "models": list(MODELS), "batch_unit": "20 paired task scenes, four per task",
        "scenes_per_batch": SCENES_PER_BATCH, "model_executions_per_batch": 40,
        "target_scenes_per_task": TARGET_PER_TASK, "pilot_batches": PILOT_BATCHES,
        "max_steps": MAX_STEPS, "action_repeat": 1, "early_stop_on_success": False,
        "scoring": {
            "primary": "project_event_success_rate; no VLM judge",
            "collection": "newly mined AND newly picked up AND inventory gain, excluding recycled supplies, >= 1",
            "combat": "player kill counter for target increases by >= 1",
            "partial": "mining, pickup, damage and kill deltas reported separately",
        },
        "budget": {"gcp_usd_max": GPU_BUDGET_USD, "external_judge_usd_max": 0},
        "mcu_revision": "9321ac9e4d1f4b23e1f444b65567ababcf79985c",
        "task_sha256": {t: hashlib.sha256((CONFIG_DIR / (t+".yaml")).read_bytes()).hexdigest() for t in TASKS},
        "advance_after_each_batch": "continue automatically after technical validation within budget",
        "scene_selection": "environment preconditions only; never model success",
        "world_seed_rule": "SHA256(':'.join(master_seed, version, 'world', task, index, candidate)); first four bytes big-endian & 0x7fffffff",
        "model_order": "alternate per scene and task; both models finish a scene before next scene",
    }


def write_frozen(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != data:
        raise RuntimeError("Refusing to change frozen manifest: " + str(path))
    path.write_text(data, encoding="utf-8")
    return hashlib.sha256(data.encode()).hexdigest()


class EventScorer:
    """Counters are diagnostic ground truth; initial supplies never score."""
    def __init__(self, task, info):
        if task not in TASKS:
            raise ValueError(task)
        self.task = task
        self.target = COLLECTION.get(task) or KILLS[task]
        self.base = self.read(info)
        self.previous = dict(self.base)
        self.first_progress = None
        self.first_success = None
        self.max_count = 0
        self.death_resets = []
        self.offset = {k: 0 for k in self.base if k != "inventory"}

    def read(self, info):
        mined = item_counts(info.get("mine_block"))
        pickup = item_counts(info.get("pickup"))
        used = item_counts(info.get("use_item"))
        killed = item_counts(info.get("kill_entity"))
        inventory = inventory_counts(info.get("inventory"))
        if self.task in COLLECTION:
            m = mined.get(self.target, 0)
            if self.target == "dirt":
                m += mined.get("grass_block", 0)
            return {"mined": m, "pickup": pickup.get(self.target, 0),
                    "placed": used.get(self.target, 0), "inventory": inventory.get(self.target, 0)}
        drops = ("porkchop", "cooked_porkchop") if self.target == "pig" else ("string", "spider_eye")
        return {"killed": killed.get(self.target, 0),
                "pickup": sum(pickup.get(k, 0) for k in drops)}

    def update(self, info, step, *, respawn=False):
        raw = self.read(info)
        current = dict(raw)
        for key in self.offset:
            value = raw[key] + self.offset[key]
            if value < self.previous[key]:
                if not respawn:
                    raise TelemetryError("Cumulative counter regressed outside verified respawn: " + key)
                self.offset[key] += self.previous[key] - value
                value = raw[key] + self.offset[key]
                self.death_resets.append({"step": step, "counter": key})
            current[key] = value
        delta = {key: current[key] - self.base[key] for key in current}
        if self.task in COLLECTION:
            count = max(0, min(delta["mined"]-delta["placed"],
                               delta["pickup"]-delta["placed"], delta["inventory"]))
            progress = delta["mined"] > delta["placed"]
        else:
            count = delta["killed"]
            progress = count > 0
        self.max_count = max(self.max_count, count)
        if progress and self.first_progress is None:
            self.first_progress = step
        if count >= 1 and self.first_success is None:
            self.first_success = step
        self.previous = current
        return {"success": self.first_success is not None, "current_count": count,
                "max_count": self.max_count, "delta": delta,
                "first_success_step": self.first_success,
                "first_progress_step": self.first_progress}


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0, center-half), min(1, center+half)]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sha = write_frozen(args.output / "protocol.json", protocol())
    all_scenes = [s for b in range(1, 51) for s in batch_manifest(b)]
    if len({s["candidate_seed"] for s in all_scenes}) != len(all_scenes):
        raise RuntimeError("Seed collision; fix protocol before running")
    for b in range(1, 51):
        write_frozen(args.output / f"batch-{b:03d}.json", batch_manifest(b))
    print(json.dumps({"version": VERSION, "batches": 50, "scenes": len(all_scenes),
                      "batch_size": 20, "protocol_sha256": sha}))
