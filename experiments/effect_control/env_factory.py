"""Lazy MineStudio integration for explicitly labelled development arenas."""

from math import floor, isfinite
from itertools import product
from .tasks.definitions import TaskSpec, initial_target_blocks, initialization_commands
from .tasks.evaluators import Telemetry, TelemetryError, inventory_counts, item_counts

VOXEL_BOUNDS = (-7, 7, -7, 7, -7, 7)  # Half-open bounds, relative to floored player position.
SETTLE_STEPS = 240  # Let command errors and item-name overlays fade before policy step zero.
ENGINE_SHA256 = "ec966a21a7bfc82ce56c4980649dc351254d4bb4d69ab08f5f836f1aa02afe30"


def read_telemetry(info: dict, *, require_blocks=False) -> Telemetry:
    blocks = {}
    if require_blocks:
        if not isinstance(info.get("voxels"), list):
            raise TelemetryError("Missing voxel observations")
        if info.get("effect_control_voxel_bounds") != list(VOXEL_BOUNDS):
            raise TelemetryError("Missing verified voxel query coverage")
        position = info.get("player_pos", {})
        if any(k not in position or not isfinite(float(position[k])) for k in ("x", "y", "z")):
            raise TelemetryError("Missing voxel query origin")
        origin = tuple(floor(float(position[k])) for k in ("x", "y", "z"))
        ranges = [range(VOXEL_BOUNDS[i], VOXEL_BOUNDS[i + 1]) for i in (0, 2, 4)]
        # The checked engine returns non-air cells only. An absent response remains an error;
        # omitted cells inside a fresh, known query are air in this verified engine protocol.
        blocks = {tuple(o + d for o, d in zip(origin, delta)): "air" for delta in product(*ranges)}
        seen = set()
        for voxel in info["voxels"]:
            if not isinstance(voxel, dict) or not {"x", "y", "z", "type"} <= voxel.keys():
                raise TelemetryError("Unrecognized voxel schema")
            coordinates = []
            for name in ("x", "y", "z"):
                value = float(voxel[name])
                if not isfinite(value) or not value.is_integer():
                    raise TelemetryError("Voxel offsets must be integral")
                coordinates.append(int(value))
            delta = tuple(coordinates)
            if any(d not in r for d, r in zip(delta, ranges)):
                raise TelemetryError("Voxel outside requested bounds")
            if delta in seen:
                raise TelemetryError("Duplicate voxel coordinates")
            seen.add(delta)
            world_position = tuple(o + d for o, d in zip(origin, delta))
            blocks[world_position] = str(voxel["type"]).removeprefix("minecraft:")
    return Telemetry(item_counts(info.get("mine_block")), item_counts(info.get("pickup")),
                     item_counts(info.get("use_item")), inventory_counts(info.get("inventory")), blocks)


def make_env(task: TaskSpec, seed: int):
    """Imports GPU/game dependencies only when the real backend is requested."""
    import sys
    if sys.platform != "linux":
        raise RuntimeError("Run the Minecraft backend in the dedicated Linux environment")
    from .runtime import prepare_runtime
    runtime = prepare_runtime()
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import MinecraftCallback
    from minestudio.utils import get_mine_studio_dir
    from pathlib import Path
    import hashlib
    jar = Path(get_mine_studio_dir()) / "engine/build/libs/mcprec-6.13.jar"
    if not jar.exists():
        raise RuntimeError("Install the engine first with: python -m minestudio.simulator.entry -y")
    digest = hashlib.sha256()
    with jar.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ENGINE_SHA256:
        raise RuntimeError("Engine hash changed; revalidate voxel semantics before running this protocol")

    class ProjectCallback(MinecraftCallback):
        def before_reset(self, sim, reset_flag):
            sim.info = {}
            sim.env.seed(seed)
            return True

        def after_reset(self, sim, obs, info):
            # World edits fail outside loaded chunks. Relocate without gravity first.
            x, _, z = task.spawn_xyz
            for command in ("/gamerule sendCommandFeedback false", "/gamemode spectator @p", f"/tp @p {x} 110 {z}",
                            "/forceload add -6 -6 6 6"):
                _, _, done, _ = sim.env.execute_cmd(command)
                if done:
                    raise RuntimeError("Environment terminated while loading the arena")
            for _ in range(20):
                _, _, done, _ = sim.env.step(sim.env.action_space.no_op())
                if done:
                    raise RuntimeError("Environment terminated while loading arena chunks")
            for command in initialization_commands(task):
                raw_obs, _, done, raw_info = sim.env.execute_cmd(command)
                if done:
                    raise RuntimeError("Environment terminated during initialization")
            # Setup and settling precede the task budget. Request a fresh snapshot.
            for _ in range(SETTLE_STEPS):
                action = sim.env.action_space.no_op()
                action["voxels"] = list(VOXEL_BOUNDS)
                raw_obs, _, done, raw_info = sim.env.step(action)
                if done:
                    raise RuntimeError("Environment terminated while settling")
            sim.info = {}
            obs, info = sim._wrap_obs_info(raw_obs, raw_info)
            info["effect_control_voxel_bounds"] = list(VOXEL_BOUNDS)
            pos = info.get("player_pos", {})
            expected = {**dict(zip(("x", "y", "z"), task.spawn_xyz)), "pitch": task.pitch, "yaw": 0}
            if any(k not in pos or not isfinite(float(pos[k])) or
                   abs(float(pos[k]) - v) > 0.15 for k, v in expected.items()):
                raise RuntimeError(f"Spawn verification failed: {pos}")
            telemetry = read_telemetry(info, require_blocks=True)
            if any(telemetry.blocks.get(p) != block for p, block in initial_target_blocks(task).items()):
                observed = {str(p): telemetry.blocks.get(p) for p in initial_target_blocks(task)}
                sample = list(telemetry.blocks.items())[:2]
                raise TelemetryError(f"Initial target verification failed: {observed}; voxel sample: {sample}")
            if task.item and telemetry.inventory.get(task.item, 0) != 0:
                raise TelemetryError("Collection arena starts with unexpected target inventory")
            return obs, info

        def before_step(self, sim, action):
            # Upstream merges info across steps; avoid treating a stale voxel list as fresh.
            sim.info = {}
            action["voxels"] = list(VOXEL_BOUNDS)
            return action

        def after_step(self, sim, obs, reward, terminated, truncated, info):
            info["effect_control_voxel_bounds"] = list(VOXEL_BOUNDS)
            return obs, reward, terminated, truncated, info

    env = MinecraftSim(action_type="env", obs_size=(448, 252), seed=seed,
                       callbacks=[ProjectCallback()])
    env.effect_control_runtime = runtime
    return env
