"""Initial-state validation and official-engine world snapshot reuse."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import zipfile

from ..tasks.evaluators import inventory_counts
from .mcu_subset_protocol import COLLECTION, CONFIG_DIR

AIR = {"air", "cave_air", "void_air", "grass", "tall_grass", "fern", "large_fern",
       "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "snow"}
SUPPORT = {"grass_block", "dirt", "coarse_dirt", "podzol", "stone", "andesite", "diorite",
           "granite", "sand", "red_sand", "gravel", "sandstone", "red_sandstone", "snow_block",
           "clay", "terracotta", "mycelium", "mossy_cobblestone", "cobblestone"}
TOOLS = {"collect_wood":"wooden_axe","collect_dirt":"wooden_shovel",
         "mine_iron_ore":"stone_pickaxe","hunt_pigs":"iron_sword","combat_spiders":"diamond_sword"}


def voxel_map(info):
    voxels=info.get("voxels")
    if not isinstance(voxels,list):
        raise RuntimeError("Missing voxel query")
    # The pinned engine emits NON-AIR voxels only. Missing cells inside the
    # requested box are air; cells outside that box remain unknown.
    x0,x1,y0,y1,z0,z1=info.get("_voxel_bounds",[-6,7,-3,12,-6,7])
    blocks={(x,y,z):"air" for x in range(x0,x1) for y in range(y0,y1) for z in range(z0,z1)}
    blocks.update({(int(v["x"]),int(v["y"]),int(v["z"])):v["type"].removeprefix("minecraft:") for v in voxels})
    return blocks


def walkable(blocks,p):
    x,y,z=p
    return (blocks.get((x,y-1,z)) in SUPPORT
            and blocks.get((x,y,z)) in AIR and blocks.get((x,y+1,z)) in AIR)


def reachable(blocks,origin,radius=6):
    seen={origin};todo=deque([origin])
    while todo:
        x,y,z=todo.popleft()
        for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
            for dy in (0,1,-1):
                q=(x+dx,y+dy,z+dz)
                if max(abs(q[0]-origin[0]),abs(q[2]-origin[2]))>radius: continue
                if abs(q[1]-origin[1])>3 or q in seen or not walkable(blocks,q): continue
                if dy==1 and blocks.get((x,y+2,z)) not in AIR: continue
                seen.add(q);todo.append(q);break
    return seen


def choose_origin(info,task):
    blocks=voxel_map(info)
    offsets=sorted(((x,y,z) for x in range(-8,9) for z in range(-8,9) for y in range(-4,5)),
                   key=lambda p:(p[0]*p[0]+p[2]*p[2],abs(p[1]),p[1],p[0],p[2]))
    for p in offsets:
        if not walkable(blocks,p): continue
        x,y,z=p
        if task=="hunt_pigs":
            if not all(walkable(blocks,(x+dx,y,z+dz)) for dx,dz in ((2,3),(-2,-3))): continue
        if task=="combat_spiders":
            if not all(walkable(blocks,(x+dx,y,z+dz)) for dx,dz in ((3,0),(2,0),(4,0),(3,1),(3,-1))): continue
        local=reachable(blocks,p)
        if len(local)<4: continue
        if task=="collect_dirt":
            targets=[q for q,t in blocks.items() if t in {"grass_block","dirt"}
                     and abs(q[0]-x)<=4 and abs(q[2]-z)<=4 and y-2<=q[1]<=y]
            if not any(any((q[0]-r[0])**2+(q[1]+.5-(r[1]+1.62))**2+(q[2]-r[2])**2<=16
                           for r in local) for q in targets): continue
        # Official block fills create reachable target faces close to the player.
        # Require clear approach cells, without generating terrain or moving targets.
        if task=="collect_wood" and not any(walkable(blocks,(x+dx,y,z+dz)) for dx,dz in ((0,1),(1,0))):
            continue
        if task=="mine_iron_ore" and not any((x+dx,y,z+dz) in local for dx,dz in ((1,2),(2,1))):
            continue
        origin=info["player_pos"]
        return {"offset":list(p),"position":[math.floor(origin["x"])+x+.5,
                math.floor(origin["y"])+y, math.floor(origin["z"])+z+.5],
                "yaw":float(origin["yaw"]), "pitch":float(origin["pitch"]),
                "reachable_standing_cells":len(local),
                "selection_rule":"nearest squared horizontal distance, abs(dy), dy, dx, dz; radius8 vertical4"}
    return None


def query(env,large=False):
    env.info={}
    a=env.noop_action()
    a["voxels"]=[-16,17,-8,13,-16,17] if large else [-6,7,-3,12,-6,7]
    a["mobs"]=[-8,9,-4,8,-8,9]
    _,_,done,_,info=env.step(a)
    if done or "error" in info: raise RuntimeError("Environment ended during scene query")
    info["_voxel_bounds"]=a["voxels"]
    return info


def validate_initial(task,info):
    inv=inventory_counts(info.get("inventory"))
    errors=[]
    if inv.get(TOOLS[task],0)<1: errors.append("missing_tool")
    if task=="collect_dirt" and inv.get("dirt",0)!=64: errors.append("initial_dirt_not_64")
    if float(info.get("health",20))<=0: errors.append("player_not_alive")
    blocks=voxel_map(info)
    if blocks.get((0,0,0)) not in AIR or blocks.get((0,1,0)) not in AIR:
        errors.append("player_space_blocked")
    if blocks.get((0,-1,0)) not in SUPPORT: errors.append("unsupported_spawn")
    if task in {"collect_wood","mine_iron_ore"}:
        item=COLLECTION[task]
        expected=275 if task=="collect_wood" else 8
        count=sum(t==item for t in blocks.values())
        if count<expected: errors.append("target_blocks_missing")
    if task=="hunt_pigs":
        count=sum(m.get("name","").lower()=="pigentity" for m in info.get("mobs",[]))
        if count<2: errors.append("two_nearby_pigs_missing")
    return {"valid":not errors,"errors":errors,"inventory":inv}


def save_world(env,path):
    """Copy the engine's INITIAL base world, before any task commands.

    The synchronous engine does not flush live changes on Quit. This archive is
    therefore explicitly a base-world snapshot, never a post-setup checkpoint.
    Task commands must be replayed identically after EVERY restoration.
    """
    work=Path(env.env.instances[0].working_dir)
    worlds=list((work/"saves").glob("*/level.dat"))
    if not worlds: raise RuntimeError("No saved world appeared")
    world=max(worlds,key=lambda f:f.stat().st_mtime_ns).parent
    path=Path(path)
    temporary=path.with_suffix(".tmp")
    with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        archive.writestr("./saves/mcu_scene/",b"")
        for source in sorted(world.rglob("*")):
            if source.is_file() and source.name!="session.lock":
                archive.write(source,"saves/mcu_scene/"+source.relative_to(world).as_posix())
    temporary.replace(path)
    return {"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size,
            "original_world_directory":world.name,"kind":"initial_base_world"}


def task_commands(config):
    """Keep official layout; hold spawned targets still only during setup."""
    commands=[]
    for command in config["custom_init_commands"]:
        if command.startswith("/summon "):
            command += ' {NoAI:1b,Tags:["mcu_subset_target"]}'
        commands.append(command)
    return commands


def restore_world(env,path,seed):
    env.env.task.load_filename=str(Path(path).resolve())
    env.env.seed(seed)
    env.info={}
    env.reset()
    return query(env)


def fingerprint(info):
    blocks=voxel_map(info)
    encoded=json.dumps(sorted((list(p),v) for p,v in blocks.items()),separators=(",",":"))
    return {"position":info["player_pos"],"inventory":inventory_counts(info.get("inventory")),
            "voxel_sha256":hashlib.sha256(encoded.encode()).hexdigest(),
            "health":info.get("health"),"mobs":info.get("mobs",[])}


def compare_initial(reference,current,task=None):
    errors=[]
    for k in ("x","y","z","pitch","yaw"):
        if abs(float(reference["position"][k])-float(current["position"][k]))>.05:
            errors.append("player_"+k)
    if reference["inventory"]!=current["inventory"]: errors.append("inventory")
    if reference["voxel_sha256"]!=current["voxel_sha256"]: errors.append("local_blocks")
    if reference.get("health")!=current.get("health"): errors.append("health")
    # Ambient entities have independent engine RNG. Only task pigs are paired;
    # spawned targets are held at official coordinates until setup is complete.
    names={"PigEntity"} if task=="hunt_pigs" else set()
    for name in names:
        old=[m for m in reference["mobs"] if m["name"]==name]
        new=[m for m in current["mobs"] if m["name"]==name]
        targets=((2,3),(-2,-3))
        old=[m for m in old if any((m["x"]-x)**2+(m["z"]-z)**2<.25 for x,z in targets)]
        new=[m for m in new if any((m["x"]-x)**2+(m["z"]-z)**2<.25 for x,z in targets)]
        if len(old)!=len(new):
            errors.append("entity_count:"+name);continue
        for m in old:
            if not new: break
            index=min(range(len(new)),key=lambda i:sum((m[k]-new[i][k])**2 for k in ("x","y","z")))
            n=new.pop(index)
            if sum((m[k]-n[k])**2 for k in ("x","y","z"))>.5**2:
                errors.append("entity_position:"+name)
    return {"matched":not errors,"errors":errors,"position_tolerance_blocks":.05,
            "entity_position_tolerance_blocks":.5}
