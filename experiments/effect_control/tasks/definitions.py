"""Development arenas; these are not the final held-out benchmark distribution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    text: str
    item: str | None
    spawn_xyz: tuple[float, float, float]
    pitch: float
    target_column: tuple[tuple[int, int, int], ...] = ()  # top to bottom
    scenario: str = "development_arena_v1"


TASKS = {
    "collect_oak_logs": TaskSpec("collect_oak_logs", "Mine and collect four new oak logs.",
                                "oak_log", (0.5, 100.0, 0.5), 0),
    "collect_dirt": TaskSpec("collect_dirt", "Mine and collect four new dirt blocks.",
                            "dirt", (0.5, 100.0, 0.5), 60),
    "dig3_fill1": TaskSpec("dig3_fill1",
        "Dig three blocks straight down in the column beneath you, then fill only the "
        "bottom cell with dirt. Leave the upper two cells empty.",
        None, (0.5, 100.0, 2.5), 90, ((0, 99, 2), (0, 98, 2), (0, 97, 2))),
}


def initial_target_blocks(task: TaskSpec) -> dict[tuple[int, int, int], str]:
    if task.task_id == "collect_oak_logs":
        return {(0, y, 3): "oak_log" for y in range(100, 104)}
    if task.task_id == "collect_dirt":
        return {(x, 99, 2): "dirt" for x in range(-1, 3)}
    return dict.fromkeys(task.target_column, "dirt")


def initialization_commands(task: TaskSpec) -> list[str]:
    x, y, z = task.spawn_xyz
    commands = [
        "/gamerule doDaylightCycle false",
        "/gamerule doWeatherCycle false", "/gamerule doMobSpawning false",
        "/time set 1000", "/weather clear", "/kill @e[type=!player]", "/clear @p",
        "/fill -6 94 -6 6 108 6 minecraft:air",
        "/fill -6 94 -6 6 99 6 minecraft:stone",
        f"/tp @p {x} {y} {z} 0 {task.pitch}",
    ]
    if task.task_id == "collect_oak_logs":
        commands += ["/setblock 0 100 3 minecraft:oak_log",
                     "/setblock 0 101 3 minecraft:oak_log",
                     "/setblock 0 102 3 minecraft:oak_log",
                     "/setblock 0 103 3 minecraft:oak_log",
                     "/replaceitem entity @p hotbar.0 minecraft:wooden_axe 1"]
    elif task.task_id == "collect_dirt":
        commands += ["/fill -1 99 2 2 99 2 minecraft:dirt",
                     "/replaceitem entity @p hotbar.0 minecraft:wooden_shovel 1"]
    else:
        commands += ["/fill 0 97 2 0 99 2 minecraft:dirt",
                     "/replaceitem entity @p hotbar.0 minecraft:stone_shovel 1",
                     "/replaceitem entity @p hotbar.1 minecraft:dirt 15"]
    return commands + ["/gamemode survival @p"]
