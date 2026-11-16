"""Supervisor-only episode boundaries; these fields never enter PolicyInput."""

from math import isfinite


class EpisodeGuard:
    def __init__(self, initial_info, task):
        self.initial_deaths = initial_info.get("custom", {}).get("deaths", 0)
        self.previous_position = initial_info.get("player_pos")
        self.check_arena = task.scenario == "development_arena_v1"

    def check(self, info):
        deaths = info.get("custom", {}).get("deaths", self.initial_deaths)
        if deaths > self.initial_deaths:
            return "agent_died"
        health = info.get("health")
        if isinstance(health, (int, float)) and isfinite(health) and health <= 0:
            return "agent_died"
        position = info.get("player_pos")
        if position and all(k in position and isfinite(float(position[k])) for k in ("x", "y", "z")):
            if self.previous_position and all(k in self.previous_position for k in ("x", "y", "z")):
                distance_squared = sum((position[k] - self.previous_position[k]) ** 2 for k in ("x", "y", "z"))
                if distance_squared > 16 ** 2:
                    return "unexpected_relocation"
            self.previous_position = dict(position)
            # The development arena is built over block columns -6 through 6.
            # Leaving it ends this task attempt instead of scoring another scene.
            if self.check_arena and not (-6 <= position["x"] < 7 and -6 <= position["z"] < 7):
                return "left_task_arena"
        return None
