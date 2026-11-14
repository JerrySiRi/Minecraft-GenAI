"""Fixed, inspectable action sequences for development arenas only.

These controllers receive no telemetry and never choose a recovery from evaluator
state. They establish reachability through the shared action vocabulary, not model
competence or human demonstration quality.
"""

from ..contracts import Action


def held(count, **fields):
    return [Action(**fields)] * count


RECIPES = {
    "collect_oak_logs": (
        held(10, attack=True) + held(1, pitch=20) + held(10, attack=True)
        + held(2, pitch=-20) + held(10, attack=True) + held(1, pitch=-20)
        + held(10, attack=True) + held(2, pitch=20) + held(5, move="forward")
    ),
    "collect_dirt": (
        held(1, pitch=-20) + held(4, attack=True)
        + held(1, yaw=20, pitch=-5) + held(1, yaw=5) + held(4, attack=True)
        + held(2, yaw=-20) + held(2, yaw=-5) + held(4, attack=True)
        + held(1, yaw=-20, pitch=-5) + held(4, attack=True)
        + held(2, yaw=20) + held(1, yaw=5)
        + held(3, move="forward") + held(3, move="left")
        + held(6, move="right") + held(2)
    ),
    "dig3_fill1": (
        held(10, attack=True) + held(1, jump=True, hotbar=2) + held(2, jump=True, use=True)
    ),
}


class RecipePolicy:
    def __init__(self, task_id):
        self.actions = RECIPES[task_id]
        self.index = 0
        self.metadata = {"name": "fixed_action_feasibility_recipe", "is_research_baseline": False,
                         "is_human_demonstration": False, "task": task_id,
                         "actions": [a.to_text() for a in self.actions]}

    def predict(self, value):
        action = self.actions[self.index] if self.index < len(self.actions) else Action()
        self.index += 1
        return action.to_text()
