"""Conservative evaluators: missing telemetry is never interpreted as success."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from .definitions import TaskSpec
from ..contracts import Evaluation


class TelemetryError(ValueError):
    pass


def _count(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0 or int(value) != value:
        raise TelemetryError("Expected a nonnegative integral counter")
    return int(value)


def item_counts(mapping):
    if not isinstance(mapping, dict):
        raise TelemetryError("Missing or malformed item counters")
    result = {}
    for key, value in mapping.items():
        key = str(key).removeprefix("minecraft:")
        result[key] = result.get(key, 0) + _count(value)
    return result


def inventory_counts(inventory):
    if not isinstance(inventory, dict):
        raise TelemetryError("Missing inventory")
    if all(not isinstance(value, dict) for value in inventory.values()):
        return item_counts(inventory)
    result = {}
    for slot in inventory.values():
        if not isinstance(slot, dict) or "type" not in slot or "quantity" not in slot:
            raise TelemetryError("Malformed inventory slot")
        name = str(slot["type"]).removeprefix("minecraft:")
        result[name] = result.get(name, 0) + _count(slot["quantity"])
    return result


@dataclass(frozen=True)
class Telemetry:
    mined: dict[str, int]
    picked_up: dict[str, int]
    placed: dict[str, int]
    inventory: dict[str, int]
    blocks: dict[tuple[int, int, int], str] = field(default_factory=dict)


class CollectionEvaluator:
    """Lower bound for a sanitized arena with no drops/crafting and tracked use."""
    def __init__(self, item: str, baseline: Telemetry):
        self.item, self.baseline = item, baseline
        self.last = baseline
        self.result = Evaluation(False, metrics={"new_items_lower_bound": 0})

    def update(self, current: Telemetry) -> Evaluation:
        deltas = []
        for name in ("mined", "picked_up", "placed"):
            value = getattr(current, name).get(self.item, 0)
            if value < getattr(self.last, name).get(self.item, 0):
                raise TelemetryError("Cumulative counter regressed within an episode")
            deltas.append(value - getattr(self.baseline, name).get(self.item, 0))
        mined, picked_up, placed = deltas
        gain = current.inventory.get(self.item, 0) - self.baseline.inventory.get(self.item, 0)
        count = max(0, min(mined - placed, picked_up - placed, gain))
        self.last = current
        self.result = Evaluation(count >= 4, metrics={"new_items_lower_bound": count})
        return self.result


class DigFillEvaluator:
    def __init__(self, column, baseline: Telemetry):
        self.column = tuple(column)
        if len(self.column) != 3 or len(set(self.column)) != 3:
            raise ValueError("Exactly three distinct target cells are required")
        if any(p not in baseline.blocks for p in self.column):
            raise TelemetryError("Initial target column is not fully observed")
        if any(baseline.blocks[p] in ("air", "cave_air", "void_air") for p in self.column):
            raise TelemetryError("The target column must initially contain three solid blocks")
        self.excavated = False
        self.result = Evaluation(False, metrics={"excavated": False})

    def update(self, current: Telemetry) -> Evaluation:
        if any(p not in current.blocks for p in self.column):
            self.result = Evaluation(False, False, "target_column_not_observed",
                                     {"excavated": self.excavated})
            return self.result
        blocks = [current.blocks[p] for p in self.column]
        if blocks == ["air", "air", "air"]:
            self.excavated = True
        success = self.excavated and blocks == ["air", "air", "dirt"]
        self.result = Evaluation(success, metrics={"excavated": self.excavated})
        return self.result


def make_evaluator(task: TaskSpec, baseline: Telemetry):
    return CollectionEvaluator(task.item, baseline) if task.item else DigFillEvaluator(task.target_column, baseline)
