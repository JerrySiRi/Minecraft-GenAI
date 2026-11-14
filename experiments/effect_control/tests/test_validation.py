import json
from pathlib import Path
import tempfile
import unittest

from experiments.effect_control.env_factory import VOXEL_BOUNDS
from experiments.effect_control.validation.audit import audit_episode


def snapshot(cells, inventory, mined=3):
    return {"player_pos": {"x": 0.5, "y": 98, "z": 2.5},
            "effect_control_voxel_bounds": list(VOXEL_BOUNDS),
            "voxels": [{"x": 0, "y": y - 98, "z": 0, "type": block}
                       for y, block in zip((99, 98, 97), cells) if block != "air"],
            "mine_block": {"dirt": mined}, "pickup": {"dirt": 3 if mined else 0},
            "use_item": {}, "inventory": {"dirt": inventory}}


class FeasibilityAuditTests(unittest.TestCase):
    def audit(self, *, use=1, inventory=17, excavated=True, command=None, missing_step=False):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {
                "metadata.json": {"task": {"task_id": "dig3_fill1"},
                                  "policy": {"name": "fixed_action_feasibility_recipe"}},
                "result.json": {"status": "completed", "success": True, "steps": 2},
                "initial_telemetry.json": snapshot(["dirt"] * 3, 15, mined=0),
            }
            for name, data in files.items():
                (root / name).write_text(json.dumps(data))
            records = [{"step": 1, "info": snapshot(["air"] * 3 if excavated else ["air", "air", "dirt"], 18)},
                       {"step": 2, "info": snapshot(["air", "air", "dirt"], inventory)}]
            if missing_step:
                records = records[1:]
            transitions = [{"step_index": 0, "action": {"use": 0}},
                           {"step_index": 1, "action": {"use": use, "chat": command}}]
            for name, data in (("telemetry.jsonl", records), ("transitions.jsonl", transitions)):
                (root / name).write_text("".join(json.dumps(r) + "\n" for r in data))
            return audit_episode(root)

    def test_first_success_with_delayed_use_counter_has_direct_placement_evidence(self):
        result = self.audit()
        self.assertTrue(result["verified_success"])
        self.assertEqual(result["dirt_placed_counter"], 0)
        self.assertEqual(result["observed_bottom_placement"]["step"], 2)

    def test_correct_geometry_alone_cannot_prove_placement(self):
        for fields in ({"use": 0}, {"inventory": 18}, {"excavated": False}, {"command": "/setblock"}):
            with self.subTest(fields=fields):
                self.assertFalse(self.audit(**fields)["verified_success"])

    def test_missing_transition_history_is_rejected(self):
        with self.assertRaises(ValueError):
            self.audit(missing_step=True)


if __name__ == "__main__":
    unittest.main()
