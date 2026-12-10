"""Protocol regressions: fair batches and auditable event success."""
import unittest
from collections import Counter
from .mcu_subset_protocol import TASKS, EventScorer, DeathTracker, batch_manifest, seed_for, wilson
from ..tasks.evaluators import TelemetryError

def info(mined=None, picked=None, inventory=None, used=None, killed=None):
    return {"mine_block":mined or {}, "pickup":picked or {}, "inventory":inventory or {},
            "use_item":used or {}, "kill_entity":killed or {}}

class ProtocolTests(unittest.TestCase):
    def test_twenty_balanced_scenes_per_batch_and_paired_models(self):
        rows=batch_manifest(1)
        self.assertEqual(len(rows),20)
        self.assertEqual(Counter(x["task"] for x in rows),Counter({t:4 for t in TASKS}))
        self.assertTrue(all(set(x["model_order"])=={"steve","jarvis"} for x in rows))
    def test_five_batches_are_twenty_scenes_for_each_task(self):
        rows=[r for b in range(1,6) for r in batch_manifest(b)]
        self.assertEqual(Counter(x["task"] for x in rows),Counter({t:20 for t in TASKS}))
    def test_full_manifest_no_repeated_scene_or_seed(self):
        rows=[r for b in range(1,51) for r in batch_manifest(b)]
        self.assertEqual(len(rows),1000)
        self.assertEqual(len({r["scene_id"] for r in rows}),1000)
        self.assertEqual(len({r["candidate_seed"] for r in rows}),1000)
        self.assertTrue(all(r["max_steps"]==300 for r in rows))
    def test_seed_reproducible_and_candidate_separate(self):
        self.assertEqual(seed_for("world","collect_wood",1,0),seed_for("world","collect_wood",1,0))
        self.assertNotEqual(seed_for("world","collect_wood",1,0),seed_for("world","collect_wood",1,1))
    def test_initial_supply_and_recycling_cannot_succeed(self):
        start=info(inventory={"dirt":64})
        s=EventScorer("collect_dirt",start)
        self.assertFalse(s.update(start,1)["success"])
        self.assertFalse(s.update(info(mined={"dirt":1},picked={"dirt":1},
            inventory={"dirt":64},used={"dirt":1}),2)["success"])
    def test_grass_dirt_requires_actual_pickup(self):
        s=EventScorer("collect_dirt",info(inventory={"dirt":64}))
        self.assertFalse(s.update(info(mined={"grass_block":1},inventory={"dirt":64}),1)["success"])
        self.assertTrue(s.update(info(mined={"grass_block":1},picked={"dirt":1},inventory={"dirt":65}),2)["success"])
    def test_iron_mining_alone_is_partial(self):
        s=EventScorer("mine_iron_ore",info())
        score=s.update(info(mined={"iron_ore":1}),1)
        self.assertFalse(score["success"]); self.assertEqual(score["first_progress_step"],1)
        self.assertTrue(s.update(info(mined={"iron_ore":1},picked={"iron_ore":1},inventory={"iron_ore":1}),2)["success"])
    def test_wrong_mob_or_initial_food_does_not_succeed(self):
        s=EventScorer("hunt_pigs",info(inventory={"cooked_porkchop":5}))
        self.assertFalse(s.update(info(killed={"cow":1},inventory={"cooked_porkchop":5}),1)["success"])
        self.assertTrue(s.update(info(killed={"cow":1,"pig":1}),2)["success"])
    def test_success_retained_without_stopping_rollout(self):
        s=EventScorer("combat_spiders",info())
        self.assertTrue(s.update(info(killed={"spider":1}),10)["success"])
        self.assertEqual(s.update(info(killed={"spider":1}),300)["first_success_step"],10)
    def test_missing_telemetry_not_zero(self):
        with self.assertRaises(TelemetryError): EventScorer("collect_wood",{})
    def test_regression_requires_observed_respawn(self):
        s=EventScorer("collect_wood",info())
        s.update(info(mined={"oak_log":1}),1)
        with self.assertRaises(TelemetryError): s.update(info(),2)
    def test_interval_is_nontrivial_for_zero_successes(self):
        interval=wilson(0,20)
        self.assertLess(interval[0],1e-12);self.assertGreater(interval[1],.1)
    def test_automatic_respawn_does_not_hide_death(self):
        tracker=DeathTracker({"health":20,"custom":{}})
        self.assertEqual(tracker.update({"health":20,"custom":{"deaths":1}}),(False,True))
        self.assertEqual(tracker.total,1)
        self.assertEqual(tracker.update({"health":20,"custom":{"deaths":1}}),(False,False))
    def test_missing_or_regressing_deaths_rejected(self):
        with self.assertRaises(TelemetryError): DeathTracker({"health":20})
        tracker=DeathTracker({"custom":{"deaths":1}})
        with self.assertRaises(TelemetryError): tracker.update({"custom":{}})
    def test_sparse_voxel_air_and_unknown_are_distinct(self):
        from .mcu_subset_scene import voxel_map,walkable
        blocks=voxel_map({"voxels":[{"x":0,"y":-1,"z":0,"type":"minecraft:dirt"}],
                          "_voxel_bounds":[-1,2,-1,3,-1,2]})
        self.assertTrue(walkable(blocks,(0,0,0)))
        self.assertEqual(blocks[(0,0,0)],"air")
        self.assertNotIn((10,0,0),blocks)

if __name__=="__main__":
    unittest.main()
