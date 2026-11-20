"""Protect curation-specific timing, source ambiguity and completion boundaries."""
import unittest

import numpy as np

from filter_windows import action, filter_source, timeline
from scan import ATTACK, DT


def recording(n=290):
    data = {name: np.zeros(n, dtype=DT[name]) for name in DT.names}
    data["tick"][:] = np.arange(n)
    data["server"][:] = np.arange(n) + 200
    data["control"][:] = ATTACK
    return data


def add_pick(data, item, mine, pick):
    data[item + "_mine"][mine:] += 1
    data[item + "_pick"][pick:] += 1
    data[item + "_inv"][pick:] += 1


class CurationTest(unittest.TestCase):
    def test_fourth_pickup_stops_training_bout(self):
        data = recording()
        for mine in (45, 85, 125, 165, 205):
            add_pick(data, "oak", mine, mine + 5)
        clips, _ = filter_source(data)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["tier"], "four_item_evidence")
        self.assertEqual(clips[0]["end"], 171)
        self.assertEqual(len(clips[0]["pairs"]), 4)
        self.assertTrue(clips[0]["windows"])
        self.assertTrue(all(w["frame"] + 4 <= 171 for w in clips[0]["windows"]))

    def test_count_from_initial_inventory_and_grass(self):
        data = recording()
        data["dirt_inv"][:] = 16
        data["dirt_mine"][:] = 59
        data["grass_mine"][30:] += 1
        add_pick(data, "dirt", 45, 52)
        clips, rejects = filter_source(data)
        self.assertFalse(clips)
        self.assertTrue(any("ambiguous" in r[-1] for r in rejects))

    def test_no_geometry_and_counter_reset(self):
        data = recording()
        data["oak_mine"][60:90] = 1
        data["oak_pick"][95:] = 1
        data["oak_inv"][95:] = 1
        data["dirt_use"][100:] = 1
        clips, rejects = filter_source(data)
        self.assertFalse(clips)
        self.assertTrue(any(r[0] == "dig3_fill1" for r in rejects))

    def test_timing_and_intermediate_camera_trajectory(self):
        data = recording()
        e = timeline(data)
        self.assertIsNotNone(action(data, 40, e))
        data["control"][42] = 0
        self.assertIsNone(action(data, 40, e))
        data["control"][42] = ATTACK
        data["dx"][40:44] = [40, 0, -40, 0]
        self.assertIsNone(action(data, 40, e))
        data["dx"][40:44] = 0
        data["tick"][43:] += 1
        self.assertIsNone(action(data, 40, timeline(data)))


if __name__ == "__main__":
    unittest.main()
