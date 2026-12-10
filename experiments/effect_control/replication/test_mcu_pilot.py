"""Scoring regressions that would change reported benchmark success."""
import unittest
from .mcu_pilot import Scorer
from ..tasks.evaluators import TelemetryError


def info(*, mined=None, pickup=0, placed=0, dirt=64, kills=None):
    return {'mine_block': mined or {}, 'pickup': {'dirt': pickup},
            'use_item': {'dirt': placed}, 'inventory': {'dirt': dirt},
            'kill_entity': kills or {}}


class ScoringTests(unittest.TestCase):
    def test_initial_dirt_does_not_count(self):
        scorer = Scorer('collect_dirt', info())
        self.assertFalse(scorer.update(info(), 1)['success'])

    def test_break_without_pickup_is_partial(self):
        scorer = Scorer('collect_dirt', info())
        score = scorer.update(info(mined={'grass_block': 1}), 10)
        self.assertFalse(score['success'])
        self.assertEqual(score['first_progress_step'], 10)

    def test_grass_drop_is_dirt(self):
        scorer = Scorer('collect_dirt', info())
        self.assertTrue(scorer.update(info(mined={'grass_block': 1}, pickup=1, dirt=65), 1)['success'])

    def test_recycled_initial_supply_is_not_collection(self):
        scorer = Scorer('collect_dirt', info())
        self.assertFalse(scorer.update(info(mined={'dirt': 1}, pickup=1, placed=1), 1)['success'])

    def test_drop_then_pickup_not_success(self):
        scorer = Scorer('collect_dirt', info())
        self.assertFalse(scorer.update(info(pickup=64), 1)['success'])

    def test_counter_regression_is_infrastructure_error(self):
        scorer = Scorer('collect_dirt', info())
        scorer.update(info(mined={'dirt': 2}), 1)
        with self.assertRaises(TelemetryError):
            scorer.update(info(mined={'dirt': 1}), 2)

    def test_wrong_mob_and_initial_kill_do_not_count(self):
        scorer = Scorer('hunt_pigs', info(kills={'pig': 2}))
        self.assertFalse(scorer.update(info(kills={'pig': 2, 'cow': 1}), 1)['success'])
        self.assertTrue(scorer.update(info(kills={'pig': 3, 'cow': 1}), 2)['success'])

    def test_missing_event_is_not_task_failure(self):
        with self.assertRaises(TelemetryError):
            Scorer('mine_iron_ore', {})

    def test_iron_uses_mining_event_without_pickup_requirement(self):
        scorer = Scorer('mine_iron_ore', info())
        self.assertTrue(scorer.update(info(mined={'minecraft:iron_ore': 1}), 50)['success'])


if __name__ == '__main__':
    unittest.main()
