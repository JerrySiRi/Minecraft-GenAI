import json
from pathlib import Path
import tempfile
import unittest

from experiments.effect_control.contracts import Action
from experiments.effect_control.evaluation.episode_guard import EpisodeGuard
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.executor import ActionExecutor
from experiments.effect_control.run import WaitPolicy
from experiments.effect_control.tasks.definitions import TASKS
from experiments.effect_control.tests.test_protocol import FakeEnv, info_for


def observation(x=0.5, y=100, z=0.5, deaths=0, health=20):
    return {**info_for(0), "health": health, "custom": {"deaths": deaths},
            "player_pos": {"x": x, "y": y, "z": z}}


class EpisodeGuardTests(unittest.TestCase):
    def test_death_detected_even_when_health_and_done_are_stale(self):
        guard = EpisodeGuard(observation(), TASKS['collect_dirt'])
        self.assertEqual(guard.check(observation(deaths=1, health=20)), 'agent_died')

    def test_starting_death_counter_is_a_baseline(self):
        guard = EpisodeGuard(observation(deaths=3), TASKS['collect_dirt'])
        self.assertIsNone(guard.check(observation(deaths=3)))
        self.assertEqual(guard.check(observation(deaths=4)), 'agent_died')

    def test_relocation_exit_and_low_health_have_distinct_reasons(self):
        for changed, reason in [(observation(x=6338), 'unexpected_relocation'),
                                (observation(z=7.01), 'left_task_arena'),
                                (observation(health=0), 'agent_died')]:
            with self.subTest(reason=reason):
                guard = EpisodeGuard(observation(), TASKS['collect_dirt'])
                self.assertEqual(guard.check(changed), reason)

    def test_legitimate_digging_is_not_an_exit(self):
        guard = EpisodeGuard(observation(), TASKS['dig3_fill1'])
        self.assertIsNone(guard.check(observation(y=97)))

    def test_executor_preserves_boundary_reason_and_partial_action(self):
        env = FakeEnv()
        result = ActionExecutor(env).execute(Action(attack=True), [0], 0, 10,
                                              lambda t: 'agent_died' if t.step_index == 1 else False)
        self.assertEqual(result.stop_reason, 'agent_died')
        self.assertEqual(result.executed.executed_steps, 2)

    def test_runner_stops_before_evaluating_reset_counters(self):
        class DeathEnv(FakeEnv):
            def reset(self):
                super().reset()
                initial = observation()
                initial['mine_block'] = {'dirt': 5}
                return {'image': [0]}, initial

            def step(self, action):
                obs, reward, done, truncated, _ = super().step(action)
                info = observation(deaths=int(self.step_count == 2))
                info['mine_block'] = {'dirt': 5 if self.step_count == 1 else 0}
                return obs, reward, done, truncated, info

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'episode'
            result = run_episode(DeathEnv(), WaitPolicy(), TASKS['collect_dirt'], output=output,
                                 frame_writer=lambda image, path: path.write_text(str(image)))
            self.assertEqual(result['status'], 'completed')
            self.assertFalse(result['success'])
            self.assertEqual((result['steps'], result['stop_reason']), (2, 'agent_died'))
            boundary = json.loads((output/'boundaries.jsonl').read_text())
            self.assertEqual(boundary['step'], 2)


if __name__ == '__main__':
    unittest.main()
