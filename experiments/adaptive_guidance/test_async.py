from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from experiments.frozen_guidance.backend import InferenceQueue
from .async_controller import AsyncController
from .controller import Config, Controller
from .test_controller import FakeClient


class AsyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)

    def controller(self, stale=80):
        inner = Controller(FakeClient(), 'Mine.', Path(self.temp.name) / 'guide',
                           Config(mode='periodic', refresh_ticks=40))
        c = AsyncController(inner, stale)
        self.addCleanup(c.close)
        return c

    def test_complete_guide_is_only_published_at_action_boundary(self):
        c = self.controller()
        self.assertEqual(c.update(0, self.image, []), '')
        c.future.result(timeout=2)
        self.assertEqual(c.version, 0)
        self.assertEqual(c.text, '')
        self.assertTrue(c.update(4, self.image, []))
        self.assertEqual(c.version, 1)
        self.assertEqual(c.stats()['applied_updates'], 1)

    def test_stale_update_is_discarded_and_does_not_seed_future_guidance(self):
        c = self.controller(stale=4)
        c.update(0, self.image, [])
        c.future.result(timeout=2)
        self.assertEqual(c.update(8, self.image, []), '')
        self.assertEqual(c.inner.pool, {})
        self.assertEqual(c.stale, 1)

    def test_close_accounts_unpublished_work_and_never_publishes_it(self):
        c = self.controller()
        c.update(0, self.image, [])
        c.future.result(timeout=2)
        c.close()
        self.assertEqual(c.version, 0)
        self.assertEqual(c.stats()['model_calls'], 5)
        self.assertFalse(c.stats()['background_pending'])

    def test_deployment_does_not_wait_for_background_and_keeps_one_job(self):
        started, release = threading.Event(), threading.Event()
        class BlockingClient(FakeClient):
            def call(self, *args, **kwargs):
                started.set()
                if not release.wait(2): raise RuntimeError('test timeout')
                return super().call(*args, **kwargs)
        inner = Controller(BlockingClient(), 'Mine.', Path(self.temp.name) / 'guide', Config())
        c = AsyncController(inner)
        try:
            c.update(0, self.image, [])
            self.assertTrue(started.wait(1))
            future = c.future
            self.assertEqual(c.update(4, self.image, []), '')
            self.assertIs(c.future, future)
            self.assertEqual(c.busy, 1)
        finally:
            release.set()
            c.close()

    def test_actor_priority_precedes_queued_background_calls(self):
        entered, release = threading.Event(), threading.Event()
        order = []
        class Backend:
            def generate(self, request):
                order.append(request['id'])
                if request['id'] == 'running':
                    entered.set()
                    if not release.wait(2): raise RuntimeError('test timeout')
                return {}
        scheduler = InferenceQueue(Backend())
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(scheduler.submit, {'id': 'running', 'priority': 10})
            self.assertTrue(entered.wait(1))
            background = pool.submit(scheduler.submit, {'id': 'background', 'priority': 10})
            actor = pool.submit(scheduler.submit, {'id': 'actor', 'priority': 0})
            deadline = time.monotonic() + 1
            while scheduler.pending.qsize() < 2 and time.monotonic() < deadline: time.sleep(.001)
            release.set()
            for f in (first, background, actor): f.result(timeout=2)
        self.assertEqual(order, ['running', 'actor', 'background'])


if __name__ == '__main__': unittest.main()
