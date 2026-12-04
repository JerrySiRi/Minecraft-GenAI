"""Nonblocking guidance publication at action boundaries with stale-result rejection."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import threading
import time


class AsyncController:
    def __init__(self, controller, max_staleness_ticks=80):
        if controller.explorer is not None and not getattr(controller.explorer, 'isolated', False):
            raise ValueError('Shared-world branch exploration cannot run concurrently with deployment')
        if max_staleness_ticks < 4:
            raise ValueError('max_staleness_ticks must be at least one action chunk')
        self.inner = controller
        self.config = controller.config
        self.max_staleness_ticks = max_staleness_ticks
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rubric-learner')
        self.future = None
        self._text = controller.text
        self._digest = controller.digest
        self._pool = copy.deepcopy(controller.pool)
        self.version = 1 if controller.initial_document else 0
        self.applied = self.stale = self.busy = 0
        self.submitted_tick = None
        self.last_tick = -1
        self.closed = False
        self.events_lock = threading.Lock()
        self._completed_stats = controller.stats()

    @property
    def text(self): return self._text

    @property
    def digest(self): return self._digest

    def stats(self):
        return {**self._completed_stats, 'published_version': self.version, 'applied_updates': self.applied,
                'stale_updates': self.stale, 'busy_action_boundaries': self.busy,
                'background_pending': self.future is not None, 'execution': 'asynchronous',
                'max_staleness_ticks': self.max_staleness_ticks}

    def _log(self, event):
        with self.events_lock, (self.inner.output / 'publication.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')

    def _work(self, tick, image, executed):
        started = time.monotonic()
        old_version = self.inner.version
        self.inner.update(tick, image, executed)
        return {'text': self.inner.text, 'digest': self.inner.digest, 'version': self.inner.version,
                'revised': old_version != self.inner.version,
                'pool': copy.deepcopy(self.inner.pool), 'stats': self.inner.stats(),
                'seconds': time.monotonic() - started}

    def update(self, tick, image, executed):
        if self.closed or tick < self.last_tick:
            raise ValueError('Closed controller or nonmonotonic trajectory')
        self.last_tick = tick
        if self.future is not None:
            if not self.future.done():
                self.busy += 1
                return self.text
            # Infrastructure exceptions are surfaced; never silently hide GPU/server failures.
            candidate = self.future.result()
            self.future = None
            self._completed_stats = candidate['stats']
            changed = candidate['revised']
            age = tick - self.submitted_tick
            if changed and age <= self.max_staleness_ticks:
                self._text, self._digest = candidate['text'], candidate['digest']
                self._pool, self.version = candidate['pool'], candidate['version']
                self.applied += 1
                status = 'applied'
            elif changed:
                self.inner.pool = copy.deepcopy(self._pool)
                self.stale += 1
                status = 'stale_rejected'
            else:
                status = 'monitor_only'
            self._log({'kind': status, 'source_tick': self.submitted_tick, 'applied_at_tick': tick,
                       'candidate_version': candidate['version'], 'published_version': self.version,
                       'age_ticks': age, 'background_seconds': candidate['seconds']})
        initial = self.inner.last_refresh is None
        if (not initial and (self.config.mode == 'fixed' or self.inner.refreshes >= self.config.max_refreshes)
                or self.inner.calls >= self.config.max_calls):
            return self.text
        due = initial or (
            self.config.mode in ('periodic', 'hybrid') and tick-self.inner.last_refresh >= self.config.refresh_ticks
        ) or (
            self.config.mode in ('model', 'hybrid') and tick-self.inner.last_monitor >= self.config.monitor_ticks
        )
        if due:
            self.submitted_tick = tick
            # Immutable snapshots: background code never reads a live simulator.
            self.future = self.executor.submit(self._work, tick, image.copy(), copy.deepcopy(executed))
        return self.text

    def close(self):
        if self.closed: return
        self.closed = True
        self.inner.stop_requested.set()
        # At most one bounded request chain remains. Account for it, but never
        # apply a post-episode guide or drop its incurred GPU/token costs.
        started = time.monotonic()
        try:
            if self.future is not None:
                candidate = self.future.result()
                self._completed_stats = candidate['stats']
                self._log({'kind': 'episode_end_discard', 'source_tick': self.submitted_tick,
                           'candidate_version': candidate['version']})
                self.future = None
        finally:
            self.executor.shutdown(wait=True)
            self._log({'kind': 'drain', 'seconds': time.monotonic()-started})
            (self.inner.output / 'async-costs.json').write_text(json.dumps(self.stats(), indent=2))
