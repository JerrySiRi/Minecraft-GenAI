import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.effect_control.launch import supervise
from experiments.effect_control.runtime import prepare_runtime


class RuntimeTests(unittest.TestCase):
    def test_nonfinite_watchdog_deadlines_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for value in (float("nan"), float("inf"), 0, -1):
                with self.assertRaises(ValueError):
                    supervise(lambda p: [], Path(folder) / "unused", startup_timeout=value)

    def test_prestart_mute_preserves_other_options_and_persists_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "runtime").mkdir()
            options = root / "runtime/options.txt"
            options.write_text("gamma:2.0\nsoundCategory_master:1.0\nsoundCategory_music:0.5\n")
            with patch.dict(os.environ, {"MINESTUDIO_DIR": str(root), "JAVA_TOOL_OPTIONS": "-Xmx2G"}):
                report = prepare_runtime()
                self.assertEqual(options.read_text(), "gamma:2.0\nsoundCategory_master:0.0\nsoundCategory_music:0.0\n")
                self.assertIn("-Xmx2G", os.environ["JAVA_TOOL_OPTIONS"])
                self.assertIn("hs_err_pid%p.log", os.environ["JAVA_TOOL_OPTIONS"])
                self.assertEqual(report, prepare_runtime())
                self.assertEqual(os.environ["JAVA_TOOL_OPTIONS"].count("-XX:ErrorFile="), 1)
            self.assertIn("master:1.0", (root / "effect-control-options-before-mute.txt").read_text())


@unittest.skipUnless(sys.platform == "linux", "Process supervision targets the dedicated Linux runtime")
class SupervisorTests(unittest.TestCase):
    def test_runtime_lock_excludes_a_second_owner_and_releases(self):
        from experiments.effect_control.runtime import exclusive_runtime
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"MINESTUDIO_DIR": folder}):
            with exclusive_runtime():
                with self.assertRaises(RuntimeError):
                    with exclusive_runtime():
                        self.fail("Second owner acquired the lock")
            with exclusive_runtime():
                pass

    def run_worker(self, script, *, attempts=3, startup=5, episode=5):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        worker = folder / "worker.py"
        worker.write_text(script)
        result = supervise(lambda output: [sys.executable, str(worker), str(output)],
                           folder / "run", max_attempts=attempts,
                           startup_timeout=startup, episode_timeout=episode)
        return result, folder / "run"

    def test_completed_game_failure_is_not_retried(self):
        result, _ = self.run_worker("""
import json, pathlib, sys
p=pathlib.Path(sys.argv[1]); p.mkdir()
(p/'result.json').write_text(json.dumps({'status':'completed','success':False}))
""")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["task_success"])

    def test_worker_faults_are_bounded_and_retained(self):
        result, folder = self.run_worker("import sys; print('native process disconnected'); sys.exit(5)", attempts=2)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIsNone(result["task_success"])
        self.assertTrue(all(a["exit_code"] == 5 for a in result["attempts"]))
        self.assertIn("disconnected", (folder / "attempt-00/worker.log").read_text())

    def test_startup_timeout_cleans_detached_descendant(self):
        result, folder = self.run_worker("""
import pathlib, subprocess, sys, time
p=pathlib.Path(sys.argv[1]); p.mkdir()
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], start_new_session=True)
(p/'child.pid').write_text(str(child.pid))
time.sleep(60)
""", attempts=1, startup=0.8)
        self.assertEqual(result["attempts"][0]["reason"], "startup_timeout")
        self.assertIsNone(result["task_success"])
        import psutil
        pid = int((folder / "attempt-00/episode/child.pid").read_text())
        self.assertTrue(not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE)

    def test_episode_deadline_begins_after_initial_snapshot(self):
        result, _ = self.run_worker("""
import pathlib, sys, time
p=pathlib.Path(sys.argv[1]); p.mkdir()
(p/'initial_telemetry.json').write_text('{}')
time.sleep(60)
""", attempts=1, startup=5, episode=0.3)
        self.assertEqual(result["attempts"][0]["reason"], "episode_timeout")
        self.assertIsNotNone(result["attempts"][0]["startup_seconds"])

    def test_startup_cleanup_without_kernel_pidfd_support(self):
        with patch("os.pidfd_open", side_effect=OSError(22, "Invalid argument"), create=True):
            self.test_startup_timeout_cleans_detached_descendant()

    def test_cleanup_system_error_is_retained_and_blocks_retries(self):
        with patch("experiments.effect_control.launch.stop_owned_processes", side_effect=OSError("cleanup unavailable")):
            result, _ = self.run_worker("import sys; sys.exit(5)")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["attempts"][0]["reason"], "cleanup_failed")
        self.assertIn("cleanup unavailable", result["attempts"][0]["cleanup_error"])
        self.assertIsNone(result["task_success"])


if __name__ == "__main__":
    unittest.main()
