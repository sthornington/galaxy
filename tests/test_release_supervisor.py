import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "supervise-release.py"
FAKE_SERVER = '''#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
directory = Path(os.environ["SUPERVISOR_TEST_DIR"])
counter = directory / "starts"
counter.write_text(str(int(counter.read_text()) + 1) if counter.exists() else "1")
(directory / "observed.json").write_text(json.dumps({key: os.environ.get(key) for key in
    ("SIM_STATIC_DIR", "SIM_SERVER_ADDR", "SIM_SNAPSHOT_ROOT")}))
mode = os.environ.get("SUPERVISOR_TEST_MODE", "stay")
if mode == "fail": sys.exit(7)
if mode == "clean": sys.exit(0)
def stop(number, frame):
    (directory / "signal").write_text(str(number))
    sys.exit(0)
signal.signal(signal.SIGINT, signal.SIG_IGN if mode == "ignore" else stop)
(directory / "ready").write_text("ready")
while True: time.sleep(0.05)
'''


class ReleaseSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="galaxy-supervisor-test-")
        self.root = Path(self.temporary.name)
        self.release = self.root / "release"
        self.state = self.root / "state"
        self.release.mkdir()
        binary = self.release / "sim-server"
        binary.write_text(FAKE_SERVER)
        binary.chmod(0o755)
        (self.release / "BUILD_REVISION").write_text("test-revision\n")
        (self.release / "SOURCE_SHA256").write_text("a" * 64 + "\n")
        for asset in ("index.html", "fallback.mjs", "webgl-stream-worker.js",
                      "viewer/sim_viewer.js", "viewer/sim_viewer_bg.wasm"):
            path = self.release / "static" / asset
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        self.environment = dict(os.environ, SUPERVISOR_TEST_DIR=str(self.root),
            SIM_SERVER_ADDR="0.0.0.0:18123", SIM_SNAPSHOT_ROOT=str(self.root / "snapshots"),
            SIM_STATIC_DIR="/deliberately/not/the/release")
        self.process = None

    def tearDown(self):
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            self.process.communicate(timeout=5)
        self.temporary.cleanup()

    def command(self, *arguments):
        return [sys.executable, str(SCRIPT), "--state-dir", str(self.state), *arguments]

    def start(self, mode="stay", *options):
        self.environment["SUPERVISOR_TEST_MODE"] = mode
        self.process = subprocess.Popen(self.command("--release", str(self.release),
            "--shutdown-timeout", "0.2", "--backoff", "0.05", "--max-backoff", "0.05", *options),
            env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if condition(): return
            if self.process.poll() is not None:
                self.fail(f"supervisor exited early: {self.process.communicate()}")
            time.sleep(0.02)
        self.fail("supervisor condition timed out")

    def status(self):
        return json.loads((self.state / "status.json").read_text())

    def test_control_lock_environment_and_graceful_stop(self):
        self.start()
        self.wait_for(lambda: (self.root / "ready").exists())
        observed = json.loads((self.root / "observed.json").read_text())
        self.assertEqual(observed["SIM_STATIC_DIR"], str(self.release / "static"))
        self.assertEqual(observed["SIM_SERVER_ADDR"], "0.0.0.0:18123")
        self.assertEqual(observed["SIM_SNAPSHOT_ROOT"], str(self.root / "snapshots"))
        self.assertEqual(int((self.state / "supervisor.pid").read_text()), self.process.pid)
        duplicate = subprocess.run(self.command("--release", str(self.release)), capture_output=True, text=True)
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn("another supervisor", duplicate.stderr)
        status = subprocess.run(self.command("--status"), capture_output=True, text=True, check=True)
        self.assertTrue(json.loads(status.stdout)["supervisor_reachable"])
        # Stop uses the private socket, never a potentially stale/reused PID.
        (self.state / "supervisor.pid").write_text("999999999\n")
        stopped = subprocess.run(self.command("--stop"), capture_output=True, text=True, timeout=5)
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.process.communicate(timeout=5)
        self.assertEqual(self.process.returncode, 0)
        self.assertEqual((self.root / "signal").read_text(), str(signal.SIGINT))
        self.assertEqual(self.status()["state"], "stopped")
        self.assertFalse((self.state / "supervisor.pid").exists())

    def test_nonzero_restarts_are_bounded_and_clean_exit_does_not_restart(self):
        self.start("fail", "--max-restarts", "2")
        self.process.communicate(timeout=5)
        self.assertEqual(self.process.returncode, 1)
        self.assertEqual((self.root / "starts").read_text(), "3")
        self.assertEqual(self.status()["state"], "failed")
        self.assertEqual(self.status()["restart_count"], 2)
        self.assertEqual(self.status()["last_exit_code"], 7)
        cached = subprocess.run(self.command("--status"), capture_output=True, text=True)
        self.assertEqual(cached.returncode, 1)
        self.assertFalse(json.loads(cached.stdout)["supervisor_reachable"])
        self.start("clean")
        self.process.communicate(timeout=5)
        self.assertEqual(self.process.returncode, 0)
        self.assertEqual((self.root / "starts").read_text(), "4")
        self.assertEqual(self.status()["restart_count"], 0)

    def test_supervisor_term_forwards_int_and_forces_only_its_unresponsive_child(self):
        self.start("ignore")
        self.wait_for(lambda: (self.root / "ready").exists())
        self.process.send_signal(signal.SIGTERM)
        self.process.communicate(timeout=5)
        self.assertEqual(self.process.returncode, 0)
        self.assertEqual(self.status()["last_exit_code"], -signal.SIGKILL)
        self.assertEqual(self.status()["state"], "stopped")

    def test_both_supervisor_signals_forward_a_graceful_child_interrupt(self):
        for number in (signal.SIGINT, signal.SIGTERM):
            (self.root / "ready").unlink(missing_ok=True)
            (self.root / "signal").unlink(missing_ok=True)
            self.start()
            self.wait_for(lambda: (self.root / "ready").exists())
            self.process.send_signal(number)
            self.process.communicate(timeout=5)
            self.assertEqual(self.process.returncode, 0)
            self.assertEqual((self.root / "signal").read_text(), str(signal.SIGINT))
            self.assertEqual(self.status()["last_exit_code"], 0)

    def test_escaped_binary_and_missing_assets_fail_before_starting_any_child(self):
        binary = self.release / "sim-server"
        outside = self.root / "outside-server"
        binary.rename(outside)
        binary.symlink_to(outside)
        self.start()
        _, errors = self.process.communicate(timeout=5)
        self.assertNotEqual(self.process.returncode, 0)
        self.assertIn("escapes", errors)
        self.assertFalse((self.root / "starts").exists())
        binary.unlink()
        outside.rename(binary)
        (self.release / "static" / "index.html").unlink()
        self.start()
        self.process.communicate(timeout=5)
        self.assertNotEqual(self.process.returncode, 0)
        self.assertFalse((self.root / "starts").exists())
        (self.release / "static" / "index.html").symlink_to(binary)
        self.start()
        self.process.communicate(timeout=5)
        self.assertNotEqual(self.process.returncode, 0)
        self.assertFalse((self.root / "starts").exists())


if __name__ == "__main__":
    unittest.main()
