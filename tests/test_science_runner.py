"""Portable contract tests: validation orchestration must not need a GPU."""
import contextlib
import fcntl
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate-science.py"
SPEC = importlib.util.spec_from_file_location("science_runner", SCRIPT)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class ScienceRunnerTests(unittest.TestCase):
    def invoke(self, arguments, capture):
        with patch("sys.argv", [str(SCRIPT), *arguments]), \
                patch.object(RUNNER, "capture", side_effect=capture), \
                patch.object(RUNNER, "gpu_validation_lock", return_value=contextlib.nullcontext()), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            RUNNER.main()

    def test_lock_denial_closes_handle_before_any_command_or_output(self):
        # Exercise real flock semantics on a private file, never the GPU lock
        # used by an independently running scientific validation process.
        with tempfile.TemporaryDirectory(prefix="galaxy-science-lock-test-") as directory:
            path = Path(directory) / "private.lock"
            output = Path(directory) / "evidence"
            with path.open("a", encoding="utf-8") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                contender = path.open("a", encoding="utf-8")
                try:
                    stderr = io.StringIO()
                    with patch("sys.argv", [str(SCRIPT), "--output", str(output)]), \
                            patch.object(RUNNER, "open", return_value=contender, create=True), \
                            patch.object(RUNNER, "capture") as capture, \
                            contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as failure:
                            RUNNER.main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn("already owns the GPU lock", stderr.getvalue())
                    self.assertTrue(contender.closed)
                    capture.assert_not_called()
                    self.assertFalse(output.exists())
                finally:
                    contender.close()

    def test_setup_failure_releases_lock_before_validation_try_block(self):
        with tempfile.TemporaryDirectory(prefix="galaxy-science-lock-test-") as directory:
            path = Path(directory) / "private.lock"
            acquired = path.open("a", encoding="utf-8")
            try:
                with patch("sys.argv", [str(SCRIPT), "--output", directory]), \
                        patch.object(RUNNER, "open", return_value=acquired, create=True), \
                        patch.object(RUNNER, "capture") as capture, \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(FileExistsError):
                        RUNNER.main()
                self.assertTrue(acquired.closed)
                capture.assert_not_called()
                # A second independent open can immediately acquire the file.
                with path.open("a", encoding="utf-8") as next_owner:
                    fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                acquired.close()

    def test_invalid_limits_fail_before_running_commands(self):
        for arguments in (["--max-p99", "nan"], ["--max-force-error", "-1"],
                          ["--timesteps", "0.3"], ["--max-substeps", "129"],
                          ["--isolate-galaxy", "-1"]):
            with self.subTest(arguments=arguments):
                with self.assertRaises(SystemExit) as failure:
                    self.invoke(arguments, lambda command: self.fail(f"ran {command}"))
                self.assertEqual(failure.exception.code, 2)

    def test_isolation_and_cap_gates_are_forwarded_and_recorded(self):
        commands = []

        def capture(command):
            commands.append(command)
            records = [
                {"kind": "epoch", "sim_time_myr": 20.0},
                {"kind": "timestep", "required_substeps": 5,
                 "selected_substeps": 6, "timestep_limited_steps": 0},
            ] if command[0].endswith("solver_diag") else []
            return {"command": command, "exit_code": 0,
                    "stdout": "\n".join(json.dumps(r) for r in records), "stderr": ""}

        with tempfile.TemporaryDirectory(prefix="galaxy-science-test-") as directory:
            output = Path(directory) / "evidence"
            self.invoke(["--output", str(output), "--no-build", "--timesteps", "0.2",
                         "--isolate-galaxy", "0", "--max-substeps", "32",
                         "--fail-on-timestep-limit"], capture)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["convergence"][0]["timestep_limits"][0]
                             ["timestep_limited_steps"], 0)
            diagnostic = next(c for c in commands if c[0].endswith("solver_diag"))
            for flag in ["--isolate-galaxy", "--max-substeps", "--fail-on-timestep-limit", "--newtonian"]:
                self.assertIn(flag, diagnostic)
            self.assertTrue((output / "convergence-0.stdout").exists())

    def test_failed_force_gate_preserves_evidence_and_stops_sweep(self):
        commands = []

        def capture(command):
            commands.append(command)
            failed = command[0].endswith("force_check")
            return {"command": command, "exit_code": int(failed),
                    "stdout": "measured error", "stderr": "force gate failed" if failed else ""}

        with tempfile.TemporaryDirectory(prefix="galaxy-science-test-") as directory:
            output = Path(directory) / "evidence"
            with self.assertRaisesRegex(RuntimeError, "force failed"):
                self.invoke(["--output", str(output), "--no-build"], capture)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual((output / "force.stderr").read_text(), "force gate failed")
            self.assertFalse(any(c[0].endswith("solver_diag") for c in commands))


if __name__ == "__main__":
    unittest.main()
