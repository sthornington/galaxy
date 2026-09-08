"""CPU-only A/B orchestration tests; executable fixtures never initialize CUDA."""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-liquids.py"
SPEC = importlib.util.spec_from_file_location("liquid_benchmark", SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def record(label="maze", steps=40):
    case = BENCH.CASES[label].copy()
    case[1] = steps
    return {"case": case[0], "steps": steps, "time_s": steps * case[3],
            **dict(zip(["spacing_m", "base_dt_s", "surface_tension_N_m", "viscosity_m2_s",
                        "sound_speed_m_s", "h_ratio"], case[2:])),
            "wall_mask": {"maze": 63, "impact": 55, "capillary": 0}[label],
            "particles": 100, "walls": 100 if label != "capillary" else 0,
            "substeps": steps * 2, "flags": 0, "first_warning_flags": 0,
            "first_warning_time_s": -1, "density_error": .001, "max_mach": .01,
            "relative_mass_error": 0, "sample_fnv1a64": "1234abc",
            "interior_pressure_Pa": 12.5, "laplace_pressure_Pa": 12.5,
            "max_speed": .003, "momentum_error_kg_m_s": 1e-9,
            "relative_rms_radius_change": .001, "particles_below_last_baffle": 10}


def result(measurement):
    return {"exit_code": 0, "timed_out": False, "interrupted": False,
            "wall_s": 2.0, "measurement": measurement, "json_records": [measurement]}


class BenchmarkTests(unittest.TestCase):
    def test_assessment_rejects_warning_recovery_incomplete_and_invalid_values(self):
        base = record()
        self.assertEqual(BENCH.assess("maze", BENCH.CASES["maze"], result(base), False), [])
        for change in [{"flags": 16}, {"first_warning_time_s": .001}, {"steps": 39},
                       {"time_s": .005}, {"sound_speed_m_s": 40}, {"particles": 0},
                       {"density_error": .02}, {"max_mach": .1}, {"relative_mass_error": 1e-12},
                       {"max_mach": float("nan")}, {"flags": False}, {"sample_fnv1a64": ""}]:
            with self.subTest(change=change):
                self.assertTrue(BENCH.assess("maze", BENCH.CASES["maze"], result({**base, **change}), False))
        for change in [{"exit_code": 1}, {"timed_out": True}, {"interrupted": True}]:
            self.assertTrue(BENCH.assess("maze", BENCH.CASES["maze"], {**result(base), **change}, False))

    def test_full_gates_and_short_transient_are_not_confused(self):
        short = record("capillary")
        short["max_speed"] = .015
        self.assertEqual(BENCH.assess("capillary", BENCH.CASES["capillary"], result(short), False), [])
        full_case = BENCH.CASES["capillary"].copy()
        full_case[:2] = ["catalog_capillary", 600]
        full = {**record("capillary", 600), "case": "catalog_capillary"}
        self.assertEqual(BENCH.assess("capillary", full_case, result(full), True), [])
        for change in [{"max_speed": .005}, {"interior_pressure_Pa": 14}, {"momentum_error_kg_m_s": 1e-7}]:
            self.assertTrue(BENCH.assess("capillary", full_case, result({**full, **change}), True))
        maze_case = BENCH.CASES["maze"].copy()
        maze_case[1] = 2000
        self.assertTrue(BENCH.assess("maze", maze_case, result({**record("maze", 2000), "particles_below_last_baffle": 0}), True))

    def test_exact_comparison_never_ignores_hash_or_physical_summary(self):
        original = record()
        self.assertEqual(BENCH.compare(original, {**original, "advance_wall_s": .5}), [])
        self.assertEqual(BENCH.compare({**original, "advance_wall_s": 1}, {**original, "advance_wall_s": .5}), [])
        for change in [{"sample_fnv1a64": "1234abd"}, {"substeps": 81}, {"density_error": .00100001}]:
            self.assertTrue(BENCH.compare(original, {**original, **change}))
        missing = original.copy()
        del missing["particles"]
        self.assertTrue(BENCH.compare(original, missing))

    def test_timing_selection_is_paired_and_does_not_mix_metrics(self):
        a = result({**record(), "advance_wall_s": 2})
        b = result({**record(), "advance_wall_s": 1})
        a["wall_s"], b["wall_s"] = 4, 3
        summary = BENCH.summarize([(a, b)] * 3, "auto", .03)
        self.assertEqual(summary["metric"], "advance_wall_s")
        self.assertEqual(summary["paired_speedup_median"], 2)
        old = result(record())
        old["wall_s"] = 4
        fallback = BENCH.summarize([(old, b), (a, b)], "auto", .03)
        self.assertEqual(fallback["metric"], "wall_s")
        self.assertEqual(fallback["paired_speedups"], [4 / 3, 4 / 3])
        with self.assertRaises(ValueError):
            BENCH.summarize([(old, b)], "advance", .03)
        self.assertTrue(BENCH.summarize([(b, a)], "auto", .03)["regression"])

    def test_nonfinite_json_cannot_break_atomic_report_or_pass(self):
        for invalid in ["NaN", "Infinity", "1e999"]:
            records = BENCH.measurements('{"max_speed":' + invalid + '}\n' + json.dumps(record()))
            actual = {**result(records[-1]), "json_records": records}
            self.assertTrue(BENCH.assess("maze", BENCH.CASES["maze"], actual, False))
            json.dumps(actual, allow_nan=False)

    def fixtures(self, directory, candidate_override=None):
        paths = []
        for side in ["reference", "candidate"]:
            path = directory / side
            # Data-only generated CPU executables implement the native CLI shape.
            program = f"#!{sys.executable}\nimport json,sys\n"
            program += "case,n,dx,dt,sigma,nu,c,h=sys.argv[1:9]\nn=int(n);dt=float(dt)\n"
            program += "r=" + repr(record()) + "\n"
            program += "r.update(case=case,steps=n,time_s=n*dt,substeps=n*2,spacing_m=float(dx),base_dt_s=dt,surface_tension_N_m=float(sigma),viscosity_m2_s=float(nu),sound_speed_m_s=float(c),h_ratio=float(h),wall_mask=63 if 'maze' in case else (55 if 'impact' in case else 0))\n"
            if side == "candidate" and candidate_override:
                program += "r.update(" + repr(candidate_override) + ")\n"
            program += "print(json.dumps(r),flush=True)\n"
            path.write_text(program)
            path.chmod(0o700)
            paths.append(path)
        source = directory / "frozen-source.cu"
        source.write_text("// CPU fixture provenance, not a CUDA build\n")
        return ["--reference", str(paths[0]), "--candidate", str(paths[1]),
                "--reference-source", str(source), "--candidate-source", str(source)]

    def invoke(self, directory, arguments):
        with patch.object(BENCH, "GPU_LOCK", directory / "private.lock"), \
                contextlib.redirect_stdout(io.StringIO()):
            return BENCH.main(arguments)

    def test_real_cpu_executables_alternate_and_preserve_provenance_and_raw_outputs(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            output = directory / "report"
            code = self.invoke(directory, self.fixtures(directory) + ["--output", str(output),
                "--case", "maze", "--warmups", "1", "--repeats", "2", "--max-slowdown", "10"])
            self.assertEqual(code, 0)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual([r["side"] for r in report["runs"]],
                             ["reference", "candidate", "reference", "candidate", "candidate", "reference"])
            self.assertEqual(len(report["summaries"]["maze"]["paired_speedups"]), 2)
            self.assertEqual(report["summaries"]["maze"]["metric"], "wall_s")
            self.assertEqual(len(report["binaries"]["reference"]["binary"]["sha256"]), 64)
            self.assertEqual(len(report["binaries"]["candidate"]["sources"]), 1)
            self.assertTrue((output / "maze-repeat-01-candidate.stdout").is_file())
            self.assertEqual(report["runs"][0]["json_records"][0]["sample_fnv1a64"], "1234abc")

    def test_real_cpu_mismatch_stops_sweep_and_preserves_failure(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            output = directory / "report"
            code = self.invoke(directory, self.fixtures(directory, {"sample_fnv1a64": "bad"}) +
                ["--output", str(output), "--case", "maze", "--warmups", "0", "--repeats", "2"])
            self.assertEqual(code, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(len(report["runs"]), 2)
            self.assertTrue(any("sample_fnv1a64" in text for text in report["failures"]))

    def test_exit_failure_cannot_pass_even_with_complete_valid_json(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            output = directory / "report"
            arguments = self.fixtures(directory)
            with (directory / "candidate").open("a") as script:
                script.write("sys.exit(1)\n")
            code = self.invoke(directory, arguments + ["--output", str(output), "--case", "maze", "--warmups", "0"])
            self.assertEqual(code, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["runs"][-1]["exit_code"], 1)
            self.assertEqual(report["runs"][-1]["measurement"]["steps"], 40)
            self.assertEqual(report["status"], "failed")

    def test_performance_regression_sets_failure_status_and_keeps_summary(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            output = directory / "report"
            arguments = self.fixtures(directory)
            def fake_capture(command, _timeout):
                side = Path(command[0]).name
                return {**result(record()), "command": command, "stdout": json.dumps(record()), "stderr": "",
                        "wall_s": 1.0 if side == "reference" else 2.0}
            with patch.object(BENCH, "capture", side_effect=fake_capture):
                code = self.invoke(directory, arguments + ["--output", str(output), "--case", "maze",
                    "--warmups", "0", "--repeats", "2"])
            self.assertEqual(code, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["summaries"]["maze"]["regression"])
            self.assertEqual(report["summaries"]["maze"]["paired_speedup_median"], .5)

    def test_interrupted_capture_is_persisted_and_not_counted_as_measurement(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            output = directory / "report"
            arguments = self.fixtures(directory)
            interrupted = {"command": ["fake"], "exit_code": -9, "timed_out": False,
                           "interrupted": True, "wall_s": .1, "stdout": "partial\n", "stderr": ""}
            with patch.object(BENCH, "capture", return_value=interrupted):
                code = self.invoke(directory, arguments + ["--output", str(output), "--case", "maze"])
            self.assertEqual(code, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["runs"][0]["interrupted"])
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["summaries"], {})

    def test_lock_conflict_launches_nothing_and_leaves_no_output(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            arguments = self.fixtures(directory)
            output = directory / "report"
            with (directory / "private.lock").open("w") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(BENCH, "capture") as capture:
                    with self.assertRaisesRegex(RuntimeError, "owns the GPU lock"):
                        self.invoke(directory, arguments + ["--output", str(output)])
                    capture.assert_not_called()
                self.assertFalse(output.exists())

    def test_timeout_reaps_owned_process_and_keeps_partial_output(self):
        command = [sys.executable, "-c", "import os,time;print(os.getpid(),flush=True);time.sleep(60)"]
        actual = BENCH.capture(command, .15)
        self.assertTrue(actual["timed_out"])
        self.assertNotEqual(actual["exit_code"], 0)
        self.assertLess(actual["wall_s"], 5)
        pid = int(actual["stdout"].strip())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_changed_inputs_and_nonregular_sources_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="liquid-ab-test-") as name:
            directory = Path(name)
            source = directory / "source.cu"
            source.write_text("before")
            fingerprint = BENCH.fingerprint(source)
            source.write_text("after")
            with self.assertRaisesRegex(RuntimeError, "input changed"):
                BENCH.unchanged([fingerprint])
            with self.assertRaises(ValueError):
                BENCH.fingerprint(directory)


if __name__ == "__main__":
    unittest.main()
