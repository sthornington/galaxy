"""CPU-only tests for fail-closed projection validation and evidence capture."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("projection_runner",
    Path(__file__).resolve().parents[1] / "scripts/validate-projection.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def measurement(label="maze", steps=20):
    return {"case": label, "steps": steps, "spacing_m": .0015, "base_dt_s": .001,
            "time_s": 0 if label in RUNNER.PROBES else steps * .001,
            "completed_base_steps": 0 if label in RUNNER.PROBES else steps,
            "total_substeps": 0 if label in RUNNER.PROBES else steps,
            "pressure_tolerance": 1e-5, "pressure_relative_residual": 1e-6, "wall_mask": 63,
            "flags": 0, "first_warning_flags": 0, "first_warning_time_s": -1,
            "volume_warning_fraction": .03, "flip_ratio": .95, "markers_per_axis": 2,
            "wall_violations": 0, "relative_mass_error": 0, "viscosity_m2_s": 1e-6,
            "max_dimensionless_divergence_seen": 1e-6,
            "max_projection_relative_residual_seen": 1e-6, "max_volume_error_seen": .01,
            "initial_total_energy_J": .03, "total_energy_J": .029,
            "max_relative_total_energy_gain_seen": 0,
            "max_wall_normal_speed_m_s": 0, "particles": 100,
            "advance_wall_s": .01, "particles_below_last_baffle": 10,
            "center_of_mass_error_m": 1e-6, "max_velocity_error_m_s": 1e-10,
            "hydrostatic_pressure_relative_error": .01, "hydrostatic_max_speed": 1e-5,
            "operator_symmetry_error": 1e-14, "manufactured_pressure_relative_error": 1e-7,
            "projection_reduction_ratio": 1e-7}


def result(record):
    return {"exit_code": 0, "timed_out": False, "interrupted": False, "wall_s": 1,
            "measurement": record, "json_records": [record]}


class ProjectionRunnerTests(unittest.TestCase):
    def test_current_catalog_is_apic_m3_warp_multigrid_not_legacy_flip(self):
        self.assertTrue(RUNNER.matches_catalog(3, "apic", "warp", "multigrid"))
        for values in [(2, "flip", None, None), (2, "apic", "warp", "multigrid"),
                       (3, "apic", "atomic", "multigrid"), (3, "apic", "warp", "jacobi")]:
            self.assertFalse(RUNNER.matches_catalog(*values))

    def test_rollback_contract_includes_nonzero_affine_state_and_accepted_prefix(self):
        record = {**measurement("rollback", 1), "rollback_case_count": 2,
                  "pressure_rejection_flags": 2048, "prefix_cap_flags": 64, "prefix_time_s": .001,
                  **{key: True for key in ["pressure_failure_state_unchanged", "pressure_terminal_retry_unchanged",
                    "prefix_accepted_before_cap", "prefix_affine_nonzero", "prefix_terminal_retry_unchanged"]}}
        case = RUNNER.CONTRACT_CASES["rollback"]
        self.assertEqual(RUNNER.assess("rollback", case, result(record), transfer="apic"), [])
        for change in [{"prefix_affine_nonzero": False}, {"prefix_time_s": 0}, {"prefix_time_s": .05},
                       {"pressure_rejection_flags": 4096}, {"prefix_cap_flags": 2048},
                       {"pressure_failure_state_unchanged": False}]:
            self.assertTrue(RUNNER.assess("rollback", case, result({**record, **change}), transfer="apic"))

    def test_multigrid_requires_same_operator_fixed_spd_and_component_coverage(self):
        record = {**measurement("multigrid_components", 1), "pressure_preconditioner": "aggregation_vcycle_test",
                  "multigrid_galerkin_error": 0, "multigrid_fine_operator_error": 1e-14,
                  "multigrid_symmetry_error": 1e-14, "multigrid_linearity_error": 1e-14,
                  "multigrid_min_rayleigh": .5, "multigrid_free_rows": 20, "multigrid_omitted_rows": 4,
                  "multigrid_repeat_bytes_equal": True}
        case = RUNNER.MG_CASES["multigrid_components"]
        check = lambda data: RUNNER.assess("multigrid_components", case, result(data), transfer="apic", preconditioner="multigrid")
        self.assertEqual(check(record), [])
        for change in [{"pressure_preconditioner": "diagonal_jacobi"}, {"multigrid_galerkin_error": 1e-9},
                       {"multigrid_symmetry_error": 1e-9}, {"multigrid_min_rayleigh": 0},
                       {"multigrid_omitted_rows": 0}, {"multigrid_omitted_rows": 21},
                       {"multigrid_repeat_bytes_equal": False}]:
            self.assertTrue(check({**record, **change}))

    def test_warp_deposit_requires_correct_variant_and_exact_complete_probe(self):
        record = {**measurement("warp_scatter", 1), "p2g_aggregation_scheme": "mapped_node_warp_tree_test",
                  "p2g_group_probe_case_count": 44, "p2g_group_probe_max_absolute_error": 0}
        case = RUNNER.P2G_CASES["warp_scatter"]
        self.assertEqual(RUNNER.assess("warp_scatter", case, result(record), transfer="apic", p2g="warp"), [])
        for change in [{"p2g_aggregation_scheme": "particle_atomic"}, {"p2g_aggregation_scheme": None},
                       {"p2g_group_probe_case_count": 43}, {"p2g_group_probe_max_absolute_error": 1e-8}]:
            self.assertTrue(RUNNER.assess("warp_scatter", case, result({**record, **change}), transfer="apic", p2g="warp"))

    def test_sanitizer_requires_explicit_zero_error_and_leak_summaries(self):
        clean = "========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR SUMMARY: 0 errors\n"
        self.assertEqual(RUNNER.sanitizer_failures(clean, "memcheck"), [])
        self.assertEqual(RUNNER.sanitizer_failures(clean, "synccheck"), [])
        for log in ["", clean.replace("0 errors", "1 errors"), clean + "========= ERROR SUMMARY: 3 errors\n",
                    clean.replace("0 bytes", "8 bytes"), "========= ERROR SUMMARY: 0 errors\n"]:
            self.assertTrue(RUNNER.sanitizer_failures(log, "memcheck"))

    def test_predeclared_fixtures_pass(self):
        for label, case in RUNNER.CASES.items():
            self.assertEqual(RUNNER.assess(label, case, result(measurement(label, case[0]))), [])

    def test_rejects_incomplete_wrong_method_or_recovered_warning(self):
        for change in [{"steps": 19}, {"time_s": .019}, {"completed_base_steps": 19},
                       {"total_substeps": 19}, {"total_substeps": 20.1}, {"pressure_tolerance": 1e-3},
                       {"volume_warning_fraction": .1}, {"flip_ratio": 0}, {"markers_per_axis": 1},
                       {"viscosity_m2_s": 1e-4}, {"flags": 4096}, {"wall_violations": 1},
                       {"first_warning_flags": 4096}, {"first_warning_time_s": .001},
                       {"max_volume_error_seen": .030001}, {"relative_mass_error": 1e-8},
                       {"max_projection_relative_residual_seen": .0001},
                       {"max_dimensionless_divergence_seen": .001},
                       {"initial_total_energy_J": 0}, {"total_energy_J": .04},
                       {"max_relative_total_energy_gain_seen": .011},
                       {"max_wall_normal_speed_m_s": .01}, {"particles": 0},
                       {"particles": True}, {"flags": False}, {"advance_wall_s": 0},
                       {"advance_wall_s": 3}, {"max_volume_error_seen": float("nan")}]:
            with self.subTest(change=change):
                self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], result({**measurement(), **change})))
        for change in [{"exit_code": 1}, {"timed_out": True}, {"interrupted": True}]:
            self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], {**result(measurement()), **change}))

    def test_missing_and_nonfinite_evidence_fail_closed(self):
        for field in measurement():
            if field in {"center_of_mass_error_m", "max_velocity_error_m_s", "hydrostatic_pressure_relative_error",
                         "hydrostatic_max_speed", "operator_symmetry_error", "manufactured_pressure_relative_error",
                         "projection_reduction_ratio", "particles_below_last_baffle"}:
                continue
            record = measurement()
            del record[field]
            self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], result(record)), field)
        for invalid in ["NaN", "Infinity", "1e999"]:
            parsed = RUNNER.BENCH.measurements('{"bad":' + invalid + '}\n' + json.dumps(measurement()))
            run = {**result(parsed[-1]), "json_records": parsed}
            self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], run))
            json.dumps(run, allow_nan=False)

    def test_method_specific_and_full_horizon_checks(self):
        for label, change in [("freefall", {"center_of_mass_error_m": .001}),
                              ("freefall", {"max_velocity_error_m_s": .001}),
                              ("hydrostatic", {"hydrostatic_pressure_relative_error": .1}),
                              ("hydrostatic", {"hydrostatic_max_speed": .01}),
                              ("manufactured", {"operator_symmetry_error": .01}),
                              ("manufactured", {"manufactured_pressure_relative_error": .01}),
                              ("project", {"projection_reduction_ratio": .01}),
                              ("prescribed", {"max_velocity_error_m_s": 1e-5})]:
            case = RUNNER.CASES[label]
            self.assertTrue(RUNNER.assess(label, case, result({**measurement(label, case[0]), **change})))
        early = result({**measurement(), "particles_below_last_baffle": 0})
        self.assertEqual(RUNNER.assess("maze", RUNNER.CASES["maze"], early), [])
        self.assertTrue(RUNNER.assess("maze", (500, .0015, .001), early, True))
        full = result(measurement(steps=500))
        self.assertEqual(RUNNER.assess("maze", (500, .0015, .001), full, True), [])

    def test_marker_refinement_is_explicit_and_keeps_pressure_and_volume_limits(self):
        refined = result({**measurement(), "markers_per_axis": 3})
        self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], refined))
        self.assertEqual(RUNNER.assess("maze", RUNNER.CASES["maze"], refined, markers_per_axis=3), [])
        invalid = result({**refined["measurement"], "max_volume_error_seen": .04})
        self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], invalid, markers_per_axis=3))

    def test_apic_cannot_silently_claim_a_flip_configuration(self):
        apic = result({**measurement(), "flip_ratio": 0, "transfer_scheme": "apic_test",
                       "advection_scheme": "rt0_test", "pressure_surface_reconstruction": "occupied_cell_faces_test"})
        self.assertEqual(RUNNER.assess("maze", RUNNER.CASES["maze"], apic, transfer="apic"), [])
        self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], apic))
        wrong = result({**apic["measurement"], "transfer_scheme": "pic_flip"})
        self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"], wrong, transfer="apic"))

    def test_apic_physics_requires_the_declared_transport_and_surface_variant(self):
        apic = {**measurement(), "flip_ratio": 0, "transfer_scheme": "apic_test",
                "advection_scheme": "rt0_test", "pressure_surface_reconstruction": "occupied_cell_faces_test"}
        for key, wrong in [("advection_scheme", "trilinear_projected_endpoints"),
                           ("pressure_surface_reconstruction", "cic_half_fraction")]:
            for value in [wrong, None]:
                self.assertTrue(RUNNER.assess("maze", RUNNER.CASES["maze"],
                    result({**apic, key: value}), transfer="apic"))

    def test_apic_transfer_gates_separate_wall_impulse_from_conservation(self):
        base = {**measurement("transfer", 50), "transfer_scheme": "apic_test", "flip_ratio": 0,
                "wall_impulse_present": False, "max_relative_transfer_energy_gain": 1e-8,
                "affine_velocity_max_error_m_s": 1e-7, "affine_matrix_max_error_s_inv": 1e-4,
                "transfer_momentum_relative_error": 1e-6, "transfer_angular_momentum_relative_error": 1e-6}
        case = RUNNER.APIC_CASES["transfer"]
        self.assertEqual(RUNNER.assess("transfer", case, result(base), transfer="apic"), [])
        for change in [{"wall_impulse_present": True}, {"transfer_momentum_relative_error": 1e-3},
                       {"affine_matrix_max_error_s_inv": .01}, {"max_relative_transfer_energy_gain": .001}]:
            self.assertTrue(RUNNER.assess("transfer", case, result({**base, **change}), transfer="apic"))
        wall = {**base, "case": "transfer_wall", "wall_impulse_present": True,
                "transfer_momentum_relative_error": 1, "transfer_angular_momentum_relative_error": 1}
        self.assertEqual(RUNNER.assess("transfer_wall", case, result(wall), transfer="apic"), [])

    def test_support_probe_must_reproduce_old_failure_and_cover_all_queries(self):
        record = {**measurement("support", 1), "transfer_scheme": "apic_test",
                  "support_query_count": 125, "unsupported_queries_four_layers": 20,
                  "unsupported_queries_final_layers": 0, "velocity_extrapolation_layers": 6}
        case = RUNNER.APIC_CASES["support"]
        self.assertEqual(RUNNER.assess("support", case, result(record), transfer="apic"), [])
        for change in [{"support_query_count": 0}, {"unsupported_queries_four_layers": 0},
                       {"unsupported_queries_four_layers": 1.5}, {"unsupported_queries_final_layers": 1}]:
            self.assertTrue(RUNNER.assess("support", case, result({**record, **change}), transfer="apic"))

    def test_real_subprocess_capture_retains_configuration_and_timing(self):
        with tempfile.TemporaryDirectory(prefix="projection-runner-") as name:
            directory = Path(name)
            binary = directory / "cpu-fixture"
            source = directory / "fixture.txt"
            source.write_text("CPU fixture, not a CUDA build\n")
            binary.write_text(f"#!{sys.executable}\nimport json,sys\nr=" + repr(measurement()) +
                "\nr.update(case=sys.argv[1],steps=int(sys.argv[2]),completed_base_steps=int(sys.argv[2]),total_substeps=int(sys.argv[2]),time_s=int(sys.argv[2])*float(sys.argv[4]))\nprint(json.dumps(r))\n")
            binary.chmod(0o700)
            output = directory / "evidence"
            arguments = ["--binary", str(binary), "--source", str(source), "--output", str(output),
                         "--case", "maze", "--repeats", "2", "--full"]
            with patch.object(RUNNER.BENCH, "GPU_LOCK", directory / "lock"), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(RUNNER.main(arguments), 0)
                with self.assertRaises(FileExistsError):
                    RUNNER.main(arguments)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(len(report["runs"]), 2)
            self.assertEqual(len(report["binary"]["sha256"]), 64)
            self.assertEqual(report["summaries"]["maze"]["simulated_seconds_per_wall_second"], 50)
            self.assertTrue((output / "maze-01.stdout").is_file())


if __name__ == "__main__":
    unittest.main()
