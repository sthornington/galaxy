"""CPU-only tests of the liquid acceptance policy (no CUDA initialization)."""
import copy
import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "liquid_runner", Path(__file__).resolve().parents[1] / "scripts" / "validate-liquids.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def measurement(label):
    case, steps, dx, dt, sigma, nu, sound, smoothing = RUNNER.CASES[label]
    return {"case": case, "time_s": steps * dt, "steps": steps, "spacing_m": dx,
            "base_dt_s": dt, "surface_tension_N_m": sigma, "viscosity_m2_s": nu,
            "sound_speed_m_s": sound, "h_ratio": smoothing, "flags": 0,
            "first_warning_flags": 0, "first_warning_time_s": -1,
            "relative_mass_error": 0, "density_error": .001, "max_mach": .001,
            "center_of_mass_error_m": 1e-9, "momentum_error_kg_m_s": 1e-9,
            "max_speed": .001, "max_particle_displacement_m": 1e-6,
            "interior_pressure_Pa": 12.5, "laplace_pressure_Pa": 12.5,
            "relative_rms_radius_change": .001,
            "max_shift_speed_seen_m_s": .01,
            "wall_mask": 63 if label.startswith("maze") else 0,
            "particles_below_last_baffle": 2000, "particles": 9400}


class LiquidAcceptanceTests(unittest.TestCase):
    def test_full_suite_coverage_does_not_depend_on_execution_order(self):
        labels = list(RUNNER.CASES)
        self.assertTrue(RUNNER.covers_full_suite(labels))
        self.assertTrue(RUNNER.covers_full_suite(list(reversed(labels))))
        self.assertFalse(RUNNER.covers_full_suite(labels[:-1]))

    def test_all_physical_fixtures_have_independent_gates(self):
        for label in RUNNER.CASES:
            if label in ("geometry", "step-limit", "wall-pressure", "wall-damping", "transport-constraints", "coincident-pair", "stage-warning", "neighbor-limit", "neighbor-limit-transport", "neighbor-cache"):
                continue
            with self.subTest(label=label):
                self.assertEqual(RUNNER.assess(label, measurement(label), 0), [])

    def test_characterization_exit_zero_does_not_hide_first_warning(self):
        record = measurement("impact")
        record.update(time_s=.001, steps=4, density_error=.0343,
                      flags=16, first_warning_flags=16, first_warning_time_s=.00091)
        failures = RUNNER.assess("impact", record, 0)
        self.assertTrue(any("horizon" in value for value in failures))
        self.assertTrue(any("warning" in value for value in failures))
        self.assertTrue(any("density_error" in value for value in failures))

    def test_final_recovery_does_not_erase_transient_warning(self):
        record = measurement("maze")
        record.update(first_warning_time_s=.0415)
        self.assertTrue(any("transient" in value for value in RUNNER.assess("maze", record, 0)))

    def test_maze_requires_actual_descent(self):
        record = measurement("maze")
        record["particles_below_last_baffle"] = 0
        self.assertTrue(any("baffle" in value for value in RUNNER.assess("maze", record, 0)))
        record = measurement("maze")
        self.assertTrue(any("walls" in value for value in RUNNER.assess("maze", {**record, "wall_mask": 55}, 0)))

    def test_transport_conservation_must_actually_exercise_redistribution(self):
        record = measurement("transport-momentum")
        self.assertEqual(RUNNER.assess("transport-momentum", record, 0), [])
        for change in [{"max_shift_speed_seen_m_s": 0}, {"momentum_error_kg_m_s": 1e-6}]:
            self.assertTrue(RUNNER.assess("transport-momentum", {**record, **change}, 0))

    def test_old_failed_laplace_result_is_rejected_independently(self):
        record = measurement("laplace")
        record.update(interior_pressure_Pa=13.55411, max_speed=.0492232,
                      momentum_error_kg_m_s=1.059184e-7, relative_rms_radius_change=.00100485)
        failures = RUNNER.assess("laplace", record, 0)
        self.assertTrue(any("max_speed" in value for value in failures))
        self.assertTrue(any("momentum" in value for value in failures))
        self.assertFalse(any("pressure error" in value for value in failures))

    def test_required_measurements_cannot_be_nan_missing_or_wrong_config(self):
        baseline = measurement("laplace")
        for key in baseline:
            with self.subTest(key=key):
                record = copy.deepcopy(baseline)
                if key in {"center_of_mass_error_m", "max_particle_displacement_m",
                           "particles_below_last_baffle", "particles", "max_shift_speed_seen_m_s", "wall_mask"}:
                    continue  # not a static isolated sphere gate
                record.pop(key)
                self.assertTrue(RUNNER.assess("laplace", record, 0))
        for change in [{"max_speed": float("nan")}, {"density_error": float("inf")},
                       {"sound_speed_m_s": 200}, {"surface_tension_N_m": 0},
                       {"laplace_pressure_Pa": 0}]:
            self.assertTrue(RUNNER.assess("laplace", {**baseline, **change}, 0))

    def test_native_failure_remains_failure_with_good_measurement(self):
        self.assertTrue(RUNNER.assess("laplace", measurement("laplace"), 1))
        self.assertTrue(RUNNER.assess("impact", None, 0))

    def test_geometry_and_accepted_prefix_contracts(self):
        self.assertEqual(RUNNER.assess("geometry", {
            "case": "geometry", "cpu_only": True, "face_probes": 21}, 0), [])
        self.assertEqual(RUNNER.assess("step-limit", {
            "case": "step_limit", "accepted_prefix_time_s": .000039,
            "flags": 64, "substeps": 1}, 0), [])
        self.assertTrue(RUNNER.assess("step-limit", {
            "case": "step_limit", "accepted_prefix_time_s": 0,
            "flags": 64, "substeps": 1}, 0))

    def test_signed_wall_pressure_cannot_have_a_spurious_rest_force(self):
        for gauge in (-100, 100):
            record = {"case": "wall_pressure", "gauge_pressure_Pa": gauge,
                      "max_acceleration": 6.7e-5, "max_density_rate": 0, "flags": 0}
            self.assertEqual(RUNNER.assess("wall-pressure", record, 0), [])
            record["max_acceleration"] = 3.985
            self.assertTrue(RUNNER.assess("wall-pressure", record, 0))

    def test_dense_neighbor_failure_is_required(self):
        record = {"case": "neighbor_limit", "particles": 17256, "flags": 5, "max_neighbors": 512}
        self.assertEqual(RUNNER.assess("neighbor-limit", record, 0), [])
        self.assertTrue(RUNNER.assess("neighbor-limit", {**record, "flags": 0}, 0))
        self.assertTrue(RUNNER.assess("neighbor-limit", {**record, "particles": 100}, 0))
        self.assertEqual(RUNNER.assess("neighbor-limit-transport", record, 0), [])
        self.assertTrue(RUNNER.assess("neighbor-limit-transport", {**record, "flags": 0}, 0))

    def test_cache_gate_requires_order_overflow_and_stage_rebuild(self):
        record = {"case": "neighbor_cache", "passes": 4, "rows_checked": 4000,
                  "overflow_rows": 1000, "support_shells_and_coincidence": True,
                  "stage_rebuild": True}
        self.assertEqual(RUNNER.assess("neighbor-cache", record, 0), [])
        for change in [{"passes": 3}, {"rows_checked": 0}, {"overflow_rows": 0},
                       {"support_shells_and_coincidence": False}, {"stage_rebuild": False}]:
            self.assertTrue(RUNNER.assess("neighbor-cache", {**record, **change}, 0))
        self.assertTrue(RUNNER.assess("neighbor-cache", record, 1))

    def test_wall_acoustic_damping_cannot_inject_energy(self):
        record = {"case": "wall_damping", "cpu_only": True, "power_probes": 9317,
                  "max_positive_power": 8.65e-17, "max_relative_power_error": 2.01e-7}
        self.assertEqual(RUNNER.assess("wall-damping", record, 0), [])
        self.assertTrue(RUNNER.assess("wall-damping", {**record, "max_positive_power": .001}, 0))
        self.assertTrue(RUNNER.assess("wall-damping", {**record, "power_probes": 1}, 0))

    def test_only_accepted_force_stage_warnings_are_latched(self):
        record = {"case": "stage_warning", "time_s": .00001, "accepted_flags": 128,
                  "rejected_flags": 0, "accepted_substeps": 1, "rejected_substeps": 2,
                  "accepted_transport_flags": 1024, "rejected_transport_flags": 0}
        self.assertEqual(RUNNER.assess("stage-warning", record, 0), [])
        for change in [{"accepted_flags": 0}, {"rejected_flags": 128},
                       {"rejected_substeps": 1}, {"time_s": 0},
                       {"accepted_transport_flags": 0}, {"rejected_transport_flags": 1024}]:
            self.assertTrue(RUNNER.assess("stage-warning", {**record, **change}, 0))

    def test_transport_constraint_intersections_do_not_move_surface_normally(self):
        record = {"case": "transport_constraints", "cpu_only": True, "constraint_probes": 81,
                  "rank_checks": [1, 2, 3], "max_normal_residual": 1e-7, "max_norm_increase": 0}
        self.assertEqual(RUNNER.assess("transport-constraints", record, 0), [])
        for change in [{"rank_checks": [1]}, {"max_normal_residual": .01},
                       {"max_norm_increase": .01}, {"constraint_probes": 0}]:
            self.assertTrue(RUNNER.assess("transport-constraints", {**record, **change}, 0))

    def test_coincident_pair_requires_real_gpu_finite_force_and_dissipative_exchange(self):
        record = {"case": "coincident_pair", "cpu_only": False, "pair_probes": 504,
                  "gpu_rhs_finite": True, "gpu_particles": 100, "gpu_pair_distance_m": 0,
                  "flags": 0, "max_positive_diffusion_power": 0,
                  "max_relative_contraction_error": 1e-7, "max_pair_exchange_imbalance": 0,
                  "max_relative_kernel_factor_error": 2e-6, "max_kernel_roundoff_bound_ratio": .25,
                  "raw_force_resultant_N": 1e-10, "relative_mass_error": 0}
        self.assertEqual(RUNNER.assess("coincident-pair", record, 0), [])
        for change in [{"cpu_only": True}, {"gpu_rhs_finite": False}, {"pair_probes": 0},
                       {"gpu_particles": 1}, {"gpu_pair_distance_m": 1e-9}, {"flags": 1},
                       {"max_positive_diffusion_power": 1e-10}, {"max_relative_contraction_error": 1e-4},
                       {"max_kernel_roundoff_bound_ratio": 2}, {"max_relative_kernel_factor_error": float("nan")},
                       {"max_pair_exchange_imbalance": 1e-5}, {"raw_force_resultant_N": 1e-6},
                       {"relative_mass_error": 1e-4}]:
            self.assertTrue(RUNNER.assess("coincident-pair", {**record, **change}, 0))


if __name__ == "__main__":
    unittest.main()
