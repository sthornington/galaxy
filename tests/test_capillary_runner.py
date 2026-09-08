"""CPU-only acceptance-gate tests; synthetic records are not solver evidence."""
import copy
import importlib.util
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("capillary_runner", ROOT / "scripts/validate-capillary.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def run_fixture(label):
    case, steps, spacing, dt = RUNNER.CASES[label]
    radius, sigma, rho = RUNNER.RADIUS, RUNNER.SIGMA, RUNNER.RHO
    area = 4 * math.pi * radius ** 2 * 1.01
    mass = .002
    interface_volume = 4 * math.pi * radius ** 3 / 3
    initial_energy = sigma * area + (mass * RUNNER.float32(9.81) * .012 if case == "impact" else 0)
    error = .12 if label.endswith("r8") else .03 if label.endswith("r16") else .04
    curvature = 2 / radius * (1 + error)
    records = []
    scale = radius * radius / 5
    for i in range(steps + 1 if steps else 0):
        q = .02 * math.cos(2 * math.pi * i * dt / RUNNER.PERIOD) if case == "oscillation" else 0
        covariance = [scale * (1 - q), 0, 0, 0, scale * (1 + 2 * q), 0, 0, 0, scale * (1 - q)]
        records.append({"kind": "sample", "time_s": i * dt, "completed_base_steps": i,
                        "interface_cells": 100, "normal_divergence_cells": 0, "projected_hessian_cells": 100,
                        "oriented_height_cells": 0, "curvature_fallback_cells": 0,
                        "cartesian_height_cells": 0, "tangent_height_cells": 0,
                        "flags": 0, "pressure_relative_residual": 1e-7, "relative_volume_error": .001,
                        "covariance_m2": covariance, "momentum_kg_m_s": [0, 0, 0],
                        "center_of_mass_m": [.012] * 3, "max_speed_m_s": 1e-7,
                        "mass_kg": mass, "kinetic_energy_J": 0, "surface_area_m2": area,
                        "interface_volume_m3": interface_volume,
                        "initial_interface_volume_m3": interface_volume,
                        "relative_interface_volume_error": 0,
                        "surface_energy_J": sigma * area, "total_energy_J": initial_energy,
                        "core_pressure_Pa": 0 if i == 0 else 2 * sigma / radius * (1 + error)})
    summary = {"kind": "summary", "case": case, "config_abi_version": 2, "diagnostics_abi_version": 4,
               "steps": steps, "completed_base_steps": steps, "total_substeps": steps * 2, "time_s": steps * dt,
               "markers_per_axis": 3, "wall_mask": 63, "flip_ratio": 0, "flags": 0,
               "first_warning_flags": 0, "first_warning_time_s": -1, "wall_violations": 0,
               "timestep_cap_hits": 0, "spacing_m": spacing, "base_dt_s": dt,
               "surface_tension_n_m": sigma, "density_kg_m3": rho, "viscosity_m2_s": RUNNER.NU,
               "radius_m": radius, "pressure_tolerance": 1e-5, "volume_warning_fraction": .03,
               "max_projection_relative_residual_seen": 1e-7, "max_dimensionless_divergence_seen": 1e-7,
               "max_volume_error_seen": .001, "max_relative_total_energy_gain_seen": 0,
               "max_interface_volume_error_seen": 0,
               "interface_volume_m3": interface_volume,
               "initial_interface_volume_m3": interface_volume,
               "relative_interface_volume_error": 0,
               "interface_geometry": "two_sign_particle_corrected_advected_level_set",
               "ellipsoid_interface_initialized": case == "oscillation",
               "relative_mass_error": 0, "particles": 1000, "interface_cells": 100,
               "curvature_fallback_cells": 0, "surface_area_m2": area, "surface_energy_J": sigma * area,
               "curvature_method_schema": 5, "normal_divergence_cells": 0, "oriented_height_cells": 0,
               "projected_hessian_cells": 100, "max_projected_hessian_cells_seen": 100,
               "cartesian_height_cells": 0, "tangent_height_cells": 0, "max_tangent_height_cells_seen": 0,
               "max_oriented_height_cells_seen": 0, "height_curvature_samples": 0,
               "normal_divergence_curvature_samples": 0, "oriented_height_curvature_samples": 0,
               "projected_hessian_curvature_samples": 100,
               "tangent_height_curvature_samples": 0,
               "surface_energy_in_total": True, "interface_curvature_samples": 100,
               "interface_curvature_sum_m_inv": curvature * 100,
               "interface_curvature_sum_squared_m_inv2": curvature ** 2 * 100,
               "advance_completed": True, "capillary_dt_s": .0001,
               "cfl_factor": .5, "pressure_max_iterations": 256, "max_substeps": 64,
               "initial_mass_kg": mass, "initial_total_energy_J": initial_energy,
               "gravity_m_s2": [0, -9.81, 0] if case == "impact" else [0, 0, 0],
               "effective_gravity_m_s2": [0, RUNNER.float32(-9.81), 0] if case == "impact" else [0, 0, 0],
               "domain_size_m": [.06, .06, .03] if case == "impact" else [.024] * 3,
               "droplet_center_m": [.03, .042, .015] if case == "impact" else [.012] * 3,
               "fluid_min_m": [0, 0, 0],
               "fluid_max_m": [.06, .015, .03] if case == "impact" else [.024, .012, .024] if case == "flat" else [.024] * 3,
               "manufactured_pressure_case_count": 2, "balanced_max_speed_m_s": 1e-8,
               "balanced_pressure_relative_error": 1e-7, "positive_and_negative_jump_tested": True,
               "interior_dimensionless_max_curvature": 0, "interior_interface_cells": 100,
               "first_drop_pool_contact_s": math.sqrt(2 * (.042 - radius - .015) / 9.81),
               "initial_drop_particles": 100, "drop_particles_below_initial_pool": 50}
    records.append(summary)
    summary.update(grid_cells=2000, pls_positive_capacity=4096,
                   pls_geometric_particles_carry_material_mass=False,
                   curvature_estimator_alignment_is_hard_guard=False,
                   max_pls_negative_escaped_seen=0, max_pls_positive_escaped_seen=0,
                   max_pls_corrected_grid_nodes_seen=0, max_pls_negative_undercovered_cells_seen=0,
                   max_abs_pls_correction_volume_change_seen=0, max_abs_pls_correction_area_change_seen=0)
    for row in records:
        passes = 2 if row["time_s"] > 0 else 0
        row.update(pls_negative_escaped=0, pls_positive_escaped=0, pls_corrected_grid_nodes=0,
                   pls_positive_tracers=2000, pls_reseeded_positive_tracers=0,
                   pls_negative_undercovered_cells=0, curvature_estimator_disagreement_cells=0,
                   pls_correction_volume_change_m3=0, pls_correction_area_change_m2=0,
                   pls_correction_surface_energy_change_J=0, pls_correction_passes=passes,
                   pls_positive_retired=0, pls_positive_culled=0, pls_positive_uncovered_slots=0,
                   total_abs_pls_correction_volume_change_m3=0, total_abs_pls_correction_area_change_m2=0,
                   pls_volume_before_m3=[interface_volume]*passes, pls_volume_after_m3=[interface_volume]*passes,
                   pls_area_before_m2=[area]*passes, pls_area_after_m2=[area]*passes)
    return {"exit_code": 0, "timed_out": False, "interrupted": False, "json_records": records}


class CapillaryRunnerTests(unittest.TestCase):
    def test_pls_accounting_and_abi_fail_closed_without_new_physical_tolerances(self):
        mutations = [("diagnostics_abi_version", 3), ("pls_positive_tracers", 0),
                     ("pls_positive_tracers", 5000), ("pls_positive_escaped", -.1),
                     ("pls_corrected_grid_nodes", 1.5), ("pls_reseeded_positive_tracers", 2001),
                     ("curvature_estimator_disagreement_cells", 101), ("pls_correction_passes", 1),
                     ("pls_correction_surface_energy_change_J", 1e-5),
                     ("pls_correction_volume_change_m3", 1e-8),
                     ("pls_volume_before_m3", []), ("pls_area_after_m2", [math.nan, math.nan]),
                     ("pls_geometric_particles_carry_material_mass", True),
                     ("curvature_estimator_alignment_is_hard_guard", True),
                     ("pls_positive_uncovered_slots", 1), ("pls_positive_retired", 4097),
                     ("total_abs_pls_correction_volume_change_m3", -1)]
        for key, value in mutations:
            with self.subTest(key=key):
                fixture = run_fixture("static-r12")
                fixture["json_records"][-1][key] = value
                self.assertTrue(RUNNER.assess("static-r12", fixture)[0])
        for key in ("pls_positive_tracers", "pls_area_before_m2", "pls_correction_surface_energy_change_J"):
            fixture = run_fixture("static-r12")
            del fixture["json_records"][2][key]
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0])

    def test_pls_exact_per_pass_identity_and_telemetry_disagreement_are_accepted(self):
        fixture = run_fixture("static-r12")
        row = fixture["json_records"][2]
        area = row["pls_area_before_m2"][0]
        row["pls_area_after_m2"] = [area+1e-9, area-5e-10]
        delta = sum(b-a for a,b in zip(row["pls_area_before_m2"], row["pls_area_after_m2"]))
        row.update(pls_correction_area_change_m2=delta, pls_correction_surface_energy_change_J=RUNNER.SIGMA*delta,
                   pls_corrected_grid_nodes=8, pls_negative_escaped=1, curvature_estimator_disagreement_cells=75)
        absolute_delta = sum(abs(b-a) for a,b in zip(row["pls_area_before_m2"], row["pls_area_after_m2"]))
        row["total_abs_pls_correction_area_change_m2"] = absolute_delta
        fixture["json_records"][-1].update(max_abs_pls_correction_area_change_seen=abs(delta),
                                          max_pls_corrected_grid_nodes_seen=8, max_pls_negative_escaped_seen=1,
                                          total_abs_pls_correction_area_change_m2=absolute_delta)
        self.assertEqual(RUNNER.assess("static-r12",fixture)[0], [])
        row["pls_correction_surface_energy_change_J"] = 0
        self.assertTrue(RUNNER.assess("static-r12",fixture)[0])

    def test_method_inventory_and_accepted_maximum_fail_closed(self):
        for key, value in [("curvature_method_schema", 2), ("normal_divergence_cells", 99),
                           ("oriented_height_cells", -1), ("curvature_fallback_cells", .5),
                           ("max_oriented_height_cells_seen", 1001),
                           ("normal_divergence_curvature_samples", 99)]:
            fixture = run_fixture("static-r12")
            fixture["json_records"][-1][key] = value
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        for key in ["max_oriented_height_cells_seen", "normal_divergence_curvature_samples", "oriented_height_curvature_samples"]:
            fixture = run_fixture("static-r12")
            del fixture["json_records"][-1][key]
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        fixture = run_fixture("static-r12")
        row = fixture["json_records"][1]
        row.update(normal_divergence_cells=97, oriented_height_cells=3, cartesian_height_cells=3, curvature_fallback_cells=3)
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])
        fixture["json_records"][-1]["max_oriented_height_cells_seen"] = 3
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])  # Historical fallback no longer primary.
        row["oriented_height_cells"] = float("nan")
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])

    def test_tangent_inventory_and_accepted_maximum_fail_closed(self):
        for key, value in [("curvature_method_schema", 3), ("tangent_height_cells", -1),
                           ("cartesian_height_cells", .5), ("max_tangent_height_cells_seen", 1001),
                           ("max_tangent_height_cells_seen", 1), ("tangent_height_curvature_samples", 1)]:
            fixture = run_fixture("static-r12")
            fixture["json_records"][-1][key] = value
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        for key in ["tangent_height_cells", "cartesian_height_cells", "max_tangent_height_cells_seen", "tangent_height_curvature_samples"]:
            fixture = run_fixture("static-r12")
            del fixture["json_records"][-1][key]
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        fixture = run_fixture("static-r12")
        row = fixture["json_records"][1]
        row.update(normal_divergence_cells=97, oriented_height_cells=3, curvature_fallback_cells=3,
                   cartesian_height_cells=1, tangent_height_cells=2)
        summary = fixture["json_records"][-1]
        summary["max_oriented_height_cells_seen"] = 3
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])
        summary["max_tangent_height_cells_seen"] = 2
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])  # No silent fifth fallback ladder.
        row["tangent_height_cells"] = float("nan")
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])

    def test_primary_projected_hessian_inventory_fails_closed(self):
        for key, value in [("curvature_method_schema", 4), ("projected_hessian_cells", -1),
                           ("projected_hessian_cells", .5), ("projected_hessian_cells", 99),
                           ("max_projected_hessian_cells_seen", 99), ("max_projected_hessian_cells_seen", 1001),
                           ("projected_hessian_curvature_samples", 99)]:
            fixture = run_fixture("static-r12")
            fixture["json_records"][-1][key] = value
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        for key in ("projected_hessian_cells", "max_projected_hessian_cells_seen", "projected_hessian_curvature_samples"):
            fixture = run_fixture("static-r12")
            del fixture["json_records"][-1][key]
            self.assertTrue(RUNNER.assess("static-r12", fixture)[0], key)
        fixture = run_fixture("static-r12")
        row = fixture["json_records"][1]
        row.update(interface_cells=101, projected_hessian_cells=101)
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])
        fixture["json_records"][-1]["max_projected_hessian_cells_seen"] = 101
        self.assertEqual(RUNNER.assess("static-r12", fixture)[0], [])
        row["projected_hessian_cells"] = float("nan")
        self.assertTrue(RUNNER.assess("static-r12", fixture)[0])

    def test_all_predeclared_valid_synthetic_cases(self):
        for label in RUNNER.CASES:
            with self.subTest(label=label):
                failures, derived = RUNNER.assess(label, run_fixture(label))
                self.assertEqual(failures, [])
                if label == "oscillation-r16":
                    self.assertLess(derived["oscillation"]["frequency_relative_error"], 1e-3)

    def test_wrong_material_epoch_or_recovered_warning_cannot_pass(self):
        for key, value in [("surface_tension_n_m", .051), ("radius_m", .0061), ("density_kg_m3", 1000),
                           ("viscosity_m2_s", 1e-4), ("config_abi_version", 1), ("diagnostics_abi_version", 1),
                           ("diagnostics_abi_version", 2),
                           ("markers_per_axis", 2), ("wall_mask", 55), ("flip_ratio", .95),
                           ("flags", 65536), ("first_warning_flags", 1), ("first_warning_time_s", .001),
                           ("steps", 149), ("completed_base_steps", 149), ("time_s", .149),
                           ("pressure_tolerance", 1e-3), ("volume_warning_fraction", .1),
                           ("max_projection_relative_residual_seen", 1.01e-5), ("max_volume_error_seen", .03001),
                           ("max_dimensionless_divergence_seen", 1.01e-4), ("relative_mass_error", 1e-9),
                           ("max_relative_total_energy_gain_seen", .010001), ("timestep_cap_hits", 1),
                           ("wall_violations", 1), ("particles", True), ("particles", 0),
                           ("interface_cells", 0), ("curvature_fallback_cells", 101)]:
            with self.subTest(key=key, value=value):
                data = run_fixture("static-r12")
                data["json_records"][-1][key] = value
                self.assertTrue(RUNNER.assess("static-r12", data)[0])

    def test_exit_and_complete_trajectory_evidence_are_mandatory(self):
        for update in [{"exit_code": 2}, {"timed_out": True}, {"interrupted": True}]:
            data = run_fixture("static-r12")
            data.update(update)
            self.assertTrue(RUNNER.assess("static-r12", data)[0])
        for mutation in [lambda rows: rows.pop(1), lambda rows: rows.append(copy.deepcopy(rows[-1])),
                         lambda rows: rows.insert(0, {"invalid_json_number": "NaN"}),
                         lambda rows: rows[4].update(time_s=.7), lambda rows: rows[4].update(flags=1),
                         lambda rows: rows[4].update(covariance_m2=[0] * 9),
                         lambda rows: rows[4].update(momentum_kg_m_s=[float("nan")] * 3)]:
            data = run_fixture("static-r12")
            mutation(data["json_records"])
            self.assertTrue(RUNNER.assess("static-r12", data)[0])

    def test_current_surface_energy_cannot_be_disabled_or_disconnected_from_area(self):
        for update in [{"surface_energy_in_total": False}, {"surface_energy_J": 0},
                       {"surface_area_m2": 0}, {"surface_area_m2": float("nan")},
                       {"surface_energy_J": 1e-3}, {"surface_energy_in_total": 1}]:
            data = run_fixture("static-r12")
            data["json_records"][-1].update(update)
            self.assertTrue(RUNNER.assess("static-r12", data)[0])

    def test_energy_uses_the_verified_native_gravity_without_loosening_identity(self):
        self.assertNotEqual(RUNNER.float32(-9.81), -9.81)
        self.assertEqual(RUNNER.GATES["energy_identity_relative_error"], 1e-10)
        self.assertEqual(RUNNER.GATES["total_energy_relative_gain"], .01)
        for value in [None, [0, -9.81, 0], [0, -10, 0], [0, float("nan"), 0], [0, 0, 0]]:
            data = run_fixture("impact")
            if value is None:
                del data["json_records"][-1]["effective_gravity_m_s2"]
            else:
                data["json_records"][-1]["effective_gravity_m_s2"] = value
            self.assertTrue(RUNNER.assess("impact", data)[0])
        for term in ["surface_energy_J", "kinetic_energy_J"]:
            data = run_fixture("impact")
            data["json_records"][40]["total_energy_J"] -= data["json_records"][40][term] + 1e-7
            self.assertTrue(RUNNER.assess("impact", data)[0])
        data = run_fixture("impact")
        row = data["json_records"][40]
        row["total_energy_J"] = row["surface_energy_J"] + row["kinetic_energy_J"] + row["mass_kg"] * 9.81 * row["center_of_mass_m"][1]
        self.assertTrue(RUNNER.assess("impact", data)[0], "Configured double gravity must not silently replace the actual FP32 accounting parameter")
        for update in [{"kinetic_energy_J": -1e-5}, {"total_energy_J": 0}, {"mass_kg": .002001},
                       {"surface_energy_J": 0}, {"surface_area_m2": 0},
                       {"total_energy_J": 1}, {"kinetic_energy_J": 1}]:
            data = run_fixture("static-r12")
            data["json_records"][50].update(update)
            self.assertTrue(RUNNER.assess("static-r12", data)[0])

    def test_persistent_interface_volume_is_separate_positive_and_consistent(self):
        self.assertEqual(RUNNER.GATES["interface_volume_relative_error"], .03)
        for key in ["interface_volume_m3", "initial_interface_volume_m3", "relative_interface_volume_error"]:
            for row_index in [-1, 50]:
                for value in [None, float("nan")]:
                    data = run_fixture("static-r12")
                    if value is None:
                        del data["json_records"][row_index][key]
                    else:
                        data["json_records"][row_index][key] = value
                    self.assertTrue(RUNNER.assess("static-r12", data)[0], (key, row_index, value))
        for row_index in [-1, 50]:
            for key in ["interface_volume_m3", "initial_interface_volume_m3"]:
                for value in [0, -1]:
                    data = run_fixture("static-r12")
                    data["json_records"][row_index][key] = value
                    self.assertTrue(RUNNER.assess("static-r12", data)[0])
            data = run_fixture("static-r12")
            data["json_records"][row_index]["interface_volume_m3"] *= 1.031
            data["json_records"][row_index]["relative_interface_volume_error"] = .031
            self.assertTrue(RUNNER.assess("static-r12", data)[0], "Unchanged marker proxy must not hide interface loss/gain")
            data = run_fixture("static-r12")
            data["json_records"][row_index]["relative_interface_volume_error"] = .02
            self.assertTrue(RUNNER.assess("static-r12", data)[0], "Reported drift must agree with actual volumes")
        for update in [{"max_interface_volume_error_seen": .030001},
                       {"interface_geometry": "marker_proxy"}, {"ellipsoid_interface_initialized": False}]:
            data = run_fixture("oscillation-r16")
            data["json_records"][-1].update(update)
            self.assertTrue(RUNNER.assess("oscillation-r16", data)[0])
        data = run_fixture("static-r12")
        del data["json_records"][-1]["max_interface_volume_error_seen"]
        self.assertTrue(RUNNER.assess("static-r12", data)[0])
        data = run_fixture("static-r12")
        data["json_records"][50]["interface_volume_m3"] *= 1.01
        data["json_records"][50]["relative_interface_volume_error"] = .01
        self.assertTrue(RUNNER.assess("static-r12", data)[0], "A reported maximum cannot omit a sampled interface-volume change")

    def test_signed_curvature_and_static_pressure_cannot_be_replaced_by_zero_motion(self):
        data = run_fixture("geometry-r16")
        data["json_records"][-1]["interface_curvature_sum_m_inv"] *= -1
        self.assertTrue(RUNNER.assess("geometry-r16", data)[0])
        data = run_fixture("static-r12")
        for row in data["json_records"][:-1]:
            row["core_pressure_Pa"] = 0
        self.assertTrue(RUNNER.assess("static-r12", data)[0])
        for update in [{"positive_and_negative_jump_tested": False}, {"manufactured_pressure_case_count": 1},
                       {"balanced_pressure_relative_error": 1}, {"balanced_max_speed_m_s": 1e-3}]:
            data = run_fixture("balanced")
            data["json_records"][-1].update(update)
            self.assertTrue(RUNNER.assess("balanced", data)[0])

    def test_static_current_momentum_and_shape_are_independent_gates(self):
        for update in [{"max_speed_m_s": .00501}, {"momentum_kg_m_s": [1.01e-7, 0, 0]},
                       {"covariance_m2": [1e-5, 0, 0, 0, 7.2e-6, 0, 0, 0, 7.2e-6]}]:
            data = run_fixture("static-r12")
            data["json_records"][50].update(update)
            self.assertTrue(RUNNER.assess("static-r12", data)[0])

    def test_frozen_or_overdamped_shapes_fail_even_when_all_invariants_pass(self):
        for frequency, damping in [(0, 0), (.5, 0), (1, 30)]:
            data = run_fixture("oscillation-r16")
            for row in data["json_records"][:-1]:
                t = row["time_s"]
                q = .02 * math.cos(frequency * 2 * math.pi * t / RUNNER.PERIOD) * math.exp(-damping * t)
                s = RUNNER.RADIUS ** 2 / 5
                row["covariance_m2"] = [s * (1 - q), 0, 0, 0, s * (1 + 2 * q), 0, 0, 0, s * (1 - q)]
            self.assertTrue(RUNNER.assess("oscillation-r16", data)[0])

    def test_impact_needs_contact_and_actual_drop_penetration(self):
        for update in [{"first_drop_pool_contact_s": -1}, {"first_drop_pool_contact_s": .02},
                       {"initial_drop_particles": 0}, {"drop_particles_below_initial_pool": 0},
                       {"drop_particles_below_initial_pool": 101}]:
            data = run_fixture("impact")
            data["json_records"][-1].update(update)
            self.assertTrue(RUNNER.assess("impact", data)[0])

    def test_cross_resolution_and_time_gates_are_not_single_run_success(self):
        runs = []
        for label in RUNNER.CASES:
            failures, derived = RUNNER.assess(label, run_fixture(label))
            runs.append({"label": label, "failures": failures, "derived": derived})
        self.assertEqual(RUNNER.assess_suite(runs), [])
        altered = copy.deepcopy(runs)
        next(row for row in altered if row["label"] == "geometry-r16")["derived"]["curvature_rms_relative_error"] = .11
        self.assertTrue(RUNNER.assess_suite(altered))
        altered = copy.deepcopy(runs)
        next(row for row in altered if row["label"] == "static-r12-half-dt")["derived"]["final_core_pressure_Pa"] *= 1.1
        self.assertTrue(RUNNER.assess_suite(altered))


if __name__ == "__main__":
    unittest.main()
