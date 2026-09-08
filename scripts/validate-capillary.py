#!/usr/bin/env python3
"""Preregistered MAC/APIC capillary gates; never control a live service.

Use the separate flip_capillary_test.cu harness built against the exact frozen
production solver/header. Geometry, dynamics and accepted-prefix evidence stay
separate. See docs/CAPILLARY_ACCEPTANCE.md; an isolated successful trajectory is
not a complete-suite pass. --list is CPU-only and does not acquire the GPU lock.
"""
import argparse
import datetime
import importlib.util
import math
from pathlib import Path
import platform
import statistics
import struct
import sys


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("capillary_benchmark", ROOT / "scripts/benchmark-liquids.py")
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)
RADIUS = .006
RHO = 1030.
SIGMA = .05
NU = 2e-6
PERIOD = 2 * math.pi * math.sqrt(RHO * RADIUS ** 3 / (8 * SIGMA))
GATES = {
    "pressure_relative_residual": 1e-5,
    "dimensionless_divergence": 1e-4,
    "mass_relative_error": 1e-12,
    "volume_relative_error": .03,
    "interface_volume_relative_error": .03,
    "total_energy_relative_gain": .01,
    "energy_identity_relative_error": 1e-10,
    "flat_dimensionless_curvature": 1e-4,
    "flat_max_speed_m_s": 1e-4,
    "balanced_max_speed_m_s": 1e-6,
    "balanced_pressure_relative_error": 1e-4,
    "laplace_relative_error": .10,
    "curvature_rms_relative_error": .10,
    "area_relative_error": .10,
    "static_max_speed_m_s": .005,
    "static_momentum_kg_m_s": 1e-7,
    "static_covariance_relative_drift": .005,
    "refinement_error_ratio": .8,
    "refinement_pressure_floor": .01,
    "refinement_curvature_floor": .02,
    "time_refinement_pressure_difference": .02,
    "time_refinement_covariance_difference": .005,
    "oscillation_frequency_relative_error": .10,
    "oscillation_initial_quadrupole_min": .01,
    "oscillation_restoring_fraction": .05,
    "oscillation_opposite_amplitude_fraction": .5,
    "impact_drop_penetration_fraction": .10,
}
# native case, completed base steps (probes do not advance), dx, base_dt
CASES = {
    "flat": ("flat", 20, .0005, .001),
    "balanced": ("balanced", 0, .0005, .001),
    "geometry-r8": ("geometry", 0, .00075, .001),
    "geometry-r12": ("geometry", 0, .0005, .001),
    "geometry-r16": ("geometry", 0, .000375, .001),
    "static-r8": ("static", 150, .00075, .001),
    "static-r12": ("static", 150, .0005, .001),
    "static-r16": ("static", 150, .000375, .001),
    "static-r12-half-dt": ("static", 300, .0005, .0005),
    "oscillation-r16": ("oscillation", math.ceil(2 * PERIOD / .001), .000375, .001),
    "impact": ("impact", 150, .00075, .001),
}


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def norm(values):
    return math.sqrt(math.fsum(value * value for value in values))


def float32(value):
    """The public double parameter is represented as FP32 in native Params."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def quadrupole(covariance):
    return (2 * covariance[4] - covariance[0] - covariance[8]) / (2 * (covariance[0] + covariance[4] + covariance[8]))


def oscillation_metrics(samples):
    """Independent signed shape-mode estimate, not doubled kinetic frequency."""
    times = [row["time_s"] for row in samples]
    values = [quadrupole(row["covariance_m2"]) for row in samples]
    crossings = []
    for i in range(1, len(values)):
        a, b = values[i - 1:i + 1]
        if (a > 0 >= b) or (a < 0 <= b):
            at = times[i - 1] + (times[i] - times[i - 1]) * abs(a) / (abs(a) + abs(b))
            crossings.append((at, 1 if b > a else -1))
    periods = [b[0] - a[0] for i, a in enumerate(crossings) for b in crossings[i + 1:i + 3]
               if a[1] == b[1]]
    measured_period = statistics.median(periods) if periods else None
    early = min(range(len(times)), key=lambda i: abs(times[i] - PERIOD / 8))
    first_lobe = [q for t, q in zip(times, values) if PERIOD / 4 <= t <= 3 * PERIOD / 4]
    return {"initial_quadrupole": values[0], "quadrupole_at_eighth_period": values[early],
            "eighth_period_sample_time_s": times[early], "minimum_first_opposite_lobe": min(first_lobe) if first_lobe else None,
            "crossings": crossings, "measured_period_s": measured_period, "expected_period_s": PERIOD,
            "frequency_relative_error": abs(PERIOD / measured_period - 1) if measured_period else None}


def assess(label, result):
    """Fail closed on missing evidence, warning recovery, or wrong fixtures."""
    failures, derived = [], {}
    case, steps, spacing, dt = CASES[label]
    if result.get("exit_code") != 0 or result.get("timed_out") is not False or result.get("interrupted") is not False:
        failures.append("subprocess did not complete successfully")
    records = result.get("json_records", [])
    if any(isinstance(row, dict) and "invalid_json_number" in row for row in records):
        failures.append("nonfinite JSON measurement")
    summaries = [row for row in records if isinstance(row, dict) and row.get("kind") == "summary"]
    if len(summaries) != 1:
        return failures + ["expected exactly one final summary"], derived
    summary = summaries[0]
    if not records or records[-1] is not summary:
        failures.append("summary must be the last JSON record")

    def number(row, key):
        value = row.get(key)
        if not finite(value):
            failures.append(f"missing/nonfinite {key}")
            return None
        return value

    def exact(row, key, expected):
        value = number(row, key)
        if value is not None and value != expected:
            failures.append(f"wrong {key}: {value} != {expected}")

    def near(row, key, expected, relative=1e-9, absolute=1e-12):
        value = number(row, key)
        if value is not None and not math.isclose(value, expected, rel_tol=relative, abs_tol=absolute):
            failures.append(f"wrong {key}: {value} != {expected}")

    def bound(row, key, limit, absolute=False, strict=False):
        value = number(row, key)
        if value is not None:
            compared = abs(value) if absolute else value
            if compared < 0 or (compared >= limit if strict else compared > limit):
                failures.append(f"{key} exceeds {'strict ' if strict else ''}{limit}")
        return value

    def count(row, key):
        value = number(row, key)
        if value is not None and (value < 0 or value != int(value)):
            failures.append(f"invalid integer count {key}")
            return None
        return value

    method_max = count(summary, "max_oriented_height_cells_seen")
    tangent_max = count(summary, "max_tangent_height_cells_seen")
    projected_max = count(summary, "max_projected_hessian_cells_seen")
    particle_count = count(summary, "particles")
    if method_max is not None and particle_count is not None and method_max > particle_count:
        failures.append("accepted height maximum exceeds occupied-particle bound")
    if tangent_max is not None and particle_count is not None and tangent_max > particle_count:
        failures.append("accepted tangent maximum exceeds occupied-particle bound")
    if tangent_max is not None and method_max is not None and tangent_max > method_max:
        failures.append("accepted tangent maximum exceeds height family maximum")
    if projected_max is not None and particle_count is not None and projected_max > particle_count:
        failures.append("accepted projected-Hessian maximum exceeds occupied-particle bound")
    exact(summary, "max_oriented_height_cells_seen", 0)
    exact(summary, "max_tangent_height_cells_seen", 0)

    def method_inventory(row):
        total = count(row, "interface_cells")
        normal = count(row, "normal_divergence_cells")
        height = count(row, "oriented_height_cells")
        cartesian = count(row, "cartesian_height_cells")
        tangent = count(row, "tangent_height_cells")
        projected = count(row, "projected_hessian_cells")
        fallback = count(row, "curvature_fallback_cells")
        if all(v is not None for v in (total, normal, height, cartesian, tangent, projected, fallback)):
            if normal + height + projected != total or fallback != height or cartesian + tangent != height:
                failures.append("curvature method inventory mismatch")
            if projected != total or any((normal, height, cartesian, tangent, fallback)):
                failures.append("primary projected-Hessian method was not applied to every interface cell")
            if particle_count is not None and total > particle_count:
                failures.append("interface inventory exceeds occupied-particle bound")
            if method_max is not None and height > method_max:
                failures.append("accepted height maximum omits sampled activation")
            if tangent_max is not None and tangent > tangent_max:
                failures.append("accepted tangent maximum omits sampled activation")
            if projected_max is not None and projected > projected_max:
                failures.append("accepted projected-Hessian maximum omits sampled activation")

    exact(summary, "curvature_method_schema", 5)
    method_inventory(summary)
    initial_methods = [count(summary, key) for key in
                       ("height_curvature_samples", "normal_divergence_curvature_samples", "oriented_height_curvature_samples", "tangent_height_curvature_samples", "projected_hessian_curvature_samples")]
    initial_total = count(summary, "interface_curvature_samples")
    if all(value is not None for value in initial_methods) and initial_total is not None:
        if sum(initial_methods) != initial_total:
            failures.append("initial curvature methods do not sum to combined inventory")
        if method_max is not None and initial_methods[2] + initial_methods[3] > method_max:
            failures.append("accepted height maximum omits initial activation")
        if tangent_max is not None and initial_methods[3] > tangent_max:
            failures.append("accepted tangent maximum omits initial activation")
        if any(initial_methods[:4]) or initial_methods[4] != initial_total:
            failures.append("initial reconstruction was not exclusively projected Hessian")
        if projected_max is not None and initial_methods[4] > projected_max:
            failures.append("accepted projected-Hessian maximum omits initial activation")

    if summary.get("case") != case:
        failures.append("wrong native case")
    for key, value in {"config_abi_version": 2, "diagnostics_abi_version": 4, "steps": steps,
                       "completed_base_steps": steps, "markers_per_axis": 3, "wall_mask": 63,
                       "pressure_max_iterations": 256, "max_substeps": 64,
                       "flip_ratio": 0, "flags": 0, "first_warning_flags": 0,
                       "wall_violations": 0, "timestep_cap_hits": 0}.items():
        exact(summary, key, value)
    for key, value in {"spacing_m": spacing, "base_dt_s": dt, "time_s": steps * dt,
                       "surface_tension_n_m": SIGMA, "density_kg_m3": RHO, "viscosity_m2_s": NU,
                       "radius_m": RADIUS, "pressure_tolerance": 1e-5, "volume_warning_fraction": .03}.items():
        near(summary, key, value)
    near(summary, "cfl_factor", .5)
    warning_time = number(summary, "first_warning_time_s")
    if warning_time is not None and warning_time >= 0:
        failures.append("transient/recovered native warning")
    for key, gate in {"max_projection_relative_residual_seen": "pressure_relative_residual",
                      "max_dimensionless_divergence_seen": "dimensionless_divergence",
                      "max_volume_error_seen": "volume_relative_error",
                      "max_interface_volume_error_seen": "interface_volume_relative_error",
                      "max_relative_total_energy_gain_seen": "total_energy_relative_gain"}.items():
        bound(summary, key, GATES[gate])
    bound(summary, "relative_mass_error", GATES["mass_relative_error"], absolute=True)
    particles = number(summary, "particles")
    if particles is not None and (not isinstance(particles, int) or not 1 <= particles <= 2_000_000):
        failures.append("invalid fixed marker count")
    for key in ["interface_cells", "curvature_fallback_cells"]:
        value = number(summary, key)
        if value is not None and (not isinstance(value, int) or value < 0):
            failures.append(f"invalid {key}")
    if finite(summary.get("interface_cells")) and finite(summary.get("curvature_fallback_cells")):
        if summary["interface_cells"] <= 0 or summary["curvature_fallback_cells"] > summary["interface_cells"]:
            failures.append("missing/inconsistent interface coverage")
    area, energy = number(summary, "surface_area_m2"), number(summary, "surface_energy_J")
    if area is not None and area <= 0:
        failures.append("physical interface area must be positive")
    if area is not None and energy is not None and not math.isclose(energy, SIGMA * area, rel_tol=1e-10, abs_tol=1e-16):
        failures.append("surface energy is not sigma times current reconstructed area")
    if summary.get("surface_energy_in_total") is not True:
        failures.append("surface energy not included in the closed-system guard")
    if summary.get("advance_completed") is not True:
        failures.append("native advance did not complete")
    substeps = number(summary, "total_substeps")
    if substeps is not None and (not isinstance(substeps, int) or substeps < steps or (steps == 0 and substeps != 0)):
        failures.append("invalid accepted-substep count")
    capillary_dt = number(summary, "capillary_dt_s")
    if capillary_dt is not None and capillary_dt <= 0:
        failures.append("missing positive capillary timestep bound")
    initial_mass = number(summary, "initial_mass_kg")
    initial_energy = number(summary, "initial_total_energy_J")
    if initial_mass is not None and initial_mass <= 0:
        failures.append("initial fixed material mass must be positive")
    if initial_energy is not None and initial_energy <= 0:
        failures.append("initial surface-inclusive energy must be positive")
    if summary.get("interface_geometry") != "two_sign_particle_corrected_advected_level_set":
        failures.append("missing two-sign particle-corrected advected interface provenance")
    if summary.get("pls_geometric_particles_carry_material_mass") is not False:
        failures.append("geometric PLS particles must not carry material mass")
    if summary.get("curvature_estimator_alignment_is_hard_guard") is not False:
        failures.append("missing predeclared curvature-estimator telemetry-only provenance")
    grid_cells = count(summary, "grid_cells")
    positive_capacity = count(summary, "pls_positive_capacity")
    if grid_cells is not None and not 1 <= grid_cells <= 2_000_000:
        failures.append("invalid PLS grid bound")
    if positive_capacity is not None and not 4096 <= positive_capacity <= 4_000_000:
        failures.append("invalid PLS positive capacity")
    pls_maxima = {}
    for key, maximum, limit in [
        ("pls_negative_escaped", "max_pls_negative_escaped_seen", particle_count),
        ("pls_positive_escaped", "max_pls_positive_escaped_seen", positive_capacity),
        ("pls_corrected_grid_nodes", "max_pls_corrected_grid_nodes_seen", grid_cells),
        ("pls_negative_undercovered_cells", "max_pls_negative_undercovered_cells_seen", grid_cells),
    ]:
        measured = count(summary, maximum)
        pls_maxima[key] = measured
        if measured is not None and limit is not None and measured > limit:
            failures.append(f"{maximum} exceeds its population/grid bound")
    correction_maxima = {}
    for key, maximum in [("pls_correction_volume_change_m3", "max_abs_pls_correction_volume_change_seen"),
                         ("pls_correction_area_change_m2", "max_abs_pls_correction_area_change_seen")]:
        measured = number(summary, maximum)
        correction_maxima[key] = measured
        if measured is not None and measured < 0:
            failures.append(f"negative {maximum}")

    def check_pls(row):
        counts = {key: count(row, key) for key in [*pls_maxima, "pls_positive_tracers",
                  "pls_reseeded_positive_tracers", "pls_positive_retired", "pls_positive_culled",
                  "pls_positive_uncovered_slots", "curvature_estimator_disagreement_cells"]}
        for key, value in counts.items():
            if value is not None and not isinstance(row[key], int):
                failures.append(f"PLS count must be an integer: {key}")
            if key in pls_maxima and value is not None and pls_maxima[key] is not None and value > pls_maxima[key]:
                failures.append(f"accepted PLS maximum omits {key}")
        positive = counts["pls_positive_tracers"]
        reseeded = counts["pls_reseeded_positive_tracers"]
        disagreement = counts["curvature_estimator_disagreement_cells"]
        if positive is not None and (positive <= 0 or positive_capacity is not None and positive > positive_capacity):
            failures.append("missing/excessive positive geometric tracer inventory")
        if positive is not None and reseeded is not None and reseeded > positive:
            failures.append("PLS reseeded inventory exceeds current positive population")
        if counts["pls_positive_uncovered_slots"] != 0:
            failures.append("PLS positive coverage is incomplete")
        for key in ("pls_positive_retired", "pls_positive_culled"):
            if counts[key] is not None and positive_capacity is not None and counts[key] > positive_capacity:
                failures.append(f"{key} exceeds prior positive capacity")
        interfaces = row.get("interface_cells")
        if disagreement is not None and finite(interfaces) and disagreement > interfaces:
            failures.append("curvature-estimator disagreement exceeds interface inventory")
        # Disagreement is explicitly telemetry, not a hard zero-count gate.
        passes = count(row, "pls_correction_passes")
        expected_passes = 2 if finite(row.get("time_s")) and row["time_s"] > 0 else 0
        if passes != expected_passes:
            failures.append("wrong accepted PLS correction-pass count")
        arrays = {}
        for key in ("pls_volume_before_m3", "pls_volume_after_m3", "pls_area_before_m2", "pls_area_after_m2"):
            array = row.get(key)
            if not isinstance(array, list) or len(array) != expected_passes or not all(finite(v) and v >= 0 for v in array):
                failures.append(f"missing/invalid per-pass PLS geometry {key}")
            else:
                arrays[key] = array
        for kind, suffix, absolute in [("volume", "m3", 1e-20), ("area", "m2", 1e-18)]:
            key = f"pls_correction_{kind}_change_{suffix}"
            measured = number(row, key)
            maximum = correction_maxima[key]
            if measured is not None and maximum is not None and abs(measured) > maximum + absolute:
                failures.append(f"accepted PLS maximum omits {key}")
            before, after = arrays.get(f"pls_{kind}_before_{suffix}"), arrays.get(f"pls_{kind}_after_{suffix}")
            if before is not None and after is not None and measured is not None:
                actual = math.fsum(b-a for a, b in zip(before, after))
                if not math.isclose(actual, measured, rel_tol=1e-10, abs_tol=absolute):
                    failures.append(f"PLS {kind} change disagrees with measured per-pass geometry")
                if counts["pls_corrected_grid_nodes"] == 0 and any(a != b for a, b in zip(before, after)):
                    failures.append("zero-correction PLS stage changed measured geometry")
                total_key = f"total_abs_pls_correction_{kind}_change_{suffix}"
                cumulative = number(row, total_key)
                final_cumulative = number(summary, total_key)
                stage_absolute = math.fsum(abs(b-a) for a, b in zip(before, after))
                if cumulative is not None and (cumulative < 0 or cumulative+absolute < stage_absolute):
                    failures.append(f"PLS cumulative absolute {kind} correction omits a pass")
                if cumulative is not None and final_cumulative is not None and cumulative > final_cumulative+absolute:
                    failures.append(f"PLS final cumulative {kind} correction omits a sampled epoch")
        delta_area = row.get("pls_correction_area_change_m2")
        delta_energy = number(row, "pls_correction_surface_energy_change_J")
        if finite(delta_area) and delta_energy is not None and not math.isclose(delta_energy, SIGMA*delta_area, rel_tol=1e-10, abs_tol=1e-16):
            failures.append("PLS correction energy is not sigma times actual area change")

    check_pls(summary)
    if case == "oscillation" and summary.get("ellipsoid_interface_initialized") is not True:
        failures.append("ellipsoid markers and level set must share the initial deformation")
    initial_interface_volume = number(summary, "initial_interface_volume_m3")
    if initial_interface_volume is not None and initial_interface_volume <= 0:
        failures.append("initial measured interface volume must be positive")
    measured_interface_errors = []

    def check_interface_volume(row, epoch):
        volume = number(row, "interface_volume_m3")
        baseline = number(row, "initial_interface_volume_m3")
        reported_error = number(row, "relative_interface_volume_error")
        if volume is not None and volume <= 0:
            failures.append(f"{epoch}: current measured interface volume must be positive")
        if baseline is not None and initial_interface_volume is not None and baseline != initial_interface_volume:
            failures.append(f"{epoch}: initial interface volume changed")
        if volume is not None and initial_interface_volume is not None and initial_interface_volume > 0:
            actual_error = volume / initial_interface_volume - 1
            measured_interface_errors.append(abs(actual_error))
            if abs(actual_error) > GATES["interface_volume_relative_error"]:
                failures.append(f"{epoch}: independently measured interface-volume drift exceeds 3%")
            if reported_error is not None and not math.isclose(reported_error, actual_error, rel_tol=1e-10, abs_tol=1e-12):
                failures.append(f"{epoch}: interface-volume ratio disagrees with reported volumes")
        return volume

    check_interface_volume(summary, "summary")
    expected_gravity = [0, -9.81, 0] if case == "impact" else [0, 0, 0]
    effective_gravity = [float32(value) for value in expected_gravity]
    reported_gravity = summary.get("effective_gravity_m_s2")
    if not isinstance(reported_gravity, list) or len(reported_gravity) != 3 or not all(finite(value) and value == expected for value, expected in zip(reported_gravity, effective_gravity)):
        failures.append("missing/wrong effective gravity: must be the exact FP32 cast of configured gravity")
    expected_domain = [.06, .06, .03] if case == "impact" else [.024] * 3
    expected_centre = [.03, .042, .015] if case == "impact" else [.012] * 3
    expected_fluid_max = [.06, .015, .03] if case == "impact" else [.024, .012, .024] if case == "flat" else [.024] * 3
    for key, expected in [("gravity_m_s2", expected_gravity), ("domain_size_m", expected_domain),
                          ("droplet_center_m", expected_centre), ("fluid_min_m", [0, 0, 0]),
                          ("fluid_max_m", expected_fluid_max)]:
        value = summary.get(key)
        if not isinstance(value, list) or len(value) != 3 or not all(finite(v) and math.isclose(v, e, rel_tol=1e-9, abs_tol=1e-12) for v, e in zip(value, expected)):
            failures.append("wrong/missing physical " + key)

    if case == "geometry":
        count = number(summary, "interface_curvature_samples")
        total = number(summary, "interface_curvature_sum_m_inv")
        squared = number(summary, "interface_curvature_sum_squared_m_inv2")
        if count is not None and (not isinstance(count, int) or count < 1):
            failures.append("missing curvature sample coverage")
        if count and count > 0 and total is not None and squared is not None:
            expected = 2 / RADIUS
            variance = squared / count - (total / count) ** 2
            if variance < -1e-9 * expected ** 2:
                failures.append("inconsistent curvature moments")
            derived["curvature_rms_relative_error"] = math.sqrt(max(0, squared / count - 2 * expected * total / count + expected ** 2)) / expected
            derived["curvature_mean_m_inv"] = total / count
        if area is not None:
            derived["area_relative_error"] = abs(area / (4 * math.pi * RADIUS ** 2) - 1)
        if label != "geometry-r8":
            for key in ["curvature_rms_relative_error", "area_relative_error"]:
                bound(derived, key, GATES[key], strict=True)
    elif case == "balanced":
        exact(summary, "manufactured_pressure_case_count", 2)
        bound(summary, "balanced_max_speed_m_s", GATES["balanced_max_speed_m_s"])
        bound(summary, "balanced_pressure_relative_error", GATES["balanced_pressure_relative_error"])
        if summary.get("positive_and_negative_jump_tested") is not True:
            failures.append("manufactured operator probe must exercise both signed nonzero jumps")

    samples = [row for row in records if isinstance(row, dict) and row.get("kind") == "sample"]
    if steps:
        if len(samples) != steps + 1:
            failures.append("every base-step sample, including initial state, is required")
        valid_covariances = True
        for i, row in enumerate(samples):
            method_inventory(row)
            check_pls(row)
            near(row, "time_s", i * dt)
            exact(row, "completed_base_steps", i)
            exact(row, "flags", 0)
            bound(row, "pressure_relative_residual", GATES["pressure_relative_residual"])
            bound(row, "relative_volume_error", GATES["volume_relative_error"], absolute=True)
            check_interface_volume(row, f"sample {i}")
            if i == 0 and initial_interface_volume is not None:
                near(row, "interface_volume_m3", initial_interface_volume, relative=1e-10, absolute=1e-18)
            for key, length in [("covariance_m2", 9), ("momentum_kg_m_s", 3), ("center_of_mass_m", 3)]:
                values = row.get(key)
                if not isinstance(values, list) or len(values) != length or not all(finite(v) for v in values):
                    failures.append(f"sample {i}: invalid {key}")
                    valid_covariances = False
            if valid_covariances and row["covariance_m2"][0] + row["covariance_m2"][4] + row["covariance_m2"][8] <= 0:
                failures.append("nonpositive covariance trace")
                valid_covariances = False
            number(row, "max_speed_m_s")
            mass, kinetic = number(row, "mass_kg"), number(row, "kinetic_energy_J")
            row_area, row_surface, row_energy = number(row, "surface_area_m2"), number(row, "surface_energy_J"), number(row, "total_energy_J")
            if mass is not None and initial_mass is not None and initial_mass > 0 and abs(mass / initial_mass - 1) > GATES["mass_relative_error"]:
                failures.append(f"sample {i}: fixed material mass changed")
            if kinetic is not None and kinetic < 0:
                failures.append(f"sample {i}: negative kinetic energy")
            if row_area is not None and row_area <= 0:
                failures.append(f"sample {i}: nonpositive interface area")
            if row_area is not None and row_surface is not None and not math.isclose(row_surface, SIGMA * row_area, rel_tol=1e-10, abs_tol=1e-16):
                failures.append(f"sample {i}: surface-energy/area mismatch")
            if valid_covariances and all(v is not None for v in [mass, kinetic, row_surface, row_energy]):
                potential = -mass * math.fsum(g * (x - (side if g > 0 else 0)) for g, x, side in zip(effective_gravity, row["center_of_mass_m"], expected_domain))
                total = kinetic + potential + row_surface
                if not math.isclose(row_energy, total, rel_tol=GATES["energy_identity_relative_error"], abs_tol=1e-14):
                    failures.append(f"sample {i}: total energy omits or mismatches kinetic/gravity/surface terms")
                if initial_energy is not None and row_energy > initial_energy * (1 + GATES["total_energy_relative_gain"]) + 1e-14:
                    failures.append(f"sample {i}: independently reconstructed energy exceeds initial+1%")
        if samples and valid_covariances:
            initial_covariance = samples[0]["covariance_m2"]
            covariance_scale = norm(initial_covariance)
            derived["initial_covariance_m2"] = initial_covariance
            derived["final_covariance_m2"] = samples[-1]["covariance_m2"]
            derived["max_covariance_relative_drift"] = max(norm([x - y for x, y in zip(row["covariance_m2"], initial_covariance)]) / covariance_scale for row in samples)
            derived["max_raw_momentum_kg_m_s"] = max(norm(row["momentum_kg_m_s"]) for row in samples)
            speeds = [row.get("max_speed_m_s") for row in samples]
            if all(finite(v) for v in speeds):
                derived["max_sampled_speed_m_s"] = max(speeds)
            if case == "static":
                pressures = [number(row, "core_pressure_Pa") for row in samples[1:]]
                if pressures and all(value is not None for value in pressures):
                    expected = 2 * SIGMA / RADIUS
                    derived["max_laplace_relative_error"] = max(abs(value / expected - 1) for value in pressures)
                    derived["final_core_pressure_Pa"] = pressures[-1]
                if label != "static-r8":
                    for key, gate in [("max_laplace_relative_error", "laplace_relative_error"),
                                      ("max_sampled_speed_m_s", "static_max_speed_m_s"),
                                      ("max_raw_momentum_kg_m_s", "static_momentum_kg_m_s"),
                                      ("max_covariance_relative_drift", "static_covariance_relative_drift")]:
                        bound(derived, key, GATES[gate], strict=True)
            elif case == "oscillation":
                derived["oscillation"] = values = oscillation_metrics(samples)
                q0 = values["initial_quadrupole"]
                if q0 <= GATES["oscillation_initial_quadrupole_min"]:
                    failures.append("initial quadrupole is not resolved")
                if values["quadrupole_at_eighth_period"] >= (1 - GATES["oscillation_restoring_fraction"]) * q0:
                    failures.append("no resolved restoring motion")
                if len(values["crossings"]) < 3:
                    failures.append("fewer than three shape-mode zero crossings")
                bound(values, "frequency_relative_error", GATES["oscillation_frequency_relative_error"])
                if values["minimum_first_opposite_lobe"] is None or values["minimum_first_opposite_lobe"] > -GATES["oscillation_opposite_amplitude_fraction"] * q0:
                    failures.append("oscillation is frozen, monotone or excessively damped")
    if case == "flat":
        bound(summary, "interior_dimensionless_max_curvature", GATES["flat_dimensionless_curvature"])
        bound(derived, "max_sampled_speed_m_s", GATES["flat_max_speed_m_s"])
        count = number(summary, "interior_interface_cells")
        if count is not None and (not isinstance(count, int) or count < 1):
            failures.append("flat-interface interior probe has no coverage")
    elif case == "impact":
        expected_contact = math.sqrt(2 * (.042 - RADIUS - .015) / 9.81)
        impact_speed = 9.81 * expected_contact
        contact = number(summary, "first_drop_pool_contact_s")
        if contact is not None and abs(contact - expected_contact) > 2 * spacing / impact_speed + 2 * dt:
            failures.append("drop-pool contact does not match ballistic approach at the declared resolution")
        tagged = number(summary, "initial_drop_particles")
        below = number(summary, "drop_particles_below_initial_pool")
        if tagged is not None and (not isinstance(tagged, int) or tagged <= 0):
            failures.append("missing initial-drop diagnostic tags")
        if tagged and tagged > 0 and below is not None:
            if not isinstance(below, int) or not 0 <= below <= tagged or below / tagged < GATES["impact_drop_penetration_fraction"]:
                failures.append("drop did not enter the pool by the physical horizon")
            derived["drop_penetration_fraction"] = below / tagged
        derived["ballistic_contact_time_s"] = expected_contact
    if measured_interface_errors:
        derived["max_sampled_interface_volume_relative_error"] = max(measured_interface_errors)
        latched = summary.get("max_interface_volume_error_seen")
        if finite(latched) and latched + 1e-12 < derived["max_sampled_interface_volume_relative_error"]:
            failures.append("latched interface-volume maximum omits a measured epoch")
    return failures, derived


def assess_suite(runs):
    """Cross-resolution/time gates cannot be passed by selecting one run."""
    failures = []
    by_label = {run["label"]: run for run in runs if not run["failures"]}
    for prefix, field, floor in [("geometry", "curvature_rms_relative_error", "refinement_curvature_floor"),
                                 ("static", "max_laplace_relative_error", "refinement_pressure_floor")]:
        coarse, fine = by_label.get(prefix + "-r8"), by_label.get(prefix + "-r16")
        if coarse and fine:
            a, b = coarse["derived"].get(field), fine["derived"].get(field)
            if not finite(a) or not finite(b) or not (b <= GATES[floor] or b <= GATES["refinement_error_ratio"] * a):
                failures.append(prefix + ": coarse-to-fine error does not converge")
    base, refined = by_label.get("static-r12"), by_label.get("static-r12-half-dt")
    if base and refined:
        a, b = base["derived"], refined["derived"]
        if abs(a["final_core_pressure_Pa"] - b["final_core_pressure_Pa"]) / (2 * SIGMA / RADIUS) > GATES["time_refinement_pressure_difference"]:
            failures.append("static-r12: time-refined pressure is inconsistent")
        error = norm([x - y for x, y in zip(a["final_covariance_m2"], b["final_covariance_m2"])]) / norm(a["initial_covariance_m2"])
        if error > GATES["time_refinement_covariance_difference"]:
            failures.append("static-r12: time-refined shape is inconsistent")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print frozen fixtures/gates without running anything")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--build-command", default="not supplied; hashes do not attest compilation")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=CASES, action="append", dest="cases")
    parser.add_argument("--timeout-s", type=float, default=1800)
    args = parser.parse_args(argv)
    if args.list:
        import json
        print(json.dumps({"specification_version": 6, "cases": CASES, "gates": GATES, "rayleigh_period_s": PERIOD}, indent=2))
        return 0
    if not args.binary or not args.source or not args.output:
        parser.error("--binary, one or more exact frozen --source files, and a new --output directory are required")
    required_native = {"flip.cu", "flip.h", "flip_capillary.cuh", "flip_levelset.cuh", "flip_multigrid.cuh", "flip_pls.cuh"}
    missing_native = required_native - {path.name for path in args.source}
    if missing_native:
        parser.error("source provenance omits native inputs: " + ", ".join(sorted(missing_native)))
    if not math.isfinite(args.timeout_s) or not 0 < args.timeout_s <= 3600:
        parser.error("timeout must be finite and in (0,3600]")
    selected = list(dict.fromkeys(args.cases or CASES))
    report = {"schema_version": 1, "specification_version": 6, "status": "running",
              "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "host": platform.platform(), "gates": GATES, "cases": selected,
              "complete_capillary_suite": set(selected) == set(CASES),
              "sigma_zero_preservation_suite_is_separate": True, "build_command": args.build_command,
              "rayleigh_period_s": PERIOD, "runs": [], "failures": []}
    output = args.output.resolve()
    with BENCH.gpu_lock(), BENCH.interrupt_on_term():
        report["binary"] = BENCH.fingerprint(args.binary, True)
        report["sources"] = [BENCH.fingerprint(path) for path in args.source]
        report["validator_sources"] = [BENCH.fingerprint(Path(__file__)), BENCH.fingerprint(ROOT / "docs/CAPILLARY_ACCEPTANCE.md"), BENCH.fingerprint(ROOT / "scripts/benchmark-liquids.py")]
        inputs = [report["binary"], *report["sources"], *report["validator_sources"]]
        output.mkdir(parents=True, exist_ok=False)
        BENCH.save_report(output, report)
        try:
            for label in selected:
                BENCH.unchanged(inputs)
                command = [report["binary"]["path"], *map(str, CASES[label])]
                report["active_command"] = command
                BENCH.save_report(output, report)
                print(label + ": running", flush=True)
                result = BENCH.capture(command, args.timeout_s)
                (output / (label + ".stdout")).write_text(result["stdout"])
                (output / (label + ".stderr")).write_text(result["stderr"])
                result["json_records"] = BENCH.measurements(result["stdout"])
                result["failures"], result["derived"] = assess(label, result)
                result["label"] = label
                report["runs"].append(result)
                report.pop("active_command", None)
                report["failures"].extend(label + ": " + error for error in result["failures"])
                BENCH.save_report(output, report)
                BENCH.unchanged(inputs)
                if result["interrupted"]:
                    raise KeyboardInterrupt("validation interrupted")
                if result["failures"]:
                    raise RuntimeError("failed capillary fixture: " + label)
            report["failures"].extend(assess_suite(report["runs"]))
            report["status"] = "failed" if report["failures"] else "passed"
        except (Exception, KeyboardInterrupt) as error:
            report["status"] = "failed"
            report["error"] = str(error)
        finally:
            BENCH.save_report(output, report)
    print(str(output / "report.json"), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
