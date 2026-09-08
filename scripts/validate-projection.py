#!/usr/bin/env python3
"""Bounded CUDA MAC/PIC-FLIP checks, independent of WCSPH equivalence tests.

Use a frozen flip-native executable and the exact source/header used to build it.
The default suite checks small analytic fixtures and a short maze; --full adds
the .5 s maze acceptance horizon. No service or user session is controlled.
"""
import argparse
import datetime
import importlib.util
import math
from pathlib import Path
import platform
import re
import shutil
import statistics
import sys


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("liquid_benchmark", ROOT / "scripts/benchmark-liquids.py")
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)
CASES = {
    "manufactured": (1, .0015, .001),
    "project": (1, .0015, .001),
    "prescribed": (1, .0015, .001),
    "freefall": (20, .0015, .001),
    "hydrostatic": (20, .0015, .001),
    "maze": (20, .0015, .001),
}
APIC_CASES = {"transfer": (50, .0015, .001), "transfer_wall": (50, .0015, .001),
              "support": (1, .0015, .001)}
P2G_CASES = {"warp_scatter": (1, .0015, .001)}
MG_CASES = {label: (1, .0015, .001) for label in ["multigrid", "multigrid_closed", "multigrid_components"]}
CONTRACT_CASES = {"rollback": (1, .0015, .001)}
PROBES = {"manufactured", "project", "prescribed", *APIC_CASES, *P2G_CASES, *MG_CASES, *CONTRACT_CASES}
GATES = {
    "pressure_relative_residual": 1e-5,
    "dimensionless_divergence": 1e-4,
    "relative_volume_error": .03,
    "relative_mass_error": 1e-12,
    "relative_total_energy_gain": .01,
    "wall_normal_speed_m_s": 1e-9,
    "freefall_com_error_cells": .02,
    "freefall_velocity_error_m_s": 1e-4,
    "hydrostatic_pressure_relative_error": .05,
    "hydrostatic_max_speed_m_s": .001,
    "operator_symmetry_error": 1e-10,
    "manufactured_pressure_relative_error": 1e-4,
    "projection_reduction_ratio": 1e-5,
    "prescribed_velocity_error_m_s": 1e-8,
    "affine_velocity_error_m_s": 1e-6,
    "affine_matrix_error_s_inv": 1e-3,
    "transfer_momentum_relative_error": 1e-5,
    "transfer_angular_momentum_relative_error": 1e-5,
    "relative_transfer_energy_gain": 1e-6,
    "full_maze_arrival_fraction": .01,
    "multigrid_operator_error": 5e-12,
    "multigrid_symmetry_linearity_error": 5e-11,
}


def sanitizer_failures(log, tool):
    errors = re.findall(r"^=+\s*ERROR SUMMARY:\s*(\d+) errors\s*$", log, re.MULTILINE)
    failures = [] if errors == ["0"] else ["missing/nonzero sanitizer error summary"]
    if tool == "memcheck":
        leaks = re.findall(r"^=+\s*LEAK SUMMARY:\s*(\d+) bytes leaked in (\d+) allocations\s*$", log, re.MULTILINE)
        if leaks != [("0", "0")]:
            failures.append("missing/nonzero sanitizer leak summary")
    return failures


def matches_catalog(markers, transfer, p2g, preconditioner):
    return markers == 3 and transfer == "apic" and p2g == "warp" and preconditioner == "multigrid"


def assess(label, case, result, full=False, markers_per_axis=2, transfer="flip", p2g=None, preconditioner=None):
    """Reject incomplete, nonfinite, recovered-warning or wrong-physics runs."""
    failures = []
    if result["exit_code"] != 0 or result["timed_out"] or result["interrupted"]:
        failures.append("subprocess did not complete successfully")
    if any(isinstance(item, dict) and "invalid_json_number" in item
           for item in result.get("json_records", [])):
        failures.append("nonfinite JSON measurement")
    record = result.get("measurement")
    if not isinstance(record, dict):
        return failures + ["missing final JSON measurement"]

    def number(key):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"missing/nonfinite {key}")
            return None
        return value

    def exact(key, expected):
        value = number(key)
        if value is not None and value != expected:
            failures.append(f"wrong {key}: {value} != {expected}")

    def near(key, expected):
        value = number(key)
        if value is not None and not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12):
            failures.append(f"wrong {key}: {value} != {expected}")

    def below(key, limit):
        value = number(key)
        if value is not None and not 0 <= value <= limit:
            failures.append(f"{key} must be in [0, {limit}]")

    if record.get("case") != label:
        failures.append("wrong numerical fixture")
    steps, spacing, dt = case
    exact("steps", steps)
    near("spacing_m", spacing)
    near("base_dt_s", dt)
    near("pressure_tolerance", GATES["pressure_relative_residual"])
    exact("wall_mask", 63)
    exact("flags", 0)
    exact("first_warning_flags", 0)
    if p2g is not None:
        expected = "mapped_node_warp_tree_test" if p2g == "warp" else "particle_atomic"
        if record.get("p2g_aggregation_scheme") != expected:
            failures.append("missing/wrong particle-deposit variant")
    if preconditioner is not None:
        expected = "aggregation_vcycle_test" if preconditioner == "multigrid" else "diagonal_jacobi"
        if record.get("pressure_preconditioner") != expected:
            failures.append("missing/wrong pressure preconditioner")
    warning_time = number("first_warning_time_s")
    if warning_time is not None and warning_time >= 0:
        failures.append("transient warning occurred")
    if label in PROBES:
        exact("time_s", 0)
        exact("completed_base_steps", 0)
        exact("total_substeps", 0)

    if label == "rollback":
        exact("rollback_case_count", 2)
        exact("pressure_rejection_flags", 2048)
        exact("prefix_cap_flags", 64)
        for key in ["pressure_failure_state_unchanged", "pressure_terminal_retry_unchanged",
                    "prefix_accepted_before_cap", "prefix_affine_nonzero", "prefix_terminal_retry_unchanged"]:
            if record.get(key) is not True:
                failures.append(f"missing/failed affine rollback contract: {key}")
        prefix = number("prefix_time_s")
        if prefix is not None and not 0 < prefix < .05:
            failures.append("invalid accepted partial-step clock")
    elif label in MG_CASES:
        if transfer != "apic" or preconditioner != "multigrid":
            failures.append("multigrid probe requires explicit APIC/multigrid selection")
        for key in ["multigrid_galerkin_error", "multigrid_fine_operator_error"]:
            below(key, GATES["multigrid_operator_error"])
        for key in ["multigrid_symmetry_error", "multigrid_linearity_error"]:
            below(key, GATES["multigrid_symmetry_linearity_error"])
        rayleigh = number("multigrid_min_rayleigh")
        if rayleigh is not None and rayleigh <= 0:
            failures.append("nonpositive multigrid Rayleigh quotient")
        free = number("multigrid_free_rows")
        omitted = number("multigrid_omitted_rows")
        if free is not None and (not isinstance(free, int) or free <= 0):
            failures.append("multigrid probe has no free pressure rows")
        if omitted is not None and (not isinstance(omitted, int) or omitted < 0 or
                                   (free is not None and omitted > free) or
                                   (label == "multigrid_components" and omitted == 0)):
            failures.append("invalid multigrid mixed-component omission coverage")
        if record.get("multigrid_repeat_bytes_equal") is not True:
            failures.append("multigrid preconditioner did not repeat exactly")
    elif label == "manufactured":
        below("pressure_relative_residual", GATES["pressure_relative_residual"])
        below("operator_symmetry_error", GATES["operator_symmetry_error"])
        below("manufactured_pressure_relative_error", GATES["manufactured_pressure_relative_error"])
    elif label == "project":
        below("pressure_relative_residual", GATES["pressure_relative_residual"])
        below("projection_reduction_ratio", GATES["projection_reduction_ratio"])
    elif label == "prescribed":
        below("max_velocity_error_m_s", GATES["prescribed_velocity_error_m_s"])
    elif label == "support":
        if transfer != "apic" or record.get("transfer_scheme") != "apic_test":
            failures.append("support probe requires the explicit APIC variant")
        exact("support_query_count", 125)
        exact("velocity_extrapolation_layers", 6)
        exact("unsupported_queries_final_layers", 0)
        missing = number("unsupported_queries_four_layers")
        if missing is not None and (not isinstance(missing, int) or not 1 <= missing <= 125):
            failures.append("support probe must reproduce the four-layer corner failure")
    elif label == "warp_scatter":
        if transfer != "apic" or p2g != "warp":
            failures.append("warp deposit probe requires explicit APIC/warp selection")
        exact("p2g_group_probe_case_count", 44)
        exact("p2g_group_probe_max_absolute_error", 0)
    elif label in APIC_CASES:
        if transfer != "apic" or record.get("transfer_scheme") != "apic_test":
            failures.append("transfer probes require the explicit APIC variant")
        if record.get("wall_impulse_present") is not (label == "transfer_wall"):
            failures.append("wrong/missing wall-impulse applicability")
        below("max_relative_transfer_energy_gain", GATES["relative_transfer_energy_gain"])
        if label == "transfer":
            below("affine_velocity_max_error_m_s", GATES["affine_velocity_error_m_s"])
            below("affine_matrix_max_error_s_inv", GATES["affine_matrix_error_s_inv"])
            below("transfer_momentum_relative_error", GATES["transfer_momentum_relative_error"])
            below("transfer_angular_momentum_relative_error", GATES["transfer_angular_momentum_relative_error"])

    if label not in PROBES:
        near("time_s", steps * dt)
        exact("completed_base_steps", steps)
        substeps = number("total_substeps")
        if substeps is not None and (not isinstance(substeps, int) or substeps < steps):
            failures.append("invalid/incomplete substep count")
        near("volume_warning_fraction", GATES["relative_volume_error"])
        near("flip_ratio", 0 if transfer == "apic" else .95)
        if transfer == "apic" and record.get("transfer_scheme") != "apic_test":
            failures.append("missing/wrong explicit APIC transfer descriptor")
        if transfer == "apic":
            for key, expected in [("advection_scheme", "rt0_test"),
                                  ("pressure_surface_reconstruction", "occupied_cell_faces_test")]:
                if record.get(key) != expected:
                    failures.append(f"wrong APIC candidate {key}: expected {expected}")
        exact("markers_per_axis", markers_per_axis)
        exact("wall_violations", 0)
        near("viscosity_m2_s", 1e-6)
        below("relative_mass_error", GATES["relative_mass_error"])
        below("max_dimensionless_divergence_seen", GATES["dimensionless_divergence"])
        below("max_projection_relative_residual_seen", GATES["pressure_relative_residual"])
        below("max_volume_error_seen", GATES["relative_volume_error"])
        below("max_wall_normal_speed_m_s", GATES["wall_normal_speed_m_s"])
        below("pressure_relative_residual", GATES["pressure_relative_residual"])
        below("max_relative_total_energy_gain_seen", GATES["relative_total_energy_gain"])
        initial_energy = number("initial_total_energy_J")
        energy = number("total_energy_J")
        if initial_energy is not None and initial_energy <= 0:
            failures.append("physical fixture must have positive initial total energy")
        if energy is not None and initial_energy is not None and (energy < 0 or energy > 1.01 * initial_energy):
            failures.append("closed stationary-wall system gained more than 1% total energy")
        count = number("particles")
        if count is not None and (not isinstance(count, int) or count < 1):
            failures.append("invalid particle count")
        advance = number("advance_wall_s")
        if advance is not None and (advance <= 0 or advance > result["wall_s"] * 1.05):
            failures.append("invalid integration wall time")
        if label == "freefall":
            below("center_of_mass_error_m", spacing * GATES["freefall_com_error_cells"])
            below("max_velocity_error_m_s", GATES["freefall_velocity_error_m_s"])
        elif label == "hydrostatic":
            below("hydrostatic_pressure_relative_error", GATES["hydrostatic_pressure_relative_error"])
            below("hydrostatic_max_speed", GATES["hydrostatic_max_speed_m_s"])
        elif label == "maze" and full:
            arrived = number("particles_below_last_baffle")
            if arrived is not None and count is not None and (count <= 0 or arrived / count < GATES["full_maze_arrival_fraction"]):
                failures.append("fewer than 1% of markers reached the interior last bay")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--build-command", help="Recorded provenance only; not executed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=[*CASES, *APIC_CASES, *P2G_CASES, *MG_CASES, *CONTRACT_CASES], action="append", dest="cases")
    parser.add_argument("--full", action="store_true", help="Use the predeclared .5 s maze horizon")
    parser.add_argument("--steps", type=int, help="Short diagnostic override; never full acceptance")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--markers-per-axis", type=int, choices=[2, 3], default=2,
                        help="Explicit quadrature refinement; pressure grid and gates are unchanged")
    parser.add_argument("--transfer", choices=["flip", "apic"], default="flip",
                        help="Assert the compiled numerical variant; does not switch the executable's method")
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument("--sanitizer", choices=["memcheck", "initcheck", "synccheck"],
                        help="Instrument correctness checks; resulting timings are not performance evidence")
    parser.add_argument("--p2g", choices=["atomic", "warp"],
                        help="Assert a compiled particle-deposit variant; does not switch the executable")
    parser.add_argument("--preconditioner", choices=["jacobi", "multigrid"],
                        help="Assert the compiled pressure preconditioner; multigrid includes native algebra probes")
    parser.add_argument("--contracts", action="store_true",
                        help="Include production-equivalent particle/affine rollback probes")
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= 20:
        parser.error("repeats must be 1..20")
    if not math.isfinite(args.timeout_s) or not 0 < args.timeout_s <= 3600:
        parser.error("timeout-s must be finite and in (0,3600]")
    if args.steps is not None and (not 1 <= args.steps <= 10000 or args.full):
        parser.error("steps must be 1..10000 and cannot override full acceptance")
    selected = list(dict.fromkeys(args.cases or [*(CONTRACT_CASES if args.contracts else []),
                                                *(MG_CASES if args.preconditioner == "multigrid" else []),
                                                *CASES, *(APIC_CASES if args.transfer == "apic" else []),
                                                *(P2G_CASES if args.p2g == "warp" else [])]))
    if args.transfer != "apic" and (args.p2g is not None or args.preconditioner is not None or
                                   any(label in APIC_CASES or label in P2G_CASES or label in MG_CASES or label in CONTRACT_CASES for label in selected)):
        parser.error("APIC transfer probes require --transfer apic")
    if "warp_scatter" in selected and args.p2g != "warp":
        parser.error("warp_scatter requires --p2g warp")
    if any(label in MG_CASES for label in selected) and args.preconditioner != "multigrid":
        parser.error("multigrid probes require --preconditioner multigrid")
    stamp = datetime.datetime.now(datetime.timezone.utc)
    output = (args.output or ROOT / "output/validation" / ("projection-" + stamp.strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    report = {"schema_version": 1, "status": "running", "created_at": stamp.isoformat(),
              "host": platform.platform(), "python": sys.version, "gates": GATES,
              "cases": selected, "full_maze_horizon": args.full, "steps_override": args.steps,
              "markers_per_axis": args.markers_per_axis,
              "transfer": args.transfer,
              "p2g": args.p2g,
              "preconditioner": args.preconditioner,
              "catalog_configuration": matches_catalog(args.markers_per_axis, args.transfer, args.p2g, args.preconditioner),
              "repeats": args.repeats, "runs": [], "summaries": {}, "failures": [],
              "method": ("closed-domain, zero-surface-tension incompressible MAC APIC / RT0 / occupied-cell faces"
                         if args.transfer == "apic" else "closed-domain, zero-surface-tension incompressible MAC PIC/FLIP"),
              "scope_warning": "Analytic and bounded scene tests are not general physical certification. PIC/FLIP and WCSPH are different discretizations; particle hashes and trajectories are not required to match. Cooperative GPU lock does not pause other GPU clients.",
              "source_provenance": "Caller-supplied frozen files are hashed; this does not attest how a prebuilt executable was compiled.",
              "build_command": args.build_command}
    report["instrumented_timings"] = args.sanitizer is not None
    with BENCH.gpu_lock(), BENCH.interrupt_on_term():
        report["binary"] = BENCH.fingerprint(args.binary, True)
        report["sources"] = [BENCH.fingerprint(path) for path in args.source]
        report["validator_sources"] = [BENCH.fingerprint(Path(__file__)), BENCH.fingerprint(ROOT / "scripts/benchmark-liquids.py")]
        inputs = [report["binary"], *report["sources"], *report["validator_sources"]]
        if args.sanitizer:
            sanitizer_path = shutil.which("compute-sanitizer")
            if sanitizer_path is None:
                parser.error("compute-sanitizer is not available")
            report["sanitizer"] = {"tool": args.sanitizer, "binary": BENCH.fingerprint(Path(sanitizer_path), True),
                                   "version": BENCH.capture([sanitizer_path, "--version"], 30)}
            inputs.append(report["sanitizer"]["binary"])
        output.mkdir(parents=True, exist_ok=False)
        BENCH.save_report(output, report)
        try:
            for label in selected:
                default_steps, spacing, dt = (CASES | APIC_CASES | P2G_CASES | MG_CASES | CONTRACT_CASES)[label]
                steps = (500 if args.full else args.steps or default_steps) if label == "maze" else (args.steps or default_steps)
                case = (steps, spacing, dt)
                timings = []
                for repeat in range(args.repeats):
                    BENCH.unchanged(inputs)
                    tag = f"{label}-{repeat:02d}"
                    command = [report["binary"]["path"], label, *map(str, case)]
                    if args.markers_per_axis != 2:
                        command.extend(["256", str(args.markers_per_axis)])
                    if args.sanitizer:
                        sanitizer_log = output / (tag + ".sanitizer.log")
                        prefix = [report["sanitizer"]["binary"]["path"], "--tool", args.sanitizer,
                                  "--error-exitcode", "99", "--log-file", str(sanitizer_log)]
                        if args.sanitizer == "memcheck":
                            prefix.extend(["--leak-check", "full"])
                        command = prefix + command
                    report["active_command"] = command
                    BENCH.save_report(output, report)
                    print(tag + ": running", flush=True)
                    result = BENCH.capture(command, args.timeout_s)
                    result.update(label=label, repeat=repeat)
                    (output / (tag + ".stdout")).write_text(result["stdout"])
                    (output / (tag + ".stderr")).write_text(result["stderr"])
                    result["json_records"] = BENCH.measurements(result["stdout"])
                    result["measurement"] = result["json_records"][-1] if result["json_records"] else None
                    result["failures"] = assess(label, case, result, args.full, args.markers_per_axis, args.transfer, args.p2g, args.preconditioner)
                    if args.sanitizer:
                        result["sanitizer_log"] = str(sanitizer_log)
                        log = sanitizer_log.read_text(errors="replace") if sanitizer_log.is_file() else ""
                        result["failures"].extend(sanitizer_failures(log, args.sanitizer))
                    report["runs"].append(result)
                    report.pop("active_command", None)
                    report["failures"].extend(f"{tag}: {error}" for error in result["failures"])
                    BENCH.save_report(output, report)
                    BENCH.unchanged(inputs)
                    if result["interrupted"]:
                        raise KeyboardInterrupt("validation interrupted")
                    if result["failures"]:
                        raise RuntimeError("failed projection fixture: " + tag)
                    if label not in PROBES:
                        timings.append(result["measurement"]["advance_wall_s"])
                if timings:
                    median = statistics.median(timings)
                    report["summaries"][label] = {"advance_seconds": timings,
                        "median_advance_s": median, "physical_horizon_s": steps * dt,
                        "simulated_seconds_per_wall_second": steps * dt / median,
                        "timing_scope": "Native advance only; excludes initialization, final sampling, browser and networking."}
                    BENCH.save_report(output, report)
            report["status"] = "passed"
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
