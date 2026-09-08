#!/usr/bin/env python3
"""Run liquid acceptance gates through splash/descent, not merely initialization.

This is deliberately separate from visual smoke tests. It never controls a live
session. Cooperating science runners share a GPU lock; pause other GPU workloads
before running. Full-horizon wall times include initialization and final sampling.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
# name, steps, spacing, base dt, sigma, nu, sound speed, smoothing ratio.
# These are explicit physical fixtures: changes must appear in the evidence.
CASES = {
    "geometry": ["geometry", 1, .0015, .0001, 0, .000002, 20, 1.5],
    "wall-pressure": ["wall_pressure", 1, .0015, .0001, 0, .000002, 20, 1.5],
    "wall-damping": ["wall_damping", 1, .0015, .0001, 0, .000002, 20, 1.5],
    "transport-constraints": ["transport_constraints", 1, .0015, .0001, 0, .000002, 20, 1.5],
    "coincident-pair": ["coincident_pair", 1, .0015, .0001, 0, .000002, 10, 1.5],
    "stage-warning": ["stage_warning", 1, .0015, .00001, 0, .000002, 10, 1.5],
    "neighbor-limit": ["neighbor_limit", 0, .0005, .00025, .05, .000002, 10, 1.5],
    "neighbor-limit-transport": ["neighbor_limit", 0, .0005, .00025, 0, .000002, 10, 1.5],
    "neighbor-cache": ["neighbor_cache", 0, .0015, .0001, 0, .000002, 10, 1.5],
    "step-limit": ["step_limit", 1, .0015, .0001, 0, .000002, 10, 1.5],
    "freefall": ["freefall", 100, .0015, .0001, 0, .000002, 10, 1.5],
    "freefall-half-dt": ["freefall", 200, .0015, .00005, 0, .000002, 10, 1.5],
    "freefall-boost": ["freefall_boost", 100, .0015, .0001, 0, .000002, 10, 1.5],
    "hydrostatic": ["hydrostatic", 1000, .0015, .0001, 0, .000002, 20, 1.5],
    "momentum": ["momentum", 100, .0015, .0001, .05, .000002, 10, 1.5],
    "transport-momentum": ["transport_momentum", 100, .0015, .0001, 0, .000002, 10, 1.5],
    "laplace": ["laplace", 1500, .0005, .0001, .05, .000002, 10, 1.5],
    "catalog-capillary": ["catalog_capillary", 600, .0005, .00025, .05, .000002, 10, 1.5],
    "catalog-capillary-high": ["catalog_capillary", 600, .0005 * 2 / 3, .00025, .05, .000002, 10, 1.5],
    "impact": ["catalog_impact", 600, .00075, .00025, .05, .000002, 20, 1.5],
    "maze": ["catalog_maze_covered", 2000, .0015, .00025, 0, .000001, 80, 1.5],
    "maze-high": ["catalog_maze_covered", 2000, .001, .00025, 0, .000001, 80, 1.5],
}


def source_hashes(paths=None):
    paths = paths or [ROOT / "crates/sim-lab/native/liquid.cu", ROOT / "crates/sim-lab/native/liquid.h",
                      ROOT / "crates/sim-lab/native/liquid_neighbors.cuh"]
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def covers_full_suite(selected):
    return set(selected) == set(CASES)


def assess(label, record, exit_code):
    """Independent gates: a characterization executable's exit 0 is insufficient."""
    failures = []
    if exit_code != 0:
        failures.append(f"native exit code {exit_code}")
    if not isinstance(record, dict):
        return failures + ["missing JSON measurement"]
    case = CASES[label]
    if record.get("case") != case[0]:
        failures.append("wrong numerical fixture")

    def number(key):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"missing/nonfinite {key}")
            return None
        return value

    def below(key, limit, absolute=False):
        value = number(key)
        if value is not None and (abs(value) if absolute else value) >= limit:
            failures.append(f"{key}={value} must be < {limit}")

    if label == "geometry":
        if record.get("cpu_only") is not True or record.get("face_probes", 0) < 21:
            failures.append("finite wall/rim probes incomplete")
        return failures
    if label == "wall-pressure":
        if record.get("gauge_pressure_Pa") not in (-100, 100) or record.get("flags") != 0:
            failures.append("invalid signed wall-pressure probe")
        below("max_acceleration", .001, True)
        below("max_density_rate", 1e-5, True)
        return failures
    if label == "wall-damping":
        if record.get("cpu_only") is not True or record.get("power_probes", 0) < 9000:
            failures.append("wall acoustic power probes incomplete")
        below("max_positive_power", 1e-12)
        below("max_relative_power_error", 1e-6, True)
        return failures
    if label == "transport-constraints":
        if record.get("cpu_only") is not True or record.get("constraint_probes", 0) < 81:
            failures.append("transport intersection probes incomplete")
        if record.get("rank_checks") != [1, 2, 3]:
            failures.append("plane, line and zero-dimensional constraints were not exercised")
        below("max_normal_residual", 1e-6, True)
        below("max_norm_increase", 1e-6)
        return failures
    if label == "stage-warning":
        if record.get("accepted_flags") != 128 or record.get("rejected_flags") != 0:
            failures.append("accepted/rejected force-stage warning latch is incorrect")
        if record.get("accepted_transport_flags") != 1024 or record.get("rejected_transport_flags") != 0:
            failures.append("accepted/rejected transport-stage warning latch is incorrect")
        if record.get("accepted_substeps") != 1 or record.get("rejected_substeps") != 2:
            failures.append("manufactured rejected trial was not exercised")
        elapsed = number("time_s")
        if elapsed is not None and not math.isclose(elapsed, .00001, rel_tol=1e-9, abs_tol=1e-14):
            failures.append("stage warning changed the physical clock")
        return failures
    if label == "coincident-pair":
        if record.get("cpu_only") is not False or record.get("gpu_rhs_finite") is not True:
            failures.append("actual GPU coincident-pair RHS was not exercised")
        probes, particles = number("pair_probes"), number("gpu_particles")
        if probes is not None and probes < 504:
            failures.append("pair contraction reference sweep incomplete")
        if particles is not None and particles < 2:
            failures.append("coincident-pair fixture needs two fluid particles")
        if record.get("gpu_pair_distance_m") != 0 or record.get("flags") != 0:
            failures.append("coincident-pair fixture did not evaluate exact coincidence cleanly")
        power = number("max_positive_diffusion_power")
        if power is not None and power > 0:
            failures.append("coincident density diffusion injected energy")
        below("max_relative_contraction_error", 1e-6, True)
        number("max_relative_kernel_factor_error")
        below("max_kernel_roundoff_bound_ratio", 1, True)
        below("max_pair_exchange_imbalance", 1e-7, True)
        below("raw_force_resultant_N", 1e-7, True)
        below("relative_mass_error", 1e-12, True)
        return failures
    if label in ("neighbor-limit", "neighbor-limit-transport"):
        count, flags = number("particles"), number("flags")
        if count is not None and count < 513:
            failures.append("fixture did not exceed the neighbor cap")
        if flags is not None and (not isinstance(flags, int) or not flags & 4):
            failures.append("overfull neighborhood was not rejected")
        if record.get("max_neighbors") != 512:
            failures.append("neighbor cap changed")
        return failures
    if label == "neighbor-cache":
        if record.get("passes") != 4 or record.get("rows_checked", 0) < 28:
            failures.append("cache order comparison did not cover all four fixtures")
        if record.get("overflow_rows", 0) < 1:
            failures.append("bounded cache overflow fallback was not exercised")
        if record.get("support_shells_and_coincidence") is not True or record.get("stage_rebuild") is not True:
            failures.append("support boundary/coincidence/provisional-stage cache tests incomplete")
        return failures
    if label == "step-limit":
        accepted = number("accepted_prefix_time_s")
        if accepted is not None and not 0 < accepted < .01:
            failures.append("invalid accepted-prefix clock")
        if record.get("flags") != 64 or record.get("substeps") != 1:
            failures.append("step-cap rejection contract failed")
        return failures

    elapsed = number("time_s")
    if elapsed is not None and not math.isclose(elapsed, case[1] * case[3], rel_tol=1e-8, abs_tol=1e-10):
        failures.append("did not reach required physical horizon")
    if record.get("steps") != case[1]:
        failures.append("incomplete base steps")
    for key, expected in zip(
        ["spacing_m", "base_dt_s", "surface_tension_N_m", "viscosity_m2_s", "sound_speed_m_s", "h_ratio"],
        case[2:],
    ):
        actual = number(key)
        if actual is not None and not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-14):
            failures.append(f"fixture mismatch: {key}")
    if record.get("flags") != 0 or record.get("first_warning_flags") != 0:
        failures.append("numerical warning/failure occurred during run")
    first_warning = number("first_warning_time_s")
    if first_warning is not None and first_warning >= 0:
        failures.append("transient warning cannot be hidden by final recovery")
    below("relative_mass_error", 1e-12, True)
    below("density_error", .02, True)
    below("max_mach", .1, True)
    if label.startswith("freefall"):
        below("center_of_mass_error_m", 1e-6, True)
        below("momentum_error_kg_m_s", 1e-7, True)
    if label in ("momentum", "transport-momentum"):
        below("momentum_error_kg_m_s", 1e-7, True)
    if label == "transport-momentum":
        maximum_shift = number("max_shift_speed_seen_m_s")
        if maximum_shift is not None and maximum_shift <= 1e-5:
            failures.append("nonuniform transport fixture did not exercise redistribution")
    if label == "hydrostatic":
        below("max_speed", .01, True)
        below("max_particle_displacement_m", .25 * case[2], True)
    if label == "laplace" or label.startswith("catalog-capillary"):
        measured, expected = number("interior_pressure_Pa"), number("laplace_pressure_Pa")
        if measured is not None and expected is not None and (expected <= 0 or abs(measured / expected - 1) >= .1):
            failures.append("Laplace pressure error must be < 10%")
        below("max_speed", .005, True)
        below("relative_rms_radius_change", .005, True)
        below("momentum_error_kg_m_s", 1e-7, True)
    if label.startswith("maze"):
        if record.get("wall_mask") != 63:
            failures.append("covered-maze fixture must have all six physical walls")
        arrived, count = number("particles_below_last_baffle"), number("particles")
        if arrived is not None and count is not None and (count <= 0 or arrived / count < .01):
            failures.append("less than 1% of liquid traversed the final baffle")
    return failures


def capture(command, timeout):
    start = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=False)
        return {"command": command, "exit_code": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr, "wall_s": time.perf_counter() - start}
    except subprocess.TimeoutExpired as error:
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        return {"command": command, "exit_code": 124, "stdout": decode(error.stdout),
                "stderr": decode(error.stderr) + "\nValidation timed out.", "wall_s": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", action="append", choices=list(CASES), dest="cases")
    parser.add_argument("--binary", type=Path, help="Use an already built native harness (its SHA-256 is recorded)")
    parser.add_argument("--source", type=Path, action="append",
                        help="Frozen build input for a prebuilt binary; repeat for each source/header")
    parser.add_argument("--cuda-arch", default="sm_121")
    parser.add_argument("--timeout-s", type=float, default=1800)
    args = parser.parse_args()
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("timeout must be positive and finite")
    if args.source and not args.binary:
        parser.error("--source is only for a prebuilt --binary")
    selected = args.cases or list(CASES)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (args.output or ROOT / "output" / "validation" / ("liquids-" + stamp)).resolve()
    with open("/tmp/galaxy-science-validation.lock", "a", encoding="utf-8") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another science validation owns the GPU lock")
        output.mkdir(parents=True, exist_ok=False)
        report = {"schema_version": 1, "created_at": stamp, "status": "running", "runs": [],
                  "scope": selected, "full_suite": covers_full_suite(selected),
                  "interpretation": "Acceptance of these bounded fixtures is not general solver certification or a real-time claim.",
                  "timing_scope": "Process wall time includes CUDA initialization, integration, reductions and final sampling.",
                  "source_sha256": source_hashes(args.source) if args.source or not args.binary else None,
                  "workspace_source_sha256": source_hashes(),
                  "source_provenance": "Caller-supplied frozen inputs" if args.source else
                      ("Unknown prebuilt inputs; workspace hashes do not establish binary provenance" if args.binary else "Built from workspace inputs"),
                  "binary_prebuilt": bool(args.binary),
                  "revision": capture(["git", "rev-parse", "HEAD"], 30),
                  "cuda": capture(["nvcc", "--version"], 30),
                  "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], 30)}
        def save():
            (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        save()
        try:
            binary = args.binary.resolve() if args.binary else output / "liquid-tests"
            if not args.binary:
                report["build"] = capture(["nvcc", "-std=c++17", "-O2", "-arch=" + args.cuda_arch,
                    "-DLAB_LIQUID_TEST_MAIN", "crates/sim-lab/native/liquid.cu", "-o", str(binary)], args.timeout_s)
                save()
                if report["build"]["exit_code"] != 0:
                    raise RuntimeError("native harness build failed")
                if source_hashes() != report["source_sha256"]:
                    raise RuntimeError("native source changed during build; binary provenance is ambiguous")
            report["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            for label in selected:
                if args.source and source_hashes(args.source) != report["source_sha256"]:
                    raise RuntimeError("declared prebuilt sources changed during validation")
                print(f"{label}: running", flush=True)
                # Stop promptly on transient warning; assess still requires the
                # entire horizon, so a failed startup cannot count as a pass.
                result = capture([str(binary), *map(str, CASES[label]), "until_warning"], args.timeout_s)
                result["label"] = label
                records = []
                for line in result["stdout"].splitlines():
                    try:
                        records.append(json.loads(line, parse_constant=lambda value: None))
                    except json.JSONDecodeError:
                        pass
                result["measurement"] = records[-1] if records else None
                if label == "wall-pressure":
                    result["measurements"] = records
                    result["failures"] = [failure for record in records for failure in assess(label, record, result["exit_code"])]
                    if len(records) != 2 or {r.get("gauge_pressure_Pa") for r in records if isinstance(r, dict)} != {-100, 100}:
                        result["failures"].append("both positive and negative gauge pressure must be measured")
                else:
                    result["failures"] = assess(label, result["measurement"], result["exit_code"])
                result["passed"] = not result["failures"]
                report["runs"].append(result)
                save()
                print(f"{label}: {'PASS' if result['passed'] else 'FAIL'} ({result['wall_s']:.3f}s wall)", flush=True)
                for failure in result["failures"]:
                    print("  " + failure, flush=True)
            if args.source and source_hashes(args.source) != report["source_sha256"]:
                raise RuntimeError("declared prebuilt sources changed during validation")
            report["status"] = "passed" if all(run["passed"] for run in report["runs"]) else "failed"
        except Exception as error:
            report["status"] = "failed"
            report["error"] = str(error)
            raise
        finally:
            save()
            print(f"Evidence: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
