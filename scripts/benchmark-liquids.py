#!/usr/bin/env python3
"""Compare prebuilt liquid harnesses on a quiet GPU; never control live sessions.

Example (supply the frozen source/header files actually used for each build):
  python3 scripts/benchmark-liquids.py --reference /path/baseline/liquid-native \
    --candidate /path/candidate/liquid-native \
    --reference-source /path/baseline/liquid.cu --reference-source /path/baseline/liquid.h \
    --candidate-source /path/candidate/liquid.cu --candidate-source /path/candidate/liquid.h

Defaults: 40 steps per case, one warmup per binary, four AB/BA timed pairs.
Use --horizon full --repeats 1 for expensive .5s maze/.15s impact/drop checks.
Exact canonical x/v/rho/p hashes AND common physical summaries must match.
This is an optimization regression check, not general physical certification.
"""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import stat
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
GPU_LOCK = Path("/tmp/galaxy-science-validation.lock")
# Native args: scenario, steps, spacing, base_dt, sigma, nu, sound speed, h/dx.
CASES = {
    "maze": ["catalog_maze_covered", 40, .0015, .00025, 0, .000001, 80, 1.5],
    "impact": ["catalog_impact", 40, .00075, .00025, .05, .000002, 20, 1.5],
    # The unrelaxed short drop is not a settled Laplace acceptance test.
    "capillary": ["droplet", 40, .0005, .00025, .05, .000002, 10, 1.5],
}
FULL_STEPS = {"maze": 2000, "impact": 600, "capillary": 600}
TIMING_FIELDS = {"advance_wall_s"}


def fingerprint(path, executable=False):
    path = Path(path).resolve(strict=True)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"not a regular file: {path}")
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"not executable: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def unchanged(inputs):
    for entry in inputs:
        if fingerprint(entry["path"]) != entry:
            raise RuntimeError(f"input changed during benchmark: {entry['path']}")


@contextlib.contextmanager
def gpu_lock():
    fd = os.open(GPU_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("GPU lock must be a regular file")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another science validation owns the GPU lock") from error
        yield


@contextlib.contextmanager
def interrupt_on_term():
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt("benchmark terminated")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def kill_group(process):
    # Every benchmark owns a new session, never a live service process group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def capture(command, timeout):
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
    timed_out = interrupted = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        timed_out = isinstance(error, subprocess.TimeoutExpired)
        interrupted = not timed_out
        kill_group(process)
        stdout, stderr = process.communicate(timeout=5)
    finally:
        if process.poll() is None:
            kill_group(process)
            process.wait(timeout=5)
    return {"command": command, "exit_code": process.returncode,
            "timed_out": timed_out, "interrupted": interrupted,
            "wall_s": time.perf_counter() - started,
            "stdout": stdout.decode(errors="replace"), "stderr": stderr.decode(errors="replace")}


def measurements(stdout):
    records = []
    for line in stdout.splitlines():
        try:
            def reject_constant(value):
                raise ValueError(value)

            def finite_float(value):
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(value)
                return number

            record = json.loads(line, parse_constant=reject_constant, parse_float=finite_float)
        except json.JSONDecodeError:
            continue
        except ValueError as error:
            record = {"invalid_json_number": str(error)}
        records.append(record)
    return records


def assess(label, case, result, full):
    failures = []
    if result["exit_code"] != 0 or result["timed_out"] or result["interrupted"]:
        failures.append("subprocess did not complete successfully")
    record = result.get("measurement")
    if any(isinstance(item, dict) and "invalid_json_number" in item for item in result.get("json_records", [])):
        failures.append("nonfinite JSON measurement")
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

    def below(key, limit):
        value = number(key)
        if value is not None and (value < 0 or value >= limit):
            failures.append(f"{key} must be in [0, {limit})")

    if record.get("case") != case[0]:
        failures.append("wrong numerical fixture")
    exact("steps", case[1])
    elapsed = number("time_s")
    if elapsed is not None and not math.isclose(elapsed, case[1] * case[3], rel_tol=1e-8, abs_tol=1e-10):
        failures.append("incomplete/wrong physical horizon")
    for key, expected in zip(["spacing_m", "base_dt_s", "surface_tension_N_m", "viscosity_m2_s",
                              "sound_speed_m_s", "h_ratio"], case[2:]):
        value = number(key)
        if value is not None and not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-14):
            failures.append(f"wrong fixture parameter {key}")
    exact("wall_mask", {"maze": 63, "impact": 55, "capillary": 0}[label])
    exact("flags", 0)
    exact("first_warning_flags", 0)
    warning = number("first_warning_time_s")
    if warning is not None and warning >= 0:
        failures.append("transient warning occurred, even if final fields recovered")
    below("relative_mass_error", 1e-12)
    below("density_error", .02)
    below("max_mach", .1)
    count = number("particles")
    if count is not None and (not isinstance(count, int) or count < 1):
        failures.append("invalid particle count")
    walls = number("walls")
    if walls is not None and (not isinstance(walls, int) or walls < 0):
        failures.append("invalid wall count")
    substeps = number("substeps")
    if substeps is not None and (not isinstance(substeps, int) or substeps < case[1]):
        failures.append("incomplete integration substeps")
    if not isinstance(record.get("sample_fnv1a64"), str) or not re.fullmatch(r"[0-9a-fA-F]{1,16}", record["sample_fnv1a64"]):
        failures.append("missing canonical field hash")
    if "advance_wall_s" in record:
        advance = number("advance_wall_s")
        if advance is not None and (advance <= 0 or advance > result["wall_s"] * 1.05):
            failures.append("invalid integration wall time")
    if full and label == "capillary":
        pressure, laplace = number("interior_pressure_Pa"), number("laplace_pressure_Pa")
        if pressure is not None and laplace is not None and (laplace <= 0 or abs(pressure / laplace - 1) >= .1):
            failures.append("Laplace pressure error >= 10%")
        below("max_speed", .005)
        below("momentum_error_kg_m_s", 1e-7)
        shape = number("relative_rms_radius_change")
        if shape is not None and abs(shape) >= .005:
            failures.append("static radius drift >= .5%")
    if full and label == "maze":
        arrived = number("particles_below_last_baffle")
        if arrived is not None and count is not None and (count <= 0 or arrived / count < .01):
            failures.append("fewer than 1% of samples reached the interior last bay")
    return failures


def compare(reference, candidate):
    """Exact canonical field bytes plus every reference physical-summary field."""
    failures = []
    for key, expected in reference.items():
        if key in TIMING_FIELDS:
            continue
        if key not in candidate:
            failures.append(f"candidate omitted {key}")
        elif candidate[key] != expected:
            failures.append(f"different {key}: {expected!r} vs {candidate[key]!r}")
    return failures


def summarize(pairs, metric, max_slowdown):
    if metric == "auto":
        metric = "advance" if all("advance_wall_s" in run["measurement"] for pair in pairs for run in pair) else "process"
    key = "advance_wall_s" if metric == "advance" else "wall_s"

    def value(run):
        result = run["measurement"].get(key) if metric == "advance" else run[key]
        if not isinstance(result, (int, float)) or not math.isfinite(result) or result <= 0:
            raise ValueError(f"missing/invalid timing metric {key}")
        return result

    reference = [value(pair[0]) for pair in pairs]
    candidate = [value(pair[1]) for pair in pairs]
    ratios = [a / b for a, b in zip(reference, candidate)]
    median = statistics.median(ratios)
    return {"metric": key, "repeats": len(pairs), "reference_seconds": reference,
            "candidate_seconds": candidate, "reference_median_s": statistics.median(reference),
            "candidate_median_s": statistics.median(candidate), "paired_speedups": ratios,
            "paired_speedup_median": median, "paired_speedup_min": min(ratios),
            "paired_speedup_max": max(ratios), "paired_speedup_geomean": math.exp(statistics.mean(map(math.log, ratios))),
            "max_slowdown_fraction": max_slowdown, "regression": median < 1 / (1 + max_slowdown),
            "interpretation": "Median paired speed ratio, not a confidence interval or GPU-only kernel timing. A ratio <=1 is not an improvement."}


def save_report(output, report):
    temporary = output / "report.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output / "report.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for side in ("reference", "candidate"):
        parser.add_argument("--" + side, type=Path, required=True)
        parser.add_argument("--" + side + "-source", type=Path, action="append", required=True)
        parser.add_argument("--" + side + "-build-command", help="Recorded provenance, not executed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=list(CASES), action="append", dest="cases")
    parser.add_argument("--horizon", choices=["short", "full"], default="short")
    parser.add_argument("--steps", type=int, help="Override each selected case; not full-horizon acceptance")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--metric", choices=["auto", "advance", "process"], default="auto")
    parser.add_argument("--max-slowdown", type=float, default=.03, help="Allowed median paired slowdown fraction (default .03)")
    args = parser.parse_args(argv)
    if not 0 <= args.warmups <= 10 or not 1 <= args.repeats <= 100:
        parser.error("warmups must be 0..10 and repeats 1..100")
    if args.steps is not None and (not 1 <= args.steps <= 10000 or args.horizon == "full"):
        parser.error("steps must be 1..10000 and cannot override full horizons")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0 or not math.isfinite(args.max_slowdown) or args.max_slowdown < 0:
        parser.error("timeout must be positive; slowdown allowance must be finite and nonnegative")
    selected = list(dict.fromkeys(args.cases or CASES))
    stamp = datetime.datetime.now(datetime.timezone.utc)
    output = (args.output or ROOT / "output/validation" / ("liquid-ab-" + stamp.strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    report = {"schema_version": 1, "status": "running", "created_at": stamp.isoformat(),
              "host": platform.platform(), "python": sys.version, "cases": selected,
              "horizon": args.horizon, "steps_override": args.steps, "warmups": args.warmups,
              "repeats": args.repeats, "comparison": "exact canonical field hash and common physical values",
              "timing_scope": "advance_wall_s excludes initialization/final sampling when both harnesses provide it; otherwise whole-process wall time is used for both.",
              "scope_warning": "Cooperative lock does not pause other GPU clients. Use identical production build flags on a quiet GPU. Short capillary uses the native droplet fixture, not the settled catalog_capillary fixture. Short checks are not full-horizon validation.",
              "source_provenance": "Caller-supplied frozen files are hashed independently for each binary; this does not attest that a prebuilt binary was compiled from them.",
              "binaries": {}, "runs": [], "comparisons": [], "summaries": {}, "failures": []}
    with gpu_lock(), interrupt_on_term():
        for side in ("reference", "candidate"):
            report["binaries"][side] = {"binary": fingerprint(getattr(args, side), True),
                "sources": [fingerprint(path) for path in getattr(args, side + "_source")],
                "build_command": getattr(args, side + "_build_command")}
        inputs = [entry for provenance in report["binaries"].values() for entry in [provenance["binary"], *provenance["sources"]]]
        output.mkdir(parents=True, exist_ok=False)
        save_report(output, report)
        try:
            for label in selected:
                case = CASES[label].copy()
                case[1] = args.steps or (FULL_STEPS[label] if args.horizon == "full" else case[1])
                if label == "capillary" and args.horizon == "full":
                    case[0] = "catalog_capillary"
                pairs, baseline = [], None
                for index in range(args.warmups + args.repeats):
                    warmup = index < args.warmups
                    repeat = index if warmup else index - args.warmups
                    order = ["reference", "candidate"] if repeat % 2 == 0 else ["candidate", "reference"]
                    pair = {}
                    for side in order:
                        unchanged(inputs)
                        tag = f"{label}-{'warmup' if warmup else 'repeat'}-{repeat:02d}-{side}"
                        command = [report["binaries"][side]["binary"]["path"], *map(str, case), "until_warning"]
                        report["active_command"] = command
                        save_report(output, report)
                        print(tag + ": running", flush=True)
                        result = capture(command, args.timeout_s)
                        result.update(label=label, side=side, warmup=warmup, repeat=repeat)
                        (output / (tag + ".stdout")).write_text(result["stdout"])
                        (output / (tag + ".stderr")).write_text(result["stderr"])
                        result["json_records"] = measurements(result["stdout"])
                        result["measurement"] = result["json_records"][-1] if result["json_records"] else None
                        result["failures"] = assess(label, case, result, args.horizon == "full")
                        report["runs"].append(result)
                        report.pop("active_command", None)
                        report["failures"].extend(f"{tag}: {error}" for error in result["failures"])
                        save_report(output, report)
                        unchanged(inputs)
                        if result["interrupted"]:
                            raise KeyboardInterrupt("benchmark interrupted")
                        if result["failures"]:
                            raise RuntimeError("invalid/incomplete benchmark run: " + tag)
                        pair[side] = result
                    differences = compare(pair["reference"]["measurement"], pair["candidate"]["measurement"])
                    if baseline is not None:
                        differences.extend("reference repeat changed: " + error for error in compare(baseline, pair["reference"]["measurement"]))
                    else:
                        baseline = pair["reference"]["measurement"]
                    report["comparisons"].append({"label": label, "warmup": warmup, "repeat": repeat, "differences": differences})
                    report["failures"].extend(f"{label}: {error}" for error in differences)
                    save_report(output, report)
                    if differences:
                        raise RuntimeError("physical comparison failed: " + label)
                    if not warmup:
                        pairs.append((pair["reference"], pair["candidate"]))
                summary = summarize(pairs, args.metric, args.max_slowdown)
                report["summaries"][label] = summary
                if summary["regression"]:
                    report["failures"].append(label + ": performance regression beyond allowed slowdown")
                print(f"{label}: median {summary['paired_speedup_median']:.3f}x ({summary['metric']})", flush=True)
                save_report(output, report)
            report["status"] = "failed" if report["failures"] else "passed"
        except (Exception, KeyboardInterrupt) as error:
            report["status"] = "failed"
            report["error"] = str(error)
        finally:
            save_report(output, report)
    print(str(output / "report.json"), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
