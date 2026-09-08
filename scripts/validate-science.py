#!/usr/bin/env python3
"""Run reproducible force and equal-physical-time convergence checks on a quiet GPU."""
import argparse
import contextlib
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def capture(command):
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    return {"command": command, "exit_code": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


@contextlib.contextmanager
def gpu_validation_lock(parser):
    """Hold the cooperating-run lock, closing it on every exit path."""
    with open("/tmp/galaxy-science-validation.lock", "a", encoding="utf-8") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another scientific-validation run already owns the GPU lock")
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preset", default="major-merger-debug")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--duration-myr", type=float, default=20.0)
    parser.add_argument("--timesteps", type=float, nargs="+", default=[0.2, 0.1, 0.05])
    parser.add_argument("--max-p99", type=float, default=0.05)
    parser.add_argument("--max-force-error", type=float, default=0.10)
    parser.add_argument("--max-energy-drift", type=float)
    parser.add_argument("--max-radius-change", type=float)
    parser.add_argument("--max-height-change", type=float)
    parser.add_argument("--max-substeps", type=int)
    parser.add_argument("--isolate-galaxy", type=int)
    parser.add_argument("--fail-on-timestep-limit", action="store_true")
    parser.add_argument("--force-only", action="store_true")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0 or not math.isfinite(args.duration_myr) or args.duration_myr <= 0:
        parser.error("samples and duration must be positive and finite")
    for dt in args.timesteps:
        if not math.isfinite(dt) or dt <= 0 or not math.isclose(args.duration_myr / dt, round(args.duration_myr / dt)):
            parser.error("each timestep must divide duration exactly")
    for limit in [args.max_p99, args.max_force_error, args.max_energy_drift,
                  args.max_radius_change, args.max_height_change]:
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            parser.error("error limits must be finite and nonnegative")
    if args.max_substeps is not None and not 1 <= args.max_substeps <= 128:
        parser.error("max-substeps must be between 1 and 128")
    if args.isolate_galaxy is not None and args.isolate_galaxy < 0:
        parser.error("isolate-galaxy must be nonnegative")
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    # Cooperating validation runs serialize; this does not stop live sessions.
    with gpu_validation_lock(parser):
        validate(args, root)


def validate(args, root):
    print("Run on a quiet Spark: pause other simulations before interpreting timings.", flush=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output or root / "output" / "validation" / stamp
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "created_at": stamp, "runs": [],
              "revision": capture(["git", "rev-parse", "HEAD"]),
              "worktree": capture(["git", "status", "--short"]),
              "rust": capture(["rustc", "--version"]),
              "cuda": capture(["nvcc", "--version"]),
              "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])}

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(label, command):
        print(f"{label}: {' '.join(command)}", flush=True)
        result = capture(command)
        result["label"] = label
        report["runs"].append(result)
        (output / f"{label}.stdout").write_text(result["stdout"])
        (output / f"{label}.stderr").write_text(result["stderr"])
        save()
        if result["exit_code"] != 0:
            print(result["stderr"], file=sys.stderr)
            raise RuntimeError(f"{label} failed; complete evidence in {output}")
        return result

    try:
        if not args.no_build:
            run("build", ["cargo", "build", "--locked", "--release", "-p", "sim-cuda", "--bins"])
        run("force", ["target/release/force_check", "--preset", args.preset,
            "--samples", str(args.samples), "--json", "--max-p99", str(args.max_p99),
            "--max-error", str(args.max_force_error)])
        epochs = []
        if not args.force_only:
            for index, dt in enumerate(args.timesteps):
                steps = round(args.duration_myr / dt)
                command = ["target/release/solver_diag", "--preset", args.preset,
                    "--analytic-ics", "--collisionless", "--newtonian", "--json", "--steps", str(steps),
                    "--batch", str(max(1, steps // 5)), "--base-timestep-myr", str(dt)]
                for flag in ["max_energy_drift", "max_radius_change", "max_height_change"]:
                    value = getattr(args, flag)
                    if value is not None:
                        command += ["--" + flag.replace("_", "-"), str(value)]
                for flag in ["max_substeps", "isolate_galaxy"]:
                    value = getattr(args, flag)
                    if value is not None:
                        command += ["--" + flag.replace("_", "-"), str(value)]
                if args.fail_on_timestep_limit:
                    command += ["--fail-on-timestep-limit"]
                result = run(f"convergence-{index}", command)
                records = [json.loads(line) for line in result["stdout"].splitlines() if line.strip()]
                last = [r for r in records if r.get("kind") == "epoch"][-1]
                if not math.isclose(last["sim_time_myr"], args.duration_myr, rel_tol=1e-9, abs_tol=1e-9):
                    raise RuntimeError("convergence runs did not reach equal physical times")
                limits = [r for r in records if r.get("kind") == "timestep"]
                epochs.append({"timestep_myr": dt, "final_epoch": last,
                               "timestep_limits": limits})
        report["convergence"] = epochs
        report["status"] = "passed"
        report["interpretation"] = "Force tolerances and any explicitly supplied stability gates passed. Equal-time convergence values are reported, not automatically a convergence-order certificate."
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        save()
        print(f"Evidence: {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
