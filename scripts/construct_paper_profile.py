#!/usr/bin/env python3
"""Reproducible, explicitly incomplete numerical Appendix-A/B reconstruction.

An output is an audit artifact, never permission to display a complete paper
solution. The exterior pressure is computed, not fitted. All physical and
numerical parameters must be supplied in the input JSON. No GPU/server writes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import mpmath as mp

from paper_axis_precision import AxisLogEvaluator, AxisPrecisionParameters
from paper_axis_profile import AxisParameters, EtaMapping, PressureDatum as AxisPressure, solve_axis, convergence_report
from paper_pressure_datum import PressureParameters, PressureDatum, PAPER_URL, PAPER_SHA256, REFERENCE_COMMIT


REPRESENTATION_FLAGS = {"F_axis_subnormal_or_underflow", "pressure_coupling_underflow"}
MISSING = ["continued inner/exterior profile and five matching moments",
           "stress-cone qualification and all sufficiently-small parameter conditions",
           "corrected background, including axial viscosity and radial momentum",
           "oscillatory vector potentials and their amplitude evolution",
           "complete harmonic/stress/mean/moment correction cycle",
           "finite-window full Cartesian residual convergence",
           "smooth compact forcing and its terminal extension"]


def encode(value):
    """Keep high-precision scalar data as decimal strings, not rounded JSON floats."""
    if isinstance(value, np.longdouble):
        if not np.isfinite(value):
            raise ValueError("nonfinite longdouble result")
        return np.format_float_scientific(value, precision=36, unique=False)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, default=encode, indent=2, allow_nan=False)+"\n")


def source_hashes():
    paths = sorted(Path(__file__).parent.glob("paper_*.py")) + [Path(__file__)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def construct(inputs, output):
    """Run both resolutions; preserve failures as first-class results."""
    from paper_pressure_array import pressure_callbacks
    from paper_profile_evolution import axis_profile, evolve
    from paper_profile_fd import diagnose_values
    from paper_physical_residual import AxisField, full_ns_residual

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "input.json", inputs)
    started = time.perf_counter()
    report = dict(schema_version=1, status="incomplete", theorem_qualified=False,
                  full_navier_stokes_solution=False, render_eligible=False,
                  missing_components=MISSING, input=inputs,
                  sources={"paper_url": PAPER_URL, "paper_sha256": PAPER_SHA256,
                           "formalization_commit": REFERENCE_COMMIT,
                           "implementations": source_hashes()},
                  platform={"machine": platform.machine(), "python": sys.version,
                            "numpy": np.__version__, "longdouble_bits": np.finfo(np.longdouble).nmant+1},
                  timing_seconds={})
    try:
        n = inputs["numerics"]
        if not 0 < n["tolerance"] < 1:
            raise ValueError("require an explicit tolerance in (0,1)")
        probe_input = n["physical_probe"]
        if type(probe_input["refinements"]) is not int or not 2 <= probe_input["refinements"] <= 5:
            raise ValueError("require between two and five physical stencil refinements")
        if n["precision"] != "longdouble" or np.finfo(np.longdouble).eps > 1e-30:
            raise ValueError("this construction runner requires native binary128")
        for section in ("pressure", "axis"):
            if any(not isinstance(v, str) for v in inputs[section].values()):
                raise ValueError("all physical parameters must be explicit decimal strings")
        pp = PressureParameters(**{k: float(v) for k, v in inputs["pressure"].items()})
        datum = PressureDatum(pp, quadrature_order=n["pressure_order"])
        pressure_audit = [datum.evaluate(e) for e in (-1., -.5, 0., .5, 1.)]
        write_json(output / "pressure.json", pressure_audit)
        value, derivative, adapter_audit = pressure_callbacks(datum, dtype=np.longdouble)
        pressure = AxisPressure(value, derivative, json.dumps(datum.provenance, sort_keys=True), datum.log_scale)
        decimals = AxisPrecisionParameters(h=inputs["pressure"]["h"], **inputs["axis"])
        parameters = AxisParameters(**{k: np.longdouble(v) for k, v in asdict(decimals).items()})
        logs = AxisLogEvaluator(decimals, n["mp_digits"])
        mapping = EtaMapping(**{k: np.longdouble(v) for k, v in n["eta_mapping"].items()})
        report["pressure_adapter"] = adapter_audit
        report["pressure_max_normalized_quadrature_difference"] = max(
            max(row["quadrature"]["absolute_differences"]) for row in pressure_audit)
        report["pressure_explicit_checks"] = pressure_audit[2]["explicit_parameter_checks"]
        report["pressure_direct_schedule_checks"] = pressure_audit[2]["direct_schedule_checks"]
        report["timing_seconds"]["pressure_and_setup"] = time.perf_counter()-started
        solutions = []
        resolutions = n["resolutions"]
        if len(resolutions) != 2 or resolutions[1]["eta_degree"] <= resolutions[0]["eta_degree"] or resolutions[1]["radial_degree"] <= resolutions[0]["radial_degree"]:
            raise ValueError("supply two strictly refined eta/radial resolutions")
        for index, resolution in enumerate(resolutions):
            mark = time.perf_counter()
            print(f"Computing inner profile {index+1}/2: {resolution}", flush=True)
            solution = solve_axis(parameters, pressure, **resolution, y_max=n["y_max"],
                                  eta_mapping=mapping, precision="longdouble", log_evaluator=logs)
            solutions.append(solution)
            write_json(output / f"resolution-{index}.json", solution.diagnostics)
            report["timing_seconds"][f"resolution_{index}"] = time.perf_counter()-mark
        coarse, fine = solutions
        comparison = convergence_report(coarse, fine, tolerance=n["tolerance"])
        report["refinement"] = comparison
        report["fine_diagnostics"] = fine.diagnostics
        report["physical_amplitude_representable"] = not bool(REPRESENTATION_FLAGS.intersection(fine.diagnostics["numerical_flags"]))
        normalized_pass = (max(comparison["relative_differences"].values()) <= n["tolerance"] and
                           max(comparison["fine_common_grid_residuals"][k] for k in
                               ("angular_max_relative", "axial_max_relative")) <= n["tolerance"] and
                           not (set(fine.diagnostics["numerical_flags"])-REPRESENTATION_FLAGS))
        report["normalized_profile_refinement_pass"] = bool(normalized_pass)
        report["normalized_pass_scope"] = (
            "Normalized Phi/U equations and their refinement only. Underflowed physical F and its pressure coupling remain flagged; "
            "this is not a representable full velocity field or an error certificate for discarded terms.")
        # Independent finite differences consume values, never solver jets.
        peak = np.longdouble(mp.nstr(logs.axis_peak(), 80))
        probe_Y = np.array([".4", "2", "3.8"], dtype=np.longdouble)
        probe_eta = np.array([np.longdouble("-.4"), peak, np.longdouble(".003"), np.longdouble(".4")])
        fd = []
        print("Checking independent value-only finite differences", flush=True)
        for step_y, step_eta in ((".02", ".00001"), (".01", ".000005")):
            values = diagnose_values(fine, probe_Y, probe_eta, step_Y=np.longdouble(step_y),
                                     step_eta=np.longdouble(step_eta), average_order=32)
            fd.append({"step_Y": step_y, "step_eta": step_eta, "values": values})
        write_json(output / "independent-fd.json", fd)
        report["independent_fd_artifact"] = "independent-fd.json"
        report["independent_fd_summary"] = [{"step_Y": row["step_Y"], "step_eta": row["step_eta"],
                                             **{k: row["values"][k] for k in ("angular_max_relative", "angular_max_abs", "axial_max_relative", "axial_max_abs")}}
                                           for row in fd]
        fd_pass = all(max(row["values"][k] for k in ("angular_max_relative", "axial_max_relative")) <= n["tolerance"] for row in fd)
        report["normalized_value_only_fd_pass"] = bool(fd_pass)
        report["normalized_profile_checks_pass"] = bool(normalized_pass and fd_pass and
            report["pressure_max_normalized_quadrature_difference"] <= n["tolerance"])
        # Genuine material trajectories ON THE AXIS have no azimuthal coordinate.
        # Off-axis phase remains unrepresentable and is not silently set to zero.
        profile = axis_profile(fine)
        paths = [evolve(profile, (0., e, 0.), 0., .2, rtol=tol, atol=tol*1e-3)
                 for e in (-.02, 0., .02) for tol in (1e-7, 1e-9)]
        write_json(output / "axis-trajectories.json", paths)
        report["axis_trajectory_statuses"] = [p["status"] for p in paths]
        report["trajectory_scope"] = "Material paths of the computed leading axis field only; no claim that omitted NS terms are small on this window"
        physical_probe = n["physical_probe"]
        field = AxisField(fine)
        physical = []
        print("Checking the full Cartesian momentum operator on the rounded leading field", flush=True)
        for level in range(physical_probe["refinements"]):
            factor = np.longdouble(2)**level
            physical.append(full_ns_residual(field,
                np.array(physical_probe["point"], dtype=np.longdouble), np.longdouble(physical_probe["tau"]),
                np.array(physical_probe["space_step"], dtype=np.longdouble)/factor,
                np.longdouble(physical_probe["time_step"])/factor))
        write_json(output / "full-momentum-probe.json", physical)
        report["full_operator_probe"] = dict(point=physical_probe["point"], tau=physical_probe["tau"],
            artifact="full-momentum-probe.json", scope="rounded leading field, without correction terms or forcing",
            full_solution_acceptance_claim=False,
            momentum_by_refinement=[r["momentum"] for r in physical],
            divergence_by_refinement=[r["divergence"] for r in physical],
            momentum_refinement_differences=[abs(a["momentum"]-b["momentum"]) for a, b in zip(physical, physical[1:])],
            field_numerical_flags=sorted(field.numerical_flags))
        # Fixed-origin Eulerian growth and neglected scaling are reported together.
        probe = []
        for s in (0., 10., 20., 40., 80., 700.):
            sample = fine.evaluate([0], [0])
            log_axial_speed = np.log(abs(sample["U"][0, 0])) + (.5+parameters.h)*np.longdouble(s)
            probe.append({"S": s, "log_tau": -s, "log_abs_axial_velocity": log_axial_speed,
                          "log_abs_omitted_axial_viscosity": np.log((1+2*parameters.h)*parameters.j0)
                              +(np.longdouble("1.5")-parameters.h)*np.longdouble(s),
                          "q_power_2h": np.exp(-2*parameters.h*np.longdouble(s))})
        report["origin_leading_field_probe"] = probe
        report["probe_warning"] = "q^(2h) is an omitted-term scaling indicator, not a computed full residual or error bound"
        report["origin_viscosity_identity"] = (
            "For U*(eta)=4eta+j0, at x=y=z=0, -dzz(uz)=(1+2h)*j0*tau^(-3/2+h). "
            "The uncorrected leading field's omitted axial-viscosity contribution diverges; "
            "its raw residual cannot simply be relabeled as the paper's smooth terminal forcing.")
        sampled = fine.evaluate(np.linspace(0, n["y_max"], 65), np.linspace(-1, 1, 97))
        with (output / "inner-profiles.npz").open("xb") as stream:
            np.savez_compressed(stream, **sampled, eta_collocation=fine.eta,
                                phi_coefficients=fine.phi_coefficients, u_coefficients=fine.u_coefficients)
        report["profile_archive"] = {"file": "inner-profiles.npz", "arithmetic": "platform-native longdouble",
                                     "not_portable_binary64_render_data": True,
                                     "log_arrays_required": True}
        report["status"] = "normalized_inner_profile_computed_incomplete_paper_solution" if report["normalized_profile_checks_pass"] else "numerical_refinement_failed"
    except (ValueError, ArithmeticError, RuntimeError) as error:
        report["status"] = "numerical_failure"
        report["failure"] = f"{type(error).__name__}: {error}"
    report["timing_seconds"]["total"] = time.perf_counter()-started
    write_json(output / "report.json", report)
    print(json.dumps({"status": report["status"], "render_eligible": False, "report": str(output / "report.json")}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New audit directory; existing directories are never overwritten")
    args = parser.parse_args()
    report = construct(json.loads(args.input.read_text()), args.output)
    # Incomplete construction is intentionally not a successful qualification exit.
    return 2 if not report["render_eligible"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
