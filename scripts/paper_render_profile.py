#!/usr/bin/env python3
"""Export verified nonlinear inner-profile transport data for the CUDA viewer.

This is a finite-precision meridional transport approximation, not the full
corrected paper solution. It never substitutes Gaussian/Bessel profiles.
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import struct

import mpmath as mp
import numpy as np

from paper_axis_precision import AxisLogEvaluator, AxisPrecisionParameters
from paper_axis_profile import AxisParameters, AxisSolution, EtaMapping, PressureDatum as AxisPressure
from paper_pressure_array import pressure_callbacks
from paper_pressure_datum import PressureDatum, PressureParameters

HEADER = struct.Struct("<4sIIIdddddd")
NY, NETA = 129, 513
YMAX, ETA_MIN, ETA_MAX = 4.1, -.995, .995
FIELDS = ("U", "avg_U", "avg_U_eta", "Pi_over_Pstar_squared")


def load_solution(audit_directory):
    directory = Path(audit_directory)
    report = json.loads((directory / "report.json").read_text())
    if report.get("normalized_profile_checks_pass") is not True:
        raise ValueError("Require a checked actual-schedule inner-profile audit")
    if report.get("full_navier_stokes_solution") is not False:
        raise ValueError("Unexpected full-solution qualification; review model scope")
    # The numerical archive is accepted only with the exact solver sources that
    # produced it. Renderer/exporter changes do not invalidate those sources.
    for name, expected in report["sources"]["implementations"].items():
        path = Path(__file__).parent / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Numerical audit source mismatch: " + name)
    inputs = report["input"]
    actual = PressureDatum(PressureParameters(**{k: float(v) for k, v in inputs["pressure"].items()}),
                           quadrature_order=inputs["numerics"]["pressure_order"])
    value, derivative, _ = pressure_callbacks(actual, dtype=np.longdouble)
    pressure = AxisPressure(value, derivative, json.dumps(actual.provenance, sort_keys=True), actual.log_scale)
    decimals = AxisPrecisionParameters(h=inputs["pressure"]["h"], **inputs["axis"])
    parameters = AxisParameters(**{k: np.longdouble(v) for k, v in asdict(decimals).items()})
    logs = AxisLogEvaluator(decimals, inputs["numerics"]["mp_digits"])
    mapping = EtaMapping(**{k: np.longdouble(v) for k, v in inputs["numerics"]["eta_mapping"].items()})
    with np.load(directory / "inner-profiles.npz", allow_pickle=False) as archive:
        coefficients = [archive[k].copy() for k in ("eta_collocation", "phi_coefficients", "u_coefficients")]
    solution = AxisSolution(parameters, pressure, *coefficients, inputs["numerics"]["y_max"],
                            report["fine_diagnostics"], mapping, "longdouble", logs)
    return solution, report


def decode_table(data):
    if len(data) < HEADER.size:
        raise ValueError("Truncated transport table")
    magic, version, ny, ne, ymax, emin, emax, h, lam, logp = HEADER.unpack_from(data)
    if magic != b"PCP1" or version != 1 or not 2 <= ny <= 1025 or not 2 <= ne <= 8193:
        raise ValueError("Invalid transport table header")
    if len(data) != HEADER.size+ny*ne*16 or not all(np.isfinite([ymax, emin, emax, h, lam, logp])):
        raise ValueError("Invalid table shape/parameters")
    if not (ymax > 0 and -1 < emin < emax < 1 and 0 < h < .01 and lam >= 1):
        raise ValueError("Invalid table domain")
    values = np.frombuffer(data, dtype="<f4", offset=HEADER.size).reshape(ny, ne, 4)
    if not np.all(np.isfinite(values)) or np.any(values[:, :, 3] >= 0):
        raise ValueError("Nonfinite transport data or nonnegative pressure")
    return values, dict(y_max=ymax, eta_min=emin, eta_max=emax, h=h, Lambda=lam, log_pstar=logp)


def sample_table(table, Y, eta, *, y_max=YMAX, eta_min=ETA_MIN, eta_max=ETA_MAX):
    """Independent CPU bilinear reference, same domain and f32 table as CUDA."""
    Y, eta = np.broadcast_arrays(np.asarray(Y, dtype=float), np.asarray(eta, dtype=float))
    if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(eta)) or np.any(Y < 0) or np.any(Y > y_max) or np.any(eta < eta_min) or np.any(eta > eta_max):
        raise ValueError("Transport sampling outside table")
    ny, ne, _ = table.shape
    y = Y*(ny-1)/y_max
    e = (eta-eta_min)*(ne-1)/(eta_max-eta_min)
    i, j = np.minimum(y.astype(int), ny-2), np.minimum(e.astype(int), ne-2)
    a, b = (y-i)[..., None], (e-j)[..., None]
    return ((1-a)*((1-b)*table[i, j].astype(float)+b*table[i, j+1].astype(float))
            + a*((1-b)*table[i+1, j].astype(float)+b*table[i+1, j+1].astype(float)))


def export_profile(audit_directory, output_directory):
    solution, report = load_solution(audit_directory)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    destination = output_directory / "paper-profile.bin"
    manifest_path = output_directory / "paper-profile.json"
    if destination.exists() or manifest_path.exists():
        raise FileExistsError("Transport assets already exist; choose a new output directory")
    Y = np.linspace(0, YMAX, NY, dtype=np.longdouble)
    eta = np.linspace(ETA_MIN, ETA_MAX, NETA, dtype=np.longdouble)
    values = solution.evaluate(Y, eta)
    pressure_scale = np.exp(np.longdouble(solution.pressure.log_scale))
    table = np.stack([values["U"], values["avg_U"], values["avg_U_eta"], values["Pi"]/pressure_scale], axis=-1).astype("<f4")
    header = HEADER.pack(b"PCP1", 1, NY, NETA, YMAX, ETA_MIN, ETA_MAX,
                         float(solution.parameters.h), float(solution.parameters.Lambda), solution.pressure.log_scale/2)
    data = header+table.tobytes(order="C")
    decode_table(data)
    # Off-grid queries include the unstable axial stagnation neighborhood, not
    # just cell endpoints. Compare the exported data against the actual solver.
    peak = float(mp.nstr(solution.log_evaluator.axis_peak(), 70))
    test_Y = np.r_[np.linspace(.013, YMAX-.007, 51), [0, YMAX]]
    test_eta = np.unique(np.r_[np.linspace(-.98, .98, 97), peak+np.linspace(-.005, .005, 23)])
    exact = solution.evaluate(test_Y, test_eta)
    approximate = sample_table(table, test_Y[:, None], test_eta[None, :])
    desired = np.stack([exact["U"], exact["avg_U"], exact["avg_U_eta"], exact["Pi"]/pressure_scale], axis=-1)
    errors = np.max(abs(approximate.astype(np.longdouble)-desired), axis=(0, 1))
    thresholds = np.array([5e-7, 5e-7, 7e-7, 4e-5])
    if np.any(errors > thresholds):
        raise ValueError("Transport export failed independent off-grid accuracy: " + str(errors))
    parameters = {k: float(v) for k, v in asdict(solution.parameters).items()}
    parameters["log_pstar"] = solution.pressure.log_scale/2
    manifest = dict(schema_version=1, model="paper_inner_core", binary_sha256=hashlib.sha256(data).hexdigest(),
        binary_bytes=len(data), parameters=parameters,
        grid=dict(ny=NY, neta=NETA, y_max=YMAX, eta_min=ETA_MIN, eta_max=ETA_MAX,
                  channels=list(FIELDS), layout="Y-major eta-minor little-endian float32[4]", header_bytes=HEADER.size),
        source_provenance=dict(paper_url=report["sources"]["paper_url"], paper_sha256=report["sources"]["paper_sha256"],
                               formalization_commit=report["sources"]["formalization_commit"],
                               numerical_sources=report["sources"]["implementations"],
                               audit_report_sha256=hashlib.sha256((Path(audit_directory)/"report.json").read_bytes()).hexdigest(),
                               exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               equations="Appendix A.21 exterior pressure; nonlinear B.15 inner profiles; 4.1 material coordinates"),
        qualification=dict(normalized_profile_checks_pass=True, transport_export_pass=True,
                           full_corrected_ns=False, theorem_qualified=False,
                           transport_max_abs_errors={k: float(v) for k, v in zip(FIELDS, errors)},
                           transport_max_abs_tolerances={k: float(v) for k, v in zip(FIELDS, thresholds)},
                           full_operator_probe=report["full_operator_probe"]),
        evolution=dict(s_min=0, s_max=80, axis_probe="u_z(0,0,0,S)=j0*exp((.5+h)*S)",
                       radial_display_magnification=float(np.sqrt(solution.parameters.Lambda)),
                       log_max_swirl_axis=report["fine_diagnostics"]["log_phi_star_real_max"]-parameters["logC"],
                       azimuth="held fixed: true swirl is below representable precision on this finite time window"),
        limitations=["Computed nonlinear leading paper inner core, not the complete corrected Navier–Stokes solution.",
            "Exterior matching, oscillatory corrections and the paper's smooth terminal forcing are not implemented.",
            "Dye follows CUDA-integrated meridional material trajectories; azimuth is held fixed because physical swirl underflows on this finite window.",
            "The default view follows the shrinking core and magnifies radial distances by 10^9 relative to axial distances; it is not an isotropic world view.",
            "Finite playback stops before the limiting time. The divergent inner-core law is not a numerical proof of the full paper theorem.",
            "Profile construction is binary128/multiprecision on Spark CPU; CUDA transports through a checked float32 lookup table with FP64 RK4."])
    with destination.open("xb") as stream:
        stream.write(data)
    with manifest_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = export_profile(args.audit, args.output)
    print(json.dumps({"binary_sha256": manifest["binary_sha256"], "binary_bytes": manifest["binary_bytes"],
                      "transport_errors": manifest["qualification"]["transport_max_abs_errors"]}))


if __name__ == "__main__":
    main()
