#!/usr/bin/env python3
"""High-precision Appendix-B log amplitudes; no profile/NS qualification.

For H=-4 eta³-j0 eta²+(4.5-h)eta+j0 and L=1-2h eta²,
zeta=-LH/(H²+sigma²). Every pole r satisfies H(r)=+/-i sigma,
and has residue -L(r)/(2H'(r)). Thus an origin-normalized primitive
is Re sum_r residue(r)*log1p(-eta/r). Decimal input strings are required
by the Python API so binary64 rounding is not silently amplified by Lambda.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import mpmath as mp


@dataclass(frozen=True)
class AxisPrecisionParameters:
    h: str
    j0: str
    sigma: str
    Lambda: str
    logC: str

    def values(self):
        result = {}
        for name, value in asdict(self).items():
            if isinstance(value, (float, bool)) or not isinstance(value, (str, int)):
                raise TypeError(f"{name}: use an explicit decimal string, not a binary64 float")
            result[name] = mp.mpf(value)
            if not mp.isfinite(result[name]):
                raise ValueError(f"{name} must be finite")
        if not (0 < result["h"] <= mp.mpf(".01") and
                0 < result["j0"] <= mp.mpf(".05") and
                result["sigma"] > 0 and result["Lambda"] >= 1 and result["logC"] > 0):
            raise ValueError("require 0<h<=.01,0<j0<=.05,sigma>0,Lambda>=1,logC>0")
        return result


def _eta(value):
    if isinstance(value, (float, bool)):
        raise TypeError("eta must be a decimal string/int or an explicit mp.mpf")
    value = mp.mpf(value)
    if not mp.isfinite(value) or abs(value) > 1:
        raise ValueError("eta must be finite in [-1,1]")
    return value


class AxisLogEvaluator:
    def __init__(self, parameters, dps=80):
        if not isinstance(dps, int) or not 40 <= dps <= 1000:
            raise ValueError("dps must be an integer in [40,1000]")
        self.parameters, self.dps = parameters, dps
        self._batch_cache = {}
        self._higher_evaluator = None
        with mp.workdps(dps):
            p = parameters.values()
            self.p = p
            h, j, sigma = p["h"], p["j0"], p["sigma"]
            self.poles, self.residues = [], []
            for sign in (-1, 1):
                coefficients = [-4, -j, mp.mpf("4.5")-h, j-sign*mp.j*sigma]
                roots = mp.polyroots(coefficients, maxsteps=1000, extraprec=50,
                                     error=False)
                for r in sorted(roots, key=lambda z: (mp.re(z), mp.im(z))):
                    self.poles.append(r)
                    self.residues.append(-(1-2*h*r*r)/(2*(-12*r*r-2*j*r+mp.mpf("4.5")-h)))
            self.pole_residual = max(abs(self.H(r)**2+sigma*sigma) for r in self.poles)
            self.residue_sum_error = abs(sum(self.residues)+h/2)
            if max(self.pole_residual, self.residue_sum_error) > mp.power(10, -dps//2):
                raise ArithmeticError("rational poles/residues failed precision check")

    def H(self, eta):
        p = self.p
        return -4*eta**3-p["j0"]*eta**2+(mp.mpf("4.5")-p["h"])*eta+p["j0"]

    def zeta(self, eta):
        with mp.workdps(self.dps):
            eta = _eta(eta)
            H = self.H(eta)
            return -(1-2*self.p["h"]*eta**2)*H/(H*H+self.p["sigma"]**2)

    def integral(self, eta):
        with mp.workdps(self.dps):
            eta = _eta(eta)
            value = mp.fsum(residue*mp.log1p(-eta/root)
                            for root, residue in zip(self.poles, self.residues))
            if abs(mp.im(value)) > mp.power(10, -self.dps//2):
                raise ArithmeticError("non-real primitive: pole/branch failure")
            return mp.re(value)

    def log_phi_star(self, eta):
        with mp.workdps(self.dps):
            return self.p["Lambda"]*self.integral(eta)

    def log_F_axis(self, eta):
        with mp.workdps(self.dps):
            return self.log_phi_star(eta)-self.p["logC"]

    def axis_peak(self):
        with mp.workdps(self.dps):
            return mp.findroot(self.H, -self.p["j0"]/(mp.mpf("4.5")-self.p["h"]))

    def batch(self, eta_strings):
        """Cached decimal-string provider for a higher-precision profile solver.

        No binary64 conversion and no direct quadrature. The reported absolute
        error is a dps-versus-(dps+30) comparison, NOT a certified interval bound.
        The caller must separately verify identical parameter identities.
        """
        if self._higher_evaluator is None:
            if self.dps+30 > 1000:
                raise ValueError("batch comparison requires dps<=970")
            self._higher_evaluator = AxisLogEvaluator(self.parameters, self.dps+30)
        higher = self._higher_evaluator
        rows = []
        with mp.workdps(self.dps+30):
            for raw in eta_strings:
                eta = _eta(raw)
                key = mp.nstr(eta, self.dps+30)
                if key not in self._batch_cache:
                    low, high = self.log_phi_star(eta), higher.log_phi_star(eta)
                    self._batch_cache[key] = (
                        mp.nstr(high, self.dps+30),
                        mp.nstr(high-higher.p["logC"], self.dps+30),
                        mp.nstr(abs(high-low), self.dps+30))
                rows.append(self._batch_cache[key])
        return dict(log_phi_star=[r[0] for r in rows],
                    log_F_axis=[r[1] for r in rows],
                    absolute_log_phi_error=[r[2] for r in rows],
                    metadata=dict(method="six_complex_poles_rational_antiderivative",
                                  parameters=asdict(self.parameters), dps=self.dps,
                                  comparison_dps=self.dps+30,
                                  error_estimates_are_not_rigorous_interval_bounds=True,
                                  theorem_qualified=False, binary64_conversion=False))

    def quadrature_integral(self, eta):
        """Independent direct integration, split around the narrow real peak.

        Uses the original rational function, not the partial fractions.
        Difference from antiderivative is evidence, not a rigorous interval bound.
        """
        with mp.workdps(self.dps):
            eta = _eta(eta)
            if eta == 0:
                return mp.mpf(0)
            lo, hi = min(eta, 0), max(eta, 0)
            peak = self.axis_peak()
            hp = -12*peak**2-2*self.p["j0"]*peak+mp.mpf("4.5")-self.p["h"]
            width = self.p["sigma"]/abs(hp)
            interior = [peak+k*width for k in (-32, -8, -2, -.5, 0, .5, 2, 8, 32)]
            breaks = sorted(set([lo, hi]+[v for v in interior if lo < v < hi]))
            value = mp.fsum(mp.quad(lambda x: -(1-2*self.p["h"]*x*x)*self.H(x)/
                                   (self.H(x)**2+self.p["sigma"]**2), [a, b])
                            for a, b in zip(breaks[:-1], breaks[1:]))
            return value if eta >= 0 else -value

    def report(self, eta_values, *, quadrature=True):
        higher = AxisLogEvaluator(self.parameters, self.dps+30)
        with mp.workdps(self.dps+30):
            strings = lambda x: mp.nstr(x, self.dps)
            rows = []
            for raw_eta in eta_values:
                # Parsing at the higher precision prevents input-rounding from
                # dominating the precision-refinement comparison.
                eta = _eta(raw_eta)
                low = self.log_phi_star(eta)
                high = higher.log_phi_star(eta)
                log_F = higher.log_F_axis(eta)
                value64 = float(high)
                logF64 = float(log_F)
                row = dict(eta=strings(eta), log_phi_star=strings(high), log_F_axis=strings(log_F),
                           dps_refinement_log_phi_difference=strings(abs(high-low)),
                           derivative_log_phi=strings(higher.p["Lambda"]*higher.zeta(eta)),
                           binary64_log_phi=value64 if math.isfinite(value64) else None,
                           binary64_log_phi_roundtrip_error=strings(abs(mp.mpf(value64)-high)) if math.isfinite(value64) else None,
                           binary64_log_phi_spacing=math.ulp(value64) if math.isfinite(value64) else None,
                           binary64_log_F=logF64 if math.isfinite(logF64) else None,
                           binary64_F_underflows=bool(log_F < mp.log(mp.mpf(2)**-1075)),
                           binary64_F_subnormal=bool(log_F < mp.log(mp.mpf(2)**-1022)),
                           binary64_F_overflows=bool(log_F > mp.log(mp.mpf(2)**1024-mp.mpf(2)**971)))
                if quadrature:
                    q = higher.p["Lambda"]*self.quadrature_integral(eta)
                    row["split_quadrature_log_phi_difference"] = strings(abs(high-q))
                rows.append(row)
            peak = higher.axis_peak()
            return dict(method="six_complex_poles_rational_antiderivative",
                        theorem_qualified=False, physical_F_representability_not_repaired=True,
                        error_estimates_are_not_rigorous_interval_bounds=True,
                        parameters=asdict(self.parameters), dps=self.dps, comparison_dps=self.dps+30,
                        pole_residual=strings(self.pole_residual),
                        residue_sum_error=strings(self.residue_sum_error),
                        eta_peak=strings(peak), log_phi_star_real_max=strings(higher.log_phi_star(peak)),
                        samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="JSON parameters h,j0,sigma,Lambda,logC, and eta decimal strings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dps", type=int, default=80)
    parser.add_argument("--no-quadrature", action="store_true")
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(), parse_float=str, parse_int=str)
    evaluator = AxisLogEvaluator(AxisPrecisionParameters(**raw["parameters"]), args.dps)
    report = evaluator.report(raw["eta"], quadrature=not args.no_quadrature)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
