"""Numerical Appendix A.2/A.4 pressure datum, NOT a theorem-qualified solution.

Implements (A.21) for the entire unedited E_id,sched of (A.5)--(A.13).
The omitted angular bumps preserve exactly this pressure integral (A.11).
The axial pulse amplitude affects U, not the E used here. No axis attachment,
stress/moment verification, oscillatory corrections, forcing, or PDE solver is
provided. All six schedule parameters are explicit; ``<<`` hypotheses are NOT
certified by testing ordinary inequalities.

All returned derivatives are divided by Pstar**2. The separate log_scale is
2*log_pstar; callers MUST carry that scale or explicitly reject overflow.
Constant-slope intervals and both infinite tails are integrated analytically.
Finite smooth intervals use positive Gauss--Legendre quadrature, with geometric
panels for long interpolation intervals, never a whole radial mesh or a cutoff.
Eta derivatives are analytic under the integral, not finite differences.
"""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

PAPER_URL = "https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf"
PAPER_SHA256 = "0e779481c4da40bd28d1e642e1d8ca57447d129610df28dfa5a11e9af8ae228f"
REFERENCE_COMMIT = "8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538"


def smooth_step(x):
    """(A.5), evaluated without a ratio of two underflowing exponentials."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    difference = 1 / x**2 - 1 / (1 - x)**2
    if difference >= 0:
        small = math.exp(-difference)
        return small / (1 + small)
    return 1 / (1 + math.exp(difference))


def smooth_step_derivative(x):
    if not 0 < x < 1:
        return 0.0
    difference = 1 / x**2 - 1 / (1 - x)**2
    small = math.exp(-abs(difference))
    return small / (1 + small)**2 * (2 / x**3 + 2 / (1 - x)**3)


@lru_cache(maxsize=32)
def gauss_legendre(order):
    """Positive nodes/weights on [-1,1], generated using only the stdlib."""
    if type(order) is not int or not 8 <= order <= 512:
        raise ValueError("quadrature order must be an integer in [8,512]")
    result = []
    for index in range((order + 1) // 2):
        x = math.cos(math.pi * (index + .75) / (order + .5))
        for _ in range(64):
            p0, p1 = 1.0, x
            for degree in range(2, order + 1):
                p0, p1 = p1, ((2 * degree - 1) * x * p1 - (degree - 1) * p0) / degree
            derivative = order * (x * p1 - p0) / (x * x - 1)
            delta = p1 / derivative
            x -= delta
            if abs(delta) <= 2e-16:
                break
        else:
            raise ArithmeticError("Gauss node iteration did not converge")
        # Recompute the derivative at the final root.
        p0, p1 = 1.0, x
        for degree in range(2, order + 1):
            p0, p1 = p1, ((2 * degree - 1) * x * p1 - (degree - 1) * p0) / degree
        derivative = order * (x * p1 - p0) / (x * x - 1)
        weight = 2 / ((1 - x * x) * derivative * derivative)
        result.append((-x, weight))
        if index != order - 1 - index:
            result.append((x, weight))
    return tuple(sorted(result))


def quadrature(function, lower, upper, order):
    midpoint, half = lower + (upper - lower) / 2, (upper - lower) / 2
    return half * math.fsum(weight * function(midpoint + half * node)
                           for node, weight in gauss_legendre(order))


def _step_integral(x, order):
    if x <= 0:
        return 0.0
    if x >= 1:
        return x - .5
    # Symmetry gives the endpoint integral exactly and avoids subtracting tails.
    if x > .5:
        return x - .5 + _step_integral(1 - x, order)
    return quadrature(smooth_step, 0, x, order)


def _unit_quadrature(function, order):
    # Split at the steep step's symmetry point; avoids a single coarse panel.
    return math.fsum((quadrature(function, 0, .5, order),
                      quadrature(function, .5, 1, order)))


def _bounded_numeric_max(function):
    """Grid-bracketed golden-section maximum, NOT a rigorous global proof."""
    points = [(index / 256, function(index / 256)) for index in range(257)]
    index = max(range(len(points)), key=lambda i: points[i][1])
    left, right = max(0, (index - 1) / 256), min(1, (index + 1) / 256)
    ratio = (math.sqrt(5) - 1) / 2
    a, b = right - ratio * (right - left), left + ratio * (right - left)
    fa, fb = function(a), function(b)
    for _ in range(80):
        if fa < fb:
            left, a, fa = a, b, fb
            b = left + ratio * (right - left)
            fb = function(b)
        else:
            right, b, fb = b, a, fa
            a = right - ratio * (right - left)
            fa = function(a)
    return max([points[index], (a, fa), (b, fb)], key=lambda point: point[1])


@lru_cache(maxsize=32)
def _direct_schedule_checks(tf, co, h):
    step_at, step_max = _bounded_numeric_max(smooth_step_derivative)
    rho = co * h
    terminal_at, terminal_max = _bounded_numeric_max(
        lambda t: co * smooth_step_derivative(t) / (2 * (1 - rho * (1 - smooth_step(t)))))
    # These midpoint tests are direct evaluations, so failures are known failures
    # even though a passing numerical maximization is not a global certificate.
    interpolation_midpoint = 8 * math.log(2) / tf
    terminal_midpoint = 4 * co / (1 - rho / 2)
    return {
        "maximization_method": "257-point grid plus 80 bracketed golden-section iterations",
        "rigorous_global_maximum_certificate": False,
        "sigma_prime_max_numerical": step_max, "sigma_prime_max_location": step_at,
        "interpolation_excess_slope_max_numerical": step_max * math.log(2) / tf,
        "interpolation_A10_bound_pass_numerical": step_max * math.log(2) / tf <= .1,
        "interpolation_midpoint_excess_slope": interpolation_midpoint,
        "interpolation_A10_midpoint_necessary_condition": interpolation_midpoint <= .1,
        "terminal_fo_log_derivative_over_h_max_numerical": terminal_max,
        "terminal_max_step_coordinate": terminal_at,
        "terminal_A12_bound_pass_numerical": terminal_max < .25,
        "terminal_midpoint_log_derivative_over_h": terminal_midpoint,
        "terminal_A12_midpoint_necessary_condition": terminal_midpoint < .25,
    }


def _logsum(values):
    values = tuple(values)
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(value - largest) for value in values))


def _shape_derivatives(eta, theta, order):
    """d^k/deta^k (1+eta²)^(-2theta), via exact polynomial recurrence."""
    exponent = 2 * theta
    polynomial = [1.0]
    denominator = 1 + eta * eta
    result = []
    for degree in range(order + 1):
        value = 0.0
        for coefficient in reversed(polynomial):
            value = value * eta + coefficient
        result.append(value * denominator**(-exponent - degree))
        new = [0.0] * (len(polynomial) + 1)
        for power, coefficient in enumerate(polynomial):
            if power:
                new[power - 1] += power * coefficient
            new[power + 1] += (power - 2 * (exponent + degree)) * coefficient
        polynomial = new
    return result


@dataclass(frozen=True)
class PressureParameters:
    md: float
    log_pstar: float
    lam: float
    h: float
    tf: float
    co: float

    def validate(self):
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError("All six explicit parameters must be finite")
        if not (self.md > 0 and 0 < self.h < self.lam < 1 and self.tf > 0 and self.co > 0):
            raise ValueError("Require Md>0, 0<h<lambda<1, Tf>0, co>0")
        if not 0 < self.co * self.h < 1:
            raise ValueError("Require representable 0<rho_o=co*h<1")
        try:
            lengths = [math.exp(self.md) + 10, 13 / self.lam,
                       -4 * math.log(self.h), 2 * self.log_pstar]
        except OverflowError as error:
            raise ValueError("Schedule exceeds the supported FP64 log-coordinate range") from error
        if not all(math.isfinite(value) for value in lengths):
            raise ValueError("Schedule exceeds the supported FP64 log-coordinate range")


class PressureDatum:
    """Reusable normalized pressure/derivative callbacks and audited reports.

    ``value(eta)`` and ``derivative(eta)`` use the requested quadrature order.
    ``evaluate`` additionally computes a doubled-order comparison; that difference
    is a convergence diagnostic, NOT a rigorous quadrature error certificate.
    """

    def __init__(self, parameters, quadrature_order=48):
        parameters.validate()
        if type(quadrature_order) is not int or not 8 <= quadrature_order <= 256:
            raise ValueError("quadrature_order must be an integer in [8,256]")
        self.parameters = parameters
        self.quadrature_order = quadrature_order
        self.log_scale = 2 * parameters.log_pstar
        self._schemes = {}
        self.provenance = {
            "paper_url": PAPER_URL, "paper_sha256": PAPER_SHA256,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "reference_repository_commit": REFERENCE_COMMIT,
            "equations": "Appendix A.2 (A.5)-(A.13), A.4 (A.21)-(A.22)",
            "parameters": asdict(parameters), "normalization": "Pi0/Pstar^2",
            "theorem_qualified": False,
            "omitted": "Only the pressure-preserving angular bumps of (A.11)",
        }
        self._scheme(quadrature_order)

    def _scheme(self, order):
        if order in self._schemes:
            return self._schemes[order]
        p = self.parameters
        lam, h, rho = p.lam, p.h, p.co * p.h
        td = math.exp(p.md) + 10
        stages = []
        b = 0.0  # log(E/Pstar) before its separate f(eta)^theta factor.

        def add(name, length, nodes, start, end, **extra):
            if not nodes or not all(math.isfinite(log_weight) and 0 <= theta <= 1
                                    for log_weight, theta in nodes):
                raise ArithmeticError("Nonfinite or invalid positive quadrature")
            stages.append({"name": name, "log_radial_length": length,
                           "log_amplitude_start": start, "log_amplitude_end": end,
                           "nodes": nodes, **extra})

        def constant(name, length, slope, theta):
            nonlocal b
            if length is None:
                log_integral = 2 * b - math.log(-2 * slope)
                end = None
            else:
                decay = -2 * slope * length
                log_integral = 2 * b + math.log(-math.expm1(-decay)) - math.log(-2 * slope)
                end = b + slope * length
                if not math.isfinite(end):
                    raise ValueError("Unrepresentable finite log amplitude")
            add(name, length, [(log_integral, theta)], b, end, analytic=True)
            if end is not None:
                b = end

        def smooth(name, length, log_relative, theta_function, end_relative, panels=None):
            nonlocal b
            nodes = []
            if panels is None:
                # Cover the COMPLETE finite interval, even when Tf is enormous.
                # Geometric panels resolve its initial decay without a radial mesh.
                panels = [0.0, min(.5, length)]
                while panels[-1] < length:
                    panels.append(min(length, 2 * panels[-1]))
            for left, right in zip(panels, panels[1:]):
                half, middle = (right - left) / 2, left + (right - left) / 2
                for node, weight in gauss_legendre(order):
                    y = middle + half * node
                    nodes.append((2 * (b + log_relative(y)) + math.log(half * weight),
                                  theta_function(y)))
            add(name, length, nodes, b, b + end_relative, analytic=False,
                quadrature_panels=len(panels) - 1)
            b += end_relative

        add("reference_inner", None, [(math.log(5), 1.0)], None, 0.0, analytic=True)
        smooth("initial_slope_transition", 1,
               lambda y: .1 * y - .6 * _step_integral(y, order), lambda y: 1.0, -.2)
        constant("axial_reduction", td, -.5, 1.0)
        smooth("intermediate_slope_transition", 1,
               lambda y: -.5 * y - lam * _step_integral(y, order), lambda y: 1.0,
               -.5 - lam / 2)
        constant("intermediate_power", 60 * math.log(1 / lam), -.5 - lam, 1.0)
        constant("axial_pulse", 13 / lam, -.5 - lam, 1.0)
        smooth("profile_interpolation", p.tf,
               lambda y: -(.5 + lam) * y - smooth_step(y / p.tf) * math.log(2),
               lambda y: 1 - smooth_step(y / p.tf), -(.5 + lam) * p.tf - math.log(2))
        constant("uniform_angular_interval_without_bumps", 30 * math.log(1 / lam),
                 -.5 - lam, 0.0)

        # Q evolves through both release transitions, including the long l=-1 hold.
        q_initial = (lam - h) / (1 - lam)
        first_I = lambda y: (1 - lam) * (y - _step_integral(y, order))
        q_first = math.exp(-(1 - lam) / 2) * (q_initial + _unit_quadrature(
            lambda y: math.exp(first_I(y)) * (lam + (1 - lam) * smooth_step(y) - h),
            order))
        smooth("release_to_minus_one", 1,
               lambda y: -(.5 + lam) * y - (1 - lam) * _step_integral(y, order),
               lambda y: 0.0, -1 - lam / 2)
        hold = -4 * math.log(h)
        constant("minus_one_hold", hold, -1.5, 0.0)
        q_hold = q_first + (1 - h) * hold
        second_I = lambda y: (1 - h) * _step_integral(y, order)
        q_before_wait = math.exp(-(1 - h) / 2) * (q_hold + _unit_quadrature(
            lambda y: math.exp(second_I(y)) * (1 - h) * (1 - smooth_step(y)),
            order))
        smooth("release_to_minus_h", 1,
               lambda y: -1.5 * y + (1 - h) * _step_integral(y, order),
               lambda y: 0.0, -1 - h / 2)
        # (A.13): integrating factor cancels fo in fo'/fo exactly.
        qp_factor = _unit_quadrature(lambda t: math.exp((1 - h) * (1 + 2 * t))
                                    * smooth_step_derivative(t), order)
        log_qp = math.log(rho) - math.log1p(-rho) + math.log(qp_factor)
        wait = (math.log(q_before_wait) - log_qp) / (1 - h)
        if not math.isfinite(wait) or wait <= 0:
            raise ValueError("The supplied parameters do not give a positive terminal Q hold")
        constant("terminal_matching_hold", wait, -.5 - h, 0.0)
        smooth("terminal_fo", 3,
               lambda y: -(.5 + h) * y + math.log1p(-rho * (1 - smooth_step((y - 1) / 2)))
               - math.log1p(-rho), lambda y: 0.0,
               -3 * (.5 + h) - math.log1p(-rho), panels=[0.0, 1.0, 2.0, 3.0])
        constant("exterior_infinite_power_tail", None, -.5 - h, 0.0)
        diagnostics = {"td": td, "tw": 60 * math.log(1 / lam), "q_release_initial": q_initial,
                       "q_after_first_transition": q_first, "q_after_minus_one_hold": q_hold,
                       "q_before_terminal_matching_hold": q_before_wait,
                       "log_qp": log_qp, "terminal_matching_hold_length": wait,
                       "rho_o": rho, "no_radial_truncation": True}
        self._schemes[order] = (stages, diagnostics)
        return stages, diagnostics

    def _evaluate(self, eta, derivative_order, order):
        if not math.isfinite(eta) or abs(eta) > 1:
            raise ValueError("Require finite eta in [-1,1]")
        if type(derivative_order) is not int or not 0 <= derivative_order <= 12:
            raise ValueError("derivative_order must be an integer in [0,12]")
        stages, diagnostics = self._scheme(order)
        totals = [[] for _ in range(derivative_order + 1)]
        reports = []
        for stage in stages:
            terms = [[] for _ in totals]
            logs = []
            underflows = 0
            for log_weight, theta in stage["nodes"]:
                weight = math.exp(log_weight)
                underflows += weight == 0
                derivatives = _shape_derivatives(eta, theta, derivative_order)
                logs.append(log_weight - 2 * theta * math.log1p(eta * eta))
                for values, derivative in zip(terms, derivatives):
                    values.append(-.5 * weight * derivative)
            values = [math.fsum(value) for value in terms]
            for total, value in zip(totals, values):
                total.append(value)
            reports.append({key: value for key, value in stage.items() if key != "nodes"} | {
                "normalized_derivatives": values, "log_abs_normalized_pressure": _logsum(logs) - math.log(2),
                "underflowed_weight_terms": underflows, "integration_terms": len(stage["nodes"])})
        result = [math.fsum(values) for values in totals]
        if not all(math.isfinite(value) for value in result):
            raise ArithmeticError("Nonfinite pressure datum or derivative")
        return result, reports, diagnostics

    def value(self, eta):
        return self._evaluate(eta, 0, self.quadrature_order)[0][0]

    def derivative(self, eta, order=1):
        return self._evaluate(eta, order, self.quadrature_order)[0][order]

    def evaluate(self, eta, derivative_order=2):
        values, stages, diagnostics = self._evaluate(eta, derivative_order, self.quadrature_order)
        refined, _, fine_diagnostics = self._evaluate(eta, derivative_order, 2 * self.quadrature_order)
        p = self.parameters
        bound = -2.5 / (1 + eta * eta)**2
        return {"schema_version": 1, "eta": eta, "log_scale": self.log_scale,
                "normalized_pressure": values[0], "normalized_derivatives": values,
                "normalized_inner_bound": bound,
                "checks": {"finite": True, "negative": values[0] < 0,
                           "inner_bound_A22": values[0] <= bound,
                           "first_derivative_sign": None if len(values) < 2 else
                           (eta == 0 and values[1] == 0) or (eta != 0 and eta * values[1] > 0)},
                "explicit_parameter_checks": {
                    "A6_Pstar_gt_exp_Td": p.log_pstar > diagnostics["td"],
                    "h_lt_lambda": p.h < p.lam,
                    "h_lt_exp_minus_Td": math.log(p.h) < -diagnostics["td"],
                    "reserved_intervals_fit": diagnostics["tw"] > 25,
                    "smallness_and_cone_conditions_certified": False},
                "direct_schedule_checks": _direct_schedule_checks(p.tf, p.co, p.h),
                "quadrature": {"order": self.quadrature_order, "refined_order": 2 * self.quadrature_order,
                    "refined_normalized_derivatives": refined,
                    "absolute_differences": [abs(a - b) for a, b in zip(values, refined)],
                    "terminal_hold_length_difference": abs(diagnostics["terminal_matching_hold_length"]
                                                           - fine_diagnostics["terminal_matching_hold_length"]),
                    "rigorous_error_certificate": False},
                "schedule": diagnostics, "stages": stages, "provenance": self.provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("md", "log-pstar", "lam", "h", "tf", "co"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--eta", type=float, action="append", required=True)
    parser.add_argument("--order", type=int, default=48)
    parser.add_argument("--derivatives", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    datum = PressureDatum(PressureParameters(args.md, args.log_pstar, args.lam, args.h, args.tf, args.co),
                          args.order)
    report = {"results": [datum.evaluate(eta, args.derivatives) for eta in args.eta]}
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
