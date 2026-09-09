"""Material trajectories of an EXPLICITLY supplied leading inner profile.

This integrates particles through the computed Appendix-B/profile field. It is
not the full corrected Navier--Stokes dynamics: outer matching, waves, stress
corrections and the smooth compact force are absent. No profile is implicit.
"""

from dataclasses import dataclass
from copy import deepcopy
import math
import sys

try:
    from . import paper_similarity as similarity
except ImportError:
    import paper_similarity as similarity


class OutsideProfile(ValueError):
    pass


def _finite(*values):
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite trajectory/profile input")


def _exp(log_value, sign=1.0):
    _finite(log_value, sign)
    if log_value > math.log(sys.float_info.max):
        raise FloatingPointError("Physical quantity overflows FP64")
    value = math.exp(log_value)
    if value == 0:
        raise FloatingPointError("Nonzero physical quantity underflows FP64")
    return math.copysign(value, sign)


def _scale(log_scale, value):
    _finite(log_scale, value)
    return 0.0 if value == 0 else _exp(log_scale + math.log(abs(value)), value)


def _product(log_scale, *values):
    _finite(log_scale, *values)
    if any(value == 0 for value in values):
        return 0.0
    return _exp(math.fsum([log_scale, *(math.log(abs(v)) for v in values)]),
                math.prod(math.copysign(1, v) for v in values))


@dataclass(frozen=True)
class SuppliedProfile:
    """callback(X,eta) -> F,U,Pi,avg_U,avg_U_eta; optional log_F for positive F."""
    callback: object
    h: float
    x_max: float
    provenance: str
    source_metadata: dict | None = None

    def __post_init__(self):
        _finite(self.h, self.x_max)
        if not callable(self.callback) or not 0 < self.h < .5 or self.x_max <= 0 or not self.provenance:
            raise ValueError("Supply a callback, h, resolved radial bound and provenance")

    def values(self, X, eta):
        _finite(X, eta)
        if not 0 <= X <= self.x_max or not -1 < eta < 1:
            raise OutsideProfile("Outside resolved inner profile or finite-tau eta domain")
        result = self.callback(X, eta)
        _finite(*(result[name] for name in ("F", "U", "Pi", "avg_U", "avg_U_eta")))
        if "log_F" in result:
            _finite(result["log_F"])
            if result["F"] < 0:
                raise ValueError("log_F is only defined for a positive regular swirl profile")
            # Azimuth and its angular speed are undefined on the axis. The
            # regular Cartesian field there uses U only, never exp(log_F).
            if X != 0 and result["F"] > 0:
                expected = math.exp(result["log_F"])
                if abs(result["F"] - expected) > max(abs(expected) * 1e-12, math.ulp(expected)):
                    raise ValueError("Inconsistent F/log_F")
        return result


def axis_profile(solution):
    """Adapt a supplied AxisSolution to FP64, retaining its qualification flags.

    This is not an extended-precision integrator. Positive swirl underflow may
    be recovered from log_F; every physical output still has to fit binary64.
    """
    p = solution.parameters
    def callback(X, eta):
        fields = solution.evaluate([min(solution.y_max, X * p.Lambda)], [eta])
        return {name: float(fields[name][0][0]) for name in
                ("F", "U", "Pi", "avg_U", "avg_U_eta", "log_F")}
    return SuppliedProfile(callback, float(p.h), float(solution.y_max / p.Lambda),
                           "Computed AxisSolution; " + solution.pressure.provenance,
                           {"kind": "computed_axis_solution",
                            "precision": getattr(solution, "precision", "unspecified"),
                            "diagnostics": deepcopy(getattr(solution, "diagnostics", {})),
                            "adapter_casts_to_binary64": True})


def _coordinates(s, state, h):
    X, eta, theta = state
    _finite(s, X, eta, theta)
    if s < 0 or X < 0 or not -1 < eta < 1:
        raise OutsideProfile("Outside finite-window material coordinate domain")
    d = (1 - eta) * (1 + eta)
    log_d, log_q = math.log(d), -s - math.log(d)
    tau, q = _exp(-s), _exp(log_q)
    r = 0.0 if X == 0 else _exp(.5 * (math.log(2) + log_q + math.log(X)))
    z = _scale((.5 - h) * log_q, eta)
    return similarity.Similarity(r, z, tau, h, q, log_q, eta, X, d, log_d,
                                 (1 - 2 * h) + 2 * h * d)


def _rate(profile, s, state):
    c = _coordinates(s, state, profile.h)
    f = profile.values(c.X, c.eta)
    rate = similarity.material_rhs(c, 0.0 if c.X == 0 else f["F"],
                                   f["U"], f["avg_U"], f["avg_U_eta"])
    if c.X == 0:
        rate = (*rate[:2], 0.0)
    elif "log_F" in f:
        rate = (*rate[:2], _exp(c.log_d - c.h * c.log_q + f["log_F"]))
    _finite(*rate)
    return rate


def snapshot(profile, s, state):
    """Physical output for an accepted material state; no exaggerated scaling."""
    c = _coordinates(s, state, profile.h)
    f = profile.values(c.X, c.eta)
    theta = state[2]
    x, y = c.r * math.cos(theta), c.r * math.sin(theta)
    v0 = similarity.radial_velocity_profile(c, f["U"], f["avg_U"], f["avg_U_eta"])
    log_swirl = (-c.A - .5) * c.log_q
    def swirl(value):
        if value == 0:
            return 0.0
        return (_scale(log_swirl + f["log_F"], value) if "log_F" in f
                else _product(log_swirl, f["F"], value))
    velocity = (math.fsum([_product(-c.log_q, v0, x, .5), -swirl(y)]),
                math.fsum([_product(-c.log_q, v0, y, .5), swirl(x)]),
                _scale(-c.A * c.log_q, f["U"]))
    pressure = _scale(-2 * c.A * c.log_q, f["Pi"])
    _finite(x, y, *velocity, pressure)
    return {"s": s, "tau": c.tau, "q": c.q, "log_q": c.log_q,
            "X": c.X, "eta": c.eta, "theta": theta, "position": (x, y, c.z),
            "velocity": velocity, "pressure": pressure,
            "angle_undefined_on_axis": c.X == 0}


def evolve(profile, initial, start_s, end_s, *, rtol=1e-7, atol=1e-10,
           max_step=.05, min_step=1e-10, max_steps=100000, max_phase_step=.25):
    """Adaptive RK4 step-doubling; samples are accepted states, never extrapolated.

    A trial leaving the resolved profile is rejected and halved. If the boundary
    cannot be approached with a valid step >=min_step, the last valid sample is
    returned with status 'profile_boundary', not an invented/clipped endpoint.
    Error control is numerical, not a qualification of the supplied profile.
    """
    _finite(start_s, end_s, rtol, atol, max_step, min_step, max_phase_step)
    if not 0 <= start_s <= end_s or min(rtol, atol, min_step, max_phase_step) <= 0 or max_step < min_step or type(max_steps) is not int or max_steps < 1 or len(initial) != 3:
        raise ValueError("Invalid horizon, tolerances, steps, or material seed")
    s, state = float(start_s), tuple(float(v) for v in initial)
    samples = [snapshot(profile, s, state)]
    accepted = rejected = evaluations = 0
    step, status, detail = min(max_step, end_s - s), "horizon", "Requested finite horizon reached"

    def rate(t, y):
        nonlocal evaluations
        evaluations += 1
        return _rate(profile, t, y)

    def rk4(t, y, dt):
        add = lambda k, scale: tuple(y[i] + scale * k[i] for i in range(3))
        k1 = rate(t, y)
        k2 = rate(t + dt / 2, add(k1, dt / 2))
        k3 = rate(t + dt / 2, add(k2, dt / 2))
        k4 = rate(t + dt, add(k3, dt))
        increments = tuple(dt / 6 * math.fsum([k1[i], 2 * k2[i], 2 * k3[i], k4[i]]) for i in range(3))
        updated = tuple(y[i] + increments[i] for i in range(3))
        if any(increments[i] != 0 and updated[i] == y[i] for i in range(3)):
            raise ArithmeticError("A nonzero material increment is below coordinate precision")
        return updated

    for _ in range(max_steps):
        if s >= end_s:
            break
        step = min(step, end_s - s)
        if s + step == s:
            status, detail = "precision_limit", "Model clock cannot represent another step"
            break
        try:
            coarse = rk4(s, state, step)
            fine = rk4(s + step / 2, rk4(s, state, step / 2), step / 2)
            if abs(fine[2] - state[2]) > max_phase_step:
                raise ArithmeticError("Angular sample increment exceeds the declared bound")
            # Angular error depends on the increment, not accumulated winding.
            scales = [atol + rtol * max(abs(state[i]), abs(fine[i])) for i in range(2)]
            scales.append(atol + rtol * max(1.0, abs(fine[2] - state[2])))
            error = max(abs(fine[i] - coarse[i]) / (15 * scales[i]) for i in range(3))
            _finite(error)
            if error > 1:
                raise ArithmeticError("Local trajectory error exceeds tolerance")
            next_s = end_s if step == end_s - s else s + step
            output = snapshot(profile, next_s, fine)
        except (OutsideProfile, FloatingPointError, OverflowError, ArithmeticError) as failure:
            rejected += 1
            if step / 2 < min_step:
                status = "profile_boundary" if isinstance(failure, OutsideProfile) else "numerical_limit"
                detail = str(failure)
                break
            step /= 2
            continue
        s, state = next_s, fine
        samples.append(output)
        accepted += 1
        step = min(max_step, step * (2 if error == 0 else min(2, max(.5, .9 * error ** (-.2)))))
    else:
        status, detail = "step_limit", "Maximum attempted steps reached"
    if s >= end_s:
        status, detail = "horizon", "Requested finite horizon reached"
    return {"status": status, "detail": detail, "samples": samples,
            "accepted_steps": accepted, "rejected_steps": rejected, "rhs_evaluations": evaluations,
            "provenance": profile.provenance, "scope": "leading_inner_profile_only",
            "source_metadata": deepcopy(profile.source_metadata),
            "trajectory_arithmetic": "binary64",
            "angle_undefined_on_axis": samples[0]["angle_undefined_on_axis"],
            "full_corrected_ns": False, "rtol": rtol, "atol": atol, "max_phase_step": max_phase_step}
