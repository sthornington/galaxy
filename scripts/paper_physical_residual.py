"""Binary128 physical residuals of EXPLICIT fields, not an NS qualification.

The AxisField adapter is only the computed leading inner profile (paper 4.1).
It does not supply exterior matching, oscillatory corrections or forcing. When
the swirl cannot be represented, the report explicitly describes the rounded
leading field. No residual acceptance threshold is supplied here.
"""
from copy import deepcopy

import numpy as np

T = np.longdouble


def _require_binary128():
    if np.finfo(T).eps > T("1e-30"):
        raise RuntimeError("Native binary128 np.longdouble is required")


def _finite(*values):
    if not all(np.all(np.isfinite(v)) for v in values):
        raise ValueError("Nonfinite physical input, field or residual")


def coordinates(x, y, z, tau, h):
    """Invert q-z²q^(2h)=tau in log q; preserve binary128 throughout.

    A safeguarded Newton iteration stays in a proved monotone log bracket.
    d=tau/q is retained separately when eta rounds to an endpoint.
    """
    _require_binary128()
    x, y, z, tau, h = (T(v) for v in (x, y, z, tau, h))
    _finite(x, y, z, tau, h)
    if tau <= 0 or not 0 < h < T(".5"):
        raise ValueError("Require positive time remaining and 0<h<1/2")
    log_tau, exponent = np.log(tau), 1-2*h
    maximum = np.log(np.finfo(T).max)
    if z == 0:
        log_q, q, eta = log_tau, tau, T(0)
    else:
        log_z = np.log(abs(z))
        lo = max(log_tau, 2*log_z/exponent)

        def residual(w):
            a, b = log_tau-w, 2*log_z-exponent*w
            value = np.logaddexp(a, b)
            derivative = -(np.exp(a-value)+exponent*np.exp(b-value))
            return value, derivative

        if lo > maximum or residual(maximum)[0] > 0:
            raise FloatingPointError("Similarity q exceeds binary128")
        hi = min(maximum, lo+np.log(T(2))/exponent)
        w = lo+(hi-lo)/2
        for _ in range(256):
            value, derivative = residual(w)
            if value == 0:
                lo = hi = w
                break
            if value > 0:
                lo = w
            else:
                hi = w
            midpoint = lo+(hi-lo)/2
            if midpoint == lo or midpoint == hi:
                break
            trial = w-value/derivative
            w = trial if lo < trial < hi else midpoint
        else:
            raise ArithmeticError("Similarity inversion did not converge")
        log_q = lo+(hi-lo)/2
        q = max(tau, np.exp(log_q))
        log_q = np.log(q)
        eta = np.copysign(min(T(1), np.exp(log_z-(T(".5")-h)*log_q)), z)
    log_d = min(T(0), log_tau-log_q)
    d = np.exp(log_d)
    r = np.hypot(x, y)
    X = T(0) if r == 0 else np.exp(2*np.log(r)-np.log(T(2))-log_q)
    _finite(q, eta, X, d)
    if r != 0 and X == 0:
        raise FloatingPointError("Nonzero radial coordinate X underflows binary128")
    return dict(q=q, log_q=log_q, tau=tau, h=h, eta=eta, X=X,
                d=d, log_d=log_d, L=(1-2*h)+2*h*d,
                A=T(".5")+h, D=T(".5")-h)


class AxisField:
    """Supplied AxisSolution -> physical Cartesian (u,p), with no FP64 casts."""
    def __init__(self, solution):
        _require_binary128()
        if solution.precision != "longdouble":
            raise ValueError("AxisField requires an explicitly longdouble solution")
        self.solution = solution
        self.numerical_flags = set()
        self.provenance = dict(scope="rounded_leading_inner_profile_only",
                               source_arithmetic=solution.precision,
                               source_diagnostics=deepcopy(solution.diagnostics),
                               pressure_provenance=solution.pressure.provenance,
                               full_corrected_ns=False, theorem_qualified=False)

    def _scaled(self, log_scale, *values):
        if any(v == 0 for v in values):
            return T(0)
        # Normal-range products do not introduce unnecessary log/exp roundoff.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            direct = np.exp(log_scale)*np.prod(np.asarray(values, dtype=T), dtype=T)
        if np.isfinite(direct) and direct != 0:
            return direct
        exponent = log_scale+np.sum(np.log(np.abs(values)), dtype=T)
        with np.errstate(over="ignore", under="ignore"):
            magnitude = np.exp(exponent)
        if not np.isfinite(magnitude):
            raise FloatingPointError("Physical leading field overflows binary128")
        if magnitude == 0:
            self.numerical_flags.add("physical_quantity_underflow_binary128")
        return magnitude*np.prod(np.sign(values), dtype=T)

    def __call__(self, x, y, z, tau):
        x, y, z, tau = (T(v) for v in (x, y, z, tau))
        c = coordinates(x, y, z, tau, self.solution.parameters.h)
        Y = c["X"]*self.solution.parameters.Lambda
        # The supplied solver rejects any stencil outside its resolved domain.
        f = self.solution.evaluate(np.array([Y], dtype=T), np.array([c["eta"]], dtype=T))
        fields = {k: np.asarray(f[k])[0, 0] for k in
                  ("F", "log_F", "U", "Pi", "avg_U", "avg_U_eta")}
        if any(np.asarray(v).dtype != np.dtype(T) for v in fields.values()):
            raise ValueError("AxisSolution silently downgraded a field from binary128")
        _finite(*fields.values())
        F, U, Pi = fields["F"], fields["U"], fields["Pi"]
        if F == 0:
            self.numerical_flags.add("F_underflow_in_source_arithmetic")
        if np.exp(T(2)*fields["log_F"]) == 0:
            self.numerical_flags.add("pressure_coupling_underflow_binary128")
        if abs(c["eta"]) == 1 and c["d"] > 0:
            self.numerical_flags.add("eta_endpoint_rounding")
        v0 = (2*c["eta"]*U-2*c["D"]*c["eta"]*fields["avg_U"]
              -c["d"]*fields["avg_U_eta"])/c["L"]
        swirl_scale = (-c["A"]-T(".5"))*c["log_q"]

        def swirl(value):
            return self._scaled(swirl_scale, F, value) if F != 0 else self._scaled(
                swirl_scale+fields["log_F"], value)

        velocity = np.array([self._scaled(-c["log_q"], v0, x, T(".5"))-swirl(y),
                             self._scaled(-c["log_q"], v0, y, T(".5"))+swirl(x),
                             self._scaled(-c["A"]*c["log_q"], U)], dtype=T)
        pressure = self._scaled(-2*c["A"]*c["log_q"], Pi)
        _finite(velocity, pressure)
        return velocity, pressure


def _stencil(center, plus, minus, step):
    first = np.array([T(4)/5, -T(1)/5, T(4)/105, -T(1)/280], dtype=T)
    second = np.array([T(8)/5, -T(1)/5, T(8)/315, -T(1)/560], dtype=T)
    shape = (4,)+(1,)*(plus.ndim-1)
    d1 = np.sum(first.reshape(shape)*(plus-minus), axis=0, dtype=T)/step
    # Differences from the center cancel a constant exactly before weighting.
    d2 = np.sum(second.reshape(shape)*((plus-center)+(minus-center)), axis=0, dtype=T)/(step*step)
    return d1, d2


def full_ns_residual(field, point, tau, space_step, time_step, viscosity=1):
    """Eighth-order Cartesian NS operator; d/dt=-d/dtau, all viscous axes.

    Numeric outputs remain np.longdouble. Serialize explicitly outside this
    module (e.g. decimal strings), never by an implicit binary64 JSON cast.
    Generic callbacks must themselves preserve precision; it cannot be restored
    by this checker. Refine stencils separately; this is not an acceptance gate.
    """
    _require_binary128()
    point, steps = np.asarray(point, dtype=T), np.asarray(space_step, dtype=T)
    tau, dt, nu = T(tau), T(time_step), T(viscosity)
    _finite(point, steps, tau, dt, nu)
    if point.shape != (3,) or steps.shape != (3,) or np.any(steps <= 0) or dt <= 0 or tau <= 4*dt or nu < 0:
        raise ValueError("Require three positive spatial steps and positive eight-point time support")
    if any(point[a]+steps[a] == point[a] or point[a]-steps[a] == point[a] for a in range(3)) or tau+dt == tau or tau-dt == tau:
        raise ValueError("Stencil increments cannot be represented")
    evaluations = 0

    def sample(p, t):
        nonlocal evaluations
        u, pressure = field(*p, t)
        u = np.asarray(u, dtype=T)
        if u.shape != (3,):
            raise ValueError("Velocity must have three Cartesian components")
        result = np.concatenate((u, np.array([pressure], dtype=T)))
        _finite(result)
        evaluations += 1
        return result

    center = sample(point, tau)
    jacobian, second, grad_p = [], [], []
    for axis in range(3):
        offset = np.zeros(3, dtype=T)
        offset[axis] = steps[axis]
        plus = np.array([sample(point+k*offset, tau) for k in range(1, 5)], dtype=T)
        minus = np.array([sample(point-k*offset, tau) for k in range(1, 5)], dtype=T)
        d1, d2 = _stencil(center, plus, minus, steps[axis])
        jacobian.append(d1[:3])
        second.append(d2[:3])
        grad_p.append(d1[3])
    plus = np.array([sample(point, tau+k*dt) for k in range(1, 5)], dtype=T)
    minus = np.array([sample(point, tau-k*dt) for k in range(1, 5)], dtype=T)
    time = -_stencil(center, plus, minus, dt)[0][:3]
    jacobian, second, grad_p = (np.asarray(v, dtype=T) for v in (jacobian, second, grad_p))
    advection = np.sum(center[:3, None]*jacobian, axis=0, dtype=T)
    viscous = -nu*np.sum(second, axis=0, dtype=T)
    terms = np.array([time, advection, viscous, grad_p], dtype=T)
    momentum = np.sum(terms, axis=0, dtype=T)
    scale = np.sum(abs(terms), axis=0, dtype=T)
    relative = np.divide(abs(momentum), scale, out=np.zeros(3, dtype=T), where=scale != 0)
    _finite(terms, momentum, relative)
    return dict(arithmetic="binary128", stencil_order=8, full_operator_evaluated=True,
                theorem_qualified=False, full_corrected_ns=False,
                provenance=deepcopy(getattr(field, "provenance", {"scope": "explicit_caller_field",
                    "callback_precision_is_callers_responsibility": True})),
                numerical_flags=sorted(getattr(field, "numerical_flags", [])),
                time=time, advection=advection, viscosity=viscous, pressure_gradient=grad_p,
                momentum=momentum, relative_momentum=relative,
                divergence=np.trace(jacobian), velocity_gradient=jacobian,
                second_derivatives_by_axis=second, space_step=steps, time_step=dt,
                evaluations=evaluations)
