"""FP64 reference for paper §4.1, (4.1)–(4.7), not a paper solution.

Profiles and their derivatives must be supplied explicitly. No Gaussian, stress
construction, forcing, or PDE evolution is supplied. Pass positive time remaining
``tau`` directly: forming ``1 - t`` loses small intervals near the terminal time.
At extreme scale separation eta may round to +/-1; d=tau/q and log_d retain the
interior information independently instead of evaluating the cancellation 1-eta².
"""

from dataclasses import dataclass
import math
import sys
from typing import Callable

Profile = Callable[[float, float], float]
_LOG_MAX = math.log(sys.float_info.max)


def _finite(*values: float) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError("All coordinates, exponents and profile values must be finite")


def _scaled(log_scale: float, *factors: float) -> float:
    """Multiply in log space, avoiding an overflowing scale times an exact zero."""
    _finite(log_scale, *factors)
    if any(value == 0 for value in factors):
        return 0.0
    sign = math.prod(math.copysign(1.0, value) for value in factors)
    exponent = math.fsum([log_scale, *(math.log(abs(value)) for value in factors)])
    if exponent > _LOG_MAX:
        raise OverflowError("Requested physical quantity exceeds FP64 range")
    return sign * math.exp(exponent)


@dataclass(frozen=True)
class Similarity:
    r: float
    z: float
    tau: float
    h: float
    q: float
    log_q: float
    eta: float
    X: float
    d: float
    log_d: float
    L: float

    @property
    def A(self) -> float:
        return 0.5 + self.h

    @property
    def D(self) -> float:
        return 0.5 - self.h


def similarity(r: float, z: float, tau: float, h: float) -> Similarity:
    """Invert q-z²q^(2h)=tau for r>=0, tau>0, 0<h<1/2.

    Bisection uses log(tau/q + z²/q^(1-2h)), a monotone function
    with a proved bracket. It never subtracts two nearly equal physical powers.
    The coordinate identities allow h<1/2; this is not the theorem's h<1/100
    selection or its unspecified sufficiently-small-q acceptance condition.
    """
    _finite(r, z, tau, h)
    if r < 0 or tau <= 0 or not 0 < h < 0.5:
        raise ValueError("Require r>=0, tau>0 and 0<h<1/2")
    log_tau = math.log(tau)
    exponent = 1 - 2 * h
    if z == 0:
        q, log_q, eta = tau, log_tau, 0.0
    else:
        log_z = math.log(abs(z))
        lower = max(log_tau, 2 * log_z / exponent)

        def residual(log_q: float) -> float:
            a, b = log_tau - log_q, 2 * log_z - exponent * log_q
            larger, smaller = max(a, b), min(a, b)
            return larger + math.log1p(math.exp(smaller - larger))

        if lower > _LOG_MAX or residual(_LOG_MAX) > 0:
            raise OverflowError("Similarity q exceeds FP64 range")
        upper = min(_LOG_MAX, lower + math.log(2) / exponent)
        for _ in range(160):
            middle = lower + (upper - lower) / 2
            if middle == lower or middle == upper:
                break
            if residual(middle) > 0:
                lower = middle
            else:
                upper = middle
        log_q = lower + (upper - lower) / 2
        q = max(tau, math.exp(log_q))
        log_q = math.log(q)
        # Endpoint rounding is expected when tau/q is below machine precision.
        eta = math.copysign(min(1.0, math.exp(log_z - (0.5 - h) * log_q)), z)
    log_d = min(0.0, log_tau - log_q)
    d = math.exp(log_d)
    X = _scaled(-math.log(2) - log_q, r, r)
    return Similarity(r, z, tau, h, q, log_q, eta, X, d, log_d,
                      (1 - 2 * h) + 2 * h * d)


def time_operator(c: Similarity, b: float, f: float, f_X: float, f_eta: float) -> float:
    """T_b f from (4.2); physical derivative is q^(b-1) times this."""
    _finite(b, f, f_X, f_eta)
    return math.fsum([-b * f, c.D * c.eta * f_eta, c.X * f_X]) / c.L


def axial_operator(c: Similarity, b: float, f: float, f_X: float, f_eta: float) -> float:
    """Z_b f from (4.2); physical derivative is q^(b-D) times this."""
    _finite(b, f, f_X, f_eta)
    return math.fsum([2 * b * c.eta * f, c.d * f_eta, -2 * c.eta * c.X * f_X]) / c.L


def physical_profile(c: Similarity, b: float, profile: Profile) -> float:
    """Evaluate q^b f(X,eta), with no assumed profile or normalization."""
    _finite(b)
    return _scaled(b * c.log_q, profile(c.X, c.eta))


def profile_derivatives(c: Similarity, b: float, profile: Profile,
                        derivative_X: Profile, derivative_eta: Profile) -> tuple[float, float]:
    """Return (d/dt, d/dz) at fixed physical spatial/time coordinates."""
    values = (profile(c.X, c.eta), derivative_X(c.X, c.eta), derivative_eta(c.X, c.eta))
    return (_scaled((b - 1) * c.log_q, time_operator(c, b, *values)),
            _scaled((b - c.D) * c.log_q, axial_operator(c, b, *values)))


def radial_average(profile: Profile, X: float, eta: float, panels: int = 128) -> float:
    """Composite Simpson reference for A_X(f)=integral_0^1 f(sX,eta)ds.

    Fixed quadrature, not an accuracy guarantee: refine panels independently.
    The axis extension is evaluated directly without division by X.
    """
    _finite(X, eta)
    if X < 0 or abs(eta) > 1 or type(panels) is not int or panels < 2 or panels % 2:
        raise ValueError("Require X>=0, |eta|<=1 and an even positive panel count")
    if X == 0:
        value = profile(0.0, eta)
        _finite(value)
        return value
    samples = [profile(X * (i / panels), eta) for i in range(panels + 1)]
    _finite(*samples)
    return math.fsum(value * (1 if i in (0, panels) else 4 if i % 2 else 2)
                     for i, value in enumerate(samples)) / (3 * panels)


def radial_velocity_profile(c: Similarity, U: float, average_U: float,
                            average_U_eta: float) -> float:
    """Return v0=V0/X from (4.7), including its regular axis value."""
    _finite(U, average_U, average_U_eta)
    return math.fsum([2 * c.eta * U, -2 * c.D * c.eta * average_U,
                      -c.d * average_U_eta]) / c.L


def material_rhs(c: Similarity, F: float, U: float, average_U: float,
                 average_U_eta: float) -> tuple[float, float, float]:
    """Leading-field (dX/dS, deta/dS, dtheta/dS), S=-log(tau).

    This coordinate identity assumes v0 is supplied by (4.7), not a solved PDE.
    At X=0 the angular rate is the smooth swirl continuation; angle is undefined.
    No material integration, profile choice, or oscillatory correction is added.
    """
    _finite(F, U, average_U, average_U_eta)
    W = math.fsum([1, -2 * c.D * c.eta * average_U, -c.d * average_U_eta])
    Hc = math.fsum([c.D * c.eta, c.d * U])
    return (_scaled(c.log_d, c.X, W, 1 / c.L),
            _scaled(c.log_d, Hc, 1 / c.L),
            _scaled(c.log_d - c.h * c.log_q, F))


def centrifugal_pressure_gradient(F: float) -> float:
    """Pi_X=F², the regular form of E²/(2X) in (4.7), including X=0."""
    return _scaled(0.0, F, F)


@dataclass(frozen=True)
class LeadingProfiles:
    """User-supplied regular scalars; smoothness/balances are not certified here."""
    F: Profile
    U: Profile
    v0: Profile
    Pi: Profile


def leading_cartesian(x: float, y: float, z: float, tau: float, h: float,
                      profiles: LeadingProfiles) -> tuple[tuple[float, float, float], float]:
    """Equation (4.5), without division by radius or an arbitrary axis angle."""
    _finite(x, y)
    c = similarity(math.hypot(x, y), z, tau, h)
    F, U, v0, Pi = (fn(c.X, c.eta) for fn in (profiles.F, profiles.U, profiles.v0, profiles.Pi))
    _finite(F, U, v0, Pi)
    swirl_log = (-c.A - 0.5) * c.log_q
    ux = math.fsum([_scaled(-c.log_q, 0.5, v0, x), -_scaled(swirl_log, F, y)])
    uy = math.fsum([_scaled(-c.log_q, 0.5, v0, y), _scaled(swirl_log, F, x)])
    return (ux, uy, _scaled(-c.A * c.log_q, U)), _scaled(-2 * c.A * c.log_q, Pi)
