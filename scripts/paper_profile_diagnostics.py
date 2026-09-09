"""Independent FP64 algebra/finite differences for paper (4.1)–(4.13).

No default profiles, PDE solver, or acceptance certificate is supplied. F is the
regular azimuthal profile E/sqrt(2X), never the potentially huge C-scaled phi.
Leading tangential equations omit axial viscosity: passing them does not imply
the full Navier–Stokes equations hold. Table refinement and stencil refinement
are separate requirements; interpolating a coarse table does not add resolution.
"""

from bisect import bisect_right
from dataclasses import dataclass
import math


def _finite(*values):
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite diagnostic input/result; rescale before evaluation")


def residual(terms):
    """Signed/absolute residual and cancellation-normalized, dimensionless ratio."""
    _finite(*terms.values())
    value = math.fsum(terms.values())
    scale = math.fsum(abs(term) for term in terms.values())
    _finite(value, scale)
    return {"residual": value, "absolute": abs(value), "relative": abs(value) / scale if scale else 0.0,
            "term_l1": scale, "terms": terms}


@dataclass(frozen=True)
class ProfileJet:
    F: float
    F_X: float
    F_XX: float
    F_eta: float
    U: float
    U_X: float
    U_XX: float
    U_eta: float
    Pi: float
    Pi_X: float
    Pi_eta: float
    avg_U: float
    avg_U_eta: float


def diagnose(X, eta, h, jet, *, radial_jet=None, d=None):
    """Leading equations, with optional independent (v0,v0_X) divergence check.

    d may be supplied as tau/q when eta rounds to an endpoint. Derivatives in
    ProfileJet are with respect to X, NOT a solver's Y=Lambda*X coordinate.
    Angular residual is multiplied by F, with no division by F or X at the axis.
    Physical leading tangential residuals have factors q^(-A-1)*sqrt(2X)/L
    (angular) and q^(-A-1)/L (axial), respectively.
    """
    _finite(X, eta, h, *vars(jet).values())
    if X < 0 or abs(eta) > 1 or not 0 < h < .5:
        raise ValueError("Require X>=0, |eta|<=1, 0<h<1/2")
    d = (1 - eta) * (1 + eta) if d is None else d
    _finite(d)
    if not 0 <= d <= 1 or abs(d - (1 - eta * eta)) > 2e-14:
        raise ValueError("Inconsistent d=1-eta² (or its retained interior value)")
    A, D, L = .5 + h, .5 - h, (1 - 2 * h) + 2 * h * d
    f = jet
    W = math.fsum([1, -2 * D * eta * f.avg_U, -d * f.avg_U_eta])
    Hc = math.fsum([D * eta, d * f.U])
    v0 = math.fsum([2 * eta * f.U, -2 * D * eta * f.avg_U, -d * f.avg_U_eta]) / L
    pressure = residual({"pressure_gradient": f.Pi_X, "centrifugal": -f.F * f.F})
    angular = residual({"radial_diffusion_second": -2 * L * X * f.F_XX,
                        "radial_diffusion_first": -4 * L * f.F_X,
                        "radial_transport_value": W * f.F,
                        "radial_transport_derivative": W * X * f.F_X,
                        "similarity": h * (1 - 2 * eta * f.U) * f.F,
                        "axial_transport": Hc * f.F_eta})
    axial = residual({"radial_diffusion_second": -2 * L * X * f.U_XX,
                      "radial_diffusion_first": -2 * L * f.U_X,
                      "radial_transport": W * X * f.U_X,
                      "similarity": A * (1 - 2 * eta * f.U) * f.U,
                      "axial_transport": Hc * f.U_eta,
                      "pressure_eta": d * f.Pi_eta,
                      "pressure_similarity": -4 * A * eta * f.Pi,
                      "pressure_radial": -2 * eta * X * f.Pi_X})
    divergence = None if radial_jet is None else residual({
        "radial_value": radial_jet[0], "radial_derivative": X * radial_jet[1],
        "axial_similarity": -2 * A * eta * f.U / L,
        "axial_eta": d * f.U_eta / L, "axial_radial": -2 * eta * X * f.U_X / L})
    return {"W": W, "Hc": Hc, "v0_from_incompressibility": v0, "pressure": pressure,
            "angular_leading": angular, "axial_leading": axial, "divergence": divergence,
            "full_ns_evaluated": False, "omitted_terms": ["angular axial viscosity", "axial axial viscosity",
                                                            "noncentrifugal radial momentum"]}


def _derivative(fn, x, step, order=1):
    if not math.isfinite(step) or step <= 0 or x + step == x:
        raise ValueError("Stencil step must be positive and representable")
    if order == 1:
        return math.fsum([fn(x - 2 * step), -8 * fn(x - step), 8 * fn(x + step), -fn(x + 2 * step)]) / (12 * step)
    return math.fsum([-fn(x + 2 * step), 16 * fn(x + step), -30 * fn(x),
                      16 * fn(x - step), -fn(x - 2 * step)]) / (12 * step * step)


def _interpolate(grid, values, x):
    if not grid[0] <= x <= grid[-1]:
        raise ValueError("Table extrapolation is forbidden")
    start = max(0, min(len(grid) - 4, bisect_right(grid, x) - 2))
    indices = range(start, start + 4)
    return math.fsum(values[i] * math.prod((x - grid[j]) / (grid[i] - grid[j]) for j in indices if j != i)
                     for i in indices)


class ProfileTable:
    """Explicit X/eta grids and F,U,Pi arrays in [X index][eta index] order.

    Local cubic interpolation is only a sampling aid. FD jets never consume the
    solver's derivative arrays; radial averages are separately integrated here.
    """

    def __init__(self, X, eta, fields):
        self.X, self.eta = tuple(X), tuple(eta)
        for grid in (self.X, self.eta):
            _finite(*grid)
            if len(grid) < 4 or any(a >= b for a, b in zip(grid, grid[1:])):
                raise ValueError("Need at least four strictly increasing nodes per axis")
        if self.X[0] != 0 or self.eta[0] < -1 or self.eta[-1] > 1:
            raise ValueError("Table must include X=0 and remain in |eta|<=1")
        self.fields = {}
        for name in ("F", "U", "Pi"):
            rows = tuple(tuple(row) for row in fields[name])
            if len(rows) != len(self.X) or any(len(row) != len(self.eta) for row in rows):
                raise ValueError("Expected arrays in [X][eta] order")
            for row in rows:
                _finite(*row)
            self.fields[name] = rows

    def sample(self, name, X, eta):
        start = max(0, min(len(self.X) - 4, bisect_right(self.X, X) - 2))
        nodes = self.X[start:start + 4]
        values = [_interpolate(self.eta, self.fields[name][i], eta) for i in range(start, start + 4)]
        return _interpolate(nodes, values, X)

    def average_U(self, X, eta, panels=128):
        if type(panels) is not int or panels < 2 or panels % 2:
            raise ValueError("An even panel count >=2 is required")
        return math.fsum(self.sample("U", X * (i / panels), eta) *
                         (1 if i in (0, panels) else 4 if i % 2 else 2)
                         for i in range(panels + 1)) / (3 * panels)

    def jet(self, X, eta, step_X, step_eta, panels=128):
        if not self.X[0] <= X - 2 * step_X < X + 2 * step_X <= self.X[-1] or not self.eta[0] <= eta - 2 * step_eta < eta + 2 * step_eta <= self.eta[-1]:
            raise ValueError("Off-grid centered stencil must stay inside the table")
        values = {}
        for name in ("F", "U", "Pi"):
            values[name] = self.sample(name, X, eta)
            values[name + "_X"] = _derivative(lambda x: self.sample(name, x, eta), X, step_X)
            values[name + "_eta"] = _derivative(lambda e: self.sample(name, X, e), eta, step_eta)
            if name != "Pi":
                values[name + "_XX"] = _derivative(lambda x: self.sample(name, x, eta), X, step_X, 2)
        return ProfileJet(**values, avg_U=self.average_U(X, eta, panels),
                          avg_U_eta=_derivative(lambda e: self.average_U(X, e, panels), eta, step_eta))


def full_ns_residual(field, point, tau, space_step, time_step, viscosity=1.0):
    """Independent physical Cartesian finite differences of an explicit (u,p).

    field(x,y,z,tau) returns (3-velocity, pressure); d/dt=-d/dtau.
    All three viscous directions are included. No force is subtracted and no
    acceptance tolerance is invented. Compare multiple physical stencil sizes.
    """
    _finite(*point, tau, space_step, time_step, viscosity)
    if len(point) != 3 or time_step <= 0 or tau <= 2 * time_step or viscosity < 0:
        raise ValueError("Invalid physical stencil or viscosity")
    velocity, _ = field(*point, tau)
    gradients, laplacians, pressure_grad = [], [], []
    for axis in range(3):
        def shifted(value):
            p = list(point)
            p[axis] = value
            return field(*p, tau)
        gradients.append([_derivative(lambda x: shifted(x)[0][j], point[axis], space_step) for j in range(3)])
        laplacians.append([_derivative(lambda x: shifted(x)[0][j], point[axis], space_step, 2) for j in range(3)])
        pressure_grad.append(_derivative(lambda x: shifted(x)[1], point[axis], space_step))
    components = [residual({"time": -_derivative(lambda t: field(*point, t)[0][j], tau, time_step),
                            "advection": math.fsum(velocity[a] * gradients[a][j] for a in range(3)),
                            "viscosity": -viscosity * math.fsum(laplacians[a][j] for a in range(3)),
                            "pressure": pressure_grad[j]}) for j in range(3)]
    return {"full_ns_evaluated": True, "momentum": components,
            "divergence": math.fsum(gradients[a][a] for a in range(3)),
            "space_step": space_step, "time_step": time_step}
