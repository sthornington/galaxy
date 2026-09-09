"""Independent binary128 value-only checks of the two leading B.15 equations.

Consumes ONLY Phi, U and Pi from solution.evaluate(Y, eta). No supplied
derivative, radial-average, F, or solver-residual arrays are consulted. Angular
balance is divided analytically by phi and uses the B.3 logarithmic derivative:
underflow of physical F cannot turn it into a spurious zero-residual check.

These are leading inner-profile equations, NOT full Navier--Stokes residuals.
Finite-difference refinement and independent radial quadrature are diagnostics,
not rigorous error bounds or proof/construction acceptance.
"""

from functools import lru_cache
import numpy as np

QUAD = np.longdouble
_OFFSETS = np.arange(-4, 5, dtype=QUAD)


def _require_binary128():
    info = np.finfo(QUAD)
    if info.nmant < 112 or info.maxexp < 16384:
        raise RuntimeError("This check requires genuine binary128, not 80-bit long double or promoted FP64")


def _sum(values):
    """Compensated summation in the input floating dtype, along axis zero."""
    values = np.asarray(values)
    total = np.zeros(values.shape[1:], dtype=values.dtype)
    compensation = np.zeros_like(total)
    for value in values:
        updated = total + value
        compensation += np.where(abs(total) >= abs(value),
                                 (total - updated) + value, (value - updated) + total)
        total = updated
    return total + compensation


def derivative8(samples, step, order=1):
    """Eighth-order centered derivative; sample axis zero has offsets -4..4.

    The input dtype is retained. Pair differences annihilate constants before
    scaling, important for second derivatives of a large pressure baseline.
    """
    samples = np.asarray(samples)
    if samples.ndim < 1 or samples.shape[0] != 9 or samples.dtype.kind != "f":
        raise ValueError("Need nine floating samples on axis zero")
    dtype = samples.dtype.type
    step = dtype(step)
    if not np.isfinite(step) or step <= 0 or not np.all(np.isfinite(samples)):
        raise ValueError("Finite samples and a positive finite step are required")
    if order == 1:
        coefficients = [(4, 5), (-1, 5), (4, 105), (-1, 280)]
        terms = [(dtype(a) / dtype(b)) * (samples[4+k] - samples[4-k])
                 for k, (a, b) in enumerate(coefficients, 1)]
    elif order == 2:
        coefficients = [(8, 5), (-1, 5), (8, 315), (-1, 560)]
        terms = [(dtype(a) / dtype(b)) * ((samples[4+k] - samples[4])
                                        + (samples[4-k] - samples[4]))
                 for k, (a, b) in enumerate(coefficients, 1)]
    else:
        raise ValueError("Only first and second derivatives are supported")
    result = _sum(np.asarray(terms, dtype=samples.dtype)) / step**order
    if not np.all(np.isfinite(result)):
        raise ArithmeticError("Nonfinite finite-difference result")
    return result


@lru_cache(maxsize=16)
def gauss_nodes(order):
    """Independent binary128 Gauss--Legendre nodes and weights on [0,1]."""
    _require_binary128()
    if type(order) is not int or not 8 <= order <= 128:
        raise ValueError("average_order must be an integer in [8,128]")
    pi = np.arccos(QUAD(-1))
    eps = np.finfo(QUAD).eps
    pairs = []
    for i in range((order + 1) // 2):
        x = np.cos(pi * (QUAD(i) + QUAD(3)/4) / (QUAD(order) + QUAD(1)/2))
        for _ in range(80):
            p0, p1 = QUAD(1), x
            for n in range(2, order + 1):
                p0, p1 = p1, ((2*n-1)*x*p1-(n-1)*p0)/n
            dp = order*(x*p1-p0)/(x*x-1)
            delta = p1/dp
            x -= delta
            if abs(delta) < 4*eps:
                break
        else:
            raise ArithmeticError("Binary128 Gauss node iteration did not converge")
        p0, p1 = QUAD(1), x
        for n in range(2, order + 1):
            p0, p1 = p1, ((2*n-1)*x*p1-(n-1)*p0)/n
        dp = order*(x*p1-p0)/(x*x-1)
        weight = 1/((1-x*x)*dp*dp)
        pairs.append(((1-x)/2, weight))
        if i != order - 1 - i:
            pairs.append(((1+x)/2, weight))
    pairs.sort(key=lambda pair: pair[0])
    result = np.asarray(pairs, dtype=QUAD)
    result.setflags(write=False)
    return result[:, 0], result[:, 1]


def _values(solution, Y, eta):
    raw = solution.evaluate(Y, eta)
    fields = {}
    for name in ("Phi", "U", "Pi"):
        if name not in raw:
            raise ValueError("Value evaluator is missing " + name)
        values = np.asarray(raw[name])
        if values.dtype.kind != "f" or np.finfo(values.dtype).nmant < 112:
            raise ValueError("The evaluator must return binary128 values; promoting rounded FP64 is insufficient")
        if values.shape != (len(Y), len(eta)) or not np.all(np.isfinite(values)):
            raise ValueError("Invalid shape or nonfinite " + name + " values")
        if name == "Phi" and np.any(values <= 0):
            raise ValueError("Positive normalized Phi is required for the log-angular equation")
        fields[name] = values
    return fields


def _residual(terms):
    values = np.asarray(list(terms.values()), dtype=QUAD)
    residual = _sum(values)
    term_l1 = _sum(abs(values))
    scale = np.maximum(QUAD(1), term_l1)
    if (not np.all(np.isfinite(values)) or not np.all(np.isfinite(residual))
            or not np.all(np.isfinite(term_l1))):
        raise ArithmeticError("Nonfinite B.15 equation terms")
    return {"residual": residual, "absolute": abs(residual),
            "relative": abs(residual)/scale, "term_l1": term_l1,
            "relative_denominator": scale, "terms": terms}


def diagnose_values(solution, Y, eta, step_Y=.01, step_eta=5e-6, average_order=32):
    """Evaluate original leading B.15 balances at the Cartesian product Y x eta.

    The solution supplies parameters h,j0,sigma,Lambda and y_max. B.3 zeta is
    independently evaluated as a rational expression in binary128. All nine-point
    stencils must remain in [0,y_max] x [-1,1]. At most 256 probe points are
    allowed; averaging uses at most 128 nodes per radial interval.
    Results retain binary128 scalars. Use json_safe for full-precision artifacts.
    """
    _require_binary128()
    Y, eta = np.atleast_1d(np.asarray(Y, dtype=QUAD)), np.atleast_1d(np.asarray(eta, dtype=QUAD))
    dy, de = QUAD(step_Y), QUAD(step_eta)
    ymax = QUAD(solution.y_max)
    if (Y.ndim != 1 or eta.ndim != 1 or len(Y) == 0 or len(eta) == 0
            or len(Y)*len(eta) > 256 or not np.all(np.isfinite(Y))
            or not np.all(np.isfinite(eta)) or not np.isfinite(ymax) or ymax <= 0
            or not np.isfinite(dy) or not np.isfinite(de) or dy <= 0 or de <= 0):
        raise ValueError("Require finite one-dimensional coordinates, positive steps and at most 256 points")
    if (np.any(Y-4*dy < 0) or np.any(Y+4*dy > ymax)
            or np.any(eta-4*de < -1) or np.any(eta+4*de > 1)
            or np.any(Y+dy == Y) or np.any(eta+de == eta)):
        raise ValueError("Every centered stencil must stay inside the supplied domain with distinct nodes")
    p = solution.parameters
    h, j0, sigma, Lambda = [QUAD(getattr(p, name)) for name in ("h", "j0", "sigma", "Lambda")]
    if not all(np.isfinite(v) for v in (h, j0, sigma, Lambda)) or not (
            0 < h <= QUAD('.01') and 0 < j0 <= QUAD('.05') and sigma > 0 and Lambda >= 1):
        raise ValueError("Invalid explicit Appendix B parameters")
    radial_nodes, radial_weights = gauss_nodes(average_order)

    # Three independent value sampling calls. No derivative arrays are read.
    Ys = (Y[:, None] + dy*_OFFSETS).ravel()
    es = (eta[:, None] + de*_OFFSETS).ravel()
    fy = _values(solution, Ys, eta)
    fe = _values(solution, Y, es)
    fa = _values(solution, (Y[:, None]*radial_nodes).ravel(), es)
    centers, y_first, y_second, eta_first = {}, {}, {}, {}
    center_differences = {}
    for name in fy:
        y_samples = np.moveaxis(fy[name].reshape(len(Y), 9, len(eta)), 1, 0)
        e_samples = np.moveaxis(fe[name].reshape(len(Y), len(eta), 9), 2, 0)
        centers[name] = y_samples[4]
        center_differences[name] = np.max(abs(y_samples[4]-e_samples[4]))
        y_first[name] = derivative8(y_samples, dy)
        y_second[name] = derivative8(y_samples, dy, 2)
        eta_first[name] = derivative8(e_samples, de)
    avg_samples = _sum(np.moveaxis(
        fa["U"].reshape(len(Y), average_order, len(eta), 9)
        * radial_weights[None, :, None, None], 1, 0))
    avg_samples = np.moveaxis(avg_samples, 2, 0)
    avg_U, avg_U_eta = avg_samples[4], derivative8(avg_samples, de)

    e, y = eta[None, :], Y[:, None]
    A, D = QUAD('.5')+h, QUAD('.5')-h
    d, L = (1-e)*(1+e), 1-2*h*e*e
    Ustar = 4*e+j0
    Hstar = D*e+d*Ustar
    zeta = -L*Hstar/(Hstar*Hstar+sigma*sigma)
    Phi, U, Pi = [centers[name] for name in ("Phi", "U", "Pi")]
    W = 1-2*D*e*avg_U-d*avg_U_eta
    Hc = D*e+d*U
    angular = _residual({
        "radial_diffusion": -2*L*Lambda*(y*y_second["Phi"]+2*y_first["Phi"])/Phi,
        "radial_transport": W*(1+y*y_first["Phi"]/Phi),
        "similarity": h*(1-2*e*U),
        "axial_log_transport": Hc*(Lambda*zeta+eta_first["Phi"]/Phi),
    })
    axial = _residual({
        "radial_diffusion": -2*L*Lambda*(y*y_second["U"]+y_first["U"]),
        "radial_transport": W*y*y_first["U"],
        "similarity": A*(1-2*e*U)*U,
        "axial_transport": Hc*eta_first["U"],
        "pressure_eta": d*eta_first["Pi"],
        "pressure_similarity": -4*A*e*Pi,
        "pressure_radial": -2*e*y*y_first["Pi"],
    })
    per_point = []
    for i, yy in enumerate(Y):
        for j, ee in enumerate(eta):
            point = {"Y": yy, "eta": ee, "Phi": Phi[i,j], "U": U[i,j], "Pi": Pi[i,j],
                     "avg_U": avg_U[i,j], "avg_U_eta": avg_U_eta[i,j],
                     "W": W[i,j], "Hc": Hc[i,j], "zeta_star": zeta[0,j]}
            for name, equation in (("angular", angular), ("axial", axial)):
                point[name] = {key: ({term: value[i,j] for term, value in values.items()}
                                    if key == "terms" else values[i,j])
                               for key, values in equation.items()}
            per_point.append(point)
    return {"schema_version": 1, "scope": "leading inner-profile B.15 tangential equations only",
            "full_ns_evaluated": False, "radial_pressure_balance_evaluated": False,
            "solution_derivative_arrays_used": False, "physical_F_used": False,
            "arithmetic": "IEEE binary128", "arithmetic_epsilon": QUAD(np.finfo(QUAD).eps),
            "derivative_method": "eighth-order centered, nine value samples",
            "zeta_provider": "independent explicit rational B.3 expression in binary128",
            "relative_normalization": "abs(sum terms)/max(1,sum abs terms)",
            "step_Y": dy, "step_eta": de, "average_order": average_order,
            "center_value_repeat_max_differences": center_differences,
            "angular_max_abs": np.max(angular["absolute"]),
            "angular_max_relative": np.max(angular["relative"]),
            "axial_max_abs": np.max(axial["absolute"]),
            "axial_max_relative": np.max(axial["relative"]),
            "per_point": per_point}


def diagnose_refinements(solution, Y, eta, average_order=32):
    """Requested two-stencil comparison; convergence is not auto-acceptance."""
    coarse = diagnose_values(solution, Y, eta, QUAD('.02'), QUAD('1e-5'), average_order)
    fine = diagnose_values(solution, Y, eta, QUAD('.01'), QUAD('5e-6'), average_order)
    differences = {}
    for name in ("angular", "axial"):
        differences[name+"_max_signed_residual_difference"] = max(
            abs(a[name]["residual"]-b[name]["residual"])
            for a, b in zip(coarse["per_point"], fine["per_point"]))
    return {"coarse": coarse, "fine": fine, "differences": differences,
            "rigorous_error_certificate": False, "acceptance_claim": False}


def json_safe(value):
    """Preserve full binary128 output precision as decimal strings in JSON."""
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            raise ValueError("Cannot serialize nonfinite diagnostic values")
        return np.format_float_scientific(value, precision=36, unique=False)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return json_safe(value[()])
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value
