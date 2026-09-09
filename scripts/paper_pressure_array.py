"""Dtype-preserving evaluation of the EXISTING Appendix-A pressure quadrature.

No schedule is regenerated and no theta-dependent term is approximated by f².
Only exactly equal input theta values are combined. The input log weights and
theta values remain audited binary64 data, even when evaluation uses binary128.
Callbacks return Pi0/Pstar² and its eta derivative; log_scale is NOT applied.
"""
from __future__ import annotations

import numpy as np


def _logsum(logs, scalar):
    logs = np.asarray(logs, dtype=scalar)
    largest = np.max(logs)
    with np.errstate(under="ignore"):
        return largest+np.log(np.sum(np.exp(logs-largest), dtype=scalar))


def pressure_callbacks(datum, dtype=np.longdouble):
    """Return (normalized_value, normalized_derivative, diagnostics).

    Eta arrays are evaluated in the explicitly requested floating dtype without
    passing through Python float. Diagnostics describe coefficient provenance,
    representability and positive-tail bounds; they do not certify quadrature.
    """
    dtype = np.dtype(dtype)
    if dtype.kind != "f" or dtype.itemsize < 8:
        raise ValueError("dtype must be float64 or a wider real floating type")
    scalar, info = dtype.type, np.finfo(dtype)
    stages, schedule = datum._scheme(datum.quadrature_order)
    groups = {}
    original_logs = []
    stage_inventory = []
    for stage in stages:
        stage_inventory.append(dict(name=stage["name"], nodes=len(stage["nodes"])))
        for log_weight, theta in stage["nodes"]:
            if not np.isfinite(log_weight) or not np.isfinite(theta) or not 0 <= theta <= 1:
                raise ValueError("invalid original pressure quadrature node")
            # Keys are the original binary64 coefficients, not rounded bins.
            groups.setdefault(theta, []).append(log_weight)
            original_logs.append(log_weight)
    if not original_logs:
        raise ValueError("empty original pressure quadrature")
    theta_values = np.asarray(sorted(groups, reverse=True), dtype=dtype)
    group_logs = np.asarray([_logsum(groups[t], scalar) for t in sorted(groups, reverse=True)], dtype=dtype)
    with np.errstate(under="ignore", over="ignore"):
        weights = np.exp(group_logs)
        raw_weights = np.exp(np.asarray(original_logs, dtype=dtype))
    if not np.all(np.isfinite(weights)):
        raise FloatingPointError("pressure quadrature weights overflow the evaluation dtype")
    vanished = weights == 0
    log_omitted_weight = _logsum(group_logs[vanished], scalar) if np.any(vanished) else None
    min_subnormal = np.nextafter(scalar(0), scalar(1), dtype=dtype)
    # Shape lies in [1/4,1] on [-1,1], so a subnormal group can also
    # underflow after multiplying its still-positive eta-dependent shape.
    at_risk = (weights != 0) & (weights < scalar(8)*min_subnormal)
    log_at_risk_weight = _logsum(group_logs[at_risk], scalar) if np.any(at_risk) else None

    def evaluate(eta, derivative):
        original = np.asarray(eta)
        if original.dtype.kind == "c":
            raise ValueError("eta must be real")
        eta = np.asarray(eta, dtype=dtype)
        if not np.all(np.isfinite(eta)) or np.any(np.abs(eta) > scalar(1)):
            raise ValueError("eta must be finite in [-1,1]")
        b = scalar(1)+eta*eta
        logarithm = np.log1p(eta*eta)
        total = np.zeros(eta.shape, dtype=dtype)
        # Fixed order, analytic expression shared by value and derivative.
        # All nonzero-weight groups participate, however small they are.
        with np.errstate(under="ignore"):
            for theta, weight in zip(theta_values, weights):
                if weight == 0:
                    continue  # accounted by an explicit positive-tail log bound
                if theta == 0:
                    shape = np.ones_like(eta)
                elif theta == 1:
                    shape = scalar(1)/(b*b)
                else:
                    shape = np.exp(-scalar(2)*theta*logarithm)
                if derivative:
                    total += scalar(2)*theta*weight*eta*shape/b
                else:
                    total -= scalar(".5")*weight*shape
        if not np.all(np.isfinite(total)):
            raise FloatingPointError("nonfinite pressure array evaluation")
        return total

    def value(eta):
        return evaluate(eta, False)

    def derivative(eta):
        return evaluate(eta, True)

    diagnostics = dict(
        method="exact_original_quadrature_grouped_by_identical_theta",
        normalization="Pi0/Pstar^2; caller must apply log_scale",
        log_scale=datum.log_scale,
        source_provenance=datum.provenance,
        quadrature_order=datum.quadrature_order,
        stage_count=len(stages), stage_inventory=stage_inventory,
        original_node_count=len(original_logs), grouped_theta_count=len(groups),
        nonconstant_theta_group_count=int(np.count_nonzero((theta_values > 0) & (theta_values < 1))),
        coefficient_precision="binary64 input log-weights and theta; NOT regenerated at evaluation precision",
        evaluation_dtype=dtype.name, evaluation_significand_bits=int(info.nmant+1),
        evaluation_epsilon=str(info.eps),
        raw_weight_underflow_count=int(np.count_nonzero(raw_weights == 0)),
        grouped_weight_underflow_count=int(np.count_nonzero(vanished)),
        potential_shape_underflow_group_count=int(np.count_nonzero(at_risk)),
        log_abs_value_omitted_upper_bound=None if log_omitted_weight is None else str(log_omitted_weight-np.log(scalar(2))),
        log_abs_derivative_omitted_upper_bound=None if log_omitted_weight is None else str(log_omitted_weight+np.log(scalar(2))),
        log_abs_shape_at_risk_upper_bound=None if log_at_risk_weight is None else str(log_at_risk_weight),
        # Bounds use |shape|<=1 and |dshape/deta|<=4 on the physical eta interval.
        positive_tail_bounds_are_log_arithmetic_estimates_not_interval_certificates=True,
        no_radial_or_theta_truncation=True,
        theorem_qualified=False,
        quadrature_accuracy_not_improved_by_wider_evaluation=True)
    return value, derivative, diagnostics
