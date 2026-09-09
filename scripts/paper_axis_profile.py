#!/usr/bin/env python3
"""Numerical Appendix-B inner profiles, NOT the paper's complete NS solution.

Equations: navier-stokes.pdf (SHA 0e779481...), B.12--B.15, pp.146--148.
Radial Taylor coefficients obey a triangular *nonlinear* recurrence; parameter
derivatives use Chebyshev--Lobatto collocation. No Bessel-profile substitution,
parameter fitting, exterior matching, or theorem qualification is performed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable
import warnings

import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial import polynomial as poly
from scipy.fft import dct, idct
from scipy.integrate import IntegrationWarning, quad


@dataclass(frozen=True)
class AxisParameters:
    h: float
    j0: float
    sigma: float
    Lambda: float
    logC: float

    def validate(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("all parameters must be explicitly finite")
        if not (0 < self.h <= .01 and 0 < self.j0 <= .05 and
                self.sigma > 0 and self.Lambda >= 1 and self.logC > 0):
            raise ValueError("require 0<h<=.01, 0<j0<=.05, sigma>0, Lambda>=1, logC>0")


@dataclass(frozen=True)
class PressureDatum:
    value: Callable
    derivative: Callable
    provenance: str
    log_scale: float = 0.0

    def samples(self, eta):
        if not self.provenance or not np.isfinite(self.log_scale):
            raise ValueError("pressure requires provenance and finite log_scale")
        dtype = np.asarray(eta).dtype
        if abs(self.log_scale) > np.log(np.finfo(dtype).max):
            raise ValueError("pressure scale is not representable in requested arithmetic; no rescaling is implicit")
        scale = np.exp(dtype.type(self.log_scale))
        values = [np.broadcast_to(np.asarray(f(eta), dtype=dtype), np.shape(eta)).copy() * scale
                  for f in (self.value, self.derivative)]
        if not all(np.all(np.isfinite(v)) for v in values):
            raise ValueError("pressure value/derivative is nonfinite in binary64")
        return values


def chebyshev_grid(degree, with_matrix=True, dtype=np.float64):
    if not isinstance(degree, int) or not 8 <= degree <= 16384:
        raise ValueError("eta_degree must be an integer in [8,16384]")
    eta = np.cos(np.arccos(dtype(-1)) * np.arange(degree + 1, dtype=dtype) / degree)
    if not with_matrix:
        return eta
    if degree > 1024:
        raise ValueError("dense diagnostic matrix is bounded to degree1024; solver uses FFT")
    weights = (-1.) ** np.arange(degree + 1)
    weights[[0, -1]] *= .5
    delta = eta[:, None] - eta[None, :]
    np.fill_diagonal(delta, 1.)
    derivative = (weights[None, :] / weights[:, None]) / delta
    np.fill_diagonal(derivative, 0.)
    np.fill_diagonal(derivative, -np.sum(derivative, axis=1))
    return eta, derivative


def _cheb_coefficients(values):
    coefficients = dct(values, type=1, axis=-1) / (values.shape[-1] - 1)
    coefficients[..., [0, -1]] *= .5
    return coefficients


@dataclass(frozen=True)
class EtaMapping:
    """Explicit sinh coordinate; resolves the narrow H*=0 transition.

    Spectral coefficients belong to xi, not physical eta. Every eta derivative
    includes the Jacobian; mapping does not alter the profile equations.
    """
    center: float
    width: float

    def __post_init__(self):
        if not np.isfinite(self.center) or not -1 < self.center < 1 or not np.isfinite(self.width) or self.width <= 0:
            raise ValueError("mapping requires -1<center<1 and positive finite width")

    @property
    def bounds(self):
        return np.arcsinh((-1-self.center)/self.width), np.arcsinh((1-self.center)/self.width)

    def forward(self, xi):
        lo, hi = self.bounds
        return np.clip(self.center+self.width*np.sinh((lo+hi)/2+(hi-lo)/2*xi), -1, 1)

    def inverse(self, eta):
        lo, hi = self.bounds
        return (2*np.arcsinh((np.asarray(eta)-self.center)/self.width)-lo-hi)/(hi-lo)

    def jacobian(self, xi):
        lo, hi = self.bounds
        return self.width*(hi-lo)/2*np.cosh((lo+hi)/2+(hi-lo)/2*xi)


def _interpolate(values, eta, derivative=0, mapping=None):
    c = _cheb_coefficients(values)
    query = eta if mapping is None else mapping.inverse(eta)
    if derivative:
        if mapping is not None and derivative != 1:
            raise ValueError("mapped interpolation supports only first eta derivative")
        c = cheb.chebder(c, m=derivative, axis=-1)
    result = cheb.chebval(query, c.T)
    if mapping is not None and derivative:
        result = result/mapping.jacobian(query)
    return result


def _differentiate_lobatto(values, jacobian=1.):
    """O(N log N) differentiation, without an N-by-N collocation matrix."""
    c = _cheb_coefficients(values)
    dc = np.zeros_like(c)
    dc[..., :-1] = cheb.chebder(c, axis=-1)
    dc[..., [0, -1]] *= 2
    return idct(dc*(values.shape[-1]-1), type=1, axis=-1)/jacobian


def _axis_data(parameters, pressure, eta, log_evaluator=None):
    p = parameters
    A, D = .5 + p.h, .5 - p.h
    d, L = 1 - eta**2, 1 - 2*p.h*eta**2
    Ustar = 4*eta + p.j0
    Hstar = D*eta + d*Ustar
    Wstar = 1 - 4*d - 2*D*eta*Ustar
    chi = Hstar**2 / (Hstar**2 + p.sigma**2)
    zeta = -L*Hstar / (Hstar**2 + p.sigma**2)
    Pi0, Pi0_eta = pressure.samples(eta)
    Zstar = -A*(1 - 2*eta*Ustar)*Ustar - 4*Hstar - d*Pi0_eta + 4*A*eta*Pi0

    def scalar_zeta(x):
        H = D*x + (1-x*x)*(4*x+p.j0)
        return -(1-2*p.h*x*x)*H/(H*H+p.sigma*p.sigma)

    if log_evaluator is None:
        log_phi, errors = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            for x in eta:
                val, err = quad(scalar_zeta, 0., float(x), epsabs=2e-12,
                                epsrel=2e-12, limit=400)
                log_phi.append(p.Lambda * val)
                errors.append(p.Lambda * err)
        log_phi = np.asarray(log_phi, dtype=eta.dtype)
        log_g = log_phi - p.logC
    else:
        raw = log_evaluator.batch([np.format_float_scientific(x, precision=40, unique=False) for x in eta])
        log_phi = np.array(raw["log_phi_star"], dtype=eta.dtype)
        log_g = np.array(raw["log_F_axis"], dtype=eta.dtype)
        errors = np.array(raw["absolute_log_phi_error"], dtype=eta.dtype) + np.maximum(abs(np.spacing(log_phi)), abs(np.spacing(log_g)))
    if np.max(log_g) > np.log(np.finfo(eta.dtype).max) / 2:
        raise ValueError("g squared overflows the requested arithmetic")
    with np.errstate(under="ignore"):
        g = np.exp(log_g)
    return dict(A=A, D=D, d=d, L=L, Ustar=Ustar, Hstar=Hstar,
                Wstar=Wstar, chi=chi, zeta=zeta, Pi0=Pi0, Pi0_eta=Pi0_eta,
                Zstar=Zstar, log_phi_star=log_phi, log_g=log_g, g=g,
                log_phi_quadrature_error=np.asarray(errors))


def _critical_eta(parameters):
    p = parameters
    # Preserve native precision; a binary64 brentq root can miss a narrow peak.
    dtype = type(p.h) if isinstance(p.h, np.floating) else np.float64
    e = -dtype(p.j0)/(dtype("4.5")-p.h)
    for _ in range(32):
        H = ((-4*e-p.j0)*e+(dtype("4.5")-p.h))*e+p.j0
        derivative = -12*e*e-2*p.j0*e+dtype("4.5")-p.h
        next_e = e-H/derivative
        if next_e == e:
            return e
        e = next_e
    raise ArithmeticError("critical eta Newton iteration did not stabilize")


def _product_coefficient(a, b, n):
    return np.sum(a[:n+1] * b[n::-1], axis=0)


@dataclass
class AxisSolution:
    parameters: AxisParameters
    pressure: PressureDatum
    eta: np.ndarray
    phi_coefficients: np.ndarray
    u_coefficients: np.ndarray
    y_max: float
    diagnostics: dict
    eta_mapping: EtaMapping | None = None
    precision: str = "float64"
    log_evaluator: object = None

    def evaluate(self, Y, eta=None):
        """Cartesian-product samples, shape (len(Y),len(eta)); X=Y/Lambda.

        F=phi/C is returned instead of overflowing phi. log_F remains available
        when F underflows. Pi is integrated from the actual polynomial Phi²,
        including all terms, not a separately truncated pressure approximation.
        """
        dtype = np.float64 if self.precision == "float64" else np.longdouble
        Y = np.atleast_1d(np.asarray(Y, dtype=dtype))
        eta = self.eta if eta is None else np.atleast_1d(np.asarray(eta, dtype=dtype))
        if (not np.all(np.isfinite(Y)) or not np.all(np.isfinite(eta)) or
                np.any(Y < 0) or np.any(Y > self.y_max) or np.any(abs(eta) > 1)):
            raise ValueError("evaluation must stay in 0<=Y<=y_max, -1<=eta<=1")
        p = self.parameters
        a = _axis_data(p, self.pressure, eta, self.log_evaluator)
        if np.array_equal(eta, self.eta):
            fc, uc = self.phi_coefficients, self.u_coefficients
            jac = 1. if self.eta_mapping is None else self.eta_mapping.jacobian(chebyshev_grid(len(eta)-1, with_matrix=False, dtype=dtype))
            fe = _differentiate_lobatto(fc, jac)
            ue = _differentiate_lobatto(uc, jac)
        else:
            fc = _interpolate(self.phi_coefficients, eta, mapping=self.eta_mapping)
            uc = _interpolate(self.u_coefficients, eta, mapping=self.eta_mapping)
            fe = _interpolate(self.phi_coefficients, eta, 1, self.eta_mapping)
            ue = _interpolate(self.u_coefficients, eta, 1, self.eta_mapping)

        def ev(c, derivative=0):
            return poly.polyval(Y, poly.polyder(c, derivative, axis=0)).T

        Phi, Phi_Y, Phi_YY, Phi_eta = ev(fc), ev(fc, 1), ev(fc, 2), ev(fe)
        u, u_Y, u_YY, u_eta = ev(uc), ev(uc, 1), ev(uc, 2), ev(ue)
        # Exact polynomial product/integral at these eta samples.
        square = np.zeros((2*len(fc)-1, len(eta)), dtype=dtype)
        square_eta = np.zeros_like(square)
        for i in range(len(fc)):
            square[i:i+len(fc)] += fc[i] * fc
            square_eta[i:i+len(fc)] += fe[i]*fc + fc[i]*fe
        integral = ev(poly.polyint(square, axis=0))
        integral_eta = ev(poly.polyint(square_eta, axis=0))
        g, xi = a["g"], p.Lambda*a["zeta"]
        pressure_increment = g*g*integral/p.Lambda
        avg_u = ev(uc / np.arange(1, len(uc)+1)[:, None])
        avg_u_eta = ev(ue / np.arange(1, len(ue)+1)[:, None])
        with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
            log_F = a["log_g"] + np.log(Phi)
            F = g*Phi
        fields = dict(Y=Y, X=Y/p.Lambda, eta=eta, Phi=Phi, u=u,
                      Phi_Y=Phi_Y, Phi_YY=Phi_YY, Phi_eta=Phi_eta,
                      log_phi_star=a["log_phi_star"], log_F=log_F,
                      F=F, F_X=p.Lambda*g*Phi_Y,
                      F_XX=p.Lambda**2*g*Phi_YY,
                      F_eta=g*(Phi_eta+xi*Phi),
                      U=a["Ustar"]+u/p.Lambda, U_X=u_Y,
                      U_XX=p.Lambda*u_YY, U_eta=4+u_eta/p.Lambda,
                      Pi=a["Pi0"]+pressure_increment, Pi_X=F*F,
                      Pi_eta=a["Pi0_eta"]+g*g*(integral_eta+2*xi*integral)/p.Lambda,
                      avg_U=a["Ustar"]+avg_u/p.Lambda,
                      avg_U_eta=4+avg_u_eta/p.Lambda)
        fields["V0"] = fields["X"][:, None]/a["L"] * (
            2*eta*fields["U"]-2*a["D"]*eta*fields["avg_U"]-a["d"]*fields["avg_U_eta"])
        fields["E"] = np.sqrt(2*fields["X"][:, None])*F
        return fields

    def residuals(self, Y=None, eta=None):
        """Original B.15 residuals; angular equation divided by phi safely.

        Relative values use sum of individual term magnitudes, with floor one.
        They are equation residuals, not a full Navier--Stokes residual claim.
        """
        if Y is None:
            Y = np.linspace(0, self.y_max, 65)
        f = self.evaluate(Y, eta)
        a = _axis_data(self.parameters, self.pressure, f["eta"], self.log_evaluator)
        p, X, e = self.parameters, f["X"][:, None], f["eta"]
        W = 1-2*a["D"]*e*f["avg_U"]-a["d"]*f["avg_U_eta"]
        Hc = a["D"]*e+a["d"]*f["U"]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_phi_eta = p.Lambda*a["zeta"]+f["Phi_eta"]/f["Phi"]
            angular = [
                -2*a["L"]*p.Lambda*(f["Y"][:, None]*f["Phi_YY"]+2*f["Phi_Y"])/f["Phi"],
                W*(1+f["Y"][:, None]*f["Phi_Y"]/f["Phi"]),
                p.h*(1-2*e*f["U"]), Hc*log_phi_eta]
        axial = [-2*a["L"]*(X*f["U_XX"]+f["U_X"]),
                 W*X*f["U_X"], a["A"]*(1-2*e*f["U"])*f["U"],
                 Hc*f["U_eta"], a["d"]*f["Pi_eta"],
                 -4*a["A"]*e*f["Pi"], -2*e*X*f["Pi_X"]]
        result = {}
        for name, terms in (("angular", angular), ("axial", axial)):
            residual = sum(terms)
            scale = np.maximum(1., sum(abs(t) for t in terms))
            result[name+"_max_abs"] = float(np.max(abs(residual)))
            result[name+"_max_relative"] = float(np.max(abs(residual)/scale))
        result["pressure_max_abs"] = float(np.max(abs(f["Pi_X"]-f["F"]**2)))
        result["pressure_construction"] = "exact radial integral of computed polynomial Phi squared"
        return result


def solve_axis(parameters, pressure, *, eta_degree=64, radial_degree=24, y_max=4.1,
               eta_mapping=None, precision="float64", log_evaluator=None):
    """Compute true coupled Taylor recurrence for explicit, unqualified data."""
    parameters.validate()
    if precision not in ("float64", "longdouble"):
        raise ValueError("precision must be float64 or longdouble")
    dtype = np.float64 if precision == "float64" else np.longdouble
    parameters = AxisParameters(**{k: dtype(v) for k, v in asdict(parameters).items()})
    if log_evaluator is not None:
        if precision != "longdouble" or np.finfo(dtype).eps > 1e-30:
            raise ValueError("high-precision log amplitude requires native binary128 arithmetic")
        if any(dtype(getattr(log_evaluator.parameters, k)) != v for k, v in asdict(parameters).items()):
            raise ValueError("log evaluator and solver must have identical declared parameter rounding")
    if eta_mapping is not None:
        eta_mapping = EtaMapping(dtype(eta_mapping.center), dtype(eta_mapping.width))
    if not isinstance(radial_degree, int) or not 2 <= radial_degree <= 128:
        raise ValueError("radial_degree must be an integer in [2,128]")
    if not np.isfinite(y_max) or not 0 < y_max <= 4.1:
        raise ValueError("require 0<y_max<=4.1")
    xi = chebyshev_grid(eta_degree, with_matrix=False, dtype=dtype)
    eta = xi if eta_mapping is None else eta_mapping.forward(xi)
    if np.any(np.diff(eta) >= 0):
        raise ValueError("physical eta collocation nodes collapse at requested precision")
    jac = 1. if eta_mapping is None else eta_mapping.jacobian(xi)
    a = _axis_data(parameters, pressure, eta, log_evaluator)
    critical = _axis_data(parameters, pressure, np.array([_critical_eta(parameters)], dtype=dtype), log_evaluator)
    if critical["log_g"][0] > np.log(np.finfo(dtype).max)/2:
        raise ValueError("g squared overflows at the real-axis maximum between collocation nodes")
    p, nmax = parameters, radial_degree
    phi = np.zeros((nmax+1, len(eta)), dtype=dtype)
    u = np.zeros_like(phi)
    phi[0] = 1
    phi_eta, u_eta, W, Hc, U, pressure_c, pressure_eta = [np.zeros_like(phi) for _ in range(7)]
    for n in range(nmax):
        phi_eta[n] = _differentiate_lobatto(phi[n], jac)
        u_eta[n] = _differentiate_lobatto(u[n], jac)
        # Constants have an exact zero derivative, avoiding D-matrix roundoff.
        if n == 0:
            phi_eta[n] = 0
        W[n] = (-2*a["D"]*eta*u[n]-a["d"]*u_eta[n])/((n+1)*p.Lambda)
        Hc[n] = a["d"]*u[n]/p.Lambda
        U[n] = u[n]/p.Lambda
        if n == 0:
            W[n] += a["Wstar"]
            Hc[n] += a["Hstar"]
            U[n] += a["Ustar"]
        if n:
            sq = _product_coefficient(phi, phi, n-1)
            sq_eta = 2*_product_coefficient(phi, phi_eta, n-1)
            pressure_c[n] = a["g"]**2*sq/n
            pressure_eta[n] = a["g"]**2*(sq_eta+2*p.Lambda*a["zeta"]*sq)/n
        degrees = np.arange(n+1)[:, None]
        # Full B.15 remainders; all factors at degree n use known coefficients.
        bracket = W[:n+1]-2*p.h*eta*U[:n+1]+a["d"]*a["zeta"]*u[:n+1]
        bracket = bracket.copy()
        bracket[0] += p.h
        R1 = (_product_coefficient(bracket, phi, n)
              + _product_coefficient(W, degrees*phi[:n+1], n)
              + _product_coefficient(Hc, phi_eta, n))/a["L"]
        R2 = ((a["A"]*(1-4*eta*a["Ustar"])+4*a["d"])*u[n]
              - 2*a["A"]*eta/p.Lambda*_product_coefficient(u, u, n)
              + _product_coefficient(W, degrees*u[:n+1], n)
              + a["Hstar"]*u_eta[n]
              + a["d"]/p.Lambda*_product_coefficient(u, u_eta, n)
              - 4*a["A"]*eta*pressure_c[n]+a["d"]*pressure_eta[n]
              - 2*eta*n*pressure_c[n])/a["L"]
        phi[n+1] = (-a["chi"]*phi[n]+R1/p.Lambda)/(2*(n+1)*(n+2))
        u[n+1] = (R2/p.Lambda-(a["Zstar"]/a["L"] if n == 0 else 0))/(2*(n+1)**2)
        if not np.all(np.isfinite(phi[n+1])) or not np.all(np.isfinite(u[n+1])):
            raise FloatingPointError(f"Taylor recurrence became nonfinite at degree {n+1}")
    solution = AxisSolution(p, pressure, eta, phi, u, y_max, {}, eta_mapping, precision, log_evaluator)
    fields = solution.evaluate(np.linspace(0, y_max, 33))
    flags = []
    pressure_derivative_error = float(np.max(abs(_differentiate_lobatto(a["Pi0"], jac)-a["Pi0_eta"])) /
                                      max(1., np.max(abs(a["Pi0_eta"]))))
    if pressure_derivative_error > 1e-7:
        flags.append("pressure_derivative_unresolved_or_inconsistent")
    if np.any(a["log_g"] < np.log(np.finfo(dtype).tiny)):
        flags.append("F_axis_subnormal_or_underflow")
    if np.any(2*a["log_g"] < np.log(np.nextafter(dtype(0), dtype(1)))):
        flags.append("pressure_coupling_underflow")
    if max(np.max(a["log_g"]), critical["log_g"][0]) > 0:
        flags.append("real_axis_g_exceeds_one")
    if not np.all(np.isfinite(fields["Phi"])) or np.min(fields["Phi"]) <= 0:
        flags.append("nonpositive_or_nonfinite_Phi")
    if any(not np.all(np.isfinite(fields[k])) for k in
           ("F", "F_X", "F_XX", "F_eta", "U", "U_X", "U_XX", "U_eta", "Pi", "Pi_eta")):
        flags.append("nonfinite_reconstructed_fields")
    radial_tail = max(float(np.max(np.sum(abs(c[-min(4, len(c)):])*y_max**np.arange(max(0, len(c)-4), len(c))[:, None], axis=0)) /
                                  max(1., np.max(abs(poly.polyval(y_max, c))))) for c in (phi, u))
    eta_tail = max(float(np.max(np.sum(abs(_cheb_coefficients(fields[k]))[:, -max(4, eta_degree//8):], axis=1)) /
                               max(1., np.max(abs(fields[k])))) for k in ("Phi", "u"))
    zeta_c = _cheb_coefficients(a["zeta"])
    zeta_tail = float(np.sum(abs(zeta_c[-max(4, eta_degree//8):])) / max(1., np.max(abs(a["zeta"]))))
    if max(radial_tail, eta_tail, zeta_tail) > 1e-7:
        flags.append("unresolved_series_tail")
    quadrature_error = max(float(np.max(a["log_phi_quadrature_error"])),
                           float(critical["log_phi_quadrature_error"][0]))
    if quadrature_error > 1e-7:
        flags.append("log_amplitude_quadrature_unresolved")
    diagnostics = dict(theorem_qualified=False, full_navier_stokes_solution=False,
                       method="nonlinear_radial_taylor_chebyshev_eta",
                       arithmetic=precision, arithmetic_epsilon=float(np.finfo(dtype).eps),
                       binary64_export_F_underflows=bool(np.any(a["log_g"] < np.log(np.nextafter(0., 1.)))),
                       binary64_export_log_ulp_max=float(np.max(abs(np.spacing(np.asarray(a["log_g"], dtype=np.float64))))),
                       log_amplitude_method="adaptive_binary64_quadrature" if log_evaluator is None else "multiprecision_rational_antiderivative",
                       eta_mapping=None if eta_mapping is None else {k: str(v) for k, v in asdict(eta_mapping).items()},
                       pressure_provenance=pressure.provenance,
                       eta_degree=eta_degree, radial_degree=radial_degree,
                       radial_tail_relative=radial_tail, eta_tail_relative=eta_tail,
                       zeta_eta_tail_relative=zeta_tail, min_Phi=float(np.min(fields["Phi"])),
                       pressure_derivative_relative_mismatch=pressure_derivative_error,
                       log_phi_star_range=[float(np.min(a["log_phi_star"])), float(np.max(a["log_phi_star"]))],
                       log_g_range=[float(np.min(a["log_g"])), float(np.max(a["log_g"]))],
                       eta_log_phi_max=str(_critical_eta(p)),
                       log_phi_star_real_max=float(critical["log_phi_star"][0]),
                       max_log_phi_quadrature_error=quadrature_error,
                       log_phi_quadrature_error_tolerance=1e-7,
                       numerical_resolution_tolerance=1e-7,
                       numerical_flags=flags, convergence_checked=False)
    diagnostics.update(solution.residuals())
    # Off-node residuals also expose eta aliasing hidden by collocation.
    mid_eta = .5*(eta[:-1]+eta[1:])
    if len(mid_eta) > 256:
        mid_eta = mid_eta[np.linspace(0, len(mid_eta)-1, 256).astype(int)]
    e0 = _critical_eta(p)
    Hprime = (.5-p.h)+4*(1-e0*e0)-2*e0*(4*e0+p.j0)
    local_eta = e0+np.linspace(-8, 8, 65)*p.sigma/abs(Hprime)
    mid_eta = np.unique(np.r_[mid_eta, local_eta[(local_eta >= -1) & (local_eta <= 1)]])
    diagnostics["off_grid_residuals"] = solution.residuals(eta=mid_eta)
    if max(diagnostics["off_grid_residuals"][k] for k in
           ("angular_max_relative", "axial_max_relative")) > 1e-7:
        flags.append("off_grid_leading_residual_unresolved")
    solution.diagnostics = diagnostics
    return solution


def convergence_report(coarse, fine, tolerance=1e-7):
    """Same-input comparison at off-grid common points, not a proof certificate."""
    if coarse.parameters != fine.parameters or coarse.pressure is not fine.pressure or coarse.eta_mapping != fine.eta_mapping:
        raise ValueError("convergence comparison needs identical parameters and pressure object")
    Y = np.linspace(0, min(coarse.y_max, fine.y_max), 47)
    e0 = _critical_eta(fine.parameters)
    Hprime = (.5-fine.parameters.h)+4*(1-e0*e0)-2*e0*(4*e0+fine.parameters.j0)
    local = e0+np.linspace(-8, 8, 65)*fine.parameters.sigma/abs(Hprime)
    eta = np.unique(np.r_[np.linspace(-1, 1, 78), local[(local >= -1) & (local <= 1)]])
    c, f = coarse.evaluate(Y, eta), fine.evaluate(Y, eta)
    errors = {k: float(np.max(abs(c[k]-f[k]))/max(1., np.max(abs(f[k]))))
              for k in ("Phi", "u", "U", "Pi", "F", "Phi_eta", "U_X")}
    residual = fine.residuals(Y, eta)
    passed = (max(errors.values()) <= tolerance and not fine.diagnostics["numerical_flags"]
              and max(residual[k] for k in ("angular_max_relative", "axial_max_relative")) <= tolerance)
    return dict(convergence_checked=True, numerical_convergence_pass=bool(passed),
                theorem_qualified=False, tolerance=tolerance, relative_differences=errors,
                fine_common_grid_residuals=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="JSON {parameters:{h,j0,sigma,Lambda,logC}, pressure:{chebyshev_coefficients, provenance, optional derivative_coefficients/log_scale}}")
    parser.add_argument("--output", type=Path, required=True, help="JSON audit; matching .npz contains profiles")
    parser.add_argument("--eta-degree", type=int, default=64)
    parser.add_argument("--radial-degree", type=int, default=24)
    parser.add_argument("--y-max", type=float, default=4.1)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    inputs = json.loads(args.input.read_text())
    pc = inputs["pressure"]
    coefficients = np.asarray(pc["chebyshev_coefficients"], dtype=float)
    dc = np.asarray(pc.get("derivative_coefficients", cheb.chebder(coefficients)), dtype=float)
    pressure = PressureDatum(lambda e: cheb.chebval(e, coefficients),
                             lambda e: cheb.chebval(e, dc), pc["provenance"], pc.get("log_scale", 0.))
    parameters = AxisParameters(**inputs["parameters"])
    try:
        s = solve_axis(parameters, pressure, eta_degree=args.eta_degree,
                       radial_degree=args.radial_degree, y_max=args.y_max)
        report = dict(parameters=asdict(parameters), input=inputs, **s.diagnostics)
        if args.refine:
            fine = solve_axis(parameters, pressure, eta_degree=2*args.eta_degree,
                              radial_degree=args.radial_degree+8, y_max=args.y_max)
            report["convergence"] = convergence_report(s, fine)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output.with_suffix(".npz"), **s.evaluate(np.linspace(0, s.y_max, 81)),
                            phi_coefficients=s.phi_coefficients, u_coefficients=s.u_coefficients)
        # Nonfinite values are a failed result, never silently serialized as JSON NaN.
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(json.dumps(report, allow_nan=False))
        passed = not report["numerical_flags"] and (
            not args.refine or report["convergence"]["numerical_convergence_pass"])
        return 0 if passed else 2
    except (ValueError, FloatingPointError, IntegrationWarning, OverflowError) as exc:
        report = dict(theorem_qualified=False, numerical_failure=str(exc), input=inputs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(json.dumps(report))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
