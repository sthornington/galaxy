"""Independent manufactured-profile checks, NOT paper/science acceptance.

The polynomial profiles below test coordinate algebra only. They are not the
paper's inner profile, stress-matching construction, or a Navier–Stokes solution.
"""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "paper_similarity", Path(__file__).resolve().parents[1] / "scripts/paper_similarity.py")
paper = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = paper
_SPEC.loader.exec_module(paper)


class SimilarityTests(unittest.TestCase):
    def test_inverse_both_axial_signs_and_axis(self):
        for h in (0.005, 0.1, 0.4):
            for tau in (1.0, 0.01, 1e-8):
                for z in (0.0, -0.2, 0.2, -2.0, 2.0):
                    c = paper.similarity(0.3, z, tau, h)
                    self.assertAlmostEqual(c.q - z * z * c.q ** (2 * h), tau,
                                           delta=3e-13 * c.q)
                    self.assertAlmostEqual(c.q ** c.D * c.eta, z, delta=2e-13)
                    self.assertAlmostEqual(c.q * c.d, tau, delta=3e-13 * tau)
                    self.assertAlmostEqual(2 * c.q * c.X, 0.3 ** 2, delta=2e-14)
                    self.assertGreater(c.L, 0)
                    if z == 0:
                        self.assertEqual(c.q, tau)
                        self.assertEqual((c.eta, c.d, c.L), (0.0, 1.0, 1.0))

    def test_tiny_positive_tau_and_rounded_eta_endpoints_preserve_interior_data(self):
        for z in (-1.0, 1.0):
            c = paper.similarity(0.0, z, 1e-250, 0.005)
            self.assertEqual(c.eta, z)
            self.assertGreater(c.d, 0)
            self.assertAlmostEqual(c.log_d, math.log(1e-250), delta=2e-13)
            self.assertAlmostEqual(c.L, 0.99)
            # Z_0(eta)=d/L must not become zero from 1-eta² cancellation.
            self.assertGreater(paper.axial_operator(c, 0, c.eta, 0, 1), 0)
        c = paper.similarity(1e-125, 0, 1e-250, 0.005)
        self.assertEqual(c.q, 1e-250)
        self.assertAlmostEqual(c.X, 0.5, delta=3e-14)
        # Squaring this radius first would underflow in FP64.
        c = paper.similarity(1e-200, 0, 1e-250, 0.005)
        self.assertAlmostEqual(c.X / 5e-151, 1, delta=8e-14)

    def test_log_bracket_handles_large_coordinates_and_rejects_unrepresentable_q(self):
        c = paper.similarity(1e200, 1e100, 1e200, 0.005)
        self.assertTrue(math.isfinite(c.q) and math.isfinite(c.X))
        self.assertAlmostEqual(c.tau / c.q + c.eta ** 2, 1, delta=2e-13)
        with self.assertRaises(OverflowError):
            paper.similarity(0, 1e200, 1, 0.005)

    def test_domain_checks_and_nonfinite_profile_values(self):
        for args in ((-1, 0, 1, .005), (0, 0, 0, .005), (0, 0, -1, .005),
                     (0, 0, 1, 0), (0, 0, 1, .5), (0, math.inf, 1, .005),
                     (0, 0, math.nan, .005)):
            with self.assertRaises(ValueError):
                paper.similarity(*args)
        c = paper.similarity(1, .2, .5, .005)
        with self.assertRaises(ValueError):
            paper.physical_profile(c, 1, lambda X, eta: math.nan)
        with self.assertRaises(ValueError):
            paper.radial_average(lambda X, eta: 1, 1, 0, panels=3)

    def test_time_and_axial_operators_against_independent_physical_finite_differences(self):
        f = lambda X, eta: 1 + X + .2 * X * X + eta * eta + X * eta
        fx = lambda X, eta: 1 + .4 * X + eta
        fe = lambda X, eta: 2 * eta + X
        for r in (0.0, .3, 1.0):
            for z in (-.4, 0.0, .4):
                for b in (-1.01, 0.0, .7):
                    tau, h, step = .6, .005, 2e-5
                    c = paper.similarity(r, z, tau, h)
                    dt, dz = paper.profile_derivatives(c, b, f, fx, fe)
                    value = lambda zz, tt: paper.physical_profile(paper.similarity(r, zz, tt, h), b, f)
                    # d/dt = -d/dtau. A fourth-order stencil is independent of (4.2).
                    dt_fd = (value(z, tau + 2 * step) - 8 * value(z, tau + step)
                             + 8 * value(z, tau - step) - value(z, tau - 2 * step)) / (12 * step)
                    dz_fd = (-value(z + 2 * step, tau) + 8 * value(z + step, tau)
                             - 8 * value(z - step, tau) + value(z - 2 * step, tau)) / (12 * step)
                    self.assertAlmostEqual(dt, dt_fd, delta=2e-9 * max(1, abs(dt)))
                    self.assertAlmostEqual(dz, dz_fd, delta=2e-9 * max(1, abs(dz)))

    def test_radial_average_and_pressure_balance_have_regular_axis_limits(self):
        U = lambda X, eta: 1 + eta + X * eta + X * X
        for X in (0.0, 1e-200, .2, 4):
            for eta in (-1.0, -.2, 0.0, 1.0):
                exact = 1 + eta + X * eta / 2 + X * X / 3
                self.assertAlmostEqual(paper.radial_average(U, X, eta, panels=16), exact, delta=2e-14)
        self.assertEqual(paper.centrifugal_pressure_gradient(0), 0)
        self.assertAlmostEqual(paper.centrifugal_pressure_gradient(.3), .09)

    def test_manufactured_integrated_U_gives_cartesian_divergence_free_field(self):
        h = .005
        U = lambda X, eta: (1 + X + X * X) * eta
        average = lambda X, eta: (1 + X / 2 + X * X / 3) * eta
        average_eta = lambda X, eta: 1 + X / 2 + X * X / 3

        def v0(X, eta):
            return (2 * eta * U(X, eta) - 2 * (.5 - h) * eta * average(X, eta)
                    - (1 - eta * eta) * average_eta(X, eta)) / (1 - 2 * h * eta * eta)

        # Pi_X=F² here; this does NOT impose the other momentum equations.
        profiles = paper.LeadingProfiles(F=lambda X, eta: .3,
                                        U=U, v0=v0, Pi=lambda X, eta: .09 * X)
        for point in ((0, 0, 0), (.2, -.1, .3), (-.3, .2, -.4)):
            step, divergence = 1e-5, 0.0
            for axis in range(3):
                plus, minus = list(point), list(point)
                plus[axis] += step
                minus[axis] -= step
                up = paper.leading_cartesian(*plus, .5, h, profiles)[0]
                um = paper.leading_cartesian(*minus, .5, h, profiles)[0]
                divergence += (up[axis] - um[axis]) / (2 * step)
            self.assertAlmostEqual(divergence, 0.0, delta=8e-9)
            c = paper.similarity(math.hypot(*point[:2]), point[2], .5, h)
            self.assertAlmostEqual(paper.radial_velocity_profile(
                c, U(c.X, c.eta), average(c.X, c.eta), average_eta(c.X, c.eta)), v0(c.X, c.eta))

    def test_axis_assembly_avoids_zero_times_overflow_and_has_no_default_profiles(self):
        zero = lambda X, eta: 0.0
        profiles = paper.LeadingProfiles(F=lambda X, eta: 1.0, U=zero, v0=zero, Pi=zero)
        self.assertEqual(paper.leading_cartesian(0, 0, 0, 1e-250, .005, profiles), ((0.0, 0.0, 0.0), 0.0))
        with self.assertRaises(TypeError):
            paper.leading_cartesian(0, 0, 0, 1, .005)

    def test_material_rhs_matches_physical_velocity_chain_rule(self):
        # Test-only polynomial U; no paper profile or material ODE is fabricated.
        h, tau = .02, .7
        F = lambda X, eta: .3 + .1 * X
        U = lambda X, eta: (1 + X) * eta
        avg = lambda X, eta: (1 + X / 2) * eta
        avge = lambda X, eta: 1 + X / 2
        v0 = lambda X, eta: (2 * eta * U(X, eta) - 2 * (.5 - h) * eta * avg(X, eta)
                            - (1 - eta * eta) * avge(X, eta)) / (1 - 2 * h * eta * eta)
        profiles = paper.LeadingProfiles(F, U, v0, lambda X, eta: 0.0)
        for point in ((.3, .2, .1), (.2, -.4, -.3)):
            c = paper.similarity(math.hypot(*point[:2]), point[2], tau, h)
            expected = paper.material_rhs(c, F(c.X, c.eta), U(c.X, c.eta),
                                          avg(c.X, c.eta), avge(c.X, c.eta))
            velocity = paper.leading_cartesian(*point, tau, h, profiles)[0]
            step = 1e-5
            samples = []
            for sign in (-1, 1):
                moved = [p + sign * step * tau * u for p, u in zip(point, velocity)]
                cc = paper.similarity(math.hypot(*moved[:2]), moved[2], tau * math.exp(-sign * step), h)
                samples.append((cc.X, cc.eta, math.atan2(moved[1], moved[0])))
            for k in range(3):
                measured = (samples[1][k] - samples[0][k]) / (2 * step)
                self.assertAlmostEqual(expected[k], measured, delta=2e-9)


if __name__ == "__main__":
    unittest.main()
