"""Synthetic numerical fixtures only; none is a paper-qualified datum/witness."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import j1

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "paper_axis_profile.py"
_SPEC = importlib.util.spec_from_file_location("paper_axis_profile", _PATH)
m = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = m
_SPEC.loader.exec_module(m)


def synthetic_pressure():
    return m.PressureDatum(lambda e: -10+e**2, lambda e: 2*e,
                           "SYNTHETIC polynomial unit-test datum; not Appendix A")


class AxisProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = m.AxisParameters(.005, .03, 1., 100., 5.)
        cls.pressure = synthetic_pressure()
        cls.solution = m.solve_axis(cls.params, cls.pressure, eta_degree=256, radial_degree=24)

    def test_fft_derivative_and_interpolation(self):
        eta, D = m.chebyshev_grid(64)
        f = eta**7-2*eta**3+4
        expected = 7*eta**6-6*eta**2
        np.testing.assert_allclose(m._differentiate_lobatto(f), expected, atol=2e-11)
        np.testing.assert_allclose(D@f, expected, atol=2e-11)
        query = np.linspace(-.98, .98, 31)
        np.testing.assert_allclose(m._interpolate(f[None, :], query)[0], query**7-2*query**3+4, atol=1e-13)

    def test_first_coefficients_independent_axis_equations(self):
        s, p = self.solution, self.params
        e = s.eta
        A, D = .5+p.h, .5-p.h
        d, L = 1-e*e, 1-2*p.h*e*e
        U = 4*e+p.j0
        H, W = D*e+d*U, 1-4*d-2*D*e*U
        chi = H*H/(H*H+p.sigma*p.sigma)
        Z = -A*(1-2*e*U)*U-4*H-d*(2*e)+4*A*e*(-10+e*e)
        expected_phi1 = (-chi+(W+p.h*(1-2*e*U))/(p.Lambda*L))/4
        np.testing.assert_allclose(s.phi_coefficients[1], expected_phi1, atol=1e-15)
        np.testing.assert_allclose(s.u_coefficients[1], -Z/(2*L), atol=1e-14)

    def test_not_bessel_comparison_substitution(self):
        f = self.solution.evaluate([4.1], [.2, .5])
        a = m._axis_data(self.params, self.pressure, f["eta"])
        z = 4.1*a["chi"]
        comparison = 2*j1(np.sqrt(2*z))/np.sqrt(2*z)
        self.assertGreater(np.max(abs(f["Phi"][0]-comparison)), 1e-3)
        linear_u = -4.1*a["Zstar"]/(2*a["L"])
        self.assertGreater(np.max(abs(f["u"][0]-linear_u)), 1e-3)

    def test_pressure_feedback_enters_second_coefficient(self):
        p1 = m.AxisParameters(.005, .03, 1., 100., 1.)
        p2 = m.AxisParameters(.005, .03, 1., 100., 2.)
        s1 = m.solve_axis(p1, self.pressure, eta_degree=128, radial_degree=8, y_max=.2)
        s2 = m.solve_axis(p2, self.pressure, eta_degree=128, radial_degree=8, y_max=.2)
        a1, a2 = [m._axis_data(p, self.pressure, s1.eta) for p in (p1, p2)]
        xi = p1.Lambda*a1["zeta"]
        expected = ((a1["g"]**2-a2["g"]**2)*(2*a1["d"]*xi-(4*a1["A"]+2)*s1.eta)
                    /(8*a1["L"]*p1.Lambda))
        np.testing.assert_allclose(s1.u_coefficients[2]-s2.u_coefficients[2], expected, atol=2e-16)
        self.assertGreater(np.max(abs(expected)), 1e-5)

    def test_axis_values_and_pressure_radial_derivative(self):
        eta = np.array([-.31, .27])
        f = self.solution.evaluate([0], eta)
        np.testing.assert_allclose(f["Phi"], 1, atol=0)
        np.testing.assert_allclose(f["U"][0], 4*eta+self.params.j0, atol=1e-15)
        np.testing.assert_allclose(f["Pi"][0], -10+eta**2, atol=1e-15)
        # Finite difference independently checks the returned pressure integral.
        p = m.AxisParameters(.005, .03, 1., 100., 1.)
        s = m.solve_axis(p, self.pressure, eta_degree=256, radial_degree=20, y_max=.8)
        y, dy = .4, .002
        f = s.evaluate([y-dy, y, y+dy], [-.01, .01])
        fd = (f["Pi"][2]-f["Pi"][0])/(2*dy/p.Lambda)
        np.testing.assert_allclose(fd, f["F"][1]**2, rtol=3e-7, atol=1e-10)

    def test_true_off_grid_residual_and_refinement(self):
        c = m.solve_axis(self.params, self.pressure, eta_degree=128, radial_degree=16)
        report = m.convergence_report(c, self.solution)
        self.assertTrue(report["numerical_convergence_pass"], report)
        self.assertFalse(report["theorem_qualified"])
        residual = self.solution.residuals(eta=np.linspace(-.997, .997, 91))
        self.assertLess(residual["angular_max_relative"], 1e-10)
        self.assertLess(residual["axial_max_relative"], 1e-10)

    def test_underresolution_is_not_hidden_by_collocation_residual(self):
        s = m.solve_axis(self.params, self.pressure, eta_degree=32, radial_degree=16)
        self.assertIn("unresolved_series_tail", s.diagnostics["numerical_flags"])
        self.assertGreater(s.diagnostics["off_grid_residuals"]["angular_max_relative"], 1e-4)

    def test_explicit_underflow_preserves_log_information(self):
        p = m.AxisParameters(.005, .03, 1., 100., 1000.)
        s = m.solve_axis(p, self.pressure, eta_degree=128, radial_degree=16)
        self.assertIn("pressure_coupling_underflow", s.diagnostics["numerical_flags"])
        f = s.evaluate([0, .3], [.1, .2])
        self.assertTrue(np.all(np.isfinite(f["log_F"])))
        self.assertTrue(np.all(f["F"] == 0))

    def test_inconsistent_pressure_derivative_reported(self):
        datum = m.PressureDatum(lambda e: -10+e**2, lambda e: 0*e, "deliberately inconsistent test")
        s = m.solve_axis(self.params, datum, eta_degree=64, radial_degree=8, y_max=.2)
        self.assertIn("pressure_derivative_unresolved_or_inconsistent", s.diagnostics["numerical_flags"])

    def test_invalid_or_unrepresentable_inputs_fail(self):
        for p in (m.AxisParameters(float("nan"), .03, 1, 100, 5),
                  m.AxisParameters(.005, .03, 0, 100, 5)):
            with self.assertRaises(ValueError):
                m.solve_axis(p, self.pressure)
        huge = m.PressureDatum(lambda e: e*0-1, lambda e: e*0, "overflow test", 1000)
        with self.assertRaises(ValueError):
            m.solve_axis(self.params, huge)
        with self.assertRaises(ValueError):
            self.solution.evaluate([4.2], [0])

    def test_matrix_free_grid_supports_high_resolution(self):
        eta = m.chebyshev_grid(4096, with_matrix=False)
        np.testing.assert_allclose(m._differentiate_lobatto(eta**2), 2*eta, atol=1e-8)

    def test_mapped_coordinate_chain_rule(self):
        mapping = m.EtaMapping(-.011, .001)
        xi = m.chebyshev_grid(256, with_matrix=False)
        eta = mapping.forward(xi)
        np.testing.assert_allclose(mapping.inverse(eta), xi, atol=2e-15)
        np.testing.assert_allclose(m._differentiate_lobatto(eta**3, mapping.jacobian(xi)), 3*eta**2, atol=2e-10)
        query = np.linspace(-.99, .99, 57)
        np.testing.assert_allclose(m._interpolate((eta**3)[None, :], query, 1, mapping)[0], 3*query**2, atol=2e-11)

    def test_mapped_profiles_match_unmapped_solution(self):
        mapping = m.EtaMapping(-.007, .05)
        s = m.solve_axis(self.params, self.pressure, eta_degree=256, radial_degree=24, eta_mapping=mapping)
        eta = np.linspace(-.99, .99, 31)
        a, b = s.evaluate([0, .9, 3.1], eta), self.solution.evaluate([0, .9, 3.1], eta)
        for name in ("Phi", "U", "F", "Pi", "U_eta", "Phi_eta"):
            np.testing.assert_allclose(a[name], b[name], atol=2e-9, err_msg=name)

    def test_mapped_grid_resolves_narrow_actual_axis_shape(self):
        # Reduced Lambda tests spatial resolution without FP64 cancellation at
        # the large-Lambda stagnation point; this is not a qualified witness.
        p = m.AxisParameters(1e-8, .05, .004, 1e6, 1e6)
        e0 = m._critical_eta(p)
        mapping = m.EtaMapping(e0, p.sigma/4.5)
        s = m.solve_axis(p, self.pressure, eta_degree=256, radial_degree=16, eta_mapping=mapping)
        self.assertLess(s.diagnostics["off_grid_residuals"]["angular_max_relative"], 1e-7)
        self.assertNotIn("unresolved_series_tail", s.diagnostics["numerical_flags"])
        # Resolving eta cannot cure physical amplitude underflow.
        self.assertIn("F_axis_subnormal_or_underflow", s.diagnostics["numerical_flags"])


if __name__ == "__main__":
    unittest.main()
