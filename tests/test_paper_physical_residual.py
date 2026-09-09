"""Manufactured precision/operator tests, never actual-profile qualification."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import paper_physical_residual as m

T = np.longdouble


@unittest.skipUnless(np.finfo(T).eps < T("1e-30"), "requires native binary128")
class PhysicalResidualTests(unittest.TestCase):
    def test_coordinate_inversion_axis_both_signs_and_tiny_tau(self):
        for z in (T(0), T(".1"), -T(".1")):
            for tau in (T(1), T("1e-250"), T("1e-4500")):
                c = m.coordinates(T("1e-10"), 0, z, tau, T(".005"))
                self.assertEqual(c["q"].dtype, np.dtype(T))
                self.assertLess(abs(tau/c["q"]+z*z/c["q"]**(1-2*c["h"])-1), T("2e-32"))
                self.assertLess(abs(c["X"]*2*c["q"]-T("1e-20")), T("1e-50"))
                self.assertEqual(np.sign(c["eta"]), np.sign(z))
                self.assertGreater(c["d"], 0)

    def test_all_directions_time_sign_pressure_and_anisotropic_viscosity(self):
        coefficients = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=T)
        temporal = np.array([2, -3, 5], dtype=T)
        pressure_gradient = np.array([7, 11, -13], dtype=T)
        def field(x, y, z, tau):
            p = np.array([x, y, z], dtype=T)
            return coefficients @ (p*p)+temporal*tau, pressure_gradient @ p
        point = np.array([T(".1"), T(".2"), T(".3")])
        result = m.full_ns_residual(field, point, 1, (T("1e-10"), T("2e-10"), T(".002")), T(".001"), viscosity=T(".7"))
        np.testing.assert_allclose(result["time"], -temporal, rtol=0, atol=T("1e-28"))
        np.testing.assert_allclose(result["pressure_gradient"], pressure_gradient, rtol=0, atol=T("1e-21"))
        np.testing.assert_allclose(result["viscosity"], -T("1.4")*coefficients.sum(axis=1), rtol=0, atol=T("1e-12"))
        u = field(*point, T(1))[0]
        expected_advection = (2*coefficients*point) @ u
        np.testing.assert_allclose(result["advection"], expected_advection, rtol=0, atol=T("1e-20"))
        self.assertEqual(result["momentum"].dtype, np.dtype(T))
        self.assertEqual(result["evaluations"], 33)

    def test_preserves_small_radial_curvature_lost_by_binary64(self):
        def field(x, y, z, tau):
            return np.array([0, 0, 1+x*x+2*y*y], dtype=T), T(0)
        result = m.full_ns_residual(field, (0, 0, T(".1")), 1,
                                    (T("1e-10"), T("1e-10"), T(".002")), T(".001"))
        self.assertLess(abs(result["viscosity"][2]+6), T("1e-12"))
        self.assertEqual(result["divergence"], 0)
        self.assertEqual(result["time"][2], 0)

    def test_eighth_order_refinement_for_smooth_field(self):
        def field(x, y, z, tau):
            return np.array([np.sin(x), 0, 0], dtype=T), T(0)
        errors = []
        for step in (T(".2"), T(".1")):
            result = m.full_ns_residual(field, (T(".3"), 0, 0), 1, (step, step, step), T(".01"))
            errors.append(abs(result["velocity_gradient"][0, 0]-np.cos(T(".3"))))
        self.assertGreater(errors[0]/errors[1], 200)

    def test_axis_adapter_regular_and_underflow_explicit(self):
        calls = []
        def evaluate(Y, eta):
            self.assertEqual(Y.dtype, np.dtype(T))
            calls.append(Y[0])
            X = Y[0]/T("1e18")
            values = dict(F=0, log_F=T("-3e20"), U=T(".4")+X,
                          Pi=0, avg_U=T(".4")+X/2, avg_U_eta=0)
            return {k: np.array([[v]], dtype=T) for k, v in values.items()}
        solution = SimpleNamespace(precision="longdouble", parameters=SimpleNamespace(h=T(".005"), Lambda=T("1e18")),
                    evaluate=evaluate, diagnostics={"numerical_flags": ["source_warning"]},
                    pressure=SimpleNamespace(provenance="Manufactured adapter only"))
        field = m.AxisField(solution)
        u, p = field(0, 0, T(".1"), 1)
        self.assertEqual(u[0], 0)
        self.assertEqual(u[1], 0)
        self.assertGreater(u[2], 0)
        report = m.full_ns_residual(field, (0, 0, T(".1")), 1,
                     (T("1e-10"), T("1e-10"), T(".002")), T(".001"))
        self.assertIn("F_underflow_in_source_arithmetic", report["numerical_flags"])
        self.assertIn("physical_quantity_underflow_binary128", report["numerical_flags"])
        self.assertEqual(report["provenance"]["source_diagnostics"], solution.diagnostics)
        self.assertFalse(report["full_corrected_ns"])
        self.assertLess(max(calls), T(".081"))

    def test_invalid_steps_nonfinite_and_wrong_solution_precision_rejected(self):
        field = lambda x, y, z, t: (np.zeros(3, dtype=T), T(0))
        for steps, dt in (((0, 1, 1), T(".01")), ((1, 1, 1), T(".25")), ((1, 1), T(".01"))):
            with self.assertRaises(ValueError):
                m.full_ns_residual(field, (0, 0, 0), 1, steps, dt)
        with self.assertRaises(ValueError):
            m.coordinates(0, 0, 0, 0, T(".005"))
        with self.assertRaises(ValueError):
            m.AxisField(SimpleNamespace(precision="float64"))


if __name__ == "__main__":
    unittest.main()
