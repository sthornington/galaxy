"""Array adapter conformance, smoothness and nonconstant-shape controls."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"scripts"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


paper = load("paper_pressure_datum")
array = load("paper_pressure_array")


class FakeDatum:
    """Deliberately non-paper quadratures exposing forbidden approximations."""
    quadrature_order = 8
    log_scale = 0
    provenance = {"fixture": "synthetic adversarial quadrature", "theorem_qualified": False}

    def __init__(self, nodes):
        self.nodes = nodes

    def _scheme(self, order):
        return [{"name": "synthetic", "nodes": self.nodes}], {}


class PressureArrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datum = paper.PressureDatum(paper.PressureParameters(1, 15, .01, 1e-8, 64, .01), 48)

    def test_same_entire_fourteen_stage_quadrature(self):
        value, derivative, audit = array.pressure_callbacks(self.datum)
        eta = np.array([-.97, -.41, -.001, 0, .17, .81, 1], dtype=np.longdouble)
        expected = np.array([self.datum.value(float(e)) for e in eta])
        de = np.array([self.datum.derivative(float(e)) for e in eta])
        np.testing.assert_allclose(value(eta), expected, rtol=2e-15, atol=2e-15)
        np.testing.assert_allclose(derivative(eta), de, rtol=2e-15, atol=2e-15)
        self.assertEqual(audit["stage_count"], 14)
        self.assertGreater(audit["nonconstant_theta_group_count"], 0)
        self.assertLess(audit["grouped_theta_count"], audit["original_node_count"])
        self.assertEqual(audit["log_scale"], 30)
        self.assertTrue(audit["quadrature_accuracy_not_improved_by_wider_evaluation"])

    def test_dtype_shape_scalar_and_even_odd_parity(self):
        for dtype in (np.float64, np.longdouble):
            value, derivative, _ = array.pressure_callbacks(self.datum, dtype=dtype)
            eta = np.array([[.1, .3], [.5, .9]], dtype=dtype)
            self.assertEqual(value(eta).dtype, np.dtype(dtype))
            self.assertEqual(derivative(eta).shape, eta.shape)
            self.assertEqual(value(dtype(.2)).shape, ())
            np.testing.assert_array_equal(value(-eta), value(eta))
            np.testing.assert_array_equal(derivative(-eta), -derivative(eta))
            self.assertEqual(derivative(dtype(0)), 0)

    def test_longdouble_sub_binary64_motion_not_discarded(self):
        if np.finfo(np.longdouble).nmant < 100:
            self.skipTest("this cancellation-sensitive control requires binary128")
        value, derivative, _ = array.pressure_callbacks(self.datum)
        x = np.longdouble(".3")
        dx = np.longdouble("1e-18")
        # Both x±dx collapse to the same binary64 argument on this binary128 host.
        self.assertEqual(float(x+dx), float(x-dx))
        observed = (value(x+dx)-value(x-dx))/(2*dx)
        np.testing.assert_allclose(observed, derivative(x), rtol=2e-15, atol=2e-15)
        self.assertNotEqual(value(x+dx), value(x-dx))

    def test_independent_five_point_derivative(self):
        value, derivative, _ = array.pressure_callbacks(self.datum)
        eta = np.array([-.8, -.2, 0, .4, .85], dtype=np.longdouble)
        dx = np.longdouble(".00002")
        fd = (value(eta-2*dx)-8*value(eta-dx)+8*value(eta+dx)-value(eta+2*dx))/(12*dx)
        np.testing.assert_allclose(fd, derivative(eta), rtol=2e-16, atol=2e-16)

    def test_adversarial_nonconstant_theta_cannot_be_replaced_by_f_squared(self):
        datum = FakeDatum([(0., 1.), (np.log(3.), .25), (np.log(2.), 0.)])
        value, derivative, audit = array.pressure_callbacks(datum)
        x = np.array([0, .3, .8, 1], dtype=np.longdouble)
        b = 1+x*x
        exact = -np.longdouble(".5")*(b**-2+np.exp(np.longdouble(np.log(3.)))*b**-np.longdouble(".5")+
                                      np.exp(np.longdouble(np.log(2.))))
        np.testing.assert_allclose(value(x), exact, rtol=2e-32, atol=2e-32)
        self.assertGreater(float(np.max(abs(value(x)-value(0)/b**2))), .5)
        self.assertGreater(float(derivative(np.longdouble(.5))), 0)
        self.assertEqual(audit["nonconstant_theta_group_count"], 1)

    def test_longdouble_retains_weights_that_scalar_exp_underflows(self):
        if np.finfo(np.longdouble).tiny >= np.finfo(np.float64).tiny:
            self.skipTest("platform longdouble has no wider exponent range")
        value, _, audit = array.pressure_callbacks(FakeDatum([(-1000., .4)]))
        self.assertLess(value(np.longdouble(.2)), 0)
        self.assertEqual(audit["grouped_weight_underflow_count"], 0)

    def test_true_underflow_retains_log_bound(self):
        value, derivative, audit = array.pressure_callbacks(FakeDatum([(-1e6, .4), (-1e6, 0.)]))
        self.assertEqual(value(.3), 0)
        self.assertEqual(derivative(.3), 0)
        self.assertEqual(audit["grouped_weight_underflow_count"], 2)
        self.assertAlmostEqual(float(audit["log_abs_value_omitted_upper_bound"]), -1e6, delta=1e-8)
        self.assertTrue(audit["no_radial_or_theta_truncation"])

    def test_invalid_eta_dtype_or_nodes_rejected(self):
        value, _, _ = array.pressure_callbacks(self.datum)
        for x in (np.nan, np.inf, 1.01, 1j):
            with self.assertRaises(ValueError):
                value(x)
        with self.assertRaises(ValueError):
            array.pressure_callbacks(self.datum, dtype=np.int64)
        with self.assertRaises(ValueError):
            array.pressure_callbacks(FakeDatum([(0, 1.1)]))


if __name__ == "__main__":
    unittest.main()
