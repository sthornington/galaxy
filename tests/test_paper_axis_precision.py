"""Independent primitive, derivative, precision, and representation checks."""
import importlib.util
from pathlib import Path
import sys
import unittest

import mpmath as mp

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "paper_axis_precision.py"
_SPEC = importlib.util.spec_from_file_location("paper_axis_precision", _PATH)
m = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = m
_SPEC.loader.exec_module(m)


class AxisPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = m.AxisPrecisionParameters("1e-8", ".05", ".004", "1e16", "1e16")
        cls.evaluator = m.AxisLogEvaluator(cls.params, dps=60)

    def test_zero_and_pole_residue_checks(self):
        self.assertEqual(self.evaluator.integral("0"), 0)
        self.assertLess(self.evaluator.pole_residual, mp.mpf("1e-55"))
        self.assertLess(self.evaluator.residue_sum_error, mp.mpf("1e-55"))

    def test_partial_fraction_derivative_matches_original(self):
        with mp.workdps(60):
            for x in ("-1", "-.2", "-.012", "-.011", "0", ".1", "1"):
                eta = mp.mpf(x)
                partial = mp.re(mp.fsum(c/(eta-r) for r, c in zip(
                    self.evaluator.poles, self.evaluator.residues)))
                self.assertLess(abs(partial-self.evaluator.zeta(eta)), mp.mpf("1e-50"))

    def test_independent_split_direct_quadrature(self):
        with mp.workdps(60):
            for x in ("-.2", "-.011", ".25"):
                exact = self.evaluator.integral(x)
                direct = self.evaluator.quadrature_integral(x)
                self.assertLess(abs(exact-direct), mp.mpf("1e-52"))

    def test_finite_difference_of_primitive(self):
        with mp.workdps(60):
            dx = mp.mpf("1e-18")
            for raw in ("-.2", "-.011", ".1"):
                x = mp.mpf(raw)
                fd = (self.evaluator.integral(x+dx)-self.evaluator.integral(x-dx))/(2*dx)
                self.assertLess(abs(fd-self.evaluator.zeta(x)), mp.mpf("1e-27"))

    def test_lambda_amplified_precision_convergence(self):
        high = m.AxisLogEvaluator(self.params, dps=90)
        with mp.workdps(100):
            for eta in ("-.011", "-.1", ".2"):
                self.assertLess(abs(high.log_phi_star(eta)-self.evaluator.log_phi_star(eta)), mp.mpf("1e-40"))

    def test_high_precision_log_does_not_hide_physical_underflow(self):
        report = self.evaluator.report(["-.011", "0", ".2"], quadrature=False)
        self.assertFalse(report["theorem_qualified"])
        self.assertTrue(all(row["binary64_F_underflows"] for row in report["samples"]))
        self.assertTrue(any(row["binary64_log_phi_spacing"] >= .5 for row in report["samples"]))
        self.assertLess(mp.mpf(report["samples"][0]["dps_refinement_log_phi_difference"]), mp.mpf("1e-40"))

    def test_decimal_input_contract(self):
        with self.assertRaises(TypeError):
            m.AxisLogEvaluator(m.AxisPrecisionParameters(1e-8, ".05", ".004", "1e16", "1e16"))
        with self.assertRaises(TypeError):
            self.evaluator.integral(.1)
        with self.assertRaises(ValueError):
            self.evaluator.integral("1.01")

    def test_batch_provider_preserves_decimal_precision_and_cache(self):
        samples = ["-.011000000000000000000000000000000001", "0", ".2"]
        a = self.evaluator.batch(samples)
        b = self.evaluator.batch(samples)
        self.assertEqual(a, b)
        self.assertEqual(len(self.evaluator._batch_cache), 3)
        self.assertFalse(a["metadata"]["binary64_conversion"])
        self.assertEqual(a["metadata"]["parameters"], m.asdict(self.params))
        with mp.workdps(100):
            for logphi, logf, error in zip(a["log_phi_star"], a["log_F_axis"], a["absolute_log_phi_error"]):
                self.assertLess(abs(mp.mpf(logphi)-mp.mpf(logf)-mp.mpf("1e16")), mp.mpf("1e-70"))
                self.assertLess(mp.mpf(error), mp.mpf("1e-40"))


if __name__ == "__main__":
    unittest.main()
