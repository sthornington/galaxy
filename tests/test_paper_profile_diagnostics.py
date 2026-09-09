"""Manufactured algebra/stencil tests only; no actual-profile qualification."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

SPEC = importlib.util.spec_from_file_location("paper_profile_diagnostics", Path(__file__).resolve().parents[1] / "scripts/paper_profile_diagnostics.py")
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


def manufactured(X, eta):
    return diag.ProfileJet(F=1 + .2 * X + .1 * X * X + .3 * eta,
                           F_X=.2 + .2 * X, F_XX=.2, F_eta=.3,
                           U=(1 + .4 * X + .2 * X * X) * eta,
                           U_X=(.4 + .4 * X) * eta, U_XX=.4 * eta,
                           U_eta=1 + .4 * X + .2 * X * X,
                           Pi=(1 + eta) * X + .2 * eta * eta,
                           Pi_X=1 + eta, Pi_eta=X + .4 * eta,
                           avg_U=(1 + .2 * X + X * X / 15) * eta,
                           avg_U_eta=1 + .2 * X + X * X / 15)


class DiagnosticsTests(unittest.TestCase):
    def test_residuals_match_original_divided_form_where_F_is_nonzero(self):
        for X, eta in ((0, 0), (.3, -.6), (1.1, .4)):
            h = .003
            j = manufactured(X, eta)
            result = diag.diagnose(X, eta, h, j)
            d, L, A, D = 1 - eta ** 2, 1 - 2 * h * eta ** 2, .5 + h, .5 - h
            W = 1 - 2 * D * eta * j.avg_U - d * j.avg_U_eta
            Hc = D * eta + d * j.U
            Sq = -W * (1 + X * j.F_X / j.F) - h * (1 - 2 * eta * j.U) - Hc * j.F_eta / j.F
            Sn = (-W * X * j.U_X - A * (1 - 2 * eta * j.U) * j.U - Hc * j.U_eta
                  - d * j.Pi_eta + 4 * A * eta * j.Pi + 2 * eta * X * j.Pi_X)
            self.assertAlmostEqual(result["angular_leading"]["residual"], -2 * L * (X * j.F_XX + 2 * j.F_X) - Sq * j.F)
            self.assertAlmostEqual(result["axial_leading"]["residual"], -2 * L * (X * j.U_XX + j.U_X) - Sn)
            self.assertAlmostEqual(result["pressure"]["residual"], j.Pi_X - j.F ** 2)
            self.assertIsNone(result["divergence"])
            self.assertFalse(result["full_ns_evaluated"])

    def test_zero_and_tiny_F_do_not_divide_or_hide_absolute_defects(self):
        for F in (0, 1e-300):
            j = diag.ProfileJet(F, 1, .2, .3, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            result = diag.diagnose(0, 0, .003, j)
            self.assertAlmostEqual(result["angular_leading"]["residual"], -4)
            self.assertAlmostEqual(result["angular_leading"]["relative"], 1)
            self.assertEqual(result["pressure"]["absolute"], 0)
        self.assertEqual(diag.residual({"a": 0, "b": 0})["relative"], 0)
        r = diag.residual({"a": 100, "b": -99})
        self.assertEqual(r["absolute"], 1)
        self.assertEqual(r["relative"], 1 / 199)

    def test_independent_supplied_radial_derivative_is_required_for_divergence(self):
        X, eta, h = .31, -.2, .003
        def v0(x):
            return diag.diagnose(x, eta, h, manufactured(x, eta))["v0_from_incompressibility"]
        step = 1e-5
        derivative = (v0(X + step) - v0(X - step)) / (2 * step)
        result = diag.diagnose(X, eta, h, manufactured(X, eta), radial_jet=(v0(X), derivative))
        self.assertLess(result["divergence"]["absolute"], 1e-10)
        bad = diag.diagnose(X, eta, h, manufactured(X, eta), radial_jet=(v0(X), derivative + 1))
        self.assertAlmostEqual(bad["divergence"]["residual"], X)

    def test_independent_offgrid_table_jets_and_radial_integrals(self):
        xs, es = [i / 8 for i in range(17)], [-.8 + i / 10 for i in range(17)]
        fields = {name: [[getattr(manufactured(x, e), name) for e in es] for x in xs] for name in ("F", "U", "Pi")}
        table = diag.ProfileTable(xs, es, fields)
        X, eta = .431, .137
        actual = table.jet(X, eta, .001, .001, panels=32)
        expected = manufactured(X, eta)
        for name in vars(expected):
            self.assertAlmostEqual(getattr(actual, name), getattr(expected, name), delta=2e-8, msg=name)
        with self.assertRaises(ValueError):
            table.jet(0, eta, .001, .001)
        with self.assertRaises(ValueError):
            table.sample("F", 3, eta)

    def test_table_refinement_is_separate_from_sampling_resolution(self):
        errors = []
        for count in (9, 33):
            xs = [2 * i / (count - 1) for i in range(count)]
            es = [-.8 + 1.6 * i / (count - 1) for i in range(count)]
            fn = lambda x, e: math.exp(.2 * x + .3 * e)
            table = diag.ProfileTable(xs, es, {name: [[fn(x, e) for e in es] for x in xs] for name in ("F", "U", "Pi")})
            j = table.jet(.437, .123, .0002, .0002, panels=64)
            errors.append(abs(j.F_XX - .04 * fn(.437, .123)))
        self.assertLess(errors[1], errors[0] / 5)

    def test_full_cartesian_residual_includes_axial_viscosity(self):
        field = lambda x, y, z, tau: ((tau * x, -tau * y, z * z), x * x + .3 * z * z)
        x, y, z, tau, nu = .2, -.3, .4, .7, .8
        result = diag.full_ns_residual(field, (x, y, z), tau, .001, .001, nu)
        expected = ((tau * tau + 1) * x, (tau * tau + 1) * y, 2 * z ** 3 - 2 * nu + .6 * z)
        self.assertTrue(result["full_ns_evaluated"])
        for k in range(3):
            self.assertAlmostEqual(result["momentum"][k]["residual"], expected[k], delta=1e-8)
        self.assertAlmostEqual(result["divergence"], 2 * z, delta=1e-10)
        self.assertAlmostEqual(result["momentum"][2]["terms"]["viscosity"], -2 * nu, delta=1e-8)

    def test_invalid_domain_and_nonfinite_results_fail_closed(self):
        j = manufactured(.2, .1)
        for values in ((-.1, 0, .003), (.1, 1.01, .003), (.1, 0, .5)):
            with self.assertRaises(ValueError):
                diag.diagnose(*values, j)
        with self.assertRaises(ValueError):
            diag.residual({"overflow": math.inf})
        with self.assertRaises(ValueError):
            diag.diagnose(.2, .1, .003, j, d=.9)


if __name__ == "__main__":
    unittest.main()
