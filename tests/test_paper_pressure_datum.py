"""Independent numerical checks of (A.21), NOT theorem/PDE acceptance."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "paper_pressure_datum", Path(__file__).resolve().parents[1] / "scripts/paper_pressure_datum.py")
paper = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = paper
_SPEC.loader.exec_module(paper)


def parameters(**updates):
    # Deliberately explicit experimental numbers, NOT chosen theorem witnesses.
    values = dict(md=1.0, log_pstar=15.0, lam=.01, h=1e-8, tf=16.0, co=.01)
    return paper.PressureParameters(**(values | updates))


def rk4(rhs, initial, left, right, count=2048):
    step = (right - left) / count
    value = initial
    for index in range(count):
        t = left + index * step
        a = rhs(t, value)
        b = rhs(t + step / 2, value + step * a / 2)
        c = rhs(t + step / 2, value + step * b / 2)
        d = rhs(t + step, value + step * c)
        value += step * (a + 2 * b + 2 * c + d) / 6
    return value


class PressureDatumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datum = paper.PressureDatum(parameters(), quadrature_order=48)

    def test_step_symmetry_and_quadrature_polynomial_moments(self):
        for x in (0, .01, .1, .25, .5, .8, .99, 1):
            self.assertAlmostEqual(paper.smooth_step(x) + paper.smooth_step(1 - x), 1, delta=2e-16)
        self.assertEqual(paper.smooth_step(.5), .5)
        self.assertEqual(paper.smooth_step_derivative(.5), 8)
        for power in range(16):
            expected = 0 if power % 2 else 2 / (power + 1)
            actual = paper.quadrature(lambda x: x**power, -1, 1, 16)
            self.assertAlmostEqual(actual, expected, delta=2e-15)
        self.assertAlmostEqual(paper.quadrature(paper.smooth_step_derivative, 0, 1, 96), 1, delta=2e-14)

    def test_inner_tail_exact_and_full_stage_inventory(self):
        result = self.datum.evaluate(.37)
        stages = result["stages"]
        self.assertEqual(len(stages), 14)
        self.assertAlmostEqual(stages[0]["normalized_derivatives"][0],
                               -2.5 / (1 + .37**2)**2, delta=1e-15)
        self.assertEqual(stages[5]["name"], "axial_pulse")
        self.assertEqual(stages[5]["log_radial_length"], 1300)
        self.assertEqual(stages[-1]["name"], "exterior_infinite_power_tail")
        self.assertIsNone(stages[-1]["log_radial_length"])
        self.assertTrue(result["schedule"]["no_radial_truncation"])
        self.assertAlmostEqual(sum(stage["normalized_derivatives"][0] for stage in stages),
                               result["normalized_pressure"], delta=2e-15)
        for stage in stages:
            self.assertLessEqual(stage["normalized_derivatives"][0], 0)
            self.assertTrue(math.isfinite(stage["log_abs_normalized_pressure"]))

    def test_evenness_strict_sign_and_A22_bound(self):
        for eta in (0, .05, .3, .7, 1):
            positive, negative = self.datum.evaluate(eta, 6), self.datum.evaluate(-eta, 6)
            self.assertLess(positive["normalized_pressure"], positive["normalized_inner_bound"])
            for order, (a, b) in enumerate(zip(positive["normalized_derivatives"], negative["normalized_derivatives"])):
                self.assertAlmostEqual(a, (-1)**order * b, delta=2e-13 * max(1, abs(a)))
            if eta:
                self.assertGreater(positive["normalized_derivatives"][1], 0)
            else:
                self.assertEqual(positive["normalized_derivatives"][1], 0)

    def test_analytic_eta_derivatives_against_independent_difference_checks(self):
        for eta in (-.8, -.2, 0, .4, .85):
            ds = 2e-4
            value = self.datum.value
            first = (value(eta - 2 * ds) - 8 * value(eta - ds)
                     + 8 * value(eta + ds) - value(eta + 2 * ds)) / (12 * ds)
            second = (-value(eta + 2 * ds) + 16 * value(eta + ds) - 30 * value(eta)
                      + 16 * value(eta - ds) - value(eta - 2 * ds)) / (12 * ds**2)
            self.assertAlmostEqual(first, self.datum.derivative(eta), delta=2e-10)
            self.assertAlmostEqual(second, self.datum.derivative(eta, 2), delta=2e-7)
        for theta in (0, .3, 1):
            x = .4
            values = paper._shape_derivatives(x, theta, 2)
            a = 2 * theta
            self.assertAlmostEqual(values[1], -2 * a * x * (1 + x*x)**(-a - 1), delta=2e-15)
            exact_second = (-2*a*(1+x*x) + 4*a*(a+1)*x*x) * (1+x*x)**(-a-2)
            self.assertAlmostEqual(values[2], exact_second, delta=2e-15)

    def test_normalization_does_not_form_Pstar_or_change_datum(self):
        huge = paper.PressureDatum(parameters(log_pstar=1e100))
        self.assertEqual(huge.value(.2), self.datum.value(.2))
        self.assertEqual(huge.log_scale, 2e100)
        result = huge.evaluate(.2)
        self.assertFalse(result["provenance"]["theorem_qualified"])
        self.assertTrue(result["explicit_parameter_checks"]["A6_Pstar_gt_exp_Td"])

    def test_parameter_hierarchy_is_reported_not_certified(self):
        weak = paper.PressureDatum(parameters(log_pstar=1, h=.001)).evaluate(.2)
        checks = weak["explicit_parameter_checks"]
        self.assertFalse(checks["A6_Pstar_gt_exp_Td"])
        self.assertFalse(checks["h_lt_exp_minus_Td"])
        self.assertFalse(checks["smallness_and_cone_conditions_certified"])
        strong = self.datum.evaluate(.2)
        self.assertTrue(strong["explicit_parameter_checks"]["A6_Pstar_gt_exp_Td"])
        self.assertTrue(strong["explicit_parameter_checks"]["h_lt_exp_minus_Td"])
        self.assertFalse(strong["provenance"]["theorem_qualified"])

    def test_known_interpolation_and_terminal_failures_are_explicit(self):
        weak = self.datum.evaluate(0)["direct_schedule_checks"]
        self.assertFalse(weak["interpolation_A10_midpoint_necessary_condition"])
        self.assertFalse(weak["interpolation_A10_bound_pass_numerical"])
        self.assertAlmostEqual(weak["interpolation_midpoint_excess_slope"], math.log(2) / 2)
        good = paper.PressureDatum(parameters(tf=64)).evaluate(0)["direct_schedule_checks"]
        self.assertTrue(good["interpolation_A10_bound_pass_numerical"])
        self.assertTrue(good["terminal_A12_bound_pass_numerical"])
        self.assertAlmostEqual(good["sigma_prime_max_numerical"], 8, delta=1e-13)
        self.assertFalse(good["rigorous_global_maximum_certificate"])
        bad_terminal = paper.PressureDatum(parameters(tf=64, co=.1)).evaluate(0)["direct_schedule_checks"]
        self.assertFalse(bad_terminal["terminal_A12_midpoint_necessary_condition"])
        self.assertFalse(bad_terminal["terminal_A12_bound_pass_numerical"])

    def test_terminal_Q_matching_against_independent_forward_ODE(self):
        p = parameters()
        diagnostic = self.datum.evaluate(0)["schedule"]
        first_l = lambda y: -p.lam - (1 - p.lam) * paper.smooth_step(y)
        second_l = lambda y: -1 + (1 - p.h) * paper.smooth_step(y)
        rhs = lambda slope: lambda y, q: -(1 + slope(y)) * q - slope(y) - p.h
        first = rk4(rhs(first_l), (p.lam - p.h) / (1 - p.lam), 0, 1)
        self.assertAlmostEqual(first, diagnostic["q_after_first_transition"], delta=2e-13)
        hold_end = first + (1 - p.h) * (-4 * math.log(p.h))
        before_wait = rk4(rhs(second_l), hold_end, 0, 1)
        self.assertAlmostEqual(before_wait, diagnostic["q_before_terminal_matching_hold"], delta=5e-12)
        qp = before_wait * math.exp(-(1 - p.h) * diagnostic["terminal_matching_hold_length"])
        self.assertAlmostEqual(math.log(qp), diagnostic["log_qp"], delta=2e-13)
        rho = p.co * p.h
        terminal_l = lambda y: -p.h + rho * paper.smooth_step_derivative((y - 1) / 2) / (
            2 * (1 - rho * (1 - paper.smooth_step((y - 1) / 2))))
        terminal_end = rk4(rhs(terminal_l), qp, 0, 3, 4096)
        self.assertAlmostEqual(terminal_end, 0, delta=2e-20)

    def test_quadrature_refinement_includes_terminal_length(self):
        for eta in (0, .25, 1):
            result = self.datum.evaluate(eta, 4)
            self.assertLess(max(result["quadrature"]["absolute_differences"]), 2e-11)
            self.assertLess(result["quadrature"]["terminal_hold_length_difference"], 2e-10)
            self.assertFalse(result["quadrature"]["rigorous_error_certificate"])

    def test_long_intervals_and_tiny_tails_are_not_radially_truncated(self):
        datum = paper.PressureDatum(parameters(lam=1e-5, h=1e-100, tf=1e6), 32)
        result = datum.evaluate(.3)
        pulse = next(stage for stage in result["stages"] if stage["name"] == "axial_pulse")
        self.assertAlmostEqual(pulse["log_radial_length"], 1.3e6)
        self.assertEqual(pulse["integration_terms"], 1)
        interpolation = next(stage for stage in result["stages"] if stage["name"] == "profile_interpolation")
        self.assertEqual(interpolation["log_radial_length"], 1e6)
        self.assertLess(interpolation["quadrature_panels"], 25)
        self.assertEqual(interpolation["normalized_derivatives"][0], 0)
        self.assertLess(interpolation["log_abs_normalized_pressure"], -1e6)
        self.assertTrue(math.isfinite(result["stages"][-1]["log_abs_normalized_pressure"]))

    def test_first_two_intervals_against_independent_coupled_RK4(self):
        # Integrate b'=l-.5 and I'=exp(2b) directly, independent of nested GL.
        count, dt = 16384, 1 / 16384
        b, integral = 0.0, 0.0
        def slope(y):
            return .1 - .6 * paper.smooth_step(y)
        for index in range(count):
            y = index * dt
            a = slope(y)
            bb = slope(y + dt / 2)
            d = slope(y + dt)
            integral += dt / 6 * (math.exp(2*b) + 2*math.exp(2*(b+dt*a/2))
                                  + 2*math.exp(2*(b+dt*bb/2)) + math.exp(2*(b+dt*bb)))
            b += dt / 6 * (a + 4*bb + d)
        first = self.datum.evaluate(0)["stages"][1]
        self.assertAlmostEqual(b, -.2, delta=2e-14)
        self.assertAlmostEqual(-.5 * integral, first["normalized_derivatives"][0], delta=2e-12)

    def test_reject_invalid_domain_nonfinite_and_missing_parameters(self):
        with self.assertRaises(TypeError):
            paper.PressureParameters()
        for updates in ({"md": 0}, {"h": 0}, {"lam": 1}, {"h": .02}, {"tf": 0},
                        {"co": -1}, {"md": 1000}, {"log_pstar": math.inf}, {"co": 1e9}):
            with self.assertRaises(ValueError):
                paper.PressureDatum(parameters(**updates))
        for eta in (-1.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.datum.evaluate(eta)
        with self.assertRaises(ValueError):
            self.datum.evaluate(0, 13)


if __name__ == "__main__":
    unittest.main()
