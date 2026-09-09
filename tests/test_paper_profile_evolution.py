"""Trajectory algebra/convergence fixtures only, NOT a qualified paper profile."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import paper_profile_evolution as evolution


def supplied(F=0.0, U=0.0, x_max=10.0, h=.005):
    return evolution.SuppliedProfile(lambda X, eta: {"F": F, "U": U, "Pi": 0.0,
                                                    "avg_U": U, "avg_U_eta": 0.0},
                                     h, x_max, "Analytic constant test fixture only")


class EvolutionTests(unittest.TestCase):
    def test_zero_velocity_keeps_physical_particle_fixed_despite_changing_coordinates(self):
        profile = supplied()
        result = evolution.evolve(profile, (.1, .2, .4), 0, 1, rtol=1e-11, atol=1e-13, max_step=.1)
        self.assertEqual(result["status"], "horizon")
        first = result["samples"][0]
        for sample in result["samples"]:
            for a, b in zip(sample["position"], first["position"]):
                self.assertAlmostEqual(a, b, delta=2e-10)
            self.assertEqual(sample["velocity"], (0, 0, 0))
        self.assertNotEqual(result["samples"][-1]["X"], first["X"])
        self.assertFalse(result["full_corrected_ns"])

    def test_pure_swirl_has_exact_radius_and_log_clock_angle(self):
        h, F, initial = .01, .7, (.1, 0.0, .2)
        result = evolution.evolve(supplied(F=F, h=h), initial, 0, 1, rtol=1e-11, atol=1e-13, max_step=.1)
        final = result["samples"][-1]
        self.assertEqual(result["status"], "horizon")
        self.assertAlmostEqual(final["theta"], initial[2] + F * math.expm1(h) / h, delta=2e-11)
        self.assertAlmostEqual(math.hypot(*final["position"][:2]), math.sqrt(2 * initial[0]), delta=2e-10)
        self.assertGreater(final["position"][1], result["samples"][0]["position"][1])

    def test_tighter_tolerance_converges_to_independent_stationary_physical_solution(self):
        errors = []
        for tolerance in (1e-4, 1e-9):
            result = evolution.evolve(supplied(), (.05, .3, 0), 0, 2, rtol=tolerance, atol=tolerance * .01, max_step=.5)
            self.assertEqual(result["status"], "horizon")
            a, b = result["samples"][0]["position"], result["samples"][-1]["position"]
            errors.append(math.dist(a, b))
        self.assertLess(errors[1], errors[0] / 100)

    def test_domain_exit_returns_last_valid_state_without_extrapolating_profile(self):
        evaluated = []
        def callback(X, eta):
            self.assertLessEqual(X, .15)
            evaluated.append(X)
            return {"F": 0, "U": 0, "Pi": 0, "avg_U": 0, "avg_U_eta": 0}
        profile = evolution.SuppliedProfile(callback, .005, .15, "Bounded test fixture")
        result = evolution.evolve(profile, (.1, 0, 0), 0, 1, min_step=1e-8)
        self.assertEqual(result["status"], "profile_boundary")
        self.assertLessEqual(result["samples"][-1]["X"], .15)
        self.assertAlmostEqual(result["samples"][-1]["s"], math.log(1.5), delta=2e-7)
        self.assertGreater(result["rejected_steps"], 0)
        self.assertTrue(evaluated)

    def test_finite_horizon_and_phase_samples_are_continuous_and_never_wrap(self):
        result = evolution.evolve(supplied(F=20), (.01, 0, 10), 0, .2, max_phase_step=.1)
        self.assertEqual(result["status"], "horizon")
        self.assertEqual(result["samples"][-1]["s"], .2)
        for a, b in zip(result["samples"], result["samples"][1:]):
            self.assertGreater(b["s"], a["s"])
            self.assertGreater(b["theta"], a["theta"])
            self.assertLessEqual(b["theta"] - a["theta"], .1)

    def test_log_swirl_recovers_finite_physical_velocity_from_underflowed_F(self):
        profile = evolution.SuppliedProfile(lambda X, eta: {"F": 0.0, "log_F": -800.0,
                "U": 0, "Pi": 0, "avg_U": 0, "avg_U_eta": 0}, .005, 10, "Log-range test only")
        sample = evolution.snapshot(profile, 600, (1, 0, 0))
        expected_log_speed = (.5 + profile.h) * 600 - 800 + .5 * math.log(2)
        self.assertGreater(sample["velocity"][1], 0)
        self.assertAlmostEqual(math.log(sample["velocity"][1]), expected_log_speed, delta=2e-12)
        with self.assertRaises(FloatingPointError):
            evolution.snapshot(supplied(F=1), 1000, (1, 0, 0))

    def test_axis_solution_adapter_uses_explicit_Lambda_and_resolved_radius(self):
        calls = []
        def evaluate(Y, eta):
            calls.append((Y, eta))
            return {name: [[value]] for name, value in {"F": .2, "log_F": math.log(.2),
                    "U": 0, "Pi": 0, "avg_U": 0, "avg_U_eta": 0}.items()}
        solution = SimpleNamespace(parameters=SimpleNamespace(h=.005, Lambda=100),
                                   y_max=4, pressure=SimpleNamespace(provenance="Explicit fixture"), evaluate=evaluate,
                                   precision="longdouble", diagnostics={"theorem_qualified": False,
                                    "numerical_flags": ["unresolved_series_tail"], "convergence_checked": False})
        profile = evolution.axis_profile(solution)
        self.assertEqual(profile.x_max, .04)
        profile.values(.01, .2)
        self.assertEqual(calls, [([1.0], [.2])])
        with self.assertRaises(evolution.OutsideProfile):
            profile.values(.041, .2)
        result = evolution.evolve(profile, (0, 0, 0), 0, 0)
        self.assertEqual(result["trajectory_arithmetic"], "binary64")
        self.assertEqual(result["source_metadata"]["precision"], "longdouble")
        self.assertTrue(result["source_metadata"]["adapter_casts_to_binary64"])
        self.assertEqual(result["source_metadata"]["diagnostics"], solution.diagnostics)
        solution.diagnostics["numerical_flags"].append("changed_later")
        self.assertEqual(result["source_metadata"]["diagnostics"]["numerical_flags"], ["unresolved_series_tail"])

    def test_axis_tiny_log_swirl_does_not_prevent_axial_motion(self):
        # Test-only field: log_F is deliberately outside any floating exponent
        # range. No representable F or azimuth is claimed on X=0.
        profile = evolution.SuppliedProfile(lambda X, eta: {"F": 0, "log_F": -1e20,
                "U": .1, "Pi": 0, "avg_U": .1, "avg_U_eta": 0}, .005, 1,
                "Axis-only log-amplitude test fixture")
        original_exp = math.exp
        def checked_exp(value):
            self.assertGreater(value, -1e19, "Undefined azimuth must not exponentiate log_F")
            return original_exp(value)
        with patch.object(evolution.math, "exp", side_effect=checked_exp):
            result = evolution.evolve(profile, (0, .1, 7), 0, .05, max_step=.01)
        self.assertEqual(result["status"], "horizon")
        self.assertTrue(result["angle_undefined_on_axis"])
        for sample in result["samples"]:
            self.assertEqual(sample["X"], 0)
            self.assertEqual(sample["theta"], 7)  # Arbitrary coordinate retained, not rotated.
            self.assertEqual(sample["position"][:2], (0, 0))
            self.assertEqual(sample["velocity"][:2], (0, 0))
            self.assertTrue(sample["angle_undefined_on_axis"])
        self.assertGreater(result["samples"][-1]["position"][2], result["samples"][0]["position"][2])
        with self.assertRaises(FloatingPointError):
            evolution.evolve(profile, (.01, .1, 0), 0, .05)

    def test_invalid_inputs_fail_and_attempt_budget_returns_an_explicit_stop(self):
        with self.assertRaises(TypeError):
            evolution.evolve()
        for seed in ((-.1, 0, 0), (.1, 1, 0), (.1, -1, 0)):
            with self.assertRaises(evolution.OutsideProfile):
                evolution.evolve(supplied(), seed, 0, 1)
        with self.assertRaises(ValueError):
            evolution.evolve(supplied(), (.1, 0, 0), 1, 0)
        result = evolution.evolve(supplied(), (.1, 0, 0), 0, 1, max_steps=1)
        self.assertEqual(result["status"], "step_limit")
        self.assertLess(result["samples"][-1]["s"], 1)


if __name__ == "__main__":
    unittest.main()
