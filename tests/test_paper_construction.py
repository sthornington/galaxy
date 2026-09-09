"""Integration of actual exterior pressure and computed nonlinear axis profiles.

These tests deliberately keep physical-amplitude and full-NS gates closed.
"""
from pathlib import Path
from contextlib import redirect_stdout
import io
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_axis_profile as axis
from paper_axis_precision import AxisLogEvaluator, AxisPrecisionParameters
from paper_pressure_datum import PressureDatum, PressureParameters
from paper_pressure_array import pressure_callbacks


class ConstructionRunnerTests(unittest.TestCase):
    def test_invalid_run_records_failure_never_qualification(self):
        from construct_paper_profile import construct
        source = Path(__file__).parent / "fixtures" / "paper-profile-experimental.json"
        inputs = json.loads(source.read_text())
        inputs["numerics"]["tolerance"] = -1
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            target = Path(directory) / "attempt"
            result = construct(inputs, target)
            self.assertEqual(result["status"], "numerical_failure")
            self.assertFalse(result["render_eligible"])
            self.assertFalse(result["full_navier_stokes_solution"])
            self.assertEqual(json.loads((target / "report.json").read_text())["status"], result["status"])

    def test_existing_run_is_never_overwritten(self):
        from construct_paper_profile import construct
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                construct({}, Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_json_preserves_sub_binary64_log_information(self):
        from construct_paper_profile import write_json
        if np.finfo(np.longdouble).eps > 1e-30:
            self.skipTest("requires native binary128")
        value = np.longdouble("300000000000000000000.00000000001")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.json"
            write_json(path, {"log": value})
            result = json.loads(path.read_text())["log"]
            self.assertIsInstance(result, str)
            self.assertEqual(np.longdouble(result), value)
            self.assertNotEqual(np.longdouble(float(value)), value)


@unittest.skipUnless(np.finfo(np.longdouble).eps < 1e-30, "requires native binary128, not merely 80-bit longdouble")
class ConstructionTests(unittest.TestCase):
    def test_actual_pressure_coupled_profile_is_resolved_but_not_a_full_solution(self):
        exterior = PressureDatum(PressureParameters(1, 15, .01, 1e-8, 64, .01))
        value, derivative, audit = pressure_callbacks(exterior, dtype=np.longdouble)
        pressure = axis.PressureDatum(value, derivative, "actual Appendix-A.21 schedule; experimental parameters", exterior.log_scale)
        decimals = AxisPrecisionParameters("1e-8", ".05", ".004", "1e18", "3e20")
        p = axis.AxisParameters(**{k: np.longdouble(v) for k, v in vars(decimals).items()})
        evaluator = AxisLogEvaluator(decimals, 60)
        mapping = axis.EtaMapping(axis._critical_eta(p), np.longdouble(".004")/np.longdouble("4.5"))
        s = axis.solve_axis(p, pressure, eta_degree=512, radial_degree=24,
                            eta_mapping=mapping, precision="longdouble", log_evaluator=evaluator)
        self.assertEqual(s.phi_coefficients.dtype, np.dtype(np.longdouble))
        self.assertFalse(s.diagnostics["full_navier_stokes_solution"])
        self.assertEqual(set(s.diagnostics["numerical_flags"]),
                         {"F_axis_subnormal_or_underflow", "pressure_coupling_underflow"})
        self.assertLess(s.diagnostics["off_grid_residuals"]["angular_max_relative"], 1e-7)
        self.assertLess(s.diagnostics["off_grid_residuals"]["axial_max_relative"], 1e-7)
        self.assertLess(s.diagnostics["max_log_phi_quadrature_error"], 1e-7)
        sample = s.evaluate([0, 4], [0, .1])
        self.assertTrue(np.all(np.isfinite(sample["log_F"])))
        self.assertTrue(np.all(sample["F"] == 0))
        # A solved nonlinear pressure-coupled field, not just axis values.
        self.assertGreater(abs(sample["U"][1, 1]-sample["U"][0, 1]), 1e-5)

    def test_underflow_flags_use_computation_dtype(self):
        decimals = AxisPrecisionParameters(".005", ".03", "1", "100", "1000")
        p = axis.AxisParameters(**{k: np.longdouble(v) for k, v in vars(decimals).items()})
        pressure = axis.PressureDatum(lambda e: e*e-10, lambda e: 2*e, "synthetic dtype regression")
        s = axis.solve_axis(p, pressure, eta_degree=128, radial_degree=16, y_max=.5,
                            precision="longdouble", log_evaluator=AxisLogEvaluator(decimals, 50))
        self.assertNotIn("F_axis_subnormal_or_underflow", s.diagnostics["numerical_flags"])
        self.assertNotIn("pressure_coupling_underflow", s.diagnostics["numerical_flags"])
        self.assertTrue(s.diagnostics["binary64_export_F_underflows"])
        self.assertGreater(s.evaluate([0], [0])["F"][0, 0], 0)

    def test_narrow_peak_root_preserves_precision(self):
        p = axis.AxisParameters(*(np.longdouble(x) for x in (".005", ".03", "1e-20", "100", "1000")))
        e = axis._critical_eta(p)
        H = ((-4*e-p.j0)*e+(np.longdouble("4.5")-p.h))*e+p.j0
        self.assertLess(abs(H), np.longdouble("1e-32"))

    def test_mismatched_declared_parameters_are_rejected(self):
        pp = AxisPrecisionParameters(".005", ".03", "1", "100", "1000")
        evaluator = AxisLogEvaluator(pp, 50)
        wrong = axis.AxisParameters(*(np.longdouble(x) for x in (".005", ".03", "1", "101", "1000")))
        pressure = axis.PressureDatum(lambda e: e*0-10, lambda e: e*0, "mismatch test")
        with self.assertRaisesRegex(ValueError, "identical declared parameter"):
            axis.solve_axis(wrong, pressure, precision="longdouble", log_evaluator=evaluator)


if __name__ == "__main__":
    unittest.main()
