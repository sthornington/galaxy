"""Pure CPU checks of little-endian sample comparison and explicit tolerances."""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compare-liquid-samples.py"
SPEC = importlib.util.spec_from_file_location("liquid_sample_compare", SCRIPT)
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


class SampleComparisonTests(unittest.TestCase):
    def files(self, directory, left, right):
        a, b = Path(directory) / "a.bin", Path(directory) / "b.bin"
        a.write_bytes(left)
        b.write_bytes(right)
        return a, b

    def test_ulp_order_handles_signed_zero_neighbors_and_cross_zero(self):
        distance = COMPARE.ulp_distance_bits
        for a, b, expected in [(0, 0x80000000, 0), (1, 0x80000001, 2),
                               (0x3f800000, 0x3f800001, 1), (0xbf800000, 0xbf7fffff, 1),
                               (0xff7fffff, 0x7f7fffff, 2 * 0x7f7fffff)]:
            self.assertEqual(distance(a, b), expected)
            self.assertEqual(distance(b, a), expected)
        for invalid in [0x7f800000, 0xff800000, 0x7fc00000]:
            with self.assertRaises(ValueError):
                distance(invalid, 0)

    def test_identical_files_record_exact_counts_and_sha256(self):
        data = struct.pack("<16f", *range(16))
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            a, b = self.files(directory, data, data)
            report = COMPARE.compare_files(a, b)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["bitwise_equal"])
            self.assertEqual(report["particles"], 2)
            self.assertEqual(report["inputs"]["reference"]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(report["totals"]["equal_bytes"], 64)
            for field in report["fields"].values():
                self.assertEqual(field["bitwise_equal_values"], 2)
                self.assertEqual(field["float_equal_values"], 2)
                self.assertEqual(field["max_absolute_difference"], 0)
                self.assertEqual(field["rms_absolute_difference"], 0)

    def test_signed_zero_is_numeric_equal_but_not_byte_equal(self):
        left = struct.pack("<8I", *([0] * 8))
        right = struct.pack("<8I", 0x80000000, *([0] * 7))
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            report = COMPARE.compare_files(*self.files(directory, left, right))
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["bitwise_equal"])
            self.assertTrue(report["all_float_values_equal"])
            self.assertEqual(report["fields"]["x"]["different_bytes"], 1)
            self.assertEqual(report["fields"]["x"]["max_ulp_distance"], 0)

    def test_small_velocity_difference_requires_explicit_velocity_tolerance(self):
        left = struct.pack("<8f", *([0] * 8))
        right = struct.pack("<8f", 0, 0, 0, 4.235e-22, 0, 0, 0, 0)
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            a, b = self.files(directory, left, right)
            failed = COMPARE.compare_files(a, b)
            self.assertEqual(failed["status"], "failed")
            field = failed["fields"]["vx"]
            self.assertEqual(field["bitwise_different_values"], 1)
            self.assertAlmostEqual(field["max_absolute_difference"] / 4.235e-22, 1, places=6)
            self.assertEqual(field["rms_absolute_difference"], field["max_absolute_difference"])
            atol = {"position": 0, "velocity": 5e-22, "density": 0, "pressure": 0}
            passed = COMPARE.compare_files(a, b, atol)
            self.assertEqual(passed["status"], "passed")
            self.assertFalse(passed["bitwise_equal"])
            self.assertIn("NOT bitwise", passed["comparison_mode"])
            atol["velocity"], atol["position"] = 0, 1
            self.assertEqual(COMPARE.compare_files(a, b, atol)["status"], "failed")

    def test_per_field_rms_largest_examples_and_float32_extremes(self):
        left = struct.pack("<24f", *([0] * 24))
        rows = [[1, 0, 0, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0]]
        right = b"".join(struct.pack("<8f", *row) for row in rows)
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            report = COMPARE.compare_files(*self.files(directory, left, right), examples=2)
            field = report["fields"]["x"]
            self.assertEqual(field["max_absolute_difference"], 3)
            self.assertAlmostEqual(field["rms_absolute_difference"], math.sqrt(14 / 3))
            self.assertEqual([item["particle_index"] for item in field["max_difference_examples"]], [1, 2])
            a = struct.pack("<8I", 0xff7fffff, *([0] * 7))
            b = struct.pack("<8I", 0x7f7fffff, *([0] * 7))
            extreme = COMPARE.compare_files(*self.files(directory, a, b))
            self.assertTrue(math.isfinite(extreme["fields"]["x"]["rms_absolute_difference"]))

    def test_nonfinite_values_fail_even_when_bytes_identical_and_json_stays_valid(self):
        data = struct.pack("<8I", 0x7fc00000, 0x7f800000, 0xff800000, 0, 0, 0, 0, 0)
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            report = COMPARE.compare_files(*self.files(directory, data, data))
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["bitwise_equal"])
            self.assertFalse(report["all_float_values_equal"])
            self.assertIsNone(report["fields"]["x"]["max_absolute_difference"])
            self.assertEqual(report["fields"]["x"]["reference_nonfinite"], 1)
            json.dumps(report, allow_nan=False)

    def test_bad_shapes_and_empty_files_fail_but_are_still_hashed(self):
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            for a, b in [(b"", b""), (b"x" * 31, b"x" * 31), (b"x" * 32, b"x" * 64)]:
                report = COMPARE.compare_files(*self.files(directory, a, b))
                self.assertEqual(report["status"], "failed")
                self.assertEqual(report["fields"], {})
                self.assertEqual(report["inputs"]["candidate"]["sha256"], hashlib.sha256(b).hexdigest())

    def test_cli_exclusive_output_and_absolute_tolerance_exit_status(self):
        with tempfile.TemporaryDirectory(prefix="liquid-compare-test-") as directory:
            a, b = self.files(directory, bytes(32), struct.pack("<8f", 0, 0, 0, .001, 0, 0, 0, 0))
            output = Path(directory) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = COMPARE.main([str(a), str(b), "--output", str(output)])
            self.assertEqual(code, 1)
            previous = output.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                COMPARE.main([str(a), str(b), "--output", str(output), "--velocity-atol", ".01"])
            self.assertEqual(output.read_bytes(), previous)
            next_output = Path(directory) / "tolerated.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = COMPARE.main([str(a), str(b), "--output", str(next_output), "--velocity-atol", ".01"])
            self.assertEqual(code, 0)
            self.assertFalse(json.loads(next_output.read_text())["bitwise_equal"])

    def test_invalid_tolerances_are_rejected_before_reading_inputs(self):
        for value in ["-1", "nan", "inf"]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                COMPARE.main(["missing-a", "missing-b", "--output", "unused.json", "--density-atol", value])


if __name__ == "__main__":
    unittest.main()
