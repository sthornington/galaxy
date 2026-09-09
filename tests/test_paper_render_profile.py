import sys
from pathlib import Path
import struct
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from paper_render_profile import HEADER, decode_table, sample_table


class RenderProfileTests(unittest.TestCase):
    def setUp(self):
        y, e = np.meshgrid(np.linspace(0, 4.1, 5), np.linspace(-.995, .995, 7), indexing="ij")
        self.table = np.stack([2*y+3*e, y*e, 4+0*y, -2+0*y], axis=-1).astype("<f4")
        self.data = HEADER.pack(b"PCP1", 1, 5, 7, 4.1, -.995, .995, 1e-8, 1e18, 15)+self.table.tobytes()

    def test_header_roundtrip_and_length(self):
        self.assertEqual(HEADER.size, 64)
        table, parameters = decode_table(self.data)
        np.testing.assert_array_equal(table, self.table)
        self.assertEqual(parameters["Lambda"], 1e18)
        for invalid in (self.data[:-1], self.data+b"x", b"BAD!"+self.data[4:]):
            with self.assertRaises(ValueError): decode_table(invalid)

    def test_bilinear_values_and_endpoints(self):
        y, e = np.array([0, .7, 2.2, 4.1]), np.array([-.995, -.3, .8, .995])
        result = sample_table(self.table, y, e)
        np.testing.assert_allclose(result[:, 0], 2*y+3*e, atol=4e-7)
        np.testing.assert_allclose(result[:, 1], y*e, atol=3e-7)

    def test_no_extrapolation_or_invalid_pressure(self):
        for y, e in ((-.01, 0), (4.11, 0), (0, 1), (0, float("nan"))):
            with self.assertRaises(ValueError): sample_table(self.table, y, e)
        invalid = bytearray(self.data)
        struct.pack_into("<f", invalid, 64+12, 1.)
        with self.assertRaises(ValueError): decode_table(invalid)


if __name__ == "__main__": unittest.main()
