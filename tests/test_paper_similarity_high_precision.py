"""Optional 100-digit coordinate cross-check; not a paper-flow validation."""

import importlib.util
from pathlib import Path
import sys
import unittest

try:
    import mpmath as mp
except ImportError:
    mp = None

_SPEC = importlib.util.spec_from_file_location(
    "paper_similarity", Path(__file__).resolve().parents[1] / "scripts/paper_similarity.py")
paper = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = paper
_SPEC.loader.exec_module(paper)


@unittest.skipIf(mp is None, "optional high-precision check requires mpmath")
class HighPrecisionCoordinates(unittest.TestCase):
    def test_inverse_against_independent_forward_coordinates(self):
        # Start from known q, eta at high precision. The function under test
        # receives rounded physical inputs, not its own computed coordinates.
        with mp.workdps(100):
            for h in (.0005, .02, .4):
                for exponent in (-250, -120, -8, 0, 8, 120, 250):
                    for eta in (mp.mpf(0), mp.mpf('.3'), mp.mpf('-.9'),
                                1 - mp.mpf('1e-30')):
                        with self.subTest(h=h, exponent=exponent, eta=str(eta)):
                            q = mp.power(10, exponent)
                            tau = float(q * (1 - eta * eta))
                            z = float(q ** (mp.mpf('.5') - mp.mpf(h)) * eta)
                            r = float(mp.sqrt(2 * q * mp.mpf('.7')))
                            actual = paper.similarity(r, z, tau, h)
                            error = float(abs(mp.mpf(actual.q) / q - 1))
                            self.assertLess(error, 8e-13)


if __name__ == "__main__":
    unittest.main()
