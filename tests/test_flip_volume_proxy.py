"""CPU-only quadrature counterexample, not a FLIP acceptance test.

Start with an infinite Cartesian marker lattice of spacing h/2 and marker
volume h**3/8. Apply diag(s, 1/s, 1), whose determinant is exactly one.
Deposit a periodic repeat tile of the deformed lattice onto cell centers with
the same tensor-product tent (CIC) kernel used by native/flip.cu. No marker is
moved to improve a metric, created, deleted, or assigned a different volume.

The deposited inventory is invariant. The separately clipped sum
sum(h**3 * min(1, fraction)) need not be: it is a sampling/reconstruction proxy,
not an exact continuum-volume measurement. This example neither changes nor
invalidates the project's operational 3% volume-quality guard; it isolates one
possible source of that metric's error. There are no walls, pressure solves,
time integration, CUDA calls, or claims about the actual maze trajectory.

Run: python3 -m unittest discover -s tests -p test_flip_volume_proxy.py -v
Print the measured reference values: python3 tests/test_flip_volume_proxy.py --report
"""

import json
import math
import sys
import unittest


def affine_cic_proxy(stretch, cells_per_axis=12):
    """Measure an axis-aligned repeat tile of the affinely deformed lattice.

    Coordinates and volume use h=1. Tile dimensions are chosen to contain an
    integer number of repeat periods after stretching. Equivalently, this is
    an interior tile of an infinite affinely advected uniform material, not a
    claim that a noninteger affine map is globally well-defined on a torus.
    """
    n = cells_per_axis
    counts = (2 * n / stretch, 2 * n * stretch, 2 * n)
    if n < 1 or any(value < 1 or not float(value).is_integer() for value in counts):
        raise ValueError("The tile must contain whole marker-lattice periods")
    nx, ny, nz = map(int, counts)
    fraction = [0.0] * (n**3)
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                position = ((ix + 0.5) * stretch / 2, (iy + 0.5) / (2 * stretch), (iz + 0.5) / 2)
                base = tuple(math.floor(value - 0.5) for value in position)
                for dz in (0, 1):
                    for dy in (0, 1):
                        for dx in (0, 1):
                            cell = (base[0] + dx, base[1] + dy, base[2] + dz)
                            weight = 0.125
                            for axis in range(3):
                                weight *= max(0.0, 1 - abs(position[axis] - 0.5 - cell[axis]))
                            index = cell[0] % n + n * (cell[1] % n + n * (cell[2] % n))
                            fraction[index] += weight
    deposited = math.fsum(fraction)
    clipped = math.fsum(min(1.0, max(0.0, value)) for value in fraction)
    return {
        "stretch": stretch,
        "affine_determinant": stretch * (1 / stretch),
        "cells": n**3,
        "markers": nx * ny * nz,
        "marker_volume": 0.125,
        "deposited_volume": deposited,
        "clipped_volume": clipped,
        "clipped_relative_bias": clipped / deposited - 1,
        "min_fraction": min(fraction),
        "max_fraction": max(fraction),
    }


class FlipVolumeProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {stretch: affine_cic_proxy(stretch) for stretch in (1, 1.5, 3)}

    def test_affine_volume_and_deposited_inventory_are_preserved(self):
        for result in self.results.values():
            with self.subTest(stretch=result["stretch"]):
                self.assertEqual(result["affine_determinant"], 1)
                self.assertEqual(result["markers"], 13824)
                self.assertAlmostEqual(result["deposited_volume"], 1728, places=10)
                self.assertEqual(result["markers"] * result["marker_volume"], 1728)

    def test_clipped_reconstruction_has_bias_without_continuum_compression(self):
        self.assertEqual(self.results[1]["clipped_relative_bias"], 0)
        for stretch, clipped, bias in ((1.5, 1692, -1 / 48), (3, 1584, -1 / 12)):
            with self.subTest(stretch=stretch):
                result = self.results[stretch]
                self.assertAlmostEqual(result["clipped_volume"], clipped, places=10)
                self.assertAlmostEqual(result["clipped_relative_bias"], bias, places=12)
                self.assertLess(result["min_fraction"], 1)
                self.assertGreater(result["max_fraction"], 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(json.dumps({"scope": "CPU affine marker-quadrature counterexample, not solver acceptance",
                          "results": [affine_cic_proxy(stretch) for stretch in (1, 1.5, 3)]}, indent=2))
    else:
        unittest.main()
