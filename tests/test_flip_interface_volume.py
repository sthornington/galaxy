"""CPU geometric volume oracle; not a claim about executed CUDA results.

The edge-intersection wedge decomposition is checked against an independent
exact-rational divided-difference integral of a linear tetrahedral field.
The cube tests additionally use analytic clipped-box volumes, not a second
implementation of the tetrahedron formula.
"""
from fractions import Fraction as Q
import ctypes
import itertools
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


def cut_tetra_fraction(values):
    """Negative scalar denotes liquid; intersections only join opposite signs."""
    values = list(map(Q, values))
    inside = [value for value in values if value < 0]
    outside = [value for value in values if value >= 0]
    if not inside:
        return Q(0)
    if not outside:
        return Q(1)
    if len(inside) == 1:
        result = Q(1)
        for value in outside:
            result *= -inside[0] / (value - inside[0])
        return result
    if len(outside) == 1:
        result = Q(1)
        for value in inside:
            result *= outside[0] / (outside[0] - value)
        return 1 - result
    a = -inside[0] / (outside[0] - inside[0])
    b = -inside[0] / (outside[1] - inside[0])
    c = -inside[1] / (outside[0] - inside[1])
    d = -inside[1] / (outside[1] - inside[1])
    return c*d + a*b*(1-d) + a*d*(1-c)


def exact_linear_tetra_integral(values):
    """Independent simplex CDF for distinct vertex values, exact arithmetic."""
    values = list(map(Q, values))
    if len(set(values)) != 4:
        raise ValueError("Divided-difference oracle needs distinct vertex scalars")
    volume = Q(0)
    for i, value in enumerate(values):
        if value < 0:
            denominator = Q(1)
            for j, other in enumerate(values):
                if j != i:
                    denominator *= other - value
            volume += (-value)**3 / denominator
    return volume


TETRAHEDRA = [(0,1,3,7),(0,3,2,7),(0,2,6,7),
              (0,6,4,7),(0,4,5,7),(0,5,1,7)]


def cut_cube_fraction(normal, offset):
    vertex_values = [sum(Q(normal[d]) * ((i >> d) & 1) for d in range(3)) - Q(offset)
                     for i in range(8)]
    return sum(cut_tetra_fraction([vertex_values[i] for i in tet]) for tet in TETRAHEDRA) / 6


def exact_positive_normal_box_integral(normal, offset):
    """Analytic volume below a*x+b*y+c*z=offset in the unit cube."""
    normal = tuple(map(Q, normal));offset = Q(offset)
    if any(value <= 0 for value in normal):
        raise ValueError("Analytic box integral requires positive coefficients")
    total = Q(0)
    for mask in range(8):
        intercept = offset - sum(normal[d] for d in range(3) if mask & (1 << d))
        if intercept > 0:
            total += (-1 if mask.bit_count() & 1 else 1) * intercept**3
    return total / (6 * normal[0] * normal[1] * normal[2])


class InterfaceVolumeOracleTests(unittest.TestCase):
    def test_tetra_empty_full_and_endpoint_planes(self):
        for values, expected in [([1,1,1,1],0),([-1,-1,-1,-1],1),
                                 ([-1,1,1,1],Q(1,8)),([-1,-1,1,1],Q(1,2)),
                                 ([-1,-1,-1,1],Q(7,8)),([0,-1,-1,-1],1),
                                 ([0,1,1,1],0),([-1,0,1,1],Q(1,4))]:
            self.assertEqual(cut_tetra_fraction(values), expected)

    def test_all_sign_cases_permutations_against_independent_integral(self):
        probes = 0
        for values in itertools.combinations([-7,-5,-3,-1,2,4,6,8],4):
            expected = exact_linear_tetra_integral(values)
            for permutation in itertools.permutations(values):
                measured = cut_tetra_fraction(permutation)
                self.assertEqual(measured, expected)
                self.assertGreaterEqual(measured,0);self.assertLessEqual(measured,1)
                self.assertEqual(measured + cut_tetra_fraction([-x for x in permutation]),1)
                probes += 1
        self.assertEqual(probes,1680)

    def test_two_inside_asymmetric_wedge(self):
        self.assertEqual(cut_tetra_fraction([-1,-2,3,4]),Q(13,60))
        self.assertEqual(cut_tetra_fraction([-1,-2,3,4]),exact_linear_tetra_integral([-1,-2,3,4]))

    def test_axis_aligned_cube_cuts_including_boundary(self):
        for axis in range(3):
            normal = [0,0,0];normal[axis] = 1
            for offset in [Q(-1),Q(0),Q(1,8),Q(1,4),Q(1,2),Q(3,4),Q(1),Q(2)]:
                self.assertEqual(cut_cube_fraction(normal,offset),min(Q(1),max(Q(0),offset)))

    def test_general_plane_cube_volume_and_complementarity(self):
        for normal in [(1,1,1),(1,2,3),(2,3,5)]:
            extent = sum(normal)
            for j in range(-1,18):
                offset = Q(j*extent,16)
                actual = cut_cube_fraction(normal,offset)
                self.assertEqual(actual,exact_positive_normal_box_integral(normal,offset))
                self.assertEqual(actual + cut_cube_fraction(tuple(-a for a in normal),-offset),1)

    def test_actual_native_volume_function_against_independent_exact_integral(self):
        compiler = shutil.which("g++") or shutil.which("c++")
        if compiler is None:
            self.skipTest("A host C++ compiler is needed for the exact native-function CPU check")
        source = (Path(__file__).resolve().parents[1] / "crates/sim-lab/native/flip_capillary.cuh").read_text()
        start = source.index("__device__ double capillary_tetra_volume_fraction(")
        end = source.index("\n__device__", start + 1)
        # Compile the ACTUAL scalar-only native function on the CPU, not the
        # CUDA runtime or an independently retyped version of its formula.
        function = 'extern "C" ' + source[start:end].replace("__device__ ", "", 1)
        with tempfile.TemporaryDirectory(prefix="galaxy-tetra-volume-") as directory:
            library_path = str(Path(directory) / "volume.so")
            subprocess.run([compiler,"-std=c++17","-O2","-shared","-fPIC","-x","c++","-o",library_path,"-"],
                           input=function, text=True, capture_output=True, check=True, timeout=30)
            library = ctypes.CDLL(library_path)
            volume = library.capillary_tetra_volume_fraction
            volume.argtypes = [ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int)]
            volume.restype = ctypes.c_double
            indices = (ctypes.c_int * 4)(0,1,2,3)
            def measured(values):
                colors = (ctypes.c_double * 4)(*[.5-float(value) for value in values])
                return volume(colors,indices)
            for values in itertools.combinations([-7,-5,-3,-1,2,4,6,8],4):
                expected = float(exact_linear_tetra_integral(values))
                for permutation in itertools.permutations(values):
                    actual = measured(permutation)
                    self.assertLessEqual(abs(actual-expected),1e-12)
                    self.assertGreaterEqual(actual,-1e-15);self.assertLessEqual(actual,1+1e-15)
                    self.assertLessEqual(abs(actual+measured([-x for x in permutation])-1),1e-12)
            for values in [[0,-1,-1,-1],[0,1,1,1],[-1,0,1,1],[-1,-1,1,1]]:
                self.assertLessEqual(abs(measured(values)-float(cut_tetra_fraction(values))),1e-12)
            for normal in [(1,1,1),(1,2,3),(2,3,5)]:
                for j in range(-1,18):
                    offset = Q(j*sum(normal),16)
                    values = [sum(Q(normal[d])*((i>>d)&1) for d in range(3))-offset for i in range(8)]
                    colors = (ctypes.c_double * 8)(*[.5-float(value) for value in values])
                    actual = sum(volume(colors,(ctypes.c_int * 4)(*tetra)) for tetra in TETRAHEDRA)/6
                    self.assertLessEqual(abs(actual-float(exact_positive_normal_box_integral(normal,offset))),1e-12)


if __name__ == "__main__":
    unittest.main()
