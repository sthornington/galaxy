"""Independent two-sign particle-level-set algebra oracle (CPU only).

These tests define correction semantics, not evidence that CUDA or a trajectory
passed. Negative phi denotes liquid. Auxiliary radii carry no material mass.
Reference equations: Enright et al. (2002), doi:10.1006/jcph.2002.7166.
"""
from dataclasses import dataclass
import itertools
import math
import random
import struct
import unittest


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_bytes(values):
    return struct.pack("<" + "f" * len(values), *values)


@dataclass(frozen=True)
class Tracer:
    position: tuple
    sign: int
    radius: float

    def validate(self, h):
        if self.sign not in (-1, 1):
            raise ValueError("A geometric tracer has permanent sign +1 or -1")
        if len(self.position) != 3 or not all(map(math.isfinite, self.position)):
            raise ValueError("Finite 3D tracer position required")
        if not math.isfinite(self.radius) or not .1 * h <= self.radius <= .5 * h:
            raise ValueError("Geometric radius outside preregistered bounds")


class Grid:
    """Cell-centred scalar grid with explicit interior interpolation support."""

    def __init__(self, shape, h, values):
        if len(shape) != 3 or any(not isinstance(n, int) or n < 2 for n in shape):
            raise ValueError("Three grid dimensions >=2 required")
        if not math.isfinite(h) or h <= 0:
            raise ValueError("Positive finite spacing required")
        if len(values) != math.prod(shape) or not all(map(math.isfinite, values)):
            raise ValueError("Finite complete scalar field required")
        self.shape, self.h, self.values = tuple(shape), h, tuple(values)

    @classmethod
    def field(cls, shape, h, function):
        return cls(shape, h, [function(tuple((a + .5) * h for a in (x, y, z)))
                            for z in range(shape[2]) for y in range(shape[1])
                            for x in range(shape[0])])

    def index(self, node):
        x, y, z = node
        if any(a < 0 or a >= n for a, n in zip(node, self.shape)):
            raise ValueError("Missing interpolation support")
        return (z * self.shape[1] + y) * self.shape[0] + x

    def position(self, node):
        return tuple((a + .5) * self.h for a in node)

    def stencil(self, position):
        q = tuple(a / self.h - .5 for a in position)
        lower = tuple(math.floor(a) for a in q)
        fraction = tuple(a - b for a, b in zip(q, lower))
        result = []
        for corner in itertools.product((0, 1), repeat=3):
            node = tuple(a + b for a, b in zip(lower, corner))
            weight = math.prod(t if bit else 1 - t for t, bit in zip(fraction, corner))
            result.append((node, self.index(node), weight))
        return result

    def sample(self, position):
        return sum(self.values[index] * weight for _, index, weight in self.stencil(position))


def escaped(sign, value, radius):
    if sign not in (-1, 1) or not math.isfinite(value) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid escape input")
    return sign * value < -radius


def adjusted_radius(sign, value, h):
    if sign not in (-1, 1) or not math.isfinite(value) or not math.isfinite(h) or h <= 0:
        raise ValueError("Invalid radius input")
    return min(.5 * h, max(.1 * h, sign * value))


def merge(positive, negative):
    if not math.isfinite(positive) or not math.isfinite(negative):
        raise ValueError("A nonfinite correction cannot be hidden by min/max")
    return positive if abs(positive) <= abs(negative) else negative


def correct(grid, tracers):
    """Separate reductions; all escapes are evaluated on unmodified input."""
    positive, negative = list(grid.values), list(grid.values)
    escaped_ids, support = [], set()
    for particle_id, tracer in enumerate(tracers):
        tracer.validate(grid.h)
        stencil = grid.stencil(tracer.position)
        if not escaped(tracer.sign, grid.sample(tracer.position), tracer.radius):
            continue
        escaped_ids.append(particle_id)
        for node, index, _ in stencil:
            support.add(index)
            proposal = tracer.sign * (tracer.radius - math.dist(grid.position(node), tracer.position))
            if tracer.sign > 0:
                positive[index] = max(positive[index], proposal)
            else:
                negative[index] = min(negative[index], proposal)
    result = tuple(merge(p, n) for p, n in zip(positive, negative))
    return result, tuple(escaped_ids), frozenset(support)


class ParticleLevelSetCorrectionTests(unittest.TestCase):
    def test_smooth_inflection_disagreement_is_not_ph_formula_failure(self):
        cosines = []
        for h in (1., .5, .25, .125):
            # Exact interpolation of samples of x+2*y^5 at y=(k+.5)*h.
            def sampled_phi(x, y):
                q = y/h-.5
                base = math.floor(q)
                t = q-base
                return x + (1-t)*2*((base+.5)*h)**5 + t*2*((base+1.5)*h)**5
            local = (1., h**4/8, 0.)
            centered = (1., (sampled_phi(0,h)-sampled_phi(0,-h))/(2*h), 0.)
            self.assertEqual(centered[1], 61*h**4/8)
            self.assertEqual(sampled_phi(0,h)-2*sampled_phi(0,0)+sampled_phi(0,-h), 0.)
            self.assertEqual(sampled_phi(h,0)-2*sampled_phi(0,0)+sampled_phi(-h,0), 0.)
            mixed = (sampled_phi(h,h)-sampled_phi(h,-h)-sampled_phi(-h,h)+sampled_phi(-h,-h))/(4*h*h)
            self.assertEqual(mixed, 0.)
            cosine = sum(a*b for a,b in zip(local,centered))/(math.hypot(*local)*math.hypot(*centered))
            cosines.append(cosine)
            self.assertGreater(local[0], 0.)  # Strict, well-conditioned +x crossing.
        self.assertLess(cosines[0], .5)
        self.assertGreater(cosines[1], .9)
        self.assertGreater(cosines[-1], .99999)
        self.assertEqual(cosines, sorted(cosines))

    def test_resolved_planes_are_exact_noops_even_overlapping_spheres(self):
        for normal in ((1, 0, 0), (0, 1, 0), (1/3, 2/3, 2/3)):
            normal = tuple(a / math.sqrt(sum(b*b for b in normal)) for a in normal)
            for offset in (0, .125, -.25):
                phi = lambda x: sum(n*(a-4) for n, a in zip(normal, x)) - offset
                grid = Grid.field((8, 8, 8), 1, phi)
                for displacement in (-.1, .1, -.75, .75):
                    point = tuple(4 + n*(offset+displacement) for n in normal)
                    tracer = Tracer(point, 1 if displacement > 0 else -1, .5)
                    after, ids, support = correct(grid, [tracer])
                    self.assertEqual(ids, ())
                    self.assertEqual(support, frozenset())
                    self.assertEqual(float_bytes(after), float_bytes(grid.values))

    def test_resolved_sphere_correction_is_exact_noop(self):
        grid = Grid.field((12, 12, 12), 1, lambda x: math.dist(x, (6, 6, 6))-3)
        tracers = []
        for axis in range(3):
            for direction in (-1, 1):
                for distance in (2, 4):
                    point = [6., 6., 6.]
                    point[axis] += direction * distance
                    tracers.append(Tracer(tuple(point), -1 if distance == 2 else 1, .5))
        after, ids, _ = correct(grid, tracers)
        self.assertEqual(ids, ())
        self.assertEqual(float_bytes(after), float_bytes(grid.values))

    def test_escape_is_strict_and_does_not_mean_sphere_overlap(self):
        radius = .25
        for sign in (-1, 1):
            self.assertFalse(escaped(sign, -sign*radius, radius))
            self.assertFalse(escaped(sign, sign*.01, radius))
            self.assertFalse(escaped(sign, -sign*.1, radius))
            self.assertTrue(escaped(sign, -sign*math.nextafter(radius, math.inf), radius))

    def test_each_sign_has_eight_node_locality_and_exact_proposals(self):
        point = (3.75, 3.875, 3.625)
        for sign in (-1, 1):
            grid = Grid.field((8, 8, 8), 1, lambda _: -sign*2.)
            tracer = Tracer(point, sign, .5)
            after, ids, support = correct(grid, [tracer])
            self.assertEqual(ids, (0,))
            self.assertEqual(len(support), 8)
            for node, index, _ in grid.stencil(point):
                proposal = sign*(.5-math.dist(grid.position(node), point))
                self.assertEqual(after[index], proposal)
            for index in range(len(after)):
                if index not in support:
                    self.assertEqual(float_bytes([after[index]]), float_bytes([grid.values[index]]))

    def test_merge_is_minimum_magnitude_positive_candidate_wins_tie(self):
        self.assertEqual(merge(.25, -.25), .25)
        self.assertEqual(merge(.125, -.25), .125)
        self.assertEqual(merge(.25, -.125), -.125)
        self.assertEqual(float_bytes([merge(+0., -0.)]), float_bytes([+0.]))
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                merge(value, 1)
            with self.assertRaises(ValueError):
                merge(1, value)

    def test_conflicting_particles_are_order_and_duplicate_invariant(self):
        grid = Grid.field((8, 8, 8), 1, lambda x: x[0]-4)
        tracers = [Tracer((3.25, 3.8, 3.7), 1, .25),
                   Tracer((4.75, 3.8, 3.7), -1, .25),
                   Tracer((3.4, 3.9, 3.8), 1, .5),
                   Tracer((4.6, 3.9, 3.8), -1, .5)]
        expected, ids, support = correct(grid, tracers)
        self.assertEqual(len(ids), 4)
        generator = random.Random(721091)
        for _ in range(32):
            reordered = tracers + tracers
            generator.shuffle(reordered)
            after, _, actual_support = correct(grid, reordered)
            self.assertEqual(float_bytes(after), float_bytes(expected))
            self.assertEqual(actual_support, support)

    def test_escape_detection_uses_retained_radius_and_original_field(self):
        grid = Grid.field((8, 8, 8), 1, lambda x: x[0]-4)
        # This center is wrong-side by .25, but has NOT escaped its .5 radius.
        # Premature radius adjustment to .1 would incorrectly activate it.
        tracer = Tracer((3.75, 3.8, 3.8), 1, .5)
        self.assertEqual(adjusted_radius(1, grid.sample(tracer.position), 1), .1)
        after, ids, _ = correct(grid, [tracer])
        self.assertEqual(ids, ())
        self.assertEqual(float_bytes(after), float_bytes(grid.values))

    def test_planar_translation_preserves_both_signs_without_correction(self):
        normal = (1/3, 2/3, 2/3)
        shift = (.125, -.25, .375)
        for step in range(9):
            delta = tuple(step*a for a in shift)
            grid = Grid.field((16, 16, 16), 1,
                              lambda x: sum(n*(a-8-d) for n, a, d in zip(normal, x, delta)))
            tracers = [Tracer(tuple(8+d+sign*.75*n for d, n in zip(delta, normal)), sign, .5)
                       for sign in (-1, 1)]
            for tracer in tracers:
                self.assertAlmostEqual(grid.sample(tracer.position), tracer.sign*.75, places=13)
            after, ids, _ = correct(grid, tracers)
            self.assertEqual(ids, ())
            self.assertEqual(float_bytes(after), float_bytes(grid.values))

    def test_radius_bounds_and_permanent_sign(self):
        for h in (.0005, .125, 1):
            for sign in (-1, 1):
                for distance in (-3*h, 0, .1*h, .25*h, .5*h, 3*h):
                    actual = adjusted_radius(sign, sign*distance, h)
                    self.assertEqual(actual, min(.5*h, max(.1*h, distance)))
                    self.assertGreaterEqual(actual, .1*h)
                    self.assertLessEqual(actual, .5*h)
            for sign in (-2, 0, 2):
                with self.assertRaises(ValueError):
                    Tracer((1, 1, 1), sign, .25*h).validate(h)

    def test_invalid_inputs_and_missing_support_fail_closed(self):
        grid = Grid.field((8, 8, 8), 1, lambda _: 1.)
        for tracer in (Tracer((math.nan, 2, 2), -1, .25),
                       Tracer((2, 2, 2), -1, math.nan),
                       Tracer((2, 2, 2), -1, .01),
                       Tracer((2, 2, 2), -1, .51),
                       Tracer((-.1, 2, 2), -1, .25)):
            with self.assertRaises(ValueError):
                correct(grid, [tracer])
        with self.assertRaises(ValueError):
            Grid((2, 2, 2), 1, [1]*7+[math.nan])

    def test_positive_air_gap_history_is_not_negative_only_dilation(self):
        grid = Grid.field((8, 8, 8), 1, lambda _: -1.)
        positive = Tracer((3.6, 3.6, 3.6), 1, .5)
        with_history, ids, _ = correct(grid, [positive])
        without_history, _, _ = correct(grid, [])
        nearest = grid.index((3, 3, 3))
        self.assertGreater(with_history[nearest], 0)
        self.assertLess(without_history[nearest], 0)
        self.assertEqual(ids, (0,))
        # This is a sign-restoration check, not a thin-gap curvature claim.

    def test_correction_does_not_mutate_input_or_geometric_particle_history(self):
        grid = Grid.field((8, 8, 8), 1, lambda _: -1.)
        tracers = [Tracer((3.6, 3.6, 3.6), 1, .5)]
        before_field = float_bytes(grid.values)
        before_particles = tuple(tracers)
        correct(grid, tracers)
        self.assertEqual(before_field, float_bytes(grid.values))
        self.assertEqual(before_particles, tuple(tracers))


if __name__ == "__main__":
    unittest.main()
