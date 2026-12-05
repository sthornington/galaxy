"""CPU algebra oracle for a fixed symmetric pressure multigrid preconditioner.

This independently tests small dense representations of seven-point MAC
operators; it does not execute or certify the native implementation. Positive
definiteness is asserted on free pressure DOFs, never on excluded gauges/solids.
"""
from collections import defaultdict, deque
import itertools
import math
import random
import unittest


OMEGA = 2.0 / 3.0
SMOOTHER_WEIGHTS = tuple(1 / (1.25 + sign * 0.75 / math.sqrt(2)) for sign in (1, -1))


def dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y))


def matvec(a, x):
    return [dot(row, x) for row in a]


def cholesky(a):
    n = len(a)
    lower = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            value = a[i][j]-dot(lower[i][:j], lower[j][:j])
            if i == j:
                if not value > 0:
                    raise AssertionError(f"nonpositive Cholesky pivot {i}: {value}")
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value/lower[j][j]
    return lower


def exact_solve(a, rhs):
    lower = cholesky(a)
    n = len(a)
    forward, x = [0.0]*n, [0.0]*n
    for i in range(n):
        forward[i] = (rhs[i]-dot(lower[i][:i], forward[:i]))/lower[i][i]
    for i in reversed(range(n)):
        x[i] = (forward[i]-math.fsum(lower[j][i]*x[j] for j in range(i+1, n)))/lower[i][i]
    return x


def smooth(a, rhs, x, weights):
    for weight in weights:
        residual = [b-ax for b, ax in zip(rhs, matvec(a, x))]
        x = [old+weight*r/a[i][i] for i, (old, r) in enumerate(zip(x, residual))]
    return x


def neighbors(q):
    for axis in range(3):
        for sign in (-1, 1):
            other = list(q)
            other[axis] += sign
            yield tuple(other)


def operator(dims, fluid, solid=(), weighted_surface=False):
    """Eliminate one gauge per sealed component; exterior/solid flux is zero."""
    cells = set(itertools.product(*(range(n) for n in dims)))
    fluid, solid = set(fluid), set(solid)
    if not fluid <= cells or fluid & solid or not solid <= cells:
        raise AssertionError("invalid fixture geometry")
    linear = lambda q: q[0]+dims[0]*(q[1]+dims[1]*q[2])
    labels, pinned = {}, set()
    for origin in sorted(fluid, key=linear):
        if origin in labels:
            continue
        label, members, queue = len(set(labels.values())), [], deque([origin])
        labels[origin] = label
        has_air = False
        while queue:
            q = queue.popleft()
            members.append(q)
            for other in neighbors(q):
                if other in cells and other not in fluid and other not in solid:
                    has_air = True
                if other in fluid and other not in labels:
                    labels[other] = label
                    queue.append(other)
        if not has_air:
            pinned.add(min(members, key=linear))
    coords = sorted(fluid-pinned, key=linear)
    indices = {q: i for i, q in enumerate(coords)}
    a = [[0.0]*len(coords) for _ in coords]
    for i, q in enumerate(coords):
        for other in neighbors(q):
            if other not in cells or other in solid:
                continue
            if other in fluid:
                a[i][i] += 1.0
                if other not in pinned:
                    a[i][indices[other]] -= 1.0
            else:
                theta = (.25, .5, .75)[sum(q) % 3] if weighted_surface else .5
                a[i][i] += 1.0/theta
    return dict(a=a, coords=coords, physical_labels=labels, pinned=pinned,
                cells=cells, dims=dims)


def aggregate(a, coords, physical_labels):
    """Include pinned members in ambiguity checks, but never in P rows."""
    block = lambda q: tuple(v//2 for v in q)
    block_labels = defaultdict(set)
    for q, label in physical_labels.items():
        block_labels[block(q)].add(label)
    allowed = sorted({block(q) for q in coords if len(block_labels[block(q)]) == 1})
    index = {q: i for i, q in enumerate(allowed)}
    mapping = [index.get(block(q), -1) for q in coords]
    coarse = [[0.0]*len(allowed) for _ in allowed]
    for i, row in enumerate(a):
        if mapping[i] < 0:
            continue
        for j, value in enumerate(row):
            if mapping[j] >= 0:
                coarse[mapping[i]][mapping[j]] += value
    labels = {q: next(iter(block_labels[q])) for q in allowed}
    return coarse, allowed, labels, mapping


def prolong(mapping, coarse):
    return [coarse[j] if j >= 0 else 0.0 for j in mapping]


def restrict(mapping, fine, count):
    # R=P^T: SUM, not an unpaired average by aggregate population.
    return [math.fsum(fine[i] for i, j in enumerate(mapping) if j == col)
            for col in range(count)]


class Cycle:
    def __init__(self, a, coords, labels, leaf_size=2, depth=0):
        self.a, self.coords, self.labels = a, coords, labels
        self.child, self.mapping = None, None
        self.leaf = len(a) <= leaf_size or depth >= 8
        if not self.leaf:
            coarse, cc, cl, self.mapping = aggregate(a, coords, labels)
            if coarse and len(coarse) < len(a):
                self.child = Cycle(coarse, cc, cl, leaf_size, depth+1)
            elif coarse:
                self.leaf = True

    def apply(self, rhs, coarse_method="jacobi64"):
        if self.leaf:
            if coarse_method == "exact":
                return exact_solve(self.a, rhs)
            if coarse_method != "jacobi64":
                raise AssertionError("coarse method must be fixed and linear")
            return smooth(self.a, rhs, [0.0]*len(rhs), [OMEGA] * 64)
        x = smooth(self.a, rhs, [0.0]*len(rhs), SMOOTHER_WEIGHTS)
        if self.child is not None:
            residual = [b-ax for b, ax in zip(rhs, matvec(self.a, x))]
            restricted = restrict(self.mapping, residual, len(self.child.a))
            correction = prolong(self.mapping, self.child.apply(restricted, coarse_method))
            x = [old+1.7*delta for old, delta in zip(x, correction)]
        return smooth(self.a, rhs, x, reversed(SMOOTHER_WEIGHTS))


def fixtures():
    dims = (4, 4, 2)
    cells = set(itertools.product(*(range(n) for n in dims)))
    closed = operator(dims, cells)
    free = operator((4, 4, 3), cells, weighted_surface=True)
    dims = (6, 4, 2)
    cells = set(itertools.product(*(range(n) for n in dims)))
    first = {(x, 0, 0) for x in range(6)} | {(4, 1, 0), (5, 1, 0)}
    second = {(x, 1, 1) for x in range(4)} | {(x, y, 1) for x in range(2) for y in (2, 3)}
    fluid = first | second
    disconnected = operator(dims, fluid, cells-fluid)
    return closed, free, disconnected


class FlipMultigridOracleTests(unittest.TestCase):
    def test_fine_operators_are_symmetric_spd_after_gauge_elimination(self):
        for f in fixtures():
            a = f["a"]
            cholesky(a)
            for i, row in enumerate(a):
                self.assertGreater(row[i], 0)
                self.assertGreaterEqual(row[i]+1e-14, math.fsum(abs(v) for j, v in enumerate(row) if i != j))
                for j, value in enumerate(row):
                    self.assertEqual(value, a[j][i])
                    if i != j and value:
                        self.assertEqual(sum(abs(x-y) for x, y in zip(f["coords"][i], f["coords"][j])), 1)
            self.assertTrue(f["pinned"].isdisjoint(f["coords"]))
        self.assertEqual(len(fixtures()[0]["pinned"]), 1)
        self.assertEqual(len(fixtures()[1]["pinned"]), 0)
        self.assertEqual(len(fixtures()[2]["pinned"]), 2)

    def test_galerkin_and_transpose_restriction_at_each_level(self):
        rng = random.Random(39203)
        for f in fixtures():
            level = Cycle(f["a"], f["coords"], f["physical_labels"], leaf_size=1)
            while level.child is not None:
                child, mapping = level.child, level.mapping
                x = [rng.uniform(-1, 1) for _ in child.a]
                y = [rng.uniform(-1, 1) for _ in level.a]
                self.assertAlmostEqual(dot(prolong(mapping, x), y),
                                       dot(x, restrict(mapping, y, len(x))), delta=1e-12)
                px = prolong(mapping, x)
                fine = restrict(mapping, matvec(level.a, px), len(x))
                for direct, expected in zip(matvec(child.a, x), fine):
                    self.assertAlmostEqual(direct, expected, delta=1e-12)
                cholesky(child.a)
                for i, row in enumerate(child.a):
                    for j, value in enumerate(row):
                        if i != j and value:
                            self.assertEqual(sum(abs(x-y) for x, y in zip(child.coords[i], child.coords[j])), 1)
                level = child

    def test_vcycle_is_fixed_linear_symmetric_and_positive_definite(self):
        rng = random.Random(91172)
        for f, leaf_size, method in itertools.product(fixtures(), (1, 64), ("exact", "jacobi64")):
            level = Cycle(f["a"], f["coords"], f["physical_labels"], leaf_size)
            n = len(f["a"])
            columns = [level.apply([float(i == j) for i in range(n)], method) for j in range(n)]
            matrix = [list(row) for row in zip(*columns)]
            scale = max(max(abs(v) for v in row) for row in matrix)
            for i in range(n):
                for j in range(n):
                    self.assertAlmostEqual(matrix[i][j], matrix[j][i], delta=1e-11*scale)
            cholesky(matrix)
            for _ in range(4):
                x, y = ([rng.uniform(-1, 1) for _ in range(n)] for _ in range(2))
                mx, my = level.apply(x, method), level.apply(y, method)
                self.assertGreater(dot(x, mx), 0)
                self.assertAlmostEqual(dot(x, my), dot(y, mx), delta=1e-10)
                mixed = level.apply([.3*u-.7*v for u, v in zip(x, y)], method)
                for actual, expected in zip(mixed, [.3*u-.7*v for u, v in zip(mx, my)]):
                    self.assertAlmostEqual(actual, expected, delta=1e-11)

    def test_disconnected_components_do_not_share_coarse_corrections(self):
        f = fixtures()[2]
        level = Cycle(f["a"], f["coords"], f["physical_labels"], leaf_size=1)
        self.assertIn(-1, level.mapping)
        self.assertIsNotNone(level.child)
        self.assertEqual(set(level.child.labels.values()), {0, 1})
        rhs = [1.0 if f["physical_labels"][q] == 0 else 0.0 for q in f["coords"]]
        for method in ("exact", "jacobi64"):
            correction = level.apply(rhs, method)
            for q, value in zip(f["coords"], correction):
                if f["physical_labels"][q] == 1:
                    self.assertEqual(value, 0.0)

    def test_pinned_members_still_make_an_aggregate_ambiguous(self):
        dims = (4, 2, 1)
        cells = set(itertools.product(*(range(n) for n in dims)))
        fluid = {(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)}
        f = operator(dims, fluid, cells-fluid)
        self.assertIn((0, 0, 0), f["pinned"])
        _, _, _, mapping = aggregate(f["a"], f["coords"], f["physical_labels"])
        self.assertEqual(mapping[f["coords"].index((1, 1, 0))], -1)

    def test_inactive_and_pinned_output_remains_exactly_zero(self):
        for f in fixtures():
            level = Cycle(f["a"], f["coords"], f["physical_labels"])
            full = {q: 3.25 for q in f["cells"]}
            result = {q: 0.0 for q in f["cells"]}
            correction = level.apply([full[q] for q in f["coords"]])
            result.update(zip(f["coords"], correction))
            for q in f["cells"]-set(f["coords"]):
                self.assertEqual(result[q], 0.0)


if __name__ == "__main__":
    unittest.main()
