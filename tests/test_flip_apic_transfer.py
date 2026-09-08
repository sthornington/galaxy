"""Deterministic mathematical APIC oracles; these do not execute native kernels.

Component-wise MAC transfers follow Ding, Shinar, Schroeder (2020),
https://doi.org/10.1016/j.jcp.2020.109311, with complete quadratic support.
These test fixed-position transfers, not full-step angular conservation,
free-surface stability, or CUDA implementation conformance.
"""
import itertools
import math
import random
import unittest


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])


def quadratic(q):
    q = abs(q)
    if q < .5:
        return .75-q*q
    if q < 1.5:
        return .5*(1.5-q)**2
    return 0.


def stencil(position, component, h):
    offset = [0. if axis == component else .5 for axis in range(3)]
    base = [math.floor(position[a]/h-offset[a]-.5) for a in range(3)]
    rows = []
    for delta in itertools.product(range(3), repeat=3):
        node = tuple(base[a]+delta[a] for a in range(3))
        face = tuple(h*(node[a]+offset[a]) for a in range(3))
        relative = tuple(face[a]-position[a] for a in range(3))
        weight = math.prod(quadratic(r/h) for r in relative)
        rows.append((node, face, relative, weight))
    return rows


def fold(node, component, cells):
    if cells is None:
        return node, 1., False
    q, sign = list(node), 1.
    for axis in range(3):
        half = int(axis != component)
        if q[axis] < 0:
            q[axis] = -q[axis]-half
            sign = -sign
        if q[axis] > cells-half:
            q[axis] = 2*cells-q[axis]-half
            sign = -sign
        assert 0 <= q[axis] <= cells-half
    return tuple(q), sign, q[component] in (0, cells)


def transfer(particles, h, cells=None):
    """Return G2P particles and P2G grids; fixed positions, no grid physics."""
    grids = [{}, {}, {}]
    cached = []
    for mass, position, velocity, affine in particles:
        axes = []
        for a in range(3):
            rows = stencil(position, a, h)
            axes.append(rows)
            for node, face, r, w in rows:
                mapped, sign, fixed = fold(node, a, cells)
                entry = grids[a].setdefault(mapped, [0., 0., face, fixed])
                entry[0] += mass*w
                entry[1] += mass*w*sign*(velocity[a]+dot(affine[a], r))
        cached.append(axes)
    for grid in grids:
        for entry in grid.values():
            entry[1] = entry[1]/entry[0] if entry[0] and not entry[3] else 0.
    result = []
    for (mass, position, _, _), axes in zip(particles, cached):
        velocity, affine = [], []
        for a, rows in enumerate(axes):
            weighted = []
            for node, _, r, w in rows:
                mapped, sign, _ = fold(node, a, cells)
                weighted.append((w*sign*grids[a][mapped][1], r))
            velocity.append(math.fsum(value for value, _ in weighted))
            affine.append(tuple(4/(h*h)*math.fsum(value*r[b] for value, r in weighted)
                                for b in range(3)))
        result.append((mass, position, tuple(velocity), tuple(affine)))
    return result, grids


def invariants(particles, h):
    momentum = [0., 0., 0.]
    angular = [0., 0., 0.]
    energy = 0.
    for mass, x, v, c in particles:
        d = h*h/4
        orbital = cross(x, v)
        spin = (d*(c[2][1]-c[1][2]), d*(c[0][2]-c[2][0]),
                d*(c[1][0]-c[0][1]))
        for a in range(3):
            momentum[a] += mass*v[a]
            angular[a] += mass*(orbital[a]+spin[a])
        energy += .5*mass*(dot(v, v)+d*math.fsum(dot(row, row) for row in c))
    return momentum, angular, energy


def grid_invariants(grids):
    momentum, angular, energy = [0.]*3, [0.]*3, 0.
    for a, grid in enumerate(grids):
        for mass, u, face, _ in grid.values():
            vector = [0., 0., 0.]
            vector[a] = mass*u
            moment = cross(face, vector)
            momentum[a] += mass*u
            for b in range(3):
                angular[b] += moment[b]
            energy += .5*mass*u*u
    return momentum, angular, energy


def random_particles(count=29, h=.0015):
    rng = random.Random(682019)
    return [(rng.uniform(.1, 2.), tuple(h*rng.uniform(3, 9) for _ in range(3)),
             tuple(rng.uniform(-1, 1) for _ in range(3)),
             tuple(tuple(rng.uniform(-1, 1)/h for _ in range(3)) for _ in range(3)))
            for _ in range(count)]


class ApicTransferOracleTests(unittest.TestCase):
    def test_staggered_quadratic_moments_at_phases_and_ties(self):
        h = .0015
        for phase in (0., 1e-12, .1, .499999999, .5, .9, 1.-1e-12):
            x = tuple(h*(4+phase+axis*.137) for axis in range(3))
            for a in range(3):
                rows = stencil(x, a, h)
                self.assertEqual(len(rows), 27)
                self.assertLess(abs(math.fsum(row[3] for row in rows)-1), 2e-14)
                for b in range(3):
                    self.assertLess(abs(math.fsum(w*r[b] for _, _, r, w in rows))/h, 2e-14)
                    for c in range(3):
                        moment = math.fsum(w*r[b]*r[c] for _, _, r, w in rows)/(h*h)
                        self.assertLess(abs(moment-(.25 if b == c else 0.)), 2e-14)

    def test_all_nine_affine_components_survive_irregular_unequal_mass_transfer(self):
        h = .0015
        affine = ((.2, -.7, .4), (.8, -.3, .1), (-.6, .9, .1))
        offset = (.1, -.2, .3)
        particles = [(m, x, tuple(dot(row, x)+offset[a] for a, row in enumerate(affine)), affine)
                     for m, x, _, _ in random_particles(h=h)]
        after, grids = transfer(particles, h)
        for before, restored in zip(particles, after):
            for a in range(3):
                self.assertLess(abs(restored[2][a]-before[2][a]), 1e-12)
                for b in range(3):
                    self.assertLess(abs(restored[3][a][b]-affine[a][b]), 1e-10)
        for a, grid in enumerate(grids):
            for mass, u, face, _ in grid.values():
                if mass:
                    self.assertLess(abs(u-(dot(affine[a], face)+offset[a])), 1e-12)

    def test_momentum_angular_and_affine_energy_across_repeated_transfers(self):
        h = .0015
        particles = random_particles(h=h)
        initial = invariants(particles, h)
        previous_energy = initial[2]
        for _ in range(12):
            particles, grids = transfer(particles, h)
            after, middle = invariants(particles, h), grid_invariants(grids)
            for values in (after, middle):
                for a in range(3):
                    self.assertLess(abs(values[0][a]-initial[0][a]), 1e-11)
                    self.assertLess(abs(values[1][a]-initial[1][a]), 1e-12)
            self.assertLessEqual(middle[2], previous_energy+1e-11)
            self.assertLessEqual(after[2], middle[2]+1e-11)
            previous_energy = after[2]

    def test_rigid_rotation_includes_affine_spin(self):
        h, mass = .0015, 1.7
        omega = (.2, -.3, .7)
        c = ((0., -omega[2], omega[1]), (omega[2], 0., -omega[0]),
             (-omega[1], omega[0], 0.))
        _, angular, _ = invariants([(mass, (0.,)*3, (0.,)*3, c)], h)
        for a in range(3):
            self.assertAlmostEqual(angular[a], mass*h*h*.5*omega[a], delta=1e-18)

    def test_paired_signed_wall_folding_does_not_add_transfer_energy(self):
        h = .0015
        particles = random_particles(h=h)
        particles = [(m, (h*(.05+.02*i), x[1], h*(.1+.01*i)), v, c)
                     for i, (m, x, v, c) in enumerate(particles)]
        before = invariants(particles, h)[2]
        after, grids = transfer(particles, h, cells=12)
        grid_energy = grid_invariants(grids)[2]
        self.assertLessEqual(grid_energy, before+1e-11)
        self.assertLessEqual(invariants(after, h)[2], grid_energy+1e-11)

    def test_renormalized_wall_truncation_does_not_restore_apic_moments(self):
        h = .0015
        rows = [r for r in stencil((.1*h, 5.2*h, 5.3*h), 0, h) if r[1][0] >= 0]
        total = math.fsum(w for _, _, _, w in rows)
        first = math.fsum(w*r[0] for _, _, r, w in rows)/(h*total)
        self.assertAlmostEqual(first, .09565217391304348, delta=1e-14)
        self.assertGreater(abs(first), .09)

    def test_pressure_projection_can_increase_a_different_mass_energy_norm(self):
        # Orthogonal projection onto u0=u1 lowers the geometric norm, but
        # is not orthogonal in the deposited-marker-mass norm.
        before, after = (1., 0.), (.5, .5)
        masses = (.01, 1.)
        geometric_before, geometric_after = .5*dot(before, before), .5*dot(after, after)
        weighted_before = .5*math.fsum(m*u*u for m, u in zip(masses, before))
        weighted_after = .5*math.fsum(m*u*u for m, u in zip(masses, after))
        self.assertLess(geometric_after, geometric_before)
        self.assertEqual(after[1]-after[0], 0.)
        self.assertAlmostEqual(weighted_after/weighted_before, 25.25)


if __name__ == '__main__':
    unittest.main()
