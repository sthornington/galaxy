"""Independent CPU mathematics for the prescribed singularity illustration.

This is not a Navier--Stokes solver, a verification of the cited paper, or a
conformance test of CUDA output. The Gaussian profile is our illustration, not
the paper's constructed profile. Run: python3 tests/test_singularity_model.py
"""

import math
import random
import unittest


H = 0.005


def scales(s, h=H):
    if not math.isfinite(s) or not 0.0 <= s <= 12.0:
        raise ValueError("The finite illustration uses 0 <= s <= 12")
    if not math.isfinite(h) or not 0.0 < h < 0.01:
        raise ValueError("Illustrative exponent must satisfy 0 < h < .01")
    return (math.exp(-s), math.exp(-0.5*s),
            math.exp(-(0.5-h)*s), math.exp((0.5+h)*s))


def velocity(position, s, h=H):
    """Cartesian formula is smooth on the axis: no division by r."""
    _, lr, lz, amplitude = scales(s, h)
    x, y, z = position[0]/lr, position[1]/lr, position[2]/lz
    r2 = x*x+y*y
    e = math.exp(-0.5*(r2+z*z))
    radial = -0.5*(lr/lz)*(1.0-z*z)
    return (amplitude*e*(radial*x-y),
            amplitude*e*(radial*y+x),
            amplitude*e*z*(1.0-0.5*r2))


def vorticity(position, s, h=H):
    _, lr, lz, amplitude = scales(s, h)
    x, y, z = position[0]/lr, position[1]/lr, position[2]/lz
    r2 = x*x+y*y
    e = math.exp(-0.5*(r2+z*z))
    bracket = 2.0-0.5*r2+0.5*(lr/lz)**2*(3.0-z*z)
    return (amplitude*e*z*(x/lz-y*bracket/lr),
            amplitude*e*z*(y/lz+x*bracket/lr),
            amplitude*e*(2.0-r2)/lr)


def streamfunction(r, z, s, h=H):
    _, lr, lz, amplitude = scales(s, h)
    radial, axial = r/lr, z/lz
    return (0.5*amplitude*lr*lr*radial*radial*axial
            * math.exp(-0.5*(radial*radial+axial*axial)))


def exact_energy(s, h=H):
    """Whole R^3 kinetic energy with density one, not a sample average."""
    _, lr, lz, amplitude = scales(s, h)
    return math.pi**1.5*amplitude**2*lr**2*lz*(5/8+3*(lr/lz)**2/32)


def pathline_rhs(s, point):
    """d(X,Y,Z)/ds for material motion, including the moving-grid drift."""
    scales(s)
    x, y, z = point
    e = math.exp(-0.5*(x*x+y*y+z*z))
    angular = math.exp(H*s)*e
    radial = 0.5-0.5*(1-z*z)*e
    return (radial*x-angular*y, radial*y+angular*x,
            (0.5-H+e*(1-0.5*(x*x+y*y)))*z)


def world_point(point, s):
    _, lr, lz, _ = scales(s)
    return (point[0]*lr, point[1]*lr, point[2]*lz)


def rk4_step(rhs, s, point, ds):
    shifted = lambda rate, fraction: tuple(point[i]+fraction*ds*rate[i] for i in range(3))
    a = rhs(s, point)
    b = rhs(s+ds/2, shifted(a, 0.5))
    c = rhs(s+ds/2, shifted(b, 0.5))
    d = rhs(s+ds, shifted(c, 1))
    return tuple(point[i]+ds*(a[i]+2*b[i]+2*c[i]+d[i])/6 for i in range(3))


def integrate_pathline(point, birth, end, max_step=1/128, rhs=pathline_rhs):
    """Birth-anchored RK4 lattice, then a partial last step; no reset/wrap."""
    scales(birth)
    scales(end)
    if end < birth or end-birth > 3 or not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("Pathline interval must be forward, finite and no older than 3")
    steps = math.floor((end-birth)/max_step)
    for i in range(steps):
        point = rk4_step(rhs, birth+i*max_step, point, max_step)
    node_time = birth+steps*max_step
    if node_time < end:
        point = rk4_step(rhs, node_time, point, end-node_time)
    return point


def dye_seed(cohort, seed):
    if not isinstance(cohort, int) or not isinstance(seed, int) or not 0 <= cohort <= 48 or not 0 <= seed < 128:
        raise ValueError("Invalid deterministic dye identity")
    fractional = lambda value: value-math.floor(value)
    radius = 0.5+0.5*fractional((seed+0.5)*0.7548776662466927)
    z = (0.03+0.17*fractional((seed+0.5)*0.5698402909980532))*(1 if (seed+cohort) % 2 else -1)
    angle = 2*math.pi*fractional((seed+0.5)*0.6180339887498948+0.37*cohort)
    return (radius*math.cos(angle), radius*math.sin(angle), z)


def active_cohorts(s):
    scales(s)
    current = math.floor(s/0.25)
    return tuple(range(max(0, current-11), current+1))


def trail_times(birth, head, vertices):
    scales(birth)
    scales(head)
    if head < birth or head-birth >= 3 or not isinstance(vertices, int) or vertices < 2:
        raise ValueError("An active trail needs 0 <= age < 3 and at least 2 vertices")
    start = max(birth, head-0.6)
    return tuple(start+(head-start)*i/(vertices-1) if i < vertices-1 else head for i in range(vertices))


def history_in_display_frame(point, sample_time, display_time):
    if sample_time > display_time:
        raise ValueError("History cannot sample the future")
    physical = world_point(point, sample_time)
    _, lr, lz, _ = scales(display_time)
    return (physical[0]/lr, physical[1]/lr, physical[2]/lz)


def derivative(function, point, axis, step):
    """Independent fourth-order centered spatial difference."""
    values = []
    for multiple in (-2, -1, 1, 2):
        shifted = list(point)
        shifted[axis] += multiple*step
        values.append(function(tuple(shifted)))
    return (values[0]-8*values[1]+8*values[2]-values[3])/(12*step)


def simpson_weights(lower, upper, intervals):
    assert intervals > 0 and intervals % 2 == 0
    step = (upper-lower)/intervals
    return [(lower+i*step, step/3*(1 if i in (0, intervals) else 4 if i % 2 else 2))
            for i in range(intervals+1)]


def integrated_component_energies(s):
    """Direct cylindrical quadrature of the Cartesian field on R<=8, |Z|<=8.

    The omitted Gaussian tail is negligible for the stated numerical tolerance;
    Simpson convergence, rather than this truncation, sets the test error.
    """
    _, lr, lz, _ = scales(s)
    radial = simpson_weights(0, 8, 320)
    axial = simpson_weights(-8, 8, 320)
    terms = [[], [], []]
    for r, wr in radial:
        for z, wz in axial:
            u = velocity((lr*r, 0.0, lz*z), s)
            weight = math.pi*lr**2*lz*r*wr*wz
            for component in range(3):
                terms[component].append(weight*u[component]**2)
    return tuple(math.fsum(values) for values in terms)


class SingularityModelTests(unittest.TestCase):
    def test_clock_and_admissible_illustration_range(self):
        for s in (0, 0.5, 3, 6, 12):
            tau, lr, lz, amplitude = scales(s)
            self.assertGreater(tau, 0)
            self.assertLess(-math.expm1(-s), 1)
            self.assertAlmostEqual(lr/lz, tau**H, places=14)
            self.assertAlmostEqual(amplitude*lr/lz, tau**-0.5, delta=1e-12*amplitude)
        for invalid in (-1, 12.001, math.inf, math.nan):
            with self.assertRaises(ValueError):
                scales(invalid)
        for invalid in (0, -0.005, 0.01, math.inf, math.nan):
            with self.assertRaises(ValueError):
                scales(0, invalid)

    def test_streamfunction_generates_poloidal_velocity(self):
        for s in (0, 6, 12):
            _, lr, lz, amplitude = scales(s)
            for r, z in ((0.1, 0.3), (0.5, -0.7), (1.0, 1.5), (2.3, 2.0)):
                point = (r*lr, z*lz)
                psi = lambda p: streamfunction(p[0], p[1], s)
                ur = -derivative(psi, point, 1, 1e-4*lz)/point[0]
                uz = derivative(psi, point, 0, 1e-4*lr)/point[0]
                expected = velocity((point[0], 0.0, point[1]), s)
                self.assertLess(abs(ur-expected[0])/amplitude, 1e-9)
                self.assertLess(abs(uz-expected[2])/amplitude, 1e-9)

    def test_cartesian_divergence_and_curl_by_finite_difference(self):
        rng = random.Random(20260908)
        normalized = [(0, 0, 0), (0, 0, 0.7), (1e-12, -1e-12, 0.4)]
        normalized += [tuple(rng.uniform(-2.5, 2.5) for _ in range(3)) for _ in range(40)]
        for s in (0, 3, 6, 12):
            _, lr, lz, amplitude = scales(s)
            for q in normalized:
                p = (lr*q[0], lr*q[1], lz*q[2])
                jacobian = [[derivative(lambda x: velocity(x, s)[c], p, axis,
                                        1e-4*(lr, lr, lz)[axis])
                             for axis in range(3)] for c in range(3)]
                scale = amplitude/lr
                self.assertLess(abs(sum(jacobian[i][i] for i in range(3)))/scale, 1e-9)
                measured = (jacobian[2][1]-jacobian[1][2],
                            jacobian[0][2]-jacobian[2][0],
                            jacobian[1][0]-jacobian[0][1])
                for actual, expected in zip(measured, vorticity(p, s)):
                    self.assertLess(abs(actual-expected)/scale, 1e-9)

    def test_axis_values_and_near_axis_continuity(self):
        for s in (0, 6, 12):
            _, lr, lz, amplitude = scales(s)
            for z in (-3, -1, 0, 0.5, 2):
                point = (0.0, 0.0, z*lz)
                u, omega = velocity(point, s), vorticity(point, s)
                e = math.exp(-z*z/2)
                self.assertEqual(u[:2], (0.0, 0.0))
                self.assertEqual(omega[:2], (0.0, 0.0))
                self.assertAlmostEqual(u[2], amplitude*z*e, delta=amplitude*1e-14)
                self.assertAlmostEqual(omega[2], 2*amplitude*e/lr, delta=amplitude/lr*1e-14)
                nearby = (lr*1e-12, -lr*1e-12, z*lz)
                for expected, actual in zip(u, velocity(nearby, s)):
                    self.assertTrue(math.isfinite(actual))
                    self.assertLess(abs(expected-actual)/amplitude, 1e-10)
                for expected, actual in zip(omega, vorticity(nearby, s)):
                    self.assertTrue(math.isfinite(actual))
                    self.assertLess(abs(expected-actual)/(amplitude/lr), 1e-10)

    def test_rotation_covariance_and_curl_theta_sign(self):
        angle = 0.73
        c, sn = math.cos(angle), math.sin(angle)
        rotate = lambda p: (c*p[0]-sn*p[1], sn*p[0]+c*p[1], p[2])
        for s in (0, 12):
            _, lr, lz, amplitude = scales(s)
            p = (0.7*lr, -0.3*lr, 0.6*lz)
            for field, scale in ((velocity, amplitude), (vorticity, amplitude/lr)):
                for a, b in zip(field(rotate(p), s), rotate(field(p, s))):
                    self.assertLess(abs(a-b)/scale, 1e-14)
        # At R=Z=1 and s=0 the PLUS contribution gives omega_theta=2.5/e.
        self.assertAlmostEqual(vorticity((1, 0, 1), 0)[1], 2.5/math.e, places=14)

    def test_energy_against_independent_volume_quadrature(self):
        for s in (0, 12):
            _, lr, lz, amplitude = scales(s)
            common = math.pi**1.5*amplitude**2*lr**2*lz
            expected = (common*3*(lr/lz)**2/32, common/2, common/8)
            actual = integrated_component_energies(s)
            for a, b in zip(actual, expected):
                self.assertLess(abs(a/b-1), 1e-6)
            self.assertLess(abs(sum(actual)/exact_energy(s)-1), 1e-6)

    def test_energy_decays_while_speed_and_vorticity_grow(self):
        previous = (math.inf, 0.0, 0.0)
        for s in range(13):
            tau, lr, lz, amplitude = scales(s)
            energy = exact_energy(s)
            independent = math.pi**1.5*(5/8*tau**(0.5-3*H)+3/32*tau**(0.5-H))
            self.assertAlmostEqual(energy, independent, delta=energy*2e-14)
            swirl = velocity((lr, 0, 0), s)[1]
            axis_vorticity = vorticity((0, 0, 0), s)[2]
            self.assertLess(energy, previous[0])
            self.assertGreater(swirl, previous[1])
            self.assertGreater(axis_vorticity, previous[2])
            self.assertAlmostEqual(swirl/amplitude, math.exp(-0.5), places=14)
            previous = (energy, swirl, axis_vorticity)
        self.assertGreater(math.hypot(*velocity((1, 0, 0), 0)), 0)

    def test_log_clock_pathline_chain_rule(self):
        for s in (0.5, 4, 11):
            tau, lr, lz, _ = scales(s)
            q = (0.4, -0.3, 0.6)
            p = (lr*q[0], lr*q[1], lz*q[2])
            u = velocity(p, s)
            ds = 1e-6
            # Symmetric local trajectory with dx/ds = (dt/ds)*u = tau*u.
            points = []
            for signed_ds in (-ds, ds):
                _, next_lr, next_lz, _ = scales(s+signed_ds)
                points.append(tuple((p[i]+signed_ds*tau*u[i])/(next_lr, next_lr, next_lz)[i]
                                    for i in range(3)))
            expected = (tau*u[0]/lr+0.5*q[0], tau*u[1]/lr+0.5*q[1],
                        tau*u[2]/lz+(0.5-H)*q[2])
            for i in range(3):
                self.assertAlmostEqual((points[1][i]-points[0][i])/(2*ds), expected[i], delta=1e-9)

    def test_azimuthal_residual_is_not_smooth_forcing(self):
        # This inequality follows directly from the prescribed field's angular
        # momentum equation. A single-valued pressure has zero angular average.
        for viscosity in (0, 0.01, 1):
            previous = 0.0
            for s in (0, 3, 6, 12):
                tau, lr, lz, amplitude = scales(s)
                bracket = 0.5+H-0.5*math.exp(-0.5)+viscosity*(3+(lr/lz)**2)
                self.assertGreater(bracket, 0.2)
                residual = amplitude/tau*math.exp(-0.5)*bracket
                self.assertGreater(residual, previous)
                previous = residual

    def test_forcing_residual_formula_by_independent_differences(self):
        def second_difference(function, point, axis, step):
            values = []
            for multiple in (-2, -1, 0, 1, 2):
                shifted = list(point)
                shifted[axis] += multiple*step
                values.append(function(tuple(shifted)))
            return (-values[0]+16*values[1]-30*values[2]+16*values[3]-values[4])/(12*step**2)

        for s in (0.5, 6, 11):
            tau, lr, lz, amplitude = scales(s)
            point = (lr, 0.0, 0.0)
            swirl = lambda p: velocity(p, s)[1]
            u = velocity(point, s)
            radial_derivative = derivative(swirl, point, 0, 1e-4*lr)
            axial_derivative = derivative(swirl, point, 2, 1e-4*lz)
            vector_laplacian = (second_difference(swirl, point, 0, 1e-3*lr)
                                + radial_derivative/lr
                                + second_difference(swirl, point, 2, 1e-3*lz)
                                - u[1]/lr**2)
            # Differentiate at FIXED physical position, not at fixed R.
            dt = tau*1e-4
            samples = [velocity(point, -math.log(tau-i*dt))[1] for i in (-2, -1, 1, 2)]
            temporal = (samples[0]-8*samples[1]+8*samples[2]-samples[3])/(12*dt)
            advection = u[0]*radial_derivative+u[2]*axial_derivative+u[0]*u[1]/lr
            for viscosity in (0, 0.01, 1):
                expected = amplitude/tau*math.exp(-0.5)*(0.5+H-0.5*math.exp(-0.5)
                                                        + viscosity*(3+(lr/lz)**2))
                measured = temporal+advection-viscosity*vector_laplacian
                self.assertLess(abs(measured-expected)/(amplitude/tau), 1e-7)


class MaterialPathlineTests(unittest.TestCase):
    def test_simplified_rhs_matches_physical_velocity_and_scale_drift(self):
        for s in (0, 4, 12):
            tau, lr, lz, _ = scales(s)
            for point in ((0, 0, 0), (0, 0, 0.3), (0.7, -0.2, -0.1), (2, 1, 3)):
                u = velocity(world_point(point, s), s)
                expected = (tau*u[0]/lr+point[0]/2, tau*u[1]/lr+point[1]/2,
                            tau*u[2]/lz+(0.5-H)*point[2])
                for a, b in zip(pathline_rhs(s, point), expected):
                    self.assertAlmostEqual(a, b, delta=2e-14)

    def test_rk4_fourth_order_convergence(self):
        for birth in (0, 6, 9):
            point = dye_seed(int(4*birth), 0)
            reference = integrate_pathline(point, birth, birth+2.9, 1/1024)
            errors = [math.dist(integrate_pathline(point, birth, birth+2.9, step), reference)
                      for step in (1/16, 1/32, 1/64, 1/128)]
            for coarse, fine in zip(errors, errors[1:]):
                self.assertGreater(coarse/fine, 14)
                self.assertLess(coarse/fine, 18)
            self.assertLess(errors[-1], 1e-9)

    def test_independent_world_coordinate_integration_agrees(self):
        def world_rhs(s, p):
            tau = scales(s)[0]
            return tuple(tau*value for value in velocity(p, s))

        for cohort in (0, 1, 24, 36):
            birth = cohort/4
            for seed in (0, 3, 31):
                point = dye_seed(cohort, seed)
                end = birth+2.7
                physical = integrate_pathline(world_point(point, birth), birth, end, 1/256, world_rhs)
                moving = world_point(integrate_pathline(point, birth, end, 1/256), end)
                self.assertLess(math.dist(physical, moving)/scales(end)[1], 2e-9)

    def test_same_material_id_spirals_in_and_moves_axially_in_central_region(self):
        for cohort in (0, 1, 24, 36):
            birth = cohort/4
            initial = dye_seed(cohort, 0)
            previous = world_point(initial, birth)
            for i in range(1, 21):
                s = birth+i/8
                point = integrate_pathline(initial, birth, s)
                self.assertLess(math.hypot(*point[:2]), math.sqrt(2))
                self.assertLess(abs(point[2]), 1)
                actual = world_point(point, s)
                self.assertLess(math.hypot(*actual[:2]), math.hypot(*previous[:2]))
                self.assertGreater(abs(actual[2]), abs(previous[2]))
                self.assertGreater(actual[2]*initial[2], 0)
                self.assertGreater(previous[0]*actual[1]-previous[1]*actual[0], 0)
                previous = actual
            self.assertLess(math.hypot(*previous[:2])/math.hypot(*world_point(initial, birth)[:2]), 0.6)
            self.assertGreater(abs(previous[2]/world_point(initial, birth)[2]), 2.5)

    def test_outside_core_motion_is_not_artificially_forced_inward(self):
        for point in ((0.7, 0, 1.5), (2, 0, 0.1)):
            physical = world_point(point, 3)
            u = velocity(physical, 3)
            if abs(point[2]) > 1:
                self.assertGreater(physical[0]*u[0]+physical[1]*u[1], 0)
            if math.hypot(*point[:2]) > math.sqrt(2):
                self.assertLess(physical[2]*u[2], 0)

    def test_cohort_birth_expiry_and_no_future_samples(self):
        for boundary in (0.25, 0.5, 3, 6, 12):
            before = math.nextafter(boundary, 0)
            self.assertNotIn(int(boundary*4), active_cohorts(before))
            self.assertIn(int(boundary*4), active_cohorts(boundary))
            if boundary >= 3:
                self.assertIn(int(boundary*4)-12, active_cohorts(before))
                self.assertNotIn(int(boundary*4)-12, active_cohorts(boundary))
        self.assertEqual(active_cohorts(0), (0,))
        for s in (0, 0.01, 0.25, 2.999, 3, 6.37, 12):
            self.assertLessEqual(len(active_cohorts(s)), 12)
            for cohort in active_cohorts(s):
                birth = cohort/4
                self.assertLessEqual(birth, s)
                self.assertLess(s-birth, 3)
                history = trail_times(birth, s, 32)
                self.assertEqual(history[-1], s)
                self.assertGreaterEqual(history[0], birth)
                self.assertGreaterEqual(history[0], s-0.6)
                self.assertTrue(all(a <= b for a, b in zip(history, history[1:])))
        self.assertEqual(trail_times(3, 3, 32), (3,)*32)
        for birth, head in ((3, 2.99), (3, 6)):
            with self.assertRaises(ValueError):
                trail_times(birth, head, 32)

    def test_head_is_independent_of_trail_vertex_count(self):
        for cohort, seed, head in ((0, 0, 0), (1, 3, 0.37), (24, 31, 8.9371), (37, 0, 12)):
            initial = dye_seed(cohort, seed)
            birth = cohort/4
            expected = integrate_pathline(initial, birth, head)
            for vertices in (16, 32, 64):
                times = trail_times(birth, head, vertices)
                actual = integrate_pathline(initial, birth, times[-1])
                self.assertEqual(actual, expected)
                self.assertEqual(history_in_display_frame(actual, head, head), actual)

    def test_historical_world_positions_use_current_display_scale(self):
        initial = dye_seed(24, 0)
        sample_time = 7.1
        point = integrate_pathline(initial, 6, sample_time)
        physical = world_point(point, sample_time)
        for display in (7.1, 7.3, 7.7):
            displayed_point = history_in_display_frame(point, sample_time, display)
            restored = world_point(displayed_point, display)
            for actual, expected in zip(restored, physical):
                self.assertAlmostEqual(actual, expected, delta=1e-16)
            if display > sample_time:
                # Reusing the historical rescaled point instead would shrink
                # an already recorded past position with the current camera.
                self.assertGreater(math.dist(world_point(point, display), physical), 1e-4)
        with self.assertRaises(ValueError):
            history_in_display_frame(point, 7.1, 7.0)

    def test_seed_determinism_hemispheres_and_geometric_bound(self):
        radial_rate = 0.5+math.exp(-1.5)
        radial_bound = math.exp(3*radial_rate)
        axial_bound = 0.2*math.exp(3*(1.5-H))
        self.assertLess(radial_bound, 9)
        self.assertLess(axial_bound, 18)
        for cohort in (0, 24, 36):
            birth = cohort/4
            for seed in (0, 1, 3, 7, 15, 31, 63, 127):
                initial = dye_seed(cohort, seed)
                self.assertEqual(initial, dye_seed(cohort, seed))
                self.assertGreaterEqual(math.hypot(*initial[:2]), 0.5)
                self.assertLess(math.hypot(*initial[:2]), 1)
                self.assertGreaterEqual(abs(initial[2]), 0.03)
                self.assertLess(abs(initial[2]), 0.2)
                self.assertEqual(initial[2] > 0, (seed+cohort) % 2 == 1)
                for age in (0, 1, 2, 2.999):
                    end = birth+age
                    point = integrate_pathline(initial, birth, end)
                    self.assertLess(math.hypot(*point[:2]), radial_bound)
                    self.assertLess(abs(point[2]), axial_bound)
                    sample = max(birth, end-0.6)
                    past = integrate_pathline(initial, birth, sample)
                    displayed = history_in_display_frame(past, sample, end)
                    self.assertLess(math.hypot(*displayed[:2]), radial_bound)
                    self.assertLess(abs(displayed[2]), axial_bound)
                    self.assertTrue(all(abs(value) < 32 for value in displayed))


if __name__ == "__main__":
    unittest.main()
