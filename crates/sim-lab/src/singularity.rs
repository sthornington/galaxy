//! GPU-sampled prescribed shrinking-core illustration, not an NS solver.
//! Supports instantaneous streamlines and material paths in a prescribed field.
//! No Navier--Stokes evolution, pressure solve, or prescribed force is computed.

use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    marker::PhantomData,
    ptr::NonNull,
    rc::Rc,
};

pub const MAX_RECORDS: usize = 1_048_576;
pub const RESCALED_HALF_EXTENT: f64 = 3.5;
pub const CORE_EXPONENT_H: f64 = 0.005;
pub const PATH_RESCALED_HALF_EXTENT: f64 = 32.0;
pub const PATH_COHORT_INTERVAL: f64 = 0.25;
pub const PATH_LIFETIME: f64 = 3.0;
pub const PATH_HISTORY: f64 = 0.6;
pub const PATH_INTEGRATION_STEP: f64 = 1.0 / 128.0;

#[repr(C)]
#[derive(Default)]
struct Metrics {
    abi_version: u32,
    lines: u32,
    vertices_per_line: u32,
    truncated_lines: u32,
    s: f64,
    tau: f64,
    lr: f64,
    lz: f64,
    velocity_scale: f64,
    omega_scale: f64,
    kinetic_energy: f64,
    max_speed: f64,
    max_vorticity: f64,
}

unsafe extern "C" {
    fn lab_singularity_create(out: *mut *mut c_void, error: *mut c_char, size: usize) -> c_int;
    fn lab_singularity_destroy(handle: *mut c_void);
    fn lab_singularity_frame(
        handle: *mut c_void,
        s: f64,
        lines: u32,
        vertices: u32,
        records: *mut f32,
        capacity: usize,
        metrics: *mut Metrics,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
    fn lab_singularity_paths(
        handle: *mut c_void,
        s: f64,
        count: u32,
        vertices: u32,
        records: *mut f32,
        capacity: usize,
        ids: *mut u64,
        births: *mut f64,
        starts: *mut f64,
        path_capacity: usize,
        metrics: *mut Metrics,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
    #[cfg(test)]
    fn lab_singularity_evaluate(
        s: f64,
        position: *const f64,
        velocity: *mut f64,
        vorticity: *mut f64,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
    #[cfg(test)]
    fn lab_singularity_path_evaluate(
        cohort: u32,
        seed: u32,
        head: f64,
        max_step: f64,
        position: *mut f64,
        velocity: *mut f64,
        vorticity: *mut f64,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
}

/// Speed/vorticity extrema are over displayed samples, not continuum maxima.
/// Kinetic energy is the exact whole-space unit-density integral, not a PDE result.
#[derive(Debug, Serialize)]
pub struct Frame {
    pub s: f64,
    pub tau: f64,
    pub lr: f64,
    pub lz: f64,
    pub velocity_scale: f64,
    pub omega_scale: f64,
    pub kinetic_energy: f64,
    pub max_speed: f64,
    pub max_vorticity: f64,
    pub lines: u32,
    pub vertices_per_line: u32,
    pub truncated_lines: u32,
    /// [X,Y,Z, unit rescaled tangent XYZ, |u|/A, |curl u|/(A/lr)].
    pub samples: Vec<[f32; 8]>,
}

/// Massless visual dye, injected every .25 log-time units and retired at age3.
/// This is not a closed material-volume inventory or an evolved NS solution.
/// `frame.lines` is the active count, <=floor(requested_count/12)*12.
/// Startup has fewer cohorts and newborn paths have zero-length histories.
/// Unlike streamline records, path records are [historical WORLD xyz/CURRENT
/// lr,lz, physical unit velocity xyz, historical speed/CURRENT A,
/// historical curl magnitude/CURRENT omega_scale]. All trail geometry uses ONE
/// current coordinate frame, never a different scale for each historical point.
/// For each path, vertex times interpolate trail_start_s..frame.s inclusively.
#[derive(Debug, Serialize)]
pub struct PathFrame {
    pub frame: Frame,
    /// Canonical cohort*seeds_per_cohort+seed; changing count is a reseeding epoch.
    pub ids: Vec<u64>,
    pub birth_s: Vec<f64>,
    pub trail_start_s: Vec<f64>,
    pub requested_count: u32,
    pub seeds_per_cohort: u32,
}

/// Reuses GPU allocations; must remain on its single owning worker thread.
pub struct Explorer {
    handle: NonNull<c_void>,
    _single_thread: PhantomData<Rc<()>>,
}

fn checked(status: c_int, error: &[c_char]) -> Result<()> {
    if status != 0 {
        // Native error writers always terminate the nonempty fixed-size buffer.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::bail!("prescribed-core CUDA backend: {message}");
    }
    Ok(())
}

fn validate(s: f64, lines: u32, vertices: u32) -> Result<usize> {
    ensure!(
        s.is_finite() && (0.0..=12.0).contains(&s),
        "s must be finite and in [0,12]"
    );
    ensure!(
        (8..=4096).contains(&lines),
        "streamline count must be in [8,4096]"
    );
    ensure!(
        (16..=512).contains(&vertices),
        "vertices per line must be in [16,512]"
    );
    let count = (lines as usize)
        .checked_mul(vertices as usize)
        .ok_or_else(|| anyhow::anyhow!("streamline sample count overflow"))?;
    ensure!(
        count <= MAX_RECORDS,
        "prescribed-field sample budget exceeded"
    );
    Ok(count)
}

fn path_layout(s: f64, count: u32, vertices: u32) -> Result<(usize, u32)> {
    ensure!(
        s.is_finite() && (0.0..=12.0).contains(&s),
        "s must be finite and in[0,12]"
    );
    ensure!(
        (12..=1536).contains(&count),
        "path count must be in[12,1536]"
    );
    ensure!(
        (16..=64).contains(&vertices),
        "path vertices must be in[16,64]"
    );
    let seeds = count / 12;
    let cohorts = ((s / PATH_COHORT_INTERVAL).floor() as u32 + 1).min(12);
    Ok(((cohorts * seeds) as usize, seeds))
}

impl Explorer {
    pub fn new() -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        let status =
            unsafe { lab_singularity_create(&mut handle, error.as_mut_ptr(), error.len()) };
        checked(status, &error)?;
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| anyhow::anyhow!("null CUDA explorer"))?,
            _single_thread: PhantomData,
        })
    }

    pub fn frame(&mut self, s: f64, lines: u32, vertices_per_line: u32) -> Result<Frame> {
        let count = validate(s, lines, vertices_per_line)?;
        let mut samples = vec![[0.0_f32; 8]; count];
        let mut metrics = Metrics::default();
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_singularity_frame(
                self.handle.as_ptr(),
                s,
                lines,
                vertices_per_line,
                samples.as_mut_ptr().cast(),
                count,
                &mut metrics,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        ensure!(
            metrics.abi_version == 1
                && metrics.lines == lines
                && metrics.vertices_per_line == vertices_per_line,
            "invalid prescribed-field metadata"
        );
        Ok(Frame {
            s: metrics.s,
            tau: metrics.tau,
            lr: metrics.lr,
            lz: metrics.lz,
            velocity_scale: metrics.velocity_scale,
            omega_scale: metrics.omega_scale,
            kinetic_energy: metrics.kinetic_energy,
            max_speed: metrics.max_speed,
            max_vorticity: metrics.max_vorticity,
            lines,
            vertices_per_line,
            truncated_lines: metrics.truncated_lines,
            samples,
        })
    }

    pub fn pathlines(&mut self, s: f64, count: u32, vertices_per_line: u32) -> Result<PathFrame> {
        let (paths, seeds_per_cohort) = path_layout(s, count, vertices_per_line)?;
        let record_count = paths * vertices_per_line as usize;
        let mut samples = vec![[0.0_f32; 8]; record_count];
        let mut ids = vec![0_u64; paths];
        let mut birth_s = vec![0.0_f64; paths];
        let mut trail_start_s = vec![0.0_f64; paths];
        let mut metrics = Metrics::default();
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_singularity_paths(
                self.handle.as_ptr(),
                s,
                count,
                vertices_per_line,
                samples.as_mut_ptr().cast(),
                record_count,
                ids.as_mut_ptr(),
                birth_s.as_mut_ptr(),
                trail_start_s.as_mut_ptr(),
                paths,
                &mut metrics,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        ensure!(
            metrics.abi_version == 1
                && metrics.lines as usize == paths
                && metrics.vertices_per_line == vertices_per_line,
            "invalid material-path metadata"
        );
        let frame = Frame {
            s: metrics.s,
            tau: metrics.tau,
            lr: metrics.lr,
            lz: metrics.lz,
            velocity_scale: metrics.velocity_scale,
            omega_scale: metrics.omega_scale,
            kinetic_energy: metrics.kinetic_energy,
            max_speed: metrics.max_speed,
            max_vorticity: metrics.max_vorticity,
            lines: metrics.lines,
            vertices_per_line,
            truncated_lines: metrics.truncated_lines,
            samples,
        };
        Ok(PathFrame {
            frame,
            ids,
            birth_s,
            trail_start_s,
            requested_count: count,
            seeds_per_cohort,
        })
    }
}

impl Drop for Explorer {
    fn drop(&mut self) {
        unsafe { lab_singularity_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_field(s: f64, point: [f64; 3]) -> Result<([f64; 3], [f64; 3])> {
        let mut velocity = [0.0; 3];
        let mut vorticity = [0.0; 3];
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_singularity_evaluate(
                s,
                point.as_ptr(),
                velocity.as_mut_ptr(),
                vorticity.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        Ok((velocity, vorticity))
    }

    fn cpu_path(
        cohort: u32,
        seed: u32,
        head: f64,
        step: f64,
    ) -> Result<([f64; 3], [f64; 3], [f64; 3])> {
        let mut p = [0.0; 3];
        let mut u = [0.0; 3];
        let mut w = [0.0; 3];
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_singularity_path_evaluate(
                cohort,
                seed,
                head,
                step,
                p.as_mut_ptr(),
                u.as_mut_ptr(),
                w.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        Ok((p, u, w))
    }

    #[test]
    fn path_cohorts_are_bounded_and_never_unborn() {
        assert_eq!(path_layout(0.0, 384, 32).unwrap(), (32, 32));
        assert_eq!(path_layout(0.249, 384, 32).unwrap(), (32, 32));
        assert_eq!(path_layout(0.25, 384, 32).unwrap(), (64, 32));
        assert_eq!(path_layout(3.0, 384, 32).unwrap(), (384, 32));
        assert_eq!(path_layout(12.0, 1536, 64).unwrap(), (1536, 128));
        assert_eq!(path_layout(6.0, 256, 32).unwrap(), (252, 21));
        for (s, count, vertices) in [
            (f64::NAN, 384, 32),
            (-0.01, 384, 32),
            (12.1, 384, 32),
            (0., 11, 32),
            (0., 1537, 32),
            (0., 384, 15),
            (0., 384, 65),
        ] {
            assert!(path_layout(s, count, vertices).is_err());
        }
    }

    #[test]
    fn native_cpu_pathlines_follow_physical_velocity_and_refine() {
        let distance = |a: [f64; 3], b: [f64; 3]| {
            a.into_iter()
                .zip(b)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for seed in [0, 1, 7, 31] {
            let start = cpu_path(0, seed, 0.0, PATH_INTEGRATION_STEP).unwrap().0;
            let end = cpu_path(0, seed, 0.4, PATH_INTEGRATION_STEP).unwrap().0;
            let physical = [
                end[0] * (-0.2_f64).exp(),
                end[1] * (-0.2_f64).exp(),
                end[2] * (-(0.5 - CORE_EXPONENT_H) * 0.4).exp(),
            ];
            assert!(physical[0].hypot(physical[1]) < start[0].hypot(start[1]));
            assert!(physical[2].abs() > start[2].abs());
            assert!(start[0] * physical[1] - start[1] * physical[0] > 0.0);
            let coarse = cpu_path(0, seed, 2.875, 1.0 / 128.0).unwrap().0;
            let fine = cpu_path(0, seed, 2.875, 1.0 / 256.0).unwrap().0;
            let reference = cpu_path(0, seed, 2.875, 1.0 / 2048.0).unwrap().0;
            let coarse_error = distance(coarse, reference);
            let fine_error = distance(fine, reference);
            assert!(coarse_error < 1e-6, "coarse path error {coarse_error}");
            assert!(
                fine_error <= 0.2 * coarse_error + 1e-12,
                "path refinement {coarse_error} -> {fine_error}"
            );
        }
        // Differentiate WORLD position against s, then compare with tau*u.
        let head = 1.15_f64;
        let delta = 1e-4;
        let (_, velocity, _) = cpu_path(3, 5, head, 1.0 / 128.0).unwrap();
        let world = |s: f64| {
            let p = cpu_path(3, 5, s, 1.0 / 128.0).unwrap().0;
            [
                p[0] * (-0.5 * s).exp(),
                p[1] * (-0.5 * s).exp(),
                p[2] * (-(0.5 - CORE_EXPONENT_H) * s).exp(),
            ]
        };
        let plus = world(head + delta);
        let minus = world(head - delta);
        for axis in 0..3 {
            let observed = (plus[axis] - minus[axis]) / (2.0 * delta);
            let expected = (-head).exp() * velocity[axis];
            assert!(
                (observed - expected).abs() < 2e-7,
                "physical path derivative {observed} vs {expected}"
            );
        }
        assert!(cpu_path(1, 0, 0.0, 1.0 / 128.0).is_err());
        assert!(cpu_path(0, 0, 3.1, 1.0 / 128.0).is_err());
        assert!(cpu_path(0, 0, 1.0, 1.0 / 64.0).is_err());
    }

    #[test]
    #[ignore = "requires exclusive CUDA device validation lock"]
    fn gpu_material_paths_match_cpu_history_and_head_resolution() {
        let mut explorer = Explorer::new().unwrap();
        let norm = |p: [f64; 3]| p.into_iter().map(|v| v * v).sum::<f64>().sqrt();
        for head in [0.0, 0.4, 3.0, 6.0, 12.0] {
            let paths = explorer.pathlines(head, 384, 32).unwrap();
            assert_eq!(paths.ids.len(), paths.frame.lines as usize);
            assert_eq!(paths.frame.truncated_lines, 0);
            assert_eq!(
                paths
                    .ids
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                paths.ids.len()
            );
            assert!(paths.frame.samples.iter().flatten().all(|v| v.is_finite()));
            assert!(
                paths
                    .frame
                    .samples
                    .iter()
                    .all(|p| p[..3].iter().all(|v| v.abs() <= 32.0))
            );
            for path in (0..paths.ids.len()).step_by(17) {
                let cohort = (paths.birth_s[path] / PATH_COHORT_INTERVAL) as u32;
                let seed = (paths.ids[path] % paths.seeds_per_cohort as u64) as u32;
                assert!(paths.birth_s[path] <= head && head - paths.birth_s[path] < PATH_LIFETIME);
                assert_eq!(
                    paths.trail_start_s[path],
                    paths.birth_s[path].max(head - PATH_HISTORY)
                );
                for j in [0, 15, 31] {
                    let t = if j == 31 {
                        head
                    } else {
                        paths.trail_start_s[path]
                            + (head - paths.trail_start_s[path]) * j as f64 / 31.0
                    };
                    let (p, u, w) = cpu_path(cohort, seed, t, PATH_INTEGRATION_STEP).unwrap();
                    let record = paths.frame.samples[path * 32 + j];
                    let displayed = [
                        p[0] * (0.5 * (head - t)).exp(),
                        p[1] * (0.5 * (head - t)).exp(),
                        p[2] * ((0.5 - CORE_EXPONENT_H) * (head - t)).exp(),
                    ];
                    for axis in 0..3 {
                        assert!((displayed[axis] - record[axis] as f64).abs() < 3e-6);
                        assert!((u[axis] / norm(u) - record[axis + 3] as f64).abs() < 2e-6);
                    }
                    assert!((norm(u) / paths.frame.velocity_scale - record[6] as f64).abs() < 2e-6);
                    assert!((norm(w) / paths.frame.omega_scale - record[7] as f64).abs() < 2e-6);
                }
            }
        }
        let a = explorer.pathlines(6.125, 384, 16).unwrap();
        explorer.frame(0.0, 256, 128).unwrap();
        let b = explorer.pathlines(6.125, 384, 64).unwrap();
        assert_eq!(a.ids, b.ids);
        for line in 0..a.ids.len() {
            assert_eq!(
                a.frame.samples[line * 16 + 15],
                b.frame.samples[line * 64 + 63]
            );
        }
        let again = explorer.pathlines(6.125, 384, 16).unwrap();
        assert_eq!(a.frame.samples, again.frame.samples);
    }

    #[test]
    fn request_bounds_are_checked_without_device_access() {
        assert_eq!(validate(0.0, 256, 128).unwrap(), 32768);
        assert_eq!(validate(12.0, 2048, 512).unwrap(), MAX_RECORDS);
        for s in [f64::NAN, f64::INFINITY, -0.001, 12.001] {
            assert!(validate(s, 256, 128).is_err());
        }
        for (lines, vertices) in [(0, 128), (4097, 16), (8, 15), (8, 513), (4096, 512)] {
            assert!(validate(0.0, lines, vertices).is_err());
        }
    }

    #[test]
    fn metrics_abi_is_fixed() {
        assert_eq!(std::mem::size_of::<Metrics>(), 88);
        assert_eq!(std::mem::offset_of!(Metrics, s), 16);
        assert_eq!(std::mem::size_of::<[f32; 8]>(), 32);
    }

    #[test]
    fn native_cpu_field_is_divergence_free_with_matching_curl() {
        for s in [0.0_f64, 6.0, 12.0] {
            let lr = (-0.5 * s).exp();
            let lz = (-(0.5 - CORE_EXPONENT_H) * s).exp();
            let velocity_scale = ((0.5 + CORE_EXPONENT_H) * s).exp();
            let gradient_scale = velocity_scale / lr;
            for point in [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.7],
                [0.31, -0.4, 0.77],
                [-1.1, 0.8, -0.6],
                [2.0, -1.0, 1.5],
            ] {
                let (_, omega) = cpu_field(s, point).unwrap();
                let mut derivative = [[0.0_f64; 3]; 3];
                let delta = 1e-5;
                for (axis, scale) in [lr, lr, lz].into_iter().enumerate() {
                    let mut plus = point;
                    let mut minus = point;
                    plus[axis] += delta;
                    minus[axis] -= delta;
                    let up = cpu_field(s, plus).unwrap().0;
                    let um = cpu_field(s, minus).unwrap().0;
                    for component in 0..3 {
                        derivative[component][axis] =
                            (up[component] - um[component]) / (2.0 * delta * scale);
                    }
                }
                let divergence = derivative[0][0] + derivative[1][1] + derivative[2][2];
                assert!(
                    divergence.abs() / gradient_scale < 1e-8,
                    "s={s}, point={point:?}, div={divergence}"
                );
                let curl = [
                    derivative[2][1] - derivative[1][2],
                    derivative[0][2] - derivative[2][0],
                    derivative[1][0] - derivative[0][1],
                ];
                for axis in 0..3 {
                    assert!(
                        (curl[axis] - omega[axis]).abs() / gradient_scale < 1e-8,
                        "s={s}, point={point:?}, curl={curl:?}, omega={omega:?}"
                    );
                }
            }
        }
        assert!(cpu_field(f64::NAN, [0.0; 3]).is_err());
        assert!(cpu_field(0.0, [f64::NAN, 0.0, 0.0]).is_err());
        assert!(cpu_field(0.0, [3.5001, 0.0, 0.0]).is_err());
    }

    #[test]
    #[ignore = "requires exclusive CUDA device validation lock"]
    fn gpu_streamlines_match_cpu_field_and_reuse_allocations() {
        let mut explorer = Explorer::new().unwrap();
        let norm = |v: [f64; 3]| v.into_iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut previous_energy = f64::INFINITY;
        for s in [0.0, 6.0, 12.0] {
            let frame = explorer.frame(s, 256, 128).unwrap();
            assert_eq!(frame.samples.len(), 256 * 128);
            assert!(frame.truncated_lines <= frame.lines);
            assert!(frame.kinetic_energy > 0.0 && frame.kinetic_energy < previous_energy);
            previous_energy = frame.kinetic_energy;
            let mut maximum_speed = 0.0_f64;
            let mut maximum_omega = 0.0_f64;
            for record in &frame.samples {
                assert!(record.iter().all(|x| x.is_finite()));
                assert!(
                    record[..3]
                        .iter()
                        .all(|x| f64::from(*x).abs() <= RESCALED_HALF_EXTENT)
                );
                let tangent = norm([record[3] as f64, record[4] as f64, record[5] as f64]);
                assert!(tangent == 0.0 || (tangent - 1.0).abs() < 2e-6);
                assert!(record[6] >= 0.0 && record[7] >= 0.0);
                maximum_speed = maximum_speed.max(record[6] as f64 * frame.velocity_scale);
                maximum_omega = maximum_omega.max(record[7] as f64 * frame.omega_scale);
            }
            assert!((maximum_speed - frame.max_speed).abs() <= 2e-7 * frame.max_speed);
            assert!((maximum_omega - frame.max_vorticity).abs() <= 2e-7 * frame.max_vorticity);
            for record in frame.samples.iter().step_by(97) {
                let point = [record[0] as f64, record[1] as f64, record[2] as f64];
                let mut velocity = [0.0; 3];
                let mut omega = [0.0; 3];
                let mut error = [0 as c_char; 512];
                let status = unsafe {
                    lab_singularity_evaluate(
                        s,
                        point.as_ptr(),
                        velocity.as_mut_ptr(),
                        omega.as_mut_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                checked(status, &error).unwrap();
                let speed = norm(velocity) / frame.velocity_scale;
                let vorticity = norm(omega) / frame.omega_scale;
                assert!((speed - record[6] as f64).abs() < 2e-6);
                assert!((vorticity - record[7] as f64).abs() < 2e-6);
                let transformed = [
                    velocity[0] / frame.lr,
                    velocity[1] / frame.lr,
                    velocity[2] / frame.lz,
                ];
                let magnitude = norm(transformed);
                if magnitude > 0.0 {
                    for axis in 0..3 {
                        assert!(
                            (transformed[axis] / magnitude - record[axis + 3] as f64).abs() < 2e-6
                        );
                    }
                }
            }
        }
        let original = explorer.frame(6.0, 128, 64).unwrap();
        explorer.frame(6.0, 8, 16).unwrap();
        explorer.frame(6.0, 512, 256).unwrap();
        let repeated = explorer.frame(6.0, 128, 64).unwrap();
        assert_eq!(original.samples, repeated.samples);
        assert_eq!(original.max_speed, repeated.max_speed);
        assert_eq!(original.max_vorticity, repeated.max_vorticity);
        assert_eq!(original.truncated_lines, repeated.truncated_lines);
    }
}
