//! Computed Appendix-B leading-core trajectories, not the complete paper NS flow.
//! Bilinear FP32 profile samples, FP64 material RK4, explicitly omitted swirl.

use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    marker::PhantomData,
    path::Path,
    ptr::NonNull,
    rc::Rc,
};

pub const COHORT_INTERVAL: f64 = 0.25;
pub const LIFETIME: f64 = 2.0;
pub const HISTORY: f64 = 0.5;
pub const INTEGRATION_STEP: f64 = 1.0 / 256.0;
pub const MAX_COUNT: u32 = 8192;
pub const MAX_VERTICES: u32 = 48;
pub const MAX_CORE_EXTENT: f64 = 32.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Config {
    abi_version: u32,
    ny: u32,
    neta: u32,
    reserved: u32,
    ymax: f64,
    eta_min: f64,
    eta_max: f64,
    h: f64,
    lambda: f64,
    log_pstar: f64,
}

#[repr(C)]
#[derive(Default)]
struct Metrics {
    abi_version: u32,
    paths: u32,
    vertices_per_line: u32,
    requested_count: u32,
    exited_paths: u32,
    valid_vertices: u32,
    live_heads: u32,
    reserved: u32,
    s: f64,
    tau: f64,
    radial_scale: f64,
    axial_scale: f64,
}

unsafe extern "C" {
    fn lab_paper_core_create(
        c: *const Config,
        table: *const f32,
        cells: usize,
        out: *mut *mut c_void,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
    fn lab_paper_core_destroy(handle: *mut c_void);
    fn lab_paper_core_frame(
        handle: *mut c_void,
        s: f64,
        count: u32,
        vertices: u32,
        records: *mut f32,
        record_capacity: usize,
        ids: *mut u64,
        births: *mut f64,
        starts: *mut f64,
        flags: *mut u32,
        path_capacity: usize,
        metrics: *mut Metrics,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
    #[cfg(test)]
    fn lab_paper_core_path_evaluate(
        c: *const Config,
        table: *const f32,
        cells: usize,
        cohort: u32,
        seed: u32,
        head: f64,
        step: f64,
        point: *mut f64,
        valid: *mut u32,
        error: *mut c_char,
        size: usize,
    ) -> c_int;
}

#[derive(Clone, Debug, Serialize)]
pub struct ProfileMetadata {
    pub ny: u32,
    pub neta: u32,
    pub ymax: f64,
    pub eta_min: f64,
    pub eta_max: f64,
    pub h: f64,
    pub lambda: f64,
    pub log_pstar: f64,
}

#[derive(Debug, Serialize)]
pub struct Frame {
    pub s: f64,
    pub tau: f64,
    pub radial_scale: f64,
    pub axial_scale: f64,
    pub paths: u32,
    pub vertices_per_line: u32,
    pub requested_count: u32,
    pub exited_paths: u32,
    pub valid_vertices: u32,
    pub live_heads: u32,
    pub ids: Vec<u64>,
    pub birth_s: Vec<f64>,
    pub trail_start_s: Vec<f64>,
    /// Bit0: exited the computed profile domain. No extrapolation or clamping.
    pub line_flags: Vec<u32>,
    /// [historical world xyz/current core scales, historical log10(speed),
    /// historical uz*exp(-A*sample_s), historical log10(-pressure), age, valid].
    /// Sample time is linear from trail_start_s to frame.s; invalid vertices
    /// are zero except age. Connect only consecutive valid records.
    pub samples: Vec<[f32; 8]>,
}

pub struct Explorer {
    handle: NonNull<c_void>,
    pub profile: ProfileMetadata,
    _single_thread: PhantomData<Rc<()>>,
}

fn checked(status: c_int, error: &[c_char]) -> Result<()> {
    if status != 0 {
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::bail!("computed paper-core CUDA backend: {message}");
    }
    Ok(())
}

fn parse(bytes: &[u8]) -> Result<(Config, Vec<[f32; 4]>)> {
    ensure!(
        bytes.len() >= 64 && &bytes[..4] == b"PCP1",
        "invalid PCP1 profile header"
    );
    let u32_at = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let f64_at = |offset: usize| f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    let c = Config {
        abi_version: u32_at(4),
        ny: u32_at(8),
        neta: u32_at(12),
        reserved: 0,
        ymax: f64_at(16),
        eta_min: f64_at(24),
        eta_max: f64_at(32),
        h: f64_at(40),
        lambda: f64_at(48),
        log_pstar: f64_at(56),
    };
    ensure!(
        c.abi_version == 1 && (2..=2049).contains(&c.ny) && (2..=4097).contains(&c.neta),
        "unsupported paper profile version or grid"
    );
    let cells = (c.ny as usize)
        .checked_mul(c.neta as usize)
        .ok_or_else(|| anyhow::anyhow!("profile size overflow"))?;
    ensure!(
        cells <= 4_000_000 && bytes.len() == 64 + cells * 16,
        "paper profile byte length mismatch"
    );
    ensure!(
        [c.ymax, c.eta_min, c.eta_max, c.h, c.lambda, c.log_pstar]
            .iter()
            .all(|v| v.is_finite())
            && c.ymax > 0.0
            && c.ymax <= 4.1
            && c.eta_min >= -1.0
            && c.eta_min <= -0.98
            && c.eta_max <= 1.0
            && c.eta_max >= 0.98
            && c.h > 0.0
            && c.h <= 0.01
            && c.lambda >= 1.0,
        "invalid paper profile physical parameters"
    );
    let mut table = Vec::with_capacity(cells);
    for chunk in bytes[64..].chunks_exact(16) {
        let row = std::array::from_fn(|i| {
            f32::from_le_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap())
        });
        ensure!(
            row.iter().all(|v| v.is_finite()) && row[3] < 0.0,
            "nonfinite profile sample or nonnegative pressure"
        );
        table.push(row);
    }
    Ok((c, table))
}

fn layout(s: f64, count: u32, vertices: u32) -> Result<usize> {
    ensure!(
        s.is_finite() && (0.0..=80.0).contains(&s),
        "paper log time must be in [0,80]"
    );
    ensure!(
        (256..=MAX_COUNT).contains(&count) && count.is_multiple_of(8),
        "paper count must be 256..8192 and a multiple of8"
    );
    ensure!(
        (16..=MAX_VERTICES).contains(&vertices),
        "paper vertices must be16..48"
    );
    Ok((((s / COHORT_INTERVAL).floor() as u32 + 1).min(8) * (count / 8)) as usize)
}

impl Explorer {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Initialize from bytes already verified against the server's manifest.
    /// No path is reopened between verification and GPU upload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (c, table) = parse(bytes)?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_paper_core_create(
                &c,
                table.as_ptr().cast(),
                table.len(),
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        Ok(Self {
            handle: NonNull::new(handle)
                .ok_or_else(|| anyhow::anyhow!("null paper core handle"))?,
            profile: ProfileMetadata {
                ny: c.ny,
                neta: c.neta,
                ymax: c.ymax,
                eta_min: c.eta_min,
                eta_max: c.eta_max,
                h: c.h,
                lambda: c.lambda,
                log_pstar: c.log_pstar,
            },
            _single_thread: PhantomData,
        })
    }

    pub fn frame(&mut self, s: f64, count: u32, vertices_per_line: u32) -> Result<Frame> {
        let paths = layout(s, count, vertices_per_line)?;
        let records = paths * vertices_per_line as usize;
        let mut samples = vec![[0_f32; 8]; records];
        let mut ids = vec![0_u64; paths];
        let mut birth_s = vec![0_f64; paths];
        let mut trail_start_s = vec![0_f64; paths];
        let mut line_flags = vec![0_u32; paths];
        let mut metrics = Metrics::default();
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_paper_core_frame(
                self.handle.as_ptr(),
                s,
                count,
                vertices_per_line,
                samples.as_mut_ptr().cast(),
                records,
                ids.as_mut_ptr(),
                birth_s.as_mut_ptr(),
                trail_start_s.as_mut_ptr(),
                line_flags.as_mut_ptr(),
                paths,
                &mut metrics,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        ensure!(
            metrics.abi_version == 1
                && metrics.paths as usize == paths
                && metrics.vertices_per_line == vertices_per_line
                && metrics.requested_count == count
                && metrics.exited_paths <= metrics.paths
                && metrics.live_heads + metrics.exited_paths == metrics.paths
                && metrics.valid_vertices as usize <= records,
            "invalid paper core frame metadata"
        );
        ensure!(
            samples.iter().all(|r| r.iter().all(|x| x.is_finite())
                && (r[7] == 0.0 || r[7] == 1.0)
                && r[..3].iter().all(|x| x.abs() <= MAX_CORE_EXTENT as f32)),
            "invalid paper path records"
        );
        Ok(Frame {
            s: metrics.s,
            tau: metrics.tau,
            radial_scale: metrics.radial_scale,
            axial_scale: metrics.axial_scale,
            paths: metrics.paths,
            vertices_per_line,
            requested_count: count,
            exited_paths: metrics.exited_paths,
            valid_vertices: metrics.valid_vertices,
            live_heads: metrics.live_heads,
            ids,
            birth_s,
            trail_start_s,
            line_flags,
            samples,
        })
    }
}

impl Drop for Explorer {
    fn drop(&mut self) {
        unsafe { lab_paper_core_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Config, Vec<[f32; 4]>) {
        let c = Config {
            abi_version: 1,
            ny: 5,
            neta: 257,
            reserved: 0,
            ymax: 4.1,
            eta_min: -1.0,
            eta_max: 1.0,
            h: 1e-8,
            lambda: 1e18,
            log_pstar: 15.0,
        };
        let table = (0..c.ny)
            .flat_map(|_| {
                (0..c.neta).map(|j| {
                    let eta = -1.0 + 2.0 * j as f64 / (c.neta - 1) as f64;
                    let u = (4.0 * eta + 0.05) as f32;
                    [u, u, 4.0, -3.0]
                })
            })
            .collect();
        (c, table)
    }

    fn bytes(c: &Config, table: &[[f32; 4]]) -> Vec<u8> {
        let mut bytes = b"PCP1".to_vec();
        for v in [c.abi_version, c.ny, c.neta] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [c.ymax, c.eta_min, c.eta_max, c.h, c.lambda, c.log_pstar] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for row in table {
            for v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes
    }

    fn probe(c: &Config, table: &[[f32; 4]], head: f64, step: f64) -> ([f64; 3], u32) {
        let mut point = [0.; 3];
        let mut valid = 0;
        let mut error = [0 as c_char; 512];
        let status = unsafe {
            lab_paper_core_path_evaluate(
                c,
                table.as_ptr().cast(),
                table.len(),
                0,
                1,
                head,
                step,
                point.as_mut_ptr(),
                &mut valid,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error).unwrap();
        (point, valid)
    }

    #[test]
    fn paper_core_header_and_budget_validation_cpu() {
        assert_eq!(std::mem::size_of::<Config>(), 64);
        assert_eq!(std::mem::size_of::<Metrics>(), 64);
        let (c, t) = fixture();
        let b = bytes(&c, &t);
        assert_eq!(parse(&b).unwrap().1, t);
        assert!(parse(&b[..b.len() - 1]).is_err());
        assert!(parse(b"PCP1").is_err());
        assert_eq!(layout(0., 256, 24).unwrap(), 32);
        assert_eq!(layout(2., 256, 24).unwrap(), 256);
        assert!(layout(f64::NAN, 256, 24).is_err());
        assert!(layout(81., 256, 24).is_err());
        assert!(layout(1., 257, 24).is_err());
        assert!(layout(1., 256, 49).is_err());
    }

    #[test]
    fn paper_core_native_material_motion_and_refinement_cpu() {
        let (c, t) = fixture();
        let (a, va) = probe(&c, &t, 0., INTEGRATION_STEP);
        let (b, vb) = probe(&c, &t, 0.4, INTEGRATION_STEP);
        let (fine, vf) = probe(&c, &t, 0.4, 1. / 1024.);
        assert_eq!((va, vb, vf), (1, 1, 1));
        assert!(b[0] < a[0]);
        assert!(b[1] > a[1]);
        assert_eq!(b[2], a[2]);
        assert!((b[0] - fine[0]).abs() < 2e-6 && (b[1] - fine[1]).abs() < 2e-6);
    }

    #[test]
    #[ignore = "requires exclusive CUDA validation lock and computed PCP1 asset"]
    fn paper_core_gpu_frames_and_head_identity() {
        let path = std::env::var("PAPER_CORE_TABLE").expect("PAPER_CORE_TABLE required");
        let mut explorer = Explorer::new(path).unwrap();
        for s in [0., 0.4, 2., 80.] {
            let a = explorer.frame(s, 256, 24).unwrap();
            let b = explorer.frame(s, 256, 48).unwrap();
            assert_eq!(a.ids, b.ids);
            assert_eq!(a.line_flags, b.line_flags);
            for i in 0..a.paths as usize {
                assert_eq!(a.samples[i * 24 + 23], b.samples[i * 48 + 47]);
            }
            let replay = explorer.frame(s, 256, 24).unwrap();
            assert_eq!(a.samples, replay.samples);
        }
    }
}
