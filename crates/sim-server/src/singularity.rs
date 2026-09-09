//! Bounded, on-demand CUDA evaluation of an explicitly prescribed illustration.
//! This module does not advance the Navier–Stokes equations or own lab sessions.
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Value, json};
use sim_lab::singularity::{Explorer, Frame, PathFrame};
use tokio::sync::oneshot;

const TIMEOUT: Duration = Duration::from_secs(15);
const MAX_SAMPLES: u32 = 131_072;
const LIMITATIONS: [&str; 6] = [
    "Prescribed Gaussian scaling illustration, not the paper's solution or an independently evolved Navier–Stokes simulation.",
    "The model is divergence-free, but starts with nonzero flow and requires singular forcing approaching T; it does not reproduce smooth-forced blowup.",
    "The paper's profiles, oscillatory corrections, and smooth external forcing are not implemented.",
    "Lines are instantaneous streamlines, not trajectories of material particles. Geometry is sampled in rescaled coordinates.",
    "All quantities use normalized model units with unit density. No pressure field is computed.",
    "Playback stops at s=12, strictly before T. Sampled maxima and finite-resolution graphics do not establish a singularity.",
];

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameRequest {
    s: f64,
    #[serde(default = "default_lines")]
    lines: u32,
    #[serde(default = "default_vertices")]
    vertices_per_line: u32,
}
fn default_lines() -> u32 {
    256
}
fn default_vertices() -> u32 {
    128
}

impl FrameRequest {
    fn validate(self) -> Result<Self, ApiError> {
        if !self.s.is_finite() || !(0.0..=12.0).contains(&self.s) {
            return Err(ApiError::invalid("s must be finite and between 0 and 12"));
        }
        if !(8..=1024).contains(&self.lines)
            || !(16..=256).contains(&self.vertices_per_line)
            || self
                .lines
                .checked_mul(self.vertices_per_line)
                .is_none_or(|n| n > MAX_SAMPLES)
        {
            return Err(ApiError::invalid(
                "require 8..1024 lines, 16..256 vertices per line, and at most 131072 total vertices",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PathRequest {
    s: f64,
    #[serde(default = "default_paths")]
    count: u32,
    #[serde(default = "default_history_vertices")]
    vertices_per_line: u32,
}
fn default_paths() -> u32 {
    384
}
fn default_history_vertices() -> u32 {
    32
}
impl PathRequest {
    fn validate(self) -> Result<Self, ApiError> {
        if !self.s.is_finite() || !(0.0..=12.0).contains(&self.s) {
            return Err(ApiError::invalid("s must be finite and between 0 and 12"));
        }
        if !(12..=1536).contains(&self.count)
            || self.count % 12 != 0
            || !(16..=64).contains(&self.vertices_per_line)
        {
            return Err(ApiError::invalid(
                "require 12..1536 tracer slots in multiples of 12, and 16..64 trail vertices",
            ));
        }
        Ok(self)
    }
}
#[derive(Clone, Copy)]
enum Evaluation {
    Streamlines(FrameRequest),
    Pathlines(PathRequest),
}
impl Evaluation {
    fn validate(self) -> Result<Self, ApiError> {
        match self {
            Self::Streamlines(request) => Ok(Self::Streamlines(request.validate()?)),
            Self::Pathlines(request) => Ok(Self::Pathlines(request.validate()?)),
        }
    }
}

#[derive(Debug)]
struct ApiError(StatusCode, String);
impl ApiError {
    fn invalid(message: &str) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }
    fn unavailable(message: impl Into<String>) -> Self {
        Self(StatusCode::SERVICE_UNAVAILABLE, message.into())
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

trait Backend {
    fn frame(&mut self, request: FrameRequest) -> anyhow::Result<Frame>;
    fn pathlines(&mut self, request: PathRequest) -> anyhow::Result<PathFrame>;
}
impl Backend for Explorer {
    fn frame(&mut self, request: FrameRequest) -> anyhow::Result<Frame> {
        Explorer::frame(self, request.s, request.lines, request.vertices_per_line)
    }
    fn pathlines(&mut self, request: PathRequest) -> anyhow::Result<PathFrame> {
        Explorer::pathlines(self, request.s, request.count, request.vertices_per_line)
    }
}
type Factory = Arc<dyn Fn() -> anyhow::Result<Box<dyn Backend>> + Send + Sync>;
struct Work {
    request: Evaluation,
    deadline: Instant,
    reply: oneshot::Sender<Result<Bytes, String>>,
}
struct Inner {
    sender: OnceLock<Result<mpsc::SyncSender<Work>, String>>,
    factory: Factory,
}

#[derive(Clone)]
pub struct ExplorerRegistry(Arc<Inner>);
impl Default for ExplorerRegistry {
    fn default() -> Self {
        Self::with_factory(Arc::new(|| Ok(Box::new(Explorer::new()?))))
    }
}
impl ExplorerRegistry {
    fn with_factory(factory: Factory) -> Self {
        Self(Arc::new(Inner {
            sender: OnceLock::new(),
            factory,
        }))
    }

    fn sender(&self) -> Result<&mpsc::SyncSender<Work>, ApiError> {
        self.0
            .sender
            .get_or_init(|| {
                let (sender, receiver) = mpsc::sync_channel::<Work>(2);
                let factory = self.0.factory.clone();
                std::thread::Builder::new()
                    .name("singularity-cuda".into())
                    .spawn(move || {
                        // CUDA handles are created, used, recovered and dropped on this
                        // one owner thread. No GPU initialization on GET or invalid POST.
                        let mut backend: Option<Box<dyn Backend>> = None;
                        while let Ok(work) = receiver.recv() {
                            if work.reply.is_closed() || Instant::now() >= work.deadline {
                                continue;
                            }
                            let start = Instant::now();
                            let result =
                                catch_unwind(AssertUnwindSafe(|| -> anyhow::Result<Bytes> {
                                    if backend.is_none() {
                                        backend = Some(factory()?);
                                    }
                                    let backend = backend.as_mut().expect("initialized above");
                                    match work.request {
                                        Evaluation::Streamlines(request) => {
                                            let frame = backend.frame(request)?;
                                            encode_frame(
                                                frame,
                                                start.elapsed().as_secs_f64() * 1000.0,
                                            )
                                        }
                                        Evaluation::Pathlines(request) => {
                                            let paths = backend.pathlines(request)?;
                                            encode_paths(
                                                paths,
                                                start.elapsed().as_secs_f64() * 1000.0,
                                            )
                                        }
                                    }
                                }))
                                .map_err(|_| {
                                    "CUDA illustration worker panicked; evaluation was discarded"
                                        .to_string()
                                })
                                .and_then(|result| result.map_err(|error| error.to_string()));
                            if result.is_err() {
                                backend = None;
                            }
                            let _ = work.reply.send(result);
                        }
                    })
                    .map_err(|error| error.to_string())?;
                Ok(sender)
            })
            .as_ref()
            .map_err(|error| ApiError::unavailable(error.clone()))
    }

    async fn frame(&self, request: FrameRequest) -> Result<Bytes, ApiError> {
        self.evaluate(Evaluation::Streamlines(request)).await
    }

    async fn evaluate(&self, request: Evaluation) -> Result<Bytes, ApiError> {
        let request = request.validate()?;
        let (reply, receive) = oneshot::channel();
        self.sender()?
            .try_send(Work {
                request,
                deadline: Instant::now() + TIMEOUT,
                reply,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => ApiError(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Illustration GPU queue is full; retry after the current frame".into(),
                ),
                mpsc::TrySendError::Disconnected(_) => {
                    ApiError::unavailable("Illustration GPU worker is unavailable")
                }
            })?;
        match tokio::time::timeout(TIMEOUT, receive).await {
            Ok(Ok(Ok(bytes))) => Ok(bytes),
            Ok(Ok(Err(error))) => Err(ApiError::unavailable(error)),
            Ok(Err(_)) => Err(ApiError::unavailable("Illustration evaluation was cancelled")),
            Err(_) => Err(ApiError(StatusCode::GATEWAY_TIMEOUT, "Illustration evaluation timed out; queued work is cancelled, but an executing CUDA call may finish".into())),
        }
    }
}

fn encode_frame(frame: Frame, compute_ms: f64) -> anyhow::Result<Bytes> {
    anyhow::ensure!(
        frame.truncated_lines <= frame.lines,
        "invalid truncated-line count"
    );
    anyhow::ensure!(
        [
            frame.s,
            frame.tau,
            frame.lr,
            frame.lz,
            frame.velocity_scale,
            frame.omega_scale,
            frame.kinetic_energy,
            frame.max_speed,
            frame.max_vorticity,
            compute_ms
        ]
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0),
        "invalid illustration diagnostics"
    );
    anyhow::ensure!(
        [
            frame.tau,
            frame.lr,
            frame.lz,
            frame.velocity_scale,
            frame.omega_scale
        ]
        .iter()
        .all(|value| *value > 0.0),
        "invalid illustration scales"
    );
    FrameRequest {
        s: frame.s,
        lines: frame.lines,
        vertices_per_line: frame.vertices_per_line,
    }
    .validate()
    .map_err(|error| anyhow::anyhow!("invalid illustration frame: {}", error.1))?;
    anyhow::ensure!(
        frame.samples.len() == frame.lines as usize * frame.vertices_per_line as usize,
        "invalid illustration sample count"
    );
    anyhow::ensure!(
        frame.samples.len() <= MAX_SAMPLES as usize,
        "illustration sample budget exceeded"
    );
    anyhow::ensure!(
        frame
            .samples
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "nonfinite illustration sample"
    );
    let metadata = json!({
        "version": 1, "model": "gaussian_core_illustration", "backend": "cuda",
        "s": frame.s, "tau": frame.tau, "lr": frame.lr, "lz": frame.lz,
        "velocity_scale": frame.velocity_scale, "omega_scale": frame.omega_scale,
        "kinetic_energy": frame.kinetic_energy,
        "max_speed": frame.max_speed, "max_vorticity": frame.max_vorticity,
        "lines": frame.lines, "vertices_per_line": frame.vertices_per_line,
        "compute_ms": compute_ms, "h": 0.005, "unit_density": 1,
        "timing_scope": "Owner wall time including CUDA evaluation, host transfer and sample maxima; excludes binary encoding and HTTP",
        "truncated_lines": frame.truncated_lines,
        "rescaled_bounds": [-3.5, -3.5, -3.5, 3.5, 3.5, 3.5],
        "limitations": LIMITATIONS,
    });
    packet(b"SGX1", metadata, frame.samples)
}

fn packet(magic: &[u8; 4], metadata: Value, samples: Vec<[f32; 8]>) -> anyhow::Result<Bytes> {
    let mut header = serde_json::to_vec(&metadata)?;
    header.resize(header.len().next_multiple_of(4), b' ');
    anyhow::ensure!(
        header.len() <= 131_072,
        "illustration metadata budget exceeded"
    );
    let mut bytes = Vec::with_capacity(8 + header.len() + samples.len() * 32);
    bytes.extend_from_slice(magic);
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&header);
    for sample in samples {
        for value in sample {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes.into())
}

fn encode_paths(paths: PathFrame, compute_ms: f64) -> anyhow::Result<Bytes> {
    let f = &paths.frame;
    let request = PathRequest {
        s: f.s,
        count: paths.requested_count,
        vertices_per_line: f.vertices_per_line,
    }
    .validate()
    .map_err(|error| anyhow::anyhow!("invalid pathline frame: {}", error.1))?;
    let seeds = request.count / 12;
    let newest = (f.s * 4.0).floor() as u32;
    let cohorts = (newest + 1).min(12);
    let first = (newest + 1).saturating_sub(12);
    anyhow::ensure!(
        paths.seeds_per_cohort == seeds && f.lines == cohorts * seeds && f.truncated_lines == 0,
        "invalid pathline cohort dimensions"
    );
    anyhow::ensure!(
        paths.ids.len() == f.lines as usize
            && paths.birth_s.len() == paths.ids.len()
            && paths.trail_start_s.len() == paths.ids.len(),
        "invalid pathline cohort metadata"
    );
    for (i, ((id, birth), trail_start)) in paths
        .ids
        .iter()
        .zip(&paths.birth_s)
        .zip(&paths.trail_start_s)
        .enumerate()
    {
        let cohort = first + i as u32 / seeds;
        anyhow::ensure!(
            *id == u64::from(cohort * seeds + i as u32 % seeds)
                && *birth == f64::from(cohort) * 0.25
                && trail_start.is_finite()
                && (*trail_start - birth.max(f.s - 0.6)).abs() < 1e-12,
            "invalid tracer identity or birth/history time"
        );
    }
    anyhow::ensure!(
        [
            f.tau,
            f.lr,
            f.lz,
            f.velocity_scale,
            f.omega_scale,
            f.kinetic_energy
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
            && [f.max_speed, f.max_vorticity, compute_ms]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0),
        "invalid pathline diagnostics"
    );
    anyhow::ensure!(
        f.samples.len() == f.lines as usize * f.vertices_per_line as usize
            && f.samples.len() <= MAX_SAMPLES as usize,
        "invalid pathline sample count"
    );
    anyhow::ensure!(
        f.samples.iter().all(|v| v.iter().all(|x| x.is_finite())
            && v[..3].iter().all(|x| x.abs() <= 32.0)
            && v[6] >= 0.0
            && v[7] >= 0.0),
        "nonfinite or out-of-bound pathline sample"
    );
    let mut limitations = LIMITATIONS.map(str::to_owned);
    limitations[3] = "Massless dye particles follow dx/dt=u through the prescribed time-dependent field. Cohorts are injected every 0.25 log-time units and retired at age 3; no fluid mass is created or modeled by this sampling. Trails are material path histories, not instantaneous streamlines.".into();
    let metadata = json!({
        "version":1,"model":"gaussian_core_illustration","backend":"cuda",
        "geometry":"material_pathlines","tangent_space":"world","quantity_epoch":"historical_sample_time",
        "s":f.s,"tau":f.tau,"lr":f.lr,"lz":f.lz,"velocity_scale":f.velocity_scale,
        "omega_scale":f.omega_scale,"kinetic_energy":f.kinetic_energy,"max_speed":f.max_speed,
        "max_vorticity":f.max_vorticity,"lines":f.lines,"vertices_per_line":f.vertices_per_line,
        "truncated_lines":0,"compute_ms":compute_ms,"h":0.005,"unit_density":1,
        "ids":paths.ids,"birth_s":paths.birth_s,"trail_start_s":paths.trail_start_s,
        "requested_count":paths.requested_count,"seeds_per_cohort":paths.seeds_per_cohort,
        "cohort_interval":0.25,"cohort_lifetime":3.0,"trail_window":0.6,
        "integration":"rk4_physical_pathline_log_clock","integration_step_s":0.0078125,
        "rescaled_bounds":[-32,-32,-32,32,32,32],
        "timing_scope":"Owner wall time including CUDA trajectory integration and host transfer; excludes binary encoding and HTTP",
        "limitations":limitations,
    });
    packet(b"SGP1", metadata, paths.frame.samples)
}

async fn info() -> Json<Value> {
    Json(json!({
        "version": 1, "model": "gaussian_core_illustration", "backend": "cuda",
        "title": "Singularity explorer", "mode": "prescribed_scaling_illustration",
        "h": 0.005, "s_range": [0, 12], "max_samples": MAX_SAMPLES,
        "initial_energy": std::f64::consts::PI.powf(1.5) * (5.0/8.0 + 3.0/32.0),
        "pathlines": {"endpoint":"/api/singularity/pathlines","magic":"SGP1",
            "count_range":[12,1536],"count_multiple":12,"vertices_range":[16,64],
            "cohort_interval":0.25,"cohort_lifetime":3.0,"trail_window":0.6,
            "description":"Material paths through the prescribed time-dependent field, not an independent fluid solver"},
        "limitations": LIMITATIONS,
        "sources": {
            "article": "https://openai.com/index/navier-stokes-solution/",
            "paper": "https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf",
            "formalization": "https://github.com/openai/NavierStokesAndEuler",
        },
    }))
}

async fn frame(
    State(state): State<Arc<crate::app::AppState>>,
    Json(request): Json<FrameRequest>,
) -> Result<impl IntoResponse, ApiError> {
    Ok((
        [(header::CONTENT_TYPE, "application/octet-stream")],
        state.singularity.frame(request).await?,
    ))
}

async fn pathlines(
    State(state): State<Arc<crate::app::AppState>>,
    Json(request): Json<PathRequest>,
) -> Result<impl IntoResponse, ApiError> {
    Ok((
        [(header::CONTENT_TYPE, "application/octet-stream")],
        state
            .singularity
            .evaluate(Evaluation::Pathlines(request))
            .await?,
    ))
}

pub fn router() -> Router<Arc<crate::app::AppState>> {
    Router::new()
        .route("/api/singularity/info", get(info))
        .route("/api/singularity/frame", post(frame))
        .route("/api/singularity/pathlines", post(pathlines))
        .layer(DefaultBodyLimit::max(1024))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn rejects_invalid_requests_and_preserves_finite_cutoff() {
        let good = FrameRequest {
            s: 12.0,
            lines: 512,
            vertices_per_line: 256,
        };
        assert!(good.validate().is_ok());
        for s in [-0.01, 12.001, f64::NAN, f64::INFINITY] {
            assert!(FrameRequest { s, ..good }.validate().is_err());
        }
        for (lines, vertices_per_line) in [
            (0, 128),
            (1025, 128),
            (1024, 256),
            (8, 15),
            (8, 257),
            (u32::MAX, u32::MAX),
        ] {
            assert!(
                FrameRequest {
                    lines,
                    vertices_per_line,
                    ..good
                }
                .validate()
                .is_err()
            );
        }
        assert!(serde_json::from_value::<FrameRequest>(json!({"s":0,"force":true})).is_err());
    }

    fn fixture() -> Frame {
        Frame {
            s: 0.0,
            tau: 1.0,
            lr: 1.0,
            lz: 1.0,
            velocity_scale: 1.0,
            omega_scale: 1.0,
            kinetic_energy: 1.0,
            max_speed: 1.0,
            max_vorticity: 1.0,
            lines: 8,
            vertices_per_line: 16,
            truncated_lines: 0,
            samples: vec![[0.25, 0.5, 0.75, 1.0, 0.0, 0.0, 1.0, 1.0]; 128],
        }
    }

    #[test]
    fn wire_format_is_aligned_little_endian_and_scientifically_labeled() {
        let bytes = encode_frame(fixture(), 0.5).unwrap();
        assert_eq!(&bytes[..4], b"SGX1");
        let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(length % 4, 0);
        assert_eq!(bytes.len(), 8 + length + 128 * 32);
        let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
        assert_eq!(header["backend"], "cuda");
        assert_eq!(header["model"], "gaussian_core_illustration");
        assert!(
            header["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value.as_str().unwrap().contains("singular forcing"))
        );
        let first = f32::from_le_bytes(bytes[8 + length..12 + length].try_into().unwrap());
        assert_eq!(first, 0.25);
    }

    #[test]
    fn wire_encoder_rejects_nonfinite_diagnostics_and_samples() {
        let mut frame = fixture();
        frame.max_speed = f64::NAN;
        assert!(encode_frame(frame, 1.0).is_err());
        let mut frame = fixture();
        frame.tau = 0.0;
        assert!(encode_frame(frame, 1.0).is_err());
        let mut frame = fixture();
        frame.samples[0][0] = f32::INFINITY;
        assert!(encode_frame(frame, 1.0).is_err());
        let mut frame = fixture();
        frame.samples.pop();
        assert!(encode_frame(frame, 1.0).is_err());
        assert!(encode_frame(fixture(), f64::NAN).is_err());
    }

    fn path_fixture() -> PathFrame {
        PathFrame {
            frame: fixture(),
            requested_count: 96,
            seeds_per_cohort: 8,
            ids: (0..8).collect(),
            birth_s: vec![0.0; 8],
            trail_start_s: vec![0.0; 8],
        }
    }

    #[test]
    fn pathline_requests_and_protocol_keep_births_clock_and_geometry_distinct() {
        for count in [0, 11, 13, 1537, u32::MAX] {
            assert!(
                PathRequest {
                    s: 0.0,
                    count,
                    vertices_per_line: 32
                }
                .validate()
                .is_err()
            );
        }
        for s in [f64::NAN, f64::INFINITY, -0.1, 12.001] {
            assert!(
                PathRequest {
                    s,
                    count: 384,
                    vertices_per_line: 32
                }
                .validate()
                .is_err()
            );
        }
        for vertices_per_line in [0, 15, 65, u32::MAX] {
            assert!(
                PathRequest {
                    s: 0.0,
                    count: 384,
                    vertices_per_line
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            PathRequest {
                s: 12.0,
                count: 1536,
                vertices_per_line: 64
            }
            .validate()
            .is_ok()
        );
        assert!(serde_json::from_value::<PathRequest>(json!({"s":0,"lines":384})).is_err());
        let bytes = encode_paths(path_fixture(), 0.5).unwrap();
        assert_eq!(&bytes[..4], b"SGP1");
        let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(length % 4, 0);
        let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
        assert_eq!(header["geometry"], "material_pathlines");
        assert_eq!(header["quantity_epoch"], "historical_sample_time");
        assert_eq!(header["requested_count"], 96);
        assert_eq!(header["lines"], 8, "Only the first cohort is born at s=0");
        assert_eq!(header["ids"][7], 7);
        assert_eq!(header["birth_s"][7], 0.0);
        assert_eq!(header["trail_start_s"][7], 0.0);
    }

    #[test]
    fn pathline_encoder_rejects_invalid_id_history_and_positions() {
        let mut paths = path_fixture();
        paths.ids[1] = 0;
        assert!(encode_paths(paths, 1.0).is_err());
        let mut paths = path_fixture();
        paths.birth_s[1] = 0.25;
        assert!(encode_paths(paths, 1.0).is_err());
        let mut paths = path_fixture();
        paths.trail_start_s[1] = f64::NAN;
        assert!(encode_paths(paths, 1.0).is_err());
        let mut paths = path_fixture();
        paths.frame.samples[0][0] = 33.0;
        assert!(encode_paths(paths, 1.0).is_err());
        let mut paths = path_fixture();
        paths.frame.samples[0][6] = -1.0;
        assert!(encode_paths(paths, 1.0).is_err());
        let mut paths = path_fixture();
        paths.frame.samples[0][0] = 10.0;
        assert!(
            encode_paths(paths, 1.0).is_ok(),
            "Historical world positions are not clipped to the current core box"
        );
    }

    #[tokio::test]
    async fn no_cuda_initialization_for_invalid_work_and_errors_are_recoverable() {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let registry = ExplorerRegistry::with_factory(Arc::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            anyhow::bail!("test device unavailable")
        }));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(
            registry
                .evaluate(Evaluation::Pathlines(PathRequest {
                    s: 0.0,
                    count: 1,
                    vertices_per_line: 32
                }))
                .await
                .is_err()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(
            registry
                .frame(FrameRequest {
                    s: -1.0,
                    lines: 256,
                    vertices_per_line: 128
                })
                .await
                .is_err()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        for expected in 1..=2 {
            let error = registry
                .frame(FrameRequest {
                    s: 0.0,
                    lines: 256,
                    vertices_per_line: 128,
                })
                .await
                .unwrap_err();
            assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
            assert!(error.1.contains("test device unavailable"));
            assert_eq!(calls.load(Ordering::SeqCst), expected);
        }
    }
}
