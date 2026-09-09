//! Verified computed leading-paper inner profiles, evaluated by a lazy CUDA owner.
//! This is not the fully corrected construction or an independent NS evolution.
use std::{
    fs::File,
    io::Read,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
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
use sha2::{Digest, Sha256};
use sim_lab::paper_core::{Explorer, Frame};
use tokio::sync::oneshot;

const TIMEOUT: Duration = Duration::from_secs(15);
const MAX_ASSET_BYTES: usize = 16 * 1024 * 1024;
const MAX_MANIFEST_BYTES: usize = 512 * 1024;
const MAX_HEADER_BYTES: usize = 1024 * 1024;
const MAX_SAMPLES: usize = 8192 * 48;
const COHORT_INTERVAL: f64 = 0.25;
const COHORT_LIFETIME: f64 = 2.0;
const TRAIL_WINDOW: f64 = 0.5;
const LIMITATIONS: [&str; 6] = [
    "Computed leading paper inner-core animation, not the fully corrected paper solution or an independently evolved Navier–Stokes simulation.",
    "The exterior joining, higher backgrounds, oscillatory corrections and final smooth forcing are absent.",
    "The conservative amplitude C makes the positive physical swirl underflow; transport explicitly approximates that unresolved swirl by zero, without substituting a Gaussian.",
    "The rounded leading field has an unforced raw axial Navier–Stokes operator of 2.3694477514120723 at physical [0,0,0.1], tau=1; no forcing is subtracted. This is not a full forced-equation pass.",
    "Massless dye cohorts follow the computed table's material equations only inside the bounded inner domain and stop on exit; they are not fluid mass or an exterior continuation.",
    "Playback ends at S=80, before the singular time. Finite samples, a table interpolation and graphics do not establish infinite velocity or the complete construction.",
];

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameRequest {
    s: f64,
    #[serde(default = "default_count")]
    count: u32,
    #[serde(default = "default_vertices")]
    vertices_per_line: u32,
}
fn default_count() -> u32 {
    1024
}
fn default_vertices() -> u32 {
    24
}
impl FrameRequest {
    fn validate(self) -> Result<Self, ApiError> {
        if !self.s.is_finite() || !(0.0..=80.0).contains(&self.s) {
            return Err(ApiError::invalid("s must be finite and in [0,80]"));
        }
        if !(256..=8192).contains(&self.count)
            || self.count % 8 != 0
            || !(16..=48).contains(&self.vertices_per_line)
        {
            return Err(ApiError::invalid(
                "require count 256..8192 in multiples of 8 and 16..48 vertices per line",
            ));
        }
        Ok(self)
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
        (self.0, Json(json!({"error":self.1}))).into_response()
    }
}

#[derive(Debug)]
struct Asset {
    bytes: Vec<u8>,
    manifest: Value,
    binary_sha256: String,
    manifest_sha256: String,
    ny: u32,
    neta: u32,
    ymax: f64,
    eta_min: f64,
    eta_max: f64,
    h: f64,
    lambda: f64,
    log_pstar: f64,
    j0: f64,
}

fn bounded_read(path: &Path, limit: usize) -> anyhow::Result<Vec<u8>> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() <= limit as u64,
        "profile asset is not a bounded regular file"
    );
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take((limit + 1) as u64).read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() <= limit,
        "profile asset grew beyond its size limit"
    );
    Ok(bytes)
}

fn numeric(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .filter(|v| v.is_finite())
}

fn verify_asset(binary: Vec<u8>, manifest_bytes: &[u8]) -> anyhow::Result<Asset> {
    anyhow::ensure!(
        binary.len() <= MAX_ASSET_BYTES && manifest_bytes.len() <= MAX_MANIFEST_BYTES,
        "profile asset exceeds bounds"
    );
    let manifest: Value = serde_json::from_slice(manifest_bytes)?;
    anyhow::ensure!(
        manifest["schema_version"] == 1,
        "unsupported paper profile manifest schema"
    );
    let digest = format!("{:x}", Sha256::digest(&binary));
    anyhow::ensure!(
        manifest["binary_sha256"].as_str() == Some(digest.as_str()),
        "paper profile SHA256 mismatch"
    );
    anyhow::ensure!(
        manifest["binary_bytes"].as_u64() == Some(binary.len() as u64),
        "paper profile byte count mismatch"
    );
    for name in ["source_provenance", "qualification", "grid", "parameters"] {
        anyhow::ensure!(
            manifest[name].is_object(),
            "paper profile manifest missing {name}"
        );
    }
    let qualification = &manifest["qualification"];
    anyhow::ensure!(
        qualification["full_corrected_ns"] == false
            && qualification["theorem_qualified"] == false
            && qualification["normalized_profile_checks_pass"] == true
            && qualification["transport_export_pass"] == true,
        "paper profile qualification is absent, inconsistent or insufficient for transport"
    );
    anyhow::ensure!(
        manifest["limitations"]
            .as_array()
            .is_some_and(|items| !items.is_empty()
                && items
                    .iter()
                    .all(|item| item.as_str().is_some_and(|text| !text.is_empty()))),
        "paper profile limitations are missing"
    );
    anyhow::ensure!(
        binary.len() >= 64 && &binary[..4] == b"PCP1",
        "invalid paper profile magic/header"
    );
    let word =
        |at: usize| u32::from_le_bytes(binary[at..at + 4].try_into().expect("bounded header"));
    let scalar =
        |at: usize| f64::from_le_bytes(binary[at..at + 8].try_into().expect("bounded header"));
    anyhow::ensure!(word(4) == 1, "unsupported paper table version");
    let (ny, neta) = (word(8), word(12));
    anyhow::ensure!(
        (2..=4096).contains(&ny) && (2..=4096).contains(&neta),
        "invalid profile table dimensions"
    );
    let rows = (ny as usize)
        .checked_mul(neta as usize)
        .ok_or_else(|| anyhow::anyhow!("table dimensions overflow"))?;
    anyhow::ensure!(
        64 + rows * 16 == binary.len(),
        "paper table shape/length mismatch"
    );
    let (ymax, eta_min, eta_max, h, lambda, log_pstar) = (
        scalar(16),
        scalar(24),
        scalar(32),
        scalar(40),
        scalar(48),
        scalar(56),
    );
    anyhow::ensure!(
        [ymax, eta_min, eta_max, h, lambda, log_pstar]
            .iter()
            .all(|v| v.is_finite())
            && ymax > 0.0
            && ymax <= 4.1
            && eta_min >= -1.0
            && eta_min <= -0.98
            && eta_max <= 1.0
            && eta_max >= 0.98
            && h > 0.0
            && h <= 0.01
            && lambda >= 1.0,
        "invalid paper table domain/parameters"
    );
    for (name, expected) in [("h", h), ("Lambda", lambda), ("log_pstar", log_pstar)] {
        anyhow::ensure!(
            numeric(&manifest["parameters"][name]) == Some(expected),
            "manifest/header mismatch: {name}"
        );
    }
    let j0 = numeric(&manifest["parameters"]["j0"])
        .ok_or_else(|| anyhow::anyhow!("missing finite j0"))?;
    anyhow::ensure!(j0 > 0.0 && j0 <= 0.05, "invalid axis j0");
    for row in binary[64..].chunks_exact(16) {
        for field in 0..4 {
            let value =
                f32::from_le_bytes(row[field * 4..field * 4 + 4].try_into().expect("fixed row"));
            anyhow::ensure!(
                value.is_finite() && (field != 3 || value < 0.0),
                "nonfinite table or nonnegative normalized pressure"
            );
        }
    }
    Ok(Asset {
        bytes: binary,
        manifest,
        binary_sha256: digest,
        manifest_sha256: format!("{:x}", Sha256::digest(manifest_bytes)),
        ny,
        neta,
        ymax,
        eta_min,
        eta_max,
        h,
        lambda,
        log_pstar,
        j0,
    })
}

fn load_asset(static_dir: &Path) -> anyhow::Result<Asset> {
    let dir = static_dir.join("singularity");
    verify_asset(
        bounded_read(&dir.join("paper-profile.bin"), MAX_ASSET_BYTES)?,
        &bounded_read(&dir.join("paper-profile.json"), MAX_MANIFEST_BYTES)?,
    )
}

trait Backend {
    fn frame(&mut self, request: FrameRequest) -> anyhow::Result<Frame>;
}
impl Backend for Explorer {
    fn frame(&mut self, request: FrameRequest) -> anyhow::Result<Frame> {
        Explorer::frame(self, request.s, request.count, request.vertices_per_line)
    }
}
type Factory = Arc<dyn Fn(&[u8]) -> anyhow::Result<Box<dyn Backend>> + Send + Sync>;
type Loader = Arc<dyn Fn() -> anyhow::Result<Asset> + Send + Sync>;
#[derive(Debug)]
struct Work {
    request: FrameRequest,
    deadline: Instant,
    reply: oneshot::Sender<Result<Bytes, String>>,
}
struct Inner {
    sender: OnceLock<Result<mpsc::SyncSender<Work>, String>>,
    assets: Arc<AssetStore>,
    factory: Factory,
    timeout: Duration,
}
struct AssetStore {
    asset: OnceLock<Result<Arc<Asset>, String>>,
    loader: Loader,
}
impl AssetStore {
    fn asset(&self) -> Result<Arc<Asset>, String> {
        self.asset
            .get_or_init(|| {
                (self.loader)()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            })
            .clone()
    }
}

#[derive(Clone)]
pub struct PaperCoreRegistry(Arc<Inner>);
impl PaperCoreRegistry {
    pub fn new(static_dir: PathBuf) -> Self {
        Self::with_parts(
            Arc::new(move || load_asset(&static_dir)),
            Arc::new(|bytes| Ok(Box::new(Explorer::from_bytes(bytes)?))),
            TIMEOUT,
        )
    }
    fn with_parts(loader: Loader, factory: Factory, timeout: Duration) -> Self {
        Self(Arc::new(Inner {
            sender: OnceLock::new(),
            assets: Arc::new(AssetStore {
                asset: OnceLock::new(),
                loader,
            }),
            factory,
            timeout,
        }))
    }
    fn sender(&self) -> Result<&mpsc::SyncSender<Work>, ApiError> {
        self.0
            .sender
            .get_or_init(|| {
                let (sender, receiver) = mpsc::sync_channel::<Work>(2);
                // Do not capture Inner: it owns the sender, which would keep the
                // receive loop alive forever after every registry has been dropped.
                let assets = self.0.assets.clone();
                let factory = self.0.factory.clone();
                std::thread::Builder::new()
                    .name("paper-core-cuda".into())
                    .spawn(move || {
                        // Factory, CUDA calls, failure recovery and destruction stay on
                        // this owner thread. Verified bytes are passed directly, not reread.
                        let mut backend: Option<Box<dyn Backend>> = None;
                        while let Ok(work) = receiver.recv() {
                            if work.reply.is_closed() || Instant::now() >= work.deadline {
                                continue;
                            }
                            let start = Instant::now();
                            let result =
                                catch_unwind(AssertUnwindSafe(|| -> anyhow::Result<Bytes> {
                                    let asset = assets.asset().map_err(anyhow::Error::msg)?;
                                    if work.reply.is_closed() || Instant::now() >= work.deadline {
                                        anyhow::bail!(
                                            "queued paper frame expired before CUDA initialization"
                                        );
                                    }
                                    if backend.is_none() {
                                        backend = Some(factory(&asset.bytes)?);
                                    }
                                    if work.reply.is_closed() || Instant::now() >= work.deadline {
                                        anyhow::bail!(
                                            "paper frame expired during backend initialization"
                                        );
                                    }
                                    let frame = backend
                                        .as_mut()
                                        .expect("initialized above")
                                        .frame(work.request)?;
                                    encode_frame(
                                        &asset,
                                        work.request,
                                        frame,
                                        start.elapsed().as_secs_f64() * 1000.0,
                                    )
                                }))
                                .map_err(|_| {
                                    "paper-core CUDA worker panicked; frame discarded".to_string()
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
    async fn evaluate(&self, request: FrameRequest) -> Result<Bytes, ApiError> {
        let request = request.validate()?;
        let (reply, receive) = oneshot::channel();
        self.sender()?
            .try_send(Work {
                request,
                deadline: Instant::now() + self.0.timeout,
                reply,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => ApiError(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Paper-core GPU queue is full; retry after the current frame".into(),
                ),
                mpsc::TrySendError::Disconnected(_) => {
                    ApiError::unavailable("Paper-core GPU owner is unavailable")
                }
            })?;
        match tokio::time::timeout(self.0.timeout,receive).await {
            Ok(Ok(Ok(bytes))) => Ok(bytes),
            Ok(Ok(Err(error))) => Err(ApiError::unavailable(error)),
            Ok(Err(_)) => Err(ApiError::unavailable("Paper-core evaluation was cancelled")),
            Err(_) => Err(ApiError(StatusCode::GATEWAY_TIMEOUT,"Paper-core frame timed out; queued work is cancelled, but an executing CUDA call may finish".into())),
        }
    }
    async fn metadata(&self) -> Result<Value, ApiError> {
        let assets = self.0.assets.clone();
        let asset = tokio::task::spawn_blocking(move || assets.asset())
            .await
            .map_err(|error| ApiError::unavailable(error.to_string()))?
            .map_err(ApiError::unavailable)?;
        Ok(metadata(&asset))
    }
}

fn metadata(asset: &Asset) -> Value {
    let mut result = json!({"version":1,"model":"paper_inner_core","backend":"cuda",
        "title":"Computed paper inner core","mode":"computed_leading_paper_inner_core_animation",
        "full_corrected_ns":false,"theorem_qualified":false,"independent_pde_evolution":false,
        "h":asset.h,"Lambda":asset.lambda,"log_pstar":asset.log_pstar,"j0":asset.j0,
        "s_range":[0,80],"max_samples":MAX_SAMPLES,"count_range":[256,8192],"count_multiple":8,
        "vertices_range":[16,48],"default_count":default_count(),"default_vertices_per_line":default_vertices()});
    let transport = json!({"frame_endpoint":"/api/singularity/paper/frame","magic":"PCF1","record_floats":8,
        "record_fields":["core_x","core_y","core_z","historical_log10_speed","historical_signed_axial_scaled","historical_log10_negative_pressure","age","valid"],
        "cohort_interval":COHORT_INTERVAL,"cohort_lifetime":COHORT_LIFETIME,"trail_window":TRAIL_WINDOW,
        "integration_step_s":1.0/256.0,"integration":"rk4_material_paper_similarity_log_clock",
        "identity":"cohort_index*1024+seed_index; stable across count changes",
        "coordinate_epoch":"historical world positions divided by display-time core scales",
        "quantity_epoch":"historical_sample_time","axis_probe":"r=0,z=0; uz=j0*exp((.5+h)*s)",
        "admissible_Y":[0,asset.ymax],"admissible_eta":[-0.98,0.98],
        "line_flag_bits":{"exited_domain":1,"invalid_numerical":2}});
    let scientific = json!({"table":{"schema_version":1,"ny":asset.ny,"neta":asset.neta,"y_max":asset.ymax,
            "eta_min":asset.eta_min,"eta_max":asset.eta_max,"binary_bytes":asset.bytes.len(),
            "binary_sha256":asset.binary_sha256,"manifest_sha256":asset.manifest_sha256},
        "source_provenance":asset.manifest["source_provenance"],"qualification":asset.manifest["qualification"],
        "parameters":asset.manifest["parameters"],"export_grid":asset.manifest["grid"],
        "limitations":LIMITATIONS,"profile_limitations":asset.manifest["limitations"],
        "unforced_raw_ns_probe":{"physical_point":[0,0,0.1],"tau":1,"axial_operator":2.3694477514120723,
            "axial_operator_refinements":[2.3691037770049378,2.3694464127246113,2.3694477514120723],
            "omitted_axial_viscosity":2.36944775666207,"forcing_subtracted":false},
        "sources":{"paper":"https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf",
            "formalization":"https://github.com/openai/NavierStokesAndEuler"}});
    let output = result.as_object_mut().expect("object metadata");
    for chunk in [transport, scientific] {
        if let Value::Object(fields) = chunk {
            output.extend(fields);
        }
    }
    result
}

fn encode_frame(
    asset: &Asset,
    request: FrameRequest,
    frame: Frame,
    compute_ms: f64,
) -> anyhow::Result<Bytes> {
    let paths = frame.paths as usize;
    let vertices = frame.vertices_per_line as usize;
    let current_cohort = (request.s / COHORT_INTERVAL).floor() as u64;
    let first_cohort = current_cohort.saturating_sub(7);
    let seeds = u64::from(request.count / 8);
    let expected_paths = ((current_cohort - first_cohort + 1) * seeds) as usize;
    anyhow::ensure!(
        frame.s == request.s
            && frame.requested_count == request.count
            && frame.vertices_per_line == request.vertices_per_line
            && paths == expected_paths
            && paths
                .checked_mul(vertices)
                .is_some_and(|n| n == frame.samples.len() && n <= MAX_SAMPLES),
        "paper frame request/shape mismatch"
    );
    anyhow::ensure!(
        [frame.tau, frame.radial_scale, frame.axial_scale]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
            && compute_ms.is_finite()
            && compute_ms >= 0.0,
        "nonfinite paper frame diagnostics"
    );
    let tau = (-request.s).exp();
    let radial = (tau / asset.lambda).sqrt();
    let axial = tau.powf(0.5 - asset.h);
    for (actual, expected) in [
        (frame.tau, tau),
        (frame.radial_scale, radial),
        (frame.axial_scale, axial),
    ] {
        anyhow::ensure!(
            (actual / expected - 1.0).abs() <= 1e-12,
            "inconsistent paper clock/scales"
        );
    }
    anyhow::ensure!(
        [
            frame.ids.len(),
            frame.birth_s.len(),
            frame.trail_start_s.len(),
            frame.line_flags.len()
        ]
        .iter()
        .all(|length| *length == paths),
        "paper identity/history array length mismatch"
    );
    let mut valid_vertices = 0usize;
    let mut exited_paths = 0usize;
    for line in 0..paths {
        let birth = frame.birth_s[line];
        let start = frame.trail_start_s[line];
        let cohort = (frame.ids[line] / 1024) as f64;
        let seed = frame.ids[line] % 1024;
        let expected_id = (first_cohort + line as u64 / seeds) * 1024 + line as u64 % seeds;
        anyhow::ensure!(
            birth.is_finite()
                && start.is_finite()
                && birth >= 0.0
                && birth <= request.s
                && request.s - birth < COHORT_LIFETIME + 1e-12
                && start >= birth
                && start <= request.s
                && (start - (birth.max(request.s - TRAIL_WINDOW))).abs() <= 1e-12
                && frame.ids[line] == expected_id
                && birth == cohort * COHORT_INTERVAL
                && seed < seeds
                && (line == 0 || frame.ids[line] > frame.ids[line - 1]),
            "invalid paper identity/birth/history"
        );
        let flags = frame.line_flags[line];
        anyhow::ensure!(
            flags & !1 == 0,
            "paper frame reports invalid numerical path flags"
        );
        exited_paths += usize::from(flags & 1 != 0);
        let mut ended = false;
        for (vertex, record) in frame.samples[line * vertices..(line + 1) * vertices]
            .iter()
            .enumerate()
        {
            anyhow::ensure!(
                record.iter().all(|value| value.is_finite())
                    && (record[7] == 0.0 || record[7] == 1.0),
                "nonfinite or invalid paper vertex"
            );
            if record[7] == 0.0 {
                ended = true;
                continue;
            }
            anyhow::ensure!(!ended, "paper path becomes valid after exit");
            anyhow::ensure!(
                record[..3].iter().all(|value| value.abs() <= 64.0),
                "paper path leaves the bounded display coordinates"
            );
            let age = start + (request.s - start) * vertex as f64 / (vertices - 1) as f64 - birth;
            anyhow::ensure!(
                (f64::from(record[6]) - age).abs() <= 2e-6,
                "paper sample age mismatch"
            );
            valid_vertices += 1;
        }
        anyhow::ensure!(
            !ended || flags & 1 != 0,
            "invalid vertices without a domain exit flag"
        );
    }
    anyhow::ensure!(
        frame.valid_vertices as usize == valid_vertices
            && frame.exited_paths as usize == exited_paths,
        "paper aggregate path diagnostics mismatch"
    );
    anyhow::ensure!(
        frame.live_heads as usize + exited_paths == paths,
        "paper live-head count mismatch"
    );
    let growth_log = (0.5 + asset.h) * request.s;
    let uz = asset.j0 * growth_log.exp();
    let mut info = metadata(asset);
    let object = info.as_object_mut().expect("object metadata");
    for (key,value) in json!({"s":frame.s,"tau":frame.tau,"radial_scale":frame.radial_scale,"axial_scale":frame.axial_scale,
        "paths":frame.paths,"lines":frame.paths,"vertices_per_line":frame.vertices_per_line,
        "requested_count":frame.requested_count,"exited_paths":frame.exited_paths,"valid_vertices":frame.valid_vertices,"live_heads":frame.live_heads,
        "ids":frame.ids,"birth_s":frame.birth_s,"trail_start_s":frame.trail_start_s,"line_flags":frame.line_flags,
        "axis_eulerian_uz":uz,"axis_eulerian_log10_abs_uz":asset.j0.log10()+growth_log/std::f64::consts::LN_10,
        "axis_axial_growth_ratio":growth_log.exp(),"axis_axial_growth_log10":growth_log/std::f64::consts::LN_10,
        "radial_scale_log10":frame.radial_scale.log10(),"axial_scale_log10":frame.axial_scale.log10(),
        "compute_ms":compute_ms,"timing_scope":"Owner wall time including lazy CUDA initialization, material integration and transfer; excludes encoding and HTTP"})
        .as_object().expect("frame object") { object.insert(key.clone(),value.clone()); }
    let mut header = serde_json::to_vec(&info)?;
    header.resize(header.len().next_multiple_of(4), b' ');
    anyhow::ensure!(
        header.len() <= MAX_HEADER_BYTES,
        "paper frame metadata exceeds bound"
    );
    let mut packet = Vec::with_capacity(8 + header.len() + frame.samples.len() * 32);
    packet.extend_from_slice(b"PCF1");
    packet.extend_from_slice(&(header.len() as u32).to_le_bytes());
    packet.extend_from_slice(&header);
    for sample in frame.samples {
        for value in sample {
            packet.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(Bytes::from(packet))
}

async fn info(State(state): State<Arc<crate::app::AppState>>) -> Result<Json<Value>, ApiError> {
    Ok(Json(state.paper_core.metadata().await?))
}
async fn frame(
    State(state): State<Arc<crate::app::AppState>>,
    Json(request): Json<FrameRequest>,
) -> Result<impl IntoResponse, ApiError> {
    Ok((
        [
            (header::CONTENT_TYPE, "application/octet-stream"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        state.paper_core.evaluate(request).await?,
    ))
}
pub fn router() -> Router<Arc<crate::app::AppState>> {
    Router::new()
        .route("/api/singularity/paper", get(info))
        .route("/api/singularity/paper/frame", post(frame))
        .layer(DefaultBodyLimit::max(1024))
}

#[cfg(test)]
#[path = "paper_core_tests.rs"]
mod tests;
