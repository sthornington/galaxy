use std::{path::PathBuf, sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    extract::{
        Path, Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{Request, StatusCode, header},
    middleware::{self, Next},
    response::IntoResponse,
    routing::{get, post},
};
use futures_util::StreamExt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sim_core::preview::{PREVIEW_PACKET_PREFIX_BYTES, PREVIEW_PACKET_VERSION};
use sim_core::{MergerPreset, SimulationConfig, built_in_presets, decode_preview_packet};
use tokio::io::AsyncWriteExt;
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tower_http::{
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};
use tracing::{error, warn};
use uuid::Uuid;

use crate::session::{
    ControlCommand, CreateSessionParams, MAX_STEP_SUBSTEPS, SessionCommand, SessionError,
    SessionRegistry, SessionSummary,
};

const PREVIEW_PARTICLE_BYTES: usize = 16;
const PREVIEW_DELTA_HEADER_BYTES: usize = 32;
const PREVIEW_DELTA_VERSION: u32 = 3;
const PREVIEW_DELTA_KEYFRAME_INTERVAL: u32 = 64;
const SOCKET_SEND_TIMEOUT: Duration = Duration::from_secs(10);
const FRAME_ACK_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_FRAME_VIEWERS: usize = crate::session::MAX_FRAME_VIEWERS;

#[derive(Default)]
struct PreviewDeltaEncoder {
    previous: Option<bytes::Bytes>,
    frames_since_keyframe: u32,
}

impl PreviewDeltaEncoder {
    /// Drops the delta reference so the next frame goes out as a keyframe;
    /// the client requests this when it cannot apply a delta.
    fn reset(&mut self) {
        self.previous = None;
        self.frames_since_keyframe = 0;
    }

    fn encode(&mut self, frame: &bytes::Bytes) -> bytes::Bytes {
        let encoded = self
            .previous
            .as_ref()
            .filter(|_| self.frames_since_keyframe < PREVIEW_DELTA_KEYFRAME_INTERVAL)
            .and_then(|previous| encode_preview_delta(previous, frame));

        self.previous = Some(frame.clone());
        if let Some(encoded) = encoded {
            self.frames_since_keyframe += 1;
            bytes::Bytes::from(encoded)
        } else {
            self.frames_since_keyframe = 0;
            frame.clone()
        }
    }
}

fn preview_frame_layout(frame: &[u8]) -> Option<(usize, u64, u32)> {
    if frame.len() < PREVIEW_PACKET_PREFIX_BYTES
        || &frame[..4] != b"GPKT"
        || u32::from_le_bytes(frame[4..8].try_into().ok()?) != PREVIEW_PACKET_VERSION
    {
        return None;
    }
    let count = u32::from_le_bytes(frame[16..20].try_into().ok()?) as usize;
    let expected =
        PREVIEW_PACKET_PREFIX_BYTES.checked_add(count.checked_mul(PREVIEW_PARTICLE_BYTES)?)?;
    if frame.len() != expected {
        return None;
    }
    let sequence = u64::from_le_bytes(frame[80..88].try_into().ok()?);
    let generation = u32::from_le_bytes(frame[88..92].try_into().ok()?);
    Some((count, sequence, generation))
}

fn signed_bits_required(max_magnitude: u32) -> u8 {
    if max_magnitude == 0 {
        1
    } else {
        (u32::BITS - max_magnitude.leading_zeros() + 1) as u8
    }
}

// A multiple of eight records ends on a byte boundary for every field width.
const DELTA_CHUNK_RECORDS: usize = 8192;
type PreviewRecord = [u8; PREVIEW_PARTICLE_BYTES];

fn preview_word(record: &PreviewRecord, field: usize) -> u16 {
    u16::from_le_bytes([record[2 * field], record[2 * field + 1]])
}

fn delta_maxima(previous: &[PreviewRecord], current: &[PreviewRecord]) -> Option<[u16; 7]> {
    let mut maxima = [0; 7];
    for (a, b) in previous.iter().zip(current) {
        // Component and reserved bytes have no delta encoding.
        if a[14..] != b[14..] {
            return None;
        }
        for (field, value) in maxima.iter_mut().enumerate() {
            *value = (*value).max(preview_word(a, field).abs_diff(preview_word(b, field)));
        }
    }
    Some(maxima)
}

fn pack_delta_chunk(
    previous: &[PreviewRecord],
    current: &[PreviewRecord],
    widths: &[u8; 7],
    out: &mut [u8],
) {
    let mut buffer = 0u32;
    let mut used = 0u8;
    let mut pos = 0;
    for (a, b) in previous.iter().zip(current) {
        for (field, &bits) in widths.iter().enumerate() {
            let diff = i32::from(preview_word(b, field)) - i32::from(preview_word(a, field));
            buffer |= ((diff as u32) & ((1 << bits) - 1)) << used;
            used += bits;
            while used >= 8 {
                out[pos] = buffer as u8;
                pos += 1;
                buffer >>= 8;
                used -= 8;
            }
        }
    }
    if used != 0 {
        out[pos] = buffer as u8;
    }
}

fn encode_preview_delta(previous: &[u8], current: &[u8]) -> Option<Vec<u8>> {
    let (previous_count, previous_sequence, previous_generation) = preview_frame_layout(previous)?;
    let (current_count, _, current_generation) = preview_frame_layout(current)?;
    if previous_count != current_count || previous_generation != current_generation {
        return None;
    }

    let (old, _) = previous[PREVIEW_PACKET_PREFIX_BYTES..].as_chunks::<PREVIEW_PARTICLE_BYTES>();
    let (new, _) = current[PREVIEW_PACKET_PREFIX_BYTES..].as_chunks::<PREVIEW_PARTICLE_BYTES>();
    let maxima = if current_count <= DELTA_CHUNK_RECORDS {
        delta_maxima(old, new)?
    } else {
        old.par_chunks(DELTA_CHUNK_RECORDS)
            .zip(new.par_chunks(DELTA_CHUNK_RECORDS))
            .map(|(a, b)| delta_maxima(a, b))
            .try_reduce(
                || [0; 7],
                |a, b| Some(std::array::from_fn(|i| a[i].max(b[i]))),
            )?
    };
    let position_bits = signed_bits_required(u32::from(maxima[0].max(maxima[1]).max(maxima[2])));
    let velocity_bits = signed_bits_required(u32::from(maxima[3].max(maxima[4]).max(maxima[5])));
    let mass_bits = signed_bits_required(u32::from(maxima[6]));
    let widths = [
        position_bits,
        position_bits,
        position_bits,
        velocity_bits,
        velocity_bits,
        velocity_bits,
        mass_bits,
    ];
    let bits_per_record: usize = widths.iter().map(|&w| usize::from(w)).sum();
    let payload_bytes = current_count.checked_mul(bits_per_record)?.div_ceil(8);
    let header_bytes = PREVIEW_DELTA_HEADER_BYTES + PREVIEW_PACKET_PREFIX_BYTES;
    let total_bytes = header_bytes.checked_add(payload_bytes)?;
    if total_bytes >= current.len() {
        return None;
    }
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(b"GPDL");
    out.extend_from_slice(&PREVIEW_DELTA_VERSION.to_le_bytes());
    out.extend_from_slice(&(current_count as u32).to_le_bytes());
    out.push(position_bits);
    out.push(velocity_bits);
    out.push(mass_bits);
    out.push(0_u8);
    out.extend_from_slice(&previous_sequence.to_le_bytes());
    out.extend_from_slice(&(current.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload_bytes as u32).to_le_bytes());
    out.extend_from_slice(&current[..PREVIEW_PACKET_PREFIX_BYTES]);

    out.resize(total_bytes, 0);
    let payload = &mut out[header_bytes..];
    if current_count <= DELTA_CHUNK_RECORDS {
        pack_delta_chunk(old, new, &widths, payload);
    } else {
        let chunk_bytes = DELTA_CHUNK_RECORDS * bits_per_record / 8;
        payload
            .par_chunks_mut(chunk_bytes)
            .zip(old.par_chunks(DELTA_CHUNK_RECORDS))
            .zip(new.par_chunks(DELTA_CHUNK_RECORDS))
            .for_each(|((dst, a), b)| pack_delta_chunk(a, b, &widths, dst));
    }
    Some(out)
}

#[derive(Clone)]
pub struct AppState {
    pub(crate) lab: crate::lab::LabRegistry,
    presets: Vec<MergerPreset>,
    sessions: SessionRegistry,
    static_dir: PathBuf,
    access_token: Option<String>,
    session_cookie: String,
    session_cookie_name: String,
    allowed_origins: Vec<String>,
}

impl AppState {
    pub fn new() -> Self {
        let static_dir = std::env::var_os("SIM_STATIC_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("static"));
        Self {
            lab: crate::lab::LabRegistry::default(),
            presets: built_in_presets(),
            sessions: SessionRegistry::default(),
            static_dir,
            access_token: std::env::var("SIM_ACCESS_TOKEN")
                .ok()
                .filter(|token| !token.is_empty()),
            session_cookie: Uuid::new_v4().simple().to_string(),
            session_cookie_name: std::env::var("SIM_SESSION_COOKIE_NAME")
                .ok()
                .filter(|name| {
                    !name.is_empty()
                        && name.len() <= 64
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                })
                .unwrap_or_else(|| "galaxy_session".into()),
            allowed_origins: std::env::var("SIM_ALLOWED_ORIGINS")
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|origin| !origin.is_empty())
                .map(str::to_string)
                .collect(),
        }
    }

    pub fn with_snapshot_root(root: PathBuf) -> Self {
        Self {
            sessions: SessionRegistry::with_snapshot_root(root),
            ..Self::new()
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

async fn client_log(body: String) -> axum::http::StatusCode {
    let mut trimmed = body;
    let mut boundary = trimmed.len().min(2000);
    while !trimmed.is_char_boundary(boundary) {
        boundary -= 1;
    }
    trimmed.truncate(boundary);
    warn!(target: "client", "browser report: {trimmed}");
    axum::http::StatusCode::NO_CONTENT
}

pub fn router(state: Arc<AppState>) -> Router {
    let static_dir = state.static_dir.clone();
    Router::new()
        .merge(crate::lab::router())
        .route("/api/health", get(health))
        .route("/api/auth", post(authenticate))
        .route("/api/presets", get(list_presets))
        .route("/api/sessions", get(list_sessions))
        .route("/api/checkpoints", get(list_checkpoints))
        .route("/api/checkpoints/import", post(import_checkpoint))
        .route("/api/checkpoints/{id}/resume", post(resume_checkpoint))
        .route("/api/checkpoints/{id}/export", get(export_checkpoint))
        .route("/api/session", post(create_session))
        .route("/api/session/{id}", get(get_session))
        .route("/api/session/{id}/pause", post(pause_session))
        .route("/api/session/{id}/resume", post(resume_session))
        .route("/api/session/{id}/stop", post(stop_session))
        .route("/api/session/{id}/step", post(step_session))
        .route("/api/session/{id}/snapshot", post(snapshot_session))
        .route("/ws/frames/{id}", get(ws_frames))
        .route("/ws/control/{id}", get(ws_control))
        .route("/api/client-log", post(client_log))
        .fallback_service(ServeDir::new(static_dir).append_index_html_on_directories(true))
        .layer(tower_http::set_header::SetResponseHeaderLayer::overriding(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-cache"),
        ))
        .layer(middleware::from_fn_with_state(state.clone(), access_policy))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "server_version": env!("CARGO_PKG_VERSION"),
        "build_revision": option_env!("SIM_BUILD_REVISION"),
        "preview_packet_version": PREVIEW_PACKET_VERSION,
        "preview_delta_version": PREVIEW_DELTA_VERSION,
        "lab_packet_version": 1,
        "backend": "cuda",
        "backend_initialization": "on_session_create",
        "authentication_required": state.access_token.is_some(),
        "capabilities": ["binary_preview", "delta_preview", "frame_sequences", "durable_snapshots", "restart_checkpoints", "checkpoint_history", "checkpoint_export", "checkpoint_import", "numerical_studio", "cuda_aerodynamics", "experimental_cuda_liquids", "cuda_incompressible_liquids"],
        "unsupported_features": ["weak_field_mesh", "observer_effects", "per_smbh_substeps"]
    }))
}

fn constant_time_equal(left: &str, right: &str) -> bool {
    left.len() == right.len()
        && left
            .bytes()
            .zip(right.bytes())
            .fold(0_u8, |different, (a, b)| different | (a ^ b))
            == 0
}

async fn access_policy(
    State(state): State<Arc<AppState>>,
    request: Request<Body>,
    next: Next,
) -> axum::response::Response {
    let path = request.uri().path();
    if path.starts_with("/api/") || path.starts_with("/ws/") {
        if let Some(origin) = request.headers().get(header::ORIGIN) {
            let origin = origin.to_str().unwrap_or_default();
            let same_origin = origin.parse::<axum::http::Uri>().ok().is_some_and(|uri| {
                matches!(uri.scheme_str(), Some("http" | "https"))
                    && uri.authority().is_some_and(|authority| {
                        request
                            .headers()
                            .get(header::HOST)
                            .and_then(|host| host.to_str().ok())
                            == Some(authority.as_str())
                    })
            });
            if !same_origin
                && !state
                    .allowed_origins
                    .iter()
                    .any(|allowed| allowed == origin)
            {
                return (
                    StatusCode::FORBIDDEN,
                    Json(serde_json::json!({"error": "cross-origin access is not allowed"})),
                )
                    .into_response();
            }
        }
        if let Some(expected) = state.access_token.as_deref() {
            let public = matches!(path, "/api/health" | "/api/auth");
            let bearer = request
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.strip_prefix("Bearer "));
            let cookie = request
                .headers()
                .get(header::COOKIE)
                .and_then(|value| value.to_str().ok())
                .and_then(|cookies| {
                    cookies.split(';').find_map(|cookie| {
                        let (name, value) = cookie.trim().split_once('=')?;
                        (name == state.session_cookie_name).then_some(value)
                    })
                });
            if !public
                && !bearer.is_some_and(|token| constant_time_equal(token, expected))
                && !cookie.is_some_and(|cookie| constant_time_equal(cookie, &state.session_cookie))
            {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({"error": "authentication required"})),
                )
                    .into_response();
            }
        }
    }
    next.run(request).await
}

#[derive(Deserialize)]
struct AuthenticationRequest {
    token: String,
}

async fn authenticate(
    State(state): State<Arc<AppState>>,
    Json(request): Json<AuthenticationRequest>,
) -> axum::response::Response {
    if state
        .access_token
        .as_deref()
        .is_some_and(|expected| !constant_time_equal(expected, &request.token))
    {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": "invalid access token"})),
        )
            .into_response();
    }
    (
        StatusCode::NO_CONTENT,
        [(
            header::SET_COOKIE,
            format!(
                "{}={}; Path=/; HttpOnly; SameSite=Strict; Max-Age=43200",
                state.session_cookie_name, state.session_cookie
            ),
        )],
    )
        .into_response()
}

#[derive(Debug, Serialize)]
struct PresetResponse {
    id: &'static str,
    title: &'static str,
    summary: &'static str,
    config: SimulationConfig,
}

async fn list_presets(State(state): State<Arc<AppState>>) -> Json<Vec<PresetResponse>> {
    Json(
        state
            .presets
            .iter()
            .map(|preset| PresetResponse {
                id: preset.id,
                title: preset.title,
                summary: preset.summary,
                config: preset.config.clone(),
            })
            .collect(),
    )
}

async fn list_sessions(State(state): State<Arc<AppState>>) -> Json<Vec<SessionSummary>> {
    Json(state.sessions.list())
}

async fn list_checkpoints(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<sim_core::snapshot::CheckpointMetadata>>, AppError> {
    let registry = state.sessions.clone();
    let checkpoints = tokio::task::spawn_blocking(move || registry.checkpoints())
        .await
        .map_err(|error| anyhow::anyhow!("checkpoint listing task failed: {error}"))??;
    Ok(Json(checkpoints))
}

async fn import_checkpoint(
    State(state): State<Arc<AppState>>,
    request: Request<Body>,
) -> Result<Json<sim_core::snapshot::CheckpointMetadata>, AppError> {
    let registry = state.sessions.clone();
    let upload = tokio::task::spawn_blocking(move || registry.prepare_upload())
        .await
        .map_err(|error| anyhow::anyhow!("upload admission failed: {error}"))??;
    if request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|length| length.to_str().ok())
        .and_then(|length| length.parse::<u64>().ok())
        .is_some_and(|length| length > upload.max_bytes)
    {
        return Err(AppError::PayloadTooLarge(
            "checkpoint upload exceeds available storage or the 8 GiB payload limit".into(),
        ));
    }
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&upload.path)
        .await
        .map_err(anyhow::Error::from)?;
    let mut body = request.into_body().into_data_stream();
    let mut bytes = 0_u64;
    loop {
        let chunk = tokio::time::timeout(Duration::from_secs(30), body.next())
            .await
            .map_err(|_| {
                AppError::BadRequest("checkpoint upload stalled; partial upload discarded".into())
            })?;
        let Some(chunk) = chunk else {
            break;
        };
        let chunk = chunk
            .map_err(|error| AppError::BadRequest(format!("checkpoint upload failed: {error}")))?;
        bytes += chunk.len() as u64;
        if bytes > upload.max_bytes {
            return Err(AppError::PayloadTooLarge(
                "checkpoint upload exceeds available storage".into(),
            ));
        }
        file.write_all(&chunk).await.map_err(anyhow::Error::from)?;
    }
    file.flush().await.map_err(anyhow::Error::from)?;
    file.sync_all().await.map_err(anyhow::Error::from)?;
    drop(file);
    let registry = state.sessions.clone();
    let metadata = tokio::task::spawn_blocking(move || {
        let result = registry.import_checkpoint(&upload.path);
        drop(upload);
        result
    })
    .await
    .map_err(|error| anyhow::anyhow!("checkpoint import task failed: {error}"))??;
    Ok(Json(metadata))
}

async fn resume_checkpoint(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    let registry = state.sessions.clone();
    let summary = tokio::task::spawn_blocking(move || registry.resume_checkpoint(id))
        .await
        .map_err(|error| anyhow::anyhow!("checkpoint resume task failed: {error}"))??;
    Ok(Json(summary))
}

async fn export_checkpoint(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
    request: Request<Body>,
) -> Result<axum::response::Response, AppError> {
    let registry = state.sessions.clone();
    let path = tokio::task::spawn_blocking(move || registry.checkpoint_export(id))
        .await
        .map_err(|error| anyhow::anyhow!("checkpoint export task failed: {error}"))??;
    let mut response = ServeFile::new(path)
        .try_call(request)
        .await
        .map_err(anyhow::Error::from)?
        .map(Body::new);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/octet-stream"),
    );
    response.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        format!("attachment; filename=\"galaxy-{id}.galaxy\"")
            .parse()
            .unwrap(),
    );
    Ok(response)
}

#[derive(Debug, Deserialize)]
struct CreateSessionRequest {
    preset_id: Option<String>,
    seed: Option<u64>,
    config: Option<SimulationConfig>,
    preview_particle_budget: Option<u32>,
}

async fn create_session(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateSessionRequest>,
) -> Result<Json<SessionSummary>, AppError> {
    let config = if let Some(config) = request.config {
        config
    } else if let Some(preset_id) = request.preset_id.as_deref() {
        state
            .presets
            .iter()
            .find(|preset| preset.id == preset_id)
            .map(|preset| preset.config.clone())
            .ok_or_else(|| AppError::NotFound(format!("unknown preset `{preset_id}`")))?
    } else {
        return Err(AppError::BadRequest(
            "either preset_id or config must be provided".to_string(),
        ));
    };

    let params = CreateSessionParams {
        config,
        preset_id: request.preset_id.unwrap_or_else(|| "custom".to_string()),
        seed: request.seed.unwrap_or(42),
        preview_particle_budget: request.preview_particle_budget,
    };
    let registry = state.sessions.clone();
    let summary = tokio::task::spawn_blocking(move || registry.create(params))
        .await
        .map_err(|error| anyhow::anyhow!("session admission task failed: {error}"))??;

    Ok(Json(summary))
}

async fn get_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    state
        .sessions
        .get(id)
        .map(Json)
        .ok_or_else(|| AppError::NotFound(format!("unknown session `{id}`")))
}

async fn pause_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    Ok(Json(
        state
            .sessions
            .command_wait(id, SessionCommand::Pause)
            .await?,
    ))
}

async fn resume_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    Ok(Json(
        state
            .sessions
            .command_wait(id, SessionCommand::Resume)
            .await?,
    ))
}

async fn stop_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    Ok(Json(state.sessions.stop(id).await?))
}

#[derive(Debug, Deserialize)]
struct StepRequest {
    substeps: Option<u32>,
}

async fn step_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
    Json(request): Json<StepRequest>,
) -> Result<Json<SessionSummary>, AppError> {
    let substeps = request.substeps.unwrap_or(1).clamp(1, MAX_STEP_SUBSTEPS);
    Ok(Json(
        state
            .sessions
            .command_wait(id, SessionCommand::Step(substeps))
            .await?,
    ))
}

async fn snapshot_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<SessionSummary>, AppError> {
    Ok(Json(
        state
            .sessions
            .command_wait(id, SessionCommand::Snapshot)
            .await?,
    ))
}

#[derive(Debug, Deserialize)]
struct FrameQuery {
    format: Option<String>,
    delta: Option<u8>,
}

async fn ws_frames(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
    Query(query): Query<FrameQuery>,
) -> Result<impl IntoResponse, AppError> {
    let session = state
        .sessions
        .handle(id)
        .ok_or_else(|| AppError::NotFound(format!("unknown session `{id}`")))?;
    let permit = Arc::clone(&session.frame_slots)
        .try_acquire_owned()
        .map_err(|_| {
            AppError::Capacity(format!(
                "session has reached its {MAX_FRAME_VIEWERS}-viewer limit"
            ))
        })?;
    let as_json = query.format.as_deref() == Some("json");
    let use_delta = !as_json && query.delta == Some(1);
    Ok(ws
        .max_message_size(4096)
        .max_frame_size(4096)
        .on_upgrade(move |socket| async move {
            let _permit = permit;
            frame_socket(socket, session, as_json, use_delta).await;
        }))
}

async fn ws_control(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<impl IntoResponse, AppError> {
    let session = state
        .sessions
        .handle(id)
        .ok_or_else(|| AppError::NotFound(format!("unknown session `{id}`")))?;
    Ok(ws
        .max_message_size(4096)
        .max_frame_size(4096)
        .on_upgrade(move |socket| control_socket(socket, session)))
}

/// Sends one frame in the negotiated encoding. Returns Ok(false) when the
/// frame could not be decoded (skippable), Err when the socket is gone.
async fn send_frame(
    socket: &mut WebSocket,
    frame: &bytes::Bytes,
    as_json: bool,
    use_delta: bool,
    delta_encoder: &mut PreviewDeltaEncoder,
) -> anyhow::Result<bool> {
    if as_json {
        match decode_preview_packet(frame) {
            Ok(decoded) => {
                send_socket(
                    socket,
                    Message::Text(serde_json::to_string(&decoded)?.into()),
                )
                .await?;
                Ok(true)
            }
            Err(error) => {
                warn!("failed to decode preview frame for JSON websocket: {error}");
                Ok(false)
            }
        }
    } else {
        let wire_frame = if use_delta {
            delta_encoder.encode(frame)
        } else {
            frame.clone()
        };
        send_socket(socket, Message::Binary(wire_frame)).await?;
        Ok(true)
    }
}

async fn send_socket(socket: &mut WebSocket, message: Message) -> anyhow::Result<()> {
    tokio::time::timeout(SOCKET_SEND_TIMEOUT, socket.send(message))
        .await
        .map_err(|_| anyhow::anyhow!("websocket send timed out"))??;
    Ok(())
}

async fn frame_socket(
    mut socket: WebSocket,
    session: crate::session::SessionHandle,
    as_json: bool,
    use_delta: bool,
) {
    // Subscribe before sending the cached frame so a frame published in
    // between is not lost.
    let mut receiver = session.subscribe_frames();
    let mut terminal = session.terminal_tx.subscribe();
    if *terminal.borrow() {
        return;
    }
    let mut delta_encoder = PreviewDeltaEncoder::default();
    let mut client_ready = true;
    let mut last_sent_sequence = 0;
    let mut last_sent_at = tokio::time::Instant::now();
    if let Some(frame) = session.latest_frame() {
        if send_frame(&mut socket, &frame, as_json, use_delta, &mut delta_encoder)
            .await
            .is_err()
        {
            return;
        }
        client_ready = !use_delta;
        last_sent_at = tokio::time::Instant::now();
        last_sent_sequence = preview_frame_layout(&frame).map_or(0, |(_, sequence, _)| sequence);
    }

    loop {
        tokio::select! {
            _ = tokio::time::sleep_until(last_sent_at + FRAME_ACK_TIMEOUT), if use_delta && !client_ready => {
                let _ = send_socket(&mut socket, Message::Close(None)).await;
                return;
            }
            _ = terminal.changed() => {
                let _ = send_socket(&mut socket, Message::Close(None)).await;
                return;
            }
            // Drive the read side too: without it, client close frames are
            // never observed and disconnected viewers leak tasks while the
            // session is paused (no broadcasts to fail on).
            inbound = socket.recv() => {
                match inbound {
                    Some(Ok(Message::Close(_))) | None => return,
                    Some(Ok(Message::Text(message))) if use_delta => {
                        match message.as_str() {
                            "ready" => client_ready = true,
                            "resync" => {
                                delta_encoder.reset();
                                client_ready = true;
                                if let Some(frame) = session.latest_frame() {
                                    if send_frame(&mut socket, &frame, as_json, use_delta, &mut delta_encoder).await.is_err() { return; }
                                    last_sent_sequence = preview_frame_layout(&frame).map_or(0, |(_, sequence, _)| sequence);
                                    client_ready = false;
                                    last_sent_at = tokio::time::Instant::now();
                                }
                            }
                            _ => {}
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(error)) => {
                        warn!("frame websocket receive failed: {error}");
                        return;
                    }
                }
            }
            frame = receiver.recv(), if !use_delta || client_ready => {
                match frame {
                    Ok(mut frame) => {
                        // A preview is a live view, not a recording. If socket
                        // backpressure accumulated frames while the previous
                        // send was in flight, discard the stale intermediates
                        // and transmit only the newest queued state.
                        loop {
                            match receiver.try_recv() {
                                Ok(newer) => frame = newer,
                                Err(TryRecvError::Lagged(_)) => continue,
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Closed) => return,
                            }
                        }
                        let sequence = preview_frame_layout(&frame).map_or(0, |(_, sequence, _)| sequence);
                        if sequence <= last_sent_sequence { continue; }
                        if send_frame(
                            &mut socket,
                            &frame,
                            as_json,
                            use_delta,
                            &mut delta_encoder,
                        )
                        .await
                        .is_err()
                        {
                            return;
                        }
                        client_ready = !use_delta;
                        last_sent_sequence = sequence;
                        last_sent_at = tokio::time::Instant::now();
                    }
                    Err(RecvError::Lagged(skipped)) => {
                        warn!("frame websocket lagged by {skipped}; resynchronizing to latest frame");
                        let mut latest = session.latest_frame();
                        loop {
                            match receiver.try_recv() {
                                Ok(newer) => latest = Some(newer),
                                Err(TryRecvError::Lagged(_)) => continue,
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Closed) => return,
                            }
                        }
                        if let Some(frame) = latest {
                            let sequence = preview_frame_layout(&frame).map_or(0, |(_, sequence, _)| sequence);
                            if sequence <= last_sent_sequence { continue; }
                            if send_frame(
                                &mut socket,
                                &frame,
                                as_json,
                                use_delta,
                                &mut delta_encoder,
                            )
                            .await
                            .is_err()
                            {
                                return;
                            }
                            client_ready = !use_delta;
                            last_sent_sequence = sequence;
                            last_sent_at = tokio::time::Instant::now();
                        }
                    }
                    Err(RecvError::Closed) => return,
                }
            }
        }
    }
}

async fn control_socket(mut socket: WebSocket, session: crate::session::SessionHandle) {
    let mut terminal = session.terminal_tx.subscribe();
    if *terminal.borrow() {
        return;
    }
    loop {
        let message = tokio::select! {
            _ = terminal.changed() => {
                let _ = send_socket(&mut socket, Message::Close(None)).await;
                return;
            }
            message = socket.recv() => message,
        };
        let Some(message) = message else {
            return;
        };
        let Ok(message) = message else {
            return;
        };

        match message {
            Message::Text(text) => match serde_json::from_str::<ControlCommand>(&text) {
                Ok(command) => {
                    if let Err(error) = session.send_command(SessionCommand::from(command)) {
                        error!("control websocket command failed: {error}");
                        let body = serde_json::json!({ "error": error.to_string() }).to_string();
                        if send_socket(&mut socket, Message::Text(body.into()))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                Err(error) => {
                    let body =
                        serde_json::json!({ "error": format!("invalid control command: {error}") })
                            .to_string();
                    if send_socket(&mut socket, Message::Text(body.into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            },
            Message::Close(_) => return,
            _ => {}
        }
    }
}

#[derive(Debug)]
enum AppError {
    BadRequest(String),
    NotFound(String),
    Internal(anyhow::Error),
    Capacity(String),
    PayloadTooLarge(String),
}

impl From<anyhow::Error> for AppError {
    fn from(value: anyhow::Error) -> Self {
        Self::Internal(value)
    }
}

impl From<SessionError> for AppError {
    fn from(value: SessionError) -> Self {
        match value {
            SessionError::NotFound(id) => Self::NotFound(format!("unknown session `{id}`")),
            SessionError::Failed(error) => Self::Internal(error),
            SessionError::Invalid(message) => Self::BadRequest(message),
            SessionError::Capacity(message) => Self::Capacity(message),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        let (status, message) = match self {
            Self::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            Self::NotFound(message) => (StatusCode::NOT_FOUND, message),
            Self::Capacity(message) => (StatusCode::TOO_MANY_REQUESTS, message),
            Self::PayloadTooLarge(message) => (StatusCode::PAYLOAD_TOO_LARGE, message),
            Self::Internal(error) => {
                error!("{error:#}");
                (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
            }
        };
        (status, Json(serde_json::json!({ "error": message }))).into_response()
    }
}

#[cfg(test)]
mod preview_delta_tests {
    use super::*;

    fn preview_frame(sim_time: f64, count: usize, step: i32) -> bytes::Bytes {
        let mut frame = vec![0_u8; PREVIEW_PACKET_PREFIX_BYTES + count * PREVIEW_PARTICLE_BYTES];
        frame[0..4].copy_from_slice(b"GPKT");
        frame[4..8].copy_from_slice(&PREVIEW_PACKET_VERSION.to_le_bytes());
        frame[16..20].copy_from_slice(&(count as u32).to_le_bytes());
        frame[24..32].copy_from_slice(&sim_time.to_le_bytes());
        frame[80..88].copy_from_slice(&((step + 1) as u64).to_le_bytes());

        for particle in 0..count {
            let offset = PREVIEW_PACKET_PREFIX_BYTES + particle * PREVIEW_PARTICLE_BYTES;
            let base = 10_000 + (particle as i32 % 5_000) * 8;
            let values = [
                base + step * 3,
                base + 1 - step * 2,
                base + 2 + step,
                base + 3 + step * 11,
                base + 4 - step * 7,
                base + 5 + step * 5,
            ];
            for (field, value) in values.into_iter().enumerate() {
                frame[offset + field * 2..offset + field * 2 + 2]
                    .copy_from_slice(&(value as u16).to_le_bytes());
            }
            frame[offset + 12..offset + 14]
                .copy_from_slice(&((particle as i32 + 100 + step * 2) as u16).to_le_bytes());
            frame[offset + 14] = (particle % 4) as u8;
        }
        bytes::Bytes::from(frame)
    }

    fn decode_delta(previous: &[u8], delta: &[u8]) -> Vec<u8> {
        assert_eq!(&delta[..4], b"GPDL");
        let count = u32::from_le_bytes(delta[8..12].try_into().unwrap()) as usize;
        let position_bits = delta[12];
        let velocity_bits = delta[13];
        let mass_bits = delta[14];
        let full_frame_bytes = u32::from_le_bytes(delta[24..28].try_into().unwrap()) as usize;
        let mut output = vec![0_u8; full_frame_bytes];
        output[..PREVIEW_PACKET_PREFIX_BYTES].copy_from_slice(
            &delta[PREVIEW_DELTA_HEADER_BYTES
                ..PREVIEW_DELTA_HEADER_BYTES + PREVIEW_PACKET_PREFIX_BYTES],
        );

        let payload = &delta[PREVIEW_DELTA_HEADER_BYTES + PREVIEW_PACKET_PREFIX_BYTES..];
        let mut bit_offset = 0_usize;
        for particle in 0..count {
            let record_offset = PREVIEW_PACKET_PREFIX_BYTES + particle * PREVIEW_PARTICLE_BYTES;
            for field in 0..7 {
                let bits = if field < 3 {
                    position_bits
                } else if field < 6 {
                    velocity_bits
                } else {
                    mass_bits
                };
                let mut encoded = 0_u32;
                for bit in 0..usize::from(bits) {
                    let source_bit = bit_offset + bit;
                    encoded |= u32::from((payload[source_bit / 8] >> (source_bit % 8)) & 1) << bit;
                }
                bit_offset += usize::from(bits);
                let sign = 1_u32 << (bits - 1);
                let value = if encoded & sign == 0 {
                    encoded as i32
                } else {
                    encoded as i32 - (1_i32 << bits)
                };
                let field_offset = record_offset + field * 2;
                let previous_value = u16::from_le_bytes(
                    previous[field_offset..field_offset + 2].try_into().unwrap(),
                );
                output[field_offset..field_offset + 2]
                    .copy_from_slice(&((i32::from(previous_value) + value) as u16).to_le_bytes());
            }
            output[record_offset + 14..record_offset + 16]
                .copy_from_slice(&previous[record_offset + 14..record_offset + 16]);
        }
        output
    }

    #[test]
    fn preview_delta_round_trips_exactly() {
        let first = preview_frame(1.0, 64, 0);
        let second = preview_frame(2.0, 64, 1);
        let mut encoder = PreviewDeltaEncoder::default();

        assert_eq!(encoder.encode(&first), first);
        let encoded = encoder.encode(&second);
        assert_eq!(&encoded[..4], b"GPDL");
        assert!(encoded.len() < second.len());
        assert_eq!(decode_delta(&first, &encoded), second.as_ref());
    }

    #[test]
    fn parallel_delta_preserves_partial_byte_tail_and_checks_late_components() {
        let count = 2 * DELTA_CHUNK_RECORDS + 3;
        let first = preview_frame(1.0, count, 0);
        let second = preview_frame(2.0, count, 1);
        let delta = encode_preview_delta(&first, &second).unwrap();
        assert_eq!(decode_delta(&first, &delta), second.as_ref());

        let mut different = second.to_vec();
        different[PREVIEW_PACKET_PREFIX_BYTES + (count - 1) * PREVIEW_PARTICLE_BYTES + 14] ^= 1;
        assert!(encode_preview_delta(&first, &different).is_none());
    }

    #[test]
    fn preview_delta_keyframes_on_record_layout_changes() {
        let first = preview_frame(1.0, 64, 0);
        let mut changed_component = preview_frame(2.0, 64, 1).to_vec();
        changed_component[PREVIEW_PACKET_PREFIX_BYTES + 14] ^= 1;
        let changed_component = bytes::Bytes::from(changed_component);
        let changed_count = preview_frame(3.0, 32, 2);
        let mut encoder = PreviewDeltaEncoder::default();

        assert_eq!(&encoder.encode(&first)[..4], b"GPKT");
        assert_eq!(&encoder.encode(&changed_component)[..4], b"GPKT");
        assert_eq!(&encoder.encode(&changed_count)[..4], b"GPKT");
    }

    #[test]
    fn preview_delta_carries_mass_changes() {
        let first = preview_frame(1.0, 64, 0);
        let mut changed_mass = preview_frame(2.0, 64, 1).to_vec();
        changed_mass[PREVIEW_PACKET_PREFIX_BYTES + 12] ^= 1;
        let changed_mass = bytes::Bytes::from(changed_mass);
        let mut encoder = PreviewDeltaEncoder::default();

        assert_eq!(&encoder.encode(&first)[..4], b"GPKT");
        let encoded = encoder.encode(&changed_mass);
        assert_eq!(&encoded[..4], b"GPDL");
        assert_eq!(decode_delta(&first, &encoded), changed_mass.as_ref());
    }

    #[test]
    fn preview_delta_emits_periodic_keyframes() {
        let mut encoder = PreviewDeltaEncoder::default();
        assert_eq!(&encoder.encode(&preview_frame(0.0, 64, 0))[..4], b"GPKT");
        for step in 1..=PREVIEW_DELTA_KEYFRAME_INTERVAL {
            assert_eq!(
                &encoder.encode(&preview_frame(f64::from(step), 64, step as i32))[..4],
                b"GPDL"
            );
        }
        assert_eq!(
            &encoder.encode(&preview_frame(
                f64::from(PREVIEW_DELTA_KEYFRAME_INTERVAL + 1),
                64,
                PREVIEW_DELTA_KEYFRAME_INTERVAL as i32 + 1,
            ))[..4],
            b"GPKT"
        );
    }

    #[test]
    fn same_time_delta_uses_sequence_and_sampling_changes_force_keyframes() {
        let first = preview_frame(1.0, 64, 0);
        let second = preview_frame(1.0, 64, 1);
        let mut encoder = PreviewDeltaEncoder::default();
        encoder.encode(&first);
        let delta = encoder.encode(&second);
        assert_eq!(&delta[..4], b"GPDL");
        assert_eq!(u64::from_le_bytes(delta[16..24].try_into().unwrap()), 1);
        assert_eq!(decode_delta(&first, &delta), second.as_ref());
        let mut changed_sampling = second.to_vec();
        changed_sampling[88..92].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            &encoder.encode(&bytes::Bytes::from(changed_sampling))[..4],
            b"GPKT"
        );
    }
}

#[cfg(test)]
mod api_tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use futures_util::{SinkExt, StreamExt};
    use tower::ServiceExt;

    #[tokio::test]
    async fn exported_checkpoint_can_be_stream_imported_without_starting_a_session() {
        let root = std::env::temp_dir().join(format!("galaxy-backup-http-{}", Uuid::new_v4()));
        let source = crate::session::test_registry(root.join("source"));
        let created = source.create(crate::session::test_params()).unwrap();
        source
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        let saved = source
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap();
        let original_id = saved.latest_checkpoint_id.unwrap();
        source.stop(created.id).await.unwrap();
        let source_app = router(Arc::new(AppState {
            sessions: source,
            ..AppState::new()
        }));
        let export = source_app
            .oneshot(
                Request::get(format!("/api/checkpoints/{original_id}/export"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(export.status(), StatusCode::OK);
        assert!(
            export.headers()[header::CONTENT_DISPOSITION]
                .to_str()
                .unwrap()
                .ends_with(".galaxy\"")
        );
        let backup = axum::body::to_bytes(export.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        let target = crate::session::test_registry(root.join("target"));
        let target_app = router(Arc::new(AppState {
            sessions: target.clone(),
            ..AppState::new()
        }));
        let chunks: Vec<_> = backup
            .chunks(127)
            .map(|chunk| Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(chunk)))
            .collect();
        let imported = target_app
            .clone()
            .oneshot(
                Request::post("/api/checkpoints/import")
                    .header(header::CONTENT_TYPE, "application/octet-stream")
                    .body(Body::from_stream(futures_util::stream::iter(chunks)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(imported.status(), StatusCode::OK);
        let metadata: sim_core::snapshot::CheckpointMetadata = serde_json::from_slice(
            &axum::body::to_bytes(imported.into_body(), 2 * 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_ne!(metadata.id, original_id.to_string());
        assert_eq!(
            metadata.source_checkpoint_id.as_deref(),
            Some(original_id.to_string().as_str())
        );
        assert!(target.list().is_empty());
        assert_eq!(target.checkpoints().unwrap().len(), 1);
        let malformed = target_app
            .clone()
            .oneshot(
                Request::post("/api/checkpoints/import")
                    .body(Body::from("invalid backup"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
        let oversized = target_app
            .oneshot(
                Request::post("/api/checkpoints/import")
                    .header(header::CONTENT_LENGTH, u64::MAX.to_string())
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(
            std::fs::read_dir(root.join("target"))
                .unwrap()
                .all(|entry| !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".upload-"))
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn token_gate_and_origin_policy_protect_http_and_websocket_routes() {
        let mut state = AppState::new();
        state.access_token = Some("test-access-token".into());
        let app = router(Arc::new(state));
        let unauthenticated = app
            .clone()
            .oneshot(Request::get("/api/sessions").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
        let health = app
            .clone()
            .oneshot(Request::get("/api/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        let login = app
            .clone()
            .oneshot(
                Request::post("/api/auth")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"token":"test-access-token"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(login.status(), StatusCode::NO_CONTENT);
        let cookie = login.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap();
        let authenticated = app
            .clone()
            .oneshot(
                Request::get("/api/sessions")
                    .header(header::COOKIE, cookie)
                    .header(header::HOST, "spark.local:8080")
                    .header(header::ORIGIN, "http://spark.local:8080")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authenticated.status(), StatusCode::OK);
        for uri in [
            "/api/sessions",
            "/ws/frames/00000000-0000-0000-0000-000000000000",
        ] {
            let foreign = app
                .clone()
                .oneshot(
                    Request::get(uri)
                        .header(header::COOKIE, cookie)
                        .header(header::HOST, "spark.local:8080")
                        .header(header::ORIGIN, "http://foreign.example")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn side_by_side_studio_authentication_uses_its_own_cookie_name() {
        let state = AppState {
            access_token: Some("test-token".into()),
            session_cookie: "studio-secret".into(),
            session_cookie_name: "field_session".into(),
            ..AppState::new()
        };
        let app = router(Arc::new(state));
        for (cookie, expected) in [
            ("galaxy_session=studio-secret", StatusCode::UNAUTHORIZED),
            (
                "galaxy_session=unrelated; field_session=studio-secret",
                StatusCode::OK,
            ),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::get("/api/lab/catalog")
                        .header(header::COOKIE, cookie)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
        }
        let response = app
            .oneshot(
                Request::post("/api/auth")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"token":"test-token"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert!(
            response.headers()[header::SET_COOKIE]
                .to_str()
                .unwrap()
                .starts_with("field_session=")
        );
    }

    #[tokio::test]
    async fn invalid_configuration_is_a_client_error_and_utf8_logs_do_not_panic() {
        let app = router(Arc::new(AppState::new()));
        let mut params = crate::session::test_params();
        params.config.preview.target_fps = u32::MAX;
        let response = app
            .clone()
            .oneshot(
                Request::post("/api/session")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "config": params.config }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = app
            .oneshot(
                Request::post("/api/client-log")
                    .body(Body::from("a".repeat(1999) + "é"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn paused_resync_sends_cached_keyframe_and_stop_closes_both_sockets() {
        let sessions = crate::session::test_registry(std::env::temp_dir());
        let created = sessions.create(crate::session::test_params()).unwrap();
        sessions
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        let state = AppState {
            sessions: sessions.clone(),
            ..AppState::new()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router(Arc::new(state)))
                .await
                .unwrap();
        });
        let (mut frames, _) = tokio_tungstenite::connect_async(format!(
            "ws://{address}/ws/frames/{}?delta=1",
            created.id
        ))
        .await
        .unwrap();
        let (mut controls, _) =
            tokio_tungstenite::connect_async(format!("ws://{address}/ws/control/{}", created.id))
                .await
                .unwrap();
        let first = tokio::time::timeout(Duration::from_secs(2), frames.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let first = first.into_data();
        assert_eq!(&first[..4], b"GPKT");
        frames
            .send(tokio_tungstenite::tungstenite::Message::Text(
                "resync".into(),
            ))
            .await
            .unwrap();
        let second = tokio::time::timeout(Duration::from_secs(2), frames.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data();
        assert_eq!(
            first, second,
            "paused resync must work without a new simulation frame"
        );
        sessions.stop(created.id).await.unwrap();
        let frame_close = tokio::time::timeout(Duration::from_secs(2), frames.next())
            .await
            .unwrap();
        let control_close = tokio::time::timeout(Duration::from_secs(2), controls.next())
            .await
            .unwrap();
        assert!(matches!(
            frame_close,
            Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) | None
        ));
        assert!(matches!(
            control_close,
            Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) | None
        ));
        server.abort();
    }
}
