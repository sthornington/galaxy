//! Isolated SI numerical-lab sessions. A dedicated owner thread creates and
//! destroys each native handle; Tokio tasks never execute CUDA calls.
use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    extract::{
        DefaultBodyLimit, Path, Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sim_lab::{GpuLab, LabDiagnostics};
use sim_lab_core::{FrameMetadata, LabConfig, catalog, encode_frame};
use tokio::sync::{oneshot, watch};
use uuid::Uuid;

const COMMAND_CAPACITY: usize = 16;
const COMMAND_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_STEP_COUNT: u32 = 64;
const MAX_VIEWERS: usize = 8;
const TERMINAL_RETENTION: usize = 32;
const MEMORY_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const DEFAULT_PREVIEW_BUDGET: u32 = 32_768;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(10);
const ACK_TIMEOUT: Duration = Duration::from_secs(30);

trait Backend {
    fn impulse(&mut self, _impulse: sim_lab::LiquidImpulse) -> anyhow::Result<()> {
        anyhow::bail!("liquid interaction unavailable")
    }
    fn advance(&mut self, steps: u32) -> anyhow::Result<LabDiagnostics>;
    fn diagnostics(&mut self) -> anyhow::Result<LabDiagnostics>;
    fn sample(&mut self, budget: u32) -> anyhow::Result<Vec<[f32; 8]>>;
    fn append_surface(&mut self, _packet: &mut Vec<u8>) -> anyhow::Result<()> {
        Ok(())
    }
}

impl Backend for GpuLab {
    fn impulse(&mut self, impulse: sim_lab::LiquidImpulse) -> anyhow::Result<()> {
        GpuLab::impulse(self, impulse)
    }
    fn advance(&mut self, steps: u32) -> anyhow::Result<LabDiagnostics> {
        GpuLab::advance(self, steps)
    }
    fn diagnostics(&mut self) -> anyhow::Result<LabDiagnostics> {
        GpuLab::diagnostics(self)
    }
    fn sample(&mut self, budget: u32) -> anyhow::Result<Vec<[f32; 8]>> {
        GpuLab::sample(self, budget)
    }
    fn append_surface(&mut self, packet: &mut Vec<u8>) -> anyhow::Result<()> {
        GpuLab::append_surface(self, packet)
    }
}

// The returned backend deliberately need not be Send: it is created inside
// the worker thread, used there, and dropped there, including on panics.
type Factory = Arc<dyn Fn(&LabConfig) -> anyhow::Result<Box<dyn Backend>> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LabState {
    Initializing,
    Paused,
    Running,
    Stopped,
    Failed,
}

impl LabState {
    fn terminal(self) -> bool {
        matches!(self, Self::Stopped | Self::Failed)
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Performance {
    pub seconds_per_step: f64,
    pub last_advance_seconds: f64,
    pub last_sample_seconds: f64,
    pub simulation_seconds_per_wall_second: f64,
    pub last_batch_steps: u32,
    pub frames_published: u64,
    pub sample_bytes: usize,
    pub gpu_memory_estimate_bytes: u64,
    pub init_elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabSummary {
    pub id: Uuid,
    pub preset_id: String,
    pub module: String,
    pub solver_backend: String,
    pub solver_label: String,
    pub projection_method: Option<String>,
    pub capabilities: Vec<String>,
    pub validation_status: String,
    pub title: String,
    pub state: LabState,
    pub time_s: f64,
    pub completed_steps: u64,
    pub preview_budget: u32,
    pub liquid_impulses: u64,
    pub sample_count: usize,
    pub frame_sequence: u64,
    pub sampling_generation: u32,
    pub last_error: Option<String>,
    pub config: LabConfig,
    pub bounds_m: [f64; 6],
    pub geometry: Vec<Value>,
    pub diagnostics: LabDiagnostics,
    pub performance: Performance,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone)]
struct LabError {
    status: StatusCode,
    message: String,
}
impl LabError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }
    fn conflict(message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, message)
    }
    fn failed(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}
impl IntoResponse for LabError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"error":self.message}))).into_response()
    }
}

#[derive(Clone, Copy)]
struct Policy {
    idle_pause: Duration,
    frame_interval: Duration,
    command_timeout: Duration,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            idle_pause: Duration::from_secs(180),
            frame_interval: Duration::from_millis(33),
            command_timeout: COMMAND_TIMEOUT,
        }
    }
}

struct Handle {
    commands: SyncSender<Command>,
    summary: watch::Receiver<LabSummary>,
    frames: watch::Receiver<Option<Bytes>>,
    stop: Arc<AtomicBool>,
    viewers: Arc<AtomicUsize>,
    created: Instant,
    policy: Policy,
}
struct ActorControl {
    stop: Arc<AtomicBool>,
    viewers: Arc<AtomicUsize>,
    policy: Policy,
}
impl Handle {
    fn summary(&self) -> LabSummary {
        self.summary.borrow().clone()
    }
    async fn command(&self, kind: CommandKind) -> Result<LabSummary, LabError> {
        if self.summary.borrow().state.terminal() || self.stop.load(Ordering::Acquire) {
            return Err(LabError::conflict(
                "lab session is stopped, failed, or stopping",
            ));
        }
        let (reply, result) = oneshot::channel();
        self.commands
            .try_send(Command {
                kind,
                reply: Some(reply),
                deadline: Instant::now() + self.policy.command_timeout,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => {
                    LabError::new(StatusCode::TOO_MANY_REQUESTS, "lab command queue is full")
                }
                mpsc::TrySendError::Disconnected(_) => {
                    LabError::conflict("lab worker is no longer available")
                }
            })?;
        match tokio::time::timeout(self.policy.command_timeout, result).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(LabError::failed(
                "lab worker terminated before acknowledging the command",
            )),
            Err(_) => Err(LabError::new(
                StatusCode::GATEWAY_TIMEOUT,
                "lab command acknowledgement timed out; queued commands are cancelled, but an already executing GPU call may complete; refresh session status",
            )),
        }
    }
    async fn stop(&self) -> Result<LabSummary, LabError> {
        self.stop.store(true, Ordering::Release);
        // Priority is the atomic flag, not queue position. Wake is best effort.
        let _ = self.commands.try_send(Command {
            kind: CommandKind::Wake,
            reply: None,
            deadline: Instant::now(),
        });
        let mut status = self.summary.clone();
        let wait = async {
            loop {
                let current = status.borrow_and_update().clone();
                if current.state.terminal() {
                    return Ok(current);
                }
                if status.changed().await.is_err() {
                    return Err(LabError::failed(
                        "lab worker ended without publishing its terminal state",
                    ));
                }
            }
        };
        tokio::time::timeout(self.policy.command_timeout, wait).await
            .map_err(|_| LabError::new(StatusCode::GATEWAY_TIMEOUT,
                "stop requested; waiting for the current native call to finish and release its allocations"))?
    }
}

enum CommandKind {
    Play,
    Pause,
    Step(u32),
    Impulse(sim_lab::LiquidImpulse),
    Preview(u32),
    Wake,
}
struct Command {
    kind: CommandKind,
    reply: Option<oneshot::Sender<Result<LabSummary, LabError>>>,
    deadline: Instant,
}
impl Command {
    fn cancelled(&self) -> bool {
        Instant::now() > self.deadline
            || self.reply.as_ref().is_some_and(oneshot::Sender::is_closed)
    }
    fn respond(self, result: Result<LabSummary, LabError>) {
        if let Some(reply) = self.reply {
            let _ = reply.send(result);
        }
    }
}

#[derive(Clone)]
pub struct LabRegistry {
    sessions: Arc<Mutex<HashMap<Uuid, Arc<Handle>>>>,
    factory: Factory,
    policy: Policy,
}
impl Default for LabRegistry {
    fn default() -> Self {
        Self {
            sessions: Arc::default(),
            factory: Arc::new(|c| Ok(Box::new(GpuLab::new(c)?))),
            policy: Policy::default(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateRequest {
    preset_id: String,
    config: Option<LabConfig>,
    preview_budget: Option<u32>,
}

fn validate_budget(budget: u32) -> Result<(), LabError> {
    if !(1..=sim_lab_core::config::MAX_PREVIEW_RECORDS).contains(&budget) {
        return Err(LabError::invalid(format!(
            "preview budget must be 1..={}",
            sim_lab_core::config::MAX_PREVIEW_RECORDS
        )));
    }
    Ok(())
}
fn same_scenario(a: &LabConfig, b: &LabConfig) -> bool {
    match (a, b) {
        (LabConfig::Aero(a), LabConfig::Aero(b)) => a.scenario == b.scenario,
        (LabConfig::Liquid(a), LabConfig::Liquid(b)) => a.scenario == b.scenario,
        (LabConfig::LiquidFlip(a), LabConfig::LiquidFlip(b)) => a.scenario == b.scenario,
        _ => false,
    }
}

impl LabRegistry {
    fn handle(&self, id: Uuid) -> Result<Arc<Handle>, LabError> {
        self.sessions
            .lock()
            .get(&id)
            .cloned()
            .ok_or_else(|| LabError::new(StatusCode::NOT_FOUND, "unknown lab session"))
    }
    pub fn list(&self) -> Vec<LabSummary> {
        let mut entries: Vec<_> = self
            .sessions
            .lock()
            .values()
            .map(|h| (h.created, h.summary()))
            .collect();
        entries.sort_by_key(|(created, _)| std::cmp::Reverse(*created));
        entries.into_iter().map(|(_, summary)| summary).collect()
    }
    fn create(&self, request: CreateRequest) -> Result<LabSummary, LabError> {
        let preset = catalog()
            .into_iter()
            .find(|p| p.id == request.preset_id)
            .ok_or_else(|| LabError::invalid("unknown numerical-lab preset"))?;
        let config = request.config.unwrap_or_else(|| preset.config.clone());
        if !same_scenario(&config, &preset.config) {
            return Err(LabError::invalid(
                "configuration module/scenario must match the selected preset",
            ));
        }
        config
            .validate()
            .map_err(|error| LabError::invalid(error.to_string()))?;
        let memory_estimate = config.memory_estimate_bytes();
        if memory_estimate > MEMORY_LIMIT_BYTES {
            return Err(LabError::invalid(
                "configuration exceeds the lab GPU-memory admission budget",
            ));
        }
        let budget = request.preview_budget.unwrap_or(DEFAULT_PREVIEW_BUDGET);
        validate_budget(budget)?;
        let config_value =
            serde_json::to_value(&config).map_err(|error| LabError::failed(error.to_string()))?;
        let catalog_parameters = preset.resolutions.iter().any(|resolution| {
            serde_json::to_value(&resolution.config).is_ok_and(|value| value == config_value)
        });
        let model_limitations = if catalog_parameters {
            preset.limitations.clone()
        } else {
            sim_lab_core::limitations(&config)
        };
        let mut limitations: Vec<String> =
            model_limitations.into_iter().map(str::to_owned).collect();
        let title = if catalog_parameters {
            preset.title.into()
        } else {
            limitations.push("Custom parameters: the catalog description describes the stock preset, not this modified configuration. Interpret this session using its actual configuration and model limitations.".into());
            format!("{} (custom parameters)", preset.title)
        };
        let summary = LabSummary {
            id: Uuid::new_v4(),
            preset_id: preset.id.into(),
            module: config.module().into(),
            solver_backend: config.solver_backend().into(),
            solver_label: config.solver_label().into(),
            projection_method: config.projection_method().map(str::to_owned),
            capabilities: config
                .capabilities()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            validation_status: if catalog_parameters {
                preset.validation_status
            } else {
                "experimental"
            }
            .into(),
            title,
            state: LabState::Initializing,
            time_s: 0.0,
            completed_steps: 0,
            preview_budget: budget,
            sample_count: 0,
            frame_sequence: 0,
            liquid_impulses: 0,
            sampling_generation: 0,
            last_error: None,
            bounds_m: config.bounds_m(),
            geometry: sim_lab_core::preset::geometry(&config),
            config,
            diagnostics: LabDiagnostics::default(),
            performance: Performance {
                gpu_memory_estimate_bytes: memory_estimate,
                ..Performance::default()
            },
            limitations,
        };
        let (commands, receiver) = mpsc::sync_channel(COMMAND_CAPACITY);
        let (status_tx, status_rx) = watch::channel(summary.clone());
        let (frames_tx, frames_rx) = watch::channel(None);
        let handle = Arc::new(Handle {
            commands,
            summary: status_rx,
            frames: frames_rx,
            stop: Arc::new(AtomicBool::new(false)),
            viewers: Arc::new(AtomicUsize::new(0)),
            created: Instant::now(),
            policy: self.policy,
        });
        let mut sessions = self.sessions.lock();
        // This reservation is atomic with insertion and precedes any native
        // initialization. Terminal states are only published after GPU Drop.
        if sessions
            .values()
            .any(|h| !h.summary.borrow().state.terminal())
        {
            return Err(LabError::conflict(
                "one lab session may own the GPU at a time; stop the current lab session first",
            ));
        }
        while sessions.len() >= TERMINAL_RETENTION {
            if let Some(oldest) = sessions
                .iter()
                .min_by_key(|(_, h)| h.created)
                .map(|(id, _)| *id)
            {
                sessions.remove(&oldest);
            }
        }
        sessions.insert(summary.id, handle.clone());
        let control = ActorControl {
            stop: handle.stop.clone(),
            viewers: handle.viewers.clone(),
            policy: handle.policy,
        };
        let factory = self.factory.clone();
        let initial = summary.clone();
        let spawn = std::thread::Builder::new()
            .name(format!("lab-{}", summary.id))
            .spawn(move || {
                let mut summary = initial;
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_actor(
                        &factory,
                        &control,
                        receiver,
                        &status_tx,
                        &frames_tx,
                        &mut summary,
                    )
                }));
                // run_actor's backend is now dropped, even if its code panicked.
                match result {
                    Ok(Ok(())) => summary.state = LabState::Stopped,
                    Ok(Err(error)) => {
                        summary.state = LabState::Failed;
                        summary.last_error = Some(error.to_string());
                    }
                    Err(_) => {
                        summary.state = LabState::Failed;
                        summary.last_error = Some(
                            "lab owner thread panicked; native resources were released".into(),
                        );
                    }
                }
                summary.sample_count = 0;
                frames_tx.send_replace(None);
                status_tx.send_replace(summary);
            });
        if let Err(error) = spawn {
            sessions.remove(&summary.id);
            return Err(LabError::failed(format!(
                "failed to start lab owner: {error}"
            )));
        }
        Ok(summary)
    }
}

fn update_diagnostics(summary: &mut LabSummary, diagnostics: LabDiagnostics) {
    summary.time_s = diagnostics.time_s;
    summary.completed_steps = diagnostics.completed_steps;
    if !diagnostics.warnings.is_empty() {
        summary.state = LabState::Paused;
        summary.last_error = Some(format!(
            "Automatically paused: {}",
            diagnostics.warnings.join("; ")
        ));
    }
    summary.diagnostics = diagnostics;
}

fn publish_frame(
    backend: &mut dyn Backend,
    summary: &mut LabSummary,
    frames: &watch::Sender<Option<Bytes>>,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let records = backend.sample(summary.preview_budget)?;
    anyhow::ensure!(
        records.len() <= summary.preview_budget as usize,
        "backend exceeded requested preview budget"
    );
    let sequence = summary
        .frame_sequence
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("lab frame sequence exhausted"))?;
    let mut packet = encode_frame(
        &FrameMetadata {
            config: &summary.config,
            sequence,
            sampling_generation: summary.sampling_generation,
            time_s: summary.time_s,
            completed_steps: summary.completed_steps,
            seconds_per_step: summary.performance.seconds_per_step,
            budget: summary.preview_budget,
        },
        &records,
    )?;
    backend.append_surface(&mut packet)?;
    summary.frame_sequence = sequence;
    summary.sample_count = records.len();
    summary.performance.frames_published = sequence;
    summary.performance.sample_bytes = packet.len();
    summary.performance.last_sample_seconds = started.elapsed().as_secs_f64();
    frames.send_replace(Some(packet.into()));
    Ok(())
}

fn advance(backend: &mut dyn Backend, summary: &mut LabSummary, steps: u32) -> anyhow::Result<()> {
    let started = Instant::now();
    let before_time = summary.time_s;
    let before_steps = summary.completed_steps;
    let result = backend.advance(steps);
    let elapsed = started.elapsed().as_secs_f64();
    // A failed native call may have advanced a bounded prefix. Query its
    // actual clock when possible; never silently add the requested count.
    let diagnostics = match result {
        Ok(diagnostics) => diagnostics,
        Err(error) => {
            if let Ok(diagnostics) = backend.diagnostics() {
                update_diagnostics(summary, diagnostics);
            } else if let Some(clock) = error.downcast_ref::<sim_lab::LabAdvanceError>() {
                summary.diagnostics.details.insert(
                    "last_valid_time_s".into(),
                    json!(summary.diagnostics.time_s),
                );
                summary
                    .diagnostics
                    .details
                    .insert("field_telemetry_valid_at_current_time".into(), json!(false));
                summary.time_s = clock.time_s;
                summary.completed_steps = clock.completed_steps;
                summary.diagnostics.warnings.push("The displayed field diagnostics belong to the last valid state, not the failed physical epoch.".into());
            } else {
                summary
                    .diagnostics
                    .details
                    .insert("clock_is_last_valid".into(), json!(true));
                summary.diagnostics.warnings.push("CUDA telemetry could not be recovered after failure; the displayed clock and diagnostics are the last valid measurements.".into());
            }
            record_advance_performance(summary, before_time, before_steps, elapsed);
            return Err(error);
        }
    };
    anyhow::ensure!(
        diagnostics.time_s.is_finite()
            && diagnostics.time_s >= before_time
            && diagnostics.completed_steps >= before_steps,
        "native clock regressed after advance"
    );
    update_diagnostics(summary, diagnostics);
    record_advance_performance(summary, before_time, before_steps, elapsed);
    Ok(())
}

fn record_advance_performance(
    summary: &mut LabSummary,
    before_time: f64,
    before_steps: u64,
    elapsed: f64,
) {
    let accepted_steps = summary.completed_steps.saturating_sub(before_steps);
    summary.performance.last_advance_seconds = elapsed;
    summary.performance.seconds_per_step = if accepted_steps > 0 {
        elapsed / accepted_steps as f64
    } else {
        0.0
    };
    summary.performance.last_batch_steps = u32::try_from(accepted_steps).unwrap_or(u32::MAX);
    summary.performance.simulation_seconds_per_wall_second =
        (summary.time_s - before_time).max(0.0) / elapsed.max(1.0e-9);
}

fn run_actor(
    factory: &Factory,
    handle: &ActorControl,
    commands: Receiver<Command>,
    status: &watch::Sender<LabSummary>,
    frames: &watch::Sender<Option<Bytes>>,
    summary: &mut LabSummary,
) -> anyhow::Result<()> {
    if handle.stop.load(Ordering::Acquire) {
        return Ok(());
    }
    let initialization_started = Instant::now();
    let mut backend = factory(&summary.config)?;
    summary.performance.init_elapsed_seconds = initialization_started.elapsed().as_secs_f64();
    if handle.stop.load(Ordering::Acquire) {
        return Ok(());
    }
    update_diagnostics(summary, backend.diagnostics()?);
    summary.state = LabState::Paused;
    publish_frame(backend.as_mut(), summary, frames)?;
    status.send_replace(summary.clone());
    let frame_interval = handle.policy.frame_interval;
    let mut next_preview = Instant::now() + frame_interval;
    let mut last_viewer = Instant::now();
    loop {
        if handle.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let command = if summary.state == LabState::Running {
            match commands.try_recv() {
                Ok(command) => Some(command),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return Ok(()),
            }
        } else {
            match commands.recv_timeout(Duration::from_millis(25)) {
                Ok(command) => Some(command),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
        };
        if handle.stop.load(Ordering::Acquire) {
            if let Some(command) = command {
                command.respond(Err(LabError::conflict("lab session is stopping")));
            }
            return Ok(());
        }
        if let Some(command) = command {
            if command.cancelled() {
                command.respond(Err(LabError::conflict(
                    "lab command expired before execution",
                )));
                continue;
            }
            let operation = match command.kind {
                CommandKind::Play => {
                    if !summary.diagnostics.warnings.is_empty() {
                        command.respond(Err(LabError::conflict("scientific warnings require a revised configuration; stop and recreate the session")));
                        continue;
                    }
                    summary.state = LabState::Running;
                    summary.last_error = None;
                    last_viewer = Instant::now();
                    Ok(())
                }
                CommandKind::Pause => {
                    summary.state = LabState::Paused;
                    publish_frame(backend.as_mut(), summary, frames)
                }
                CommandKind::Step(steps) => {
                    if !summary.diagnostics.warnings.is_empty() {
                        command.respond(Err(LabError::conflict("scientific warnings require a revised configuration; stop and recreate the session")));
                        continue;
                    }
                    if summary.state != LabState::Paused {
                        command.respond(Err(LabError::conflict(
                            "pause the lab session before single-stepping",
                        )));
                        continue;
                    }
                    advance(backend.as_mut(), summary, steps).and_then(|()| {
                        if handle.stop.load(Ordering::Acquire) {
                            Ok(())
                        } else {
                            publish_frame(backend.as_mut(), summary, frames)
                        }
                    })
                }
                CommandKind::Impulse(impulse) => {
                    if !summary.diagnostics.warnings.is_empty() {
                        command.respond(Err(LabError::conflict(
                            "resolve scientific warnings before perturbing the liquid",
                        )));
                        continue;
                    }
                    backend.impulse(impulse).and_then(|()| {
                        summary.liquid_impulses += 1;
                        advance(backend.as_mut(), summary, 1)?;
                        publish_frame(backend.as_mut(), summary, frames)
                    })
                }
                CommandKind::Preview(budget) => {
                    if budget != summary.preview_budget {
                        summary.sampling_generation = summary
                            .sampling_generation
                            .checked_add(1)
                            .ok_or_else(|| anyhow::anyhow!("sampling generation exhausted"))?;
                        summary.preview_budget = budget;
                    }
                    publish_frame(backend.as_mut(), summary, frames)
                }
                CommandKind::Wake => Ok(()),
            };
            if let Err(error) = operation {
                command.respond(Err(LabError::failed(error.to_string())));
                return Err(error);
            }
            status.send_replace(summary.clone());
            command.respond(Ok(summary.clone()));
            // Always reconsider priority stop before a subsequent GPU batch.
            continue;
        }
        if summary.state != LabState::Running {
            continue;
        }
        if handle.viewers.load(Ordering::Acquire) > 0 {
            last_viewer = Instant::now();
        }
        if last_viewer.elapsed() >= handle.policy.idle_pause {
            summary.state = LabState::Paused;
            publish_frame(backend.as_mut(), summary, frames)?;
            status.send_replace(summary.clone());
            continue;
        }
        let previous = summary.performance.seconds_per_step;
        let steps = if previous > 0.0 {
            let remaining = next_preview.saturating_duration_since(Instant::now());
            (remaining.as_secs_f64().min(0.02) / previous)
                .floor()
                .clamp(1.0, f64::from(MAX_STEP_COUNT)) as u32
        } else {
            1
        };
        advance(backend.as_mut(), summary, steps)?;
        if handle.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        if Instant::now() >= next_preview || summary.state != LabState::Running {
            publish_frame(backend.as_mut(), summary, frames)?;
            next_preview += frame_interval;
            let now = Instant::now();
            if next_preview <= now {
                next_preview = now + frame_interval;
            }
        }
        status.send_replace(summary.clone());
    }
}

pub fn router() -> Router<Arc<crate::app::AppState>> {
    Router::new()
        .route("/api/lab/catalog", get(get_catalog))
        .route("/api/lab/sessions", get(list_sessions).post(create_session))
        .route("/api/lab/sessions/{id}", get(get_session))
        .route("/api/lab/sessions/{id}/play", post(play_session))
        .route("/api/lab/sessions/{id}/pause", post(pause_session))
        .route("/api/lab/sessions/{id}/step", post(step_session))
        .route("/api/lab/sessions/{id}/impulse", post(impulse_session))
        .route("/api/lab/sessions/{id}/preview", post(preview_session))
        .route("/api/lab/sessions/{id}/stop", post(stop_session))
        .route("/ws/lab/{id}", get(ws_session))
        .layer(DefaultBodyLimit::max(32 * 1024))
}

async fn get_catalog() -> Json<Value> {
    Json(
        json!({"version":1,"solver_version":option_env!("SIM_BUILD_REVISION").unwrap_or(env!("CARGO_PKG_VERSION")),
            "galaxy_url":std::env::var("SIM_GALAXY_URL").unwrap_or_else(|_| "/".into()),
            "galaxy_port":std::env::var("SIM_GALAXY_PORT").ok().and_then(|value| value.parse::<u16>().ok()),
            "presets":catalog(),"limits":{
            "active_sessions":1,"terminal_retention":TERMINAL_RETENTION,"max_preview_records":sim_lab_core::config::MAX_PREVIEW_RECORDS,
            "max_step_count":MAX_STEP_COUNT,"max_viewers":MAX_VIEWERS,"gpu_memory_budget_bytes":MEMORY_LIMIT_BYTES,
            "command_timeout_seconds":COMMAND_TIMEOUT.as_secs(),"idle_pause_seconds":180
        }}),
    )
}
async fn list_sessions(State(state): State<Arc<crate::app::AppState>>) -> Json<Vec<LabSummary>> {
    Json(state.lab.list())
}
async fn create_session(
    State(state): State<Arc<crate::app::AppState>>,
    Json(request): Json<CreateRequest>,
) -> Result<(StatusCode, Json<LabSummary>), LabError> {
    Ok((StatusCode::ACCEPTED, Json(state.lab.create(request)?)))
}
async fn get_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<LabSummary>, LabError> {
    Ok(Json(state.lab.handle(id)?.summary()))
}
async fn play_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<LabSummary>, LabError> {
    Ok(Json(
        state.lab.handle(id)?.command(CommandKind::Play).await?,
    ))
}
async fn pause_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<LabSummary>, LabError> {
    Ok(Json(
        state.lab.handle(id)?.command(CommandKind::Pause).await?,
    ))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepRequest {
    steps: u32,
}
async fn step_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
    Json(request): Json<StepRequest>,
) -> Result<Json<LabSummary>, LabError> {
    if !(1..=MAX_STEP_COUNT).contains(&request.steps) {
        return Err(LabError::invalid(format!(
            "steps must be 1..={MAX_STEP_COUNT}"
        )));
    }
    Ok(Json(
        state
            .lab
            .handle(id)?
            .command(CommandKind::Step(request.steps))
            .await?,
    ))
}
async fn impulse_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
    Json(impulse): Json<sim_lab::LiquidImpulse>,
) -> Result<Json<LabSummary>, LabError> {
    let handle = state.lab.handle(id)?;
    impulse
        .validate(&handle.summary().config)
        .map_err(|e| LabError::invalid(e.to_string()))?;
    Ok(Json(handle.command(CommandKind::Impulse(impulse)).await?))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewRequest {
    budget: u32,
}
async fn preview_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
    Json(request): Json<PreviewRequest>,
) -> Result<Json<LabSummary>, LabError> {
    validate_budget(request.budget)?;
    Ok(Json(
        state
            .lab
            .handle(id)?
            .command(CommandKind::Preview(request.budget))
            .await?,
    ))
}
async fn stop_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<LabSummary>, LabError> {
    Ok(Json(state.lab.handle(id)?.stop().await?))
}

struct Viewer(Arc<AtomicUsize>);
impl Viewer {
    fn acquire(count: Arc<AtomicUsize>) -> Result<Self, LabError> {
        count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_VIEWERS).then_some(n + 1)
            })
            .map_err(|_| {
                LabError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "lab frame viewer limit reached",
                )
            })?;
        Ok(Self(count))
    }
}
impl Drop for Viewer {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Deserialize, Default)]
struct LabStreamOptions {
    #[serde(default)]
    surface: bool,
}

async fn ws_session(
    State(state): State<Arc<crate::app::AppState>>,
    Path(id): Path<Uuid>,
    Query(options): Query<LabStreamOptions>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, LabError> {
    let handle = state.lab.handle(id)?;
    if handle.summary.borrow().state.terminal() {
        return Err(LabError::new(StatusCode::GONE, "lab session has ended"));
    }
    let viewer = Viewer::acquire(handle.viewers.clone())?;
    Ok(upgrade
        .max_message_size(256)
        .max_frame_size(256)
        .on_upgrade(move |socket| stream_frames(socket, handle, viewer, options.surface)))
}

async fn send(socket: &mut WebSocket, message: Message) -> Result<(), ()> {
    tokio::time::timeout(SOCKET_TIMEOUT, socket.send(message))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())
}
async fn receive(
    socket: &mut WebSocket,
    message: Option<Result<Message, axum::Error>>,
) -> Result<bool, ()> {
    match message {
        Some(Ok(Message::Text(text))) if text.as_str() == "ack" => Ok(true),
        Some(Ok(Message::Ping(bytes))) => {
            send(socket, Message::Pong(bytes)).await?;
            Ok(false)
        }
        Some(Ok(Message::Pong(_))) => Ok(false),
        _ => Err(()),
    }
}

async fn stream_frames(mut socket: WebSocket, handle: Arc<Handle>, _viewer: Viewer, surface: bool) {
    let mut frames = handle.frames.clone();
    let mut last_sequence = None;
    let mut heartbeat = tokio::time::interval(Duration::from_secs(15));
    let mut last_received = Instant::now();
    'connection: loop {
        let latest = frames.borrow_and_update().clone();
        if let Some(frame) = latest {
            let sequence =
                u64::from_le_bytes(frame[16..24].try_into().expect("encoded frame header"));
            if last_sequence != Some(sequence) {
                let frame = if surface {
                    frame
                } else {
                    let count =
                        u32::from_le_bytes(frame[12..16].try_into().expect("encoded record count"))
                            as usize;
                    frame.slice(
                        ..sim_lab_core::frame::HEADER_BYTES
                            + count * sim_lab_core::frame::RECORD_BYTES,
                    )
                };
                if send(&mut socket, Message::Binary(frame)).await.is_err() {
                    break;
                }
                last_sequence = Some(sequence);
                let deadline = tokio::time::Instant::now() + ACK_TIMEOUT;
                // Exactly one frame in flight. Watch retains only the latest
                // replacement while an untrusted/slow client acknowledges.
                loop {
                    tokio::select! {
                        changed = frames.changed() => {
                            if changed.is_err() || frames.borrow().is_none() { break 'connection; }
                        }
                        message = tokio::time::timeout_at(deadline, socket.recv()) => {
                            match message {
                                Ok(message) => {
                                    last_received = Instant::now();
                                    match receive(&mut socket, message).await { Ok(true) => break, Ok(false) => {}, Err(()) => break 'connection }
                                }
                                Err(_) => break 'connection,
                            }
                        }
                    }
                }
                continue;
            }
        }
        tokio::select! {
            changed = frames.changed() => if changed.is_err() || frames.borrow().is_none() { break; },
            message = socket.recv() => {
                last_received = Instant::now();
                if receive(&mut socket, message).await.is_err() { break; }
            }
            _ = heartbeat.tick() => {
                if last_received.elapsed() > Duration::from_secs(45) || send(&mut socket, Message::Ping(Bytes::new())).await.is_err() { break; }
            }
        }
    }
    let _ = send(&mut socket, Message::Close(None)).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message as ClientMessage;

    #[derive(Default)]
    struct FakeState {
        creates: AtomicUsize,
        drops: AtomicUsize,
        steps: AtomicUsize,
        entered: AtomicBool,
        delay_ms: AtomicUsize,
        warn_after: AtomicUsize,
        fail_advance: AtomicBool,
        panic_advance: AtomicBool,
        fail_create: AtomicBool,
    }
    struct FakeBackend {
        config: LabConfig,
        state: Arc<FakeState>,
        owner: std::thread::ThreadId,
    }
    #[test]
    fn failed_field_reductions_preserve_known_clock_without_fabricating_fields() {
        struct Broken;
        impl Backend for Broken {
            fn advance(&mut self, _: u32) -> anyhow::Result<LabDiagnostics> {
                Err(sim_lab::LabAdvanceError::new(
                    0.123,
                    41,
                    anyhow::anyhow!("invalid native state"),
                )
                .into())
            }
            fn diagnostics(&mut self) -> anyhow::Result<LabDiagnostics> {
                anyhow::bail!("invalid reduction")
            }
            fn sample(&mut self, _: u32) -> anyhow::Result<Vec<[f32; 8]>> {
                anyhow::bail!("invalid state")
            }
        }
        let state = Arc::new(FakeState::default());
        let registry = registry(state, Policy::default());
        let mut summary = registry.create(request()).unwrap();
        summary.time_s = 0.12;
        summary.completed_steps = 40;
        summary.diagnostics.time_s = 0.12;
        summary.diagnostics.mass_kg = 7.0;
        assert!(advance(&mut Broken, &mut summary, 64).is_err());
        assert_eq!(summary.time_s, 0.123);
        assert_eq!(summary.completed_steps, 41);
        assert_eq!(summary.performance.last_batch_steps, 1);
        assert_eq!(
            summary.performance.seconds_per_step,
            summary.performance.last_advance_seconds
        );
        assert!(
            (summary.performance.simulation_seconds_per_wall_second
                * summary.performance.last_advance_seconds.max(1e-9)
                - 0.003)
                .abs()
                < 1e-12
        );
        assert_eq!(summary.diagnostics.mass_kg, 7.0);
        assert_eq!(
            summary.diagnostics.details["last_valid_time_s"],
            json!(0.12)
        );
        assert_eq!(
            summary.diagnostics.details["field_telemetry_valid_at_current_time"],
            json!(false)
        );
    }
    impl Drop for FakeBackend {
        fn drop(&mut self) {
            assert_eq!(self.owner, std::thread::current().id());
            self.state.drops.fetch_add(1, Ordering::AcqRel);
        }
    }
    impl Backend for FakeBackend {
        fn advance(&mut self, steps: u32) -> anyhow::Result<LabDiagnostics> {
            self.state.entered.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(
                self.state.delay_ms.load(Ordering::Acquire) as u64,
            ));
            assert!(
                !self.state.panic_advance.load(Ordering::Acquire),
                "injected worker panic"
            );
            self.state.steps.fetch_add(steps as usize, Ordering::AcqRel);
            anyhow::ensure!(
                !self.state.fail_advance.load(Ordering::Acquire),
                "injected post-advance error"
            );
            self.diagnostics()
        }
        fn diagnostics(&mut self) -> anyhow::Result<LabDiagnostics> {
            let steps = self.state.steps.load(Ordering::Acquire);
            let warn_after = self.state.warn_after.load(Ordering::Acquire);
            Ok(LabDiagnostics {
                time_s: steps as f64 * self.config.dt_s(),
                completed_steps: steps as u64,
                mass_kg: 1.0,
                warnings: if warn_after != 0 && steps >= warn_after {
                    vec!["injected scientific warning".into()]
                } else {
                    Vec::new()
                },
                ..LabDiagnostics::default()
            })
        }
        fn sample(&mut self, budget: u32) -> anyhow::Result<Vec<[f32; 8]>> {
            let LabConfig::Aero(c) = &self.config else {
                anyhow::bail!("fake supports only aero");
            };
            let stride = c.sample_stride(budget) as usize;
            let mut result = Vec::new();
            for z in (0..c.nz).step_by(stride) {
                for y in (0..c.ny).step_by(stride) {
                    for x in (0..c.nx).step_by(stride) {
                        result.push([
                            (f64::from(x) + 0.5) as f32 * c.dx_m as f32,
                            (f64::from(y) + 0.5) as f32 * c.dx_m as f32,
                            (f64::from(z) + 0.5) as f32 * c.dx_m as f32,
                            self.state.steps.load(Ordering::Acquire) as f32 * 0.0001,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        ]);
                    }
                }
            }
            Ok(result)
        }
    }
    fn registry(state: Arc<FakeState>, policy: Policy) -> LabRegistry {
        LabRegistry {
            sessions: Arc::default(),
            policy,
            factory: Arc::new(move |config| {
                state.creates.fetch_add(1, Ordering::AcqRel);
                anyhow::ensure!(
                    !state.fail_create.load(Ordering::Acquire),
                    "injected initialization failure"
                );
                Ok(Box::new(FakeBackend {
                    config: config.clone(),
                    state: state.clone(),
                    owner: std::thread::current().id(),
                }))
            }),
        }
    }
    fn request() -> CreateRequest {
        let preset = catalog()
            .into_iter()
            .find(|p| p.id == "aero-vortex")
            .unwrap();
        let LabConfig::Aero(mut c) = preset.config else {
            unreachable!()
        };
        c.nx = 8;
        c.ny = 8;
        c.nz = 8;
        CreateRequest {
            preset_id: preset.id.into(),
            config: Some(LabConfig::Aero(c)),
            preview_budget: Some(64),
        }
    }
    async fn wait_for(handle: &Handle, predicate: impl Fn(&LabSummary) -> bool) -> LabSummary {
        let mut status = handle.summary.clone();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let value = status.borrow_and_update().clone();
                if predicate(&value) {
                    return value;
                }
                status
                    .changed()
                    .await
                    .expect("status closed before expected transition");
            }
        })
        .await
        .expect("lab transition timed out")
    }
    async fn wait_atomic(value: &AtomicUsize, expected: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while value.load(Ordering::Acquire) != expected {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn stock_session_summaries_retain_preset_horizon_and_refinement_limits() {
        let state = Arc::new(FakeState::default());
        state.fail_create.store(true, Ordering::Release);
        let registry = registry(state, Policy::default());
        for id in ["drop-impact", "gravity-maze"] {
            let preset = catalog().into_iter().find(|p| p.id == id).unwrap();
            for explicit_config in [None, Some(preset.config.clone())] {
                let summary = registry
                    .create(CreateRequest {
                        preset_id: id.into(),
                        config: explicit_config,
                        preview_budget: Some(64),
                    })
                    .unwrap();
                assert_eq!(summary.title, preset.title);
                assert_eq!(summary.limitations, preset.limitations);
                assert!(
                    summary
                        .limitations
                        .iter()
                        .any(|text| text.contains("High resolution is unavailable"))
                );
                wait_for(&registry.handle(summary.id).unwrap(), |summary| {
                    summary.state == LabState::Failed
                })
                .await;
            }
        }
    }

    #[tokio::test]
    async fn flip_metadata_is_immutable_and_does_not_inherit_sph_claims() {
        let state = Arc::new(FakeState::default());
        state.fail_create.store(true, Ordering::Release);
        let registry = registry(state, Policy::default());
        let preset = catalog()
            .into_iter()
            .find(|p| p.id == "gravity-maze-flip")
            .unwrap();
        let created = registry
            .create(CreateRequest {
                preset_id: preset.id.into(),
                config: None,
                preview_budget: Some(64),
            })
            .unwrap();
        assert_eq!(created.module, "liquid");
        assert_eq!(created.solver_backend, "cuda_mac_apic");
        assert_eq!(created.solver_label, preset.solver_label);
        assert_eq!(created.solver_label, "Incompressible MAC APIC");
        assert!(
            created
                .capabilities
                .iter()
                .any(|s| s == "affine_kinetic_energy")
        );
        let LabConfig::LiquidFlip(config) = &created.config else {
            unreachable!()
        };
        assert_eq!(config.flip_ratio, 0.0);
        assert_eq!(config.markers_per_axis, 3);
        assert_eq!(created.projection_method.as_deref(), Some("mac_mgpcg"));
        assert_eq!(created.validation_status, "experimental");
        assert_eq!(created.limitations, preset.limitations);
        assert!(
            created
                .limitations
                .iter()
                .any(|s| s.contains("Density is prescribed"))
        );
        assert!(
            !created
                .limitations
                .iter()
                .any(|s| s.contains("passes the documented") || s.contains("Tait"))
        );
        let failed = wait_for(&registry.handle(created.id).unwrap(), |s| {
            s.state == LabState::Failed
        })
        .await;
        assert_eq!(failed.solver_backend, created.solver_backend);
        assert_eq!(failed.capabilities, created.capabilities);
        let sph = catalog()
            .into_iter()
            .find(|p| p.id == "gravity-maze")
            .unwrap()
            .config;
        assert!(
            registry
                .create(CreateRequest {
                    preset_id: preset.id.into(),
                    config: Some(sph),
                    preview_budget: Some(64)
                })
                .is_err()
        );
    }

    #[test]
    fn performance_uses_actual_accepted_physical_prefix() {
        struct Prefix(bool);
        impl Backend for Prefix {
            fn advance(&mut self, _: u32) -> anyhow::Result<LabDiagnostics> {
                if self.0 {
                    anyhow::bail!("injected failure after accepted prefix")
                } else {
                    self.diagnostics()
                }
            }
            fn diagnostics(&mut self) -> anyhow::Result<LabDiagnostics> {
                Ok(LabDiagnostics {
                    time_s: 0.002,
                    completed_steps: 2,
                    ..LabDiagnostics::default()
                })
            }
            fn sample(&mut self, _: u32) -> anyhow::Result<Vec<[f32; 8]>> {
                unreachable!()
            }
        }
        let registry = registry(Arc::new(FakeState::default()), Policy::default());
        let mut summary = registry.create(request()).unwrap();
        for fails in [false, true] {
            summary.time_s = 0.001;
            summary.completed_steps = 1;
            assert_eq!(
                advance(&mut Prefix(fails), &mut summary, 64).is_err(),
                fails
            );
            assert_eq!(summary.performance.last_batch_steps, 1);
            assert_eq!(
                summary.performance.seconds_per_step,
                summary.performance.last_advance_seconds
            );
            assert!(
                (summary.performance.simulation_seconds_per_wall_second
                    * summary.performance.last_advance_seconds.max(1e-9)
                    - 0.001)
                    .abs()
                    < 1e-12
            );
        }
    }

    #[tokio::test]
    async fn session_metadata_tracks_actual_surface_tension_and_catalog_membership() {
        let state = Arc::new(FakeState::default());
        // Metadata is produced before allocation; fail the injected factory
        // deliberately so this check cannot invoke CUDA or a liquid solver.
        state.fail_create.store(true, Ordering::Release);
        let registry = registry(state, Policy::default());
        let preset = catalog()
            .into_iter()
            .find(|preset| preset.id == "gravity-maze")
            .unwrap();
        for resolution in &preset.resolutions {
            let summary = registry
                .create(CreateRequest {
                    preset_id: preset.id.into(),
                    config: Some(resolution.config.clone()),
                    preview_budget: Some(64),
                })
                .unwrap();
            assert_eq!(summary.title, preset.title);
            assert!(summary.limitations[0].contains("surface tension is disabled"));
            assert!(
                !summary
                    .limitations
                    .iter()
                    .any(|text| text.contains("Custom parameters"))
            );
            wait_for(&registry.handle(summary.id).unwrap(), |summary| {
                summary.state == LabState::Failed
            })
            .await;
        }
        let LabConfig::Liquid(mut config) = preset.config else {
            unreachable!()
        };
        config.surface_tension_n_m = 0.072;
        let summary = registry
            .create(CreateRequest {
                preset_id: preset.id.into(),
                config: Some(LabConfig::Liquid(config)),
                preview_budget: Some(64),
            })
            .unwrap();
        assert!(summary.title.ends_with("(custom parameters)"));
        assert!(summary.limitations[0].starts_with("Experimental capillarity:"));
        assert!(
            !summary
                .limitations
                .iter()
                .any(|text| text.contains("surface tension is disabled"))
        );
        assert!(
            !summary
                .limitations
                .iter()
                .any(|text| text.contains("Only the balanced covered maze has passed"))
        );
        assert!(
            summary
                .limitations
                .iter()
                .any(|text| { text.contains("catalog description describes the stock preset") })
        );
        assert!(
            summary
                .limitations
                .iter()
                .any(|text| { text.contains("resolution-dependent numerical viscosity") })
        );
        wait_for(&registry.handle(summary.id).unwrap(), |summary| {
            summary.state == LabState::Failed
        })
        .await;
    }

    #[tokio::test]
    async fn lifecycle_budget_generation_and_admission_are_bounded() {
        let state = Arc::new(FakeState::default());
        let registry = registry(state.clone(), Policy::default());
        let mut invalid = request();
        invalid.preview_budget = Some(0);
        assert_eq!(
            registry.create(invalid).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let mut invalid = request();
        invalid.preset_id = "not-a-preset".into();
        assert!(registry.create(invalid).is_err());
        let mut invalid = request();
        if let Some(LabConfig::Aero(c)) = invalid.config.as_mut() {
            c.scenario = 1;
        }
        assert!(registry.create(invalid).is_err());
        assert_eq!(state.creates.load(Ordering::Acquire), 0);
        let initial = registry.create(request()).unwrap();
        assert_eq!(initial.state, LabState::Initializing);
        assert_eq!(
            registry.create(request()).unwrap_err().status,
            StatusCode::CONFLICT
        );
        let handle = registry.handle(initial.id).unwrap();
        let ready = wait_for(&handle, |s| s.state == LabState::Paused).await;
        assert_eq!((ready.frame_sequence, ready.sample_count), (1, 64));
        let stepped = handle.command(CommandKind::Step(3)).await.unwrap();
        assert_eq!(stepped.completed_steps, 3);
        assert_eq!(stepped.time_s, 3.0 * stepped.config.dt_s());
        let refreshed = handle.command(CommandKind::Preview(8)).await.unwrap();
        assert_eq!(
            (
                refreshed.completed_steps,
                refreshed.sampling_generation,
                refreshed.sample_count
            ),
            (3, 1, 8)
        );
        assert!(refreshed.frame_sequence > stepped.frame_sequence);
        assert_eq!(
            refreshed.performance.frames_published,
            refreshed.frame_sequence
        );
        assert_eq!(refreshed.performance.sample_bytes, 128 + 8 * 32);
        let repeated = handle.command(CommandKind::Preview(8)).await.unwrap();
        assert_eq!(repeated.sampling_generation, 1);
        assert_eq!(handle.stop().await.unwrap().state, LabState::Stopped);
        assert_eq!(state.drops.load(Ordering::Acquire), 1);
        assert!(handle.frames.borrow().is_none());
        assert!(handle.command(CommandKind::Play).await.is_err());
        let replacement = registry.create(request()).unwrap();
        registry
            .handle(replacement.id)
            .unwrap()
            .stop()
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn worker_failures_release_admission_and_report_actual_clock() {
        for panic in [false, true] {
            let state = Arc::new(FakeState::default());
            let registry = registry(state.clone(), Policy::default());
            let summary = registry.create(request()).unwrap();
            let handle = registry.handle(summary.id).unwrap();
            wait_for(&handle, |s| s.state == LabState::Paused).await;
            if panic {
                state.panic_advance.store(true, Ordering::Release);
            } else {
                state.fail_advance.store(true, Ordering::Release);
            }
            assert!(handle.command(CommandKind::Step(2)).await.is_err());
            let failed = wait_for(&handle, |s| s.state == LabState::Failed).await;
            assert_eq!(state.drops.load(Ordering::Acquire), 1);
            assert!(failed.last_error.is_some());
            if !panic {
                assert_eq!(failed.completed_steps, 2);
            }
            assert!(handle.frames.borrow().is_none());
            state.panic_advance.store(false, Ordering::Release);
            state.fail_advance.store(false, Ordering::Release);
            let next = registry.create(request()).unwrap();
            registry.handle(next.id).unwrap().stop().await.unwrap();
        }
        let state = Arc::new(FakeState::default());
        state.fail_create.store(true, Ordering::Release);
        let registry = registry(state, Policy::default());
        let failed = registry.create(request()).unwrap();
        wait_for(&registry.handle(failed.id).unwrap(), |s| {
            s.state == LabState::Failed
        })
        .await;
    }

    #[tokio::test]
    async fn stop_bypasses_full_queue_and_waits_for_native_drop() {
        let state = Arc::new(FakeState::default());
        state.delay_ms.store(60, Ordering::Release);
        let registry = registry(state.clone(), Policy::default());
        let summary = registry.create(request()).unwrap();
        let handle = registry.handle(summary.id).unwrap();
        wait_for(&handle, |s| s.state == LabState::Paused).await;
        let first_handle = handle.clone();
        let first = tokio::spawn(async move { first_handle.command(CommandKind::Step(1)).await });
        tokio::time::timeout(Duration::from_secs(1), async {
            while !state.entered.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        let mut pending = Vec::new();
        for _ in 0..COMMAND_CAPACITY {
            let (reply, receive) = oneshot::channel();
            pending.push(receive);
            handle
                .commands
                .try_send(Command {
                    kind: CommandKind::Step(5),
                    reply: Some(reply),
                    deadline: Instant::now() + Duration::from_secs(2),
                })
                .unwrap();
        }
        assert_eq!(
            handle.command(CommandKind::Pause).await.unwrap_err().status,
            StatusCode::TOO_MANY_REQUESTS
        );
        let stopped = handle.stop().await.unwrap();
        assert_eq!(
            (
                stopped.state,
                state.steps.load(Ordering::Acquire),
                state.drops.load(Ordering::Acquire)
            ),
            (LabState::Stopped, 1, 1)
        );
        first.await.unwrap().unwrap();
        drop(pending);
    }

    #[tokio::test]
    async fn timed_out_queued_command_does_not_execute_later() {
        let state = Arc::new(FakeState::default());
        state.delay_ms.store(80, Ordering::Release);
        let registry = registry(
            state.clone(),
            Policy {
                command_timeout: Duration::from_millis(15),
                ..Policy::default()
            },
        );
        let summary = registry.create(request()).unwrap();
        let handle = registry.handle(summary.id).unwrap();
        wait_for(&handle, |s| s.state == LabState::Paused).await;
        assert_eq!(
            handle
                .command(CommandKind::Step(1))
                .await
                .unwrap_err()
                .status,
            StatusCode::GATEWAY_TIMEOUT
        );
        assert_eq!(
            handle
                .command(CommandKind::Step(5))
                .await
                .unwrap_err()
                .status,
            StatusCode::GATEWAY_TIMEOUT
        );
        wait_for(&handle, |s| s.completed_steps == 1).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(state.steps.load(Ordering::Acquire), 1);
        handle.stop().await.unwrap();
    }

    #[tokio::test]
    async fn warning_and_idle_pause_publish_the_current_physical_epoch() {
        for warned in [false, true] {
            let state = Arc::new(FakeState::default());
            state.delay_ms.store(2, Ordering::Release);
            if warned {
                state.warn_after.store(1, Ordering::Release);
            }
            let registry = registry(
                state.clone(),
                Policy {
                    idle_pause: Duration::from_millis(15),
                    frame_interval: Duration::from_secs(10),
                    ..Policy::default()
                },
            );
            let summary = registry.create(request()).unwrap();
            let handle = registry.handle(summary.id).unwrap();
            wait_for(&handle, |s| s.state == LabState::Paused).await;
            handle.command(CommandKind::Play).await.unwrap();
            let paused = wait_for(&handle, |s| {
                s.state == LabState::Paused && s.completed_steps > 0
            })
            .await;
            let frame = handle.frames.borrow().clone().unwrap();
            assert_eq!(
                u64::from_le_bytes(frame[112..120].try_into().unwrap()),
                paused.completed_steps
            );
            assert_eq!(
                f64::from_le_bytes(frame[24..32].try_into().unwrap()),
                paused.time_s
            );
            assert_eq!(!paused.diagnostics.warnings.is_empty(), warned);
            if warned {
                assert!(handle.command(CommandKind::Play).await.is_err());
                assert!(handle.command(CommandKind::Step(1)).await.is_err());
                assert_eq!(
                    state.steps.load(Ordering::Acquire) as u64,
                    paused.completed_steps
                );
            }
            handle.stop().await.unwrap();
        }
    }

    #[tokio::test]
    async fn registry_drop_and_terminal_retention_do_not_leak_owners() {
        let state = Arc::new(FakeState::default());
        let registry = registry(state.clone(), Policy::default());
        for _ in 0..TERMINAL_RETENTION + 3 {
            let created = registry.create(request()).unwrap();
            let handle = registry.handle(created.id).unwrap();
            wait_for(&handle, |s| s.state == LabState::Paused).await;
            handle.stop().await.unwrap();
        }
        assert_eq!(registry.list().len(), TERMINAL_RETENTION);
        let active = registry.create(request()).unwrap();
        let handle = registry.handle(active.id).unwrap();
        wait_for(&handle, |s| s.state == LabState::Paused).await;
        let expected_drops = state.drops.load(Ordering::Acquire) + 1;
        drop(handle);
        drop(registry);
        wait_atomic(&state.drops, expected_drops).await;
    }

    #[test]
    fn viewer_reservations_are_bounded_and_recoverable() {
        let count = Arc::new(AtomicUsize::new(0));
        let viewers: Vec<_> = (0..MAX_VIEWERS)
            .map(|_| Viewer::acquire(count.clone()).unwrap())
            .collect();
        assert!(Viewer::acquire(count.clone()).is_err());
        drop(viewers);
        assert_eq!(count.load(Ordering::Acquire), 0);
        drop(Viewer::acquire(count.clone()).unwrap());
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn websocket_one_inflight_latest_reconnect_and_stop() {
        let fake = Arc::new(FakeState::default());
        let registry = registry(fake, Policy::default());
        let summary = registry.create(request()).unwrap();
        let handle = registry.handle(summary.id).unwrap();
        wait_for(&handle, |s| s.state == LabState::Paused).await;
        let mut state = crate::app::AppState::new();
        state.lab = registry;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, crate::app::router(Arc::new(state)))
                .await
                .unwrap();
        });
        let url = format!("ws://{address}/ws/lab/{}", summary.id);
        let (mut socket, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let first = tokio::time::timeout(Duration::from_secs(2), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let ClientMessage::Binary(first) = first else {
            panic!("expected initial binary frame")
        };
        assert_eq!(u64::from_le_bytes(first[16..24].try_into().unwrap()), 1);
        let mut latest = handle.summary();
        for _ in 0..3 {
            latest = handle.command(CommandKind::Step(1)).await.unwrap();
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(30), socket.next())
                .await
                .is_err(),
            "second frame sent before acknowledgement"
        );
        socket
            .send(ClientMessage::Text("ack".into()))
            .await
            .unwrap();
        let packet = tokio::time::timeout(Duration::from_secs(2), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let ClientMessage::Binary(packet) = packet else {
            panic!("expected latest binary frame")
        };
        assert_eq!(
            u64::from_le_bytes(packet[16..24].try_into().unwrap()),
            latest.frame_sequence
        );
        assert_eq!(u64::from_le_bytes(packet[112..120].try_into().unwrap()), 3);
        socket.close(None).await.unwrap();
        drop(socket);
        let (mut socket, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let packet = tokio::time::timeout(Duration::from_secs(2), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let ClientMessage::Binary(packet) = packet else {
            panic!("expected reconnect full frame")
        };
        assert_eq!(
            u64::from_le_bytes(packet[16..24].try_into().unwrap()),
            latest.frame_sequence
        );
        handle.stop().await.unwrap();
        let message = tokio::time::timeout(Duration::from_secs(2), socket.next())
            .await
            .unwrap();
        assert!(matches!(message, Some(Ok(ClientMessage::Close(_))) | None));
        drop(socket);
        wait_atomic(&handle.viewers, 0).await;
        server.abort();
        let _ = server.await;
    }
}
