use std::{
    cmp::Ordering,
    collections::HashMap,
    env, fs,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use bytes::Bytes;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use sim_core::preview::stamp_preview_packet;
use sim_core::snapshot::{
    CHECKPOINT_SCHEMA_VERSION, CheckpointManifest, CheckpointMetadata, checkpoint_artifact_path,
    load_checkpoint, read_checkpoint_manifest, write_checkpoint,
};
use sim_core::{
    Diagnostics, InitialConditions, Particle, SimulationConfig, write_particle_snapshot,
};
use sim_cuda::GpuBackend;
use thiserror::Error;
use tokio::sync::{Semaphore, broadcast, mpsc, oneshot, watch};
use tracing::{error, info, warn};
use uuid::Uuid;

/// Upper bound on client-requested substeps for a single step command; the GPU
/// is uninterruptible while a step runs, so an unbounded value would let one
/// request pin the session indefinitely.
pub const MAX_STEP_SUBSTEPS: u32 = 64;

/// Command backlog per session; fire-and-forget senders drop on overflow so a
/// spamming websocket cannot grow memory while the GPU is busy.
/// A running session with no connected frame viewers pauses itself after
/// this long; resuming from the UI picks up exactly where it stopped.
const IDLE_AUTO_PAUSE: std::time::Duration = std::time::Duration::from_secs(180);

const COMMAND_CHANNEL_CAPACITY: usize = 64;
const COMMAND_ENQUEUE_TIMEOUT: Duration = Duration::from_secs(2);
const COMMAND_ACK_TIMEOUT: Duration = Duration::from_secs(30);
const SNAPSHOT_ACK_TIMEOUT: Duration = Duration::from_secs(120);
pub const MAX_PREVIEW_PARTICLES: u32 = 4_194_304;
pub const MAX_FRAME_VIEWERS: usize = 8;

// Keep lifecycle and persistence testable without initializing a GPU. The
// production implementation remains the single CUDA owner for a session.
trait SimulationBackend: Send {
    fn step(&mut self, substeps: u32) -> anyhow::Result<Diagnostics>;
    fn advance(&mut self, steps: u32) -> anyhow::Result<Diagnostics>;
    fn preview_packet_bytes(&mut self, budget: u32) -> anyhow::Result<(Vec<u8>, Diagnostics)>;
    fn request_preview(&mut self, budget: u32) -> anyhow::Result<Diagnostics>;
    fn try_collect_preview_packet_bytes(
        &mut self,
    ) -> anyhow::Result<Option<(Vec<u8>, Diagnostics)>>;
    fn download_particles(&mut self) -> anyhow::Result<Vec<Particle>>;
    fn checkpoint_bytes(&mut self) -> anyhow::Result<Vec<u8>>;
}

impl SimulationBackend for GpuBackend {
    fn step(&mut self, substeps: u32) -> anyhow::Result<Diagnostics> {
        GpuBackend::step(self, substeps)
    }
    fn advance(&mut self, steps: u32) -> anyhow::Result<Diagnostics> {
        GpuBackend::advance(self, steps)
    }
    fn preview_packet_bytes(&mut self, budget: u32) -> anyhow::Result<(Vec<u8>, Diagnostics)> {
        GpuBackend::preview_packet_bytes(self, budget)
    }
    fn request_preview(&mut self, budget: u32) -> anyhow::Result<Diagnostics> {
        GpuBackend::request_preview(self, budget)
    }
    fn try_collect_preview_packet_bytes(
        &mut self,
    ) -> anyhow::Result<Option<(Vec<u8>, Diagnostics)>> {
        GpuBackend::try_collect_preview_packet_bytes(self)
    }
    fn download_particles(&mut self) -> anyhow::Result<Vec<Particle>> {
        GpuBackend::download_particles(self)
    }
    fn checkpoint_bytes(&mut self) -> anyhow::Result<Vec<u8>> {
        GpuBackend::checkpoint_bytes(self)
    }
}

type BackendFactory = Arc<
    dyn Fn(&SimulationConfig, &InitialConditions) -> anyhow::Result<Box<dyn SimulationBackend>>
        + Send
        + Sync,
>;
type CheckpointFactory = Arc<
    dyn Fn(&SimulationConfig, &[u8]) -> anyhow::Result<Box<dyn SimulationBackend>> + Send + Sync,
>;

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("unknown session `{0}`")]
    NotFound(Uuid),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Capacity(String),
    #[error(transparent)]
    Failed(#[from] anyhow::Error),
}

#[derive(Clone)]
pub struct SessionRegistry {
    sessions: Arc<RwLock<HashMap<Uuid, SessionHandle>>>,
    snapshot_root: PathBuf,
    max_sessions: usize,
    max_particles: u64,
    backend_factory: BackendFactory,
    checkpoint_factory: CheckpointFactory,
    snapshot_gate: Arc<Mutex<()>>,
    storage_slots: Arc<Semaphore>,
}

impl Default for SessionRegistry {
    fn default() -> Self {
        Self::with_snapshot_root(
            env::var_os("SIM_SNAPSHOT_ROOT")
                .or_else(|| env::var_os("SIM_SERVER_SNAPSHOT_ROOT"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("output/snapshots")),
        )
    }
}

impl SessionRegistry {
    pub fn with_snapshot_root(snapshot_root: PathBuf) -> Self {
        Self {
            sessions: Arc::default(),
            snapshot_root,
            max_sessions: env::var("SIM_SERVER_MAX_SESSIONS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4)
                .clamp(1, 32),
            max_particles: env::var("SIM_SERVER_MAX_PARTICLES")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(20_000_000)
                .clamp(1, 64_000_000),
            backend_factory: Arc::new(|config, initial_conditions| {
                Ok(Box::new(GpuBackend::new(config, initial_conditions)?))
            }),
            checkpoint_factory: Arc::new(|config, bytes| {
                Ok(Box::new(GpuBackend::from_checkpoint(config, bytes)?))
            }),
            snapshot_gate: Arc::default(),
            storage_slots: Arc::new(Semaphore::new(1)),
        }
    }

    pub fn list(&self) -> Vec<SessionSummary> {
        let mut sessions: Vec<_> = self
            .sessions
            .read()
            .values()
            .map(SessionHandle::summary)
            .collect();
        sessions.sort_by(|left, right| {
            session_rank(left.state)
                .cmp(&session_rank(right.state))
                .then_with(|| {
                    right
                        .sim_time_myr
                        .partial_cmp(&left.sim_time_myr)
                        .unwrap_or(Ordering::Equal)
                })
        });
        sessions
    }

    pub fn get(&self, id: Uuid) -> Option<SessionSummary> {
        self.sessions.read().get(&id).map(SessionHandle::summary)
    }

    pub fn handle(&self, id: Uuid) -> Option<SessionHandle> {
        self.sessions.read().get(&id).cloned()
    }

    /// Admission happens before any IC generation or GPU allocation. The
    /// supervised driver publishes Paused only once its first frame is ready.
    pub fn create(&self, params: CreateSessionParams) -> Result<SessionSummary, SessionError> {
        self.create_from(params, None)
    }

    fn create_from(
        &self,
        mut params: CreateSessionParams,
        checkpoint: Option<(PathBuf, CheckpointMetadata)>,
    ) -> Result<SessionSummary, SessionError> {
        let declared_count = params
            .config
            .validate()
            .map_err(|e| SessionError::Invalid(e.to_string()))?;
        let particle_count = if let Some((_, metadata)) = checkpoint.as_ref() {
            metadata.particle_count
        } else {
            let mut actual_count = declared_count;
            for galaxy in &mut params.config.galaxies {
                if let Some(path) = galaxy.equilibrium_snapshot.as_deref() {
                    let resolved = self
                        .resolve_equilibrium_path(path)
                        .map_err(|error| SessionError::Invalid(error.to_string()))?;
                    let manifest = sim_core::snapshot::read_particle_snapshot_manifest(&resolved)
                        .map_err(|error| SessionError::Invalid(error.to_string()))?;
                    actual_count = actual_count - galaxy.particle_count() + manifest.particle_count;
                    galaxy.equilibrium_snapshot = Some(resolved.display().to_string());
                }
            }
            if !(1..=sim_core::config::MAX_PARTICLES).contains(&actual_count) {
                return Err(SessionError::Invalid(
                    "actual snapshot particle count exceeds session bounds".into(),
                ));
            }
            actual_count
        };
        let id = Uuid::new_v4();
        let preview_budget = params
            .preview_particle_budget
            .unwrap_or(params.config.preview.particle_budget);
        if !(1..=MAX_PREVIEW_PARTICLES).contains(&preview_budget) {
            return Err(SessionError::Invalid(format!(
                "preview budget must be between 1 and {MAX_PREVIEW_PARTICLES}"
            )));
        }
        // Filesystem placement is a server setting, never a client pathname.
        params.config.snapshots.directory = self.snapshot_root.display().to_string();
        let summary = SessionSummary {
            id,
            preset_id: params.preset_id.clone(),
            name: params.config.name.clone(),
            state: SessionState::Initializing,
            particle_count,
            sim_time_myr: checkpoint
                .as_ref()
                .map_or(0.0, |(_, metadata)| metadata.sim_time_myr),
            preview_particle_budget: preview_budget,
            latest_snapshot: None,
            latest_checkpoint_id: checkpoint
                .as_ref()
                .and_then(|(_, metadata)| metadata.id.parse().ok()),
            last_error: None,
            diagnostics: Diagnostics {
                particle_count,
                ..Diagnostics::default()
            },
        };

        // Only the latest few frames are useful; bound retained wire bytes to
        // two frames even if every subscriber is currently backpressured.
        let (frame_tx, _) = broadcast::channel(2);
        let (command_tx, command_rx) = mpsc::channel(COMMAND_CHANNEL_CAPACITY);
        let (terminal_tx, _) = watch::channel(false);
        let (stop_tx, stop_rx) = watch::channel(false);
        let latest_frame = Arc::new(RwLock::new(None));
        let summary_arc = Arc::new(RwLock::new(summary.clone()));

        let handle = SessionHandle {
            id,
            summary: Arc::clone(&summary_arc),
            latest_frame: Arc::clone(&latest_frame),
            frame_tx: frame_tx.clone(),
            command_tx: command_tx.clone(),
            terminal_tx: terminal_tx.clone(),
            stop_tx,
            frame_slots: Arc::new(Semaphore::new(MAX_FRAME_VIEWERS)),
        };

        {
            let mut sessions = self.sessions.write();
            if sessions.len() >= self.max_sessions {
                return Err(SessionError::Capacity(format!(
                    "session limit reached ({}); stop an existing session first",
                    self.max_sessions
                )));
            }
            let allocated: u64 = sessions
                .values()
                .map(|h| h.summary.read().particle_count)
                .sum();
            if particle_count > self.max_particles.saturating_sub(allocated) {
                return Err(SessionError::Capacity(format!(
                    "total particle budget exceeded ({})",
                    self.max_particles
                )));
            }
            sessions.insert(id, handle);
        }

        let supervised_summary = Arc::clone(&summary_arc);
        let driver = tokio::spawn(session_task(
            id,
            params.config,
            preview_budget,
            params.seed,
            particle_count,
            summary_arc,
            latest_frame,
            frame_tx,
            command_rx,
            stop_rx,
            Arc::clone(&self.backend_factory),
            Arc::clone(&self.checkpoint_factory),
            checkpoint,
            Arc::clone(&self.snapshot_gate),
            Arc::clone(&self.storage_slots),
        ));
        tokio::spawn(async move {
            if let Err(error) = driver.await {
                let mut summary = supervised_summary.write();
                summary.state = SessionState::Failed;
                summary.last_error = Some(format!("session driver failed: {error}"));
                error!("session {id} driver failed: {error}");
            }
            terminal_tx.send_replace(true);
        });

        info!("created simulation session {id}");
        Ok(summary)
    }

    fn checkpoint_manifest_path(&self, id: Uuid) -> PathBuf {
        self.snapshot_root
            .join("checkpoints")
            .join(id.to_string())
            .join("manifest.json")
    }

    fn resolve_equilibrium_path(&self, path: &str) -> anyhow::Result<PathBuf> {
        let resolved = fs::canonicalize(path).context("equilibrium snapshot does not exist")?;
        let equilibrium_root = env::var_os("SIM_EQUILIBRIUM_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("assets/equilibrium"));
        if [self.snapshot_root.as_path(), equilibrium_root.as_path()]
            .iter()
            .filter_map(|root| fs::canonicalize(root).ok())
            .any(|root| resolved.starts_with(root))
        {
            Ok(resolved)
        } else {
            anyhow::bail!(
                "equilibrium snapshot must be inside SIM_SNAPSHOT_ROOT or SIM_EQUILIBRIUM_ROOT"
            );
        }
    }

    pub fn checkpoint(&self, id: Uuid) -> anyhow::Result<CheckpointManifest> {
        let manifest = read_checkpoint_manifest(&self.checkpoint_manifest_path(id))?;
        if manifest.metadata.id != id.to_string() {
            anyhow::bail!("checkpoint identity mismatch");
        }
        Ok(manifest)
    }

    pub fn checkpoints(&self) -> anyhow::Result<Vec<CheckpointMetadata>> {
        let entries = match fs::read_dir(self.snapshot_root.join("checkpoints")) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut history = Vec::new();
        for entry in entries.take(4096) {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let Ok(id) = entry.file_name().to_string_lossy().parse::<Uuid>() else {
                continue;
            };
            match self.checkpoint(id) {
                Ok(manifest) => history.push(manifest.metadata),
                Err(error) => warn!("skipping incomplete checkpoint {id}: {error:#}"),
            }
        }
        history.sort_by_key(|metadata| std::cmp::Reverse(metadata.created_at_unix_ms));
        history.truncate(256);
        Ok(history)
    }

    pub fn resume_checkpoint(&self, id: Uuid) -> Result<SessionSummary, SessionError> {
        let manifest = self.checkpoint(id)?;
        let params = CreateSessionParams {
            config: manifest.metadata.config.clone(),
            preset_id: manifest.metadata.preset_id.clone(),
            seed: manifest.metadata.seed,
            preview_particle_budget: None,
        };
        self.create_from(
            params,
            Some((self.checkpoint_manifest_path(id), manifest.metadata)),
        )
    }

    pub fn checkpoint_export(&self, id: Uuid) -> anyhow::Result<PathBuf> {
        checkpoint_artifact_path(&self.checkpoint_manifest_path(id), &self.checkpoint(id)?)
    }

    pub fn prepare_upload(&self) -> Result<CheckpointUpload, SessionError> {
        let permit = Arc::clone(&self.storage_slots)
            .try_acquire_owned()
            .map_err(|_| {
                SessionError::Capacity(
                    "checkpoint storage is busy; retry after the current save or upload".into(),
                )
            })?;
        let _guard = self.snapshot_gate.lock();
        let (_, used_bytes) = storage_usage(&self.snapshot_root)?;
        let max_storage = env::var("SIM_MAX_SNAPSHOT_BYTES")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(64 * 1024 * 1024 * 1024);
        // Leave space for the validated immutable copy as well as the upload.
        let max_bytes = sim_core::snapshot::MAX_CHECKPOINT_ARTIFACT_BYTES
            .min(max_storage.saturating_sub(used_bytes) / 2);
        if max_bytes < 2 * 1024 * 1024 {
            return Err(SessionError::Capacity(
                "insufficient snapshot storage for an upload".into(),
            ));
        }
        fs::create_dir_all(&self.snapshot_root).map_err(anyhow::Error::from)?;
        Ok(CheckpointUpload {
            path: self
                .snapshot_root
                .join(format!(".upload-{}.part", Uuid::new_v4())),
            max_bytes,
            _permit: permit,
        })
    }

    pub fn import_checkpoint(
        &self,
        source: &std::path::Path,
    ) -> Result<CheckpointMetadata, SessionError> {
        let mut metadata = sim_core::snapshot::inspect_checkpoint_artifact(source)
            .map_err(|error| SessionError::Invalid(error.to_string()))?;
        let _guard = self.snapshot_gate.lock();
        let (count, storage_bytes) = storage_usage(&self.snapshot_root)?;
        let max_count = env::var("SIM_MAX_CHECKPOINTS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(64);
        let max_bytes = env::var("SIM_MAX_SNAPSHOT_BYTES")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(64 * 1024 * 1024 * 1024);
        if count >= max_count
            || metadata.backend_bytes + 8 * 1024 * 1024 > max_bytes.saturating_sub(storage_bytes)
        {
            return Err(SessionError::Capacity(
                "checkpoint storage quota reached".into(),
            ));
        }
        let id = Uuid::new_v4();
        metadata.id = id.to_string();
        let manifest = sim_core::snapshot::import_checkpoint_artifact(
            &self.checkpoint_manifest_path(id),
            source,
            metadata,
        )?;
        Ok(manifest.metadata)
    }

    pub async fn command_wait(
        &self,
        id: Uuid,
        command: SessionCommand,
    ) -> Result<SessionSummary, SessionError> {
        let Some(handle) = self.handle(id) else {
            return Err(SessionError::NotFound(id));
        };
        handle.send_command_wait(command).await.map_err(Into::into)
    }

    pub async fn stop(&self, id: Uuid) -> Result<SessionSummary, SessionError> {
        let Some(handle) = self.handle(id) else {
            return Err(SessionError::NotFound(id));
        };
        // Stop bypasses the ordinary command queue. Keep admission charged
        // until the driver has actually dropped its backend and terminated.
        let mut terminal = handle.terminal_tx.subscribe();
        handle.stop_tx.send_replace(true);
        tokio::time::timeout(COMMAND_ACK_TIMEOUT, async {
            while !*terminal.borrow_and_update() {
                terminal
                    .changed()
                    .await
                    .context("session termination signal closed")?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
        .map_err(|_| {
            SessionError::Failed(anyhow::anyhow!(
                "session {id} is still stopping; retry after its current GPU operation finishes"
            ))
        })??;
        let summary = handle.summary();
        self.sessions.write().remove(&id);
        Ok(summary)
    }
}

pub struct CheckpointUpload {
    pub path: PathBuf,
    pub max_bytes: u64,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Drop for CheckpointUpload {
    fn drop(&mut self) {
        // This is an unpublished upload owned by this request. The backup on
        // the client and any committed generation are never removed here.
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Clone)]
pub struct SessionHandle {
    pub id: Uuid,
    pub summary: Arc<RwLock<SessionSummary>>,
    pub latest_frame: Arc<RwLock<Option<Bytes>>>,
    pub frame_tx: broadcast::Sender<Bytes>,
    pub command_tx: mpsc::Sender<SessionRequest>,
    pub terminal_tx: watch::Sender<bool>,
    pub stop_tx: watch::Sender<bool>,
    pub frame_slots: Arc<Semaphore>,
}

impl SessionHandle {
    pub fn summary(&self) -> SessionSummary {
        self.summary.read().clone()
    }

    pub fn latest_frame(&self) -> Option<Bytes> {
        self.latest_frame.read().clone()
    }

    pub fn subscribe_frames(&self) -> broadcast::Receiver<Bytes> {
        self.frame_tx.subscribe()
    }

    /// Nonblocking command dispatch; an overloaded queue returns an explicit
    /// error so the control socket can report that the command was rejected.
    pub fn send_command(&self, command: SessionCommand) -> anyhow::Result<()> {
        match self
            .command_tx
            .try_send(SessionRequest { command, ack: None })
        {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(request)) => {
                warn!(
                    "session {} command backlog full; dropping {:?}",
                    self.id, request.command
                );
                Err(anyhow::anyhow!(
                    "session {} command backlog is full",
                    self.id
                ))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => Err(anyhow::anyhow!(
                "session {} is no longer accepting commands",
                self.id
            )),
        }
    }

    pub async fn send_command_wait(
        &self,
        command: SessionCommand,
    ) -> anyhow::Result<SessionSummary> {
        let (tx, rx) = oneshot::channel();
        let timeout = if matches!(command, SessionCommand::Snapshot) {
            SNAPSHOT_ACK_TIMEOUT
        } else {
            COMMAND_ACK_TIMEOUT
        };
        tokio::time::timeout(
            COMMAND_ENQUEUE_TIMEOUT,
            self.command_tx.send(SessionRequest {
                command,
                ack: Some(tx),
            }),
        )
        .await
        .map_err(|_| anyhow::anyhow!("session {} command queue timed out", self.id))?
        .map_err(|_| anyhow::anyhow!("session {} is no longer accepting commands", self.id))?;
        tokio::time::timeout(timeout, rx)
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "session {} command acknowledgement timed out; execution may still complete",
                    self.id
                )
            })?
            .map_err(|_| anyhow::anyhow!("session {} command acknowledgement dropped", self.id))?
    }
}

#[derive(Debug, Clone)]
pub struct CreateSessionParams {
    pub config: SimulationConfig,
    pub preset_id: String,
    pub seed: u64,
    pub preview_particle_budget: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: Uuid,
    pub preset_id: String,
    pub name: String,
    pub state: SessionState,
    pub particle_count: u64,
    pub sim_time_myr: f64,
    pub preview_particle_budget: u32,
    pub latest_snapshot: Option<String>,
    #[serde(default)]
    pub latest_checkpoint_id: Option<Uuid>,
    #[serde(default)]
    pub last_error: Option<String>,
    pub diagnostics: Diagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Initializing,
    Paused,
    Running,
    Failed,
    Stopped,
}

/// Wire format for the control websocket; folded into [`SessionCommand`] at
/// the parse boundary.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlCommand {
    Pause,
    Resume,
    Step { substeps: Option<u32> },
    SetPreviewBudget { particle_budget: u32 },
}

impl From<ControlCommand> for SessionCommand {
    fn from(command: ControlCommand) -> Self {
        match command {
            ControlCommand::Pause => SessionCommand::Pause,
            ControlCommand::Resume => SessionCommand::Resume,
            ControlCommand::Step { substeps } => {
                SessionCommand::Step(substeps.unwrap_or(1).clamp(1, MAX_STEP_SUBSTEPS))
            }
            ControlCommand::SetPreviewBudget { particle_budget } => {
                SessionCommand::SetPreviewBudget(particle_budget)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum SessionCommand {
    Pause,
    Resume,
    Step(u32),
    Snapshot,
    SetPreviewBudget(u32),
    Stop,
}

#[derive(Debug)]
pub struct SessionRequest {
    pub command: SessionCommand,
    pub ack: Option<oneshot::Sender<anyhow::Result<SessionSummary>>>,
}

struct SessionContext {
    id: Uuid,
    config: SimulationConfig,
    seed: u64,
    snapshot_gate: Arc<Mutex<()>>,
    storage_slots: Arc<Semaphore>,
    completed_steps: u64,
    steps_at_last_snapshot: u64,
    automatic_snapshot_error: Option<String>,
    backend: Box<dyn SimulationBackend>,
    summary: Arc<RwLock<SessionSummary>>,
    latest_frame: Arc<RwLock<Option<Bytes>>>,
    frame_tx: broadcast::Sender<Bytes>,
    running: bool,
    preview_budget: u32,
    preview_pending: bool,
    last_captured_sim_time: f64,
    frame_sequence: u64,
    sampling_generation: u32,
    /// Set when the session is running with zero frame subscribers; the
    /// session auto-pauses once IDLE_AUTO_PAUSE elapses after the last
    /// viewer disconnects, so an unwatched simulation stops burning GPU.
    idle_since: Option<std::time::Instant>,
}

enum RequestOutcome {
    Continue,
    Exit,
}

#[allow(clippy::too_many_arguments)]
async fn session_task(
    id: Uuid,
    config: SimulationConfig,
    preview_budget: u32,
    seed: u64,
    particle_count: u64,
    summary: Arc<RwLock<SessionSummary>>,
    latest_frame: Arc<RwLock<Option<Bytes>>>,
    frame_tx: broadcast::Sender<Bytes>,
    mut command_rx: mpsc::Receiver<SessionRequest>,
    mut stop_rx: watch::Receiver<bool>,
    backend_factory: BackendFactory,
    checkpoint_factory: CheckpointFactory,
    checkpoint: Option<(PathBuf, CheckpointMetadata)>,
    snapshot_gate: Arc<Mutex<()>>,
    storage_slots: Arc<Semaphore>,
) {
    let mesh_cells = config
        .gravity
        .mesh_resolution
        .into_iter()
        .map(u64::from)
        .product::<u64>()
        .max(1);
    let target_particle_updates_per_tick = 512_000_000_u64;
    let target_mesh_cells_per_tick = 160_000_000_u64;
    let particle_limited_steps = (target_particle_updates_per_tick / particle_count.max(1)).max(1);
    let mesh_limited_steps = (target_mesh_cells_per_tick / mesh_cells).max(1);
    let max_steps_per_tick = particle_limited_steps.min(mesh_limited_steps).clamp(1, 64) as u32;
    let mut steps_per_tick = 1_u32;
    let mut per_step_wall_ema_s: Option<f64> = None;

    let initialization_config = config.clone();
    let completed_steps = checkpoint
        .as_ref()
        .map_or(0, |(_, metadata)| metadata.completed_base_steps);
    let initialized =
        tokio::task::spawn_blocking(move || -> anyhow::Result<Box<dyn SimulationBackend>> {
            if let Some((path, _)) = checkpoint {
                let (metadata, bytes) = load_checkpoint(&path)?;
                if metadata.particle_count != particle_count {
                    anyhow::bail!("checkpoint particle count differs from admitted allocation");
                }
                return checkpoint_factory(&initialization_config, &bytes);
            }
            let initial_conditions = InitialConditions::generate(&initialization_config, seed)
                .context("failed to generate initial conditions")?;
            if initial_conditions.particles.len() as u64 != particle_count {
                anyhow::bail!("generated particle count differs from the validated configuration");
            }
            let backend = backend_factory(&initialization_config, &initial_conditions)?;
            // This Vec is 88 bytes per particle and is no longer needed after
            // upload. Release it before the long-lived session loop begins.
            drop(initial_conditions);
            Ok(backend)
        })
        .await;
    let backend = match initialized {
        Ok(Ok(backend)) => backend,
        result => {
            let error = match result {
                Ok(Err(error)) => error,
                Err(error) => anyhow::anyhow!("initialization task failed: {error}"),
                Ok(Ok(_)) => unreachable!(),
            };
            error!("failed to initialize CUDA backend for session {id}: {error:#}");
            fail_summary(&summary, &error);
            return;
        }
    };
    if *stop_rx.borrow() {
        summary.write().state = SessionState::Stopped;
        return;
    }

    let frame_interval = Duration::from_secs_f64(1.0 / f64::from(config.preview.target_fps.max(1)));
    // Return to the preview loop at least once per requested frame when a step fits.
    let target_tick_wall = frame_interval.min(Duration::from_millis(125));
    let mut frame_ticker = tokio::time::interval(frame_interval);
    frame_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut ctx = SessionContext {
        id,
        config,
        seed,
        snapshot_gate,
        storage_slots,
        completed_steps,
        steps_at_last_snapshot: completed_steps,
        automatic_snapshot_error: None,
        backend,
        summary,
        latest_frame,
        frame_tx,
        running: false,
        idle_since: None,
        preview_budget,
        preview_pending: false,
        last_captured_sim_time: f64::NAN,
        frame_sequence: 0,
        sampling_generation: 0,
    };

    if let Err(error) = publish_frame(&mut ctx) {
        fail_summary(&ctx.summary, &error);
        return;
    }
    ctx.summary.write().state = SessionState::Paused;

    loop {
        if *stop_rx.borrow() {
            ctx.summary.write().state = SessionState::Stopped;
            return;
        }
        let cadence = u64::from(ctx.config.snapshots.cadence_steps);
        if cadence > 0
            && ctx.automatic_snapshot_error.is_none()
            && ctx
                .completed_steps
                .saturating_sub(ctx.steps_at_last_snapshot)
                >= cadence
        {
            match apply_command(&mut ctx, SessionCommand::Snapshot) {
                Ok(()) => ctx.steps_at_last_snapshot = ctx.completed_steps,
                Err(error) => {
                    let message =
                        format!("automatic checkpoints paused after save failure: {error:#}");
                    ctx.summary.write().last_error = Some(message.clone());
                    ctx.automatic_snapshot_error = Some(message);
                }
            }
        }
        if !ctx.running {
            let request = tokio::select! {
                biased;
                _ = stop_rx.changed() => {
                    ctx.summary.write().state = SessionState::Stopped;
                    return;
                }
                request = command_rx.recv() => request,
            };
            let Some(request) = request else {
                return;
            };
            if matches!(process_request(&mut ctx, request), RequestOutcome::Exit) {
                return;
            }
            continue;
        }

        tokio::select! {
            biased;
            _ = stop_rx.changed() => {
                ctx.summary.write().state = SessionState::Stopped;
                return;
            }
            maybe_command = command_rx.recv() => {
                let Some(request) = maybe_command else {
                    return;
                };
                if matches!(process_request(&mut ctx, request), RequestOutcome::Exit) {
                    return;
                }
            }
            _ = frame_ticker.tick() => {
                if ctx.running {
                    if ctx.frame_tx.receiver_count() == 0 {
                        let idle_since = *ctx.idle_since.get_or_insert_with(std::time::Instant::now);
                        if idle_since.elapsed() >= IDLE_AUTO_PAUSE {
                            info!(
                                "session {id} auto-pausing: no viewers for {}s",
                                IDLE_AUTO_PAUSE.as_secs()
                            );
                            ctx.running = false;
                            ctx.summary.write().state = SessionState::Paused;
                            ctx.idle_since = None;
                        }
                    } else {
                        ctx.idle_since = None;
                    }
                }
                // Preview capture runs on its own CUDA stream: collect the
                // previous frame if it is ready and queue the next one, all
                // without stalling the advance branch below.
                if ctx.preview_pending {
                    match try_publish_ready_frame(&mut ctx) {
                        Ok(published) => {
                            if published {
                                ctx.preview_pending = false;
                            }
                        }
                        Err(error) => {
                            error!("session {id} failed while publishing frame: {error:#}");
                            fail_summary(&ctx.summary, &error);
                            return;
                        }
                    }
                }
                if !ctx.preview_pending {
                    // Only capture states the clients haven't seen: consecutive
                    // ticker firings can land between two advances, and a
                    // second capture of the same sim time would publish an
                    // identical frame while wasting the capture slot for the
                    // whole next advance (halving the effective frame rate).
                    let current_sim_time = ctx.summary.read().sim_time_myr;
                    if current_sim_time != ctx.last_captured_sim_time {
                        ctx.preview_pending = match request_preview_capture(&mut ctx) {
                            Ok(pending) => pending,
                            Err(error) => {
                                error!("session {id} failed while queueing preview frame: {error:#}");
                                fail_summary(&ctx.summary, &error);
                                return;
                            }
                        };
                        ctx.last_captured_sim_time = current_sim_time;
                    }
                }
            }
            _ = tokio::task::yield_now() => {
                let advance_start = Instant::now();
                if let Err(error) = advance_without_publish(&mut ctx, steps_per_tick) {
                    error!("session {id} failed during run loop: {error:#}");
                    fail_summary(&ctx.summary, &error);
                    return;
                }
                let wall_seconds = advance_start.elapsed().as_secs_f64();
                let per_step_wall_s = wall_seconds / f64::from(steps_per_tick.max(1));
                per_step_wall_ema_s = Some(match per_step_wall_ema_s {
                    Some(previous) => previous * 0.7 + per_step_wall_s * 0.3,
                    None => per_step_wall_s,
                });
                if let Some(per_step_wall_ema_s) = per_step_wall_ema_s {
                    let target_steps = (target_tick_wall.as_secs_f64()
                        / per_step_wall_ema_s.max(1.0e-6))
                        .round()
                        .max(1.0) as u32;
                    steps_per_tick = target_steps.clamp(1, max_steps_per_tick);
                }
            }
        }
    }
}

fn process_request(ctx: &mut SessionContext, request: SessionRequest) -> RequestOutcome {
    let SessionRequest { command, ack } = request;
    // A caller whose enqueue succeeded but whose request was cancelled should
    // not apply a delayed side effect once it reaches the front of the queue.
    if ack.as_ref().is_some_and(oneshot::Sender::is_closed) {
        return RequestOutcome::Continue;
    }

    if matches!(command, SessionCommand::Stop) {
        ctx.summary.write().state = SessionState::Stopped;
        if let Some(ack) = ack {
            let _ = ack.send(Ok(ctx.summary.read().clone()));
        }
        return RequestOutcome::Exit;
    }

    let recoverable = matches!(
        command,
        SessionCommand::Snapshot | SessionCommand::SetPreviewBudget(_)
    );
    let manual_snapshot = matches!(command, SessionCommand::Snapshot);
    match apply_command(ctx, command) {
        Ok(()) => {
            if manual_snapshot {
                ctx.automatic_snapshot_error = None;
            }
            ctx.summary.write().last_error = ctx.automatic_snapshot_error.clone();
            if let Some(ack) = ack {
                let _ = ack.send(Ok(ctx.summary.read().clone()));
            }
            RequestOutcome::Continue
        }
        Err(error) => {
            error!("session {} command failed: {error:#}", ctx.id);
            if recoverable {
                ctx.summary.write().last_error = Some(error.to_string());
            } else {
                fail_summary(&ctx.summary, &error);
            }
            if let Some(ack) = ack {
                let _ = ack.send(Err(error));
            }
            if recoverable {
                RequestOutcome::Continue
            } else {
                RequestOutcome::Exit
            }
        }
    }
}

fn apply_command(ctx: &mut SessionContext, command: SessionCommand) -> anyhow::Result<()> {
    match command {
        SessionCommand::Pause => {
            ctx.running = false;
            ctx.summary.write().state = SessionState::Paused;
            let result = publish_frame(ctx);
            ctx.preview_pending = false;
            if let Err(error) = result {
                warn!(
                    "session {} failed to publish pause frame: {error:#}",
                    ctx.id
                );
            }
            Ok(())
        }
        SessionCommand::Resume => {
            ctx.running = true;
            ctx.idle_since = None;
            ctx.summary.write().state = SessionState::Running;
            Ok(())
        }
        SessionCommand::Step(substeps) => {
            ctx.preview_pending = false;
            let substeps = substeps.clamp(1, MAX_STEP_SUBSTEPS);
            let diagnostics = run_backend_blocking(|| ctx.backend.step(substeps))?;
            ctx.completed_steps += 1;
            {
                let mut summary = ctx.summary.write();
                summary.sim_time_myr = diagnostics.sim_time_myr;
                summary.diagnostics = diagnostics;
            }
            publish_frame(ctx)
        }
        SessionCommand::Snapshot => {
            // Uploads grow before atomic publication, so serialize their
            // reserved disk budget with snapshots as well as other uploads.
            let _storage_slot = Arc::clone(&ctx.storage_slots)
                .try_acquire_owned()
                .context("checkpoint storage is busy; retry after the current save or upload")?;
            let id = ctx.id;
            let snapshot_summary = ctx.summary.read().clone();
            let backend = &mut ctx.backend;
            let config = &ctx.config;
            let seed = ctx.seed;
            let completed_base_steps = ctx.completed_steps;
            let snapshot_gate = Arc::clone(&ctx.snapshot_gate);
            // Both the particle download and the multi-hundred-MB file write
            // belong off the async runtime.
            let (path, checkpoint_id) = run_backend_blocking(|| {
                let _storage_guard = snapshot_gate.lock();
                let root = PathBuf::from(&config.snapshots.directory);
                let (count, storage_bytes) = storage_usage(&root)?;
                let max_count = env::var("SIM_MAX_CHECKPOINTS")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(64);
                let max_bytes = env::var("SIM_MAX_SNAPSHOT_BYTES")
                    .ok()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or(64 * 1024 * 1024 * 1024);
                if count >= max_count {
                    anyhow::bail!(
                        "checkpoint quota reached ({max_count}); archive saved checkpoints before saving again"
                    );
                }
                let particles = backend
                    .download_particles()
                    .context("failed to download particles for snapshot")?;
                let native = backend
                    .checkpoint_bytes()
                    .context("failed to capture complete backend state")?;
                let estimated_bytes =
                    native.len() as u64 + particles.len() as u64 * 128 + 8 * 1024 * 1024;
                if estimated_bytes > max_bytes.saturating_sub(storage_bytes) {
                    anyhow::bail!(
                        "snapshot storage quota reached ({max_bytes} bytes); archive saved snapshots before saving again"
                    );
                }
                let path = write_snapshot(id, config, &snapshot_summary, &particles)?;
                drop(particles);
                let checkpoint_id = Uuid::new_v4();
                let mut saved_config = config.clone();
                saved_config.preview.particle_budget = snapshot_summary.preview_particle_budget;
                let metadata = CheckpointMetadata {
                    id: checkpoint_id.to_string(),
                    source_checkpoint_id: None,
                    name: config.name.clone(),
                    preset_id: snapshot_summary.preset_id.clone(),
                    sim_time_myr: snapshot_summary.sim_time_myr,
                    particle_count: snapshot_summary.particle_count,
                    created_at_unix_ms: SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis()
                        as u64,
                    completed_base_steps,
                    checkpoint_version: CHECKPOINT_SCHEMA_VERSION,
                    server_version: env!("CARGO_PKG_VERSION").to_string(),
                    build_revision: option_env!("SIM_BUILD_REVISION").map(str::to_string),
                    runtime_tuning: env::vars()
                        .filter(|(key, _)| key.starts_with("SIM_CUDA_"))
                        .collect(),
                    config: saved_config,
                    seed,
                    backend_bytes: 0,
                    backend_sha256: String::new(),
                };
                let manifest_path = root
                    .join("checkpoints")
                    .join(checkpoint_id.to_string())
                    .join("manifest.json");
                write_checkpoint(&manifest_path, metadata, &native)?;
                Ok((path, checkpoint_id))
            })?;
            let mut summary = ctx.summary.write();
            summary.latest_snapshot = Some(path);
            summary.latest_checkpoint_id = Some(checkpoint_id);
            ctx.steps_at_last_snapshot = ctx.completed_steps;
            Ok(())
        }
        SessionCommand::SetPreviewBudget(particle_budget) => {
            if !(1..=MAX_PREVIEW_PARTICLES).contains(&particle_budget) {
                anyhow::bail!("preview budget must be between 1 and {MAX_PREVIEW_PARTICLES}");
            }
            if ctx.preview_budget == particle_budget {
                return Ok(());
            }
            ctx.preview_budget = particle_budget;
            ctx.sampling_generation = ctx.sampling_generation.wrapping_add(1);
            ctx.summary.write().preview_particle_budget = ctx.preview_budget;
            let result = publish_frame(ctx);
            ctx.preview_pending = false;
            result
        }
        SessionCommand::Stop => unreachable!("stop is handled before command dispatch"),
    }
}

fn session_rank(state: SessionState) -> u8 {
    match state {
        SessionState::Running => 0,
        SessionState::Paused => 1,
        SessionState::Failed => 2,
        SessionState::Initializing => 1,
        SessionState::Stopped => 3,
    }
}

fn profile_session_loop() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        env::var("SIM_SERVER_PROFILE_SESSION_LOOP")
            .map(|value| value != "0")
            .unwrap_or(false)
    })
}

fn advance_without_publish(ctx: &mut SessionContext, steps: u32) -> anyhow::Result<()> {
    let start = Instant::now();
    let backend = &mut ctx.backend;
    let diagnostics = run_backend_blocking(|| backend.advance(steps.max(1)))?;
    ctx.completed_steps += u64::from(steps.max(1));
    if profile_session_loop() {
        info!(
            "session advance steps={} wall_ms={:.3} sim_time_myr={:.3}",
            steps.max(1),
            start.elapsed().as_secs_f64() * 1000.0,
            diagnostics.sim_time_myr
        );
    }
    let mut summary = ctx.summary.write();
    summary.sim_time_myr = diagnostics.sim_time_myr;
    summary.diagnostics = diagnostics;
    Ok(())
}

fn publish_frame(ctx: &mut SessionContext) -> anyhow::Result<()> {
    let start = Instant::now();
    let preview_budget = ctx.preview_budget;
    let backend = &mut ctx.backend;
    let (payload, diagnostics) =
        run_backend_blocking(|| backend.preview_packet_bytes(preview_budget))?;
    if diagnostics.particle_count != ctx.summary.read().particle_count {
        anyhow::bail!("backend particle count differs from the admitted session");
    }
    if ctx.frame_sequence == 0 && diagnostics.sim_time_myr != ctx.summary.read().sim_time_myr {
        anyhow::bail!("backend restored time differs from checkpoint metadata");
    }
    // A synchronous publish captures the current state too; without this the
    // first ticker after a resume re-captures (and re-publishes) the identical
    // pause frame, wasting the capture slot for a whole step.
    ctx.last_captured_sim_time = diagnostics.sim_time_myr;
    if profile_session_loop() {
        info!(
            "session publish preview_budget={} preview_count={} wall_ms={:.3} bytes={}",
            preview_budget,
            diagnostics.preview_count,
            start.elapsed().as_secs_f64() * 1000.0,
            payload.len()
        );
    }
    commit_preview(ctx, payload, diagnostics)
}

fn request_preview_capture(ctx: &mut SessionContext) -> anyhow::Result<bool> {
    let preview_budget = ctx.preview_budget;
    let backend = &mut ctx.backend;
    let diagnostics = run_backend_blocking(|| backend.request_preview(preview_budget))?;
    Ok(diagnostics.preview_count > 0)
}

fn try_publish_ready_frame(ctx: &mut SessionContext) -> anyhow::Result<bool> {
    let start = Instant::now();
    let backend = &mut ctx.backend;
    let Some((payload, diagnostics)) =
        run_backend_blocking(|| backend.try_collect_preview_packet_bytes())?
    else {
        return Ok(false);
    };
    if profile_session_loop() {
        info!(
            "session publish_ready preview_count={} wall_ms={:.3} bytes={}",
            diagnostics.preview_count,
            start.elapsed().as_secs_f64() * 1000.0,
            payload.len()
        );
    }
    commit_preview(ctx, payload, diagnostics)?;
    Ok(true)
}

fn commit_preview(
    ctx: &mut SessionContext,
    mut payload: Vec<u8>,
    diagnostics: Diagnostics,
) -> anyhow::Result<()> {
    let sequence = ctx
        .frame_sequence
        .checked_add(1)
        .context("frame sequence exhausted")?;
    stamp_preview_packet(&mut payload, sequence, ctx.sampling_generation)?;
    ctx.frame_sequence = sequence;
    let payload = Bytes::from(payload);
    *ctx.latest_frame.write() = Some(payload.clone());
    {
        let mut summary = ctx.summary.write();
        // Async captures refer to an older state. Do not overwrite current
        // simulation diagnostics with a delayed frame's energies or clock.
        if diagnostics.sim_time_myr == summary.sim_time_myr {
            summary.diagnostics = diagnostics;
        } else {
            summary.diagnostics.preview_count = diagnostics.preview_count;
        }
    }
    let _ = ctx.frame_tx.send(payload);
    Ok(())
}

fn fail_summary(summary: &RwLock<SessionSummary>, error: &anyhow::Error) {
    let mut summary = summary.write();
    summary.state = SessionState::Failed;
    summary.last_error = Some(format!("{error:#}"));
}

fn run_backend_blocking<T>(work: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    match tokio::runtime::Handle::try_current() {
        Ok(handle)
            if matches!(
                handle.runtime_flavor(),
                tokio::runtime::RuntimeFlavor::MultiThread
            ) =>
        {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

fn write_snapshot(
    id: Uuid,
    config: &SimulationConfig,
    summary: &SessionSummary,
    particles: &[Particle],
) -> anyhow::Result<String> {
    // SessionRegistry replaced this with its server-owned root at admission.
    let directory = PathBuf::from(&config.snapshots.directory).join(id.to_string());
    fs::create_dir_all(&directory).context("failed to create snapshot directory")?;

    let manifest_path = directory.join("manifest.json");
    write_particle_snapshot(
        &manifest_path,
        &config.name,
        summary.sim_time_myr,
        particles,
    )
    .with_context(|| {
        format!(
            "failed to write snapshot manifest {}",
            manifest_path.display()
        )
    })?;

    info!(
        "wrote snapshot manifest for session {id} to {}",
        manifest_path.display()
    );
    Ok(manifest_path.display().to_string())
}

fn storage_usage(root: &std::path::Path) -> anyhow::Result<(usize, u64)> {
    let mut directories = vec![root.to_path_buf()];
    let mut checkpoints = 0;
    let mut bytes = 0_u64;
    while let Some(directory) = directories.pop() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                directories.push(entry.path());
            } else if kind.is_file() {
                bytes = bytes
                    .checked_add(entry.metadata()?.len())
                    .context("snapshot storage size overflow")?;
                if directory.parent() == Some(root.join("checkpoints").as_path())
                    && entry.file_name() == "manifest.json"
                {
                    checkpoints += 1;
                }
            }
        }
    }
    Ok((checkpoints, bytes))
}

#[cfg(test)]
pub(crate) fn test_registry(root: PathBuf) -> SessionRegistry {
    struct FakeBackend {
        diagnostics: Diagnostics,
    }
    impl SimulationBackend for FakeBackend {
        fn step(&mut self, substeps: u32) -> anyhow::Result<Diagnostics> {
            self.diagnostics.sim_time_myr += f64::from(substeps);
            Ok(self.diagnostics.clone())
        }
        fn advance(&mut self, steps: u32) -> anyhow::Result<Diagnostics> {
            self.step(steps)
        }
        fn preview_packet_bytes(&mut self, budget: u32) -> anyhow::Result<(Vec<u8>, Diagnostics)> {
            let mut diagnostics = self.diagnostics.clone();
            diagnostics.preview_count = budget.min(diagnostics.particle_count as u32);
            let particles = vec![
                sim_core::PreviewPacketParticle {
                    position_kpc: [0.0; 3],
                    velocity_kms: [0.0; 3],
                    mass_msun: 1.0,
                    component: 1,
                };
                diagnostics.preview_count as usize
            ];
            let mut bytes = Vec::new();
            sim_core::encode_preview_packet_into(&mut bytes, &diagnostics, &particles);
            Ok((bytes, diagnostics))
        }
        fn request_preview(&mut self, _: u32) -> anyhow::Result<Diagnostics> {
            Ok(self.diagnostics.clone())
        }
        fn try_collect_preview_packet_bytes(
            &mut self,
        ) -> anyhow::Result<Option<(Vec<u8>, Diagnostics)>> {
            Ok(None)
        }
        fn download_particles(&mut self) -> anyhow::Result<Vec<Particle>> {
            Ok(Vec::new())
        }
        fn checkpoint_bytes(&mut self) -> anyhow::Result<Vec<u8>> {
            let mut bytes = b"GCUDA001".to_vec();
            bytes.extend_from_slice(&self.diagnostics.particle_count.to_le_bytes());
            bytes.extend_from_slice(&serde_json::to_vec(&self.diagnostics)?);
            Ok(bytes)
        }
    }
    SessionRegistry {
        max_sessions: 2,
        max_particles: 1024,
        backend_factory: Arc::new(|_, initial| {
            Ok(Box::new(FakeBackend {
                diagnostics: Diagnostics {
                    particle_count: initial.particles.len() as u64,
                    ..Diagnostics::default()
                },
            }))
        }),
        checkpoint_factory: Arc::new(|_, bytes| {
            Ok(Box::new(FakeBackend {
                diagnostics: serde_json::from_slice(&bytes[16..])?,
            }))
        }),
        ..SessionRegistry::with_snapshot_root(root)
    }
}

#[cfg(test)]
pub(crate) fn test_params() -> CreateSessionParams {
    let mut config = sim_core::built_in_presets().remove(0).config;
    config.galaxies.truncate(1);
    config.gravity.mesh_resolution = [16; 3];
    config.preview.particle_budget = 4;
    let galaxy = &mut config.galaxies[0];
    galaxy.equilibrium_snapshot = None;
    galaxy.halo_particle_count = 4;
    galaxy.disk_particle_count = 4;
    galaxy.bulge_particle_count = 2;
    galaxy.gas_particle_count = 0;
    galaxy.gas_mass_msun = 0.0;
    CreateSessionParams {
        config,
        preset_id: "test".into(),
        seed: 3,
        preview_particle_budget: None,
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    #[test]
    fn equilibrium_paths_cannot_escape_server_owned_roots() {
        let root =
            std::env::temp_dir().join(format!("galaxy-equilibrium-paths-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let inside = root.join("manifest.json");
        fs::write(&inside, b"{}").unwrap();
        let registry = test_registry(root.clone());
        assert_eq!(
            registry
                .resolve_equilibrium_path(inside.to_str().unwrap())
                .unwrap(),
            inside
        );
        assert!(registry.resolve_equilibrium_path("/etc/passwd").is_err());
        #[cfg(unix)]
        {
            let escape = root.join("escape.json");
            std::os::unix::fs::symlink("/etc/passwd", &escape).unwrap();
            assert!(
                registry
                    .resolve_equilibrium_path(escape.to_str().unwrap())
                    .is_err()
            );
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn failed_snapshot_preserves_session_and_stop_releases_it() {
        let root = std::env::temp_dir().join(format!("galaxy-server-lifecycle-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let blocked_root = root.join("not-a-directory");
        fs::write(&blocked_root, b"occupied").unwrap();
        let registry = test_registry(blocked_root);
        let created = registry.create(test_params()).unwrap();
        assert_eq!(created.state, SessionState::Initializing);
        let stepped = registry
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        assert_eq!(stepped.state, SessionState::Paused);
        assert!(
            registry
                .command_wait(created.id, SessionCommand::Snapshot)
                .await
                .is_err()
        );
        assert_eq!(
            registry.get(created.id).unwrap().state,
            SessionState::Paused
        );
        let recovered = registry
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        assert_eq!(recovered.sim_time_myr, 2.0);
        let handle = registry.handle(created.id).unwrap();
        let stopped = registry.stop(created.id).await.unwrap();
        assert_eq!(stopped.state, SessionState::Stopped);
        assert!(*handle.terminal_tx.borrow());
        assert!(registry.get(created.id).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn same_time_budget_update_has_new_frame_identity() {
        let registry = test_registry(std::env::temp_dir());
        let created = registry.create(test_params()).unwrap();
        registry
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        let handle = registry.handle(created.id).unwrap();
        let first = sim_core::decode_preview_packet(&handle.latest_frame().unwrap()).unwrap();
        registry
            .command_wait(created.id, SessionCommand::SetPreviewBudget(8))
            .await
            .unwrap();
        let second = sim_core::decode_preview_packet(&handle.latest_frame().unwrap()).unwrap();
        assert_eq!(first.sim_time_myr, second.sim_time_myr);
        assert!(second.frame_sequence > first.frame_sequence);
        assert_eq!(second.sampling_generation, first.sampling_generation + 1);
        assert_eq!(second.particles.len(), 8);
        registry.stop(created.id).await.unwrap();
    }

    #[tokio::test]
    async fn initialization_panic_is_supervised_and_removable() {
        let mut registry = test_registry(std::env::temp_dir());
        registry.backend_factory = Arc::new(|_, _| panic!("injected initialization panic"));
        let created = registry.create(test_params()).unwrap();
        let handle = registry.handle(created.id).unwrap();
        let mut terminal = handle.terminal_tx.subscribe();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !*terminal.borrow_and_update() {
                terminal.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        let failed = handle.summary();
        assert_eq!(failed.state, SessionState::Failed);
        assert!(
            failed
                .last_error
                .unwrap()
                .contains("injected initialization panic")
        );
        registry.stop(created.id).await.unwrap();
        assert!(registry.list().is_empty());
    }

    #[tokio::test]
    async fn admission_and_command_queue_are_bounded() {
        let mut registry = test_registry(std::env::temp_dir());
        registry.max_sessions = 1;
        let created = registry.create(test_params()).unwrap();
        assert!(matches!(
            registry.create(test_params()),
            Err(SessionError::Capacity(_))
        ));
        let handle = registry.handle(created.id).unwrap();
        for _ in 0..COMMAND_CHANNEL_CAPACITY {
            handle.send_command(SessionCommand::Pause).unwrap();
        }
        assert!(handle.send_command(SessionCommand::Pause).is_err());
        registry.stop(created.id).await.unwrap();
        let mut invalid = test_params();
        invalid.config.preview.target_fps = u32::MAX;
        assert!(matches!(
            registry.create(invalid),
            Err(SessionError::Invalid(_))
        ));
    }

    #[tokio::test]
    async fn checkpoint_history_survives_registry_restart_and_resumes_time() {
        let root =
            std::env::temp_dir().join(format!("galaxy-checkpoint-lifecycle-{}", Uuid::new_v4()));
        let registry = test_registry(root.clone());
        let created = registry.create(test_params()).unwrap();
        registry
            .command_wait(created.id, SessionCommand::Step(3))
            .await
            .unwrap();
        let saved = registry
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap();
        let checkpoint_id = saved.latest_checkpoint_id.unwrap();
        registry.stop(created.id).await.unwrap();
        drop(registry);
        let restarted = test_registry(root.clone());
        let history = restarted.checkpoints().unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].sim_time_myr, 3.0);
        assert_eq!(history[0].completed_base_steps, 1);
        let resumed = restarted.resume_checkpoint(checkpoint_id).unwrap();
        assert_ne!(resumed.id, created.id);
        assert_eq!(resumed.sim_time_myr, 3.0);
        let advanced = restarted
            .command_wait(resumed.id, SessionCommand::Step(1))
            .await
            .unwrap();
        assert_eq!(advanced.sim_time_myr, 4.0);
        restarted.stop(resumed.id).await.unwrap();
        let artifact = restarted.checkpoint_export(checkpoint_id).unwrap();
        use std::io::Write;
        fs::OpenOptions::new()
            .append(true)
            .open(artifact)
            .unwrap()
            .write_all(b"corruption")
            .unwrap();
        let corrupted = restarted.resume_checkpoint(checkpoint_id).unwrap();
        assert!(
            restarted
                .command_wait(corrupted.id, SessionCommand::Step(1))
                .await
                .is_err()
        );
        assert_eq!(
            restarted.get(corrupted.id).unwrap().state,
            SessionState::Failed
        );
        restarted.stop(corrupted.id).await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn equilibrium_checkpoint_resumes_actual_count_without_original_files() {
        let root =
            std::env::temp_dir().join(format!("galaxy-equilibrium-resume-{}", Uuid::new_v4()));
        let seed_directory = root.join("seed");
        let seed_manifest = seed_directory.join("manifest.json");
        let mut params = test_params();
        let initial = InitialConditions::generate(&params.config, params.seed).unwrap();
        write_particle_snapshot(
            &seed_manifest,
            "two particle seed",
            0.0,
            &initial.particles[..2],
        )
        .unwrap();
        params.config.galaxies[0].equilibrium_snapshot = Some(seed_manifest.display().to_string());
        assert_ne!(params.config.validate().unwrap(), 2);
        let registry = test_registry(root.clone());
        let created = registry.create(params).unwrap();
        assert_eq!(created.particle_count, 2);
        let saved = registry
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap();
        registry.stop(created.id).await.unwrap();
        fs::remove_dir_all(seed_directory).unwrap();
        let resumed = registry
            .resume_checkpoint(saved.latest_checkpoint_id.unwrap())
            .unwrap();
        let advanced = registry
            .command_wait(resumed.id, SessionCommand::Step(1))
            .await
            .unwrap();
        assert_eq!(advanced.particle_count, 2);
        assert_eq!(advanced.sim_time_myr, 1.0);
        registry.stop(resumed.id).await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn automatic_checkpoint_counts_base_steps_not_requested_substeps() {
        let root = std::env::temp_dir().join(format!("galaxy-auto-checkpoint-{}", Uuid::new_v4()));
        let registry = test_registry(root.clone());
        let mut params = test_params();
        params.config.snapshots.cadence_steps = 2;
        let created = registry.create(params).unwrap();
        registry
            .command_wait(created.id, SessionCommand::Step(64))
            .await
            .unwrap();
        registry
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        assert!(registry.checkpoints().unwrap().is_empty());
        registry
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        registry
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        assert_eq!(registry.checkpoints().unwrap().len(), 1);
        registry.stop(created.id).await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn automatic_save_failure_keeps_physics_usable_until_manual_recovery() {
        let root =
            std::env::temp_dir().join(format!("galaxy-auto-save-failure-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let blocked = root.join("blocked");
        fs::write(&blocked, b"not a directory").unwrap();
        let registry = test_registry(blocked.clone());
        let mut params = test_params();
        params.config.snapshots.cadence_steps = 1;
        let created = registry.create(params).unwrap();
        registry
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        let paused = registry
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        assert_eq!(paused.state, SessionState::Paused);
        assert!(
            paused
                .last_error
                .unwrap()
                .contains("automatic checkpoints paused")
        );
        fs::remove_file(&blocked).unwrap();
        registry
            .command_wait(created.id, SessionCommand::Step(1))
            .await
            .unwrap();
        registry
            .command_wait(created.id, SessionCommand::Pause)
            .await
            .unwrap();
        assert!(
            registry.checkpoints().unwrap().is_empty(),
            "automatic retries stay suspended"
        );
        let manual = registry
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap();
        assert!(manual.last_error.is_none());
        assert_eq!(registry.checkpoints().unwrap().len(), 1);
        registry.stop(created.id).await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn uploads_reserve_storage_exclusively_until_their_guard_is_released() {
        let root = std::env::temp_dir().join(format!("galaxy-upload-budget-{}", Uuid::new_v4()));
        let registry = test_registry(root.clone());
        let upload = registry.prepare_upload().unwrap();
        assert!(matches!(
            registry.prepare_upload(),
            Err(SessionError::Capacity(_))
        ));
        let created = registry.create(test_params()).unwrap();
        let error = registry
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("storage is busy"));
        assert_eq!(
            registry.get(created.id).unwrap().state,
            SessionState::Paused
        );
        drop(upload);
        registry
            .command_wait(created.id, SessionCommand::Snapshot)
            .await
            .unwrap();
        registry.stop(created.id).await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }
}
