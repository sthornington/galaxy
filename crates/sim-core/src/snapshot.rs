use std::{
    fs,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, bail};
use bincode::Options;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Particle, SimulationConfig};

pub const CURRENT_SNAPSHOT_SCHEMA_VERSION: u32 = 7;
const MAX_SNAPSHOT_PARTICLES: u64 = 8_000_000;
const MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;
// Particle's bincode representation is currently 88 bytes; allow schema
// headroom while still bounding all input reads before deserialization.
const MAX_PARTICLE_BYTES: u64 = 128;
const CHECKPOINT_MAGIC: &[u8; 8] = b"GALAXY01";
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;
const MAX_CHECKPOINT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const MAX_CHECKPOINT_ARTIFACT_BYTES: u64 = MAX_CHECKPOINT_BYTES + MAX_MANIFEST_BYTES + 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub id: String,
    #[serde(default)]
    pub source_checkpoint_id: Option<String>,
    pub name: String,
    pub preset_id: String,
    pub sim_time_myr: f64,
    pub particle_count: u64,
    pub created_at_unix_ms: u64,
    pub completed_base_steps: u64,
    pub checkpoint_version: u32,
    pub server_version: String,
    #[serde(default)]
    pub build_revision: Option<String>,
    #[serde(default)]
    pub runtime_tuning: std::collections::BTreeMap<String, String>,
    pub config: SimulationConfig,
    pub seed: u64,
    pub backend_bytes: u64,
    pub backend_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    #[serde(flatten)]
    pub metadata: CheckpointMetadata,
    pub artifact: String,
}

/// Write a complete, downloadable restart container and atomically publish
/// its manifest. The native payload is opaque here; only the backend that
/// created its versioned state may restore it.
pub fn write_checkpoint(
    manifest_path: &Path,
    mut metadata: CheckpointMetadata,
    backend: &[u8],
) -> anyhow::Result<CheckpointManifest> {
    if backend.len() as u64 > MAX_CHECKPOINT_BYTES {
        bail!("checkpoint exceeds storage limit");
    }
    validate_native_header(&backend[..backend.len().min(16)], metadata.particle_count)?;
    metadata.checkpoint_version = CHECKPOINT_SCHEMA_VERSION;
    metadata.backend_bytes = backend.len() as u64;
    metadata.backend_sha256 = format!("{:x}", Sha256::digest(backend));
    write_checkpoint_payload(manifest_path, metadata, std::io::Cursor::new(backend))
}

fn write_checkpoint_payload(
    manifest_path: &Path,
    metadata: CheckpointMetadata,
    mut backend: impl Read,
) -> anyhow::Result<CheckpointManifest> {
    validate_checkpoint_metadata(&metadata)?;
    let directory = manifest_path
        .parent()
        .context("checkpoint manifest needs a parent directory")?;
    fs::create_dir_all(directory)?;
    let generation = create_generation(directory)?;
    let artifact = format!("{generation}/checkpoint.galaxy");
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(&artifact))?;
    let mut writer = BufWriter::new(file);
    let encoded_metadata = serde_json::to_vec(&metadata)?;
    if encoded_metadata.len() as u64 > MAX_MANIFEST_BYTES {
        bail!("checkpoint metadata exceeds size limit");
    }
    writer.write_all(CHECKPOINT_MAGIC)?;
    writer.write_all(&(encoded_metadata.len() as u64).to_le_bytes())?;
    writer.write_all(&encoded_metadata)?;
    let mut remaining = metadata.backend_bytes;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 128 * 1024];
    while remaining > 0 {
        let wanted = remaining.min(buffer.len() as u64) as usize;
        let count = backend.read(&mut buffer[..wanted])?;
        if count == 0 {
            bail!("truncated checkpoint payload");
        }
        writer.write_all(&buffer[..count])?;
        digest.update(&buffer[..count]);
        remaining -= count as u64;
    }
    let mut extra = [0_u8; 1];
    if backend.read(&mut extra)? != 0
        || format!("{:x}", digest.finalize()) != metadata.backend_sha256
    {
        bail!("checkpoint payload changed while copying");
    }
    writer.flush().context("failed to flush checkpoint")?;
    writer
        .get_ref()
        .sync_all()
        .context("failed to sync checkpoint")?;
    fs::File::open(directory.join(&generation))?.sync_all()?;
    let manifest = CheckpointManifest { metadata, artifact };
    let encoded_manifest = serde_json::to_vec_pretty(&manifest)?;
    if encoded_manifest.len() as u64 > MAX_MANIFEST_BYTES {
        bail!("checkpoint manifest exceeds size limit");
    }
    let temporary = directory.join(format!(".{generation}.manifest.tmp"));
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&encoded_manifest)?;
        file.sync_all()?;
    }
    fs::rename(temporary, manifest_path)?;
    fs::File::open(directory)?.sync_all()?;
    Ok(manifest)
}

pub fn read_checkpoint_manifest(path: &Path) -> anyhow::Result<CheckpointManifest> {
    let manifest: CheckpointManifest =
        serde_json::from_slice(&read_bounded_file(path, MAX_MANIFEST_BYTES)?)?;
    validate_checkpoint_metadata(&manifest.metadata)?;
    Ok(manifest)
}

pub fn checkpoint_artifact_path(
    manifest_path: &Path,
    manifest: &CheckpointManifest,
) -> anyhow::Result<PathBuf> {
    resolve_chunk_path(
        manifest_path
            .parent()
            .context("checkpoint manifest needs a parent")?,
        &manifest.artifact,
    )
}

pub fn load_checkpoint(manifest_path: &Path) -> anyhow::Result<(CheckpointMetadata, Vec<u8>)> {
    let manifest = read_checkpoint_manifest(manifest_path)?;
    let path = checkpoint_artifact_path(manifest_path, &manifest)?;
    let mut file = open_regular_file(&path, MAX_CHECKPOINT_ARTIFACT_BYTES)?;
    if !file.metadata()?.is_file() {
        bail!("checkpoint artifact must be a regular file");
    }
    let mut prefix = [0_u8; 16];
    file.read_exact(&mut prefix)?;
    if &prefix[..8] != CHECKPOINT_MAGIC {
        bail!("invalid checkpoint container magic");
    }
    let metadata_length = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    if metadata_length > MAX_MANIFEST_BYTES {
        bail!("checkpoint metadata exceeds size limit");
    }
    let mut encoded = vec![0; metadata_length as usize];
    file.read_exact(&mut encoded)?;
    let metadata: CheckpointMetadata = serde_json::from_slice(&encoded)?;
    validate_checkpoint_metadata(&metadata)?;
    if serde_json::to_vec(&metadata)? != serde_json::to_vec(&manifest.metadata)? {
        bail!("checkpoint artifact metadata differs from its manifest");
    }
    if file.metadata()?.len() != 16 + metadata_length + metadata.backend_bytes {
        bail!("checkpoint payload length differs from its manifest");
    }
    let mut backend = Vec::new();
    file.take(metadata.backend_bytes + 1)
        .read_to_end(&mut backend)?;
    if backend.len() as u64 != metadata.backend_bytes
        || format!("{:x}", Sha256::digest(&backend)) != metadata.backend_sha256
    {
        bail!("checkpoint integrity verification failed");
    }
    validate_native_header(&backend[..backend.len().min(16)], metadata.particle_count)?;
    Ok((metadata, backend))
}

fn validate_native_header(bytes: &[u8], expected_count: u64) -> anyhow::Result<()> {
    if bytes.len() != 16
        || &bytes[..8] != b"GCUDA001"
        || u64::from_le_bytes(bytes[8..16].try_into().unwrap()) != expected_count
    {
        bail!("native checkpoint header or particle count is invalid");
    }
    Ok(())
}

/// Validate an uploaded backup with bounded memory, before publishing it.
pub fn inspect_checkpoint_artifact(path: &Path) -> anyhow::Result<CheckpointMetadata> {
    let mut file = open_regular_file(path, MAX_CHECKPOINT_ARTIFACT_BYTES)?;
    if !file.metadata()?.is_file() {
        bail!("checkpoint artifact must be a regular file");
    }
    let mut prefix = [0_u8; 16];
    file.read_exact(&mut prefix)?;
    if &prefix[..8] != CHECKPOINT_MAGIC {
        bail!("invalid checkpoint container magic");
    }
    let metadata_length = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    if metadata_length > MAX_MANIFEST_BYTES {
        bail!("checkpoint metadata exceeds size limit");
    }
    let mut encoded = vec![0; metadata_length as usize];
    file.read_exact(&mut encoded)?;
    let metadata: CheckpointMetadata = serde_json::from_slice(&encoded)?;
    validate_checkpoint_metadata(&metadata)?;
    if file.metadata()?.len() != 16 + metadata_length + metadata.backend_bytes
        || metadata.backend_bytes < 16
    {
        bail!("checkpoint payload length differs from metadata");
    }
    let mut native_header = [0_u8; 16];
    file.read_exact(&mut native_header)?;
    validate_native_header(&native_header, metadata.particle_count)?;
    let mut digest = Sha256::new();
    digest.update(native_header);
    let mut remaining = metadata.backend_bytes - 16;
    let mut buffer = [0_u8; 128 * 1024];
    while remaining > 0 {
        let wanted = remaining.min(buffer.len() as u64) as usize;
        let count = file.read(&mut buffer[..wanted])?;
        if count == 0 {
            bail!("truncated checkpoint payload");
        }
        digest.update(&buffer[..count]);
        remaining -= count as u64;
    }
    let mut extra = [0_u8; 1];
    if file.read(&mut extra)? != 0 || format!("{:x}", digest.finalize()) != metadata.backend_sha256
    {
        bail!("checkpoint integrity verification failed");
    }
    Ok(metadata)
}

pub fn import_checkpoint_artifact(
    manifest_path: &Path,
    source: &Path,
    mut metadata: CheckpointMetadata,
) -> anyhow::Result<CheckpointManifest> {
    let original = inspect_checkpoint_artifact(source)?;
    if metadata.backend_bytes != original.backend_bytes
        || metadata.backend_sha256 != original.backend_sha256
    {
        bail!("import metadata does not describe the source payload");
    }
    metadata.source_checkpoint_id = Some(original.id);
    let mut file = open_regular_file(source, MAX_CHECKPOINT_ARTIFACT_BYTES)?;
    file.seek(SeekFrom::Start(8))?;
    let mut length = [0_u8; 8];
    file.read_exact(&mut length)?;
    file.seek(SeekFrom::Start(16 + u64::from_le_bytes(length)))?;
    write_checkpoint_payload(manifest_path, metadata, file)
}

fn validate_checkpoint_metadata(metadata: &CheckpointMetadata) -> anyhow::Result<()> {
    if metadata.checkpoint_version != CHECKPOINT_SCHEMA_VERSION {
        bail!("unsupported checkpoint schema version");
    }
    let count = metadata.config.validate()?;
    if (metadata.particle_count != count
        && !metadata
            .config
            .galaxies
            .iter()
            .any(|galaxy| galaxy.equilibrium_snapshot.is_some()))
        || metadata.particle_count == 0
        || metadata.particle_count > MAX_SNAPSHOT_PARTICLES
        || !metadata.sim_time_myr.is_finite()
        || metadata.sim_time_myr < 0.0
    {
        bail!("checkpoint count or simulation time is invalid");
    }
    if metadata.backend_bytes < 16 || metadata.backend_bytes > MAX_CHECKPOINT_BYTES {
        bail!("checkpoint exceeds storage limit");
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotManifest {
    pub schema_version: u32,
    pub simulation_name: String,
    pub sim_time_myr: f64,
    pub particle_count: u64,
    pub chunk_files: Vec<SnapshotChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotChunk {
    pub path: String,
    pub particle_offset: u64,
    pub particle_count: u64,
}

pub fn write_particle_snapshot(
    manifest_path: impl AsRef<Path>,
    simulation_name: &str,
    sim_time_myr: f64,
    particles: &[Particle],
) -> anyhow::Result<SnapshotManifest> {
    write_snapshot_with(
        manifest_path.as_ref(),
        simulation_name,
        sim_time_myr,
        particles,
        |path, particles| {
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .with_context(|| {
                    format!("failed to create particle snapshot {}", path.display())
                })?;
            let mut writer = BufWriter::new(file);
            write_particles_and_flush(&mut writer, particles)?;
            writer
                .get_ref()
                .sync_all()
                .context("failed to sync particle snapshot")
        },
    )
}

fn write_particles_and_flush(
    writer: &mut impl Write,
    particles: &[Particle],
) -> anyhow::Result<()> {
    bincode::serialize_into(&mut *writer, particles)
        .context("failed to encode particle snapshot")?;
    writer.flush().context("failed to flush particle snapshot")
}

fn write_snapshot_with(
    manifest_path: &Path,
    simulation_name: &str,
    sim_time_myr: f64,
    particles: &[Particle],
    write_particles: impl FnOnce(&Path, &[Particle]) -> anyhow::Result<()>,
) -> anyhow::Result<SnapshotManifest> {
    let directory = manifest_path
        .parent()
        .context("snapshot manifest path must have a parent directory")?;
    let directory = if directory.as_os_str().is_empty() {
        Path::new(".")
    } else {
        directory
    };
    fs::create_dir_all(directory).with_context(|| {
        format!(
            "failed to create snapshot directory {}",
            directory.display()
        )
    })?;

    // A generation is never modified after publication. A failed replacement
    // therefore cannot damage any chunk referenced by the previous manifest.
    let generation = create_generation(directory)?;
    let generation_dir = directory.join(&generation);
    let chunk_name = format!("{generation}/particles.bin");
    write_particles(&directory.join(&chunk_name), particles)?;
    fs::File::open(&generation_dir)?
        .sync_all()
        .context("failed to sync snapshot generation")?;

    let manifest = SnapshotManifest {
        schema_version: CURRENT_SNAPSHOT_SCHEMA_VERSION,
        simulation_name: simulation_name.to_string(),
        sim_time_myr,
        particle_count: particles.len() as u64,
        chunk_files: vec![SnapshotChunk {
            path: chunk_name,
            particle_offset: 0,
            particle_count: particles.len() as u64,
        }],
    };
    let encoded_manifest =
        serde_json::to_vec_pretty(&manifest).context("failed to encode snapshot manifest")?;
    if encoded_manifest.len() as u64 > MAX_MANIFEST_BYTES {
        bail!("snapshot manifest exceeds size limit");
    }

    let temporary_manifest = directory.join(format!(".{generation}.manifest.tmp"));
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_manifest)?;
        file.write_all(&encoded_manifest)?;
        file.sync_all()
            .context("failed to sync snapshot manifest")?;
    }
    fs::rename(&temporary_manifest, manifest_path)
        .with_context(|| format!("failed to publish manifest {}", manifest_path.display()))?;
    fs::File::open(directory)?
        .sync_all()
        .context("failed to sync snapshot directory")?;

    Ok(manifest)
}

fn create_generation(directory: &Path) -> anyhow::Result<String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    for _ in 0..32 {
        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let generation = format!(
            "generation-{timestamp:x}-{:x}-{:x}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        match fs::create_dir(directory.join(&generation)) {
            Ok(()) => return Ok(generation),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error).context("failed to create snapshot generation"),
        }
    }
    bail!("failed to allocate a unique snapshot generation")
}

fn read_bounded_file(path: &Path, maximum_bytes: u64) -> anyhow::Result<Vec<u8>> {
    let file = open_regular_file(path, maximum_bytes)?;
    let mut bytes = Vec::new();
    file.take(maximum_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > maximum_bytes {
        bail!("snapshot input grew beyond its size limit");
    }
    Ok(bytes)
}

fn open_regular_file(path: &Path, maximum_bytes: u64) -> anyhow::Result<fs::File> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() > maximum_bytes {
        bail!(
            "snapshot input must be a regular file no larger than {maximum_bytes} bytes: {}",
            path.display()
        );
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // The pathname may change after the metadata check. O_NONBLOCK
        // prevents opening a substituted FIFO from hanging before fstat.
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > maximum_bytes {
        bail!("snapshot input changed to an unsupported file");
    }
    Ok(file)
}

/// Inspect allocation requirements without loading particle data.
pub fn read_particle_snapshot_manifest(manifest_path: &Path) -> anyhow::Result<SnapshotManifest> {
    let manifest: SnapshotManifest = serde_json::from_slice(
        &read_bounded_file(manifest_path, MAX_MANIFEST_BYTES)
            .with_context(|| format!("failed to read manifest {}", manifest_path.display()))?,
    )
    .with_context(|| format!("failed to decode manifest {}", manifest_path.display()))?;

    if manifest.schema_version != CURRENT_SNAPSHOT_SCHEMA_VERSION {
        bail!(
            "snapshot {} has schema version {} but this build reads version {}",
            manifest_path.display(),
            manifest.schema_version,
            CURRENT_SNAPSHOT_SCHEMA_VERSION
        );
    }
    if manifest.particle_count > MAX_SNAPSHOT_PARTICLES || manifest.chunk_files.len() > 1024 {
        bail!("snapshot exceeds supported particle or chunk limits");
    }
    Ok(manifest)
}

pub fn load_particle_snapshot(
    manifest_path: impl AsRef<Path>,
) -> anyhow::Result<(SnapshotManifest, Vec<Particle>)> {
    let manifest_path = manifest_path.as_ref();
    let manifest = read_particle_snapshot_manifest(manifest_path)?;

    let base_dir = manifest_path
        .parent()
        .context("snapshot manifest path must have a parent directory")?;
    // The manifest is untrusted input; cap the preallocation and let append grow.
    let mut particles = Vec::with_capacity((manifest.particle_count as usize).min(1 << 20));
    let mut expected_offset = 0_u64;

    for chunk in &manifest.chunk_files {
        if chunk.particle_offset != expected_offset {
            bail!(
                "snapshot chunks are not contiguous: expected offset {}, got {}",
                expected_offset,
                chunk.particle_offset
            );
        }
        let chunk_end = expected_offset
            .checked_add(chunk.particle_count)
            .context("snapshot particle count overflow")?;
        if chunk_end > manifest.particle_count {
            bail!("snapshot chunk extends beyond the declared particle count");
        }
        let chunk_path = resolve_chunk_path(base_dir, &chunk.path)?;
        let max_bytes = chunk.particle_count * MAX_PARTICLE_BYTES + 8;
        let mut chunk_particles: Vec<Particle> = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(max_bytes)
            .reject_trailing_bytes()
            .deserialize(
                &read_bounded_file(&chunk_path, max_bytes)
                    .with_context(|| format!("failed to read chunk {}", chunk_path.display()))?,
            )
            .with_context(|| format!("failed to decode particle chunk {}", chunk_path.display()))?;
        if chunk_particles.len() as u64 != chunk.particle_count {
            bail!(
                "particle chunk {} has {} particles, manifest expected {}",
                chunk_path.display(),
                chunk_particles.len(),
                chunk.particle_count
            );
        }
        expected_offset = chunk_end;
        particles.append(&mut chunk_particles);
    }

    if particles.len() as u64 != manifest.particle_count {
        bail!(
            "snapshot manifest expected {} particles but loaded {}",
            manifest.particle_count,
            particles.len()
        );
    }

    Ok((manifest, particles))
}

fn resolve_chunk_path(base_dir: &Path, chunk_path: &str) -> anyhow::Result<PathBuf> {
    let chunk_path = Path::new(chunk_path);
    if chunk_path.is_absolute()
        || !chunk_path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        bail!("snapshot chunk must be a relative path within its manifest directory");
    }
    let root = fs::canonicalize(base_dir)?;
    let resolved = fs::canonicalize(root.join(chunk_path))?;
    if !resolved.starts_with(&root) {
        bail!("snapshot chunk escapes its manifest directory");
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_root() -> PathBuf {
        std::env::temp_dir().join(create_generation(&std::env::temp_dir()).unwrap())
    }

    #[cfg(unix)]
    #[test]
    fn named_pipes_are_rejected_without_blocking_an_open() {
        use std::os::unix::ffi::OsStrExt;
        let root = fixture_root();
        let path = root.join("input.fifo");
        let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(read_bounded_file(&path, 1024).is_err());
        });
        let rejected = receiver.recv_timeout(std::time::Duration::from_secs(1));
        fs::remove_dir_all(root).unwrap();
        assert!(rejected.unwrap());
    }

    #[test]
    fn checkpoint_container_round_trips_and_rejects_corrupt_payload() {
        let root = fixture_root();
        let config = crate::built_in_presets().remove(0).config;
        let metadata = CheckpointMetadata {
            id: "test-checkpoint".into(),
            source_checkpoint_id: None,
            name: config.name.clone(),
            preset_id: "test".into(),
            sim_time_myr: 1.0,
            particle_count: config.validate().unwrap(),
            created_at_unix_ms: 1,
            completed_base_steps: 1,
            checkpoint_version: CHECKPOINT_SCHEMA_VERSION,
            server_version: "test".into(),
            build_revision: None,
            runtime_tuning: Default::default(),
            config,
            seed: 7,
            backend_bytes: 0,
            backend_sha256: String::new(),
        };
        let path = root.join("manifest.json");
        let mut native = b"GCUDA001".to_vec();
        native.extend_from_slice(&metadata.particle_count.to_le_bytes());
        native.extend_from_slice(b"native-state-fixture");
        let manifest = write_checkpoint(&path, metadata, &native).unwrap();
        let (loaded, backend) = load_checkpoint(&path).unwrap();
        assert_eq!(loaded.seed, 7);
        assert_eq!(backend, native);
        use std::io::{Seek, SeekFrom};
        let mut file = fs::OpenOptions::new()
            .write(true)
            .open(root.join(manifest.artifact))
            .unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(b"!").unwrap();
        assert!(
            load_checkpoint(&path)
                .unwrap_err()
                .to_string()
                .contains("integrity")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn oversized_manifest_cannot_replace_a_readable_snapshot() {
        let root = fixture_root();
        let path = root.join("manifest.json");
        write_particle_snapshot(&path, "original", 0.0, &[]).unwrap();
        let original = fs::read(&path).unwrap();
        let oversized = "x".repeat(MAX_MANIFEST_BYTES as usize);
        assert!(write_particle_snapshot(&path, &oversized, 1.0, &[]).is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(
            read_particle_snapshot_manifest(&path)
                .unwrap()
                .simulation_name,
            "original"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn detected_flush_failure_is_returned() {
        struct FailingFlush;
        impl Write for FailingFlush {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("injected disk-full flush"))
            }
        }
        assert!(write_particles_and_flush(&mut FailingFlush, &[]).is_err());
    }

    #[test]
    fn failed_replacement_preserves_previous_generation() {
        let root = fixture_root();
        let path = root.join("manifest.json");
        let first = write_particle_snapshot(&path, "first", 1.0, &[]).unwrap();
        let failure = write_snapshot_with(&path, "second", 2.0, &[], |_, _| {
            anyhow::bail!("injected write failure")
        });
        assert!(failure.is_err());
        let (loaded, _) = load_particle_snapshot(&path).unwrap();
        assert_eq!(loaded.sim_time_myr, 1.0);
        let second = write_particle_snapshot(&path, "second", 2.0, &[]).unwrap();
        assert_ne!(first.chunk_files[0].path, second.chunk_files[0].path);
        assert!(root.join(&first.chunk_files[0].path).exists());
        assert_eq!(load_particle_snapshot(&path).unwrap().0.sim_time_myr, 2.0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn chunk_paths_and_special_files_are_bounded() {
        let root = fixture_root();
        assert!(resolve_chunk_path(&root, "../particles.bin").is_err());
        assert!(resolve_chunk_path(&root, "/tmp/particles.bin").is_err());
        #[cfg(unix)]
        assert!(read_bounded_file(Path::new("/dev/zero"), 1024).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
