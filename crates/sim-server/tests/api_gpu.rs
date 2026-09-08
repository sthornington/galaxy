use std::{
    panic::AssertUnwindSafe,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use futures_util::FutureExt;
use serde_json::{Value, json};
use sim_core::{InitialConditions, Particle, SimulationConfig, built_in_presets};
use sim_server::{
    app::{AppState, router},
    session::{SessionState, SessionSummary},
};
use tower::util::ServiceExt;
use uuid::Uuid;

#[tokio::test]
#[ignore = "requires NVIDIA GPU"]
async fn gpu_http_session_lifecycle_smoke() {
    let snapshot_root = std::env::temp_dir().join(format!("galaxy-server-test-{}", Uuid::new_v4()));
    let mut active_sessions = Vec::new();
    let outcome = AssertUnwindSafe(run_http_lifecycle(&snapshot_root, &mut active_sessions))
        .catch_unwind()
        .await;
    let mut cleanup_errors = Vec::new();
    for (app, id) in active_sessions {
        let request = Request::post(format!("/api/session/{id}/stop"))
            .body(Body::empty())
            .unwrap();
        match tokio::time::timeout(Duration::from_secs(30), app.oneshot(request)).await {
            Ok(Ok(response)) if response.status() == StatusCode::OK => {}
            result => cleanup_errors.push(format!("failed to stop session {id}: {result:?}")),
        }
    }
    if let Err(panic) = outcome {
        eprintln!(
            "retaining failed test snapshots at {}",
            snapshot_root.display()
        );
        eprintln!("cleanup errors: {cleanup_errors:?}");
        std::panic::resume_unwind(panic);
    }
    assert!(cleanup_errors.is_empty(), "{cleanup_errors:?}");
    std::fs::remove_dir_all(snapshot_root).unwrap();
}

async fn run_http_lifecycle(snapshot_root: &Path, active_sessions: &mut Vec<(Router, Uuid)>) {
    let app = router(Arc::new(AppState::with_snapshot_root(
        snapshot_root.to_path_buf(),
    )));
    let config = small_test_config(snapshot_root);

    eprintln!("create session");
    let create = request_json(
        app.clone(),
        Request::post("/api/session")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "config": config,
                    "seed": 7_u64,
                    "preview_particle_budget": 96_u32
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(create.status, StatusCode::OK);
    let created: SessionSummary = serde_json::from_value(create.body).unwrap();
    active_sessions.push((app.clone(), created.id));
    assert_eq!(created.state, SessionState::Initializing);
    assert!(created.particle_count > 0);
    assert_eq!(created.sim_time_myr, 0.0);

    eprintln!("step session");
    let step = request_json(
        app.clone(),
        Request::post(format!("/api/session/{}/step", created.id))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({ "substeps": 2_u32 }).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(step.status, StatusCode::OK);
    let stepped: SessionSummary = serde_json::from_value(step.body).unwrap();
    assert_eq!(stepped.state, SessionState::Paused);
    assert!(stepped.sim_time_myr > 0.0);
    assert!(stepped.diagnostics.preview_count > 0);
    assert!(stepped.diagnostics.preview_count <= stepped.preview_particle_budget);
    assert_eq!(stepped.diagnostics.timestep_limited_steps, 0);

    eprintln!("snapshot session");
    let snapshot = request_json(
        app.clone(),
        Request::post(format!("/api/session/{}/snapshot", created.id))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(snapshot.status, StatusCode::OK);
    let snapped: SessionSummary = serde_json::from_value(snapshot.body).unwrap();
    let manifest_path = PathBuf::from(snapped.latest_snapshot.as_ref().unwrap());
    assert!(manifest_path.exists());
    assert!(manifest_path.starts_with(snapshot_root));
    let (manifest, particles) = sim_core::load_particle_snapshot(&manifest_path).unwrap();
    assert_eq!(manifest.particle_count, created.particle_count);
    assert_eq!(particles.len() as u64, created.particle_count);
    let checkpoint_id = snapped.latest_checkpoint_id.unwrap();
    let (saved_metadata, saved_bytes) =
        sim_core::snapshot::load_checkpoint(&checkpoint_manifest(snapshot_root, checkpoint_id))
            .unwrap();

    let continued = step_session(app.clone(), created.id).await;
    let uninterrupted = snapshot_session(app.clone(), created.id).await;
    let (uninterrupted_manifest, uninterrupted_particles) =
        sim_core::load_particle_snapshot(uninterrupted.latest_snapshot.unwrap()).unwrap();

    eprintln!("fetch index");
    let index = request_text(app.clone(), Request::get("/").body(Body::empty()).unwrap()).await;
    assert_eq!(index.status, StatusCode::OK);
    assert!(index.body.contains("/fallback.mjs"));

    let stopped = request_json(
        app,
        Request::post(format!("/api/session/{}/stop", created.id))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(stopped.status, StatusCode::OK);
    active_sessions.retain(|(_, id)| *id != created.id);
    // Resuming must not regenerate ICs or require the original seed exports.
    std::fs::remove_dir_all(snapshot_root.join("equilibrium-inputs")).unwrap();

    eprintln!("resume checkpoint in a fresh registry");
    let restarted = router(Arc::new(AppState::with_snapshot_root(
        snapshot_root.to_path_buf(),
    )));
    let resumed = request_json(
        restarted.clone(),
        Request::post(format!("/api/checkpoints/{checkpoint_id}/resume"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(resumed.status, StatusCode::OK);
    let resumed: SessionSummary = serde_json::from_value(resumed.body).unwrap();
    active_sessions.push((restarted.clone(), resumed.id));
    assert_ne!(resumed.id, created.id);
    // Snapshot is queued behind initialization and waits for the restored
    // backend. Its clock and bytes cannot be satisfied by Initializing metadata.
    let restored = snapshot_session(restarted.clone(), resumed.id).await;
    assert_eq!(restored.state, SessionState::Paused);
    assert_eq!(restored.sim_time_myr, snapped.sim_time_myr);
    assert_eq!(restored.particle_count, snapped.particle_count);
    let (restored_metadata, restored_bytes) = sim_core::snapshot::load_checkpoint(
        &checkpoint_manifest(snapshot_root, restored.latest_checkpoint_id.unwrap()),
    )
    .unwrap();
    assert_eq!(
        restored_metadata.completed_base_steps,
        saved_metadata.completed_base_steps
    );
    assert_eq!(restored_metadata.seed, saved_metadata.seed);
    assert_eq!(saved_bytes.len(), restored_bytes.len());
    assert!(
        saved_bytes == restored_bytes,
        "immediate checkpoint restoration must be byte-exact (first differing byte: {:?})",
        saved_bytes
            .iter()
            .zip(&restored_bytes)
            .position(|(left, right)| left != right)
    );

    let replayed = step_session(restarted.clone(), resumed.id).await;
    assert_eq!(replayed.sim_time_myr, continued.sim_time_myr);
    assert!(replayed.sim_time_myr > restored.sim_time_myr);
    assert_eq!(replayed.particle_count, continued.particle_count);
    assert_eq!(continued.diagnostics.timestep_limited_steps, 0);
    assert_eq!(replayed.diagnostics.timestep_limited_steps, 0);
    let replayed = snapshot_session(restarted.clone(), resumed.id).await;
    let (replayed_manifest, replayed_particles) =
        sim_core::load_particle_snapshot(replayed.latest_snapshot.unwrap()).unwrap();
    assert_eq!(
        uninterrupted_manifest.sim_time_myr,
        replayed_manifest.sim_time_myr
    );
    assert_eq!(
        uninterrupted_manifest.particle_count,
        replayed_manifest.particle_count
    );
    let errors = continuation_errors(uninterrupted_particles, replayed_particles);
    eprintln!("HTTP continuation max position (kpc)/velocity (km/s) errors: {errors:?}");
    // Same absolute bounds as the native uncapped adaptive checkpoint test.
    // Its dt=0.1 measurement was ~1.6e-10 kpc / 6.3e-7 km/s; independent
    // FP32 CIC atomics are not promised to reproduce future bits exactly.
    assert!(
        errors[0] <= 1.0e-6,
        "checkpoint position error: {} kpc",
        errors[0]
    );
    assert!(
        errors[1] <= 1.0e-4,
        "checkpoint velocity error: {} km/s",
        errors[1]
    );
    let stopped = request_json(
        restarted,
        Request::post(format!("/api/session/{}/stop", resumed.id))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(stopped.status, StatusCode::OK);
    active_sessions.retain(|(_, id)| *id != resumed.id);
}

fn checkpoint_manifest(root: &Path, id: Uuid) -> PathBuf {
    root.join("checkpoints")
        .join(id.to_string())
        .join("manifest.json")
}

fn continuation_errors(mut expected: Vec<Particle>, mut actual: Vec<Particle>) -> [f64; 2] {
    assert_eq!(expected.len(), actual.len());
    expected.sort_by(|left, right| left.mass_msun.total_cmp(&right.mass_msun));
    actual.sort_by(|left, right| left.mass_msun.total_cmp(&right.mass_msun));
    let mut maxima = [0.0_f64; 2];
    for (expected, actual) in expected.iter().zip(&actual) {
        assert_eq!(expected.mass_msun, actual.mass_msun);
        assert_eq!(expected.component, actual.component);
        assert_eq!(expected.galaxy_index, actual.galaxy_index);
        assert_eq!(expected.softening_kpc, actual.softening_kpc);
        assert_eq!(expected.color_rgba, actual.color_rgba);
        let position_error = (expected.position_kpc - actual.position_kpc).length();
        let velocity_error = (expected.velocity_kms - actual.velocity_kms).length();
        assert!(position_error.is_finite() && velocity_error.is_finite());
        maxima[0] = maxima[0].max(position_error);
        maxima[1] = maxima[1].max(velocity_error);
    }
    maxima
}

#[test]
fn checkpoint_http_fixture_preserves_unique_mass_tags_after_equilibrium_loading() {
    let root = std::env::temp_dir().join(format!("galaxy-http-fixture-{}", Uuid::new_v4()));
    let config = small_test_config(&root);
    let initial = InitialConditions::generate(&config, 7).unwrap();
    assert_eq!(initial.particles.len() as u64, config.validate().unwrap());
    let mut masses: Vec<_> = initial
        .particles
        .iter()
        .map(|particle| particle.mass_msun)
        .collect();
    masses.sort_by(f64::total_cmp);
    assert!(masses.windows(2).all(|pair| pair[0] != pair[1]));
    let mut reordered = initial.particles.clone();
    reordered.reverse();
    assert_eq!(continuation_errors(initial.particles, reordered), [0.0; 2]);
    std::fs::remove_dir_all(root).unwrap();
}

async fn step_session(app: Router, id: Uuid) -> SessionSummary {
    let response = request_json(
        app,
        Request::post(format!("/api/session/{id}/step"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({ "substeps": 2_u32 }).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status, StatusCode::OK);
    serde_json::from_value(response.body).unwrap()
}

async fn snapshot_session(app: Router, id: Uuid) -> SessionSummary {
    let response = request_json(
        app,
        Request::post(format!("/api/session/{id}/snapshot"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status, StatusCode::OK);
    serde_json::from_value(response.body).unwrap()
}

struct JsonResponse {
    status: StatusCode,
    body: Value,
}

struct TextResponse {
    status: StatusCode,
    body: String,
}

async fn request_json(app: Router, request: Request<Body>) -> JsonResponse {
    let response = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .expect("request timed out")
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    JsonResponse {
        status,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

async fn request_text(app: Router, request: Request<Body>) -> TextResponse {
    let response = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .expect("request timed out")
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    TextResponse {
        status,
        body: String::from_utf8(body.to_vec()).unwrap(),
    }
}

fn small_test_config(snapshot_root: &std::path::Path) -> SimulationConfig {
    let mut config = built_in_presets()
        .into_iter()
        .find(|preset| preset.id == "minor-merger")
        .unwrap()
        .config;
    config.name = "gpu-http-smoke".to_string();
    config.preview.particle_budget = 96;
    config.gravity.mesh_resolution = [32; 3];
    // This checks checkpoint fidelity, not an underresolved close encounter.
    config.integration.base_timestep_myr = 0.1;
    config.integration.max_substeps = 128;
    config.snapshots.directory = snapshot_root.display().to_string();
    for galaxy in &mut config.galaxies {
        galaxy.halo_particle_count = 128;
        galaxy.disk_particle_count = 64;
        galaxy.bulge_particle_count = 16;
        galaxy.gas_particle_count = 0;
        galaxy.gas_mass_msun = 0.0;
        galaxy.equilibrium_snapshot = None;
    }
    let mut local_config = config.clone();
    for galaxy in &mut local_config.galaxies {
        galaxy.position_kpc = [0.0; 3];
        galaxy.velocity_kms = [0.0; 3];
        galaxy.disk_tilt_deg = [0.0; 3];
    }
    let mut initial = InitialConditions::generate(&local_config, 7).unwrap();
    // The legacy particle export lacks stable IDs, and equilibrium loading
    // replaces colors. Give this collisionless fixture unique immutable masses
    // (tiny 1..N Msun offsets) so storage reordering cannot confuse comparisons.
    for (index, particle) in initial.particles.iter_mut().enumerate() {
        particle.mass_msun += (index + 1) as f64;
    }
    let mut masses: Vec<_> = initial
        .particles
        .iter()
        .map(|particle| particle.mass_msun)
        .collect();
    masses.sort_by(f64::total_cmp);
    assert!(masses.windows(2).all(|pair| pair[0] != pair[1]));
    for (index, galaxy) in config.galaxies.iter_mut().enumerate() {
        let particles: Vec<_> = initial
            .particles
            .iter()
            .filter(|particle| particle.galaxy_index == index as u32)
            .cloned()
            .collect();
        let manifest = snapshot_root
            .join("equilibrium-inputs")
            .join(index.to_string())
            .join("manifest.json");
        sim_core::write_particle_snapshot(&manifest, "HTTP identity fixture", 0.0, &particles)
            .unwrap();
        galaxy.equilibrium_snapshot = Some(manifest.display().to_string());
    }
    config
}
