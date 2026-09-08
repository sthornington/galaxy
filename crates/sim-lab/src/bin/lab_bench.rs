//! Reproducible end-to-end solver/readback benchmark. JSON goes to stdout.
use anyhow::{Context, Result, ensure};
use sim_lab::{GpuLab, LabConfig};
use sim_lab_core::{FrameMetadata, catalog, encode_frame};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help") {
        println!(
            "lab_bench [--preset aero-sphere] [--resolution balanced] [--steps 100] [--batch 16] [--budget 32768]"
        );
        return Ok(());
    }
    ensure!(
        args.len().is_multiple_of(2),
        "arguments require --name value pairs"
    );
    let mut preset_id = "aero-sphere";
    let mut quality = "balanced";
    let mut steps = 100_u32;
    let mut batch = 16_u32;
    let mut budget = 32768_u32;
    for pair in args.chunks_exact(2) {
        match pair[0].as_str() {
            "--preset" => preset_id = &pair[1],
            "--resolution" => quality = &pair[1],
            "--steps" => steps = pair[1].parse()?,
            "--batch" => batch = pair[1].parse()?,
            "--budget" => budget = pair[1].parse()?,
            name => anyhow::bail!("unknown option {name}"),
        }
    }
    ensure!(
        (1..=1_000_000).contains(&steps) && (1..=1024).contains(&batch),
        "steps or batch out of range"
    );
    ensure!(
        (1..=sim_lab_core::config::MAX_PREVIEW_RECORDS).contains(&budget),
        "budget out of range"
    );
    let preset = catalog()
        .into_iter()
        .find(|p| p.id == preset_id)
        .context("unknown preset")?;
    let config = preset
        .resolutions
        .iter()
        .find(|r| r.id == quality)
        .context("unsupported preset resolution")?
        .config
        .clone();
    let start = Instant::now();
    let mut solver = GpuLab::new(&config)?;
    let creation_seconds = start.elapsed().as_secs_f64();
    let initial = solver.diagnostics()?;
    // Characterization may deliberately continue beyond the UI's warning
    // pause. Report that distinction rather than implying a valid run.
    let mut first_warning = (!initial.warnings.is_empty()).then(|| initial.clone());
    let start = Instant::now();
    let mut done = 0;
    let mut final_diag = initial.clone();
    while done < steps {
        let n = batch.min(steps - done);
        final_diag = solver
            .advance(n)
            .with_context(|| format!("{preset_id}/{quality} after {done} base steps"))?;
        if first_warning.is_none() && !final_diag.warnings.is_empty() {
            first_warning = Some(final_diag.clone());
        }
        done += n;
    }
    let advance_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let samples = solver.sample(budget)?;
    let sample_seconds = start.elapsed().as_secs_f64();
    // Match the native harness fingerprint for full-budget liquid A/B checks.
    // Keep this CPU validation work outside solver/readback/encoding timings.
    let sample_fnv1a64 = samples
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .fold(14_695_981_039_346_656_037_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
        });
    let start = Instant::now();
    let packet = encode_frame(
        &FrameMetadata {
            config: &config,
            sequence: 1,
            sampling_generation: 0,
            time_s: final_diag.time_s,
            completed_steps: final_diag.completed_steps,
            seconds_per_step: advance_seconds / f64::from(steps),
            budget,
        },
        &samples,
    )?;
    let encode_seconds = start.elapsed().as_secs_f64();
    ensure!(
        final_diag.completed_steps == u64::from(steps),
        "completed step counter mismatch"
    );
    ensure!(
        (final_diag.time_s - f64::from(steps) * config.dt_s()).abs() < 1e-9,
        "physical clock mismatch"
    );
    ensure!(
        final_diag.mass_relative_error.abs() < 1e-4,
        "mass conservation threshold exceeded"
    );
    let mlups = if let LabConfig::Aero(c) = &config {
        Some(c.cells() as f64 * f64::from(steps) / advance_seconds / 1e6)
    } else {
        None
    };
    println!(
        "{}",
        serde_json::json!({"preset_id":preset_id,"resolution":quality,"config":config,"requested_steps":steps,"batch":batch,"creation_seconds":creation_seconds,"advance_seconds":advance_seconds,"seconds_per_step":advance_seconds/f64::from(steps),"simulation_seconds_per_wall_second":final_diag.time_s/advance_seconds,"mlups":mlups,"sample_seconds":sample_seconds,"encode_seconds":encode_seconds,"sample_count":samples.len(),"sample_bytes":packet.len(),"sample_fnv1a64":format!("{sample_fnv1a64:x}"),"scientific_warning_free":first_warning.is_none(),"first_observed_warning":first_warning,"initial":initial,"diagnostics":final_diag})
    );
    Ok(())
}
