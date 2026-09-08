//! Simulation throughput without expensive observation/energy solves.
use anyhow::{Context, Result, ensure};
use serde_json::json;
use sim_core::{InitialConditions, built_in_presets};
use sim_cuda::GpuBackend;
use std::time::Instant;

fn main() -> Result<()> {
    let mut preset_id = "major-merger".to_string();
    let mut steps = 12_u32;
    let mut batch = 4_u32;
    let mut warmup = 0_u32;
    let mut preview_budget = None;
    let mut timestep = None;
    let mut max_substeps = None;
    let mut opening_angle = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--preset" => preset_id = args.next().context("missing preset")?,
            "--steps" => steps = args.next().context("missing steps")?.parse()?,
            "--batch" => batch = args.next().context("missing batch")?.parse()?,
            "--warmup" => warmup = args.next().context("missing warmup")?.parse()?,
            "--preview" => {
                preview_budget = Some(
                    args.next()
                        .context("missing preview budget")?
                        .parse::<u32>()?,
                )
            }
            "--base-timestep-myr" => {
                timestep = Some(args.next().context("missing timestep")?.parse::<f64>()?)
            }
            "--max-substeps" => {
                max_substeps = Some(
                    args.next()
                        .context("missing max substeps")?
                        .parse::<u32>()?,
                )
            }
            "--opening-angle" => {
                opening_angle = Some(
                    args.next()
                        .context("missing opening angle")?
                        .parse::<f64>()?,
                )
            }
            "--help" | "-h" => {
                println!(
                    "sim_bench [--preset ID] [--steps N] [--batch N] [--warmup N] [--preview N] [--base-timestep-myr DT] [--max-substeps N] [--opening-angle THETA]\nJSONL advance-only timings; no fresh potential solve or particle readback. Warmup is excluded, initialization is reported separately. Preview capture timing, when requested, is outside advance timing. Use a quiet GPU."
                );
                return Ok(());
            }
            _ => anyhow::bail!("unknown argument {arg}"),
        }
    }
    ensure!(steps > 0 && batch > 0, "steps and batch must be positive");
    let mut config = built_in_presets()
        .into_iter()
        .find(|p| p.id == preset_id)
        .context("unknown preset")?
        .config;
    for galaxy in &mut config.galaxies {
        galaxy.equilibrium_snapshot = None;
    }
    if let Some(dt) = timestep {
        config.integration.base_timestep_myr = dt;
    }
    if let Some(limit) = max_substeps {
        config.integration.max_substeps = limit;
    }
    if let Some(angle) = opening_angle {
        config.gravity.opening_angle = angle;
    }
    if let Some(budget) = preview_budget {
        config.preview.particle_budget = budget;
    }
    config.validate()?;
    let start = Instant::now();
    let ic = InitialConditions::generate(&config, 42)?;
    let particle_count = ic.particles.len();
    let mut backend = GpuBackend::new(&config, &ic)?;
    drop(ic);
    println!(
        "{}",
        json!({"kind":"configuration", "preset":preset_id, "seed":42,
        "config":config, "particle_count":particle_count, "initialization_seconds":start.elapsed().as_secs_f64(),
        "warmup_steps":warmup, "timing_scope":"advance only, no potential/readback; batch-average samples"})
    );
    if warmup > 0 {
        backend.advance(warmup)?;
    }
    let mut completed = 0;
    let mut timings = Vec::new();
    let mut total_advance_seconds = 0.0;
    let mut last_diagnostics = None;
    while completed < steps {
        let count = batch.min(steps - completed);
        let start = Instant::now();
        let diagnostics = backend.advance(count)?;
        let elapsed = start.elapsed().as_secs_f64();
        ensure!(
            diagnostics.sim_time_myr.is_finite()
                && diagnostics.kinetic_energy.is_finite()
                && diagnostics.total_momentum.x.is_finite()
                && diagnostics.total_momentum.y.is_finite()
                && diagnostics.total_momentum.z.is_finite(),
            "non-finite state during throughput benchmark"
        );
        total_advance_seconds += elapsed;
        timings.push(elapsed / f64::from(count));
        completed += count;
        println!(
            "{}",
            json!({"kind":"batch", "steps":count, "wall_seconds":elapsed,
            "seconds_per_step":elapsed/f64::from(count), "diagnostics":diagnostics})
        );
        last_diagnostics = Some(diagnostics);
        if let Some(budget) = preview_budget {
            let start = Instant::now();
            let (packet, diagnostics) = backend.preview_packet_bytes(budget)?;
            println!(
                "{}",
                json!({"kind":"preview", "wall_seconds":start.elapsed().as_secs_f64(),
                "bytes":packet.len(), "particle_count":diagnostics.preview_count})
            );
        }
    }
    timings.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"kind":"summary", "completed_steps":completed,
        "seconds_per_step_p50":timings[timings.len()/2],
        "seconds_per_step_max":timings[timings.len()-1], "samples":timings.len(),
        "total_advance_seconds":total_advance_seconds,
        "simulated_myr_per_second": f64::from(completed) * config.integration.base_timestep_myr / total_advance_seconds,
        "final_diagnostics":last_diagnostics})
    );
    Ok(())
}
