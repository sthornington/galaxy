use std::{env, time::Instant};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::json;
use sim_core::{
    InitialConditions, Particle, ParticleComponent, SimulationConfig, Vec3, built_in_presets,
};
use sim_cuda::GpuBackend;

#[derive(Clone, Debug)]
struct DiagArgs {
    preset_id: String,
    steps: u32,
    batch: u32,
    relax_steps: u32,
    seed: u64,
    isolate_galaxy: Option<usize>,
    base_timestep_myr: Option<f64>,
    max_substeps: Option<u32>,
    analytic_ics: bool,
    collisionless: bool,
    newtonian: bool,
    json: bool,
    max_energy_drift: Option<f64>,
    max_radius_change: Option<f64>,
    max_height_change: Option<f64>,
    fail_on_timestep_limit: bool,
}

#[derive(Clone, Debug, Serialize)]
struct GalaxyMetrics {
    disk_r50_kpc: f64,
    disk_r90_kpc: f64,
    disk_rms_height_kpc: f64,
    disk_spin: f64,
    disk_mean_radial_velocity_kms: f64,
    disk_count: usize,
}

#[derive(Clone, Debug, Serialize)]
struct SystemMetrics {
    center_of_mass_kpc: Vec3,
    total_mass_msun: f64,
    total_momentum: Vec3,
    total_angular_momentum: Vec3,
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let mut preset = built_in_presets()
        .into_iter()
        .find(|preset| preset.id == args.preset_id)
        .with_context(|| format!("unknown preset `{}`", args.preset_id))?;
    if args.analytic_ics {
        for galaxy in &mut preset.config.galaxies {
            galaxy.equilibrium_snapshot = None;
        }
    }
    if args.collisionless {
        for galaxy in &mut preset.config.galaxies {
            galaxy.gas_particle_count = 0;
            galaxy.gas_mass_msun = 0.0;
            galaxy.equilibrium_snapshot = None;
        }
    }
    if args.newtonian {
        preset.config.relativity.enable_smbh_post_newtonian = false;
    }
    if args.max_energy_drift.is_some() {
        anyhow::ensure!(
            preset
                .config
                .galaxies
                .iter()
                .all(|g| g.gas_particle_count == 0),
            "a mechanical-energy conservation gate requires --collisionless (isothermal gas dissipates energy)"
        );
        anyhow::ensure!(
            !preset.config.relativity.enable_smbh_post_newtonian,
            "a Newtonian mechanical-energy conservation gate requires --newtonian (the diagnostic does not include PN energy terms)"
        );
    }

    let mut config = preset.config.clone();
    if let Some(base_timestep_myr) = args.base_timestep_myr {
        config.integration.base_timestep_myr = base_timestep_myr;
    }
    if let Some(max_substeps) = args.max_substeps {
        config.integration.max_substeps = max_substeps;
    }
    config
        .validate()
        .context("validate diagnostic configuration")?;
    let mut initial_conditions =
        InitialConditions::generate(&config, args.seed).context("generate ICs")?;
    if let Some(galaxy_index) = args.isolate_galaxy {
        let isolated = isolate_galaxy_state(&config, &initial_conditions, galaxy_index)
            .with_context(|| format!("isolate galaxy {galaxy_index}"))?;
        config = isolated.0;
        initial_conditions = isolated.1;
    }
    if args.relax_steps > 0 {
        initial_conditions =
            relax_initial_conditions(&config, initial_conditions, args.relax_steps)
                .context("relax ICs")?;
    }

    validate_particles(&initial_conditions.particles)?;
    let initial_metrics = compute_all_metrics(&initial_conditions.particles, &config);
    let initial_system = compute_system_metrics(&initial_conditions.particles);
    let mut backend = GpuBackend::new(&config, &initial_conditions).context("create backend")?;
    // Release the IC allocation before measuring the run's working set.
    drop(initial_conditions);
    let initial_diagnostics = backend
        .diagnostics()
        .context("measure true t=0 diagnostics")?;
    let baseline_energy =
        initial_diagnostics.kinetic_energy + initial_diagnostics.estimated_potential_energy;
    anyhow::ensure!(baseline_energy.is_finite(), "nonfinite initial energy");
    anyhow::ensure!(
        args.max_energy_drift.is_none() || baseline_energy.abs() > f64::MIN_POSITIVE,
        "relative energy drift is undefined for a zero-energy baseline"
    );
    if args.json {
        println!(
            "{}",
            json!({"kind":"configuration", "schema_version":1,
            "preset":args.preset_id, "seed":args.seed, "config":config,
            "crate_version":env!("CARGO_PKG_VERSION"), "relax_steps":args.relax_steps,
            "energy_reference":"synchronized kinetic + fresh softened gravitational potential at t=0",
            "energy_is_estimate":true})
        );
    }
    report_metrics(
        args.json,
        "initial",
        initial_diagnostics.sim_time_myr,
        0.0,
        baseline_energy,
        1.0,
        initial_diagnostics.total_momentum,
        &initial_system,
        &initial_metrics,
        &initial_metrics,
    );

    let mut completed = 0_u32;
    let mut maximum_energy_drift: f64 = 0.0;
    let mut step_times = Vec::new();
    while completed < args.steps {
        let run_steps = args.batch.min(args.steps - completed).max(1);
        let wall_start = Instant::now();
        backend.advance(run_steps).context("advance backend")?;
        let wall_seconds = wall_start.elapsed().as_secs_f64();
        // Diagnostic refresh and particle readback are intentionally outside
        // the solver throughput timer, and are never reused from a prior epoch.
        let diagnostics = backend.diagnostics().context("refresh diagnostics")?;
        if args.json {
            println!(
                "{}",
                json!({"kind":"timestep", "sim_time_myr":diagnostics.sim_time_myr,
                "required_substeps":diagnostics.required_substeps,
                "selected_substeps":diagnostics.selected_substeps,
                "timestep_limited_steps":diagnostics.timestep_limited_steps})
            );
        } else if diagnostics.required_substeps > diagnostics.selected_substeps {
            eprintln!(
                "accuracy warning: requested {} substeps, selected {}; {} capped base steps",
                diagnostics.required_substeps,
                diagnostics.selected_substeps,
                diagnostics.timestep_limited_steps
            );
        }
        anyhow::ensure!(
            !args.fail_on_timestep_limit || diagnostics.timestep_limited_steps == 0,
            "configured substep cap prevented satisfying the timestep accuracy criteria"
        );
        step_times.push(wall_seconds / f64::from(run_steps));
        let total_energy = diagnostics.kinetic_energy + diagnostics.estimated_potential_energy;
        anyhow::ensure!(
            total_energy.is_finite(),
            "nonfinite energy at step {completed}"
        );
        let energy_ratio = if baseline_energy.abs() > 0.0 {
            total_energy / baseline_energy
        } else {
            1.0
        };
        let particles = backend.download_particles().context("download particles")?;
        validate_particles(&particles)?;
        let metrics = compute_all_metrics(&particles, &config);
        let system = compute_system_metrics(&particles);
        report_metrics(
            args.json,
            &format!("step+{run_steps}"),
            diagnostics.sim_time_myr,
            wall_seconds,
            total_energy,
            energy_ratio,
            diagnostics.total_momentum,
            &system,
            &metrics,
            &initial_metrics,
        );
        completed += run_steps;
        let energy_drift = (energy_ratio - 1.0).abs();
        maximum_energy_drift = maximum_energy_drift.max(energy_drift);
        if let Some(limit) = args.max_energy_drift {
            anyhow::ensure!(
                energy_drift <= limit,
                "energy drift {energy_drift:.6} exceeds {limit:.6} at step {completed}"
            );
        }
        check_structure_limits(&metrics, &initial_metrics, &args)?;
    }
    step_times.sort_by(f64::total_cmp);
    let p50 = quantile(&step_times, 0.5);
    let p95 = quantile(&step_times, 0.95);
    if args.json {
        println!(
            "{}",
            json!({"kind":"summary", "completed_steps":completed,
            "max_abs_energy_drift":maximum_energy_drift,
            "seconds_per_step_p50":p50, "seconds_per_step_p95":p95,
            "timing_samples":step_times.len(), "timing_scope":"advance only; batch-average samples",
            "status":"passed"})
        );
    } else {
        println!(
            "completed_steps={completed} max_abs_energy_drift={maximum_energy_drift:.6} step_p50_ms={:.3} step_p95_ms={:.3} timing_samples={} (batch-average advance timings)",
            p50 * 1000.0,
            p95 * 1000.0,
            step_times.len()
        );
    }

    // Optional final-state dump for offline crowding/structure analysis:
    // 16 bytes per particle, little-endian f32 [x, y, z, component].
    if let Ok(path) = std::env::var("SOLVER_DIAG_DUMP") {
        let particles = backend.download_particles().context("download for dump")?;
        let mut buf = Vec::with_capacity(particles.len() * 16);
        for particle in &particles {
            buf.extend_from_slice(&(particle.position_kpc.x as f32).to_le_bytes());
            buf.extend_from_slice(&(particle.position_kpc.y as f32).to_le_bytes());
            buf.extend_from_slice(&(particle.position_kpc.z as f32).to_le_bytes());
            buf.extend_from_slice(&(particle.component as u32 as f32).to_le_bytes());
        }
        std::fs::write(&path, &buf).with_context(|| format!("write dump {path}"))?;
        eprintln!("dumped {} particles to {path}", particles.len());
    }

    Ok(())
}

fn parse_args() -> Result<DiagArgs> {
    let mut args = DiagArgs {
        preset_id: "major-merger-debug".to_string(),
        steps: 16,
        batch: 1,
        relax_steps: 0,
        seed: 42,
        isolate_galaxy: None,
        base_timestep_myr: None,
        max_substeps: None,
        analytic_ics: false,
        collisionless: false,
        newtonian: false,
        json: false,
        max_energy_drift: None,
        max_radius_change: None,
        max_height_change: None,
        fail_on_timestep_limit: false,
    };

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--preset" => args.preset_id = next_value(&mut it, "--preset")?,
            "--steps" => args.steps = next_value(&mut it, "--steps")?.parse()?,
            "--batch" => args.batch = next_value(&mut it, "--batch")?.parse()?,
            "--relax-steps" => args.relax_steps = next_value(&mut it, "--relax-steps")?.parse()?,
            "--seed" => args.seed = next_value(&mut it, "--seed")?.parse()?,
            "--base-timestep-myr" => {
                args.base_timestep_myr = Some(next_value(&mut it, "--base-timestep-myr")?.parse()?)
            }
            "--max-substeps" => {
                args.max_substeps = Some(next_value(&mut it, "--max-substeps")?.parse()?)
            }
            "--isolate-galaxy" => {
                args.isolate_galaxy = Some(next_value(&mut it, "--isolate-galaxy")?.parse()?)
            }
            "--no-relax" => args.relax_steps = 0,
            "--analytic-ics" => args.analytic_ics = true,
            "--collisionless" => args.collisionless = true,
            "--newtonian" => args.newtonian = true,
            "--json" => args.json = true,
            "--fail-on-timestep-limit" => args.fail_on_timestep_limit = true,
            "--max-energy-drift" => {
                args.max_energy_drift = Some(next_value(&mut it, "--max-energy-drift")?.parse()?)
            }
            "--max-radius-change" => {
                args.max_radius_change = Some(next_value(&mut it, "--max-radius-change")?.parse()?)
            }
            "--max-height-change" => {
                args.max_height_change = Some(next_value(&mut it, "--max-height-change")?.parse()?)
            }
            "--help" | "-h" => {
                println!(
                    "solver_diag [--preset ID] [--steps N] [--batch N] [--relax-steps N] [--seed N] [--base-timestep-myr DT] [--max-substeps N] [--isolate-galaxy INDEX] [--analytic-ics] [--collisionless] [--newtonian] [--json] [--fail-on-timestep-limit] [--max-energy-drift FRACTION] [--max-radius-change FRACTION] [--max-height-change FRACTION]\nNo relaxation by default. JSON emits one object per line. Gates compare every sampled epoch to true t=0; structure gates are for isolated galaxies, not mergers. Energy is the solver's potential estimate, not a direct-sum accuracy certificate."
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument `{other}`"),
        }
    }

    anyhow::ensure!(
        args.batch > 0 && args.steps > 0,
        "steps and batch must be positive"
    );
    for limit in [
        args.max_energy_drift,
        args.max_radius_change,
        args.max_height_change,
    ]
    .into_iter()
    .flatten()
    {
        anyhow::ensure!(
            limit.is_finite() && limit >= 0.0,
            "gate limits must be finite and nonnegative"
        );
    }
    Ok(args)
}

fn next_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    it.next()
        .with_context(|| format!("missing value for {flag}"))
}

fn relax_initial_conditions(
    config: &SimulationConfig,
    initial_conditions: InitialConditions,
    relaxation_steps: u32,
) -> Result<InitialConditions> {
    if relaxation_steps == 0 || config.galaxies.is_empty() {
        return Ok(initial_conditions);
    }

    let mut relaxed_particles = Vec::with_capacity(initial_conditions.particles.len());
    for (galaxy_index, galaxy) in config.galaxies.iter().enumerate() {
        let target_origin = Vec3::new(
            galaxy.position_kpc[0],
            galaxy.position_kpc[1],
            galaxy.position_kpc[2],
        );
        let target_velocity = Vec3::new(
            galaxy.velocity_kms[0],
            galaxy.velocity_kms[1],
            galaxy.velocity_kms[2],
        );

        let isolated_particles: Vec<Particle> = initial_conditions
            .particles
            .iter()
            .filter(|particle| particle.galaxy_index == galaxy_index as u32)
            .cloned()
            .map(|mut particle| {
                particle.position_kpc -= target_origin;
                particle.velocity_kms -= target_velocity;
                particle.galaxy_index = 0;
                particle
            })
            .collect();
        if isolated_particles.is_empty() {
            continue;
        }

        let isolated_mass = isolated_particles
            .iter()
            .map(|particle| particle.mass_msun)
            .sum::<f64>();
        let mut isolated_config = config.clone();
        isolated_config.name = format!("{}-diag-relax-{galaxy_index}", config.name);
        isolated_config.galaxies = vec![{
            let mut isolated = galaxy.clone();
            isolated.position_kpc = [0.0, 0.0, 0.0];
            isolated.velocity_kms = [0.0, 0.0, 0.0];
            isolated
        }];
        let isolated_ic = InitialConditions {
            seed: initial_conditions.seed
                ^ (galaxy_index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            particles: isolated_particles,
            total_mass_msun: isolated_mass,
        };
        let mut backend = GpuBackend::new(&isolated_config, &isolated_ic)
            .with_context(|| format!("create isolated backend for galaxy {galaxy_index}"))?;
        backend
            .advance(relaxation_steps)
            .with_context(|| format!("relax galaxy {galaxy_index}"))?;
        let mut particles = backend
            .download_particles()
            .with_context(|| format!("download relaxed galaxy {galaxy_index}"))?;
        // The isolated backend was fed particles re-tagged with galaxy_index 0,
        // so search the SMBH under that index, not the original one.
        recenter_particles(&mut particles, 0, target_origin, target_velocity);
        relaxed_particles.extend(particles.into_iter().map(|mut particle| {
            particle.galaxy_index = galaxy_index as u32;
            particle
        }));
    }

    let total_mass_msun = relaxed_particles
        .iter()
        .map(|particle| particle.mass_msun)
        .sum();
    Ok(InitialConditions {
        seed: initial_conditions.seed,
        particles: relaxed_particles,
        total_mass_msun,
    })
}

fn isolate_galaxy_state(
    config: &SimulationConfig,
    initial_conditions: &InitialConditions,
    galaxy_index: usize,
) -> Result<(SimulationConfig, InitialConditions)> {
    let galaxy = config
        .galaxies
        .get(galaxy_index)
        .with_context(|| format!("galaxy index {galaxy_index} out of range"))?
        .clone();
    let target_origin = Vec3::new(
        galaxy.position_kpc[0],
        galaxy.position_kpc[1],
        galaxy.position_kpc[2],
    );
    let target_velocity = Vec3::new(
        galaxy.velocity_kms[0],
        galaxy.velocity_kms[1],
        galaxy.velocity_kms[2],
    );

    let mut particles: Vec<Particle> = initial_conditions
        .particles
        .iter()
        .filter(|particle| particle.galaxy_index == galaxy_index as u32)
        .cloned()
        .collect();
    if particles.is_empty() {
        bail!("galaxy {galaxy_index} has no particles");
    }
    for particle in &mut particles {
        particle.position_kpc -= target_origin;
        particle.velocity_kms -= target_velocity;
        particle.galaxy_index = 0;
    }

    let total_mass_msun = particles
        .iter()
        .map(|particle| particle.mass_msun)
        .sum::<f64>();
    let mut isolated_config = config.clone();
    isolated_config.name = format!("{}-isolated-{galaxy_index}", config.name);
    isolated_config.output_directory =
        format!("{}/isolated-{galaxy_index}", config.output_directory);
    isolated_config.initial_separation_kpc = 0.0;
    isolated_config.initial_relative_velocity_kms = 0.0;
    isolated_config.galaxies = vec![{
        let mut isolated = galaxy;
        isolated.position_kpc = [0.0, 0.0, 0.0];
        isolated.velocity_kms = [0.0, 0.0, 0.0];
        isolated
    }];

    Ok((
        isolated_config,
        InitialConditions {
            seed: initial_conditions.seed,
            particles,
            total_mass_msun,
        },
    ))
}

fn recenter_particles(
    particles: &mut [Particle],
    galaxy_index: u32,
    origin: Vec3,
    bulk_velocity: Vec3,
) {
    if particles.is_empty() {
        return;
    }

    let mut total_mass = 0.0;
    let mut center_of_mass = Vec3::ZERO;
    let mut center_velocity = Vec3::ZERO;
    let is_smbh =
        |p: &Particle| p.galaxy_index == galaxy_index && p.component == ParticleComponent::Smbh;
    for particle in particles.iter().filter(|p| !is_smbh(p)) {
        total_mass += particle.mass_msun;
        center_of_mass += particle.position_kpc * particle.mass_msun;
        center_velocity += particle.velocity_kms * particle.mass_msun;
    }
    if total_mass > 0.0 {
        center_of_mass = center_of_mass / total_mass;
        center_velocity = center_velocity / total_mass;
    }

    let position_shift = origin - center_of_mass;
    let velocity_shift = bulk_velocity - center_velocity;
    for particle in particles.iter_mut() {
        if is_smbh(particle) {
            particle.position_kpc = origin;
            particle.velocity_kms = bulk_velocity;
        } else {
            particle.position_kpc += position_shift;
            particle.velocity_kms += velocity_shift;
        }
    }
}

fn compute_all_metrics(particles: &[Particle], config: &SimulationConfig) -> Vec<GalaxyMetrics> {
    config
        .galaxies
        .iter()
        .enumerate()
        .map(|(galaxy_index, _)| compute_galaxy_metrics(particles, galaxy_index as u32))
        .collect()
}

fn compute_galaxy_metrics(particles: &[Particle], galaxy_index: u32) -> GalaxyMetrics {
    let mut center = Vec3::ZERO;
    let mut bulk_velocity = Vec3::ZERO;
    if let Some(smbh) = particles.iter().find(|particle| {
        particle.galaxy_index == galaxy_index
            && matches!(particle.component, ParticleComponent::Smbh)
    }) {
        center = smbh.position_kpc;
        bulk_velocity = smbh.velocity_kms;
    }

    let mut tracer_particles: Vec<&Particle> = particles
        .iter()
        .filter(|particle| {
            particle.galaxy_index == galaxy_index
                && matches!(particle.component, ParticleComponent::Disk)
        })
        .collect();
    if tracer_particles.is_empty() {
        tracer_particles = particles
            .iter()
            .filter(|particle| {
                particle.galaxy_index == galaxy_index
                    && !matches!(
                        particle.component,
                        ParticleComponent::Halo | ParticleComponent::Smbh
                    )
            })
            .collect();
    }
    if tracer_particles.is_empty() {
        return GalaxyMetrics {
            disk_r50_kpc: 0.0,
            disk_r90_kpc: 0.0,
            disk_rms_height_kpc: 0.0,
            disk_spin: 0.0,
            disk_mean_radial_velocity_kms: 0.0,
            disk_count: 0,
        };
    }

    let total_angular_momentum = tracer_particles.iter().fold(Vec3::ZERO, |accum, particle| {
        let r = particle.position_kpc - center;
        let v = particle.velocity_kms - bulk_velocity;
        accum
            + Vec3::new(
                r.y * v.z - r.z * v.y,
                r.z * v.x - r.x * v.z,
                r.x * v.y - r.y * v.x,
            ) * particle.mass_msun
    });
    let disk_normal = total_angular_momentum.normalized();
    let spin = total_angular_momentum.length();

    let mut cylindrical_radii = Vec::with_capacity(tracer_particles.len());
    let mut height_sq_sum = 0.0;
    let mut radial_velocity_sum = 0.0;
    for particle in &tracer_particles {
        let r = particle.position_kpc - center;
        let v = particle.velocity_kms - bulk_velocity;
        let height = r.dot(disk_normal);
        let in_plane = r - disk_normal * height;
        let cylindrical_radius = in_plane.length();
        cylindrical_radii.push(cylindrical_radius);
        height_sq_sum += height * height;
        if cylindrical_radius > 1.0e-6 {
            radial_velocity_sum += in_plane.dot(v) / cylindrical_radius;
        }
    }
    cylindrical_radii.sort_by(f64::total_cmp);

    GalaxyMetrics {
        disk_r50_kpc: quantile(&cylindrical_radii, 0.5),
        disk_r90_kpc: quantile(&cylindrical_radii, 0.9),
        disk_rms_height_kpc: (height_sq_sum / tracer_particles.len() as f64).sqrt(),
        disk_spin: spin,
        disk_mean_radial_velocity_kms: radial_velocity_sum / tracer_particles.len() as f64,
        disk_count: tracer_particles.len(),
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[index]
}

fn compute_system_metrics(particles: &[Particle]) -> SystemMetrics {
    let mut total_mass = 0.0;
    let mut weighted_position = Vec3::ZERO;
    let mut total_momentum = Vec3::ZERO;
    let mut total_angular_momentum = Vec3::ZERO;
    for particle in particles {
        total_mass += particle.mass_msun;
        weighted_position += particle.position_kpc * particle.mass_msun;
        total_momentum += particle.velocity_kms * particle.mass_msun;
        total_angular_momentum +=
            particle.position_kpc.cross(particle.velocity_kms) * particle.mass_msun;
    }
    let center_of_mass_kpc = if total_mass > 0.0 {
        weighted_position / total_mass
    } else {
        Vec3::ZERO
    };
    SystemMetrics {
        center_of_mass_kpc,
        total_mass_msun: total_mass,
        total_momentum,
        total_angular_momentum,
    }
}

fn validate_particles(particles: &[Particle]) -> Result<()> {
    for (index, p) in particles.iter().enumerate() {
        anyhow::ensure!(
            [
                p.position_kpc.x,
                p.position_kpc.y,
                p.position_kpc.z,
                p.velocity_kms.x,
                p.velocity_kms.y,
                p.velocity_kms.z,
                p.mass_msun,
                p.softening_kpc,
            ]
            .into_iter()
            .all(f64::is_finite)
                && p.mass_msun >= 0.0
                && p.softening_kpc > 0.0,
            "nonfinite or invalid particle {index}"
        );
    }
    Ok(())
}

fn fractional_change(current: f64, initial: f64) -> f64 {
    if initial.abs() <= 1.0e-12 {
        if current.abs() <= 1.0e-12 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (current / initial - 1.0).abs()
    }
}

fn check_structure_limits(
    metrics: &[GalaxyMetrics],
    baseline: &[GalaxyMetrics],
    args: &DiagArgs,
) -> Result<()> {
    for (galaxy, (current, initial)) in metrics.iter().zip(baseline).enumerate() {
        if initial.disk_count == 0 {
            continue;
        }
        if let Some(limit) = args.max_radius_change {
            let change = fractional_change(current.disk_r50_kpc, initial.disk_r50_kpc).max(
                fractional_change(current.disk_r90_kpc, initial.disk_r90_kpc),
            );
            anyhow::ensure!(
                change <= limit,
                "galaxy {galaxy} disk radius change {change:.6} exceeds {limit:.6}"
            );
        }
        if let Some(limit) = args.max_height_change {
            let change =
                fractional_change(current.disk_rms_height_kpc, initial.disk_rms_height_kpc);
            anyhow::ensure!(
                change <= limit,
                "galaxy {galaxy} disk height change {change:.6} exceeds {limit:.6}"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn report_metrics(
    json_output: bool,
    label: &str,
    sim_time_myr: f64,
    wall_seconds: f64,
    total_energy: f64,
    energy_ratio: f64,
    total_momentum: Vec3,
    system: &SystemMetrics,
    metrics: &[GalaxyMetrics],
    baseline: &[GalaxyMetrics],
) {
    let momentum_mag = total_momentum.length();
    if json_output {
        println!(
            "{}",
            json!({"kind":"epoch", "label":label,
            "sim_time_myr":sim_time_myr, "advance_wall_seconds":wall_seconds,
            "estimated_total_energy":total_energy, "energy_ratio_to_t0":energy_ratio,
            "system":system, "galaxies":metrics})
        );
        return;
    }
    println!(
        "label={label} sim_time_myr={sim_time_myr:.3} wall_s={wall_seconds:.3} total_energy={total_energy:.6e} total_energy_ratio={energy_ratio:.6} momentum_mag={momentum_mag:.6e} com=({:.4},{:.4},{:.4})",
        system.center_of_mass_kpc.x, system.center_of_mass_kpc.y, system.center_of_mass_kpc.z,
    );
    for (index, (current, initial)) in metrics.iter().zip(baseline.iter()).enumerate() {
        let r50_ratio = current.disk_r50_kpc / initial.disk_r50_kpc.max(1.0e-6);
        let r90_ratio = current.disk_r90_kpc / initial.disk_r90_kpc.max(1.0e-6);
        let z_ratio = current.disk_rms_height_kpc / initial.disk_rms_height_kpc.max(1.0e-6);
        let spin_ratio = current.disk_spin / initial.disk_spin.max(1.0e-6);
        println!(
            " galaxy={index} disk_count={} r50_kpc={:.3} r50_ratio={:.3} r90_kpc={:.3} r90_ratio={:.3} z_rms_kpc={:.3} z_ratio={:.3} spin_ratio={:.3} mean_vr_kms={:.3}",
            current.disk_count,
            current.disk_r50_kpc,
            r50_ratio,
            current.disk_r90_kpc,
            r90_ratio,
            current.disk_rms_height_kpc,
            z_ratio,
            spin_ratio,
            current.disk_mean_radial_velocity_kms
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn particle() -> Particle {
        Particle {
            galaxy_index: 0,
            component: ParticleComponent::Disk,
            position_kpc: Vec3::new(2.0, 0.0, 0.0),
            velocity_kms: Vec3::new(0.0, 3.0, 0.0),
            mass_msun: 5.0,
            softening_kpc: 0.1,
            color_rgba: [1.0; 4],
        }
    }

    #[test]
    fn physical_metrics_use_mass_weighted_momentum_and_spin() {
        let metrics = compute_system_metrics(&[particle()]);
        assert_eq!(metrics.total_mass_msun, 5.0);
        assert_eq!(metrics.total_momentum, Vec3::new(0.0, 15.0, 0.0));
        assert_eq!(metrics.total_angular_momentum, Vec3::new(0.0, 0.0, 30.0));
        assert_eq!(metrics.center_of_mass_kpc, Vec3::new(2.0, 0.0, 0.0));
    }

    #[test]
    fn invalid_states_fail_before_sorting_or_json_serialization() {
        let mut p = particle();
        assert!(validate_particles(&[p.clone()]).is_ok());
        p.position_kpc.x = f64::NAN;
        assert!(validate_particles(&[p]).is_err());
        assert_eq!(fractional_change(0.0, 0.0), 0.0);
        assert!(fractional_change(1.0, 0.0).is_infinite());
        assert!((fractional_change(1.2, 1.0) - 0.2).abs() < 1.0e-12);
    }
}
