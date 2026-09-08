//! Force-accuracy harness: zeroes all velocities, advances one tiny KDK step so
//! the measured velocity change is proportional to the acceleration, and
//! compares the solver's accelerations against a brute-force direct sum on a
//! component-stratified sample, with stable identities through reordering.

use anyhow::{Context, Result};
use serde_json::json;
use sim_core::{InitialConditions, Particle, Vec3, built_in_presets};
use sim_cuda::GpuBackend;

/// Minimal splitmix64 so the sample selection is reproducible without pulling
/// a rand dependency into this crate.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_index(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z % bound as u64) as usize
    }
}

const KPC_PER_KM_PER_MYR: f64 = 0.001022712165045695;

fn main() -> Result<()> {
    let mut preset_id = "major-merger-debug".to_string();
    let mut sample_count = 256_usize;
    let mut json_output = false;
    let mut random_sampling = false;
    let mut reference_settings = false;
    let mut opening_angle = None;
    let mut mesh = None;
    let mut max_p99: Option<f64> = None;
    let mut max_error: Option<f64> = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--preset" => preset_id = it.next().context("missing --preset value")?,
            "--samples" => sample_count = it.next().context("missing --samples value")?.parse()?,
            "--json" => json_output = true,
            "--random-sampling" => random_sampling = true,
            "--reference-settings" => reference_settings = true,
            "--opening-angle" => {
                opening_angle = Some(it.next().context("missing opening angle")?.parse::<f64>()?)
            }
            "--mesh" => {
                mesh = Some(
                    it.next()
                        .context("missing mesh resolution")?
                        .parse::<u32>()?,
                )
            }
            "--max-p99" => max_p99 = Some(it.next().context("missing p99 tolerance")?.parse()?),
            "--max-error" => {
                max_error = Some(it.next().context("missing maximum tolerance")?.parse()?)
            }
            "--help" | "-h" => {
                println!(
                    "force_check [--preset ID] [--samples N] [--json] [--random-sampling] [--reference-settings] [--opening-angle THETA] [--mesh N] [--max-p99 ERROR] [--max-error ERROR]\nErrors are fractions. Defaults exercise production reordering/PM settings. Explicit tolerances fail the command when exceeded."
                );
                return Ok(());
            }
            other => anyhow::bail!("unknown argument `{other}`"),
        }
    }
    anyhow::ensure!(sample_count > 0, "sample count must be positive");
    for tolerance in [max_p99, max_error].into_iter().flatten() {
        anyhow::ensure!(
            tolerance.is_finite() && tolerance >= 0.0,
            "tolerances must be finite and nonnegative"
        );
    }

    let mut preset = built_in_presets()
        .into_iter()
        .find(|preset| preset.id == preset_id)
        .with_context(|| format!("unknown preset `{preset_id}`"))?;
    // Analytic ICs only: this measures force accuracy, not equilibrium quality.
    for galaxy in &mut preset.config.galaxies {
        // Pure gravity validation: hydro forces on gas would show up as
        // "errors" against the brute-force gravitational reference.
        galaxy.gas_particle_count = 0;
        galaxy.gas_mass_msun = 0.0;
        galaxy.equilibrium_snapshot = None;
    }

    if let Some(angle) = opening_angle {
        preset.config.gravity.opening_angle = angle;
    }
    if let Some(n) = mesh {
        preset.config.gravity.mesh_resolution = [n; 3];
    }
    if reference_settings {
        // No threads or CUDA state have been initialized by this process yet.
        unsafe {
            std::env::set_var("SIM_CUDA_DISABLE_REORDER", "1");
            std::env::set_var("SIM_CUDA_PM_SUBSTEP_INTERVAL", "1");
        }
    }

    let mut initial_conditions = InitialConditions::generate(&preset.config, 7)?;
    for (id, particle) in initial_conditions.particles.iter_mut().enumerate() {
        particle.velocity_kms = Vec3::ZERO;
        // Exact integer halves in force-independent color slots retain identity
        // through native compaction without altering the production ABI.
        particle.color_rgba[0] = (id & 0xffff) as f32;
        particle.color_rgba[1] = (id >> 16) as f32;
    }
    let particles = initial_conditions.particles.clone();
    let mut short_min = [f64::INFINITY; 3];
    let mut short_max = [f64::NEG_INFINITY; 3];
    for p in particles.iter().filter(|p| p.component as u32 != 0) {
        for (axis, value) in [p.position_kpc.x, p.position_kpc.y, p.position_kpc.z]
            .into_iter()
            .enumerate()
        {
            short_min[axis] = short_min[axis].min(value);
            short_max[axis] = short_max[axis].max(value);
        }
    }

    let dt_myr = 1.0e-4;
    let mut config = preset.config.clone();
    config.integration.base_timestep_myr = dt_myr;
    config.integration.max_substeps = 1;
    // 1PN needs velocities; irrelevant here.
    config.relativity.enable_smbh_post_newtonian = false;

    let mut backend = GpuBackend::new(&config, &initial_conditions)?;
    backend.step(1)?;
    let mut kicked = backend.download_particles()?;
    let identity = |p: &Particle| p.color_rgba[0] as usize | ((p.color_rgba[1] as usize) << 16);
    kicked.sort_by_key(identity);
    anyhow::ensure!(kicked.len() == particles.len());
    anyhow::ensure!(
        kicked.iter().enumerate().all(|(i, p)| identity(p) == i),
        "particle identity changed during reordering"
    );

    let grav = config.gravity.grav_const_kpc_kms2_per_msun;
    let mut rng = SplitMix64(99);
    let mut ratios = Vec::new();
    let mut records = Vec::new();
    let mut groups: Vec<Vec<usize>> = (0..=5)
        .map(|component| {
            particles
                .iter()
                .enumerate()
                .filter_map(|(i, p)| ((p.component as u32) == component).then_some(i))
                .collect()
        })
        .filter(|group: &Vec<usize>| !group.is_empty())
        .collect();
    anyhow::ensure!(
        random_sampling || sample_count <= particles.len(),
        "unique stratified samples exceed particle count"
    );
    let mut group_cursor = 0;
    if !json_output {
        println!("component ratio_along |a_solver| |a_direct| rel_err radius_kpc");
    }
    for _ in 0..sample_count {
        let target_index = if random_sampling {
            rng.next_index(particles.len())
        } else {
            // Include rare components without counting the same two SMBHs
            // dozens of times in percentiles. Once a group is exhausted, its
            // quota is redistributed among components with unsampled members.
            while groups[group_cursor % groups.len()].is_empty() {
                group_cursor += 1;
            }
            let group_index = group_cursor % groups.len();
            group_cursor += 1;
            let group = &mut groups[group_index];
            let slot = rng.next_index(group.len());
            group.swap_remove(slot)
        };
        let target = &particles[target_index];
        let mut direct = Vec3::ZERO;
        let mut nearest_source = f64::INFINITY;
        let mut nearest_force = Vec3::ZERO;
        let mut nearby_sources = 0;
        for (source_index, source) in particles.iter().enumerate() {
            if source_index == target_index {
                continue;
            }
            let delta = source.position_kpc - target.position_kpc;
            if source.mass_msun > 0.0 {
                nearby_sources += usize::from(delta.length_squared() < 1.0);
            }
            let softening = target.softening_kpc.max(source.softening_kpc);
            let r2 = delta.length_squared() + softening * softening;
            let inv_r = 1.0 / r2.sqrt();
            let pair_force = delta * (grav * source.mass_msun * inv_r * inv_r * inv_r);
            direct += pair_force;
            if source.mass_msun > 0.0 && delta.length() < nearest_source {
                nearest_source = delta.length();
                nearest_force = pair_force;
            }
        }

        // One base step = two half-kicks of dt/2 around a drift; with zero
        // initial velocities the drift is negligible, so dv = a * dt.
        let solver = (kicked[target_index].velocity_kms - target.velocity_kms)
            / (dt_myr * KPC_PER_KM_PER_MYR);

        let direct_mag = direct.length().max(1.0e-12);
        let solver_mag = solver.length();
        let rel_err = (solver - direct).length() / direct_mag;
        anyhow::ensure!(
            rel_err.is_finite(),
            "nonfinite force at particle {target_index}"
        );
        let along = solver.dot(direct) / (direct_mag * direct_mag);
        let radius = radius_from_galaxy(target, &config);
        let inside_short_box = [
            target.position_kpc.x,
            target.position_kpc.y,
            target.position_kpc.z,
        ]
        .into_iter()
        .enumerate()
        .all(|(axis, value)| {
            let center = 0.5 * (short_min[axis] + short_max[axis]);
            let half_length = 0.5 * (1.15 * (short_max[axis] - short_min[axis]).max(1.0)).max(8.0);
            (value - center).abs() < half_length
        });
        ratios.push(rel_err);
        records.push(
            json!({"particle_id": target_index, "component": format!("{:?}", target.component),
            "galaxy_index": target.galaxy_index, "relative_error": rel_err, "ratio_along": along,
            "radius_kpc": radius, "softening_kpc": target.softening_kpc,
            "position_kpc": [target.position_kpc.x, target.position_kpc.y, target.position_kpc.z],
            "nearest_source_kpc": nearest_source, "sources_within_1_kpc": nearby_sources,
            "inside_baryon_short_box": inside_short_box,
            "nearest_source_acceleration": [nearest_force.x, nearest_force.y, nearest_force.z],
            "solver_acceleration": [solver.x, solver.y, solver.z],
            "direct_acceleration": [direct.x, direct.y, direct.z]}),
        );
        if !json_output {
            println!(
                "{:?} {:.4} {:.4e} {:.4e} {:.4} {:.2}",
                target.component, along, solver_mag, direct_mag, rel_err, radius
            );
        }
    }

    ratios.sort_by(f64::total_cmp);
    let quantile = |q: f64| ratios[((ratios.len() - 1) as f64 * q) as usize];
    if json_output {
        let component_errors: Vec<_> = (0..=5)
            .filter_map(|component| {
                let component_name = match component {
                    0 => "Halo",
                    1 => "Disk",
                    2 => "Bulge",
                    3 => "Smbh",
                    4 => "Gas",
                    _ => "YoungStar",
                };
                let mut errors: Vec<f64> = records
                    .iter()
                    .filter(|record| record["component"] == component_name)
                    .map(|record| record["relative_error"].as_f64().unwrap())
                    .collect();
                if errors.is_empty() {
                    return None;
                }
                errors.sort_by(f64::total_cmp);
                Some(json!({"component": component_name, "count": errors.len(),
                "p99": errors[((errors.len() - 1) as f64 * 0.99) as usize], "max": errors.last()}))
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"schema_version": 1,
            "preset": preset_id, "seed": 7, "particle_count": particles.len(),
            "sampling": if random_sampling { "random_with_replacement" } else { "component_stratified_without_replacement" },
            "sample_seed": 99, "config": config,
            "reference_settings": reference_settings,
            "short_range_baryons_only": std::env::var("SIM_CUDA_SHORT_RANGE_BARYONS_ONLY").unwrap_or_else(|_| "0".into()),
            "short_range_target_baryons_only": std::env::var("SIM_CUDA_SHORT_RANGE_TARGET_BARYONS_ONLY").unwrap_or_else(|_| "0".into()),
            "opening_angle": config.gravity.opening_angle, "mesh_resolution": config.gravity.mesh_resolution,
            "disable_reorder": std::env::var("SIM_CUDA_DISABLE_REORDER").unwrap_or_else(|_| "0".into()),
            "scalar_tree": std::env::var("SIM_CUDA_SCALAR_TREE").unwrap_or_else(|_| "0".into()),
            "pm_substep_interval": std::env::var("SIM_CUDA_PM_SUBSTEP_INTERVAL").unwrap_or_else(|_| "2".into()),
            "p50": quantile(0.5), "p90": quantile(0.9), "p99": quantile(0.99), "max": quantile(1.0),
            "thresholds": {"p99": max_p99, "max": max_error}, "component_errors": component_errors, "samples": records}))?
        );
    } else {
        println!(
            "\nrel force error: p50={:.4} p90={:.4} p99={:.4} max={:.4}",
            quantile(0.5),
            quantile(0.9),
            quantile(0.99),
            quantile(1.0)
        );
    }
    if let Some(limit) = max_p99 {
        anyhow::ensure!(
            quantile(0.99) <= limit,
            "p99 {} exceeds {limit}",
            quantile(0.99)
        );
    }
    if let Some(limit) = max_error {
        anyhow::ensure!(
            quantile(1.0) <= limit,
            "max error {} exceeds {limit}",
            quantile(1.0)
        );
    }
    Ok(())
}

fn radius_from_galaxy(particle: &Particle, config: &sim_core::SimulationConfig) -> f64 {
    let galaxy = &config.galaxies[particle.galaxy_index as usize];
    let origin = Vec3::new(
        galaxy.position_kpc[0],
        galaxy.position_kpc[1],
        galaxy.position_kpc[2],
    );
    (particle.position_kpc - origin).length()
}
