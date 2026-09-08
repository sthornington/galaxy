use rand::{Rng, SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    GalaxyInitialProfile, GravityConfig, SimulationConfig, Vec3, load_particle_snapshot,
    math::GRAV_CONST_KPC_KMS2_PER_MSUN,
};

const NFW_CONCENTRATION: f64 = 12.0;
const TOOMRE_Q_TARGET: f64 = 1.0;
const EQUILIBRIUM_SAMPLES: usize = 384;
const DISK_TRUNCATION_SCALE_RADII: f64 = 5.5;
const DISK_SIGMA_R_MAX_VC_FRACTION: f64 = 0.36;
const DISK_SIGMA_Z_MAX_VC_FRACTION: f64 = 0.17;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParticleComponent {
    Halo,
    Disk,
    Bulge,
    Smbh,
    Gas,
    /// Stars formed from collapsing gas during the run (wire id 5); they
    /// carry a birth time on the GPU and render with a fading birth flash.
    YoungStar,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Particle {
    pub galaxy_index: u32,
    pub component: ParticleComponent,
    pub position_kpc: Vec3,
    pub velocity_kms: Vec3,
    pub mass_msun: f64,
    pub softening_kpc: f64,
    pub color_rgba: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitialConditions {
    pub seed: u64,
    pub particles: Vec<Particle>,
    pub total_mass_msun: f64,
}

#[derive(Debug, Error)]
pub enum InitialConditionError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("snapshot load failed: {0}")]
    SnapshotLoad(String),
}

#[derive(Debug, Clone, Copy)]
struct GalaxyPotential {
    halo_mass_msun: f64,
    halo_scale_radius_kpc: f64,
    disk_mass_msun: f64,
    disk_scale_radius_kpc: f64,
    disk_scale_height_kpc: f64,
    gas_mass_msun: f64,
    gas_scale_radius_kpc: f64,
    gas_scale_height_kpc: f64,
    bulge_mass_msun: f64,
    bulge_scale_radius_kpc: f64,
    smbh_mass_msun: f64,
}

#[derive(Debug, Clone, Copy)]
struct PotentialSoftening {
    halo_kpc: f64,
    disk_kpc: f64,
    bulge_kpc: f64,
    smbh_kpc: f64,
}

struct EquilibriumTable {
    radii_kpc: Vec<f64>,
    halo_sigma_sq: Vec<f64>,
    bulge_sigma_sq: Vec<f64>,
    disk_sigma_r_sq: Vec<f64>,
    disk_sigma_phi_sq: Vec<f64>,
    disk_sigma_z_sq: Vec<f64>,
    disk_streaming_speed_sq: Vec<f64>,
    gas_streaming_speed_sq: Vec<f64>,
}

impl InitialConditions {
    pub fn generate(config: &SimulationConfig, seed: u64) -> Result<Self, InitialConditionError> {
        let count = config
            .validate()
            .map_err(|error| InitialConditionError::InvalidConfig(error.to_string()))?;
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut particles = Vec::with_capacity(count as usize);
        let mut total_mass_msun = 0.0;

        for (galaxy_index, galaxy) in config.galaxies.iter().enumerate() {
            let galaxy_particles = if let Some(snapshot_path) = &galaxy.equilibrium_snapshot {
                load_galaxy_from_snapshot(config, galaxy_index as u32, snapshot_path)?
            } else {
                generate_analytic_galaxy(config, galaxy_index as u32, galaxy, &mut rng)?
            };
            if particles.len() + galaxy_particles.len() > crate::config::MAX_PARTICLES as usize {
                return Err(InitialConditionError::InvalidConfig(
                    "loaded particles exceed the simulation limit".to_string(),
                ));
            }
            total_mass_msun += galaxy_particles
                .iter()
                .map(|particle| particle.mass_msun)
                .sum::<f64>();
            particles.extend(galaxy_particles);
        }

        Ok(Self {
            seed,
            particles,
            total_mass_msun,
        })
    }
}

pub fn generate_analytic_galaxy(
    config: &SimulationConfig,
    galaxy_index: u32,
    galaxy: &crate::GalaxyConfig,
    rng: &mut SmallRng,
) -> Result<Vec<Particle>, InitialConditionError> {
    let origin = Vec3::new(
        galaxy.position_kpc[0],
        galaxy.position_kpc[1],
        galaxy.position_kpc[2],
    );
    let bulk_velocity = Vec3::new(
        galaxy.velocity_kms[0],
        galaxy.velocity_kms[1],
        galaxy.velocity_kms[2],
    );

    if let GalaxyInitialProfile::UniformSphere {
        radius_kpc,
        velocity_dispersion_kms,
        edge_rotation_speed_kms,
    } = galaxy.initial_profile
    {
        return generate_uniform_sphere_galaxy(
            config,
            galaxy_index,
            galaxy,
            rng,
            origin,
            bulk_velocity,
            radius_kpc,
            velocity_dispersion_kms,
            edge_rotation_speed_kms,
        );
    }

    // The equilibrium tables below bake in the shared G; a config that overrides
    // gravity.grav_const would silently get ICs equilibrated for the wrong force law.
    let configured_g = config.gravity.grav_const_kpc_kms2_per_msun;
    if (configured_g - GRAV_CONST_KPC_KMS2_PER_MSUN).abs() > GRAV_CONST_KPC_KMS2_PER_MSUN * 1.0e-3 {
        return Err(InitialConditionError::InvalidConfig(format!(
            "analytic initial conditions assume G = {GRAV_CONST_KPC_KMS2_PER_MSUN:e} \
             kpc (km/s)^2/Msun but the config requests {configured_g:e}"
        )));
    }

    let rotation = rotation_from_euler_deg(galaxy.disk_tilt_deg);
    let potential = GalaxyPotential {
        halo_mass_msun: galaxy.halo_mass_msun,
        halo_scale_radius_kpc: galaxy.halo_scale_radius_kpc,
        disk_mass_msun: galaxy.disk_mass_msun,
        disk_scale_radius_kpc: galaxy.disk_scale_radius_kpc,
        disk_scale_height_kpc: galaxy.disk_scale_height_kpc,
        gas_mass_msun: galaxy.gas_mass_msun,
        gas_scale_radius_kpc: galaxy.gas_scale_radius(),
        gas_scale_height_kpc: galaxy.gas_scale_height(),
        bulge_mass_msun: galaxy.bulge_mass_msun,
        bulge_scale_radius_kpc: galaxy.bulge_scale_radius_kpc,
        smbh_mass_msun: galaxy.smbh.mass_msun,
    };
    let equilibrium = build_equilibrium_table(galaxy, &config.gravity, &config.gas, potential);
    let mut particles = Vec::with_capacity(galaxy.particle_count() as usize);

    extend_nfw_halo(
        &mut particles,
        rng,
        galaxy_index,
        galaxy.halo_particle_count,
        galaxy.halo_mass_msun,
        galaxy.halo_scale_radius_kpc,
        config.gravity.halo_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        &equilibrium,
    )?;

    extend_exponential_disk(
        &mut particles,
        rng,
        galaxy_index,
        ParticleComponent::Disk,
        galaxy.disk_particle_count,
        galaxy.disk_mass_msun,
        galaxy.disk_scale_radius_kpc,
        galaxy.disk_scale_height_kpc,
        config.gravity.disk_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        rotation,
        &equilibrium,
    )?;

    extend_hernquist_bulge(
        &mut particles,
        rng,
        galaxy_index,
        galaxy.bulge_particle_count,
        galaxy.bulge_mass_msun,
        galaxy.bulge_scale_radius_kpc,
        config.gravity.bulge_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        &equilibrium,
    )?;

    if galaxy.gas_particle_count > 0 {
        // The pressure force supplies gas support; random stellar Jeans
        // velocities would count that support twice and heat the disk.
        let gas_scale_radius_kpc = galaxy.gas_scale_radius();
        let gas_scale_height_kpc = galaxy.gas_scale_height();
        extend_exponential_disk(
            &mut particles,
            rng,
            galaxy_index,
            ParticleComponent::Gas,
            galaxy.gas_particle_count,
            galaxy.gas_mass_msun,
            gas_scale_radius_kpc,
            gas_scale_height_kpc,
            config.gravity.disk_softening_kpc,
            galaxy.color_rgba,
            origin,
            bulk_velocity,
            rotation,
            &equilibrium,
        )?;
    }

    particles.push(Particle {
        galaxy_index,
        component: ParticleComponent::Smbh,
        position_kpc: origin,
        velocity_kms: bulk_velocity,
        mass_msun: galaxy.smbh.mass_msun,
        softening_kpc: galaxy.smbh.softening_kpc,
        color_rgba: [1.0, 1.0, 1.0, 1.0],
    });

    recenter_galaxy(&mut particles, origin, bulk_velocity, galaxy_index);
    Ok(particles)
}

#[allow(clippy::too_many_arguments)]
fn generate_uniform_sphere_galaxy(
    config: &SimulationConfig,
    galaxy_index: u32,
    galaxy: &crate::GalaxyConfig,
    rng: &mut SmallRng,
    origin: Vec3,
    bulk_velocity: Vec3,
    radius_kpc: f64,
    velocity_dispersion_kms: f64,
    edge_rotation_speed_kms: f64,
) -> Result<Vec<Particle>, InitialConditionError> {
    if !radius_kpc.is_finite() || radius_kpc <= 0.0 {
        return Err(InitialConditionError::InvalidConfig(
            "uniform sphere radius must be positive".to_string(),
        ));
    }
    if edge_rotation_speed_kms < 0.0 {
        return Err(InitialConditionError::InvalidConfig(
            "uniform sphere edge rotation speed must be non-negative".to_string(),
        ));
    }

    let mut particles = Vec::new();
    extend_uniform_sphere_component(
        &mut particles,
        rng,
        galaxy_index,
        ParticleComponent::Halo,
        galaxy.halo_particle_count,
        galaxy.halo_mass_msun,
        radius_kpc,
        config.gravity.halo_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        velocity_dispersion_kms,
        edge_rotation_speed_kms,
    )?;
    extend_uniform_sphere_component(
        &mut particles,
        rng,
        galaxy_index,
        ParticleComponent::Disk,
        galaxy.disk_particle_count,
        galaxy.disk_mass_msun,
        radius_kpc,
        config.gravity.disk_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        velocity_dispersion_kms,
        edge_rotation_speed_kms,
    )?;
    extend_uniform_sphere_component(
        &mut particles,
        rng,
        galaxy_index,
        ParticleComponent::Bulge,
        galaxy.bulge_particle_count,
        galaxy.bulge_mass_msun,
        radius_kpc,
        config.gravity.bulge_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        velocity_dispersion_kms,
        edge_rotation_speed_kms,
    )?;

    extend_uniform_sphere_component(
        &mut particles,
        rng,
        galaxy_index,
        ParticleComponent::Gas,
        galaxy.gas_particle_count,
        galaxy.gas_mass_msun,
        radius_kpc,
        config.gravity.disk_softening_kpc,
        galaxy.color_rgba,
        origin,
        bulk_velocity,
        velocity_dispersion_kms,
        edge_rotation_speed_kms,
    )?;
    let rotation = rotation_from_euler_deg(galaxy.disk_tilt_deg);
    for particle in &mut particles {
        particle.position_kpc = origin + rotate(rotation, particle.position_kpc - origin);
        particle.velocity_kms =
            bulk_velocity + rotate(rotation, particle.velocity_kms - bulk_velocity);
    }

    particles.push(Particle {
        galaxy_index,
        component: ParticleComponent::Smbh,
        position_kpc: origin,
        velocity_kms: bulk_velocity,
        mass_msun: galaxy.smbh.mass_msun,
        softening_kpc: galaxy.smbh.softening_kpc,
        color_rgba: [1.0, 1.0, 1.0, 1.0],
    });

    recenter_galaxy(&mut particles, origin, bulk_velocity, galaxy_index);
    Ok(particles)
}

fn load_galaxy_from_snapshot(
    config: &SimulationConfig,
    galaxy_index: u32,
    snapshot_path: &str,
) -> Result<Vec<Particle>, InitialConditionError> {
    let galaxy = &config.galaxies[galaxy_index as usize];
    let (_, mut particles) = load_particle_snapshot(snapshot_path)
        .map_err(|error| InitialConditionError::SnapshotLoad(error.to_string()))?;
    let origin = Vec3::new(
        galaxy.position_kpc[0],
        galaxy.position_kpc[1],
        galaxy.position_kpc[2],
    );
    let bulk_velocity = Vec3::new(
        galaxy.velocity_kms[0],
        galaxy.velocity_kms[1],
        galaxy.velocity_kms[2],
    );

    let rotation = rotation_from_euler_deg(galaxy.disk_tilt_deg);
    for particle in &mut particles {
        particle.galaxy_index = galaxy_index;
        particle.position_kpc = origin + rotate(rotation, particle.position_kpc);
        particle.velocity_kms = bulk_velocity + rotate(rotation, particle.velocity_kms);
        particle.color_rgba = match particle.component {
            ParticleComponent::Smbh => [1.0, 1.0, 1.0, 1.0],
            _ => galaxy.color_rgba,
        };
    }

    recenter_galaxy(&mut particles, origin, bulk_velocity, galaxy_index);
    Ok(particles)
}

#[allow(clippy::too_many_arguments)]
fn extend_nfw_halo(
    particles: &mut Vec<Particle>,
    rng: &mut SmallRng,
    galaxy_index: u32,
    count: u32,
    total_mass_msun: f64,
    scale_radius_kpc: f64,
    softening_kpc: f64,
    color_rgba: [f32; 4],
    origin: Vec3,
    bulk_velocity: Vec3,
    equilibrium: &EquilibriumTable,
) -> Result<(), InitialConditionError> {
    if count == 0 {
        return Ok(());
    }
    if !(total_mass_msun > 0.0 && scale_radius_kpc > 0.0) {
        return Err(InitialConditionError::InvalidConfig(
            "halo mass and scale radius must be positive".to_string(),
        ));
    }
    let particle_mass = total_mass_msun / count as f64;
    let virial_radius = nfw_virial_radius_kpc(scale_radius_kpc);

    for _ in 0..count {
        let r = sample_nfw_radius(rng, scale_radius_kpc, virial_radius);
        let direction = sample_unit_vector(rng);
        let position = origin + direction * r;
        let dispersion =
            interpolate_log_grid(&equilibrium.radii_kpc, &equilibrium.halo_sigma_sq, r)
                .max(0.0)
                .sqrt()
                .max(4.0);
        let velocity = bulk_velocity + sample_gaussian3(rng, dispersion);

        particles.push(Particle {
            galaxy_index,
            component: ParticleComponent::Halo,
            position_kpc: position,
            velocity_kms: velocity,
            mass_msun: particle_mass,
            softening_kpc,
            color_rgba,
        });
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extend_uniform_sphere_component(
    particles: &mut Vec<Particle>,
    rng: &mut SmallRng,
    galaxy_index: u32,
    component: ParticleComponent,
    count: u32,
    total_mass_msun: f64,
    radius_kpc: f64,
    softening_kpc: f64,
    color_rgba: [f32; 4],
    origin: Vec3,
    bulk_velocity: Vec3,
    velocity_dispersion_kms: f64,
    edge_rotation_speed_kms: f64,
) -> Result<(), InitialConditionError> {
    if count == 0 {
        return Ok(());
    }
    if !total_mass_msun.is_finite() || total_mass_msun <= 0.0 {
        return Err(InitialConditionError::InvalidConfig(format!(
            "uniform sphere component {:?} needs positive mass when particle_count > 0",
            component
        )));
    }

    let particle_mass = total_mass_msun / count as f64;
    for _ in 0..count {
        let radius = radius_kpc * rng.random::<f64>().cbrt();
        let direction = sample_unit_vector(rng);
        let local_position = direction * radius;
        let cylindrical_radius =
            (local_position.x * local_position.x + local_position.y * local_position.y).sqrt();
        let rotational_velocity = if cylindrical_radius > 1.0e-6 {
            // This is a collapsing protogalactic cloud, not a rigidly spinning solid body.
            // Bias the initial spin toward a differential-rotation field with weaker polar support:
            // outer equatorial material carries most of the angular momentum, while the interior
            // and high-latitude material remain less centrifugally supported and can collapse inward.
            let cylindrical_fraction =
                (cylindrical_radius / radius_kpc.max(1.0e-6)).clamp(0.0, 1.0);
            let polar_alignment = (cylindrical_radius / radius.max(1.0e-6)).clamp(0.0, 1.0);
            let tangential_speed = edge_rotation_speed_kms
                * cylindrical_fraction.powf(0.65)
                * polar_alignment.powf(0.75);
            Vec3::new(
                -local_position.y / cylindrical_radius * tangential_speed,
                local_position.x / cylindrical_radius * tangential_speed,
                0.0,
            )
        } else {
            Vec3::ZERO
        };
        particles.push(Particle {
            galaxy_index,
            component,
            position_kpc: origin + local_position,
            velocity_kms: bulk_velocity
                + rotational_velocity
                + sample_gaussian3(rng, velocity_dispersion_kms),
            mass_msun: particle_mass,
            softening_kpc,
            color_rgba,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extend_exponential_disk(
    particles: &mut Vec<Particle>,
    rng: &mut SmallRng,
    galaxy_index: u32,
    component: ParticleComponent,
    count: u32,
    total_mass_msun: f64,
    scale_radius_kpc: f64,
    scale_height_kpc: f64,
    softening_kpc: f64,
    color_rgba: [f32; 4],
    origin: Vec3,
    bulk_velocity: Vec3,
    rotation: [[f64; 3]; 3],
    equilibrium: &EquilibriumTable,
) -> Result<(), InitialConditionError> {
    if count == 0 {
        return Ok(());
    }
    if !(total_mass_msun > 0.0 && scale_radius_kpc > 0.0 && scale_height_kpc > 0.0) {
        return Err(InitialConditionError::InvalidConfig(
            "disk mass and scale lengths must be positive".to_string(),
        ));
    }
    let particle_mass = total_mass_msun / count as f64;

    let max_radius = scale_radius_kpc * DISK_TRUNCATION_SCALE_RADII;
    for _ in 0..count {
        // For a 2D exponential disk, p(R) dR ∝ R exp(-R/Rd) dR, i.e. a Gamma(k=2, theta=Rd).
        // Sampling a plain exponential overconcentrates the disk and destabilizes the live system.
        // Thin by the logistic taper so the particle distribution matches the tapered surface
        // density the Jeans equilibrium table is built from.
        let radius = loop {
            let u1: f64 = rng.random::<f64>().clamp(1.0e-8, 1.0 - 1.0e-8);
            let u2: f64 = rng.random::<f64>().clamp(1.0e-8, 1.0 - 1.0e-8);
            let sampled = -scale_radius_kpc * (u1 * u2).ln();
            if sampled > max_radius {
                continue;
            }
            let taper = disk_taper(sampled / scale_radius_kpc);
            if rng.random::<f64>() <= taper {
                break sampled;
            }
        };
        let phi = rng.random::<f64>() * std::f64::consts::TAU;
        let z = sample_sech2_height(rng, scale_height_kpc);
        let local = Vec3::new(radius * phi.cos(), radius * phi.sin(), z);
        let rotated = rotate(rotation, local);
        let position = origin + rotated;
        let mut sigma_r =
            interpolate_log_grid(&equilibrium.radii_kpc, &equilibrium.disk_sigma_r_sq, radius)
                .max(0.0)
                .sqrt();
        let mut sigma_phi = interpolate_log_grid(
            &equilibrium.radii_kpc,
            &equilibrium.disk_sigma_phi_sq,
            radius,
        )
        .max(0.0)
        .sqrt();
        let mut sigma_z =
            interpolate_log_grid(&equilibrium.radii_kpc, &equilibrium.disk_sigma_z_sq, radius)
                .max(0.0)
                .sqrt();
        let streaming_speed = interpolate_log_grid(
            &equilibrium.radii_kpc,
            if component == ParticleComponent::Gas {
                &equilibrium.gas_streaming_speed_sq
            } else {
                &equilibrium.disk_streaming_speed_sq
            },
            radius,
        )
        .max(0.0)
        .sqrt();
        if component == ParticleComponent::Gas {
            sigma_r = 0.0;
            sigma_phi = 0.0;
            sigma_z = 0.0;
        }
        let radial_direction = rotate(rotation, Vec3::new(phi.cos(), phi.sin(), 0.0));
        let tangent_direction = rotate(rotation, Vec3::new(-phi.sin(), phi.cos(), 0.0));
        let normal_direction = rotate(rotation, Vec3::new(0.0, 0.0, 1.0));
        let v_phi = streaming_speed + sample_gaussian(rng, sigma_phi);
        let velocity = bulk_velocity
            + radial_direction * sample_gaussian(rng, sigma_r)
            + tangent_direction * v_phi
            + normal_direction * sample_gaussian(rng, sigma_z);

        particles.push(Particle {
            galaxy_index,
            component,
            position_kpc: position,
            velocity_kms: velocity,
            mass_msun: particle_mass,
            softening_kpc,
            color_rgba,
        });
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extend_hernquist_bulge(
    particles: &mut Vec<Particle>,
    rng: &mut SmallRng,
    galaxy_index: u32,
    count: u32,
    total_mass_msun: f64,
    scale_radius_kpc: f64,
    softening_kpc: f64,
    color_rgba: [f32; 4],
    origin: Vec3,
    bulk_velocity: Vec3,
    equilibrium: &EquilibriumTable,
) -> Result<(), InitialConditionError> {
    if count == 0 {
        return Ok(());
    }
    if !(total_mass_msun > 0.0 && scale_radius_kpc > 0.0) {
        return Err(InitialConditionError::InvalidConfig(
            "bulge mass and scale radius must be positive".to_string(),
        ));
    }
    let particle_mass = total_mass_msun / count as f64;
    let max_radius = scale_radius_kpc * 40.0;
    let max_cumulative = (max_radius / (max_radius + scale_radius_kpc)).powi(2);

    for _ in 0..count {
        let u = (rng.random::<f64>() * max_cumulative).clamp(1.0e-8, max_cumulative);
        let root_u = u.sqrt();
        let radius = scale_radius_kpc * root_u / (1.0 - root_u);
        let direction = sample_unit_vector(rng);
        let position = origin + direction * radius;
        let dispersion =
            interpolate_log_grid(&equilibrium.radii_kpc, &equilibrium.bulge_sigma_sq, radius)
                .max(0.0)
                .sqrt()
                .max(6.0);
        let velocity = bulk_velocity + sample_gaussian3(rng, dispersion);

        particles.push(Particle {
            galaxy_index,
            component: ParticleComponent::Bulge,
            position_kpc: position,
            velocity_kms: velocity,
            mass_msun: particle_mass,
            softening_kpc,
            color_rgba,
        });
    }

    Ok(())
}

fn sample_nfw_radius(rng: &mut SmallRng, scale_radius_kpc: f64, virial_radius_kpc: f64) -> f64 {
    let max_x = virial_radius_kpc / scale_radius_kpc;
    // The radial pdf x/(1+x)^2 peaks at x=1 with value 1/4; the envelope must
    // dominate the pdf everywhere or rejection sampling flattens the profile.
    let max_pdf = if max_x >= 1.0 {
        0.25
    } else {
        max_x / (1.0 + max_x).powi(2)
    };
    loop {
        let x = rng.random::<f64>() * max_x;
        let y = rng.random::<f64>() * max_pdf;
        let pdf = x / (1.0 + x).powi(2);
        if y <= pdf {
            return x * scale_radius_kpc;
        }
    }
}

fn sample_unit_vector(rng: &mut SmallRng) -> Vec3 {
    let z = 2.0 * rng.random::<f64>() - 1.0;
    let phi = rng.random::<f64>() * std::f64::consts::TAU;
    let r = (1.0 - z * z).sqrt();
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

fn sample_gaussian(rng: &mut SmallRng, sigma: f64) -> f64 {
    if sigma <= f64::EPSILON {
        return 0.0;
    }
    let n: f64 = StandardNormal.sample(rng);
    n * sigma
}

fn sample_gaussian3(rng: &mut SmallRng, sigma: f64) -> Vec3 {
    if sigma <= f64::EPSILON {
        return Vec3::ZERO;
    }
    let nx: f64 = StandardNormal.sample(rng);
    let ny: f64 = StandardNormal.sample(rng);
    let nz: f64 = StandardNormal.sample(rng);
    Vec3::new(nx * sigma, ny * sigma, nz * sigma)
}

fn sample_sech2_height(rng: &mut SmallRng, scale_height_kpc: f64) -> f64 {
    let u = rng.random::<f64>().clamp(1.0e-6, 1.0 - 1.0e-6);
    0.5 * scale_height_kpc * (u / (1.0 - u)).ln()
}

fn build_equilibrium_table(
    galaxy: &crate::GalaxyConfig,
    gravity: &GravityConfig,
    gas: &crate::GasConfig,
    potential: GalaxyPotential,
) -> EquilibriumTable {
    let softening = PotentialSoftening {
        halo_kpc: gravity.halo_softening_kpc.max(1.0e-3),
        disk_kpc: gravity.disk_softening_kpc.max(1.0e-3),
        bulge_kpc: gravity.bulge_softening_kpc.max(1.0e-3),
        smbh_kpc: galaxy.smbh.softening_kpc.max(1.0e-4),
    };
    // Extend the table well past the outermost sampled particle so the inward Jeans
    // integral does not truncate right where particles are actually placed (which
    // would bias the edge dispersions low). Lookups clamp to the grid, so the extra
    // range only affects integration accuracy.
    let max_radius = nfw_virial_radius_kpc(galaxy.halo_scale_radius_kpc)
        .max(galaxy.disk_scale_radius_kpc * 20.0)
        .max(galaxy.bulge_scale_radius_kpc * 40.0)
        .max(galaxy.disk_scale_height_kpc * 50.0)
        .max(potential.gas_scale_radius_kpc * 20.0)
        .max(8.0)
        * 3.0;
    let min_radius = gravity
        .bulge_softening_kpc
        .min(gravity.disk_softening_kpc)
        .min(gravity.halo_softening_kpc)
        .min(galaxy.smbh.softening_kpc)
        .max(1.0e-3);

    let mut radii_kpc = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    for i in 0..EQUILIBRIUM_SAMPLES {
        let t = i as f64 / (EQUILIBRIUM_SAMPLES.saturating_sub(1)) as f64;
        radii_kpc.push(min_radius * (max_radius / min_radius).powf(t));
    }

    let mut halo_density = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut bulge_density = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut enclosed_mass = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut circular_speed_sq = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut surface_density = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut gas_pressure = Vec::with_capacity(EQUILIBRIUM_SAMPLES);
    let mut gas_midplane_density = Vec::with_capacity(EQUILIBRIUM_SAMPLES);

    for &radius in &radii_kpc {
        halo_density.push(nfw_density_msun_per_kpc3(
            potential.halo_mass_msun,
            potential.halo_scale_radius_kpc,
            radius,
        ));
        bulge_density.push(hernquist_density_msun_per_kpc3(
            potential.bulge_mass_msun,
            potential.bulge_scale_radius_kpc,
            radius,
        ));
        enclosed_mass.push(
            nfw_enclosed_mass_msun(
                potential.halo_mass_msun,
                potential.halo_scale_radius_kpc,
                effective_softened_radius(radius, softening.halo_kpc),
            ) + hernquist_enclosed_mass_msun(
                potential.bulge_mass_msun,
                potential.bulge_scale_radius_kpc,
                effective_softened_radius(radius, softening.bulge_kpc),
            ) + exponential_disk_enclosed_mass_msun(
                potential.disk_mass_msun,
                potential.disk_scale_radius_kpc,
                effective_softened_radius(radius, softening.disk_kpc),
            ) + exponential_disk_enclosed_mass_msun(
                potential.gas_mass_msun,
                potential.gas_scale_radius_kpc,
                effective_softened_radius(radius, softening.disk_kpc),
            ) + softened_point_mass_enclosed_mass_msun(
                potential.smbh_mass_msun,
                radius,
                softening.smbh_kpc,
            ),
        );
        circular_speed_sq.push(
            softened_spherical_circular_velocity_sq(
                potential.halo_mass_msun,
                potential.halo_scale_radius_kpc,
                radius,
                softening.halo_kpc,
                nfw_enclosed_mass_msun,
            ) + softened_spherical_circular_velocity_sq(
                potential.bulge_mass_msun,
                potential.bulge_scale_radius_kpc,
                radius,
                softening.bulge_kpc,
                hernquist_enclosed_mass_msun,
            ) + softened_miyamoto_nagai_circular_velocity_sq(
                potential.disk_mass_msun,
                potential.disk_scale_radius_kpc,
                potential.disk_scale_height_kpc,
                radius,
                softening.disk_kpc,
            ) + softened_miyamoto_nagai_circular_velocity_sq(
                potential.gas_mass_msun,
                potential.gas_scale_radius_kpc,
                potential.gas_scale_height_kpc,
                radius,
                softening.disk_kpc,
            ) + softened_point_mass_circular_velocity_sq(
                potential.smbh_mass_msun,
                radius,
                softening.smbh_kpc,
            ),
        );
        surface_density.push(tapered_exponential_disk_surface_density_msun_per_kpc2(
            potential.disk_mass_msun,
            potential.disk_scale_radius_kpc,
            radius,
        ));
        let gas_surface = tapered_exponential_disk_surface_density_msun_per_kpc2(
            potential.gas_mass_msun,
            potential.gas_scale_radius_kpc,
            radius,
        );
        let rho = gas_surface / (2.0 * potential.gas_scale_height_kpc.max(1.0e-6));
        let particle_mass = potential.gas_mass_msun / f64::from(galaxy.gas_particle_count.max(1));
        let h = (gas.smoothing_eta * (particle_mass / rho.max(1.0e-30)).cbrt()).clamp(0.05, 0.45);
        // Match the native Jeans pressure floor, including its density dependence.
        let pressure = (gas.sound_speed_kms.powi(2) * rho).max(
            16.0 / std::f64::consts::PI * gravity.grav_const_kpc_kms2_per_msun * h * h * rho * rho,
        );
        gas_midplane_density.push(rho);
        gas_pressure.push(pressure);
    }

    let halo_sigma_sq = isotropic_jeans_sigma_sq(
        &radii_kpc,
        &halo_density,
        &enclosed_mass,
        gravity.halo_softening_kpc,
    );
    let bulge_sigma_sq = isotropic_jeans_sigma_sq(
        &radii_kpc,
        &bulge_density,
        &enclosed_mass,
        gravity.bulge_softening_kpc,
    );

    let mut omega_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut epicyclic_kappa_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    for i in 0..EQUILIBRIUM_SAMPLES {
        let radius = radii_kpc[i].max(1.0e-4);
        omega_sq[i] = circular_speed_sq[i].max(0.0) / (radius * radius);
    }
    for i in 0..EQUILIBRIUM_SAMPLES {
        let derivative = derivative_on_grid(&radii_kpc, &omega_sq, i);
        epicyclic_kappa_sq[i] = (radii_kpc[i] * derivative + 4.0 * omega_sq[i]).max(1.0e-6);
    }

    let mut disk_sigma_r_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut disk_sigma_phi_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut disk_sigma_z_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut disk_streaming_speed_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut gas_streaming_speed_sq = vec![0.0; EQUILIBRIUM_SAMPLES];
    let mut tracer_pressure = vec![0.0; EQUILIBRIUM_SAMPLES];

    for i in 0..EQUILIBRIUM_SAMPLES {
        let omega = omega_sq[i].sqrt();
        let kappa = epicyclic_kappa_sq[i].sqrt();
        let sigma_r = if surface_density[i] > 0.0 {
            (TOOMRE_Q_TARGET * 3.36 * GRAV_CONST_KPC_KMS2_PER_MSUN * surface_density[i]
                / kappa.max(1.0e-4))
            .max(8.0)
            .min(circular_speed_sq[i].max(0.0).sqrt() * DISK_SIGMA_R_MAX_VC_FRACTION)
        } else {
            0.0
        };
        // The epicyclic ratio kappa/(2*Omega) physically spans [0.5, 1.0]
        // (Keplerian outskirts to solid-body core).
        let sigma_phi = (sigma_r * kappa / (2.0 * omega.max(1.0e-4)))
            .max(0.5 * sigma_r)
            .min(sigma_r);
        let sigma_z = (std::f64::consts::PI
            * GRAV_CONST_KPC_KMS2_PER_MSUN
            * surface_density[i]
            * potential.disk_scale_height_kpc.max(1.0e-3))
        .sqrt()
        .max(4.0)
        .min(circular_speed_sq[i].max(0.0).sqrt() * DISK_SIGMA_Z_MAX_VC_FRACTION);

        disk_sigma_r_sq[i] = sigma_r * sigma_r;
        disk_sigma_phi_sq[i] = sigma_phi * sigma_phi;
        disk_sigma_z_sq[i] = sigma_z * sigma_z;
        tracer_pressure[i] = (surface_density[i] * disk_sigma_r_sq[i]).max(1.0e-12);
    }

    for i in 0..EQUILIBRIUM_SAMPLES {
        let dln_pressure_dln_r = derivative_ln_on_grid(&radii_kpc, &tracer_pressure, i);
        let streaming_sq = circular_speed_sq[i] - disk_sigma_phi_sq[i]
            + disk_sigma_r_sq[i] * (1.0 + dln_pressure_dln_r);
        disk_streaming_speed_sq[i] = streaming_sq.max(0.0);
        // Radial Euler balance includes isothermal support and the same
        // resolution-dependent pressure floor as the native hydro solver.
        let pressure_support = if gas_midplane_density[i] > 1.0e-18 {
            radii_kpc[i] * derivative_on_grid(&radii_kpc, &gas_pressure, i)
                / gas_midplane_density[i]
        } else {
            0.0
        };
        gas_streaming_speed_sq[i] = (circular_speed_sq[i] + pressure_support).max(0.0);
    }

    EquilibriumTable {
        radii_kpc,
        halo_sigma_sq,
        bulge_sigma_sq,
        disk_sigma_r_sq,
        disk_sigma_phi_sq,
        disk_sigma_z_sq,
        disk_streaming_speed_sq,
        gas_streaming_speed_sq,
    }
}

fn isotropic_jeans_sigma_sq(
    radii_kpc: &[f64],
    density_profile: &[f64],
    enclosed_mass_msun: &[f64],
    softening_kpc: f64,
) -> Vec<f64> {
    let mut sigma_sq = vec![0.0; radii_kpc.len()];
    let mut running_integral = 0.0;

    for i in (0..radii_kpc.len().saturating_sub(1)).rev() {
        let r0 = radii_kpc[i].max(softening_kpc);
        let r1 = radii_kpc[i + 1].max(softening_kpc);
        let integrand0 =
            density_profile[i] * GRAV_CONST_KPC_KMS2_PER_MSUN * enclosed_mass_msun[i] / (r0 * r0);
        let integrand1 =
            density_profile[i + 1] * GRAV_CONST_KPC_KMS2_PER_MSUN * enclosed_mass_msun[i + 1]
                / (r1 * r1);
        running_integral += 0.5 * (r1 - r0) * (integrand0 + integrand1);
        sigma_sq[i] = if density_profile[i] > 1.0e-18 {
            (running_integral / density_profile[i]).max(0.0)
        } else {
            0.0
        };
    }

    if sigma_sq.len() > 1 {
        let last = sigma_sq.len() - 1;
        sigma_sq[last] = sigma_sq[last - 1];
    }

    sigma_sq
}

fn derivative_on_grid(radii_kpc: &[f64], values: &[f64], index: usize) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    if index == 0 {
        return (values[1] - values[0]) / (radii_kpc[1] - radii_kpc[0]);
    }
    if index + 1 == values.len() {
        return (values[index] - values[index - 1]) / (radii_kpc[index] - radii_kpc[index - 1]);
    }
    (values[index + 1] - values[index - 1]) / (radii_kpc[index + 1] - radii_kpc[index - 1])
}

fn derivative_ln_on_grid(radii_kpc: &[f64], values: &[f64], index: usize) -> f64 {
    let radius = radii_kpc[index].max(1.0e-6);
    let value = values[index].max(1.0e-18);
    radius * derivative_on_grid(radii_kpc, values, index) / value
}

fn interpolate_log_grid(radii_kpc: &[f64], values: &[f64], radius_kpc: f64) -> f64 {
    if radii_kpc.is_empty() || values.is_empty() {
        return 0.0;
    }
    let radius = radius_kpc.max(radii_kpc[0]);
    if radius <= radii_kpc[0] {
        return values[0];
    }
    let last = radii_kpc.len() - 1;
    if radius >= radii_kpc[last] {
        return values[last];
    }

    let upper = radii_kpc.partition_point(|sample| *sample < radius);
    let lower = upper.saturating_sub(1);
    let x0 = radii_kpc[lower].ln();
    let x1 = radii_kpc[upper].ln();
    let t = (radius.ln() - x0) / (x1 - x0);
    values[lower] + (values[upper] - values[lower]) * t
}

fn recenter_galaxy(
    particles: &mut [Particle],
    origin: Vec3,
    bulk_velocity: Vec3,
    galaxy_index: u32,
) {
    if particles.is_empty() {
        return;
    }

    // The SMBH is pinned exactly to the configured origin, so recenter the rest of
    // the galaxy around it; shifting everything and then re-pinning the SMBH would
    // move the total COM off the origin by the SMBH mass fraction.
    let is_smbh = |particle: &Particle| {
        particle.galaxy_index == galaxy_index
            && matches!(particle.component, ParticleComponent::Smbh)
    };

    let mut total_mass = 0.0;
    let mut center_of_mass = Vec3::ZERO;
    let mut center_velocity = Vec3::ZERO;
    for particle in particles.iter().filter(|particle| !is_smbh(particle)) {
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

fn nfw_virial_radius_kpc(scale_radius_kpc: f64) -> f64 {
    scale_radius_kpc * NFW_CONCENTRATION
}

fn effective_softened_radius(radius_kpc: f64, softening_kpc: f64) -> f64 {
    (radius_kpc * radius_kpc + softening_kpc * softening_kpc).sqrt()
}

fn softened_point_mass_enclosed_mass_msun(
    mass_msun: f64,
    radius_kpc: f64,
    softening_kpc: f64,
) -> f64 {
    if !(mass_msun > 0.0 && radius_kpc >= 0.0 && softening_kpc > 0.0) {
        return mass_msun.max(0.0);
    }
    let r2 = radius_kpc * radius_kpc;
    let eps2 = softening_kpc * softening_kpc;
    mass_msun * r2.powf(1.5) / (r2 + eps2).powf(1.5)
}

fn softened_point_mass_circular_velocity_sq(
    mass_msun: f64,
    radius_kpc: f64,
    softening_kpc: f64,
) -> f64 {
    if !(mass_msun > 0.0 && radius_kpc > 0.0 && softening_kpc > 0.0) {
        return 0.0;
    }
    let r2 = radius_kpc * radius_kpc;
    let eps2 = softening_kpc * softening_kpc;
    GRAV_CONST_KPC_KMS2_PER_MSUN * mass_msun * r2 / (r2 + eps2).powf(1.5)
}

fn softened_spherical_circular_velocity_sq(
    mass_msun: f64,
    scale_radius_kpc: f64,
    radius_kpc: f64,
    softening_kpc: f64,
    enclosed_mass_fn: fn(f64, f64, f64) -> f64,
) -> f64 {
    if !(mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc > 0.0) {
        return 0.0;
    }
    let effective_radius = effective_softened_radius(radius_kpc, softening_kpc);
    let enclosed_mass = enclosed_mass_fn(mass_msun, scale_radius_kpc, effective_radius);
    GRAV_CONST_KPC_KMS2_PER_MSUN * enclosed_mass * radius_kpc * radius_kpc
        / effective_radius.powi(3)
}

fn softened_miyamoto_nagai_circular_velocity_sq(
    mass_msun: f64,
    scale_radius_kpc: f64,
    scale_height_kpc: f64,
    cylindrical_radius_kpc: f64,
    softening_kpc: f64,
) -> f64 {
    miyamoto_nagai_circular_velocity_sq(
        mass_msun,
        scale_radius_kpc,
        (scale_height_kpc * scale_height_kpc + softening_kpc * softening_kpc).sqrt(),
        cylindrical_radius_kpc,
        0.0,
    )
}

fn nfw_enclosed_mass_msun(total_mass_msun: f64, scale_radius_kpc: f64, radius_kpc: f64) -> f64 {
    if !(total_mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc > 0.0) {
        return 0.0;
    }
    let concentration = NFW_CONCENTRATION;
    let norm = (1.0 + concentration).ln() - concentration / (1.0 + concentration);
    let x = (radius_kpc / scale_radius_kpc).clamp(0.0, concentration);
    total_mass_msun * (((1.0 + x).ln() - x / (1.0 + x)) / norm)
}

fn nfw_density_msun_per_kpc3(total_mass_msun: f64, scale_radius_kpc: f64, radius_kpc: f64) -> f64 {
    if !(total_mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc > 0.0) {
        return 0.0;
    }
    if radius_kpc >= nfw_virial_radius_kpc(scale_radius_kpc) {
        return 0.0;
    }
    let concentration = NFW_CONCENTRATION;
    let norm = (1.0 + concentration).ln() - concentration / (1.0 + concentration);
    let rho0 = total_mass_msun / (4.0 * std::f64::consts::PI * scale_radius_kpc.powi(3) * norm);
    let x = radius_kpc / scale_radius_kpc;
    rho0 / (x * (1.0 + x).powi(2))
}

fn hernquist_enclosed_mass_msun(mass_msun: f64, scale_radius_kpc: f64, radius_kpc: f64) -> f64 {
    if !(mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc > 0.0) {
        return 0.0;
    }
    let fraction = (radius_kpc / (radius_kpc + scale_radius_kpc)).powi(2);
    mass_msun * (fraction / (40.0_f64 / 41.0).powi(2)).min(1.0)
}

fn hernquist_density_msun_per_kpc3(mass_msun: f64, scale_radius_kpc: f64, radius_kpc: f64) -> f64 {
    if !(mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc > 0.0) {
        return 0.0;
    }
    if radius_kpc >= 40.0 * scale_radius_kpc {
        return 0.0;
    }
    mass_msun * scale_radius_kpc
        / (2.0
            * std::f64::consts::PI
            * radius_kpc
            * (radius_kpc + scale_radius_kpc).powi(3)
            * (40.0_f64 / 41.0).powi(2))
}

fn exponential_disk_surface_density_msun_per_kpc2(
    mass_msun: f64,
    scale_radius_kpc: f64,
    radius_kpc: f64,
) -> f64 {
    if !(mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc >= 0.0) {
        return 0.0;
    }
    mass_msun / (2.0 * std::f64::consts::PI * scale_radius_kpc.powi(2))
        * (-radius_kpc / scale_radius_kpc).exp()
}

fn tapered_exponential_disk_surface_density_msun_per_kpc2(
    mass_msun: f64,
    scale_radius_kpc: f64,
    radius_kpc: f64,
) -> f64 {
    let base =
        exponential_disk_surface_density_msun_per_kpc2(mass_msun, scale_radius_kpc, radius_kpc);
    if base <= 0.0 {
        return 0.0;
    }
    base * disk_taper(radius_kpc / scale_radius_kpc) / disk_mass_fraction()
}

fn disk_taper(radius_in_scale_lengths: f64) -> f64 {
    if radius_in_scale_lengths > DISK_TRUNCATION_SCALE_RADII {
        return 0.0;
    }
    1.0 / (1.0 + ((radius_in_scale_lengths - 4.4) / 0.35).exp())
}

fn integrate_disk_fraction(max_radius: f64) -> f64 {
    // Simpson quadrature of the same radial PDF used by the rejection sampler.
    const INTERVALS: usize = 256;
    let step = max_radius.min(DISK_TRUNCATION_SCALE_RADII) / INTERVALS as f64;
    let mut sum = 0.0;
    for index in 0..=INTERVALS {
        let x = index as f64 * step;
        let weight = if index == 0 || index == INTERVALS {
            1.0
        } else if index % 2 == 0 {
            2.0
        } else {
            4.0
        };
        sum += weight * x * (-x).exp() * disk_taper(x);
    }
    sum * step / 3.0
}

fn disk_mass_fraction() -> f64 {
    static NORMALIZATION: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *NORMALIZATION.get_or_init(|| integrate_disk_fraction(DISK_TRUNCATION_SCALE_RADII))
}

fn exponential_disk_enclosed_mass_msun(
    mass_msun: f64,
    scale_radius_kpc: f64,
    radius_kpc: f64,
) -> f64 {
    if !(mass_msun > 0.0 && scale_radius_kpc > 0.0 && radius_kpc >= 0.0) {
        return 0.0;
    }
    let x = radius_kpc / scale_radius_kpc;
    mass_msun * integrate_disk_fraction(x) / disk_mass_fraction()
}

fn miyamoto_nagai_circular_velocity_sq(
    mass_msun: f64,
    scale_radius_kpc: f64,
    scale_height_kpc: f64,
    cylindrical_radius_kpc: f64,
    z_kpc: f64,
) -> f64 {
    if !(mass_msun > 0.0
        && scale_radius_kpc > 0.0
        && scale_height_kpc > 0.0
        && cylindrical_radius_kpc > 0.0)
    {
        return 0.0;
    }

    let b = scale_height_kpc.max(1.0e-4);
    let b_term = (z_kpc * z_kpc + b * b).sqrt();
    let sum = scale_radius_kpc.max(1.0e-4) + b_term;
    let denom = (cylindrical_radius_kpc * cylindrical_radius_kpc + sum * sum).powf(1.5);

    GRAV_CONST_KPC_KMS2_PER_MSUN * mass_msun * cylindrical_radius_kpc * cylindrical_radius_kpc
        / denom
}

fn rotation_from_euler_deg(angles_deg: [f64; 3]) -> [[f64; 3]; 3] {
    let [ax, ay, az] = angles_deg.map(f64::to_radians);
    let (sx, cx) = ax.sin_cos();
    let (sy, cy) = ay.sin_cos();
    let (sz, cz) = az.sin_cos();

    [
        [cy * cz, cz * sx * sy - cx * sz, sx * sz + cx * cz * sy],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy, cy * sx, cx * cy],
    ]
}

fn rotate(matrix: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        matrix[0][0] * v.x + matrix[0][1] * v.y + matrix[0][2] * v.z,
        matrix[1][0] * v.x + matrix[1][1] * v.y + matrix[1][2] * v.z,
        matrix[2][0] * v.x + matrix[2][1] * v.y + matrix[2][2] * v.z,
    )
}

pub fn validate_particle_count(config: &SimulationConfig) -> anyhow::Result<u64> {
    config.validate()
}

#[cfg(test)]
mod tests {
    #[test]
    fn gas_disk_generates_tagged_particles() {
        let preset = crate::built_in_presets()
            .into_iter()
            .find(|preset| preset.id == "smbh-playground")
            .expect("smbh-playground preset exists");
        let host = &preset.config.galaxies[0];
        assert_eq!(host.gas_particle_count, 700_000);
        let ics = crate::InitialConditions::generate(&preset.config, 3).expect("ICs generate");
        let gas = ics
            .particles
            .iter()
            .filter(|particle| matches!(particle.component, super::ParticleComponent::Gas))
            .count();
        assert_eq!(
            gas, 700_000,
            "gas disk must generate exactly the configured particle count"
        );
    }

    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    use super::{NFW_CONCENTRATION, sample_nfw_radius};

    fn nfw_enclosed_mass_fraction(x: f64, concentration: f64) -> f64 {
        let m = |t: f64| (1.0 + t).ln() - t / (1.0 + t);
        m(x) / m(concentration)
    }

    #[test]
    fn truncated_analytic_profiles_integrate_to_the_sampled_mass() {
        let mass = 7.0e10;
        let scale = 3.0;
        assert_eq!(
            super::hernquist_enclosed_mass_msun(mass, scale, 40.0 * scale),
            mass
        );
        assert_eq!(
            super::hernquist_enclosed_mass_msun(mass, scale, 100.0 * scale),
            mass
        );
        assert_eq!(
            super::hernquist_density_msun_per_kpc3(mass, scale, 40.0 * scale),
            0.0
        );
        assert_eq!(
            super::nfw_density_msun_per_kpc3(mass, scale, NFW_CONCENTRATION * scale),
            0.0
        );
        assert!(
            (super::exponential_disk_enclosed_mass_msun(mass, scale, 5.5 * scale) / mass - 1.0)
                .abs()
                < 1e-12
        );
        // Independently integrate the published surface-density profile.
        let bins = 20_000;
        let dr = 5.5 * scale / bins as f64;
        let integral: f64 = (0..bins)
            .map(|i| {
                let r = (i as f64 + 0.5) * dr;
                2.0 * std::f64::consts::PI
                    * r
                    * dr
                    * super::tapered_exponential_disk_surface_density_msun_per_kpc2(mass, scale, r)
            })
            .sum();
        assert!((integral / mass - 1.0).abs() < 1e-7);
    }

    #[test]
    fn nfw_radius_sampling_matches_enclosed_mass_profile() {
        let scale_radius_kpc = 1.0;
        let virial_radius_kpc = NFW_CONCENTRATION;
        let mut rng = SmallRng::seed_from_u64(1234);
        let samples = 200_000;
        let mut radii: Vec<f64> = (0..samples)
            .map(|_| sample_nfw_radius(&mut rng, scale_radius_kpc, virial_radius_kpc))
            .collect();
        radii.sort_by(|a, b| a.partial_cmp(b).unwrap());

        for quantile in [0.1, 0.25, 0.5, 0.75, 0.9] {
            let sampled = radii[((samples as f64 - 1.0) * quantile) as usize];
            let empirical = nfw_enclosed_mass_fraction(sampled, NFW_CONCENTRATION);
            assert!(
                (empirical - quantile).abs() < 0.01,
                "NFW quantile {quantile}: enclosed-mass fraction at sampled radius {sampled:.3} \
                 was {empirical:.4}, expected ~{quantile}"
            );
        }
    }
}
