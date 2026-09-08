use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationConfig {
    pub name: String,
    pub gravity: GravityConfig,
    pub relativity: RelativityConfig,
    pub preview: PreviewConfig,
    pub snapshots: SnapshotConfig,
    pub integration: TimeIntegrationConfig,
    pub galaxies: Vec<GalaxyConfig>,
    pub initial_separation_kpc: f64,
    pub initial_relative_velocity_kms: f64,
    pub output_directory: String,
    /// Hydrodynamics parameters for gas particles (isothermal SPH).
    #[serde(default)]
    pub gas: GasConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GasConfig {
    /// Isothermal sound speed; P = cs^2 * rho. ~10 km/s matches the warm ISM.
    pub sound_speed_kms: f64,
    /// Monaghan artificial-viscosity alpha (beta is fixed at 2*alpha).
    pub viscosity_alpha: f64,
    /// Smoothing-length coefficient: h = eta * (m / rho)^(1/3).
    pub smoothing_eta: f64,
    /// Star formation efficiency per free-fall time (Schmidt law); zero
    /// disables star formation.
    pub star_formation_efficiency: f64,
    /// Gas density threshold for star formation [Msun/kpc^3];
    /// 2.5e8 is roughly 10 hydrogen atoms per cm^3.
    pub star_formation_density_msun_kpc3: f64,
    /// Supernova feedback: outward acceleration [(km/s)^2/kpc] deposited on
    /// gas near clusters younger than ~40 Myr; zero disables feedback.
    pub feedback_accel: f64,
    /// Radius of the feedback deposition around each young cluster [kpc].
    pub feedback_radius_kpc: f64,
}

impl Default for GasConfig {
    fn default() -> Self {
        Self {
            sound_speed_kms: 10.0,
            viscosity_alpha: 1.0,
            smoothing_eta: 1.3,
            star_formation_efficiency: 0.015,
            star_formation_density_msun_kpc3: 8.0e8,
            feedback_accel: 900.0,
            feedback_radius_kpc: 0.25,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GravityConfig {
    pub grav_const_kpc_kms2_per_msun: f64,
    pub halo_softening_kpc: f64,
    pub disk_softening_kpc: f64,
    pub bulge_softening_kpc: f64,
    pub opening_angle: f64,
    pub mesh_resolution: [u32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelativityConfig {
    /// Reserved, unsupported. Newtonian particle-mesh gravity is always active.
    pub enable_weak_field_mesh: bool,
    pub enable_smbh_post_newtonian: bool,
    pub observer_effects: ObserverEffectsConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObserverEffectsConfig {
    pub doppler_boosting: bool,
    pub gravitational_redshift: bool,
    pub weak_lensing: bool,
    pub time_delay: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewConfig {
    pub particle_budget: u32,
    pub target_fps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotConfig {
    pub directory: String,
    /// Automatic checkpoint interval in base timesteps; zero means manual only.
    pub cadence_steps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeIntegrationConfig {
    pub base_timestep_myr: f64,
    pub max_substeps: u32,
    pub cfl_safety_factor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GalaxyConfig {
    pub label: String,
    #[serde(default)]
    pub equilibrium_snapshot: Option<String>,
    #[serde(default)]
    pub initial_profile: GalaxyInitialProfile,
    pub halo_mass_msun: f64,
    pub halo_scale_radius_kpc: f64,
    pub halo_particle_count: u32,
    pub disk_mass_msun: f64,
    pub disk_scale_radius_kpc: f64,
    pub disk_scale_height_kpc: f64,
    pub disk_particle_count: u32,
    pub bulge_mass_msun: f64,
    pub bulge_scale_radius_kpc: f64,
    pub bulge_particle_count: u32,
    /// Isothermal SPH gas disk with pressure support and optional star formation.
    /// Zero mass/count means no gas; scale radius/height of zero default to
    /// 2x the stellar disk radius and half its height.
    #[serde(default)]
    pub gas_mass_msun: f64,
    #[serde(default)]
    pub gas_scale_radius_kpc: f64,
    #[serde(default)]
    pub gas_scale_height_kpc: f64,
    #[serde(default)]
    pub gas_particle_count: u32,
    pub smbh: SmbhConfig,
    pub position_kpc: [f64; 3],
    pub velocity_kms: [f64; 3],
    pub disk_tilt_deg: [f64; 3],
    pub color_rgba: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GalaxyInitialProfile {
    #[default]
    AnalyticGalaxy,
    UniformSphere {
        radius_kpc: f64,
        #[serde(default)]
        velocity_dispersion_kms: f64,
        #[serde(default)]
        edge_rotation_speed_kms: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmbhConfig {
    pub mass_msun: f64,
    pub softening_kpc: f64,
    /// Legacy metadata, not a per-SMBH integrator control. The solver uses
    /// integration.max_substeps and its adaptive acceleration/CFL criterion.
    pub substeps: u32,
}

/// Hard allocation limits for one simulation, enforced before sampling or CUDA.
pub const MAX_PARTICLES: u64 = 8_000_000;
pub const MAX_PREVIEW_PARTICLES: u32 = 4_194_304;
pub const MAX_MESH_CELLS: u64 = 256 * 256 * 256;

impl GalaxyConfig {
    pub fn particle_count(&self) -> u64 {
        u64::from(self.halo_particle_count)
            + u64::from(self.disk_particle_count)
            + u64::from(self.bulge_particle_count)
            + u64::from(self.gas_particle_count)
            + 1
    }

    pub fn total_mass_msun(&self) -> f64 {
        self.halo_mass_msun
            + self.disk_mass_msun
            + self.bulge_mass_msun
            + self.gas_mass_msun
            + self.smbh.mass_msun
    }

    pub fn gas_scale_radius(&self) -> f64 {
        if self.gas_scale_radius_kpc > 0.0 {
            self.gas_scale_radius_kpc
        } else {
            2.0 * self.disk_scale_radius_kpc
        }
    }

    pub fn gas_scale_height(&self) -> f64 {
        if self.gas_scale_height_kpc > 0.0 {
            self.gas_scale_height_kpc
        } else {
            0.5 * self.disk_scale_height_kpc
        }
    }
}

impl SimulationConfig {
    /// Validate the public configuration before allocating any particle arrays.
    /// Snapshot particle counts are also checked after decoding by the loader.
    pub fn validate(&self) -> anyhow::Result<u64> {
        use anyhow::{bail, ensure};
        let nonnegative = |name: &str, value: f64| -> anyhow::Result<()> {
            ensure!(
                value.is_finite() && value >= 0.0,
                "{name} must be finite and non-negative"
            );
            Ok(())
        };
        let positive = |name: &str, value: f64| -> anyhow::Result<()> {
            ensure!(
                value.is_finite() && value > 0.0,
                "{name} must be finite and positive"
            );
            Ok(())
        };
        ensure!(
            !self.name.trim().is_empty() && self.name.len() <= 256,
            "name must contain 1–256 bytes"
        );
        ensure!(
            (1..=16).contains(&self.galaxies.len()),
            "a simulation needs 1–16 galaxies"
        );
        ensure!(
            (1..=MAX_PREVIEW_PARTICLES).contains(&self.preview.particle_budget),
            "preview particle budget must be between 1 and {MAX_PREVIEW_PARTICLES}"
        );
        ensure!(
            (1..=120).contains(&self.preview.target_fps),
            "preview target_fps must be between 1 and 120"
        );
        ensure!(
            !self.relativity.enable_weak_field_mesh,
            "relativistic weak-field mesh corrections are not implemented; set enable_weak_field_mesh=false (Newtonian mesh gravity remains active)"
        );
        let observer = &self.relativity.observer_effects;
        ensure!(
            !observer.doppler_boosting
                && !observer.gravitational_redshift
                && !observer.weak_lensing
                && !observer.time_delay,
            "physical observer effects are not implemented; set all observer_effects=false (viewer colors/glow are illustrative)"
        );
        positive(
            "gravitational constant",
            self.gravity.grav_const_kpc_kms2_per_msun,
        )?;
        ensure!(
            self.gravity.grav_const_kpc_kms2_per_msun <= 1.0,
            "gravitational constant exceeds supported range"
        );
        for (name, value) in [
            ("halo softening", self.gravity.halo_softening_kpc),
            ("disk softening", self.gravity.disk_softening_kpc),
            ("bulge softening", self.gravity.bulge_softening_kpc),
        ] {
            positive(name, value)?;
            ensure!(
                (1.0e-6..=1.0e5).contains(&value),
                "{name} must be between 1e-6 and 1e5 kpc"
            );
        }
        ensure!(
            self.gravity.opening_angle.is_finite()
                && (0.1..=1.0).contains(&self.gravity.opening_angle),
            "opening_angle must be between 0.1 and 1.0"
        );
        let mut cells = 1_u64;
        for dimension in self.gravity.mesh_resolution {
            ensure!(
                (16..=256).contains(&dimension),
                "mesh dimensions must be between 16 and 256"
            );
            cells = cells
                .checked_mul(u64::from(dimension))
                .ok_or_else(|| anyhow::anyhow!("mesh dimensions overflow"))?;
        }
        ensure!(
            cells <= MAX_MESH_CELLS,
            "mesh exceeds {MAX_MESH_CELLS} cells"
        );
        positive("base timestep", self.integration.base_timestep_myr)?;
        ensure!(
            (1.0e-9..=10.0).contains(&self.integration.base_timestep_myr),
            "base timestep must be between 1e-9 and 10 Myr"
        );
        ensure!(
            (1..=128).contains(&self.integration.max_substeps),
            "max_substeps must be between 1 and 128"
        );
        positive("CFL safety factor", self.integration.cfl_safety_factor)?;
        ensure!(
            self.integration.cfl_safety_factor <= 1.0,
            "CFL safety factor must not exceed one"
        );
        for (name, value) in [
            ("gas sound speed", self.gas.sound_speed_kms),
            ("gas viscosity alpha", self.gas.viscosity_alpha),
            (
                "star formation efficiency",
                self.gas.star_formation_efficiency,
            ),
            (
                "star formation density",
                self.gas.star_formation_density_msun_kpc3,
            ),
            ("feedback acceleration", self.gas.feedback_accel),
            ("initial separation", self.initial_separation_kpc),
            ("initial relative speed", self.initial_relative_velocity_kms),
        ] {
            nonnegative(name, value)?;
        }
        positive("gas smoothing eta", self.gas.smoothing_eta)?;
        positive("feedback radius", self.gas.feedback_radius_kpc)?;
        ensure!(
            self.gas.sound_speed_kms <= 10_000.0
                && self.gas.viscosity_alpha <= 10.0
                && self.gas.smoothing_eta <= 10.0
                && self.gas.star_formation_efficiency <= 1.0
                && self.gas.star_formation_density_msun_kpc3 <= 1.0e16
                && self.gas.feedback_accel <= 1.0e12
                && (1.0e-6..=1.0e5).contains(&self.gas.feedback_radius_kpc),
            "gas parameters exceed supported ranges"
        );
        ensure!(
            self.initial_separation_kpc <= 1.0e7 && self.initial_relative_velocity_kms <= 1.0e5,
            "initial orbit exceeds supported position/velocity ranges"
        );
        let mut count = 0_u64;
        for galaxy in &self.galaxies {
            ensure!(
                galaxy.total_mass_msun().is_finite()
                    && galaxy.total_mass_msun() > 0.0
                    && galaxy.total_mass_msun() <= 1.0e16,
                "galaxy total mass must be positive and no greater than 1e16 solar masses"
            );
            ensure!(galaxy.label.len() <= 256, "galaxy label exceeds 256 bytes");
            ensure!(
                galaxy
                    .position_kpc
                    .iter()
                    .chain(&galaxy.velocity_kms)
                    .chain(&galaxy.disk_tilt_deg)
                    .all(|x| x.is_finite()),
                "galaxy position, velocity, and tilt must be finite"
            );
            ensure!(
                galaxy.position_kpc.iter().all(|v| v.abs() <= 1.0e7)
                    && galaxy.velocity_kms.iter().all(|v| v.abs() <= 1.0e5)
                    && galaxy.disk_tilt_deg.iter().all(|v| v.abs() <= 1.0e6),
                "galaxy position, velocity, or tilt exceeds supported range"
            );
            ensure!(
                galaxy
                    .color_rgba
                    .iter()
                    .all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
                "galaxy color channels must be between zero and one"
            );
            for (name, mass, particles, scale) in [
                (
                    "halo",
                    galaxy.halo_mass_msun,
                    galaxy.halo_particle_count,
                    galaxy.halo_scale_radius_kpc,
                ),
                (
                    "disk",
                    galaxy.disk_mass_msun,
                    galaxy.disk_particle_count,
                    galaxy.disk_scale_radius_kpc,
                ),
                (
                    "bulge",
                    galaxy.bulge_mass_msun,
                    galaxy.bulge_particle_count,
                    galaxy.bulge_scale_radius_kpc,
                ),
                (
                    "gas",
                    galaxy.gas_mass_msun,
                    galaxy.gas_particle_count,
                    galaxy.gas_scale_radius(),
                ),
            ] {
                nonnegative(&format!("{name} mass"), mass)?;
                nonnegative(&format!("{name} scale radius"), scale)?;
                ensure!(scale <= 1.0e5, "{name} scale radius exceeds 1e5 kpc");
                if galaxy.equilibrium_snapshot.is_none() {
                    ensure!(
                        (particles == 0) == (mass == 0.0),
                        "{} {name} mass and particle count must both be zero or both positive",
                        galaxy.label
                    );
                    if particles > 0 {
                        positive(&format!("{name} scale radius"), scale)?;
                        ensure!(scale >= 1.0e-6, "{name} scale radius is below 1e-6 kpc");
                    }
                }
            }
            nonnegative("gas scale radius", galaxy.gas_scale_radius_kpc)?;
            nonnegative("gas scale height", galaxy.gas_scale_height_kpc)?;
            ensure!(
                galaxy.disk_scale_height_kpc.is_finite()
                    && galaxy.disk_scale_height_kpc >= 0.0
                    && galaxy.disk_scale_height_kpc <= 1.0e5
                    && galaxy.gas_scale_height() <= 1.0e5,
                "disk/gas scale heights exceed supported range"
            );
            if galaxy.disk_particle_count > 0 {
                positive("disk height", galaxy.disk_scale_height_kpc)?;
            }
            if galaxy.gas_particle_count > 0 {
                positive("gas height", galaxy.gas_scale_height())?;
            }
            nonnegative("SMBH mass", galaxy.smbh.mass_msun)?;
            positive("SMBH softening", galaxy.smbh.softening_kpc)?;
            ensure!(
                (1.0e-6..=1.0e5).contains(&galaxy.smbh.softening_kpc),
                "SMBH softening must be between 1e-6 and 1e5 kpc"
            );
            ensure!(
                (1..=128).contains(&galaxy.smbh.substeps),
                "SMBH substeps must be between 1 and 128"
            );
            if let GalaxyInitialProfile::UniformSphere {
                radius_kpc,
                velocity_dispersion_kms,
                edge_rotation_speed_kms,
            } = galaxy.initial_profile
            {
                positive("sphere radius", radius_kpc)?;
                nonnegative("sphere velocity dispersion", velocity_dispersion_kms)?;
                nonnegative("sphere rotation speed", edge_rotation_speed_kms)?;
                ensure!(
                    (1.0e-6..=1.0e5).contains(&radius_kpc)
                        && velocity_dispersion_kms <= 1.0e5
                        && edge_rotation_speed_kms <= 1.0e5,
                    "sphere parameters exceed supported ranges"
                );
            }
            if let Some(path) = &galaxy.equilibrium_snapshot {
                ensure!(
                    !path.is_empty() && path.len() <= 4096,
                    "snapshot path must contain 1–4096 bytes"
                );
            }
            count = count
                .checked_add(galaxy.particle_count())
                .ok_or_else(|| anyhow::anyhow!("particle count overflow"))?;
            if count > MAX_PARTICLES {
                bail!("simulation exceeds {MAX_PARTICLES} particles");
            }
        }
        Ok(count)
    }
}
