use sim_core::{InitialConditions, ParticleComponent, SimulationConfig, Vec3, built_in_presets};

fn small_config(id: &str) -> SimulationConfig {
    let mut config = built_in_presets()
        .into_iter()
        .find(|p| p.id == id)
        .unwrap()
        .config;
    for galaxy in &mut config.galaxies {
        galaxy.equilibrium_snapshot = None;
        for count in [
            &mut galaxy.halo_particle_count,
            &mut galaxy.disk_particle_count,
            &mut galaxy.bulge_particle_count,
            &mut galaxy.gas_particle_count,
        ] {
            if *count > 0 {
                *count = 128;
            }
        }
    }
    config
}

#[test]
fn every_preset_generates_its_declared_components_and_mass() {
    for preset in built_in_presets() {
        preset
            .config
            .validate()
            .unwrap_or_else(|error| panic!("{}: {error}", preset.id));
        let config = small_config(preset.id);
        let initial = InitialConditions::generate(&config, 13).unwrap();
        assert_eq!(
            initial.particles.len() as u64,
            config.validate().unwrap(),
            "{}",
            preset.id
        );
        let expected_mass: f64 = config.galaxies.iter().map(|g| g.total_mass_msun()).sum();
        assert!(
            (initial.total_mass_msun / expected_mass - 1.0).abs() < 1e-12,
            "{}",
            preset.id
        );
        for (index, galaxy) in config.galaxies.iter().enumerate() {
            for (component, count) in [
                (ParticleComponent::Halo, galaxy.halo_particle_count),
                (ParticleComponent::Disk, galaxy.disk_particle_count),
                (ParticleComponent::Bulge, galaxy.bulge_particle_count),
                (ParticleComponent::Gas, galaxy.gas_particle_count),
                (ParticleComponent::Smbh, 1),
            ] {
                assert_eq!(
                    initial
                        .particles
                        .iter()
                        .filter(|p| p.galaxy_index == index as u32 && p.component == component)
                        .count(),
                    count as usize,
                    "{} {component:?}",
                    preset.id
                );
            }
        }
        assert!(initial.particles.iter().all(|p| p.position_kpc.length().is_finite() && p.velocity_kms.length().is_finite()));
    }
}

#[test]
fn gas_sphere_is_included_and_rotates_with_its_profile() {
    let mut config = small_config("uniform-sphere-collapse");
    config.galaxies[0].gas_mass_msun = 1e10;
    config.galaxies[0].gas_particle_count = 13;
    let untilted = InitialConditions::generate(&config, 7).unwrap();
    config.galaxies[0].disk_tilt_deg = [0.0, 0.0, 90.0];
    let tilted = InitialConditions::generate(&config, 7).unwrap();
    assert_eq!(
        tilted
            .particles
            .iter()
            .filter(|p| p.component == ParticleComponent::Gas)
            .count(),
        13
    );
    assert_eq!(tilted.particles.len() as u64, config.validate().unwrap());
    for (a, b) in untilted.particles.iter().zip(&tilted.particles) {
        assert!(
            (Vec3::new(-a.position_kpc.y, a.position_kpc.x, a.position_kpc.z) - b.position_kpc)
                .length()
                < 1e-9
        );
        assert!(
            (Vec3::new(-a.velocity_kms.y, a.velocity_kms.x, a.velocity_kms.z) - b.velocity_kms)
                .length()
                < 1e-9
        );
    }
}

#[test]
fn extended_gas_changes_the_stellar_equilibrium_velocities() {
    let config = small_config("isolated-spiral");
    let original = InitialConditions::generate(&config, 7).unwrap();
    let mut extended = config.clone();
    extended.galaxies[0].gas_scale_radius_kpc = 40.0;
    let changed = InitialConditions::generate(&extended, 7).unwrap();
    let a0 = original.particles[0].velocity_kms;
    let b0 = changed.particles[0].velocity_kms;
    let maximum_change = original
        .particles
        .iter()
        .zip(&changed.particles)
        .filter(|(a, _)| a.component == ParticleComponent::Disk)
        .map(|(a, b)| ((a.velocity_kms - a0) - (b.velocity_kms - b0)).length())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_change > 0.1,
        "gas scale must affect the gravitational equilibrium: {maximum_change}"
    );
}

#[test]
fn pair_orbits_include_gas_in_the_barycenter_and_momentum() {
    for id in [
        "major-merger",
        "major-merger-distant",
        "grand-merger",
        "minor-merger",
        "polar-flyby",
        "m51-whirlpool",
    ] {
        let config = small_config(id);
        let mut com = Vec3::ZERO;
        let mut momentum = Vec3::ZERO;
        let mut mass = 0.0;
        for g in &config.galaxies {
            mass += g.total_mass_msun();
            com += Vec3::new(g.position_kpc[0], g.position_kpc[1], g.position_kpc[2])
                * g.total_mass_msun();
            momentum += Vec3::new(g.velocity_kms[0], g.velocity_kms[1], g.velocity_kms[2])
                * g.total_mass_msun();
        }
        assert!((com / mass).length() < 1e-10, "{id}");
        assert!((momentum / mass).length() < 1e-10, "{id}");
    }
}

#[test]
fn invalid_configuration_is_rejected_before_sampling() {
    let original = small_config("isolated-spiral");
    let mutations: &[fn(&mut SimulationConfig)] = &[
        |c| c.preview.target_fps = u32::MAX,
        |c| c.gravity.mesh_resolution = [u32::MAX; 3],
        |c| c.gravity.disk_softening_kpc = 0.0,
        |c| c.integration.base_timestep_myr = f64::NAN,
        |c| c.galaxies[0].disk_particle_count = 0,
        |c| c.galaxies[0].halo_mass_msun = f64::INFINITY,
        |c| c.galaxies[0].position_kpc[0] = f64::NAN,
        |c| c.galaxies[0].gas_particle_count = u32::MAX,
        |c| c.relativity.enable_weak_field_mesh = true,
        |c| c.relativity.observer_effects.weak_lensing = true,
        |c| c.galaxies[0].position_kpc[0] = 1.0e300,
        |c| c.galaxies[0].disk_scale_height_kpc = 1.0e300,
        |c| c.gas.feedback_accel = 1.0e300,
        |c| c.gas.star_formation_efficiency = 2.0,
    ];
    for mutation in mutations {
        let mut config = original.clone();
        mutation(&mut config);
        assert!(config.validate().is_err());
        assert!(InitialConditions::generate(&config, 7).is_err());
    }
    let mut inviscid = original;
    inviscid.gas.viscosity_alpha = 0.0;
    assert!(inviscid.validate().is_ok());
}
