//! Run only in an explicitly reserved GPU test window: --ignored --test-threads=1.
use sim_lab::{FlipConfig, GpuLab, LabAdvanceError, LabConfig};
use sim_lab_core::catalog;

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn all_presets_bind_create_step_sample_destroy() {
    for preset in catalog() {
        for resolution in preset.resolutions {
            let mut solver = GpuLab::new(&resolution.config)
                .unwrap_or_else(|e| panic!("{}/{}: {e:#}", preset.id, resolution.id));
            let initial = solver.diagnostics().unwrap();
            assert_eq!(initial.completed_steps, 0);
            let before = solver.sample(32768).unwrap();
            assert!(!before.is_empty());
            assert!(before.len() <= 32768);
            let after = solver.advance(2).unwrap();
            assert_eq!(after.completed_steps, 2);
            assert!((after.time_s - 2.0 * resolution.config.dt_s()).abs() < 1e-12);
            assert!(after.mass_relative_error.abs() < 1e-6);
            let single = solver.sample(1).unwrap();
            assert_eq!(single.len(), 1);
            let preview = solver.sample(32768).unwrap();
            assert!(preview.iter().flatten().all(|v| v.is_finite()));
            if let LabConfig::Liquid(c) = resolution.config {
                assert!(
                    preview
                        .iter()
                        .all(|p| p[6] > 0.5 * c.rest_density_kg_m3 as f32)
                );
                assert_eq!(
                    before.len(),
                    preview.len(),
                    "material particles must not disappear"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn aero_batching_does_not_change_physics_or_sampling_identity() {
    let config = catalog()
        .into_iter()
        .find(|p| p.id == "aero-vortex")
        .unwrap()
        .config;
    let mut batch = GpuLab::new(&config).unwrap();
    let mut singles = GpuLab::new(&config).unwrap();
    batch.advance(37).unwrap();
    for _ in 0..37 {
        singles.advance(1).unwrap();
    }
    assert_eq!(
        batch.download_aero().unwrap(),
        singles.download_aero().unwrap()
    );
    let before = batch.sample(8192).unwrap();
    batch.sample(500).unwrap();
    assert_eq!(before, batch.sample(8192).unwrap());
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn liquid_stage_caches_do_not_depend_on_batching_or_preview_budget() {
    for id in ["gravity-maze", "drop-impact", "capillary-drop"] {
        let config = catalog().into_iter().find(|p| p.id == id).unwrap().config;
        let mut batch = GpuLab::new(&config).unwrap();
        let mut singles = GpuLab::new(&config).unwrap();
        let final_batch = batch.advance(4).unwrap();
        for _ in 0..4 {
            singles.advance(1).unwrap();
        }
        assert_eq!(final_batch.time_s, singles.diagnostics().unwrap().time_s);
        assert!(
            final_batch.warnings.is_empty(),
            "{id}: {:?}",
            final_batch.warnings
        );
        let bits = |values: Vec<[f32; 8]>| {
            values
                .into_iter()
                .map(|row| {
                    assert!(row.iter().all(|value| value.is_finite()));
                    row.map(f32::to_bits)
                })
                .collect::<Vec<_>>()
        };
        let complete = bits(batch.sample(262_144).unwrap());
        assert_eq!(complete, bits(singles.sample(262_144).unwrap()), "{id}");
        assert_eq!(batch.sample(1).unwrap().len(), 1);
        assert_eq!(complete, bits(batch.sample(262_144).unwrap()), "{id}");
        assert_eq!(final_batch.time_s, batch.diagnostics().unwrap().time_s);
    }
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn flip_batch_clock_preview_and_projection_contract() {
    let config = catalog()
        .into_iter()
        .find(|p| p.id == "gravity-maze-flip")
        .unwrap()
        .config;
    let mut batch = GpuLab::new(&config).unwrap();
    let mut singles = GpuLab::new(&config).unwrap();
    let initial = batch.diagnostics().unwrap();
    let final_batch = batch.advance(4).unwrap();
    for _ in 0..4 {
        singles.advance(1).unwrap();
    }
    let final_single = singles.diagnostics().unwrap();
    assert_eq!(final_batch.time_s, 4.0 * config.dt_s());
    assert_eq!(final_batch.time_s, final_single.time_s);
    assert_eq!(final_batch.completed_steps, 4);
    assert_eq!(initial.mass_kg, final_batch.mass_kg);
    assert!(
        final_batch.warnings.is_empty(),
        "{:?}",
        final_batch.warnings
    );
    assert_eq!(final_batch.details["status_flags"], 0);
    assert_eq!(final_batch.details["solver_backend"], "cuda_mac_apic");
    assert_eq!(final_batch.details["transfer_scheme"], "quadratic_apic");
    assert_eq!(final_batch.details["projection_method"], "mac_mgpcg");
    assert_eq!(
        final_batch.details["pressure_preconditioner"],
        "aggregation_vcycle"
    );
    assert_eq!(
        final_batch.details["advection_scheme"],
        "rt0_projected_midpoint"
    );
    assert_eq!(
        final_batch.details["pressure_surface"],
        "occupied_cell_faces"
    );
    assert_eq!(final_batch.details["kinetic_energy_includes_affine"], true);
    assert_eq!(final_batch.details["density_is_prescribed"], true);
    assert_eq!(final_batch.details["mach_applicable"], false);
    assert!(
        final_batch.details["pressure_relative_residual"]
            .as_f64()
            .unwrap()
            <= 1e-5
    );
    assert!(
        final_batch.details["max_dimensionless_divergence"]
            .as_f64()
            .unwrap()
            <= 1e-4
    );
    assert!(
        final_batch.details["relative_volume_error"]
            .as_f64()
            .unwrap()
            .abs()
            <= 0.03
    );
    let complete = batch.sample(262144).unwrap();
    let independently_batched = singles.sample(262144).unwrap();
    assert_eq!(complete.len(), independently_batched.len());
    // Transfer scatter may use float atomics; independent runs are compared
    // numerically, not advertised as byte-exact restart equivalents.
    for (a, b) in complete.iter().zip(independently_batched) {
        for field in 0..8 {
            let bound = match field {
                0..=2 => 1e-6,
                3..=5 => 1e-4,
                6 => 1e-6,
                _ => 1e-2,
            };
            assert!(
                (a[field] - b[field]).abs() <= bound,
                "field {field}: {} != {}",
                a[field],
                b[field]
            );
        }
    }
    assert_eq!(batch.sample(1).unwrap().len(), 1);
    assert_eq!(
        complete,
        batch.sample(262144).unwrap(),
        "sampling must not mutate physical state"
    );
    assert_eq!(final_batch.time_s, batch.diagnostics().unwrap().time_s);
}

fn flip_box() -> FlipConfig {
    let LabConfig::LiquidFlip(mut c) = catalog()
        .into_iter()
        .find(|p| p.id == "gravity-maze-flip")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    c.scenario = 0;
    c.domain_size_m = [24.0 * c.spacing_m; 3];
    c.fluid_min_m = [6.0 * c.spacing_m; 3];
    c.fluid_max_m = [18.0 * c.spacing_m; 3];
    c.droplet_center_m = [12.0 * c.spacing_m; 3];
    assert_eq!(c.flip_ratio, 0.0);
    assert_eq!(c.markers_per_axis, 3);
    c
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn flip_capillary_abi_timestep_energy_and_sampling_contract() {
    for id in ["capillary-drop-flip", "drop-impact-flip"] {
        let config = catalog().into_iter().find(|p| p.id == id).unwrap().config;
        let LabConfig::LiquidFlip(c) = config else {
            unreachable!()
        };
        let mut solver = GpuLab::new(&LabConfig::LiquidFlip(c)).unwrap();
        let initial = solver.diagnostics().unwrap();
        let mut preview = Vec::new();
        solver.append_surface(&mut preview).unwrap();
        assert_eq!(&preview[..4], b"LSV1");
        assert_eq!(preview.len(), 16 + c.cells() as usize);
        let dims = c.grid_size();
        for (axis, n) in dims.iter().enumerate() {
            assert_eq!(&preview[4 + 4 * axis..8 + 4 * axis], &n.to_le_bytes());
        }
        let [x, y, z] = c
            .droplet_center_m
            .map(|v| (v / c.spacing_m).floor() as usize);
        assert!(preview[16 + x + dims[0] as usize * (y + dims[1] as usize * z)] < 128);
        assert!(preview[16..].iter().any(|&v| v > 128));
        let area = initial.details["surface_area_m2"].as_f64().unwrap();
        assert!(area > 0.0);
        assert_eq!(initial.details["native_diagnostics_abi_version"], 4);
        assert_eq!(initial.details["interface_rebuilt_from_markers"], false);
        assert_eq!(
            initial.details["interface_reconstruction"],
            "particle_corrected_advected_level_set"
        );
        assert_eq!(
            initial.details["interface_particle_correction"],
            "two_sign_escaped_particle_level_set"
        );
        assert_eq!(
            initial.details["interface_correction_changes_zero_set"],
            true
        );
        assert!(initial.details["pls_positive_tracers"].as_u64().unwrap() > 0);
        for field in [
            "pls_negative_escaped",
            "pls_positive_escaped",
            "pls_corrected_grid_nodes",
            "pls_reseeded_positive_tracers",
        ] {
            assert_eq!(initial.details[field], 0, "{id}: nonzero initial {field}");
        }
        for field in [
            "pls_correction_volume_change_m3",
            "pls_correction_area_change_m2",
            "pls_correction_surface_energy_change_j",
        ] {
            assert_eq!(initial.details[field], 0.0, "{id}: nonzero initial {field}");
        }
        assert!(initial.details["interface_volume_m3"].as_f64().unwrap() > 0.0);
        assert_eq!(
            initial.details["initial_interface_volume_m3"],
            initial.details["interface_volume_m3"]
        );
        assert_eq!(initial.details["relative_interface_volume_error"], 0.0);
        assert_eq!(
            initial.details["surface_energy_j"],
            c.surface_tension_n_m * area
        );
        assert_eq!(
            initial.details["initial_surface_energy_j"],
            initial.details["surface_energy_j"]
        );
        assert_eq!(
            initial.details["capillary_method"],
            "pressure_jump_boundary"
        );
        assert_eq!(initial.details["total_energy_includes_surface"], true);
        let capillary_dt = initial.details["capillary_dt_s"].as_f64().unwrap();
        let expected = 0.25
            * (c.rest_density_kg_m3 * c.spacing_m.powi(3)
                / (std::f64::consts::PI * c.surface_tension_n_m))
                .sqrt();
        assert!((capillary_dt / expected - 1.0).abs() < 1e-6);
        let final_state = solver.advance(2).unwrap();
        assert_eq!(final_state.completed_steps, 2);
        assert!((final_state.time_s - 2.0 * c.base_dt_s).abs() < 1e-12);
        assert!(
            final_state.warnings.is_empty(),
            "{id}: {:?}",
            final_state.warnings
        );
        assert_eq!(final_state.mass_kg, initial.mass_kg);
        assert_eq!(
            final_state.details["pls_diagnostics_epoch"],
            "last_accepted_substep"
        );
        let correction_area = final_state.details["pls_correction_area_change_m2"]
            .as_f64()
            .unwrap();
        let correction_energy = final_state.details["pls_correction_surface_energy_change_j"]
            .as_f64()
            .unwrap();
        assert!((correction_energy - c.surface_tension_n_m * correction_area).abs() <= 1e-14);
        assert!(
            final_state.details["relative_interface_volume_error"]
                .as_f64()
                .unwrap()
                .abs()
                <= c.volume_warning_fraction
        );
        assert!(final_state.details["last_dt_s"].as_f64().unwrap() <= capillary_dt * (1.0 + 1e-6));
        assert!(final_state.details["max_pressure_pa"].as_f64().unwrap() > 0.0);
        let before = sample_bits(&mut solver);
        solver.sample(128).unwrap();
        assert_eq!(
            sample_bits(&mut solver),
            before,
            "{id}: display changed markers"
        );
        let read_again = solver.diagnostics().unwrap();
        assert_eq!(
            read_again.details["surface_energy_j"],
            final_state.details["surface_energy_j"]
        );
        assert_eq!(read_again.time_s, final_state.time_s);
    }
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn flip_capillary_rejection_retains_accepted_surface_state() {
    let LabConfig::LiquidFlip(mut c) = catalog()
        .into_iter()
        .find(|p| p.id == "capillary-drop-flip")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    c.pressure_max_iterations = 1;
    let mut solver = GpuLab::new(&LabConfig::LiquidFlip(c)).unwrap();
    let initial = solver.diagnostics().unwrap();
    let before = sample_bits(&mut solver);
    let error = solver
        .advance(1)
        .expect_err("under-solved capillary projection accepted");
    let clock = error
        .downcast_ref::<LabAdvanceError>()
        .expect("accepted clock missing");
    assert_eq!(clock.time_s, 0.0);
    let rejected = solver.diagnostics().unwrap();
    assert_eq!(rejected.time_s, 0.0);
    assert_ne!(rejected.details["status_flags"].as_u64().unwrap() & 2048, 0);
    for field in [
        "surface_area_m2",
        "surface_energy_j",
        "initial_surface_energy_j",
        "max_abs_curvature_m_inv",
        "interface_cells",
        "curvature_fallback_cells",
        "interface_volume_m3",
        "initial_interface_volume_m3",
        "relative_interface_volume_error",
        "pls_negative_escaped",
        "pls_positive_escaped",
        "pls_corrected_grid_nodes",
        "pls_positive_tracers",
        "pls_reseeded_positive_tracers",
        "pls_negative_undercovered_cells",
        "pls_correction_volume_change_m3",
        "pls_correction_area_change_m2",
        "pls_correction_surface_energy_change_j",
        "curvature_estimator_disagreement_cells",
    ] {
        assert_eq!(
            rejected.details[field], initial.details[field],
            "{field}: rejected trial changed accepted surface"
        );
    }
    assert_eq!(sample_bits(&mut solver), before);
    assert!(solver.advance(1).is_err());
    assert_eq!(sample_bits(&mut solver), before);
}

fn sample_bits(solver: &mut GpuLab) -> Vec<[u32; 8]> {
    solver
        .sample(262144)
        .unwrap()
        .into_iter()
        .map(|row| {
            assert!(row.iter().all(|x| x.is_finite()));
            row.map(f32::to_bits)
        })
        .collect()
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn flip_pressure_failure_rolls_back_particles_clock_and_poisoned_handle() {
    let mut c = flip_box();
    c.fluid_min_m = [0.0; 3];
    c.fluid_max_m = [c.domain_size_m[0], 12.0 * c.spacing_m, c.domain_size_m[2]];
    // The pressure needed to balance gravity between floor and free surface
    // is nontrivial; one Krylov iteration must not be accepted as converged.
    c.pressure_max_iterations = 1;
    let mut solver = GpuLab::new(&LabConfig::LiquidFlip(c)).unwrap();
    let initial = solver.diagnostics().unwrap();
    let before = sample_bits(&mut solver);
    let error = solver
        .advance(1)
        .expect_err("under-solved pressure was accepted");
    let clock = error
        .downcast_ref::<LabAdvanceError>()
        .expect("failure lost accepted clock");
    assert_eq!(clock.time_s, initial.time_s);
    assert_eq!(clock.completed_steps, initial.completed_steps);
    let failed = solver.diagnostics().unwrap();
    assert_eq!(failed.time_s, initial.time_s);
    assert_eq!(failed.completed_steps, 0);
    assert_eq!(failed.details["total_substeps"], 0);
    assert_eq!(failed.mass_kg, initial.mass_kg);
    assert_ne!(failed.details["status_flags"].as_u64().unwrap() & 2048, 0);
    assert!(!failed.warnings.is_empty());
    assert_eq!(
        sample_bits(&mut solver),
        before,
        "rejected projection changed canonical particles"
    );
    let repeated = solver
        .advance(1)
        .expect_err("poisoned handle resumed after pressure failure");
    assert!(repeated.to_string().contains("terminal"));
    assert_eq!(solver.diagnostics().unwrap().time_s, initial.time_s);
    assert_eq!(
        sample_bits(&mut solver),
        before,
        "terminal call changed particles"
    );
    eprintln!(
        "FLIP pressure rollback: rejected first trial; clock and all {} canonical records unchanged; terminal retry rejected",
        before.len()
    );
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn flip_substep_cap_retains_exact_accepted_prefix_and_rejects_further_work() {
    let mut c = flip_box();
    c.base_dt_s = 0.05;
    c.max_substeps = 1;
    let mut solver = GpuLab::new(&LabConfig::LiquidFlip(c)).unwrap();
    let initial = solver.diagnostics().unwrap();
    let before = sample_bits(&mut solver);
    let error = solver
        .advance(1)
        .expect_err("insufficient substep allowance was ignored");
    let clock = error
        .downcast_ref::<LabAdvanceError>()
        .expect("failure lost accepted prefix clock");
    let accepted = solver.diagnostics().unwrap();
    assert!(accepted.time_s > 0.0 && accepted.time_s < c.base_dt_s);
    assert_eq!(accepted.time_s, clock.time_s);
    assert_eq!(
        accepted.completed_steps, 0,
        "partial base step must not count as complete"
    );
    assert_eq!(clock.completed_steps, 0);
    assert_eq!(accepted.details["last_substeps"], 1);
    assert_eq!(accepted.details["total_substeps"], 1);
    assert_eq!(accepted.details["timestep_cap_hits"], 1);
    assert_eq!(
        accepted.details["status_flags"].as_u64().unwrap(),
        64,
        "fixture failed for an unrelated numerical reason"
    );
    assert_eq!(accepted.mass_kg, initial.mass_kg);
    assert!(!accepted.warnings.is_empty());
    let prefix = sample_bits(&mut solver);
    assert_ne!(
        prefix, before,
        "accepted gravity substep did not move the state"
    );
    let repeat_error = solver
        .advance(1)
        .expect_err("terminal capped handle resumed");
    assert!(repeat_error.to_string().contains("terminal"));
    assert_eq!(solver.diagnostics().unwrap().time_s, accepted.time_s);
    assert_eq!(
        sample_bits(&mut solver),
        prefix,
        "failed retry changed the accepted prefix"
    );

    // A separate solver integrating exactly that physical interval validates
    // that the retained prefix is a real accepted step, not only a clock edit.
    // Independent float scatter may differ by roundoff; no cross-run bitwise
    // determinism is claimed. Same-handle failed retries above remain exact.
    c.base_dt_s = accepted.time_s;
    c.max_substeps = 64;
    let mut control = GpuLab::new(&LabConfig::LiquidFlip(c)).unwrap();
    let control_diag = control.advance(1).unwrap();
    assert_eq!(control_diag.time_s, accepted.time_s);
    assert_eq!(control_diag.completed_steps, 1);
    assert!(control_diag.warnings.is_empty());
    let control_records = control.sample(262144).unwrap();
    assert_eq!(control_records.len(), prefix.len());
    for (bits, values) in prefix.iter().zip(control_records) {
        for field in 0..8 {
            let tolerance = match field {
                0..=2 => 1e-6,
                3..=5 => 1e-4,
                6 => 0.0,
                _ => 1e-2,
            };
            assert!(
                (f32::from_bits(bits[field]) - values[field]).abs() <= tolerance,
                "accepted-prefix control differs in field {field}"
            );
        }
    }
    eprintln!(
        "FLIP step-cap rollback: retained {} s / one accepted substep / zero completed base steps; canonical state frozen across terminal retry",
        accepted.time_s
    );
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn liquid_surface_impulses_change_local_velocities_and_survive_integration() {
    for id in ["capillary-drop", "capillary-drop-flip"] {
        let config = catalog().into_iter().find(|p| p.id == id).unwrap().config;
        let (mut center, radius) = match &config {
            LabConfig::Liquid(c) => (c.droplet_center_m, c.droplet_radius_m),
            LabConfig::LiquidFlip(c) => (c.droplet_center_m, c.droplet_radius_m),
            _ => unreachable!(),
        };
        center[2] += radius;
        for sign in [-1.0, 1.0] {
            let mut solver = GpuLab::new(&config).unwrap();
            let before = solver.sample(32768).unwrap();
            let initial = solver.diagnostics().unwrap();
            let impulse = sim_lab::LiquidImpulse {
                center_m: center,
                direction: [0., 0., sign],
            };
            solver.impulse(impulse).unwrap();
            let changed = solver.sample(32768).unwrap();
            let mut moved = 0;
            for (a, b) in before.iter().zip(&changed) {
                assert_eq!(&a[..5], &b[..5]);
                let dv = f64::from(b[5] - a[5]) * sign;
                assert!((0.0..=0.240001).contains(&dv));
                if dv > 0.0 {
                    assert!(f64::from(b[2]) > center[2] - radius);
                    moved += 1;
                }
            }
            assert!(moved > 20 && moved < before.len() / 2);
            let kicked = solver.diagnostics().unwrap();
            assert!(kicked.kinetic_energy_j > initial.kinetic_energy_j);
            let after = solver.advance(8).unwrap();
            assert_eq!(after.completed_steps, 8);
            assert!(after.warnings.is_empty(), "{id}: {:?}", after.warnings);
            assert!(after.details["momentum_kg_m_s"][2].as_f64().unwrap() * sign > 0.0);
            assert!((after.mass_kg / initial.mass_kg - 1.0).abs() < 1e-8);
        }
    }
}

#[test]
#[ignore = "requires exclusive CUDA test window"]
fn repeated_droplet_impulses_preserve_both_volume_checks() {
    let config = catalog()
        .into_iter()
        .find(|p| p.id == "capillary-drop-flip")
        .unwrap()
        .config;
    let target = 1000;
    let mut solver = GpuLab::new(&config).unwrap();
    let mut d = solver.diagnostics().unwrap();
    for stroke in include_str!("fixtures/droplet_volume_strokes.csv")
        .lines()
        .skip(1)
    {
        let values: Vec<f64> = stroke.split(',').map(|s| s.parse().unwrap()).collect();
        let step = values[0] as u64;
        d = solver.advance((step - d.completed_steps) as u32).unwrap();
        assert!(d.warnings.is_empty());
        solver
            .impulse(sim_lab::LiquidImpulse {
                center_m: values[1..4].try_into().unwrap(),
                direction: values[4..7].try_into().unwrap(),
            })
            .unwrap();
    }
    while d.completed_steps < target {
        let remaining = target - d.completed_steps;
        d = solver.advance(remaining.min(20) as u32).unwrap();
        assert!(d.warnings.is_empty(), "{:?}", d.warnings);
        for field in [
            "relative_interface_volume_error",
            "max_abs_raw_interface_volume_error",
            "relative_volume_error",
        ] {
            assert!(d.details[field].as_f64().unwrap().abs() < 0.03_f64);
        }
        let raw = d.details["raw_interface_volume_error"].as_f64().unwrap();
        let corrected = d.details["relative_interface_volume_error"]
            .as_f64()
            .unwrap();
        assert!(corrected.abs() <= raw.abs() + 1e-10 && corrected * raw >= -1e-10);
        assert!(
            d.details["interface_volume_offset_m"]
                .as_f64()
                .unwrap()
                .abs()
                <= 0.010001 * 0.0005
        );
    }
    assert!((d.time_s - 1.).abs() < 1e-9);
    assert!(
        d.details["net_interface_volume_adjustment_m3"]
            .as_f64()
            .unwrap()
            .abs()
            > 0.
    );
}
