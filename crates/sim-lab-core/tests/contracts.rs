use sim_lab_core::{
    AeroConfig, FlipConfig, FrameMetadata, LabConfig, LiquidConfig, catalog, encode_frame,
};

#[test]
fn abi_layouts_match_native_headers() {
    assert_eq!(std::mem::size_of::<AeroConfig>(), 112);
    assert_eq!(std::mem::size_of::<LiquidConfig>(), 248);
    assert_eq!(std::mem::size_of::<FlipConfig>(), 256);
    assert_eq!(std::mem::offset_of!(FlipConfig, spacing_m), 32);
    assert_eq!(std::mem::offset_of!(FlipConfig, gravity_m_s2), 96);
    assert_eq!(std::mem::offset_of!(FlipConfig, droplet_radius_m), 240);
    assert_eq!(std::mem::offset_of!(FlipConfig, surface_tension_n_m), 248);
}

#[test]
fn liquid_memory_admission_reserves_bounded_neighbor_cache() {
    for preset in catalog()
        .into_iter()
        .filter(|p| p.solver_backend == "cuda_wcsph")
    {
        let LabConfig::Liquid(c) = preset.config else {
            unreachable!()
        };
        let original = u64::from(c.max_particles) * 512 + 128 * 1024 * 1024;
        assert_eq!(
            c.memory_estimate_bytes() - original,
            if c.surface_tension_n_m == 0.0 {
                256 * 1024 * 1024 + u64::from(c.max_particles) * 16
            } else {
                0
            }
        );
        assert!(c.memory_estimate_bytes() < 4 * 1024 * 1024 * 1024);
    }
}

#[test]
fn every_catalog_resolution_is_valid_and_serializes_with_si_module_tag() {
    for preset in catalog() {
        preset.config.validate().unwrap();
        for resolution in preset.resolutions {
            resolution.config.validate().unwrap();
            let wire = serde_json::to_value(&resolution.config).unwrap();
            assert_eq!(
                wire["module"],
                if preset.solver_backend == "cuda_mac_apic" {
                    "liquid_flip"
                } else {
                    preset.module
                }
            );
            let decoded: LabConfig = serde_json::from_value(wire).unwrap();
            decoded.validate().unwrap();
        }
    }
}

#[test]
fn experimental_liquid_catalog_discloses_bounded_capillary_checks_and_maze_simplification() {
    for preset in catalog().into_iter().filter(|p| p.module == "liquid") {
        assert_eq!(preset.validation_status, "experimental");
        if preset.solver_backend == "cuda_mac_apic" {
            assert!(preset.limitations[0].contains("Experimental incompressible"));
            assert!(
                preset
                    .limitations
                    .iter()
                    .any(|s| s.contains("Density is prescribed"))
            );
        } else if preset.id == "gravity-maze" {
            assert!(preset.title.contains("Covered"));
            assert!(preset.description.contains("surface tension is neglected"));
            assert!(preset.limitations[0].contains("surface tension is disabled"));
            for resolution in preset.resolutions {
                let LabConfig::Liquid(c) = resolution.config else {
                    unreachable!()
                };
                assert_eq!(c.surface_tension_n_m, 0.0);
                assert_eq!(c.sound_speed_m_s, 80.0);
                assert_eq!(
                    c.wall_mask, 63,
                    "the covered fixture must not silently reopen its lid"
                );
            }
        } else {
            assert!(preset.limitations[0].contains("documented isolated-drop cases only"));
            assert!(preset.limitations[0].contains("not quantitatively validated"));
        }
    }
}

#[test]
fn flip_config_has_independent_limits_and_matches_sph_geometry_only() {
    let catalog = catalog();
    let flip = catalog
        .iter()
        .find(|p| p.id == "gravity-maze-flip")
        .unwrap();
    let sph = catalog.iter().find(|p| p.id == "gravity-maze").unwrap();
    let LabConfig::LiquidFlip(base) = flip.config else {
        unreachable!()
    };
    assert_eq!(base.grid_size(), [53, 80, 27]);
    assert_eq!(flip.geometry, sph.geometry);
    assert_eq!(flip.bounds_m, sph.bounds_m);
    assert_eq!(flip.module, "liquid");
    assert_eq!(flip.config.module_id(), 2);
    assert_eq!(flip.solver_backend, "cuda_mac_apic");
    assert_eq!(flip.solver_label, "Incompressible MAC APIC");
    assert_eq!(flip.projection_method, Some("mac_mgpcg"));
    assert_eq!(flip.validation_status, "experimental");
    assert_eq!(flip.resolutions.len(), 1);
    assert_eq!(base.base_dt_s, 0.001);
    assert_eq!(base.flip_ratio, 0.0);
    assert_eq!(base.markers_per_axis, 3);
    assert_eq!(base.volume_warning_fraction, 0.03);
    assert_eq!(
        base.memory_estimate_bytes(),
        base.cells() * 256 + 2_000_000 * 192 + 12 * 56 * 83 * 30 + 5_259_104 + 32 * 1024 * 1024
    );
    assert_eq!(base.pressure_hierarchy_memory_bytes(), 5_259_104);
    assert!(base.memory_estimate_bytes() < 4 * 1024 * 1024 * 1024);
    let invalid = [
        FlipConfig {
            abi_version: 1,
            ..base
        },
        FlipConfig {
            reserved: 1,
            ..base
        },
        FlipConfig {
            scenario: 4,
            ..base
        },
        FlipConfig {
            wall_mask: 55,
            ..base
        },
        FlipConfig {
            markers_per_axis: 4,
            ..base
        },
        FlipConfig {
            pressure_max_iterations: 0,
            ..base
        },
        FlipConfig {
            pressure_tolerance: f64::NAN,
            ..base
        },
        FlipConfig {
            flip_ratio: 1.01,
            ..base
        },
        FlipConfig {
            flip_ratio: 0.95,
            ..base
        },
        FlipConfig {
            flip_ratio: f64::MIN_POSITIVE,
            ..base
        },
        FlipConfig {
            flip_ratio: f64::NAN,
            ..base
        },
        FlipConfig {
            max_particles: u32::MAX,
            ..base
        },
        FlipConfig {
            domain_size_m: [10.0; 3],
            ..base
        },
        FlipConfig {
            fluid_max_m: base.fluid_min_m,
            ..base
        },
        FlipConfig {
            surface_tension_n_m: f64::NAN,
            ..base
        },
        FlipConfig {
            surface_tension_n_m: -0.05,
            ..base
        },
        FlipConfig {
            surface_tension_n_m: 0.05,
            ..base
        },
    ];
    for c in invalid {
        assert!(c.validate().is_err(), "accepted invalid config {c:?}");
    }
    let mut wire = serde_json::to_value(flip.config.clone()).unwrap();
    wire["unimplemented_air_film_model"] = serde_json::json!(true);
    assert!(
        serde_json::from_value::<LabConfig>(wire).is_err(),
        "unknown physics must not be silently ignored"
    );
    let packet = encode_frame(
        &FrameMetadata {
            config: &flip.config,
            sequence: 9,
            sampling_generation: 0,
            time_s: 0.001,
            completed_steps: 1,
            seconds_per_step: 0.002,
            budget: 1,
        },
        &[[0.01, 0.1, 0.01, 0., 0., 0., 1000., 0.]],
    )
    .unwrap();
    assert_eq!(u32::from_le_bytes(packet[8..12].try_into().unwrap()), 2);
    assert!(packet[72..88].iter().all(|&b| b == 0));
    assert_eq!(packet.len(), 160);
}

#[test]
fn incompressible_capillary_presets_expose_real_material_parameters_and_bounds() {
    let all = catalog();
    let sph = all.iter().find(|p| p.id == "drop-impact").unwrap();
    let LabConfig::Liquid(reference) = sph.config else {
        unreachable!()
    };
    assert_eq!(reference.domain_size_m, [0.06, 0.06, 0.03]);
    assert_eq!(reference.droplet_center_m, [0.03, 0.042, 0.015]);
    assert!(
        (reference.droplet_center_m[1]
            - reference.droplet_radius_m
            - reference.fluid_max_m[1]
            - 0.021)
            .abs()
            < 1e-12
    );
    for id in ["drop-impact-flip", "capillary-drop-flip"] {
        let preset = all.iter().find(|p| p.id == id).unwrap();
        let LabConfig::LiquidFlip(c) = preset.config else {
            unreachable!()
        };
        c.validate().unwrap();
        assert_eq!(c.abi_version, 2);
        assert_eq!(c.surface_tension_n_m, 0.05);
        assert_eq!(c.rest_density_kg_m3, reference.rest_density_kg_m3);
        assert_eq!(
            c.kinematic_viscosity_m2_s,
            reference.kinematic_viscosity_m2_s
        );
        assert_eq!(c.flip_ratio, 0.0);
        assert_eq!(c.markers_per_axis, 3);
        assert_eq!(c.wall_mask, 63);
        if id == "drop-impact-flip" {
            assert_eq!(preset.resolutions.len(), 2);
            let fast = &preset.resolutions[1];
            assert_eq!(fast.id, "fast");
            assert_eq!(
                serde_json::to_value(&fast.config).unwrap(),
                serde_json::to_value(LabConfig::LiquidFlip(FlipConfig {
                    spacing_m: 0.001,
                    ..c
                }))
                .unwrap()
            );
        } else {
            assert_eq!(preset.resolutions.len(), 1);
        }
        assert!(preset.capabilities.contains(&"experimental_capillarity"));
        assert!(preset.capabilities.contains(&"surface_energy_diagnostics"));
        assert!(
            !preset
                .limitations
                .iter()
                .any(|text| text.contains("surface tension, open boundaries, liquid impact"))
        );
        let maximum_positive_capacity = (108 * c.cells()).clamp(4096, 4_000_000);
        assert!(
            c.capillary_memory_bytes()
                >= c.cells() * (65 + 121)
                    + u64::from(c.max_particles) * 9
                    + maximum_positive_capacity * 49
                    + 4096
        );
        assert!(
            preset
                .capabilities
                .contains(&"particle_level_set_correction")
        );
        if id == "drop-impact-flip" {
            assert_eq!(c.scenario, 1);
            assert_eq!(c.domain_size_m, [0.06, 0.096, 0.06]);
            assert_eq!(c.fluid_min_m, reference.fluid_min_m);
            assert_eq!(c.fluid_max_m, [0.06, 0.015, 0.06]);
            assert_eq!(c.droplet_center_m, [0.03, 0.081, 0.03]);
            assert!(
                (c.droplet_center_m[1] - c.droplet_radius_m - c.fluid_max_m[1] - 0.060).abs()
                    < 1e-12
            );
            assert_eq!(c.spacing_m, 0.00075);
            assert_eq!(c.max_particles, 4_000_000);
            assert_eq!(c.droplet_radius_m, reference.droplet_radius_m);
            assert!(preset.capabilities.contains(&"drop_pool_impact"));
            let overlap = FlipConfig {
                droplet_center_m: [0.03, 0.02, 0.015],
                ..c
            };
            assert!(overlap.validate().is_err());
        } else {
            assert_eq!(c.scenario, 3);
            assert_eq!(c.gravity_m_s2, [0.0; 3]);
            assert_eq!(c.droplet_radius_m / c.spacing_m, 12.0);
        }
        for invalid in [
            FlipConfig {
                surface_tension_n_m: -1.0,
                ..c
            },
            FlipConfig {
                surface_tension_n_m: f64::NAN,
                ..c
            },
            FlipConfig {
                surface_tension_n_m: 1.01,
                ..c
            },
            FlipConfig {
                droplet_radius_m: c.spacing_m,
                ..c
            },
            FlipConfig {
                droplet_center_m: [0.0; 3],
                ..c
            },
        ] {
            assert!(invalid.validate().is_err());
        }
        let inertial = FlipConfig {
            surface_tension_n_m: 0.0,
            ..c
        };
        inertial.validate().unwrap();
        assert_eq!(inertial.capillary_memory_bytes(), 0);
        assert!(
            !LabConfig::LiquidFlip(inertial)
                .capabilities()
                .contains(&"experimental_capillarity")
        );
    }
}

#[test]
fn flip_admission_covers_affine_markers_and_padded_mac_buffers() {
    let LabConfig::LiquidFlip(base) = catalog()
        .into_iter()
        .find(|p| p.id == "gravity-maze-flip")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    for dims in [[6, 6, 6], [53, 80, 27], [6, 6, 55_000]] {
        let spacing = 1e-5;
        let domain = dims.map(|n| f64::from(n) * spacing);
        let c = FlipConfig {
            scenario: 0,
            spacing_m: spacing,
            domain_size_m: domain,
            fluid_min_m: [0.0; 3],
            fluid_max_m: domain,
            droplet_center_m: domain.map(|x| x * 0.5),
            max_particles: 4_000_000,
            markers_per_axis: 1,
            ..base
        };
        c.validate().unwrap();
        assert_eq!(c.grid_size(), dims);
        let cells = c.cells();
        let faces: u64 = dims.into_iter().map(|n| u64::from(n) + 1).product();
        let cache: u64 = 12 * dims.into_iter().map(|n| u64::from(n) + 3).product::<u64>();
        let markers = u64::from(c.max_particles);
        // Explicit native-device ledger: two Particle states, samples,
        // contact counts, two Affine states; nine pressure arrays and masks;
        // five float/four byte MAC arrays; bounded reduction buffers.
        let direct_arrays = 164 * markers + 90 * cells + 72 * faces + cache;
        // Include the packed fine stencil, FP32 coefficients, FP64 work
        // vectors, component labels and large-level tile indices.
        let mut hierarchy = 0;
        let mut level_dims = dims.map(u64::from);
        let mut coefficient = 38;
        loop {
            let level_cells = level_dims.into_iter().product::<u64>();
            hierarchy += coefficient * level_cells;
            if level_cells >= 8192 {
                hierarchy += 4 * (level_cells.div_ceil(128) + 1);
            }
            if level_cells <= 64 {
                break;
            }
            level_dims = level_dims.map(|n| n.div_ceil(2));
            coefficient = 52;
        }
        assert_eq!(c.pressure_hierarchy_memory_bytes(), hierarchy);
        assert!(hierarchy <= 256 * 1024 * 1024);
        let reductions =
            24 * cells.div_ceil(128) + 128 * cells.max(3 * faces).max(markers).div_ceil(128) + 1024;
        assert!(
            c.memory_estimate_bytes() >= direct_arrays + hierarchy + reductions,
            "admission underestimated padded native arrays for {dims:?}"
        );
        assert_eq!(
            c.memory_estimate_bytes(),
            cells * 256 + markers * 192 + cache + hierarchy + 32 * 1024 * 1024
        );
    }
}

#[test]
fn capillary_catalog_uses_the_resolved_reference_fixture() {
    let preset = catalog()
        .into_iter()
        .find(|p| p.id == "capillary-drop")
        .unwrap();
    let LabConfig::Liquid(c) = preset.config else {
        unreachable!()
    };
    assert_eq!(c.droplet_radius_m / c.spacing_m, 16.0);
    assert_eq!(c.spacing_m, 0.0005);
    assert_eq!(c.rest_density_kg_m3, 1030.0);
    assert_eq!(c.sound_speed_m_s, 10.0);
    assert_eq!(c.base_dt_s, 0.00025);
    assert_eq!(c.cfl_factor, 0.25);
    assert_eq!(c.surface_tension_n_m, 0.05);
    assert_eq!(c.kinematic_viscosity_m2_s, 2e-6);
    assert_eq!(c.wall_mask, 0);
    assert_eq!(c.gravity_m_s2, [0.0; 3]);
    assert!(preset.description.contains("through 0.15 s"));
}

#[test]
fn impact_and_maze_offer_only_balanced_resolution_with_honest_validation_scope() {
    for id in ["drop-impact", "gravity-maze"] {
        let preset = catalog().into_iter().find(|p| p.id == id).unwrap();
        assert_eq!(preset.resolutions.len(), 1, "{id}");
        assert_eq!(preset.resolutions[0].id, "balanced");
        assert_eq!(
            serde_json::to_value(&preset.resolutions[0].config).unwrap(),
            serde_json::to_value(&preset.config).unwrap()
        );
        let notice = preset
            .limitations
            .iter()
            .find(|notice| notice.contains("High resolution is unavailable"))
            .expect("missing preset-specific refinement limitation");
        if id == "gravity-maze" {
            assert!(notice.contains("0.5 s"));
            assert!(notice.contains("0.303592 s"));
            assert!(notice.contains("cause is not yet established"));
        } else {
            assert!(notice.contains("retains 21 mm release clearance"));
            assert!(notice.contains("60 mm test exceeded its density and Mach limits"));
            assert!(notice.contains("0.15 s"));
        }

        // Removing an advertised preset is not a ban on custom experiments.
        let LabConfig::Liquid(mut refined) = preset.config else {
            unreachable!()
        };
        refined.spacing_m *= 2.0 / 3.0;
        assert!(refined.validate().is_ok());
    }
}

#[test]
fn independently_tested_capillary_refinement_remains_available() {
    let preset = catalog()
        .into_iter()
        .find(|p| p.id == "capillary-drop")
        .unwrap();
    assert_eq!(
        preset.resolutions.iter().map(|r| r.id).collect::<Vec<_>>(),
        ["balanced", "high"]
    );
    let LabConfig::Liquid(high) = &preset.resolutions[1].config else {
        unreachable!()
    };
    assert!((high.droplet_radius_m / high.spacing_m - 24.0).abs() < 1e-12);
    high.validate().unwrap();
}

#[test]
fn config_rejects_unsafe_allocation_and_numerical_values() {
    let LabConfig::Aero(mut aero) = catalog()
        .into_iter()
        .find(|p| p.id == "aero-sphere")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    aero.nx = u32::MAX;
    assert!(aero.validate().is_err());
    aero.nx = 96;
    aero.dt_s = f64::NAN;
    assert!(aero.validate().is_err());
    let LabConfig::Liquid(mut liquid) = catalog().remove(0).config else {
        unreachable!()
    };
    liquid.spacing_m = 1e-100;
    assert!(liquid.validate().is_err());
    liquid.spacing_m = 0.0015;
    liquid.max_particles = u32::MAX;
    assert!(liquid.validate().is_err());
    liquid.max_particles = 500_000;
    liquid.initial_velocity_m_s = [10.0, 0.0, 0.0];
    assert!(
        liquid.validate().is_err(),
        "reject initially supersonic/incompressible-incompatible flow"
    );
    liquid.initial_velocity_m_s = [0.0; 3];
    liquid.sound_speed_m_s = 0.1;
    assert!(
        liquid.validate().is_err(),
        "Laplace initialization must remain weakly compressible"
    );
}

#[test]
fn aero_rejects_invalid_physical_mapping_before_gpu_allocation() {
    let LabConfig::Aero(base) = catalog()
        .into_iter()
        .find(|p| p.id == "aero-sphere")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    let mut c = base;
    c.acceleration_m_s2[1] = 1e-6;
    assert!(c.validate().is_err());
    let mut c = base;
    c.dt_s = 1.0;
    assert!(c.validate().is_err());
    let mut c = base;
    c.acceleration_m_s2[0] = 100.0;
    assert!(c.validate().is_err());
    let mut c = base;
    c.scenario = 0;
    assert!(c.validate().is_err());
    let mut c = base;
    c.obstacle_radius_m = 0.01;
    assert!(c.validate().is_err());
    let mut c = base;
    c.scenario = 4;
    c.foil_chord_m = 4.0 * c.dx_m;
    assert!(c.validate().is_err());
    let mut c = base;
    c.reference_velocity_m_s *= -1.0;
    c.acceleration_m_s2[0] *= -1.0;
    assert!(c.validate().is_ok());
}

#[test]
fn maze_turns_in_both_horizontal_axes_and_starts_above_top_baffle() {
    let preset = catalog()
        .into_iter()
        .find(|p| p.id == "gravity-maze")
        .unwrap();
    for resolution in preset.resolutions {
        let LabConfig::Liquid(c) = resolution.config else {
            unreachable!()
        };
        let geometry = sim_lab_core::geometry(&LabConfig::Liquid(c));
        let baffles: Vec<_> = geometry.iter().filter(|g| g["role"] == "baffle").collect();
        assert_eq!(baffles.len(), 4);
        assert!(
            c.fluid_min_m[1]
                > 0.8 * c.domain_size_m[1]
                    + 0.5 * (3.0 * c.spacing_m).max(0.035 * c.domain_size_m[1])
        );
        for (index, g) in baffles.iter().enumerate() {
            let cut_axis = if index % 2 == 0 { 0 } else { 2 };
            assert!(g["size"][cut_axis].as_f64().unwrap() < c.domain_size_m[cut_axis]);
        }
    }
}

#[test]
fn liquid_wall_faces_match_global_half_open_center_lattice() {
    let LabConfig::Liquid(mut c) = catalog().remove(0).config else {
        unreachable!()
    };
    c.spacing_m = 0.0015;
    for index in 0..100 {
        let center = (f64::from(index) + 0.5) * c.spacing_m;
        assert!((c.resolved_face_m(center) - f64::from(index) * c.spacing_m).abs() < 1e-12);
        assert!(
            (c.resolved_face_m(center + 1e-6 * c.spacing_m) - f64::from(index + 1) * c.spacing_m)
                .abs()
                < 1e-12
        );
    }
    assert!((c.resolved_face_m(0.09825) - 0.0975).abs() < 1e-12);
}

#[test]
fn uniform_lattice_sampling_is_bounded_for_awkward_budgets() {
    let LabConfig::Aero(aero) = catalog()
        .into_iter()
        .find(|p| p.id == "aero-sphere")
        .unwrap()
        .config
    else {
        unreachable!()
    };
    for budget in [1, 7, 512, 32768, 131072, 262144] {
        let stride = aero.sample_stride(budget);
        assert!(
            aero.nx.div_ceil(stride) * aero.ny.div_ceil(stride) * aero.nz.div_ceil(stride)
                <= budget
        );
        if stride > 1 {
            let s = stride - 1;
            assert!(aero.nx.div_ceil(s) * aero.ny.div_ceil(s) * aero.nz.div_ceil(s) > budget);
        }
    }
}

#[test]
fn packet_has_exact_layout_and_preserves_same_time_generations() {
    let config = catalog().remove(0).config;
    let meta = FrameMetadata {
        config: &config,
        sequence: 42,
        sampling_generation: 3,
        time_s: 0.125,
        completed_steps: 500,
        seconds_per_step: 0.001,
        budget: 32768,
    };
    let records = [[0.01, 0.02, 0.03, 1.0, 2.0, 3.0, 1030.0, 0.25]];
    let bytes = encode_frame(&meta, &records).unwrap();
    assert_eq!(bytes.len(), 160);
    assert_eq!(&bytes[..4], b"NLM1");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 42);
    assert_eq!(f64::from_le_bytes(bytes[24..32].try_into().unwrap()), 0.125);
    assert_eq!(u32::from_le_bytes(bytes[120..124].try_into().unwrap()), 3);
    assert_eq!(
        f32::from_le_bytes(bytes[152..156].try_into().unwrap()),
        1030.0
    );
    let mut invalid = records;
    invalid[0][3] = f32::NAN;
    assert!(encode_frame(&meta, &invalid).is_err());
}
