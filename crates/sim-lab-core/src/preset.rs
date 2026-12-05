use crate::{AeroConfig, FlipConfig, LabConfig, LiquidConfig};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize)]
pub struct Resolution {
    pub id: &'static str,
    pub label: &'static str,
    pub config: LabConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabPreset {
    pub id: &'static str,
    pub module: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub config: LabConfig,
    pub resolutions: Vec<Resolution>,
    pub bounds_m: [f64; 6],
    pub geometry: Vec<Value>,
    pub limitations: Vec<&'static str>,
    pub validation_status: &'static str,
    pub solver_backend: &'static str,
    pub solver_label: &'static str,
    pub projection_method: Option<&'static str>,
    pub capabilities: Vec<&'static str>,
}

pub fn geometry(config: &LabConfig) -> Vec<Value> {
    let size = config.size_m();
    let mut geometry = Vec::new();
    match config {
        LabConfig::Aero(c) => {
            if c.scenario >= 2 {
                geometry.push(json!({"kind":"box","center":[size[0]*0.5,c.dx_m*0.5,size[2]*0.5],"size":[size[0],c.dx_m,size[2]],"role":"wall"}));
                geometry.push(json!({"kind":"box","center":[size[0]*0.5,size[1]-c.dx_m*0.5,size[2]*0.5],"size":[size[0],c.dx_m,size[2]],"role":"wall"}));
            }
            let center = [0.35 * size[0], 0.5 * size[1], 0.5 * size[2]];
            if c.scenario == 3 {
                geometry.push(json!({"kind":"sphere","center":center,"radius":c.obstacle_radius_m,"role":"obstacle"}));
            }
            if c.scenario == 4 {
                geometry.push(json!({"kind":"foil","center":center,"chord":c.foil_chord_m,"span":c.foil_span_m,"angle_deg":c.foil_angle_deg,"role":"obstacle"}));
            }
        }
        LabConfig::Liquid(c) => {
            return liquid_geometry(c.spacing_m, c.domain_size_m, c.wall_mask, c.scenario);
        }
        LabConfig::LiquidFlip(c) => {
            return liquid_geometry(c.spacing_m, c.domain_size_m, c.wall_mask, c.scenario);
        }
    }
    geometry
}

// Geometry only: no SPH pressure, material, or timestep mapping is inherited
// by the independent projection backend.
fn liquid_geometry(spacing: f64, size: [f64; 3], wall_mask: u32, scenario: u32) -> Vec<Value> {
    let mut geometry = Vec::new();
    let face = |x: f64| spacing * (x / spacing - 0.5 - 1e-9).ceil();
    let resolved_size = size.map(face);
    for axis in 0..3 {
        for upper in 0..2 {
            if wall_mask & (1 << (2 * axis + upper)) == 0 {
                continue;
            }
            let mut center = resolved_size.map(|x| x * 0.5);
            let mut extent = resolved_size;
            center[axis] = if upper == 1 {
                resolved_size[axis] + spacing * 0.5
            } else {
                -spacing * 0.5
            };
            extent[axis] = spacing;
            geometry.push(json!({"kind":"box","center":center,"size":extent,"role":"wall"}));
        }
    }
    if scenario == 2 {
        let thickness = (3.0 * spacing).max(0.035 * size[1]);
        for (height, xmin, xmax, zmin, zmax) in [
            (0.80, 0.0, 0.72, 0.0, 1.0),
            (0.60, 0.0, 1.0, 0.28, 1.0),
            (0.40, 0.28, 1.0, 0.0, 1.0),
            (0.20, 0.0, 1.0, 0.0, 0.72),
        ] {
            let lo = [
                xmin * size[0],
                height * size[1] - thickness * 0.5,
                zmin * size[2],
            ]
            .map(face);
            let hi = [
                xmax * size[0],
                height * size[1] + thickness * 0.5,
                zmax * size[2],
            ]
            .map(face);
            let center = std::array::from_fn::<_, 3, _>(|axis| (lo[axis] + hi[axis]) * 0.5);
            let extent = std::array::from_fn::<_, 3, _>(|axis| hi[axis] - lo[axis]);
            geometry.push(json!({"kind":"box","center":center,"size":extent,"role":"baffle"}));
        }
    }
    geometry
}

/// Model limitations for the actual parameters, including custom sessions.
pub fn limitations(config: &LabConfig) -> Vec<&'static str> {
    let mut limitations = match config {
        LabConfig::Aero(_) => vec![
            "Low-Mach, viscous D3Q19 TRT lattice Boltzmann; not a high-Re aircraft certification model.",
            "Ducts are periodic in streamwise/spanwise directions, with stationary half-way walls and voxelized obstacles.",
            "Resolve geometry and compare grid refinements before interpreting aerodynamic forces.",
        ],
        LabConfig::Liquid(_) => vec![
            "Weakly-compressible SPH with Tait pressure, gravity, viscosity and a resolution-dependent surface-tension discretization; see the numerical validation limits.",
            "Liquid only: ambient air pressure is prescribed; air films, bubbles and noncoalescing droplet rebound are not resolved.",
            "Milk-like properties are a Newtonian approximation; this is not a calibrated dairy emulsion or wetting model.",
            "Acoustic stabilization adds resolution-dependent numerical viscosity which can exceed the specified material viscosity; quantitative splash and drainage rates require dissipation/refinement checks.",
            "Particle and smoothed-surface views reconstruct only streamed samples; sparse sampling can omit thin fluid features. They are not experimentally validated optical surfaces.",
        ],
        LabConfig::LiquidFlip(_) => vec![
            "Experimental incompressible MAC APIC backend with quadratic affine particle/grid transfer and RT0 advection using two projected endpoint fields; projection convergence and reconstructed volume are measured independently of fixed marker inventory.",
            "Density is prescribed, not evolved; zero reported material-density variation is not a passed compressibility test. Mach number is not applicable.",
            "Gravity and viscosity in a closed container with ambient-pressure, unsimulated gas; air films, bubbles and noncoalescing rebound are not resolved.",
            "Pure APIC transfer uses no PIC/FLIP velocity blend. Pressure uses occupied-cell faces, not a resolved subcell interface; transfer and advection introduce numerical error and dissipation. Quantitative drainage requires spatial, marker-count and timestep refinement.",
            "Kinetic energy includes the subparticle affine velocity reservoir. Transfer-only momentum/angular-momentum checks do not prove conservation of the complete wall-bounded, advected trajectory.",
            "Fixed-mass markers are not reseeded or deleted; exact marker mass does not establish reconstructed liquid-volume conservation.",
            "Marker and smoothed-surface previews depict streamed samples, not additional physical geometry or validated optical surfaces.",
        ],
    };
    if matches!(config, LabConfig::Liquid(c) if c.surface_tension_n_m == 0.0) {
        limitations.insert(0, "Gravity/inertial baseline: surface tension is disabled. Thin sheets, droplets and wetting are not a validated water model.");
        limitations.push("Non-capillary sample positions use transport redistribution with density and velocity corrections. This quadrature motion is not physical fluid velocity and is not exactly momentum-conservative.");
    } else if matches!(config, LabConfig::Liquid(_)) {
        limitations.insert(0, "Experimental capillarity: reference checks cover documented isolated-drop cases only; splash morphology, wetting and thin-jet breakup are not quantitatively validated.");
    }
    if let LabConfig::LiquidFlip(c) = config {
        if c.surface_tension_n_m > 0.0 {
            limitations.push("Experimental capillary pressure boundary using a persistent level-set interface transported with the projected flow and locally corrected by escaped liquid and air-side geometric tracers. These corrections change the interface but do not add or remove material mass; their area and volume changes are reported. Curvature is evaluated on the evolving interface, not imposed from an analytic shape. Coarse pressure-boundary location and topology changes introduce error; splash morphology and thin jets are not quantitatively validated.");
            limitations.push("The projected-Hessian curvature stencil has known errors across oblique air gaps two and four grid cells wide. Close sheets and merging necks remain resolution-limited even when pressure, mass and volume checks pass. Surface roots are selected from bounded rays and local grid-edge crossings, not an exact closest-point solve.");
            limitations.push("Surface energy and liquid interface volume are measured from the evolving level set. Transport and local particle corrections are not exactly volume-conservative; geometric volume drift is checked separately from fixed marker mass and the clipped marker-inventory proxy. Distance-field maintenance pins the current zero-surface geometry and repairs only its surrounding values; unlike particle correction, this maintenance cannot move the zero set.");
            if c.scenario == 3 {
                limitations.push("The isolated droplet filters grid-scale noise in the capillary force and applies bounded level-set volume feedback. Diagnostics report both the raw volume error and the signed correction. Total volume control does not ensure local accuracy after breakup.");
            }
            limitations.push("Closed solid walls use a fixed 90-degree reflected scalar contact condition, not a calibrated milk/wetting model. Milk-like density, viscosity and surface tension are a Newtonian approximation.");
        } else {
            limitations.push("Surface tension is disabled; this gravity/inertial baseline is not a capillary milk-drop or noncoalescing rebound model.");
        }
    }
    limitations
}

fn preset(
    id: &'static str,
    title: &'static str,
    description: &'static str,
    config: LabConfig,
) -> LabPreset {
    let refined = match config.clone() {
        LabConfig::Aero(mut c) => {
            c.nx *= 2;
            c.nz *= 2;
            c.ny = if c.scenario >= 2 {
                (c.ny - 2) * 2 + 2
            } else {
                c.ny * 2
            };
            c.dx_m *= 0.5;
            c.dt_s *= 0.5;
            LabConfig::Aero(c)
        }
        LabConfig::Liquid(mut c) => {
            c.spacing_m *= 2.0 / 3.0;
            LabConfig::Liquid(c)
        }
        LabConfig::LiquidFlip(mut c) => {
            c.spacing_m *= 2.0 / 3.0;
            LabConfig::LiquidFlip(c)
        }
    };
    let mut limitations = limitations(&config);
    // Allocation validity does not establish numerical validity at a finer
    // resolution. Advertise only the bounded liquid trajectories tested at
    // that quality; custom configurations remain available for experiments.
    let refinement_available = match id {
        "gravity-maze-flip" => {
            limitations.push("Only the balanced configuration is exposed during initial numerical acceptance; no full-horizon or refined-grid validation is implied by successful initialization.");
            false
        }
        "drop-impact-flip" => {
            limitations.push("Fast uses 1 mm pressure cells. Balanced uses 0.75 mm cells and resolves finer splash detail. Both release the same drop from 60 mm above the pool.");
            false
        }
        "capillary-drop-flip" => {
            limitations.push("Only the balanced incompressible capillary configuration is offered; custom/refined cases require independent complete-trajectory validation.");
            false
        }
        "gravity-maze" => {
            limitations.push("Only the balanced covered maze has passed the documented 0.5 s traversal suite. High resolution is unavailable: the 1 mm refinement halted at 0.303592 s in a provisional numerical stage; the local cause is not yet established.");
            false
        }
        "drop-impact" => {
            limitations.push("The WCSPH reference retains 21 mm release clearance; a 60 mm test exceeded its density and Mach limits at impact. Only the balanced lower-drop impact has passed the documented 0.15 s horizon suite. High resolution is unavailable until its complete impact trajectory passes the same checks.");
            false
        }
        _ => true,
    };
    let mut resolutions = vec![Resolution {
        id: "balanced",
        label: "Balanced",
        config: config.clone(),
    }];
    if let LabConfig::LiquidFlip(mut fast) = config.clone()
        && id == "drop-impact-flip"
    {
        fast.spacing_m = 0.001;
        resolutions.push(Resolution {
            id: "fast",
            label: "Fast · 1 mm cells",
            config: LabConfig::LiquidFlip(fast),
        });
    }
    if refinement_available && refined.validate().is_ok() {
        resolutions.push(Resolution {
            id: "high",
            label: "High",
            config: refined,
        });
    }
    LabPreset {
        id,
        validation_status: if matches!(config, LabConfig::Aero(_)) {
            "reference-tested"
        } else {
            "experimental"
        },
        module: config.module(),
        solver_backend: config.solver_backend(),
        solver_label: config.solver_label(),
        projection_method: config.projection_method(),
        capabilities: config.capabilities(),
        title,
        description,
        bounds_m: config.bounds_m(),
        geometry: geometry(&config),
        config,
        resolutions,
        limitations,
    }
}

pub fn catalog() -> Vec<LabPreset> {
    let mut aero = AeroConfig {
        nx: 96,
        ny: 50,
        nz: 48,
        scenario: 3,
        dx_m: 0.0005,
        dt_s: 0.00015,
        density_kg_m3: 1.225,
        kinematic_viscosity_m2_s: 1.5e-5,
        reference_velocity_m_s: 0.08,
        acceleration_m_s2: [0.0; 3],
        obstacle_radius_m: 0.003,
        foil_chord_m: 0.015,
        foil_span_m: 0.012,
        foil_angle_deg: 12.0,
    };
    let height = f64::from(aero.ny - 2) * aero.dx_m;
    aero.acceleration_m_s2[0] =
        8.0 * aero.kinematic_viscosity_m2_s * aero.reference_velocity_m_s / (height * height);
    let mut wing = aero;
    wing.scenario = 4;
    let vortex = AeroConfig {
        nx: 48,
        ny: 48,
        nz: 48,
        scenario: 0,
        dx_m: 0.0005,
        dt_s: 0.00015,
        reference_velocity_m_s: 0.08,
        acceleration_m_s2: [0.0; 3],
        ..aero
    };
    let liquid = LiquidConfig {
        abi_version: 1,
        scenario: 1,
        max_particles: 500_000,
        max_neighbors: 512,
        max_substeps: 128,
        wall_mask: 55,
        hydrostatic_initialization: 1,
        reserved: 0,
        spacing_m: 0.00075,
        smoothing_length_ratio: 1.5,
        rest_density_kg_m3: 1030.0,
        kinematic_viscosity_m2_s: 2.0e-6,
        surface_tension_n_m: 0.05,
        sound_speed_m_s: 20.0,
        base_dt_s: 0.00025,
        cfl_factor: 0.25,
        gravity_m_s2: [0.0, -9.81, 0.0],
        domain_size_m: [0.06, 0.06, 0.03],
        fluid_min_m: [0.0; 3],
        fluid_max_m: [0.06, 0.015, 0.03],
        initial_velocity_m_s: [0.0; 3],
        droplet_center_m: [0.03, 0.042, 0.015],
        droplet_radius_m: 0.006,
    };
    let maze = LiquidConfig {
        scenario: 2,
        spacing_m: 0.0015,
        sound_speed_m_s: 80.0,
        wall_mask: 63,
        rest_density_kg_m3: 1000.0,
        kinematic_viscosity_m2_s: 1.0e-6,
        surface_tension_n_m: 0.0,
        domain_size_m: [0.08, 0.12, 0.04],
        fluid_min_m: [0.005, 0.101, 0.005],
        fluid_max_m: [0.075, 0.116, 0.035],
        droplet_radius_m: 0.0,
        hydrostatic_initialization: 0,
        ..liquid
    };
    let droplet = LiquidConfig {
        scenario: 3,
        wall_mask: 0,
        gravity_m_s2: [0.0; 3],
        hydrostatic_initialization: 0,
        domain_size_m: [0.03; 3],
        fluid_min_m: [0.0; 3],
        fluid_max_m: [0.0; 3],
        droplet_center_m: [0.015; 3],
        // R/dx=16 matches the strict, wall-free capillary reference fixture.
        droplet_radius_m: 0.008,
        spacing_m: 0.0005,
        sound_speed_m_s: 10.0,
        ..liquid
    };
    let flip_maze = FlipConfig {
        abi_version: 2,
        scenario: 2,
        max_particles: 2_000_000,
        max_substeps: 64,
        wall_mask: 63,
        pressure_max_iterations: 256,
        markers_per_axis: 3,
        reserved: 0,
        spacing_m: maze.spacing_m,
        rest_density_kg_m3: maze.rest_density_kg_m3,
        kinematic_viscosity_m2_s: maze.kinematic_viscosity_m2_s,
        base_dt_s: 0.001,
        cfl_factor: 0.5,
        pressure_tolerance: 1e-5,
        flip_ratio: 0.0,
        volume_warning_fraction: 0.03,
        gravity_m_s2: maze.gravity_m_s2,
        domain_size_m: maze.domain_size_m,
        fluid_min_m: maze.fluid_min_m,
        fluid_max_m: maze.fluid_max_m,
        initial_velocity_m_s: maze.initial_velocity_m_s,
        droplet_center_m: maze.droplet_center_m,
        droplet_radius_m: 0.0,
        surface_tension_n_m: 0.0,
    };
    let flip_impact = FlipConfig {
        scenario: 1,
        max_particles: 4_000_000,
        spacing_m: 0.00075,
        rest_density_kg_m3: liquid.rest_density_kg_m3,
        kinematic_viscosity_m2_s: liquid.kinematic_viscosity_m2_s,
        surface_tension_n_m: liquid.surface_tension_n_m,
        // Independently tested broad pool. The older 30 mm deep tank exposes
        // unresolved wall films and is retained as a failed numerical fixture.
        // 60 mm clearance between the drop bottom and pool. A corresponding
        // higher WCSPH control hit its compressibility limits at impact, so
        // the separate reference preset retains its lower release height.
        domain_size_m: [0.06, 0.096, 0.06],
        fluid_min_m: liquid.fluid_min_m,
        fluid_max_m: [0.06, 0.015, 0.06],
        droplet_center_m: [0.03, 0.081, 0.03],
        droplet_radius_m: liquid.droplet_radius_m,
        ..flip_maze
    };
    let flip_drop = FlipConfig {
        scenario: 3,
        max_particles: 2_000_000,
        spacing_m: 0.0005,
        gravity_m_s2: [0.0; 3],
        domain_size_m: [0.024; 3],
        fluid_min_m: [0.0; 3],
        fluid_max_m: [0.0; 3],
        droplet_center_m: [0.012; 3],
        ..flip_impact
    };
    vec![
        preset(
            "drop-impact",
            "Milk-like drop impact",
            "A milk-like drop falls from 21 mm above the pool in a rectangular tank. This lower-height WCSPH reference passes a documented 0.15 s stability check; splash shape, wetting and rebound are not quantitatively validated.",
            LabConfig::Liquid(liquid),
        ),
        preset(
            "gravity-maze",
            "Covered gravity maze",
            "Four baffles with alternating 3D openings and a rigid transparent cover; surface tension is neglected. The balanced inertial baseline passes the documented 0.5 s interior-traversal check; gas remains an ambient-pressure approximation.",
            LabConfig::Liquid(maze),
        ),
        preset(
            "capillary-drop",
            "Capillary droplet",
            "A resolved, isolated drop in zero gravity. The balanced R/dx=16 case passes the documented static pressure, unwanted-current, shape and conservation checks through 0.15 s.",
            LabConfig::Liquid(droplet),
        ),
        preset(
            "gravity-maze-flip",
            "Incompressible gravity maze",
            "An experimental incompressible MAC APIC liquid traverses the covered three-dimensional maze with 27 affine markers per grid cell. Surface tension is absent; inspect projection, volume and energy warnings before interpreting the motion.",
            LabConfig::LiquidFlip(flip_maze),
        ),
        preset(
            "drop-impact-flip",
            "Incompressible milk-drop impact",
            "A milk-like drop falls from 60 mm above a broad, 60 mm square pool, with surface tension in the CUDA pressure solve and particle-corrected APIC transport. Experimental liquid-only impact; air-film rebound and curved-bowl wetting are not modeled.",
            LabConfig::LiquidFlip(flip_impact),
        ),
        preset(
            "capillary-drop-flip",
            "Incompressible capillary droplet",
            "An isolated milk-like drop in zero gravity tests capillary pressure and unwanted currents. Surface tension acts on the reconstructed interface, not a prescribed spherical shape.",
            LabConfig::LiquidFlip(flip_drop),
        ),
        preset(
            "aero-sphere",
            "Flow around a sphere",
            "Low-speed viscous air flows through a recirculating duct around a resolved spherical obstacle.",
            LabConfig::Aero(aero),
        ),
        preset(
            "aero-foil",
            "Finite-span foil",
            "Inspect pressure and velocity around a symmetric finite-span foil in a low-Reynolds-number recirculating duct.",
            LabConfig::Aero(wing),
        ),
        preset(
            "aero-vortex",
            "Three-dimensional vortex",
            "A periodic Taylor–Green initial velocity field evolves under viscous three-dimensional fluid dynamics.",
            LabConfig::Aero(vortex),
        ),
    ]
}
