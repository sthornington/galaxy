//! Single-thread-owned CUDA solvers. Device state never crosses the web API.
pub use sim_lab_core::{AeroConfig, FlipConfig, LabConfig, LiquidConfig};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    ffi::{c_char, c_int, c_void},
    ptr::NonNull,
};

#[repr(C)]
#[derive(Default)]
struct AeroDiagnostics {
    steps: u64,
    fluid_cells: u64,
    time_s: f64,
    mass_kg: f64,
    kinetic_energy_j: f64,
    max_speed_m_s: f64,
    max_mach: f64,
    min_density_kg_m3: f64,
    max_density_kg_m3: f64,
    mass_relative_error: f64,
    max_divergence_s_inv: f64,
    unstable: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Default)]
struct LiquidDiagnostics {
    abi_version: u32,
    fluid_particles: u32,
    boundary_particles: u32,
    last_substeps: u32,
    max_neighbors_seen: u32,
    status_flags: u32,
    completed_base_steps: u64,
    total_substeps: u64,
    timestep_cap_hits: u64,
    wall_violations: u64,
    time_s: f64,
    last_dt_s: f64,
    acoustic_dt_s: f64,
    acceleration_dt_s: f64,
    viscous_dt_s: f64,
    capillary_dt_s: f64,
    min_density_kg_m3: f64,
    max_density_kg_m3: f64,
    max_relative_density_error: f64,
    mass_kg: f64,
    initial_mass_kg: f64,
    momentum_kg_m_s: [f64; 3],
    kinetic_energy_j: f64,
    max_speed_m_s: f64,
    max_acceleration_m_s2: f64,
    max_mach: f64,
    center_of_mass_m: [f64; 3],
    min_pressure_pa: f64,
    max_pressure_pa: f64,
    max_shift_speed_m_s: f64,
    transport_dt_s: f64,
}

#[repr(C)]
#[derive(Default)]
struct FlipDiagnostics {
    abi_version: u32,
    fluid_particles: u32,
    grid_cells: u32,
    active_cells: u32,
    last_substeps: u32,
    pressure_iterations: u32,
    status_flags: u32,
    reserved: u32,
    completed_base_steps: u64,
    total_substeps: u64,
    pressure_iterations_total: u64,
    wall_violations: u64,
    collision_corrections: u64,
    timestep_cap_hits: u64,
    time_s: f64,
    last_dt_s: f64,
    advective_dt_s: f64,
    gravity_dt_s: f64,
    viscous_dt_s: f64,
    mass_kg: f64,
    initial_mass_kg: f64,
    momentum_kg_m_s: [f64; 3],
    center_of_mass_m: [f64; 3],
    kinetic_energy_j: f64,
    max_speed_m_s: f64,
    pressure_relative_residual: f64,
    max_divergence_s_inv: f64,
    rms_divergence_s_inv: f64,
    deposited_volume_m3: f64,
    reconstructed_volume_m3: f64,
    initial_reconstructed_volume_m3: f64,
    relative_volume_error: f64,
    max_fraction: f64,
    max_wall_normal_speed_m_s: f64,
    min_pressure_pa: f64,
    max_pressure_pa: f64,
    capillary_dt_s: f64,
    surface_area_m2: f64,
    surface_energy_j: f64,
    initial_surface_energy_j: f64,
    max_abs_curvature_m_inv: f64,
    interface_cells: u64,
    curvature_fallback_cells: u64,
    interface_volume_m3: f64,
    initial_interface_volume_m3: f64,
    relative_interface_volume_error: f64,
    pls_negative_escaped: u64,
    pls_positive_escaped: u64,
    pls_corrected_grid_nodes: u64,
    pls_positive_tracers: u64,
    pls_reseeded_positive_tracers: u64,
    pls_negative_undercovered_cells: u64,
    pls_correction_volume_change_m3: f64,
    pls_correction_area_change_m2: f64,
    pls_correction_surface_energy_change_j: f64,
    curvature_estimator_disagreement_cells: u64,
}

#[repr(C)]
#[derive(Default)]
struct DropVolumeDiagnostics {
    raw_relative_error: f64,
    max_abs_raw_relative_error: f64,
    phi_offset_m: f64,
    volume_change_m3: f64,
    net_volume_change_m3: f64,
}

fn flip_warnings(d: &FlipDiagnostics, c: &FlipConfig) -> Vec<String> {
    let mut warnings = Vec::new();
    if d.status_flags & 2048 != 0 || d.pressure_relative_residual > c.pressure_tolerance {
        warnings.push("Pressure projection did not reach its requested residual tolerance; this state is not incompressible to the configured target.".into());
    }
    if d.status_flags & 4096 != 0
        || d.relative_volume_error.abs() > c.volume_warning_fraction
        || d.relative_interface_volume_error.abs() > c.volume_warning_fraction
    {
        warnings.push(format!(
            "The trial exceeded the {:.3}% liquid-volume drift limit.",
            100.0 * c.volume_warning_fraction
        ));
    }
    if d.status_flags & 8192 != 0 || d.last_dt_s * d.max_divergence_s_inv.abs() > 1e-4 {
        warnings.push(
            "Projected velocity divergence exceeded the per-step incompressibility target.".into(),
        );
    }
    if d.wall_violations > 0 || d.status_flags & 8 != 0 {
        warnings.push("A solid-boundary penetration was detected.".into());
    }
    if d.timestep_cap_hits > 0 || d.status_flags & 64 != 0 {
        warnings.push("Adaptive timestep allowance exhausted; the projection solver retained only the accepted physical prefix.".into());
    }
    if d.status_flags & 32768 != 0 {
        warnings.push("Simulated total energy (including reconstructed surface energy when capillarity is enabled) exceeded its allowance after accounting for external work; the solver rejected the energy-increasing trial.".into());
    }
    if d.status_flags & 65536 != 0 {
        warnings.push("The solver could not advance the liquid surface. The last accepted state was retained.".into());
    }
    let other = d.status_flags & !(2048 | 4096 | 8192 | 32768 | 65536 | 8 | 64);
    if other != 0 {
        warnings.push(format!(
            "Incompressible solver reported diagnostic flags {other}; reset before continuing."
        ));
    }
    warnings
}

fn liquid_warnings(d: &LiquidDiagnostics) -> Vec<String> {
    let mut warnings = Vec::new();
    if d.status_flags & 16 != 0 {
        warnings.push(
            "Density error exceeded 2%: this run left the small-compressibility target.".into(),
        );
    }
    if d.status_flags & 32 != 0 {
        warnings.push(
            "Measured liquid Mach exceeded 0.1; increase sound speed with a stable timestep."
                .into(),
        );
    }
    if d.status_flags & 128 != 0 {
        warnings.push("Capillary curvature is unresolved on part of the interface; refine the liquid spacing before interpreting this surface.".into());
    }
    if d.status_flags & 1024 != 0 {
        warnings.push("Particle transport is unresolved in an under-supported liquid region; refine the spacing before continuing.".into());
    }
    if d.wall_violations > 0 || d.status_flags & 8 != 0 {
        warnings.push("A solid-boundary penetration was detected.".into());
    }
    if d.timestep_cap_hits > 0 || d.status_flags & 64 != 0 {
        warnings.push("Adaptive timestep allowance exhausted; integration stopped rather than enlarging its step.".into());
    }
    // A newly introduced native flag must never silently bypass server-side
    // warning auto-pause while this adapter awaits a more specific message.
    let other = d.status_flags & !(8 | 16 | 32 | 64 | 128 | 1024);
    if other != 0 {
        warnings.push(format!(
            "Liquid solver reported diagnostic flags {other}; reset this run before continuing."
        ));
    }
    warnings
}

unsafe extern "C" {
    fn aero_create(
        config: *const AeroConfig,
        handle: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn aero_advance(
        handle: *mut c_void,
        steps: u32,
        diag: *mut AeroDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn aero_diagnostics(
        handle: *mut c_void,
        diag: *mut AeroDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn aero_sample(
        handle: *mut c_void,
        records: *mut f32,
        capacity: usize,
        written: *mut usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn aero_download(
        handle: *mut c_void,
        records: *mut f32,
        capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn aero_destroy(handle: *mut c_void);
    fn lab_liquid_create(
        config: *const LiquidConfig,
        handle: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_liquid_impulse(
        handle: *mut c_void,
        center: *const f64,
        direction: *const f64,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_impulse(
        handle: *mut c_void,
        center: *const f64,
        direction: *const f64,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_liquid_advance(
        handle: *mut c_void,
        steps: u32,
        diag: *mut LiquidDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_liquid_diagnostics(
        handle: *mut c_void,
        diag: *mut LiquidDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_liquid_sample(
        handle: *mut c_void,
        capacity: u32,
        records: *mut f32,
        written: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn lab_liquid_destroy(handle: *mut c_void);
    fn lab_liquid_geometry(
        config: *const LiquidConfig,
        capacity: u32,
        boxes: *mut f64,
        written: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn lab_flip_create(
        config: *const FlipConfig,
        handle: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_advance(
        handle: *mut c_void,
        steps: u32,
        diag: *mut FlipDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_diagnostics(
        handle: *mut c_void,
        diag: *mut FlipDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_drop_volume(
        handle: *mut c_void,
        out: *mut DropVolumeDiagnostics,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_sample(
        handle: *mut c_void,
        capacity: u32,
        records: *mut f32,
        written: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn lab_flip_surface(
        handle: *mut c_void,
        out: *mut u8,
        cells: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn lab_flip_destroy(handle: *mut c_void);
    fn lab_flip_geometry(
        config: *const FlipConfig,
        capacity: u32,
        boxes: *mut f64,
        written: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
}

/// Flat, SI-valued diagnostics. Module-specific fields are absent when inapplicable.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LabDiagnostics {
    pub time_s: f64,
    pub completed_steps: u64,
    pub mass_kg: f64,
    pub mass_relative_error: f64,
    pub kinetic_energy_j: f64,
    pub max_speed_m_s: f64,
    pub max_mach: f64,
    pub min_density_kg_m3: f64,
    pub max_density_kg_m3: f64,
    pub max_relative_density_error: f64,
    pub warnings: Vec<String>,
    #[serde(flatten)]
    pub details: BTreeMap<String, Value>,
}

/// A native numerical failure with a trustworthy clock but possibly invalid
/// field reductions. The caller must retain last-valid field telemetry as such.
#[derive(Debug)]
pub struct LabAdvanceError {
    pub time_s: f64,
    pub completed_steps: u64,
    error: anyhow::Error,
}
impl std::fmt::Display for LabAdvanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}; actual CUDA clock {} s / {} completed steps",
            self.error, self.time_s, self.completed_steps
        )
    }
}
impl std::error::Error for LabAdvanceError {}
impl LabAdvanceError {
    pub fn new(time_s: f64, completed_steps: u64, error: anyhow::Error) -> Self {
        Self {
            time_s,
            completed_steps,
            error,
        }
    }
}

fn details(value: Value) -> BTreeMap<String, Value> {
    value
        .as_object()
        .expect("literal object")
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn flip_details(c: &FlipConfig, d: &FlipDiagnostics) -> BTreeMap<String, Value> {
    let limit = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
    let mut fields = details(json!({
        "solver_backend":"cuda_mac_apic","projection_method":"mac_mgpcg",
        "pressure_preconditioner":"aggregation_vcycle",
        "multigrid_pre_sweeps":2,"multigrid_post_sweeps":2,
        "multigrid_jacobi_weight":2.0/3.0,"multigrid_coarse_sweeps":64,
        "transfer_scheme":"quadratic_apic","advection_scheme":"rt0_projected_midpoint",
        "pressure_surface":if c.surface_tension_n_m > 0.0 {"level_set_with_occupied_surface_cells"} else {"occupied_cell_faces"},
        "kinetic_energy_includes_affine":true,
        "compressibility_model":"incompressible","density_is_prescribed":true,"mach_applicable":false,
        "projection_diagnostics_epoch":"last_projected_grid",
        "volume_reconstruction":"clamped_normalized_cic_marker_inventory",
        "marker_spacing_m":c.spacing_m/f64::from(c.markers_per_axis)
    }));
    fields.extend(details(json!({
        "fluid_particles":d.fluid_particles,"grid_cells":d.grid_cells,"active_cells":d.active_cells,
        "last_substeps":d.last_substeps,"total_substeps":d.total_substeps,"status_flags":d.status_flags,
        "pressure_iterations":d.pressure_iterations,"pressure_iterations_total":d.pressure_iterations_total,
        "pressure_relative_residual":d.pressure_relative_residual,"pressure_tolerance":c.pressure_tolerance,
        "effective_pressure_tolerance":if c.surface_tension_n_m > 0.0 {c.pressure_tolerance.min(1e-7)} else {c.pressure_tolerance},
        "max_divergence_s_inv":d.max_divergence_s_inv,"rms_divergence_s_inv":d.rms_divergence_s_inv,
        "max_dimensionless_divergence":d.last_dt_s*d.max_divergence_s_inv,
        "deposited_volume_m3":d.deposited_volume_m3,"reconstructed_volume_m3":d.reconstructed_volume_m3,
        "initial_reconstructed_volume_m3":d.initial_reconstructed_volume_m3,"relative_volume_error":d.relative_volume_error,
        "volume_warning_fraction":c.volume_warning_fraction,"max_fraction":d.max_fraction,
        "wall_violations":d.wall_violations,"collision_corrections":d.collision_corrections,"timestep_cap_hits":d.timestep_cap_hits,
        "max_wall_normal_speed_m_s":d.max_wall_normal_speed_m_s,"last_dt_s":d.last_dt_s,
        "advective_dt_s":limit(d.advective_dt_s),"gravity_dt_s":limit(d.gravity_dt_s),"viscous_dt_s":limit(d.viscous_dt_s),
        "momentum_kg_m_s":d.momentum_kg_m_s,"center_of_mass_m":d.center_of_mass_m,
        "min_pressure_pa":d.min_pressure_pa,"max_pressure_pa":d.max_pressure_pa
    })));
    fields.extend(details(json!({
        "surface_tension_n_m":c.surface_tension_n_m,
        "capillary_dt_s":limit(d.capillary_dt_s),
        "surface_area_m2":d.surface_area_m2,
        "surface_energy_j":d.surface_energy_j,
        "initial_surface_energy_j":d.initial_surface_energy_j,
        "max_abs_curvature_m_inv":d.max_abs_curvature_m_inv,
        "interface_cells":d.interface_cells,
        "curvature_fallback_cells":d.curvature_fallback_cells
    })));
    fields.extend(details(json!({
        "native_diagnostics_abi_version":d.abi_version,
        "interface_volume_m3":d.interface_volume_m3,
        "initial_interface_volume_m3":d.initial_interface_volume_m3,
        "relative_interface_volume_error":d.relative_interface_volume_error
    })));
    if c.surface_tension_n_m > 0.0 {
        fields.extend(details(json!({
            "capillary_method":"pressure_jump_boundary",
            "interface_reconstruction":"particle_corrected_advected_level_set",
            "interface_particle_correction":"two_sign_escaped_particle_level_set",
            "interface_correction_changes_zero_set":true,
            "curvature_method":"root_projected_hessian",
            "curvature_projected_hessian_cells":d.interface_cells,
            "curvature_stencil":"cartesian_19_sample_matched_centered_derivatives",
            "curvature_fallback_counter_meaning":"unused_no_curvature_fallback",
            "curvature_estimator_disagreement_cells":d.curvature_estimator_disagreement_cells,
            "curvature_estimator_disagreement_cosine":0.5,
            "curvature_estimator_disagreement_is_rejection":false,
            "surface_root_search":"nearest_of_bounded_rays_and_grid_edge_crossings",
            "surface_root_edge_inventory":"transverse_grid_edge_crossings_in_three_cell_ball",
            "surface_root_isolation":"piecewise_trilinear_cubic",
            "surface_root_max_distance_cells":3,
            "surface_root_is_exact_closest_point":false,
            "surface_root_gradient":"symmetric_trace_at_exact_interpolation_knots",
            "surface_root_crossing":"conditioned_entering_and_exiting_derivatives",
            "interface_volume_method":"marching_tetrahedra",
            "interface_rebuilt_from_markers":false,
            "interface_distance_maintenance":"pinned_zero_set_eikonal_tail",
            "interface_distance_band_cells":8,
            "interface_distance_sweeps":24,
            "interface_distance_residual_limit_cells":0.001,
            "interface_distance_preserves_zero_cuts":true,
            "surface_area_method":"marching_tetrahedra",
            "wall_contact_angle_deg":90,
            "total_energy_includes_surface":true
        })));
        fields.extend(details(json!({
            "pls_diagnostics_epoch":"last_accepted_substep",
            "pls_counts_unique_across_correction_passes":true,
            "pls_correction_deltas_exclude_transport_and_maintenance":true,
            "pls_negative_escaped":d.pls_negative_escaped,
            "pls_positive_escaped":d.pls_positive_escaped,
            "pls_corrected_grid_nodes":d.pls_corrected_grid_nodes,
            "pls_positive_tracers":d.pls_positive_tracers,
            "pls_reseeded_positive_tracers":d.pls_reseeded_positive_tracers,
            "pls_negative_undercovered_cells":d.pls_negative_undercovered_cells,
            "pls_correction_volume_change_m3":d.pls_correction_volume_change_m3,
            "pls_correction_area_change_m2":d.pls_correction_area_change_m2,
            "pls_correction_surface_energy_change_j":d.pls_correction_surface_energy_change_j
        })));
    }
    fields
}
fn finite(values: &[f64]) -> Result<()> {
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "non-finite CUDA diagnostic"
    );
    Ok(())
}
fn status(code: c_int, error: &[c_char]) -> Result<()> {
    if code != 0 {
        // Native ABI promises termination; bound the read even on an ABI regression.
        let bytes: Vec<u8> = error
            .iter()
            .map(|x| x.to_ne_bytes()[0])
            .take_while(|x| *x != 0)
            .collect();
        bail!(
            "CUDA numerical lab: {} (code {code})",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(())
}

/// A local velocity kick in world coordinates. The solver sets its radius and strength.
#[derive(Debug, Copy, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiquidImpulse {
    pub center_m: [f64; 3],
    pub direction: [f64; 3],
}

impl LiquidImpulse {
    pub fn validate(&self, config: &LabConfig) -> Result<()> {
        ensure!(
            !matches!(config, LabConfig::Aero(_)),
            "impulses require a liquid session"
        );
        let bounds = config.bounds_m();
        for (axis, value) in self.center_m.iter().enumerate() {
            ensure!(
                (bounds[axis]..=bounds[axis + 3]).contains(value),
                "impulse outside liquid domain"
            );
        }
        let norm2: f64 = self.direction.iter().map(|x| x * x).sum();
        ensure!(
            (norm2 - 1.0).abs() <= 1e-4,
            "impulse requires a unit direction"
        );
        Ok(())
    }
}

/// Not Send/Sync: create, operate, and destroy on the same dedicated owner thread.
pub struct GpuLab {
    handle: NonNull<c_void>,
    config: LabConfig,
}

impl GpuLab {
    pub fn new(config: &LabConfig) -> Result<Self> {
        config.validate()?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0; 2048];
        let code = unsafe {
            match config {
                LabConfig::Aero(c) => aero_create(c, &mut handle, error.as_mut_ptr(), error.len()),
                LabConfig::Liquid(c) => {
                    lab_liquid_create(c, &mut handle, error.as_mut_ptr(), error.len())
                }
                LabConfig::LiquidFlip(c) => {
                    lab_flip_create(c, &mut handle, error.as_mut_ptr(), error.len())
                }
            }
        };
        status(code, &error)?;
        Ok(Self {
            handle: NonNull::new(handle)
                .ok_or_else(|| anyhow::anyhow!("CUDA returned a null solver"))?,
            config: config.clone(),
        })
    }
    pub fn config(&self) -> &LabConfig {
        &self.config
    }
    pub fn impulse(&mut self, impulse: LiquidImpulse) -> Result<()> {
        impulse.validate(&self.config)?;
        let apply = match &self.config {
            LabConfig::Liquid(_) => lab_liquid_impulse,
            LabConfig::LiquidFlip(_) => lab_flip_impulse,
            LabConfig::Aero(_) => bail!("impulses require a liquid session"),
        };
        let mut error = [0; 2048];
        let code = unsafe {
            apply(
                self.handle.as_ptr(),
                impulse.center_m.as_ptr(),
                impulse.direction.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        status(code, &error)
    }
    pub fn advance(&mut self, steps: u32) -> Result<LabDiagnostics> {
        ensure!((1..=1024).contains(&steps), "batch steps must be 1..=1024");
        self.read_diagnostics(Some(steps))
    }
    pub fn diagnostics(&mut self) -> Result<LabDiagnostics> {
        self.read_diagnostics(None)
    }
    fn read_diagnostics(&mut self, steps: Option<u32>) -> Result<LabDiagnostics> {
        let mut error = [0; 2048];
        match &self.config {
            LabConfig::Aero(c) => {
                let mut d = AeroDiagnostics::default();
                let code = unsafe {
                    if let Some(n) = steps {
                        aero_advance(
                            self.handle.as_ptr(),
                            n,
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    } else {
                        aero_diagnostics(
                            self.handle.as_ptr(),
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    }
                };
                if let Err(error) = status(code, &error) {
                    if steps.is_some() && d.unstable & 4 != 0 && d.time_s.is_finite() {
                        return Err(LabAdvanceError {
                            time_s: d.time_s,
                            completed_steps: d.steps,
                            error,
                        }
                        .into());
                    }
                    return Err(error);
                }
                finite(&[
                    d.time_s,
                    d.mass_kg,
                    d.kinetic_energy_j,
                    d.max_speed_m_s,
                    d.max_mach,
                    d.min_density_kg_m3,
                    d.max_density_kg_m3,
                    d.mass_relative_error,
                    d.max_divergence_s_inv,
                ])?;
                let mut warnings = Vec::new();
                if d.unstable & 1 != 0 {
                    warnings.push(
                        "Measured lattice Mach exceeds 0.15: weak-compressibility validity limit."
                            .into(),
                    );
                }
                if d.unstable & 2 != 0 {
                    warnings.push("Density departed more than 5% from reference: refine the time/space mapping.".into());
                }
                if d.unstable & 4 != 0 {
                    warnings.push("Solver encountered an invalid numerical state.".into());
                }
                let length = match c.scenario {
                    3 => 2.0 * c.obstacle_radius_m,
                    4 => c.foil_chord_m,
                    2 => f64::from(c.ny - 2) * c.dx_m,
                    _ => f64::from(c.ny) * c.dx_m,
                };
                Ok(LabDiagnostics {
                    time_s: d.time_s,
                    completed_steps: d.steps,
                    mass_kg: d.mass_kg,
                    mass_relative_error: d.mass_relative_error,
                    kinetic_energy_j: d.kinetic_energy_j,
                    max_speed_m_s: d.max_speed_m_s,
                    max_mach: d.max_mach,
                    min_density_kg_m3: d.min_density_kg_m3,
                    max_density_kg_m3: d.max_density_kg_m3,
                    max_relative_density_error: ((d.min_density_kg_m3 / c.density_kg_m3 - 1.0)
                        .abs())
                    .max((d.max_density_kg_m3 / c.density_kg_m3 - 1.0).abs()),
                    warnings,
                    details: details(
                        json!({"fluid_cells":d.fluid_cells,"max_divergence_s_inv":d.max_divergence_s_inv,"status_flags":d.unstable,"tau_even":c.tau_even(),"reference_reynolds":c.reference_velocity_m_s.abs()*length/c.kinematic_viscosity_m2_s,"reynolds_length_m":length,"reynolds_velocity_m_s":c.reference_velocity_m_s}),
                    ),
                })
            }
            LabConfig::LiquidFlip(c) => {
                let mut d = FlipDiagnostics::default();
                let code = unsafe {
                    if let Some(n) = steps {
                        lab_flip_advance(
                            self.handle.as_ptr(),
                            n,
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    } else {
                        lab_flip_diagnostics(
                            self.handle.as_ptr(),
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    }
                };
                if let Err(error) = status(code, &error) {
                    if steps.is_some()
                        && d.abi_version == 4
                        && d.time_s.is_finite()
                        && d.time_s >= 0.0
                    {
                        return Err(
                            LabAdvanceError::new(d.time_s, d.completed_base_steps, error).into(),
                        );
                    }
                    return Err(error);
                }
                ensure!(
                    d.abi_version == 4 && d.reserved == 0,
                    "unsupported FLIP diagnostic ABI"
                );
                ensure!(
                    d.status_flags & 512 == 0,
                    "FLIP field telemetry is unavailable at the current physical epoch"
                );
                finite(&[
                    d.time_s,
                    d.last_dt_s,
                    d.mass_kg,
                    d.initial_mass_kg,
                    d.kinetic_energy_j,
                    d.max_speed_m_s,
                    d.pressure_relative_residual,
                    d.max_divergence_s_inv,
                    d.rms_divergence_s_inv,
                    d.deposited_volume_m3,
                    d.reconstructed_volume_m3,
                    d.initial_reconstructed_volume_m3,
                    d.relative_volume_error,
                    d.max_fraction,
                    d.max_wall_normal_speed_m_s,
                    d.min_pressure_pa,
                    d.max_pressure_pa,
                    d.capillary_dt_s,
                    d.surface_area_m2,
                    d.surface_energy_j,
                    d.initial_surface_energy_j,
                    d.max_abs_curvature_m_inv,
                    d.interface_volume_m3,
                    d.initial_interface_volume_m3,
                    d.relative_interface_volume_error,
                    d.pls_correction_volume_change_m3,
                    d.pls_correction_area_change_m2,
                    d.pls_correction_surface_energy_change_j,
                ])?;
                finite(&d.momentum_kg_m_s)?;
                finite(&d.center_of_mass_m)?;
                ensure!(
                    d.initial_mass_kg > 0.0
                        && d.mass_kg > 0.0
                        && d.time_s >= 0.0
                        && d.last_dt_s >= 0.0,
                    "invalid FLIP physical mass/clock"
                );
                ensure!(
                    d.fluid_particles > 0
                        && d.fluid_particles <= c.max_particles
                        && u64::from(d.grid_cells) == c.cells()
                        && d.active_cells <= d.grid_cells,
                    "invalid FLIP grid/marker counts"
                );
                ensure!(
                    d.pressure_relative_residual >= 0.0
                        && d.max_divergence_s_inv >= 0.0
                        && d.rms_divergence_s_inv >= 0.0
                        && d.deposited_volume_m3 >= 0.0
                        && d.reconstructed_volume_m3 >= 0.0
                        && d.initial_reconstructed_volume_m3 > 0.0,
                    "invalid FLIP projection/volume diagnostics"
                );
                ensure!(
                    d.capillary_dt_s > 0.0
                        && d.surface_area_m2 >= 0.0
                        && d.surface_energy_j >= 0.0
                        && d.initial_surface_energy_j >= 0.0
                        && d.max_abs_curvature_m_inv >= 0.0
                        && d.interface_volume_m3 >= 0.0
                        && d.initial_interface_volume_m3 >= 0.0
                        && (c.surface_tension_n_m == 0.0
                            || (d.interface_volume_m3 > 0.0
                                && d.initial_interface_volume_m3 > 0.0))
                        && d.curvature_fallback_cells <= d.interface_cells
                        && d.interface_cells <= u64::from(d.grid_cells),
                    "invalid MAC APIC capillary diagnostics"
                );
                if c.surface_tension_n_m > 0.0 {
                    ensure!(
                        d.pls_negative_escaped <= u64::from(d.fluid_particles)
                            && d.pls_positive_tracers <= 4_000_000
                            && d.pls_positive_escaped <= d.pls_positive_tracers
                            && d.pls_reseeded_positive_tracers <= d.pls_positive_tracers
                            && d.pls_corrected_grid_nodes <= u64::from(d.grid_cells)
                            && d.pls_negative_undercovered_cells <= u64::from(d.grid_cells)
                            && (d.pls_correction_surface_energy_change_j
                                - c.surface_tension_n_m * d.pls_correction_area_change_m2)
                                .abs()
                                <= 1e-14 + 1e-10 * d.pls_correction_surface_energy_change_j.abs(),
                        "inconsistent particle-level-set correction diagnostics"
                    );
                    if d.pls_corrected_grid_nodes == 0 {
                        ensure!(
                            d.pls_correction_volume_change_m3 == 0.0
                                && d.pls_correction_area_change_m2 == 0.0
                                && d.pls_correction_surface_energy_change_j == 0.0,
                            "nonzero geometric correction without changed grid nodes"
                        );
                    } else {
                        ensure!(
                            d.pls_negative_escaped + d.pls_positive_escaped > 0,
                            "particle-level-set correction without escaped tracers"
                        );
                    }
                    ensure!(
                        d.curvature_fallback_cells == 0,
                        "unexpected fallback count for projected-Hessian capillarity"
                    );
                    ensure!(
                        d.curvature_estimator_disagreement_cells <= d.interface_cells,
                        "invalid projected-Hessian resolution telemetry"
                    );
                    let grid_volume = c.cells() as f64 * c.spacing_m.powi(3);
                    ensure!(
                        d.interface_volume_m3 <= grid_volume * (1.0 + 1e-6)
                            && d.initial_interface_volume_m3 <= grid_volume * (1.0 + 1e-6)
                            && (d.interface_volume_m3 / d.initial_interface_volume_m3
                                - 1.0
                                - d.relative_interface_volume_error)
                                .abs()
                                <= 1e-10,
                        "inconsistent independent interface-volume diagnostics"
                    );
                }
                let mut fields = flip_details(c, &d);
                if c.scenario == 3 && c.surface_tension_n_m > 0.0 {
                    let mut v = DropVolumeDiagnostics::default();
                    let code = unsafe {
                        lab_flip_drop_volume(
                            self.handle.as_ptr(),
                            &mut v,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    };
                    status(code, &error)?;
                    finite(&[
                        v.raw_relative_error,
                        v.max_abs_raw_relative_error,
                        v.phi_offset_m,
                        v.volume_change_m3,
                        v.net_volume_change_m3,
                    ])?;
                    fields.extend(details(json!({
                        "curvature_prefilter":"binomial_3x3x3_at_raw_interface_root",
                        "interface_volume_control":"bounded_level_set_offset",
                        "raw_interface_volume_error":v.raw_relative_error,
                        "max_abs_raw_interface_volume_error":v.max_abs_raw_relative_error,
                        "interface_volume_offset_m":v.phi_offset_m,
                        "interface_volume_adjustment_m3":v.volume_change_m3,
                        "net_interface_volume_adjustment_m3":v.net_volume_change_m3
                    })));
                }
                Ok(LabDiagnostics {
                    time_s: d.time_s,
                    completed_steps: d.completed_base_steps,
                    mass_kg: d.mass_kg,
                    mass_relative_error: (d.mass_kg - d.initial_mass_kg) / d.initial_mass_kg,
                    kinetic_energy_j: d.kinetic_energy_j,
                    max_speed_m_s: d.max_speed_m_s,
                    // Compatibility fields are explicitly marked inapplicable;
                    // these zeros are not numerical acceptance measurements.
                    max_mach: 0.0,
                    min_density_kg_m3: c.rest_density_kg_m3,
                    max_density_kg_m3: c.rest_density_kg_m3,
                    max_relative_density_error: 0.0,
                    warnings: flip_warnings(&d, c),
                    details: fields,
                })
            }
            LabConfig::Liquid(_) => {
                let mut d = LiquidDiagnostics::default();
                let code = unsafe {
                    if let Some(n) = steps {
                        lab_liquid_advance(
                            self.handle.as_ptr(),
                            n,
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    } else {
                        lab_liquid_diagnostics(
                            self.handle.as_ptr(),
                            &mut d,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    }
                };
                if let Err(error) = status(code, &error) {
                    if steps.is_some() && d.abi_version == 2 && d.time_s.is_finite() {
                        return Err(
                            LabAdvanceError::new(d.time_s, d.completed_base_steps, error).into(),
                        );
                    }
                    return Err(error);
                }
                ensure!(d.abi_version == 2, "unsupported liquid diagnostic ABI");
                ensure!(
                    d.status_flags & 512 == 0,
                    "liquid field telemetry is unavailable at the current physical epoch"
                );
                finite(&[
                    d.time_s,
                    d.last_dt_s,
                    d.min_density_kg_m3,
                    d.max_density_kg_m3,
                    d.max_relative_density_error,
                    d.mass_kg,
                    d.initial_mass_kg,
                    d.kinetic_energy_j,
                    d.max_speed_m_s,
                    d.max_acceleration_m_s2,
                    d.max_mach,
                    d.min_pressure_pa,
                    d.max_pressure_pa,
                    d.max_shift_speed_m_s,
                ])?;
                finite(&d.momentum_kg_m_s)?;
                finite(&d.center_of_mass_m)?;
                let warnings = liquid_warnings(&d);
                // Infinite inactive restrictions (zero viscosity/surface tension) are
                // represented as null, not a fictitious finite numerical limit.
                let limit = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
                Ok(LabDiagnostics {
                    time_s: d.time_s,
                    completed_steps: d.completed_base_steps,
                    mass_kg: d.mass_kg,
                    mass_relative_error: if d.initial_mass_kg > 0.0 {
                        (d.mass_kg - d.initial_mass_kg) / d.initial_mass_kg
                    } else {
                        0.0
                    },
                    kinetic_energy_j: d.kinetic_energy_j,
                    max_speed_m_s: d.max_speed_m_s,
                    max_mach: d.max_mach,
                    min_density_kg_m3: d.min_density_kg_m3,
                    max_density_kg_m3: d.max_density_kg_m3,
                    max_relative_density_error: d.max_relative_density_error,
                    warnings,
                    details: details(
                        json!({"fluid_particles":d.fluid_particles,"boundary_particles":d.boundary_particles,"last_substeps":d.last_substeps,"total_substeps":d.total_substeps,"max_neighbors_seen":d.max_neighbors_seen,"status_flags":d.status_flags,"timestep_cap_hits":d.timestep_cap_hits,"wall_violations":d.wall_violations,"last_dt_s":d.last_dt_s,"acoustic_dt_s":limit(d.acoustic_dt_s),"acceleration_dt_s":limit(d.acceleration_dt_s),"viscous_dt_s":limit(d.viscous_dt_s),"capillary_dt_s":limit(d.capillary_dt_s),"transport_dt_s":limit(d.transport_dt_s),"max_shift_speed_m_s":d.max_shift_speed_m_s,"momentum_kg_m_s":d.momentum_kg_m_s,"center_of_mass_m":d.center_of_mass_m,"max_acceleration_m_s2":d.max_acceleration_m_s2,"min_pressure_pa":d.min_pressure_pa,"max_pressure_pa":d.max_pressure_pa}),
                    ),
                })
            }
        }
    }
    pub fn append_surface(&mut self, packet: &mut Vec<u8>) -> Result<()> {
        let LabConfig::LiquidFlip(config) = &self.config else {
            return Ok(());
        };
        if config.surface_tension_n_m <= 0.0 {
            return Ok(());
        }
        let dims = config.grid_size();
        let cells = config.cells() as usize;
        packet.reserve(16 + cells);
        packet.extend_from_slice(b"LSV1");
        for n in dims {
            packet.extend_from_slice(&n.to_le_bytes());
        }
        let start = packet.len();
        packet.resize(start + cells, 0);
        let mut error = [0; 2048];
        status(
            unsafe {
                lab_flip_surface(
                    self.handle.as_ptr(),
                    packet[start..].as_mut_ptr(),
                    cells,
                    error.as_mut_ptr(),
                    error.len(),
                )
            },
            &error,
        )
    }

    pub fn sample(&mut self, budget: u32) -> Result<Vec<[f32; 8]>> {
        ensure!(
            (1..=sim_lab_core::config::MAX_PREVIEW_RECORDS).contains(&budget),
            "preview budget out of range"
        );
        let mut records = vec![[0.0_f32; 8]; budget as usize];
        let mut error = [0; 2048];
        let count = match self.config {
            LabConfig::Aero(_) => {
                let mut count = 0_usize;
                status(
                    unsafe {
                        aero_sample(
                            self.handle.as_ptr(),
                            records.as_mut_ptr().cast(),
                            records.len(),
                            &mut count,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    },
                    &error,
                )?;
                count
            }
            LabConfig::Liquid(_) => {
                let mut count = 0_u32;
                status(
                    unsafe {
                        lab_liquid_sample(
                            self.handle.as_ptr(),
                            budget,
                            records.as_mut_ptr().cast(),
                            &mut count,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    },
                    &error,
                )?;
                count as usize
            }
            LabConfig::LiquidFlip(_) => {
                let mut count = 0_u32;
                status(
                    unsafe {
                        lab_flip_sample(
                            self.handle.as_ptr(),
                            budget,
                            records.as_mut_ptr().cast(),
                            &mut count,
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    },
                    &error,
                )?;
                count as usize
            }
        };
        ensure!(
            count <= records.len(),
            "native preview count exceeds capacity"
        );
        records.truncate(count);
        ensure!(
            records.iter().flatten().all(|v| v.is_finite()),
            "native preview contains non-finite state"
        );
        Ok(records)
    }
    /// Full Eulerian field for offline numerical validation, never the stream path.
    pub fn download_aero(&mut self) -> Result<Vec<[f32; 8]>> {
        let LabConfig::Aero(c) = &self.config else {
            bail!("full lattice readback requires aero solver")
        };
        let mut records = vec![[0.0_f32; 8]; c.cells() as usize];
        let mut error = [0; 2048];
        status(
            unsafe {
                aero_download(
                    self.handle.as_ptr(),
                    records.as_mut_ptr().cast(),
                    records.len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            },
            &error,
        )?;
        ensure!(
            records.iter().flatten().all(|v| v.is_finite()),
            "non-finite lattice state"
        );
        Ok(records)
    }
}
impl Drop for GpuLab {
    fn drop(&mut self) {
        unsafe {
            match self.config {
                LabConfig::Aero(_) => aero_destroy(self.handle.as_ptr()),
                LabConfig::Liquid(_) => lab_liquid_destroy(self.handle.as_ptr()),
                LabConfig::LiquidFlip(_) => lab_flip_destroy(self.handle.as_ptr()),
            }
        }
    }
}

/// CPU-only native geometry contract, also used to test Rust renderer metadata.
pub fn liquid_obstacle_bounds(config: &LiquidConfig) -> Result<Vec<[f64; 6]>> {
    config.validate()?;
    let mut boxes = vec![[0.0; 6]; 4];
    let mut written = 0;
    let mut error = [0; 2048];
    status(
        unsafe {
            lab_liquid_geometry(
                config,
                4,
                boxes.as_mut_ptr().cast(),
                &mut written,
                error.as_mut_ptr(),
                error.len(),
            )
        },
        &error,
    )?;
    ensure!(written <= 4, "invalid native maze geometry count");
    boxes.truncate(written as usize);
    Ok(boxes)
}

/// CPU-only native projection geometry, not a CUDA initialization.
pub fn flip_obstacle_bounds(config: &FlipConfig) -> Result<Vec<[f64; 6]>> {
    config.validate()?;
    let mut boxes = vec![[0.0; 6]; 4];
    let mut written = 0;
    let mut error = [0; 2048];
    status(
        unsafe {
            lab_flip_geometry(
                config,
                4,
                boxes.as_mut_ptr().cast(),
                &mut written,
                error.as_mut_ptr(),
                error.len(),
            )
        },
        &error,
    )?;
    ensure!(written <= 4, "invalid native FLIP geometry count");
    boxes.truncate(written as usize);
    Ok(boxes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_liquid_status_bit_prevents_silent_continuation() {
        assert!(liquid_warnings(&LiquidDiagnostics::default()).is_empty());
        for bit in 0..32 {
            let diagnostics = LiquidDiagnostics {
                status_flags: 1 << bit,
                ..LiquidDiagnostics::default()
            };
            assert!(
                !liquid_warnings(&diagnostics).is_empty(),
                "unhandled bit {bit}"
            );
        }
        let diagnostics = LiquidDiagnostics {
            status_flags: 1024,
            ..LiquidDiagnostics::default()
        };
        assert!(liquid_warnings(&diagnostics)[0].contains("Particle transport"));
    }
    #[test]
    fn liquid_counter_warnings_survive_missing_status_bits() {
        for diagnostics in [
            LiquidDiagnostics {
                wall_violations: 1,
                ..LiquidDiagnostics::default()
            },
            LiquidDiagnostics {
                timestep_cap_hits: 1,
                ..LiquidDiagnostics::default()
            },
        ] {
            assert_eq!(liquid_warnings(&diagnostics).len(), 1);
        }
    }
    #[test]
    fn diagnostic_abi_layouts() {
        assert_eq!(std::mem::size_of::<AeroDiagnostics>(), 96);
        assert_eq!(std::mem::size_of::<LiquidDiagnostics>(), 256);
        assert_eq!(std::mem::size_of::<FlipDiagnostics>(), 448);
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, pls_negative_escaped),
            368
        );
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, pls_correction_volume_change_m3),
            416
        );
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, pls_correction_surface_energy_change_j),
            432
        );
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, curvature_estimator_disagreement_cells),
            440
        );
        assert_eq!(std::mem::offset_of!(FlipDiagnostics, time_s), 80);
        assert_eq!(std::mem::offset_of!(FlipDiagnostics, max_pressure_pa), 280);
        assert_eq!(std::mem::offset_of!(FlipDiagnostics, capillary_dt_s), 288);
        assert_eq!(std::mem::offset_of!(FlipDiagnostics, interface_cells), 328);
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, interface_volume_m3),
            344
        );
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, relative_interface_volume_error),
            360
        );
        assert_eq!(
            std::mem::offset_of!(FlipDiagnostics, curvature_fallback_cells),
            336
        );
    }
    fn flip_config() -> FlipConfig {
        let LabConfig::LiquidFlip(c) = sim_lab_core::catalog()
            .into_iter()
            .find(|p| p.id == "gravity-maze-flip")
            .unwrap()
            .config
        else {
            unreachable!()
        };
        c
    }
    #[test]
    fn every_flip_status_and_independent_numeric_limit_warns() {
        let c = flip_config();
        assert!(flip_warnings(&FlipDiagnostics::default(), &c).is_empty());
        for bit in 0..32 {
            assert!(
                !flip_warnings(
                    &FlipDiagnostics {
                        status_flags: 1 << bit,
                        ..FlipDiagnostics::default()
                    },
                    &c
                )
                .is_empty(),
                "ignored bit {bit}"
            );
        }
        for d in [
            FlipDiagnostics {
                pressure_relative_residual: c.pressure_tolerance * 2.0,
                ..FlipDiagnostics::default()
            },
            FlipDiagnostics {
                relative_volume_error: -c.volume_warning_fraction * 2.0,
                ..FlipDiagnostics::default()
            },
            FlipDiagnostics {
                relative_interface_volume_error: c.volume_warning_fraction * 2.0,
                ..FlipDiagnostics::default()
            },
            FlipDiagnostics {
                max_divergence_s_inv: 0.2,
                last_dt_s: 0.001,
                ..FlipDiagnostics::default()
            },
            FlipDiagnostics {
                wall_violations: 1,
                ..FlipDiagnostics::default()
            },
            FlipDiagnostics {
                timestep_cap_hits: 1,
                ..FlipDiagnostics::default()
            },
        ] {
            assert!(!flip_warnings(&d, &c).is_empty());
        }
    }
    #[test]
    fn apic_metadata_reports_the_actual_transfer_and_diagnostic_meanings() {
        let c = flip_config();
        let d = FlipDiagnostics {
            last_dt_s: 0.001,
            max_divergence_s_inv: 0.02,
            ..FlipDiagnostics::default()
        };
        let fields = flip_details(&c, &d);
        assert_eq!(
            fields["solver_backend"],
            LabConfig::LiquidFlip(c).solver_backend()
        );
        assert_eq!(fields["transfer_scheme"], "quadratic_apic");
        assert_eq!(
            fields["projection_method"],
            LabConfig::LiquidFlip(c).projection_method().unwrap()
        );
        assert_eq!(fields["pressure_preconditioner"], "aggregation_vcycle");
        assert_eq!(fields["multigrid_pre_sweeps"], 2);
        assert_eq!(fields["multigrid_post_sweeps"], 2);
        assert_eq!(fields["multigrid_jacobi_weight"], 2.0 / 3.0);
        assert_eq!(fields["multigrid_coarse_sweeps"], 64);
        assert_eq!(fields["advection_scheme"], "rt0_projected_midpoint");
        assert_eq!(fields["pressure_surface"], "occupied_cell_faces");
        assert_eq!(fields["kinetic_energy_includes_affine"], true);
        assert_eq!(fields["density_is_prescribed"], true);
        assert_eq!(fields["mach_applicable"], false);
        assert_eq!(
            fields["projection_diagnostics_epoch"],
            "last_projected_grid"
        );
        assert_eq!(
            fields["volume_reconstruction"],
            "clamped_normalized_cic_marker_inventory"
        );
        assert_eq!(fields["marker_spacing_m"], 0.0005);
        assert_eq!(fields["max_dimensionless_divergence"], 0.00002);
        assert_eq!(fields["effective_pressure_tolerance"], c.pressure_tolerance);
        assert_eq!(c.flip_ratio, 0.0);
        assert_eq!(c.markers_per_axis, 3);
    }
    #[test]
    fn capillary_pressure_accuracy_is_reported_without_changing_requested_tolerance() {
        let mut c = flip_config();
        c.scenario = 3;
        c.surface_tension_n_m = 0.05;
        let fields = flip_details(
            &c,
            &FlipDiagnostics {
                interface_cells: 10,
                curvature_fallback_cells: 0,
                ..FlipDiagnostics::default()
            },
        );
        assert_eq!(fields["pressure_tolerance"], c.pressure_tolerance);
        assert_eq!(fields["effective_pressure_tolerance"], 1e-7);
        assert_eq!(
            fields["pressure_surface"],
            "level_set_with_occupied_surface_cells"
        );
        assert_eq!(fields["curvature_method"], "root_projected_hessian");
        assert_eq!(fields["curvature_projected_hessian_cells"], 10);
        assert_eq!(fields["curvature_fallback_cells"], 0);
        assert_eq!(fields["curvature_estimator_disagreement_cells"], 0);
        assert_eq!(fields["curvature_estimator_disagreement_cosine"], 0.5);
        assert_eq!(
            fields["curvature_estimator_disagreement_is_rejection"],
            false
        );
        assert_eq!(
            fields["curvature_stencil"],
            "cartesian_19_sample_matched_centered_derivatives"
        );
        assert_eq!(
            fields["curvature_fallback_counter_meaning"],
            "unused_no_curvature_fallback"
        );
        assert_eq!(
            fields["surface_root_search"],
            "nearest_of_bounded_rays_and_grid_edge_crossings"
        );
        assert_eq!(
            fields["surface_root_edge_inventory"],
            "transverse_grid_edge_crossings_in_three_cell_ball"
        );
        assert_eq!(
            fields["surface_root_isolation"],
            "piecewise_trilinear_cubic"
        );
        assert_eq!(fields["surface_root_max_distance_cells"], 3);
        assert_eq!(fields["surface_root_is_exact_closest_point"], false);
        assert_eq!(
            fields["surface_root_gradient"],
            "symmetric_trace_at_exact_interpolation_knots"
        );
        assert_eq!(
            fields["surface_root_crossing"],
            "conditioned_entering_and_exiting_derivatives"
        );
        assert_eq!(
            fields["interface_distance_maintenance"],
            "pinned_zero_set_eikonal_tail"
        );
        assert_eq!(fields["interface_distance_band_cells"], 8);
        assert_eq!(fields["interface_distance_sweeps"], 24);
        assert_eq!(fields["interface_distance_residual_limit_cells"], 0.001);
        assert_eq!(fields["interface_distance_preserves_zero_cuts"], true);
        assert_eq!(
            fields["interface_reconstruction"],
            "particle_corrected_advected_level_set"
        );
        assert_eq!(
            fields["interface_particle_correction"],
            "two_sign_escaped_particle_level_set"
        );
        assert_eq!(fields["interface_correction_changes_zero_set"], true);
        assert_eq!(fields["interface_rebuilt_from_markers"], false);
        assert_eq!(fields["pls_diagnostics_epoch"], "last_accepted_substep");
        assert_eq!(
            fields["pls_correction_deltas_exclude_transport_and_maintenance"],
            true
        );
        assert_eq!(fields["pls_corrected_grid_nodes"], 0);
        c.pressure_tolerance = 1e-8;
        assert_eq!(
            flip_details(&c, &FlipDiagnostics::default())["effective_pressure_tolerance"],
            1e-8
        );
        c.surface_tension_n_m = 0.0;
        assert!(
            !flip_details(&c, &FlipDiagnostics::default())
                .contains_key("interface_distance_maintenance")
        );
        assert!(
            !flip_details(&c, &FlipDiagnostics::default())
                .contains_key("interface_particle_correction")
        );
        assert!(
            !flip_details(&c, &FlipDiagnostics::default()).contains_key("pls_corrected_grid_nodes")
        );
    }
    #[test]
    fn flip_energy_limit_has_a_named_warning_and_preserves_unknown_flags() {
        let c = flip_config();
        let mut d = FlipDiagnostics {
            status_flags: 32768,
            ..FlipDiagnostics::default()
        };
        let warnings = flip_warnings(&d, &c);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("total energy"));
        assert!(warnings[0].contains("surface energy"));
        assert!(warnings[0].contains("rejected"));
        assert!(!warnings[0].contains("diagnostic flags"));
        d.status_flags |= 1 << 31;
        let warnings = flip_warnings(&d, &c);
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().any(|w| w.contains("total energy")));
        assert!(warnings.iter().any(|w| w.contains("2147483648")));
    }
    #[test]
    fn native_flip_maze_matches_both_public_backends() {
        let c = flip_config();
        let native = flip_obstacle_bounds(&c).unwrap();
        let public = sim_lab_core::geometry(&LabConfig::LiquidFlip(c));
        let baffles: Vec<_> = public.iter().filter(|g| g["role"] == "baffle").collect();
        assert_eq!(native.len(), baffles.len());
        for (bounds, g) in native.iter().zip(baffles) {
            for axis in 0..3 {
                let center = g["center"][axis].as_f64().unwrap();
                let size = g["size"][axis].as_f64().unwrap();
                assert!((bounds[axis] - (center - size * 0.5)).abs() < 1e-7);
                assert!((bounds[axis + 3] - (center + size * 0.5)).abs() < 1e-7);
            }
        }
    }
    #[test]
    fn invalid_flip_ffi_arguments_fail_before_device_allocation() {
        let c = flip_config();
        let invalid = [
            FlipConfig {
                abi_version: 1,
                ..c
            },
            FlipConfig { wall_mask: 55, ..c },
            FlipConfig { scenario: 4, ..c },
            FlipConfig {
                surface_tension_n_m: -1.0,
                ..c
            },
            FlipConfig {
                surface_tension_n_m: f64::NAN,
                ..c
            },
            FlipConfig {
                surface_tension_n_m: 0.05,
                ..c
            },
            FlipConfig {
                spacing_m: -1.0,
                ..c
            },
            FlipConfig {
                kinematic_viscosity_m2_s: -1.0,
                ..c
            },
            FlipConfig {
                pressure_tolerance: f64::NAN,
                ..c
            },
            FlipConfig {
                flip_ratio: 0.95,
                ..c
            },
        ];
        for value in invalid {
            let mut handle = std::ptr::null_mut();
            let mut error = [0; 128];
            let code =
                unsafe { lab_flip_create(&value, &mut handle, error.as_mut_ptr(), error.len()) };
            assert_ne!(code, 0, "native accepted invalid config {value:?}");
            assert!(handle.is_null(), "failed constructor leaked a handle");
            assert_ne!(error[0], 0, "native omitted bounded error text");
        }
        let mut handle = std::ptr::null_mut();
        let mut error = [0; 128];
        let mut d = FlipDiagnostics::default();
        let mut written = 99;
        unsafe {
            assert_ne!(
                lab_flip_create(
                    std::ptr::null(),
                    &mut handle,
                    error.as_mut_ptr(),
                    error.len()
                ),
                0
            );
            assert!(handle.is_null());
            assert_ne!(
                lab_flip_create(&c, std::ptr::null_mut(), error.as_mut_ptr(), error.len()),
                0
            );
            assert_ne!(
                lab_flip_advance(
                    std::ptr::null_mut(),
                    1,
                    &mut d,
                    error.as_mut_ptr(),
                    error.len()
                ),
                0
            );
            assert_ne!(
                lab_flip_diagnostics(
                    std::ptr::null_mut(),
                    &mut d,
                    error.as_mut_ptr(),
                    error.len()
                ),
                0
            );
            assert_ne!(
                lab_flip_sample(
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null_mut(),
                    &mut written,
                    error.as_mut_ptr(),
                    error.len()
                ),
                0
            );
            assert_eq!(written, 0);
            lab_flip_destroy(std::ptr::null_mut());
        }
    }
    #[test]
    fn native_maze_matches_public_geometry() {
        let preset = sim_lab_core::catalog()
            .into_iter()
            .find(|p| p.id == "gravity-maze")
            .unwrap();
        for resolution in preset.resolutions {
            let LabConfig::Liquid(c) = resolution.config else {
                unreachable!()
            };
            let native = liquid_obstacle_bounds(&c).unwrap();
            let public = sim_lab_core::geometry(&LabConfig::Liquid(c));
            let baffles: Vec<_> = public.iter().filter(|g| g["role"] == "baffle").collect();
            assert_eq!(native.len(), baffles.len());
            for (aabb, g) in native.iter().zip(baffles) {
                for axis in 0..3 {
                    let center = g["center"][axis].as_f64().unwrap();
                    let size = g["size"][axis].as_f64().unwrap();
                    assert!((aabb[axis] - (center - size * 0.5)).abs() < 1e-7);
                    assert!((aabb[axis + 3] - (center + size * 0.5)).abs() < 1e-7);
                }
            }
        }
    }
}
