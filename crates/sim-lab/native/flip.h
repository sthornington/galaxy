#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Independent ABI2, 256 bytes. SI units. Incompressible, single-density liquid
// with ambient-pressure air (air is not simulated). Scenarios: 0=box,
// 1=box union sphere, 2=alternating-baffle maze, 3=sphere. Closed walls only.
// Grid faces and maze boxes use dx*ceil(ideal_face/dx-.5-1e-9), exactly as SPH.
// markers_per_axis^3 fixed-mass markers are initially placed in each wet cell;
// markers are never reseeded/deleted. Production APIC requires flip_ratio=0.
// Positive surface tension supports plain tanks only (not baffles), with a
// fixed 90-degree scalar contact-angle condition; no air or wetting dynamics.
typedef struct LabFlipConfig {
    uint32_t abi_version, scenario, max_particles, max_substeps;
    uint32_t wall_mask, pressure_max_iterations, markers_per_axis, reserved;
    double spacing_m, rest_density_kg_m3, kinematic_viscosity_m2_s;
    double base_dt_s, cfl_factor, pressure_tolerance, flip_ratio;
    double volume_warning_fraction;
    double gravity_m_s2[3], domain_size_m[3], fluid_min_m[3], fluid_max_m[3];
    double initial_velocity_m_s[3], droplet_center_m[3];
    double droplet_radius_m;
    double surface_tension_n_m;
} LabFlipConfig;

// ABI4, 448 bytes, first double offset80. Configuration remains ABI2.
// Density is a prescribed material
// constant, NOT a measured incompressibility error. Actual projection quality
// is measured by true residual and the final divergence. Volume is separately
// measured from the normalized marker-volume scatter before/after clamping.
typedef struct LabFlipDiagnostics {
    uint32_t abi_version, fluid_particles, grid_cells, active_cells;
    uint32_t last_substeps, pressure_iterations, status_flags, reserved;
    uint64_t completed_base_steps, total_substeps, pressure_iterations_total;
    uint64_t wall_violations, collision_corrections, timestep_cap_hits;
    double time_s, last_dt_s, advective_dt_s, gravity_dt_s, viscous_dt_s;
    double mass_kg, initial_mass_kg, momentum_kg_m_s[3], center_of_mass_m[3];
    double kinetic_energy_J, max_speed_m_s, pressure_relative_residual;
    double max_divergence_s_inv, rms_divergence_s_inv;
    double deposited_volume_m3, reconstructed_volume_m3;
    double initial_reconstructed_volume_m3, relative_volume_error;
    double max_fraction, max_wall_normal_speed_m_s;
    double min_pressure_Pa, max_pressure_Pa;
    double capillary_dt_s, surface_area_m2, surface_energy_J;
    double initial_surface_energy_J, max_abs_curvature_m_inv;
    // Current primary projected-Hessian method5 has no height fallbacks;
    // curvature_fallback_cells is zero (legacy height family count).
    uint64_t interface_cells, curvature_fallback_cells;
    double interface_volume_m3, initial_interface_volume_m3;
    double relative_interface_volume_error;
    // Last accepted substep only; escaped tracers and changed grid nodes are
    // counted uniquely across the two local PLS correction passes.
    uint64_t pls_negative_escaped, pls_positive_escaped, pls_corrected_grid_nodes;
    uint64_t pls_positive_tracers, pls_reseeded_positive_tracers;
    uint64_t pls_negative_undercovered_cells;
    // Signed sums of immediate before/after correction changes; advection and
    // distance maintenance are excluded. These are not volume target resets.
    double pls_correction_volume_change_m3, pls_correction_area_change_m2;
    double pls_correction_surface_energy_change_J;
    uint64_t curvature_estimator_disagreement_cells;
} LabFlipDiagnostics;

// Supplemental diagnostics for accepted isolated-drop substeps, independent of ABI4.
typedef struct {
    double raw_relative_error, max_abs_raw_relative_error, phi_offset_m;
    double volume_change_m3, net_volume_change_m3;
} LabDropVolumeDiagnostics;

enum LabFlipStatusFlag {
    LAB_FLIP_INVALID_STATE=1,
    LAB_FLIP_OUTSIDE_GRID=2,
    LAB_FLIP_WALL_PENETRATION=8,
    LAB_FLIP_STEP_LIMIT=64,
    LAB_FLIP_TELEMETRY_INVALID=512,
    LAB_FLIP_PRESSURE_NOT_CONVERGED=2048,
    LAB_FLIP_VOLUME_WARNING=4096,
    LAB_FLIP_DIVERGENCE_LIMIT=8192,
    LAB_FLIP_UNSUPPORTED_CELL=16384,
    LAB_FLIP_ENERGY_LIMIT=32768,
    LAB_FLIP_CAPILLARY_UNRESOLVED=65536
};

// Serialized-owner handle. Errors preserve the accepted physical prefix;
// rejected provisional substeps never advance time or mutate accepted markers.
// All functions return0 on success, otherwise a bounded NUL-terminated error.
int lab_flip_create(const LabFlipConfig*, void** handle, char* error, size_t error_capacity);
int lab_flip_impulse(void* handle, const double center_m[3], const double direction[3], char* error, size_t capacity);
int lab_flip_advance(void*, uint32_t base_steps, LabFlipDiagnostics*, char*, size_t);
int lab_flip_diagnostics(void*, LabFlipDiagnostics*, char*, size_t);
// Stable canonical fluid samples, eight floats: x,y,z,vx,vy,vz,rho0,gauge_p.
int lab_flip_drop_volume(void* handle, LabDropVolumeDiagnostics* out, char* error, size_t capacity);
int lab_flip_sample(void*, uint32_t capacity_records, float* out_records,
    uint32_t* written, char*, size_t);
// Cell-centered display distance, encoded as 128 + round(16 * phi/h), clipped to [1,255].
int lab_flip_surface(void*, unsigned char* out, size_t cells, char*, size_t);
void lab_flip_destroy(void*);
// Exact snapped baffle boxes, six doubles per box: minXYZ,maxXYZ.
int lab_flip_geometry(const LabFlipConfig*, uint32_t capacity_boxes,
    double* out_boxes, uint32_t* written, char*, size_t);

#ifdef __cplusplus
}
#endif
