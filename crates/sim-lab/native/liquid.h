#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ABI v1. SI units throughout. Scenario: 0=box, 1=droplet+pool,
// 2=3D alternating-baffle maze, 3=isolated droplet.
// Walls: bits xmin,xmax,ymin,ymax,zmin,zmax. Gravity convention: y is up.
// fluid_min/max are region FACES; lattice centers are (index+1/2)*spacing.
// Maze: four slabs centered at y/Ly=.80,.60,.40,.20. Thickness is
// max(3*spacing,.035*Ly). Openings alternate right/front/left/back:
// x>.72Lx, z<.28Lz, x<.28Lx, z>.72Lz, respectively.
// Every obstacle face and exterior upper wall is snapped to the physical
// lattice face dx*ceil(ideal_face/dx-.5-1e-9) before seeding/rendering.
typedef struct LabLiquidConfig {
    uint32_t abi_version;
    uint32_t scenario;
    uint32_t max_particles;
    uint32_t max_neighbors;
    uint32_t max_substeps;
    uint32_t wall_mask;
    uint32_t hydrostatic_initialization;
    uint32_t reserved;
    double spacing_m;
    double smoothing_length_ratio;
    double rest_density_kg_m3;
    double kinematic_viscosity_m2_s;
    double surface_tension_N_m;
    double sound_speed_m_s;
    double base_dt_s;
    double cfl_factor;
    double gravity_m_s2[3];
    double domain_size_m[3];
    double fluid_min_m[3];
    double fluid_max_m[3];
    double initial_velocity_m_s[3];
    double droplet_center_m[3];
    double droplet_radius_m;
} LabLiquidConfig;

typedef struct LabLiquidDiagnostics {
    uint32_t abi_version;
    uint32_t fluid_particles;
    uint32_t boundary_particles;
    uint32_t last_substeps;
    uint32_t max_neighbors_seen;
    uint32_t status_flags;
    uint64_t completed_base_steps;
    uint64_t total_substeps;
    uint64_t timestep_cap_hits;
    uint64_t wall_violations;
    double time_s;
    double last_dt_s;
    double acoustic_dt_s;
    double acceleration_dt_s;
    double viscous_dt_s;
    double capillary_dt_s;
    double min_density_kg_m3;
    double max_density_kg_m3;
    double max_relative_density_error;
    double mass_kg;
    double initial_mass_kg;
    double momentum_kg_m_s[3];
    double kinetic_energy_J;
    double max_speed_m_s;
    double max_acceleration_m_s2;
    double max_mach;
    double center_of_mass_m[3];
    double min_pressure_Pa;
    double max_pressure_Pa;
    // Diagnostics ABI2 additions; the configuration ABI remains1.
    double max_shift_speed_m_s;
    double transport_dt_s;
} LabLiquidDiagnostics;

enum LabLiquidStatusFlag {
    LAB_LIQUID_INVALID_STATE = 1,
    LAB_LIQUID_OUTSIDE_GRID = 2,
    LAB_LIQUID_NEIGHBOR_LIMIT = 4,
    LAB_LIQUID_WALL_PENETRATION = 8,
    LAB_LIQUID_DENSITY_WARNING = 16,
    LAB_LIQUID_MACH_WARNING = 32,
    LAB_LIQUID_STEP_LIMIT = 64,
    LAB_LIQUID_CURVATURE_UNRESOLVED = 128,
    LAB_LIQUID_DENSITY_LIMIT = 256,
    LAB_LIQUID_TELEMETRY_INVALID = 512,
    LAB_LIQUID_TRANSPORT_UNRESOLVED = 1024
};

// Functions return 0 on success, nonzero with a bounded NUL-terminated error.
// advance integrates each requested base_dt with adaptive substeps. On error
// a valid prefix may have completed; diagnostics report its actual clock.
// TELEMETRY_INVALID marks unavailable current-state field reductions; the
// clock remains meaningful, but diagnostics then returns a nonzero error.
// A handle must be serialized by its caller (not used concurrently).
int lab_liquid_create(const LabLiquidConfig*, void** handle, char* error, size_t error_capacity);
int lab_liquid_impulse(void* handle, const double center_m[3], const double direction[3], char* error, size_t capacity);
int lab_liquid_advance(void* handle, uint32_t base_steps, LabLiquidDiagnostics*, char* error, size_t error_capacity);
int lab_liquid_diagnostics(void* handle, LabLiquidDiagnostics*, char* error, size_t error_capacity);
// Uniformly samples FLUID particles only, stable canonical IDs; out_records
// has capacity_records*8 floats: x,y,z,vx,vy,vz,rho,pressure (all SI).
int lab_liquid_sample(void* handle, uint32_t capacity_records, float* out_records,
    uint32_t* written, char* error, size_t error_capacity);
void lab_liquid_destroy(void* handle);
// Returns the exact maze obstacle AABBs, six doubles per box: minXYZ,maxXYZ.
// Tank exterior faces are described by wall_mask/domain_size, not these boxes.
int lab_liquid_geometry(const LabLiquidConfig*, uint32_t capacity_boxes,
    double* out_boxes, uint32_t* written, char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
