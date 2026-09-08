#ifndef GALAXY_LAB_AERO_H
#define GALAXY_LAB_AERO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum AeroScenario {
  AERO_TAYLOR_GREEN_3D = 0,
  AERO_SHEAR_WAVE = 1,
  AERO_POISEUILLE = 2,
  AERO_SPHERE_CHANNEL = 3,
  AERO_FOIL_CHANNEL = 4
};

// SI inputs on an isotropic lattice. nu_lattice = nu*dt/dx^2;
// tau_even = 0.5 + 3*nu_lattice; tau_odd follows TRT Lambda=3/16.
// Channel scenarios are periodic in x/z with stationary half-way y walls.
// Obstacles are voxelized; these are recirculating ducts, not open tunnels.
// Cell centers are ((x+.5)*dx,(y+.5)*dx,(z+.5)*dx). Solid y indices are
// 0 and ny-1; half-way physical walls are y=dx and y=(ny-1)*dx.
// Sphere/foil center: (0.35*nx*dx,0.5*ny*dx,0.5*nz*dx). Foil chord lies
// in xy at foil_angle_deg to +x, with finite span along z; symmetric 12%
// thickness, closed trailing edge. The sample mask defines exact voxels.
typedef struct AeroConfig {
  uint32_t nx, ny, nz, scenario;
  double dx_m, dt_s, density_kg_m3, kinematic_viscosity_m2_s;
  double reference_velocity_m_s;
  double acceleration_m_s2[3];
  double obstacle_radius_m, foil_chord_m, foil_span_m, foil_angle_deg;
} AeroConfig;

typedef struct AeroDiagnostics {
  uint64_t steps, fluid_cells;
  double time_s, mass_kg, kinetic_energy_j, max_speed_m_s, max_mach;
  double min_density_kg_m3, max_density_kg_m3, mass_relative_error;
  double max_divergence_s_inv;
  // Warning bits: 1 measured Mach>0.15, 2 density outside 0.95..1.05*rho0.
  // Fatal bit 4: nonfinite/out-of-range state or Mach>0.4; advance halts.
  uint32_t unstable, reserved;
} AeroDiagnostics;

// All errors return nonzero and, when supplied, NUL-terminate error_buffer.
// No exceptions cross this ABI. A handle is single-owner/non-concurrent.
int aero_create(const AeroConfig* config, void** out_handle,
                char* error_buffer, size_t error_buffer_len);
int aero_advance(void* handle, uint32_t steps, AeroDiagnostics* diagnostics,
                 char* error_buffer, size_t error_buffer_len);
int aero_diagnostics(void* handle, AeroDiagnostics* diagnostics,
                     char* error_buffer, size_t error_buffer_len);
// Records are eight floats: x,y,z [m], u,v,w [m/s], gauge pressure [Pa],
// solid mask (0 fluid, 1 channel wall, 2 sphere, 3 foil). Stable cell sampling.
// capacity is records, not floats. Full readback uses x-fastest linear order.
// Preview uses the smallest integer stride s>=1 with
// ceil(nx/s)*ceil(ny/s)*ceil(nz/s)<=capacity. Axis indices are 0,s,2s,...;
// sampled x varies fastest. Zero capacity returns zero records.
int aero_sample(void* handle, float* records, size_t capacity, size_t* out_count,
                char* error_buffer, size_t error_buffer_len);
int aero_download(void* handle, float* records, size_t capacity,
                  char* error_buffer, size_t error_buffer_len);
void aero_destroy(void* handle);

#ifdef __cplusplus
}
static_assert(sizeof(AeroConfig) == 112, "AeroConfig ABI changed");
static_assert(sizeof(AeroDiagnostics) == 96, "AeroDiagnostics ABI changed");
#endif

#endif
