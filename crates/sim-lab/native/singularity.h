#ifndef LAB_SINGULARITY_H
#define LAB_SINGULARITY_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Prescribed divergence-free illustrative field, NOT a Navier--Stokes solver.
 * Records: X,Y,Z, unit rescaled tangent xyz, |u|/A, |curl u|/(A/lr).
 * Each contiguous vertices_per_line records is an instantaneous streamline.
 * A terminated branch repeats its endpoint; no physical particle is advanced. */
typedef struct LabSingularityMetrics {
    uint32_t abi_version, lines, vertices_per_line, truncated_lines;
    double s, tau, lr, lz, velocity_scale, omega_scale;
    double kinetic_energy, max_speed, max_vorticity;
} LabSingularityMetrics;

int lab_singularity_create(void** out, char* error, size_t error_size);
void lab_singularity_destroy(void* handle);
int lab_singularity_frame(void* handle, double s, uint32_t lines,
    uint32_t vertices_per_line, float* records, size_t record_capacity,
    LabSingularityMetrics* metrics, char* error, size_t error_size);
/* CPU-callable reference using the identical FP64 field helper as the kernel.
 * Coordinates are rescaled; returned velocity and curl are physical scales. */
int lab_singularity_evaluate(double s, const double rescaled[3],
    double velocity[3], double vorticity[3], char* error, size_t error_size);

/* Material trajectories in the prescribed field, with visual dye injection.
 * count12..1536 is a cap, rounded down to12 equal cohorts; vertices16..64.
 * Only already-born cohorts of age<3 are returned, so startup has fewer paths.
 * Records contain historical WORLD position divided by CURRENT lr/lz, physical
 * unit velocity, historical speed/CURRENT A, historical curl/CURRENT(A/lr).
 * Vertex times interpolate trail_start_s..metrics.s, oldest to newest.
 * No path is cropped, killed, normalized in time, or wrapped at a field boundary. */
int lab_singularity_paths(void* handle, double s, uint32_t count,
    uint32_t vertices_per_line, float* records, size_t record_capacity,
    uint64_t* ids, double* birth_s, double* trail_start_s, size_t path_capacity,
    LabSingularityMetrics* metrics, char* error, size_t error_size);
/* Actual host/device integrator, CPU-callable for timestep refinement tests.
 * Output point is rescaled at head_s; velocity/curl are physical at head_s.
 * max_step in[1/2048,1/128]; production uses a birth-anchored1/128 lattice. */
int lab_singularity_path_evaluate(uint32_t birth_index, uint32_t seed,
    double head_s, double max_step, double current_rescaled[3],
    double velocity[3], double vorticity[3], char* error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
