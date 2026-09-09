#ifndef LAB_PAPER_CORE_H
#define LAB_PAPER_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Computed leading inner-core profile only: NOT the complete paper NS flow.
 * Swirl is explicitly omitted because its supplied amplitude is unrepresentable.
 * Table rows Y then eta: U, averageU, averageU_eta, Pi/Pstar^2. */
typedef struct LabPaperCoreConfig {
    uint32_t abi_version, ny, neta, reserved;
    double ymax, eta_min, eta_max, h, lambda, log_pstar;
} LabPaperCoreConfig;
typedef struct LabPaperCoreMetrics {
    uint32_t abi_version, paths, vertices_per_line, requested_count;
    uint32_t exited_paths, valid_vertices, live_heads, reserved;
    double s, tau, radial_scale, axial_scale;
} LabPaperCoreMetrics;
int lab_paper_core_create(const LabPaperCoreConfig*, const float* table,
    size_t table_cells, void** out, char* error, size_t error_size);
void lab_paper_core_destroy(void*);
/* Records: historical world xyz / CURRENT radial,radial,axial scales;
 * historical log10 speed; U*d^A; historical log10(-p); age; validity 0/1.
 * IDs=1024*cohort+seed. Injected massless dye, not a closed fluid inventory.
 * Exit discards at most one RK4 lattice interval; never clamps the trajectory. */
int lab_paper_core_frame(void*, double s, uint32_t count, uint32_t vertices,
    float* records, size_t record_capacity, uint64_t* ids, double* births,
    double* starts, uint32_t* line_flags, size_t path_capacity,
    LabPaperCoreMetrics*, char* error, size_t error_size);
/* CPU callable, same FP64 interpolation/RK4 as the CUDA kernel. */
int lab_paper_core_path_evaluate(const LabPaperCoreConfig*, const float* table,
    size_t table_cells, uint32_t cohort, uint32_t seed, double head_s,
    double max_step, double out_y_eta_theta[3], uint32_t* valid,
    char* error, size_t error_size);
#ifdef __cplusplus
}
#endif
#endif
