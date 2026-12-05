#include "aero.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

namespace {
constexpr unsigned kThreads = 256;
constexpr size_t kMaxCells = 16u * 1024u * 1024u;
constexpr size_t kMaxSamples = 1024u * 1024u;
constexpr double kPi = 3.14159265358979323846;
constexpr double kMagic = 3.0 / 16.0;

struct Direction { int x, y, z; };

// The unrolled D3Q19 stencil can fold its integer directions at compile time.
__device__ __forceinline__ Direction direction(int q) {
  constexpr Direction directions[19] = {
    {0,0,0}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1},
    {1,1,0}, {-1,-1,0}, {1,-1,0}, {-1,1,0}, {1,0,1}, {-1,0,-1},
    {1,0,-1}, {-1,0,1}, {0,1,1}, {0,-1,-1}, {0,1,-1}, {0,-1,1}
  };
  return directions[q];
}

__device__ __forceinline__ float weight(const int q) {
  return q == 0 ? 1.0f / 3.0f : q <= 6 ? 1.0f / 18.0f : 1.0f / 36.0f;
}
__device__ __forceinline__ int opposite(const int q) { return q == 0 ? 0 : (q & 1) ? q + 1 : q - 1; }
__device__ __forceinline__ int wrap(const int value, const int count) {
  return value < 0 ? value + count : value >= count ? value - count : value;
}

struct DeviceConfig {
  int nx, ny, nz, scenario;
  unsigned count;
  float u0, ax, ay, az, omega_even, omega_odd;
  float radius, chord, span, angle_cos, angle_sin;
};

struct Totals {
  double density_sum, energy_sum;
  float max_speed_sq, min_density, max_density, max_divergence;
  unsigned long long fluid_cells;
  unsigned invalid;
};
struct MergeTotals {
  __device__ Totals operator()(const Totals& a, const Totals& b) const {
    return {a.density_sum + b.density_sum, a.energy_sum + b.energy_sum,
      fmaxf(a.max_speed_sq, b.max_speed_sq), fminf(a.min_density, b.min_density),
      fmaxf(a.max_density, b.max_density), fmaxf(a.max_divergence, b.max_divergence),
      a.fluid_cells + b.fluid_cells, a.invalid | b.invalid};
  }
};
__device__ Totals empty_totals() { return {0.0, 0.0, 0.0f, INFINITY, 0.0f, 0.0f, 0, 0}; }

struct State {
  AeroConfig config{};
  DeviceConfig device{};
  float* populations[2] = {nullptr, nullptr};
  float4* macro = nullptr; // lattice velocity xyz and density perturbation w
  unsigned char* solid = nullptr;
  Totals* block_totals = nullptr;
  Totals* device_totals = nullptr;
  Totals* host_totals = nullptr;
  float* samples = nullptr;
  size_t sample_capacity = 0;
  unsigned blocks = 0;
  cudaStream_t stream = nullptr;
  uint64_t steps = 0;
  double initial_mass = 0.0;
  int current = 0;
  bool failed = false;
  ~State() {
    if (stream != nullptr) cudaStreamSynchronize(stream);
    cudaFree(populations[0]); cudaFree(populations[1]); cudaFree(macro); cudaFree(solid);
    cudaFree(block_totals); cudaFree(device_totals); cudaFree(samples);
    if (host_totals != nullptr) cudaFreeHost(host_totals);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

void check(const cudaError_t status, const char* operation) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
void require(const bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
int error(char* buffer, const size_t size, const char* message) noexcept {
  if (buffer != nullptr && size > 0) std::snprintf(buffer, size, "%s", message);
  return 1;
}
bool between(const double x, const double lo, const double hi) {
  return std::isfinite(x) && x >= lo && x <= hi;
}

DeviceConfig validate(const AeroConfig& c) {
  require(c.nx >= 8 && c.ny >= 8 && c.nz >= 8 && c.nx <= 512 && c.ny <= 512 && c.nz <= 512,
          "aerodynamic lattice dimensions must be between 8 and 512");
  const uint64_t count = uint64_t(c.nx) * c.ny * c.nz;
  require(count <= kMaxCells, "aerodynamic lattice exceeds 16,777,216 cells");
  require(c.scenario <= AERO_FOIL_CHANNEL, "unknown aerodynamic scenario");
  require(between(c.dx_m, 1.0e-9, 1.0e3) && between(c.dt_s, 1.0e-12, 1.0e3), "dx/dt outside supported SI ranges");
  require(between(c.density_kg_m3, 1.0e-6, 1.0e6) && between(c.kinematic_viscosity_m2_s, 1.0e-12, 1.0e3),
          "density/kinematic viscosity outside supported SI ranges");
  const double viscosity = c.kinematic_viscosity_m2_s * c.dt_s / (c.dx_m * c.dx_m);
  const double tau_even = 0.5 + 3.0 * viscosity;
  require(between(tau_even, 0.51, 2.0), "TRT requires 0.51 <= tau_even <= 2; adjust dx, dt, viscosity or resolution");
  const double u0 = c.reference_velocity_m_s * c.dt_s / c.dx_m;
  require(between(u0, -0.15 / std::sqrt(3.0), 0.15 / std::sqrt(3.0)), "reference lattice Mach number exceeds 0.15");
  double acceleration[3];
  for (int axis = 0; axis < 3; ++axis) {
    acceleration[axis] = c.acceleration_m_s2[axis] * c.dt_s * c.dt_s / c.dx_m;
    require(between(acceleration[axis], -1.0e-4, 1.0e-4), "lattice acceleration magnitude exceeds 1e-4 per axis");
  }
  require(between(c.obstacle_radius_m, 0.0, 1.0e6) && between(c.foil_chord_m, 0.0, 1.0e6) &&
          between(c.foil_span_m, 0.0, 1.0e6) && between(c.foil_angle_deg, -30.0, 30.0), "invalid obstacle dimensions or incidence");
  if (c.scenario <= AERO_SHEAR_WAVE) {
    require(acceleration[0] == 0.0 && acceleration[1] == 0.0 && acceleration[2] == 0.0,
            "periodic vortex/shear validation scenarios require zero body acceleration");
  } else {
    require(acceleration[1] == 0.0 && acceleration[2] == 0.0, "channel acceleration must point along x");
    const double height = c.ny - 2.0;
    const double peak = std::abs(acceleration[0]) * height * height / (8.0 * viscosity);
    require(peak * std::sqrt(3.0) <= 0.15, "unobstructed channel's predicted steady Mach number exceeds 0.15");
  }
  if (c.scenario == AERO_TAYLOR_GREEN_3D)
    require(c.nx == c.ny && c.ny == c.nz, "3D Taylor-Green initialization requires a cubic lattice");
  if (c.scenario == AERO_SPHERE_CHANNEL) {
    const double radius = c.obstacle_radius_m / c.dx_m;
    require(radius >= 2.0 && radius <= 0.2 * std::min(c.nx, std::min(c.ny - 2, c.nz)),
            "sphere radius must resolve at least 2 cells and fit within 20% of each channel dimension");
  }
  const double angle = c.foil_angle_deg * kPi / 180.0;
  if (c.scenario == AERO_FOIL_CHANNEL) {
    const double chord = c.foil_chord_m / c.dx_m, span = c.foil_span_m / c.dx_m;
    require(chord >= 16.0 && chord <= 0.5 * c.nx && span >= 8.0 && span <= 0.75 * c.nz,
            "foil requires chord >=16 cells, span >=8 cells, and clearance from periodic boundaries");
    require(chord * (0.5 * std::abs(std::sin(angle)) + 0.06 * std::cos(angle)) < 0.4 * (c.ny - 2),
            "foil incidence/thickness leaves insufficient wall clearance");
  }
  const double tau_odd = 0.5 + kMagic / (tau_even - 0.5);
  return {int(c.nx), int(c.ny), int(c.nz), int(c.scenario), unsigned(count), float(u0),
    float(acceleration[0]), float(acceleration[1]), float(acceleration[2]), float(1.0 / tau_even), float(1.0 / tau_odd),
    float(c.obstacle_radius_m / c.dx_m), float(c.foil_chord_m / c.dx_m), float(c.foil_span_m / c.dx_m),
    float(std::cos(angle)), float(std::sin(angle))};
}

__device__ unsigned char obstacle(const DeviceConfig c, const int x, const int y, const int z) {
  if (c.scenario >= AERO_POISEUILLE && (y == 0 || y == c.ny - 1)) return 1;
  const float px = x + 0.5f - 0.35f * c.nx;
  const float py = y + 0.5f - 0.5f * c.ny;
  const float pz = z + 0.5f - 0.5f * c.nz;
  if (c.scenario == AERO_SPHERE_CHANNEL && px * px + py * py + pz * pz <= c.radius * c.radius) return 2;
  if (c.scenario == AERO_FOIL_CHANNEL && fabsf(pz) <= 0.5f * c.span) {
    const float along = px * c.angle_cos + py * c.angle_sin;
    const float normal = -px * c.angle_sin + py * c.angle_cos;
    const float s = along / c.chord + 0.5f;
    if (s >= 0.0f && s <= 1.0f) {
      // Symmetric NACA0012 section with closed trailing edge, extruded to a
      // finite span. The boundary remains voxelized half-way bounce-back.
      const float thickness = 0.6f * c.chord * (0.2969f * sqrtf(s) - 0.1260f * s -
          0.3516f * s * s + 0.2843f * s * s * s - 0.1036f * s * s * s * s);
      if (fabsf(normal) <= thickness) return 3;
    }
  }
  return 0;
}

__global__ void initialize(const DeviceConfig c, float* f, float4* macro, unsigned char* solid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= c.count) return;
  const int x = i % c.nx, y = (i / c.nx) % c.ny, z = i / (c.nx * c.ny);
  solid[i] = obstacle(c, x, y, z);
  float ux = 0.0f, uy = 0.0f, uz = 0.0f, drho = 0.0f;
  if (solid[i] == 0) {
    const float sy = 2.0f * float(kPi) * (y + 0.5f) / c.ny;
    if (c.scenario == AERO_TAYLOR_GREEN_3D) {
      const float sx = 2.0f * float(kPi) * (x + 0.5f) / c.nx;
      const float sz = 2.0f * float(kPi) * (z + 0.5f) / c.nz;
      ux = c.u0 * sinf(sx) * cosf(sy) * cosf(sz);
      uy = -c.u0 * cosf(sx) * sinf(sy) * cosf(sz);
      drho = 3.0f * c.u0 * c.u0 / 16.0f * (cosf(2.0f * sx) + cosf(2.0f * sy)) * (cosf(2.0f * sz) + 2.0f);
    } else if (c.scenario == AERO_SHEAR_WAVE) {
      ux = c.u0 * sinf(sy);
    } else if (c.scenario >= AERO_POISEUILLE) {
      const float distance = y - 0.5f, height = c.ny - 2.0f;
      ux = c.u0 * 4.0f * distance * (height - distance) / (height * height);
    }
  }
  macro[i] = make_float4(ux, uy, uz, drho);
  const float rho = 1.0f + drho, uu = ux * ux + uy * uy + uz * uz;
  const float ua = ux * c.ax + uy * c.ay + uz * c.az;
  #pragma unroll
  for (int q = 0; q < 19; ++q) {
    const Direction d = direction(q);
    const float cu = d.x * ux + d.y * uy + d.z * uz;
    const float ca = d.x * c.ax + d.y * c.ay + d.z * c.az;
    const float equilibrium = weight(q) * (drho + rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * uu));
    const float source = weight(q) * rho * (3.0f * ca + 9.0f * cu * ca - 3.0f * ua);
    // Stored populations are post-collision: their momentum is rho*u+F/2.
    // This half-source initialization starts forced flows at physical u=0,
    // not at a fictitious half-step velocity.
    f[size_t(q) * c.count + i] = solid[i] == 0 ? equilibrium + 0.5f * source : 0.0f;
  }
}

__global__ void stream_collide(const DeviceConfig c, const float* __restrict__ previous,
    float* __restrict__ next, float4* __restrict__ macro, const unsigned char* __restrict__ solid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= c.count) return;
  if (solid[i] != 0) {
    #pragma unroll
    for (int q = 0; q < 19; ++q) next[size_t(q) * c.count + i] = 0.0f;
    return;
  }
  const int x = i % c.nx, y = (i / c.nx) % c.ny, z = i / (c.nx * c.ny);
  float f[19], drho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
  #pragma unroll
  for (int q = 0; q < 19; ++q) {
    const Direction d = direction(q);
    const unsigned neighbor = (wrap(z - d.z, c.nz) * c.ny + wrap(y - d.y, c.ny)) * c.nx + wrap(x - d.x, c.nx);
    // Pull-streaming from a solid link reflects the opposite outgoing
    // population at this fluid node: no in-place population races.
    f[q] = solid[neighbor] == 0 ? previous[size_t(q) * c.count + neighbor]
                              : previous[size_t(opposite(q)) * c.count + i];
    drho += f[q];
    jx += d.x * f[q]; jy += d.y * f[q]; jz += d.z * f[q];
  }
  const float rho = 1.0f + drho;
  const float ux = jx / rho + 0.5f * c.ax;
  const float uy = jy / rho + 0.5f * c.ay;
  const float uz = jz / rho + 0.5f * c.az;
  macro[i] = make_float4(ux, uy, uz, drho);
  const float uu = ux * ux + uy * uy + uz * uz;
  const float ua = ux * c.ax + uy * c.ay + uz * c.az;
  float moving_sum = 0.0f;
  #pragma unroll
  for (int q = 1; q < 19; q += 2) {
    const Direction d = direction(q);
    const float cu = d.x * ux + d.y * uy + d.z * uz;
    const float ca = d.x * c.ax + d.y * c.ay + d.z * c.az;
    const float eq_even = weight(q) * (drho + rho * (4.5f * cu * cu - 1.5f * uu));
    const float eq_odd = weight(q) * rho * 3.0f * cu;
    const float force_even = weight(q) * rho * (9.0f * cu * ca - 3.0f * ua);
    const float force_odd = weight(q) * rho * 3.0f * ca;
    const float even = c.omega_even * (0.5f * (f[q] + f[q + 1]) - eq_even) - (1.0f - 0.5f * c.omega_even) * force_even;
    const float odd = c.omega_odd * (0.5f * (f[q] - f[q + 1]) - eq_odd) - (1.0f - 0.5f * c.omega_odd) * force_odd;
    const float a = f[q] - even - odd, b = f[q + 1] - even + odd;
    next[size_t(q) * c.count + i] = a;
    next[size_t(q + 1) * c.count + i] = b;
    moving_sum += a + b;
  }
  // The rest population closes the conserved zeroth moment to roundoff.
  // This is algebraically the TRT rest collision, without cancellation
  // against the O(1) equilibrium background stored in conventional f_i.
  next[i] = drho - moving_sum;
}

__device__ float velocity_component(const float4* macro, const unsigned index, const int axis) {
  const float4 value = macro[index];
  return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
}

__global__ void reduce_fields(const DeviceConfig c, const float4* macro, const unsigned char* solid, Totals* totals) {
  using Reduction = cub::BlockReduce<Totals, kThreads>;
  __shared__ typename Reduction::TempStorage storage;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  Totals value = empty_totals();
  if (i < c.count && solid[i] == 0) {
    const float4 m = macro[i];
    const float rho = 1.0f + m.w, speed_sq = m.x * m.x + m.y * m.y + m.z * m.z;
    value.fluid_cells = 1;
    if (!isfinite(rho) || !isfinite(speed_sq) || rho < 0.2f || rho > 5.0f) {
      value.invalid = 1;
    } else {
      value.density_sum = 1.0 + double(m.w);
      value.energy_sum = 0.5 * value.density_sum * speed_sq;
      value.min_density = rho; value.max_density = rho; value.max_speed_sq = speed_sq;
      const int coordinates[3] = {int(i % c.nx), int((i / c.nx) % c.ny), int(i / (c.nx * c.ny))};
      float divergence = 0.0f;
      #pragma unroll
      for (int axis = 0; axis < 3; ++axis) {
        int a[3] = {coordinates[0], coordinates[1], coordinates[2]};
        int b[3] = {coordinates[0], coordinates[1], coordinates[2]};
        const int length = axis == 0 ? c.nx : axis == 1 ? c.ny : c.nz;
        a[axis] = wrap(a[axis] + 1, length); b[axis] = wrap(b[axis] - 1, length);
        const unsigned plus = (a[2] * c.ny + a[1]) * c.nx + a[0];
        const unsigned minus = (b[2] * c.ny + b[1]) * c.nx + b[0];
        const float self = velocity_component(macro, i, axis);
        // Odd velocity extension puts the no-slip wall half-way along a link.
        const float up = solid[plus] == 0 ? velocity_component(macro, plus, axis) : -self;
        const float down = solid[minus] == 0 ? velocity_component(macro, minus, axis) : -self;
        divergence += 0.5f * (up - down);
      }
      value.max_divergence = fabsf(divergence);
    }
  }
  const Totals result = Reduction(storage).Reduce(value, MergeTotals{});
  if (threadIdx.x == 0) totals[blockIdx.x] = result;
}

__global__ void reduce_totals(const Totals* blocks, const unsigned count, Totals* result) {
  using Reduction = cub::BlockReduce<Totals, kThreads>;
  __shared__ typename Reduction::TempStorage storage;
  Totals value = empty_totals();
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) value = MergeTotals{}(value, blocks[i]);
  const Totals all = Reduction(storage).Reduce(value, MergeTotals{});
  if (threadIdx.x == 0) *result = all;
}

void diagnostics(State& state, AeroDiagnostics& out) {
  reduce_fields<<<state.blocks, kThreads, 0, state.stream>>>(state.device, state.macro, state.solid, state.block_totals);
  reduce_totals<<<1, kThreads, 0, state.stream>>>(state.block_totals, state.blocks, state.device_totals);
  check(cudaGetLastError(), "aerodynamic diagnostics launch");
  check(cudaMemcpyAsync(state.host_totals, state.device_totals, sizeof(Totals), cudaMemcpyDeviceToHost, state.stream), "diagnostics readback");
  check(cudaStreamSynchronize(state.stream), "aerodynamic diagnostics synchronization");
  const Totals& t = *state.host_totals;
  const auto& c = state.config;
  const double cell_mass = c.density_kg_m3 * c.dx_m * c.dx_m * c.dx_m;
  const double speed_scale = c.dx_m / c.dt_s;
  out = {};
  out.steps = state.steps; out.fluid_cells = t.fluid_cells;
  out.time_s = state.steps * c.dt_s;
  out.mass_kg = t.density_sum * cell_mass;
  out.kinetic_energy_j = t.energy_sum * cell_mass * speed_scale * speed_scale;
  out.max_speed_m_s = std::sqrt(t.max_speed_sq) * speed_scale;
  out.max_mach = std::sqrt(3.0 * t.max_speed_sq);
  out.min_density_kg_m3 = t.min_density * c.density_kg_m3;
  out.max_density_kg_m3 = t.max_density * c.density_kg_m3;
  out.mass_relative_error = state.initial_mass > 0.0 ? (out.mass_kg / state.initial_mass - 1.0) : 0.0;
  out.max_divergence_s_inv = t.max_divergence / c.dt_s;
  if (out.max_mach > 0.15) out.unstable |= 1;
  if (t.min_density < 0.95f || t.max_density > 1.05f) out.unstable |= 2;
  if (t.invalid != 0 || t.fluid_cells == 0 || out.max_mach > 0.4) {
    out.unstable |= 4;
    state.failed = true;
    throw std::runtime_error("aerodynamic state left its finite/low-Mach operating range; handle is halted");
  }
}

__global__ void pack_samples(const DeviceConfig c, const float4* macro, const unsigned char* solid,
    float* output, const size_t count, const unsigned stride, const float dx,
    const float speed_scale, const float pressure_scale) {
  const size_t sample = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (sample >= count) return;
  const unsigned sx = (c.nx + stride - 1) / stride, sy = (c.ny + stride - 1) / stride;
  const unsigned x = (sample % sx) * stride, y = ((sample / sx) % sy) * stride;
  const unsigned z = (sample / (sx * sy)) * stride;
  const unsigned i = (z * c.ny + y) * c.nx + x;
  const float4 m = macro[i];
  float* record = output + 8 * sample;
  record[0] = (i % c.nx + 0.5f) * dx;
  record[1] = ((i / c.nx) % c.ny + 0.5f) * dx;
  record[2] = (i / (c.nx * c.ny) + 0.5f) * dx;
  record[3] = m.x * speed_scale; record[4] = m.y * speed_scale; record[5] = m.z * speed_scale;
  record[6] = m.w * pressure_scale; record[7] = solid[i];
}

void sample(State& state, float* output, const size_t count, const unsigned stride) {
  require(output != nullptr || count == 0, "null aerodynamic sample buffer");
  require(!state.failed, "aerodynamic handle is halted after an unstable state");
  if (count == 0) return;
  if (count > state.sample_capacity) {
    float* replacement = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&replacement), 8 * count * sizeof(float)), "aerodynamic sample allocation");
    cudaFree(state.samples); state.samples = replacement; state.sample_capacity = count;
  }
  const double speed_scale = state.config.dx_m / state.config.dt_s;
  const double pressure_scale = state.config.density_kg_m3 * speed_scale * speed_scale / 3.0;
  pack_samples<<<unsigned((count + kThreads - 1) / kThreads), kThreads, 0, state.stream>>>(
      state.device, state.macro, state.solid, state.samples, count, stride,
      float(state.config.dx_m), float(speed_scale), float(pressure_scale));
  check(cudaGetLastError(), "aerodynamic sample packing");
  check(cudaMemcpyAsync(output, state.samples, count * 8 * sizeof(float), cudaMemcpyDeviceToHost, state.stream), "aerodynamic sample download");
  check(cudaStreamSynchronize(state.stream), "aerodynamic sample synchronization");
}
} // namespace

extern "C" int aero_create(const AeroConfig* config, void** out_handle, char* buffer, const size_t size) try {
  require(config != nullptr && out_handle != nullptr, "null aerodynamic create argument");
  *out_handle = nullptr;
  const DeviceConfig device = validate(*config);
  auto state = std::make_unique<State>();
  state->config = *config; state->device = device;
  state->blocks = (device.count + kThreads - 1) / kThreads;
  check(cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking), "aerodynamic stream creation");
  for (auto& population : state->populations)
    check(cudaMalloc(reinterpret_cast<void**>(&population), size_t(device.count) * 19 * sizeof(float)), "aerodynamic population allocation");
  check(cudaMalloc(reinterpret_cast<void**>(&state->macro), size_t(device.count) * sizeof(float4)), "aerodynamic macro allocation");
  check(cudaMalloc(reinterpret_cast<void**>(&state->solid), device.count), "aerodynamic geometry allocation");
  check(cudaMalloc(reinterpret_cast<void**>(&state->block_totals), state->blocks * sizeof(Totals)), "aerodynamic reduction allocation");
  check(cudaMalloc(reinterpret_cast<void**>(&state->device_totals), sizeof(Totals)), "aerodynamic diagnostic allocation");
  check(cudaMallocHost(reinterpret_cast<void**>(&state->host_totals), sizeof(Totals)), "aerodynamic diagnostic host allocation");
  state->sample_capacity = std::min(size_t(device.count), size_t(262144));
  check(cudaMalloc(reinterpret_cast<void**>(&state->samples), state->sample_capacity * 8 * sizeof(float)), "aerodynamic preview allocation");
  initialize<<<state->blocks, kThreads, 0, state->stream>>>(device, state->populations[0], state->macro, state->solid);
  check(cudaGetLastError(), "aerodynamic initialization");
  AeroDiagnostics initial{};
  diagnostics(*state, initial);
  state->initial_mass = initial.mass_kg;
  *out_handle = state.release();
  return 0;
} catch (const std::exception& e) { return error(buffer, size, e.what()); }
  catch (...) { return error(buffer, size, "unknown aerodynamic creation failure"); }

extern "C" int aero_advance(void* handle, const uint32_t steps, AeroDiagnostics* out, char* buffer, const size_t size) try {
  require(handle != nullptr && out != nullptr, "null aerodynamic advance argument");
  auto& state = *static_cast<State*>(handle);
  require(!state.failed, "aerodynamic handle is halted after an unstable state");
  require(steps <= 100000 && state.steps <= std::numeric_limits<uint64_t>::max() - steps,
          "aerodynamic advance exceeds step-count limit");
  require((double(state.steps) + steps) * state.config.dt_s <= 1.0e12, "aerodynamic simulation exceeds supported physical clock");
  for (uint32_t step = 0; step < steps; ++step) {
    stream_collide<<<state.blocks, kThreads, 0, state.stream>>>(state.device,
        state.populations[state.current], state.populations[1 - state.current], state.macro, state.solid);
    check(cudaGetLastError(), "aerodynamic stream/collide launch");
    state.current = 1 - state.current;
    ++state.steps;
  }
  diagnostics(state, *out);
  return 0;
} catch (const std::exception& e) { return error(buffer, size, e.what()); }
  catch (...) { return error(buffer, size, "unknown aerodynamic advance failure"); }

extern "C" int aero_diagnostics(void* handle, AeroDiagnostics* out, char* buffer, const size_t size) try {
  require(handle != nullptr && out != nullptr, "null aerodynamic diagnostics argument");
  diagnostics(*static_cast<State*>(handle), *out);
  return 0;
} catch (const std::exception& e) { return error(buffer, size, e.what()); }
  catch (...) { return error(buffer, size, "unknown aerodynamic diagnostics failure"); }

extern "C" int aero_sample(void* handle, float* output, const size_t capacity, size_t* out_count, char* buffer, const size_t size) try {
  require(handle != nullptr && out_count != nullptr, "null aerodynamic sample argument");
  *out_count = 0;
  auto& state = *static_cast<State*>(handle);
  require(capacity <= kMaxSamples, "aerodynamic preview exceeds 1,048,576 records");
  unsigned stride = 1;
  const auto count_at = [&](const unsigned s) {
    return size_t((state.device.nx + s - 1) / s) * ((state.device.ny + s - 1) / s) *
        ((state.device.nz + s - 1) / s);
  };
  if (capacity == 0) return 0;
  // At most 512 bounded iterations, independent of cell count. This exact
  // integer definition avoids CPU/client cube-root rounding disagreement.
  while (count_at(stride) > capacity) ++stride;
  const size_t count = count_at(stride);
  sample(state, output, count, stride); *out_count = count;
  return 0;
} catch (const std::exception& e) { return error(buffer, size, e.what()); }
  catch (...) { return error(buffer, size, "unknown aerodynamic sampling failure"); }

extern "C" int aero_download(void* handle, float* output, const size_t capacity, char* buffer, const size_t size) try {
  require(handle != nullptr, "null aerodynamic download handle");
  auto& state = *static_cast<State*>(handle);
  require(capacity >= state.device.count, "aerodynamic full-field buffer is too small");
  sample(state, output, state.device.count, 1);
  return 0;
} catch (const std::exception& e) { return error(buffer, size, e.what()); }
  catch (...) { return error(buffer, size, "unknown aerodynamic field download failure"); }

extern "C" void aero_destroy(void* handle) { delete static_cast<State*>(handle); }

#ifdef AERO_SELF_TEST
// Reproducible validation executable without adding a production ABI dependency:
// nvcc -std=c++17 -O3 -arch=sm_121 -DAERO_SELF_TEST aero.cu -o /tmp/aero_check
#include <chrono>
#include <cstring>
#include <vector>

namespace {
struct TestHandle {
  void* value = nullptr;
  explicit TestHandle(const AeroConfig& c) {
    char message[512]{};
    if (aero_create(&c, &value, message, sizeof(message))) throw std::runtime_error(message);
  }
  ~TestHandle() { aero_destroy(value); }
  TestHandle(const TestHandle&) = delete;
  TestHandle& operator=(const TestHandle&) = delete;
  AeroDiagnostics advance(const unsigned n) const {
    char message[512]{}; AeroDiagnostics d{};
    if (aero_advance(value, n, &d, message, sizeof(message))) throw std::runtime_error(message);
    require(d.unstable == 0, "validation entered warned low-Mach/density range");
    require(std::abs(d.mass_relative_error) < 1.0e-5, "mass conservation exceeded 1e-5");
    return d;
  }
  std::vector<float> download(const AeroConfig& c) const {
    const size_t count = size_t(c.nx) * c.ny * c.nz;
    std::vector<float> result(count * 8);
    char message[512]{};
    if (aero_download(value, result.data(), count, message, sizeof(message))) throw std::runtime_error(message);
    for (const float x : result) require(std::isfinite(x), "download contains nonfinite fields");
    return result;
  }
};

AeroConfig test_config(const unsigned scenario, const unsigned nx, const unsigned ny, const unsigned nz) {
  AeroConfig c{};
  c.nx = nx; c.ny = ny; c.nz = nz; c.scenario = scenario;
  c.dx_m = 1.0e-3; c.dt_s = 1.0e-3; c.density_kg_m3 = 1.2;
  c.kinematic_viscosity_m2_s = 8.0e-5; c.reference_velocity_m_s = 0.02;
  return c;
}

void invalid_config_tests() {
  const auto rejects = [](const AeroConfig& c) {
    char message[8]{}; void* handle = reinterpret_cast<void*>(uintptr_t(1));
    require(aero_create(&c, &handle, message, sizeof(message)) != 0 && handle == nullptr &&
            message[7] == '\0', "invalid configuration was not safely rejected");
  };
  auto c = test_config(AERO_SHEAR_WAVE, 8, 16, 8);
  c.nx = 0; rejects(c); c.nx = 513; rejects(c); c.nx = 8;
  c.dx_m = std::numeric_limits<double>::quiet_NaN(); rejects(c); c.dx_m = 1.0e-3;
  c.dt_s = 1.0e-300; rejects(c); c.dt_s = 1.0e-3;
  c.kinematic_viscosity_m2_s = 1.0e-12; rejects(c); c.kinematic_viscosity_m2_s = 8.0e-5;
  c.reference_velocity_m_s = 0.2; rejects(c); c.reference_velocity_m_s = 0.02;
  c.acceleration_m_s2[0] = 1.0e300; rejects(c);
  std::puts("{\"test\":\"invalid_config\",\"pass\":true}");
}

double shear_test(const unsigned ny) {
  auto c = test_config(AERO_SHEAR_WAVE, 8, ny, 8);
  c.dx_m = 1.0 / ny; c.kinematic_viscosity_m2_s = 0.01;
  c.dt_s = 0.08 * c.dx_m * c.dx_m / c.kinematic_viscosity_m2_s;
  TestHandle handle(c);
  const auto d = handle.advance(ny * ny / 4);
  const auto fields = handle.download(c);
  double error_sq = 0.0, exact_sq = 0.0;
  const double amplitude = c.reference_velocity_m_s * std::exp(-c.kinematic_viscosity_m2_s * 4.0 * kPi * kPi * d.time_s);
  for (size_t i = 0; i < fields.size() / 8; ++i) {
    const unsigned y = (i / c.nx) % c.ny;
    const double exact = amplitude * std::sin(2.0 * kPi * (y + 0.5) / ny);
    error_sq += std::pow(fields[8 * i + 3] - exact, 2) +
        std::pow(fields[8 * i + 4], 2) + std::pow(fields[8 * i + 5], 2);
    exact_sq += exact * exact;
  }
  const double relative_error = std::sqrt(error_sq / exact_sq);
  std::printf("{\"test\":\"shear_decay\",\"ny\":%u,\"time_s\":%.9g,\"relative_l2\":%.9g,\"mass_error\":%.9g}\n",
      ny, d.time_s, relative_error, d.mass_relative_error);
  require(relative_error < 0.025, "shear-wave decay error exceeds 2.5%");
  return relative_error;
}

void batch_reversal_sampling_test() {
  auto c = test_config(AERO_SHEAR_WAVE, 11, 19, 13);
  TestHandle batched(c), singles(c);
  auto reverse_config = c; reverse_config.reference_velocity_m_s *= -1;
  TestHandle reversed(reverse_config);
  batched.advance(37); reversed.advance(37);
  for (int i = 0; i < 37; ++i) singles.advance(1);
  const auto a = batched.download(c), b = singles.download(c), r = reversed.download(c);
  require(a == b, "batching/diagnostic calls changed the aerodynamic trajectory");
  double reversal_error = 0.0;
  for (size_t i = 0; i < a.size() / 8; ++i)
    for (unsigned axis = 3; axis < 6; ++axis)
      reversal_error = std::max(reversal_error, std::abs(double(a[8 * i + axis]) + r[8 * i + axis]));
  require(reversal_error < 1.0e-7, "shear reversal symmetry failed");
  char message[512]{};
  for (const size_t capacity : {size_t(0), size_t(1), size_t(7), size_t(32), size_t(128), size_t(2717)}) {
    std::vector<float> sampled(capacity * 8 + 8, -100.0f);
    size_t count = std::numeric_limits<size_t>::max();
    require(aero_sample(batched.value, sampled.data(), capacity, &count, message, sizeof(message)) == 0, message);
    unsigned stride = 1;
    const auto at_stride = [&](const unsigned s) { return size_t((c.nx + s - 1) / s) * ((c.ny + s - 1) / s) * ((c.nz + s - 1) / s); };
    if (capacity != 0) while (at_stride(stride) > capacity) ++stride;
    require(count == (capacity == 0 ? 0 : at_stride(stride)), "sampling count/axis-stride mismatch");
    size_t sample_index = 0;
    if (capacity != 0)
      for (unsigned z = 0; z < c.nz; z += stride)
        for (unsigned y = 0; y < c.ny; y += stride)
          for (unsigned x = 0; x < c.nx; x += stride, ++sample_index) {
            const size_t source = (size_t(z) * c.ny + y) * c.nx + x;
            require(std::memcmp(&sampled[sample_index * 8], &a[source * 8], 8 * sizeof(float)) == 0,
                    "sampling is not the documented stable Cartesian subset");
          }
    for (size_t i = count * 8; i < sampled.size(); ++i) require(sampled[i] == -100.0f, "sampling wrote beyond count");
  }
  std::printf("{\"test\":\"batch_reversal_sampling\",\"bitwise_batch_equal\":true,\"reversal_max_m_s\":%.9g}\n", reversal_error);
}

double poiseuille_exact(const AeroConfig& c, const unsigned y, const double time) {
  const double height = (c.ny - 2) * c.dx_m, distance = (y - 0.5) * c.dx_m;
  const double acceleration = c.acceleration_m_s2[0], viscosity = c.kinematic_viscosity_m2_s;
  double velocity = acceleration * distance * (height - distance) / (2.0 * viscosity);
  for (unsigned n = 1; n < 128; n += 2) {
    const double wave = n * kPi / height;
    velocity -= 4.0 * acceleration * height * height / (viscosity * std::pow(kPi * n, 3)) *
        std::sin(wave * distance) * std::exp(-viscosity * wave * wave * time);
  }
  return velocity;
}

void poiseuille_test(const double viscosity_lb, const bool reverse) {
  auto c = test_config(AERO_POISEUILLE, 8, 18, 8);
  c.kinematic_viscosity_m2_s = viscosity_lb * c.dx_m * c.dx_m / c.dt_s;
  c.reference_velocity_m_s = 0.0;
  const double height = (c.ny - 2) * c.dx_m;
  c.acceleration_m_s2[0] = (reverse ? -1.0 : 1.0) * 8.0 * c.kinematic_viscosity_m2_s * 0.01 / (height * height);
  TestHandle handle(c);
  const auto initial = handle.download(c);
  for (size_t i = 0; i < initial.size() / 8; ++i) require(initial[8 * i + 3] == 0.0f, "forced t0 has a half-step velocity offset");
  const unsigned settling_steps = unsigned(std::ceil(12.0 * height * height / (kPi * kPi * c.kinematic_viscosity_m2_s * c.dt_s)));
  unsigned elapsed = 0;
  for (const unsigned target : {128u, settling_steps}) {
    const auto d = handle.advance(target - elapsed); elapsed = target;
    const auto fields = handle.download(c);
    double error_sq = 0.0, exact_sq = 0.0, transverse = 0.0;
    for (size_t i = 0; i < fields.size() / 8; ++i) {
      if (fields[8 * i + 7] != 0.0f) {
        require(fields[8 * i + 3] == 0.0f, "stationary wall acquired a velocity");
        continue;
      }
      const double exact = poiseuille_exact(c, (i / c.nx) % c.ny, d.time_s);
      error_sq += std::pow(fields[8 * i + 3] - exact, 2); exact_sq += exact * exact;
      transverse = std::max(transverse, std::hypot(double(fields[8 * i + 4]), double(fields[8 * i + 5])));
    }
    const double relative_error = std::sqrt(error_sq / exact_sq);
    std::printf("{\"test\":\"poiseuille\",\"nu_lattice\":%.9g,\"reverse\":%s,\"steps\":%u,\"relative_l2\":%.9g,\"mass_error\":%.9g,\"transverse_m_s\":%.9g}\n",
        viscosity_lb, reverse ? "true" : "false", target, relative_error, d.mass_relative_error, transverse);
    require(relative_error < (target == 128 ? 0.005 : 0.0001), "Poiseuille analytic profile error exceeded gate");
    require(transverse < 1.0e-6, "plane Poiseuille acquired transverse flow");
  }
}

void geometry_test(const unsigned scenario) {
  auto c = test_config(scenario, 64, 40, 32);
  c.obstacle_radius_m = 4 * c.dx_m;
  c.foil_chord_m = 24 * c.dx_m; c.foil_span_m = 16 * c.dx_m; c.foil_angle_deg = 12.0;
  const double height = (c.ny - 2) * c.dx_m;
  c.acceleration_m_s2[0] = 8.0 * c.kinematic_viscosity_m2_s * c.reference_velocity_m_s / (height * height);
  TestHandle handle(c);
  const auto d = handle.advance(256);
  const auto fields = handle.download(c);
  size_t obstacle_cells = 0;
  for (size_t i = 0; i < fields.size() / 8; ++i) {
    if (fields[8 * i + 7] >= 2) ++obstacle_cells;
    if (fields[8 * i + 7] != 0)
      require(fields[8 * i + 3] == 0 && fields[8 * i + 4] == 0 && fields[8 * i + 5] == 0, "obstacle no-slip field failed");
  }
  require(obstacle_cells != 0, "obstacle geometry has no resolved solid cells");
  std::printf("{\"test\":\"obstacle_smoke\",\"scenario\":%u,\"solid_obstacle_cells\":%zu,\"max_mach\":%.9g,\"mass_error\":%.9g}\n",
      scenario, obstacle_cells, d.max_mach, d.mass_relative_error);
}

double vortex_refinement_test(const unsigned n) {
  auto c = test_config(AERO_TAYLOR_GREEN_3D, n, n, n);
  c.dx_m = 1.0 / n; c.kinematic_viscosity_m2_s = 0.01;
  c.dt_s = 0.08 * c.dx_m * c.dx_m / c.kinematic_viscosity_m2_s;
  c.reference_velocity_m_s = 0.1;
  TestHandle handle(c);
  const auto d = handle.advance(n * n / 16);
  std::printf("{\"test\":\"vortex_3d_refinement\",\"n\":%u,\"time_s\":%.9g,\"energy_j\":%.12g,\"max_divergence_s_inv\":%.9g,\"mass_error\":%.9g}\n",
      n, d.time_s, d.kinetic_energy_j, d.max_divergence_s_inv, d.mass_relative_error);
  return d.kinetic_energy_j;
}

void halted_state_test() {
  auto c = test_config(AERO_SHEAR_WAVE, 8, 8, 8);
  TestHandle handle(c);
  auto& state = *static_cast<State*>(handle.value);
  check(cudaMemsetAsync(state.macro, 255, sizeof(float4), state.stream), "test nonfinite injection");
  char message[512]{}; AeroDiagnostics d{};
  require(aero_diagnostics(handle.value, &d, message, sizeof(message)) != 0 && (d.unstable & 4) != 0,
          "nonfinite state was not rejected");
  require(aero_advance(handle.value, 1, &d, message, sizeof(message)) != 0, "halted state was advanced");
  float sample[8]{}; size_t count = 1;
  require(aero_sample(handle.value, sample, 1, &count, message, sizeof(message)) != 0 && count == 0,
          "halted state published a field sample");
  std::puts("{\"test\":\"nonfinite_halts\",\"pass\":true}");
}

void vortex_and_throughput_test(const bool benchmark) {
  const unsigned n = benchmark ? 128 : 32;
  auto c = test_config(AERO_TAYLOR_GREEN_3D, n, n, n);
  TestHandle handle(c);
  const auto initial = handle.advance(0);
  require(initial.max_divergence_s_inv < 1.0e-3, "Taylor-Green initialization is not discretely solenoidal");
  handle.advance(8);
  const unsigned steps = benchmark ? 128 : 256;
  const auto start = std::chrono::steady_clock::now();
  const auto d = handle.advance(steps);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  require(d.kinetic_energy_j > 0.0 && d.kinetic_energy_j < initial.kinetic_energy_j, "unforced vortex energy did not decay");
  std::printf("{\"test\":\"vortex_throughput\",\"n\":%u,\"steps\":%u,\"wall_seconds\":%.9g,\"million_cell_updates_s\":%.9g,\"energy_ratio\":%.9g,\"max_mach\":%.9g,\"mass_error\":%.9g}\n",
      n, steps, seconds, double(n) * n * n * steps / seconds / 1.0e6,
      d.kinetic_energy_j / initial.kinetic_energy_j, d.max_mach, d.mass_relative_error);
}
} // namespace

int main(int argc, char** argv) try {
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  const bool benchmark_only = argc > 1 && std::string(argv[1]) == "--bench-only";
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (!benchmark_only) {
    invalid_config_tests(); batch_reversal_sampling_test(); halted_state_test();
    const double e16 = shear_test(16), e32 = shear_test(32);
    require(e16 > 2.8 * e32, "shear refinement did not reduce error at approximately second order");
    if (!quick) {
      const double e64 = shear_test(64);
      require(e32 > 2.5 * e64 && e64 < 0.003, "fine shear refinement failed accuracy/order gate");
    }
    poiseuille_test(0.1, false); poiseuille_test(0.1, true);
    if (!quick) { poiseuille_test(0.05, false); poiseuille_test(0.2, false); }
    geometry_test(AERO_SPHERE_CHANNEL); geometry_test(AERO_FOIL_CHANNEL);
    if (!quick) {
      const double e16 = vortex_refinement_test(16), e32 = vortex_refinement_test(32), e64 = vortex_refinement_test(64);
      require(std::abs(e32 - e64) < 0.4 * std::abs(e16 - e32), "3D vortex kinetic energy did not self-converge under diffusive refinement");
    }
    vortex_and_throughput_test(false);
  }
  if (!quick) vortex_and_throughput_test(true);
  std::puts("{\"result\":\"PASS\"}");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "aero validation FAILED: %s\n", e.what()); return 1;
} catch (...) {
  std::fprintf(stderr, "aero validation FAILED: unknown exception\n"); return 1;
}
#endif
