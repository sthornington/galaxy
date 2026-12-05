// Included inside sim_cuda.cu's private namespace, after particle compaction
// kernels. A global Morton hierarchy keeps close halo pairs in the force law
// and bounds exact leaf work independently of dense-cell occupancy.

__device__ __forceinline__ std::uint64_t spread_morton_bits(std::uint64_t x) {
  x &= 0x1fffffULL;
  x = (x | x << 32) & 0x1f00000000ffffULL;
  x = (x | x << 16) & 0x1f0000ff0000ffULL;
  x = (x | x << 8) & 0x100f00f00f00f00fULL;
  x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
  return (x | x << 2) & 0x1249249249249249ULL;
}

__global__ void make_gravity_keys(const SimCudaParticle* particles,
                                 const int* source_indices, const std::uint32_t count,
                                 const double3 origin, const double3 length,
                                 std::uint64_t* keys, int* sorted_indices) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int index = source_indices[i];
  const SimCudaParticle& p = particles[index];
  const auto x = static_cast<std::uint64_t>(fmin(fmax((p.position_kpc[0] - origin.x) / length.x, 0.0), 1.0) * 2097151.0);
  const auto y = static_cast<std::uint64_t>(fmin(fmax((p.position_kpc[1] - origin.y) / length.y, 0.0), 1.0) * 2097151.0);
  const auto z = static_cast<std::uint64_t>(fmin(fmax((p.position_kpc[2] - origin.z) / length.z, 0.0), 1.0) * 2097151.0);
  keys[i] = (spread_morton_bits(x) << 2) | (spread_morton_bits(y) << 1) | spread_morton_bits(z);
  sorted_indices[i] = index;
}

__global__ void build_gravity_leaves(const SimCudaParticle* particles,
                                    const int* sorted_indices, const int* leaf_starts,
                                    const int* leaf_sizes, const std::uint32_t count,
                                    const std::uint32_t leaf_capacity,
                                    const std::uint32_t leaf_base, const double3 origin,
                                    GravityTreeNode* nodes, double3* centers,
                                    float4* source_posm, float* source_softening) {
  const std::uint32_t global_lane = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t leaf = global_lane / kTreeLeafParticles;
  const int lane = threadIdx.x & 31;
  if (leaf >= leaf_capacity) return;
  const std::uint32_t begin = leaf_starts[leaf];
  const std::uint32_t end = begin + leaf_sizes[begin];
  const std::uint32_t source_slot = begin + lane;
  const bool valid = source_slot < end;
  SimCudaParticle p{};
  if (valid) p = particles[sorted_indices[source_slot]];
  double mass = p.mass_msun;
  double sx = mass * (p.position_kpc[0] - origin.x);
  double sy = mass * (p.position_kpc[1] - origin.y);
  double sz = mass * (p.position_kpc[2] - origin.z);
  double lo_x = valid ? p.position_kpc[0] : INFINITY;
  double lo_y = valid ? p.position_kpc[1] : INFINITY;
  double lo_z = valid ? p.position_kpc[2] : INFINITY;
  double hi_x = valid ? p.position_kpc[0] : -INFINITY;
  double hi_y = valid ? p.position_kpc[1] : -INFINITY;
  double hi_z = valid ? p.position_kpc[2] : -INFINITY;
  float eps_min = valid ? p.softening_kpc : INFINITY;
  float eps_max = valid ? p.softening_kpc : 0.0f;
  for (int offset = 16; offset > 0; offset >>= 1) {
    mass += __shfl_down_sync(0xffffffff, mass, offset);
    sx += __shfl_down_sync(0xffffffff, sx, offset);
    sy += __shfl_down_sync(0xffffffff, sy, offset);
    sz += __shfl_down_sync(0xffffffff, sz, offset);
    lo_x = fmin(lo_x, __shfl_down_sync(0xffffffff, lo_x, offset));
    lo_y = fmin(lo_y, __shfl_down_sync(0xffffffff, lo_y, offset));
    lo_z = fmin(lo_z, __shfl_down_sync(0xffffffff, lo_z, offset));
    hi_x = fmax(hi_x, __shfl_down_sync(0xffffffff, hi_x, offset));
    hi_y = fmax(hi_y, __shfl_down_sync(0xffffffff, hi_y, offset));
    hi_z = fmax(hi_z, __shfl_down_sync(0xffffffff, hi_z, offset));
    eps_min = fminf(eps_min, __shfl_down_sync(0xffffffff, eps_min, offset));
    eps_max = fmaxf(eps_max, __shfl_down_sync(0xffffffff, eps_max, offset));
  }
  const double cx = __shfl_sync(0xffffffff, 0.5 * (lo_x + hi_x), 0);
  const double cy = __shfl_sync(0xffffffff, 0.5 * (lo_y + hi_y), 0);
  const double cz = __shfl_sync(0xffffffff, 0.5 * (lo_z + hi_z), 0);
  if (lane == 0) {
    GravityTreeNode node{};
    node.left = UINT_MAX;
    node.begin = begin;
    node.end = end;
    centers[leaf] = make_double3(0.0, 0.0, 0.0);
    if (mass > 0.0) {
      node.com_mass = make_float4(sx / mass, sy / mass, sz / mass, mass);
      node.lower = make_float4(nextafterf(static_cast<float>(lo_x - origin.x), -INFINITY),
                              nextafterf(static_cast<float>(lo_y - origin.y), -INFINITY),
                              nextafterf(static_cast<float>(lo_z - origin.z), -INFINITY), eps_min);
      node.upper = make_float4(nextafterf(static_cast<float>(hi_x - origin.x), INFINITY),
                              nextafterf(static_cast<float>(hi_y - origin.y), INFINITY),
                              nextafterf(static_cast<float>(hi_z - origin.z), INFINITY), eps_max);
      centers[leaf] = make_double3(cx, cy, cz);
    }
    nodes[leaf_base + leaf] = node;
  }
  if (valid) {
    source_posm[source_slot] = make_float4(p.position_kpc[0] - cx, p.position_kpc[1] - cy,
                                         p.position_kpc[2] - cz, p.mass_msun);
    source_softening[source_slot] = p.softening_kpc;
  }
}

// Linear radix BVH: internal ranges split at the highest differing Morton
// bit, not at a fixed particle-count midpoint. Equal codes append leaf index
// bits, so coincident clouds have deterministic, finite topology.
__device__ __forceinline__ int gravity_prefix(const std::uint64_t* keys, const int* starts,
                                               const int count, const int a, const int b) {
  if (b < 0 || b >= count) return -1;
  const auto ka = keys[starts == nullptr ? a : starts[a]];
  const auto kb = keys[starts == nullptr ? b : starts[b]];
  return ka == kb ? 64 + __clz(static_cast<unsigned>(a ^ b)) : __clzll(ka ^ kb);
}

struct RadixRange { int first, last, split; };

__device__ __forceinline__ RadixRange gravity_radix_range(const std::uint64_t* keys,
    const int* starts, const int count, const int index) {
  const int direction = gravity_prefix(keys, starts, count, index, index + 1) >=
                        gravity_prefix(keys, starts, count, index, index - 1) ? 1 : -1;
  const int minimum = gravity_prefix(keys, starts, count, index, index - direction);
  int maximum_length = 2;
  while (gravity_prefix(keys, starts, count, index, index + maximum_length * direction) > minimum)
    maximum_length *= 2;
  int length = 0;
  for (int step = maximum_length / 2; step > 0; step /= 2)
    if (gravity_prefix(keys, starts, count, index, index + (length + step) * direction) > minimum)
      length += step;
  const int other = index + length * direction;
  const int first = min(index, other), last = max(index, other);
  const int common = gravity_prefix(keys, starts, count, first, last);
  int split = first, step = last - first;
  do {
    step = (step + 1) / 2;
    const int candidate = split + step;
    if (candidate < last && gravity_prefix(keys, starts, count, first, candidate) > common)
      split = candidate;
  } while (step > 1);
  return {first, last, split};
}

// Discover maximal prefix subtrees with <=32 sources without allocating a
// full per-particle BVH: only a large node's small children become leaves.
__global__ void find_gravity_leaf_ranges(const std::uint64_t* keys, const int count, int* sizes) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (count <= kTreeLeafParticles) { if (index == 0) sizes[0] = count; return; }
  if (index >= count - 1) return;
  const auto range = gravity_radix_range(keys, nullptr, count, index);
  if (range.last - range.first + 1 <= kTreeLeafParticles) return;
  const int left_size = range.split - range.first + 1, right_size = range.last - range.split;
  if (left_size <= kTreeLeafParticles) sizes[range.first] = left_size;
  if (right_size <= kTreeLeafParticles) sizes[range.split + 1] = right_size;
}

struct GravityLeafPredicate {
  const int* sizes;
  __device__ bool operator()(const int index) const { return sizes[index] > 0; }
};

__global__ void build_gravity_topology(const std::uint64_t* keys, const int* starts,
    const int source_count, const int leaf_count, GravityTreeNode* nodes,
    int* parents, int* right_children, int* arrivals) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= leaf_count - 1) return;
  const auto range = gravity_radix_range(keys, starts, leaf_count, index);
  const int base = leaf_count - 1;
  const int left = range.split == range.first ? base + range.split : range.split;
  const int right = range.split + 1 == range.last ? base + range.split + 1 : range.split + 1;
  nodes[index].left = left;
  nodes[index].begin = starts[range.first];
  nodes[index].end = range.last + 1 < leaf_count ? starts[range.last + 1] : source_count;
  parents[left] = index; parents[right] = index;
  right_children[index] = right;
  arrivals[index] = 0;
}

__global__ void build_gravity_escapes(GravityTreeNode* nodes, const int* parents,
                                      const int* right_children, const int node_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= node_count) return;
  int cursor = index;
  while (cursor != 0) {
    const int parent = parents[cursor];
    if (static_cast<int>(nodes[parent].left) == cursor) {
      nodes[index].escape = right_children[parent]; return;
    }
    cursor = parent;
  }
  nodes[index].escape = node_count;
}

__device__ void merge_gravity_children(GravityTreeNode* nodes, const int* right_children, int slot) {
  const GravityTreeNode a = nodes[nodes[slot].left], b = nodes[right_children[slot]];
  GravityTreeNode out = nodes[slot];
  if (!(a.com_mass.w > 0.0f)) { out.com_mass = b.com_mass; out.lower = b.lower; out.upper = b.upper; nodes[slot] = out; return; }
  if (!(b.com_mass.w > 0.0f)) { out.com_mass = a.com_mass; out.lower = a.lower; out.upper = a.upper; nodes[slot] = out; return; }
  const double mass = static_cast<double>(a.com_mass.w) + b.com_mass.w;
  out.com_mass = make_float4((static_cast<double>(a.com_mass.x) * a.com_mass.w + static_cast<double>(b.com_mass.x) * b.com_mass.w) / mass,
                            (static_cast<double>(a.com_mass.y) * a.com_mass.w + static_cast<double>(b.com_mass.y) * b.com_mass.w) / mass,
                            (static_cast<double>(a.com_mass.z) * a.com_mass.w + static_cast<double>(b.com_mass.z) * b.com_mass.w) / mass, mass);
  out.lower = make_float4(fminf(a.lower.x, b.lower.x), fminf(a.lower.y, b.lower.y), fminf(a.lower.z, b.lower.z), fminf(a.lower.w, b.lower.w));
  out.upper = make_float4(fmaxf(a.upper.x, b.upper.x), fmaxf(a.upper.y, b.upper.y), fmaxf(a.upper.z, b.upper.z), fmaxf(a.upper.w, b.upper.w));
  nodes[slot] = out;
}

// Each leaf publishes its subtree up the radix tree. The second child to
// arrive acquires its sibling's writes and merges in fixed left/right order.
__global__ void refit_gravity_tree(GravityTreeNode* nodes, const int* parents,
                                  const int* right_children, int* arrivals, const int leaves) {
  const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf >= leaves) return;
  int node = leaves - 1 + leaf;
  while (node != 0) {
    node = parents[node];
    cuda::atomic_ref<int, cuda::thread_scope_device> ready(arrivals[node]);
    if (ready.fetch_add(1, cuda::memory_order_acq_rel) == 0) return;
    merge_gravity_children(nodes, right_children, node);
  }
}

int build_global_gravity_tree(DeviceState* state, char* error_buffer, const std::size_t error_buffer_len) {
  const std::uint32_t count = state->short_source_particle_count;
  if (count == 0) return 0;
  constexpr int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  if (state->gravity_keys == nullptr &&
      cudaMalloc(reinterpret_cast<void**>(&state->gravity_keys), sizeof(std::uint64_t) * count) != cudaSuccess) {
    fill_error(error_buffer, error_buffer_len, "gravity key allocation failed"); return 1;
  }
  if (state->gravity_leaf_starts == nullptr) {
    if (cudaMalloc(reinterpret_cast<void**>(&state->gravity_leaf_starts), sizeof(int) * count) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&state->gravity_leaf_sizes), sizeof(int) * count) != cudaSuccess) {
      fill_error(error_buffer, error_buffer_len, "gravity leaf discovery allocation failed"); return 1;
    }
  }
  for (int axis = 0; axis < 3; ++axis) state->gravity_origin[axis] = state->domain_origin[axis];
  const double3 origin = make_double3(state->gravity_origin[0], state->gravity_origin[1], state->gravity_origin[2]);
  make_gravity_keys<<<blocks, threads, 0, state->compute_stream>>>(state->particles,
      state->short_source_particle_indices, count, origin,
      make_double3(state->box_length[0], state->box_length[1], state->box_length[2]),
      state->gravity_keys, state->short_sorted_particle_indices);
  try {
    // Stable ordering also makes equal Morton keys deterministic across builds.
    thrust::stable_sort_by_key(state->thrust_policy(),
        thrust::device_pointer_cast(state->gravity_keys), thrust::device_pointer_cast(state->gravity_keys + count),
        thrust::device_pointer_cast(state->short_sorted_particle_indices));
  } catch (const std::exception& error) { fill_error(error_buffer, error_buffer_len, error.what()); return 1; }
  if (!particle_reorder_disabled()) {
    gather_particles_traversal_order<<<(state->particle_count + threads - 1) / threads, threads, 0, state->compute_stream>>>(
        state->particles, state->time_bins, state->accel_mag, state->smoothing_h, state->birth_time_myr,
        state->particle_ids, state->short_sorted_particle_indices, count, state->non_source_indices,
        state->particle_count, state->particles_scratch, state->time_bins_scratch, state->accel_mag_scratch,
        state->smoothing_h_scratch, state->birth_time_scratch, state->particle_ids_scratch, state->inverse_index);
    std::swap(state->particles, state->particles_scratch);
    std::swap(state->time_bins, state->time_bins_scratch);
    std::swap(state->accel_mag, state->accel_mag_scratch);
    std::swap(state->smoothing_h, state->smoothing_h_scratch);
    std::swap(state->birth_time_myr, state->birth_time_scratch);
    std::swap(state->particle_ids, state->particle_ids_scratch);
    remap_index_array<<<(state->galaxy_count + threads - 1) / threads, threads, 0, state->compute_stream>>>(
        state->galaxy_smbh_indices, state->galaxy_count, state->inverse_index);
    if (state->preview_visible_particle_count > 0)
      remap_index_array<<<(state->preview_visible_particle_count + threads - 1) / threads, threads, 0, state->compute_stream>>>(
          state->preview_visible_particle_indices, state->preview_visible_particle_count, state->inverse_index);
    fill_iota<<<blocks, threads, 0, state->compute_stream>>>(state->short_sorted_particle_indices, count, 0);
    fill_iota<<<blocks, threads, 0, state->compute_stream>>>(state->short_source_particle_indices, count, 0);
    if (state->non_source_count > 0)
      fill_iota<<<(state->non_source_count + threads - 1) / threads, threads, 0, state->compute_stream>>>(
          state->non_source_indices, state->non_source_count, count);
  }
  if (cudaMemsetAsync(state->gravity_leaf_sizes, 0, sizeof(int) * count, state->compute_stream) != cudaSuccess) {
    fill_error(error_buffer, error_buffer_len, "gravity leaf discovery clear failed"); return 1;
  }
  find_gravity_leaf_ranges<<<blocks, threads, 0, state->compute_stream>>>(state->gravity_keys, count, state->gravity_leaf_sizes);
  const auto leaves_begin = thrust::device_pointer_cast(state->gravity_leaf_starts);
  const auto leaves_end = thrust::copy_if(state->thrust_policy(),
      thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(count), leaves_begin,
      GravityLeafPredicate{state->gravity_leaf_sizes});
  const auto leaf_count = static_cast<std::uint32_t>(leaves_end - leaves_begin);
  if (leaf_count == 0 || leaf_count > count) {
    fill_error(error_buffer, error_buffer_len, "invalid gravity prefix partition"); return 1;
  }
  if (leaf_count > state->gravity_allocation_capacity) {
    cudaFree(state->gravity_nodes); state->gravity_nodes = nullptr;
    cudaFree(state->gravity_leaf_centers); state->gravity_leaf_centers = nullptr;
    cudaFree(state->gravity_parents); state->gravity_parents = nullptr;
    cudaFree(state->gravity_right); state->gravity_right = nullptr;
    cudaFree(state->gravity_arrivals); state->gravity_arrivals = nullptr;
    const auto capacity = std::min(count, leaf_count + leaf_count / 8 + 16);
    if (cudaMalloc(reinterpret_cast<void**>(&state->gravity_nodes), sizeof(GravityTreeNode) * (2u * capacity - 1u)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&state->gravity_leaf_centers), sizeof(double3) * capacity) != cudaSuccess) {
      fill_error(error_buffer, error_buffer_len, "global gravity node allocation failed"); return 1;
    }
    state->gravity_allocation_capacity = capacity;
  }
  if (state->gravity_parents == nullptr) {
    const auto capacity = state->gravity_allocation_capacity;
    if (cudaMalloc(reinterpret_cast<void**>(&state->gravity_parents), sizeof(int) * (2u * capacity - 1u)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&state->gravity_right), sizeof(int) * capacity) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&state->gravity_arrivals), sizeof(int) * capacity) != cudaSuccess) {
      fill_error(error_buffer, error_buffer_len, "gravity topology allocation failed"); return 1;
    }
  }
  state->gravity_leaf_capacity = leaf_count;
  state->gravity_leaf_base = leaf_count - 1;
  const std::uint32_t leaf_threads = leaf_count * kTreeLeafParticles;
  build_gravity_leaves<<<(leaf_threads + threads - 1) / threads, threads, 0, state->compute_stream>>>(
      state->particles, state->short_sorted_particle_indices, state->gravity_leaf_starts,
      state->gravity_leaf_sizes, count, leaf_count,
      state->gravity_leaf_base, origin, state->gravity_nodes, state->gravity_leaf_centers,
      state->sorted_source_posm, state->sorted_source_softening);
  if (leaf_count > 1) {
    const int internal_blocks = (leaf_count - 1 + threads - 1) / threads;
    build_gravity_topology<<<internal_blocks, threads, 0, state->compute_stream>>>(state->gravity_keys, state->gravity_leaf_starts,
        count, leaf_count, state->gravity_nodes, state->gravity_parents, state->gravity_right, state->gravity_arrivals);
    refit_gravity_tree<<<(leaf_count + threads - 1) / threads, threads, 0, state->compute_stream>>>(
        state->gravity_nodes, state->gravity_parents, state->gravity_right, state->gravity_arrivals, leaf_count);
  }
  build_gravity_escapes<<<(2 * leaf_count - 1 + threads - 1) / threads, threads, 0, state->compute_stream>>>(
      state->gravity_nodes, state->gravity_parents, state->gravity_right, 2 * leaf_count - 1);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) { fill_cuda_error(error_buffer, error_buffer_len, "global gravity tree build failed", status); return 1; }
  return 0;
}

__device__ __forceinline__ float3 sample_gravity_tree(
    const GravityTreeNode* nodes, const double3* centers, const std::uint32_t leaf_base,
    const float4* sources, const float* softenings, const std::uint32_t source_count,
    const int self_slot, const double3 position, const double3 origin,
    const float target_eps, const float target_mass, const float grav,
    const float theta_sq, const float half_inv_split, const float cutoff_sq,
    const bool coherent, const bool profile,
    std::uint32_t& visits, std::uint32_t& pairs, std::uint32_t& accepted) {
  float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);
  const float px = position.x - origin.x, py = position.y - origin.y, pz = position.z - origin.z;
  // Entry excludes inactive bins/tail lanes. Every member keeps participating
  // in the same walk; an out-of-cutoff lane votes not to open, never exits early.
  const unsigned mask = __activemask();
  std::uint32_t node_index = 0;
  while (node_index < 2 * leaf_base + 1) {
    if (profile) ++visits;
    const GravityTreeNode node = nodes[node_index];
    const float bx = fmaxf(fmaxf(node.lower.x - px, px - node.upper.x), 0.0f);
    const float by = fmaxf(fmaxf(node.lower.y - py, py - node.upper.y), 0.0f);
    const float bz = fmaxf(fmaxf(node.lower.z - pz, pz - node.upper.z), 0.0f);
    const bool relevant = node.com_mass.w > 0.0f && bx * bx + by * by + bz * bz <= cutoff_sq;
      float dx = node.com_mass.x - px, dy = node.com_mass.y - py, dz = node.com_mass.z - pz;
      // Membership follows sorted slots, not overlapping AABBs (coincident
      // particles can inhabit many nodes with identical geometric bounds).
      const bool contains_self = self_slot >= 0 &&
          static_cast<std::uint32_t>(self_slot) >= node.begin && static_cast<std::uint32_t>(self_slot) < node.end;
      const float mass = node.com_mass.w - (contains_self ? target_mass : 0.0f);
      if (contains_self && mass > 0.0f) {
        const float correction = node.com_mass.w / mass;
        dx *= correction; dy *= correction; dz *= correction;
      }
      const float r2 = dx * dx + dy * dy + dz * dz;
      const float width = fmaxf(node.upper.x - node.lower.x, fmaxf(node.upper.y - node.lower.y, node.upper.z - node.lower.z));
      const float node_eps = fmaxf(target_eps, node.upper.w);
      const float minimum_eps = fmaxf(target_eps, node.lower.w);
      const bool uniform_softening = target_eps >= node.upper.w || node.lower.w == node.upper.w;
      // A spatially compact node is not a single Plummer source when its
      // softenings differ. Bound that additional approximation separately;
      // otherwise a tiny hard component embedded in soft halo particles can
      // lose almost all of its force even with a small spatial opening angle.
      const bool softening_resolved = uniform_softening ||
          node_eps * node_eps - minimum_eps * minimum_eps <=
              0.05f * theta_sq * (r2 + minimum_eps * minimum_eps);
      // A compact, uniformly softened cloud is smooth even at r=0. Accepting
      // it bounds dense/coincident work; mixed near-field softenings descend.
      const float mac_distance_sq = r2 + (uniform_softening ? node_eps * node_eps : 0.0f);
      const bool accept = mass > 0.0f && softening_resolved && width * width <= theta_sq * mac_distance_sq &&
          (!contains_self || uniform_softening);
      const bool must_open = relevant && !accept && node.left != UINT_MAX;
      if (coherent ? __any_sync(mask, must_open) : must_open) {
        node_index = node.left;
        continue;
      }
      if (relevant) {
      if (accept) {
        if (profile) ++accepted;
        const float inv_r = rsqrtf(r2 + node_eps * node_eps);
        const float scale = grav * mass * inv_r * inv_r * inv_r *
            treepm_short_range_force_factor_analytic_f(r2, half_inv_split);
        acceleration.x += scale * dx; acceleration.y += scale * dy; acceleration.z += scale * dz;
      } else if (node.left == UINT_MAX) {
        const std::uint32_t leaf = node_index - leaf_base;
        const double3 center = centers[leaf];
        const float tx = position.x - center.x, ty = position.y - center.y, tz = position.z - center.z;
        for (std::uint32_t slot = node.begin; slot < node.end; ++slot) {
          if (static_cast<int>(slot) == self_slot) continue;
          if (profile) ++pairs;
          const float4 source = sources[slot];
          const float sx = source.x - tx, sy = source.y - ty, sz = source.z - tz;
          const float sr2 = sx * sx + sy * sy + sz * sz;
          if (sr2 == 0.0f || sr2 > cutoff_sq) continue;
          const float eps = fmaxf(target_eps, softenings[slot]);
          const float inv_r = rsqrtf(sr2 + eps * eps);
          const float scale = grav * source.w * inv_r * inv_r * inv_r *
              treepm_short_range_force_factor_analytic_f(sr2, half_inv_split);
          acceleration.x += scale * sx; acceleration.y += scale * sy; acceleration.z += scale * sz;
        }
      }
    }
    node_index = node.escape;
  }
  return acceleration;
}

// Full softened Newtonian potential for conservation diagnostics. Unlike the
// short-range kick this has no PM split or cutoff and includes all distances.
// The monopole estimate uses the same opening criterion as the force tree.
__device__ __forceinline__ double sample_gravity_potential(
    const GravityTreeNode* nodes, const double3* centers, const std::uint32_t leaf_base,
    const float4* sources, const float* softenings, const std::uint32_t source_count,
    const int self_slot, const double3 position, const double3 origin,
    const float target_eps, const float target_mass, const float theta_sq) {
  double potential = 0.0;
  const float px = position.x - origin.x, py = position.y - origin.y, pz = position.z - origin.z;
  std::uint32_t node_index = 0;
  while (node_index < 2 * leaf_base + 1) {
    const GravityTreeNode node = nodes[node_index];
    if (node.com_mass.w > 0.0f) {
      const bool contains_self = self_slot >= 0 &&
          static_cast<std::uint32_t>(self_slot) >= node.begin && static_cast<std::uint32_t>(self_slot) < node.end;
      float dx = node.com_mass.x - px, dy = node.com_mass.y - py, dz = node.com_mass.z - pz;
      const float mass = node.com_mass.w - (contains_self ? target_mass : 0.0f);
      if (contains_self && mass > 0.0f) {
        const float scale = node.com_mass.w / mass;
        dx *= scale; dy *= scale; dz *= scale;
      }
      const float r2 = dx * dx + dy * dy + dz * dz;
      const float width = fmaxf(node.upper.x - node.lower.x, fmaxf(node.upper.y - node.lower.y, node.upper.z - node.lower.z));
      const float eps = fmaxf(target_eps, node.upper.w);
      const float minimum_eps = fmaxf(target_eps, node.lower.w);
      const bool uniform = target_eps >= node.upper.w || node.lower.w == node.upper.w;
      const bool softening_resolved = uniform || eps * eps - minimum_eps * minimum_eps <=
          0.05f * theta_sq * (r2 + minimum_eps * minimum_eps);
      if (mass > 0.0f && softening_resolved && width * width <= theta_sq * (r2 + (uniform ? eps * eps : 0.0f)) && (!contains_self || uniform)) {
        potential -= static_cast<double>(mass * rsqrtf(r2 + eps * eps));
      } else if (node.left != UINT_MAX) {
        node_index = node.left; continue;
      } else {
        const std::uint32_t leaf = node_index - leaf_base;
        const double3 center = centers[leaf];
        const float tx = position.x - center.x, ty = position.y - center.y, tz = position.z - center.z;
        for (std::uint32_t slot = node.begin; slot < node.end; ++slot) {
          if (static_cast<int>(slot) == self_slot) continue;
          const float4 s = sources[slot];
          const float sx = s.x - tx, sy = s.y - ty, sz = s.z - tz;
          const float pair_eps = fmaxf(target_eps, softenings[slot]);
          potential -= static_cast<double>(s.w * rsqrtf(sx * sx + sy * sy + sz * sz + pair_eps * pair_eps));
        }
      }
    }
    node_index = node.escape;
  }
  return potential;
}
