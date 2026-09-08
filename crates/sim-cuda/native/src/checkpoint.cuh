// Versioned native continuation state. Scratch storage is rebuilt, but all
// physical sidecars and cached forces that affect subsequent kicks are saved.
// Fields are serialized individually: no pointers, C++ containers or padding.
namespace {
constexpr std::uint64_t kCheckpointMagic = 0x3130304144554347ULL; // GCUDA001

struct CheckpointWriter {
  std::vector<unsigned char> bytes;
  template <typename T> void scalar(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* first = reinterpret_cast<const unsigned char*>(&value);
    bytes.insert(bytes.end(), first, first + sizeof(T));
  }
  template <typename T> void device(const T* pointer, const std::size_t count, const bool allow_missing = false) {
    if (count == 0) return;
    const std::size_t old_size = bytes.size();
    bytes.resize(old_size + count * sizeof(T));
    const auto status = cudaMemcpy(bytes.data() + old_size, pointer, count * sizeof(T), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

struct CheckpointReader {
  const unsigned char* bytes;
  std::size_t size;
  std::size_t offset = 0;
  cudaStream_t stream = nullptr;
  std::uint64_t particle_count = 0;
  void require(const std::size_t amount) {
    if (amount > size - offset) throw std::runtime_error("truncated CUDA checkpoint");
  }
  template <typename T> void scalar(T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    if constexpr (std::is_same_v<T, bool>) {
      require(1);
      if (bytes[offset] > 1) throw std::runtime_error("invalid checkpoint boolean");
      value = bytes[offset++] != 0;
      return;
    }
    require(sizeof(T)); std::memcpy(&value, bytes + offset, sizeof(T)); offset += sizeof(T);
  }
  template <typename T> void device(T* pointer, const std::size_t count, const bool allow_missing = false) {
    if (count > (size - offset) / sizeof(T)) throw std::runtime_error("truncated CUDA checkpoint array");
    if (count == 0) return;
    if (pointer == nullptr) throw std::runtime_error("missing CUDA checkpoint allocation");
    std::vector<bool> seen;
    if constexpr (std::is_same_v<T, int> || std::is_same_v<T, std::uint64_t>) seen.resize(particle_count, false);
    if constexpr (std::is_arithmetic_v<T>) {
      for (std::size_t i = 0; i < count; ++i) {
        T value; std::memcpy(&value, bytes + offset + i * sizeof(T), sizeof(T));
        if constexpr (std::is_same_v<T, int>) {
          if ((value < 0 && !(allow_missing && value == -1)) || value >= static_cast<std::int64_t>(particle_count))
            throw std::runtime_error("checkpoint particle index out of bounds");
          if (value >= 0) {
            if (seen[value]) throw std::runtime_error("duplicate checkpoint particle index");
            seen[value] = true;
          }
        } else if constexpr (std::is_same_v<T, std::uint8_t>) {
          if (value > 1) throw std::runtime_error("checkpoint time bin out of bounds");
        } else if constexpr (std::is_same_v<T, std::uint64_t>) {
          if (value >= particle_count) throw std::runtime_error("checkpoint particle identity out of bounds");
          if (seen[value]) throw std::runtime_error("duplicate checkpoint particle identity");
          seen[value] = true;
        } else if constexpr (std::is_floating_point_v<T>) {
          const double maximum = std::is_same_v<T, double> ? 1.0e72 : 1.0e36;
          if (!std::isfinite(value) || std::abs(value) > maximum)
            throw std::runtime_error("checkpoint cache value exceeds supported range");
        }
      }
    }
    if constexpr (!std::is_arithmetic_v<T>) {
      for (std::size_t i = 0; i < count; ++i) {
        T value; std::memcpy(&value, bytes + offset + i * sizeof(T), sizeof(T));
        bool finite = true;
        if constexpr (std::is_same_v<T, float4>) {
          finite = std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) && std::isfinite(value.w);
        } else if constexpr (std::is_same_v<T, float2>) {
          finite = std::isfinite(value.x) && std::isfinite(value.y);
        } else if constexpr (std::is_same_v<T, double3>) {
          finite = std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
              std::abs(value.x) <= kMaxDomainExtentKpc && std::abs(value.y) <= kMaxDomainExtentKpc &&
              std::abs(value.z) <= kMaxDomainExtentKpc;
        } else if constexpr (std::is_same_v<T, GravityTreeNode>) {
          for (const auto part : {value.com_mass, value.lower, value.upper})
            finite = finite && std::isfinite(part.x) && std::isfinite(part.y) && std::isfinite(part.z) && std::isfinite(part.w) &&
                std::abs(part.x) <= kMaxDomainExtentKpc && std::abs(part.y) <= kMaxDomainExtentKpc && std::abs(part.z) <= kMaxDomainExtentKpc;
          finite = finite && value.com_mass.w >= 0.0f && value.com_mass.w <= 1.00001 * kMaxParticleMassMsun * particle_count &&
              value.lower.w >= 1.0e-6f && value.upper.w >= value.lower.w && value.upper.w <= 1.0e5f;
        }
        if (!finite) throw std::runtime_error("invalid checkpoint vector/tree cache");
      }
    }
    const auto status = cudaMemcpyAsync(pointer, bytes + offset, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    offset += count * sizeof(T);
  }
};

#define CHECKPOINT_PARAMS(X) \
  X(particle_count) X(galaxy_count) X(grav_const_kpc_kms2_per_msun) X(base_timestep_myr) \
  X(max_substeps) X(cfl_safety_factor) X(opening_angle) X(mesh_resolution) \
  X(enable_smbh_post_newtonian) X(gas_sound_speed_kms) X(gas_viscosity_alpha) \
  X(gas_smoothing_eta) X(star_formation_efficiency) X(star_formation_density_msun_kpc3) \
  X(feedback_accel) X(feedback_radius_kpc)

#define CHECKPOINT_SCALARS(X) \
  X(sim_time_myr) X(force_state_valid) X(last_max_accel_sq) X(half_kick_pending) \
  X(pending_fast_dt_myr) X(pending_slow_dt_myr) X(mesh_age) X(pe_age) X(last_potential_energy) \
  X(domain_origin) X(box_length) X(cell_size) X(cell_volume) X(tight_domain_origin) X(tight_box_length) \
  X(short_cutoff_kpc) X(short_pm_softening_kpc) X(formation_elapsed_myr) X(formation_epoch) \
  X(gravity_origin) X(greens_box) X(required_substeps) X(selected_substeps) X(timestep_limited_steps)

template <typename Archive> void transfer_continuation(Archive& archive, DeviceState* state) {
#define FIELD(name) archive.scalar(state->name);
  CHECKPOINT_SCALARS(FIELD)
#undef FIELD
  if ((state->force_state_valid && state->short_source_particle_count > 0 && state->gravity_leaf_capacity == 0) ||
      (!state->force_state_valid && state->gravity_leaf_capacity != 0))
    throw std::runtime_error("checkpoint force/tree validity mismatch");
  archive.device(state->time_bins, state->particle_count);
  archive.device(state->previous_time_bins, state->particle_count);
  archive.device(state->accel_mag, state->particle_count);
  archive.device(state->smoothing_h, state->particle_count);
  archive.device(state->birth_time_myr, state->particle_count);
  archive.device(state->particle_ids, state->particle_count);
  archive.device(state->max_accel_sq, 1);
  archive.device(state->galaxy_smbh_indices, state->galaxy_count);
  archive.device(state->preview_visible_particle_indices, state->preview_visible_particle_count);
  archive.device(state->short_source_particle_indices, state->short_source_particle_count);
  archive.device(state->non_source_indices, state->non_source_count);
  if (state->gas_count > 0) {
    archive.device(state->gas_accel, state->particle_count);
    archive.device(state->gas_density_canonical, state->particle_count);
  }
  if (state->force_state_valid) {
    archive.device(state->short_sorted_particle_indices, state->short_source_particle_count);
    archive.device(state->sorted_source_posm, state->short_source_particle_count);
    archive.device(state->sorted_source_softening, state->short_source_particle_count);
    if (state->short_source_particle_count > 0) {
      archive.device(state->gravity_nodes, 2u * state->gravity_leaf_capacity - 1u);
      archive.device(state->gravity_leaf_centers, state->gravity_leaf_capacity);
    }
    archive.device(state->force_x, state->real_count);
    archive.device(state->force_y, state->real_count);
    archive.device(state->force_z, state->real_count);
    archive.device(state->density_k, state->complex_count);
    archive.device(state->greens_k, state->complex_count);
  }
}

void validate_checkpoint_index_sets(DeviceState* state, const std::vector<SimCudaParticle>& particles) {
  auto read_indices = [](const int* pointer, const std::size_t count) {
    std::vector<int> result(count);
    if (count > 0 && cudaMemcpy(result.data(), pointer, count * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("checkpoint index validation download failed");
    return result;
  };
  const bool baryons_only = short_range_baryons_only();
  auto eligible = [baryons_only](const SimCudaParticle& p) {
    return p.component != 3u && p.mass_msun > 0.0 && !(baryons_only && p.component == 0u);
  };
  std::vector<bool> seen(particles.size(), false);
  for (const int index : read_indices(state->short_source_particle_indices, state->short_source_particle_count)) {
    if (!eligible(particles[index]) || seen[index]) throw std::runtime_error("invalid checkpoint source partition");
    seen[index] = true;
  }
  for (const int index : read_indices(state->non_source_indices, state->non_source_count)) {
    if (eligible(particles[index]) || seen[index]) throw std::runtime_error("invalid checkpoint non-source partition");
    seen[index] = true;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) throw std::runtime_error("incomplete checkpoint source partition");
  if (state->force_state_valid) {
    for (const int index : read_indices(state->short_sorted_particle_indices, state->short_source_particle_count))
      if (!eligible(particles[index])) throw std::runtime_error("invalid checkpoint sorted source membership");
  }
  const auto anchors = read_indices(state->galaxy_smbh_indices, state->galaxy_count);
  for (std::uint32_t galaxy = 0; galaxy < state->galaxy_count; ++galaxy) {
    const auto& anchor = particles[anchors[galaxy]];
    if (anchor.component != 3u || anchor.galaxy_index != galaxy)
      throw std::runtime_error("invalid checkpoint SMBH anchor mapping");
  }
  for (const int index : read_indices(state->preview_visible_particle_indices, state->preview_visible_particle_count)) {
    const auto& p = particles[index];
    if (p.component == 0u || p.component == 3u || p.mass_msun <= 0.0)
      throw std::runtime_error("invalid checkpoint preview membership");
  }
  if (state->force_state_valid && state->short_source_particle_count > 0) {
    const std::uint32_t base = state->gravity_leaf_base, count = 2u * state->gravity_leaf_capacity - 1u;
    std::vector<GravityTreeNode> nodes(count);
    if (cudaMemcpy(nodes.data(), state->gravity_nodes, nodes.size() * sizeof(GravityTreeNode), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("checkpoint topology validation download failed");
    for (std::uint32_t index = 0; index < count; ++index) {
      const auto& node = nodes[index];
      if (node.begin >= node.end || node.end > state->short_source_particle_count || node.escape > count || node.escape == index ||
          node.lower.x > node.upper.x || node.lower.y > node.upper.y || node.lower.z > node.upper.z)
        throw std::runtime_error("invalid checkpoint radix node bounds");
      if (index >= base) {
        if (node.left != UINT_MAX || node.end - node.begin > kTreeLeafParticles ||
            (index == base ? node.begin != 0 : node.begin != nodes[index - 1].end))
          throw std::runtime_error("invalid checkpoint radix leaf partition");
      } else {
        if (node.left >= count || node.left == index || node.end - node.begin <= kTreeLeafParticles)
          throw std::runtime_error("invalid checkpoint radix child");
        const auto& left = nodes[node.left];
        if (left.escape >= count) throw std::runtime_error("invalid checkpoint radix sibling");
        const auto& right = nodes[left.escape];
        // Strictly shrinking, disjoint child ranges prove acyclicity. Their
        // union is the parent range, and escape links skip exactly a subtree.
        if (left.begin != node.begin || left.end != right.begin || right.end != node.end ||
            left.end <= node.begin || right.begin >= node.end || right.escape != node.escape)
          throw std::runtime_error("invalid checkpoint radix range/escape topology");
        if (node.lower.x != std::min(left.lower.x, right.lower.x) ||
            node.lower.y != std::min(left.lower.y, right.lower.y) ||
            node.lower.z != std::min(left.lower.z, right.lower.z) ||
            node.lower.w != std::min(left.lower.w, right.lower.w) ||
            node.upper.x != std::max(left.upper.x, right.upper.x) ||
            node.upper.y != std::max(left.upper.y, right.upper.y) ||
            node.upper.z != std::max(left.upper.z, right.upper.z) ||
            node.upper.w != std::max(left.upper.w, right.upper.w))
          throw std::runtime_error("checkpoint radix parent bounds do not match children");
      }
    }
    if (nodes[0].begin != 0 || nodes[0].end != state->short_source_particle_count || nodes[0].escape != count ||
        nodes.back().end != state->short_source_particle_count)
      throw std::runtime_error("incomplete checkpoint radix topology");
    std::vector<std::pair<std::uint32_t, unsigned>> pending{{0, 0}};
    while (!pending.empty()) {
      const auto [index, depth] = pending.back(); pending.pop_back();
      if (depth > 96) throw std::runtime_error("checkpoint tree exceeds Morton/index radix depth");
      if (nodes[index].left != UINT_MAX) {
        const auto left = nodes[index].left;
        pending.emplace_back(left, depth + 1);
        pending.emplace_back(nodes[left].escape, depth + 1);
      }
    }
  }
  std::vector<float> smoothing(particles.size());
  if (cudaMemcpy(smoothing.data(), state->smoothing_h, smoothing.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("checkpoint smoothing validation download failed");
  for (std::size_t i = 0; i < particles.size(); ++i) {
    if (smoothing[i] < 0.0f || smoothing[i] > 0.45f ||
        (particles[i].component == 4u && smoothing[i] < 0.05f))
      throw std::runtime_error("checkpoint smoothing length exceeds supported range");
  }
}
} // namespace

extern "C" int sim_cuda_checkpoint(void* handle, unsigned char** out_bytes,
                                    std::size_t* out_len, char* error_buffer,
                                    std::size_t error_buffer_len) {
  if (handle == nullptr || out_bytes == nullptr || out_len == nullptr) return 1;
  *out_bytes = nullptr; *out_len = 0;
  auto* state = static_cast<DeviceState*>(handle);
  try {
    const auto status = cudaStreamSynchronize(state->compute_stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    CheckpointWriter archive;
    archive.scalar(kCheckpointMagic);
    archive.scalar(state->particle_count);
#define PARAM(name) archive.scalar(state->create_params.name);
    CHECKPOINT_PARAMS(PARAM)
#undef PARAM
    const int interval = pm_substep_interval();
    const bool source_baryons = short_range_baryons_only(), target_baryons = short_range_target_baryons_only();
    const bool reorder_disabled = particle_reorder_disabled();
    const bool scalar_tree = scalar_tree_traversal();
    archive.scalar(interval); archive.scalar(source_baryons); archive.scalar(target_baryons); archive.scalar(reorder_disabled);
    archive.scalar(scalar_tree);
    // Components may have converted since the last hydro build, so count gas
    // from the captured particles when deciding which cache arrays to encode.
    std::vector<SimCudaParticle> particles(state->particle_count);
    if (cudaMemcpy(particles.data(), state->particles, particles.size() * sizeof(SimCudaParticle), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("checkpoint particle download failed");
    const std::uint32_t gas_count = std::count_if(particles.begin(), particles.end(), [](const auto& p) { return p.component == 4u; });
    archive.scalar(gas_count);
    archive.scalar(state->young_star_capacity);
    const std::uint32_t leaf_count = state->force_state_valid ? state->gravity_leaf_capacity : 0;
    archive.scalar(leaf_count);
    const auto* begin = reinterpret_cast<const unsigned char*>(particles.data());
    archive.bytes.insert(archive.bytes.end(), begin, begin + particles.size() * sizeof(SimCudaParticle));
    // Changing this transient count only controls serialization; no simulation
    // state is changed by a checkpoint, even during a conversion epoch.
    const auto live_count = state->gas_count;
    state->gas_count = gas_count;
    try { transfer_continuation(archive, state); } catch (...) { state->gas_count = live_count; throw; }
    state->gas_count = live_count;
    auto* buffer = static_cast<unsigned char*>(std::malloc(archive.bytes.size()));
    if (buffer == nullptr) throw std::bad_alloc();
    std::memcpy(buffer, archive.bytes.data(), archive.bytes.size());
    *out_bytes = buffer; *out_len = archive.bytes.size();
    return 0;
  } catch (const std::exception& error) { fill_error(error_buffer, error_buffer_len, error.what()); return 1; }
}

extern "C" void sim_cuda_free_checkpoint(unsigned char* bytes) { std::free(bytes); }

extern "C" int sim_cuda_restore_checkpoint(const SimCudaCreateParams* params,
                                            const unsigned char* bytes, std::size_t size,
                                            void** out_handle, SimCudaDiagnostics* diagnostics,
                                            char* error_buffer, std::size_t error_buffer_len) {
  if (params == nullptr || bytes == nullptr || out_handle == nullptr || diagnostics == nullptr) return 1;
  *out_handle = nullptr;
  DeviceState* state = nullptr;
  try {
    CheckpointReader archive{bytes, size};
    std::uint64_t magic = 0, count = 0;
    archive.scalar(magic); archive.scalar(count);
    if (magic != kCheckpointMagic || count != params->particle_count || count == 0 || count > 8'000'000u)
      throw std::runtime_error("incompatible CUDA checkpoint header");
    archive.particle_count = count;
    SimCudaCreateParams saved{};
#define PARAM(name) archive.scalar(saved.name); if (std::memcmp(&saved.name, &params->name, sizeof(saved.name)) != 0) throw std::runtime_error("checkpoint configuration mismatch: " #name);
    CHECKPOINT_PARAMS(PARAM)
#undef PARAM
    int interval = 0; bool source_baryons = false, target_baryons = false, reorder_disabled = false, scalar_tree = false;
    archive.scalar(interval); archive.scalar(source_baryons); archive.scalar(target_baryons); archive.scalar(reorder_disabled);
    archive.scalar(scalar_tree);
    if (interval != pm_substep_interval() || source_baryons != short_range_baryons_only() ||
        target_baryons != short_range_target_baryons_only() || reorder_disabled != particle_reorder_disabled() ||
        scalar_tree != scalar_tree_traversal())
      throw std::runtime_error("checkpoint CUDA tuning environment mismatch");
    std::uint32_t gas_count = 0, young_capacity = 0, leaf_count = 0;
    archive.scalar(gas_count); archive.scalar(young_capacity); archive.scalar(leaf_count);
    if (gas_count > count || young_capacity > count || leaf_count > count) throw std::runtime_error("invalid checkpoint component capacity");
    if (count > (size - archive.offset) / sizeof(SimCudaParticle)) throw std::runtime_error("truncated checkpoint particles");
    std::vector<SimCudaParticle> particles(count);
    std::memcpy(particles.data(), bytes + archive.offset, count * sizeof(SimCudaParticle));
    archive.offset += count * sizeof(SimCudaParticle);
    if (static_cast<std::uint64_t>(std::count_if(particles.begin(), particles.end(), [](const auto& p) { return p.component == 4u; })) != gas_count)
      throw std::runtime_error("checkpoint gas count mismatch");
    const auto young_count = std::count_if(particles.begin(), particles.end(), [](const auto& p) { return p.component == 5u; });
    if (young_capacity < gas_count + young_count) throw std::runtime_error("checkpoint feedback capacity is insufficient");
    void* created = nullptr;
    if (sim_cuda_create(params, particles.data(), &created, error_buffer, error_buffer_len) != 0)
      throw std::runtime_error(error_buffer != nullptr && error_buffer_len > 0
          ? std::string(error_buffer, strnlen(error_buffer, error_buffer_len)) : "checkpoint backend initialization failed");
    state = static_cast<DeviceState*>(created);
    archive.stream = state->compute_stream;
    if (gas_count > 0 && young_capacity > state->young_star_capacity) {
      cudaFree(state->young_star_indices); state->young_star_indices = nullptr;
      if (cudaMalloc(reinterpret_cast<void**>(&state->young_star_indices), sizeof(int) * young_capacity) != cudaSuccess)
        throw std::runtime_error("checkpoint feedback allocation failed");
      state->young_star_capacity = young_capacity;
    }
    // Preserve the opaque capacity even if all gas has already converted and
    // no feedback buffers are needed for future dynamics.
    state->young_star_capacity = young_capacity;
    const auto sources = state->short_source_particle_count;
    if ((sources == 0 && leaf_count != 0) || (leaf_count > 0 &&
        (leaf_count > sources || leaf_count < (sources + kTreeLeafParticles - 1) / kTreeLeafParticles)))
      throw std::runtime_error("invalid checkpoint radix leaf capacity");
    if (leaf_count > 0) {
      const std::uint32_t capacity = leaf_count;
      if (cudaMalloc(reinterpret_cast<void**>(&state->gravity_keys), sizeof(std::uint64_t) * sources) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&state->gravity_nodes), sizeof(GravityTreeNode) * (2u * capacity - 1u)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&state->gravity_leaf_centers), sizeof(double3) * capacity) != cudaSuccess)
        throw std::runtime_error("checkpoint gravity allocation failed");
      state->gravity_leaf_capacity = capacity; state->gravity_leaf_base = capacity - 1;
      state->gravity_allocation_capacity = capacity;
    }
    transfer_continuation(archive, state);
    if (archive.offset != size) throw std::runtime_error("unexpected trailing CUDA checkpoint data");
    if (!std::isfinite(state->sim_time_myr) || state->sim_time_myr < 0.0 || state->sim_time_myr > kMaxSimulationTimeMyr ||
        (state->half_kick_pending && !state->force_state_valid)) throw std::runtime_error("invalid checkpoint integration state");
    // Only the true initial state has no force cache. A forged short mesh age
    // must not let its first force build reuse uninitialized mesh allocations.
    if (!state->force_state_valid && (state->sim_time_myr != 0.0 ||
        state->mesh_age < pm_substep_interval() || state->pending_fast_dt_myr != 0.0 ||
        state->pending_slow_dt_myr != 0.0))
      throw std::runtime_error("invalid checkpoint initial force epoch");
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(state->domain_origin[axis]) || !std::isfinite(state->gravity_origin[axis]) ||
          !std::isfinite(state->box_length[axis]) || state->box_length[axis] <= 0.0 ||
          !std::isfinite(state->cell_size[axis]) || state->cell_size[axis] <= 0.0 ||
          !std::isfinite(state->tight_domain_origin[axis]) || !std::isfinite(state->tight_box_length[axis]) ||
          state->tight_box_length[axis] < kMinShortRangeBoxLengthKpc || !std::isfinite(state->greens_box[axis]) ||
          std::abs(state->domain_origin[axis]) > kMaxDomainExtentKpc || std::abs(state->gravity_origin[axis]) > kMaxDomainExtentKpc ||
          std::abs(state->tight_domain_origin[axis]) > kMaxDomainExtentKpc ||
          state->box_length[axis] < kMinGlobalBoxLengthKpc || state->box_length[axis] > kMaxDomainExtentKpc ||
          state->tight_box_length[axis] > kMaxDomainExtentKpc || state->greens_box[axis] < 0.0 ||
          state->greens_box[axis] > kMaxDomainExtentKpc ||
          state->cell_size[axis] != state->box_length[axis] / state->create_params.mesh_resolution[axis])
        throw std::runtime_error("invalid checkpoint force domain");
      if (!state->force_state_valid && state->greens_box[axis] != 0.0)
        throw std::runtime_error("uninitialized checkpoint cannot reference a cached Green function");
    }
    if (!std::isfinite(state->last_max_accel_sq) || state->last_max_accel_sq < 0.0 || state->last_max_accel_sq > 1.0e72 ||
        !std::isfinite(state->pending_fast_dt_myr) || state->pending_fast_dt_myr < 0.0 || state->pending_fast_dt_myr > state->base_timestep_myr ||
        !std::isfinite(state->pending_slow_dt_myr) || state->pending_slow_dt_myr < 0.0 || state->pending_slow_dt_myr > state->base_timestep_myr ||
        !std::isfinite(state->formation_elapsed_myr) || state->formation_elapsed_myr < 0.0 || state->formation_elapsed_myr > kMaxSimulationTimeMyr ||
        !std::isfinite(state->last_potential_energy) || !std::isfinite(state->cell_volume) || state->cell_volume <= 0.0 ||
        state->cell_volume != state->cell_size[0] * state->cell_size[1] * state->cell_size[2] ||
        !std::isfinite(state->short_cutoff_kpc) || state->short_cutoff_kpc < 0.0 || state->short_cutoff_kpc > kMaxDomainExtentKpc ||
        !std::isfinite(state->short_pm_softening_kpc) || state->short_pm_softening_kpc < 0.0 || state->short_pm_softening_kpc > kMaxDomainExtentKpc ||
        state->mesh_age < 0 || state->mesh_age > 1'000'000 || state->pe_age < 0 ||
        state->pe_age > 1'000'000 || state->required_substeps == 0 ||
        state->selected_substeps == 0 || state->selected_substeps > state->max_substeps)
      throw std::runtime_error("invalid checkpoint integration cache");
    const auto status = cudaStreamSynchronize(state->compute_stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    validate_checkpoint_index_sets(state, particles);
    fill_basic_diagnostics(*state, 0.0, diagnostics);
    diagnostics->estimated_potential_energy = state->last_potential_energy;
    *out_handle = state;
    return 0;
  } catch (const std::exception& error) {
    destroy_state(state); fill_error(error_buffer, error_buffer_len, error.what()); return 1;
  }
}

#undef CHECKPOINT_PARAMS
#undef CHECKPOINT_SCALARS
