// Included inside each liquid solver's namespace after its material particle type.
struct LiquidImpulse {
    V center, velocity;
    float inverse_radius_squared;
};

template<class Config>
LiquidImpulse make_liquid_impulse(const Config& config, const double* center, const double* direction, double speed) {
    if (!center || !direction) throw std::invalid_argument("missing liquid impulse");
    double norm2 = 0;
    for (int axis = 0; axis < 3; ++axis) {
        if (!(center[axis] >= 0 && center[axis] <= config.domain_size_m[axis]) || !std::isfinite(direction[axis]))
            throw std::invalid_argument("invalid liquid impulse coordinates");
        norm2 += direction[axis] * direction[axis];
    }
    if (std::abs(norm2 - 1) > 1e-4) throw std::invalid_argument("liquid impulse requires a unit direction");
    double extent = *std::min_element(config.domain_size_m, config.domain_size_m + 3);
    double radius = .16 * extent;
    if (config.droplet_radius_m > 0) radius = std::min(radius, .85 * config.droplet_radius_m);
    radius = std::max(4 * config.spacing_m, radius);
    return {{float(center[0]), float(center[1]), float(center[2])},
            {float(speed * direction[0]), float(speed * direction[1]), float(speed * direction[2])},
            float(1 / (radius * radius))};
}

__global__ void apply_liquid_impulse(Particle* particles, unsigned count, LiquidImpulse impulse) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    V offset = particles[i].x - impulse.center;
    float weight = 1 - dot(offset, offset) * impulse.inverse_radius_squared;
    if (weight > 0)
        particles[i].v = particles[i].v + impulse.velocity * (weight * weight);
}
