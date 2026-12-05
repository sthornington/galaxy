use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub const MAX_AERO_CELLS: u64 = 4_194_304;
pub const MAX_LIQUID_PARTICLES: u32 = 500_000;
pub const MAX_FLIP_CELLS: u64 = 2_000_000;
pub const MAX_FLIP_PARTICLES: u32 = 4_000_000;
pub const MAX_PREVIEW_RECORDS: u32 = 262_144;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
#[serde(deny_unknown_fields)]
pub struct AeroConfig {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub scenario: u32,
    pub dx_m: f64,
    pub dt_s: f64,
    pub density_kg_m3: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub reference_velocity_m_s: f64,
    pub acceleration_m_s2: [f64; 3],
    pub obstacle_radius_m: f64,
    pub foil_chord_m: f64,
    pub foil_span_m: f64,
    pub foil_angle_deg: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
#[serde(deny_unknown_fields)]
pub struct LiquidConfig {
    pub abi_version: u32,
    pub scenario: u32,
    pub max_particles: u32,
    pub max_neighbors: u32,
    pub max_substeps: u32,
    pub wall_mask: u32,
    pub hydrostatic_initialization: u32,
    pub reserved: u32,
    pub spacing_m: f64,
    pub smoothing_length_ratio: f64,
    pub rest_density_kg_m3: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub surface_tension_n_m: f64,
    pub sound_speed_m_s: f64,
    pub base_dt_s: f64,
    pub cfl_factor: f64,
    pub gravity_m_s2: [f64; 3],
    pub domain_size_m: [f64; 3],
    pub fluid_min_m: [f64; 3],
    pub fluid_max_m: [f64; 3],
    pub initial_velocity_m_s: [f64; 3],
    pub droplet_center_m: [f64; 3],
    pub droplet_radius_m: f64,
}

/// Incompressible MAC APIC solver ABI2, including capillary pressure boundaries.
/// The legacy FlipConfig/liquid_flip names do not select a PIC/FLIP blend.
/// ABI1 configurations must be explicitly upgraded; never cast LiquidConfig.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
#[serde(deny_unknown_fields)]
pub struct FlipConfig {
    pub abi_version: u32,
    pub scenario: u32,
    pub max_particles: u32,
    pub max_substeps: u32,
    pub wall_mask: u32,
    pub pressure_max_iterations: u32,
    pub markers_per_axis: u32,
    pub reserved: u32,
    pub spacing_m: f64,
    pub rest_density_kg_m3: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub base_dt_s: f64,
    pub cfl_factor: f64,
    pub pressure_tolerance: f64,
    /// Reserved compatibility field: pure APIC requires exactly zero.
    pub flip_ratio: f64,
    pub volume_warning_fraction: f64,
    pub gravity_m_s2: [f64; 3],
    pub domain_size_m: [f64; 3],
    pub fluid_min_m: [f64; 3],
    pub fluid_max_m: [f64; 3],
    pub initial_velocity_m_s: [f64; 3],
    pub droplet_center_m: [f64; 3],
    pub droplet_radius_m: f64,
    pub surface_tension_n_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "module", rename_all = "snake_case")]
pub enum LabConfig {
    Aero(AeroConfig),
    Liquid(LiquidConfig),
    LiquidFlip(FlipConfig),
}

fn range(name: &str, value: f64, lower: f64, upper: f64) -> Result<()> {
    ensure!(
        value.is_finite() && (lower..=upper).contains(&value),
        "{name} must be finite and within {lower}..={upper}"
    );
    Ok(())
}

impl AeroConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [self.nx, self.ny, self.nz]
                .iter()
                .all(|n| (8..=256).contains(n)),
            "aerodynamic dimensions must be 8..=256"
        );
        ensure!(
            self.cells() <= MAX_AERO_CELLS,
            "aerodynamic grid exceeds {MAX_AERO_CELLS} cells"
        );
        ensure!(self.scenario <= 4, "unsupported aerodynamic scenario");
        range("dx_m", self.dx_m, 1e-7, 10.0)?;
        range("dt_s", self.dt_s, 1e-10, 10.0)?;
        range("density_kg_m3", self.density_kg_m3, 1e-3, 20_000.0)?;
        range(
            "kinematic_viscosity_m2_s",
            self.kinematic_viscosity_m2_s,
            1e-10,
            10.0,
        )?;
        range(
            "reference_velocity_m_s",
            self.reference_velocity_m_s,
            -1_000.0,
            1_000.0,
        )?;
        for acceleration in self.acceleration_m_s2 {
            range("acceleration_m_s2", acceleration, -1e5, 1e5)?;
        }
        let tau = self.tau_even();
        range("LBM even relaxation time", tau, 0.51, 2.0)?;
        range(
            "reference lattice Mach",
            self.reference_mach().abs(),
            0.0,
            0.15,
        )?;
        for acceleration in self.acceleration_m_s2 {
            range(
                "lattice acceleration",
                acceleration * self.dt_s * self.dt_s / self.dx_m,
                -1e-4,
                1e-4,
            )?;
        }
        if self.scenario <= 1 {
            ensure!(
                self.acceleration_m_s2 == [0.0; 3],
                "periodic vortex/shear requires zero forcing"
            );
        } else {
            ensure!(
                self.acceleration_m_s2[1] == 0.0 && self.acceleration_m_s2[2] == 0.0,
                "duct forcing must point along x"
            );
            let height = f64::from(self.ny - 2) * self.dx_m;
            let steady_speed = self.acceleration_m_s2[0].abs() * height * height
                / (8.0 * self.kinematic_viscosity_m2_s);
            range(
                "predicted steady duct Mach",
                steady_speed * self.dt_s / self.dx_m * 3.0_f64.sqrt(),
                0.0,
                0.15,
            )?;
        }
        if self.scenario == 0 {
            ensure!(
                self.nx == self.ny && self.ny == self.nz,
                "Taylor-Green requires a cubic grid"
            );
        }
        range("obstacle_radius_m", self.obstacle_radius_m, 0.0, 1_000.0)?;
        range("foil_chord_m", self.foil_chord_m, 0.0, 1_000.0)?;
        range("foil_span_m", self.foil_span_m, 0.0, 1_000.0)?;
        range("foil_angle_deg", self.foil_angle_deg, -30.0, 30.0)?;
        let bounds = self.size_m();
        if self.scenario == 3 {
            ensure!(
                self.obstacle_radius_m >= 2.0 * self.dx_m
                    && self.obstacle_radius_m
                        <= 0.2 * f64::from(self.nx.min(self.ny - 2).min(self.nz)) * self.dx_m,
                "sphere must be resolved and fit inside the duct"
            );
        }
        if self.scenario == 4 {
            ensure!(
                self.foil_chord_m >= 16.0 * self.dx_m && self.foil_chord_m <= 0.5 * bounds[0],
                "foil chord must be resolved and fit in the duct"
            );
            ensure!(
                self.foil_span_m >= 8.0 * self.dx_m && self.foil_span_m <= 0.75 * bounds[2],
                "foil span must be resolved and fit in the duct"
            );
            let angle = self.foil_angle_deg.to_radians();
            ensure!(
                self.foil_chord_m * (0.5 * angle.sin().abs() + 0.06 * angle.cos())
                    < 0.4 * f64::from(self.ny - 2) * self.dx_m,
                "foil incidence leaves insufficient wall clearance"
            );
        }
        Ok(())
    }
    pub fn cells(&self) -> u64 {
        u64::from(self.nx) * u64::from(self.ny) * u64::from(self.nz)
    }
    pub fn size_m(&self) -> [f64; 3] {
        [
            f64::from(self.nx) * self.dx_m,
            f64::from(self.ny) * self.dx_m,
            f64::from(self.nz) * self.dx_m,
        ]
    }
    pub fn tau_even(&self) -> f64 {
        0.5 + 3.0 * self.kinematic_viscosity_m2_s * self.dt_s / (self.dx_m * self.dx_m)
    }
    pub fn reference_mach(&self) -> f64 {
        self.reference_velocity_m_s * self.dt_s / self.dx_m * 3.0_f64.sqrt()
    }
    pub fn sample_stride(&self, budget: u32) -> u32 {
        let mut stride = 1;
        while u64::from(self.nx.div_ceil(stride))
            * u64::from(self.ny.div_ceil(stride))
            * u64::from(self.nz.div_ceil(stride))
            > u64::from(budget.max(1))
        {
            stride += 1;
        }
        stride
    }
    pub fn memory_estimate_bytes(&self) -> u64 {
        self.cells() * 256 + 16 * 1024 * 1024
    }
}

impl LiquidConfig {
    /// Physical voxel face for the global (i + 1/2)*dx center lattice.
    /// Tie-breaking matches native seeding and keeps a center on an ideal
    /// upper face outside its solid half-open interval.
    pub fn resolved_face_m(&self, face: f64) -> f64 {
        self.spacing_m * (face / self.spacing_m - 0.5 - 1e-9).ceil()
    }
    pub fn resolved_size_m(&self) -> [f64; 3] {
        self.domain_size_m.map(|x| self.resolved_face_m(x))
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.abi_version == 1 && self.reserved == 0,
            "unsupported liquid ABI/reserved fields"
        );
        ensure!(
            self.scenario <= 3 && self.wall_mask <= 63 && self.hydrostatic_initialization <= 1,
            "unsupported liquid scenario or wall flags"
        );
        ensure!(
            (1..=MAX_LIQUID_PARTICLES).contains(&self.max_particles),
            "liquid particle capacity exceeds {MAX_LIQUID_PARTICLES}"
        );
        ensure!(
            (32..=2048).contains(&self.max_neighbors),
            "neighbor limit must be 32..=2048"
        );
        ensure!(
            (1..=256).contains(&self.max_substeps),
            "substep allowance must be 1..=256"
        );
        range("spacing_m", self.spacing_m, 1e-5, 0.5)?;
        range(
            "smoothing_length_ratio",
            self.smoothing_length_ratio,
            1.1,
            2.0,
        )?;
        range("rest_density_kg_m3", self.rest_density_kg_m3, 1.0, 20_000.0)?;
        range(
            "kinematic_viscosity_m2_s",
            self.kinematic_viscosity_m2_s,
            0.0,
            1.0,
        )?;
        range("surface_tension_n_m", self.surface_tension_n_m, 0.0, 10.0)?;
        range("sound_speed_m_s", self.sound_speed_m_s, 0.1, 2_000.0)?;
        range("base_dt_s", self.base_dt_s, 1e-8, 0.1)?;
        range("cfl_factor", self.cfl_factor, 0.05, 0.3)?;
        let initial_speed = self
            .initial_velocity_m_s
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        range(
            "initial liquid Mach",
            initial_speed / self.sound_speed_m_s,
            0.0,
            0.1,
        )?;
        if self.hydrostatic_initialization != 0 {
            ensure!(
                self.gravity_m_s2[0] == 0.0
                    && self.gravity_m_s2[2] == 0.0
                    && self.gravity_m_s2[1] <= 0.0,
                "hydrostatic initialization requires downward vertical gravity"
            );
        }
        if self.scenario == 2 {
            ensure!(
                self.domain_size_m[1] >= 20.0 * self.spacing_m,
                "maze must resolve twenty vertical spacings"
            );
        }
        for axis in 0..3 {
            range(
                "domain_size_m",
                self.domain_size_m[axis],
                6.0 * self.spacing_m,
                10.0,
            )?;
            range("gravity_m_s2", self.gravity_m_s2[axis], -1e4, 1e4)?;
            range(
                "initial_velocity_m_s",
                self.initial_velocity_m_s[axis],
                -100.0,
                100.0,
            )?;
            range(
                "fluid_min_m",
                self.fluid_min_m[axis],
                0.0,
                self.domain_size_m[axis],
            )?;
            range(
                "fluid_max_m",
                self.fluid_max_m[axis],
                self.fluid_min_m[axis],
                self.domain_size_m[axis],
            )?;
            range(
                "droplet_center_m",
                self.droplet_center_m[axis],
                0.0,
                self.domain_size_m[axis],
            )?;
        }
        range(
            "droplet_radius_m",
            self.droplet_radius_m,
            0.0,
            self.domain_size_m
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                * 0.45,
        )?;
        if matches!(self.scenario, 1 | 3) {
            ensure!(
                self.droplet_radius_m >= 2.0 * self.spacing_m,
                "droplet needs at least four samples across its diameter"
            );
            for axis in 0..3 {
                ensure!(
                    self.droplet_center_m[axis] - self.droplet_radius_m >= 0.0
                        && self.droplet_center_m[axis] + self.droplet_radius_m
                            <= self.domain_size_m[axis],
                    "droplet must fit in domain"
                );
            }
            let initial_drop_density_ratio = (1.0
                + 14.0 * self.surface_tension_n_m
                    / (self.droplet_radius_m
                        * self.rest_density_kg_m3
                        * self.sound_speed_m_s.powi(2)))
            .powf(1.0 / 7.0);
            range(
                "initial Laplace density ratio",
                initial_drop_density_ratio,
                1.0,
                1.02,
            )?;
        }
        // Bound the volume of the seed lattice before constructing particles.
        // Native code separately checks the exact fluid+wall population.
        let mut lattice_cells = 1_u64;
        for extent in self.domain_size_m {
            let axis_cells = (extent / self.spacing_m).ceil() as u64 + 8;
            lattice_cells = lattice_cells
                .checked_mul(axis_cells)
                .ok_or_else(|| anyhow::anyhow!("liquid seed dimensions overflow"))?;
        }
        ensure!(
            lattice_cells <= 16_777_216,
            "liquid seed lattice exceeds safe initialization budget"
        );
        Ok(())
    }
    pub fn memory_estimate_bytes(&self) -> u64 {
        // The optional native stage-neighbor cache has a hard 256 MiB ceiling;
        // oversized configurations fall back to the uncached grid traversal.
        // Reserve the ceiling for non-capillary runs because the exact fluid
        // population is only known after seeding. Include the compact work
        // list and row metadata; capillary runs do not allocate this cache.
        // Keep this ceiling synchronized with MAX_NEIGHBOR_CACHE_BYTES in
        // sim-lab/native/liquid.cu. This is admission accounting, not telemetry
        // of the actual CUDA allocation.
        let base = u64::from(self.max_particles) * 512 + 128 * 1024 * 1024;
        if self.surface_tension_n_m == 0.0 {
            base + u64::from(self.max_particles) * 16 + 256 * 1024 * 1024
        } else {
            base
        }
    }
}

impl FlipConfig {
    pub fn resolved_face_m(&self, face: f64) -> f64 {
        self.spacing_m * (face / self.spacing_m - 0.5 - 1e-9).ceil()
    }
    pub fn resolved_size_m(&self) -> [f64; 3] {
        self.domain_size_m.map(|x| self.resolved_face_m(x))
    }
    pub fn grid_size(&self) -> [u32; 3] {
        self.resolved_size_m()
            .map(|x| (x / self.spacing_m).round() as u32)
    }
    pub fn cells(&self) -> u64 {
        self.grid_size().into_iter().map(u64::from).product()
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.abi_version == 2 && self.reserved == 0,
            "unsupported MAC APIC ABI/reserved fields"
        );
        ensure!(
            matches!(self.scenario, 0..=3),
            "MAC APIC supports box, drop/pool impact, maze, or isolated sphere"
        );
        ensure!(
            self.wall_mask == 63,
            "MAC APIC currently requires a closed container"
        );
        ensure!(
            (1..=MAX_FLIP_PARTICLES).contains(&self.max_particles),
            "FLIP marker capacity exceeds {MAX_FLIP_PARTICLES}"
        );
        ensure!(
            (1..=256).contains(&self.max_substeps),
            "FLIP substep allowance must be 1..=256"
        );
        ensure!(
            (1..=4096).contains(&self.pressure_max_iterations),
            "pressure iteration allowance must be 1..=4096"
        );
        ensure!(
            (1..=3).contains(&self.markers_per_axis),
            "markers_per_axis must be 1..=3"
        );
        range("spacing_m", self.spacing_m, 1e-5, 0.5)?;
        range("rest_density_kg_m3", self.rest_density_kg_m3, 1.0, 20_000.0)?;
        range(
            "kinematic_viscosity_m2_s",
            self.kinematic_viscosity_m2_s,
            0.0,
            1.0,
        )?;
        range("surface_tension_n_m", self.surface_tension_n_m, 0.0, 1.0)?;
        ensure!(
            self.surface_tension_n_m == 0.0 || self.scenario != 2,
            "MAC APIC capillarity currently supports plain tanks, not maze baffles"
        );
        range("base_dt_s", self.base_dt_s, 1e-8, 0.1)?;
        range("cfl_factor", self.cfl_factor, 0.05, 0.9)?;
        range("pressure_tolerance", self.pressure_tolerance, 1e-8, 1e-3)?;
        ensure!(
            self.flip_ratio == 0.0,
            "pure MAC APIC requires flip_ratio=0; PIC/FLIP blending is not supported"
        );
        range(
            "volume_warning_fraction",
            self.volume_warning_fraction,
            1e-5,
            0.1,
        )?;
        for axis in 0..3 {
            range(
                "domain_size_m",
                self.domain_size_m[axis],
                6.0 * self.spacing_m,
                10.0,
            )?;
            range("gravity_m_s2", self.gravity_m_s2[axis], -1e4, 1e4)?;
            range(
                "initial_velocity_m_s",
                self.initial_velocity_m_s[axis],
                -100.0,
                100.0,
            )?;
            range(
                "fluid_min_m",
                self.fluid_min_m[axis],
                0.0,
                self.domain_size_m[axis],
            )?;
            range(
                "fluid_max_m",
                self.fluid_max_m[axis],
                self.fluid_min_m[axis],
                self.domain_size_m[axis],
            )?;
            range(
                "droplet_center_m",
                self.droplet_center_m[axis],
                0.0,
                self.domain_size_m[axis],
            )?;
        }
        range(
            "droplet_radius_m",
            self.droplet_radius_m,
            0.0,
            self.domain_size_m.into_iter().fold(f64::INFINITY, f64::min) * 0.45,
        )?;
        if matches!(self.scenario, 1 | 3) {
            ensure!(
                self.droplet_radius_m >= 2.0 * self.spacing_m,
                "FLIP sphere requires at least four grid cells across its diameter"
            );
            for axis in 0..3 {
                ensure!(
                    self.droplet_center_m[axis] - self.droplet_radius_m >= 0.0
                        && self.droplet_center_m[axis] + self.droplet_radius_m
                            <= self.resolved_size_m()[axis],
                    "FLIP sphere must fit inside the resolved container"
                );
            }
        }
        if self.scenario != 3 {
            ensure!(
                (0..3).all(|axis| self.fluid_max_m[axis] > self.fluid_min_m[axis]),
                "FLIP seed box must have positive volume"
            );
        }
        if self.scenario == 1 {
            // Require a separated drop, not an overlapping union mislabeled
            // as an impact. The drop must initially be above the pool.
            ensure!(
                self.droplet_center_m[1] - self.droplet_radius_m > self.fluid_max_m[1],
                "MAC APIC impact requires a drop initially separated above its pool"
            );
        }
        if self.scenario == 2 {
            ensure!(
                self.domain_size_m[1] >= 20.0 * self.spacing_m,
                "FLIP maze must resolve twenty vertical cells"
            );
        }
        let mut cells = 1_u64;
        for n in self.grid_size() {
            cells = cells
                .checked_mul(u64::from(n))
                .ok_or_else(|| anyhow::anyhow!("FLIP grid dimensions overflow"))?;
        }
        ensure!(
            cells <= MAX_FLIP_CELLS,
            "FLIP grid exceeds {MAX_FLIP_CELLS} cells"
        );
        Ok(())
    }
    /// Reserve the optional fixed geometric pressure hierarchy, including its
    /// reciprocal diagonal. Reservation alone does not select a preconditioner.
    pub fn pressure_hierarchy_memory_bytes(&self) -> u64 {
        let mut size = self.grid_size().map(u64::from);
        let mut bytes = 0;
        let mut fine = true;
        loop {
            let cells = size.into_iter().product::<u64>();
            // Four FP32 coefficients, a component label and FP64 work vectors.
            // The finest level adds a 16-bit stencil and borrows two vectors.
            bytes += cells * if fine { 38 } else { 52 };
            if cells >= 8192 {
                bytes += 4 * (cells.div_ceil(128) + 1);
            }
            if cells <= 64 {
                return bytes;
            }
            size = size.map(|n| n.div_ceil(2));
            fine = false;
        }
    }
    pub fn memory_estimate_bytes(&self) -> u64 {
        // Native marker arrays need 164 B/site with both affine states;
        // 192 B/site also leaves bounded reduction/staging headroom. The
        // 256 B/cell allowance covers nine FP64 pressure arrays, masks,
        // topology, padded MAC velocities/validity, and reduction buffers for
        // every supported dimension (at least six cells along each axis).
        let ghost_cache = self
            .grid_size()
            .into_iter()
            .map(|n| u64::from(n) + 3)
            .product::<u64>()
            * 12;
        self.cells() * 256
            + self.capillary_memory_bytes()
            + u64::from(self.max_particles) * 192
            + ghost_cache
            + self.pressure_hierarchy_memory_bytes()
            + 32 * 1024 * 1024
    }

    /// Conservative capillary grid and particle-level-set scratch reserve.
    /// Auxiliary geometric tracers carry no material mass. The native positive
    /// capacity is at most min(4M, max(4096, 4 * initial_seed_count)), with no
    /// more than 27 initial candidates per grid cell.
    pub fn capillary_memory_bytes(&self) -> u64 {
        if self.surface_tension_n_m > 0.0 {
            let positive_capacity = (108 * self.cells()).clamp(4096, 4_000_000);
            let dims = self.grid_size().map(u64::from);
            let vertices = dims.map(|n| n + 1).into_iter().product::<u64>();
            let air_extension = if self.scenario == 1 {
                // One distance and one index per staggered face, plus layer counts.
                24 * vertices + 4 * (dims.into_iter().sum::<u64>() + 1)
            } else {
                0
            };
            // Includes the tracer owner table, interior mask, vertex colors and both FP32 pressure estimates.
            self.cells() * 229
                + vertices * 8
                + air_extension
                + u64::from(self.max_particles) * 9
                + positive_capacity * 49
                + 8 * 1024 * 1024
        } else {
            0
        }
    }
}

impl LabConfig {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Aero(c) => c.validate(),
            Self::Liquid(c) => c.validate(),
            Self::LiquidFlip(c) => c.validate(),
        }
    }
    pub fn module(&self) -> &'static str {
        match self {
            Self::Aero(_) => "aero",
            Self::Liquid(_) | Self::LiquidFlip(_) => "liquid",
        }
    }
    pub fn module_id(&self) -> u32 {
        match self {
            Self::Aero(_) => 1,
            Self::Liquid(_) | Self::LiquidFlip(_) => 2,
        }
    }
    pub fn dt_s(&self) -> f64 {
        match self {
            Self::Aero(c) => c.dt_s,
            Self::Liquid(c) => c.base_dt_s,
            Self::LiquidFlip(c) => c.base_dt_s,
        }
    }
    pub fn size_m(&self) -> [f64; 3] {
        match self {
            Self::Aero(c) => c.size_m(),
            Self::Liquid(c) => c.domain_size_m,
            Self::LiquidFlip(c) => c.domain_size_m,
        }
    }
    pub fn bounds_m(&self) -> [f64; 6] {
        let size = match self {
            Self::Liquid(c) => c.resolved_size_m(),
            Self::LiquidFlip(c) => c.resolved_size_m(),
            Self::Aero(c) => c.size_m(),
        };
        [0.0, 0.0, 0.0, size[0], size[1], size[2]]
    }
    pub fn memory_estimate_bytes(&self) -> u64 {
        match self {
            Self::Aero(c) => c.memory_estimate_bytes(),
            Self::Liquid(c) => c.memory_estimate_bytes(),
            Self::LiquidFlip(c) => c.memory_estimate_bytes(),
        }
    }
    pub fn solver_backend(&self) -> &'static str {
        match self {
            Self::Aero(_) => "cuda_trt_lbm",
            Self::Liquid(_) => "cuda_wcsph",
            Self::LiquidFlip(_) => "cuda_mac_apic",
        }
    }
    pub fn solver_label(&self) -> &'static str {
        match self {
            Self::Aero(_) => "D3Q19 TRT lattice Boltzmann",
            Self::Liquid(_) => "Weakly compressible SPH",
            Self::LiquidFlip(_) => "Incompressible MAC APIC",
        }
    }
    pub fn projection_method(&self) -> Option<&'static str> {
        matches!(self, Self::LiquidFlip(_)).then_some("mac_mgpcg")
    }
    pub fn capabilities(&self) -> Vec<&'static str> {
        match self {
            Self::Aero(_) => vec!["viscosity", "eulerian_samples"],
            Self::Liquid(c) => {
                let mut values = vec![
                    "gravity",
                    "viscosity",
                    "material_particles",
                    "liquid_impulse",
                    "weak_compressibility",
                ];
                if c.surface_tension_n_m > 0.0 {
                    values.push("experimental_capillarity");
                }
                values
            }
            Self::LiquidFlip(c) => {
                let mut values = vec![
                    "gravity",
                    "viscosity",
                    "incompressible_projection",
                    "material_markers",
                    "liquid_impulse",
                    "closed_container",
                    "volume_diagnostics",
                    "affine_particle_grid_transfer",
                    "rt0_marker_advection",
                    "affine_kinetic_energy",
                ];
                if c.surface_tension_n_m > 0.0 {
                    values.extend([
                        "experimental_capillarity",
                        "capillary_pressure_boundary",
                        "surface_energy_diagnostics",
                        "advected_level_set_interface",
                        "particle_level_set_correction",
                        "interface_volume_diagnostics",
                    ]);
                }
                if c.scenario == 1 {
                    values.push("drop_pool_impact");
                }
                values
            }
        }
    }
}
