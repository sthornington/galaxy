use std::{
    ffi::{CStr, c_char, c_void},
    mem::MaybeUninit,
};

use anyhow::{Context, anyhow};
use sim_core::{
    Diagnostics, InitialConditions, Particle, ParticleComponent, PreviewFrame,
    PreviewPacketParticle, PreviewParticle, SimulationConfig, Vec3, encode_preview_packet_into,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct FfiParticle {
    position_kpc: [f64; 3],
    velocity_kms: [f64; 3],
    mass_msun: f64,
    softening_kpc: f64,
    galaxy_index: u32,
    component: u32,
    color_rgba: [f32; 4],
}

type FfiPreviewParticle = PreviewPacketParticle;

// The FFI structs mirror native/include/sim_cuda.h by hand; keep their layout
// pinned so a drifting field ordering fails the build instead of corrupting
// device memory.
const _: () = {
    assert!(std::mem::size_of::<FfiParticle>() == 88);
    assert!(std::mem::size_of::<FfiPreviewParticle>() == 32);
    assert!(std::mem::size_of::<FfiDiagnostics>() == 96);
    assert!(std::mem::size_of::<FfiCreateParams>() == 128);
};

#[repr(C)]
#[derive(Clone, Copy)]
struct FfiDiagnostics {
    particle_count: u64,
    preview_count: u32,
    sim_time_myr: f64,
    dt_myr: f64,
    kinetic_energy: f64,
    estimated_potential_energy: f64,
    total_momentum: [f64; 3],
    required_substeps: u32,
    selected_substeps: u32,
    timestep_limited_steps: u64,
    diagnostics_flags: u32,
}

#[repr(C)]
struct FfiCreateParams {
    particle_count: u64,
    galaxy_count: u32,
    grav_const_kpc_kms2_per_msun: f64,
    base_timestep_myr: f64,
    max_substeps: u32,
    cfl_safety_factor: f64,
    opening_angle: f64,
    mesh_resolution: [u32; 3],
    enable_smbh_post_newtonian: u32,
    gas_sound_speed_kms: f64,
    gas_viscosity_alpha: f64,
    gas_smoothing_eta: f64,
    star_formation_efficiency: f64,
    star_formation_density_msun_kpc3: f64,
    feedback_accel: f64,
    feedback_radius_kpc: f64,
}

unsafe extern "C" {
    fn sim_cuda_create(
        params: *const FfiCreateParams,
        particles: *const FfiParticle,
        out_handle: *mut *mut c_void,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_destroy(handle: *mut c_void) -> i32;
    fn sim_cuda_step(
        handle: *mut c_void,
        requested_substeps: u32,
        diagnostics: *mut FfiDiagnostics,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_advance(
        handle: *mut c_void,
        steps: u32,
        diagnostics: *mut FfiDiagnostics,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_fill_preview(
        handle: *mut c_void,
        max_particles: u32,
        out_particles: *mut FfiPreviewParticle,
        out_count: *mut u32,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_request_preview(
        handle: *mut c_void,
        max_particles: u32,
        out_count: *mut u32,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_collect_preview(
        handle: *mut c_void,
        out_particles: *mut FfiPreviewParticle,
        particle_capacity: u32,
        out_count: *mut u32,
        out_ready: *mut i32,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_copy_particles(
        handle: *mut c_void,
        out_particles: *mut FfiParticle,
        particle_capacity: u64,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_checkpoint(
        handle: *mut c_void,
        out_bytes: *mut *mut u8,
        out_len: *mut usize,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_free_checkpoint(bytes: *mut u8);
    fn sim_cuda_diagnostics(
        handle: *mut c_void,
        diagnostics: *mut FfiDiagnostics,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
    fn sim_cuda_restore_checkpoint(
        params: *const FfiCreateParams,
        bytes: *const u8,
        size: usize,
        out_handle: *mut *mut c_void,
        diagnostics: *mut FfiDiagnostics,
        error_buffer: *mut c_char,
        error_buffer_len: usize,
    ) -> i32;
}

pub struct GpuBackend {
    handle: *mut c_void,
    particle_count: u64,
    last_diagnostics: Diagnostics,
    preview_scratch: Vec<FfiPreviewParticle>,
    preview_packet_scratch: Vec<u8>,
    pending_preview_diagnostics: Option<Diagnostics>,
}

// SAFETY: the CUDA runtime API is thread-safe and all device state behind
// `handle` is only touched through `&mut self` methods, so moving the backend
// to another thread cannot race.
unsafe impl Send for GpuBackend {}

impl GpuBackend {
    /// Synchronized current-time diagnostics without consuming deferred kicks.
    /// Potential energy is exact softened Newtonian for N <= 4096, otherwise
    /// a full-range tree estimate at theta <= 0.3 (not a conserved gas/PN energy).
    pub fn diagnostics(&mut self) -> anyhow::Result<Diagnostics> {
        let mut ffi = MaybeUninit::<FfiDiagnostics>::uninit();
        let mut error = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_diagnostics(
                self.handle,
                ffi.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error))).context("CUDA diagnostics failed");
        }
        let diagnostics = diagnostics_from_ffi(unsafe { ffi.assume_init() });
        self.last_diagnostics = diagnostics.clone();
        Ok(diagnostics)
    }
    /// Capture an exact continuation without applying deferred kicks or
    /// otherwise changing the live simulation's integration schedule.
    pub fn checkpoint_bytes(&mut self) -> anyhow::Result<Vec<u8>> {
        let mut pointer = std::ptr::null_mut();
        let mut len = 0;
        let mut error = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_checkpoint(
                self.handle,
                &mut pointer,
                &mut len,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error))).context("CUDA checkpoint capture failed");
        }
        anyhow::ensure!(!pointer.is_null(), "CUDA returned a null checkpoint");
        let bytes = unsafe { std::slice::from_raw_parts(pointer, len).to_vec() };
        unsafe {
            sim_cuda_free_checkpoint(pointer);
        }
        Ok(bytes)
    }

    pub fn from_checkpoint(config: &SimulationConfig, bytes: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes.len() >= 16 && &bytes[..8] == b"GCUDA001",
            "unsupported CUDA checkpoint format"
        );
        let particle_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        anyhow::ensure!(
            particle_count > 0 && particle_count <= sim_core::MAX_PARTICLES,
            "invalid checkpoint particle count"
        );
        let params = ffi_create_params(config, particle_count);
        let mut handle = std::ptr::null_mut();
        let mut ffi = MaybeUninit::<FfiDiagnostics>::uninit();
        let mut error = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_restore_checkpoint(
                &params,
                bytes.as_ptr(),
                bytes.len(),
                &mut handle,
                ffi.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error))).context("CUDA checkpoint restore failed");
        }
        Ok(Self {
            handle,
            particle_count,
            last_diagnostics: diagnostics_from_ffi(unsafe { ffi.assume_init() }),
            preview_scratch: Vec::new(),
            preview_packet_scratch: Vec::new(),
            pending_preview_diagnostics: None,
        })
    }

    pub fn new(
        config: &SimulationConfig,
        initial_conditions: &InitialConditions,
    ) -> anyhow::Result<Self> {
        let params = ffi_create_params(config, initial_conditions.particles.len() as u64);
        let ffi_particles: Vec<FfiParticle> = initial_conditions
            .particles
            .iter()
            .map(ffi_particle_from_particle)
            .collect();
        let mut handle = std::ptr::null_mut();
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_create(
                &params,
                ffi_particles.as_ptr(),
                &mut handle,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer)))
                .context("failed to initialize CUDA simulation backend");
        }

        Ok(Self {
            handle,
            particle_count: initial_conditions.particles.len() as u64,
            last_diagnostics: Diagnostics {
                particle_count: initial_conditions.particles.len() as u64,
                ..Diagnostics::default()
            },
            preview_scratch: Vec::new(),
            preview_packet_scratch: Vec::new(),
            pending_preview_diagnostics: None,
        })
    }

    pub fn step(&mut self, requested_substeps: u32) -> anyhow::Result<Diagnostics> {
        let mut ffi = MaybeUninit::<FfiDiagnostics>::uninit();
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_step(
                self.handle,
                requested_substeps,
                ffi.as_mut_ptr(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer))).context("CUDA step failed");
        }

        let diagnostics = diagnostics_from_ffi(unsafe { ffi.assume_init() });
        self.last_diagnostics = diagnostics.clone();
        Ok(diagnostics)
    }
}

fn ffi_create_params(config: &SimulationConfig, particle_count: u64) -> FfiCreateParams {
    FfiCreateParams {
        particle_count,
        galaxy_count: config.galaxies.len() as u32,
        grav_const_kpc_kms2_per_msun: config.gravity.grav_const_kpc_kms2_per_msun,
        base_timestep_myr: config.integration.base_timestep_myr,
        max_substeps: config.integration.max_substeps,
        cfl_safety_factor: config.integration.cfl_safety_factor,
        opening_angle: config.gravity.opening_angle,
        mesh_resolution: config.gravity.mesh_resolution,
        enable_smbh_post_newtonian: u32::from(config.relativity.enable_smbh_post_newtonian),
        gas_sound_speed_kms: config.gas.sound_speed_kms,
        gas_viscosity_alpha: config.gas.viscosity_alpha,
        gas_smoothing_eta: config.gas.smoothing_eta,
        star_formation_efficiency: config.gas.star_formation_efficiency,
        star_formation_density_msun_kpc3: config.gas.star_formation_density_msun_kpc3,
        feedback_accel: config.gas.feedback_accel,
        feedback_radius_kpc: config.gas.feedback_radius_kpc,
    }
}

impl GpuBackend {
    pub fn advance(&mut self, steps: u32) -> anyhow::Result<Diagnostics> {
        let mut ffi = MaybeUninit::<FfiDiagnostics>::uninit();
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_advance(
                self.handle,
                steps,
                ffi.as_mut_ptr(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer))).context("CUDA advance failed");
        }

        let diagnostics = diagnostics_from_ffi(unsafe { ffi.assume_init() });
        self.last_diagnostics = diagnostics.clone();
        Ok(diagnostics)
    }

    fn fill_preview_scratch(&mut self, budget: u32) -> anyhow::Result<u32> {
        self.pending_preview_diagnostics = None;
        let max_particles = budget.min(self.particle_count.min(u64::from(u32::MAX)) as u32);
        self.preview_scratch.resize(
            max_particles as usize,
            FfiPreviewParticle {
                position_kpc: [0.0; 3],
                velocity_kms: [0.0; 3],
                mass_msun: 0.0,
                component: 0,
            },
        );
        let mut out_count = 0_u32;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_fill_preview(
                self.handle,
                max_particles,
                self.preview_scratch.as_mut_ptr(),
                &mut out_count,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer))).context("preview extraction failed");
        }

        Ok(out_count)
    }

    pub fn request_preview(&mut self, budget: u32) -> anyhow::Result<Diagnostics> {
        let max_particles = budget.min(self.particle_count.min(u64::from(u32::MAX)) as u32);
        self.preview_scratch.resize(
            max_particles as usize,
            FfiPreviewParticle {
                position_kpc: [0.0; 3],
                velocity_kms: [0.0; 3],
                mass_msun: 0.0,
                component: 0,
            },
        );

        let mut out_count = 0_u32;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_request_preview(
                self.handle,
                max_particles,
                &mut out_count,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer)))
                .context("async preview request failed");
        }

        let diagnostics = Diagnostics {
            preview_count: out_count,
            ..self.last_diagnostics.clone()
        };
        // When the native side schedules nothing (empty budget or no visible
        // particles) there is no in-flight capture to collect; leaving a
        // pending marker would make try_collect return Ok(None) forever.
        self.pending_preview_diagnostics = if out_count > 0 {
            Some(diagnostics.clone())
        } else {
            None
        };
        Ok(diagnostics)
    }

    pub fn try_collect_preview_packet_bytes(
        &mut self,
    ) -> anyhow::Result<Option<(Vec<u8>, Diagnostics)>> {
        let Some(diagnostics) = self.pending_preview_diagnostics.clone() else {
            return Ok(None);
        };

        let capacity = self.preview_scratch.len() as u32;
        let mut out_count = 0_u32;
        let mut ready = 0_i32;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_collect_preview(
                self.handle,
                self.preview_scratch.as_mut_ptr(),
                capacity,
                &mut out_count,
                &mut ready,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer)))
                .context("async preview collection failed");
        }
        if ready == 0 {
            return Ok(None);
        }

        let diagnostics = Diagnostics {
            preview_count: out_count,
            ..diagnostics
        };
        encode_preview_packet_into(
            &mut self.preview_packet_scratch,
            &diagnostics,
            &self.preview_scratch[..out_count as usize],
        );
        self.pending_preview_diagnostics = None;
        // Hand the encoded packet to the caller instead of cloning it; the
        // scratch buffer re-reserves on the next encode either way.
        Ok(Some((
            std::mem::take(&mut self.preview_packet_scratch),
            diagnostics,
        )))
    }

    pub fn preview_packet_bytes(&mut self, budget: u32) -> anyhow::Result<(Vec<u8>, Diagnostics)> {
        let out_count = self.fill_preview_scratch(budget)?;
        let diagnostics = Diagnostics {
            preview_count: out_count,
            ..self.last_diagnostics.clone()
        };
        encode_preview_packet_into(
            &mut self.preview_packet_scratch,
            &diagnostics,
            &self.preview_scratch[..out_count as usize],
        );
        Ok((
            std::mem::take(&mut self.preview_packet_scratch),
            diagnostics,
        ))
    }

    pub fn preview_frame(&mut self, budget: u32) -> anyhow::Result<PreviewFrame> {
        let out_count = self.fill_preview_scratch(budget)?;
        Ok(PreviewFrame {
            frame_sequence: 0,
            sampling_generation: 0,
            sim_time_myr: self.last_diagnostics.sim_time_myr,
            diagnostics: Diagnostics {
                preview_count: out_count,
                ..self.last_diagnostics.clone()
            },
            particles: self.preview_scratch[..out_count as usize]
                .iter()
                .map(|particle| PreviewParticle {
                    position_kpc: particle.position_kpc,
                    velocity_kms: particle.velocity_kms,
                    mass_msun: particle.mass_msun,
                    // The backend packs age ticks into the high byte.
                    component: particle.component & 0xFF,
                    age_ticks: ((particle.component >> 8) & 0xFF) as u8,
                })
                .collect(),
        })
    }

    pub fn download_particles(&mut self) -> anyhow::Result<Vec<Particle>> {
        let mut particles = vec![
            FfiParticle {
                position_kpc: [0.0; 3],
                velocity_kms: [0.0; 3],
                mass_msun: 0.0,
                softening_kpc: 0.0,
                galaxy_index: 0,
                component: 0,
                color_rgba: [0.0; 4],
            };
            self.particle_count as usize
        ];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            sim_cuda_copy_particles(
                self.handle,
                particles.as_mut_ptr(),
                self.particle_count,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(anyhow!(decode_error(&error_buffer)))
                .context("failed to download particles");
        }

        Ok(particles.into_iter().map(particle_from_ffi).collect())
    }
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { sim_cuda_destroy(self.handle) };
        }
    }
}

fn ffi_particle_from_particle(particle: &Particle) -> FfiParticle {
    FfiParticle {
        position_kpc: [
            particle.position_kpc.x,
            particle.position_kpc.y,
            particle.position_kpc.z,
        ],
        velocity_kms: [
            particle.velocity_kms.x,
            particle.velocity_kms.y,
            particle.velocity_kms.z,
        ],
        mass_msun: particle.mass_msun,
        softening_kpc: particle.softening_kpc,
        galaxy_index: particle.galaxy_index,
        component: match particle.component {
            ParticleComponent::Halo => 0,
            ParticleComponent::Disk => 1,
            ParticleComponent::Bulge => 2,
            ParticleComponent::Smbh => 3,
            ParticleComponent::Gas => 4,
            ParticleComponent::YoungStar => 5,
        },
        color_rgba: particle.color_rgba,
    }
}

fn diagnostics_from_ffi(ffi: FfiDiagnostics) -> Diagnostics {
    Diagnostics {
        particle_count: ffi.particle_count,
        preview_count: ffi.preview_count,
        sim_time_myr: ffi.sim_time_myr,
        dt_myr: ffi.dt_myr,
        kinetic_energy: ffi.kinetic_energy,
        estimated_potential_energy: ffi.estimated_potential_energy,
        required_substeps: ffi.required_substeps,
        selected_substeps: ffi.selected_substeps,
        timestep_limited_steps: ffi.timestep_limited_steps,
        velocities_synchronized: ffi.diagnostics_flags & 1 != 0,
        potential_energy_available: ffi.diagnostics_flags & 2 != 0,
        total_momentum: Vec3::new(
            ffi.total_momentum[0],
            ffi.total_momentum[1],
            ffi.total_momentum[2],
        ),
    }
}

fn particle_from_ffi(particle: FfiParticle) -> Particle {
    Particle {
        galaxy_index: particle.galaxy_index,
        component: match particle.component {
            0 => ParticleComponent::Halo,
            1 => ParticleComponent::Disk,
            2 => ParticleComponent::Bulge,
            3 => ParticleComponent::Smbh,
            4 => ParticleComponent::Gas,
            5 => ParticleComponent::YoungStar,
            _ => ParticleComponent::Halo,
        },
        position_kpc: Vec3::new(
            particle.position_kpc[0],
            particle.position_kpc[1],
            particle.position_kpc[2],
        ),
        velocity_kms: Vec3::new(
            particle.velocity_kms[0],
            particle.velocity_kms[1],
            particle.velocity_kms[2],
        ),
        mass_msun: particle.mass_msun,
        softening_kpc: particle.softening_kpc,
        color_rgba: particle.color_rgba,
    }
}

fn decode_error(bytes: &[c_char]) -> String {
    // The native side always NUL-terminates via snprintf; fall back to the
    // whole buffer if it somehow did not.
    // c_char is signed on x86 and unsigned on AArch64; the representation is
    // always one byte. The slice remains bounded by the native error buffer.
    let bytes = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), bytes.len()) };
    CStr::from_bytes_until_nul(bytes)
        .map(|message| message.to_string_lossy().trim().to_string())
        .unwrap_or_else(|_| String::from_utf8_lossy(bytes).trim().to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard};

    use sim_core::{
        Diagnostics, GalaxyConfig, GalaxyInitialProfile, InitialConditions, ObserverEffectsConfig,
        Particle, ParticleComponent, PreviewConfig, RelativityConfig, SimulationConfig, SmbhConfig,
        SnapshotConfig, TimeIntegrationConfig, Vec3, built_in_presets,
    };
    use uuid::Uuid;

    use super::GpuBackend;

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock_gpu() -> MutexGuard<'static, ()> {
        GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn gpu_backend_steps_emits_preview_and_downloads_particles() {
        let _gpu_guard = lock_gpu();
        let config = small_test_config();
        let initial_conditions = InitialConditions::generate(&config, 7).unwrap();
        let before_positions: Vec<Vec3> = initial_conditions
            .particles
            .iter()
            .map(|particle| particle.position_kpc)
            .collect();

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        let initial_preview = backend.preview_frame(64).unwrap();
        assert!(!initial_preview.particles.is_empty());
        assert!(initial_preview.particles.len() <= 64);

        let diagnostics = backend.step(2).unwrap();
        assert!(diagnostics.sim_time_myr > 0.0);
        assert_eq!(
            diagnostics.particle_count,
            initial_conditions.particles.len() as u64
        );

        let stepped_preview = backend.preview_frame(64).unwrap();
        assert!(stepped_preview.diagnostics.preview_count > 0);

        let particles = backend.download_particles().unwrap();
        assert_eq!(particles.len(), initial_conditions.particles.len());
        assert!(
            particles
                .iter()
                .zip(before_positions.iter())
                .any(|(particle, before)| {
                    (particle.position_kpc - *before).length_squared() > 0.0
                })
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn advance_batching_does_not_change_phase_space() {
        let _gpu_guard = lock_gpu();
        let config = small_test_config();
        let initial_conditions = InitialConditions::generate(&config, 17).unwrap();
        let mut batched = GpuBackend::new(&config, &initial_conditions).unwrap();
        let mut repeated = GpuBackend::new(&config, &initial_conditions).unwrap();

        batched.advance(4).unwrap();
        for _ in 0..4 {
            repeated.advance(1).unwrap();
        }

        let batched_particles = batched.download_particles().unwrap();
        let repeated_particles = repeated.download_particles().unwrap();
        assert_eq!(batched_particles.len(), repeated_particles.len());
        let mut max_position_delta: f64 = 0.0;
        let mut max_velocity_delta: f64 = 0.0;
        for (batched_particle, repeated_particle) in
            batched_particles.iter().zip(repeated_particles.iter())
        {
            max_position_delta = max_position_delta
                .max((batched_particle.position_kpc - repeated_particle.position_kpc).length());
            max_velocity_delta = max_velocity_delta
                .max((batched_particle.velocity_kms - repeated_particle.velocity_kms).length());
        }

        assert!(
            max_position_delta <= 1.0e-7 && max_velocity_delta <= 1.0e-4,
            "advance batching changed phase space: max_position_delta={max_position_delta:.3e} kpc, max_velocity_delta={max_velocity_delta:.3e} km/s"
        );
    }

    // A cold, nearly force-free gas lattice isolates physical source clocks.
    // color_rgba[0] is a stable fixture ID, so comparisons survive reordering.
    fn formation_fixture() -> (SimulationConfig, InitialConditions) {
        let mut config = small_test_config();
        config.galaxies.truncate(1);
        config.gravity.mesh_resolution = [16; 3];
        config.gravity.grav_const_kpc_kms2_per_msun = 1.0e-10;
        config.integration.base_timestep_myr = 1.0;
        config.integration.max_substeps = 1;
        config.gas.sound_speed_kms = 0.0;
        config.gas.viscosity_alpha = 0.0;
        config.gas.smoothing_eta = 0.1;
        config.gas.star_formation_efficiency = 1_000.0;
        config.gas.star_formation_density_msun_kpc3 = 1.0;
        config.gas.feedback_accel = 0.02;
        config.gas.feedback_radius_kpc = 0.25;
        let mut particles = vec![Particle {
            galaxy_index: 0,
            component: ParticleComponent::Smbh,
            position_kpc: Vec3::ZERO,
            velocity_kms: Vec3::ZERO,
            mass_msun: 0.0,
            softening_kpc: 0.01,
            color_rgba: [0.0; 4],
        }];
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    particles.push(Particle {
                        galaxy_index: 0,
                        component: ParticleComponent::Gas,
                        position_kpc: Vec3::new(x as f64 - 1.5, y as f64 - 1.5, z as f64 - 1.5)
                            * 0.01,
                        velocity_kms: Vec3::ZERO,
                        mass_msun: 1.0,
                        softening_kpc: 0.02,
                        color_rgba: [particles.len() as f32, 0.0, 0.0, 1.0],
                    });
                }
            }
        }
        (
            config,
            InitialConditions {
                seed: 42,
                particles,
                total_mass_msun: 64.0,
            },
        )
    }

    fn download_by_fixture_id(backend: &mut GpuBackend) -> Vec<Particle> {
        let mut particles = backend.download_particles().unwrap();
        particles.sort_by(|a, b| a.color_rgba[0].total_cmp(&b.color_rgba[0]));
        particles
    }

    fn assert_same_fixture_state(a: &mut GpuBackend, b: &mut GpuBackend) {
        let a = download_by_fixture_id(a);
        let b = download_by_fixture_id(b);
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b.iter()) {
            assert_eq!(a.component, b.component);
            // Independent CUDA streams can order floating-point CIC atomics
            // differently. Continuation is checked to roundoff, while the
            // serialized physical/cache state is compared byte-for-byte below.
            assert!(
                (a.position_kpc - b.position_kpc).length()
                    <= 1.0e-12 * a.position_kpc.length().max(1.0),
                "position id={}",
                a.color_rgba[0]
            );
            assert!(
                (a.velocity_kms - b.velocity_kms).length()
                    <= 1.0e-12 * a.velocity_kms.length().max(1.0),
                "velocity id={} {:?} {:?}",
                a.color_rgba[0],
                a.velocity_kms,
                b.velocity_kms
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn checkpoint_restores_exact_gas_clocks_and_does_not_perturb_capture() {
        let _gpu_guard = lock_gpu();
        let (config, ic) = formation_fixture();
        let mut captured = GpuBackend::new(&config, &ic).unwrap();
        let mut untouched = GpuBackend::new(&config, &ic).unwrap();
        // Includes a true-t0 checkpoint and epochs with pending half kicks,
        // converted gas, multiple birth cohorts and reused mesh forces.
        for steps in [0, 17, 24] {
            if steps > 0 {
                captured.advance(steps).unwrap();
                untouched.advance(steps).unwrap();
            }
            let bytes = captured.checkpoint_bytes().unwrap();
            let mut restored = GpuBackend::from_checkpoint(&config, &bytes).unwrap();
            assert_eq!(
                bytes,
                restored.checkpoint_bytes().unwrap(),
                "restored continuation is not byte-exact"
            );
            for _ in 0..3 {
                captured.advance(1).unwrap();
                untouched.advance(1).unwrap();
                restored.advance(1).unwrap();
            }
            assert_same_fixture_state(&mut captured, &mut untouched);
            assert_same_fixture_state(&mut captured, &mut restored);
            // Exact cohorts/ages, while phase-space roundoff is checked above.
            let a = captured.preview_frame(65).unwrap().particles;
            let b = restored.preview_frame(65).unwrap().particles;
            for (a, b) in a.iter().zip(&b) {
                assert_eq!(a.component, b.component);
                assert_eq!(a.age_ticks, b.age_ticks);
            }
            assert!(GpuBackend::from_checkpoint(&config, &bytes[..bytes.len() - 1]).is_err());
            let mut different = config.clone();
            different.gas.feedback_accel += 1.0;
            assert!(GpuBackend::from_checkpoint(&different, &bytes).is_err());
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn checkpoint_preserves_adaptive_bins_and_reused_mesh_forces() {
        let _gpu_guard = lock_gpu();
        let mut config = small_test_config();
        // Avoid timestep-cap-driven chaotic close encounters in this sparse
        // fixture: continuation accuracy requires a resolved integration.
        config.integration.base_timestep_myr = 0.1;
        config.integration.max_substeps = 16;
        let mut ic = InitialConditions::generate(&config, 71).unwrap();
        for (id, particle) in ic.particles.iter_mut().enumerate() {
            particle.color_rgba[0] = id as f32;
        }
        let mut original = GpuBackend::new(&config, &ic).unwrap();
        let mut independent = GpuBackend::new(&config, &ic).unwrap();
        let diagnostics = original.advance(7).unwrap();
        independent.advance(7).unwrap();
        assert!(
            diagnostics.selected_substeps > 1,
            "fixture did not exercise adaptive substeps"
        );
        assert_eq!(diagnostics.timestep_limited_steps, 0);
        let bytes = original.checkpoint_bytes().unwrap();
        let mut resumed = GpuBackend::from_checkpoint(&config, &bytes).unwrap();
        assert_eq!(bytes, resumed.checkpoint_bytes().unwrap());
        for step in 0..5 {
            original.advance(1).unwrap();
            resumed.advance(1).unwrap();
            independent.advance(1).unwrap();
            let a = download_by_fixture_id(&mut original);
            for (label, backend) in [("resumed", &mut resumed), ("independent", &mut independent)] {
                let b = download_by_fixture_id(backend);
                let mut maxima = [0.0_f64; 4];
                for (a, b) in a.iter().zip(&b) {
                    let dp = (a.position_kpc - b.position_kpc).length();
                    let dv = (a.velocity_kms - b.velocity_kms).length();
                    maxima[0] = maxima[0].max(dp);
                    maxima[1] = maxima[1].max(dv);
                    maxima[2] = maxima[2].max(dp / a.position_kpc.length().max(1.0));
                    maxima[3] = maxima[3].max(dv / a.velocity_kms.length().max(1.0));
                }
                eprintln!(
                    "checkpoint comparison step={step} {label}: max dp/dv/relp/relv={maxima:?}"
                );
            }
        }
        let a = download_by_fixture_id(&mut original);
        let b = download_by_fixture_id(&mut resumed);
        for (a, b) in a.iter().zip(b.iter()) {
            assert_eq!(a.component, b.component);
            // New CIC deposits use nondeterministic float atomic ordering.
            assert!((a.position_kpc - b.position_kpc).length() < 1.0e-6);
            assert!((a.velocity_kms - b.velocity_kms).length() < 1.0e-4);
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn checkpoint_rejects_malformed_native_state_before_gpu_use() {
        let _gpu_guard = lock_gpu();
        let (config, ic) = formation_fixture();
        let mut backend = GpuBackend::new(&config, &ic).unwrap();
        let bytes = backend.checkpoint_bytes().unwrap();
        // Native v1: 16-byte header, 120 fieldwise parameter bytes, then
        // interval (4), four boolean tuning flags, capacities (12), particles.
        const BOOLEAN_OFFSET: usize = 16 + 120 + 4;
        const PARTICLE_OFFSET: usize = BOOLEAN_OFFSET + 4 + 12;
        let scalar_start = PARTICLE_OFFSET + ic.particles.len() * 88;
        let scalar_end = scalar_start + 274;
        let anchors = scalar_end + 22 * ic.particles.len() + 8;
        let preview = anchors + 4;
        let sources = preview + 4 * 64;
        let non_sources = sources + 4 * 64;
        for (offset, value) in [
            (BOOLEAN_OFFSET, vec![2]),
            (PARTICLE_OFFSET, f64::NAN.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET, 1.0e300_f64.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 24, (-1.0e300_f64).to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 48, 1.0e300_f64.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 56, 1.0e300_f64.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 48, (-1.0_f64).to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 56, 0.0_f64.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 64, u32::MAX.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET + 68, 6_u32.to_le_bytes().to_vec()),
            (PARTICLE_OFFSET - 8, 1_u32.to_le_bytes().to_vec()),
            (
                PARTICLE_OFFSET + ic.particles.len() * 88 + 34,
                0_u32.to_le_bytes().to_vec(),
            ), // t0 must rebuild the uninitialized mesh
            (scalar_end - 40, 1.0_f64.to_le_bytes().to_vec()), // absent Green cache
            (scalar_start, 1.0e300_f64.to_le_bytes().to_vec()),
            (scalar_start + 18, 1.0e300_f64.to_le_bytes().to_vec()),
            (scalar_start + 50, 1.0e300_f64.to_le_bytes().to_vec()),
            (scalar_start + 74, 1.0e300_f64.to_le_bytes().to_vec()),
            (scalar_start + 98, 1.0e-300_f64.to_le_bytes().to_vec()),
            (scalar_start + 122, 1.0e300_f64.to_le_bytes().to_vec()),
            (
                scalar_end + 6 * ic.particles.len() + 4,
                0.0_f32.to_le_bytes().to_vec(),
            ),
            (
                scalar_end + 6 * ic.particles.len() + 4,
                f32::MAX.to_le_bytes().to_vec(),
            ),
            (anchors, (-1_i32).to_le_bytes().to_vec()),
            (anchors, 1_i32.to_le_bytes().to_vec()),
            (preview, 0_i32.to_le_bytes().to_vec()),
            (sources, 0_i32.to_le_bytes().to_vec()),
            (non_sources, 1_i32.to_le_bytes().to_vec()),
        ] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + value.len()].copy_from_slice(&value);
            assert!(
                GpuBackend::from_checkpoint(&config, &malformed).is_err(),
                "accepted corruption at byte {offset}"
            );
        }
        // A valid checksum does not make uploaded tree links trustworthy.
        // Corrupt a built cache's root child, escape and source interval.
        backend.advance(1).unwrap();
        let bytes = backend.checkpoint_bytes().unwrap();
        let nodes = non_sources + 4 + 20 * ic.particles.len() + 24 * 64;
        for (offset, value) in [
            (nodes, f32::MAX.to_bits()), // finite but unsupported tree COM
            (nodes + 48, 0_u32),         // root points to itself
            (nodes + 48, u32::MAX - 1),  // out-of-range child
            (nodes + 52, 0_u32),         // cyclic escape
            (nodes + 56, 1_u32),         // incomplete root interval
            (nodes + 60, 65_u32),        // interval beyond source array
        ] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(
                GpuBackend::from_checkpoint(&config, &malformed).is_err(),
                "accepted malformed tree at byte {offset}"
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn finite_extreme_inputs_are_rejected_and_large_gas_domains_are_bounded() {
        let _gpu_guard = lock_gpu();
        let (config, ic) = formation_fixture();
        for field in 0..4 {
            for magnitude in [1.0e300, -1.0e300] {
                let mut malformed = ic.clone();
                let p = &mut malformed.particles[1];
                match field {
                    0 => p.position_kpc.x = magnitude,
                    1 => p.velocity_kms.y = magnitude,
                    2 => p.mass_msun = magnitude,
                    _ => p.softening_kpc = magnitude,
                }
                assert!(
                    GpuBackend::new(&config, &malformed).is_err(),
                    "accepted extreme finite particle field {field}"
                );
            }
        }
        for field in 0..5 {
            let mut malformed = config.clone();
            match field {
                0 => malformed.gas.sound_speed_kms = 1.0e300,
                1 => malformed.gas.feedback_radius_kpc = 1.0e300,
                2 => malformed.gravity.grav_const_kpc_kms2_per_msun = 1.0e300,
                3 => malformed.integration.base_timestep_myr = 1.0e300,
                _ => malformed.gas.star_formation_efficiency = 1.0e300,
            }
            assert!(
                GpuBackend::new(&malformed, &ic).is_err(),
                "accepted extreme finite configuration field {field}"
            );
        }
        // Near the documented position envelope, raw 0.25-kpc cell counts
        // are enormous. Coarsening must stay bounded before integer casts.
        let mut wide = ic.clone();
        wide.particles.truncate(3);
        wide.particles[1].position_kpc = Vec3::new(-1.0e8, -1.0e8, -1.0e8);
        wide.particles[2].position_kpc = Vec3::new(1.0e8, 1.0e8, 1.0e8);
        let mut backend = GpuBackend::new(&config, &wide).unwrap();
        backend.advance(1).unwrap();
        assert!(
            backend.download_particles().unwrap().iter().all(|p| p
                .position_kpc
                .length()
                .is_finite()
                && p.velocity_kms.length().is_finite())
        );
        let bytes = backend.checkpoint_bytes().unwrap();
        let mut restored = GpuBackend::from_checkpoint(&config, &bytes).unwrap();
        assert_eq!(bytes, restored.checkpoint_bytes().unwrap());
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn checkpoint_roundtrips_after_all_gas_has_converted() {
        let _gpu_guard = lock_gpu();
        let (mut config, ic) = formation_fixture();
        config.gas.star_formation_efficiency = 1.0e9;
        let mut backend = GpuBackend::new(&config, &ic).unwrap();
        backend.advance(8).unwrap();
        assert!(
            backend
                .download_particles()
                .unwrap()
                .iter()
                .all(|p| p.component != ParticleComponent::Gas)
        );
        let bytes = backend.checkpoint_bytes().unwrap();
        let mut restored = GpuBackend::from_checkpoint(&config, &bytes).unwrap();
        assert_eq!(bytes, restored.checkpoint_bytes().unwrap());
        backend.advance(3).unwrap();
        restored.advance(3).unwrap();
        assert_same_fixture_state(&mut backend, &mut restored);
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn diagnostics_and_download_are_current_and_do_not_change_continuation() {
        let _gpu_guard = lock_gpu();
        let (config, ic) = formation_fixture();
        let mut observed = GpuBackend::new(&config, &ic).unwrap();
        let mut untouched = GpuBackend::new(&config, &ic).unwrap();
        let initial = observed.diagnostics().unwrap();
        assert_eq!(initial.sim_time_myr, 0.0);
        assert_eq!(initial.kinetic_energy, 0.0);
        assert!(initial.estimated_potential_energy < 0.0);
        assert!(initial.velocities_synchronized && initial.potential_energy_available);
        for _ in 0..48 {
            let fast = observed.advance(1).unwrap();
            untouched.advance(1).unwrap();
            assert!(!fast.velocities_synchronized && !fast.potential_energy_available);
            assert_eq!(fast.estimated_potential_energy, 0.0);
            let before = observed.checkpoint_bytes().unwrap();
            let diagnostics = observed.diagnostics().unwrap();
            let particles = observed.download_particles().unwrap();
            let kinetic: f64 = particles
                .iter()
                .map(|p| 0.5 * p.mass_msun * p.velocity_kms.length_squared())
                .sum();
            assert!((diagnostics.kinetic_energy - kinetic).abs() <= 1.0e-12 * kinetic.max(1.0));
            assert_eq!(
                before,
                observed.checkpoint_bytes().unwrap(),
                "observation changed continuation bytes"
            );
        }
        assert_same_fixture_state(&mut observed, &mut untouched);
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn close_halo_pair_outside_baryon_bounds_retains_its_force() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.gravity.grav_const_kpc_kms2_per_msun = 4.30091e-6;
        config.integration.base_timestep_myr = 1.0e-5;
        ic.particles.truncate(4);
        ic.particles[1].component = ParticleComponent::Disk;
        ic.particles[1].position_kpc = Vec3::ZERO;
        for (index, p) in ic.particles.iter_mut().enumerate().skip(2) {
            p.component = ParticleComponent::Halo;
            p.mass_msun = 1.0e6;
            p.position_kpc = Vec3::new(1000.0 + (index - 2) as f64 * 0.2, 0.0, 0.0);
        }
        let mut backend = GpuBackend::new(&config, &ic).unwrap();
        backend.step(1).unwrap();
        let actual = download_by_fixture_id(&mut backend);
        for index in [2, 3] {
            let p = &ic.particles[index];
            let mut reference = Vec3::ZERO;
            for (other, q) in ic.particles.iter().enumerate() {
                if other == index {
                    continue;
                }
                let delta = q.position_kpc - p.position_kpc;
                let eps = p.softening_kpc.max(q.softening_kpc);
                reference += delta
                    * (config.gravity.grav_const_kpc_kms2_per_msun * q.mass_msun
                        / (delta.length_squared() + eps * eps).powf(1.5));
            }
            let measured = actual[index].velocity_kms
                / (config.integration.base_timestep_myr * 1.022_712_165_053_707_7e-3);
            let error = (measured - reference).length() / reference.length();
            assert!(
                error < 0.005,
                "outer halo pair lost local force: relative error={error}"
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn compact_mixed_softening_sources_match_their_individual_force_laws() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.gravity.grav_const_kpc_kms2_per_msun = 4.30091e-6;
        config.integration.base_timestep_myr = 1.0e-6;
        ic.particles[0].softening_kpc = 0.001;
        for (index, p) in ic.particles.iter_mut().enumerate().skip(1) {
            p.component = ParticleComponent::Disk;
            p.mass_msun = 1.0e6;
            p.position_kpc = Vec3::new(0.1, 0.0, 0.0);
            p.softening_kpc = if index % 2 == 0 { 0.001 } else { 1.0 };
        }
        let reference: f64 = ic
            .particles
            .iter()
            .skip(1)
            .map(|p| {
                config.gravity.grav_const_kpc_kms2_per_msun * p.mass_msun * 0.1
                    / (0.01 + p.softening_kpc.powi(2)).powf(1.5)
            })
            .sum();
        let mut backend = GpuBackend::new(&config, &ic).unwrap();
        backend.advance(1).unwrap();
        let measured = download_by_fixture_id(&mut backend)[0].velocity_kms.x
            / (config.integration.base_timestep_myr * 0.001022712165045695);
        assert!(
            (measured / reference - 1.0).abs() < 0.005,
            "mixed-softening node collapsed distinct force laws: measured={measured}, expected={reference}"
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn coincident_softened_cloud_is_finite_and_scales_without_pair_enumeration() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.integration.base_timestep_myr = 1.0e-5;
        config.gravity.grav_const_kpc_kms2_per_msun = 1.0;
        let mut cloud_particle = ic.particles[1].clone();
        cloud_particle.component = ParticleComponent::Disk;
        cloud_particle.position_kpc = Vec3::ZERO;
        cloud_particle.softening_kpc = 0.2;
        let mut timings = Vec::new();
        for count in [1, 31, 32, 33, 63, 65, 1024, 8192, 65_536] {
            ic.particles.truncate(1);
            ic.particles
                .extend(std::iter::repeat_n(cloud_particle.clone(), count));
            let mut backend = GpuBackend::new(&config, &ic).unwrap();
            let start = std::time::Instant::now();
            backend.advance(3).unwrap();
            let particles = backend.download_particles().unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            let max_speed = particles
                .iter()
                .map(|p| p.velocity_kms.length())
                .fold(0.0, f64::max);
            assert!(
                max_speed < 1.0e-5,
                "coincident cloud acquired self-force: {max_speed}"
            );
            assert!(
                particles
                    .iter()
                    .all(|p| p.position_kpc.length().is_finite())
            );
            if count <= 65 {
                let bytes = backend.checkpoint_bytes().unwrap();
                let mut restored = GpuBackend::from_checkpoint(&config, &bytes).unwrap();
                assert_eq!(bytes, restored.checkpoint_bytes().unwrap());
                restored.advance(1).unwrap();
                assert!(restored.download_particles().unwrap().iter().all(|p| {
                    p.position_kpc.length().is_finite() && p.velocity_kms.length() < 1.0e-5
                }));
            } else {
                timings.push((count, elapsed));
            }
        }
        eprintln!("coincident softened cloud (3 steps, seconds): {timings:?}");
        // Very generous ratio: a genuine all-pairs path grows ~64x from 8K
        // to 64K, whereas tree construction is linearithmic plus fixed FFTs.
        assert!(
            timings[2].1 < timings[1].1 * 20.0 + 0.25,
            "dense traversal regressed to pair enumeration: {timings:?}"
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn gas_cfl_includes_pressure_and_reports_substep_cap() {
        let _gpu_guard = lock_gpu();
        let (mut config, ic) = formation_fixture();
        config.gas.sound_speed_kms = 1000.0;
        config.integration.max_substeps = 2;
        let mut backend = GpuBackend::new(&config, &ic).unwrap();
        let diagnostics = backend.advance(1).unwrap();
        assert!(diagnostics.required_substeps > diagnostics.selected_substeps);
        assert_eq!(diagnostics.selected_substeps, 2);
        assert_eq!(diagnostics.timestep_limited_steps, 1);
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn zero_viscosity_is_continuous_with_a_negligible_positive_coefficient() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.integration.base_timestep_myr = 0.01;
        config.gas.star_formation_efficiency = 0.0;
        config.gas.feedback_accel = 0.0;
        config.gas.sound_speed_kms = 20.0;
        for particle in &mut ic.particles {
            particle.velocity_kms = particle.position_kpc * -100.0;
        }
        let mut outputs = Vec::new();
        for alpha in [0.0, 1.0e-12, 1.0] {
            config.gas.viscosity_alpha = alpha;
            let mut backend = GpuBackend::new(&config, &ic).unwrap();
            backend.advance(1).unwrap();
            outputs.push(download_by_fixture_id(&mut backend));
        }
        let maximum_difference = |left: usize, right: usize| {
            outputs[left]
                .iter()
                .zip(&outputs[right])
                .map(|(a, b)| (a.velocity_kms - b.velocity_kms).length())
                .fold(0.0, f64::max)
        };
        assert!(maximum_difference(0, 1) < 1.0e-8);
        assert!(
            maximum_difference(0, 2) > 1.0e-5,
            "fixture did not exercise viscosity"
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn gas_birth_ages_and_feedback_are_independent_of_api_batching() {
        let _gpu_guard = lock_gpu();
        let (config, ic) = formation_fixture();
        let mut batch = GpuBackend::new(&config, &ic).unwrap();
        let mut repeated = GpuBackend::new(&config, &ic).unwrap();
        batch.advance(64).unwrap();
        for _ in 0..64 {
            repeated.advance(1).unwrap();
        }
        let a = batch.preview_frame(65).unwrap();
        let b = repeated.preview_frame(65).unwrap();
        let ages = |frame: &sim_core::PreviewFrame| {
            let mut ages: Vec<_> = frame
                .particles
                .iter()
                .filter(|p| p.component == 5)
                .map(|p| p.age_ticks)
                .collect();
            ages.sort_unstable();
            ages
        };
        let birth_ages = ages(&a);
        assert!(birth_ages.len() > 2 && birth_ages.len() < 64);
        assert!(
            birth_ages.first() < birth_ages.last(),
            "fixture must form several age cohorts"
        );
        assert_eq!(birth_ages, ages(&b));
        for (a, b) in download_by_fixture_id(&mut batch)
            .iter()
            .zip(download_by_fixture_id(&mut repeated))
        {
            assert_eq!(a.component, b.component);
            assert!((a.position_kpc - b.position_kpc).length() < 1.0e-10);
            assert!((a.velocity_kms - b.velocity_kms).length() < 1.0e-8);
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn formation_epochs_follow_elapsed_time_when_substeps_are_refined() {
        let _gpu_guard = lock_gpu();
        let (mut config, ic) = formation_fixture();
        config.gas.feedback_accel = 0.0;
        let mut coarse = GpuBackend::new(&config, &ic).unwrap();
        let mut fine = GpuBackend::new(&config, &ic).unwrap();
        for _ in 0..64 {
            coarse.step(1).unwrap();
            fine.step(2).unwrap();
        }
        let a = download_by_fixture_id(&mut coarse);
        let b = download_by_fixture_id(&mut fine);
        assert!(
            a.iter()
                .any(|p| p.component == ParticleComponent::YoungStar)
        );
        assert!(a.iter().any(|p| p.component == ParticleComponent::Gas));
        assert_eq!(
            a.iter().map(|p| p.component).collect::<Vec<_>>(),
            b.iter().map(|p| p.component).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn cold_start_uses_acceleration_to_select_its_first_substeps() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.gravity.grav_const_kpc_kms2_per_msun = 4.30091e-6;
        config.integration.max_substeps = 2;
        ic.particles.truncate(3);
        for (i, p) in ic.particles.iter_mut().enumerate().skip(1) {
            p.component = ParticleComponent::Disk;
            p.mass_msun = 1.0e10;
            p.position_kpc = Vec3::new(if i == 1 { -0.2 } else { 0.2 }, 0.0, 0.0);
        }
        let mut adaptive = GpuBackend::new(&config, &ic).unwrap();
        config.integration.max_substeps = 1;
        let mut explicit = GpuBackend::new(&config, &ic).unwrap();
        adaptive.step(1).unwrap();
        explicit.step(2).unwrap();
        for (a, b) in download_by_fixture_id(&mut adaptive)
            .iter()
            .zip(download_by_fixture_id(&mut explicit))
        {
            // The massless center can legitimately enter the slow bin; this
            // regression compares the accelerating massive pair.
            if a.mass_msun == 0.0 {
                continue;
            }
            assert!((a.position_kpc - b.position_kpc).length() < 1.0e-7);
            assert!(
                (a.velocity_kms - b.velocity_kms).length() < 1.0e-3,
                "id={} adaptive={:?} explicit={:?}",
                a.color_rgba[0],
                a.velocity_kms,
                b.velocity_kms
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn smbh_test_mass_1pn_correction_has_the_expected_radial_sign() {
        let _gpu_guard = lock_gpu();
        let (mut config, mut ic) = formation_fixture();
        config.galaxies.push(config.galaxies[0].clone());
        config.gravity.grav_const_kpc_kms2_per_msun = 4.30091e-6;
        config.integration.base_timestep_myr = 1.0e-5;
        ic.particles.truncate(2);
        ic.particles[0].mass_msun = 1.0e10;
        ic.particles[0].softening_kpc = 0.0001;
        ic.particles[1].component = ParticleComponent::Smbh;
        ic.particles[1].galaxy_index = 1;
        ic.particles[1].mass_msun = 0.0;
        ic.particles[1].softening_kpc = 0.0001;
        ic.particles[1].position_kpc = Vec3::new(0.1, 0.0, 0.0);
        config.relativity.enable_smbh_post_newtonian = false;
        let mut newton = GpuBackend::new(&config, &ic).unwrap();
        config.relativity.enable_smbh_post_newtonian = true;
        let mut pn = GpuBackend::new(&config, &ic).unwrap();
        newton.step(1).unwrap();
        pn.step(1).unwrap();
        let vn = download_by_fixture_id(&mut newton)[1].velocity_kms.x;
        let vp = download_by_fixture_id(&mut pn)[1].velocity_kms.x;
        let expected_fraction = 4.0 * config.gravity.grav_const_kpc_kms2_per_msun * 1.0e10
            / ((0.1_f64.powi(2) + 0.0001_f64.powi(2)).sqrt() * 299_792.458_f64.powi(2));
        assert!(vn < 0.0 && vp > vn);
        assert!((((vp - vn) / -vn) / expected_fraction - 1.0).abs() < 1.0e-3);
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn isolated_primary_galaxy_stays_compact_over_short_horizon() {
        let _gpu_guard = lock_gpu();
        let mut config = small_test_config();
        config.galaxies.truncate(1);
        config.name = "isolated-primary-stability".to_string();

        let initial_conditions = InitialConditions::generate(&config, 13).unwrap();
        let initial_disk_radius = mean_disk_radius(&initial_conditions.particles);

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        let diagnostics = backend.advance(256).unwrap();
        assert!(diagnostics.sim_time_myr > 0.0);

        let particles = backend.download_particles().unwrap();
        let final_disk_radius = mean_disk_radius(&particles);
        let ratio = final_disk_radius / initial_disk_radius;

        assert!(
            (0.6..=1.4).contains(&ratio),
            "disk radius drifted too far: initial={initial_disk_radius:.3}, final={final_disk_radius:.3}, ratio={ratio:.3}"
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn isolated_primary_galaxy_retains_core_and_spin() {
        let _gpu_guard = lock_gpu();
        let mut config = small_test_config();
        config.galaxies.truncate(1);
        config.name = "isolated-primary-core-spin".to_string();
        config.gravity.mesh_resolution = [128, 128, 64];
        // Whole-galaxy masses on 157 particles cause collisional encounters,
        // not a useful disk-equilibrium regression. Resolve each component
        // while retaining the physical duration and structure thresholds.
        config.galaxies[0].halo_particle_count = 4096;
        config.galaxies[0].disk_particle_count = 2048;
        config.galaxies[0].bulge_particle_count = 512;

        let initial_conditions = InitialConditions::generate(&config, 29).unwrap();
        let initial_spin = disk_angular_momentum_magnitude(&initial_conditions.particles);
        let initial_inner_radius = disk_quantile_radius(&initial_conditions.particles, 0.25);

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        let diagnostics = backend.advance(192).unwrap();
        assert!(diagnostics.sim_time_myr > 0.0);

        let particles = backend.download_particles().unwrap();
        let final_spin = disk_angular_momentum_magnitude(&particles);
        let final_inner_radius = disk_quantile_radius(&particles, 0.25);

        assert!(
            final_spin > initial_spin * 0.55,
            "disk lost too much angular momentum: initial={initial_spin:.3e}, final={final_spin:.3e}"
        );
        let inner_radius_ratio = final_inner_radius / initial_inner_radius.max(1.0e-6);
        assert!(
            (0.65..=1.45).contains(&inner_radius_ratio),
            "disk inner radius drifted too far: initial={initial_inner_radius:.3}, final={final_inner_radius:.3}, ratio={inner_radius_ratio:.3}"
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn self_gravity_moves_particles_without_analytic_galaxy_masses() {
        let _gpu_guard = lock_gpu();
        let config = self_gravity_only_config();
        let initial_conditions = InitialConditions {
            seed: 11,
            total_mass_msun: 2.0e8,
            particles: vec![
                Particle {
                    galaxy_index: 0,
                    component: ParticleComponent::Disk,
                    position_kpc: Vec3::new(-8.0, 0.0, 0.0),
                    velocity_kms: Vec3::ZERO,
                    mass_msun: 1.0e8,
                    softening_kpc: 0.2,
                    color_rgba: [1.0, 1.0, 1.0, 1.0],
                },
                Particle {
                    galaxy_index: 0,
                    component: ParticleComponent::Disk,
                    position_kpc: Vec3::new(8.0, 0.0, 0.0),
                    velocity_kms: Vec3::ZERO,
                    mass_msun: 1.0e8,
                    softening_kpc: 0.2,
                    color_rgba: [1.0, 1.0, 1.0, 1.0],
                },
                Particle {
                    galaxy_index: 0,
                    component: ParticleComponent::Smbh,
                    position_kpc: Vec3::new(0.0, 0.0, 0.0),
                    velocity_kms: Vec3::ZERO,
                    mass_msun: 0.0,
                    softening_kpc: 0.01,
                    color_rgba: [1.0, 1.0, 1.0, 1.0],
                },
            ],
        };

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        let Diagnostics { sim_time_myr, .. } = backend.advance(32).unwrap();
        assert!(sim_time_myr > 0.0);

        let particles = backend.download_particles().unwrap();
        let left = particles
            .iter()
            .find(|particle| {
                matches!(particle.component, ParticleComponent::Disk)
                    && particle.position_kpc.x < 0.0
            })
            .unwrap();
        let right = particles
            .iter()
            .find(|particle| {
                matches!(particle.component, ParticleComponent::Disk)
                    && particle.position_kpc.x > 0.0
            })
            .unwrap();

        let final_separation = (right.position_kpc - left.position_kpc).length();
        assert!(
            final_separation < 16.0,
            "self-gravity should pull the particles together, got separation {final_separation:.3}"
        );
    }

    #[derive(Clone, Copy, Debug)]
    struct GalaxyDiskMetrics {
        r50_kpc: f64,
        rms_height_kpc: f64,
        spin: f64,
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn major_merger_debug_stays_structurally_bound_over_first_4_myr() {
        let _gpu_guard = lock_gpu();
        let mut config = built_in_presets()
            .into_iter()
            .find(|preset| preset.id == "major-merger-debug")
            .unwrap()
            .config;
        for galaxy in &mut config.galaxies {
            galaxy.equilibrium_snapshot = None;
            // Stellar-structure regression: the gas disk's initial SPH
            // settling transient slightly thickens the stellar disk, which
            // is physics, not the regression this test guards against.
            galaxy.gas_particle_count = 0;
            galaxy.gas_mass_msun = 0.0;
        }
        let initial_conditions = InitialConditions::generate(&config, 42).unwrap();
        let initial_metrics = [
            galaxy_disk_metrics(&initial_conditions.particles, 0),
            galaxy_disk_metrics(&initial_conditions.particles, 1),
        ];

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        // Preserve this regression's historical four-Myr duration even when
        // the interactive preset's publication/base-step cadence changes.
        let steps = (4.0 / config.integration.base_timestep_myr).round() as u32;
        let diagnostics = backend.advance(steps).unwrap();
        assert!(diagnostics.sim_time_myr >= 4.0 - 1.0e-6);

        let particles = backend.download_particles().unwrap();
        for (galaxy_index, initial) in initial_metrics.iter().enumerate() {
            let final_metrics = galaxy_disk_metrics(&particles, galaxy_index as u32);
            let r50_ratio = final_metrics.r50_kpc / initial.r50_kpc.max(1.0e-6);
            let z_ratio = final_metrics.rms_height_kpc / initial.rms_height_kpc.max(1.0e-6);
            let spin_ratio = final_metrics.spin / initial.spin.max(1.0e-6);

            assert!(
                r50_ratio <= 1.03,
                "galaxy {galaxy_index} disk expanded too quickly over first 2 Myr: ratio={r50_ratio:.3}"
            );
            assert!(
                z_ratio <= 1.05,
                "galaxy {galaxy_index} disk thickened too quickly over first 2 Myr: ratio={z_ratio:.3}"
            );
            assert!(
                spin_ratio >= 0.995,
                "galaxy {galaxy_index} disk lost too much spin over first 2 Myr: ratio={spin_ratio:.6}"
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn rotating_uniform_sphere_still_contracts() {
        let _gpu_guard = lock_gpu();
        let config = built_in_presets()
            .into_iter()
            .find(|preset| preset.id == "uniform-sphere-collapse")
            .unwrap()
            .config;
        let initial_conditions = InitialConditions::generate(&config, 42).unwrap();
        let initial_r50 = non_smbh_quantile_radius(&initial_conditions.particles, 0.5);

        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        let diagnostics = backend.advance(40).unwrap();
        assert!(diagnostics.sim_time_myr >= 2.0 - 1.0e-6);

        let particles = backend.download_particles().unwrap();
        let final_r50 = non_smbh_quantile_radius(&particles, 0.5);
        assert!(
            final_r50 < initial_r50 * 0.98,
            "rotating sphere should still contract overall: initial_r50={initial_r50:.3}, final_r50={final_r50:.3}"
        );
    }

    fn mean_disk_radius(particles: &[sim_core::Particle]) -> f64 {
        let center = particles
            .iter()
            .find(|particle| matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| particle.position_kpc)
            .unwrap_or(Vec3::ZERO);

        let mut total = 0.0;
        let mut count = 0_u64;
        for particle in particles {
            if !matches!(particle.component, ParticleComponent::Disk) {
                continue;
            }
            total += (particle.position_kpc - center).length();
            count += 1;
        }

        total / count.max(1) as f64
    }

    fn disk_quantile_radius(particles: &[sim_core::Particle], quantile: f64) -> f64 {
        let center = particles
            .iter()
            .find(|particle| matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| particle.position_kpc)
            .unwrap_or(Vec3::ZERO);
        let mut radii: Vec<f64> = particles
            .iter()
            .filter(|particle| matches!(particle.component, ParticleComponent::Disk))
            .map(|particle| (particle.position_kpc - center).length())
            .collect();
        if radii.is_empty() {
            return 0.0;
        }
        radii.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let index = ((radii.len() - 1) as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
        radii[index]
    }

    fn non_smbh_quantile_radius(particles: &[sim_core::Particle], quantile: f64) -> f64 {
        let center = particles
            .iter()
            .find(|particle| matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| particle.position_kpc)
            .unwrap_or(Vec3::ZERO);
        let mut radii: Vec<f64> = particles
            .iter()
            .filter(|particle| !matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| (particle.position_kpc - center).length())
            .collect();
        if radii.is_empty() {
            return 0.0;
        }
        radii.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let index = ((radii.len() - 1) as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
        radii[index]
    }

    fn disk_angular_momentum_magnitude(particles: &[sim_core::Particle]) -> f64 {
        let center = particles
            .iter()
            .find(|particle| matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| particle.position_kpc)
            .unwrap_or(Vec3::ZERO);
        let bulk_velocity = particles
            .iter()
            .find(|particle| matches!(particle.component, ParticleComponent::Smbh))
            .map(|particle| particle.velocity_kms)
            .unwrap_or(Vec3::ZERO);
        particles
            .iter()
            .filter(|particle| matches!(particle.component, ParticleComponent::Disk))
            .fold(Vec3::ZERO, |accum, particle| {
                let radius = particle.position_kpc - center;
                let velocity = particle.velocity_kms - bulk_velocity;
                let angular_momentum = Vec3::new(
                    radius.y * velocity.z - radius.z * velocity.y,
                    radius.z * velocity.x - radius.x * velocity.z,
                    radius.x * velocity.y - radius.y * velocity.x,
                ) * particle.mass_msun;
                accum + angular_momentum
            })
            .length()
    }

    fn galaxy_disk_metrics(
        particles: &[sim_core::Particle],
        galaxy_index: u32,
    ) -> GalaxyDiskMetrics {
        let center = particles
            .iter()
            .find(|particle| {
                particle.galaxy_index == galaxy_index
                    && matches!(particle.component, ParticleComponent::Smbh)
            })
            .map(|particle| particle.position_kpc)
            .unwrap_or(Vec3::ZERO);
        let bulk_velocity = particles
            .iter()
            .find(|particle| {
                particle.galaxy_index == galaxy_index
                    && matches!(particle.component, ParticleComponent::Smbh)
            })
            .map(|particle| particle.velocity_kms)
            .unwrap_or(Vec3::ZERO);

        let disk_particles: Vec<_> = particles
            .iter()
            .filter(|particle| {
                particle.galaxy_index == galaxy_index
                    && matches!(particle.component, ParticleComponent::Disk)
            })
            .collect();
        let spin_vector = disk_particles.iter().fold(Vec3::ZERO, |accum, particle| {
            let radius = particle.position_kpc - center;
            let velocity = particle.velocity_kms - bulk_velocity;
            accum
                + Vec3::new(
                    radius.y * velocity.z - radius.z * velocity.y,
                    radius.z * velocity.x - radius.x * velocity.z,
                    radius.x * velocity.y - radius.y * velocity.x,
                ) * particle.mass_msun
        });
        let disk_normal = spin_vector.normalized();

        let mut cylindrical_radii: Vec<f64> = disk_particles
            .iter()
            .map(|particle| {
                let relative = particle.position_kpc - center;
                let height = relative.dot(disk_normal);
                let in_plane = relative - disk_normal * height;
                in_plane.length()
            })
            .collect();
        cylindrical_radii.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let rms_height_kpc = (disk_particles
            .iter()
            .map(|particle| {
                let relative = particle.position_kpc - center;
                let height = relative.dot(disk_normal);
                height * height
            })
            .sum::<f64>()
            / disk_particles.len().max(1) as f64)
            .sqrt();

        GalaxyDiskMetrics {
            r50_kpc: quantile_radius(&cylindrical_radii, 0.5),
            rms_height_kpc,
            spin: spin_vector.length(),
        }
    }

    fn quantile_radius(sorted_radii: &[f64], quantile: f64) -> f64 {
        if sorted_radii.is_empty() {
            return 0.0;
        }
        let index = ((sorted_radii.len() - 1) as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
        sorted_radii[index]
    }

    fn small_test_config() -> SimulationConfig {
        let mut config = built_in_presets()
            .into_iter()
            .find(|preset| preset.id == "minor-merger")
            .unwrap()
            .config;
        config.name = "gpu-backend-smoke".to_string();
        config.output_directory = format!("/tmp/galaxy-cuda-smoke-{}", Uuid::new_v4());
        config.snapshots.directory = config.output_directory.clone();
        config.preview.particle_budget = 64;
        config.gravity.mesh_resolution = [64, 64, 32];
        // Keep fixed-step regression horizons independent of preset cadence:
        // 256 steps = 51.2 Myr, 192 = 38.4 Myr, and 50 = 10 Myr.
        // Individual small-physics fixtures override this explicitly below.
        config.integration.base_timestep_myr = 0.2;
        for galaxy in &mut config.galaxies {
            galaxy.halo_particle_count = 96;
            galaxy.disk_particle_count = 48;
            galaxy.bulge_particle_count = 12;
            // The cloned preset carries a gas disk; the gravity smoke tests
            // must stay hydro-free so their thresholds keep meaning.
            galaxy.gas_particle_count = 0;
            galaxy.gas_mass_msun = 0.0;
            galaxy.equilibrium_snapshot = None;
        }
        config
    }

    fn gas_median_radius(particles: &[Particle]) -> f64 {
        let mut radii: Vec<f64> = particles
            .iter()
            .filter(|particle| matches!(particle.component, ParticleComponent::Gas))
            .map(|particle| particle.position_kpc.length())
            .collect();
        assert!(!radii.is_empty(), "no gas particles found");
        radii.sort_by(|a, b| a.partial_cmp(b).unwrap());
        radii[radii.len() / 2]
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn gas_disk_survives_sph_evolution() {
        let _gpu_guard = lock_gpu();
        let mut config = small_test_config();
        config.galaxies.truncate(1);
        config.name = "gas-sph-stability".to_string();
        {
            let galaxy = &mut config.galaxies[0];
            galaxy.halo_particle_count = 20_000;
            galaxy.disk_particle_count = 12_000;
            galaxy.bulge_particle_count = 2_000;
            galaxy.gas_mass_msun = 5.0e9;
            galaxy.gas_particle_count = 8_000;
        }

        let initial_conditions = InitialConditions::generate(&config, 11).unwrap();
        let initial_r50 = gas_median_radius(&initial_conditions.particles);
        let mut backend = GpuBackend::new(&config, &initial_conditions).unwrap();
        backend.advance(50).unwrap();

        let particles = backend.download_particles().unwrap();
        let mut max_speed = 0.0_f64;
        for particle in particles
            .iter()
            .filter(|particle| matches!(particle.component, ParticleComponent::Gas))
        {
            assert!(
                particle.position_kpc.length().is_finite()
                    && particle.velocity_kms.length().is_finite(),
                "SPH produced non-finite gas state"
            );
            max_speed = max_speed.max(particle.velocity_kms.length());
        }
        let final_r50 = gas_median_radius(&particles);
        let ratio = final_r50 / initial_r50;
        assert!(
            max_speed < 2000.0,
            "SPH launched gas to {max_speed:.0} km/s"
        );
        assert!(
            (0.4..=2.5).contains(&ratio),
            "gas r50 drifted: initial={initial_r50:.2} final={final_r50:.2} ratio={ratio:.3}"
        );
    }

    fn self_gravity_only_config() -> SimulationConfig {
        SimulationConfig {
            name: "self-gravity-only".to_string(),
            gravity: sim_core::GravityConfig {
                grav_const_kpc_kms2_per_msun: 4.300_91e-6,
                halo_softening_kpc: 0.2,
                disk_softening_kpc: 0.2,
                bulge_softening_kpc: 0.2,
                opening_angle: 0.55,
                mesh_resolution: [64, 64, 32],
            },
            relativity: RelativityConfig {
                enable_weak_field_mesh: true,
                enable_smbh_post_newtonian: true,
                observer_effects: ObserverEffectsConfig {
                    doppler_boosting: true,
                    gravitational_redshift: true,
                    weak_lensing: true,
                    time_delay: true,
                },
            },
            preview: PreviewConfig {
                particle_budget: 16,
                target_fps: 60,
            },
            snapshots: SnapshotConfig {
                directory: format!("/tmp/galaxy-self-gravity-{}", Uuid::new_v4()),
                cadence_steps: 120,
            },
            integration: TimeIntegrationConfig {
                base_timestep_myr: 0.05,
                max_substeps: 4,
                cfl_safety_factor: 0.35,
            },
            galaxies: vec![GalaxyConfig {
                label: "Test".to_string(),
                equilibrium_snapshot: None,
                initial_profile: GalaxyInitialProfile::AnalyticGalaxy,
                halo_mass_msun: 0.0,
                halo_scale_radius_kpc: 10.0,
                halo_particle_count: 0,
                disk_mass_msun: 0.0,
                disk_scale_radius_kpc: 2.0,
                disk_scale_height_kpc: 0.4,
                disk_particle_count: 0,
                bulge_mass_msun: 0.0,
                bulge_scale_radius_kpc: 1.0,
                bulge_particle_count: 0,
                gas_mass_msun: 0.0,
                gas_scale_radius_kpc: 0.0,
                gas_scale_height_kpc: 0.0,
                gas_particle_count: 0,
                smbh: SmbhConfig {
                    mass_msun: 0.0,
                    softening_kpc: 0.01,
                    substeps: 8,
                },
                position_kpc: [0.0, 0.0, 0.0],
                velocity_kms: [0.0, 0.0, 0.0],
                disk_tilt_deg: [0.0, 0.0, 0.0],
                color_rgba: [1.0, 1.0, 1.0, 1.0],
            }],
            initial_separation_kpc: 0.0,
            initial_relative_velocity_kms: 0.0,
            output_directory: format!("/tmp/galaxy-self-gravity-{}", Uuid::new_v4()),
            gas: sim_core::GasConfig::default(),
        }
    }
}
