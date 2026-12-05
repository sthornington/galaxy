use crate::{LabConfig, config::MAX_PREVIEW_RECORDS};
use anyhow::{Result, ensure};

pub const HEADER_BYTES: usize = 128;
pub const RECORD_BYTES: usize = 32;

pub struct FrameMetadata<'a> {
    pub config: &'a LabConfig,
    pub sequence: u64,
    pub sampling_generation: u32,
    pub time_s: f64,
    pub completed_steps: u64,
    pub seconds_per_step: f64,
    pub budget: u32,
}

pub fn encode_frame(meta: &FrameMetadata<'_>, records: &[[f32; 8]]) -> Result<Vec<u8>> {
    ensure!(
        records.len() <= MAX_PREVIEW_RECORDS as usize,
        "preview exceeds record limit"
    );
    ensure!(
        (1..=MAX_PREVIEW_RECORDS).contains(&meta.budget) && records.len() <= meta.budget as usize,
        "preview exceeds requested sample budget"
    );
    ensure!(
        meta.time_s.is_finite()
            && meta.time_s >= 0.0
            && meta.seconds_per_step.is_finite()
            && meta.seconds_per_step >= 0.0,
        "non-finite frame clock/timing"
    );
    ensure!(
        records.iter().flatten().all(|x| x.is_finite()),
        "non-finite preview field"
    );
    let mut out = Vec::with_capacity(HEADER_BYTES + records.len() * RECORD_BYTES);
    out.extend_from_slice(b"NLM1");
    for value in [1, meta.config.module_id(), records.len() as u32] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&meta.sequence.to_le_bytes());
    out.extend_from_slice(&meta.time_s.to_le_bytes());
    out.extend_from_slice(&meta.config.dt_s().to_le_bytes());
    for bound in meta.config.bounds_m() {
        out.extend_from_slice(&(bound as f32).to_le_bytes());
    }
    out.extend_from_slice(&(RECORD_BYTES as u32).to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    let grid = match meta.config {
        LabConfig::Aero(c) => [c.nx, c.ny, c.nz, c.sample_stride(meta.budget)],
        LabConfig::Liquid(_) | LabConfig::LiquidFlip(_) => [0; 4],
    };
    for value in grid {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for field in [6, 7] {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for record in records {
            min = min.min(record[field]);
            max = max.max(record[field]);
        }
        if records.is_empty() {
            min = 0.0;
            max = 0.0;
        }
        out.extend_from_slice(&min.to_le_bytes());
        out.extend_from_slice(&max.to_le_bytes());
    }
    out.extend_from_slice(&meta.seconds_per_step.to_le_bytes());
    out.extend_from_slice(&meta.completed_steps.to_le_bytes());
    out.extend_from_slice(&meta.sampling_generation.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_BYTES);
    #[cfg(target_endian = "little")]
    out.extend_from_slice(bytemuck::cast_slice(records));
    #[cfg(target_endian = "big")]
    for record in records {
        for value in record {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}
