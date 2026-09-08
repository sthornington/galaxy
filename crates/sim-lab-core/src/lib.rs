pub mod config;
pub mod frame;
pub mod preset;

pub use config::{AeroConfig, FlipConfig, LabConfig, LiquidConfig};
pub use frame::{FrameMetadata, encode_frame};
pub use preset::{LabPreset, Resolution, catalog, geometry, limitations};
