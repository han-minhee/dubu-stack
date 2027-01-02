//! Diffusion transformer (DiT) integration primitives for native engine execution.
//!
//! Exposed under `dubu_models::models::diffusion` and `dubu::research::models::diffusion`
//! so the standalone `dubu` inference facade stays minimal.

#[cfg(feature = "model-dreamlite2")]
pub mod dreamlite2;
#[cfg(feature = "model-flux3")]
pub mod flux3_klein;
pub mod gpu_ops;
#[cfg(feature = "model-krea2")]
pub mod krea2_turbo;
#[cfg(feature = "model-magi2")]
pub mod magi2;
#[cfg(feature = "model-magi2")]
pub mod magi2_earvae;
#[cfg(feature = "model-magi2")]
pub mod magi2_pipeline;
#[cfg(feature = "model-magi2")]
pub mod magi2_turbovae;
#[cfg(feature = "model-minimax-h3")]
pub mod minimax_h3;
#[cfg(feature = "model-minimax-h3")]
pub mod minimax_h3_gpu;
#[cfg(feature = "model-minimax-h3")]
pub mod minimax_h3_ops;
#[cfg(feature = "model-minimax-h3")]
pub mod minimax_h3_vae;
pub mod ops;
pub mod radial_attn;
pub mod sol_attn2;
pub mod teacache;

pub use radial_attn::{
    RadialAttnConfig, RadialAttnMask, RadialAttnSparseMask, RadialBlockSchedule, RadialBlockSpan,
    plan_radial_block_schedule, radial_bidirectional_attention_cpu,
};
pub use sol_attn2::{
    DiffusionAttentionMode, SolAttn2Config, SolAttn2QuantMode, SolAttn2Stats,
    dispatch_bidirectional_attention_gpu, sol_attn2_attention_cpu,
};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Supported generative diffusion modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffusionModality {
    Image,
    Video,
    AudioVideo,
}

/// Latent tensor shape in `[batch, channels, frames, height, width]` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentShape {
    pub batch: usize,
    pub channels: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl LatentShape {
    /// Compute the latent shape from pixel dimensions and VAE downsample factors.
    pub fn from_pixel_dims(
        width: u32,
        height: u32,
        frames: u32,
        spatial_downsample: u32,
        temporal_downsample: u32,
        channels: usize,
    ) -> Result<Self> {
        ensure!(spatial_downsample > 0, "spatial_downsample must be > 0");
        ensure!(temporal_downsample > 0, "temporal_downsample must be > 0");
        ensure!(channels > 0, "channels must be > 0");
        ensure!(frames >= 1, "frames must be >= 1");
        ensure!(
            width > 0 && width.is_multiple_of(spatial_downsample),
            "width ({width}) must be a positive multiple of {spatial_downsample}"
        );
        ensure!(
            height > 0 && height.is_multiple_of(spatial_downsample),
            "height ({height}) must be a positive multiple of {spatial_downsample}"
        );
        let latent_frames = if frames == 1 {
            1
        } else {
            ((frames - 1) / temporal_downsample + 1) as usize
        };
        Ok(Self {
            batch: 1,
            channels,
            frames: latent_frames,
            height: (height / spatial_downsample) as usize,
            width: (width / spatial_downsample) as usize,
        })
    }

    /// Total number of scalar elements in the latent tensor.
    pub fn element_count(&self) -> Result<usize> {
        self.batch
            .checked_mul(self.channels)
            .and_then(|v| v.checked_mul(self.frames))
            .and_then(|v| v.checked_mul(self.height))
            .and_then(|v| v.checked_mul(self.width))
            .ok_or_else(|| anyhow::anyhow!("latent element count overflow"))
    }
}

/// Flow-matching / Rectified Flow noise schedule with optional time shift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RectifiedFlowSchedule {
    pub steps: usize,
    pub shift: f32,
}

impl RectifiedFlowSchedule {
    pub fn new(steps: usize, shift: f32) -> Result<Self> {
        ensure!(steps >= 1, "schedule steps must be >= 1");
        ensure!(
            shift.is_finite() && shift > 0.0,
            "schedule shift must be finite and > 0"
        );
        Ok(Self { steps, shift })
    }

    /// Returns `steps + 1` monotonically decreasing sigma values from `1.0` to `0.0`.
    pub fn sigmas(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.steps + 1);
        for i in 0..self.steps {
            let t = 1.0 - (i as f32 / self.steps as f32);
            let shifted = (self.shift * t) / (1.0 + (self.shift - 1.0) * t);
            out.push(shifted.clamp(0.0, 1.0));
        }
        out.push(0.0);
        out
    }

    /// Apply a single Euler update: `sample[i] += dt * velocity[i]`.
    pub fn euler_step(sample: &mut [f32], velocity: &[f32], dt: f32) -> Result<()> {
        ensure!(
            sample.len() == velocity.len(),
            "sample ({}) and velocity ({}) length mismatch",
            sample.len(),
            velocity.len()
        );
        for (s, v) in sample.iter_mut().zip(velocity.iter()) {
            *s += dt * v;
        }
        Ok(())
    }
}

/// Backend contract for predicting flow-matching velocity over packed latents.
pub trait DiffusionBackend {
    fn name(&self) -> &'static str;
    fn modality(&self) -> DiffusionModality;
    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>>;
}
