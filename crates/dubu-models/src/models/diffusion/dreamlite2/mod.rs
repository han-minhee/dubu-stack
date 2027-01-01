//! Native CPU & CubeCL GPU hybrid Diffusion Transformer (DiT) engine and safetensors loader
//! for `ByteDance/DreamLite2` (`DreamLite2-base` and 4-step CFG-free `DreamLite2-mobile`).
//!
//! Verified against pinned `ByteDance/DreamLite2` (`603` tensors per transformer checkpoint,
//! `158` tensors in `TAEF2Wrapper` VAE):
//! - Hybrid U-shaped ConvNeXt + Linear/Full Attention DiT (~0.39B params)
//! - `in_channels = out_channels = 32`, `down_width = 384`, `down_blocks = up_blocks = 3`,
//!   `down_kernel_size = 7`, `down_ffn_ratio = 3`
//! - `16` transformer blocks (`hidden = 1152 = 36 * 32`), cross-attention (`16 * 72 = 1152`)
//!   to Qwen3.5 text embeddings (`caption_channels = 1024`), `mlp_ratio = 2.5` (`fc1 = 2880`)
//! - `full_attention_layers_before = 2`, `full_attention_layers_after = 2`, middle layers use
//!   `O(N)` RoPE linear attention (`ELU(x) + 1.0` feature map with unrotated denominator)
//! - 3D M-RoPE with `rope_axes_dim = [4, 6, 6]`, `rope_theta = 10000.0`, `ref_t_scale = 10`
//! - `TAEF2Wrapper` (`latent_channels = 32`, `scaling_factor = 1.137`, `shift_factor = 0.0`)

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::read_safetensors_header;
use crate::models::diffusion::{DiffusionBackend, DiffusionModality, LatentShape};

mod cpu;
mod gpu;
mod taef2;
#[cfg(test)]
mod tests;

pub use cpu::{
    DreamLite2BlockWeights, DreamLite2ConvNeXtWeights, DreamLite2HostModel, apply_cfg_2branch,
    apply_cfg_3branch, build_dreamlite2_3d_mrope_tables, dreamlite2_elu_linear_attention_cpu,
};
pub use gpu::DreamLite2GpuModel;
pub use taef2::{
    Taef2Config, Taef2HeaderReport, Taef2HostModel, Taef2ResBlock, inspect_taef2_safetensors,
};

/// Released variant of `ByteDance/DreamLite2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DreamLite2Variant {
    /// 20-step model using 2-branch T2I CFG and 3-branch image-editing CFG.
    Base,
    /// Distilled 4-step CFG-free model for on-device T2I and multi-reference editing.
    Mobile,
}

/// Architectural configuration for `DreamLite2Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DreamLite2Config {
    pub variant: DreamLite2Variant,
    pub in_channels: usize,
    pub out_channels: usize,
    pub down_width: usize,
    pub down_blocks: usize,
    pub up_blocks: usize,
    pub down_kernel_size: usize,
    pub down_ffn_ratio: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub num_cross_attention_heads: usize,
    pub cross_attention_head_dim: usize,
    pub caption_channels: usize,
    pub mlp_ratio: f32,
    pub full_attention_layers_before: usize,
    pub full_attention_layers_after: usize,
    pub rope_axes_dim: [usize; 3],
    pub rope_theta: f32,
    pub ref_t_scale: usize,
    pub time_embed_dim: usize,
    pub guidance_embeds: bool,
    pub norm_eps: f32,
    pub default_steps: usize,
    pub uses_cfg: bool,
    pub sample_size: usize,
}

impl DreamLite2Config {
    /// Production `DreamLite2-base` configuration (20 steps, CFG).
    pub fn dreamlite2_base() -> Self {
        Self {
            variant: DreamLite2Variant::Base,
            in_channels: 32,
            out_channels: 32,
            down_width: 384,
            down_blocks: 3,
            up_blocks: 3,
            down_kernel_size: 7,
            down_ffn_ratio: 3,
            num_layers: 16,
            num_attention_heads: 36,
            attention_head_dim: 32,
            num_cross_attention_heads: 16,
            cross_attention_head_dim: 72,
            caption_channels: 1024,
            mlp_ratio: 2.5,
            full_attention_layers_before: 2,
            full_attention_layers_after: 2,
            rope_axes_dim: [4, 6, 6],
            rope_theta: 10_000.0,
            ref_t_scale: 10,
            time_embed_dim: 256,
            guidance_embeds: false,
            norm_eps: 1e-6,
            default_steps: 20,
            uses_cfg: true,
            sample_size: 128,
        }
    }

    /// Production `DreamLite2-mobile` configuration (distilled 4 steps, CFG-free).
    pub fn dreamlite2_mobile() -> Self {
        let mut cfg = Self::dreamlite2_base();
        cfg.variant = DreamLite2Variant::Mobile;
        cfg.default_steps = 4;
        cfg.uses_cfg = false;
        cfg
    }

    /// Compact synthetic configuration for deterministic CPU-vs-GPU parity tests.
    pub fn tiny_for_test() -> Self {
        Self {
            variant: DreamLite2Variant::Mobile,
            in_channels: 4,
            out_channels: 4,
            down_width: 16,
            down_blocks: 1,
            up_blocks: 1,
            down_kernel_size: 3,
            down_ffn_ratio: 2,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            num_cross_attention_heads: 2,
            cross_attention_head_dim: 16,
            caption_channels: 16,
            mlp_ratio: 2.0,
            full_attention_layers_before: 1,
            full_attention_layers_after: 1,
            rope_axes_dim: [2, 3, 3],
            rope_theta: 10_000.0,
            ref_t_scale: 10,
            time_embed_dim: 16,
            guidance_embeds: false,
            norm_eps: 1e-6,
            default_steps: 4,
            uses_cfg: false,
            sample_size: 8,
        }
    }

    /// Transformer hidden dimension (`num_attention_heads * attention_head_dim`).
    pub fn hidden_size(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Cross-attention inner dimension (`num_cross_attention_heads * cross_attention_head_dim`).
    pub fn cross_attention_dim(&self) -> usize {
        self.num_cross_attention_heads * self.cross_attention_head_dim
    }

    /// FFN intermediate dimension (`round(hidden_size * mlp_ratio)`).
    pub fn mlp_hidden_size(&self) -> usize {
        ((self.hidden_size() as f32) * self.mlp_ratio).round() as usize
    }

    /// Parse `DreamLite2-*/transformer/config.json`.
    pub fn from_diffusers_config_json(json: &str, variant: DreamLite2Variant) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).context("parse DreamLite2 transformer config.json")?;
        let get_usize = |k: &str, def: usize| -> usize {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(def as u64) as usize
        };
        let get_f32 = |k: &str, def: f32| -> f32 {
            v.get(k)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(def as f64) as f32
        };
        let axes = v
            .get("rope_axes_dim")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                [
                    arr.first().and_then(serde_json::Value::as_u64).unwrap_or(4) as usize,
                    arr.get(1).and_then(serde_json::Value::as_u64).unwrap_or(6) as usize,
                    arr.get(2).and_then(serde_json::Value::as_u64).unwrap_or(6) as usize,
                ]
            })
            .unwrap_or([4, 6, 6]);
        let cfg = Self {
            variant,
            in_channels: get_usize("in_channels", 32),
            out_channels: get_usize("out_channels", 32),
            down_width: get_usize("down_width", 384),
            down_blocks: get_usize("down_blocks", 3),
            up_blocks: get_usize("up_blocks", 3),
            down_kernel_size: get_usize("down_kernel_size", 7),
            down_ffn_ratio: get_usize("down_ffn_ratio", 3),
            num_layers: get_usize("num_layers", 16),
            num_attention_heads: get_usize("num_attention_heads", 36),
            attention_head_dim: get_usize("attention_head_dim", 32),
            num_cross_attention_heads: get_usize("num_cross_attention_heads", 16),
            cross_attention_head_dim: get_usize("cross_attention_head_dim", 72),
            caption_channels: get_usize("caption_channels", 1024),
            mlp_ratio: get_f32("mlp_ratio", 2.5),
            full_attention_layers_before: get_usize("full_attention_layers_before", 2),
            full_attention_layers_after: get_usize("full_attention_layers_after", 2),
            rope_axes_dim: axes,
            rope_theta: get_f32("rope_theta", 10_000.0),
            ref_t_scale: get_usize("ref_t_scale", 10),
            time_embed_dim: 256,
            guidance_embeds: v
                .get("guidance_embeds")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            norm_eps: get_f32("norm_eps", 1e-6),
            default_steps: if matches!(variant, DreamLite2Variant::Mobile) {
                4
            } else {
                20
            },
            uses_cfg: matches!(variant, DreamLite2Variant::Base),
            sample_size: get_usize("sample_size", 128),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.in_channels > 0 && self.out_channels > 0,
            "channels must be > 0"
        );
        ensure!(self.down_width > 0, "down_width must be > 0");
        ensure!(
            self.attention_head_dim.is_multiple_of(2),
            "attention_head_dim must be even"
        );
        let axes_sum = self.rope_axes_dim[0] + self.rope_axes_dim[1] + self.rope_axes_dim[2];
        ensure!(
            axes_sum == self.attention_head_dim / 2,
            "rope_axes_dim sum ({axes_sum}) must equal attention_head_dim / 2 ({})",
            self.attention_head_dim / 2
        );
        ensure!(self.num_layers > 0, "num_layers must be > 0");
        Ok(())
    }
}

/// `FlowMatchEulerDiscreteScheduler` with exponential dynamic shifting matching DreamLite2.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DreamLite2Schedule {
    pub steps: usize,
    pub num_train_timesteps: usize,
    pub shift: f32,
    pub base_shift: f32,
    pub max_shift: f32,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub use_dynamic_shifting: bool,
}

impl DreamLite2Schedule {
    pub fn for_variant(variant: DreamLite2Variant, steps: Option<usize>) -> Result<Self> {
        let default_steps = match variant {
            DreamLite2Variant::Base => 20,
            DreamLite2Variant::Mobile => 4,
        };
        let steps = steps.unwrap_or(default_steps);
        ensure!(steps >= 1, "DreamLite2 schedule steps must be >= 1");
        Ok(Self {
            steps,
            num_train_timesteps: 1000,
            shift: 3.0,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256,
            max_image_seq_len: 4096,
            use_dynamic_shifting: true,
        })
    }

    /// Compute exponential dynamic `mu` shift for a token sequence length.
    pub fn calculate_shift(&self, image_seq_len: usize) -> f32 {
        let denom = (self
            .max_image_seq_len
            .saturating_sub(self.base_image_seq_len))
        .max(1) as f32;
        let m = (self.max_shift - self.base_shift) / denom;
        let b = self.base_shift - m * (self.base_image_seq_len as f32);
        (image_seq_len as f32) * m + b
    }

    /// Generate `steps + 1` monotonically decreasing sigmas ending in `0.0`.
    pub fn sigmas(&self, image_seq_len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.steps + 1);
        let mu = self.calculate_shift(image_seq_len);
        for i in 0..self.steps {
            let t = 1.0 - (i as f32 / self.steps as f32);
            let shifted = if self.use_dynamic_shifting {
                if t <= 0.0 {
                    0.0
                } else {
                    let e_mu = mu.exp();
                    e_mu / (e_mu + (1.0 / t - 1.0))
                }
            } else {
                (self.shift * t) / (1.0 + (self.shift - 1.0) * t)
            };
            out.push(shifted.clamp(0.0, 1.0));
        }
        out.push(0.0);
        out
    }

    pub fn euler_step(sample: &mut [f32], velocity: &[f32], dt: f32) -> Result<()> {
        crate::models::diffusion::RectifiedFlowSchedule::euler_step(sample, velocity, dt)
    }
}

/// Header-only validation report for a `DreamLite2` transformer safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DreamLite2HeaderReport {
    pub path: String,
    pub total_tensors: usize,
    pub down_blocks_l0: usize,
    pub down_blocks_l1: usize,
    pub up_blocks_l0: usize,
    pub up_blocks_l1: usize,
    pub full_attn_before: usize,
    pub full_attn_after: usize,
    pub linear_attn_blocks: usize,
    pub has_caption_projection: bool,
    pub has_time_embed: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a `DreamLite2` transformer safetensors header without reading payload bytes.
pub fn inspect_dreamlite2_safetensors(path: &Path) -> Result<DreamLite2HeaderReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut down0 = BTreeSet::new();
    let mut down1 = BTreeSet::new();
    let mut up0 = BTreeSet::new();
    let mut up1 = BTreeSet::new();
    let mut full_before = BTreeSet::new();
    let mut full_after = BTreeSet::new();
    let mut lin_blocks = BTreeSet::new();

    for (k, meta) in &tensors {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
        let parts: Vec<&str> = k.split('.').collect();
        if parts.len() >= 2
            && let Ok(idx) = parts[1].parse::<usize>()
        {
            match parts[0] {
                "dl2_down_blocks_L0" => {
                    down0.insert(idx);
                }
                "dl2_down_blocks_L1" => {
                    down1.insert(idx);
                }
                "dl2_up_blocks_L0" => {
                    up0.insert(idx);
                }
                "dl2_up_blocks_L1" => {
                    up1.insert(idx);
                }
                "full_attention_blocks_before" => {
                    full_before.insert(idx);
                }
                "full_attention_blocks_after" => {
                    full_after.insert(idx);
                }
                "transformer_blocks" => {
                    lin_blocks.insert(idx);
                }
                _ => {}
            }
        }
    }

    Ok(DreamLite2HeaderReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        down_blocks_l0: down0.len(),
        down_blocks_l1: down1.len(),
        up_blocks_l0: up0.len(),
        up_blocks_l1: up1.len(),
        full_attn_before: full_before.len(),
        full_attn_after: full_after.len(),
        linear_attn_blocks: lin_blocks.len(),
        has_caption_projection: tensors.contains_key("caption_projection.linear_1.weight")
            && tensors.contains_key("caption_projection.linear_2.weight"),
        has_time_embed: tensors.contains_key("time_embed.linear.weight")
            && tensors.contains_key("dl2_time_mlp.1.weight"),
        dtype_counts: dtypes,
    })
}

impl DiffusionBackend for DreamLite2HostModel {
    fn name(&self) -> &'static str {
        match self.config.variant {
            DreamLite2Variant::Base => "dreamlite2-base-cpu",
            DreamLite2Variant::Mobile => "dreamlite2-mobile-cpu",
        }
    }

    fn modality(&self) -> DiffusionModality {
        DiffusionModality::Image
    }

    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>> {
        let cap = self.config.caption_channels;
        ensure!(
            cap > 0 && conditioning.len().is_multiple_of(cap),
            "conditioning length ({}) must be a multiple of caption_channels ({cap})",
            conditioning.len()
        );
        self.forward(latent, shape.height, shape.width, sigma, conditioning, 0)
    }
}

impl DiffusionBackend for DreamLite2GpuModel {
    fn name(&self) -> &'static str {
        match self.config.variant {
            DreamLite2Variant::Base => "dreamlite2-base-gpu",
            DreamLite2Variant::Mobile => "dreamlite2-mobile-gpu",
        }
    }

    fn modality(&self) -> DiffusionModality {
        DiffusionModality::Image
    }

    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>> {
        let cap = self.config.caption_channels;
        ensure!(
            cap > 0 && conditioning.len().is_multiple_of(cap),
            "conditioning length ({}) must be a multiple of caption_channels ({cap})",
            conditioning.len()
        );
        self.forward_host(latent, shape.height, shape.width, sigma, conditioning, 0)
    }
}
