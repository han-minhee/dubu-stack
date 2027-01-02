//! Native CPU & CubeCL GPU implementation of the MAGI-2 audio-video MoE DiT.
//!
//! Matches upstream `SandAI-org/MAGI-2` (`inference/model/magi2.py`,
//! `inference/common/magi2_config.py`, and `inference/pipeline/pipeline.py`):
//! - 4-stream Manifold-Constrained Hyper-Connections (`mhc_attn`, `mhc_mlp`)
//!   with 20-iteration FP32 Sinkhorn-Knopp doubly stochastic projection.
//! - Grouped-query attention (`64` Q / `8` KV × `head_dim = 128`) with per-head
//!   QK RMSNorm, 4-axis multimodal Fourier RoPE, learned FP32 attention `sinks`
//!   (`sigmoid(lse - sinks)`), and sigmoid output gate `linear_g`.
//! - Dense SwiGLU7 MLP on `mm_layers = [0, 1, 38, 39]` and Multi-Head MoE
//!   (`16` heads × `256` experts, `top_k = 8`, `route_scale = 5.16`,
//!   `expert_bias`) + shared & per-modality experts on `moe_layers = [2..37]`.
//! - Clamped `swiglu7(gate, up) = gate_c * sigmoid(1.702 * gate_c) * (up_c + 1)`
//!   with `gate_c = min(gate, 7.0)` and `up_c = clamp(up, -7.0, 7.0)`.
//! - Dual-shift CFG-free rectified flow matching (`16` steps, `video_shift = 7.0`,
//!   `audio_shift = 3.0`) with clean first-frame hold for I2V.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, StTensorMeta, add_inplace_gpu,
    read_safetensors_header,
};
use crate::models::diffusion::{RadialAttnConfig, RadialBlockSchedule, plan_radial_block_schedule};
use dubu_kernels::kernels::{Device, GpuBuffer};

mod cpu;
mod gpu_kernels;
mod gpu_model;
mod hip_speed;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip_speed_src;
mod store;
#[cfg(test)]
mod tests;

pub use cpu::{
    ForwardContext, GroupedLinear, Magi2Model, apply_magi2_rope_cpu, attention_with_sinks_cpu,
    magi2_moe_cpu, magi2_rms_norm_cpu, sigmoid, sinkhorn_knopp_cpu, swiglu7_cpu, swiglu7_pair,
};
pub use gpu_kernels::{
    GpuGroupedLinear, GpuMagi2Attention, GpuMagi2DenseMlp, GpuMagi2Layer, GpuMagi2Mhc, GpuMagi2Mlp,
    GpuMagi2MoeLayer, magi2_swiglu7_gpu,
};
pub use gpu_model::GpuMagi2Model;
pub use hip_speed::{
    Magi2LinearMode, decode_fp8_e4m3_byte, encode_fp8_e4m3_rows, encode_w8_int8_rows,
    fp8_e4m3_to_f16_x256_bits,
};
pub use store::{
    Magi2AttentionWeights, Magi2CheckpointSchema, Magi2DenseMlpWeights, Magi2ExpertTier,
    Magi2LayerTierPlan, Magi2LayerWeights, Magi2MhcWeights, Magi2MlpWeights, Magi2MoeLayerWeights,
    Magi2WeightStore, Magi2Weights,
};

pub const MODALITY_VIDEO: u32 = 0;
pub const MODALITY_AUDIO: u32 = 1;
pub const MODALITY_TEXT: u32 = 2;
pub const NUM_MODALITIES: usize = 3;
pub const SINKHORN_ITERS: usize = 20;
pub const SINKHORN_EPS: f32 = 1e-12;
pub const MAGI2_NORM_EPS: f32 = 1e-6;
pub const SWIGLU7_CLAMP: f32 = 7.0;
pub const SWIGLU7_ALPHA: f32 = 1.702;
pub const AUDIO_SAMPLE_RATE: u32 = 44_100;
pub const AUDIO_HOP_SAMPLES: u32 = 1024;
pub(super) const MAX_PLANES_PER_CUBE: usize = 256;

/// Hyper-connection configuration (`num_stream` parallel residual streams).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2MhcConfig {
    #[serde(default = "default_num_stream")]
    pub num_stream: usize,
}

fn default_num_stream() -> usize {
    4
}

impl Default for Magi2MhcConfig {
    fn default() -> Self {
        Self { num_stream: 4 }
    }
}

/// Multi-Head MoE configuration matching upstream `MoEConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2MoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub num_heads: usize,
    pub moe_layers: Vec<usize>,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub modality_specific_expert_intermediate_size: usize,
    #[serde(default)]
    pub split_merge_intermediate_size: Option<usize>,
}

impl Default for Magi2MoeConfig {
    fn default() -> Self {
        Self {
            num_experts: 256,
            top_k: 8,
            route_scale: 5.16,
            num_heads: 16,
            moe_layers: (2..38).collect(),
            expert_intermediate_size: 2048,
            shared_expert_intermediate_size: 2048,
            modality_specific_expert_intermediate_size: 2048,
            split_merge_intermediate_size: Some(8192),
        }
    }
}

/// Token layout parameters matching upstream `DataProxyConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2DataProxyConfig {
    #[serde(default = "default_time_channel_dim")]
    pub time_channel_dim: usize,
    #[serde(default = "default_audio_latent_fps")]
    pub audio_latent_fps: f32,
    #[serde(default = "default_time_pos_fps")]
    pub time_pos_fps: f32,
}

fn default_time_channel_dim() -> usize {
    64
}
fn default_audio_latent_fps() -> f32 {
    AUDIO_SAMPLE_RATE as f32 / AUDIO_HOP_SAMPLES as f32
}
fn default_time_pos_fps() -> f32 {
    5.0
}

impl Default for Magi2DataProxyConfig {
    fn default() -> Self {
        Self {
            time_channel_dim: default_time_channel_dim(),
            audio_latent_fps: default_audio_latent_fps(),
            time_pos_fps: default_time_pos_fps(),
        }
    }
}

/// Evaluation and sampling defaults matching upstream `EvaluationConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2EvalConfig {
    #[serde(default = "default_vae_stride")]
    pub vae_stride: [u32; 3],
    #[serde(default = "default_z_dim")]
    pub z_dim: usize,
    #[serde(default = "default_inference_steps")]
    pub num_inference_steps: usize,
    #[serde(default = "default_video_shift")]
    pub shift: f32,
    #[serde(default = "default_audio_shift")]
    pub audio_shift: f32,
    #[serde(default)]
    pub data_proxy_config: Magi2DataProxyConfig,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_video_decoder")]
    pub video_decoder: String,
    #[serde(default = "default_true")]
    pub offload_text_encoder: bool,
}

fn default_vae_stride() -> [u32; 3] {
    [4, 16, 16]
}
fn default_z_dim() -> usize {
    48
}
fn default_inference_steps() -> usize {
    16
}
fn default_video_shift() -> f32 {
    7.0
}
fn default_audio_shift() -> f32 {
    3.0
}
fn default_seed() -> u64 {
    42
}
fn default_video_decoder() -> String {
    "turbo".to_owned()
}
fn default_true() -> bool {
    true
}

impl Default for Magi2EvalConfig {
    fn default() -> Self {
        Self {
            vae_stride: default_vae_stride(),
            z_dim: default_z_dim(),
            num_inference_steps: default_inference_steps(),
            shift: default_video_shift(),
            audio_shift: default_audio_shift(),
            data_proxy_config: Magi2DataProxyConfig::default(),
            seed: default_seed(),
            video_decoder: default_video_decoder(),
            offload_text_encoder: true,
        }
    }
}

impl Magi2EvalConfig {
    /// Build a radial-attention config for pixel video shapes using `vae_stride = [t, h, w]`.
    pub fn radial_attn_config_for_video(
        &self,
        pixel_frames: usize,
        pixel_height: usize,
        pixel_width: usize,
        block_size: usize,
    ) -> Result<RadialAttnConfig> {
        ensure!(pixel_frames > 0, "pixel_frames must be > 0");
        let temporal = (self.vae_stride[0] as usize).max(1);
        let spatial_h = (self.vae_stride[1] as usize).max(1);
        let spatial_w = (self.vae_stride[2] as usize).max(1);
        ensure!(
            pixel_height > 0 && pixel_height.is_multiple_of(spatial_h),
            "pixel_height ({pixel_height}) must be a positive multiple of vae stride {spatial_h}"
        );
        ensure!(
            pixel_width > 0 && pixel_width.is_multiple_of(spatial_w),
            "pixel_width ({pixel_width}) must be a positive multiple of vae stride {spatial_w}"
        );
        let latent_frames = if pixel_frames == 1 {
            1
        } else {
            (pixel_frames - 1) / temporal + 1
        };
        let latent_height = pixel_height / spatial_h;
        let latent_width = pixel_width / spatial_w;
        let frame_tokens = latent_height
            .checked_mul(latent_width)
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 latent frame token count overflow"))?;
        Ok(RadialAttnConfig::new(latent_frames, frame_tokens).with_block_size(block_size))
    }

    /// Plan exact radial block-skip metrics for pixel video shapes.
    pub fn plan_radial_block_schedule_for_video(
        &self,
        pixel_frames: usize,
        pixel_height: usize,
        pixel_width: usize,
        block_size: usize,
    ) -> Result<RadialBlockSchedule> {
        let config =
            self.radial_attn_config_for_video(pixel_frames, pixel_height, pixel_width, block_size)?;
        plan_radial_block_schedule(&config)
    }
}

/// Architectural configuration matching `sand-ai/MAGI-2/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub mm_layers: Vec<usize>,
    #[serde(default = "default_true")]
    pub use_multimodal_rope: bool,
    #[serde(default)]
    pub mhc_config: Magi2MhcConfig,
    #[serde(default)]
    pub moe_config: Magi2MoeConfig,
}

/// Combined config matching `SandAI-org/MAGI-2/configs/magi2.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2FullConfig {
    pub arch_config: Magi2Config,
    #[serde(default)]
    pub evaluation_config: Magi2EvalConfig,
}

impl Magi2Config {
    /// Production `sand-ai/MAGI-2` configuration (482B total / ~27B active per token).
    pub fn magi2_482b() -> Self {
        Self {
            num_layers: 40,
            hidden_size: 6144,
            head_dim: 128,
            num_heads_q: 64,
            num_heads_kv: 8,
            video_in_channels: 48,
            audio_in_channels: 64,
            text_in_channels: 5120,
            intermediate_size: 16384,
            mm_layers: vec![0, 1, 38, 39],
            use_multimodal_rope: true,
            mhc_config: Magi2MhcConfig { num_stream: 4 },
            moe_config: Magi2MoeConfig::default(),
        }
    }

    /// Compact synthetic configuration exercising dense `mm_layers`, 4-stream mHC,
    /// multi-head MoE (`2` heads × `4` experts, `top_k = 2`), GQA (`4` Q / `2` KV),
    /// learned `sinks`, and 4-axis multimodal RoPE.
    pub fn tiny_for_test() -> Self {
        Self {
            num_layers: 3,
            hidden_size: 32,
            head_dim: 16,
            num_heads_q: 4,
            num_heads_kv: 2,
            video_in_channels: 8,
            audio_in_channels: 10,
            text_in_channels: 12,
            intermediate_size: 48,
            mm_layers: vec![0, 2],
            use_multimodal_rope: true,
            mhc_config: Magi2MhcConfig { num_stream: 4 },
            moe_config: Magi2MoeConfig {
                num_experts: 4,
                top_k: 2,
                route_scale: 5.16,
                num_heads: 2,
                moe_layers: vec![1],
                expert_intermediate_size: 16,
                shared_expert_intermediate_size: 12,
                modality_specific_expert_intermediate_size: 12,
                split_merge_intermediate_size: Some(32),
            },
        }
    }

    /// Parse either flat `sand-ai/MAGI-2/config.json` or nested `configs/magi2.json`.
    pub fn from_json_str(json: &str) -> Result<(Self, Magi2EvalConfig)> {
        let val: serde_json::Value =
            serde_json::from_str(json).context("parse MAGI-2 config JSON")?;
        if val.get("arch_config").is_some() {
            let full: Magi2FullConfig =
                serde_json::from_value(val).context("parse nested Magi2FullConfig")?;
            full.arch_config.validate()?;
            Ok((full.arch_config, full.evaluation_config))
        } else {
            let arch: Self = serde_json::from_value(val).context("parse flat Magi2Config")?;
            arch.validate()?;
            Ok((arch, Magi2EvalConfig::default()))
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_layers > 0, "num_layers must be > 0");
        ensure!(self.hidden_size > 0, "hidden_size must be > 0");
        ensure!(self.head_dim > 0, "head_dim must be > 0");
        ensure!(
            self.head_dim.is_multiple_of(8) && self.head_dim <= 128,
            "head_dim ({}) must be a multiple of 8 and <= 128 for 4-axis FourierRoPE and attention kernel shared memory",
            self.head_dim
        );
        ensure!(self.num_heads_kv > 0, "num_heads_kv must be > 0");
        ensure!(
            self.num_heads_q.is_multiple_of(self.num_heads_kv),
            "num_heads_q ({}) must be divisible by num_heads_kv ({})",
            self.num_heads_q,
            self.num_heads_kv
        );
        ensure!(
            self.mhc_config.num_stream >= 1 && self.mhc_config.num_stream <= 8,
            "num_stream ({}) must be in 1..=8",
            self.mhc_config.num_stream
        );
        let mid = self.moe_mid_dim();
        ensure!(
            self.moe_config.num_heads > 0 && mid.is_multiple_of(self.moe_config.num_heads),
            "MoE mid dim ({mid}) must be divisible by moe num_heads ({})",
            self.moe_config.num_heads
        );
        ensure!(
            self.moe_config.top_k > 0 && self.moe_config.top_k <= self.moe_config.num_experts,
            "MoE top_k ({}) must be in 1..=num_experts ({})",
            self.moe_config.top_k,
            self.moe_config.num_experts
        );
        Ok(())
    }

    pub fn moe_mid_dim(&self) -> usize {
        self.moe_config
            .split_merge_intermediate_size
            .unwrap_or(self.hidden_size)
    }

    pub fn is_mm_layer(&self, layer_idx: usize) -> bool {
        self.mm_layers.contains(&layer_idx)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.moe_config.moe_layers.contains(&layer_idx)
    }

    pub fn wide_dim(&self) -> usize {
        self.hidden_size * self.mhc_config.num_stream
    }

    pub fn rope_dim(&self) -> usize {
        let num_bands = self.head_dim / 8;
        let axes = if self.use_multimodal_rope { 4 } else { 3 };
        axes * num_bands * 2
    }

    pub fn out_channels(&self) -> usize {
        self.video_in_channels.max(self.audio_in_channels)
    }

    /// Build a radial-attention config for latent video tokens
    /// (`frame_tokens = latent_height * latent_width`).
    pub fn radial_attn_config_for_latent_video(
        &self,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        block_size: usize,
    ) -> Result<RadialAttnConfig> {
        ensure!(latent_frames > 0, "latent_frames must be > 0");
        ensure!(latent_height > 0, "latent_height must be > 0");
        ensure!(latent_width > 0, "latent_width must be > 0");
        let frame_tokens = latent_height
            .checked_mul(latent_width)
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 frame token count overflow"))?;
        Ok(RadialAttnConfig::new(latent_frames, frame_tokens).with_block_size(block_size))
    }

    /// Plan exact radial block-skip metrics for latent video shapes.
    pub fn plan_radial_block_schedule_for_latent_video(
        &self,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        block_size: usize,
    ) -> Result<RadialBlockSchedule> {
        let config = self.radial_attn_config_for_latent_video(
            latent_frames,
            latent_height,
            latent_width,
            block_size,
        )?;
        plan_radial_block_schedule(&config)
    }
}

/// Dual-modality CFG-free shifted rectified flow schedule for MAGI-2.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Magi2Schedule {
    pub steps: usize,
    pub video_shift: f32,
    pub audio_shift: f32,
}

impl Default for Magi2Schedule {
    fn default() -> Self {
        Self {
            steps: 16,
            video_shift: 7.0,
            audio_shift: 3.0,
        }
    }
}

impl Magi2Schedule {
    pub fn new(steps: usize, video_shift: f32, audio_shift: f32) -> Result<Self> {
        ensure!(steps >= 1, "steps must be >= 1");
        ensure!(
            video_shift.is_finite() && video_shift > 0.0,
            "video_shift must be finite and > 0"
        );
        ensure!(
            audio_shift.is_finite() && audio_shift > 0.0,
            "audio_shift must be finite and > 0"
        );
        Ok(Self {
            steps,
            video_shift,
            audio_shift,
        })
    }

    fn shift_t(t: f32, shift: f32) -> f32 {
        (shift * t) / (1.0 + (shift - 1.0) * t)
    }

    /// Monotonically decreasing video timesteps `[1.0, ..., 0.0]` (`steps + 1` entries).
    pub fn video_sigmas(&self) -> Vec<f32> {
        self.shifted_sigmas(self.video_shift)
    }

    /// Monotonically decreasing audio timesteps `[1.0, ..., 0.0]` (`steps + 1` entries).
    pub fn audio_sigmas(&self) -> Vec<f32> {
        self.shifted_sigmas(self.audio_shift)
    }

    fn shifted_sigmas(&self, shift: f32) -> Vec<f32> {
        if self.steps == 0 || !shift.is_finite() || shift <= 0.0 {
            return vec![0.0];
        }
        let Some(cap) = self.steps.checked_add(1) else {
            return vec![0.0];
        };
        let mut out = Vec::with_capacity(cap);
        for i in 0..self.steps {
            let t = 1.0 - (i as f32 / self.steps as f32);
            out.push(Self::shift_t(t, shift).clamp(0.0, 1.0));
        }
        out.push(0.0);
        out
    }

    /// Upstream MAGI-2 Euler step: `x <- x - v * (t_i - t_{i+1})`.
    pub fn euler_step(
        sample: &mut [f32],
        velocity: &[f32],
        t_curr: f32,
        t_next: f32,
    ) -> Result<()> {
        ensure!(
            sample.len() == velocity.len(),
            "sample ({}) and velocity ({}) length mismatch",
            sample.len(),
            velocity.len()
        );
        let dt = t_curr - t_next;
        for (s, &v) in sample.iter_mut().zip(velocity.iter()) {
            *s -= v * dt;
        }
        Ok(())
    }

    /// Compute `(video_latents, audio_latents)` matching upstream `pipeline.latent_lengths`.
    pub fn latent_lengths(seconds: f32, fps: f32, temporal_stride: u32) -> Result<(usize, usize)> {
        ensure!(
            seconds.is_finite() && seconds > 0.0,
            "duration must be positive and finite"
        );
        ensure!(
            fps.is_finite() && fps > 0.0,
            "fps must be positive and finite"
        );
        ensure!(temporal_stride > 0, "temporal_stride must be > 0");
        let tail = if (fps - 25.0).abs() < 1e-4 {
            1.0f64
        } else {
            0.0f64
        };
        let fps64 = f64::from(fps);
        let raw_frames = f64::from(seconds) * fps64;
        ensure!(raw_frames.is_finite(), "duration * fps overflow");
        let snapped = if (raw_frames - raw_frames.round()).abs() <= 1e-6 {
            raw_frames.round()
        } else {
            raw_frames
        };
        let stride64 = f64::from(temporal_stride);
        let video_f = ((snapped - 1.0 - tail) / stride64).ceil() + 1.0;
        ensure!(
            video_f.is_finite() && video_f <= (usize::MAX as f64),
            "computed video latent length out of range"
        );
        let video = video_f.max(1.0) as usize;
        let clip_sec = (1.0 + stride64 * ((video - 1) as f64) + tail) / fps64;
        let audio_f = (clip_sec * (AUDIO_SAMPLE_RATE as f64) / (AUDIO_HOP_SAMPLES as f64)).ceil();
        ensure!(
            audio_f.is_finite() && audio_f <= (usize::MAX as f64),
            "computed audio latent length out of range"
        );
        let audio = audio_f.max(1.0) as usize;
        Ok((video, audio))
    }
}

/// Sinusoidal diffusion-time features `[dim]` written over the first channels of `hidden`.
pub fn sinusoidal_time_features(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    if half == 0 {
        return out;
    }
    let denom = half.max(1) as f32;
    for i in 0..half {
        let freq = (-10000.0f32.ln() * (i as f32) / denom).exp();
        let angle = t * 1000.0 * freq;
        let (s, c) = angle.sin_cos();
        out[i] = s;
        out[half + i] = c;
    }
    out
}

/// Compute exact upstream MAGI-2 `FourierRope` features (`[seq_len, rope_dim]`, `[sin | cos]`).
///
/// `coords` rows are:
/// - 3-axis (`multimodal = false`): `[t, h, w, T, H, W, ref_T, ref_H, ref_W]` (stride 9)
/// - 4-axis (`multimodal = true`): `[text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W]` (stride 10)
pub fn compute_fourier_rope(
    coords: &[f32],
    seq_len: usize,
    head_dim: usize,
    multimodal: bool,
) -> Result<Vec<f32>> {
    let stride = if multimodal { 10 } else { 9 };
    let expected_coords = seq_len
        .checked_mul(stride)
        .context("FourierRoPE coords size overflow")?;
    ensure!(
        coords.len() == expected_coords,
        "coords len ({}) != seq_len({seq_len}) * stride({stride})",
        coords.len()
    );
    ensure!(
        head_dim > 0 && head_dim.is_multiple_of(8) && head_dim <= 512,
        "head_dim ({head_dim}) must be a positive multiple of 8 and <= 512"
    );
    let num_bands = head_dim / 8;
    let num_axes = if multimodal { 4 } else { 3 };
    let half_rope = num_axes * num_bands;
    let rope_dim = half_rope * 2;
    let out_len = seq_len
        .checked_mul(rope_dim)
        .context("FourierRoPE output size overflow")?;
    let mut bands = vec![0.0f32; num_bands];
    for (i, b) in bands.iter_mut().enumerate() {
        *b = 1.0 / 10000.0f32.powf(i as f32 / num_bands as f32);
    }

    let mut out = vec![0.0f32; out_len];
    let first = usize::from(multimodal);
    for row in 0..seq_len {
        let c = &coords[row * stride..(row + 1) * stride];
        let mut pos = [0.0f32; 4];
        let mut p_off = 0usize;
        if multimodal {
            pos[0] = c[0];
            p_off = 1;
        }
        for ax in 0..3 {
            let thw = c[first + ax];
            let sz = c[first + 3 + ax];
            let rf = c[first + 6 + ax];
            let scale = if (rf - 1.0).abs() < 1e-6 && (sz - 1.0).abs() < 1e-6 {
                1.0
            } else {
                (rf - 1.0) / (sz - 1.0).max(1e-6)
            };
            let center = if ax == 0 { 0.0 } else { (sz - 1.0) * 0.5 };
            pos[p_off + ax] = (thw - center) * scale;
        }
        let dst = &mut out[row * rope_dim..(row + 1) * rope_dim];
        for (ax, &p) in pos.iter().enumerate().take(num_axes) {
            for (b, &band) in bands.iter().enumerate().take(num_bands) {
                let angle = p * band;
                let (s, co) = angle.sin_cos();
                let idx = ax * num_bands + b;
                dst[idx] = s;
                dst[half_rope + idx] = co;
            }
        }
    }
    Ok(out)
}
