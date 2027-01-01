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
const MAX_PLANES_PER_CUBE: usize = 256;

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

/// Checkpoint schema flavor detected from safetensors keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2CheckpointSchema {
    /// Release `sand-ai/MAGI-2` (`mhc_attn.{proj.weight,bias}`, `W_gate_up`, `router.weight`).
    Release,
    /// Preview `sand-ai/MAGI-2-preview` (`mhc_alpha_*`, `W_gate`/`W_up`, `moe_mlp.gate`).
    Preview,
}

/// Memory residency tier for MoE expert shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2ExpertTier {
    /// Resident in GPU / UMA memory.
    UmaResident,
    /// Pinned/paged in host RAM.
    HostPaged,
    /// Streamed on demand from local NVMe/SSD.
    SsdStreamed,
}

/// Placement plan for a single MoE layer's expert weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2LayerTierPlan {
    pub layer_idx: usize,
    pub tier: Magi2ExpertTier,
    pub estimated_bytes: u64,
}

/// Sharded safetensors weight store supporting `model.safetensors.index.json` inspection,
/// release vs preview schema detection, and UMA/host/SSD tiered expert placement.
#[derive(Debug, Clone)]
pub struct Magi2WeightStore {
    pub root: PathBuf,
    pub schema: Magi2CheckpointSchema,
    pub shard_files: Vec<String>,
    pub weight_map: BTreeMap<String, String>,
    pub layer_count: usize,
    pub moe_layers: Vec<usize>,
    header_cache: BTreeMap<String, (u64, BTreeMap<String, StTensorMeta>)>,
}

impl Magi2WeightStore {
    /// Inspect a checkpoint directory containing `model.safetensors.index.json`
    /// (or a single `model.safetensors`). Reads only JSON headers.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut weight_map = BTreeMap::new();
        let mut shard_set = BTreeSet::new();

        if index_path.is_file() {
            let raw = std::fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            let wm = val
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .context("missing weight_map in safetensors index")?;
            for (k, v) in wm {
                if let Some(shard) = v.as_str() {
                    weight_map.insert(k.clone(), shard.to_owned());
                    shard_set.insert(shard.to_owned());
                }
            }
        } else {
            let single = dir.join("model.safetensors");
            ensure!(
                single.is_file(),
                "neither model.safetensors.index.json nor model.safetensors found in {}",
                dir.display()
            );
            let (_, tensors) = read_safetensors_header(&single)?;
            for k in tensors.keys() {
                weight_map.insert(k.clone(), "model.safetensors".to_owned());
            }
            shard_set.insert("model.safetensors".to_owned());
        }

        let schema = if weight_map.keys().any(|k| k.contains("mhc_alpha_pre_attn")) {
            Magi2CheckpointSchema::Preview
        } else {
            Magi2CheckpointSchema::Release
        };

        let mut layers = BTreeSet::new();
        let mut moe_set = BTreeSet::new();
        for key in weight_map.keys() {
            if let Some(rest) = key.strip_prefix("block.layers.")
                && let Some((idx_s, tail)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                layers.insert(idx);
                if tail.contains("moe_mlp.") {
                    moe_set.insert(idx);
                }
            }
        }

        Ok(Self {
            root: dir.to_path_buf(),
            schema,
            shard_files: shard_set.into_iter().collect(),
            weight_map,
            layer_count: layers.len(),
            moe_layers: moe_set.into_iter().collect(),
            header_cache: BTreeMap::new(),
        })
    }

    pub fn shard_for(&self, tensor_name: &str) -> Option<&str> {
        self.weight_map.get(tensor_name).map(String::as_str)
    }

    /// Read and cache the header of the shard holding `tensor_name`.
    pub fn tensor_meta(&mut self, tensor_name: &str) -> Result<(PathBuf, u64, StTensorMeta)> {
        let shard = self
            .weight_map
            .get(tensor_name)
            .with_context(|| format!("missing tensor '{tensor_name}' in MAGI-2 weight map"))?
            .clone();
        let shard_path = self.root.join(&shard);
        if !self.header_cache.contains_key(&shard) {
            let parsed = read_safetensors_header(&shard_path)?;
            self.header_cache.insert(shard.clone(), parsed);
        }
        let (base, map) = self
            .header_cache
            .get(&shard)
            .with_context(|| format!("missing cached header for {shard}"))?;
        let meta = map
            .get(tensor_name)
            .with_context(|| format!("missing '{tensor_name}' inside shard {shard}"))?
            .clone();
        Ok((shard_path, *base, meta))
    }

    /// Compute a tiered residency plan for MoE layers across UMA, host RAM, and SSD.
    pub fn plan_expert_tiers(
        &self,
        uma_budget_bytes: u64,
        host_budget_bytes: u64,
        bytes_per_moe_layer: u64,
    ) -> Vec<Magi2LayerTierPlan> {
        let mut uma_used = 0u64;
        let mut host_used = 0u64;
        let mut plans = Vec::with_capacity(self.moe_layers.len());
        for &layer_idx in &self.moe_layers {
            let tier = if uma_used.saturating_add(bytes_per_moe_layer) <= uma_budget_bytes {
                uma_used = uma_used.saturating_add(bytes_per_moe_layer);
                Magi2ExpertTier::UmaResident
            } else if host_used.saturating_add(bytes_per_moe_layer) <= host_budget_bytes {
                host_used = host_used.saturating_add(bytes_per_moe_layer);
                Magi2ExpertTier::HostPaged
            } else {
                Magi2ExpertTier::SsdStreamed
            };
            plans.push(Magi2LayerTierPlan {
                layer_idx,
                tier,
                estimated_bytes: bytes_per_moe_layer,
            });
        }
        plans
    }

    /// Read a tensor's raw bytes from disk using its indexed shard offset.
    pub fn read_raw(&mut self, tensor_name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (path, base, meta) = self.tensor_meta(tensor_name)?;
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let raw = crate::models::diffusion::gpu_ops::read_st_raw_bytes(&mut f, base, &meta)?;
        Ok((meta, raw))
    }
}

// ---------------------------------------------------------------------------
// Core math (exact match to SandAI-org/MAGI-2/inference/model/magi2.py)
// ---------------------------------------------------------------------------

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn swiglu7_pair(gate: f32, linear: f32) -> f32 {
    let g = gate.min(SWIGLU7_CLAMP);
    let u = linear.clamp(-SWIGLU7_CLAMP, SWIGLU7_CLAMP);
    g * sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)
}

/// Apply `swiglu7` over `[rows, 2 * inner]` (`[gate | linear]`) -> `[rows, inner]`.
pub fn swiglu7_cpu(gate_up: &[f32], rows: usize, inner: usize) -> Result<Vec<f32>> {
    ensure!(gate_up.len() == rows * 2 * inner, "swiglu7 len mismatch");
    let mut out = vec![0.0f32; rows * inner];
    for r in 0..rows {
        let src = &gate_up[r * 2 * inner..(r + 1) * 2 * inner];
        let dst = &mut out[r * inner..(r + 1) * inner];
        for c in 0..inner {
            dst[c] = swiglu7_pair(src[c], src[inner + c]);
        }
    }
    Ok(out)
}

/// Modality-sorted sequence permutation matching upstream `ForwardContext`.
#[derive(Debug, Clone)]
pub struct ForwardContext {
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub sizes: [usize; NUM_MODALITIES],
    pub valid: usize,
}

impl ForwardContext {
    pub fn new(modality: &[u32], valid: usize) -> Result<Self> {
        let n = modality.len();
        ensure!(valid <= n, "valid ({valid}) > seq_len ({n})");
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by_key(|&i| modality[i]);
        let mut inv_perm = vec![0usize; n];
        for (sorted_pos, &orig_pos) in perm.iter().enumerate() {
            inv_perm[orig_pos] = sorted_pos;
        }
        let mut sizes = [0usize; NUM_MODALITIES];
        for &m in modality {
            ensure!((m as usize) < NUM_MODALITIES, "invalid modality id {m}");
            sizes[m as usize] += 1;
        }
        Ok(Self {
            perm,
            inv_perm,
            sizes,
            valid,
        })
    }
}

/// RMSNorm over last dimension `dim`. If `weight` is `Some`, supports either shared `[dim]`
/// or per-modality `[NUM_MODALITIES * dim]` applied via `sizes`.
pub fn magi2_rms_norm_cpu(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    sizes: &[usize; NUM_MODALITIES],
    eps: f32,
) -> Result<Vec<f32>> {
    ensure!(x.len() == rows * dim, "rms_norm input len mismatch");
    let mut out = vec![0.0f32; rows * dim];
    let per_mod = weight.is_some_and(|w| w.len() == NUM_MODALITIES * dim);
    if let Some(w) = weight {
        ensure!(
            w.len() == dim || per_mod,
            "rms_norm weight len ({}) must be {dim} or {}",
            w.len(),
            NUM_MODALITIES * dim
        );
    }

    let mut cur_mod = 0usize;
    let mut mod_end = sizes[0];
    for r in 0..rows {
        while per_mod && r >= mod_end && cur_mod + 1 < NUM_MODALITIES {
            cur_mod += 1;
            mod_end += sizes[cur_mod];
        }
        let src = &x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in src {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / dim as f32 + eps).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        match weight {
            None => {
                for c in 0..dim {
                    dst[c] = src[c] * inv_rms;
                }
            }
            Some(w) => {
                let w_off = if per_mod { cur_mod * dim } else { 0 };
                for c in 0..dim {
                    dst[c] = src[c] * inv_rms * w[w_off + c];
                }
            }
        }
    }
    Ok(out)
}

/// Bias-free grouped linear supporting `num_modality = 1` or `NUM_MODALITIES`.
#[derive(Debug, Clone)]
pub struct GroupedLinear {
    pub num_modality: usize,
    pub in_features: usize,
    pub out_features: usize,
    /// Row-major `[num_modality * out_features, in_features]`.
    pub weight: Vec<f32>,
}

impl GroupedLinear {
    pub fn new(
        num_modality: usize,
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
    ) -> Result<Self> {
        ensure!(
            weight.len() == num_modality * out_features * in_features,
            "GroupedLinear weight len mismatch"
        );
        Ok(Self {
            num_modality,
            in_features,
            out_features,
            weight,
        })
    }

    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) -> Result<Vec<f32>> {
        ensure!(
            x.len() == rows * self.in_features,
            "GroupedLinear x len mismatch"
        );
        let mut out = vec![0.0f32; rows * self.out_features];
        let k = self.in_features;
        let o = self.out_features;
        if self.num_modality == 1 {
            dubu_kernels::kernels::cpu_dense::linear(x, &self.weight, None, &mut out, o, k);
            return Ok(out);
        }
        ensure!(
            self.num_modality == NUM_MODALITIES,
            "unsupported num_modality"
        );
        let size_sum = sizes
            .iter()
            .try_fold(0usize, |acc, &cnt| acc.checked_add(cnt))
            .context("GroupedLinear modality size sum overflow")?;
        ensure!(
            size_sum == rows,
            "GroupedLinear modality sizes sum ({size_sum}) != rows ({rows})"
        );
        let mut row_start = 0usize;
        for (m, &cnt) in sizes.iter().enumerate() {
            let wm = &self.weight[m * o * k..(m + 1) * o * k];
            let end = row_start + cnt;
            dubu_kernels::kernels::cpu_dense::linear(
                &x[row_start * k..end * k],
                wm,
                None,
                &mut out[row_start * o..end * o],
                o,
                k,
            );
            row_start += cnt;
        }
        Ok(out)
    }
}

/// Apply MAGI-2 `[sin | cos]` RoPE to the first `rope_dim` features of `x [rows, heads, head_dim]`.
pub fn apply_magi2_rope_cpu(
    x: &mut [f32],
    rope: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
) -> Result<()> {
    let half = rope_dim / 2;
    ensure!(rope_dim <= head_dim && rope_dim.is_multiple_of(2));
    ensure!(x.len() == rows * heads * head_dim);
    ensure!(rope.len() == rows * rope_dim);
    for r in 0..rows {
        let sin = &rope[r * rope_dim..r * rope_dim + half];
        let cos = &rope[r * rope_dim + half..(r + 1) * rope_dim];
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for p in 0..half {
                let x1 = x[base + p];
                let x2 = x[base + half + p];
                let s = sin[p];
                let c = cos[p];
                x[base + p] = x1 * c - x2 * s;
                x[base + half + p] = x2 * c + x1 * s;
            }
        }
    }
    Ok(())
}

/// Exact CPU GQA attention with learned FP32 attention `sinks` (`sigmoid(lse - sinks)`).
/// Padding rows `>= valid` output exact zeros.
pub fn attention_with_sinks_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sinks: &[f32],
    seq_len: usize,
    valid: usize,
    num_heads_q: usize,
    num_heads_kv: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(valid <= seq_len, "valid ({valid}) > seq_len ({seq_len})");
    ensure!(
        num_heads_q > 0 && num_heads_kv > 0 && head_dim > 0,
        "attention head dimensions must be positive"
    );
    ensure!(
        num_heads_q.is_multiple_of(num_heads_kv),
        "num_heads_q ({num_heads_q}) must be divisible by num_heads_kv ({num_heads_kv})"
    );
    let q_dim = num_heads_q
        .checked_mul(head_dim)
        .context("attention q_dim overflow")?;
    let kv_dim = num_heads_kv
        .checked_mul(head_dim)
        .context("attention kv_dim overflow")?;
    let q_len = seq_len
        .checked_mul(q_dim)
        .context("attention q buffer overflow")?;
    let kv_len = seq_len
        .checked_mul(kv_dim)
        .context("attention kv buffer overflow")?;
    ensure!(q.len() == q_len);
    ensure!(k.len() == kv_len);
    ensure!(v.len() == kv_len);
    ensure!(sinks.len() == num_heads_q);
    let group = num_heads_q / num_heads_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; q_len];
    let mut acc = vec![0.0f32; head_dim];

    for qi in 0..valid {
        for (h, &sink) in sinks.iter().enumerate().take(num_heads_q) {
            let kvh = h / group;
            let q_base = (qi * num_heads_q + h) * head_dim;
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;
            acc.fill(0.0);
            for ki in 0..valid {
                let k_base = (ki * num_heads_kv + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let s = dot * scale;
                let m_new = m_run.max(s);
                let alpha = if m_run.is_finite() {
                    (m_run - m_new).exp()
                } else {
                    0.0
                };
                let p = (s - m_new).exp();
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * v[k_base + d];
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
            }
            let lse = m_run + l_run.max(1e-30).ln();
            let sink_gate = sigmoid(lse - sink);
            let factor = if l_run > 0.0 { sink_gate / l_run } else { 0.0 };
            for d in 0..head_dim {
                out[q_base + d] = acc[d] * factor;
            }
        }
    }
    Ok(out)
}

/// Checked Sinkhorn-Knopp doubly stochastic projection writing into `m`.
fn sinkhorn_knopp_into(logits: &[f32], m: &mut [f32], n: usize, iters: usize) -> Result<()> {
    let nn = n.checked_mul(n).context("sinkhorn matrix size overflow")?;
    ensure!(
        n > 0 && logits.len() == nn && m.len() == nn,
        "sinkhorn matrix size mismatch (n={n}, logits={}, out={})",
        logits.len(),
        m.len()
    );
    for r in 0..n {
        let row = &logits[r * n..(r + 1) * n];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for c in 0..n {
            let e = (row[c] - mx).exp();
            m[r * n + c] = e;
            s += e;
        }
        let inv = 1.0 / s.max(SINKHORN_EPS);
        for c in 0..n {
            m[r * n + c] = m[r * n + c] * inv + SINKHORN_EPS;
        }
    }
    for _ in 0..iters {
        // Column normalize (dim = -2)
        for c in 0..n {
            let mut s = 0.0f32;
            for r in 0..n {
                s += m[r * n + c];
            }
            let inv = 1.0 / (s + SINKHORN_EPS);
            for r in 0..n {
                m[r * n + c] *= inv;
            }
        }
        // Row normalize (dim = -1)
        for r in 0..n {
            let mut s = 0.0f32;
            for c in 0..n {
                s += m[r * n + c];
            }
            let inv = 1.0 / (s + SINKHORN_EPS);
            for c in 0..n {
                m[r * n + c] *= inv;
            }
        }
    }
    Ok(())
}

/// CPU Sinkhorn-Knopp doubly stochastic projection (`20` iterations, `softmax + 1e-12`).
pub fn sinkhorn_knopp_cpu(logits: &[f32], n: usize, iters: usize) -> Vec<f32> {
    let nn = n.checked_mul(n).expect("sinkhorn matrix size overflow");
    let mut m = vec![0.0f32; nn];
    sinkhorn_knopp_into(logits, &mut m, n, iters).expect("sinkhorn_knopp_cpu input mismatch");
    m
}

// ---------------------------------------------------------------------------
// Host weight structs & full CPU reference forward pass
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Magi2MhcWeights {
    pub num_stream: usize,
    pub proj: GroupedLinear,
    pub bias: Vec<f32>,
}

impl Magi2MhcWeights {
    pub fn pre(
        &self,
        streams: &[f32],
        rows: usize,
        c: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let n = self.num_stream;
        let width = n * c;
        let normed = magi2_rms_norm_cpu(streams, rows, width, None, sizes, MAGI2_NORM_EPS)?;
        let h_raw = self.proj.forward(&normed, rows, sizes)?;
        let h_dim = 2 * n + n * n;
        ensure!(
            self.bias.len() == h_dim,
            "mHC bias len mismatch ({} != {h_dim})",
            self.bias.len()
        );
        ensure!(
            h_raw.len() == rows.checked_mul(h_dim).context("mHC h_raw size overflow")?,
            "mHC h_raw len mismatch"
        );
        let mut h_post = vec![0.0f32; rows * n];
        let mut h_res = vec![0.0f32; rows * n * n];
        let mut mixed = vec![0.0f32; rows * c];
        let mut pre_s = vec![0.0f32; n];
        let mut res_logits = vec![0.0f32; n * n];
        let mut m = vec![0.0f32; n * n];

        for t in 0..rows {
            let row = &h_raw[t * h_dim..(t + 1) * h_dim];
            for i in 0..n {
                pre_s[i] = sigmoid(row[i] + self.bias[i]);
                h_post[t * n + i] = 2.0 * sigmoid(row[n + i] + self.bias[n + i]);
            }
            for i in 0..n * n {
                res_logits[i] = row[2 * n + i] + self.bias[2 * n + i];
            }
            sinkhorn_knopp_into(&res_logits, &mut m, n, SINKHORN_ITERS)?;
            h_res[t * n * n..(t + 1) * n * n].copy_from_slice(&m);
            for j in 0..c {
                let mut acc = 0.0f32;
                for i in 0..n {
                    acc += pre_s[i] * streams[(t * n + i) * c + j];
                }
                mixed[t * c + j] = acc;
            }
        }
        Ok((h_post, h_res, mixed))
    }

    pub fn post(
        streams: &[f32],
        branch_out: &[f32],
        h_post: &[f32],
        h_res: &[f32],
        rows: usize,
        n: usize,
        c: usize,
    ) -> Vec<f32> {
        let mut next = vec![0.0f32; rows * n * c];
        for t in 0..rows {
            let m = &h_res[t * n * n..(t + 1) * n * n];
            for i in 0..n {
                let hp = h_post[t * n + i];
                for j in 0..c {
                    let mut acc = hp * branch_out[t * c + j];
                    for k in 0..n {
                        acc += m[i * n + k] * streams[(t * n + k) * c + j];
                    }
                    next[(t * n + i) * c + j] = acc;
                }
            }
        }
        next
    }
}

#[derive(Debug, Clone)]
pub struct Magi2AttentionWeights {
    pub pre_norm: Vec<f32>,
    pub linear_g: GroupedLinear,
    pub linear_qkv: GroupedLinear,
    pub linear_proj: GroupedLinear,
    pub sinks: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Magi2DenseMlpWeights {
    pub pre_norm: Vec<f32>,
    pub gate_up_proj: GroupedLinear,
    pub down_proj: GroupedLinear,
}

#[derive(Debug, Clone)]
pub struct Magi2MoeLayerWeights {
    pub pre_norm: Vec<f32>,
    pub split_linear: GroupedLinear,
    pub merge_linear: GroupedLinear,
    /// `[num_heads * num_experts, d_head]`
    pub router_weight: Vec<f32>,
    /// `[num_heads * num_experts]`
    pub expert_bias: Vec<f32>,
    /// `[num_heads * num_experts, 2 * d_expert, d_head]` (gate rows then up rows).
    pub w_gate_up: Vec<f32>,
    /// `[num_heads * num_experts, d_head, d_expert]`
    pub w_down: Vec<f32>,
    pub shared_gate_up_proj: GroupedLinear,
    pub shared_down_proj: GroupedLinear,
    pub modality_gate_up_proj: GroupedLinear,
    pub modality_down_proj: GroupedLinear,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Magi2MlpWeights {
    Dense(Magi2DenseMlpWeights),
    Moe(Magi2MoeLayerWeights),
}

#[derive(Debug, Clone)]
pub struct Magi2LayerWeights {
    pub attention: Magi2AttentionWeights,
    pub mlp: Magi2MlpWeights,
    pub mhc_attn: Magi2MhcWeights,
    pub mhc_mlp: Magi2MhcWeights,
}

#[derive(Debug, Clone)]
pub struct Magi2Weights {
    pub video_embedder_w: Vec<f32>,
    pub video_embedder_b: Vec<f32>,
    pub audio_embedder_w: Vec<f32>,
    pub audio_embedder_b: Vec<f32>,
    pub text_embedder_w: Vec<f32>,
    pub text_embedder_b: Vec<f32>,
    pub final_linear_video: Vec<f32>,
    pub final_linear_audio: Vec<f32>,
    pub layers: Vec<Magi2LayerWeights>,
}

fn matvec_add_bias(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let wr = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b.map_or(0.0, |bv| bv[o]);
        for i in 0..in_dim {
            acc += x[i] * wr[i];
        }
        y[o] = acc;
    }
    y
}

/// CPU reference Multi-Head MoE forward (`x: [rows, mid_dim]`).
pub fn magi2_moe_cpu(
    x: &[f32],
    rows: usize,
    cfg: &Magi2Config,
    moe: &Magi2MoeLayerWeights,
) -> Result<Vec<f32>> {
    let mc = &cfg.moe_config;
    let mid = cfg.moe_mid_dim();
    let nh = mc.num_heads;
    let d_head = mid / nh;
    let ne = mc.num_experts;
    let top_k = mc.top_k;
    let d_exp = mc.expert_intermediate_size;
    let route_scale = mc.route_scale;
    ensure!(x.len() == rows * mid);

    let mut out = vec![0.0f32; rows * mid];
    for r in 0..rows {
        for h in 0..nh {
            let xh = &x[r * mid + h * d_head..r * mid + (h + 1) * d_head];
            let mut scores = vec![0.0f32; ne];
            let mut biased = vec![(0usize, 0.0f32); ne];
            for e in 0..ne {
                let r_off = (h * ne + e) * d_head;
                let rw = &moe.router_weight[r_off..r_off + d_head];
                let mut dot = 0.0f32;
                for j in 0..d_head {
                    dot += xh[j] * rw[j];
                }
                let s = sigmoid(dot);
                scores[e] = s;
                biased[e] = (e, s + moe.expert_bias[h * ne + e]);
            }
            biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut sum_s = 0.0f32;
            for &(e, _) in biased.iter().take(top_k) {
                sum_s += scores[e];
            }
            let norm = sum_s.max(SINKHORN_EPS);
            let dst = &mut out[r * mid + h * d_head..r * mid + (h + 1) * d_head];
            for &(e, _) in biased.iter().take(top_k) {
                let wt = (scores[e] / norm) * route_scale;
                let gu_off = (h * ne + e) * 2 * d_exp * d_head;
                let dn_off = (h * ne + e) * d_head * d_exp;
                let mut hid = vec![0.0f32; d_exp];
                for k in 0..d_exp {
                    let g_row = &moe.w_gate_up[gu_off + k * d_head..gu_off + (k + 1) * d_head];
                    let u_row = &moe.w_gate_up
                        [gu_off + (d_exp + k) * d_head..gu_off + (d_exp + k + 1) * d_head];
                    let mut dg = 0.0f32;
                    let mut du = 0.0f32;
                    for j in 0..d_head {
                        dg += xh[j] * g_row[j];
                        du += xh[j] * u_row[j];
                    }
                    hid[k] = swiglu7_pair(dg, du);
                }
                for j in 0..d_head {
                    let d_row = &moe.w_down[dn_off + j * d_exp..dn_off + (j + 1) * d_exp];
                    let mut acc = 0.0f32;
                    for k in 0..d_exp {
                        acc += hid[k] * d_row[k];
                    }
                    dst[j] += wt * acc;
                }
            }
        }
    }
    Ok(out)
}

/// Complete CPU reference MAGI-2 DiT model.
#[derive(Debug, Clone)]
pub struct Magi2Model {
    pub config: Magi2Config,
    pub weights: Magi2Weights,
}

impl Magi2Model {
    pub fn new(config: Magi2Config, weights: Magi2Weights) -> Result<Self> {
        config.validate()?;
        ensure!(
            weights.layers.len() == config.num_layers,
            "layer count mismatch"
        );
        Ok(Self { config, weights })
    }

    /// Generate a deterministic synthetic model for unit and CPU-vs-GPU parity tests.
    pub fn synthetic_for_test(config: Magi2Config, seed: u64) -> Result<Self> {
        config.validate()?;
        struct Rng(u64);
        impl Rng {
            fn f(&mut self, scale: f32) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((self.0 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
            }
            fn vec_r(&mut self, n: usize, scale: f32) -> Vec<f32> {
                (0..n).map(|_| self.f(scale)).collect()
            }
            fn vec_ones(&mut self, n: usize) -> Vec<f32> {
                (0..n).map(|_| 1.0 + self.f(0.1)).collect()
            }
        }
        let mut rng = Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));

        let c = config.hidden_size;
        let n = config.mhc_config.num_stream;
        let w = config.wide_dim();
        let d = config.head_dim;
        let q_sz = config.num_heads_q * d;
        let kv_sz = config.num_heads_kv * d;
        let h_dim = 2 * n + n * n;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let nm = if config.is_mm_layer(l) {
                NUM_MODALITIES
            } else {
                1
            };
            let attn = Magi2AttentionWeights {
                pre_norm: rng.vec_ones(nm * c),
                linear_g: GroupedLinear::new(
                    nm,
                    config.num_heads_q,
                    c,
                    rng.vec_r(nm * config.num_heads_q * c, 0.08),
                )?,
                linear_qkv: GroupedLinear::new(
                    nm,
                    q_sz + 2 * kv_sz,
                    c,
                    rng.vec_r(nm * (q_sz + 2 * kv_sz) * c, 0.08),
                )?,
                linear_proj: GroupedLinear::new(nm, c, q_sz, rng.vec_r(nm * c * q_sz, 0.08))?,
                sinks: rng.vec_r(config.num_heads_q, 0.5),
                q_norm: rng.vec_ones(nm * d),
                k_norm: rng.vec_ones(nm * d),
            };
            let mlp = if config.is_moe_layer(l) {
                let mc = &config.moe_config;
                let mid = config.moe_mid_dim();
                let d_head = mid / mc.num_heads;
                let le = mc.num_heads * mc.num_experts;
                Magi2MlpWeights::Moe(Magi2MoeLayerWeights {
                    pre_norm: rng.vec_ones(NUM_MODALITIES * c),
                    split_linear: GroupedLinear::new(1, mid, c, rng.vec_r(mid * c, 0.08))?,
                    merge_linear: GroupedLinear::new(1, c, mid, rng.vec_r(c * mid, 0.08))?,
                    router_weight: rng.vec_r(le * d_head, 0.15),
                    expert_bias: rng.vec_r(le, 0.1),
                    w_gate_up: rng.vec_r(le * 2 * mc.expert_intermediate_size * d_head, 0.08),
                    w_down: rng.vec_r(le * d_head * mc.expert_intermediate_size, 0.08),
                    shared_gate_up_proj: GroupedLinear::new(
                        1,
                        2 * mc.shared_expert_intermediate_size,
                        c,
                        rng.vec_r(2 * mc.shared_expert_intermediate_size * c, 0.08),
                    )?,
                    shared_down_proj: GroupedLinear::new(
                        1,
                        c,
                        mc.shared_expert_intermediate_size,
                        rng.vec_r(c * mc.shared_expert_intermediate_size, 0.08),
                    )?,
                    modality_gate_up_proj: GroupedLinear::new(
                        NUM_MODALITIES,
                        2 * mc.modality_specific_expert_intermediate_size,
                        c,
                        rng.vec_r(
                            NUM_MODALITIES * 2 * mc.modality_specific_expert_intermediate_size * c,
                            0.08,
                        ),
                    )?,
                    modality_down_proj: GroupedLinear::new(
                        NUM_MODALITIES,
                        c,
                        mc.modality_specific_expert_intermediate_size,
                        rng.vec_r(
                            NUM_MODALITIES * c * mc.modality_specific_expert_intermediate_size,
                            0.08,
                        ),
                    )?,
                })
            } else {
                Magi2MlpWeights::Dense(Magi2DenseMlpWeights {
                    pre_norm: rng.vec_ones(nm * c),
                    gate_up_proj: GroupedLinear::new(
                        nm,
                        2 * config.intermediate_size,
                        c,
                        rng.vec_r(nm * 2 * config.intermediate_size * c, 0.08),
                    )?,
                    down_proj: GroupedLinear::new(
                        nm,
                        c,
                        config.intermediate_size,
                        rng.vec_r(nm * c * config.intermediate_size, 0.08),
                    )?,
                })
            };
            let mhc_attn = Magi2MhcWeights {
                num_stream: n,
                proj: GroupedLinear::new(nm, h_dim, w, rng.vec_r(nm * h_dim * w, 0.05))?,
                bias: rng.vec_r(h_dim, 0.1),
            };
            let mhc_mlp = Magi2MhcWeights {
                num_stream: n,
                proj: GroupedLinear::new(nm, h_dim, w, rng.vec_r(nm * h_dim * w, 0.05))?,
                bias: rng.vec_r(h_dim, 0.1),
            };
            layers.push(Magi2LayerWeights {
                attention: attn,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
        }

        let weights = Magi2Weights {
            video_embedder_w: rng.vec_r(w * config.video_in_channels, 0.1),
            video_embedder_b: rng.vec_r(w, 0.02),
            audio_embedder_w: rng.vec_r(w * config.audio_in_channels, 0.1),
            audio_embedder_b: rng.vec_r(w, 0.02),
            text_embedder_w: rng.vec_r(w * config.text_in_channels, 0.1),
            text_embedder_b: rng.vec_r(w, 0.02),
            final_linear_video: rng.vec_r(config.video_in_channels * w, 0.1),
            final_linear_audio: rng.vec_r(config.audio_in_channels * w, 0.1),
            layers,
        };
        Self::new(config, weights)
    }

    /// Execute one denoising step on CPU. Returns `[seq_len, max(video_ch, audio_ch)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let seq_len = modality.len();
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let n = cfg.mhc_config.num_stream;
        let out_c = cfg.out_channels();
        let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();

        ensure!(latents.len() == seq_len * out_c, "latents len mismatch");
        ensure!(
            text.len() == text_rows * cfg.text_in_channels,
            "text len mismatch"
        );
        ensure!(
            time_channel_dim <= w && time_features.len() == seq_len * time_channel_dim,
            "time_features len mismatch"
        );

        let rope = compute_fourier_rope(coords, seq_len, cfg.head_dim, cfg.use_multimodal_rope)?;
        let rope_dim = cfg.rope_dim();

        // PreAdapter
        let mut hidden = vec![0.0f32; seq_len * w];
        let mut text_idx = 0usize;
        for r in 0..seq_len {
            let emb = match modality[r] {
                MODALITY_VIDEO => matvec_add_bias(
                    &latents[r * out_c..r * out_c + cfg.video_in_channels],
                    &self.weights.video_embedder_w,
                    Some(&self.weights.video_embedder_b),
                    w,
                    cfg.video_in_channels,
                ),
                MODALITY_AUDIO => matvec_add_bias(
                    &latents[r * out_c..r * out_c + cfg.audio_in_channels],
                    &self.weights.audio_embedder_w,
                    Some(&self.weights.audio_embedder_b),
                    w,
                    cfg.audio_in_channels,
                ),
                MODALITY_TEXT => {
                    let v = matvec_add_bias(
                        &text[text_idx * cfg.text_in_channels
                            ..(text_idx + 1) * cfg.text_in_channels],
                        &self.weights.text_embedder_w,
                        Some(&self.weights.text_embedder_b),
                        w,
                        cfg.text_in_channels,
                    );
                    text_idx += 1;
                    v
                }
                other => bail!("invalid modality {other}"),
            };
            hidden[r * w..(r + 1) * w].copy_from_slice(&emb);
            hidden[r * w..r * w + time_channel_dim]
                .copy_from_slice(&time_features[r * time_channel_dim..(r + 1) * time_channel_dim]);
        }

        // Permute into modality-sorted order
        let ctx = ForwardContext::new(modality, valid)?;
        let mut streams = vec![0.0f32; seq_len * w];
        for (sp, &op) in ctx.perm.iter().enumerate() {
            streams[sp * w..(sp + 1) * w].copy_from_slice(&hidden[op * w..(op + 1) * w]);
        }

        let nh_q = cfg.num_heads_q;
        let nh_kv = cfg.num_heads_kv;
        let hd = cfg.head_dim;
        let q_sz = nh_q * hd;
        let kv_sz = nh_kv * hd;
        let qkv_sz = q_sz + 2 * kv_sz;

        for layer in &self.weights.layers {
            // 1. Attention with mHC
            let (hp_a, hr_a, inp_a) = layer.mhc_attn.pre(&streams, seq_len, c, &ctx.sizes)?;
            let xn = magi2_rms_norm_cpu(
                &inp_a,
                seq_len,
                c,
                Some(&layer.attention.pre_norm),
                &ctx.sizes,
                MAGI2_NORM_EPS,
            )?;
            let g = layer.attention.linear_g.forward(&xn, seq_len, &ctx.sizes)?;
            let qkv = layer
                .attention
                .linear_qkv
                .forward(&xn, seq_len, &ctx.sizes)?;

            let mut q_mod = vec![0.0f32; seq_len * q_sz];
            let mut k_mod = vec![0.0f32; seq_len * kv_sz];
            let mut v_mod = vec![0.0f32; seq_len * kv_sz];
            for r in 0..seq_len {
                q_mod[r * q_sz..(r + 1) * q_sz]
                    .copy_from_slice(&qkv[r * qkv_sz..r * qkv_sz + q_sz]);
                k_mod[r * kv_sz..(r + 1) * kv_sz]
                    .copy_from_slice(&qkv[r * qkv_sz + q_sz..r * qkv_sz + q_sz + kv_sz]);
                v_mod[r * kv_sz..(r + 1) * kv_sz]
                    .copy_from_slice(&qkv[r * qkv_sz + q_sz + kv_sz..(r + 1) * qkv_sz]);
            }

            let head_sizes_q = [
                ctx.sizes[0] * nh_q,
                ctx.sizes[1] * nh_q,
                ctx.sizes[2] * nh_q,
            ];
            let head_sizes_kv = [
                ctx.sizes[0] * nh_kv,
                ctx.sizes[1] * nh_kv,
                ctx.sizes[2] * nh_kv,
            ];
            let q_normed = magi2_rms_norm_cpu(
                &q_mod,
                seq_len * nh_q,
                hd,
                Some(&layer.attention.q_norm),
                &head_sizes_q,
                MAGI2_NORM_EPS,
            )?;
            let k_normed = magi2_rms_norm_cpu(
                &k_mod,
                seq_len * nh_kv,
                hd,
                Some(&layer.attention.k_norm),
                &head_sizes_kv,
                MAGI2_NORM_EPS,
            )?;

            // Restore sequence order for RoPE + attention
            let mut q_seq = vec![0.0f32; seq_len * q_sz];
            let mut k_seq = vec![0.0f32; seq_len * kv_sz];
            let mut v_seq = vec![0.0f32; seq_len * kv_sz];
            for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
                q_seq[orig * q_sz..(orig + 1) * q_sz]
                    .copy_from_slice(&q_normed[sorted * q_sz..(sorted + 1) * q_sz]);
                k_seq[orig * kv_sz..(orig + 1) * kv_sz]
                    .copy_from_slice(&k_normed[sorted * kv_sz..(sorted + 1) * kv_sz]);
                v_seq[orig * kv_sz..(orig + 1) * kv_sz]
                    .copy_from_slice(&v_mod[sorted * kv_sz..(sorted + 1) * kv_sz]);
            }
            apply_magi2_rope_cpu(&mut q_seq, &rope, seq_len, nh_q, hd, rope_dim)?;
            apply_magi2_rope_cpu(&mut k_seq, &rope, seq_len, nh_kv, hd, rope_dim)?;

            let attn_seq = attention_with_sinks_cpu(
                &q_seq,
                &k_seq,
                &v_seq,
                &layer.attention.sinks,
                seq_len,
                ctx.valid,
                nh_q,
                nh_kv,
                hd,
            )?;

            // Back to modality order and apply sigmoid(g) output gate
            let mut gated = vec![0.0f32; seq_len * q_sz];
            for (sorted, &orig) in ctx.perm.iter().enumerate() {
                for h in 0..nh_q {
                    let gate = sigmoid(g[sorted * nh_q + h]);
                    for d in 0..hd {
                        gated[(sorted * nh_q + h) * hd + d] =
                            attn_seq[(orig * nh_q + h) * hd + d] * gate;
                    }
                }
            }
            let attn_out = layer
                .attention
                .linear_proj
                .forward(&gated, seq_len, &ctx.sizes)?;
            streams = Magi2MhcWeights::post(&streams, &attn_out, &hp_a, &hr_a, seq_len, n, c);

            // 2. MLP / Multi-Head MoE with mHC
            let (hp_m, hr_m, inp_m) = layer.mhc_mlp.pre(&streams, seq_len, c, &ctx.sizes)?;
            let mlp_out = match &layer.mlp {
                Magi2MlpWeights::Dense(dense) => {
                    let xm = magi2_rms_norm_cpu(
                        &inp_m,
                        seq_len,
                        c,
                        Some(&dense.pre_norm),
                        &ctx.sizes,
                        MAGI2_NORM_EPS,
                    )?;
                    let gu = dense.gate_up_proj.forward(&xm, seq_len, &ctx.sizes)?;
                    let act = swiglu7_cpu(&gu, seq_len, cfg.intermediate_size)?;
                    dense.down_proj.forward(&act, seq_len, &ctx.sizes)?
                }
                Magi2MlpWeights::Moe(moe) => {
                    let xm = magi2_rms_norm_cpu(
                        &inp_m,
                        seq_len,
                        c,
                        Some(&moe.pre_norm),
                        &ctx.sizes,
                        MAGI2_NORM_EPS,
                    )?;
                    let split = moe.split_linear.forward(&xm, seq_len, &ctx.sizes)?;
                    let moe_mid = magi2_moe_cpu(&split, seq_len, cfg, moe)?;
                    let routed = moe.merge_linear.forward(&moe_mid, seq_len, &ctx.sizes)?;

                    let sh_gu = moe.shared_gate_up_proj.forward(&xm, seq_len, &ctx.sizes)?;
                    let sh_act = swiglu7_cpu(
                        &sh_gu,
                        seq_len,
                        cfg.moe_config.shared_expert_intermediate_size,
                    )?;
                    let shared = moe.shared_down_proj.forward(&sh_act, seq_len, &ctx.sizes)?;

                    let sp_gu = moe
                        .modality_gate_up_proj
                        .forward(&xm, seq_len, &ctx.sizes)?;
                    let sp_act = swiglu7_cpu(
                        &sp_gu,
                        seq_len,
                        cfg.moe_config.modality_specific_expert_intermediate_size,
                    )?;
                    let specific = moe
                        .modality_down_proj
                        .forward(&sp_act, seq_len, &ctx.sizes)?;

                    let mut sum = vec![0.0f32; seq_len * c];
                    for i in 0..sum.len() {
                        sum[i] = routed[i] + shared[i] + specific[i];
                    }
                    sum
                }
            };
            streams = Magi2MhcWeights::post(&streams, &mlp_out, &hp_m, &hr_m, seq_len, n, c);
        }

        // Unpermute back to sequence order + PostAdapter
        let mut final_seq = vec![0.0f32; seq_len * w];
        for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
            final_seq[orig * w..(orig + 1) * w]
                .copy_from_slice(&streams[sorted * w..(sorted + 1) * w]);
        }
        let dummy_sizes = [seq_len, 0, 0];
        let normed_out =
            magi2_rms_norm_cpu(&final_seq, seq_len, w, None, &dummy_sizes, MAGI2_NORM_EPS)?;

        let mut out = vec![0.0f32; seq_len * out_c];
        for r in 0..seq_len {
            let xr = &normed_out[r * w..(r + 1) * w];
            match modality[r] {
                MODALITY_VIDEO => {
                    let y = matvec_add_bias(
                        xr,
                        &self.weights.final_linear_video,
                        None,
                        cfg.video_in_channels,
                        w,
                    );
                    out[r * out_c..r * out_c + cfg.video_in_channels].copy_from_slice(&y);
                }
                MODALITY_AUDIO => {
                    let y = matvec_add_bias(
                        xr,
                        &self.weights.final_linear_audio,
                        None,
                        cfg.audio_in_channels,
                        w,
                    );
                    out[r * out_c..r * out_c + cfg.audio_in_channels].copy_from_slice(&y);
                }
                _ => {}
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// CubeCL GPU kernels & GpuMagi2Model
// ---------------------------------------------------------------------------

fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

fn norm_cube_dim(dev: &Device, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

#[cube(launch_unchecked)]
#[allow(clippy::manual_clamp)]
fn magi2_swiglu7_kernel(gate_up: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let row = idx / d;
        let col = idx % d;
        let base = row * 2usize * d;
        let g = f32::min(gate_up[base + col], 7.0f32);
        let u_raw = gate_up[base + d + col];
        let u = f32::min(f32::max(u_raw, -7.0f32), 7.0f32);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-1.702f32 * g));
        out[idx] = g * sig * (u + 1.0f32);
    }
}

pub fn magi2_swiglu7_gpu(
    dev: &Device,
    gate_up: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    inner: usize,
) {
    let total = rows * inner;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        magi2_swiglu7_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            gate_up.as_arg(),
            out.as_arg(),
            total as u32,
            inner as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn magi2_rms_norm_kernel(
    x: &[f32],
    weight: &[f32],
    row_mod: &[u32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] use_weight: bool,
    #[comptime] per_mod: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;

    let mut local_sq = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        let v = x[row_off + c];
        local_sq += v * v;
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sq);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();
    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sq = 0.0f32;
    for p in 0..n_planes {
        total_sq += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_sq / f32::cast_from(cols) + eps);
    let mut w_off = 0usize;
    if per_mod {
        w_off = (row_mod[row] as usize) * cols_u;
    }
    let mut c2 = tid;
    while c2 < cols_u {
        let mut val = x[row_off + c2] * inv_rms;
        if use_weight {
            val *= weight[w_off + c2];
        }
        out[row_off + c2] = val;
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn magi2_mhc_sinkhorn_mix_kernel(
    streams: &[f32],
    h_raw: &[f32],
    bias: &[f32],
    h_post: &mut [f32],
    h_res: &mut [f32],
    mixed: &mut [f32],
    n_stream: u32,
    hidden: u32,
    iters: u32,
) {
    let t = CUBE_POS_X as usize;
    let n = n_stream as usize;
    let c = hidden as usize;
    let h_dim = 2usize * n + n * n;
    let h_off = t * h_dim;

    // Cache pre-mix sigmoid gates in shared memory so the channel loop avoids
    // recomputing n*C exponentials per token.
    let mut pre_s = Shared::<[f32]>::new_slice(8usize);

    if UNIT_POS_X == 0u32 {
        for i in 0..n {
            let pre_l = h_raw[h_off + i] + bias[i];
            pre_s[i] = 1.0f32 / (1.0f32 + f32::exp(-pre_l));
            let post_l = h_raw[h_off + n + i] + bias[n + i];
            h_post[t * n + i] = 2.0f32 / (1.0f32 + f32::exp(-post_l));
        }

        // Fixed max 8x8 Sinkhorn-Knopp workspace in local array
        let mut m = Array::<f32>::new(64usize);
        for r in 0..n {
            let mut mx = f32::new(-1.0e30);
            for col in 0..n {
                let v = h_raw[h_off + 2usize * n + r * n + col] + bias[2usize * n + r * n + col];
                mx = f32::max(mx, v);
            }
            let mut s = f32::new(0.0);
            for col in 0..n {
                let v = h_raw[h_off + 2usize * n + r * n + col] + bias[2usize * n + r * n + col];
                let e = f32::exp(v - mx);
                m[r * n + col] = e;
                s += e;
            }
            let inv = 1.0f32 / f32::max(s, 1.0e-12f32);
            for col in 0..n {
                m[r * n + col] = m[r * n + col] * inv + 1.0e-12f32;
            }
        }
        for _ in 0..(iters as usize) {
            for col in 0..n {
                let mut s = f32::new(0.0);
                for r in 0..n {
                    s += m[r * n + col];
                }
                let inv = 1.0f32 / (s + 1.0e-12f32);
                for r in 0..n {
                    m[r * n + col] *= inv;
                }
            }
            for r in 0..n {
                let mut s = f32::new(0.0);
                for col in 0..n {
                    s += m[r * n + col];
                }
                let inv = 1.0f32 / (s + 1.0e-12f32);
                for col in 0..n {
                    m[r * n + col] *= inv;
                }
            }
        }
        for idx in 0..(n * n) {
            h_res[t * n * n + idx] = m[idx];
        }
    }
    sync_cube();

    let mut j = UNIT_POS_X as usize;
    while j < c {
        let mut acc = f32::new(0.0);
        for i in 0..n {
            acc += pre_s[i] * streams[(t * n + i) * c + j];
        }
        mixed[t * c + j] = acc;
        j += CUBE_DIM_X as usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn magi2_mhc_post_kernel(
    streams: &[f32],
    branch_out: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    next_streams: &mut [f32],
    total: u32,
    n_stream: u32,
    hidden: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let n = n_stream as usize;
        let c = hidden as usize;
        let j = idx % c;
        let ti = idx / c;
        let t = ti / n;
        let i = ti % n;
        let mut acc = h_post[t * n + i] * branch_out[t * c + j];
        for k in 0..n {
            acc += h_res[(t * n + i) * n + k] * streams[(t * n + k) * c + j];
        }
        next_streams[idx] = acc;
    }
}

#[cube(launch_unchecked)]
fn magi2_rope_kernel(
    tensor: &mut [f32],
    rope: &[f32],
    total_pairs: u32,
    heads: u32,
    head_dim: u32,
    rope_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let rd = rope_dim as usize;
        let half = rd / 2usize;
        let nh = heads as usize;
        let hd = head_dim as usize;
        let p = idx % half;
        let r = idx / half;
        let s = rope[r * rd + p];
        let c = rope[r * rd + half + p];
        let r_base = r * nh * hd;
        for h in 0..nh {
            let base = r_base + h * hd;
            let x1 = tensor[base + p];
            let x2 = tensor[base + half + p];
            tensor[base + p] = x1 * c - x2 * s;
            tensor[base + half + p] = x2 * c + x1 * s;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn magi2_attention_with_sinks_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    seq_len: u32,
    valid: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    scale: f32,
) {
    let qi = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let nh = num_heads_q as usize;
    let hd = head_dim as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    if qi < (seq_len as usize) && h < nh {
        let q_base = (qi * nh + h) * hd;
        if qi >= (valid as usize) {
            let mut d = tid;
            while d < hd {
                out[q_base + d] = 0.0f32;
                d += cdim;
            }
        } else {
            let nkv = num_heads_kv as usize;
            let group = nh / nkv;
            let kvh = h / group;

            // Single-pass online softmax with cooperative dot product across CUBE_DIM_X.
            // Keeps exact parity for head_dim <= 128 on both CPU (cdim=1) and GPU (cdim<=128).
            let mut q_s = Shared::<[f32]>::new_slice(128usize);
            let mut acc_s = Shared::<[f32]>::new_slice(128usize);
            let mut partial_s = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
            let mut dot_s = Shared::<[f32]>::new_slice(1usize);

            let mut d_init = tid;
            while d_init < hd {
                q_s[d_init] = q[q_base + d_init];
                acc_s[d_init] = 0.0f32;
                d_init += cdim;
            }
            sync_cube();

            let n_planes = (cdim / (PLANE_DIM as usize)).max(1usize);
            let mut m_max = f32::new(-1.0e30);
            let mut l_sum = f32::new(0.0);

            for ki in 0..(valid as usize) {
                let k_base = (ki * nkv + kvh) * hd;
                let mut local_dot = f32::new(0.0);
                let mut c = tid;
                while c < hd {
                    local_dot += q_s[c] * k[k_base + c];
                    c += cdim;
                }
                let p_dot = plane_sum(local_dot);
                if UNIT_POS_PLANE == 0u32 {
                    partial_s[PLANE_POS as usize] = p_dot;
                }
                sync_cube();
                if tid == 0usize {
                    let mut sum_d = f32::new(0.0);
                    for p_i in 0..n_planes {
                        sum_d += partial_s[p_i];
                    }
                    dot_s[0] = sum_d;
                }
                sync_cube();

                let s = dot_s[0] * scale;
                let m_new = select(ki == 0usize || s > m_max, s, m_max);
                let alpha = select(ki == 0usize, 0.0f32, f32::exp(m_max - m_new));
                let wt = f32::exp(s - m_new);
                l_sum = l_sum * alpha + wt;
                m_max = m_new;

                let mut d = tid;
                while d < hd {
                    acc_s[d] = acc_s[d] * alpha + wt * v[k_base + d];
                    d += cdim;
                }
            }

            let lse = m_max + f32::ln(f32::max(l_sum, 1.0e-30f32));
            let sink_gate = 1.0f32 / (1.0f32 + f32::exp(-(lse - sinks[h])));
            let factor = select(l_sum > 0.0f32, sink_gate / l_sum, 0.0f32);

            let mut d_out = tid;
            while d_out < hd {
                out[q_base + d_out] = acc_s[d_out] * factor;
                d_out += cdim;
            }
        }
    }
}

#[cube(launch_unchecked)]
fn magi2_gate_and_permute_kernel(
    attn_seq: &[f32],
    g_mod: &[f32],
    perm: &[u32],
    out_mod: &mut [f32],
    total: u32,
    num_heads_q: u32,
    head_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let nh = num_heads_q as usize;
        let hd = head_dim as usize;
        let q_sz = nh * hd;
        let sorted = idx / q_sz;
        let rem = idx % q_sz;
        let h = rem / hd;
        let d = rem % hd;
        let orig = perm[sorted] as usize;
        let gate = 1.0f32 / (1.0f32 + f32::exp(-g_mod[sorted * nh + h]));
        out_mod[idx] = attn_seq[(orig * nh + h) * hd + d] * gate;
    }
}

#[cube(launch_unchecked)]
fn magi2_split_qkv_kernel(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    seq_len: u32,
    q_sz: u32,
    kv_sz: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let qs = q_sz as usize;
    let kvs = kv_sz as usize;
    let total = (seq_len as usize) * (qs + 2usize * kvs);
    if idx < total {
        let qkv_sz = qs + 2usize * kvs;
        let r = idx / qkv_sz;
        let col = idx % qkv_sz;
        let val = qkv[idx];
        if col < qs {
            q[r * qs + col] = val;
        } else if col < qs + kvs {
            k[r * kvs + (col - qs)] = val;
        } else {
            v[r * kvs + (col - qs - kvs)] = val;
        }
    }
}

#[cube(launch_unchecked)]
fn magi2_permute_rows_kernel(src: &[f32], perm: &[u32], dst: &mut [f32], total: u32, row_dim: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let rd = row_dim as usize;
        let out_row = idx / rd;
        let col = idx % rd;
        let in_row = perm[out_row] as usize;
        dst[idx] = src[in_row * rd + col];
    }
}

/// GPU-resident MAGI-2 linear wrapper that handles shared (`num_modality == 1`)
/// and per-modality (`num_modality == 3`) projections via `GpuLinear`.
pub struct GpuGroupedLinear {
    pub mats: Vec<GpuLinear>,
    pub out_features: usize,
    pub in_features: usize,
}

impl GpuGroupedLinear {
    pub fn from_host(dev: &Device, g: &GroupedLinear, fmt: GpuWeightFormat) -> Result<Self> {
        let mut mats = Vec::with_capacity(g.num_modality);
        let chunk = g.out_features * g.in_features;
        for m in 0..g.num_modality {
            mats.push(GpuLinear::from_f32(
                dev,
                g.out_features,
                g.in_features,
                &g.weight[m * chunk..(m + 1) * chunk],
                None,
                fmt,
            )?);
        }
        Ok(Self {
            mats,
            out_features: g.out_features,
            in_features: g.in_features,
        })
    }

    pub fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) {
        self.forward_with_npu(dev, x, out, scratch, rows, sizes, None);
    }

    /// Unified GPU||NPU variant of [`Self::forward`] routing eligible dense projections through
    /// [`crate::models::npu_bridge::try_diffusion_gpu_linear_npu`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_npu(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) {
        if self.mats.len() == 1 {
            if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                dev,
                npu,
                &self.mats[0],
                x,
                out,
                &scratch.partial,
                rows,
            ) {
                self.mats[0].forward(dev, x, out, scratch, rows);
            }
            return;
        }
        let mut row_off = 0usize;
        for (m, &cnt) in sizes.iter().enumerate() {
            if cnt > 0 {
                let x_off = row_off * self.in_features;
                let x_len = cnt * self.in_features;
                let o_off = row_off * self.out_features;
                let o_len = cnt * self.out_features;
                // Ensure storage-buffer bind offsets satisfy wgpu/Vulkan/DX12/Metal alignment (256 B).
                let x_aligned = (x_off * 4).is_multiple_of(256);
                let o_aligned = (o_off * 4).is_multiple_of(256);
                let x_tmp = if x_aligned {
                    None
                } else {
                    let t = dev.empty_f32(x_len);
                    crate::models::arch::copy_slice(dev, x, &t, x_off, 0, x_len);
                    Some(t)
                };
                let o_tmp = if o_aligned {
                    None
                } else {
                    Some(dev.empty_f32(o_len))
                };
                let x_slice_opt = x_aligned.then(|| x.slice_elems(x_off, x_len));
                let o_slice_opt = o_aligned.then(|| out.slice_elems(o_off, o_len));
                let x_s = x_tmp
                    .as_ref()
                    .or(x_slice_opt.as_ref())
                    .expect("x buffer slice");
                let o_s = o_tmp
                    .as_ref()
                    .or(o_slice_opt.as_ref())
                    .expect("o buffer slice");
                self.mats[m].forward(dev, x_s, o_s, scratch, cnt);
                if let Some(t) = o_tmp {
                    crate::models::arch::copy_slice(dev, &t, out, 0, o_off, o_len);
                }
            }
            row_off += cnt;
        }
    }
}

pub struct GpuMagi2Mhc {
    pub num_stream: usize,
    pub proj: GpuGroupedLinear,
    pub bias: GpuBuffer,
}

pub struct GpuMagi2Attention {
    pub pre_norm: GpuBuffer,
    pub pre_norm_per_mod: bool,
    pub linear_g: GpuGroupedLinear,
    pub linear_qkv: GpuGroupedLinear,
    pub linear_proj: GpuGroupedLinear,
    pub sinks: GpuBuffer,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub qk_norm_per_mod: bool,
}

pub struct GpuMagi2DenseMlp {
    pub pre_norm: GpuBuffer,
    pub pre_norm_per_mod: bool,
    pub gate_up_proj: GpuGroupedLinear,
    pub down_proj: GpuGroupedLinear,
}

pub struct GpuMagi2MoeLayer {
    pub pre_norm: GpuBuffer,
    pub split_linear: GpuGroupedLinear,
    pub merge_linear: GpuGroupedLinear,
    pub router_weight: GpuBuffer,
    pub expert_bias: GpuBuffer,
    pub w_gate_up: GpuBuffer,
    pub w_down: GpuBuffer,
    pub shared_gate_up_proj: GpuGroupedLinear,
    pub shared_down_proj: GpuGroupedLinear,
    pub modality_gate_up_proj: GpuGroupedLinear,
    pub modality_down_proj: GpuGroupedLinear,
}

#[allow(clippy::large_enum_variant)]
pub enum GpuMagi2Mlp {
    Dense(GpuMagi2DenseMlp),
    Moe(GpuMagi2MoeLayer),
}

pub struct GpuMagi2Layer {
    pub attention: GpuMagi2Attention,
    pub mlp: GpuMagi2Mlp,
    pub mhc_attn: GpuMagi2Mhc,
    pub mhc_mlp: GpuMagi2Mhc,
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_clamp)]
fn magi2_moe_forward_kernel(
    x: &[f32],
    router_w: &[f32],
    expert_bias: &[f32],
    w_gate_up: &[f32],
    w_down: &[f32],
    out: &mut [f32],
    rows: u32,
    num_heads: u32,
    num_experts: u32,
    top_k: u32,
    d_head: u32,
    d_exp: u32,
    route_scale: f32,
) {
    let r = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    if r >= (rows as usize) || h >= (num_heads as usize) {
        return;
    }
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = num_heads as usize;
    let ne = num_experts as usize;
    let tk = top_k as usize;
    let dh = d_head as usize;
    let de = d_exp as usize;
    let mid = nh * dh;
    let x_base = r * mid + h * dh;

    // Cooperative Wave32 routing + parallel expert gate/up/down.
    // Works identically when CUBE_DIM_X == 1 (CubeCL CPU backend) or 32 (HIP Wave32).
    let mut top_ids = Shared::<[u32]>::new_slice(16usize);
    let mut top_scores = Shared::<[f32]>::new_slice(16usize);
    let mut top_biased = Shared::<[f32]>::new_slice(16usize);
    let mut hid = Shared::<[f32]>::new_slice(64usize);
    let mut norm_sh = Shared::<[f32]>::new_slice(1usize);

    if tid == 0usize {
        for k in 0..tk {
            top_ids[k] = 0u32;
            top_scores[k] = 0.0f32;
            top_biased[k] = f32::new(-1.0e30);
        }
    }
    let mut j_z = tid;
    while j_z < dh {
        out[x_base + j_z] = 0.0f32;
        j_z += cdim;
    }
    sync_cube();

    for e in 0..ne {
        let r_off = (h * ne + e) * dh;
        let mut partial = 0.0f32;
        let mut j = tid;
        while j < dh {
            partial += x[x_base + j] * router_w[r_off + j];
            j += cdim;
        }
        let dot = plane_sum(partial);
        if tid == 0usize {
            let s = 1.0f32 / (1.0f32 + f32::exp(-dot));
            let b = s + expert_bias[h * ne + e];
            let mut pos = tk;
            for k in 0..tk {
                if b > top_biased[k] {
                    pos = k;
                    break;
                }
            }
            if pos < tk {
                let mut m = tk - 1usize;
                while m > pos {
                    top_ids[m] = top_ids[m - 1usize];
                    top_scores[m] = top_scores[m - 1usize];
                    top_biased[m] = top_biased[m - 1usize];
                    m -= 1usize;
                }
                top_ids[pos] = e as u32;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    sync_cube();
    if tid == 0usize {
        let mut sum_s = 0.0f32;
        for k in 0..tk {
            sum_s += top_scores[k];
        }
        norm_sh[0] = f32::max(sum_s, 1.0e-12f32);
    }
    sync_cube();
    let norm = norm_sh[0];

    for k_sel in 0..tk {
        let e = top_ids[k_sel] as usize;
        let wt = (top_scores[k_sel] / norm) * route_scale;
        let gu_off = (h * ne + e) * 2usize * de * dh;
        let dn_off = (h * ne + e) * dh * de;
        let mut k = tid;
        while k < de {
            let mut dg = 0.0f32;
            let mut du = 0.0f32;
            for j in 0..dh {
                let xv = x[x_base + j];
                dg += xv * w_gate_up[gu_off + k * dh + j];
                du += xv * w_gate_up[gu_off + (de + k) * dh + j];
            }
            let gc = f32::min(dg, 7.0f32);
            let uc = f32::min(f32::max(du, -7.0f32), 7.0f32);
            hid[k] = gc * (1.0f32 / (1.0f32 + f32::exp(-1.702f32 * gc))) * (uc + 1.0f32);
            k += cdim;
        }
        sync_cube();
        let mut j = tid;
        while j < dh {
            let mut acc = 0.0f32;
            for kk in 0..de {
                acc += hid[kk] * w_down[dn_off + j * de + kk];
            }
            out[x_base + j] += wt * acc;
            j += cdim;
        }
        sync_cube();
    }
}

// ---------------------------------------------------------------------------
// MAGI-2 Speed-Quant Linear Modes: FP8 E4M3FN (sc*256 bit-exact) & W8A8 INT8
// ---------------------------------------------------------------------------

/// Speed/memory precision tier for MAGI-2 DiT linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2LinearMode {
    F32,
    Fp8E4M3,
    W8A8Int8,
}

/// Bit-exact FP8 E4M3FN byte -> FP32 value (`NaN` bytes `0x7F`/`0xFF` map to `0.0`).
#[inline]
pub fn decode_fp8_e4m3_byte(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    let mag = if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

/// Bit-exact 2-op FP8 E4M3FN -> `2^-8 * FP16` bit pattern (`sc * 256.0` in epilogue).
#[inline]
pub fn fp8_e4m3_to_f16_x256_bits(b: u8) -> u16 {
    if (b & 0x7F) == 0x7F {
        return 0;
    }
    (((b as u16) & 0x80) << 8) | (((b as u16) & 0x7F) << 7)
}

#[inline]
fn encode_fp8_e4m3_byte(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = if val < 0.0 { 0x80u8 } else { 0x00u8 };
    let a = val.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=126u8 {
        let e = (decode_fp8_e4m3_byte(code) - a).abs();
        if e < best_err {
            best_err = e;
            best_code = code;
        }
    }
    sign | best_code
}

/// Per-row quantize `[rows, cols]` FP32 weights into packed FP8 E4M3FN (`u8` × 4 per `u32`).
pub fn encode_fp8_e4m3_rows(w: &[f32], rows: usize, cols: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(w.len() == rows * cols, "fp8 weight len mismatch");
    ensure!(cols.is_multiple_of(4), "fp8 cols must be divisible by 4");
    let words_per_row = cols / 4;
    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for (wi, d) in dst.iter_mut().enumerate() {
            let b0 = encode_fp8_e4m3_byte(row[wi * 4] * inv) as u32;
            let b1 = encode_fp8_e4m3_byte(row[wi * 4 + 1] * inv) as u32;
            let b2 = encode_fp8_e4m3_byte(row[wi * 4 + 2] * inv) as u32;
            let b3 = encode_fp8_e4m3_byte(row[wi * 4 + 3] * inv) as u32;
            *d = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    Ok((packed, scales))
}

/// Per-row quantize `[rows, cols]` FP32 weights into packed signed INT8 (`i8` × 4 per `u32`).
pub fn encode_w8_int8_rows(w: &[f32], rows: usize, cols: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(w.len() == rows * cols, "int8 weight len mismatch");
    ensure!(cols.is_multiple_of(4), "int8 cols must be divisible by 4");
    let words_per_row = cols / 4;
    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for (wi, d) in dst.iter_mut().enumerate() {
            let q0 = (row[wi * 4] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q1 = (row[wi * 4 + 1] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q2 = (row[wi * 4 + 2] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q3 = (row[wi * 4 + 3] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            *d = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    Ok((packed, scales))
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(dead_code)]
mod magi2_speed_hip {
    use std::ffi::{CString, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    use anyhow::{Result, ensure};
    use cubecl::hip::compute::HipServer;
    use cubecl::server::ServerError;

    use dubu_kernels::kernels::hiprtc::ffi::{HipApi, HipDevicePtr, HipFunction, HipModule};
    use dubu_kernels::kernels::{Device, GpuBuffer};

    const HIP_SUCCESS: c_int = 0;

    const KERNEL_BODY: &str = r#"
// MAGI-2 RDNA HIPRTC speed-quant GEMMs & MoE kernels:
// 1. FP8 E4M3FN -> 2^-8 * FP16 bit-exact 2-op decode (sc * 256.0f epilogue), 128x128x64 WMMA.
// 2. Pure-i32 W8A8 INT8 128x128x64 WMMA (LDK=80, 20 KiB LDS -> 3 WGs/CU on gfx1151).
// 3. Wave32-cooperative Multi-Head MoE FP8 E4M3 (sc*256) and W8A8 INT8 (i32 acc).

static __device__ __forceinline__ float decode_fp8_byte_x256_f32(uint8_t b) {
    const uint16_t raw = static_cast<uint16_t>(b);
    const uint16_t bits = ((raw & 0x80u) << 8) | ((raw & 0x7Fu) << 7);
    return f16_bits_to_f32(((raw & 0x7Fu) == 0x7Fu) ? 0u : bits);
}

static __device__ __forceinline__ uint4 decode_fp8_u2_to_f16_u4(uint2 packed) {
    uint16_t h[8];
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t raw = static_cast<uint16_t>(bytes[i]);
        const uint16_t bits = ((raw & 0x80u) << 8) | ((raw & 0x7Fu) << 7);
        h[i] = ((raw & 0x7Fu) == 0x7Fu) ? 0u : bits;
    }
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

extern "C" __global__ void __launch_bounds__(256)
magi2_cvt_f32_to_f16_vec4(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = src[idx];
    _Float16 h[4] = {
        static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z), static_cast<_Float16>(v.w),
    };
    dst[idx] = *reinterpret_cast<const uint2*>(h);
}

extern "C" __global__ void __launch_bounds__(256)
magi2_fp8_gemm_128x128_bk64(
    const _Float16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ w_scale,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint2 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint2*>(W_fp8 + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint2(0, 0);
    };

    uint4 ra0, ra1, ra2, ra3;
    uint2 rb0, rb1, rb2, rb3;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = decode_fp8_u2_to_f16_u4(rb0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = decode_fp8_u2_to_f16_u4(rb1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = decode_fp8_u2_to_f16_u4(rb2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = decode_fp8_u2_to_f16_u4(rb3);
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
            const float sc256 = w_scale[n] * 256.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * sc256;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
magi2_quant_x_i8_row(
    const float* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ x_scale,
    int rows,
    int cols)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = blockIdx.x * 8 + wave;
    if (row >= rows) return;

    const int cols4 = cols >> 2;
    const float4* xv = reinterpret_cast<const float4*>(X + static_cast<int64_t>(row) * cols);
    uint32_t* qv = reinterpret_cast<uint32_t*>(Q + static_cast<int64_t>(row) * cols);

    float max_a = 0.0f;
    for (int c = lane; c < cols4; c += 32) {
        const float4 v = xv[c];
        max_a = fmaxf(max_a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_a = fmaxf(max_a, __shfl_xor(max_a, off, 32));
    }
    const float scale = (max_a > 0.0f) ? (max_a / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;
    if (lane == 0) x_scale[row] = scale;

    for (int c = lane; c < cols4; c += 32) {
        const float4 v = xv[c];
        int8_t q[4] = {
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.x * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.y * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.z * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.w * inv)))),
        };
        uint32_t w;
        __builtin_memcpy(&w, q, 4);
        qv[c] = w;
    }
}

extern "C" __global__ void __launch_bounds__(256)
magi2_w8_gemm_128x128_bk64(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using frag_t = typename WmmaI8Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = 80, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 2;  // 0..63
    const int sq = tid & 3;   // 0..3 (16 i8 = 16 B uint4)

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X_i8 + static_cast<int64_t>(row) * K + k0 + 16 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(row) * K + k0 + 16 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, rb0, rb1;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 64);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 64);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][16 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 64][16 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr][16 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[sr + 64][16 * sq]) = rb1;
    };

    i32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = WmmaI8Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = WmmaI8Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = WmmaI8Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = WmmaI8Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = WmmaI8Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = WmmaI8Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = WmmaI8Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = WmmaI8Ops::mma(a3, b1, acc[3][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
            const float ws = w_scale[n];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = static_cast<float>(acc[i][j][e]) * x_scale[m] * ws;
                }
            }
        }
    }
#endif
}

// Wave32-cooperative Multi-Head MoE forward with FP8 E4M3FN weights (sc * 256 bit-exact).
// One Wave32 (32 threads) handles one (row, head) slice; grid = (rows, num_heads, 1).
extern "C" __global__ void __launch_bounds__(32)
magi2_moe_forward_fp8(
    const float* __restrict__ X,
    const float* __restrict__ router_w,
    const float* __restrict__ expert_bias,
    const uint8_t* __restrict__ w_gate_up_fp8,
    const float* __restrict__ s_gate_up,
    const uint8_t* __restrict__ w_down_fp8,
    const float* __restrict__ s_down,
    float* __restrict__ out,
    int rows,
    int num_heads,
    int num_experts,
    int top_k,
    int d_head,
    int d_exp,
    float route_scale)
{
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= num_heads) return;

    const int lane = threadIdx.x;
    const int mid = num_heads * d_head;
    const int64_t x_base = static_cast<int64_t>(r) * mid + h * d_head;

    __shared__ float s_x[256];
    __shared__ float s_hid[256];
    __shared__ int top_ids[16];
    __shared__ float top_scores[16];
    __shared__ float top_biased[16];
    __shared__ float norm_val;

    for (int j = lane; j < d_head; j += 32) {
        s_x[j] = X[x_base + j];
        out[x_base + j] = 0.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            top_ids[k] = 0;
            top_scores[k] = 0.0f;
            top_biased[k] = -1.0e30f;
        }
    }
    __syncwarp();

    for (int e = 0; e < num_experts; ++e) {
        const int64_t r_off = static_cast<int64_t>(h * num_experts + e) * d_head;
        float partial = 0.0f;
        for (int j = lane; j < d_head; j += 32) {
            partial += s_x[j] * router_w[r_off + j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_xor(partial, off, 32);
        }
        if (lane == 0) {
            const float s = 1.0f / (1.0f + __expf(-partial));
            const float b = s + expert_bias[h * num_experts + e];
            int pos = top_k;
            for (int k = 0; k < top_k; ++k) {
                if (b > top_biased[k]) {
                    pos = k;
                    break;
                }
            }
            if (pos < top_k) {
                for (int m = top_k - 1; m > pos; --m) {
                    top_ids[m] = top_ids[m - 1];
                    top_scores[m] = top_scores[m - 1];
                    top_biased[m] = top_biased[m - 1];
                }
                top_ids[pos] = e;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_s += top_scores[k];
        norm_val = fmaxf(sum_s, 1.0e-12f);
    }
    __syncwarp();
    const float norm = norm_val;

    for (int k_sel = 0; k_sel < top_k; ++k_sel) {
        const int e = top_ids[k_sel];
        const float wt = (top_scores[k_sel] / norm) * route_scale;
        const int64_t he = static_cast<int64_t>(h * num_experts + e);
        const int64_t gu_row0 = he * (2 * d_exp);
        const int64_t dn_row0 = he * d_head;

        for (int k = lane; k < d_exp; k += 32) {
            const int64_t g_row = gu_row0 + k;
            const int64_t u_row = gu_row0 + d_exp + k;
            const uint8_t* wg = w_gate_up_fp8 + g_row * d_head;
            const uint8_t* wu = w_gate_up_fp8 + u_row * d_head;
            float dg = 0.0f;
            float du = 0.0f;
            for (int j = 0; j < d_head; ++j) {
                const float xv = s_x[j];
                dg += xv * decode_fp8_byte_x256_f32(wg[j]);
                du += xv * decode_fp8_byte_x256_f32(wu[j]);
            }
            dg *= s_gate_up[g_row] * 256.0f;
            du *= s_gate_up[u_row] * 256.0f;
            const float gc = fminf(dg, 7.0f);
            const float uc = fminf(fmaxf(du, -7.0f), 7.0f);
            s_hid[k] = gc * (1.0f / (1.0f + __expf(-1.702f * gc))) * (uc + 1.0f);
        }
        __syncwarp();

        for (int j = lane; j < d_head; j += 32) {
            const int64_t d_row = dn_row0 + j;
            const uint8_t* wd = w_down_fp8 + d_row * d_exp;
            float acc = 0.0f;
            for (int kk = 0; kk < d_exp; ++kk) {
                acc += s_hid[kk] * decode_fp8_byte_x256_f32(wd[kk]);
            }
            out[x_base + j] += wt * acc * (s_down[d_row] * 256.0f);
        }
        __syncwarp();
    }
}

// Wave32-cooperative Multi-Head MoE forward with W8A8 INT8 (int32 accumulation).
// Quantizes both per-(row,head) input x and per-expert hidden activation in LDS.
extern "C" __global__ void __launch_bounds__(32)
magi2_moe_forward_w8(
    const float* __restrict__ X,
    const float* __restrict__ router_w,
    const float* __restrict__ expert_bias,
    const int8_t* __restrict__ w_gate_up_i8,
    const float* __restrict__ s_gate_up,
    const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ s_down,
    float* __restrict__ out,
    int rows,
    int num_heads,
    int num_experts,
    int top_k,
    int d_head,
    int d_exp,
    float route_scale)
{
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= num_heads) return;

    const int lane = threadIdx.x;
    const int mid = num_heads * d_head;
    const int64_t x_base = static_cast<int64_t>(r) * mid + h * d_head;

    __shared__ float s_x[256];
    __shared__ int8_t s_x_q[256];
    __shared__ float s_hid[256];
    __shared__ int8_t s_hid_q[256];
    __shared__ float s_x_scale;
    __shared__ float s_hid_scale;
    __shared__ int top_ids[16];
    __shared__ float top_scores[16];
    __shared__ float top_biased[16];
    __shared__ float norm_val;

    float xmax = 0.0f;
    for (int j = lane; j < d_head; j += 32) {
        const float xv = X[x_base + j];
        s_x[j] = xv;
        out[x_base + j] = 0.0f;
        xmax = fmaxf(xmax, fabsf(xv));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        xmax = fmaxf(xmax, __shfl_xor(xmax, off, 32));
    }
    const float xs = (xmax > 0.0f) ? (xmax / 127.0f) : 1.0f;
    const float xinv = 1.0f / xs;
    if (lane == 0) {
        s_x_scale = xs;
        for (int k = 0; k < top_k; ++k) {
            top_ids[k] = 0;
            top_scores[k] = 0.0f;
            top_biased[k] = -1.0e30f;
        }
    }
    for (int j = lane; j < d_head; j += 32) {
        s_x_q[j] = static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(s_x[j] * xinv))));
    }
    __syncwarp();

    for (int e = 0; e < num_experts; ++e) {
        const int64_t r_off = static_cast<int64_t>(h * num_experts + e) * d_head;
        float partial = 0.0f;
        for (int j = lane; j < d_head; j += 32) {
            partial += s_x[j] * router_w[r_off + j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_xor(partial, off, 32);
        }
        if (lane == 0) {
            const float s = 1.0f / (1.0f + __expf(-partial));
            const float b = s + expert_bias[h * num_experts + e];
            int pos = top_k;
            for (int k = 0; k < top_k; ++k) {
                if (b > top_biased[k]) {
                    pos = k;
                    break;
                }
            }
            if (pos < top_k) {
                for (int m = top_k - 1; m > pos; --m) {
                    top_ids[m] = top_ids[m - 1];
                    top_scores[m] = top_scores[m - 1];
                    top_biased[m] = top_biased[m - 1];
                }
                top_ids[pos] = e;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_s += top_scores[k];
        norm_val = fmaxf(sum_s, 1.0e-12f);
    }
    __syncwarp();
    const float norm = norm_val;
    const float xsc = s_x_scale;

    for (int k_sel = 0; k_sel < top_k; ++k_sel) {
        const int e = top_ids[k_sel];
        const float wt = (top_scores[k_sel] / norm) * route_scale;
        const int64_t he = static_cast<int64_t>(h * num_experts + e);
        const int64_t gu_row0 = he * (2 * d_exp);
        const int64_t dn_row0 = he * d_head;

        float hmax = 0.0f;
        for (int k = lane; k < d_exp; k += 32) {
            const int64_t g_row = gu_row0 + k;
            const int64_t u_row = gu_row0 + d_exp + k;
            const int8_t* wg = w_gate_up_i8 + g_row * d_head;
            const int8_t* wu = w_gate_up_i8 + u_row * d_head;
            int32_t ig = 0;
            int32_t iu = 0;
            for (int j = 0; j < d_head; ++j) {
                const int32_t xq = static_cast<int32_t>(s_x_q[j]);
                ig += xq * static_cast<int32_t>(wg[j]);
                iu += xq * static_cast<int32_t>(wu[j]);
            }
            const float dg = static_cast<float>(ig) * xsc * s_gate_up[g_row];
            const float du = static_cast<float>(iu) * xsc * s_gate_up[u_row];
            const float gc = fminf(dg, 7.0f);
            const float uc = fminf(fmaxf(du, -7.0f), 7.0f);
            const float hv = gc * (1.0f / (1.0f + __expf(-1.702f * gc))) * (uc + 1.0f);
            s_hid[k] = hv;
            hmax = fmaxf(hmax, fabsf(hv));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            hmax = fmaxf(hmax, __shfl_xor(hmax, off, 32));
        }
        const float hs = (hmax > 0.0f) ? (hmax / 127.0f) : 1.0f;
        const float hinv = 1.0f / hs;
        if (lane == 0) s_hid_scale = hs;
        for (int k = lane; k < d_exp; k += 32) {
            s_hid_q[k] = static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(s_hid[k] * hinv))));
        }
        __syncwarp();
        const float hsc = s_hid_scale;

        for (int j = lane; j < d_head; j += 32) {
            const int64_t d_row = dn_row0 + j;
            const int8_t* wd = w_down_i8 + d_row * d_exp;
            int32_t acc = 0;
            for (int kk = 0; kk < d_exp; ++kk) {
                acc += static_cast<int32_t>(s_hid_q[kk]) * static_cast<int32_t>(wd[kk]);
            }
            out[x_base + j] += wt * static_cast<float>(acc) * hsc * s_down[d_row];
        }
        __syncwarp();
    }
}
"#;

    struct Magi2SpeedMod {
        api: &'static HipApi,
        _module: HipModule,
        cvt_f16: HipFunction,
        fp8_gemm: HipFunction,
        quant_i8: HipFunction,
        w8_gemm: HipFunction,
        moe_fp8: HipFunction,
        moe_w8: HipFunction,
    }

    // SAFETY: Compiled HIP module and function handles are process-global and immutable.
    unsafe impl Send for Magi2SpeedMod {}
    unsafe impl Sync for Magi2SpeedMod {}

    fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
        if rc != HIP_SUCCESS || func.is_null() {
            return Err(format!("hipModuleGetFunction({name}) failed ({rc})"));
        }
        Ok(func)
    }

    fn get_mod() -> Option<&'static Magi2SpeedMod> {
        static MOD: OnceLock<Option<Magi2SpeedMod>> = OnceLock::new();
        MOD.get_or_init(|| {
            let api = dubu_kernels::kernels::hiprtc::ffi::get_api()?;
            let arch = dubu_kernels::kernels::hiprtc::ffi::detect_gfx_arch()?;
            if !arch.starts_with("gfx11") && !arch.starts_with("gfx120") {
                return None;
            }
            let prelude = include_str!("../../kernels/hiprtc/src/01_prelude.hip");
            let full_src = format!("{prelude}\n{KERNEL_BODY}");
            let hsaco = api
                .compile_hsaco(&full_src, "magi2_speed_wmma.hip", &arch)
                .ok()?;
            let mut module: HipModule = std::ptr::null_mut();
            let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return None;
            }
            Some(Magi2SpeedMod {
                api,
                _module: module,
                cvt_f16: get_fn(api, module, "magi2_cvt_f32_to_f16_vec4").ok()?,
                fp8_gemm: get_fn(api, module, "magi2_fp8_gemm_128x128_bk64").ok()?,
                quant_i8: get_fn(api, module, "magi2_quant_x_i8_row").ok()?,
                w8_gemm: get_fn(api, module, "magi2_w8_gemm_128x128_bk64").ok()?,
                moe_fp8: get_fn(api, module, "magi2_moe_forward_fp8").ok()?,
                moe_w8: get_fn(api, module, "magi2_moe_forward_w8").ok()?,
            })
        })
        .as_ref()
    }

    fn hip_err(msg: &'static str) -> ServerError {
        ServerError::Generic {
            reason: msg.to_string(),
            backtrace: cubecl::backtrace::BackTrace::capture(),
        }
    }

    pub fn try_fp8_gemm(
        dev: &Device,
        x_f32: &GpuBuffer,
        w_fp8_u32: &GpuBuffer,
        w_scale: &GpuBuffer,
        y_f32: &GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || !dev.supports_cmma_f16_f32
            || m < 32
            || n < 32
            || !k.is_multiple_of(64)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let x_f16 = dev.empty_u32((m * k).div_ceil(2));
        let api = md.api;
        let f_cvt = md.cvt_f16 as usize;
        let f_gemm = md.fp8_gemm as usize;
        let n_vec4 = ((m * k) / 4) as c_uint;
        let gx = (m.div_ceil(128) * n.div_ceil(128)) as c_uint;
        let (mi, ni, ki) = (m as c_int, n as c_int, k as c_int);
        let ok1 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[x_f32.handle.clone()],
                &[x_f16.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 fp8 cvt disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pn = n_vec4;
                    let mut params: [*mut c_void; 3] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pn as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_cvt as HipFunction,
                        n_vec4.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_cvt_f32_to_f16_vec4 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok1, "magi2 fp8 cvt enqueue failed");
        let ok2 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[
                    x_f16.handle.clone(),
                    w_fp8_u32.handle.clone(),
                    w_scale.handle.clone(),
                ],
                &[y_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 fp8 gemm disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pw = reads[1].ptr.cast::<c_void>();
                    let mut ps = reads[2].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pn = ni;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 7] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pw as *mut HipDevicePtr).cast(),
                        (&mut ps as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_gemm as HipFunction,
                        gx.max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_fp8_gemm_128x128_bk64 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok2, "magi2 fp8 gemm enqueue failed");
        dev.record_launch();
        dev.record_launch();
        Ok(true)
    }

    pub fn try_w8a8_gemm(
        dev: &Device,
        x_f32: &GpuBuffer,
        w_i8_u32: &GpuBuffer,
        w_scale: &GpuBuffer,
        y_f32: &GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || !dev.supports_cmma_i8_i32
            || m < 32
            || n < 32
            || !k.is_multiple_of(64)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let x_i8 = dev.empty_u32((m * k).div_ceil(4));
        let x_scale = dev.empty_f32(m);
        let api = md.api;
        let f_q = md.quant_i8 as usize;
        let f_gemm = md.w8_gemm as usize;
        let (mi, ni, ki) = (m as c_int, n as c_int, k as c_int);
        let gx_q = m.div_ceil(8).max(1) as c_uint;
        let gx_g = (m.div_ceil(128) * n.div_ceil(128)) as c_uint;
        let ok1 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[x_f32.handle.clone()],
                &[x_i8.handle.clone(), x_scale.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 quant_i8 disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pq = writes[0].ptr.cast::<c_void>();
                    let mut ps = writes[1].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 5] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pq as *mut HipDevicePtr).cast(),
                        (&mut ps as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_q as HipFunction,
                        gx_q,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_quant_x_i8_row failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok1, "magi2 quant_i8 enqueue failed");
        let ok2 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[
                    x_i8.handle.clone(),
                    x_scale.handle.clone(),
                    w_i8_u32.handle.clone(),
                    w_scale.handle.clone(),
                ],
                &[y_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 w8 gemm disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pxs = reads[1].ptr.cast::<c_void>();
                    let mut pw = reads[2].ptr.cast::<c_void>();
                    let mut pws = reads[3].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pn = ni;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 8] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pxs as *mut HipDevicePtr).cast(),
                        (&mut pw as *mut HipDevicePtr).cast(),
                        (&mut pws as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_gemm as HipFunction,
                        gx_g.max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_w8_gemm_128x128_bk64 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok2, "magi2 w8 gemm enqueue failed");
        dev.record_launch();
        dev.record_launch();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_moe_quant(
        dev: &Device,
        use_fp8: bool,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_q: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_q: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || d_head > 256
            || d_exp > 256
            || top_k > 16
            || !d_head.is_multiple_of(4)
            || !d_exp.is_multiple_of(4)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let api = md.api;
        let func = if use_fp8 { md.moe_fp8 } else { md.moe_w8 } as usize;
        let (r_i, nh_i, ne_i, tk_i, dh_i, de_i) = (
            rows as c_int,
            num_heads as c_int,
            num_experts as c_int,
            top_k as c_int,
            d_head as c_int,
            d_exp as c_int,
        );
        let inputs = [
            x_f32.handle.clone(),
            router_w.handle.clone(),
            expert_bias.handle.clone(),
            w_gate_up_q.handle.clone(),
            s_gate_up.handle.clone(),
            w_down_q.handle.clone(),
            s_down.handle.clone(),
        ];
        let ok = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &inputs,
                &[out_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 moe quant disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut prw = reads[1].ptr.cast::<c_void>();
                    let mut peb = reads[2].ptr.cast::<c_void>();
                    let mut pgu = reads[3].ptr.cast::<c_void>();
                    let mut psg = reads[4].ptr.cast::<c_void>();
                    let mut pdn = reads[5].ptr.cast::<c_void>();
                    let mut psd = reads[6].ptr.cast::<c_void>();
                    let mut po = writes[0].ptr.cast::<c_void>();
                    let mut pr = r_i;
                    let mut pnh = nh_i;
                    let mut pne = ne_i;
                    let mut ptk = tk_i;
                    let mut pdh = dh_i;
                    let mut pde = de_i;
                    let mut prs = route_scale;
                    let mut params: [*mut c_void; 15] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut prw as *mut HipDevicePtr).cast(),
                        (&mut peb as *mut HipDevicePtr).cast(),
                        (&mut pgu as *mut HipDevicePtr).cast(),
                        (&mut psg as *mut HipDevicePtr).cast(),
                        (&mut pdn as *mut HipDevicePtr).cast(),
                        (&mut psd as *mut HipDevicePtr).cast(),
                        (&mut po as *mut HipDevicePtr).cast(),
                        (&mut pr as *mut c_int).cast(),
                        (&mut pnh as *mut c_int).cast(),
                        (&mut pne as *mut c_int).cast(),
                        (&mut ptk as *mut c_int).cast(),
                        (&mut pdh as *mut c_int).cast(),
                        (&mut pde as *mut c_int).cast(),
                        (&mut prs as *mut f32).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        func as HipFunction,
                        rows.max(1) as c_uint,
                        num_heads.max(1) as c_uint,
                        1,
                        32,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_moe_forward_quant failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok, "magi2 moe quant enqueue failed");
        dev.record_launch();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_fp8(
        dev: &Device,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_fp8: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_fp8: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        try_moe_quant(
            dev,
            true,
            x_f32,
            router_w,
            expert_bias,
            w_gate_up_fp8,
            s_gate_up,
            w_down_fp8,
            s_down,
            out_f32,
            rows,
            num_heads,
            num_experts,
            top_k,
            d_head,
            d_exp,
            route_scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_w8(
        dev: &Device,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_i8: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_i8: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        try_moe_quant(
            dev,
            false,
            x_f32,
            router_w,
            expert_bias,
            w_gate_up_i8,
            s_gate_up,
            w_down_i8,
            s_down,
            out_f32,
            rows,
            num_heads,
            num_experts,
            top_k,
            d_head,
            d_exp,
            route_scale,
        )
    }
}

/// GPU-accelerated MAGI-2 DiT engine reusing `dubu`'s CubeCL `Device` and `GpuLinear`.
pub struct GpuMagi2Model {
    pub dev: Arc<Device>,
    pub config: Magi2Config,
    pub video_embedder: GpuLinear,
    pub audio_embedder: GpuLinear,
    pub text_embedder: GpuLinear,
    pub final_linear_video: GpuLinear,
    pub final_linear_audio: GpuLinear,
    pub layers: Vec<GpuMagi2Layer>,
}

impl GpuMagi2Model {
    /// Upload a host [`Magi2Model`] onto `dev` using `weight_fmt` for heavy projections.
    pub fn from_host(
        dev: Arc<Device>,
        model: &Magi2Model,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let cfg = &model.config;
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let d = cfg.head_dim;

        let video_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.video_in_channels,
            &model.weights.video_embedder_w,
            Some(&model.weights.video_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let audio_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.audio_in_channels,
            &model.weights.audio_embedder_w,
            Some(&model.weights.audio_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let text_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.text_in_channels,
            &model.weights.text_embedder_w,
            Some(&model.weights.text_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let final_linear_video = GpuLinear::from_f32(
            &dev,
            cfg.video_in_channels,
            w,
            &model.weights.final_linear_video,
            None,
            GpuWeightFormat::F32,
        )?;
        let final_linear_audio = GpuLinear::from_f32(
            &dev,
            cfg.audio_in_channels,
            w,
            &model.weights.final_linear_audio,
            None,
            GpuWeightFormat::F32,
        )?;

        let mut layers = Vec::with_capacity(model.weights.layers.len());
        for l in &model.weights.layers {
            let attn = GpuMagi2Attention {
                pre_norm: dev.create_f32(&l.attention.pre_norm),
                pre_norm_per_mod: l.attention.pre_norm.len() == NUM_MODALITIES * c,
                linear_g: GpuGroupedLinear::from_host(
                    &dev,
                    &l.attention.linear_g,
                    GpuWeightFormat::F32,
                )?,
                linear_qkv: GpuGroupedLinear::from_host(&dev, &l.attention.linear_qkv, weight_fmt)?,
                linear_proj: GpuGroupedLinear::from_host(
                    &dev,
                    &l.attention.linear_proj,
                    weight_fmt,
                )?,
                sinks: dev.create_f32(&l.attention.sinks),
                q_norm: dev.create_f32(&l.attention.q_norm),
                k_norm: dev.create_f32(&l.attention.k_norm),
                qk_norm_per_mod: l.attention.q_norm.len() == NUM_MODALITIES * d,
            };
            let mlp = match &l.mlp {
                Magi2MlpWeights::Dense(dense) => GpuMagi2Mlp::Dense(GpuMagi2DenseMlp {
                    pre_norm: dev.create_f32(&dense.pre_norm),
                    pre_norm_per_mod: dense.pre_norm.len() == NUM_MODALITIES * c,
                    gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &dense.gate_up_proj,
                        weight_fmt,
                    )?,
                    down_proj: GpuGroupedLinear::from_host(&dev, &dense.down_proj, weight_fmt)?,
                }),
                Magi2MlpWeights::Moe(moe) => GpuMagi2Mlp::Moe(GpuMagi2MoeLayer {
                    pre_norm: dev.create_f32(&moe.pre_norm),
                    split_linear: GpuGroupedLinear::from_host(&dev, &moe.split_linear, weight_fmt)?,
                    merge_linear: GpuGroupedLinear::from_host(&dev, &moe.merge_linear, weight_fmt)?,
                    router_weight: dev.create_f32(&moe.router_weight),
                    expert_bias: dev.create_f32(&moe.expert_bias),
                    w_gate_up: dev.create_f32(&moe.w_gate_up),
                    w_down: dev.create_f32(&moe.w_down),
                    shared_gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.shared_gate_up_proj,
                        weight_fmt,
                    )?,
                    shared_down_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.shared_down_proj,
                        weight_fmt,
                    )?,
                    modality_gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.modality_gate_up_proj,
                        weight_fmt,
                    )?,
                    modality_down_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.modality_down_proj,
                        weight_fmt,
                    )?,
                }),
            };
            let mhc_attn = GpuMagi2Mhc {
                num_stream: l.mhc_attn.num_stream,
                proj: GpuGroupedLinear::from_host(&dev, &l.mhc_attn.proj, GpuWeightFormat::F32)?,
                bias: dev.create_f32(&l.mhc_attn.bias),
            };
            let mhc_mlp = GpuMagi2Mhc {
                num_stream: l.mhc_mlp.num_stream,
                proj: GpuGroupedLinear::from_host(&dev, &l.mhc_mlp.proj, GpuWeightFormat::F32)?,
                bias: dev.create_f32(&l.mhc_mlp.bias),
            };
            layers.push(GpuMagi2Layer {
                attention: attn,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
        }

        Ok(Self {
            dev,
            config: cfg.clone(),
            video_embedder,
            audio_embedder,
            text_embedder,
            final_linear_video,
            final_linear_audio,
            layers,
        })
    }

    fn launch_rms_norm(
        &self,
        x: &GpuBuffer,
        weight: Option<&GpuBuffer>,
        row_mod: &GpuBuffer,
        out: &GpuBuffer,
        rows: usize,
        cols: usize,
        per_mod: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let dim = norm_cube_dim(&self.dev, cols);
        let dummy = weight.unwrap_or(x);
        unsafe {
            magi2_rms_norm_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(dim),
                x.as_arg(),
                dummy.as_arg(),
                row_mod.as_arg(),
                out.as_arg(),
                cols as u32,
                MAGI2_NORM_EPS,
                weight.is_some(),
                per_mod,
            );
        }
        self.dev.record_launch();
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mhc_pre(
        &self,
        mhc: &GpuMagi2Mhc,
        streams: &GpuBuffer,
        row_mod: &GpuBuffer,
        h_norm: &GpuBuffer,
        h_raw: &GpuBuffer,
        h_post: &GpuBuffer,
        h_res: &GpuBuffer,
        mixed: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) {
        let n = mhc.num_stream;
        let c = self.config.hidden_size;
        self.launch_rms_norm(streams, None, row_mod, h_norm, rows, n * c, false);
        mhc.proj
            .forward(&self.dev, h_norm, h_raw, scratch, rows, sizes);
        let wg = self.dev.cube_dim_1d(c.clamp(32, 256) as u32);
        unsafe {
            magi2_mhc_sinkhorn_mix_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(wg),
                streams.as_arg(),
                h_raw.as_arg(),
                mhc.bias.as_arg(),
                h_post.as_arg(),
                h_res.as_arg(),
                mixed.as_arg(),
                n as u32,
                c as u32,
                SINKHORN_ITERS as u32,
            );
        }
        self.dev.record_launch();
    }

    fn launch_mhc_post(
        &self,
        streams: &GpuBuffer,
        branch_out: &GpuBuffer,
        h_post: &GpuBuffer,
        h_res: &GpuBuffer,
        next_streams: &GpuBuffer,
        rows: usize,
        n: usize,
        c: usize,
    ) {
        let total = rows * n * c;
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            magi2_mhc_post_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                streams.as_arg(),
                branch_out.as_arg(),
                h_post.as_arg(),
                h_res.as_arg(),
                next_streams.as_arg(),
                total as u32,
                n as u32,
                c as u32,
            );
        }
        self.dev.record_launch();
    }

    fn launch_permute_rows(
        &self,
        src: &GpuBuffer,
        perm: &GpuBuffer,
        dst: &GpuBuffer,
        rows: usize,
        row_dim: usize,
    ) {
        let total = rows * row_dim;
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            magi2_permute_rows_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                src.as_arg(),
                perm.as_arg(),
                dst.as_arg(),
                total as u32,
                row_dim as u32,
            );
        }
        self.dev.record_launch();
    }

    /// Execute one denoising forward step on GPU and return `[seq_len, max(video_ch, audio_ch)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let seq_len = modality.len();
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let n = cfg.mhc_config.num_stream;
        let nh_q = cfg.num_heads_q;
        let nh_kv = cfg.num_heads_kv;
        let hd = cfg.head_dim;
        let q_sz = nh_q * hd;
        let kv_sz = nh_kv * hd;
        let qkv_sz = q_sz + 2 * kv_sz;
        let out_c = cfg.out_channels();
        let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();

        ensure!(latents.len() == seq_len * out_c, "latents len mismatch");
        ensure!(
            text.len() == text_rows * cfg.text_in_channels,
            "text len mismatch"
        );
        ensure!(
            time_channel_dim <= w && time_features.len() == seq_len * time_channel_dim,
            "time_features len mismatch"
        );

        let ctx = ForwardContext::new(modality, valid)?;
        let rope_host = compute_fourier_rope(coords, seq_len, hd, cfg.use_multimodal_rope)?;
        let rope_dim = cfg.rope_dim();

        // PreAdapter on host->GPU buffer (single upload; negligible compared to 40 layers)
        let mut hidden_seq = vec![0.0f32; seq_len * w];
        let scratch = GpuGemmScratch::new(
            &self.dev,
            seq_len,
            w.max(cfg.intermediate_size)
                .max(q_sz)
                .max(cfg.moe_mid_dim()),
            w.max(qkv_sz).max(2 * cfg.intermediate_size),
        );
        // Group tokens by modality and execute 3 batched GEMMs (video, audio, text) instead of
        // per-token synchronous GPU roundtrips.
        let mut vid_pos = Vec::new();
        let mut aud_pos = Vec::new();
        let mut txt_pos = Vec::new();
        for (r, &m) in modality.iter().enumerate() {
            match m {
                MODALITY_VIDEO => vid_pos.push(r),
                MODALITY_AUDIO => aud_pos.push(r),
                MODALITY_TEXT => txt_pos.push(r),
                other => bail!("invalid modality {other}"),
            }
        }
        if !vid_pos.is_empty() {
            let n_v = vid_pos.len();
            let vc = cfg.video_in_channels;
            let mut x_v = Vec::with_capacity(n_v * vc);
            for &r in &vid_pos {
                x_v.extend_from_slice(&latents[r * out_c..r * out_c + vc]);
            }
            let x_buf = self.dev.create_f32(&x_v);
            let o_buf = self.dev.empty_f32(n_v * w);
            self.video_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_v);
            let y_v = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 video_embedder: {e}"))?;
            for (i, &r) in vid_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_v[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }
        if !aud_pos.is_empty() {
            let n_a = aud_pos.len();
            let ac = cfg.audio_in_channels;
            let mut x_a = Vec::with_capacity(n_a * ac);
            for &r in &aud_pos {
                x_a.extend_from_slice(&latents[r * out_c..r * out_c + ac]);
            }
            let x_buf = self.dev.create_f32(&x_a);
            let o_buf = self.dev.empty_f32(n_a * w);
            self.audio_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_a);
            let y_a = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 audio_embedder: {e}"))?;
            for (i, &r) in aud_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_a[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }
        if !txt_pos.is_empty() {
            let n_t = txt_pos.len();
            let tc = cfg.text_in_channels;
            let x_buf = self.dev.create_f32(&text[..n_t * tc]);
            let o_buf = self.dev.empty_f32(n_t * w);
            self.text_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_t);
            let y_t = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 text_embedder: {e}"))?;
            for (i, &r) in txt_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_t[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }

        let mut hidden_mod = vec![0.0f32; seq_len * w];
        let mut row_mod_host = vec![0u32; seq_len];
        let mut row_mod_q_host = Vec::with_capacity(seq_len * nh_q);
        let mut row_mod_kv_host = Vec::with_capacity(seq_len * nh_kv);
        for (sp, &op) in ctx.perm.iter().enumerate() {
            hidden_mod[sp * w..(sp + 1) * w].copy_from_slice(&hidden_seq[op * w..(op + 1) * w]);
            let m = modality[op];
            row_mod_host[sp] = m;
            row_mod_q_host.extend(std::iter::repeat_n(m, nh_q));
            row_mod_kv_host.extend(std::iter::repeat_n(m, nh_kv));
        }

        let mut streams = self.dev.create_f32(&hidden_mod);
        let mut next_streams = self.dev.empty_f32(seq_len * w);
        let perm_buf = self
            .dev
            .create_u32(&ctx.perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let inv_perm_buf = self
            .dev
            .create_u32(&ctx.inv_perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let rope_buf = self.dev.create_f32(&rope_host);
        let row_mod_buf = self.dev.create_u32(&row_mod_host);
        let row_mod_q_buf = self.dev.create_u32(&row_mod_q_host);
        let row_mod_kv_buf = self.dev.create_u32(&row_mod_kv_host);

        let h_dim = 2 * n + n * n;
        let h_norm = self.dev.empty_f32(seq_len * w);
        let h_raw = self.dev.empty_f32(seq_len * h_dim);
        let h_post = self.dev.empty_f32(seq_len * n);
        let h_res = self.dev.empty_f32(seq_len * n * n);
        let mixed = self.dev.empty_f32(seq_len * c);
        let xn = self.dev.empty_f32(seq_len * c);
        let g_buf = self.dev.empty_f32(seq_len * nh_q);
        let qkv_buf = self.dev.empty_f32(seq_len * qkv_sz);
        let q_mod = self.dev.empty_f32(seq_len * q_sz);
        let k_mod = self.dev.empty_f32(seq_len * kv_sz);
        let v_mod = self.dev.empty_f32(seq_len * kv_sz);
        let q_n = self.dev.empty_f32(seq_len * q_sz);
        let k_n = self.dev.empty_f32(seq_len * kv_sz);
        let q_seq = self.dev.empty_f32(seq_len * q_sz);
        let k_seq = self.dev.empty_f32(seq_len * kv_sz);
        let v_seq = self.dev.empty_f32(seq_len * kv_sz);
        let attn_seq = self.dev.empty_f32(seq_len * q_sz);
        let gated_mod = self.dev.empty_f32(seq_len * q_sz);
        let branch_out = self.dev.empty_f32(seq_len * c);
        // Hoist Dense / MoE MLP scratch buffers once outside the layer loop.
        let has_dense_mlp = self
            .layers
            .iter()
            .any(|l| matches!(l.mlp, GpuMagi2Mlp::Dense(_)));
        let has_moe_mlp = self
            .layers
            .iter()
            .any(|l| matches!(l.mlp, GpuMagi2Mlp::Moe(_)));
        let mc = &cfg.moe_config;
        let max_mlp_d = if has_dense_mlp {
            cfg.intermediate_size
        } else {
            0
        }
        .max(if has_moe_mlp {
            mc.shared_expert_intermediate_size
                .max(mc.modality_specific_expert_intermediate_size)
        } else {
            0
        });
        let mlp_gu_buf = (max_mlp_d > 0).then(|| self.dev.empty_f32(seq_len * 2 * max_mlp_d));
        let mlp_act_buf = (max_mlp_d > 0).then(|| self.dev.empty_f32(seq_len * max_mlp_d));
        let moe_mid_dim = cfg.moe_mid_dim();
        let moe_split_buf =
            (has_moe_mlp && moe_mid_dim > 0).then(|| self.dev.empty_f32(seq_len * moe_mid_dim));
        let moe_mid_buf =
            (has_moe_mlp && moe_mid_dim > 0).then(|| self.dev.empty_f32(seq_len * moe_mid_dim));
        let moe_exp_out_buf = has_moe_mlp.then(|| self.dev.empty_f32(seq_len * c));

        let wg = self.dev.cube_dim_1d(256);
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in &self.layers {
            // 1. Attention
            self.launch_mhc_pre(
                &layer.mhc_attn,
                &streams,
                &row_mod_buf,
                &h_norm,
                &h_raw,
                &h_post,
                &h_res,
                &mixed,
                &scratch,
                seq_len,
                &ctx.sizes,
            );
            self.launch_rms_norm(
                &mixed,
                Some(&layer.attention.pre_norm),
                &row_mod_buf,
                &xn,
                seq_len,
                c,
                layer.attention.pre_norm_per_mod,
            );
            layer
                .attention
                .linear_g
                .forward(&self.dev, &xn, &g_buf, &scratch, seq_len, &ctx.sizes);
            layer
                .attention
                .linear_qkv
                .forward(&self.dev, &xn, &qkv_buf, &scratch, seq_len, &ctx.sizes);

            let (sx, sy) = grid_2d(seq_len * qkv_sz, wg);
            unsafe {
                magi2_split_qkv_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(sx, sy, 1),
                    CubeDim::new_1d(wg),
                    qkv_buf.as_arg(),
                    q_mod.as_arg(),
                    k_mod.as_arg(),
                    v_mod.as_arg(),
                    seq_len as u32,
                    q_sz as u32,
                    kv_sz as u32,
                );
            }
            self.dev.record_launch();

            self.launch_rms_norm(
                &q_mod,
                Some(&layer.attention.q_norm),
                &row_mod_q_buf,
                &q_n,
                seq_len * nh_q,
                hd,
                layer.attention.qk_norm_per_mod,
            );
            self.launch_rms_norm(
                &k_mod,
                Some(&layer.attention.k_norm),
                &row_mod_kv_buf,
                &k_n,
                seq_len * nh_kv,
                hd,
                layer.attention.qk_norm_per_mod,
            );

            self.launch_permute_rows(&q_n, &inv_perm_buf, &q_seq, seq_len, q_sz);
            self.launch_permute_rows(&k_n, &inv_perm_buf, &k_seq, seq_len, kv_sz);
            self.launch_permute_rows(&v_mod, &inv_perm_buf, &v_seq, seq_len, kv_sz);

            let half_rope = rope_dim / 2;
            let (rqx, rqy) = grid_2d(seq_len * half_rope, wg);
            unsafe {
                magi2_rope_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rqx, rqy, 1),
                    CubeDim::new_1d(wg),
                    q_seq.as_arg(),
                    rope_buf.as_arg(),
                    (seq_len * half_rope) as u32,
                    nh_q as u32,
                    hd as u32,
                    rope_dim as u32,
                );
            }
            self.dev.record_launch();

            let (rkx, rky) = grid_2d(seq_len * half_rope, wg);
            unsafe {
                magi2_rope_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rkx, rky, 1),
                    CubeDim::new_1d(wg),
                    k_seq.as_arg(),
                    rope_buf.as_arg(),
                    (seq_len * half_rope) as u32,
                    nh_kv as u32,
                    hd as u32,
                    rope_dim as u32,
                );
            }
            self.dev.record_launch();

            let adim = (hd as u32)
                .max(self.dev.profile.plane_dim.min(32))
                .min(self.dev.max_units_per_cube);
            unsafe {
                magi2_attention_with_sinks_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(seq_len as u32, nh_q as u32, 1),
                    CubeDim::new_1d(adim),
                    q_seq.as_arg(),
                    k_seq.as_arg(),
                    v_seq.as_arg(),
                    layer.attention.sinks.as_arg(),
                    attn_seq.as_arg(),
                    seq_len as u32,
                    valid as u32,
                    nh_q as u32,
                    nh_kv as u32,
                    hd as u32,
                    scale,
                );
            }
            self.dev.record_launch();

            let (gx, gy) = grid_2d(seq_len * q_sz, wg);
            unsafe {
                magi2_gate_and_permute_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(wg),
                    attn_seq.as_arg(),
                    g_buf.as_arg(),
                    perm_buf.as_arg(),
                    gated_mod.as_arg(),
                    (seq_len * q_sz) as u32,
                    nh_q as u32,
                    hd as u32,
                );
            }
            self.dev.record_launch();

            layer.attention.linear_proj.forward(
                &self.dev,
                &gated_mod,
                &branch_out,
                &scratch,
                seq_len,
                &ctx.sizes,
            );
            self.launch_mhc_post(
                &streams,
                &branch_out,
                &h_post,
                &h_res,
                &next_streams,
                seq_len,
                n,
                c,
            );
            std::mem::swap(&mut streams, &mut next_streams);

            // 2. MLP / MoE
            self.launch_mhc_pre(
                &layer.mhc_mlp,
                &streams,
                &row_mod_buf,
                &h_norm,
                &h_raw,
                &h_post,
                &h_res,
                &mixed,
                &scratch,
                seq_len,
                &ctx.sizes,
            );

            match &layer.mlp {
                GpuMagi2Mlp::Dense(dense) => {
                    self.launch_rms_norm(
                        &mixed,
                        Some(&dense.pre_norm),
                        &row_mod_buf,
                        &xn,
                        seq_len,
                        c,
                        dense.pre_norm_per_mod,
                    );
                    let gu = mlp_gu_buf.as_ref().expect("hoisted mlp_gu_buf");
                    let act = mlp_act_buf.as_ref().expect("hoisted mlp_act_buf");
                    dense
                        .gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, cfg.intermediate_size);
                    dense.down_proj.forward(
                        &self.dev,
                        act,
                        &branch_out,
                        &scratch,
                        seq_len,
                        &ctx.sizes,
                    );
                }
                GpuMagi2Mlp::Moe(moe) => {
                    let mc = &cfg.moe_config;
                    let mid = cfg.moe_mid_dim();
                    ensure!(
                        mc.top_k <= 16 && mc.expert_intermediate_size <= 64,
                        "GPU fused MoE kernel currently supports top_k <= 16 and expert_intermediate_size <= 64 (got top_k={}, d_exp={}); use grouped-GEMM dispatch for 482B shards",
                        mc.top_k,
                        mc.expert_intermediate_size
                    );
                    self.launch_rms_norm(
                        &mixed,
                        Some(&moe.pre_norm),
                        &row_mod_buf,
                        &xn,
                        seq_len,
                        c,
                        true,
                    );
                    let split = moe_split_buf.as_ref().expect("hoisted moe_split_buf");
                    let moe_mid = moe_mid_buf.as_ref().expect("hoisted moe_mid_buf");
                    moe.split_linear
                        .forward(&self.dev, &xn, split, &scratch, seq_len, &ctx.sizes);

                    let moe_dim = self
                        .dev
                        .profile
                        .plane_dim
                        .min(32)
                        .min(self.dev.max_units_per_cube)
                        .max(1);
                    unsafe {
                        magi2_moe_forward_kernel::launch_unchecked(
                            &self.dev.client,
                            CubeCount::Static(seq_len as u32, mc.num_heads as u32, 1),
                            CubeDim::new_1d(moe_dim),
                            split.as_arg(),
                            moe.router_weight.as_arg(),
                            moe.expert_bias.as_arg(),
                            moe.w_gate_up.as_arg(),
                            moe.w_down.as_arg(),
                            moe_mid.as_arg(),
                            seq_len as u32,
                            mc.num_heads as u32,
                            mc.num_experts as u32,
                            mc.top_k as u32,
                            (mid / mc.num_heads) as u32,
                            mc.expert_intermediate_size as u32,
                            mc.route_scale,
                        );
                    }
                    self.dev.record_launch();

                    moe.merge_linear.forward(
                        &self.dev,
                        moe_mid,
                        &branch_out,
                        &scratch,
                        seq_len,
                        &ctx.sizes,
                    );

                    let sh_d = mc.shared_expert_intermediate_size;
                    let gu = mlp_gu_buf.as_ref().expect("hoisted mlp_gu_buf");
                    let act = mlp_act_buf.as_ref().expect("hoisted mlp_act_buf");
                    let exp_out = moe_exp_out_buf.as_ref().expect("hoisted moe_exp_out_buf");
                    moe.shared_gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, sh_d);
                    moe.shared_down_proj
                        .forward(&self.dev, act, exp_out, &scratch, seq_len, &ctx.sizes);
                    add_inplace_gpu(&self.dev, &branch_out, exp_out, seq_len * c);

                    let sp_d = mc.modality_specific_expert_intermediate_size;
                    moe.modality_gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, sp_d);
                    moe.modality_down_proj
                        .forward(&self.dev, act, exp_out, &scratch, seq_len, &ctx.sizes);
                    add_inplace_gpu(&self.dev, &branch_out, exp_out, seq_len * c);
                }
            }

            self.launch_mhc_post(
                &streams,
                &branch_out,
                &h_post,
                &h_res,
                &next_streams,
                seq_len,
                n,
                c,
            );
            std::mem::swap(&mut streams, &mut next_streams);
        }

        // Unpermute + unscaled RMSNorm + PostAdapter
        let final_seq = self.dev.empty_f32(seq_len * w);
        self.launch_permute_rows(&streams, &inv_perm_buf, &final_seq, seq_len, w);
        let normed_out = self.dev.empty_f32(seq_len * w);
        self.launch_rms_norm(
            &final_seq,
            None,
            &row_mod_buf,
            &normed_out,
            seq_len,
            w,
            false,
        );

        let normed_host = self
            .dev
            .read_f32(&normed_out)
            .map_err(|e| anyhow::anyhow!("read_f32 post_norm: {e}"))?;
        let mut out = vec![0.0f32; seq_len * out_c];
        if !vid_pos.is_empty() {
            let n_v = vid_pos.len();
            let vc = cfg.video_in_channels;
            let mut x_v = Vec::with_capacity(n_v * w);
            for &r in &vid_pos {
                x_v.extend_from_slice(&normed_host[r * w..(r + 1) * w]);
            }
            let xb = self.dev.create_f32(&x_v);
            let ob = self.dev.empty_f32(n_v * vc);
            self.final_linear_video
                .forward(&self.dev, &xb, &ob, &scratch, n_v);
            let y_v = self
                .dev
                .read_f32(&ob)
                .map_err(|e| anyhow::anyhow!("read_f32 final_video: {e}"))?;
            for (i, &r) in vid_pos.iter().enumerate() {
                out[r * out_c..r * out_c + vc].copy_from_slice(&y_v[i * vc..(i + 1) * vc]);
            }
        }
        if !aud_pos.is_empty() {
            let n_a = aud_pos.len();
            let ac = cfg.audio_in_channels;
            let mut x_a = Vec::with_capacity(n_a * w);
            for &r in &aud_pos {
                x_a.extend_from_slice(&normed_host[r * w..(r + 1) * w]);
            }
            let xb = self.dev.create_f32(&x_a);
            let ob = self.dev.empty_f32(n_a * ac);
            self.final_linear_audio
                .forward(&self.dev, &xb, &ob, &scratch, n_a);
            let y_a = self
                .dev
                .read_f32(&ob)
                .map_err(|e| anyhow::anyhow!("read_f32 final_audio: {e}"))?;
            for (i, &r) in aud_pos.iter().enumerate() {
                out[r * out_c..r * out_c + ac].copy_from_slice(&y_a[i * ac..(i + 1) * ac]);
            }
        }
        Ok(out)
    }

    /// Execute one denoising step with `TeaCacheHostState` residual-delta step reuse.
    /// Returns `(output, reused_cached_step)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_teacache(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
        step_idx: usize,
        total_steps: usize,
        cache: &mut crate::models::diffusion::teacache::TeaCacheHostState,
    ) -> Result<(Vec<f32>, bool)> {
        let decision = cache.decide(step_idx, total_steps, time_features);
        if decision == crate::models::diffusion::teacache::TeaCacheDecision::ReuseCached {
            let mut reused = latents.to_vec();
            cache.apply_residual(&mut reused)?;
            return Ok((reused, true));
        }
        let out = self.forward(
            latents,
            text,
            coords,
            modality,
            time_features,
            time_channel_dim,
            valid,
        )?;
        cache.store_residual(&out, latents)?;
        Ok((out, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;

    const UPSTREAM_CONFIG_JSON: &str = r#"{
      "num_layers": 40,
      "hidden_size": 6144,
      "head_dim": 128,
      "num_heads_q": 64,
      "num_heads_kv": 8,
      "video_in_channels": 48,
      "audio_in_channels": 64,
      "text_in_channels": 5120,
      "intermediate_size": 16384,
      "mm_layers": [0, 1, 38, 39],
      "use_multimodal_rope": true,
      "mhc_config": { "num_stream": 4 },
      "moe_config": {
        "num_experts": 256,
        "top_k": 8,
        "route_scale": 5.16,
        "num_heads": 16,
        "moe_layers": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37],
        "expert_intermediate_size": 2048,
        "shared_expert_intermediate_size": 2048,
        "modality_specific_expert_intermediate_size": 2048,
        "split_merge_intermediate_size": 8192
      }
    }"#;

    #[test]
    fn parses_exact_upstream_magi2_config_json() {
        let (cfg, eval) = Magi2Config::from_json_str(UPSTREAM_CONFIG_JSON).unwrap();
        assert_eq!(cfg, Magi2Config::magi2_482b());
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 6144);
        assert_eq!(cfg.wide_dim(), 24576);
        assert_eq!(cfg.rope_dim(), 128);
        assert_eq!(cfg.mm_layers, vec![0, 1, 38, 39]);
        assert_eq!(cfg.moe_config.moe_layers.len(), 36);
        assert_eq!(cfg.moe_mid_dim(), 8192);
        assert_eq!(eval.num_inference_steps, 16);
        assert_eq!(eval.shift, 7.0);
        assert_eq!(eval.audio_shift, 3.0);
        assert_eq!(eval.vae_stride, [4, 16, 16]);
    }

    #[test]
    fn dual_shift_schedule_and_latent_lengths_match_upstream() {
        let sched = Magi2Schedule::default();
        let vt = sched.video_sigmas();
        let at = sched.audio_sigmas();
        assert_eq!(vt.len(), 17);
        assert_eq!(at.len(), 17);
        assert!((vt[0] - 1.0).abs() < 1e-6 && vt[16] == 0.0);
        assert!((at[0] - 1.0).abs() < 1e-6 && at[16] == 0.0);
        // Higher shift keeps video closer to noise at mid-schedule than audio.
        assert!(vt[8] > at[8]);
        assert!((vt[8] - (7.0 * 0.5 / (1.0 + 6.0 * 0.5))).abs() < 1e-6);
        assert!((at[8] - (3.0 * 0.5 / (1.0 + 2.0 * 0.5))).abs() < 1e-6);

        let (v25, a25) = Magi2Schedule::latent_lengths(10.0, 25.0, 4).unwrap();
        assert_eq!(v25, 63);
        assert_eq!(a25, 431);
        let (v12, _) = Magi2Schedule::latent_lengths(10.0, 12.5, 4).unwrap();
        assert_eq!(v12, 32);

        let mut x = vec![1.0f32, -2.0f32];
        Magi2Schedule::euler_step(&mut x, &[0.5, -1.0], 0.8, 0.6).unwrap();
        assert!((x[0] - 0.9).abs() < 1e-6);
        assert!((x[1] - (-1.8)).abs() < 1e-6);
    }

    #[test]
    fn radial_video_schedule_matches_magi2_video_token_math() {
        let cfg = Magi2Config::magi2_482b();
        let eval = Magi2EvalConfig::default();
        let mut densities = Vec::new();
        for frames in [4usize, 16, 64] {
            let schedule = cfg
                .plan_radial_block_schedule_for_latent_video(frames, 16, 16, 64)
                .unwrap();
            assert_eq!(schedule.num_frames, frames);
            assert_eq!(schedule.frame_tokens, 16 * 16);
            assert_eq!(schedule.total_tokens, frames * 16 * 16);
            assert_eq!(schedule.num_blocks, schedule.total_tokens.div_ceil(64));
            assert_eq!(schedule.total_blocks, schedule.num_blocks.pow(2));
            let summed: usize = schedule
                .query_active_ranges
                .iter()
                .map(|spans| spans.iter().map(|s| s.end - s.start).sum::<usize>())
                .sum();
            assert_eq!(summed, schedule.active_blocks);
            assert!((schedule.theoretical_speedup - 1.0 / schedule.density).abs() < 1e-9);
            densities.push(schedule.density);

            let pixel_config = eval
                .radial_attn_config_for_video(frames, 16 * 16, 16 * 16, 64)
                .unwrap();
            assert_eq!(pixel_config.frame_tokens, 16 * 16);
            assert_eq!(pixel_config.num_frames, (frames - 1) / 4 + 1);
            let pixel_schedule = eval
                .plan_radial_block_schedule_for_video(frames, 16 * 16, 16 * 16, 64)
                .unwrap();
            assert_eq!(pixel_schedule.num_frames, pixel_config.num_frames);
            assert_eq!(pixel_schedule.frame_tokens, pixel_config.frame_tokens);
        }
        assert!(
            densities[2] < densities[0],
            "density must drop from 4 to 64 frames: {densities:?}"
        );
    }

    #[test]
    fn sinkhorn_knopp_is_doubly_stochastic() {
        let m = sinkhorn_knopp_cpu(
            &[
                1.2, -0.3, 0.5, 0.1, -0.4, 2.0, 0.2, -0.8, 0.3, 0.1, -0.9, 1.4, -0.5, 0.6, 0.7, 0.2,
            ],
            4,
            SINKHORN_ITERS,
        );
        for i in 0..4 {
            let rs: f32 = (0..4).map(|j| m[i * 4 + j]).sum();
            let cs: f32 = (0..4).map(|j| m[j * 4 + i]).sum();
            assert!((rs - 1.0).abs() < 1e-4, "row {i} sum={rs}");
            assert!((cs - 1.0).abs() < 1e-4, "col {i} sum={cs}");
        }
    }

    #[test]
    fn swiglu7_clamps_correctly() {
        let y = swiglu7_pair(100.0, 100.0);
        let expected = 7.0 * sigmoid(1.702 * 7.0) * 8.0;
        assert!((y - expected).abs() < 1e-4);
        let y_neg = swiglu7_pair(2.0, -50.0);
        let exp_neg = 2.0 * sigmoid(1.702 * 2.0) * (-6.0);
        assert!((y_neg - exp_neg).abs() < 1e-4);
    }

    #[test]
    fn wave1c_validation_guards_reject_bad_shapes() {
        let mut cfg = Magi2Config::tiny_for_test();
        cfg.head_dim = 136;
        assert!(cfg.validate().is_err());

        assert!(Magi2Schedule::latent_lengths(f32::MAX, f32::MAX, 4).is_err());
        assert_eq!(
            Magi2Schedule {
                steps: 0,
                video_shift: 7.0,
                audio_shift: 3.0,
            }
            .video_sigmas(),
            vec![0.0]
        );

        assert!(compute_fourier_rope(&[], usize::MAX, 16, false).is_err());

        let mut out = vec![0.0f32; 4];
        assert!(sinkhorn_knopp_into(&[1.0, 2.0], &mut out, 2, 1).is_err());

        let gl = GroupedLinear {
            in_features: 2,
            out_features: 2,
            num_modality: NUM_MODALITIES,
            weight: vec![0.0f32; NUM_MODALITIES * 4],
        };
        assert!(gl.forward(&[0.0f32; 4], 2, &[2, 1, 0]).is_err());

        assert!(attention_with_sinks_cpu(&[], &[], &[], &[], 2, 3, 2, 1, 8).is_err());
    }

    #[test]
    fn magi2_weight_store_tier_planning_and_schema_detection() {
        let tmp = tempfile::tempdir().unwrap();
        let idx = serde_json::json!({
            "weight_map": {
                "block.layers.0.attention.linear_qkv.weight": "model-00001.safetensors",
                "block.layers.2.mlp.moe_mlp.W_gate_up": "model-00002.safetensors",
                "block.layers.3.mlp.moe_mlp.W_gate_up": "model-00003.safetensors",
                "block.layers.4.mlp.moe_mlp.W_gate_up": "model-00004.safetensors"
            }
        });
        std::fs::write(
            tmp.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();
        let store = Magi2WeightStore::open_dir(tmp.path()).unwrap();
        assert_eq!(store.schema, Magi2CheckpointSchema::Release);
        assert_eq!(store.moe_layers, vec![2, 3, 4]);
        let plans = store.plan_expert_tiers(100, 100, 100);
        assert_eq!(plans[0].tier, Magi2ExpertTier::UmaResident);
        assert_eq!(plans[1].tier, Magi2ExpertTier::HostPaged);
        assert_eq!(plans[2].tier, Magi2ExpertTier::SsdStreamed);
    }

    #[test]
    fn magi2_synthetic_cpu_vs_gpu_parity() {
        let cfg = Magi2Config::tiny_for_test();
        let model = Magi2Model::synthetic_for_test(cfg.clone(), 0x1234_5678).unwrap();

        let modality = vec![
            MODALITY_TEXT,
            MODALITY_VIDEO,
            MODALITY_VIDEO,
            MODALITY_AUDIO,
            MODALITY_VIDEO,
        ];
        let valid = 4usize; // last row is padding
        let seq_len = modality.len();
        let out_c = cfg.out_channels();
        let latents: Vec<f32> = (0..seq_len * out_c)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();
        let text: Vec<f32> = (0..text_rows * cfg.text_in_channels)
            .map(|i| ((i as f32) * 0.27).cos() * 0.4)
            .collect();
        let coords: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // text
            0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // video 0
            0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // video 1
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // audio 0
            0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // padding
        ];
        let t_dim = 8usize;
        let t_feats: Vec<f32> = (0..seq_len * t_dim)
            .map(|i| ((i as f32) * 0.19).sin() * 0.2)
            .collect();

        let cpu_out = model
            .forward(&latents, &text, &coords, &modality, &t_feats, t_dim, valid)
            .unwrap();
        assert_eq!(cpu_out.len(), seq_len * out_c);
        assert!(cpu_out.iter().all(|v| v.is_finite()));
        // Text row outputs must be exactly zero
        assert!(cpu_out[0..out_c].iter().all(|&v| v == 0.0));
        // Non-zero outputs on active video and audio rows
        assert!(cpu_out[out_c..2 * out_c].iter().any(|&v| v.abs() > 1e-4));
        assert!(
            cpu_out[3 * out_c..4 * out_c]
                .iter()
                .any(|&v| v.abs() > 1e-4)
        );

        let Some(dev) = try_test_device() else {
            return;
        };
        let gpu_model =
            GpuMagi2Model::from_host(dev.clone(), &model, GpuWeightFormat::F32).unwrap();

        // Kernel-level parity probes to isolate any divergence precisely.
        let ctx = ForwardContext::new(&modality, valid).unwrap();
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let n = cfg.mhc_config.num_stream;
        let h_dim = 2 * n + n * n;
        let test_streams: Vec<f32> = (0..seq_len * w)
            .map(|i| ((i as f32) * 0.11).sin() * 0.3)
            .collect();
        let row_mod_host: Vec<u32> = ctx.perm.iter().map(|&op| modality[op]).collect();
        let row_mod_buf = dev.create_u32(&row_mod_host);
        let streams_buf = dev.create_f32(&test_streams);
        let h_norm = dev.empty_f32(seq_len * w);
        let h_raw = dev.empty_f32(seq_len * h_dim);
        let h_post = dev.empty_f32(seq_len * n);
        let h_res = dev.empty_f32(seq_len * n * n);
        let mixed = dev.empty_f32(seq_len * c);
        let scratch = GpuGemmScratch::new(&dev, seq_len, w.max(64), w.max(128));
        let cpu_norm =
            magi2_rms_norm_cpu(&test_streams, seq_len, w, None, &ctx.sizes, MAGI2_NORM_EPS)
                .unwrap();
        gpu_model.launch_rms_norm(&streams_buf, None, &row_mod_buf, &h_norm, seq_len, w, false);
        let gpu_norm = dev.read_f32(&h_norm).unwrap();
        let norm_d = cpu_norm
            .iter()
            .zip(&gpu_norm)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(norm_d < 1e-4, "rms_norm max_diff={norm_d}");

        let (cpu_hp, cpu_hr, cpu_mix) = model.weights.layers[0]
            .mhc_attn
            .pre(&test_streams, seq_len, c, &ctx.sizes)
            .unwrap();
        gpu_model.launch_mhc_pre(
            &gpu_model.layers[0].mhc_attn,
            &streams_buf,
            &row_mod_buf,
            &h_norm,
            &h_raw,
            &h_post,
            &h_res,
            &mixed,
            &scratch,
            seq_len,
            &ctx.sizes,
        );
        let gpu_hp = dev.read_f32(&h_post).unwrap();
        let gpu_hr = dev.read_f32(&h_res).unwrap();
        let gpu_mix = dev.read_f32(&mixed).unwrap();
        let hp_d = cpu_hp
            .iter()
            .zip(&gpu_hp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let hr_d = cpu_hr
            .iter()
            .zip(&gpu_hr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mx_d = cpu_mix
            .iter()
            .zip(&gpu_mix)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            hp_d < 1e-4 && hr_d < 1e-4 && mx_d < 1e-4,
            "mhc_pre diffs: h_post={hp_d} h_res={hr_d} mixed={mx_d}"
        );

        let moe_cpu = match &model.weights.layers[1].mlp {
            Magi2MlpWeights::Moe(m) => m,
            _ => unreachable!(),
        };
        let moe_gpu = match &gpu_model.layers[1].mlp {
            GpuMagi2Mlp::Moe(m) => m,
            _ => unreachable!(),
        };
        let mid = cfg.moe_mid_dim();
        let moe_in: Vec<f32> = (0..seq_len * mid)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let cpu_moe_out = magi2_moe_cpu(&moe_in, seq_len, &cfg, moe_cpu).unwrap();
        let moe_in_buf = dev.create_f32(&moe_in);
        let moe_out_buf = dev.empty_f32(seq_len * mid);
        let mc = &cfg.moe_config;
        let moe_dim = dev
            .profile
            .plane_dim
            .min(32)
            .min(dev.max_units_per_cube)
            .max(1);
        unsafe {
            magi2_moe_forward_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(seq_len as u32, mc.num_heads as u32, 1),
                CubeDim::new_1d(moe_dim),
                moe_in_buf.as_arg(),
                moe_gpu.router_weight.as_arg(),
                moe_gpu.expert_bias.as_arg(),
                moe_gpu.w_gate_up.as_arg(),
                moe_gpu.w_down.as_arg(),
                moe_out_buf.as_arg(),
                seq_len as u32,
                mc.num_heads as u32,
                mc.num_experts as u32,
                mc.top_k as u32,
                (mid / mc.num_heads) as u32,
                mc.expert_intermediate_size as u32,
                mc.route_scale,
            );
        }
        dev.record_launch();
        let gpu_moe_out = dev.read_f32(&moe_out_buf).unwrap();
        let moe_d = cpu_moe_out
            .iter()
            .zip(&gpu_moe_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(moe_d < 1e-3, "moe max_diff={moe_d}");

        // Trace remaining kernels individually: rope, attention_with_sinks, gate_and_permute,
        // mhc_post, swiglu7, linear_g (batch=3/1).
        let rope_host =
            compute_fourier_rope(&coords, seq_len, cfg.head_dim, cfg.use_multimodal_rope).unwrap();
        let rope_dim = cfg.rope_dim();
        let nh_q = cfg.num_heads_q;
        let nh_kv = cfg.num_heads_kv;
        let hd = cfg.head_dim;
        let mut cpu_q: Vec<f32> = (0..seq_len * nh_q * hd)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let mut cpu_k: Vec<f32> = (0..seq_len * nh_kv * hd)
            .map(|i| ((i as f32) * 0.09).cos())
            .collect();
        let cpu_v: Vec<f32> = (0..seq_len * nh_kv * hd)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let q_buf = dev.create_f32(&cpu_q);
        let k_buf = dev.create_f32(&cpu_k);
        let v_buf = dev.create_f32(&cpu_v);
        let rope_buf = dev.create_f32(&rope_host);
        apply_magi2_rope_cpu(&mut cpu_q, &rope_host, seq_len, nh_q, hd, rope_dim).unwrap();
        apply_magi2_rope_cpu(&mut cpu_k, &rope_host, seq_len, nh_kv, hd, rope_dim).unwrap();
        let wg = dev.cube_dim_1d(256);
        let half_rope = rope_dim / 2;
        let (rqx, rqy) = grid_2d(seq_len * half_rope, wg);
        unsafe {
            magi2_rope_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rqx, rqy, 1),
                CubeDim::new_1d(wg),
                q_buf.as_arg(),
                rope_buf.as_arg(),
                (seq_len * half_rope) as u32,
                nh_q as u32,
                hd as u32,
                rope_dim as u32,
            );
        }
        let (rkx, rky) = grid_2d(seq_len * half_rope, wg);
        unsafe {
            magi2_rope_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rkx, rky, 1),
                CubeDim::new_1d(wg),
                k_buf.as_arg(),
                rope_buf.as_arg(),
                (seq_len * half_rope) as u32,
                nh_kv as u32,
                hd as u32,
                rope_dim as u32,
            );
        }
        dev.record_launch();
        let gpu_q = dev.read_f32(&q_buf).unwrap();
        let gpu_k = dev.read_f32(&k_buf).unwrap();
        let rope_qd = cpu_q
            .iter()
            .zip(&gpu_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rope_kd = cpu_k
            .iter()
            .zip(&gpu_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            rope_qd < 1e-5 && rope_kd < 1e-5,
            "rope q={rope_qd} k={rope_kd}"
        );

        let sinks_cpu = &model.weights.layers[0].attention.sinks;
        let cpu_attn = attention_with_sinks_cpu(
            &cpu_q, &cpu_k, &cpu_v, sinks_cpu, seq_len, valid, nh_q, nh_kv, hd,
        )
        .unwrap();
        let attn_buf = dev.empty_f32(seq_len * nh_q * hd);
        let adim = (hd as u32)
            .max(dev.profile.plane_dim.min(32))
            .min(dev.max_units_per_cube);
        unsafe {
            magi2_attention_with_sinks_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(seq_len as u32, nh_q as u32, 1),
                CubeDim::new_1d(adim),
                q_buf.as_arg(),
                k_buf.as_arg(),
                v_buf.as_arg(),
                gpu_model.layers[0].attention.sinks.as_arg(),
                attn_buf.as_arg(),
                seq_len as u32,
                valid as u32,
                nh_q as u32,
                nh_kv as u32,
                hd as u32,
                1.0 / (hd as f32).sqrt(),
            );
        }
        dev.record_launch();
        let gpu_attn = dev.read_f32(&attn_buf).unwrap();
        let (attn_idx, attn_d) = cpu_attn
            .iter()
            .zip(&gpu_attn)
            .enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .fold((0usize, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
        assert!(
            attn_d < 1e-4,
            "attention_with_sinks max_diff={attn_d} at {attn_idx}: cpu={} gpu={} (cpu0..4={:?} gpu0..4={:?})",
            cpu_attn[attn_idx],
            gpu_attn[attn_idx],
            &cpu_attn[..4],
            &gpu_attn[..4]
        );

        let gpu_out_post =
            Magi2MhcWeights::post(&test_streams, &cpu_mix, &cpu_hp, &cpu_hr, seq_len, n, c);
        let next_s_buf = dev.empty_f32(seq_len * w);
        let bo_buf = dev.create_f32(&cpu_mix);
        gpu_model.launch_mhc_post(
            &streams_buf,
            &bo_buf,
            &h_post,
            &h_res,
            &next_s_buf,
            seq_len,
            n,
            c,
        );
        let g_post_v = dev.read_f32(&next_s_buf).unwrap();
        let mp_d = gpu_out_post
            .iter()
            .zip(&g_post_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mp_d < 1e-4, "mhc_post max_diff={mp_d}");

        let cpu_gu: Vec<f32> = (0..seq_len * 2 * 16)
            .map(|i| ((i as f32) * 0.31).sin() * 9.0)
            .collect();
        let cpu_sw = swiglu7_cpu(&cpu_gu, seq_len, 16).unwrap();
        let gu_buf = dev.create_f32(&cpu_gu);
        let sw_buf = dev.empty_f32(seq_len * 16);
        magi2_swiglu7_gpu(&dev, &gu_buf, &sw_buf, seq_len, 16);
        let g_sw = dev.read_f32(&sw_buf).unwrap();
        let sw_d = cpu_sw
            .iter()
            .zip(&g_sw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sw_d < 1e-4, "swiglu7 max_diff={sw_d}");

        // Compare linear_g, linear_qkv, split_qkv, q_norm, permute, gate_and_permute, linear_proj
        let l0_cpu = &model.weights.layers[0];
        let l0_gpu = &gpu_model.layers[0];
        let cpu_xn0 = magi2_rms_norm_cpu(
            &cpu_mix,
            seq_len,
            c,
            Some(&l0_cpu.attention.pre_norm),
            &ctx.sizes,
            MAGI2_NORM_EPS,
        )
        .unwrap();
        let xn0_buf = dev.empty_f32(seq_len * c);
        gpu_model.launch_rms_norm(
            &mixed,
            Some(&l0_gpu.attention.pre_norm),
            &row_mod_buf,
            &xn0_buf,
            seq_len,
            c,
            true,
        );
        let g_xn0 = dev.read_f32(&xn0_buf).unwrap();
        let xn0_d = cpu_xn0
            .iter()
            .zip(&g_xn0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(xn0_d < 1e-4, "l0 pre_norm max_diff={xn0_d}");

        let cpu_g0 = l0_cpu
            .attention
            .linear_g
            .forward(&cpu_xn0, seq_len, &ctx.sizes)
            .unwrap();
        let g0_buf = dev.empty_f32(seq_len * nh_q);
        l0_gpu
            .attention
            .linear_g
            .forward(&dev, &xn0_buf, &g0_buf, &scratch, seq_len, &ctx.sizes);
        let g_g0 = dev.read_f32(&g0_buf).unwrap();
        let g0_d = cpu_g0
            .iter()
            .zip(&g_g0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(g0_d < 1e-4, "l0 linear_g max_diff={g0_d}");

        let q_sz = nh_q * hd;
        let kv_sz = nh_kv * hd;
        let cpu_qkv0 = l0_cpu
            .attention
            .linear_qkv
            .forward(&cpu_xn0, seq_len, &ctx.sizes)
            .unwrap();
        let qkv0_buf = dev.empty_f32(seq_len * (q_sz + 2 * kv_sz));
        l0_gpu
            .attention
            .linear_qkv
            .forward(&dev, &xn0_buf, &qkv0_buf, &scratch, seq_len, &ctx.sizes);
        let g_qkv0 = dev.read_f32(&qkv0_buf).unwrap();
        let qkv0_d = cpu_qkv0
            .iter()
            .zip(&g_qkv0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(qkv0_d < 1e-4, "l0 linear_qkv max_diff={qkv0_d}");

        let perm_buf = dev.create_u32(&ctx.perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let inv_perm_buf =
            dev.create_u32(&ctx.inv_perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let mut cpu_gated = vec![0.0f32; seq_len * q_sz];
        for (sorted, &orig) in ctx.perm.iter().enumerate() {
            for h in 0..nh_q {
                let gate = sigmoid(cpu_g0[sorted * nh_q + h]);
                for d in 0..hd {
                    cpu_gated[(sorted * nh_q + h) * hd + d] =
                        cpu_attn[(orig * nh_q + h) * hd + d] * gate;
                }
            }
        }
        let gated_buf = dev.empty_f32(seq_len * q_sz);
        let (gx, gy) = grid_2d(seq_len * q_sz, wg);
        unsafe {
            magi2_gate_and_permute_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(wg),
                attn_buf.as_arg(),
                g0_buf.as_arg(),
                perm_buf.as_arg(),
                gated_buf.as_arg(),
                (seq_len * q_sz) as u32,
                nh_q as u32,
                hd as u32,
            );
        }
        dev.record_launch();
        let g_gated = dev.read_f32(&gated_buf).unwrap();
        let gated_d = cpu_gated
            .iter()
            .zip(&g_gated)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gated_d < 1e-4, "gate_and_permute max_diff={gated_d}");

        let mut cpu_unp = vec![0.0f32; seq_len * q_sz];
        for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
            cpu_unp[orig * q_sz..(orig + 1) * q_sz]
                .copy_from_slice(&cpu_gated[sorted * q_sz..(sorted + 1) * q_sz]);
        }
        let unp_buf = dev.empty_f32(seq_len * q_sz);
        gpu_model.launch_permute_rows(&gated_buf, &inv_perm_buf, &unp_buf, seq_len, q_sz);
        let g_unp = dev.read_f32(&unp_buf).unwrap();
        let unp_d = cpu_unp
            .iter()
            .zip(&g_unp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(unp_d < 1e-5, "permute_rows max_diff={unp_d}");

        // Compare full forward outputs
        let gpu_out = gpu_model
            .forward(&latents, &text, &coords, &modality, &t_feats, t_dim, valid)
            .unwrap();
        assert_eq!(gpu_out.len(), cpu_out.len());
        let mut max_diff = 0.0f32;
        for (i, (&c_v, &g_v)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            let d = (c_v - g_v).abs();
            max_diff = max_diff.max(d);
            assert!(
                d < 2e-3,
                "MAGI-2 CPU-vs-GPU mismatch at {i}: cpu={c_v} gpu={g_v} diff={d}"
            );
        }
        eprintln!("MAGI-2 synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
    }

    #[test]
    fn magi2_dit_synthetic_profile_when_enabled() {
        if std::env::var_os("DUBU_MAGI2_PROFILE").is_none() {
            return;
        }
        let Some(dev) = try_test_device() else {
            return;
        };
        let cfg = Magi2Config::tiny_for_test();
        let model = Magi2Model::synthetic_for_test(cfg.clone(), 0xFEED_1234).unwrap();
        let gpu_model =
            GpuMagi2Model::from_host(dev.clone(), &model, GpuWeightFormat::F32).unwrap();
        let (rows, nh, ne, tk, dh, de) = (256usize, 16usize, 64usize, 8usize, 64usize, 32usize);
        let x_moe = dev.create_f32(
            &(0..rows * nh * dh)
                .map(|i| ((i as f32) * 0.013).sin() * 0.2)
                .collect::<Vec<_>>(),
        );
        let r_w = dev.create_f32(
            &(0..nh * ne * dh)
                .map(|i| ((i as f32) * 0.017).cos() * 0.1)
                .collect::<Vec<_>>(),
        );
        let e_b = dev.create_f32(&vec![0.0f32; nh * ne]);
        let w_gu = dev.create_f32(
            &(0..nh * ne * 2 * de * dh)
                .map(|i| ((i as f32) * 0.007).sin() * 0.05)
                .collect::<Vec<_>>(),
        );
        let w_dn = dev.create_f32(
            &(0..nh * ne * dh * de)
                .map(|i| ((i as f32) * 0.011).cos() * 0.05)
                .collect::<Vec<_>>(),
        );
        let out_moe = dev.empty_f32(rows * nh * dh);
        let moe_dim = dev
            .profile
            .plane_dim
            .min(32)
            .min(dev.max_units_per_cube)
            .max(1);
        let run_moe = |dim: u32| {
            unsafe {
                magi2_moe_forward_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(rows as u32, nh as u32, 1),
                    CubeDim::new_1d(dim),
                    x_moe.as_arg(),
                    r_w.as_arg(),
                    e_b.as_arg(),
                    w_gu.as_arg(),
                    w_dn.as_arg(),
                    out_moe.as_arg(),
                    rows as u32,
                    nh as u32,
                    ne as u32,
                    tk as u32,
                    dh as u32,
                    de as u32,
                    5.16f32,
                );
            }
            dev.record_launch();
            let _ = cubecl::future::block_on(dev.client.sync());
        };
        // Warmup + measure Wave32 vs serial 1-thread baseline
        run_moe(moe_dim);
        let mut t_w32 = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            run_moe(moe_dim);
            t_w32.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t_w32.sort_by(f64::total_cmp);
        let t_s0 = std::time::Instant::now();
        run_moe(1);
        let s1_ms = t_s0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "MAGI-2 MoE [rows={rows}, h={nh}, E={ne}, topk={tk}, dh={dh}, de={de}]: serial_1t={s1_ms:.2}ms wave{moe_dim}_med={:.2}ms speedup={:.2}x",
            t_w32[1],
            s1_ms / t_w32[1].max(1e-6)
        );

        // Compare F32 vs FP8 E4M3 (sc*256 bit-exact) vs W8A8 INT8 MoE experts
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            run_moe(moe_dim);
            let moe_ref = dev.read_f32(&out_moe).unwrap();
            let moe_ref_norm = moe_ref
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let w_gu_h: Vec<f32> = (0..nh * ne * 2 * de * dh)
                .map(|i| ((i as f32) * 0.007).sin() * 0.05)
                .collect();
            let w_dn_h: Vec<f32> = (0..nh * ne * dh * de)
                .map(|i| ((i as f32) * 0.011).cos() * 0.05)
                .collect();
            let f32_mb = (w_gu_h.len() + w_dn_h.len()) as f64 * 4.0 / (1024.0 * 1024.0);

            let (gu_fp8, sgu_fp8) = encode_fp8_e4m3_rows(&w_gu_h, nh * ne * 2 * de, dh).unwrap();
            let (dn_fp8, sdn_fp8) = encode_fp8_e4m3_rows(&w_dn_h, nh * ne * dh, de).unwrap();
            let gu_fp8_d = dev.create_u32(&gu_fp8);
            let sgu_fp8_d = dev.create_f32(&sgu_fp8);
            let dn_fp8_d = dev.create_u32(&dn_fp8);
            let sdn_fp8_d = dev.create_f32(&sdn_fp8);
            let out_fp8_d = dev.empty_f32(rows * nh * dh);
            let ran_fp8 = magi2_speed_hip::try_moe_fp8(
                &dev, &x_moe, &r_w, &e_b, &gu_fp8_d, &sgu_fp8_d, &dn_fp8_d, &sdn_fp8_d, &out_fp8_d,
                rows, nh, ne, tk, dh, de, 5.16,
            )
            .unwrap();
            let _ = cubecl::future::block_on(dev.client.sync());
            if ran_fp8 {
                let mut t8 = Vec::new();
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    let _ = magi2_speed_hip::try_moe_fp8(
                        &dev, &x_moe, &r_w, &e_b, &gu_fp8_d, &sgu_fp8_d, &dn_fp8_d, &sdn_fp8_d,
                        &out_fp8_d, rows, nh, ne, tk, dh, de, 5.16,
                    )
                    .unwrap();
                    let _ = cubecl::future::block_on(dev.client.sync());
                    t8.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                t8.sort_by(f64::total_cmp);
                let out8 = dev.read_f32(&out_fp8_d).unwrap();
                let rel8 = moe_ref
                    .iter()
                    .zip(&out8)
                    .map(|(a, b)| ((*a - *b) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / moe_ref_norm;
                let fp8_mb = (gu_fp8.len() + dn_fp8.len() + sgu_fp8.len() + sdn_fp8.len()) as f64
                    * 4.0
                    / (1024.0 * 1024.0);
                assert!(
                    out8.iter().all(|v| v.is_finite()) && rel8 < 0.08,
                    "MoE FP8 rel_l2={rel8}"
                );
                eprintln!(
                    "MAGI-2 MoE FP8 E4M3 (sc*256): {:.2}ms ({fp8_mb:.2} MB vs F32 {f32_mb:.2} MB, {:.1}% smaller, {:.2}x vs F32-wave{moe_dim}, rel_l2={rel8:.4})",
                    t8[1],
                    (1.0 - fp8_mb / f32_mb) * 100.0,
                    t_w32[1] / t8[1].max(1e-6)
                );
            }

            let (gu_i8, sgu_i8) = encode_w8_int8_rows(&w_gu_h, nh * ne * 2 * de, dh).unwrap();
            let (dn_i8, sdn_i8) = encode_w8_int8_rows(&w_dn_h, nh * ne * dh, de).unwrap();
            let gu_i8_d = dev.create_u32(&gu_i8);
            let sgu_i8_d = dev.create_f32(&sgu_i8);
            let dn_i8_d = dev.create_u32(&dn_i8);
            let sdn_i8_d = dev.create_f32(&sdn_i8);
            let out_i8_d = dev.empty_f32(rows * nh * dh);
            let ran_i8 = magi2_speed_hip::try_moe_w8(
                &dev, &x_moe, &r_w, &e_b, &gu_i8_d, &sgu_i8_d, &dn_i8_d, &sdn_i8_d, &out_i8_d,
                rows, nh, ne, tk, dh, de, 5.16,
            )
            .unwrap();
            let _ = cubecl::future::block_on(dev.client.sync());
            if ran_i8 {
                let mut ti = Vec::new();
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    let _ = magi2_speed_hip::try_moe_w8(
                        &dev, &x_moe, &r_w, &e_b, &gu_i8_d, &sgu_i8_d, &dn_i8_d, &sdn_i8_d,
                        &out_i8_d, rows, nh, ne, tk, dh, de, 5.16,
                    )
                    .unwrap();
                    let _ = cubecl::future::block_on(dev.client.sync());
                    ti.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ti.sort_by(f64::total_cmp);
                let outi = dev.read_f32(&out_i8_d).unwrap();
                let reli = moe_ref
                    .iter()
                    .zip(&outi)
                    .map(|(a, b)| ((*a - *b) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / moe_ref_norm;
                let i8_mb = (gu_i8.len() + dn_i8.len() + sgu_i8.len() + sdn_i8.len()) as f64 * 4.0
                    / (1024.0 * 1024.0);
                assert!(
                    outi.iter().all(|v| v.is_finite()) && reli < 0.08,
                    "MoE W8A8 rel_l2={reli}"
                );
                eprintln!(
                    "MAGI-2 MoE W8A8 INT8 (i32 acc): {:.2}ms ({i8_mb:.2} MB vs F32 {f32_mb:.2} MB, {:.1}% smaller, {:.2}x vs F32-wave{moe_dim}, rel_l2={reli:.4})",
                    ti[1],
                    (1.0 - i8_mb / f32_mb) * 100.0,
                    t_w32[1] / ti[1].max(1e-6)
                );
            }
        }

        // Profile mhc_pre (4-stream Sinkhorn-Knopp) on synthetic model shape
        let seq = 256usize;
        let n_st = cfg.mhc_config.num_stream;
        let c = cfg.hidden_size;
        let w = cfg.wide_dim();
        let streams = dev.create_f32(&vec![0.1f32; seq * w]);
        let row_mod = dev.create_u32(&vec![0u32; seq]);
        let h_norm = dev.empty_f32(seq * w);
        let h_raw = dev.empty_f32(seq * (n_st * n_st + 2 * n_st));
        let h_post = dev.empty_f32(seq * n_st);
        let h_res = dev.empty_f32(seq * n_st * n_st);
        let mixed = dev.empty_f32(seq * c);
        let scratch = GpuGemmScratch::new(&dev, seq, w.max(64), w.max(128));
        let sizes = [seq, 0, 0];
        let run_mhc = || {
            gpu_model.launch_mhc_pre(
                &gpu_model.layers[0].mhc_attn,
                &streams,
                &row_mod,
                &h_norm,
                &h_raw,
                &h_post,
                &h_res,
                &mixed,
                &scratch,
                seq,
                &sizes,
            );
            let _ = cubecl::future::block_on(dev.client.sync());
        };
        run_mhc();
        let mut t_mhc = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            run_mhc();
            t_mhc.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t_mhc.sort_by(f64::total_cmp);
        eprintln!(
            "MAGI-2 mHC_pre [seq={seq}, n={n_st}, C={c}]: warm_med={:.2}ms",
            t_mhc[1]
        );

        // Attention with sinks [seq=256, q=64, kv=8, hd=128]
        let (a_seq, nh_q, nh_kv, hd) = (256usize, 64usize, 8usize, 128usize);
        let qa = dev.create_f32(&vec![0.05f32; a_seq * nh_q * hd]);
        let ka = dev.create_f32(&vec![0.05f32; a_seq * nh_kv * hd]);
        let va = dev.create_f32(&vec![0.05f32; a_seq * nh_kv * hd]);
        let sinks = dev.create_f32(&vec![0.0f32; nh_q]);
        let oa = dev.empty_f32(a_seq * nh_q * hd);
        let adim = (hd as u32)
            .max(dev.profile.plane_dim.min(32))
            .min(dev.max_units_per_cube);
        let run_attn = || {
            unsafe {
                magi2_attention_with_sinks_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(a_seq as u32, nh_q as u32, 1),
                    CubeDim::new_1d(adim),
                    qa.as_arg(),
                    ka.as_arg(),
                    va.as_arg(),
                    sinks.as_arg(),
                    oa.as_arg(),
                    a_seq as u32,
                    a_seq as u32,
                    nh_q as u32,
                    nh_kv as u32,
                    hd as u32,
                    1.0f32 / (hd as f32).sqrt(),
                );
            }
            dev.record_launch();
            let _ = cubecl::future::block_on(dev.client.sync());
        };
        run_attn();
        let mut t_at = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            run_attn();
            t_at.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t_at.sort_by(f64::total_cmp);
        eprintln!(
            "MAGI-2 Attn+Sinks [seq={a_seq}, Q={nh_q}, KV={nh_kv}, hd={hd}]: warm_med={:.2}ms",
            t_at[1]
        );

        // Hoisted RoPE & SwiGLU7 micro-benchmarks
        let rope_dim = 96usize;
        let rope_tab = dev.create_f32(&vec![0.5f32; a_seq * rope_dim]);
        let half_r = rope_dim / 2;
        let wg = dev.cube_dim_1d(256);
        let (rx, ry) = grid_2d(a_seq * half_r, wg);
        let run_rope = || {
            unsafe {
                magi2_rope_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(rx, ry, 1),
                    CubeDim::new_1d(wg),
                    qa.as_arg(),
                    rope_tab.as_arg(),
                    (a_seq * half_r) as u32,
                    nh_q as u32,
                    hd as u32,
                    rope_dim as u32,
                );
            }
            dev.record_launch();
            let _ = cubecl::future::block_on(dev.client.sync());
        };
        run_rope();
        let t_r0 = std::time::Instant::now();
        for _ in 0..5 {
            run_rope();
        }
        eprintln!(
            "MAGI-2 RoPE hoisted [seq={a_seq}, Q={nh_q}, hd={hd}]: avg={:.3}ms",
            t_r0.elapsed().as_secs_f64() * 1e3 / 5.0
        );

        let (sw_rows, sw_d) = (256usize, 16384usize);
        let sw_in = dev.create_f32(&vec![0.3f32; sw_rows * 2 * sw_d]);
        let sw_out = dev.empty_f32(sw_rows * sw_d);
        magi2_swiglu7_gpu(&dev, &sw_in, &sw_out, sw_rows, sw_d);
        let _ = cubecl::future::block_on(dev.client.sync());
        let t_sw = std::time::Instant::now();
        for _ in 0..5 {
            magi2_swiglu7_gpu(&dev, &sw_in, &sw_out, sw_rows, sw_d);
            let _ = cubecl::future::block_on(dev.client.sync());
        }
        eprintln!(
            "MAGI-2 SwiGLU7 [rows={sw_rows}, d={sw_d}]: avg={:.3}ms",
            t_sw.elapsed().as_secs_f64() * 1e3 / 5.0
        );

        // Production-scale F32 vs FP8 E4M3FN (sc*256 bit-exact) vs W8A8 INT8 linear benchmark
        #[cfg(all(feature = "hip", target_os = "linux"))]
        for (m, n, k) in [(512usize, 6144usize, 6144usize), (512, 16384, 6144)] {
            let x_h: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.0017).sin() * 0.25)
                .collect();
            let w_h: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.0013).cos() * 0.08)
                .collect();
            let x_d = dev.create_f32(&x_h);
            let w_f32_d = dev.create_f32(&w_h);
            let y_f32_d = dev.empty_f32(m * n);
            let gflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / 1e9;

            // F32 reference
            dubu_kernels::kernels::gemm::gemm_f32(&dev, &w_f32_d, &x_d, &y_f32_d, m, n, k);
            let _ = cubecl::future::block_on(dev.client.sync());
            let mut tf = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                dubu_kernels::kernels::gemm::gemm_f32(&dev, &w_f32_d, &x_d, &y_f32_d, m, n, k);
                let _ = cubecl::future::block_on(dev.client.sync());
                tf.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            tf.sort_by(f64::total_cmp);
            let y_ref = dev.read_f32(&y_f32_d).unwrap();
            let ref_norm = y_ref
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>()
                .sqrt();

            // FP8 E4M3FN (sc*256 bit-exact)
            let (fp8_p, fp8_s) = encode_fp8_e4m3_rows(&w_h, n, k).unwrap();
            let w_fp8_d = dev.create_u32(&fp8_p);
            let s_fp8_d = dev.create_f32(&fp8_s);
            let y_fp8_d = dev.empty_f32(m * n);
            let ran_fp8 =
                magi2_speed_hip::try_fp8_gemm(&dev, &x_d, &w_fp8_d, &s_fp8_d, &y_fp8_d, m, n, k)
                    .unwrap();
            let _ = cubecl::future::block_on(dev.client.sync());
            if ran_fp8 {
                let mut t8 = Vec::new();
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    let _ = magi2_speed_hip::try_fp8_gemm(
                        &dev, &x_d, &w_fp8_d, &s_fp8_d, &y_fp8_d, m, n, k,
                    )
                    .unwrap();
                    let _ = cubecl::future::block_on(dev.client.sync());
                    t8.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                t8.sort_by(f64::total_cmp);
                let y8 = dev.read_f32(&y_fp8_d).unwrap();
                let rel8 = y_ref
                    .iter()
                    .zip(&y8)
                    .map(|(a, b)| ((*a - *b) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / ref_norm.max(1e-12);
                assert!(
                    y8.iter().all(|v| v.is_finite()) && rel8 < 0.08,
                    "FP8 rel_l2={rel8}"
                );
                eprintln!(
                    "MAGI-2 Linear [{m}x{n}x{k}] FP8 E4M3 (sc*256): {:.2}ms ({:.2} TFLOPS, {:.1} MB, rel_l2={rel8:.4}) vs F32 {:.2}ms ({:.2} TFLOPS, {:.1} MB, {:.2}x speedup)",
                    t8[1],
                    gflops / t8[1],
                    (fp8_p.len() * 4 + fp8_s.len() * 4) as f64 / (1024.0 * 1024.0),
                    tf[1],
                    gflops / tf[1],
                    (w_h.len() * 4) as f64 / (1024.0 * 1024.0),
                    tf[1] / t8[1]
                );
            }

            // W8A8 INT8
            let (i8_p, i8_s) = encode_w8_int8_rows(&w_h, n, k).unwrap();
            let w_i8_d = dev.create_u32(&i8_p);
            let s_i8_d = dev.create_f32(&i8_s);
            let y_i8_d = dev.empty_f32(m * n);
            let ran_i8 =
                magi2_speed_hip::try_w8a8_gemm(&dev, &x_d, &w_i8_d, &s_i8_d, &y_i8_d, m, n, k)
                    .unwrap();
            let _ = cubecl::future::block_on(dev.client.sync());
            if ran_i8 {
                let mut ti = Vec::new();
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    let _ = magi2_speed_hip::try_w8a8_gemm(
                        &dev, &x_d, &w_i8_d, &s_i8_d, &y_i8_d, m, n, k,
                    )
                    .unwrap();
                    let _ = cubecl::future::block_on(dev.client.sync());
                    ti.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ti.sort_by(f64::total_cmp);
                let yi = dev.read_f32(&y_i8_d).unwrap();
                let reli = y_ref
                    .iter()
                    .zip(&yi)
                    .map(|(a, b)| ((*a - *b) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / ref_norm.max(1e-12);
                assert!(
                    yi.iter().all(|v| v.is_finite()) && reli < 0.05,
                    "W8A8 rel_l2={reli}"
                );
                eprintln!(
                    "MAGI-2 Linear [{m}x{n}x{k}] W8A8 INT8: {:.2}ms ({:.2} TFLOPS, {:.1} MB, rel_l2={reli:.4}) vs F32 {:.2}ms ({:.2}x speedup)",
                    ti[1],
                    gflops / ti[1],
                    (i8_p.len() * 4 + i8_s.len() * 4) as f64 / (1024.0 * 1024.0),
                    tf[1],
                    tf[1] / ti[1]
                );
            }
        }
    }

    #[test]
    fn fp8_e4m3_x256_decode_is_bit_exact_across_all_254_finite_bytes() {
        for b in 0u8..=255u8 {
            if (b & 0x7F) == 0x7F {
                assert_eq!(decode_fp8_e4m3_byte(b), 0.0);
                assert_eq!(fp8_e4m3_to_f16_x256_bits(b), 0);
                continue;
            }
            let ref_v = decode_fp8_e4m3_byte(b);
            let h_bits = fp8_e4m3_to_f16_x256_bits(b);
            let f16_v = half::f16::from_bits(h_bits).to_f32();
            assert_eq!(
                f16_v * 256.0,
                ref_v,
                "E4M3FN byte 0x{b:02x} mismatch: got {} vs {ref_v}",
                f16_v * 256.0
            );
        }
    }

    #[test]
    fn teacache_step_reuse_respects_threshold_and_max_skips() {
        use crate::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};
        let cfg = Magi2Config::tiny_for_test();
        let model = Magi2Model::synthetic_for_test(cfg.clone(), 0xCA0E).unwrap();
        let Some(dev) = try_test_device() else {
            return;
        };
        let gpu = GpuMagi2Model::from_host(dev, &model, GpuWeightFormat::F32).unwrap();
        let modality = vec![MODALITY_VIDEO, MODALITY_AUDIO, MODALITY_TEXT];
        let valid = 3usize;
        let out_c = cfg.out_channels();
        let lat: Vec<f32> = (0..3 * out_c).map(|i| (i as f32) * 0.05).collect();
        let text: Vec<f32> = (0..cfg.text_in_channels)
            .map(|i| (i as f32) * 0.02)
            .collect();
        let coords = vec![0.0f32; 3 * 10];
        let t_dim = cfg.head_dim;
        let tf0 = vec![1.0f32; 3 * t_dim];
        let tf1: Vec<f32> = tf0.iter().map(|v| v + 0.01).collect(); // small rel L1 -> hit
        let tf2: Vec<f32> = tf0.iter().map(|v| v + 0.02).collect(); // hits max_consecutive_skips=1 -> miss
        let tf3 = vec![1.0f32; 3 * t_dim]; // last step unconditional -> miss

        let mut cache = TeaCacheHostState::new(TeaCacheConfig::balanced());
        let (o0, r0) = gpu
            .forward_with_teacache(
                &lat, &text, &coords, &modality, &tf0, t_dim, valid, 0, 4, &mut cache,
            )
            .unwrap();
        let (o1, r1) = gpu
            .forward_with_teacache(
                &lat, &text, &coords, &modality, &tf1, t_dim, valid, 1, 4, &mut cache,
            )
            .unwrap();
        let (_o2, r2) = gpu
            .forward_with_teacache(
                &lat, &text, &coords, &modality, &tf2, t_dim, valid, 2, 4, &mut cache,
            )
            .unwrap();
        let (_o3, r3) = gpu
            .forward_with_teacache(
                &lat, &text, &coords, &modality, &tf3, t_dim, valid, 3, 4, &mut cache,
            )
            .unwrap();

        assert!(!r0, "step 0 must compute");
        assert!(r1, "step 1 small delta must hit TeaCache");
        let tc_diff = o0
            .iter()
            .zip(&o1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            tc_diff < 1e-6,
            "reused step with identical latents must match step 0 (diff={tc_diff})"
        );
        assert!(!r2, "step 2 exceeds max_consecutive_skips=1");
        assert!(!r3, "final step must compute unconditionally");
        assert_eq!(cache.stats().cache_hits, 1);
        assert_eq!(cache.stats().cache_misses, 3);
    }
}
