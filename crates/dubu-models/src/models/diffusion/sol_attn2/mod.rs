//! Sol-Attn2 (`arXiv:2612.45446v1`, December 2026) unified block-sparse & quantized
//! bidirectional attention for video and high-resolution image diffusion transformers.
//!
//! Combines:
//! - Single-pass **exact-or-approximate** block routing (`tau_i = mu_i + beta * sigma_i`):
//!   unselected KV blocks fold `(s_tilde_ij + log(B_k), V_bar_j)` in O(1) instead of dropping.
//! - **Approximation-as-smoothing**: quantized residual logits center on the coarse block
//!   score `s_tilde_ij`, shrinking dynamic range before 8-bit or NVFP4 quantization.
//! - **Sol-Exp** direct NVFP4/E4M3-subnormal softmax mapping (`sol_exp.rs`, Eqs. 7–11).
//! - Fast Walsh-Hadamard transform (FWHT) outlier rotation and balanced `4x4x4`
//!   spatiotemporal cube reordering (`cpu.rs`).

use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::{
    GpuRadialSchedule, bidirectional_attention_gpu, radial_bidirectional_attention_gpu,
};
use dubu_kernels::kernels::{Device, GpuBuffer};

mod cpu;
mod sol_exp;
#[cfg(test)]
mod tests;

pub use cpu::{
    block_sparse_keep_or_drop_cpu, fwht_inplace, reorder_spatiotemporal_cubes_4x4x4,
    sol_attn2_attention_cpu,
};
pub use sol_exp::{
    NVFP4_E2M1_TABLE, SOL_EXP_ALPHA, SOL_EXP_C0, SOL_EXP_GROUP_SIZE, SOL_EXP_LOG2_E,
    e2m1_code_to_f32, pack_nvfp4_u32_8, pack_sol_exp_e4m3_subnormal, sol_exp_decode_prob_e2m1,
    sol_exp_e2m1_code_from_u, sol_exp_folded_intercept, sol_exp_softmax_group16,
    ue4m3_decode_scale, ue4m3_encode_group_scale, ue4m3_encode_normal_scale, unpack_nvfp4_u32_8,
};

/// Logit/probability quantization mode for selected Sol-Attn2 blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolAttn2QuantMode {
    /// Exact FP32/FP16 softmax on selected blocks with O(1) pooled unselected blocks.
    #[default]
    Fp16Exact,
    /// Approximation-as-smoothing with symmetric 8-bit residual logit quantization.
    Int8Residual,
    /// Sol-Exp direct NVFP4 (E2M1 + UE4M3 group-16 + E4M3 subnormal packing) softmax.
    Nvfp4SolExp,
}

/// Configuration for Sol-Attn2 bidirectional diffusion attention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolAttn2Config {
    /// Query tile size (`64` or `128`).
    pub block_q: usize,
    /// Key/value tile size (default `64`).
    pub block_k: usize,
    /// Dynamic routing threshold multiplier in `tau_i = mu_i + beta * sigma_i`.
    pub beta: f32,
    /// Apply normalized FWHT outlier rotation to `Q` and `K` before quantization.
    pub hadamard_rotate: bool,
    /// Quantization mode for selected blocks.
    pub quant_mode: SolAttn2QuantMode,
    /// Bypass Sol-Attn2 to dense attention when `seq_len < min_seq_len` (default `4096`).
    pub min_seq_len: usize,
}

impl Default for SolAttn2Config {
    fn default() -> Self {
        Self {
            block_q: 128,
            block_k: 64,
            beta: 0.5,
            hadamard_rotate: true,
            quant_mode: SolAttn2QuantMode::Fp16Exact,
            min_seq_len: 4096,
        }
    }
}

impl SolAttn2Config {
    /// Parse opt-in runtime configuration from raw `DUBU_SOL_ATTN2` and `DUBU_SOL_ATTN2_BETA` values.
    pub fn parse_env(enabled: Option<&str>, raw_beta: Option<&str>) -> Option<Self> {
        let on = matches!(
            enabled?.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        );
        if !on {
            return None;
        }
        let mut cfg = Self::default();
        if let Some(raw) = raw_beta
            && let Ok(beta) = raw.trim().parse::<f32>()
            && beta.is_finite()
        {
            cfg.beta = beta;
        }
        Some(cfg)
    }

    /// Parse opt-in runtime configuration from `DUBU_SOL_ATTN2` and `DUBU_SOL_ATTN2_BETA`.
    pub fn from_env() -> Option<Self> {
        let enabled = std::env::var("DUBU_SOL_ATTN2").ok();
        let beta = std::env::var("DUBU_SOL_ATTN2_BETA").ok();
        Self::parse_env(enabled.as_deref(), beta.as_deref())
    }

    /// Returns `true` when `seq_len` meets the minimum length for Sol-Attn2 activation.
    pub fn should_activate(&self, seq_len: usize) -> bool {
        seq_len >= self.min_seq_len && self.block_q > 0 && self.block_k > 0
    }
}

/// Telemetry counters returned by Sol-Attn2 execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SolAttn2Stats {
    pub total_blocks: usize,
    pub exact_blocks: usize,
    pub approx_blocks: usize,
    pub sparsity: f64,
    pub bypassed_short_seq: bool,
}

/// Unified attention mode selector for native diffusion transformers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum DiffusionAttentionMode {
    /// Exact dense WMMA / FlashAttention-2 (default).
    #[default]
    Dense,
    /// Opt-in CSR block-sparse Radial Attention schedule.
    Radial,
    /// Opt-in Sol-Attn2 (`arXiv:2612.45446v1`) dynamic exact-or-approximate attention.
    SolAttn2(SolAttn2Config),
}

impl DiffusionAttentionMode {
    /// Resolve default opt-in attention mode from environment (`DUBU_SOL_ATTN2=1`).
    pub fn from_env() -> Self {
        if let Some(cfg) = SolAttn2Config::from_env() {
            Self::SolAttn2(cfg)
        } else {
            Self::Dense
        }
    }
}

/// Unified GPU bidirectional attention dispatch for `MiniMaxH3`, `Flux3`, and `Krea2`.
///
/// Honors `radial` when provided, otherwise dispatches opt-in `SolAttn2` to
/// `dubu_kernels::kernels::attention::sol_attn2_bidirectional_attention` when shape,
/// `min_seq_len`, and canonical `1/sqrt(head_dim)` scaling match (falling back cleanly to
/// dense WMMA FlashAttention otherwise). `Magi2` retains learned-sink attention separately.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_bidirectional_attention_gpu(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    prefix_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    mode: DiffusionAttentionMode,
    radial: Option<&GpuRadialSchedule>,
) {
    if let Some(sched) = radial {
        radial_bidirectional_attention_gpu(
            dev,
            q,
            k,
            v,
            out,
            m_q,
            m_kv,
            prefix_tokens,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            sched,
        );
        return;
    }
    if let DiffusionAttentionMode::SolAttn2(cfg) = mode
        && cfg.should_activate(m_q.min(m_kv))
        && m_q == m_kv
        && n_heads == n_kv_heads
        && dubu_kernels::kernels::attention::sol_attn2_shape_supported(
            m_q,
            n_heads,
            head_dim,
            cfg.block_k,
        )
        && (scale - 1.0f32 / (head_dim as f32).sqrt()).abs() <= 1e-6
    {
        let _used_hip = dubu_kernels::kernels::attention::sol_attn2_bidirectional_attention(
            dev,
            q,
            k,
            v,
            out,
            m_q,
            n_heads,
            head_dim,
            cfg.beta,
            cfg.block_k,
        );
        return;
    }
    bidirectional_attention_gpu(
        dev, q, k, v, out, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
    );
}
