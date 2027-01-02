//! Native CPU & GPU DiT engine and safetensors/GGUF loader for `krea-2-turbo`.
//!
//! Verified against pinned `krea2_turbo_bf16.safetensors` (`430` tensors: `256 BF16`, `174 F32`):
//! - `28` DiT blocks (`blocks.0..27`) + `2` `txtfusion.refiner_blocks` (`txt_dim = 2560`)
//! - `hidden_size = 6144`, GQA `48` Q / `12` KV heads × `head_dim = 128` (`wk/wv = [1536, 6144]`)
//! - Gated attention output (`attn.gate = [6144, 6144]` via `sigmoid(gate) * attn_out -> wo`)
//! - SwiGLU MLP (`mlp.gate/up = [16384, 6144]`, `mlp.down = [6144, 16384]`)
//! - Per-block modulation `blocks.i.mod.lin = [36864]` (`6 * 6144`) + shared `tproj.1 = [36864, 6144]`
//! - Per-head QK RMSNorm `qknorm.{qnorm,knorm}.scale = [128]`
//! - `first = [6144, 64]`, `last.linear = [64, 6144]`, `last.modulation.lin = [2, 6144]`

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::RectifiedFlowSchedule;
use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, StTensorMeta, add_inplace_gpu,
    apply_rotary_tables_cpu, build_joint_2d_rope_tables, concat_rows_gpu, copy_gpu,
    forward_shared_input, forward_swiglu_pair, read_gguf_f32_vec, read_safetensors_header,
    read_st_f32, rms_norm_modulate_gpu, rms_norm_rotary_tables_inplace_gpu, sigmoid_mul_chunked,
    sinusoidal_timestep_embedding,
};
use crate::models::diffusion::ops::{LinearLayer, rms_norm};
use crate::models::diffusion::sol_attn2::{
    DiffusionAttentionMode, dispatch_bidirectional_attention_gpu,
};
use crate::models::diffusion::teacache::{
    TaylorSeerConfig, TaylorSeerStats, TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState,
    TeaCacheHostState, TeaCacheStats, resolve_taylorseer_cache,
};
use dubu_core::gguf::{GgmlType, GgufFile, inspect_gguf_header};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, norm};

mod cpu;
mod gpu;
#[cfg(test)]
mod tests;

pub use cpu::{Krea2TurboDitModel, gqa_bidirectional_attention_cpu};
pub use gpu::{GpuKrea2DitBlock, GpuKrea2TextRefinerBlock, GpuKrea2TurboDitModel};

/// Architectural configuration for `krea-2-turbo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Krea2TurboConfig {
    pub hidden_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub patch_channels: usize,
    pub txt_dim: usize,
    pub txt_num_heads: usize,
    pub txt_mlp_hidden: usize,
    pub txt_refiner_blocks: usize,
    pub num_blocks: usize,
    pub time_embed_dim: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

impl Krea2TurboConfig {
    /// Production `krea2_turbo_bf16.safetensors` configuration (`28` DiT + `2` refiner blocks).
    pub fn krea2_turbo_bf16() -> Self {
        Self {
            hidden_size: 6144,
            num_q_heads: 48,
            num_kv_heads: 12,
            head_dim: 128,
            mlp_hidden: 16384,
            patch_channels: 64,
            txt_dim: 2560,
            txt_num_heads: 20,
            txt_mlp_hidden: 6912,
            txt_refiner_blocks: 2,
            num_blocks: 28,
            time_embed_dim: 256,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    /// Tiny GQA (`4` Q / `2` KV heads, `head_dim = 8`) config for fast unit parity tests.
    pub fn tiny_for_test() -> Self {
        Self {
            hidden_size: 32,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            mlp_hidden: 64,
            patch_channels: 8,
            txt_dim: 16,
            txt_num_heads: 2,
            txt_mlp_hidden: 32,
            txt_refiner_blocks: 2,
            num_blocks: 2,
            time_embed_dim: 16,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    /// Small GQA FlashAttention config (`4` Q / `2` KV heads, `head_dim = 64`, `hidden = 256`).
    pub fn tiny_flash_for_test() -> Self {
        Self {
            hidden_size: 256,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            mlp_hidden: 512,
            patch_channels: 32,
            txt_dim: 128,
            txt_num_heads: 2,
            txt_mlp_hidden: 256,
            txt_refiner_blocks: 1,
            num_blocks: 2,
            time_embed_dim: 64,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// Header-only validation report for a `krea-2-turbo` safetensors or GGUF checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Krea2TurboHeaderReport {
    pub path: String,
    pub format: String,
    pub total_tensors: usize,
    pub dit_blocks: usize,
    pub txt_refiner_blocks: usize,
    pub txt_layerwise_blocks: usize,
    pub has_first_and_last: bool,
    pub has_gated_attention: bool,
    pub has_gqa_kv: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a `krea-2-turbo` safetensors header without reading tensor weights.
pub fn inspect_krea2_turbo_safetensors(path: &Path) -> Result<Krea2TurboHeaderReport> {
    let (_, tensors) = read_safetensors_header(path)?;
    let mut dit_blocks = BTreeSet::new();
    let mut refiner_blocks = BTreeSet::new();
    let mut layerwise_blocks = BTreeSet::new();
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (name, meta) in &tensors {
        *dtype_counts.entry(meta.dtype.clone()).or_insert(0) += 1;
        if let Some(rest) = name.strip_prefix("blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            dit_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("txtfusion.refiner_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            refiner_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("txtfusion.layerwise_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            layerwise_blocks.insert(n);
        }
    }

    let has_gqa_kv = match (
        tensors.get("blocks.0.attn.wq.weight"),
        tensors.get("blocks.0.attn.wk.weight"),
    ) {
        (Some(wq), Some(wk)) if !wq.shape.is_empty() && !wk.shape.is_empty() => {
            wk.shape[0] < wq.shape[0]
        }
        _ => false,
    };

    Ok(Krea2TurboHeaderReport {
        path: path.display().to_string(),
        format: "safetensors".to_string(),
        total_tensors: tensors.len(),
        dit_blocks: dit_blocks.len(),
        txt_refiner_blocks: refiner_blocks.len(),
        txt_layerwise_blocks: layerwise_blocks.len(),
        has_first_and_last: tensors.contains_key("first.weight")
            && tensors.contains_key("last.linear.weight"),
        has_gated_attention: tensors.contains_key("blocks.0.attn.gate.weight"),
        has_gqa_kv,
        dtype_counts,
    })
}

/// Inspect a `krea-2-turbo` GGUF header without reading tensor weights.
pub fn inspect_krea2_turbo_gguf(path: &Path) -> Result<Krea2TurboHeaderReport> {
    let hdr = inspect_gguf_header(path)
        .map_err(|e| anyhow::anyhow!("inspect_gguf_header {}: {e}", path.display()))?;
    let mut dit_blocks = BTreeSet::new();
    let mut refiner_blocks = BTreeSet::new();
    let mut layerwise_blocks = BTreeSet::new();
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut has_first = false;
    let mut has_last = false;
    let mut has_gate = false;
    let mut wq_out = 0u64;
    let mut wk_out = 0u64;

    for (name_s, t) in &hdr.tensors {
        let dtype_str = GgmlType::from_u32(t.ggml_type)
            .map(|k| format!("{k:?}"))
            .unwrap_or_else(|_| format!("T{}", t.ggml_type));
        *dtype_counts.entry(dtype_str).or_insert(0) += 1;
        let name = name_s.as_str();
        if let Some(rest) = name.strip_prefix("blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            dit_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("txtfusion.refiner_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            refiner_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("txtfusion.layerwise_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            layerwise_blocks.insert(n);
        }
        if name == "first.weight" {
            has_first = true;
        } else if name == "last.linear.weight" {
            has_last = true;
        } else if name == "blocks.0.attn.gate.weight" {
            has_gate = true;
        } else if name == "blocks.0.attn.wq.weight" && t.dims.len() >= 2 {
            wq_out = t.dims[1];
        } else if name == "blocks.0.attn.wk.weight" && t.dims.len() >= 2 {
            wk_out = t.dims[1];
        }
    }

    Ok(Krea2TurboHeaderReport {
        path: path.display().to_string(),
        format: "gguf".to_string(),
        total_tensors: hdr.tensors.len(),
        dit_blocks: dit_blocks.len(),
        txt_refiner_blocks: refiner_blocks.len(),
        txt_layerwise_blocks: layerwise_blocks.len(),
        has_first_and_last: has_first && has_last,
        has_gated_attention: has_gate,
        has_gqa_kv: wk_out > 0 && wq_out > 0 && wk_out < wq_out,
        dtype_counts,
    })
}

// ============================================================================
// CPU Reference Implementation
// ============================================================================

/// Weights for one Krea-2 text refiner block (`txtfusion.refiner_blocks.i`).
#[derive(Debug, Clone)]
pub struct Krea2TextRefinerBlockWeights {
    pub prenorm: Vec<f32>,
    pub postnorm: Vec<f32>,
    pub qnorm: Vec<f32>,
    pub knorm: Vec<f32>,
    pub wq: LinearLayer,
    pub wk: LinearLayer,
    pub wv: LinearLayer,
    pub wo: LinearLayer,
    pub attn_gate: LinearLayer,
    pub mlp_gate: LinearLayer,
    pub mlp_up: LinearLayer,
    pub mlp_down: LinearLayer,
}

/// Weights for one Krea-2 DiT block (`blocks.i`, GQA + gated attention + SwiGLU + AdaLN mod).
#[derive(Debug, Clone)]
pub struct Krea2DitBlockWeights {
    pub prenorm: Vec<f32>,
    pub postnorm: Vec<f32>,
    pub mod_lin: Vec<f32>,
    pub qnorm: Vec<f32>,
    pub knorm: Vec<f32>,
    pub wq: LinearLayer,
    pub wk: LinearLayer,
    pub wv: LinearLayer,
    pub wo: LinearLayer,
    pub attn_gate: LinearLayer,
    pub mlp_gate: LinearLayer,
    pub mlp_up: LinearLayer,
    pub mlp_down: LinearLayer,
}

/// Complete host weights for `krea-2-turbo`.
#[derive(Debug, Clone)]
pub struct Krea2TurboWeights {
    pub first: LinearLayer,
    pub tmlp_0: LinearLayer,
    pub tmlp_2: LinearLayer,
    pub tproj_1: LinearLayer,
    pub txt_refiner_blocks: Vec<Krea2TextRefinerBlockWeights>,
    pub txtmlp_norm: Vec<f32>,
    pub txtmlp_1: LinearLayer,
    pub txtmlp_3: LinearLayer,
    pub blocks: Vec<Krea2DitBlockWeights>,
    pub last_norm: Vec<f32>,
    pub last_modulation: Vec<f32>,
    pub last_linear: LinearLayer,
}
