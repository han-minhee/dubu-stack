//! Native CPU & GPU DiT engine and GGUF/safetensors loader for `flux-3-image-klein`
//! (`f3-image-small`).
//!
//! Verified against pinned `flux-3-image-klein-Q8_0.gguf` (`359` tensors: `259 Q8_0`,
//! `86 F32`, `14 BF16`):
//! - `hidden_size = 3072`, `num_heads = 24`, `head_dim = 128`, `mlp_hidden = 9216`
//!   (`mlp_in = [18432, 3072]` SwiGLU `[gate, up]`, `mlp_out = [3072, 9216]`)
//! - `context_dim = 20480` (`txt_in`), `in_channels = 128` (`emb_in.image`, `final_layer.image.linear`)
//! - `dual_depth = 5` (`content_mode_blocks.image.0..4` + `txt_mode_blocks.0..4`)
//! - `single_depth = 28` (`single_blocks.0..27`)
//! - `flow_map = true` (`time_in` + `ref_time_in`), shared stream modulations
//!   (`early_stream_modulations.{image,txt}`, `single_stream_modulations.{image,txt}`)

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::RectifiedFlowSchedule;
use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, StTensorMeta, apply_rotary_tables_cpu,
    build_joint_2d_rope_tables, concat_rows_gpu, dequant_gguf_matrix_f32, forward_shared_input,
    layer_norm_dual_stream_modulate_gpu, read_gguf_f32_vec, read_safetensors_header, read_st_f32,
    residual_dual_stream_gated_add_gpu, rms_norm_rotary_tables_inplace_gpu,
    sinusoidal_timestep_embedding, split_gate_up_swiglu_gpu, split_rows_gpu,
};
use crate::models::diffusion::ops::{LinearLayer, rms_norm, single_stream_attention, swiglu_mlp};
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

pub use cpu::Flux3KleinDitModel;
pub use gpu::{GpuFlux3KleinDitModel, GpuFlux3StreamBlock, load_flux3_klein_gguf_host};

/// Architectural configuration for `flux-3-image-klein` (`f3-image-small`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux3KleinConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub context_dim: usize,
    pub in_channels: usize,
    pub dual_depth: usize,
    pub single_depth: usize,
    pub time_embed_dim: usize,
    pub flow_map: bool,
    pub has_image_cond: bool,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

impl Flux3KleinConfig {
    /// Production `f3-image-small` configuration verified against `flux-3-image-klein-Q8_0.gguf`.
    pub fn f3_image_small() -> Self {
        Self {
            hidden_size: 3072,
            num_heads: 24,
            head_dim: 128,
            mlp_hidden: 9216,
            context_dim: 20480,
            in_channels: 128,
            dual_depth: 5,
            single_depth: 28,
            time_embed_dim: 256,
            flow_map: true,
            has_image_cond: true,
            norm_eps: 1e-6,
            rope_theta: 2000.0,
        }
    }

    /// Tiny configuration for fast deterministic CPU-vs-GPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            hidden_size: 16,
            num_heads: 2,
            head_dim: 8,
            mlp_hidden: 32,
            context_dim: 24,
            in_channels: 8,
            dual_depth: 2,
            single_depth: 2,
            time_embed_dim: 16,
            flow_map: true,
            has_image_cond: false,
            norm_eps: 1e-6,
            rope_theta: 2000.0,
        }
    }

    /// Small FlashAttention-exercising test config (`head_dim = 64`, `hidden = 128`).
    pub fn tiny_flash_for_test() -> Self {
        Self {
            hidden_size: 128,
            num_heads: 2,
            head_dim: 64,
            mlp_hidden: 256,
            context_dim: 64,
            in_channels: 32,
            dual_depth: 1,
            single_depth: 2,
            time_embed_dim: 64,
            flow_map: true,
            has_image_cond: false,
            norm_eps: 1e-6,
            rope_theta: 2000.0,
        }
    }
}

/// Header-only validation report for a `flux-3-image-klein` GGUF or safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux3KleinHeaderReport {
    pub path: String,
    pub format: String,
    pub total_tensors: usize,
    pub dual_image_blocks: usize,
    pub dual_txt_blocks: usize,
    pub single_blocks: usize,
    pub has_flow_map_ref_time: bool,
    pub has_image_cond_stream: bool,
    pub has_txt_in: bool,
    pub has_final_layer: bool,
    pub model_name: Option<String>,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a `flux-3-image-klein` GGUF header without loading tensor payloads.
pub fn inspect_flux3_klein_gguf(path: &Path) -> Result<Flux3KleinHeaderReport> {
    let hdr = inspect_gguf_header(path)
        .map_err(|e| anyhow::anyhow!("inspect_gguf_header {}: {e}", path.display()))?;
    let mut img_blocks = BTreeSet::new();
    let mut txt_blocks = BTreeSet::new();
    let mut single_blocks = BTreeSet::new();
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut has_ref_time = false;
    let mut has_img_cond = false;
    let mut has_txt_in = false;
    let mut has_final = false;

    for (name_s, t) in &hdr.tensors {
        let name = name_s.as_str();
        let dtype_str = GgmlType::from_u32(t.ggml_type)
            .map(|k| format!("{k:?}"))
            .unwrap_or_else(|_| format!("T{}", t.ggml_type));
        *dtype_counts.entry(dtype_str).or_insert(0) += 1;
        if let Some(rest) = name.strip_prefix("content_mode_blocks.image.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            img_blocks.insert(n);
        } else if name.starts_with("content_mode_blocks.image_cond.") {
            has_img_cond = true;
        } else if let Some(rest) = name.strip_prefix("txt_mode_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            txt_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("single_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            single_blocks.insert(n);
        } else if name.starts_with("ref_time_in.") {
            has_ref_time = true;
        } else if name == "txt_in.weight" {
            has_txt_in = true;
        } else if name == "final_layer.image.linear.weight" {
            has_final = true;
        }
    }

    Ok(Flux3KleinHeaderReport {
        path: path.display().to_string(),
        format: "gguf".to_string(),
        total_tensors: hdr.tensors.len(),
        dual_image_blocks: img_blocks.len(),
        dual_txt_blocks: txt_blocks.len(),
        single_blocks: single_blocks.len(),
        has_flow_map_ref_time: has_ref_time,
        has_image_cond_stream: has_img_cond,
        has_txt_in,
        has_final_layer: has_final,
        model_name: hdr.get_str("model").map(str::to_string),
        dtype_counts,
    })
}

/// Inspect a `flux-3-image-klein` safetensors header without loading tensor payloads.
pub fn inspect_flux3_klein_safetensors(path: &Path) -> Result<Flux3KleinHeaderReport> {
    let (_, tensors) = read_safetensors_header(path)?;
    let mut img_blocks = BTreeSet::new();
    let mut txt_blocks = BTreeSet::new();
    let mut single_blocks = BTreeSet::new();
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut has_ref_time = false;
    let mut has_img_cond = false;
    let mut has_txt_in = false;
    let mut has_final = false;

    for (name, meta) in &tensors {
        *dtype_counts.entry(meta.dtype.clone()).or_insert(0) += 1;
        if let Some(rest) = name.strip_prefix("content_mode_blocks.image.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            img_blocks.insert(n);
        } else if name.starts_with("content_mode_blocks.image_cond.") {
            has_img_cond = true;
        } else if let Some(rest) = name.strip_prefix("txt_mode_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            txt_blocks.insert(n);
        } else if let Some(rest) = name.strip_prefix("single_blocks.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<usize>()
        {
            single_blocks.insert(n);
        } else if name.starts_with("ref_time_in.") {
            has_ref_time = true;
        } else if name == "txt_in.weight" {
            has_txt_in = true;
        } else if name == "final_layer.image.linear.weight" {
            has_final = true;
        }
    }

    Ok(Flux3KleinHeaderReport {
        path: path.display().to_string(),
        format: "safetensors".to_string(),
        total_tensors: tensors.len(),
        dual_image_blocks: img_blocks.len(),
        dual_txt_blocks: txt_blocks.len(),
        single_blocks: single_blocks.len(),
        has_flow_map_ref_time: has_ref_time,
        has_image_cond_stream: has_img_cond,
        has_txt_in,
        has_final_layer: has_final,
        model_name: None,
        dtype_counts,
    })
}

// ============================================================================
// CPU Reference Implementation
// ============================================================================

/// Weights for one Flux-3 stream block (used for `content_mode_blocks.image.i`,
/// `txt_mode_blocks.i`, and `single_blocks.i`).
#[derive(Debug, Clone)]
pub struct Flux3StreamBlockWeights {
    pub q_proj: LinearLayer,
    pub k_proj: LinearLayer,
    pub v_proj: LinearLayer,
    pub attn_out: LinearLayer,
    pub mlp_in: LinearLayer,
    pub mlp_out: LinearLayer,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
}

/// Complete host weights for `flux-3-image-klein`.
#[derive(Debug, Clone)]
pub struct Flux3KleinWeights {
    pub time_in_1: LinearLayer,
    pub time_in_2: LinearLayer,
    pub ref_time_in_1: Option<LinearLayer>,
    pub ref_time_in_2: Option<LinearLayer>,
    pub emb_in_image: LinearLayer,
    pub txt_in: LinearLayer,
    pub early_mod_image: LinearLayer,
    pub early_mod_txt: LinearLayer,
    pub single_mod_image: LinearLayer,
    pub single_mod_txt: LinearLayer,
    pub dual_image_blocks: Vec<Flux3StreamBlockWeights>,
    pub dual_txt_blocks: Vec<Flux3StreamBlockWeights>,
    pub single_blocks: Vec<Flux3StreamBlockWeights>,
    pub final_mod: LinearLayer,
    pub final_linear: LinearLayer,
}
