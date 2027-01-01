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
    bidirectional_attention_gpu, build_joint_2d_rope_tables, concat_rows_gpu,
    dequant_gguf_matrix_f32, forward_shared_input, layer_norm_dual_stream_modulate_gpu,
    read_gguf_f32_vec, read_safetensors_header, read_st_f32, residual_dual_stream_gated_add_gpu,
    rms_norm_rotary_tables_inplace_gpu, sinusoidal_timestep_embedding, split_gate_up_swiglu_gpu,
    split_rows_gpu,
};
use crate::models::diffusion::minimax_h3_ops::{
    LinearLayer, rms_norm, single_stream_attention, swiglu_mlp,
};
use crate::models::diffusion::teacache::{
    TaylorSeerConfig, TaylorSeerStats, TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState,
    TeaCacheHostState, TeaCacheStats, resolve_taylorseer_cache,
};
use dubu_core::gguf::{GgmlType, GgufFile, inspect_gguf_header};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, norm};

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

fn silu_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

fn layer_norm_adaln_cpu(
    x: &[f32],
    seq_len: usize,
    dim: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean = src.iter().sum::<f32>() / (dim as f32);
        let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            dst[c] = ((src[c] - mean) * inv_std) * (1.0 + scale[c]) + shift[c];
        }
    }
    out
}

fn gated_add_cpu(x: &mut [f32], y: &[f32], seq_len: usize, dim: usize, gate: &[f32]) {
    for t in 0..seq_len {
        for c in 0..dim {
            x[t * dim + c] += gate[c] * y[t * dim + c];
        }
    }
}

/// Host-executable reference `flux-3-image-klein` DiT model.
#[derive(Debug, Clone)]
pub struct Flux3KleinDitModel {
    pub config: Flux3KleinConfig,
    pub weights: Flux3KleinWeights,
}

impl Flux3KleinDitModel {
    pub fn new(config: Flux3KleinConfig, weights: Flux3KleinWeights) -> Self {
        Self { config, weights }
    }

    /// Execute one flow-matching / flow-map denoising step on CPU.
    ///
    /// - `img_tokens`: `[grid_h * grid_w, in_channels]`
    /// - `txt_tokens`: `[txt_len, context_dim]`
    /// - `timestep`: current diffusion timestep `t`
    /// - `ref_timestep`: reference target timestep `r` (used when `config.flow_map == true`)
    pub fn forward_step(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
    ) -> Result<Vec<f32>> {
        self.forward_step_cached(
            img_tokens,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            ref_timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one flow-matching / flow-map denoising step on CPU with optional TeaCache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_cached(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheHostState>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("flux3 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("flux3 sequence length overflow")?;
        let d = cfg.hidden_size;
        let eps = cfg.norm_eps;
        let expected_img = img_len
            .checked_mul(cfg.in_channels)
            .context("flux3 img_tokens size overflow")?;
        let expected_txt = txt_len
            .checked_mul(cfg.context_dim)
            .context("flux3 txt_tokens size overflow")?;
        let total_elems = total_len
            .checked_mul(d)
            .context("flux3 hidden size overflow")?;

        ensure!(img_tokens.len() == expected_img, "img_tokens len mismatch");
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");
        ensure!(
            self.weights.dual_image_blocks.len() == self.weights.dual_txt_blocks.len()
                && self.weights.dual_image_blocks.len() == cfg.dual_depth,
            "flux3 dual block count mismatch"
        );

        // 1. Timestep (+ flow-map reference timestep) embedding.
        let t_sin = sinusoidal_timestep_embedding(timestep, cfg.time_embed_dim, 10000.0);
        let t_h = silu_vec(&self.weights.time_in_1.forward(&t_sin, 1)?);
        let mut t_emb = self.weights.time_in_2.forward(&t_h, 1)?;
        if cfg.flow_map {
            let (Some(r1), Some(r2)) = (&self.weights.ref_time_in_1, &self.weights.ref_time_in_2)
            else {
                anyhow::bail!("flux3 flow_map enabled but ref_time_in weights are incomplete");
            };
            let rt = ref_timestep.unwrap_or(timestep);
            let r_sin = sinusoidal_timestep_embedding(rt, cfg.time_embed_dim, 10000.0);
            let r_h = silu_vec(&r1.forward(&r_sin, 1)?);
            let r_emb = r2.forward(&r_h, 1)?;
            for (a, b) in t_emb.iter_mut().zip(r_emb.iter()) {
                *a += *b;
            }
        }
        let t_silu = silu_vec(&t_emb);

        let early_img_mod = self.weights.early_mod_image.forward(&t_silu, 1)?;
        let early_txt_mod = self.weights.early_mod_txt.forward(&t_silu, 1)?;
        let single_img_mod = self.weights.single_mod_image.forward(&t_silu, 1)?;
        let single_txt_mod = self.weights.single_mod_txt.forward(&t_silu, 1)?;
        let mod3 = d.checked_mul(3).context("flux3 modulation size overflow")?;
        ensure!(
            early_img_mod.len() == mod3 && early_txt_mod.len() == mod3,
            "flux3 early modulation size mismatch"
        );

        // 2. Project input streams + build joint 2D rotary tables.
        let mut img = self.weights.emb_in_image.forward(img_tokens, img_len)?;
        let mut txt = self.weights.txt_in.forward(txt_tokens, txt_len)?;

        let decision = if let Some(st) = cache.as_deref_mut() {
            st.decide(step_idx, total_steps, &early_img_mod)
        } else {
            TeaCacheDecision::Compute
        };

        let mut joint = Vec::with_capacity(total_elems);
        if decision == TeaCacheDecision::ReuseCached {
            joint.extend_from_slice(&txt);
            joint.extend_from_slice(&img);
            if let Some(st) = cache.as_deref() {
                st.apply_residual(&mut joint)?;
            }
        } else {
            let mut joint_in_snap = Vec::new();
            if cache.is_some() {
                joint_in_snap.reserve(total_elems);
                joint_in_snap.extend_from_slice(&txt);
                joint_in_snap.extend_from_slice(&img);
            }
            let (cos_tab, sin_tab) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
            let half = cfg.head_dim / 2;
            let txt_cos = &cos_tab[..txt_len * half];
            let txt_sin = &sin_tab[..txt_len * half];
            let img_cos = &cos_tab[txt_len * half..];
            let img_sin = &sin_tab[txt_len * half..];

            // 3. Dual-stream blocks (`content_mode_blocks.image` + `txt_mode_blocks`).
            for (iblk, tblk) in self
                .weights
                .dual_image_blocks
                .iter()
                .zip(self.weights.dual_txt_blocks.iter())
            {
                let img_n = layer_norm_adaln_cpu(
                    &img,
                    img_len,
                    d,
                    &early_img_mod[d..2 * d],
                    &early_img_mod[0..d],
                    eps,
                );
                let txt_n = layer_norm_adaln_cpu(
                    &txt,
                    txt_len,
                    d,
                    &early_txt_mod[d..2 * d],
                    &early_txt_mod[0..d],
                    eps,
                );

                let mut iq = rms_norm(
                    &iblk.q_proj.forward(&img_n, img_len)?,
                    &iblk.query_norm,
                    eps,
                )?;
                let mut ik = rms_norm(&iblk.k_proj.forward(&img_n, img_len)?, &iblk.key_norm, eps)?;
                let iv = iblk.v_proj.forward(&img_n, img_len)?;
                apply_rotary_tables_cpu(
                    &mut iq,
                    img_cos,
                    img_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut ik,
                    img_cos,
                    img_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let mut tq = rms_norm(
                    &tblk.q_proj.forward(&txt_n, txt_len)?,
                    &tblk.query_norm,
                    eps,
                )?;
                let mut tk = rms_norm(&tblk.k_proj.forward(&txt_n, txt_len)?, &tblk.key_norm, eps)?;
                let tv = tblk.v_proj.forward(&txt_n, txt_len)?;
                apply_rotary_tables_cpu(
                    &mut tq,
                    txt_cos,
                    txt_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut tk,
                    txt_cos,
                    txt_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let mut jq = Vec::with_capacity(total_len * d);
                jq.extend_from_slice(&tq);
                jq.extend_from_slice(&iq);
                let mut jk = Vec::with_capacity(total_len * d);
                jk.extend_from_slice(&tk);
                jk.extend_from_slice(&ik);
                let mut jv = Vec::with_capacity(total_len * d);
                jv.extend_from_slice(&tv);
                jv.extend_from_slice(&iv);

                let j_attn =
                    single_stream_attention(&jq, &jk, &jv, total_len, cfg.num_heads, cfg.head_dim)?;
                let txt_attn = tblk.attn_out.forward(&j_attn[..txt_len * d], txt_len)?;
                let img_attn = iblk.attn_out.forward(&j_attn[txt_len * d..], img_len)?;

                gated_add_cpu(
                    &mut txt,
                    &txt_attn,
                    txt_len,
                    d,
                    &early_txt_mod[2 * d..3 * d],
                );
                gated_add_cpu(
                    &mut img,
                    &img_attn,
                    img_len,
                    d,
                    &early_img_mod[2 * d..3 * d],
                );

                let txt_m = layer_norm_adaln_cpu(
                    &txt,
                    txt_len,
                    d,
                    &early_txt_mod[d..2 * d],
                    &early_txt_mod[0..d],
                    eps,
                );
                let img_m = layer_norm_adaln_cpu(
                    &img,
                    img_len,
                    d,
                    &early_img_mod[d..2 * d],
                    &early_img_mod[0..d],
                    eps,
                );
                let txt_mlp = swiglu_mlp(&txt_m, txt_len, &tblk.mlp_in, &tblk.mlp_out)?;
                let img_mlp = swiglu_mlp(&img_m, img_len, &iblk.mlp_in, &iblk.mlp_out)?;
                gated_add_cpu(&mut txt, &txt_mlp, txt_len, d, &early_txt_mod[2 * d..3 * d]);
                gated_add_cpu(&mut img, &img_mlp, img_len, d, &early_img_mod[2 * d..3 * d]);
            }

            // 4. Single-stream blocks (`single_blocks.0..single_depth`) over `[txt, img]`.
            joint.extend_from_slice(&txt);
            joint.extend_from_slice(&img);

            for sblk in &self.weights.single_blocks {
                let mut x_mod = vec![0.0f32; total_len * d];
                let tn = layer_norm_adaln_cpu(
                    &joint[..txt_len * d],
                    txt_len,
                    d,
                    &single_txt_mod[d..2 * d],
                    &single_txt_mod[0..d],
                    eps,
                );
                let in_ = layer_norm_adaln_cpu(
                    &joint[txt_len * d..],
                    img_len,
                    d,
                    &single_img_mod[d..2 * d],
                    &single_img_mod[0..d],
                    eps,
                );
                x_mod[..txt_len * d].copy_from_slice(&tn);
                x_mod[txt_len * d..].copy_from_slice(&in_);

                let mut q = rms_norm(
                    &sblk.q_proj.forward(&x_mod, total_len)?,
                    &sblk.query_norm,
                    eps,
                )?;
                let mut k = rms_norm(
                    &sblk.k_proj.forward(&x_mod, total_len)?,
                    &sblk.key_norm,
                    eps,
                )?;
                let v = sblk.v_proj.forward(&x_mod, total_len)?;
                apply_rotary_tables_cpu(
                    &mut q,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut k,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let attn =
                    single_stream_attention(&q, &k, &v, total_len, cfg.num_heads, cfg.head_dim)?;
                let attn_out = sblk.attn_out.forward(&attn, total_len)?;
                let mlp_out = swiglu_mlp(&x_mod, total_len, &sblk.mlp_in, &sblk.mlp_out)?;

                for t in 0..total_len {
                    let gate = if t < txt_len {
                        &single_txt_mod[2 * d..3 * d]
                    } else {
                        &single_img_mod[2 * d..3 * d]
                    };
                    for c in 0..d {
                        joint[t * d + c] += gate[c] * (attn_out[t * d + c] + mlp_out[t * d + c]);
                    }
                }
            }
            if let Some(st) = cache {
                st.store_residual(&joint, &joint_in_snap)?;
            }
        }

        // 5. Final AdaLN modulation + output projection on image tokens.
        let final_m = self.weights.final_mod.forward(&t_silu, 1)?;
        let img_final = layer_norm_adaln_cpu(
            &joint[txt_len * d..],
            img_len,
            d,
            &final_m[d..2 * d],
            &final_m[0..d],
            eps,
        );
        self.weights.final_linear.forward(&img_final, img_len)
    }

    /// Execute a multi-step CPU Rectified Flow denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_taylorseer(
        &self,
        initial_img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        schedule: RectifiedFlowSchedule,
        taylor_cfg: TaylorSeerConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats, TaylorSeerStats)> {
        let sigmas = schedule.sigmas();
        let total_steps = sigmas.len().saturating_sub(1);
        let (enabled, resolved_taylor, cache_cfg) =
            resolve_taylorseer_cache(taylor_cfg, total_steps);
        let mut cache_state = TeaCacheHostState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_img_tokens.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            if enabled {
                cache_state.set_step_coordinate(Some(-(pair[0] as f64)));
            }
            let vel = self.forward_step_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
                Some(pair[1]),
                step_idx,
                total_steps,
                enabled.then_some(&mut cache_state),
            )?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        let taylor_stats = if enabled {
            cache_state.taylor_stats()
        } else {
            TaylorSeerStats::auto_disabled(total_steps)
        };
        Ok((sample, cache_state.stats(), taylor_stats))
    }
}

// ============================================================================
// GPU-Accelerated `flux-3-image-klein` DiT Engine
// ============================================================================

/// GPU-resident Flux-3 stream block (dual or single stream).
pub struct GpuFlux3StreamBlock {
    pub q_proj: GpuLinear,
    pub k_proj: GpuLinear,
    pub v_proj: GpuLinear,
    pub attn_out: GpuLinear,
    pub mlp_in: GpuLinear,
    pub mlp_out: GpuLinear,
    pub query_norm: GpuBuffer,
    pub key_norm: GpuBuffer,
}

impl GpuFlux3StreamBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Flux3StreamBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_linear_layer(dev, &blk.q_proj, fmt)?,
            k_proj: GpuLinear::from_linear_layer(dev, &blk.k_proj, fmt)?,
            v_proj: GpuLinear::from_linear_layer(dev, &blk.v_proj, fmt)?,
            attn_out: GpuLinear::from_linear_layer(dev, &blk.attn_out, fmt)?,
            mlp_in: GpuLinear::from_linear_layer(dev, &blk.mlp_in, fmt)?,
            mlp_out: GpuLinear::from_linear_layer(dev, &blk.mlp_out, fmt)?,
            query_norm: dev.create_f32(&blk.query_norm),
            key_norm: dev.create_f32(&blk.key_norm),
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.q_proj.weight"),
                None,
                override_fmt,
            )?,
            k_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.k_proj.weight"),
                None,
                override_fmt,
            )?,
            v_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.v_proj.weight"),
                None,
                override_fmt,
            )?,
            attn_out: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.attn_out.weight"),
                None,
                override_fmt,
            )?,
            mlp_in: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.mlp_in.weight"),
                None,
                override_fmt,
            )?,
            mlp_out: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.mlp_out.weight"),
                None,
                override_fmt,
            )?,
            query_norm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.norm.query_norm.scale"),
            )?),
            key_norm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.norm.key_norm.scale"),
            )?),
        })
    }

    fn from_safetensors(
        dev: &Device,
        file: &mut File,
        data_base: u64,
        tensors: &BTreeMap<String, StTensorMeta>,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.q_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            k_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.k_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            v_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.v_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            attn_out: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn_out.weight"),
                None,
                None,
                override_fmt,
            )?,
            mlp_in: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.mlp_in.weight"),
                None,
                None,
                override_fmt,
            )?,
            mlp_out: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.mlp_out.weight"),
                None,
                None,
                override_fmt,
            )?,
            query_norm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.norm.query_norm.scale"),
            )?),
            key_norm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.norm.key_norm.scale"),
            )?),
        })
    }
    /// GPU VRAM bytes occupied by this block's weights and QK norms.
    pub fn vram_bytes(&self) -> u64 {
        self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.attn_out.vram_bytes()
            + self.mlp_in.vram_bytes()
            + self.mlp_out.vram_bytes()
            + ((self.query_norm.len + self.key_norm.len) as u64) * 4
    }
}

/// GPU-accelerated `flux-3-image-klein` DiT engine.
pub struct GpuFlux3KleinDitModel {
    pub device: Arc<Device>,
    pub config: Flux3KleinConfig,
    pub time_in_1: GpuLinear,
    pub time_in_2: GpuLinear,
    pub ref_time_in_1: Option<GpuLinear>,
    pub ref_time_in_2: Option<GpuLinear>,
    pub emb_in_image: GpuLinear,
    pub txt_in: GpuLinear,
    pub early_mod_image: GpuLinear,
    pub early_mod_txt: GpuLinear,
    pub single_mod_image: GpuLinear,
    pub single_mod_txt: GpuLinear,
    pub dual_image_blocks: Vec<GpuFlux3StreamBlock>,
    pub dual_txt_blocks: Vec<GpuFlux3StreamBlock>,
    pub single_blocks: Vec<GpuFlux3StreamBlock>,
    pub final_mod: GpuLinear,
    pub final_linear: GpuLinear,
}

impl GpuFlux3KleinDitModel {
    /// Upload host [`Flux3KleinWeights`] to GPU in the requested [`GpuWeightFormat`].
    pub fn from_host_weights(
        device: Arc<Device>,
        config: Flux3KleinConfig,
        weights: &Flux3KleinWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let dual_image_blocks = weights
            .dual_image_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let dual_txt_blocks = weights
            .dual_txt_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let single_blocks = weights
            .single_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            time_in_1: GpuLinear::from_linear_layer(dev, &weights.time_in_1, GpuWeightFormat::F32)?,
            time_in_2: GpuLinear::from_linear_layer(dev, &weights.time_in_2, GpuWeightFormat::F32)?,
            ref_time_in_1: match &weights.ref_time_in_1 {
                Some(l) => Some(GpuLinear::from_linear_layer(dev, l, GpuWeightFormat::F32)?),
                None => None,
            },
            ref_time_in_2: match &weights.ref_time_in_2 {
                Some(l) => Some(GpuLinear::from_linear_layer(dev, l, GpuWeightFormat::F32)?),
                None => None,
            },
            emb_in_image: GpuLinear::from_linear_layer(
                dev,
                &weights.emb_in_image,
                GpuWeightFormat::F32,
            )?,
            txt_in: GpuLinear::from_linear_layer(dev, &weights.txt_in, weight_fmt)?,
            early_mod_image: GpuLinear::from_linear_layer(
                dev,
                &weights.early_mod_image,
                GpuWeightFormat::F32,
            )?,
            early_mod_txt: GpuLinear::from_linear_layer(
                dev,
                &weights.early_mod_txt,
                GpuWeightFormat::F32,
            )?,
            single_mod_image: GpuLinear::from_linear_layer(
                dev,
                &weights.single_mod_image,
                GpuWeightFormat::F32,
            )?,
            single_mod_txt: GpuLinear::from_linear_layer(
                dev,
                &weights.single_mod_txt,
                GpuWeightFormat::F32,
            )?,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod: GpuLinear::from_linear_layer(dev, &weights.final_mod, GpuWeightFormat::F32)?,
            final_linear: GpuLinear::from_linear_layer(
                dev,
                &weights.final_linear,
                GpuWeightFormat::F32,
            )?,
            config,
            device,
        })
    }

    /// Load `flux-3-image-klein` directly from a GGUF file (preserving native `Q8_0` -> `Q8_0SoA`
    /// and `BF16` -> `Bf16Packed` weights on GPU).
    pub fn from_gguf(
        device: Arc<Device>,
        path: &Path,
        config: Flux3KleinConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let gguf =
            GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
        let time_in_1 =
            GpuLinear::from_gguf_tensor(dev, &gguf, "time_in.in_layer.weight", None, override_fmt)?;
        let time_in_2 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "time_in.out_layer.weight",
            None,
            override_fmt,
        )?;
        let (ref_time_in_1, ref_time_in_2) =
            if config.flow_map && gguf.tensors.contains_key("ref_time_in.in_layer.weight") {
                (
                    Some(GpuLinear::from_gguf_tensor(
                        dev,
                        &gguf,
                        "ref_time_in.in_layer.weight",
                        None,
                        override_fmt,
                    )?),
                    Some(GpuLinear::from_gguf_tensor(
                        dev,
                        &gguf,
                        "ref_time_in.out_layer.weight",
                        None,
                        override_fmt,
                    )?),
                )
            } else {
                (None, None)
            };
        let emb_in_image =
            GpuLinear::from_gguf_tensor(dev, &gguf, "emb_in.image.weight", None, override_fmt)?;
        let txt_in = GpuLinear::from_gguf_tensor(dev, &gguf, "txt_in.weight", None, override_fmt)?;
        let early_mod_image = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "early_stream_modulations.image.lin.weight",
            None,
            override_fmt,
        )?;
        let early_mod_txt = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "early_stream_modulations.txt.lin.weight",
            None,
            override_fmt,
        )?;
        let single_mod_image = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "single_stream_modulations.image.lin.weight",
            None,
            override_fmt,
        )?;
        let single_mod_txt = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "single_stream_modulations.txt.lin.weight",
            None,
            override_fmt,
        )?;

        let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
        let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
        for i in 0..config.dual_depth {
            dual_image_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("content_mode_blocks.image.{i}"),
                override_fmt,
            )?);
            dual_txt_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("txt_mode_blocks.{i}"),
                override_fmt,
            )?);
        }
        let mut single_blocks = Vec::with_capacity(config.single_depth);
        for i in 0..config.single_depth {
            single_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("single_blocks.{i}"),
                override_fmt,
            )?);
        }
        let final_mod = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "final_layer.image.adaLN_modulation.1.weight",
            None,
            override_fmt,
        )?;
        let final_linear = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "final_layer.image.linear.weight",
            None,
            override_fmt,
        )?;

        Ok(Self {
            device,
            config,
            time_in_1,
            time_in_2,
            ref_time_in_1,
            ref_time_in_2,
            emb_in_image,
            txt_in,
            early_mod_image,
            early_mod_txt,
            single_mod_image,
            single_mod_txt,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod,
            final_linear,
        })
    }

    /// Load `flux-3-image-klein` directly from a safetensors file (`BF16`/`F16`/`F32`/`I8` W8A8).
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: Flux3KleinConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;
        let time_in_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "time_in.in_layer.weight",
            None,
            None,
            override_fmt,
        )?;
        let time_in_2 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "time_in.out_layer.weight",
            None,
            None,
            override_fmt,
        )?;
        let (ref_time_in_1, ref_time_in_2) =
            if config.flow_map && tensors.contains_key("ref_time_in.in_layer.weight") {
                (
                    Some(GpuLinear::from_safetensors_tensor(
                        dev,
                        &mut file,
                        data_base,
                        &tensors,
                        "ref_time_in.in_layer.weight",
                        None,
                        None,
                        override_fmt,
                    )?),
                    Some(GpuLinear::from_safetensors_tensor(
                        dev,
                        &mut file,
                        data_base,
                        &tensors,
                        "ref_time_in.out_layer.weight",
                        None,
                        None,
                        override_fmt,
                    )?),
                )
            } else {
                (None, None)
            };
        let emb_in_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "emb_in.image.weight",
            None,
            None,
            override_fmt,
        )?;
        let txt_in = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txt_in.weight",
            None,
            None,
            override_fmt,
        )?;
        let early_mod_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "early_stream_modulations.image.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let early_mod_txt = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "early_stream_modulations.txt.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let single_mod_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "single_stream_modulations.image.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let single_mod_txt = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "single_stream_modulations.txt.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
        let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
        for i in 0..config.dual_depth {
            dual_image_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("content_mode_blocks.image.{i}"),
                override_fmt,
            )?);
            dual_txt_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("txt_mode_blocks.{i}"),
                override_fmt,
            )?);
        }
        let mut single_blocks = Vec::with_capacity(config.single_depth);
        for i in 0..config.single_depth {
            single_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("single_blocks.{i}"),
                override_fmt,
            )?);
        }
        let final_mod = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.image.adaLN_modulation.1.weight",
            None,
            None,
            override_fmt,
        )?;
        let final_linear = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.image.linear.weight",
            None,
            None,
            override_fmt,
        )?;
        Ok(Self {
            device,
            config,
            time_in_1,
            time_in_2,
            ref_time_in_1,
            ref_time_in_2,
            emb_in_image,
            txt_in,
            early_mod_image,
            early_mod_txt,
            single_mod_image,
            single_mod_txt,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod,
            final_linear,
        })
    }

    /// Total GPU VRAM bytes occupied by all `flux-3-image-klein` weights on device.
    pub fn weight_vram_bytes(&self) -> u64 {
        let dual_i: u64 = self
            .dual_image_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        let dual_t: u64 = self
            .dual_txt_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        let single: u64 = self
            .single_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        self.time_in_1.vram_bytes()
            + self.time_in_2.vram_bytes()
            + self.ref_time_in_1.as_ref().map_or(0, GpuLinear::vram_bytes)
            + self.ref_time_in_2.as_ref().map_or(0, GpuLinear::vram_bytes)
            + self.emb_in_image.vram_bytes()
            + self.txt_in.vram_bytes()
            + self.early_mod_image.vram_bytes()
            + self.early_mod_txt.vram_bytes()
            + self.single_mod_image.vram_bytes()
            + self.single_mod_txt.vram_bytes()
            + dual_i
            + dual_t
            + single
            + self.final_mod.vram_bytes()
            + self.final_linear.vram_bytes()
    }

    /// Execute one flow-matching / flow-map denoising step on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached(
            img_tokens,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            ref_timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one flow-matching / flow-map denoising step on GPU with optional TeaCache reuse
    /// and shared-input `W8A8 INT8 convrot` pre-rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
        step_idx: usize,
        total_steps: usize,
        cache: Option<&mut TeaCacheGpuState>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached_with_npu(
            img_tokens,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            ref_timestep,
            step_idx,
            total_steps,
            cache,
            None,
        )
    }

    /// Execute one flow-matching / flow-map denoising step on GPU with optional TeaCache reuse
    /// and unified GPU||NPU linear offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached_with_npu(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheGpuState>,
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("flux3 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("flux3 sequence length overflow")?;
        let d = cfg.hidden_size;
        let mlp = cfg.mlp_hidden;
        let eps = cfg.norm_eps;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let expected_img = img_len
            .checked_mul(cfg.in_channels)
            .context("flux3 img_tokens size overflow")?;
        let expected_txt = txt_len
            .checked_mul(cfg.context_dim)
            .context("flux3 txt_tokens size overflow")?;

        ensure!(img_tokens.len() == expected_img, "img_tokens len mismatch");
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");
        ensure!(
            self.dual_image_blocks.len() == self.dual_txt_blocks.len()
                && self.dual_image_blocks.len() == cfg.dual_depth,
            "flux3 dual block count mismatch"
        );

        let gemm = GpuGemmScratch::new(
            dev,
            total_len,
            d.max(mlp).max(cfg.context_dim).max(cfg.in_channels),
            (2 * mlp).max(3 * d),
        );

        // 1. Timestep + optional flow_map reference timestep embedding on GPU.
        let t_sin = dev.create_f32(&sinusoidal_timestep_embedding(
            timestep,
            cfg.time_embed_dim,
            10000.0,
        ));
        let t_h = dev.empty_f32(d);
        let t_emb = dev.empty_f32(d);
        self.time_in_1.forward(dev, &t_sin, &t_h, &gemm, 1);
        activation::silu_inplace(dev, &t_h, d);
        self.time_in_2.forward(dev, &t_h, &t_emb, &gemm, 1);

        if cfg.flow_map {
            let (Some(r1), Some(r2)) = (&self.ref_time_in_1, &self.ref_time_in_2) else {
                anyhow::bail!("flux3 flow_map enabled but ref_time_in weights are incomplete");
            };
            let rt = ref_timestep.unwrap_or(timestep);
            let r_sin = dev.create_f32(&sinusoidal_timestep_embedding(
                rt,
                cfg.time_embed_dim,
                10000.0,
            ));
            let r_emb = dev.empty_f32(d);
            r1.forward(dev, &r_sin, &t_h, &gemm, 1);
            activation::silu_inplace(dev, &t_h, d);
            r2.forward(dev, &t_h, &r_emb, &gemm, 1);
            crate::models::diffusion::gpu_ops::add_inplace_gpu(dev, &t_emb, &r_emb, d);
        }
        activation::silu_inplace(dev, &t_emb, d);

        let early_img_mod = dev.empty_f32(3 * d);
        let early_txt_mod = dev.empty_f32(3 * d);
        let single_img_mod = dev.empty_f32(3 * d);
        let single_txt_mod = dev.empty_f32(3 * d);
        self.early_mod_image
            .forward(dev, &t_emb, &early_img_mod, &gemm, 1);
        self.early_mod_txt
            .forward(dev, &t_emb, &early_txt_mod, &gemm, 1);
        self.single_mod_image
            .forward(dev, &t_emb, &single_img_mod, &gemm, 1);
        self.single_mod_txt
            .forward(dev, &t_emb, &single_txt_mod, &gemm, 1);

        // 2. Embed input tokens & upload joint 2D rotary tables.
        let img_in_gpu = dev.create_f32(img_tokens);
        let txt_in_gpu = dev.create_f32(txt_tokens);
        let img = dev.empty_f32(img_len * d);
        let txt = dev.empty_f32(txt_len * d);
        self.emb_in_image
            .forward(dev, &img_in_gpu, &img, &gemm, img_len);
        self.txt_in.forward(dev, &txt_in_gpu, &txt, &gemm, txt_len);

        let (cos_host, sin_host) =
            build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
        let cos_gpu = dev.create_f32(&cos_host);
        let sin_gpu = dev.create_f32(&sin_host);
        let half = cfg.head_dim / 2;
        let txt_cos = cos_gpu.slice_elems(0, txt_len * half);
        let txt_sin = sin_gpu.slice_elems(0, txt_len * half);
        let img_cos = cos_gpu.slice_elems(txt_len * half, img_len * half);
        let img_sin = sin_gpu.slice_elems(txt_len * half, img_len * half);

        // Reusable activation scratch (zero per-block allocations).
        let img_norm = dev.empty_f32(img_len * d);
        let txt_norm = dev.empty_f32(txt_len * d);
        let joint = dev.empty_f32(total_len * d);

        let decision = if let Some(st) = cache.as_deref_mut() {
            let fp = dev
                .read_f32(&early_img_mod)
                .map_err(|e| anyhow::anyhow!("read_f32 flux3 teacache fingerprint: {e}"))?;
            st.decide(step_idx, total_steps, &fp)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            concat_rows_gpu(dev, &txt, &img, &joint, txt_len, img_len, d);
            if let Some(st) = cache.as_deref() {
                st.apply_residual_gpu(dev, &joint, total_len * d)?;
            }
        } else {
            let joint_in_snap = if cache.is_some() {
                let snap = dev.empty_f32(total_len * d);
                concat_rows_gpu(dev, &txt, &img, &snap, txt_len, img_len, d);
                Some(snap)
            } else {
                None
            };

            let iq = dev.empty_f32(img_len * d);
            let ik = dev.empty_f32(img_len * d);
            let iv = dev.empty_f32(img_len * d);
            let iq_n = dev.empty_f32(img_len * d);
            let ik_n = dev.empty_f32(img_len * d);
            let tq = dev.empty_f32(txt_len * d);
            let tk = dev.empty_f32(txt_len * d);
            let tv = dev.empty_f32(txt_len * d);
            let tq_n = dev.empty_f32(txt_len * d);
            let tk_n = dev.empty_f32(txt_len * d);

            let jq = dev.empty_f32(total_len * d);
            let jk = dev.empty_f32(total_len * d);
            let jv = dev.empty_f32(total_len * d);
            let jq_n = dev.empty_f32(total_len * d);
            let jk_n = dev.empty_f32(total_len * d);
            let j_attn = dev.empty_f32(total_len * d);
            let j_norm = dev.empty_f32(total_len * d);
            let j_proj = dev.empty_f32(total_len * d);
            let j_mlp_in = dev.empty_f32(total_len * 2 * mlp);
            let j_mlp_act = dev.empty_f32(total_len * mlp);
            let j_mlp_out = dev.empty_f32(total_len * d);

            let e_img_shift = early_img_mod.slice_elems(0, d);
            let e_img_scale = early_img_mod.slice_elems(d, d);
            let e_img_gate = early_img_mod.slice_elems(2 * d, d);
            let e_txt_shift = early_txt_mod.slice_elems(0, d);
            let e_txt_scale = early_txt_mod.slice_elems(d, d);
            let e_txt_gate = early_txt_mod.slice_elems(2 * d, d);

            // 3. Dual-stream blocks (`content_mode_blocks.image` + `txt_mode_blocks`).
            for (iblk, tblk) in self
                .dual_image_blocks
                .iter()
                .zip(self.dual_txt_blocks.iter())
            {
                norm::layer_norm_adaln_modulate(
                    dev,
                    &img,
                    &e_img_scale,
                    &e_img_shift,
                    &img_norm,
                    img_len,
                    d,
                    eps,
                    true,
                );
                norm::layer_norm_adaln_modulate(
                    dev,
                    &txt,
                    &e_txt_scale,
                    &e_txt_shift,
                    &txt_norm,
                    txt_len,
                    d,
                    eps,
                    true,
                );

                forward_shared_input(
                    dev,
                    &img_norm,
                    &[
                        (&iblk.q_proj, &iq),
                        (&iblk.k_proj, &ik),
                        (&iblk.v_proj, &iv),
                    ],
                    &gemm,
                    img_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &iq,
                    &iblk.query_norm,
                    &img_cos,
                    &img_sin,
                    &iq_n,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &ik,
                    &iblk.key_norm,
                    &img_cos,
                    &img_sin,
                    &ik_n,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );

                forward_shared_input(
                    dev,
                    &txt_norm,
                    &[
                        (&tblk.q_proj, &tq),
                        (&tblk.k_proj, &tk),
                        (&tblk.v_proj, &tv),
                    ],
                    &gemm,
                    txt_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &tq,
                    &tblk.query_norm,
                    &txt_cos,
                    &txt_sin,
                    &tq_n,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &tk,
                    &tblk.key_norm,
                    &txt_cos,
                    &txt_sin,
                    &tk_n,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );

                concat_rows_gpu(dev, &tq, &iq, &jq, txt_len, img_len, d);
                concat_rows_gpu(dev, &tk, &ik, &jk, txt_len, img_len, d);
                concat_rows_gpu(dev, &tv, &iv, &jv, txt_len, img_len, d);

                bidirectional_attention_gpu(
                    dev,
                    &jq,
                    &jk,
                    &jv,
                    &j_attn,
                    total_len,
                    total_len,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                );

                split_rows_gpu(dev, &j_attn, &tq, &iq, txt_len, img_len, d);
                tblk.attn_out.forward(dev, &tq, &tk, &gemm, txt_len);
                iblk.attn_out.forward(dev, &iq, &ik, &gemm, img_len);
                norm::residual_gated_add(dev, &txt, &e_txt_gate, &tk, txt_len, d, true);
                norm::residual_gated_add(dev, &img, &e_img_gate, &ik, img_len, d, true);

                norm::layer_norm_adaln_modulate(
                    dev,
                    &txt,
                    &e_txt_scale,
                    &e_txt_shift,
                    &txt_norm,
                    txt_len,
                    d,
                    eps,
                    true,
                );
                norm::layer_norm_adaln_modulate(
                    dev,
                    &img,
                    &e_img_scale,
                    &e_img_shift,
                    &img_norm,
                    img_len,
                    d,
                    eps,
                    true,
                );

                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &tblk.mlp_in,
                    &txt_norm,
                    &j_mlp_in,
                    &gemm.partial,
                    txt_len,
                ) {
                    tblk.mlp_in
                        .forward(dev, &txt_norm, &j_mlp_in, &gemm, txt_len);
                }
                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, txt_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &tblk.mlp_out,
                    &j_mlp_act,
                    &tk,
                    &gemm.partial,
                    txt_len,
                ) {
                    tblk.mlp_out.forward(dev, &j_mlp_act, &tk, &gemm, txt_len);
                }
                norm::residual_gated_add(dev, &txt, &e_txt_gate, &tk, txt_len, d, true);

                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &iblk.mlp_in,
                    &img_norm,
                    &j_mlp_in,
                    &gemm.partial,
                    img_len,
                ) {
                    iblk.mlp_in
                        .forward(dev, &img_norm, &j_mlp_in, &gemm, img_len);
                }
                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, img_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &iblk.mlp_out,
                    &j_mlp_act,
                    &ik,
                    &gemm.partial,
                    img_len,
                ) {
                    iblk.mlp_out.forward(dev, &j_mlp_act, &ik, &gemm, img_len);
                }
                norm::residual_gated_add(dev, &img, &e_img_gate, &ik, img_len, d, true);
            }

            // 4. Single-stream blocks (`single_blocks.0..single_depth`) over `[txt, img]`.
            concat_rows_gpu(dev, &txt, &img, &joint, txt_len, img_len, d);

            let s_txt_shift = single_txt_mod.slice_elems(0, d);
            let s_txt_scale = single_txt_mod.slice_elems(d, d);
            let s_txt_gate = single_txt_mod.slice_elems(2 * d, d);
            let s_img_shift = single_img_mod.slice_elems(0, d);
            let s_img_scale = single_img_mod.slice_elems(d, d);
            let s_img_gate = single_img_mod.slice_elems(2 * d, d);

            for sblk in &self.single_blocks {
                layer_norm_dual_stream_modulate_gpu(
                    dev,
                    &joint,
                    &s_txt_scale,
                    &s_txt_shift,
                    &s_img_scale,
                    &s_img_shift,
                    &j_norm,
                    total_len,
                    txt_len,
                    d,
                    eps,
                );
                forward_shared_input(
                    dev,
                    &j_norm,
                    &[
                        (&sblk.q_proj, &jq),
                        (&sblk.k_proj, &jk),
                        (&sblk.v_proj, &jv),
                        (&sblk.mlp_in, &j_mlp_in),
                    ],
                    &gemm,
                    total_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &jq,
                    &sblk.query_norm,
                    &cos_gpu,
                    &sin_gpu,
                    &jq_n,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &jk,
                    &sblk.key_norm,
                    &cos_gpu,
                    &sin_gpu,
                    &jk_n,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                bidirectional_attention_gpu(
                    dev,
                    &jq,
                    &jk,
                    &jv,
                    &j_attn,
                    total_len,
                    total_len,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                );
                sblk.attn_out
                    .forward(dev, &j_attn, &j_proj, &gemm, total_len);

                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, total_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &sblk.mlp_out,
                    &j_mlp_act,
                    &j_mlp_out,
                    &gemm.partial,
                    total_len,
                ) {
                    sblk.mlp_out
                        .forward(dev, &j_mlp_act, &j_mlp_out, &gemm, total_len);
                }
                crate::models::diffusion::gpu_ops::add_inplace_gpu(
                    dev,
                    &j_proj,
                    &j_mlp_out,
                    total_len * d,
                );
                residual_dual_stream_gated_add_gpu(
                    dev,
                    &joint,
                    &s_txt_gate,
                    &s_img_gate,
                    &j_proj,
                    total_len,
                    txt_len,
                    d,
                );
            }

            if let (Some(st), Some(snap)) = (cache, joint_in_snap.as_ref()) {
                st.store_residual_gpu(dev, &joint, snap, total_len * d);
            }
        }

        // 5. Final AdaLN modulation + output projection on image tokens.
        let final_m = dev.empty_f32(2 * d);
        self.final_mod.forward(dev, &t_emb, &final_m, &gemm, 1);
        let f_shift = final_m.slice_elems(0, d);
        let f_scale = final_m.slice_elems(d, d);
        let img_final_in = joint.slice_elems(txt_len * d, img_len * d);
        norm::layer_norm_adaln_modulate(
            dev,
            &img_final_in,
            &f_scale,
            &f_shift,
            &img_norm,
            img_len,
            d,
            eps,
            true,
        );
        let out_gpu = dev.empty_f32(img_len * cfg.in_channels);
        self.final_linear
            .forward(dev, &img_norm, &out_gpu, &gemm, img_len);
        dev.read_f32(&out_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 flux3 out: {e}"))
    }

    /// Execute a multi-step Rectified Flow Euler denoising pass on GPU with TeaCache.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_teacache(
        &self,
        initial_img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        schedule: RectifiedFlowSchedule,
        cache_cfg: TeaCacheConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats)> {
        let sigmas = schedule.sigmas();
        let total_steps = sigmas.len().saturating_sub(1);
        let mut cache_state = TeaCacheGpuState::new(cache_cfg);
        let mut sample = initial_img_tokens.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step_gpu_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
                Some(pair[1]),
                step_idx,
                total_steps,
                if cache_cfg.is_active() {
                    Some(&mut cache_state)
                } else {
                    None
                },
            )?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        Ok((sample, cache_state.stats()))
    }

    /// Execute a multi-step GPU Rectified Flow Euler denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_taylorseer(
        &self,
        initial_img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        schedule: RectifiedFlowSchedule,
        taylor_cfg: TaylorSeerConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats, TaylorSeerStats)> {
        let sigmas = schedule.sigmas();
        let total_steps = sigmas.len().saturating_sub(1);
        let (enabled, resolved_taylor, cache_cfg) =
            resolve_taylorseer_cache(taylor_cfg, total_steps);
        let mut cache_state = TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_img_tokens.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            if enabled {
                cache_state.set_step_coordinate(Some(-(pair[0] as f64)));
            }
            let vel = self.forward_step_gpu_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
                Some(pair[1]),
                step_idx,
                total_steps,
                enabled.then_some(&mut cache_state),
            )?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        let taylor_stats = if enabled {
            cache_state.taylor_stats()
        } else {
            TaylorSeerStats::auto_disabled(total_steps)
        };
        Ok((sample, cache_state.stats(), taylor_stats))
    }
}

/// Helper to load a host [`Flux3KleinWeights`] from GGUF (primarily for parity tests & tooling).
pub fn load_flux3_klein_gguf_host(
    path: &Path,
    config: &Flux3KleinConfig,
) -> Result<Flux3KleinWeights> {
    let gguf = GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
    let read_lin = |name: &str| -> Result<LinearLayer> {
        let info = gguf
            .tensor_info(name)
            .map_err(|e| anyhow::anyhow!("gguf '{name}': {e}"))?;
        let (rows, cols) = info
            .matrix_shape()
            .map_err(|e| anyhow::anyhow!("shape '{name}': {e}"))?;
        let raw = gguf
            .tensor_bytes(name)
            .map_err(|e| anyhow::anyhow!("bytes '{name}': {e}"))?;
        let w = dequant_gguf_matrix_f32(info.ggml_type, raw, rows, cols)?;
        LinearLayer::new(rows, cols, w, None)
    };
    let read_blk = |prefix: &str| -> Result<Flux3StreamBlockWeights> {
        Ok(Flux3StreamBlockWeights {
            q_proj: read_lin(&format!("{prefix}.q_proj.weight"))?,
            k_proj: read_lin(&format!("{prefix}.k_proj.weight"))?,
            v_proj: read_lin(&format!("{prefix}.v_proj.weight"))?,
            attn_out: read_lin(&format!("{prefix}.attn_out.weight"))?,
            mlp_in: read_lin(&format!("{prefix}.mlp_in.weight"))?,
            mlp_out: read_lin(&format!("{prefix}.mlp_out.weight"))?,
            query_norm: read_gguf_f32_vec(&gguf, &format!("{prefix}.norm.query_norm.scale"))?,
            key_norm: read_gguf_f32_vec(&gguf, &format!("{prefix}.norm.key_norm.scale"))?,
        })
    };
    let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
    let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
    for i in 0..config.dual_depth {
        dual_image_blocks.push(read_blk(&format!("content_mode_blocks.image.{i}"))?);
        dual_txt_blocks.push(read_blk(&format!("txt_mode_blocks.{i}"))?);
    }
    let mut single_blocks = Vec::with_capacity(config.single_depth);
    for i in 0..config.single_depth {
        single_blocks.push(read_blk(&format!("single_blocks.{i}"))?);
    }
    let (ref_time_in_1, ref_time_in_2) =
        if config.flow_map && gguf.tensors.contains_key("ref_time_in.in_layer.weight") {
            (
                Some(read_lin("ref_time_in.in_layer.weight")?),
                Some(read_lin("ref_time_in.out_layer.weight")?),
            )
        } else {
            (None, None)
        };
    Ok(Flux3KleinWeights {
        time_in_1: read_lin("time_in.in_layer.weight")?,
        time_in_2: read_lin("time_in.out_layer.weight")?,
        ref_time_in_1,
        ref_time_in_2,
        emb_in_image: read_lin("emb_in.image.weight")?,
        txt_in: read_lin("txt_in.weight")?,
        early_mod_image: read_lin("early_stream_modulations.image.lin.weight")?,
        early_mod_txt: read_lin("early_stream_modulations.txt.lin.weight")?,
        single_mod_image: read_lin("single_stream_modulations.image.lin.weight")?,
        single_mod_txt: read_lin("single_stream_modulations.txt.lin.weight")?,
        dual_image_blocks,
        dual_txt_blocks,
        single_blocks,
        final_mod: read_lin("final_layer.image.adaLN_modulation.1.weight")?,
        final_linear: read_lin("final_layer.image.linear.weight")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;
    use dubu_core::gguf::{GgufValue, GgufWriter};
    use std::io::Write;

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * seed + 0.17).sin()) * scale)
            .collect()
    }

    fn det_linear(out_dim: usize, in_dim: usize, seed: f32, scale: f32) -> LinearLayer {
        LinearLayer::new(
            out_dim,
            in_dim,
            det_vec(out_dim * in_dim, seed, scale),
            None,
        )
        .unwrap()
    }

    fn build_weights(cfg: &Flux3KleinConfig) -> Flux3KleinWeights {
        let d = cfg.hidden_size;
        let mlp = cfg.mlp_hidden;
        let make_blk = |s: f32| Flux3StreamBlockWeights {
            q_proj: det_linear(d, d, s + 0.1, 0.04),
            k_proj: det_linear(d, d, s + 0.2, 0.04),
            v_proj: det_linear(d, d, s + 0.3, 0.04),
            attn_out: det_linear(d, d, s + 0.4, 0.04),
            mlp_in: det_linear(2 * mlp, d, s + 0.5, 0.04),
            mlp_out: det_linear(d, mlp, s + 0.6, 0.04),
            query_norm: vec![1.0; cfg.head_dim],
            key_norm: vec![1.0; cfg.head_dim],
        };
        Flux3KleinWeights {
            time_in_1: det_linear(d, cfg.time_embed_dim, 0.11, 0.06),
            time_in_2: det_linear(d, d, 0.19, 0.06),
            ref_time_in_1: if cfg.flow_map {
                Some(det_linear(d, cfg.time_embed_dim, 0.23, 0.06))
            } else {
                None
            },
            ref_time_in_2: if cfg.flow_map {
                Some(det_linear(d, d, 0.29, 0.06))
            } else {
                None
            },
            emb_in_image: det_linear(d, cfg.in_channels, 0.31, 0.06),
            txt_in: det_linear(d, cfg.context_dim, 0.37, 0.05),
            early_mod_image: det_linear(3 * d, d, 0.41, 0.05),
            early_mod_txt: det_linear(3 * d, d, 0.43, 0.05),
            single_mod_image: det_linear(3 * d, d, 0.47, 0.05),
            single_mod_txt: det_linear(3 * d, d, 0.53, 0.05),
            dual_image_blocks: (0..cfg.dual_depth)
                .map(|i| make_blk(1.0 + i as f32))
                .collect(),
            dual_txt_blocks: (0..cfg.dual_depth)
                .map(|i| make_blk(5.0 + i as f32))
                .collect(),
            single_blocks: (0..cfg.single_depth)
                .map(|i| make_blk(10.0 + i as f32))
                .collect(),
            final_mod: det_linear(2 * d, d, 20.1, 0.05),
            final_linear: det_linear(cfg.in_channels, d, 20.7, 0.05),
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn flux3_klein_cpu_vs_gpu_strict_parity_and_quantized() {
        let Some(dev) = try_test_device() else {
            return;
        };

        // 1. Tiny config (`head_dim = 8`).
        let cfg = Flux3KleinConfig::tiny_for_test();
        let weights = build_weights(&cfg);
        let cpu = Flux3KleinDitModel::new(cfg.clone(), weights.clone());
        let gpu = GpuFlux3KleinDitModel::from_host_weights(
            dev.clone(),
            cfg.clone(),
            &weights,
            GpuWeightFormat::F32,
        )
        .unwrap();

        let img = det_vec(4 * 4 * cfg.in_channels, 0.61, 0.3);
        let txt = det_vec(5 * cfg.context_dim, 0.73, 0.25);
        let cpu_out = cpu
            .forward_step(&img, 4, 4, &txt, 5, 0.75, Some(0.25))
            .unwrap();
        let gpu_out = gpu
            .forward_step_gpu(&img, 4, 4, &txt, 5, 0.75, Some(0.25))
            .unwrap();
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(diff < 1e-4, "Flux-3 Klein tiny F32 max_abs={diff}");

        // 2. FlashAttention config (`head_dim = 64`, `hidden = 128`) + Q8_0 / BF16 / W8A8 parity!
        let fcfg = Flux3KleinConfig::tiny_flash_for_test();
        let fw = build_weights(&fcfg);
        let cpu_f = Flux3KleinDitModel::new(fcfg.clone(), fw.clone());
        let img_f = det_vec(4 * 4 * fcfg.in_channels, 0.51, 0.25);
        let txt_f = det_vec(4 * fcfg.context_dim, 0.67, 0.2);
        let ref_out = cpu_f
            .forward_step(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
            .unwrap();

        let gpu_f32 = GpuFlux3KleinDitModel::from_host_weights(
            dev.clone(),
            fcfg.clone(),
            &fw,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let out_f32 = gpu_f32
            .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
            .unwrap();
        let diff_f = max_abs_diff(&ref_out, &out_f32);
        assert!(
            diff_f < 2e-3,
            "Flux-3 Klein FlashAttention (head_dim=64) F32 max_abs={diff_f}"
        );

        for (fmt, tol) in [
            (GpuWeightFormat::Q8_0SoA, 5e-2),
            (GpuWeightFormat::Bf16Packed, 5e-2),
            (GpuWeightFormat::W8A8Int8, 5e-2),
            (GpuWeightFormat::W8A8Int8ConvRot { group_size: 64 }, 5e-2),
            (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
        ] {
            let gpu_q =
                GpuFlux3KleinDitModel::from_host_weights(dev.clone(), fcfg.clone(), &fw, fmt)
                    .unwrap();
            let out_q = gpu_q
                .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
                .unwrap();
            assert!(out_q.iter().all(|v| v.is_finite()));
            let d_q = max_abs_diff(&ref_out, &out_q);
            assert!(
                d_q < tol,
                "Flux-3 Klein {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
            );
        }

        // Verify CPU-vs-GPU TeaCache parity (exact same hit/miss schedule & residual reuse).
        let sched = RectifiedFlowSchedule::new(6, 1.0).unwrap();
        let sigmas = sched.sigmas();
        let tc_cfg = TeaCacheConfig {
            enabled: true,
            rel_l1_thresh: 0.45,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 2,
            forecast_order: Default::default(),
        };
        let mut host_tc = TeaCacheHostState::new(tc_cfg);
        let mut cpu_sample = img_f.clone();
        for (i, pair) in sigmas.windows(2).enumerate() {
            let v = cpu_f
                .forward_step_cached(
                    &cpu_sample,
                    4,
                    4,
                    &txt_f,
                    4,
                    pair[0],
                    Some(pair[1]),
                    i,
                    6,
                    Some(&mut host_tc),
                )
                .unwrap();
            RectifiedFlowSchedule::euler_step(&mut cpu_sample, &v, pair[1] - pair[0]).unwrap();
        }
        let (gpu_sample, gpu_stats) = gpu_f32
            .denoise_gpu_with_teacache(&img_f, 4, 4, &txt_f, 4, sched, tc_cfg)
            .unwrap();
        assert_eq!(host_tc.stats().cache_hits, gpu_stats.cache_hits);
        assert!(gpu_stats.cache_hits >= 1);
        let tc_parity = max_abs_diff(&cpu_sample, &gpu_sample);
        assert!(
            tc_parity < 5e-3,
            "Flux-3 Klein TeaCache CPU-vs-GPU parity max_abs={tc_parity}"
        );
    }

    #[test]
    fn flux3_klein_synthetic_gguf_and_safetensors_roundtrip() {
        let cfg = Flux3KleinConfig::tiny_for_test();
        let w = build_weights(&cfg);
        let dir =
            std::env::temp_dir().join(format!("dubu_flux3_klein_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("flux3_tiny.gguf");

        let mut writer = GgufWriter::new();
        writer.add_kv(
            "general.architecture",
            GgufValue::String("flux".to_string()),
        );
        writer.add_kv("model", GgufValue::String("f3-image-small".to_string()));
        fn add_lin<'a>(writer: &mut GgufWriter<'a>, name: &str, l: &'a LinearLayer) {
            writer.add_tensor(
                name,
                vec![l.in_dim, l.out_dim],
                GgmlType::F32,
                bytemuck::cast_slice(&l.weight),
            );
        }
        fn add_vec<'a>(writer: &mut GgufWriter<'a>, name: &str, v: &'a [f32]) {
            writer.add_tensor(name, vec![v.len()], GgmlType::F32, bytemuck::cast_slice(v));
        }
        add_lin(&mut writer, "time_in.in_layer.weight", &w.time_in_1);
        add_lin(&mut writer, "time_in.out_layer.weight", &w.time_in_2);
        add_lin(
            &mut writer,
            "ref_time_in.in_layer.weight",
            w.ref_time_in_1.as_ref().unwrap(),
        );
        add_lin(
            &mut writer,
            "ref_time_in.out_layer.weight",
            w.ref_time_in_2.as_ref().unwrap(),
        );
        add_lin(&mut writer, "emb_in.image.weight", &w.emb_in_image);
        add_lin(&mut writer, "txt_in.weight", &w.txt_in);
        add_lin(
            &mut writer,
            "early_stream_modulations.image.lin.weight",
            &w.early_mod_image,
        );
        add_lin(
            &mut writer,
            "early_stream_modulations.txt.lin.weight",
            &w.early_mod_txt,
        );
        add_lin(
            &mut writer,
            "single_stream_modulations.image.lin.weight",
            &w.single_mod_image,
        );
        add_lin(
            &mut writer,
            "single_stream_modulations.txt.lin.weight",
            &w.single_mod_txt,
        );
        add_lin(
            &mut writer,
            "final_layer.image.adaLN_modulation.1.weight",
            &w.final_mod,
        );
        add_lin(
            &mut writer,
            "final_layer.image.linear.weight",
            &w.final_linear,
        );
        for (i, b) in w.dual_image_blocks.iter().enumerate() {
            let p = format!("content_mode_blocks.image.{i}");
            add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
            add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
            add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
            add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
            add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
            add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
            add_vec(
                &mut writer,
                &format!("{p}.norm.query_norm.scale"),
                &b.query_norm,
            );
            add_vec(
                &mut writer,
                &format!("{p}.norm.key_norm.scale"),
                &b.key_norm,
            );
        }
        for (i, b) in w.dual_txt_blocks.iter().enumerate() {
            let p = format!("txt_mode_blocks.{i}");
            add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
            add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
            add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
            add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
            add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
            add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
            add_vec(
                &mut writer,
                &format!("{p}.norm.query_norm.scale"),
                &b.query_norm,
            );
            add_vec(
                &mut writer,
                &format!("{p}.norm.key_norm.scale"),
                &b.key_norm,
            );
        }
        for (i, b) in w.single_blocks.iter().enumerate() {
            let p = format!("single_blocks.{i}");
            add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
            add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
            add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
            add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
            add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
            add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
            add_vec(
                &mut writer,
                &format!("{p}.norm.query_norm.scale"),
                &b.query_norm,
            );
            add_vec(
                &mut writer,
                &format!("{p}.norm.key_norm.scale"),
                &b.key_norm,
            );
        }
        writer.write_to(&gguf_path).unwrap();

        let report = inspect_flux3_klein_gguf(&gguf_path).unwrap();
        assert_eq!(report.dual_image_blocks, cfg.dual_depth);
        assert_eq!(report.dual_txt_blocks, cfg.dual_depth);
        assert_eq!(report.single_blocks, cfg.single_depth);
        assert!(report.has_flow_map_ref_time);
        assert!(report.has_txt_in);
        assert!(report.has_final_layer);

        let loaded_cpu = Flux3KleinDitModel::new(
            cfg.clone(),
            load_flux3_klein_gguf_host(&gguf_path, &cfg).unwrap(),
        );
        let img = det_vec(2 * 2 * cfg.in_channels, 0.33, 0.3);
        let txt = det_vec(3 * cfg.context_dim, 0.47, 0.25);
        let c_out = loaded_cpu
            .forward_step(&img, 2, 2, &txt, 3, 0.5, Some(0.1))
            .unwrap();
        assert_eq!(c_out.len(), 2 * 2 * cfg.in_channels);
        assert!(c_out.iter().all(|v| v.is_finite()));
        if let Some(dev) = try_test_device() {
            let loaded_gpu =
                GpuFlux3KleinDitModel::from_gguf(dev, &gguf_path, cfg.clone(), None).unwrap();
            let g_out = loaded_gpu
                .forward_step_gpu(&img, 2, 2, &txt, 3, 0.5, Some(0.1))
                .unwrap();
            assert!(max_abs_diff(&c_out, &g_out) < 1e-4);
        }

        // Also validate safetensors header inspector with a tiny synthetic file.
        let st_path = dir.join("flux3_hdr.safetensors");
        let hdr = serde_json::json!({
            "content_mode_blocks.image.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 512]},
            "txt_mode_blocks.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [512, 1024]},
            "single_blocks.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [1024, 1536]},
            "ref_time_in.in_layer.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [1536, 2048]},
            "txt_in.weight": {"dtype": "BF16", "shape": [16, 24], "data_offsets": [2048, 2816]},
            "final_layer.image.linear.weight": {"dtype": "BF16", "shape": [8, 16], "data_offsets": [2816, 3072]}
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut f = File::create(&st_path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&vec![0u8; 3072]).unwrap();
        let st_rep = inspect_flux3_klein_safetensors(&st_path).unwrap();
        assert_eq!(st_rep.dual_image_blocks, 1);
        assert_eq!(st_rep.dual_txt_blocks, 1);
        assert_eq!(st_rep.single_blocks, 1);
        assert!(st_rep.has_flow_map_ref_time);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flux3_klein_inspects_real_staged_gguf() {
        let Ok(root) = std::env::var("DUBU_REAL_MEDIA_ROOT") else {
            return;
        };
        let path = Path::new(&root).join("diffusion_models/flux-3-image-klein-Q8_0.gguf");
        let rep = inspect_flux3_klein_gguf(&path).unwrap();
        assert_eq!(rep.total_tensors, 359);
        assert_eq!(rep.dual_image_blocks, 5);
        assert_eq!(rep.dual_txt_blocks, 5);
        assert_eq!(rep.single_blocks, 28);
        assert!(rep.has_flow_map_ref_time);
        assert!(rep.has_image_cond_stream);
        assert!(rep.has_txt_in);
        assert!(rep.has_final_layer);
        assert_eq!(rep.model_name.as_deref(), Some("f3-image-small"));
    }
}
