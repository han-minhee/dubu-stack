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
    apply_rotary_tables_cpu, bidirectional_attention_gpu, build_joint_2d_rope_tables,
    concat_rows_gpu, copy_gpu, forward_shared_input, forward_swiglu_pair, read_gguf_f32_vec,
    read_safetensors_header, read_st_f32, rms_norm_modulate_gpu,
    rms_norm_rotary_tables_inplace_gpu, sigmoid_mul_chunked, sinusoidal_timestep_embedding,
};
use crate::models::diffusion::minimax_h3_ops::{LinearLayer, rms_norm};
use crate::models::diffusion::teacache::{
    TaylorSeerConfig, TaylorSeerStats, TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState,
    TeaCacheHostState, TeaCacheStats, resolve_taylorseer_cache,
};
use dubu_core::gguf::{GgmlType, GgufFile, inspect_gguf_header};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, norm};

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

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Bidirectional GQA scaled dot-product attention on CPU (`num_q_heads % num_kv_heads == 0`).
pub fn gqa_bidirectional_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(
        num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0,
        "GQA dimensions must be positive"
    );
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_q_heads
        .checked_mul(head_dim)
        .context("GQA q_dim overflow")?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .context("GQA kv_dim overflow")?;
    let q_len = seq_len
        .checked_mul(q_dim)
        .context("GQA query buffer overflow")?;
    let kv_len = seq_len
        .checked_mul(kv_dim)
        .context("GQA key/value buffer overflow")?;
    ensure!(
        q.len() == q_len && k.len() == kv_len && v.len() == kv_len,
        "GQA Q/K/V length mismatch"
    );
    let group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; q_len];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_q_heads {
        let kv_h = h / group;
        for qi in 0..seq_len {
            let q_base = (qi * num_q_heads + h) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let k_base = (ki * num_kv_heads + kv_h) * head_dim;
                let k_slice = &k[k_base..k_base + head_dim];
                let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let o_base = (qi * num_q_heads + h) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (ki, &w) in scores.iter().enumerate() {
                    let v_base = (ki * num_kv_heads + kv_h) * head_dim;
                    acc += w * inv_denom * v[v_base + d];
                }
                out[o_base + d] = acc;
            }
        }
    }
    Ok(out)
}

fn apply_rms_mod_cpu(
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    dim: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let mut out = rms_norm(x, weight, eps)?;
    for t in 0..seq_len {
        for c in 0..dim {
            out[t * dim + c] = out[t * dim + c] * (1.0 + scale[c]) + shift[c];
        }
    }
    Ok(out)
}

/// Host-executable reference `krea-2-turbo` DiT model.
#[derive(Debug, Clone)]
pub struct Krea2TurboDitModel {
    pub config: Krea2TurboConfig,
    pub weights: Krea2TurboWeights,
}

impl Krea2TurboDitModel {
    pub fn new(config: Krea2TurboConfig, weights: Krea2TurboWeights) -> Self {
        Self { config, weights }
    }

    /// Execute one denoising step on CPU.
    ///
    /// - `img_patches`: `[grid_h * grid_w, patch_channels]`
    /// - `txt_tokens`: `[txt_len, txt_dim]`
    pub fn forward_step(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        self.forward_step_cached(
            img_patches,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one denoising step on CPU with optional TeaCache residual reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_cached(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheHostState>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("krea2 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("krea2 sequence length overflow")?;
        let d = cfg.hidden_size;
        let td = cfg.txt_dim;
        let eps = cfg.norm_eps;
        let expected_img = img_len
            .checked_mul(cfg.patch_channels)
            .context("krea2 img_patches size overflow")?;
        let expected_txt = txt_len
            .checked_mul(td)
            .context("krea2 txt_tokens size overflow")?;
        let total_elems = total_len
            .checked_mul(d)
            .context("krea2 hidden size overflow")?;

        ensure!(
            img_patches.len() == expected_img,
            "img_patches len mismatch"
        );
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");

        // 1. Refine text conditioning through `txtfusion.refiner_blocks`.
        let mut txt = txt_tokens.to_vec();
        for rblk in &self.weights.txt_refiner_blocks {
            let h = rms_norm(&txt, &rblk.prenorm, eps)?;
            let q = rms_norm(&rblk.wq.forward(&h, txt_len)?, &rblk.qnorm, eps)?;
            let k = rms_norm(&rblk.wk.forward(&h, txt_len)?, &rblk.knorm, eps)?;
            let v = rblk.wv.forward(&h, txt_len)?;
            let g = rblk.attn_gate.forward(&h, txt_len)?;
            let mut attn = gqa_bidirectional_attention_cpu(
                &q,
                &k,
                &v,
                txt_len,
                cfg.txt_num_heads,
                cfg.txt_num_heads,
                cfg.head_dim,
            )?;
            for (a, gv) in attn.iter_mut().zip(g.iter()) {
                *a *= sigmoid_f32(*gv);
            }
            let ao = rblk.wo.forward(&attn, txt_len)?;
            for (dst, src) in txt.iter_mut().zip(ao.iter()) {
                *dst += *src;
            }
            let h2 = rms_norm(&txt, &rblk.postnorm, eps)?;
            let mg = rblk.mlp_gate.forward(&h2, txt_len)?;
            let mu = rblk.mlp_up.forward(&h2, txt_len)?;
            let act: Vec<f32> = mg
                .iter()
                .zip(mu.iter())
                .map(|(&gv, &uv)| silu_f32(gv) * uv)
                .collect();
            let mo = rblk.mlp_down.forward(&act, txt_len)?;
            for (dst, src) in txt.iter_mut().zip(mo.iter()) {
                *dst += *src;
            }
        }

        // Project refined text `txt_dim -> hidden_size` via `txtmlp`.
        let txt_n = rms_norm(&txt, &self.weights.txtmlp_norm, eps)?;
        let txt_h: Vec<f32> = self
            .weights
            .txtmlp_1
            .forward(&txt_n, txt_len)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let txt_proj = self.weights.txtmlp_3.forward(&txt_h, txt_len)?;

        // 2. Timestep MLP (`tmlp` + `tproj`).
        let t_sin = sinusoidal_timestep_embedding(timestep, cfg.time_embed_dim, 10000.0);
        let t_h: Vec<f32> = self
            .weights
            .tmlp_0
            .forward(&t_sin, 1)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let t_emb: Vec<f32> = self
            .weights
            .tmlp_2
            .forward(&t_h, 1)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let t_mod_base = self.weights.tproj_1.forward(&t_emb, 1)?;

        // 3. Embed image patches (`first`) & concatenate `[txt, img]`.
        let img_proj = self.weights.first.forward(img_patches, img_len)?;
        let mut x = Vec::with_capacity(total_elems);
        x.extend_from_slice(&txt_proj);
        x.extend_from_slice(&img_proj);

        let decision = if let Some(st) = cache.as_deref_mut() {
            st.decide(step_idx, total_steps, &t_mod_base)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            if let Some(st) = cache.as_deref() {
                st.apply_residual(&mut x)?;
            }
        } else {
            let x_in_snap = if cache.is_some() {
                x.clone()
            } else {
                Vec::new()
            };
            let (cos_tab, sin_tab) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);

            // 4. Execute `num_blocks` GQA gated-attention DiT blocks.
            let mod6 = d.checked_mul(6).context("krea2 modulation size overflow")?;
            ensure!(
                t_mod_base.len() == mod6,
                "krea2 t_mod_base len mismatch ({} != {mod6})",
                t_mod_base.len()
            );
            let mut m = vec![0.0f32; mod6];
            for blk in &self.weights.blocks {
                ensure!(
                    blk.mod_lin.len() == mod6,
                    "krea2 block mod_lin len mismatch ({} != {mod6})",
                    blk.mod_lin.len()
                );
                for ((dst, &a), &b) in m.iter_mut().zip(t_mod_base.iter()).zip(blk.mod_lin.iter()) {
                    *dst = a + b;
                }
                let shift1 = &m[0..d];
                let scale1 = &m[d..2 * d];
                let gate1 = &m[2 * d..3 * d];
                let shift2 = &m[3 * d..4 * d];
                let scale2 = &m[4 * d..5 * d];
                let gate2 = &m[5 * d..6 * d];

                let h = apply_rms_mod_cpu(&x, &blk.prenorm, total_len, d, scale1, shift1, eps)?;
                let mut q = rms_norm(&blk.wq.forward(&h, total_len)?, &blk.qnorm, eps)?;
                let mut k = rms_norm(&blk.wk.forward(&h, total_len)?, &blk.knorm, eps)?;
                let v = blk.wv.forward(&h, total_len)?;
                let ag = blk.attn_gate.forward(&h, total_len)?;

                apply_rotary_tables_cpu(
                    &mut q,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_q_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut k,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                )?;

                let mut attn = gqa_bidirectional_attention_cpu(
                    &q,
                    &k,
                    &v,
                    total_len,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                )?;
                for (a, gv) in attn.iter_mut().zip(ag.iter()) {
                    *a *= sigmoid_f32(*gv);
                }
                let ao = blk.wo.forward(&attn, total_len)?;
                for t in 0..total_len {
                    for c in 0..d {
                        x[t * d + c] += gate1[c] * ao[t * d + c];
                    }
                }

                let h2 = apply_rms_mod_cpu(&x, &blk.postnorm, total_len, d, scale2, shift2, eps)?;
                let mg = blk.mlp_gate.forward(&h2, total_len)?;
                let mu = blk.mlp_up.forward(&h2, total_len)?;
                let act: Vec<f32> = mg
                    .iter()
                    .zip(mu.iter())
                    .map(|(&gv, &uv)| silu_f32(gv) * uv)
                    .collect();
                let mo = blk.mlp_down.forward(&act, total_len)?;
                for t in 0..total_len {
                    for c in 0..d {
                        x[t * d + c] += gate2[c] * mo[t * d + c];
                    }
                }
            }
            if let Some(st) = cache {
                st.store_residual(&x, &x_in_snap)?;
            }
        }

        // 5. Final RMSNorm + modulation + `last.linear` over image tokens.
        let mod2 = d
            .checked_mul(2)
            .context("krea2 last_modulation size overflow")?;
        ensure!(
            self.weights.last_modulation.len() == mod2,
            "krea2 last_modulation len mismatch ({} != {mod2})",
            self.weights.last_modulation.len()
        );
        let img_final = apply_rms_mod_cpu(
            &x[txt_len * d..],
            &self.weights.last_norm,
            img_len,
            d,
            &self.weights.last_modulation[d..2 * d],
            &self.weights.last_modulation[0..d],
            eps,
        )?;
        self.weights.last_linear.forward(&img_final, img_len)
    }

    /// Execute a multi-step CPU Rectified Flow denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_taylorseer(
        &self,
        initial_patches: &[f32],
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
        let mut sample = initial_patches.to_vec();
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
// GPU-Accelerated `krea-2-turbo` DiT Engine
// ============================================================================

/// GPU-resident Krea-2 text refiner block.
pub struct GpuKrea2TextRefinerBlock {
    pub prenorm: GpuBuffer,
    pub postnorm: GpuBuffer,
    pub qnorm: GpuBuffer,
    pub knorm: GpuBuffer,
    pub wq: GpuLinear,
    pub wk: GpuLinear,
    pub wv: GpuLinear,
    pub wo: GpuLinear,
    pub attn_gate: GpuLinear,
    pub mlp_gate: GpuLinear,
    pub mlp_up: GpuLinear,
    pub mlp_down: GpuLinear,
}

impl GpuKrea2TextRefinerBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Krea2TextRefinerBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            prenorm: dev.create_f32(&blk.prenorm),
            postnorm: dev.create_f32(&blk.postnorm),
            qnorm: dev.create_f32(&blk.qnorm),
            knorm: dev.create_f32(&blk.knorm),
            wq: GpuLinear::from_linear_layer(dev, &blk.wq, fmt)?,
            wk: GpuLinear::from_linear_layer(dev, &blk.wk, fmt)?,
            wv: GpuLinear::from_linear_layer(dev, &blk.wv, fmt)?,
            wo: GpuLinear::from_linear_layer(dev, &blk.wo, fmt)?,
            attn_gate: GpuLinear::from_linear_layer(dev, &blk.attn_gate, fmt)?,
            mlp_gate: GpuLinear::from_linear_layer(dev, &blk.mlp_gate, fmt)?,
            mlp_up: GpuLinear::from_linear_layer(dev, &blk.mlp_up, fmt)?,
            mlp_down: GpuLinear::from_linear_layer(dev, &blk.mlp_down, fmt)?,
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
        let load = |file: &mut File, suffix: &str| {
            GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.{suffix}"),
                None,
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.postnorm.scale"),
            )?),
            qnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load(file, "attn.wq.weight")?,
            wk: load(file, "attn.wk.weight")?,
            wv: load(file, "attn.wv.weight")?,
            wo: load(file, "attn.wo.weight")?,
            attn_gate: load(file, "attn.gate.weight")?,
            mlp_gate: load(file, "mlp.gate.weight")?,
            mlp_up: load(file, "mlp.up.weight")?,
            mlp_down: load(file, "mlp.down.weight")?,
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let load = |suffix: &str| {
            GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.{suffix}"),
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.postnorm.scale"),
            )?),
            qnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load("attn.wq.weight")?,
            wk: load("attn.wk.weight")?,
            wv: load("attn.wv.weight")?,
            wo: load("attn.wo.weight")?,
            attn_gate: load("attn.gate.weight")?,
            mlp_gate: load("mlp.gate.weight")?,
            mlp_up: load("mlp.up.weight")?,
            mlp_down: load("mlp.down.weight")?,
        })
    }
    /// GPU VRAM bytes occupied by this refiner block's weights and norms.
    pub fn vram_bytes(&self) -> u64 {
        ((self.prenorm.len + self.postnorm.len + self.qnorm.len + self.knorm.len) as u64) * 4
            + self.wq.vram_bytes()
            + self.wk.vram_bytes()
            + self.wv.vram_bytes()
            + self.wo.vram_bytes()
            + self.attn_gate.vram_bytes()
            + self.mlp_gate.vram_bytes()
            + self.mlp_up.vram_bytes()
            + self.mlp_down.vram_bytes()
    }
}

/// GPU-resident Krea-2 DiT block (GQA `48/12`, gated attention, SwiGLU).
pub struct GpuKrea2DitBlock {
    pub prenorm: GpuBuffer,
    pub postnorm: GpuBuffer,
    pub mod_lin: GpuBuffer,
    pub qnorm: GpuBuffer,
    pub knorm: GpuBuffer,
    pub wq: GpuLinear,
    pub wk: GpuLinear,
    pub wv: GpuLinear,
    pub wo: GpuLinear,
    pub attn_gate: GpuLinear,
    pub mlp_gate: GpuLinear,
    pub mlp_up: GpuLinear,
    pub mlp_down: GpuLinear,
}

impl GpuKrea2DitBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Krea2DitBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            prenorm: dev.create_f32(&blk.prenorm),
            postnorm: dev.create_f32(&blk.postnorm),
            mod_lin: dev.create_f32(&blk.mod_lin),
            qnorm: dev.create_f32(&blk.qnorm),
            knorm: dev.create_f32(&blk.knorm),
            wq: GpuLinear::from_linear_layer(dev, &blk.wq, fmt)?,
            wk: GpuLinear::from_linear_layer(dev, &blk.wk, fmt)?,
            wv: GpuLinear::from_linear_layer(dev, &blk.wv, fmt)?,
            wo: GpuLinear::from_linear_layer(dev, &blk.wo, fmt)?,
            attn_gate: GpuLinear::from_linear_layer(dev, &blk.attn_gate, fmt)?,
            mlp_gate: GpuLinear::from_linear_layer(dev, &blk.mlp_gate, fmt)?,
            mlp_up: GpuLinear::from_linear_layer(dev, &blk.mlp_up, fmt)?,
            mlp_down: GpuLinear::from_linear_layer(dev, &blk.mlp_down, fmt)?,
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
        let load = |file: &mut File, suffix: &str| {
            GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.{suffix}"),
                None,
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.postnorm.scale"),
            )?),
            mod_lin: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.mod.lin"),
            )?),
            qnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load(file, "attn.wq.weight")?,
            wk: load(file, "attn.wk.weight")?,
            wv: load(file, "attn.wv.weight")?,
            wo: load(file, "attn.wo.weight")?,
            attn_gate: load(file, "attn.gate.weight")?,
            mlp_gate: load(file, "mlp.gate.weight")?,
            mlp_up: load(file, "mlp.up.weight")?,
            mlp_down: load(file, "mlp.down.weight")?,
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let load = |suffix: &str| {
            GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.{suffix}"),
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.postnorm.scale"),
            )?),
            mod_lin: dev.create_f32(&read_gguf_f32_vec(gguf, &format!("{prefix}.mod.lin"))?),
            qnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load("attn.wq.weight")?,
            wk: load("attn.wk.weight")?,
            wv: load("attn.wv.weight")?,
            wo: load("attn.wo.weight")?,
            attn_gate: load("attn.gate.weight")?,
            mlp_gate: load("mlp.gate.weight")?,
            mlp_up: load("mlp.up.weight")?,
            mlp_down: load("mlp.down.weight")?,
        })
    }
    /// GPU VRAM bytes occupied by this DiT block's weights and norms.
    pub fn vram_bytes(&self) -> u64 {
        ((self.prenorm.len + self.postnorm.len + self.mod_lin.len + self.qnorm.len + self.knorm.len)
            as u64)
            * 4
            + self.wq.vram_bytes()
            + self.wk.vram_bytes()
            + self.wv.vram_bytes()
            + self.wo.vram_bytes()
            + self.attn_gate.vram_bytes()
            + self.mlp_gate.vram_bytes()
            + self.mlp_up.vram_bytes()
            + self.mlp_down.vram_bytes()
    }
}

/// GPU-accelerated `krea-2-turbo` DiT engine.
pub struct GpuKrea2TurboDitModel {
    pub device: Arc<Device>,
    pub config: Krea2TurboConfig,
    pub first: GpuLinear,
    pub tmlp_0: GpuLinear,
    pub tmlp_2: GpuLinear,
    pub tproj_1: GpuLinear,
    pub txt_refiner_blocks: Vec<GpuKrea2TextRefinerBlock>,
    pub txtmlp_norm: GpuBuffer,
    pub txtmlp_1: GpuLinear,
    pub txtmlp_3: GpuLinear,
    pub blocks: Vec<GpuKrea2DitBlock>,
    pub last_norm: GpuBuffer,
    pub last_modulation: GpuBuffer,
    pub last_linear: GpuLinear,
}

impl GpuKrea2TurboDitModel {
    /// Upload host [`Krea2TurboWeights`] to GPU in the requested [`GpuWeightFormat`].
    pub fn from_host_weights(
        device: Arc<Device>,
        config: Krea2TurboConfig,
        weights: &Krea2TurboWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let txt_refiner_blocks = weights
            .txt_refiner_blocks
            .iter()
            .map(|b| GpuKrea2TextRefinerBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let blocks = weights
            .blocks
            .iter()
            .map(|b| GpuKrea2DitBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            first: GpuLinear::from_linear_layer(dev, &weights.first, GpuWeightFormat::F32)?,
            tmlp_0: GpuLinear::from_linear_layer(dev, &weights.tmlp_0, GpuWeightFormat::F32)?,
            tmlp_2: GpuLinear::from_linear_layer(dev, &weights.tmlp_2, GpuWeightFormat::F32)?,
            tproj_1: GpuLinear::from_linear_layer(dev, &weights.tproj_1, GpuWeightFormat::F32)?,
            txt_refiner_blocks,
            txtmlp_norm: dev.create_f32(&weights.txtmlp_norm),
            txtmlp_1: GpuLinear::from_linear_layer(dev, &weights.txtmlp_1, GpuWeightFormat::F32)?,
            txtmlp_3: GpuLinear::from_linear_layer(dev, &weights.txtmlp_3, GpuWeightFormat::F32)?,
            blocks,
            last_norm: dev.create_f32(&weights.last_norm),
            last_modulation: dev.create_f32(&weights.last_modulation),
            last_linear: GpuLinear::from_linear_layer(
                dev,
                &weights.last_linear,
                GpuWeightFormat::F32,
            )?,
            config,
            device,
        })
    }

    /// Load `krea-2-turbo` directly from safetensors (`BF16`, `I8` W8A8, `F16`, or `F32`).
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: Krea2TurboConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;

        let first = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "first.weight",
            Some("first.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_0 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tmlp.0.weight",
            Some("tmlp.0.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_2 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tmlp.2.weight",
            Some("tmlp.2.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tproj_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tproj.1.weight",
            Some("tproj.1.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let mut txt_refiner_blocks = Vec::with_capacity(config.txt_refiner_blocks);
        for i in 0..config.txt_refiner_blocks {
            txt_refiner_blocks.push(GpuKrea2TextRefinerBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("txtfusion.refiner_blocks.{i}"),
                override_fmt,
            )?);
        }
        let txtmlp_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "txtmlp.0.scale",
        )?);
        let txtmlp_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txtmlp.1.weight",
            Some("txtmlp.1.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let txtmlp_3 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txtmlp.3.weight",
            Some("txtmlp.3.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        for i in 0..config.num_blocks {
            blocks.push(GpuKrea2DitBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("blocks.{i}"),
                override_fmt,
            )?);
        }
        let last_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "last.norm.scale",
        )?);
        let last_modulation = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "last.modulation.lin",
        )?);
        let last_linear = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "last.linear.weight",
            Some("last.linear.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;

        Ok(Self {
            device,
            config,
            first,
            tmlp_0,
            tmlp_2,
            tproj_1,
            txt_refiner_blocks,
            txtmlp_norm,
            txtmlp_1,
            txtmlp_3,
            blocks,
            last_norm,
            last_modulation,
            last_linear,
        })
    }

    /// Load `krea-2-turbo` directly from GGUF (`Q8_0`, `BF16`, `F16`, or `F32`).
    pub fn from_gguf(
        device: Arc<Device>,
        path: &Path,
        config: Krea2TurboConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let gguf =
            GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
        let first = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "first.weight",
            Some("first.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_0 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tmlp.0.weight",
            Some("tmlp.0.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_2 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tmlp.2.weight",
            Some("tmlp.2.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tproj_1 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tproj.1.weight",
            Some("tproj.1.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let mut txt_refiner_blocks = Vec::with_capacity(config.txt_refiner_blocks);
        for i in 0..config.txt_refiner_blocks {
            txt_refiner_blocks.push(GpuKrea2TextRefinerBlock::from_gguf(
                dev,
                &gguf,
                &format!("txtfusion.refiner_blocks.{i}"),
                override_fmt,
            )?);
        }
        let txtmlp_norm = dev.create_f32(&read_gguf_f32_vec(&gguf, "txtmlp.0.scale")?);
        let txtmlp_1 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "txtmlp.1.weight",
            Some("txtmlp.1.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let txtmlp_3 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "txtmlp.3.weight",
            Some("txtmlp.3.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        for i in 0..config.num_blocks {
            blocks.push(GpuKrea2DitBlock::from_gguf(
                dev,
                &gguf,
                &format!("blocks.{i}"),
                override_fmt,
            )?);
        }
        let last_norm = dev.create_f32(&read_gguf_f32_vec(&gguf, "last.norm.scale")?);
        let last_modulation = dev.create_f32(&read_gguf_f32_vec(&gguf, "last.modulation.lin")?);
        let last_linear = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "last.linear.weight",
            Some("last.linear.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        Ok(Self {
            device,
            config,
            first,
            tmlp_0,
            tmlp_2,
            tproj_1,
            txt_refiner_blocks,
            txtmlp_norm,
            txtmlp_1,
            txtmlp_3,
            blocks,
            last_norm,
            last_modulation,
            last_linear,
        })
    }

    /// Total GPU VRAM bytes occupied by all `krea-2-turbo` weights on device.
    pub fn weight_vram_bytes(&self) -> u64 {
        let refiner: u64 = self
            .txt_refiner_blocks
            .iter()
            .map(GpuKrea2TextRefinerBlock::vram_bytes)
            .sum();
        let blocks: u64 = self.blocks.iter().map(GpuKrea2DitBlock::vram_bytes).sum();
        let vecs =
            ((self.txtmlp_norm.len + self.last_norm.len + self.last_modulation.len) as u64) * 4;
        self.first.vram_bytes()
            + self.tmlp_0.vram_bytes()
            + self.tmlp_2.vram_bytes()
            + self.tproj_1.vram_bytes()
            + refiner
            + self.txtmlp_1.vram_bytes()
            + self.txtmlp_3.vram_bytes()
            + blocks
            + self.last_linear.vram_bytes()
            + vecs
    }

    /// Execute one denoising step on GPU (text refiner + 28 GQA gated-attention DiT blocks).
    pub fn forward_step_gpu(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached(
            img_patches,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one denoising step on GPU with optional TeaCache residual reuse and
    /// shared-input `W8A8 INT8 convrot` pre-rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        cache: Option<&mut TeaCacheGpuState>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached_with_npu(
            img_patches,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            step_idx,
            total_steps,
            cache,
            None,
        )
    }

    /// Execute one denoising step on GPU with optional TeaCache residual reuse and
    /// unified GPU||NPU linear/FFN offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached_with_npu(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheGpuState>,
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("krea2 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("krea2 sequence length overflow")?;
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let mlp = cfg.mlp_hidden;
        let td = cfg.txt_dim;
        let t_mlp = cfg.txt_mlp_hidden;
        let eps = cfg.norm_eps;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let expected_img = img_len
            .checked_mul(cfg.patch_channels)
            .context("krea2 img_patches size overflow")?;
        let expected_txt = txt_len
            .checked_mul(td)
            .context("krea2 txt_tokens size overflow")?;

        ensure!(
            img_patches.len() == expected_img,
            "img_patches len mismatch"
        );
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");

        let gemm = GpuGemmScratch::new(
            dev,
            total_len,
            d.max(mlp).max(td).max(t_mlp),
            (6 * d).max(mlp).max(t_mlp),
        );

        // 1. Text refiner (`txtfusion.refiner_blocks`) on GPU.
        let txt = dev.create_f32(txt_tokens);
        let t_norm = dev.empty_f32(txt_len * td);
        let tq = dev.empty_f32(txt_len * td);
        let tk = dev.empty_f32(txt_len * td);
        let tv = dev.empty_f32(txt_len * td);
        let tq_n = dev.empty_f32(txt_len * td);
        let tk_n = dev.empty_f32(txt_len * td);
        let tg = dev.empty_f32(txt_len * td);
        let t_attn = dev.empty_f32(txt_len * td);
        let t_gated = dev.empty_f32(txt_len * td);
        let t_proj = dev.empty_f32(txt_len * td);
        let t_mg = dev.empty_f32(txt_len * t_mlp);
        let t_mu = dev.empty_f32(txt_len * t_mlp);
        let t_act = dev.empty_f32(txt_len * t_mlp);

        for rblk in &self.txt_refiner_blocks {
            norm::rms_norm(dev, &txt, &rblk.prenorm, &t_norm, txt_len, td, eps);
            forward_shared_input(
                dev,
                &t_norm,
                &[
                    (&rblk.wq, &tq),
                    (&rblk.wk, &tk),
                    (&rblk.wv, &tv),
                    (&rblk.attn_gate, &tg),
                ],
                &gemm,
                txt_len,
            );
            norm::rms_norm(
                dev,
                &tq,
                &rblk.qnorm,
                &tq_n,
                txt_len * cfg.txt_num_heads,
                cfg.head_dim,
                eps,
            );
            norm::rms_norm(
                dev,
                &tk,
                &rblk.knorm,
                &tk_n,
                txt_len * cfg.txt_num_heads,
                cfg.head_dim,
                eps,
            );
            bidirectional_attention_gpu(
                dev,
                &tq_n,
                &tk_n,
                &tv,
                &t_attn,
                txt_len,
                txt_len,
                cfg.txt_num_heads,
                cfg.txt_num_heads,
                cfg.head_dim,
                scale,
            );
            sigmoid_mul_chunked(dev, &t_attn, &tg, &t_gated, txt_len * td);
            if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                dev,
                npu,
                &rblk.wo,
                &t_gated,
                &t_proj,
                &gemm.partial,
                txt_len,
            ) {
                rblk.wo.forward(dev, &t_gated, &t_proj, &gemm, txt_len);
            }
            add_inplace_gpu(dev, &txt, &t_proj, txt_len * td);

            norm::rms_norm(dev, &txt, &rblk.postnorm, &t_norm, txt_len, td, eps);
            if !crate::models::npu_bridge::try_diffusion_gpu_ffn_npu(
                dev,
                npu,
                &rblk.mlp_gate,
                &rblk.mlp_up,
                &rblk.mlp_down,
                &t_norm,
                &t_proj,
                txt_len,
                false,
            ) {
                forward_swiglu_pair(
                    dev,
                    &t_norm,
                    &rblk.mlp_gate,
                    &rblk.mlp_up,
                    &t_mg,
                    &t_mu,
                    &t_act,
                    &gemm,
                    txt_len,
                );
                rblk.mlp_down.forward(dev, &t_act, &t_proj, &gemm, txt_len);
            }
            add_inplace_gpu(dev, &txt, &t_proj, txt_len * td);
        }

        // `txtmlp`: RMSNorm -> Linear(td -> d) -> SiLU -> Linear(d -> d).
        norm::rms_norm(dev, &txt, &self.txtmlp_norm, &t_norm, txt_len, td, eps);
        let txt_h = dev.empty_f32(txt_len * d);
        let txt_proj = dev.empty_f32(txt_len * d);
        self.txtmlp_1.forward(dev, &t_norm, &txt_h, &gemm, txt_len);
        activation::silu_inplace(dev, &txt_h, txt_len * d);
        self.txtmlp_3
            .forward(dev, &txt_h, &txt_proj, &gemm, txt_len);

        // 2. Timestep MLP (`tmlp` + `tproj`).
        let t_sin = dev.create_f32(&sinusoidal_timestep_embedding(
            timestep,
            cfg.time_embed_dim,
            10000.0,
        ));
        let t_emb0 = dev.empty_f32(d);
        let t_emb = dev.empty_f32(d);
        let t_mod_base = dev.empty_f32(6 * d);
        self.tmlp_0.forward(dev, &t_sin, &t_emb0, &gemm, 1);
        activation::silu_inplace(dev, &t_emb0, d);
        self.tmlp_2.forward(dev, &t_emb0, &t_emb, &gemm, 1);
        activation::silu_inplace(dev, &t_emb, d);
        self.tproj_1.forward(dev, &t_emb, &t_mod_base, &gemm, 1);

        // 3. Embed image patches (`first`) & concatenate `[txt, img]`.
        let img_in = dev.create_f32(img_patches);
        let img_proj = dev.empty_f32(img_len * d);
        self.first.forward(dev, &img_in, &img_proj, &gemm, img_len);

        let x = dev.empty_f32(total_len * d);
        concat_rows_gpu(dev, &txt_proj, &img_proj, &x, txt_len, img_len, d);
        let x_norm = dev.empty_f32(total_len * d);

        let decision = if let Some(st) = cache.as_deref_mut() {
            let fp = dev
                .read_f32(&t_mod_base)
                .map_err(|e| anyhow::anyhow!("read_f32 krea2 teacache fingerprint: {e}"))?;
            st.decide(step_idx, total_steps, &fp)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            if let Some(st) = cache.as_deref() {
                st.apply_residual_gpu(dev, &x, total_len * d)?;
            }
        } else {
            let x_in_snap = if cache.is_some() {
                let snap = dev.empty_f32(total_len * d);
                copy_gpu(dev, &x, &snap, total_len * d);
                Some(snap)
            } else {
                None
            };

            let (cos_host, sin_host) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
            let cos_gpu = dev.create_f32(&cos_host);
            let sin_gpu = dev.create_f32(&sin_host);

            // Reusable DiT scratch buffers (zero per-block allocations).
            let q = dev.empty_f32(total_len * d);
            let k = dev.empty_f32(total_len * kv_d);
            let v = dev.empty_f32(total_len * kv_d);
            let q_n = dev.empty_f32(total_len * d);
            let k_n = dev.empty_f32(total_len * kv_d);
            let ag = dev.empty_f32(total_len * d);
            let attn = dev.empty_f32(total_len * d);
            let attn_gated = dev.empty_f32(total_len * d);
            let proj_out = dev.empty_f32(total_len * d);
            let mlp_g = dev.empty_f32(total_len * mlp);
            let mlp_u = dev.empty_f32(total_len * mlp);
            let mlp_act = dev.empty_f32(total_len * mlp);
            let blk_mod = dev.empty_f32(6 * d);
            let zeros_6d = dev.zeros_f32(6 * d);

            // 4. Execute `num_blocks` GQA gated-attention DiT blocks on GPU.
            for blk in &self.blocks {
                // `blk_mod = t_mod_base + blk.mod_lin`
                concat_rows_gpu(dev, &t_mod_base, &zeros_6d, &blk_mod, 6 * d, 0, 1);
                add_inplace_gpu(dev, &blk_mod, &blk.mod_lin, 6 * d);

                let shift1 = blk_mod.slice_elems(0, d);
                let scale1 = blk_mod.slice_elems(d, d);
                let gate1 = blk_mod.slice_elems(2 * d, d);
                let shift2 = blk_mod.slice_elems(3 * d, d);
                let scale2 = blk_mod.slice_elems(4 * d, d);
                let gate2 = blk_mod.slice_elems(5 * d, d);

                rms_norm_modulate_gpu(
                    dev,
                    &x,
                    &blk.prenorm,
                    &scale1,
                    &shift1,
                    &x_norm,
                    total_len,
                    d,
                    eps,
                    true,
                );
                forward_shared_input(
                    dev,
                    &x_norm,
                    &[
                        (&blk.wq, &q),
                        (&blk.wk, &k),
                        (&blk.wv, &v),
                        (&blk.attn_gate, &ag),
                    ],
                    &gemm,
                    total_len,
                );

                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &q,
                    &blk.qnorm,
                    &cos_gpu,
                    &sin_gpu,
                    &q_n,
                    total_len,
                    cfg.num_q_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &k,
                    &blk.knorm,
                    &cos_gpu,
                    &sin_gpu,
                    &k_n,
                    total_len,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    eps,
                );

                bidirectional_attention_gpu(
                    dev,
                    &q,
                    &k,
                    &v,
                    &attn,
                    total_len,
                    total_len,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    scale,
                );
                sigmoid_mul_chunked(dev, &attn, &ag, &attn_gated, total_len * d);
                blk.wo
                    .forward(dev, &attn_gated, &proj_out, &gemm, total_len);
                norm::residual_gated_add(dev, &x, &gate1, &proj_out, total_len, d, true);

                rms_norm_modulate_gpu(
                    dev,
                    &x,
                    &blk.postnorm,
                    &scale2,
                    &shift2,
                    &x_norm,
                    total_len,
                    d,
                    eps,
                    true,
                );
                if !crate::models::npu_bridge::try_diffusion_gpu_ffn_npu(
                    dev,
                    npu,
                    &blk.mlp_gate,
                    &blk.mlp_up,
                    &blk.mlp_down,
                    &x_norm,
                    &proj_out,
                    total_len,
                    false,
                ) {
                    forward_swiglu_pair(
                        dev,
                        &x_norm,
                        &blk.mlp_gate,
                        &blk.mlp_up,
                        &mlp_g,
                        &mlp_u,
                        &mlp_act,
                        &gemm,
                        total_len,
                    );
                    blk.mlp_down
                        .forward(dev, &mlp_act, &proj_out, &gemm, total_len);
                }
                norm::residual_gated_add(dev, &x, &gate2, &proj_out, total_len, d, true);
            }

            if let (Some(st), Some(snap)) = (cache, x_in_snap.as_ref()) {
                st.store_residual_gpu(dev, &x, snap, total_len * d);
            }
        }

        // 5. Final RMSNorm + modulation + `last.linear` over image tokens.
        let img_slice = x.slice_elems(txt_len * d, img_len * d);
        let l_shift = self.last_modulation.slice_elems(0, d);
        let l_scale = self.last_modulation.slice_elems(d, d);
        rms_norm_modulate_gpu(
            dev,
            &img_slice,
            &self.last_norm,
            &l_scale,
            &l_shift,
            &x_norm,
            img_len,
            d,
            eps,
            true,
        );
        let out_gpu = dev.empty_f32(img_len * cfg.patch_channels);
        self.last_linear
            .forward(dev, &x_norm, &out_gpu, &gemm, img_len);
        dev.read_f32(&out_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 krea2 out: {e}"))
    }

    /// Execute a multi-step Rectified Flow Euler denoising pass on GPU with TeaCache.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_teacache(
        &self,
        initial_patches: &[f32],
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
        let mut sample = initial_patches.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step_gpu_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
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
        initial_patches: &[f32],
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
        let mut sample = initial_patches.to_vec();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;
    use std::io::Write;

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * seed + 0.19).cos()) * scale)
            .collect()
    }

    fn det_linear(
        out_dim: usize,
        in_dim: usize,
        seed: f32,
        scale: f32,
        with_bias: bool,
    ) -> LinearLayer {
        LinearLayer::new(
            out_dim,
            in_dim,
            det_vec(out_dim * in_dim, seed, scale),
            if with_bias {
                Some(det_vec(out_dim, seed + 0.31, scale * 0.2))
            } else {
                None
            },
        )
        .unwrap()
    }

    fn build_weights(cfg: &Krea2TurboConfig) -> Krea2TurboWeights {
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let mlp = cfg.mlp_hidden;
        let td = cfg.txt_dim;
        let t_mlp = cfg.txt_mlp_hidden;

        let txt_refiner_blocks = (0..cfg.txt_refiner_blocks)
            .map(|i| {
                let s = 1.0 + i as f32;
                Krea2TextRefinerBlockWeights {
                    prenorm: vec![1.0; td],
                    postnorm: vec![1.0; td],
                    qnorm: vec![1.0; cfg.head_dim],
                    knorm: vec![1.0; cfg.head_dim],
                    wq: det_linear(td, td, s + 0.1, 0.04, false),
                    wk: det_linear(td, td, s + 0.2, 0.04, false),
                    wv: det_linear(td, td, s + 0.3, 0.04, false),
                    wo: det_linear(td, td, s + 0.4, 0.04, false),
                    attn_gate: det_linear(td, td, s + 0.5, 0.04, false),
                    mlp_gate: det_linear(t_mlp, td, s + 0.6, 0.04, false),
                    mlp_up: det_linear(t_mlp, td, s + 0.7, 0.04, false),
                    mlp_down: det_linear(td, t_mlp, s + 0.8, 0.04, false),
                }
            })
            .collect();

        let blocks = (0..cfg.num_blocks)
            .map(|i| {
                let s = 5.0 + i as f32;
                Krea2DitBlockWeights {
                    prenorm: vec![1.0; d],
                    postnorm: vec![1.0; d],
                    mod_lin: det_vec(6 * d, s + 0.05, 0.08),
                    qnorm: vec![1.0; cfg.head_dim],
                    knorm: vec![1.0; cfg.head_dim],
                    wq: det_linear(d, d, s + 0.1, 0.04, false),
                    wk: det_linear(kv_d, d, s + 0.2, 0.04, false),
                    wv: det_linear(kv_d, d, s + 0.3, 0.04, false),
                    wo: det_linear(d, d, s + 0.4, 0.04, false),
                    attn_gate: det_linear(d, d, s + 0.5, 0.04, false),
                    mlp_gate: det_linear(mlp, d, s + 0.6, 0.04, false),
                    mlp_up: det_linear(mlp, d, s + 0.7, 0.04, false),
                    mlp_down: det_linear(d, mlp, s + 0.8, 0.04, false),
                }
            })
            .collect();

        Krea2TurboWeights {
            first: det_linear(d, cfg.patch_channels, 0.11, 0.06, true),
            tmlp_0: det_linear(d, cfg.time_embed_dim, 0.17, 0.05, true),
            tmlp_2: det_linear(d, d, 0.23, 0.05, true),
            tproj_1: det_linear(6 * d, d, 0.29, 0.04, true),
            txt_refiner_blocks,
            txtmlp_norm: vec![1.0; td],
            txtmlp_1: det_linear(d, td, 0.37, 0.05, true),
            txtmlp_3: det_linear(d, d, 0.41, 0.05, true),
            blocks,
            last_norm: vec![1.0; d],
            last_modulation: det_vec(2 * d, 0.53, 0.1),
            last_linear: det_linear(cfg.patch_channels, d, 0.59, 0.05, true),
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn write_test_safetensors(path: &Path, items: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in items {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn krea2_turbo_taylorseer_forecasts_nonuniform_and_auto_disables_4step() {
        let cfg = Krea2TurboConfig::tiny_for_test();
        let weights = build_weights(&cfg);
        let model = Krea2TurboDitModel::new(cfg.clone(), weights);
        let img = det_vec(4 * 4 * cfg.patch_channels, 0.61, 0.3);
        let txt = det_vec(5 * cfg.txt_dim, 0.73, 0.25);

        // 8-step shifted schedule produces non-uniform timesteps; TaylorSeer stays enabled.
        let sched = RectifiedFlowSchedule::new(8, 3.0).unwrap();
        let taylor_cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 2,
            total_steps: 8,
            min_steps_to_enable: 5,
        };
        let (out, _tc_stats, ts_stats) = model
            .denoise_with_taylorseer(&img, 4, 4, &txt, 5, sched, taylor_cfg)
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(ts_stats.enabled);
        assert!(!ts_stats.auto_disabled);
        assert_eq!(ts_stats.total_steps, 8);

        // 4-step distilled trajectory auto-disables TaylorSeer (zero skips, exact uncached).
        let sched4 = RectifiedFlowSchedule::new(4, 1.0).unwrap();
        let (out4, tc4, ts4) = model
            .denoise_with_taylorseer(&img, 4, 4, &txt, 5, sched4, TaylorSeerConfig::new(2, 15))
            .unwrap();
        assert!(!ts4.enabled);
        assert!(ts4.auto_disabled);
        assert_eq!(ts4.total_steps, 4);
        assert_eq!(ts4.full_evaluations, 4);
        assert_eq!(ts4.forecast_checks, 0);
        assert_eq!(ts4.forecast_guided_skips, 0);
        assert_eq!(tc4.cache_hits, 0);
        let mut ref_sample = img.clone();
        for pair in sched4.sigmas().windows(2) {
            let vel = model
                .forward_step_cached(&ref_sample, 4, 4, &txt, 5, pair[0], 0, 1, None)
                .unwrap();
            RectifiedFlowSchedule::euler_step(&mut ref_sample, &vel, pair[1] - pair[0]).unwrap();
        }
        let max_diff = max_abs_diff(&out4, &ref_sample);
        assert!(max_diff < 1e-5, "4-step auto-disable drift={max_diff}");
    }

    #[test]
    fn krea2_turbo_cpu_vs_gpu_strict_gqa_parity_and_quantized() {
        let Some(dev) = try_test_device() else {
            return;
        };

        // 1. Tiny GQA config (`4` Q / `2` KV heads, `head_dim = 8`).
        let cfg = Krea2TurboConfig::tiny_for_test();
        let weights = build_weights(&cfg);
        let cpu = Krea2TurboDitModel::new(cfg.clone(), weights.clone());
        let gpu = GpuKrea2TurboDitModel::from_host_weights(
            dev.clone(),
            cfg.clone(),
            &weights,
            GpuWeightFormat::F32,
        )
        .unwrap();

        let img = det_vec(4 * 4 * cfg.patch_channels, 0.61, 0.3);
        let txt = det_vec(5 * cfg.txt_dim, 0.73, 0.25);
        let cpu_out = cpu.forward_step(&img, 4, 4, &txt, 5, 0.6).unwrap();
        let gpu_out = gpu.forward_step_gpu(&img, 4, 4, &txt, 5, 0.6).unwrap();
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(diff < 1e-4, "Krea-2 Turbo tiny GQA F32 max_abs={diff}");

        // 2. FlashAttention GQA config (`4` Q / `2` KV heads, `head_dim = 64`) + BF16/Q8_0/W8A8!
        let fcfg = Krea2TurboConfig::tiny_flash_for_test();
        let fw = build_weights(&fcfg);
        let cpu_f = Krea2TurboDitModel::new(fcfg.clone(), fw.clone());
        let img_f = det_vec(4 * 4 * fcfg.patch_channels, 0.51, 0.25);
        let txt_f = det_vec(4 * fcfg.txt_dim, 0.67, 0.2);
        let ref_out = cpu_f.forward_step(&img_f, 4, 4, &txt_f, 4, 0.4).unwrap();

        let gpu_f32 = GpuKrea2TurboDitModel::from_host_weights(
            dev.clone(),
            fcfg.clone(),
            &fw,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let out_f32 = gpu_f32
            .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.4)
            .unwrap();
        let diff_f = max_abs_diff(&ref_out, &out_f32);
        assert!(
            diff_f < 2e-3,
            "Krea-2 Turbo GQA FlashAttention (head_dim=64) F32 max_abs={diff_f}"
        );

        for (fmt, tol) in [
            (GpuWeightFormat::Bf16Packed, 5e-2),
            (GpuWeightFormat::Q8_0SoA, 5e-2),
            (GpuWeightFormat::W8A8Int8, 5e-2),
            (GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 }, 5e-2),
            (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
        ] {
            let gpu_q =
                GpuKrea2TurboDitModel::from_host_weights(dev.clone(), fcfg.clone(), &fw, fmt)
                    .unwrap();
            let out_q = gpu_q
                .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.4)
                .unwrap();
            assert!(out_q.iter().all(|v| v.is_finite()));
            let d_q = max_abs_diff(&ref_out, &out_q);
            assert!(
                d_q < tol,
                "Krea-2 Turbo {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
            );
        }

        // Verify CPU-vs-GPU TeaCache parity + cache-hit speedup on multi-step trajectory.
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
            "Krea-2 Turbo TeaCache CPU-vs-GPU parity max_abs={tc_parity}"
        );
    }

    #[test]
    fn krea2_turbo_safetensors_roundtrip() {
        let cfg = Krea2TurboConfig::tiny_for_test();
        let w = build_weights(&cfg);
        let dir =
            std::env::temp_dir().join(format!("dubu_krea2_turbo_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("krea2_tiny.safetensors");

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        fn push_lin(
            owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            prefix: &str,
            l: &LinearLayer,
        ) {
            owned.push((
                format!("{prefix}.weight"),
                vec![l.out_dim, l.in_dim],
                l.weight.clone(),
            ));
            if let Some(b) = &l.bias {
                owned.push((format!("{prefix}.bias"), vec![l.out_dim], b.clone()));
            }
        }
        push_lin(&mut owned, "first", &w.first);
        push_lin(&mut owned, "tmlp.0", &w.tmlp_0);
        push_lin(&mut owned, "tmlp.2", &w.tmlp_2);
        push_lin(&mut owned, "tproj.1", &w.tproj_1);
        owned.push((
            "txtmlp.0.scale".to_string(),
            vec![cfg.txt_dim],
            w.txtmlp_norm.clone(),
        ));
        push_lin(&mut owned, "txtmlp.1", &w.txtmlp_1);
        push_lin(&mut owned, "txtmlp.3", &w.txtmlp_3);
        owned.push((
            "last.norm.scale".to_string(),
            vec![cfg.hidden_size],
            w.last_norm.clone(),
        ));
        owned.push((
            "last.modulation.lin".to_string(),
            vec![2, cfg.hidden_size],
            w.last_modulation.clone(),
        ));
        push_lin(&mut owned, "last.linear", &w.last_linear);

        for (i, b) in w.txt_refiner_blocks.iter().enumerate() {
            let p = format!("txtfusion.refiner_blocks.{i}");
            owned.push((
                format!("{p}.prenorm.scale"),
                vec![cfg.txt_dim],
                b.prenorm.clone(),
            ));
            owned.push((
                format!("{p}.postnorm.scale"),
                vec![cfg.txt_dim],
                b.postnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.qnorm.scale"),
                vec![cfg.head_dim],
                b.qnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.knorm.scale"),
                vec![cfg.head_dim],
                b.knorm.clone(),
            ));
            push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
            push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
            push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
            push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
            push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
            push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
            push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
            push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
        }
        for (i, b) in w.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            owned.push((
                format!("{p}.prenorm.scale"),
                vec![cfg.hidden_size],
                b.prenorm.clone(),
            ));
            owned.push((
                format!("{p}.postnorm.scale"),
                vec![cfg.hidden_size],
                b.postnorm.clone(),
            ));
            owned.push((
                format!("{p}.mod.lin"),
                vec![6 * cfg.hidden_size],
                b.mod_lin.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.qnorm.scale"),
                vec![cfg.head_dim],
                b.qnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.knorm.scale"),
                vec![cfg.head_dim],
                b.knorm.clone(),
            ));
            push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
            push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
            push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
            push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
            push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
            push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
            push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
            push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
        }

        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_test_safetensors(&path, &refs);

        let rep = inspect_krea2_turbo_safetensors(&path).unwrap();
        assert_eq!(rep.dit_blocks, cfg.num_blocks);
        assert_eq!(rep.txt_refiner_blocks, cfg.txt_refiner_blocks);
        assert!(rep.has_first_and_last);
        assert!(rep.has_gated_attention);
        assert!(rep.has_gqa_kv);

        let cpu = Krea2TurboDitModel::new(cfg.clone(), w);
        let img = det_vec(2 * 2 * cfg.patch_channels, 0.37, 0.3);
        let txt = det_vec(3 * cfg.txt_dim, 0.43, 0.25);
        let c_out = cpu.forward_step(&img, 2, 2, &txt, 3, 0.5).unwrap();
        assert_eq!(c_out.len(), 2 * 2 * cfg.patch_channels);
        assert!(c_out.iter().all(|v| v.is_finite()));
        if let Some(dev) = try_test_device() {
            let gpu =
                GpuKrea2TurboDitModel::from_safetensors(dev, &path, cfg.clone(), None).unwrap();
            let g_out = gpu.forward_step_gpu(&img, 2, 2, &txt, 3, 0.5).unwrap();
            assert!(max_abs_diff(&c_out, &g_out) < 1e-4);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn krea2_turbo_media_speed_convrot_and_fp8_safetensors_end_to_end() {
        use dubu_core::core::media_quant::{
            MediaQuantConfig, MediaQuantFormat, quantize_media_safetensors,
        };

        let cfg = Krea2TurboConfig::tiny_flash_for_test();
        let w = build_weights(&cfg);
        let dir = std::env::temp_dir().join(format!(
            "dubu_krea2_media_speed_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("krea2_flash_f32.safetensors");

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        fn push_lin(
            owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            prefix: &str,
            l: &LinearLayer,
        ) {
            owned.push((
                format!("{prefix}.weight"),
                vec![l.out_dim, l.in_dim],
                l.weight.clone(),
            ));
            if let Some(b) = &l.bias {
                owned.push((format!("{prefix}.bias"), vec![l.out_dim], b.clone()));
            }
        }
        push_lin(&mut owned, "first", &w.first);
        push_lin(&mut owned, "tmlp.0", &w.tmlp_0);
        push_lin(&mut owned, "tmlp.2", &w.tmlp_2);
        push_lin(&mut owned, "tproj.1", &w.tproj_1);
        owned.push((
            "txtmlp.0.scale".to_string(),
            vec![cfg.txt_dim],
            w.txtmlp_norm.clone(),
        ));
        push_lin(&mut owned, "txtmlp.1", &w.txtmlp_1);
        push_lin(&mut owned, "txtmlp.3", &w.txtmlp_3);
        owned.push((
            "last.norm.scale".to_string(),
            vec![cfg.hidden_size],
            w.last_norm.clone(),
        ));
        owned.push((
            "last.modulation.lin".to_string(),
            vec![2, cfg.hidden_size],
            w.last_modulation.clone(),
        ));
        push_lin(&mut owned, "last.linear", &w.last_linear);
        for (i, b) in w.txt_refiner_blocks.iter().enumerate() {
            let p = format!("txtfusion.refiner_blocks.{i}");
            owned.push((
                format!("{p}.prenorm.scale"),
                vec![cfg.txt_dim],
                b.prenorm.clone(),
            ));
            owned.push((
                format!("{p}.postnorm.scale"),
                vec![cfg.txt_dim],
                b.postnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.qnorm.scale"),
                vec![cfg.head_dim],
                b.qnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.knorm.scale"),
                vec![cfg.head_dim],
                b.knorm.clone(),
            ));
            push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
            push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
            push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
            push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
            push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
            push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
            push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
            push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
        }
        for (i, b) in w.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            owned.push((
                format!("{p}.prenorm.scale"),
                vec![cfg.hidden_size],
                b.prenorm.clone(),
            ));
            owned.push((
                format!("{p}.postnorm.scale"),
                vec![cfg.hidden_size],
                b.postnorm.clone(),
            ));
            owned.push((
                format!("{p}.mod.lin"),
                vec![6 * cfg.hidden_size],
                b.mod_lin.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.qnorm.scale"),
                vec![cfg.head_dim],
                b.qnorm.clone(),
            ));
            owned.push((
                format!("{p}.attn.qknorm.knorm.scale"),
                vec![cfg.head_dim],
                b.knorm.clone(),
            ));
            push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
            push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
            push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
            push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
            push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
            push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
            push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
            push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
        }
        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_test_safetensors(&src_path, &refs);

        let convrot_path = dir.join("krea2_int8_convrot.safetensors");
        let fp8_path = dir.join("krea2_fp8_e4m3.safetensors");
        let cr_rep = quantize_media_safetensors(
            &src_path,
            &convrot_path,
            &MediaQuantConfig {
                format: MediaQuantFormat::W8A8Int8ConvRot { group_size: 256 },
                min_elements: 16_384,
                min_dim: 128,
                write_receipt: false,
            },
        )
        .unwrap();
        assert!(cr_rep.quantized_tensors >= 10);

        let fp8_rep = quantize_media_safetensors(
            &src_path,
            &fp8_path,
            &MediaQuantConfig {
                format: MediaQuantFormat::Fp8E4M3Scaled,
                min_elements: 16_384,
                min_dim: 128,
                write_receipt: false,
            },
        )
        .unwrap();
        assert!(fp8_rep.quantized_tensors >= 10);

        if let Some(dev) = try_test_device() {
            let cpu = Krea2TurboDitModel::new(cfg.clone(), w);
            let img = det_vec(4 * 4 * cfg.patch_channels, 0.51, 0.25);
            let txt = det_vec(4 * cfg.txt_dim, 0.67, 0.2);
            let ref_out = cpu.forward_step(&img, 4, 4, &txt, 4, 0.4).unwrap();

            let gpu_bf16 = GpuKrea2TurboDitModel::from_safetensors(
                dev.clone(),
                &src_path,
                cfg.clone(),
                Some(GpuWeightFormat::Bf16Packed),
            )
            .unwrap();
            let gpu_cr = GpuKrea2TurboDitModel::from_safetensors(
                dev.clone(),
                &convrot_path,
                cfg.clone(),
                None,
            )
            .unwrap();
            let gpu_fp8 =
                GpuKrea2TurboDitModel::from_safetensors(dev, &fp8_path, cfg.clone(), None).unwrap();

            assert_eq!(gpu_cr.blocks[0].wq.convrot_group_size, Some(256));
            assert_eq!(gpu_fp8.blocks[0].wq.format, GpuWeightFormat::Fp8E4M3Scaled);
            assert!(gpu_cr.weight_vram_bytes() < gpu_bf16.weight_vram_bytes());
            assert!(gpu_fp8.weight_vram_bytes() < gpu_bf16.weight_vram_bytes());

            let out_cr = gpu_cr.forward_step_gpu(&img, 4, 4, &txt, 4, 0.4).unwrap();
            let out_fp8 = gpu_fp8.forward_step_gpu(&img, 4, 4, &txt, 4, 0.4).unwrap();
            assert!(max_abs_diff(&ref_out, &out_cr) < 5e-2);
            assert!(max_abs_diff(&ref_out, &out_fp8) < 8e-2);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn krea2_turbo_inspects_real_staged_safetensors() {
        let Ok(root) = std::env::var("DUBU_REAL_MEDIA_ROOT") else {
            return;
        };
        let path = Path::new(&root).join("diffusion_models/krea2_turbo_bf16.safetensors");
        let rep = inspect_krea2_turbo_safetensors(&path).unwrap();
        assert_eq!(rep.total_tensors, 430);
        assert_eq!(rep.dit_blocks, 28);
        assert_eq!(rep.txt_refiner_blocks, 2);
        assert_eq!(rep.txt_layerwise_blocks, 2);
        assert!(rep.has_first_and_last);
        assert!(rep.has_gated_attention);
        assert!(rep.has_gqa_kv);
    }
}
