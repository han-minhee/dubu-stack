use std::collections::HashMap;
use std::time::Instant;

use dubu_core::DubuShardFile;
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, lora,
    moe, norm, rope, sampling, uma_quant_kernels,
};

fn gpu_zero_f32(dev: &UmaDevice, len: usize) -> GpuBuffer {
    let buf = dev.empty_f32(len);
    sampling::zero_f32(dev, &buf, len.max(1));
    buf
}
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    HostEmbeddingTable, PackedMoeProj, add_inplace, compute_ngram_hash_indices, copy_slice,
    cpu_l2_norm, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm, cpu_rope_ex,
    cpu_sigmoid, load_matrix, load_matrix_any, load_opt_matrix, load_opt_matrix_any,
    load_opt_vec_any, load_packed_moe_proj, load_vec_any, split_deltanet_qkv,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::lora::{
    LoraAdapter, LoraExecMode, LoraPair, LoraRuntimeContext, merge_moe_proj_q8_0,
    merge_weight_matrix_bf16, merge_weight_matrix_q8_0,
};
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};

#[derive(Debug, Clone, Default)]
pub struct Qwen4DecodeProfile {
    pub embed_ms: f64,
    pub ple_ms: f64,
    pub hc_ms: f64,
    pub deltanet_ms: f64,
    pub qsa_ms: f64,
    pub moe_router_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub kernel_launches: usize,
}

pub struct Qwen4HcMixWeights {
    pub norm: GpuBuffer,
    pub down: Option<WeightMatrix>,
    pub up: WeightMatrix,
    pub inject: Option<WeightMatrix>,
    pub down_inject: Option<WeightMatrix>,
    pub hc_lr: usize,
    pub full_channel_gate: bool,
}

impl Qwen4HcMixWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.norm.byte_len() as u64
            + self.up.gpu_bytes()
            + self.down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
            + self.inject.as_ref().map_or(0, WeightMatrix::gpu_bytes)
            + self.down_inject.as_ref().map_or(0, WeightMatrix::gpu_bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Qwen4AttnWeights {
    Linear {
        qkv_gate: Option<WeightMatrix>,
        qkv_gate_ba_fused: bool,
        wqkv: Option<WeightMatrix>,
        wqkv_gate: Option<WeightMatrix>,
        beta_alpha: Option<WeightMatrix>,
        ssm_beta: Option<WeightMatrix>,
        ssm_alpha: Option<WeightMatrix>,
        ssm_dt: GpuBuffer,
        ssm_a: GpuBuffer,
        ssm_conv1d: GpuBuffer,
        ssm_norm: GpuBuffer,
        ssm_out: WeightMatrix,
    },
    Qsa {
        wq: WeightMatrix, // interleaved [Q | gate] -> 2 * n_heads * head_dim
        wk: WeightMatrix,
        wv: WeightMatrix,
        wo: WeightMatrix,
        q_norm: GpuBuffer,
        k_norm: GpuBuffer,
        index_q_proj: Option<WeightMatrix>,
        index_k_proj: Option<WeightMatrix>,
        index_q_norm: Option<GpuBuffer>,
        index_k_norm: Option<GpuBuffer>,
    },
}

pub struct Qwen4SharedExpertWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
    pub gate_inp: Option<WeightMatrix>,
}

impl Qwen4SharedExpertWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.gate.gpu_bytes()
            + self.up.gpu_bytes()
            + self.down.gpu_bytes()
            + self.gate_inp.as_ref().map_or(0, WeightMatrix::gpu_bytes)
    }
}

pub struct Qwen4FfnWeights {
    pub router: WeightMatrix,
    pub gate_exps: PackedMoeProj,
    pub up_exps: PackedMoeProj,
    pub down_exps: PackedMoeProj,
    pub shared: Option<Qwen4SharedExpertWeights>,
    pub router_has_shared_gate: bool,
}

impl Qwen4FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let n_exp = self.gate_exps.n_experts().max(1);
        let active_exps = n_experts_used.min(n_exp) as u64;
        let exp_total =
            self.gate_exps.byte_size() + self.up_exps.byte_size() + self.down_exps.byte_size();
        let active_bytes = (exp_total * active_exps) / (n_exp as u64);
        self.router.gpu_bytes()
            + active_bytes
            + self
                .shared
                .as_ref()
                .map_or(0, Qwen4SharedExpertWeights::gpu_bytes)
    }
}

pub struct Qwen4PleLayerWeights {
    pub key: WeightMatrix,
    pub value: WeightMatrix,
    pub norm_key: GpuBuffer,
    pub norm_query: GpuBuffer,
    pub norm_conv: GpuBuffer,
    pub conv1d: GpuBuffer,
}

impl Qwen4PleLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.key.gpu_bytes()
            + self.value.gpu_bytes()
            + (self.norm_key.byte_len()
                + self.norm_query.byte_len()
                + self.norm_conv.byte_len()
                + self.conv1d.byte_len()) as u64
    }
}

pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: Qwen4FfnWeights,
    pub ple: Option<Qwen4PleLayerWeights>,
}

impl Qwen4LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total =
            self.attn_hc.gpu_bytes() + self.ffn_hc.gpu_bytes() + self.ffn.gpu_bytes(n_experts_used);
        match &self.attn {
            Qwen4AttnWeights::Linear {
                qkv_gate,
                qkv_gate_ba_fused: _,
                wqkv,
                wqkv_gate,
                beta_alpha,
                ssm_beta,
                ssm_alpha,
                ssm_dt,
                ssm_a,
                ssm_conv1d,
                ssm_norm,
                ssm_out,
            } => {
                total += qkv_gate.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + wqkv.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + wqkv_gate.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + beta_alpha.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_beta.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_alpha.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_out.gpu_bytes()
                    + (ssm_dt.byte_len()
                        + ssm_a.byte_len()
                        + ssm_conv1d.byte_len()
                        + ssm_norm.byte_len()) as u64;
            }
            Qwen4AttnWeights::Qsa {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                index_q_proj,
                index_k_proj,
                index_q_norm,
                index_k_norm,
            } => {
                total += wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wo.gpu_bytes()
                    + (q_norm.byte_len() + k_norm.byte_len()) as u64
                    + index_q_proj.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + index_k_proj.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + index_q_norm.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + index_k_norm.as_ref().map_or(0, |b| b.byte_len() as u64);
            }
        }
        if let Some(ple) = &self.ple {
            total += ple.gpu_bytes();
        }
        total
    }
}

pub struct Qwen4MtpWeights {
    pub enorm: GpuBuffer,
    pub hnorm: GpuBuffer,
    pub eh_proj: WeightMatrix,
    pub hc_head_norm: Option<GpuBuffer>,
    pub hc_head_down: Option<WeightMatrix>,
    pub hc_head_up: Option<WeightMatrix>,
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: Qwen4FfnWeights,
}

pub struct Qwen4Weights {
    pub layers: Vec<Qwen4LayerWeights>,
    pub layer_offset: usize,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub per_layer_tok_embd_scale: f32,
    pub hc_head_norm: GpuBuffer,
    pub hc_head_down: WeightMatrix,
    pub hc_head_up: WeightMatrix,
    pub mtp: Option<Qwen4MtpWeights>,
    pub(crate) lora_shadow_2d: HashMap<String, WeightMatrix>,
    pub(crate) lora_shadow_moe: HashMap<String, PackedMoeProj>,
    pub merged_lora_name: Option<String>,
}

impl Qwen4Weights {
    pub fn supports_self_draft(&self) -> bool {
        if std::env::var("DUBU_QWEN4_ALLOW_2BIT_SELF_DRAFT")
            .ok()
            .as_deref()
            != Some("1")
        {
            return false;
        }
        self.layers.iter().any(|l| {
            matches!(&l.ffn.gate_exps, PackedMoeProj::UProg24 { .. })
                || match &l.attn {
                    Qwen4AttnWeights::Linear {
                        qkv_gate,
                        wqkv,
                        ssm_out,
                        ..
                    } => {
                        qkv_gate
                            .as_ref()
                            .is_some_and(|m| matches!(m, WeightMatrix::UProg24 { .. }))
                            || wqkv
                                .as_ref()
                                .is_some_and(|m| matches!(m, WeightMatrix::UProg24 { .. }))
                            || matches!(ssm_out, WeightMatrix::UProg24 { .. })
                    }
                    Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                        matches!(wq, WeightMatrix::UProg24 { .. })
                            || matches!(wk, WeightMatrix::UProg24 { .. })
                            || matches!(wv, WeightMatrix::UProg24 { .. })
                            || matches!(wo, WeightMatrix::UProg24 { .. })
                    }
                }
        })
    }

    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.hc_head_norm.byte_len() as u64
            + self.hc_head_down.gpu_bytes()
            + self.hc_head_up.gpu_bytes();
        // Exclude host-resident mmap `per_layer_tok_embd`.
        for layer in &self.layers {
            total += layer.gpu_bytes(n_experts_used);
        }
        total
    }

    pub fn unmerge_lora(&mut self) {
        if self.lora_shadow_2d.is_empty() && self.lora_shadow_moe.is_empty() {
            self.merged_lora_name = None;
            return;
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.attn {
                Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_q.weight"))
                    {
                        *wq = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_k.weight"))
                    {
                        *wk = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_v.weight"))
                    {
                        *wv = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_output.weight"))
                    {
                        *wo = orig;
                    }
                }
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_out,
                    ..
                } => {
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_qkv_gate.weight"))
                    {
                        *qkv_gate = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_qkv.weight"))
                    {
                        *wqkv = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_gate.weight"))
                    {
                        *wqkv_gate = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.ssm_beta_alpha.weight"))
                    {
                        *beta_alpha = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.ssm_out.weight"))
                    {
                        *ssm_out = orig;
                    }
                }
            }
            if let Some(sh) = layer.ffn.shared.as_mut() {
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_gate_shexp.weight"))
                {
                    sh.gate = orig;
                }
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_up_shexp.weight"))
                {
                    sh.up = orig;
                }
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_down_shexp.weight"))
                {
                    sh.down = orig;
                }
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_gate_exps.weight"))
            {
                layer.ffn.gate_exps = orig;
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_up_exps.weight"))
            {
                layer.ffn.up_exps = orig;
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_down_exps.weight"))
            {
                layer.ffn.down_exps = orig;
            }
        }
        self.merged_lora_name = None;
    }

    pub fn merge_lora(
        &mut self,
        dev: &UmaDevice,
        adapter: &LoraAdapter,
        mode: LoraExecMode,
    ) -> Result<()> {
        self.unmerge_lora();
        let use_bf16 = mode == LoraExecMode::MergedBf16;
        let scale = adapter.user_scale;

        let merge_2d = |target: &str,
                        mat: &mut WeightMatrix,
                        shadows: &mut HashMap<String, WeightMatrix>|
         -> Result<()> {
            let Some(pair) = adapter.pairs.get(target) else {
                return Ok(());
            };
            if pair.n_experts != 1 {
                return Ok(());
            }
            let merged = if use_bf16 {
                merge_weight_matrix_bf16(dev, mat, pair, scale)?
            } else {
                merge_weight_matrix_q8_0(dev, mat, pair, scale)?
            };
            let orig = std::mem::replace(mat, merged);
            shadows.insert(target.to_string(), orig);
            Ok(())
        };

        let merge_3d = |target: &str,
                        proj: &mut PackedMoeProj,
                        shadows: &mut HashMap<String, PackedMoeProj>|
         -> Result<()> {
            let Some(pair) = adapter.pairs.get(target) else {
                return Ok(());
            };
            if pair.n_experts <= 1 {
                return Ok(());
            }
            let merged = merge_moe_proj_q8_0(dev, proj, pair, scale)?;
            let orig = std::mem::replace(proj, merged);
            shadows.insert(target.to_string(), orig);
            Ok(())
        };

        for (l, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.attn {
                Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                    merge_2d(
                        &format!("blk.{l}.attn_q.weight"),
                        wq,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_k.weight"),
                        wk,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_v.weight"),
                        wv,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_output.weight"),
                        wo,
                        &mut self.lora_shadow_2d,
                    )?;
                }
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_out,
                    ..
                } => {
                    if let Some(qg) = qkv_gate.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_qkv_gate.weight"),
                            qg,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(q) = wqkv.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_qkv.weight"),
                            q,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(g) = wqkv_gate.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_gate.weight"),
                            g,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(ba) = beta_alpha.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.ssm_beta_alpha.weight"),
                            ba,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    merge_2d(
                        &format!("blk.{l}.ssm_out.weight"),
                        ssm_out,
                        &mut self.lora_shadow_2d,
                    )?;
                }
            }
            if let Some(sh) = layer.ffn.shared.as_mut() {
                merge_2d(
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &mut sh.gate,
                    &mut self.lora_shadow_2d,
                )?;
                merge_2d(
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &mut sh.up,
                    &mut self.lora_shadow_2d,
                )?;
                merge_2d(
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &mut sh.down,
                    &mut self.lora_shadow_2d,
                )?;
            }
            merge_3d(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &mut layer.ffn.gate_exps,
                &mut self.lora_shadow_moe,
            )?;
            merge_3d(
                &format!("blk.{l}.ffn_up_exps.weight"),
                &mut layer.ffn.up_exps,
                &mut self.lora_shadow_moe,
            )?;
            merge_3d(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &mut layer.ffn.down_exps,
                &mut self.lora_shadow_moe,
            )?;
        }
        self.merged_lora_name = Some(adapter.name.clone());
        Ok(())
    }
}

fn expand_hc_norm(
    dev: &UmaDevice,
    mut v: Vec<f32>,
    h: usize,
    hc: usize,
    bytes: &mut u64,
) -> GpuBuffer {
    if v.len() == h && hc > 1 {
        let mut rep = Vec::with_capacity(hc * h);
        for _ in 0..hc {
            rep.extend_from_slice(&v);
        }
        v = rep;
    }
    *bytes += (v.len() * 4) as u64;
    dev.create_f32(&v)
}

/// Load a per-stream HC/PLE norm `[hc * h]` (expanding `[h]` to `[hc * h]` for synthetic GGUFs).
fn load_hc_norm_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    h: usize,
    hc: usize,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let v = read_f32_vector(gguf, name)?;
            return Ok(expand_hc_norm(dev, v, h, hc, bytes));
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required HC norm tensor: {}",
        names.join(" | ")
    )))
}

/// Load a 1D `[h]` vector as `[1, h]` F32 `WeightMatrix` or a regular 2D matrix.
fn load_1d_or_matrix_opt(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    h: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if !gguf.tensors.contains_key(name) {
        return Ok(None);
    }
    let info = gguf.tensor_info(name)?;
    if info.dims.len() == 1 {
        let v = read_f32_vector(gguf, name)?;
        let cols = v.len().max(h);
        *bytes += (v.len() * 4) as u64;
        let words: Vec<u32> = v.iter().map(|f| f.to_bits()).collect();
        Ok(Some(WeightMatrix::F32 {
            buf: dev.create_u32(&words),
            rows: 1,
            cols,
        }))
    } else {
        load_opt_matrix(dev, gguf, name, opts, bytes)
    }
}

fn load_hc_mix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    prefix: &str,
    alt_prefix: Option<&str>,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4HcMixWeights> {
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);

    let norm_a = format!("{prefix}_norm.weight");
    let norm_b = alt_prefix.map(|p| format!("{p}_norm.weight"));
    let norm = if let Some(nb) = norm_b.as_deref() {
        load_hc_norm_any(dev, gguf, &[&norm_a, nb], h, hc, bytes)?
    } else {
        load_hc_norm_any(dev, gguf, &[&norm_a], h, hc, bytes)?
    };

    let up_a = format!("{prefix}_up.weight");
    let up_b = alt_prefix.map(|p| format!("{p}_up.weight"));
    let up = if let Some(ub) = up_b.as_deref() {
        load_matrix_any(dev, gguf, &[&up_a, ub], opts, bytes)?
    } else {
        load_matrix(dev, gguf, &up_a, opts, bytes)?
    };

    let di_a = format!("{prefix}_down_inject.weight");
    let down_inject = match load_opt_matrix(dev, gguf, &di_a, opts, bytes)? {
        Some(m) => Some(m),
        None => match alt_prefix.map(|p| format!("{p}_down_inject.weight")) {
            Some(di_b) => load_opt_matrix(dev, gguf, &di_b, opts, bytes)?,
            None => None,
        },
    };
    let (down, inject, hc_lr) = if let Some(ref di) = down_inject {
        (None, None, di.rows().saturating_sub(hc).max(1))
    } else {
        let d_a = format!("{prefix}_down.weight");
        let d_b = alt_prefix.map(|p| format!("{p}_down.weight"));
        let down = if let Some(db) = d_b.as_deref() {
            load_matrix_any(dev, gguf, &[&d_a, db], opts, bytes)?
        } else {
            load_matrix(dev, gguf, &d_a, opts, bytes)?
        };
        let inj_a = format!("{prefix}_inject.weight");
        let inject = match load_opt_matrix(dev, gguf, &inj_a, opts, bytes)? {
            Some(m) => Some(m),
            None => match alt_prefix.map(|p| format!("{p}_inject.weight")) {
                Some(inj_b) => load_opt_matrix(dev, gguf, &inj_b, opts, bytes)?,
                None => None,
            },
        };
        let lr = down.rows();
        (Some(down), inject, lr)
    };

    let full_channel_gate = up.rows() == hc * h;
    Ok(Qwen4HcMixWeights {
        norm,
        down,
        up,
        inject,
        down_inject,
        hc_lr,
        full_channel_gate,
    })
}

fn load_qsa_layer(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4AttnWeights> {
    Ok(Qwen4AttnWeights::Qsa {
        wq: load_matrix(dev, gguf, &format!("blk.{l}.attn_q.weight"), opts, bytes)?,
        wk: load_matrix(dev, gguf, &format!("blk.{l}.attn_k.weight"), opts, bytes)?,
        wv: load_matrix(dev, gguf, &format!("blk.{l}.attn_v.weight"), opts, bytes)?,
        wo: load_matrix(
            dev,
            gguf,
            &format!("blk.{l}.attn_output.weight"),
            opts,
            bytes,
        )?,
        q_norm: load_vec_any(dev, gguf, &[&format!("blk.{l}.attn_q_norm.weight")], bytes)?,
        k_norm: load_vec_any(dev, gguf, &[&format!("blk.{l}.attn_k_norm.weight")], bytes)?,
        index_q_proj: load_opt_matrix_any(
            dev,
            gguf,
            &[
                &format!("blk.{l}.indexer.q_proj.weight"),
                &format!("blk.{l}.attn_indexer_q.weight"),
                &format!("blk.{l}.index_q_proj.weight"),
            ],
            opts,
            bytes,
        )?,
        index_k_proj: load_opt_matrix_any(
            dev,
            gguf,
            &[
                &format!("blk.{l}.indexer.k_proj.weight"),
                &format!("blk.{l}.attn_indexer_k.weight"),
                &format!("blk.{l}.index_k_proj.weight"),
            ],
            opts,
            bytes,
        )?,
        index_q_norm: load_opt_vec_any(
            dev,
            gguf,
            &[
                &format!("blk.{l}.indexer.q_norm.weight"),
                &format!("blk.{l}.attn_indexer_q_norm.weight"),
                &format!("blk.{l}.index_q_norm.weight"),
            ],
            bytes,
        )?,
        index_k_norm: load_opt_vec_any(
            dev,
            gguf,
            &[
                &format!("blk.{l}.indexer.k_norm.weight"),
                &format!("blk.{l}.attn_indexer_k_norm.weight"),
                &format!("blk.{l}.index_k_norm.weight"),
            ],
            bytes,
        )?,
    })
}

fn try_concat_q8_0_soa_rows(
    dev: &UmaDevice,
    a: &WeightMatrix,
    b: &WeightMatrix,
) -> Option<WeightMatrix> {
    match (a, b) {
        (
            WeightMatrix::Q8_0SoA {
                qs: a_qs,
                scales: a_sc,
                rows: a_rows,
                cols: a_cols,
                qs_row_stride_u32: a_qstride,
                scales_per_row_u32: a_sstride,
            },
            WeightMatrix::Q8_0SoA {
                qs: b_qs,
                scales: b_sc,
                rows: b_rows,
                cols: b_cols,
                qs_row_stride_u32: b_qstride,
                scales_per_row_u32: b_sstride,
            },
        ) if a_cols == b_cols && a_qstride == b_qstride && a_sstride == b_sstride => {
            let mut qs_all = dev.read_u32(a_qs).ok()?;
            qs_all.truncate(a_rows * a_qstride);
            let b_qs_v = dev.read_u32(b_qs).ok()?;
            qs_all.extend_from_slice(&b_qs_v[..b_rows * b_qstride]);
            let mut sc_all = dev.read_u32(a_sc).ok()?;
            sc_all.truncate(a_rows * a_sstride);
            let b_sc_v = dev.read_u32(b_sc).ok()?;
            sc_all.extend_from_slice(&b_sc_v[..b_rows * b_sstride]);
            Some(WeightMatrix::Q8_0SoA {
                qs: dev.create_u32(&qs_all),
                scales: dev.create_u32(&sc_all),
                rows: a_rows + b_rows,
                cols: *a_cols,
                qs_row_stride_u32: *a_qstride,
                scales_per_row_u32: *a_sstride,
            })
        }
        _ => None,
    }
}

fn try_concat_f32_rows(
    dev: &UmaDevice,
    a: &WeightMatrix,
    b: &WeightMatrix,
) -> Option<WeightMatrix> {
    match (a, b) {
        (
            WeightMatrix::F32 {
                buf: a_buf,
                rows: a_rows,
                cols: a_cols,
            },
            WeightMatrix::F32 {
                buf: b_buf,
                rows: b_rows,
                cols: b_cols,
            },
        ) if a_cols == b_cols && *b_rows == 1 => {
            let mut all = dev.read_f32(a_buf).ok()?;
            all.truncate(a_rows * a_cols);
            let b_f = dev.read_f32(b_buf).ok()?;
            all.extend_from_slice(&b_f[..b_rows * b_cols]);
            Some(WeightMatrix::F32 {
                buf: dev.create_f32(&all),
                rows: a_rows + b_rows,
                cols: *a_cols,
            })
        }
        _ => None,
    }
}

fn load_qwen4_ffn_hot(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<(WeightMatrix, Option<Qwen4SharedExpertWeights>, bool)> {
    let mut router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let gate_sh = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_shexp.weight"),
        opts,
        bytes,
    )?;
    let up_sh = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_up_shexp.weight"),
        opts,
        bytes,
    )?;
    let down_sh = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_down_shexp.weight"),
        opts,
        bytes,
    )?;
    let mut router_has_shared_gate = false;
    let shared = match (gate_sh, up_sh, down_sh) {
        (Some(gate), Some(up), Some(down)) => {
            let mut gate_inp = load_1d_or_matrix_opt(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                cfg.hidden_size,
                opts,
                bytes,
            )?;
            if let Some(gi) = gate_inp.as_ref()
                && let Some(fused_router) = try_concat_f32_rows(dev, &router, gi)
            {
                router = fused_router;
                gate_inp = None;
                router_has_shared_gate = true;
            }
            Some(Qwen4SharedExpertWeights {
                gate,
                up,
                down,
                gate_inp,
            })
        }
        _ => None,
    };
    Ok((router, shared, router_has_shared_gate))
}

fn load_qwen4_ffn_experts(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<(PackedMoeProj, PackedMoeProj, PackedMoeProj)> {
    let n_exp = cfg.n_experts;
    let gate_exps = load_packed_moe_proj(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_exps.weight"),
        &format!("blk.{l}.ffn_gate"),
        n_exp,
        bytes,
    )?;
    let up_exps = load_packed_moe_proj(
        dev,
        gguf,
        &format!("blk.{l}.ffn_up_exps.weight"),
        &format!("blk.{l}.ffn_up"),
        n_exp,
        bytes,
    )?;
    let down_exps = load_packed_moe_proj(
        dev,
        gguf,
        &format!("blk.{l}.ffn_down_exps.weight"),
        &format!("blk.{l}.ffn_down"),
        n_exp,
        bytes,
    )?;
    Ok((gate_exps, up_exps, down_exps))
}

fn load_qwen4_ffn(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4FfnWeights> {
    let (router, shared, router_has_shared_gate) =
        load_qwen4_ffn_hot(dev, gguf, l, cfg, opts, bytes)?;
    let (gate_exps, up_exps, down_exps) = load_qwen4_ffn_experts(dev, gguf, l, cfg, bytes)?;
    Ok(Qwen4FfnWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
        router_has_shared_gate,
    })
}

pub fn load_qwen4_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    load_qwen4_weights_dist(dev, gguf, cfg, opts, None, bytes)
}

pub fn load_qwen4_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let h = cfg.hidden_size;
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let pp_rank = dist.map_or(0, DistContext::rank);
    let pp_ws = dist.map_or(1, DistContext::world_size);
    let layer_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());

    struct HotLayer {
        attn_hc: Qwen4HcMixWeights,
        attn: Qwen4AttnWeights,
        ffn_hc: Qwen4HcMixWeights,
        router: WeightMatrix,
        shared: Option<Qwen4SharedExpertWeights>,
        router_has_shared_gate: bool,
        ple: Option<Qwen4PleLayerWeights>,
    }

    // Phase 1 (Hot-First): allocate dense attention, DeltaNet, QSA, HC, PLE projections,
    // routers, and shared experts before cold bulk MoE experts so asymmetrical Flex Mode
    // systems place every always-touched tensor in the fast interleaved memory zone.
    let mut hot_layers = Vec::with_capacity(layer_range.len());
    for l in layer_range.clone() {
        let attn_hc = load_hc_mix(
            dev,
            gguf,
            &format!("blk.{l}.hc_attn"),
            None,
            cfg,
            opts,
            bytes,
        )?;
        let is_recr = q4.is_recurrent_layer(l);
        let attn = if is_recr {
            let mut qkv_gate = load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_qkv_gate.weight"),
                opts,
                bytes,
            )?;
            let (wqkv, wqkv_gate) = if qkv_gate.is_some() {
                (None, None)
            } else {
                (
                    Some(load_matrix(
                        dev,
                        gguf,
                        &format!("blk.{l}.attn_qkv.weight"),
                        opts,
                        bytes,
                    )?),
                    Some(load_matrix(
                        dev,
                        gguf,
                        &format!("blk.{l}.attn_gate.weight"),
                        opts,
                        bytes,
                    )?),
                )
            };

            let mut beta_alpha = load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ssm_beta_alpha.weight"),
                opts,
                bytes,
            )?;
            let mut qkv_gate_ba_fused = false;
            if let (Some(qg), Some(ba)) = (qkv_gate.as_ref(), beta_alpha.as_ref())
                && let Some(fused_qba) = try_concat_q8_0_soa_rows(dev, qg, ba)
            {
                qkv_gate = Some(fused_qba);
                beta_alpha = None;
                qkv_gate_ba_fused = true;
            }
            let (ssm_beta, ssm_alpha) = if qkv_gate_ba_fused || beta_alpha.is_some() {
                (None, None)
            } else {
                (
                    Some(load_matrix(
                        dev,
                        gguf,
                        &format!("blk.{l}.ssm_beta.weight"),
                        opts,
                        bytes,
                    )?),
                    Some(load_matrix(
                        dev,
                        gguf,
                        &format!("blk.{l}.ssm_alpha.weight"),
                        opts,
                        bytes,
                    )?),
                )
            };

            Qwen4AttnWeights::Linear {
                qkv_gate,
                qkv_gate_ba_fused,
                wqkv,
                wqkv_gate,
                beta_alpha,
                ssm_beta,
                ssm_alpha,
                ssm_dt: load_vec_any(dev, gguf, &[&format!("blk.{l}.ssm_dt.bias")], bytes)?,
                ssm_a: load_vec_any(dev, gguf, &[&format!("blk.{l}.ssm_a")], bytes)?,
                ssm_conv1d: load_vec_any(
                    dev,
                    gguf,
                    &[&format!("blk.{l}.ssm_conv1d.weight")],
                    bytes,
                )?,
                ssm_norm: load_vec_any(dev, gguf, &[&format!("blk.{l}.ssm_norm.weight")], bytes)?,
                ssm_out: load_matrix(dev, gguf, &format!("blk.{l}.ssm_out.weight"), opts, bytes)?,
            }
        } else {
            load_qsa_layer(dev, gguf, l, opts, bytes)?
        };

        let ffn_hc = load_hc_mix(
            dev,
            gguf,
            &format!("blk.{l}.hc_ffn"),
            None,
            cfg,
            opts,
            bytes,
        )?;
        let (router, shared, router_has_shared_gate) =
            load_qwen4_ffn_hot(dev, gguf, l, cfg, opts, bytes)?;
        let ple = if q4.ple_layers.contains(&l) {
            Some(Qwen4PleLayerWeights {
                key: load_matrix(dev, gguf, &format!("blk.{l}.ple_key.weight"), opts, bytes)?,
                value: load_matrix(dev, gguf, &format!("blk.{l}.ple_value.weight"), opts, bytes)?,
                norm_key: load_hc_norm_any(
                    dev,
                    gguf,
                    &[&format!("blk.{l}.ple_norm_key.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                norm_query: load_hc_norm_any(
                    dev,
                    gguf,
                    &[&format!("blk.{l}.ple_norm_query.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                norm_conv: load_hc_norm_any(
                    dev,
                    gguf,
                    &[&format!("blk.{l}.ple_norm_conv.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                conv1d: load_vec_any(dev, gguf, &[&format!("blk.{l}.ple_conv1d.weight")], bytes)?,
            })
        } else {
            None
        };
        hot_layers.push(HotLayer {
            attn_hc,
            attn,
            ffn_hc,
            router,
            shared,
            router_has_shared_gate,
            ple,
        });
    }

    let need_head = !is_pp || pp_rank + 1 == pp_ws;
    let (hc_head_norm, hc_head_down, hc_head_up) = if need_head {
        (
            load_hc_norm_any(
                dev,
                gguf,
                &["output_hc_norm.weight", "hc_head_norm.weight"],
                h,
                hc,
                bytes,
            )?,
            load_matrix_any(
                dev,
                gguf,
                &["output_hc_down.weight", "hc_head_down.weight"],
                opts,
                bytes,
            )?,
            load_matrix_any(
                dev,
                gguf,
                &["output_hc_up.weight", "hc_head_up.weight"],
                opts,
                bytes,
            )?,
        )
    } else {
        (
            dev.zeros_f32(1),
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            },
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            },
        )
    };

    // Phase 2: Bulk routed MoE experts (largest weights, sparse top-8/256 access).
    let mut layers = Vec::with_capacity(hot_layers.len());
    for (local_idx, hot) in hot_layers.into_iter().enumerate() {
        let l = layer_range.start + local_idx;
        let (gate_exps, up_exps, down_exps) = load_qwen4_ffn_experts(dev, gguf, l, cfg, bytes)?;
        layers.push(Qwen4LayerWeights {
            attn_hc: hot.attn_hc,
            attn: hot.attn,
            ffn_hc: hot.ffn_hc,
            ffn: Qwen4FfnWeights {
                router: hot.router,
                gate_exps,
                up_exps,
                down_exps,
                shared: hot.shared,
                router_has_shared_gate: hot.router_has_shared_gate,
            },
            ple: hot.ple,
        });
    }

    // Phase 3: Host/SSD PLE table (topology-aware offload keeps fast dual-channel RAM free on Flex Mode hosts).
    let topo = dubu_core::MemoryTopology::detect();
    let uma_budget = dubu_core::UmaMemoryBudget::for_topology(&topo);
    let allocatable_uma = uma_budget.allocatable_bytes();
    let has_local_ple = layer_range.clone().any(|l| q4.ple_layers.contains(&l));
    let per_layer_tok_embd = if has_local_ple {
        HostEmbeddingTable::load_opt_any_with_topology(
            gguf,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
            &opts.ssd_offload,
            *bytes,
            allocatable_uma,
            Some(&topo),
        )?
    } else {
        None
    };
    let per_layer_tok_embd_scale =
        if has_local_ple && gguf.tensors.contains_key("per_layer_token_embd.scale") {
            read_f32_vector(gguf, "per_layer_token_embd.scale")?
                .into_iter()
                .next()
                .unwrap_or(1.0)
        } else {
            1.0
        };

    let mtp = if need_head && q4.has_mtp {
        let ml = cfg.n_layers;
        let eh_proj_name = format!("blk.{ml}.nextn.eh_proj.weight");
        if gguf.tensors.contains_key(&eh_proj_name) {
            let hc_head_norm_mtp = load_opt_vec_any(
                dev,
                gguf,
                &[&format!("blk.{ml}.nextn.hc_head_norm.weight")],
                bytes,
            )?
            .map(|buf| {
                // Repeat if synthetic [h] instead of [hc*h]
                if buf.len == h && hc > 1 {
                    let v = dev.read_f32(&buf).unwrap_or_default();
                    let mut rep = Vec::with_capacity(hc * h);
                    for _ in 0..hc {
                        rep.extend_from_slice(&v);
                    }
                    dev.create_f32(&rep)
                } else {
                    buf
                }
            });
            Some(Qwen4MtpWeights {
                enorm: load_vec_any(dev, gguf, &[&format!("blk.{ml}.nextn.enorm.weight")], bytes)?,
                hnorm: load_hc_norm_any(
                    dev,
                    gguf,
                    &[&format!("blk.{ml}.nextn.hnorm.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                eh_proj: load_matrix(dev, gguf, &eh_proj_name, opts, bytes)?,
                hc_head_norm: hc_head_norm_mtp,
                hc_head_down: load_opt_matrix(
                    dev,
                    gguf,
                    &format!("blk.{ml}.nextn.hc_head_down.weight"),
                    opts,
                    bytes,
                )?,
                hc_head_up: load_opt_matrix(
                    dev,
                    gguf,
                    &format!("blk.{ml}.nextn.hc_head_up.weight"),
                    opts,
                    bytes,
                )?,
                attn_hc: load_hc_mix(
                    dev,
                    gguf,
                    &format!("blk.{ml}.nextn.hc_attn"),
                    Some(&format!("blk.{ml}.hc_attn")),
                    cfg,
                    opts,
                    bytes,
                )?,
                attn: load_qsa_layer(dev, gguf, ml, opts, bytes)?,
                ffn_hc: load_hc_mix(
                    dev,
                    gguf,
                    &format!("blk.{ml}.nextn.hc_ffn"),
                    Some(&format!("blk.{ml}.hc_ffn")),
                    cfg,
                    opts,
                    bytes,
                )?,
                ffn: load_qwen4_ffn(dev, gguf, ml, cfg, opts, bytes)?,
            })
        } else {
            None
        }
    } else {
        None
    };

    Ok(Qwen4Weights {
        layers,
        layer_offset: layer_range.start,
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
        hc_head_norm,
        hc_head_down,
        hc_head_up,
        mtp,
        lora_shadow_2d: HashMap::new(),
        lora_shadow_moe: HashMap::new(),
        merged_lora_name: None,
    })
}

fn read_shard_f32_vec(shard: &DubuShardFile, name: &str) -> Result<Vec<f32>> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    match entry.dtype {
        dubu_core::DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        dubu_core::DType::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect()),
        dubu_core::DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(ModelError::Unsupported(format!(
            "unsupported 1D dubu dtype {other:?} for {name}"
        ))),
    }
}

fn load_shard_matrix_advise(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let wm = load_shard_matrix(dev, shard, name, bytes)?;
    shard.advise_dontneed_tensor(name);
    Ok(wm)
}

fn load_shard_opt_matrix_advise(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    let opt = load_shard_opt_matrix(dev, shard, name, bytes)?;
    if opt.is_some() {
        shard.advise_dontneed_tensor(name);
    }
    Ok(opt)
}

fn load_shard_matrix_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_matrix_advise(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required dubu matrix: {}",
        names.join(" | ")
    )))
}

fn load_shard_opt_matrix_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_opt_matrix_advise(dev, shard, name, bytes);
        }
    }
    Ok(None)
}

fn load_shard_vec_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_vec(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required dubu vector: {}",
        names.join(" | ")
    )))
}

fn load_shard_opt_vec_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_opt_vec(dev, shard, name, bytes);
        }
    }
    Ok(None)
}

fn load_shard_hc_norm_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    h: usize,
    hc: usize,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if shard.has_tensor(name) {
            let v = read_shard_f32_vec(shard, name)?;
            return Ok(expand_hc_norm(dev, v, h, hc, bytes));
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required dubu HC norm: {}",
        names.join(" | ")
    )))
}

fn load_shard_1d_or_matrix_opt(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    h: usize,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if !shard.has_tensor(name) {
        return Ok(None);
    }
    let entry = shard.tensor(name)?;
    if entry.shape.len() == 1 {
        let v = read_shard_f32_vec(shard, name)?;
        let cols = v.len().max(h);
        *bytes += (v.len() * 4) as u64;
        let words: Vec<u32> = v.iter().map(|f| f.to_bits()).collect();
        Ok(Some(WeightMatrix::F32 {
            buf: dev.create_u32(&words),
            rows: 1,
            cols,
        }))
    } else {
        load_shard_opt_matrix_advise(dev, shard, name, bytes)
    }
}

fn load_shard_hc_mix(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    prefix: &str,
    alt_prefix: Option<&str>,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<Qwen4HcMixWeights> {
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);

    let norm_a = format!("{prefix}_norm.weight");
    let norm_b = alt_prefix.map(|p| format!("{p}_norm.weight"));
    let norm = if let Some(nb) = norm_b.as_deref() {
        load_shard_hc_norm_any(dev, shard, &[&norm_a, nb], h, hc, bytes)?
    } else {
        load_shard_hc_norm_any(dev, shard, &[&norm_a], h, hc, bytes)?
    };

    let up_a = format!("{prefix}_up.weight");
    let up_b = alt_prefix.map(|p| format!("{p}_up.weight"));
    let up = if let Some(ub) = up_b.as_deref() {
        load_shard_matrix_any(dev, shard, &[&up_a, ub], bytes)?
    } else {
        load_shard_matrix_advise(dev, shard, &up_a, bytes)?
    };

    let di_a = format!("{prefix}_down_inject.weight");
    let down_inject = match load_shard_opt_matrix_advise(dev, shard, &di_a, bytes)? {
        Some(m) => Some(m),
        None => match alt_prefix.map(|p| format!("{p}_down_inject.weight")) {
            Some(di_b) => load_shard_opt_matrix_advise(dev, shard, &di_b, bytes)?,
            None => None,
        },
    };
    let (down, inject, hc_lr) = if let Some(ref di) = down_inject {
        (None, None, di.rows().saturating_sub(hc).max(1))
    } else {
        let d_a = format!("{prefix}_down.weight");
        let d_b = alt_prefix.map(|p| format!("{p}_down.weight"));
        let down = if let Some(db) = d_b.as_deref() {
            load_shard_matrix_any(dev, shard, &[&d_a, db], bytes)?
        } else {
            load_shard_matrix_advise(dev, shard, &d_a, bytes)?
        };
        let inj_a = format!("{prefix}_inject.weight");
        let inject = match load_shard_opt_matrix_advise(dev, shard, &inj_a, bytes)? {
            Some(m) => Some(m),
            None => match alt_prefix.map(|p| format!("{p}_inject.weight")) {
                Some(inj_b) => load_shard_opt_matrix_advise(dev, shard, &inj_b, bytes)?,
                None => None,
            },
        };
        let lr = down.rows();
        (Some(down), inject, lr)
    };

    let full_channel_gate = up.rows() == hc * h;
    Ok(Qwen4HcMixWeights {
        norm,
        down,
        up,
        inject,
        down_inject,
        hc_lr,
        full_channel_gate,
    })
}

fn load_shard_qsa_layer(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    bytes: &mut u64,
) -> Result<Qwen4AttnWeights> {
    Ok(Qwen4AttnWeights::Qsa {
        wq: load_shard_matrix_advise(dev, shard, &format!("blk.{l}.attn_q.weight"), bytes)?,
        wk: load_shard_matrix_advise(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?,
        wv: load_shard_matrix_advise(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?,
        wo: load_shard_matrix_advise(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?,
        q_norm: load_shard_vec_any(dev, shard, &[&format!("blk.{l}.attn_q_norm.weight")], bytes)?,
        k_norm: load_shard_vec_any(dev, shard, &[&format!("blk.{l}.attn_k_norm.weight")], bytes)?,
        index_q_proj: load_shard_opt_matrix_any(
            dev,
            shard,
            &[
                &format!("blk.{l}.indexer.q_proj.weight"),
                &format!("blk.{l}.attn_indexer_q.weight"),
                &format!("blk.{l}.index_q_proj.weight"),
            ],
            bytes,
        )?,
        index_k_proj: load_shard_opt_matrix_any(
            dev,
            shard,
            &[
                &format!("blk.{l}.indexer.k_proj.weight"),
                &format!("blk.{l}.attn_indexer_k.weight"),
                &format!("blk.{l}.index_k_proj.weight"),
            ],
            bytes,
        )?,
        index_q_norm: load_shard_opt_vec_any(
            dev,
            shard,
            &[
                &format!("blk.{l}.indexer.q_norm.weight"),
                &format!("blk.{l}.attn_indexer_q_norm.weight"),
                &format!("blk.{l}.index_q_norm.weight"),
            ],
            bytes,
        )?,
        index_k_norm: load_shard_opt_vec_any(
            dev,
            shard,
            &[
                &format!("blk.{l}.indexer.k_norm.weight"),
                &format!("blk.{l}.attn_indexer_k_norm.weight"),
                &format!("blk.{l}.index_k_norm.weight"),
            ],
            bytes,
        )?,
    })
}

fn load_shard_qwen4_ffn_hot(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<(WeightMatrix, Option<Qwen4SharedExpertWeights>, bool)> {
    let mut router =
        load_shard_matrix_advise(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
    let gate_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_gate_shexp.weight"), bytes)?;
    let up_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_up_shexp.weight"), bytes)?;
    let down_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_down_shexp.weight"), bytes)?;
    let mut router_has_shared_gate = false;
    let shared = match (gate_sh, up_sh, down_sh) {
        (Some(gate), Some(up), Some(down)) => {
            let mut gate_inp = load_shard_1d_or_matrix_opt(
                dev,
                shard,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                cfg.hidden_size,
                bytes,
            )?;
            if let Some(gi) = gate_inp.as_ref()
                && let Some(fused_router) = try_concat_f32_rows(dev, &router, gi)
            {
                router = fused_router;
                gate_inp = None;
                router_has_shared_gate = true;
            }
            Some(Qwen4SharedExpertWeights {
                gate,
                up,
                down,
                gate_inp,
            })
        }
        _ => None,
    };
    Ok((router, shared, router_has_shared_gate))
}

fn load_shard_qwen4_ffn_experts(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    bytes: &mut u64,
) -> Result<(PackedMoeProj, PackedMoeProj, PackedMoeProj)> {
    let g_name = format!("blk.{l}.ffn_gate_exps.weight");
    let u_name = format!("blk.{l}.ffn_up_exps.weight");
    let d_name = format!("blk.{l}.ffn_down_exps.weight");
    let gate_exps = load_shard_packed_moe(dev, shard, &g_name, bytes)?;
    shard.advise_dontneed_tensor(&g_name);
    let up_exps = load_shard_packed_moe(dev, shard, &u_name, bytes)?;
    shard.advise_dontneed_tensor(&u_name);
    let down_exps = load_shard_packed_moe(dev, shard, &d_name, bytes)?;
    shard.advise_dontneed_tensor(&d_name);
    Ok((gate_exps, up_exps, down_exps))
}

fn load_shard_qwen4_ffn(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<Qwen4FfnWeights> {
    let (router, shared, router_has_shared_gate) =
        load_shard_qwen4_ffn_hot(dev, shard, l, cfg, bytes)?;
    let (gate_exps, up_exps, down_exps) = load_shard_qwen4_ffn_experts(dev, shard, l, bytes)?;
    Ok(Qwen4FfnWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
        router_has_shared_gate,
    })
}

pub fn load_qwen4_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    dev.with_persistent_allocations(|| -> Result<Qwen4Weights> {
        let q4 = &cfg.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let h = cfg.hidden_size;
        let is_pp = dist.is_some_and(DistContext::is_pp);
        let pp_rank = dist.map_or(0, DistContext::rank);
        let pp_ws = dist.map_or(1, DistContext::world_size);
        let layer_range = dist
            .filter(|d| d.is_pp())
            .map_or(0..cfg.n_layers, |d| d.layer_range.clone());

        struct HotShardLayer {
            attn_hc: Qwen4HcMixWeights,
            attn: Qwen4AttnWeights,
            ffn_hc: Qwen4HcMixWeights,
            router: WeightMatrix,
            shared: Option<Qwen4SharedExpertWeights>,
            router_has_shared_gate: bool,
            ple: Option<Qwen4PleLayerWeights>,
        }

        // Phase 1 (Hot-First): allocate dense attention, DeltaNet, QSA, HC, PLE projections,
        // routers, and shared experts before bulk MoE experts.
        let mut hot_layers = Vec::with_capacity(layer_range.len());
        for l in layer_range.clone() {
            let attn_hc =
                load_shard_hc_mix(dev, shard, &format!("blk.{l}.hc_attn"), None, cfg, bytes)?;
            let attn = if q4.is_recurrent_layer(l) {
                let mut qkv_gate = load_shard_opt_matrix_advise(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_qkv_gate.weight"),
                    bytes,
                )?;
                let (wqkv, wqkv_gate) = if qkv_gate.is_some() {
                    (None, None)
                } else {
                    (
                        Some(load_shard_matrix_advise(
                            dev,
                            shard,
                            &format!("blk.{l}.attn_qkv.weight"),
                            bytes,
                        )?),
                        Some(load_shard_matrix_advise(
                            dev,
                            shard,
                            &format!("blk.{l}.attn_gate.weight"),
                            bytes,
                        )?),
                    )
                };
                let mut beta_alpha = load_shard_opt_matrix_advise(
                    dev,
                    shard,
                    &format!("blk.{l}.ssm_beta_alpha.weight"),
                    bytes,
                )?;
                let mut qkv_gate_ba_fused = false;
                if let (Some(qg), Some(ba)) = (qkv_gate.as_ref(), beta_alpha.as_ref())
                    && let Some(fused_qba) = try_concat_q8_0_soa_rows(dev, qg, ba)
                {
                    qkv_gate = Some(fused_qba);
                    beta_alpha = None;
                    qkv_gate_ba_fused = true;
                }
                let (ssm_beta, ssm_alpha) = if qkv_gate_ba_fused || beta_alpha.is_some() {
                    (None, None)
                } else {
                    (
                        Some(load_shard_matrix_advise(
                            dev,
                            shard,
                            &format!("blk.{l}.ssm_beta.weight"),
                            bytes,
                        )?),
                        Some(load_shard_matrix_advise(
                            dev,
                            shard,
                            &format!("blk.{l}.ssm_alpha.weight"),
                            bytes,
                        )?),
                    )
                };
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    qkv_gate_ba_fused,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_beta,
                    ssm_alpha,
                    ssm_dt: load_shard_vec_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ssm_dt.bias")],
                        bytes,
                    )?,
                    ssm_a: load_shard_vec_any(dev, shard, &[&format!("blk.{l}.ssm_a")], bytes)?,
                    ssm_conv1d: load_shard_vec_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ssm_conv1d.weight")],
                        bytes,
                    )?,
                    ssm_norm: load_shard_vec_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ssm_norm.weight")],
                        bytes,
                    )?,
                    ssm_out: load_shard_matrix_advise(
                        dev,
                        shard,
                        &format!("blk.{l}.ssm_out.weight"),
                        bytes,
                    )?,
                }
            } else {
                load_shard_qsa_layer(dev, shard, l, bytes)?
            };

            let ffn_hc =
                load_shard_hc_mix(dev, shard, &format!("blk.{l}.hc_ffn"), None, cfg, bytes)?;
            let (router, shared, router_has_shared_gate) =
                load_shard_qwen4_ffn_hot(dev, shard, l, cfg, bytes)?;
            let ple = if q4.ple_layers.contains(&l) {
                Some(Qwen4PleLayerWeights {
                    key: load_shard_matrix_advise(
                        dev,
                        shard,
                        &format!("blk.{l}.ple_key.weight"),
                        bytes,
                    )?,
                    value: load_shard_matrix_advise(
                        dev,
                        shard,
                        &format!("blk.{l}.ple_value.weight"),
                        bytes,
                    )?,
                    norm_key: load_shard_hc_norm_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ple_norm_key.weight")],
                        h,
                        hc,
                        bytes,
                    )?,
                    norm_query: load_shard_hc_norm_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ple_norm_query.weight")],
                        h,
                        hc,
                        bytes,
                    )?,
                    norm_conv: load_shard_hc_norm_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ple_norm_conv.weight")],
                        h,
                        hc,
                        bytes,
                    )?,
                    conv1d: load_shard_vec_any(
                        dev,
                        shard,
                        &[&format!("blk.{l}.ple_conv1d.weight")],
                        bytes,
                    )?,
                })
            } else {
                None
            };
            hot_layers.push(HotShardLayer {
                attn_hc,
                attn,
                ffn_hc,
                router,
                shared,
                router_has_shared_gate,
                ple,
            });
        }

        let need_head = !is_pp || pp_rank + 1 == pp_ws;
        let (hc_head_norm, hc_head_down, hc_head_up) = if need_head {
            (
                load_shard_hc_norm_any(
                    dev,
                    shard,
                    &["output_hc_norm.weight", "hc_head_norm.weight"],
                    h,
                    hc,
                    bytes,
                )?,
                load_shard_matrix_any(
                    dev,
                    shard,
                    &["output_hc_down.weight", "hc_head_down.weight"],
                    bytes,
                )?,
                load_shard_matrix_any(
                    dev,
                    shard,
                    &["output_hc_up.weight", "hc_head_up.weight"],
                    bytes,
                )?,
            )
        } else {
            (
                dev.zeros_f32(1),
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                },
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                },
            )
        };

        // Phase 2: Bulk routed MoE experts.
        let mut layers = Vec::with_capacity(hot_layers.len());
        for (local_idx, hot) in hot_layers.into_iter().enumerate() {
            let l = layer_range.start + local_idx;
            let (gate_exps, up_exps, down_exps) =
                load_shard_qwen4_ffn_experts(dev, shard, l, bytes)?;
            layers.push(Qwen4LayerWeights {
                attn_hc: hot.attn_hc,
                attn: hot.attn,
                ffn_hc: hot.ffn_hc,
                ffn: Qwen4FfnWeights {
                    router: hot.router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared: hot.shared,
                    router_has_shared_gate: hot.router_has_shared_gate,
                },
                ple: hot.ple,
            });
        }

        // Phase 3: Host/SSD PLE table (topology-aware offload on asymmetrical RAM).
        let topo = dubu_core::MemoryTopology::detect();
        let uma_budget = dubu_core::UmaMemoryBudget::for_topology(&topo);
        let has_local_ple = layer_range.clone().any(|l| q4.ple_layers.contains(&l));
        let per_layer_tok_embd = if has_local_ple {
            HostEmbeddingTable::load_shard_opt_any_with_topology(
                shard,
                &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
                &opts.ssd_offload,
                *bytes,
                uma_budget.allocatable_bytes(),
                Some(&topo),
            )?
        } else {
            None
        };
        let per_layer_tok_embd_scale =
            if has_local_ple && shard.has_tensor("per_layer_token_embd.scale") {
                read_shard_f32_vec(shard, "per_layer_token_embd.scale")?
                    .into_iter()
                    .next()
                    .unwrap_or(1.0)
            } else {
                1.0
            };

        let mtp = if need_head && q4.has_mtp {
            let ml = cfg.n_layers;
            let eh_proj_name = format!("blk.{ml}.nextn.eh_proj.weight");
            if shard.has_tensor(&eh_proj_name) {
                let hc_head_norm_mtp = load_shard_opt_vec_any(
                    dev,
                    shard,
                    &[&format!("blk.{ml}.nextn.hc_head_norm.weight")],
                    bytes,
                )?
                .map(|buf| {
                    if buf.len == h && hc > 1 {
                        let v = dev.read_f32(&buf).unwrap_or_default();
                        let mut rep = Vec::with_capacity(hc * h);
                        for _ in 0..hc {
                            rep.extend_from_slice(&v);
                        }
                        dev.create_f32(&rep)
                    } else {
                        buf
                    }
                });
                Some(Qwen4MtpWeights {
                    enorm: load_shard_vec_any(
                        dev,
                        shard,
                        &[&format!("blk.{ml}.nextn.enorm.weight")],
                        bytes,
                    )?,
                    hnorm: load_shard_hc_norm_any(
                        dev,
                        shard,
                        &[&format!("blk.{ml}.nextn.hnorm.weight")],
                        h,
                        hc,
                        bytes,
                    )?,
                    eh_proj: load_shard_matrix_advise(dev, shard, &eh_proj_name, bytes)?,
                    hc_head_norm: hc_head_norm_mtp,
                    hc_head_down: load_shard_opt_matrix_advise(
                        dev,
                        shard,
                        &format!("blk.{ml}.nextn.hc_head_down.weight"),
                        bytes,
                    )?,
                    hc_head_up: load_shard_opt_matrix_advise(
                        dev,
                        shard,
                        &format!("blk.{ml}.nextn.hc_head_up.weight"),
                        bytes,
                    )?,
                    attn_hc: load_shard_hc_mix(
                        dev,
                        shard,
                        &format!("blk.{ml}.nextn.hc_attn"),
                        Some(&format!("blk.{ml}.hc_attn")),
                        cfg,
                        bytes,
                    )?,
                    attn: load_shard_qsa_layer(dev, shard, ml, bytes)?,
                    ffn_hc: load_shard_hc_mix(
                        dev,
                        shard,
                        &format!("blk.{ml}.nextn.hc_ffn"),
                        Some(&format!("blk.{ml}.hc_ffn")),
                        cfg,
                        bytes,
                    )?,
                    ffn: load_shard_qwen4_ffn(dev, shard, ml, cfg, bytes)?,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Qwen4Weights {
            layers,
            layer_offset: layer_range.start,
            per_layer_tok_embd,
            per_layer_tok_embd_scale,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            mtp,
            lora_shadow_2d: HashMap::new(),
            lora_shadow_moe: HashMap::new(),
            merged_lora_name: None,
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn gpu_q4_hc_mix_from_xn(
    dev: &UmaDevice,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    want_inject: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
) {
    let _ = gpu_q4_hc_mix_from_xn_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        want_inject,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        false,
        false,
    );
}

#[inline]
fn want_hc_xn_fwht_q8(
    dev: &UmaDevice,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    scratch: &ExecutionScratch,
) -> bool {
    let hc_dim = hc * h;
    batch == 1
        && h.is_multiple_of(32)
        && hc_dim.is_multiple_of(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 32
        && scratch.x_q8_qs.len >= (hc_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= hc_dim / 32
        && scratch.x_q8_sums.len >= hc_dim / 32
        && mix
            .down_inject
            .as_ref()
            .is_some_and(|di| di.expects_fwht_input() && di.supports_fwht_q8_1_dp4a(dev))
}

#[allow(clippy::too_many_arguments)]
fn gpu_q4_hc_mix_from_xn_inner(
    dev: &UmaDevice,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    want_inject: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
    emit_fwht_q8: bool,
    xn_fwht_q8_ready: bool,
) -> bool {
    let hc_dim = hc * h;
    let hc_lr = mix.hc_lr;

    if let Some(di) = &mix.down_inject {
        let use_b1_q8 = batch == 1 && dev.supports_f16 && mix.up.can_gemv_q8_0_b1();
        let use_prefill_i8 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_cmma_i8_i32
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_wmma_w32 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.profile.plane_dim == 32
            && dev.supports_cmma_f16_f32
            && hc == 4
            && mix.full_channel_gate
            && h.is_multiple_of(32)
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_dp4a = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_q8 = use_prefill_i8 || use_prefill_wmma_w32 || use_prefill_dp4a;
        let need_up_q8 = use_b1_q8 || use_prefill_q8;

        if use_b1_q8
            && want_inject
            && di.can_gemv_q8_0_b1()
            && hc_lr.is_multiple_of(32)
            && hc <= 32
            && let WeightMatrix::Q8_0SoA {
                qs: di_qs,
                scales: di_sc,
                rows: di_rows,
                cols: di_cols,
                qs_row_stride_u32: di_qstride,
                scales_per_row_u32: di_sstride,
            } = di
            && *di_rows == hc_lr + hc
            && di_cols.is_multiple_of(32)
        {
            gemv::gemv_q8_0_q8_1_hc_down_inject_q8_1_b1(
                dev,
                di_qs,
                di_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                None,
                &scratch.q4_hc_inj,
                Some(&scratch.x_q8_qs_alt),
                Some(&scratch.x_q8_scales_alt),
                hc_lr,
                hc,
                hc,
                *di_cols,
                *di_qstride,
                *di_sstride,
            );
        } else if batch == 1 && di.expects_fwht_input() && di.supports_fwht_q8_1_dp4a(dev) {
            if xn_fwht_q8_ready
                && di.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.q4_hc_lo_inj,
                )
            {
            } else {
                di.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_lo_inj,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            if mix.up.expects_fwht_input()
                && hc_lr.is_multiple_of(32)
                && dev.plane_size_min >= 32
                && mix.up.supports_fwht_q8_1_dp4a(dev)
                && scratch.x_q8_qs_alt.len >= (hc_lr / 4).next_multiple_of(4)
                && scratch.x_q8_scales_alt.len >= hc_lr / 32
                && scratch.x_q8_sums_alt.len >= hc_lr / 32
            {
                hyperconn::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
                    dev,
                    &scratch.q4_hc_lo_inj,
                    &scratch.q4_hc_inj,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                    hc_lr,
                    hc,
                    hc,
                );
                let can_q8_cur = emit_q8_1_cur
                    && h.is_multiple_of(32)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32);
                if mix.full_channel_gate
                    && h.is_multiple_of(32)
                    && matches!(
                        &mix.up,
                        WeightMatrix::UProg24 { .. }
                            | WeightMatrix::UProg45 { .. }
                            | WeightMatrix::UProg46 { .. }
                    )
                {
                    let did_fwht_q8 = emit_fwht_q8
                        && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                        && scratch.q4_moe_grouped_out.len >= h / 32
                        && scratch.x_q8_sums.len >= h / 32;
                    let out_f32 = if write_f32_cur || (!can_q8_cur && !did_fwht_q8) {
                        Some(&scratch.q4_cur)
                    } else {
                        None
                    };
                    let out_q8_1 = if can_q8_cur {
                        Some((&scratch.x_q8_qs, &scratch.x_q8_scales))
                    } else {
                        None
                    };
                    let out_fwht_q8 = if did_fwht_q8 {
                        Some((
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            Some(&scratch.x_q8_sums),
                        ))
                    } else {
                        None
                    };
                    match &mix.up {
                        WeightMatrix::UProg24 {
                            plane_hi,
                            plane_lo,
                            scales,
                            ..
                        } => {
                            uma_quant_kernels::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                dev,
                                plane_hi,
                                plane_lo,
                                scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_xn,
                                out_f32,
                                out_q8_1,
                                out_fwht_q8,
                                hc,
                                h,
                                hc_lr,
                            );
                        }
                        WeightMatrix::UProg45 {
                            plane_b4,
                            plane_b1,
                            scales,
                            ..
                        } => {
                            uma_quant_kernels::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                dev,
                                plane_b4,
                                plane_b1,
                                scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_xn,
                                out_f32,
                                out_q8_1,
                                out_fwht_q8,
                                hc,
                                h,
                                hc_lr,
                                5,
                            );
                        }
                        WeightMatrix::UProg46 {
                            plane_b4,
                            plane_b2,
                            scales,
                            ..
                        } => {
                            uma_quant_kernels::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                dev,
                                plane_b4,
                                plane_b2,
                                scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_xn,
                                out_f32,
                                out_q8_1,
                                out_fwht_q8,
                                hc,
                                h,
                                hc_lr,
                                6,
                            );
                        }
                        _ => unreachable!(),
                    }
                    let _ = hc_dim;
                    return did_fwht_q8;
                }
                if !mix.up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.q4_hc_gate,
                ) {
                    mix.up.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.q4_hc_lo,
                        &scratch.q4_hc_gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                }
                hyperconn::qwen4_hc_collapse_gated_q8_1(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_gate,
                    if write_f32_cur || !can_q8_cur {
                        Some(&scratch.q4_cur)
                    } else {
                        None
                    },
                    if can_q8_cur {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if can_q8_cur {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    batch,
                    hc,
                    h,
                    mix.full_channel_gate,
                );
                let _ = hc_dim;
                return false;
            }
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                if use_b1_q8 || use_prefill_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo)
                },
                &scratch.q4_hc_inj,
                if need_up_q8 {
                    Some(&scratch.x_q8_qs_alt)
                } else {
                    None
                },
                if need_up_q8 {
                    Some(&scratch.x_q8_scales_alt)
                } else {
                    None
                },
                batch,
                hc_lr,
                hc,
                hc,
            );
        } else {
            if batch == 1 && dev.supports_f16 && di.can_gemv_q8_0_b1() {
                di.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_hc_lo_inj,
                );
            } else {
                di.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_lo_inj,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                );
            }
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                if use_b1_q8 || use_prefill_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo)
                },
                &scratch.q4_hc_inj,
                if need_up_q8 {
                    Some(&scratch.x_q8_qs_alt)
                } else {
                    None
                },
                if need_up_q8 {
                    Some(&scratch.x_q8_scales_alt)
                } else {
                    None
                },
                batch,
                hc_lr,
                hc,
                hc,
            );
        }
        let can_q8_cur =
            emit_q8_1_cur && h.is_multiple_of(32) && (dev.supports_f16 || dev.supports_cmma_i8_i32);
        if ((use_prefill_i8
            && mix.full_channel_gate
            && h.is_multiple_of(128)
            && hc_lr.is_multiple_of(64)
            && dev.profile.plane_dim == 64)
            || use_prefill_wmma_w32)
            && let WeightMatrix::Q8_0SoA {
                qs: up_qs,
                scales: up_scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } = &mix.up
            && up_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
                dev,
                up_qs,
                up_scales,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_xn,
                if write_f32_cur || !can_q8_cur {
                    Some(&scratch.q4_cur)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                batch,
                hc,
                h,
                hc_lr,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            let _ = hc_dim;
            return false;
        }
        if use_b1_q8
            && mix.full_channel_gate
            && h.is_multiple_of(32)
            && hc_lr.is_multiple_of(32)
            && dev.profile.plane_dim >= 32
            && let WeightMatrix::Q8_0SoA {
                qs: up_qs,
                scales: up_scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } = &mix.up
            && up_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let did_fwht_q8 = emit_fwht_q8
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                && scratch.q4_moe_grouped_out.len >= h / 32
                && scratch.x_q8_sums.len >= h / 32;
            gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
                dev,
                up_qs,
                up_scales,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_xn,
                if write_f32_cur || (!can_q8_cur && !did_fwht_q8) {
                    Some(&scratch.q4_cur)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                if did_fwht_q8 {
                    Some((
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        Some(&scratch.x_q8_sums),
                    ))
                } else {
                    None
                },
                hc,
                h,
                hc_lr,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            let _ = hc_dim;
            return did_fwht_q8;
        }
        if use_b1_q8 {
            mix.up.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_hc_gate,
            );
        } else if use_prefill_q8 {
            mix.up.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_hc_lo,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
        } else {
            mix.up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
        }
    } else {
        let down = mix.down.as_ref().expect("hc down required");
        if batch == 1 && dev.supports_f16 && down.can_gemv_q8_0_b1() {
            down.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.q4_hc_lo,
            );
        } else {
            down.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        }
        let inv_hc = 1.0 / (hc as f32);
        activation::scale_inplace(dev, &scratch.q4_hc_lo, batch * hc_lr, inv_hc);
        activation::silu_inplace(dev, &scratch.q4_hc_lo, batch * hc_lr);
        if want_inject && let Some(inj_w) = &mix.inject {
            if batch == 1 && dev.supports_f16 && inj_w.can_gemv_q8_0_b1() {
                inj_w.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_hc_inj,
                );
            } else {
                inj_w.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_inj,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                );
            }
            activation::scale_inplace(dev, &scratch.q4_hc_inj, batch * hc, inv_hc);
        }
        mix.up.linear_with_q8_1(
            dev,
            &scratch.q4_hc_lo,
            &scratch.q4_hc_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
        );
    }

    let can_q8_cur =
        emit_q8_1_cur && h.is_multiple_of(32) && (dev.supports_f16 || dev.supports_cmma_i8_i32);
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        if write_f32_cur || !can_q8_cur {
            Some(&scratch.q4_cur)
        } else {
            None
        },
        if can_q8_cur {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if can_q8_cur {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        batch,
        hc,
        h,
        mix.full_channel_gate,
    );
    let _ = hc_dim;
    false
}

#[allow(clippy::too_many_arguments)]
fn gpu_q4_hc_mix_into(
    dev: &UmaDevice,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    want_inject: bool,
    xn_ready: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
) {
    let _ = gpu_q4_hc_mix_into_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        eps,
        want_inject,
        xn_ready,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        false,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn gpu_q4_hc_mix_into_inner(
    dev: &UmaDevice,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    want_inject: bool,
    xn_ready: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
    emit_fwht_q8: bool,
    mut xn_fwht_q8_ready: bool,
) -> bool {
    if !xn_ready {
        let quant_xn = h.is_multiple_of(32)
            && (((1..=4).contains(&batch) && dev.supports_f16)
                || (batch > dev.profile.dense_gemv_max_batch.min(8)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
        if quant_xn && want_hc_xn_fwht_q8(dev, mix, batch, hc, h, scratch) {
            hyperconn::grouped_rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &mix.norm,
                Some(&scratch.q4_xn),
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
                hc,
                h,
                eps,
            );
            xn_fwht_q8_ready = true;
        } else {
            hyperconn::grouped_rms_norm_q8_1(
                dev,
                &scratch.residual,
                &mix.norm,
                Some(&scratch.q4_xn),
                if quant_xn {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if quant_xn {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                batch,
                hc,
                h,
                eps,
            );
            xn_fwht_q8_ready = false;
        }
    }
    gpu_q4_hc_mix_from_xn_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        want_inject,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        emit_fwht_q8,
        xn_fwht_q8_ready,
    )
}

#[inline]
fn has_lora_target(lora: Option<LoraRuntimeContext<'_>>, target: &str) -> bool {
    lora.is_some_and(|ctx| ctx.has_target(target))
}

#[inline]
fn lora_pair_single<'a>(
    lora: Option<LoraRuntimeContext<'a>>,
    target: &str,
) -> Option<(&'a LoraAdapter, &'a LoraPair)> {
    match lora {
        Some(LoraRuntimeContext::Single(adapter)) if !adapter.exec_mode.is_merged() => {
            adapter.pairs.get(target).map(|p| (adapter, p))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_lora_2d(
    dev: &UmaDevice,
    lora: Option<LoraRuntimeContext<'_>>,
    target: &str,
    x: &GpuBuffer,
    y: &GpuBuffer,
    h_scratch: &GpuBuffer,
    batch: usize,
    y_stride: usize,
) {
    let Some(ctx) = lora else {
        return;
    };
    match ctx {
        LoraRuntimeContext::Single(adapter) => {
            if adapter.exec_mode.is_merged() {
                return;
            }
            if let Some(pair) = adapter.pairs.get(target) {
                pair.apply_single(
                    dev,
                    x,
                    y,
                    h_scratch,
                    batch,
                    y_stride,
                    adapter.exec_mode,
                    adapter.user_scale,
                );
            }
        }
        LoraRuntimeContext::BatchBgmv {
            registry,
            slot_adapters,
        } => {
            registry.apply_bgmv(dev, target, x, y, slot_adapters, y_stride);
        }
    }
}

#[derive(Clone, Copy)]
struct BatchedSeqs<'a> {
    block_tables: &'a GpuBuffer,
    positions: &'a GpuBuffer,
    seq_lens: &'a GpuBuffer,
    max_blocks: usize,
}

#[allow(clippy::too_many_arguments)]
fn gpu_run_qsa_layer_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    qsa: &Qwen4AttnWeights,
    layer_idx: usize,
    batch: usize,
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    start_pos: usize,
    batched: Option<BatchedSeqs<'_>>,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::NpuSession>,
) {
    let Qwen4AttnWeights::Qsa {
        wq,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        index_q_proj,
        index_k_proj,
        index_q_norm,
        index_k_norm,
    } = qsa
    else {
        return;
    };
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let qdim = nh * hd;
    let kvdim = nkv * hd;
    let total_len = start_pos + batch;
    let q4 = &cfg.frontier.qwen4;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim.min(hd);
    let neox = cfg.rope_neox;
    let kv_q8 = kv.config.dtype.is_q8();

    let h = cfg.hidden_size;
    let npu_prefill = npu
        .filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch() && lora.is_none());
    let reuse_q8 =
        cur_already_q8_1 || ((1..=4).contains(&batch) && dev.supports_f16 && wq.can_gemv_q8_0_b1());
    if batch == 1
        && wq.supports_fwht_q8_1_dp4a(dev)
        && wk.supports_fwht_q8_1_dp4a(dev)
        && wv.supports_fwht_q8_1_dp4a(dev)
        && h.is_multiple_of(32)
        && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
        && scratch.q4_moe_grouped_out.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        if !cur_fwht_q8_1_ready {
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                h,
            );
        }
        for (mat, dst) in [(wq, &scratch.gate), (wk, &scratch.k), (wv, &scratch.v)] {
            if !(draft_mode
                && mat.linear_prequantized_fwht_q8_1_draft(
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    dst,
                ))
            {
                mat.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.x_q8_sums,
                    dst,
                );
            }
        }
    } else if let Some(n) = npu_prefill
        && !cur_fwht_q8_1_ready
        && (n.should_parallel_split_gemm(dubu_core::DType::F16, batch, wv.rows(), wv.cols())
            || n.should_offload_prefill_gemm(dubu_core::DType::F16, batch, wq.rows(), wq.cols())
            || n.should_offload_prefill_gemm(dubu_core::DType::F16, batch, wk.rows(), wk.cols())
            || n.should_offload_prefill_gemm(dubu_core::DType::F16, batch, wv.rows(), wv.cols()))
    {
        wq.linear_maybe_npu(
            dev,
            Some(n),
            &scratch.q4_cur,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        crate::npu_bridge::linear_pair_gpu_npu(
            dev,
            Some(n),
            wk,
            wv,
            &scratch.q4_cur,
            &scratch.k,
            &scratch.v,
            &scratch.partial_scratch,
            batch,
            false,
        );
    } else if batch >= 2
        && matches!(wq, WeightMatrix::UProg24 { .. })
        && matches!(wk, WeightMatrix::UProg24 { .. })
        && matches!(wv, WeightMatrix::UProg24 { .. })
        && dev.supports_native_dp4a
        && !dev.supports_cmma_f16_f32
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && scratch.q4_cur.len.is_multiple_of(4)
        && scratch.x_q8_qs_alt.len >= (batch * h / 4).next_multiple_of(4)
        && scratch.x_q8_scales_alt.len >= batch * h / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1(
            dev,
            &scratch.q4_cur,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch * h,
        );
        wq.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.gate,
            batch,
        );
        wk.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.k,
            batch,
        );
        wv.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.v,
            batch,
        );
    } else if wq.expects_fwht_input()
        && wk.expects_fwht_input()
        && wv.expects_fwht_input()
        && h.is_multiple_of(32)
        && scratch.partial_scratch.len >= batch * h
    {
        uma_quant_kernels::fwht_rows_block32(
            dev,
            &scratch.q4_cur,
            &scratch.partial_scratch,
            batch * h,
        );
        wq.linear_pre_fwht(
            dev,
            &scratch.partial_scratch,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        wk.linear_pre_fwht(
            dev,
            &scratch.partial_scratch,
            &scratch.k,
            &scratch.partial_scratch,
            batch,
        );
        wv.linear_pre_fwht(
            dev,
            &scratch.partial_scratch,
            &scratch.v,
            &scratch.partial_scratch,
            batch,
        );
    } else {
        // Keep plain non-FWHT Q8_1 inputs in `x_q8_{qs,scales,sums}` and FWHT Q8_1 inputs in
        // `x_q8_{qs,scales,sums}_alt` whenever scratch alt buffers fit, so mixed-dtype layers
        // (e.g. FWHT `U_PROG45` `wq` paired with plain `Q8_0` `wk`/`wv`) never overwrite the
        // prequantized plain Q8_1 activation produced by HC collapse.
        let can_alt_fwht = scratch.x_q8_qs_alt.len >= (batch * h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= batch * h / 32
            && scratch.x_q8_sums_alt.len >= batch * h / 32;
        let wq_fwht = wq.expects_fwht_input();
        let mut fwht_alt_ready = false;
        let mut plain_ready = cur_already_q8_1;

        if cur_already_q8_1 && batch == 1 && dev.supports_f16 && wq.can_gemv_q8_0_b1() {
            wq.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.gate);
        } else if cur_already_q8_1 && !wq_fwht {
            wq.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else if wq_fwht && can_alt_fwht {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            fwht_alt_ready = true;
        } else {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
            plain_ready = !wq_fwht;
        }

        for (w_mat, out_buf) in [(wk, &scratch.k), (wv, &scratch.v)] {
            let mat_fwht = w_mat.expects_fwht_input();
            if !mat_fwht
                && plain_ready
                && reuse_q8
                && batch == 1
                && dev.supports_f16
                && w_mat.can_gemv_q8_0_b1()
            {
                w_mat.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    out_buf,
                );
            } else if mat_fwht && fwht_alt_ready && can_alt_fwht {
                w_mat.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            } else if !mat_fwht && plain_ready && reuse_q8 {
                w_mat.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else if mat_fwht && can_alt_fwht {
                w_mat.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                fwht_alt_ready = true;
            } else {
                w_mat.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
                plain_ready = !mat_fwht;
            }
        }
    }

    if let Some(LoraRuntimeContext::Single(adapter)) = lora
        && !adapter.exec_mode.is_merged()
        && matches!(
            adapter.exec_mode,
            LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
        )
        && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
        && let Some(grp) = adapter.packed_qkv.get(&layer_idx)
    {
        grp.apply_3(
            dev,
            &scratch.q4_cur,
            &scratch.lora_h,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            batch,
            adapter.user_scale,
        );
    } else if lora.is_some() {
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_q.weight"),
            &scratch.q4_cur,
            &scratch.gate,
            &scratch.lora_h,
            batch,
            2 * qdim,
        );
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_k.weight"),
            &scratch.q4_cur,
            &scratch.k,
            &scratch.lora_h,
            batch,
            kvdim,
        );
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_v.weight"),
            &scratch.q4_cur,
            &scratch.v,
            &scratch.lora_h,
            batch,
            kvdim,
        );
    }

    // Fused split(Q_and_gate) + Q/K RMSNorm + NeoX RoPE + Paged KV Write
    if let Some(binfo) = batched {
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write_batched(
            dev,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            &scratch.q,
            &scratch.q4_q_gate,
            Some(q_norm),
            Some(k_norm),
            binfo.block_tables,
            binfo.positions,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            batch,
            binfo.max_blocks,
            nh,
            nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.config.row_stride_u32(),
            cfg.rope_theta,
            eps,
            neox,
            kv_q8,
        );
    } else {
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write(
            dev,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            &scratch.q,
            &scratch.q4_q_gate,
            Some(q_norm),
            Some(k_norm),
            &seqs[0].gpu_table,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            start_pos,
            batch,
            nh,
            nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.config.row_stride_u32(),
            cfg.rope_theta,
            eps,
            neox,
            kv_q8,
        );
    }

    // Maintain pooled indexer keys cleanly (even if dense path skips scoring).
    let ratio = q4.compress_ratio_for_layer(layer_idx);
    let idx_dim = q4.qsa_indexer_dim;
    let n_idx_h = q4.qsa_indexer_heads;
    let n_top_pools = (q4.qsa_top_k / ratio).max(1);
    let scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());

    if let Some(binfo) = batched {
        let any_sparse = index_q_proj.is_some()
            && index_k_proj.is_some()
            && seqs.iter().any(|s| ((s.seq_len + 1) / ratio) > n_top_pools);

        if let Some(ik_proj) = index_k_proj {
            ik_proj.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.q4_idx_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
            for (b, s) in seqs.iter_mut().enumerate() {
                let s_pos = s.seq_len;
                let s_tot = s_pos + 1;
                let needed_raw = s_tot * idx_dim;
                let init_cap = s_tot.max(4096).min(cfg.max_context_len.max(s_tot));
                let alloc_raw = init_cap.next_power_of_two() * idx_dim;
                if let Some(existing) = s.indexer_k_raw.get(&layer_idx) {
                    if existing.len < needed_raw {
                        let grown = dev.empty_f32(alloc_raw);
                        if s_pos > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, s_pos * idx_dim);
                        }
                        s.indexer_k_raw.insert(layer_idx, grown);
                    }
                } else {
                    s.indexer_k_raw.insert(layer_idx, dev.empty_f32(alloc_raw));
                }
                let ik_raw = s.indexer_k_raw.get(&layer_idx).unwrap();
                copy_slice(
                    dev,
                    &scratch.q4_idx_k,
                    ik_raw,
                    b * idx_dim,
                    s_pos * idx_dim,
                    idx_dim,
                );

                let n_pools = s_tot / ratio;
                let needed_pools = (n_pools + 1) * idx_dim;
                let init_pool_cap = s_tot.max(4096).min(cfg.max_context_len.max(s_tot));
                let alloc_pools = (init_pool_cap.next_power_of_two() / ratio + 1) * idx_dim;
                let done = *s.indexer_k_pooled_blocks.get(&layer_idx).unwrap_or(&0);
                if let Some(existing) = s.indexer_k_pool.get(&layer_idx) {
                    if existing.len < needed_pools {
                        let grown = dev.empty_f32(alloc_pools);
                        if done > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, done * idx_dim);
                        }
                        s.indexer_k_pool.insert(layer_idx, grown);
                    }
                } else {
                    s.indexer_k_pool
                        .insert(layer_idx, dev.empty_f32(alloc_pools));
                }
                let ik_pool = s.indexer_k_pool.get(&layer_idx).unwrap();
                if n_pools > done {
                    let n_new = n_pools - done;
                    indexer::qsa_pool_norm_rope_keys(
                        dev,
                        ik_raw,
                        index_k_norm.as_ref(),
                        ik_pool,
                        done,
                        n_new,
                        ratio,
                        idx_dim,
                        rot_dim.min(idx_dim),
                        cfg.rope_theta,
                        eps,
                        neox,
                    );
                    s.indexer_k_pooled_blocks.insert(layer_idx, n_pools);
                }
            }
        }

        if !any_sparse {
            attention::flash_attention_decode_batched(
                dev,
                &scratch.q,
                binfo.block_tables,
                binfo.seq_lens,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                &scratch.attn_out,
                batch,
                binfo.max_blocks,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.config.row_stride_u32(),
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            let iq_proj = index_q_proj.as_ref().unwrap();
            iq_proj.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.q4_idx_q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
            if let Some(qnw) = index_q_norm {
                norm::rms_norm(
                    dev,
                    &scratch.q4_idx_q,
                    qnw,
                    &scratch.q4_idx_q,
                    batch * n_idx_h,
                    idx_dim,
                    eps,
                );
            }
            let iq_row = n_idx_h * idx_dim;
            let single_q = dev.empty_f32(qdim);
            let single_out = dev.empty_f32(qdim);
            let single_iq = dev.empty_f32(iq_row);
            for (b, s) in seqs.iter().enumerate() {
                let s_pos = s.seq_len;
                let s_tot = s_pos + 1;
                copy_slice(dev, &scratch.q, &single_q, b * qdim, 0, qdim);
                if (s_tot / ratio) > n_top_pools {
                    copy_slice(dev, &scratch.q4_idx_q, &single_iq, b * iq_row, 0, iq_row);
                    rope::rope_apply_inplace(
                        dev,
                        &single_iq,
                        s_pos,
                        1,
                        n_idx_h,
                        idx_dim,
                        rope::RopeConfig::standard(rot_dim.min(idx_dim), cfg.rope_theta, neox),
                    );
                    let n_pools = s_tot / ratio;
                    let max_sel = (n_top_pools * ratio + ratio).min(s_tot);
                    scratch.ensure_q4_qsa(dev, 1, n_pools.max(1), max_sel);
                    let ik_pool = s.indexer_k_pool.get(&layer_idx).unwrap();
                    if n_pools > 0 {
                        indexer::qsa_score_blocks(
                            dev,
                            &single_iq,
                            ik_pool,
                            &scratch.q4_qsa_scores,
                            1,
                            s_pos,
                            n_idx_h,
                            idx_dim,
                            n_pools,
                            ratio,
                        );
                    }
                    indexer::qsa_select_topk_blocks(
                        dev,
                        &scratch.q4_qsa_scores,
                        &scratch.q4_qsa_sel_pos,
                        &scratch.q4_qsa_sel_cnt,
                        1,
                        s_pos,
                        n_pools,
                        n_top_pools,
                        ratio,
                        max_sel,
                    );
                    attention::sparse_flash_attention_with_split(
                        dev,
                        &single_q,
                        &s.gpu_table,
                        &kv.k_layers[layer_idx],
                        &kv.v_layers[layer_idx],
                        &scratch.q4_qsa_sel_pos,
                        &scratch.q4_qsa_sel_cnt,
                        &single_out,
                        Some(&scratch.attn_split_out),
                        1,
                        nh,
                        nkv,
                        1,
                        hd,
                        kv.config.block_size,
                        kv.config.row_stride_u32(),
                        max_sel,
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                } else {
                    attention::flash_attention_ex_with_split(
                        dev,
                        &single_q,
                        &s.gpu_table,
                        &kv.k_layers[layer_idx],
                        &kv.v_layers[layer_idx],
                        &single_out,
                        Some(&scratch.attn_split_out),
                        s_pos,
                        1,
                        nh,
                        nkv,
                        hd,
                        kv.config.block_size,
                        kv.config.row_stride_u32(),
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                }
                copy_slice(dev, &single_out, &scratch.attn_out, 0, b * qdim, qdim);
            }
        }
    } else {
        let seq = &mut seqs[0];
        let use_sparse_mask =
            (total_len / ratio) > n_top_pools && index_q_proj.is_some() && index_k_proj.is_some();

        if let Some(ik_proj) = index_k_proj {
            if reuse_q8 && batch == 1 && dev.supports_f16 && ik_proj.can_gemv_q8_0_b1() {
                ik_proj.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_idx_k,
                );
            } else {
                ik_proj.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    batch,
                );
            }

            let needed_raw = total_len * idx_dim;
            let init_cap = total_len.max(4096).min(cfg.max_context_len.max(total_len));
            let alloc_raw = init_cap.next_power_of_two() * idx_dim;
            if let Some(existing) = seq.indexer_k_raw.get(&layer_idx) {
                if existing.len < needed_raw {
                    let grown = dev.empty_f32(alloc_raw);
                    if start_pos > 0 {
                        copy_slice(dev, existing, &grown, 0, 0, start_pos * idx_dim);
                    }
                    seq.indexer_k_raw.insert(layer_idx, grown);
                }
            } else {
                seq.indexer_k_raw
                    .insert(layer_idx, dev.empty_f32(alloc_raw));
            }
            let ik_raw = seq.indexer_k_raw.get(&layer_idx).unwrap();
            copy_slice(
                dev,
                &scratch.q4_idx_k,
                ik_raw,
                0,
                start_pos * idx_dim,
                batch * idx_dim,
            );

            let n_pools = total_len / ratio;
            let needed_pools = (n_pools + 1) * idx_dim;
            let init_pool_cap = total_len.max(4096).min(cfg.max_context_len.max(total_len));
            let alloc_pools = (init_pool_cap.next_power_of_two() / ratio + 1) * idx_dim;
            let done = *seq.indexer_k_pooled_blocks.get(&layer_idx).unwrap_or(&0);
            if let Some(existing) = seq.indexer_k_pool.get(&layer_idx) {
                if existing.len < needed_pools {
                    let grown = dev.empty_f32(alloc_pools);
                    if done > 0 {
                        copy_slice(dev, existing, &grown, 0, 0, done * idx_dim);
                    }
                    seq.indexer_k_pool.insert(layer_idx, grown);
                }
            } else {
                seq.indexer_k_pool
                    .insert(layer_idx, dev.empty_f32(alloc_pools));
            }
            let ik_pool = seq.indexer_k_pool.get(&layer_idx).unwrap();
            if n_pools > done {
                let n_new = n_pools - done;
                indexer::qsa_pool_norm_rope_keys(
                    dev,
                    ik_raw,
                    index_k_norm.as_ref(),
                    ik_pool,
                    done,
                    n_new,
                    ratio,
                    idx_dim,
                    rot_dim.min(idx_dim),
                    cfg.rope_theta,
                    eps,
                    neox,
                );
                seq.indexer_k_pooled_blocks.insert(layer_idx, n_pools);
            }
        }

        if use_sparse_mask {
            let iq_proj = index_q_proj.as_ref().unwrap();
            if reuse_q8 && batch == 1 && dev.supports_f16 && iq_proj.can_gemv_q8_0_b1() {
                iq_proj.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_idx_q,
                );
            } else if reuse_q8 {
                iq_proj.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                );
            } else {
                iq_proj.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    batch,
                );
            }
            if let Some(qnw) = index_q_norm {
                norm::rms_norm(
                    dev,
                    &scratch.q4_idx_q,
                    qnw,
                    &scratch.q4_idx_q,
                    batch * n_idx_h,
                    idx_dim,
                    eps,
                );
            }
            rope::rope_apply_inplace(
                dev,
                &scratch.q4_idx_q,
                start_pos,
                batch,
                n_idx_h,
                idx_dim,
                rope::RopeConfig::standard(rot_dim.min(idx_dim), cfg.rope_theta, neox),
            );

            let n_pools = total_len / ratio;
            let max_sel = (n_top_pools * ratio + ratio).min(total_len);
            scratch.ensure_q4_qsa(dev, batch, n_pools.max(1), max_sel);
            let ik_pool = seq.indexer_k_pool.get(&layer_idx).unwrap();
            if n_pools > 0 {
                indexer::qsa_score_blocks(
                    dev,
                    &scratch.q4_idx_q,
                    ik_pool,
                    &scratch.q4_qsa_scores,
                    batch,
                    start_pos,
                    n_idx_h,
                    idx_dim,
                    n_pools,
                    ratio,
                );
            }
            indexer::qsa_select_topk_blocks(
                dev,
                &scratch.q4_qsa_scores,
                &scratch.q4_qsa_sel_pos,
                &scratch.q4_qsa_sel_cnt,
                batch,
                start_pos,
                n_pools,
                n_top_pools,
                ratio,
                max_sel,
            );
            attention::sparse_flash_attention_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                &scratch.q4_qsa_sel_pos,
                &scratch.q4_qsa_sel_cnt,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                batch,
                nh,
                nkv,
                1,
                hd,
                kv.config.block_size,
                kv.config.row_stride_u32(),
                max_sel,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            attention::flash_attention_ex_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.config.row_stride_u32(),
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        }
    }

    let wo_name = format!("blk.{layer_idx}.attn_output.weight");
    let has_wo_lora = has_lora_target(lora, &wo_name);
    let q_f32_opt = if has_wo_lora { Some(&scratch.q) } else { None };

    if batch == 1 && dev.supports_f16 && wo.can_gemv_q8_0_b1() && qdim.is_multiple_of(32) {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            q_f32_opt,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            1,
            qdim,
        );
        wo.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else if batch > dev.profile.dense_gemv_max_batch.min(8)
        && dev.supports_cmma_i8_i32
        && qdim.is_multiple_of(32)
        && matches!(wo, WeightMatrix::Q8_0SoA { .. })
    {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            q_f32_opt,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
            qdim,
        );
        wo.linear_with_q8_1_reuse_x(
            dev,
            &scratch.q,
            &scratch.q4_block_out,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
        );
    } else if batch == 1
        && draft_mode
        && matches!(wo, WeightMatrix::UProg24 { .. })
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && qdim.is_multiple_of(32)
        && scratch.x_q8_qs_alt.len >= (qdim / 4).next_multiple_of(4)
        && scratch.x_q8_scales_alt.len >= qdim / 32
    {
        activation::sigmoid_mul(dev, &scratch.attn_out, &scratch.q4_q_gate, &scratch.q, qdim);
        uma_quant_kernels::fwht_rows_block32_q8_1(
            dev,
            &scratch.q,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            qdim,
        );
        wo.linear_prequantized_fwht_q8_1_draft(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else {
        activation::sigmoid_mul(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            &scratch.q,
            batch * qdim,
        );
        if !(!has_wo_lora
            && npu_prefill.is_some_and(|n| {
                crate::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wo,
                    &scratch.q,
                    &scratch.q4_block_out,
                    batch,
                    false,
                )
            }))
        {
            wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.q,
                &scratch.q4_block_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
    }
    if has_wo_lora {
        apply_lora_2d(
            dev,
            lora,
            &wo_name,
            &scratch.q,
            &scratch.q4_block_out,
            &scratch.lora_h,
            batch,
            h,
        );
    }
    let _ = kvdim;
}

fn qwen4_moe_tail_skip_ratio() -> f32 {
    static RATIO: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *RATIO.get_or_init(|| {
        std::env::var("DUBU_MOE_TAIL_SKIP_RATIO")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.95))
            .unwrap_or(0.0)
    })
}

fn qwen4_self_draft_topk(k_used: usize) -> usize {
    static TOPK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *TOPK.get_or_init(|| {
        std::env::var("DUBU_SELF_DRAFT_TOP_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    match ov {
        Some(v) => v.clamp(1, k_used),
        None => k_used.div_ceil(2).max(2).min(k_used),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_run_qwen4_ffn_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
) {
    gpu_run_qwen4_ffn_into_scratch_ex(
        dev,
        cfg,
        ffn,
        batch,
        cur_already_q8_1,
        cur_fwht_q8_1_ready,
        profile,
        scratch,
        layer_idx,
        lora,
        false,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn gpu_run_qwen4_ffn_into_scratch_ex(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::NpuSession>,
) {
    let h = cfg.hidden_size;
    let n_exp = ffn.gate_exps.n_experts();
    let d_ff = ffn.gate_exps.rows_per_expert();
    let base_k_used = cfg.n_experts_used.min(n_exp).max(1);
    let k_used = if draft_mode && batch == 1 {
        qwen4_self_draft_topk(base_k_used)
    } else if let Some(b_exp) = scratch.moe_spec_expert_budget {
        b_exp.clamp(1, base_k_used)
    } else {
        base_k_used
    };
    let scale = cfg.frontier.expert_weights_scale;
    let renorm = cfg.frontier.expert_weights_norm;

    // 1. Router logits -> 100% GPU top-k softmax
    let t_rt = profile.as_ref().map(|_| Instant::now());
    if batch == 1
        && !ffn.router_has_shared_gate
        && n_exp <= 512
        && n_exp * h <= 65_536
        && let WeightMatrix::F32 { buf: rw_buf, .. } = &ffn.router
    {
        moe::moe_router_gemv_topk_softmax_b1(
            dev,
            rw_buf,
            &scratch.q4_cur,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            n_exp,
            h,
            k_used,
            renorm,
            scale,
            qwen4_moe_tail_skip_ratio(),
        );
    } else {
        if cur_already_q8_1 && batch == 1 && dev.supports_f16 && ffn.router.can_gemv_q8_0_b1() {
            ffn.router.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.moe_router_logits,
            );
        } else {
            ffn.router.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.moe_router_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
        if ffn.router_has_shared_gate {
            moe::moe_topk_softmax_with_skip_and_shared_gate(
                dev,
                &scratch.moe_router_logits,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_sh_gate,
                batch,
                n_exp,
                k_used,
                renorm,
                scale,
                qwen4_moe_tail_skip_ratio(),
            );
        } else {
            moe::moe_topk_softmax_with_skip(
                dev,
                &scratch.moe_router_logits,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                batch,
                n_exp,
                k_used,
                renorm,
                scale,
                qwen4_moe_tail_skip_ratio(),
            );
        }
    }
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_rt) {
        let _ = dev.sync();
        prof.moe_router_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Shared expert (SwiGLU + scalar gate logit)
    let t_sh = profile.as_ref().map(|_| Instant::now());
    let sh_g_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let sh_u_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let sh_d_name = format!("blk.{layer_idx}.ffn_down_shexp.weight");
    let sh_has_lora = has_lora_target(lora, &sh_g_name)
        || has_lora_target(lora, &sh_u_name)
        || has_lora_target(lora, &sh_d_name);
    let npu_sh = npu.filter(|n| {
        batch > 1
            && batch >= n.config.effective_prefill_min_batch()
            && !sh_has_lora
            && !cur_fwht_q8_1_ready
    });
    let concurrent_sh = ffn.shared.as_ref().and_then(|sh| {
        let n = npu_sh?;
        if !n.config.parallel_split
            || !(n.should_parallel_split_gemm(
                dubu_core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ) || n.should_offload_prefill_gemm(
                dubu_core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ))
        {
            return None;
        }
        if !ffn.router_has_shared_gate
            && let Some(gi) = &sh.gate_inp
        {
            gi.linear(
                dev,
                &scratch.q4_cur,
                &scratch.q4_moe_sh_gate,
                &scratch.partial_scratch,
                batch,
            );
        }
        let sh_w =
            crate::npu_bridge::prepare_shared_expert_weights(dev, n, &sh.gate, &sh.up, &sh.down)?;
        let x_host = dev.read_f32(&scratch.q4_cur).ok()?;
        Some((n, sh, sh_w, x_host))
    });

    let run_sync_shared_expert = |shared_npu: Option<&dubu_npu::NpuSession>| {
        if let Some(sh) = &ffn.shared {
            let use_fused_b1 = batch == 1
                && !sh_has_lora
                && dev.supports_f16
                && sh.down.can_gemv_q8_0_b1()
                && sh.down.cols().is_multiple_of(32)
                && matches!(
                    (&sh.gate, &sh.up),
                    (
                        WeightMatrix::Q8_0SoA {
                            rows: gr,
                            cols: gc,
                            qs_row_stride_u32: gqs,
                            scales_per_row_u32: gss,
                            ..
                        },
                        WeightMatrix::Q8_0SoA {
                            rows: ur,
                            cols: uc,
                            qs_row_stride_u32: uqs,
                            scales_per_row_u32: uss,
                            ..
                        }
                    ) if gr == ur
                        && gc == uc
                        && gqs == uqs
                        && gss == uss
                        && gr.is_multiple_of(32)
                        && gc.is_multiple_of(32)
                        && cur_already_q8_1
                );
            if use_fused_b1 {
                if let (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: s_rows,
                        cols: s_cols,
                        qs_row_stride_u32: qstride,
                        scales_per_row_u32: sstride,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        ..
                    },
                ) = (&sh.gate, &sh.up)
                {
                    gemv::gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        *s_rows,
                        *s_cols,
                        *qstride,
                        *sstride,
                    );
                    sh.down.linear_prequantized_q8_1(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.q4_moe_sh_out,
                    );
                }
            } else if let Some(n) = shared_npu
                && (n.should_parallel_split_gemm(
                    dubu_core::DType::F16,
                    batch,
                    sh.gate.rows(),
                    sh.gate.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    batch,
                    sh.gate.rows(),
                    sh.gate.cols(),
                ))
            {
                n.record_shared_expert_op();
                crate::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    Some(n),
                    &sh.gate,
                    &sh.up,
                    &scratch.q4_cur,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh.gate.rows(),
                );
                sh.down.linear_maybe_npu(
                    dev,
                    Some(n),
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if batch == 1
                && sh.gate.supports_fwht_q8_1_dp4a(dev)
                && sh.up.supports_fwht_q8_1_dp4a(dev)
                && h.is_multiple_of(32)
                && !sh_has_lora
                && scratch.x_q8_sums.len >= h / 32
                && scratch.x_q8_sums_alt.len >= h / 32
            {
                let sh_rows = sh.gate.rows();
                let fused_sh_ok = cur_fwht_q8_1_ready
                    && dev.has_fixed_plane_dim(32)
                    && sh.down.supports_fwht_q8_1_dp4a(dev)
                    && sh_rows.is_multiple_of(32)
                    && scratch.x_q8_qs_alt.len >= (sh_rows / 4).next_multiple_of(4)
                    && scratch.x_q8_scales_alt.len >= sh_rows / 32
                    && scratch.x_q8_sums_alt.len >= sh_rows / 32
                    && matches!(
                        (&sh.gate, &sh.up),
                        (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                            | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                            | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
                    );
                if fused_sh_ok {
                    match (&sh.gate, &sh.up) {
                        (
                            WeightMatrix::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                        ) => {
                            uma_quant_kernels::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                sh_rows,
                                h,
                            );
                        }
                        (
                            WeightMatrix::UProg45 {
                                plane_b4: g_b4,
                                plane_b1: g_b1,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg45 {
                                plane_b4: u_b4,
                                plane_b1: u_b1,
                                scales: u_sc,
                                ..
                            },
                        ) => {
                            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_b4,
                                g_b1,
                                g_sc,
                                u_b4,
                                u_b1,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                sh_rows,
                                h,
                                5,
                            );
                        }
                        (
                            WeightMatrix::UProg46 {
                                plane_b4: g_b4,
                                plane_b2: g_b2,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg46 {
                                plane_b4: u_b4,
                                plane_b2: u_b2,
                                scales: u_sc,
                                ..
                            },
                        ) => {
                            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_b4,
                                g_b2,
                                g_sc,
                                u_b4,
                                u_b2,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                sh_rows,
                                h,
                                6,
                            );
                        }
                        _ => unreachable!(),
                    }
                    sh.down.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        &scratch.q4_moe_sh_out,
                    );
                } else {
                    if cur_fwht_q8_1_ready
                        && sh.gate.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            &scratch.gate,
                        )
                        && sh.up.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            &scratch.up,
                        )
                    {
                    } else {
                        sh.gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            1,
                        );
                        sh.up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            1,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        sh_rows,
                    );
                    sh.down.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                    );
                }
            } else if sh.gate.expects_fwht_input()
                && sh.up.expects_fwht_input()
                && h.is_multiple_of(32)
                && scratch.partial_scratch.len >= batch * h
            {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_cur,
                    &scratch.partial_scratch,
                    batch * h,
                );
                sh.gate.linear_pre_fwht(
                    dev,
                    &scratch.partial_scratch,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    batch,
                );
                sh.up.linear_pre_fwht(
                    dev,
                    &scratch.partial_scratch,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                );
                if let Some(LoraRuntimeContext::Single(adapter)) = lora
                    && !adapter.exec_mode.is_merged()
                    && matches!(
                        adapter.exec_mode,
                        LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
                    )
                    && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
                    && let Some(grp) = adapter.packed_sh_gu.get(&layer_idx)
                {
                    grp.apply_2(
                        dev,
                        &scratch.q4_cur,
                        &scratch.lora_h,
                        &scratch.gate,
                        &scratch.up,
                        batch,
                        adapter.user_scale,
                    );
                } else if sh_has_lora {
                    let sh_dim = sh.gate.rows();
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_g_name,
                        &scratch.q4_cur,
                        &scratch.gate,
                        &scratch.lora_h,
                        batch,
                        sh_dim,
                    );
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_u_name,
                        &scratch.q4_cur,
                        &scratch.up,
                        &scratch.lora_h,
                        batch,
                        sh_dim,
                    );
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh.gate.rows(),
                );
                sh.down.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                if sh_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_d_name,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
            } else {
                if batch == 1
                    && !sh_has_lora
                    && let (
                        WeightMatrix::Q4KSoA {
                            qs: g_qs,
                            scales_mins: g_sm,
                            rows: g_rows,
                            cols: g_cols,
                        },
                        WeightMatrix::Q4KSoA {
                            qs: u_qs,
                            scales_mins: u_sm,
                            rows: u_rows,
                            cols: u_cols,
                        },
                    ) = (&sh.gate, &sh.up)
                    && *g_rows == *u_rows
                    && *g_cols == h
                    && *u_cols == h
                    && h >= 256
                    && h.is_multiple_of(256)
                    && g_qs.len.is_multiple_of(4)
                    && u_qs.len.is_multiple_of(4)
                    && scratch.q4_cur.len.is_multiple_of(4)
                {
                    gemv::gemv_q4k_soa_gate_up_swiglu_b1(
                        dev,
                        g_qs,
                        g_sm,
                        u_qs,
                        u_sm,
                        &scratch.q4_cur,
                        &scratch.gate,
                        *g_rows,
                        h,
                    );
                } else {
                    let cur_same_x = cur_already_q8_1
                        && !sh.gate.expects_fwht_input()
                        && !sh.up.expects_fwht_input();
                    if cur_same_x {
                        sh.gate.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                        );
                        sh.up.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                        );
                    } else {
                        sh.gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                        sh.up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                    }
                    if let Some(LoraRuntimeContext::Single(adapter)) = lora
                        && !adapter.exec_mode.is_merged()
                        && matches!(
                            adapter.exec_mode,
                            LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
                        )
                        && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
                        && let Some(grp) = adapter.packed_sh_gu.get(&layer_idx)
                    {
                        grp.apply_2(
                            dev,
                            &scratch.q4_cur,
                            &scratch.lora_h,
                            &scratch.gate,
                            &scratch.up,
                            batch,
                            adapter.user_scale,
                        );
                    } else if sh_has_lora {
                        let sh_dim = sh.gate.rows();
                        apply_lora_2d(
                            dev,
                            lora,
                            &sh_g_name,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.lora_h,
                            batch,
                            sh_dim,
                        );
                        apply_lora_2d(
                            dev,
                            lora,
                            &sh_u_name,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.lora_h,
                            batch,
                            sh_dim,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * sh.gate.rows(),
                    );
                }
                sh.down.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                if sh_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_d_name,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
            }

            if ffn.router_has_shared_gate {
                Some((&scratch.q4_moe_sh_out, &scratch.q4_moe_sh_gate))
            } else if let Some(gi) = &sh.gate_inp {
                gi.linear(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_moe_sh_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                Some((&scratch.q4_moe_sh_out, &scratch.q4_moe_sh_gate))
            } else {
                None
            }
        } else {
            None
        }
    };

    let shared_opt = if concurrent_sh.is_none() {
        let out = run_sync_shared_expert(npu_sh);
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_sh) {
            let _ = dev.sync();
            prof.moe_shared_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        out
    } else {
        None
    };

    // 3. Routed MoE experts (100% GPU: Q8_0xQ8_1 direct for batch<=16, bucket-sorted grouped for batch>16)
    let t_ex = profile.as_ref().map(|_| Instant::now());
    let run_routed_moe = |shared_opt: Option<(&GpuBuffer, &GpuBuffer)>| {
        let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
            crate::arch::materialize_active_moe_trio(
                dev,
                &ffn.gate_exps,
                &ffn.up_exps,
                &ffn.down_exps,
                &scratch.q4_moe_top_idx,
                batch * k_used,
            )
            .expect("materialize active MoE trio");
        let gate_exps = &*gate_staged;
        let up_exps = &*up_staged;
        let down_exps = &*down_staged;
        let s1_top_idx = &*s1_top_idx;
        let s2_top_idx = &*s2_top_idx;
        let eff_n_exp = gate_exps.n_experts();
        match (gate_exps, up_exps, down_exps) {
            (
                PackedMoeProj::Q8_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    qs_row_stride_u32: gu_qstride,
                    scales_per_row_u32: gu_sstride,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: dn_qstride,
                    scales_per_row_u32: dn_sstride,
                    ..
                },
            ) if dev.supports_f16 && h.is_multiple_of(32) && d_ff.is_multiple_of(32) => {
                let moe_g_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
                let moe_u_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
                let moe_d_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
                let moe_g_lora = lora_pair_single(lora, &moe_g_name);
                let moe_u_lora = lora_pair_single(lora, &moe_u_name);
                let moe_d_lora = lora_pair_single(lora, &moe_d_name);

                if !same_idx || moe_g_lora.is_some() || moe_u_lora.is_some() {
                    moe::moe_stage1_split_q8_0_soa_f32(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.q4_cur,
                        s1_top_idx,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *gu_qstride,
                        *gu_sstride,
                    );
                    if let Some((ad, gp)) = moe_g_lora {
                        gp.apply_moe_topk(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            batch,
                            k_used,
                            ad.user_scale,
                            false,
                            false,
                        );
                    }
                    if let Some((ad, up)) = moe_u_lora {
                        up.apply_moe_topk(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            batch,
                            k_used,
                            ad.user_scale,
                            false,
                            false,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        &scratch.q4_moe_act,
                        batch * k_used * d_ff,
                    );
                    moe::moe_stage2_q8_0_soa_f32(
                        dev,
                        d_qs,
                        d_sc,
                        &scratch.q4_moe_act,
                        s2_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *dn_qstride,
                        *dn_sstride,
                    );
                    if let Some((ad, dp)) = moe_d_lora {
                        dp.apply_moe_topk(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_block_out,
                            batch,
                            k_used,
                            ad.user_scale,
                            true,
                            true,
                        );
                    }
                    if let Some((sh_out, sh_gate)) = shared_opt {
                        moe::add_sigmoid_gated_inplace(
                            dev,
                            &scratch.q4_block_out,
                            sh_out,
                            sh_gate,
                            batch,
                            h,
                        );
                    }
                } else {
                    if !cur_already_q8_1
                        || (batch > 1 && batch <= dev.profile.dense_gemv_max_batch.min(8))
                    {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.q4_cur,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                            h,
                        );
                    }
                    if batch == 1 || (batch <= 16 && (eff_n_exp > 512 || moe_d_lora.is_some())) {
                        moe::moe_forward_q8_0_direct(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                        if let Some((ad, dp)) = moe_d_lora {
                            lora::dequantize_q8_1_slots_to_f32(
                                dev,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.q4_moe_act,
                                None,
                                batch * k_used,
                                d_ff,
                            );
                            dp.apply_moe_topk(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_block_out,
                                batch,
                                k_used,
                                ad.user_scale,
                                true,
                                true,
                            );
                        }
                    } else if batch <= 16 {
                        moe::moe_forward_q8_0_grouped_no_wmma(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_expert_offsets,
                            &scratch.q4_moe_sorted_tok,
                            &scratch.q4_moe_sorted_w,
                            &scratch.q4_moe_slot_to_sorted,
                            &scratch.q4_moe_grouped_x_qs,
                            &scratch.q4_moe_grouped_x_sc,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_grouped_out,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                    } else {
                        moe::moe_forward_q8_0_grouped(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_expert_offsets,
                            &scratch.q4_moe_sorted_tok,
                            &scratch.q4_moe_sorted_w,
                            &scratch.q4_moe_slot_to_sorted,
                            &scratch.q4_moe_grouped_x_qs,
                            &scratch.q4_moe_grouped_x_sc,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_grouped_out,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                        if let Some((ad, dp)) = moe_d_lora {
                            lora::dequantize_q8_1_slots_to_f32(
                                dev,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.q4_moe_act,
                                Some(&scratch.q4_moe_slot_to_sorted),
                                batch * k_used,
                                d_ff,
                            );
                            dp.apply_moe_topk(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_block_out,
                                batch,
                                k_used,
                                ad.user_scale,
                                true,
                                true,
                            );
                        }
                    }
                }
            }
            (
                PackedMoeProj::F32 { buf: g_buf, .. },
                PackedMoeProj::F32 { buf: u_buf, .. },
                PackedMoeProj::F32 { buf: d_buf, .. },
            ) => {
                moe::moe_forward_f32_packed(
                    dev,
                    g_buf,
                    u_buf,
                    d_buf,
                    &scratch.q4_cur,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.gate,
                    shared_opt,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            }
            _ => {
                let mut fused_shared_add = false;
                let b1_dp4a_ok = batch == 1
                    && same_idx
                    && dev.supports_native_dp4a
                    && dev.supports_f16
                    && dev.plane_size_min >= 16
                    && h.is_multiple_of(32)
                    && d_ff.is_multiple_of(32)
                    && scratch.q4_cur.len.is_multiple_of(4)
                    && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                    && scratch.q4_moe_grouped_out.len >= h / 32
                    && scratch.x_q8_sums.len >= h / 32
                    && scratch.q4_moe_act_qs.len >= (k_used * d_ff / 4).next_multiple_of(4)
                    && scratch.q4_moe_act_sc.len >= k_used * d_ff / 32
                    && scratch.moe_act_q8_sums.len >= k_used * d_ff / 32;
                let ensure_b1_fwht = |ready: bool| {
                    if !ready {
                        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            h,
                        );
                    }
                };
                if b1_dp4a_ok
                    && let (
                        PackedMoeProj::UProg24 {
                            plane_hi: g_hi,
                            plane_lo: g_lo,
                            scales: g_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: u_hi,
                            plane_lo: u_lo,
                            scales: u_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: d_hi,
                            plane_lo: d_lo,
                            scales: d_sc,
                            ..
                        },
                    ) = (&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps)
                    && g_hi.len.is_multiple_of(2)
                    && g_lo.len.is_multiple_of(2)
                    && u_hi.len.is_multiple_of(2)
                    && u_lo.len.is_multiple_of(2)
                    && d_hi.len.is_multiple_of(2)
                    && d_lo.len.is_multiple_of(2)
                {
                    ensure_b1_fwht(cur_fwht_q8_1_ready);
                    if draft_mode
                        && scratch.q4_moe_act.len >= (k_used * d_ff / 4).next_multiple_of(4)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff / 32
                    {
                        moe::moe_forward_uprog24_draft_q8_1(
                            dev,
                            g_hi,
                            g_sc,
                            u_hi,
                            u_sc,
                            d_hi,
                            d_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_act_rot,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.q4_block_out,
                            h,
                            d_ff,
                            k_used,
                            false,
                            1.0,
                            0.0,
                        );
                    } else {
                        moe::moe_forward_uprog24_q8_1_blocksum(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            d_hi,
                            d_lo,
                            d_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.moe_act_q8_sums,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.q4_block_out,
                            1,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        );
                    }
                    fused_shared_add = true;
                } else {
                    let needs_x_rot =
                        gate_exps.expects_fwht_input() || up_exps.expects_fwht_input();
                    let x_rot_tmp;
                    let x_rot = if needs_x_rot {
                        let buf = if scratch.partial_scratch.len >= batch * h {
                            &scratch.partial_scratch
                        } else {
                            x_rot_tmp = dev.empty_f32(batch * h);
                            &x_rot_tmp
                        };
                        uma_quant_kernels::fwht_rows_block32(dev, &scratch.q4_cur, buf, batch * h);
                        Some(buf)
                    } else {
                        None
                    };
                    if same_idx
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                    {
                        moe::moe_forward_uprog24_ex(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            d_hi,
                            d_lo,
                            d_sc,
                            x_rot.expect("uprog24 requires FWHT input"),
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_act_rot,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            false,
                            1.0,
                            0.0,
                            false,
                        );
                    } else if b1_dp4a_ok
                        && dev.has_fixed_plane_dim(32)
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && g_hi.len.is_multiple_of(2)
                        && g_lo.len.is_multiple_of(2)
                        && u_hi.len.is_multiple_of(2)
                        && u_lo.len.is_multiple_of(2)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff
                    {
                        ensure_b1_fwht(cur_fwht_q8_1_ready);
                        moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            s1_top_idx,
                            &scratch.q4_moe_act_rot,
                            1,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        );
                        moe::moe_stage2_u3_sliced_splitk(
                            dev,
                            d_b2,
                            d_b1,
                            d_sc,
                            &scratch.q4_moe_act_rot,
                            s2_top_idx,
                            &scratch.q4_moe_top_w,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.partial_scratch,
                            &scratch.q4_block_out,
                            1,
                            h,
                            d_ff,
                            k_used,
                            0,
                        );
                        fused_shared_add = true;
                    } else if b1_dp4a_ok
                        && dev.has_fixed_plane_dim(32)
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && g_hi.len.is_multiple_of(2)
                        && g_lo.len.is_multiple_of(2)
                        && u_hi.len.is_multiple_of(2)
                        && u_lo.len.is_multiple_of(2)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff
                    {
                        ensure_b1_fwht(cur_fwht_q8_1_ready);
                        moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            s1_top_idx,
                            &scratch.q4_moe_act_rot,
                            1,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        );
                        moe::moe_stage2_u2_i8_splitk(
                            dev,
                            d_b2,
                            d_sc,
                            &scratch.q4_moe_act_rot,
                            s2_top_idx,
                            &scratch.q4_moe_top_w,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.partial_scratch,
                            &scratch.q4_block_out,
                            1,
                            h,
                            d_ff,
                            k_used,
                            0,
                        );
                        fused_shared_add = true;
                    } else if same_idx
                        && let (
                            PackedMoeProj::U3Sliced {
                                plane_b2: g_b2,
                                plane_b1: g_b1,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: u_b2,
                                plane_b1: u_b1,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_u3_sliced_grouped_wmma(
                            dev,
                            g_b2,
                            g_b1,
                            g_sc,
                            u_b2,
                            u_b1,
                            u_sc,
                            d_b2,
                            d_b1,
                            d_sc,
                            x_rot.expect("u3_sliced requires FWHT input"),
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && let (
                            PackedMoeProj::U2I8 {
                                plane_b2: g_b2,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: u_b2,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_u2_i8_grouped_wmma(
                            dev,
                            g_b2,
                            g_sc,
                            u_b2,
                            u_sc,
                            d_b2,
                            d_sc,
                            x_rot.expect("u2_i8 requires FWHT input"),
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && let (
                            PackedMoeProj::Q8_0SoA {
                                qs: g_qs,
                                scales: g_sc,
                                qs_row_stride_u32: gu_qs_str,
                                scales_per_row_u32: gu_sc_str,
                                ..
                            },
                            PackedMoeProj::Q8_0SoA {
                                qs: u_qs,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::Q8_0SoA {
                                qs: d_qs,
                                scales: d_sc,
                                qs_row_stride_u32: dn_qs_str,
                                scales_per_row_u32: dn_sc_str,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_q8_0_soa_grouped_wmma(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.q4_cur,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            *gu_qs_str,
                            *gu_sc_str,
                            *dn_qs_str,
                            *dn_sc_str,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && batch >= 8
                        && eff_n_exp <= 512
                        && let (
                            PackedMoeProj::GgmlRaw {
                                raw_u32: g_raw,
                                dtype: g_dt,
                                ..
                            },
                            PackedMoeProj::GgmlRaw {
                                raw_u32: u_raw,
                                dtype: u_dt,
                                ..
                            },
                            PackedMoeProj::GgmlRaw {
                                raw_u32: d_raw,
                                dtype: d_dt,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && h.is_multiple_of(g_dt.block_size())
                        && h.is_multiple_of(u_dt.block_size())
                        && d_ff.is_multiple_of(d_dt.block_size())
                        && scratch.q4_moe_expert_offsets.len > eff_n_exp
                        && scratch.q4_moe_sorted_tok.len >= batch * k_used
                        && scratch.q4_moe_sorted_w.len >= batch * k_used
                        && scratch.q4_moe_slot_to_sorted.len >= batch * k_used
                        && scratch.q4_moe_act.len >= batch * k_used * d_ff
                        && scratch.q4_moe_grouped_out.len >= batch * k_used * h
                    {
                        moe::moe_forward_ggml_raw_grouped(
                            dev,
                            g_raw,
                            *g_dt,
                            u_raw,
                            *u_dt,
                            d_raw,
                            *d_dt,
                            &scratch.q4_cur,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_expert_offsets,
                            &scratch.q4_moe_sorted_tok,
                            &scratch.q4_moe_sorted_w,
                            &scratch.q4_moe_slot_to_sorted,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_grouped_out,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                        );
                        fused_shared_add = shared_opt.is_some();
                    } else {
                        let down_needs_fwht = down_exps.expects_fwht_input();
                        let n_slots_cur = batch * k_used;
                        let max_tiles_cur = (n_slots_cur / 16 + 512).min(n_slots_cur).max(1);
                        let tiles_opt_cur =
                            if same_idx && scratch.mm_moe_tile_meta.len >= max_tiles_cur * 34 {
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
                            } else {
                                None
                            };
                        let can_share_tiles = same_idx
                            && batch >= moe::moe_wmma_min_batch()
                            && dev.supports_cmma_f16_f32
                            && dev.profile.plane_dim == 32
                            && tiles_opt_cur.is_some();
                        if can_share_tiles && let Some((tm, tc)) = tiles_opt_cur {
                            moe::moe_build_tiles16_gpu(
                                dev,
                                s1_top_idx,
                                tm,
                                tc,
                                n_slots_cur,
                                k_used,
                            );
                        }
                        let mut s1_fused_fwht = false;
                        match (gate_exps, up_exps) {
                            (
                                PackedMoeProj::UProg24 {
                                    plane_hi: g_hi,
                                    plane_lo: g_lo,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::UProg24 {
                                    plane_hi: u_hi,
                                    plane_lo: u_lo,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                if can_share_tiles {
                                    moe::moe_stage1_uprog24_with_tiles(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        x_rot.expect("uprog24 requires FWHT input"),
                                        s1_top_idx,
                                        tiles_opt_cur,
                                        true,
                                        if down_needs_fwht {
                                            &scratch.q4_moe_act_rot
                                        } else {
                                            &scratch.q4_moe_act
                                        },
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        0,
                                        1.0,
                                        0.0,
                                        false,
                                        down_needs_fwht,
                                    );
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    moe::moe_stage1_uprog24(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        x_rot.expect("uprog24 requires FWHT input"),
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        false,
                                        1.0,
                                        0.0,
                                    );
                                }
                            }
                            (
                                PackedMoeProj::U3Sliced {
                                    plane_b2: g_b2,
                                    plane_b1: g_b1,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U3Sliced {
                                    plane_b2: u_b2,
                                    plane_b1: u_b1,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let fuse_rot = (batch == 1 && down_needs_fwht)
                                    .then_some(&scratch.q4_moe_act_rot);
                                moe::moe_stage1_u3_sliced_act(
                                    dev,
                                    g_b2,
                                    g_b1,
                                    g_sc,
                                    u_b2,
                                    u_b1,
                                    u_sc,
                                    x_rot.expect("u3_sliced requires FWHT input"),
                                    s1_top_idx,
                                    &scratch.q4_moe_act,
                                    fuse_rot,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    1.0,
                                    0.0,
                                    0,
                                );
                                s1_fused_fwht = fuse_rot.is_some();
                            }
                            (
                                PackedMoeProj::U2I8 {
                                    plane_b2: g_b2,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U2I8 {
                                    plane_b2: u_b2,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let fuse_rot = (batch == 1 && down_needs_fwht)
                                    .then_some(&scratch.q4_moe_act_rot);
                                moe::moe_stage1_u2_i8_act(
                                    dev,
                                    g_b2,
                                    g_sc,
                                    u_b2,
                                    u_sc,
                                    x_rot.expect("u2_i8 requires FWHT input"),
                                    s1_top_idx,
                                    &scratch.q4_moe_act,
                                    fuse_rot,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    1.0,
                                    0.0,
                                    0,
                                );
                                s1_fused_fwht = fuse_rot.is_some();
                            }
                            (
                                PackedMoeProj::Q8_0SoA {
                                    qs: g_qs,
                                    scales: g_sc,
                                    qs_row_stride_u32,
                                    scales_per_row_u32,
                                    ..
                                },
                                PackedMoeProj::Q8_0SoA {
                                    qs: u_qs,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let did_wmma = moe::moe_stage1_q8_0_soa_grouped_wmma(
                                    dev,
                                    g_qs,
                                    g_sc,
                                    u_qs,
                                    u_sc,
                                    &scratch.q4_cur,
                                    s1_top_idx,
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    if down_needs_fwht {
                                        &scratch.q4_moe_act_rot
                                    } else {
                                        &scratch.q4_moe_act
                                    },
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    *qs_row_stride_u32,
                                    *scales_per_row_u32,
                                    1.0,
                                    0.0,
                                    0,
                                    down_needs_fwht,
                                );
                                if did_wmma {
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    moe::moe_stage1_q8_0_soa_f32(
                                        dev,
                                        g_qs,
                                        g_sc,
                                        u_qs,
                                        u_sc,
                                        &scratch.q4_cur,
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        *qs_row_stride_u32,
                                        *scales_per_row_u32,
                                    );
                                }
                            }
                            (
                                PackedMoeProj::GgmlRaw {
                                    raw_u32: g_raw,
                                    dtype: g_dt,
                                    ..
                                },
                                PackedMoeProj::GgmlRaw {
                                    raw_u32: u_raw,
                                    dtype: u_dt,
                                    ..
                                },
                            ) => {
                                moe::moe_stage1_ggml_raw(
                                    dev,
                                    g_raw,
                                    *g_dt,
                                    u_raw,
                                    *u_dt,
                                    &scratch.q4_cur,
                                    s1_top_idx,
                                    &scratch.q4_moe_act,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                );
                            }
                            _ => panic!("mismatched or unsupported gate/up PackedMoeProj in Qwen4"),
                        }

                        if down_needs_fwht && !s1_fused_fwht {
                            uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_act_rot,
                                batch * k_used * d_ff,
                            );
                        }
                        let s2_act = if down_needs_fwht {
                            &scratch.q4_moe_act_rot
                        } else {
                            &scratch.q4_moe_act
                        };
                        match down_exps {
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            } => {
                                if can_share_tiles {
                                    moe::moe_stage2_uprog24_with_tiles(
                                        dev,
                                        d_hi,
                                        d_lo,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        None,
                                        Some(&scratch.q4_moe_grouped_out),
                                        tiles_opt_cur,
                                        true,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        false,
                                    );
                                } else {
                                    moe::moe_stage2_uprog24(
                                        dev,
                                        d_hi,
                                        d_lo,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        None,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                    );
                                }
                            }
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            } => {
                                moe::moe_stage2_u3_sliced_splitk(
                                    dev,
                                    d_b2,
                                    d_b1,
                                    d_sc,
                                    s2_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    if batch == 1 {
                                        shared_opt.map(|(s, _)| s)
                                    } else {
                                        None
                                    },
                                    if batch == 1 {
                                        shared_opt.map(|(_, g)| g)
                                    } else {
                                        None
                                    },
                                    &scratch.partial_scratch,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    0,
                                );
                                if batch == 1 && shared_opt.is_some() {
                                    fused_shared_add = true;
                                }
                            }
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            } => {
                                moe::moe_stage2_u2_i8_splitk(
                                    dev,
                                    d_b2,
                                    d_sc,
                                    s2_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    if batch == 1 {
                                        shared_opt.map(|(s, _)| s)
                                    } else {
                                        None
                                    },
                                    if batch == 1 {
                                        shared_opt.map(|(_, g)| g)
                                    } else {
                                        None
                                    },
                                    &scratch.partial_scratch,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    0,
                                );
                                if batch == 1 && shared_opt.is_some() {
                                    fused_shared_add = true;
                                }
                            }
                            PackedMoeProj::Q8_0SoA {
                                qs: d_qs,
                                scales: d_sc,
                                qs_row_stride_u32,
                                scales_per_row_u32,
                                ..
                            } => {
                                if !moe::moe_stage2_q8_0_soa_grouped_wmma(
                                    dev,
                                    d_qs,
                                    d_sc,
                                    &scratch.q4_moe_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    None,
                                    Some(&scratch.q4_moe_grouped_out),
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    *qs_row_stride_u32,
                                    *scales_per_row_u32,
                                ) {
                                    moe::moe_stage2_q8_0_soa_f32(
                                        dev,
                                        d_qs,
                                        d_sc,
                                        &scratch.q4_moe_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        *qs_row_stride_u32,
                                        *scales_per_row_u32,
                                    );
                                }
                            }
                            PackedMoeProj::GgmlRaw {
                                raw_u32: d_raw,
                                dtype: d_dt,
                                ..
                            } => {
                                let use_split = batch <= 4
                                    && k_used >= 8
                                    && scratch.mm_moe_slot_out.len >= batch * k_used * h;
                                moe::moe_stage2_ggml_raw_with_scratch(
                                    dev,
                                    d_raw,
                                    *d_dt,
                                    &scratch.q4_moe_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    &scratch.q4_block_out,
                                    use_split.then_some(&scratch.mm_moe_slot_out),
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                );
                            }
                            _ => panic!("unsupported down_exps PackedMoeProj in Qwen4"),
                        }
                    }
                }
                if !fused_shared_add && let Some((sh_out, sh_gate)) = shared_opt {
                    moe::add_sigmoid_gated_inplace(
                        dev,
                        &scratch.q4_block_out,
                        sh_out,
                        sh_gate,
                        batch,
                        h,
                    );
                }
            }
        }
    };

    if let Some((n, sh, sh_w, x_host)) = concurrent_sh {
        let sh_res = std::thread::scope(|s| {
            let handle = s.spawn(|| {
                crate::npu_bridge::run_shared_expert_host(
                    n, &x_host, &sh.gate, &sh.up, &sh.down, &sh_w, batch, false,
                )
            });
            run_routed_moe(None);
            let _ = dev.sync();
            handle.join().ok().flatten()
        });
        if let Some(sh_host) = sh_res {
            let tmp_sh = dev.create_f32(&sh_host);
            copy_slice(dev, &tmp_sh, &scratch.q4_moe_sh_out, 0, 0, sh_host.len());
            if ffn.router_has_shared_gate || sh.gate_inp.is_some() {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    &scratch.q4_moe_sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        } else {
            if let Some((sh_out, sh_gate)) = run_sync_shared_expert(None) {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    sh_out,
                    sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        }
    } else {
        run_routed_moe(shared_opt);
        // If shared expert had no gate_inp (rare legacy test), add un-gated shared_out.
        if let Some(sh) = &ffn.shared
            && !ffn.router_has_shared_gate
            && sh.gate_inp.is_none()
        {
            add_inplace(
                dev,
                &scratch.q4_block_out,
                &scratch.q4_moe_sh_out,
                batch * h,
            );
        }
    }

    if let (Some(prof), Some(t0)) = (profile, t_ex) {
        let _ = dev.sync();
        prof.moe_experts_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
}

/// Zero-allocation Qwen 4 GPU forward writing final logits directly into `scratch.logits`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        profile,
        None,
        None,
        None,
        None,
        false,
        dist,
        None,
    )
}

/// Zero-VRAM `2.25 bpw` + reduced-topK self-draft Qwen 4 forward for speculative decoding.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_draft_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        None,
        None,
        None,
        None,
        None,
        true,
        None,
        None,
    )
}

/// Zero-allocation Qwen 4 GPU forward with optional runtime LoRA adapter(s).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_with_lora_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, lora,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, lora,
        dist, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        profile,
        None,
        lora,
        None,
        None,
        false,
        dist,
        npu,
    )
}

/// Multi-slot batched Qwen 4 decode step (`1..=MAX_SPEC_VERIFY_K` independent sequences),
/// writing per-slot logits into `scratch.logits` (`batch == 1`) or `scratch.verify_logits` (`batch > 1`)
/// and advancing each `seqs[b]`. Supports `None`, `Single`, and `BatchBgmv` LoRA contexts.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_logits_with_lora(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seqs, scratch, lora, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    if batch != seqs.len() || !(1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&batch) {
        return Err(crate::config::ModelError::Unsupported(format!(
            "qwen4 batched decode requires matching batch in 1..={}, got tokens={batch} seqs={}",
            crate::scratch::MAX_SPEC_VERIFY_K,
            seqs.len()
        )));
    }
    let mut positions = Vec::with_capacity(batch);
    let mut seq_lens = Vec::with_capacity(batch);
    let mut max_blocks = 1usize;
    for s in seqs.iter_mut() {
        kv.ensure_capacity(dev, s, s.seq_len + 1)?;
        positions.push(s.seq_len as u32);
        seq_lens.push((s.seq_len + 1) as u32);
        max_blocks = max_blocks.max(s.block_table.len());
    }
    let mut flat_tables = vec![0u32; batch * max_blocks];
    for (b, s) in seqs.iter().enumerate() {
        let len = s.block_table.len();
        flat_tables[b * max_blocks..b * max_blocks + len].copy_from_slice(&s.block_table);
    }
    let g_bt = dev.create_u32(&flat_tables);
    let g_pos = dev.create_u32(&positions);
    let g_lens = dev.create_u32(&seq_lens);
    let binfo = BatchedSeqs {
        block_tables: &g_bt,
        positions: &g_pos,
        seq_lens: &g_lens,
        max_blocks,
    };
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        seqs,
        0,
        scratch,
        batch,
        None,
        None,
        lora,
        Some(binfo),
        None,
        false,
        dist,
        None,
    )
}

/// Multi-slot batched greedy Qwen 4 decode step (`1..=MAX_SPEC_VERIFY_K`), returning argmax next-token IDs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_with_lora(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<Vec<u32>> {
    let batch = tokens.len();
    gpu_forward_qwen4_decode_batch_logits_with_lora(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seqs, scratch, lora,
    )?;
    let logits_buf = if batch == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        batch,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..batch].to_vec())
}

/// Multi-position verified Qwen 4 GPU forward writing last `verify_k` logits into `scratch.verify_logits`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
) -> Result<()> {
    gpu_forward_qwen4_verify_last_k_into_scratch_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, verify_k, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, verify_k,
        dist, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        verify_k,
        None,
        None,
        None,
        None,
        None,
        false,
        dist,
        npu,
    )
}

/// Zero-allocation Qwen 4 verification forward: runs `tokens` (`1..=MAX_SPEC_VERIFY_K`),
/// computes logits + greedy argmax for every token in `tokens`, and preserves each token's
/// final pre-head HC stream in `scratch.residual[i * hc_dim..(i + 1) * hc_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<u32>> {
    gpu_forward_qwen4_verify_last_k_with_ckpts(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, None,
    )
}

/// Qwen 4 verification forward with optional per-step GPU D2D recurrent checkpoints (`verify_ckpts`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_with_ckpts(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_ckpts: Option<&mut [dubu_kv::RecurrentStateSnapshot]>,
) -> Result<Vec<u32>> {
    gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        verify_ckpts,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_ckpts: Option<&mut [dubu_kv::RecurrentStateSnapshot]>,
    dist: Option<&DistContext>,
) -> Result<Vec<u32>> {
    let k = tokens.len();
    assert!(
        (1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&k),
        "qwen4 verify_last_k batch {k} exceeds MAX_SPEC_VERIFY_K"
    );
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        k,
        None,
        None,
        None,
        None,
        verify_ckpts,
        false,
        dist,
        None,
    )?;
    if let Some(d) = dist
        && d.is_pp()
    {
        let last_rank = d.world_size() - 1;
        let mut flat = vec![0u32; k];
        if d.rank() == last_rank {
            let logits_buf = if k == 1 {
                &scratch.logits
            } else {
                &scratch.verify_logits
            };
            sampling::argmax_f32_batch_with_scratch(
                dev,
                logits_buf,
                &scratch.argmax_stage1_vals,
                &scratch.argmax_stage1_idxs,
                &scratch.batch_argmax_out,
                k,
                cfg.vocab_size,
            );
            let ids = dev.read_u32(&scratch.batch_argmax_out)?;
            flat.copy_from_slice(&ids[..k]);
        }
        d.comm
            .broadcast_bytes(last_rank, bytemuck::cast_slice_mut(&mut flat))
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        return Ok(flat);
    }
    let logits_buf = if k == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        k,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..k].to_vec())
}

/// Copy Qwen 4 pre-head HC stream for token `tok_idx` (`scratch.residual[tok_idx * hc_dim..]`)
/// into `scratch.q4_mtp_prev_hc` entirely on GPU.
pub fn copy_qwen4_hc_stream_to_mtp(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    scratch: &ExecutionScratch,
    tok_idx: usize,
) {
    let hc_dim = cfg.frontier.qwen4.hc_mult.max(1) * cfg.hidden_size;
    copy_slice(
        dev,
        &scratch.residual,
        &scratch.q4_mtp_prev_hc,
        tok_idx * hc_dim,
        0,
        hc_dim,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_qwen4_scoped_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, scoped, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_scoped_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, scoped, dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped_dist_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        None,
        Some(scoped),
        None,
        None,
        None,
        false,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_qwen4_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    batched: Option<BatchedSeqs<'_>>,
    mut verify_ckpts: Option<&mut [dubu_kv::RecurrentStateSnapshot]>,
    draft_mode: bool,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let pp_dist = dist.filter(|d| d.is_pp());
    let pp_rank = pp_dist.map_or(0, DistContext::rank);
    let pp_ws = pp_dist.map_or(1, DistContext::world_size);
    const PP_TAG_QWEN4: u64 = 0x5134_0001;
    let batch = tokens.len();
    let is_batched = batched.is_some();
    let verify_k = verify_k.clamp(1, batch);
    let h = cfg.hidden_size;
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;
    let launches_before = dev.launch_count();
    let t_total = Instant::now();
    if is_batched {
        for s in seqs.iter_mut() {
            kv.ensure_capacity(dev, s, s.seq_len + 1)?;
        }
    } else {
        kv.ensure_capacity(dev, seqs[0], start_pos + batch)?;
    }

    let mut owned_prof =
        if profile.is_none() && scoped.as_ref().is_some_and(|s| s.opts.sync_profile) {
            Some(Qwen4DecodeProfile::default())
        } else {
            None
        };
    let mut profile: Option<&mut Qwen4DecodeProfile> = match profile.take() {
        Some(p) => Some(p),
        None => owned_prof.as_mut(),
    };

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // Start async SSD/host PLE lookup before GPU token_embd + hc_expand_init so I/O overlaps.
    let mut ple_prefetch = if let Some(ple_tbl) = &weights.per_layer_tok_embd {
        let any_ple_layer = weights.layers.iter().enumerate().any(|(il, l)| {
            l.ple.is_some() && scoped.as_ref().is_none_or(|s| s.should_run_layer(il))
        });
        if any_ple_layer {
            let pad_tok = q4.ple_pad_token();
            let idx = if is_batched {
                let mut all = Vec::with_capacity(batch * q4.ple_n_heads);
                for (b, s) in seqs.iter().enumerate() {
                    let prev = s.token_history.len();
                    let sl = s.seq_len.min(prev);
                    let one = compute_ngram_hash_indices(
                        &s.token_history[..sl],
                        &tokens[b..b + 1],
                        None,
                        q4.ple_ngram_size,
                        q4.ple_n_heads,
                        q4.ple_heads_per_ngram,
                        &q4.ple_multipliers,
                        &q4.ple_vocab_sizes,
                        &q4.ple_offsets,
                        pad_tok,
                    );
                    all.extend_from_slice(&one);
                }
                all
            } else {
                let prev_len = seqs[0].token_history.len();
                let hist_slice = if start_pos <= prev_len {
                    &seqs[0].token_history[..start_pos]
                } else {
                    &seqs[0].token_history[..]
                };
                compute_ngram_hash_indices(
                    hist_slice,
                    tokens,
                    None,
                    q4.ple_ngram_size,
                    q4.ple_n_heads,
                    q4.ple_heads_per_ngram,
                    &q4.ple_multipliers,
                    &q4.ple_vocab_sizes,
                    &q4.ple_offsets,
                    pad_tok,
                )
            };
            Some(ple_tbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale))
        } else {
            None
        }
    } else {
        None
    };

    if run_embed {
        if profile.is_some() {
            let _ = dev.sync();
        }
        let t_emb = profile.as_ref().map(|_| Instant::now());
        if let Some(d) = pp_dist
            && pp_rank > 0
        {
            let res_buf = scratch.residual.clone();
            crate::arch::dist_pp_recv_residual(
                dev,
                &*d.comm,
                pp_rank - 1,
                PP_TAG_QWEN4,
                &res_buf,
                scratch,
                batch * hc_dim,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.x);
            hyperconn::hc_expand_init(dev, &scratch.x, &scratch.residual, batch, hc, h);
            if let Some(sc) = scoped.as_mut() {
                let row_bytes = token_embd.gpu_bytes() / (token_embd.rows().max(1) as u64);
                sc.profile.active_bytes += row_bytes * (batch as u64);
            }
        }
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_emb) {
            let _ = dev.sync();
            prof.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let mut ple_emb_gpu: Option<GpuBuffer> = None;

    let layer_has_ple = |idx: usize| -> bool {
        idx.checked_sub(weights.layer_offset).is_some_and(|local| {
            local < weights.layers.len() && weights.layers[local].ple.is_some()
        }) && weights.per_layer_tok_embd.is_some()
    };

    let mut xn_ready = false;
    let mut xn_fwht_q8_ready = false;
    if batch == 1 && !is_batched {
        seqs[0].sync_gpu_graph_gen(scratch.byte_len());
    }

    for (local_il, layer) in weights.layers.iter().enumerate() {
        let il = weights.layer_offset + local_il;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(il)
        {
            xn_ready = false;
            xn_fwht_q8_ready = false;
            continue;
        }
        if layer.ple.is_some()
            && ple_emb_gpu.is_none()
            && let Some(pf) = ple_prefetch.take()
        {
            let t_pf = profile.as_ref().map(|_| Instant::now());
            let gathered = pf.wait()?;
            ple_emb_gpu = Some(dev.create_f32(&gathered));
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_pf) {
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        let layer_prof_before = profile.as_deref().cloned();
        let layer_launches_before = dev.launch_count();
        let layer_t0 = Instant::now();
        if let (Some(ple), Some(pemb)) = (&layer.ple, &ple_emb_gpu) {
            let t_ple = profile.as_ref().map(|_| Instant::now());
            ple.key.linear_with_q8_1_blocksum(
                dev,
                pemb,
                &scratch.q4_ple_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            ple.value.linear_with_q8_1_blocksum(
                dev,
                pemb,
                &scratch.q4_ple_v,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            hyperconn::qwen4_ple_gated_norm_conv_in(
                dev,
                &scratch.q4_ple_k,
                &scratch.residual,
                &scratch.q4_ple_v,
                &ple.norm_key,
                &ple.norm_query,
                &ple.norm_conv,
                &scratch.q4_hc_gate,
                &scratch.q4_ple_conv,
                batch,
                hc,
                h,
                eps,
            );

            let hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
            let ple_slot = 10_000 + il;
            if is_batched {
                for (b, s) in seqs.iter_mut().enumerate() {
                    let cstate = s
                        .conv_states
                        .entry(ple_slot)
                        .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                    deltanet::ssm_conv1d_slot(
                        dev,
                        &scratch.q4_ple_conv,
                        cstate,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        b,
                        hc_dim,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                }
            } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                && batch > 1
            {
                let cstate = seqs[0]
                    .conv_states
                    .entry(ple_slot)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                for step in 0..batch {
                    deltanet::ssm_conv1d_slot(
                        dev,
                        &scratch.q4_ple_conv,
                        cstate,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        step,
                        hc_dim,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                    if step < ckpts.len() {
                        ckpts[step].copy_conv_entry(dev, ple_slot, cstate);
                    }
                }
            } else {
                let cstate = seqs[0]
                    .conv_states
                    .entry(ple_slot)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                deltanet::ssm_conv1d(
                    dev,
                    &scratch.q4_ple_conv,
                    cstate,
                    &ple.conv1d,
                    &scratch.q4_xn,
                    batch,
                    hc_dim,
                    q4.ple_conv_kernel,
                    q4.ple_ngram_size,
                    true,
                );
            }
            let attn_quant_xn = h.is_multiple_of(32)
                && (((1..=4).contains(&batch) && dev.supports_f16)
                    || (batch > dev.profile.dense_gemv_max_batch.min(8)
                        && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
            let attn_xn_fwht =
                attn_quant_xn && want_hc_xn_fwht_q8(dev, &layer.attn_hc, batch, hc, h, scratch);
            if attn_xn_fwht {
                hyperconn::qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &scratch.q4_hc_gate,
                    &scratch.q4_xn,
                    &layer.attn_hc.norm,
                    Some(&scratch.q4_xn),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    hc,
                    h,
                    eps,
                );
            } else {
                hyperconn::qwen4_hc_add2_and_grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &scratch.q4_hc_gate,
                    &scratch.q4_xn,
                    &layer.attn_hc.norm,
                    Some(&scratch.q4_xn),
                    if attn_quant_xn {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if attn_quant_xn {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    batch,
                    hc,
                    h,
                    eps,
                );
            }
            xn_ready = true;
            xn_fwht_q8_ready = attn_xn_fwht;
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_ple) {
                let _ = dev.sync();
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let can_graph_gdn = batch == 1
            && !is_batched
            && layer.ple.is_none()
            && matches!(&layer.attn, Qwen4AttnWeights::Linear { .. })
            && dev.supports_graph_capture()
            && !seqs[0].gpu_graph_disabled
            && lora.is_none()
            && profile.is_none()
            && scoped.is_none()
            && verify_ckpts.is_none()
            && npu.is_none()
            && !draft_mode
            && !matches!(
                layer.ffn.gate_exps,
                crate::arch::PackedMoeProj::HostSpilled(_)
            )
            && !matches!(
                layer.ffn.up_exps,
                crate::arch::PackedMoeProj::HostSpilled(_)
            )
            && !matches!(
                layer.ffn.down_exps,
                crate::arch::PackedMoeProj::HostSpilled(_)
            );
        let mut run_q4_layer = |seqs: &mut [&mut SequenceKv],
                                scratch: &mut ExecutionScratch,
                                profile: &mut Option<&mut Qwen4DecodeProfile>,
                                verify_ckpts: &mut Option<
            &mut [dubu_kv::RecurrentStateSnapshot],
        >,
                                xn_r: &mut bool,
                                xn_f: &mut bool| {
            let mut xn_ready = *xn_r;
            let mut xn_fwht_q8_ready = *xn_f;
            // Attention HC mix (collapsed cur -> scratch.q4_cur + scratch.x_q8_{qs,scales})
            let t_hc1 = profile.as_ref().map(|_| Instant::now());
            let skip_attn_cur_f32 = matches!(
                &layer.attn,
                Qwen4AttnWeights::Linear {
                    qkv_gate: Some(WeightMatrix::Q8_0SoA { .. }),
                    qkv_gate_ba_fused: true,
                    ..
                } | Qwen4AttnWeights::Linear {
                    qkv_gate: Some(WeightMatrix::Q8_0SoA { .. }),
                    beta_alpha: Some(WeightMatrix::Q8_0SoA { .. }),
                    ..
                }
            ) && batch > dev.profile.dense_gemv_max_batch.min(8)
                && dev.supports_cmma_i8_i32
                && h.is_multiple_of(32);
            let attn_want_fwht = batch == 1
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && h.is_multiple_of(32)
                && match &layer.attn {
                    Qwen4AttnWeights::Linear {
                        qkv_gate: Some(m), ..
                    } => m.supports_fwht_q8_1_dp4a(dev),
                    Qwen4AttnWeights::Linear { wqkv: Some(m), .. } => {
                        m.supports_fwht_q8_1_dp4a(dev)
                    }
                    Qwen4AttnWeights::Qsa { wq, wk, wv, .. } => {
                        wq.supports_fwht_q8_1_dp4a(dev)
                            && wk.supports_fwht_q8_1_dp4a(dev)
                            && wv.supports_fwht_q8_1_dp4a(dev)
                    }
                    _ => false,
                };
            let attn_emit_plain_q8 = !(batch == 1
                && attn_want_fwht
                && match &layer.attn {
                    Qwen4AttnWeights::Linear {
                        qkv_gate: Some(m),
                        qkv_gate_ba_fused,
                        beta_alpha,
                        ..
                    } => {
                        !m.can_gemv_q8_0_b1()
                            && (*qkv_gate_ba_fused
                                || beta_alpha.as_ref().is_none_or(|b| !b.can_gemv_q8_0_b1()))
                    }
                    Qwen4AttnWeights::Qsa { wq, wk, wv, .. } => {
                        !wq.can_gemv_q8_0_b1() && !wk.can_gemv_q8_0_b1() && !wv.can_gemv_q8_0_b1()
                    }
                    _ => false,
                });
            let attn_cur_fwht_q8 = gpu_q4_hc_mix_into_inner(
                dev,
                &layer.attn_hc,
                batch,
                hc,
                h,
                eps,
                true,
                xn_ready,
                scratch,
                attn_emit_plain_q8,
                !skip_attn_cur_f32,
                attn_want_fwht,
                xn_fwht_q8_ready,
            );
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc1) {
                let _ = dev.sync();
                prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }

            match &layer.attn {
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    qkv_gate_ba_fused,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_beta,
                    ssm_alpha,
                    ssm_dt,
                    ssm_a,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                } => {
                    let t_dn = profile.as_ref().map(|_| Instant::now());
                    let dk = q4.ssm_d_k;
                    let dv = q4.ssm_d_v;
                    let nkh = q4.ssm_k_heads;
                    let nvh = q4.ssm_v_heads;
                    let k_dim = dk * nkh;
                    let v_dim = dv * nvh;
                    let conv_ch = 2 * k_dim + v_dim;
                    let reuse_cur_q8 = (attn_emit_plain_q8
                        && batch == 1
                        && dev.supports_f16
                        && h.is_multiple_of(32))
                        || batch > dev.profile.dense_gemv_max_batch.min(8);

                    let x_stride = if let Some(m) = qkv_gate {
                        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && m.can_gemv_q8_0_b1() {
                            m.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.q,
                            );
                        } else if attn_cur_fwht_q8
                            && batch == 1
                            && if draft_mode {
                                m.linear_prequantized_fwht_q8_1_draft(
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.q,
                                ) || m.linear_prequantized_fwht_q8_1_blocksum(
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.q,
                                )
                            } else {
                                m.linear_prequantized_fwht_q8_1_blocksum(
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.q,
                                )
                            }
                        {
                        } else if !(batch > 1
                            && npu.is_some_and(|n| {
                                batch >= n.config.effective_prefill_min_batch()
                                    && lora.is_none()
                                    && crate::npu_bridge::try_linear_npu(
                                        dev,
                                        n,
                                        m,
                                        &scratch.q4_cur,
                                        &scratch.q,
                                        batch,
                                        false,
                                    )
                            }))
                        {
                            if reuse_cur_q8 && !m.expects_fwht_input() {
                                m.linear_with_q8_1_reuse_x(
                                    dev,
                                    &scratch.q4_cur,
                                    &scratch.q,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    batch,
                                );
                            } else {
                                m.linear_with_q8_1_blocksum(
                                    dev,
                                    &scratch.q4_cur,
                                    &scratch.q,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    batch,
                                );
                            }
                        }
                        if *qkv_gate_ba_fused {
                            conv_ch + v_dim + 2 * nvh
                        } else {
                            conv_ch + v_dim
                        }
                    } else {
                        let mq = wqkv.as_ref().unwrap();
                        let mg = wqkv_gate.as_ref().unwrap();
                        for (mat, dst) in [(mq, &scratch.q), (mg, &scratch.q4_q_gate)] {
                            if reuse_cur_q8
                                && batch == 1
                                && dev.supports_f16
                                && mat.can_gemv_q8_0_b1()
                            {
                                mat.linear_prequantized_q8_1(
                                    dev,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    dst,
                                );
                            } else if attn_cur_fwht_q8
                                && batch == 1
                                && if draft_mode {
                                    mat.linear_prequantized_fwht_q8_1_draft(
                                        dev,
                                        &scratch.mm_moe_tile_meta,
                                        &scratch.q4_moe_grouped_out,
                                        dst,
                                    ) || mat.linear_prequantized_fwht_q8_1_blocksum(
                                        dev,
                                        &scratch.mm_moe_tile_meta,
                                        &scratch.q4_moe_grouped_out,
                                        &scratch.x_q8_sums,
                                        dst,
                                    )
                                } else {
                                    mat.linear_prequantized_fwht_q8_1_blocksum(
                                        dev,
                                        &scratch.mm_moe_tile_meta,
                                        &scratch.q4_moe_grouped_out,
                                        &scratch.x_q8_sums,
                                        dst,
                                    )
                                }
                            {
                            } else if !(batch > 1
                                && npu.is_some_and(|n| {
                                    batch >= n.config.effective_prefill_min_batch()
                                        && lora.is_none()
                                        && crate::npu_bridge::try_linear_npu(
                                            dev,
                                            n,
                                            mat,
                                            &scratch.q4_cur,
                                            dst,
                                            batch,
                                            false,
                                        )
                                }))
                            {
                                if reuse_cur_q8 && !mat.expects_fwht_input() {
                                    mat.linear_with_q8_1_reuse_x(
                                        dev,
                                        &scratch.q4_cur,
                                        dst,
                                        &scratch.partial_scratch,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        batch,
                                    );
                                } else {
                                    mat.linear_with_q8_1_blocksum(
                                        dev,
                                        &scratch.q4_cur,
                                        dst,
                                        &scratch.partial_scratch,
                                        &scratch.x_q8_qs_alt,
                                        &scratch.x_q8_scales_alt,
                                        &scratch.x_q8_sums_alt,
                                        batch,
                                    );
                                }
                            }
                        }
                        conv_ch
                    };

                    if *qkv_gate_ba_fused {
                        // Already projected into scratch.q[.. + conv_ch + v_dim .. conv_ch + v_dim + 2*nvh]
                    } else if let Some(mba) = beta_alpha {
                        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mba.can_gemv_q8_0_b1()
                        {
                            mba.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.q4_ba,
                            );
                        } else if reuse_cur_q8 {
                            mba.linear_with_q8_1_reuse_x(
                                dev,
                                &scratch.q4_cur,
                                &scratch.q4_ba,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                batch,
                            );
                        } else {
                            mba.linear(
                                dev,
                                &scratch.q4_cur,
                                &scratch.q4_ba,
                                &scratch.partial_scratch,
                                batch,
                            );
                        }
                        if lora.is_some() {
                            apply_lora_2d(
                                dev,
                                lora,
                                &format!("blk.{il}.ssm_beta_alpha.weight"),
                                &scratch.q4_cur,
                                &scratch.q4_ba,
                                &scratch.lora_h,
                                batch,
                                2 * nvh,
                            );
                        }
                    } else {
                        let mb = ssm_beta.as_ref().unwrap();
                        let ma = ssm_alpha.as_ref().unwrap();
                        mb.linear(
                            dev,
                            &scratch.q4_cur,
                            &scratch.k,
                            &scratch.partial_scratch,
                            batch,
                        );
                        ma.linear(
                            dev,
                            &scratch.q4_cur,
                            &scratch.v,
                            &scratch.partial_scratch,
                            batch,
                        );
                        deltanet::deltanet_gates(
                            dev,
                            &scratch.v,
                            &scratch.k,
                            ssm_dt,
                            ssm_a,
                            &scratch.q4_dn_beta,
                            &scratch.q4_dn_g,
                            batch,
                            nvh,
                        );
                    }

                    if lora.is_some() {
                        if qkv_gate.is_some() {
                            apply_lora_2d(
                                dev,
                                lora,
                                &format!("blk.{il}.attn_qkv_gate.weight"),
                                &scratch.q4_cur,
                                &scratch.q,
                                &scratch.lora_h,
                                batch,
                                x_stride,
                            );
                        } else {
                            apply_lora_2d(
                                dev,
                                lora,
                                &format!("blk.{il}.attn_qkv.weight"),
                                &scratch.q4_cur,
                                &scratch.q,
                                &scratch.lora_h,
                                batch,
                                conv_ch,
                            );
                            apply_lora_2d(
                                dev,
                                lora,
                                &format!("blk.{il}.attn_gate.weight"),
                                &scratch.q4_cur,
                                &scratch.q4_q_gate,
                                &scratch.lora_h,
                                batch,
                                v_dim,
                            );
                        }
                    }

                    let hist = q4.ssm_d_conv - 1;
                    let pdim = dev.profile.plane_dim as usize;
                    let use_split_l2norm =
                        dk <= 4 * pdim && dv <= 4 * pdim && dk <= 128 && dv <= 128;
                    if is_batched {
                        for (b, s) in seqs.iter_mut().enumerate() {
                            let cstate = s
                                .conv_states
                                .entry(il)
                                .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                            if use_split_l2norm {
                                deltanet::deltanet_conv1d_split_l2norm_slot(
                                    dev,
                                    &scratch.q,
                                    cstate,
                                    ssm_conv1d,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    b,
                                    x_stride,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q4.ssm_d_conv,
                                    eps,
                                );
                            } else {
                                deltanet::ssm_conv1d_slot(
                                    dev,
                                    &scratch.q,
                                    cstate,
                                    ssm_conv1d,
                                    &scratch.attn_out,
                                    b,
                                    x_stride,
                                    conv_ch,
                                    q4.ssm_d_conv,
                                    1,
                                    true,
                                );
                            }
                        }
                        if !use_split_l2norm {
                            split_deltanet_qkv(
                                dev,
                                &scratch.attn_out,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                batch,
                                k_dim,
                                v_dim,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_q,
                                batch * nkh,
                                dk,
                                eps,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_k,
                                batch * nkh,
                                dk,
                                eps,
                            );
                        }
                    } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                        && batch > 1
                    {
                        let cstate = seqs[0]
                            .conv_states
                            .entry(il)
                            .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                        for step in 0..batch {
                            if use_split_l2norm {
                                deltanet::deltanet_conv1d_split_l2norm_slot(
                                    dev,
                                    &scratch.q,
                                    cstate,
                                    ssm_conv1d,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    step,
                                    x_stride,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q4.ssm_d_conv,
                                    eps,
                                );
                            } else {
                                deltanet::ssm_conv1d_slot(
                                    dev,
                                    &scratch.q,
                                    cstate,
                                    ssm_conv1d,
                                    &scratch.attn_out,
                                    step,
                                    x_stride,
                                    conv_ch,
                                    q4.ssm_d_conv,
                                    1,
                                    true,
                                );
                            }
                            if step < ckpts.len() {
                                ckpts[step].copy_conv_entry(dev, il, cstate);
                            }
                        }
                        if !use_split_l2norm {
                            split_deltanet_qkv(
                                dev,
                                &scratch.attn_out,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                batch,
                                k_dim,
                                v_dim,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_q,
                                batch * nkh,
                                dk,
                                eps,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_k,
                                batch * nkh,
                                dk,
                                eps,
                            );
                        }
                    } else {
                        let cstate = seqs[0]
                            .conv_states
                            .entry(il)
                            .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                        if use_split_l2norm {
                            deltanet::deltanet_conv1d_split_l2norm(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                batch,
                                x_stride,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q4.ssm_d_conv,
                                eps,
                            );
                        } else {
                            deltanet::ssm_conv1d_strided(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.attn_out,
                                batch,
                                x_stride,
                                conv_ch,
                                q4.ssm_d_conv,
                                1,
                                true,
                            );
                            split_deltanet_qkv(
                                dev,
                                &scratch.attn_out,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                batch,
                                k_dim,
                                v_dim,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_q,
                                batch * nkh,
                                dk,
                                eps,
                            );
                            norm::l2_norm_rows(
                                dev,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_k,
                                batch * nkh,
                                dk,
                                eps,
                            );
                        }
                    }

                    let q_scale = 1.0 / (dk as f32).sqrt();
                    let (has_ba, ba_buf, ba_off, ba_str) = if *qkv_gate_ba_fused {
                        (true, &scratch.q, conv_ch + v_dim, x_stride)
                    } else if beta_alpha.is_some() {
                        (true, &scratch.q4_ba, 0, 2 * nvh)
                    } else {
                        (false, &scratch.q4_ba, 0, 2 * nvh)
                    };
                    let (z_buf, z_off, z_str) = if qkv_gate.is_some() {
                        (&scratch.q, conv_ch, x_stride)
                    } else {
                        (&scratch.q4_q_gate, 0, v_dim)
                    };
                    let ssm_out_name = format!("blk.{il}.ssm_out.weight");
                    let has_ssm_out_lora = has_lora_target(lora, &ssm_out_name);
                    let mut did_fused_dn_norm_q8_1 = false;
                    let mut did_fused_dn_norm_fwht_q8_1 = false;
                    if is_batched {
                        let use_fused_step_128 = has_ba
                            && dk == 128
                            && dv.is_multiple_of(8)
                            && (dev.profile.plane_dim == 64
                                || (dev.plane_size_min >= 16
                                    && scratch.q4_dn_q.len.is_multiple_of(4)
                                    && scratch.q4_dn_k.len.is_multiple_of(4)));
                        if !use_fused_step_128 && has_ba {
                            let ba_host = dev.read_f32(ba_buf).unwrap_or_default();
                            let dt_host = dev.read_f32(ssm_dt).unwrap_or_default();
                            let sa_host = dev.read_f32(ssm_a).unwrap_or_default();
                            let mut b_h = vec![0.0f32; batch * nvh];
                            let mut g_h = vec![0.0f32; batch * nvh];
                            for t in 0..batch {
                                let row_off = t * ba_str + ba_off;
                                for vh in 0..nvh {
                                    b_h[t * nvh + vh] = cpu_sigmoid(ba_host[row_off + vh]);
                                    let ain = ba_host[row_off + nvh + vh] + dt_host[vh];
                                    let sp = ain.max(0.0) + (1.0 + (-ain.abs()).exp()).ln();
                                    g_h[t * nvh + vh] = sp * sa_host[vh];
                                }
                            }
                            let gb = dev.create_f32(&b_h);
                            let gg = dev.create_f32(&g_h);
                            copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, batch * nvh);
                            copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, batch * nvh);
                        }
                        for (b, s) in seqs.iter_mut().enumerate() {
                            let sstate = s
                                .ssm_states
                                .entry(il)
                                .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
                            if use_fused_step_128 && sstate.len.is_multiple_of(4) {
                                deltanet::gated_delta_rule_step_fused_gates_slot(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    ba_buf,
                                    ssm_dt,
                                    ssm_a,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    b,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                    ba_off,
                                    ba_str,
                                );
                            } else {
                                deltanet::gated_delta_rule_step_slot(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    &scratch.q4_dn_beta,
                                    &scratch.q4_dn_g,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    b,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                );
                            }
                        }
                    } else {
                        let sstate = seqs[0]
                            .ssm_states
                            .entry(il)
                            .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
                        let ssm_out_is_fwht_dp4a = ssm_out.supports_fwht_q8_1_dp4a(dev)
                            && scratch.x_q8_sums_alt.len >= (nvh * dv) / 32;
                        if !has_ssm_out_lora
                            && has_ba
                            && dk == 128
                            && batch == 1
                            && dv.is_multiple_of(32)
                            && dv <= 256
                            && dev.plane_size_min >= 16
                            && dev.supports_f16
                            && ssm_out.can_gemv_q8_0_b1()
                            && scratch.q4_dn_q.len.is_multiple_of(4)
                            && scratch.q4_dn_k.len.is_multiple_of(4)
                            && sstate.len.is_multiple_of(4)
                        {
                            deltanet::gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                ssm_norm,
                                z_buf,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                z_off,
                                eps,
                            );
                            did_fused_dn_norm_q8_1 = true;
                        } else if !has_ssm_out_lora
                            && has_ba
                            && dk == 128
                            && batch == 1
                            && dv.is_multiple_of(32)
                            && dv <= 256
                            && ssm_out_is_fwht_dp4a
                            && scratch.q4_dn_q.len.is_multiple_of(4)
                            && scratch.q4_dn_k.len.is_multiple_of(4)
                            && sstate.len.is_multiple_of(4)
                        {
                            deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            ba_buf,
                            ssm_dt,
                            ssm_a,
                            sstate,
                            ssm_norm,
                            z_buf,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            nkh,
                            nvh,
                            dk,
                            dv,
                            q_scale,
                            ba_off,
                            z_off,
                            eps,
                        );
                            did_fused_dn_norm_fwht_q8_1 = true;
                        } else if has_ba
                            && dk == 128
                            && batch == 1
                            && dv.is_multiple_of(8)
                            && (dev.profile.plane_dim == 64
                                || (dev.plane_size_min >= 16
                                    && scratch.q4_dn_q.len.is_multiple_of(4)
                                    && scratch.q4_dn_k.len.is_multiple_of(4)
                                    && sstate.len.is_multiple_of(4)))
                        {
                            deltanet::gated_delta_rule_step_fused_gates_strided(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                            && batch > 1
                        {
                            let use_fused_step_128 = has_ba
                                && dk == 128
                                && dv.is_multiple_of(8)
                                && (dev.profile.plane_dim == 64
                                    || (dev.plane_size_min >= 16
                                        && scratch.q4_dn_q.len.is_multiple_of(4)
                                        && scratch.q4_dn_k.len.is_multiple_of(4)
                                        && sstate.len.is_multiple_of(4)));
                            if !use_fused_step_128 && has_ba {
                                let ba_host = dev.read_f32(ba_buf).unwrap_or_default();
                                let dt_host = dev.read_f32(ssm_dt).unwrap_or_default();
                                let sa_host = dev.read_f32(ssm_a).unwrap_or_default();
                                let mut b_h = vec![0.0f32; batch * nvh];
                                let mut g_h = vec![0.0f32; batch * nvh];
                                for t in 0..batch {
                                    let row_off = t * ba_str + ba_off;
                                    for vh in 0..nvh {
                                        b_h[t * nvh + vh] = cpu_sigmoid(ba_host[row_off + vh]);
                                        let ain = ba_host[row_off + nvh + vh] + dt_host[vh];
                                        let sp = ain.max(0.0) + (1.0 + (-ain.abs()).exp()).ln();
                                        g_h[t * nvh + vh] = sp * sa_host[vh];
                                    }
                                }
                                let gb = dev.create_f32(&b_h);
                                let gg = dev.create_f32(&g_h);
                                copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, batch * nvh);
                                copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, batch * nvh);
                            }
                            for step in 0..batch {
                                if use_fused_step_128 {
                                    deltanet::gated_delta_rule_step_fused_gates_slot(
                                        dev,
                                        &scratch.q4_dn_q,
                                        &scratch.q4_dn_k,
                                        &scratch.q4_dn_v,
                                        ba_buf,
                                        ssm_dt,
                                        ssm_a,
                                        sstate,
                                        &scratch.q4_dn_out,
                                        step,
                                        nkh,
                                        nvh,
                                        dk,
                                        dv,
                                        q_scale,
                                        ba_off,
                                        ba_str,
                                    );
                                } else {
                                    deltanet::gated_delta_rule_step_slot(
                                        dev,
                                        &scratch.q4_dn_q,
                                        &scratch.q4_dn_k,
                                        &scratch.q4_dn_v,
                                        &scratch.q4_dn_beta,
                                        &scratch.q4_dn_g,
                                        sstate,
                                        &scratch.q4_dn_out,
                                        step,
                                        nkh,
                                        nvh,
                                        dk,
                                        dv,
                                        q_scale,
                                    );
                                }
                                if step < ckpts.len() {
                                    ckpts[step].copy_ssm_entry(dev, il, sstate);
                                }
                            }
                        } else if has_ba
                            && dk == 128
                            && batch >= 32
                            && dv.is_multiple_of(32)
                            && dev.has_fixed_plane_dim(32)
                            && dev.supports_cmma_f16_f32
                            && scratch.q4_dn_q.len.is_multiple_of(4)
                            && scratch.q4_dn_k.len.is_multiple_of(4)
                            && sstate.len.is_multiple_of(4)
                            && (dev.profile.backend_name != "rocm-hip"
                                || std::env::var_os("DUBU_DN_PREFILL_WY").is_some())
                        {
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_w,
                                (batch * nvh * 128).next_multiple_of(4),
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_u,
                                batch * nvh * dv,
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_gcum,
                                batch * nvh,
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_m,
                                batch.div_ceil(32) * nvh * 1024,
                            );
                            deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                &scratch.q4_wy_w,
                                &scratch.q4_wy_u,
                                &scratch.q4_wy_gcum,
                                &scratch.q4_wy_m,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        } else if has_ba
                            && dk == 128
                            && ((batch > 1 && dv.is_multiple_of(16) && dev.profile.plane_dim == 64)
                                || (dv.is_multiple_of(32)
                                    && dev.profile.plane_dim >= 8
                                    && batch > 1))
                        {
                            deltanet::gated_delta_rule_prefill_4col_strided(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                &scratch.q4_dn_beta,
                                &scratch.q4_dn_g,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        } else if has_ba
                            && dk == 128
                            && dv.is_multiple_of(8)
                            && dev.profile.plane_dim == 64
                        {
                            deltanet::gated_delta_rule_step_fused_gates_strided(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        } else {
                            if has_ba {
                                let ba_host = dev.read_f32(ba_buf).unwrap_or_default();
                                let dt_host = dev.read_f32(ssm_dt).unwrap_or_default();
                                let sa_host = dev.read_f32(ssm_a).unwrap_or_default();
                                let mut b_h = vec![0.0f32; batch * nvh];
                                let mut g_h = vec![0.0f32; batch * nvh];
                                for t in 0..batch {
                                    let row_off = t * ba_str + ba_off;
                                    for vh in 0..nvh {
                                        b_h[t * nvh + vh] = cpu_sigmoid(ba_host[row_off + vh]);
                                        let ain = ba_host[row_off + nvh + vh] + dt_host[vh];
                                        let sp = ain.max(0.0) + (1.0 + (-ain.abs()).exp()).ln();
                                        g_h[t * nvh + vh] = sp * sa_host[vh];
                                    }
                                }
                                let gb = dev.create_f32(&b_h);
                                let gg = dev.create_f32(&g_h);
                                deltanet::gated_delta_rule_step(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    &gb,
                                    &gg,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    batch,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                );
                            } else {
                                deltanet::gated_delta_rule_step(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    &scratch.q4_dn_beta,
                                    &scratch.q4_dn_g,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    batch,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                );
                            }
                        }
                    }

                    let dn_attn_f32_opt = if has_ssm_out_lora {
                        Some(&scratch.attn_out)
                    } else {
                        None
                    };
                    if did_fused_dn_norm_fwht_q8_1 {
                        if !(draft_mode
                            && ssm_out.linear_prequantized_fwht_q8_1_draft(
                                dev,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.q4_block_out,
                            ))
                        {
                            ssm_out.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_block_out,
                            );
                        }
                    } else if did_fused_dn_norm_q8_1 {
                        ssm_out.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.q4_block_out,
                        );
                    } else if batch == 1
                        && dev.supports_f16
                        && ssm_out.can_gemv_q8_0_b1()
                        && dv.is_multiple_of(32)
                    {
                        norm::gated_rms_norm_sigmoid_q8_1(
                            dev,
                            &scratch.q4_dn_out,
                            ssm_norm,
                            z_buf,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            dn_attn_f32_opt,
                            1,
                            nvh,
                            dv,
                            z_off,
                            z_str,
                            eps,
                        );
                        ssm_out.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.q4_block_out,
                        );
                    } else if batch > dev.profile.dense_gemv_max_batch.min(8)
                        && dev.supports_cmma_i8_i32
                        && dv.is_multiple_of(32)
                        && matches!(ssm_out, WeightMatrix::Q8_0SoA { .. })
                    {
                        norm::gated_rms_norm_sigmoid_q8_1(
                            dev,
                            &scratch.q4_dn_out,
                            ssm_norm,
                            z_buf,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            dn_attn_f32_opt,
                            batch,
                            nvh,
                            dv,
                            z_off,
                            z_str,
                            eps,
                        );
                        ssm_out.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.attn_out,
                            &scratch.q4_block_out,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            batch,
                        );
                    } else {
                        norm::gated_rms_norm_sigmoid(
                            dev,
                            &scratch.q4_dn_out,
                            ssm_norm,
                            z_buf,
                            &scratch.attn_out,
                            batch,
                            nvh,
                            dv,
                            z_off,
                            z_str,
                            eps,
                        );
                        if !(!has_ssm_out_lora
                            && npu.is_some_and(|n| {
                                batch > 1
                                    && batch >= n.config.effective_prefill_min_batch()
                                    && crate::npu_bridge::try_linear_npu(
                                        dev,
                                        n,
                                        ssm_out,
                                        &scratch.attn_out,
                                        &scratch.q4_block_out,
                                        batch,
                                        false,
                                    )
                            }))
                        {
                            ssm_out.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.attn_out,
                                &scratch.q4_block_out,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                batch,
                            );
                        }
                    }
                    if has_ssm_out_lora {
                        apply_lora_2d(
                            dev,
                            lora,
                            &ssm_out_name,
                            &scratch.attn_out,
                            &scratch.q4_block_out,
                            &scratch.lora_h,
                            batch,
                            h,
                        );
                    }
                    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_dn) {
                        let _ = dev.sync();
                        prof.deltanet_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                Qwen4AttnWeights::Qsa { .. } => {
                    let t_qsa = profile.as_ref().map(|_| Instant::now());
                    gpu_run_qsa_layer_into_scratch(
                        dev,
                        cfg,
                        &layer.attn,
                        il,
                        batch,
                        kv,
                        seqs,
                        start_pos,
                        batched,
                        attn_emit_plain_q8,
                        attn_cur_fwht_q8,
                        scratch,
                        lora,
                        draft_mode,
                        npu,
                    );
                    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_qsa) {
                        let _ = dev.sync();
                        prof.qsa_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }

            // Fuse attn HC inject + FFN HC grouped RMSNorm (+ Q8_1)
            let t_hc2 = profile.as_ref().map(|_| Instant::now());
            let ffn_quant_xn = h.is_multiple_of(32)
                && (((1..=4).contains(&batch) && dev.supports_f16)
                    || (batch > dev.profile.dense_gemv_max_batch.min(8)
                        && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
            let ffn_xn_fwht =
                ffn_quant_xn && want_hc_xn_fwht_q8(dev, &layer.ffn_hc, batch, hc, h, scratch);
            if ffn_xn_fwht {
                hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    &layer.ffn_hc.norm,
                    Some(&scratch.q4_xn),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    hc,
                    h,
                    eps,
                );
            } else {
                hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    &layer.ffn_hc.norm,
                    Some(&scratch.q4_xn),
                    if ffn_quant_xn {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if ffn_quant_xn {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    batch,
                    hc,
                    h,
                    eps,
                );
            }
            let ffn_want_fwht = batch == 1
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && h.is_multiple_of(32)
                && matches!(
                    (
                        &layer.ffn.gate_exps,
                        &layer.ffn.up_exps,
                        &layer.ffn.down_exps
                    ),
                    (
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. }
                    ) | (
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
                    ) | (
                        PackedMoeProj::U3Sliced { .. },
                        PackedMoeProj::U3Sliced { .. },
                        PackedMoeProj::U3Sliced { .. }
                    ) | (
                        PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::U2I8 { .. }
                    )
                );
            let ffn_emit_plain_q8 = !(batch == 1
                && ffn_want_fwht
                && !layer.ffn.router.can_gemv_q8_0_b1()
                && layer
                    .ffn
                    .shared
                    .as_ref()
                    .is_none_or(|sh| !sh.gate.can_gemv_q8_0_b1() && !sh.up.can_gemv_q8_0_b1()));
            let ffn_cur_fwht_q8 = gpu_q4_hc_mix_from_xn_inner(
                dev,
                &layer.ffn_hc,
                batch,
                hc,
                h,
                true,
                scratch,
                ffn_emit_plain_q8,
                true,
                ffn_want_fwht,
                ffn_xn_fwht,
            );
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc2) {
                let _ = dev.sync();
                prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // MoE FFN
            gpu_run_qwen4_ffn_into_scratch_ex(
                dev,
                cfg,
                &layer.ffn,
                batch,
                ffn_emit_plain_q8 && h.is_multiple_of(32),
                ffn_cur_fwht_q8,
                profile.as_deref_mut(),
                scratch,
                il,
                lora,
                draft_mode,
                npu,
            );

            // Fuse FFN HC inject + next HC norm (or head HC norm after final trunk layer) unless next layer has PLE
            let next_runs = local_il + 1 < weights.layers.len()
                && scoped.as_ref().is_none_or(|s| s.should_run_layer(il + 1));
            let t_hc3 = profile.as_ref().map(|_| Instant::now());
            if local_il + 1 < weights.layers.len() {
                if !next_runs || layer_has_ple(il + 1) {
                    hyperconn::qwen4_hc_inject(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        batch,
                        hc,
                        h,
                    );
                    xn_ready = false;
                    xn_fwht_q8_ready = false;
                } else {
                    let next_quant = h.is_multiple_of(32)
                        && (((1..=4).contains(&batch) && dev.supports_f16)
                            || (batch > dev.profile.dense_gemv_max_batch.min(8)
                                && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
                    let next_xn_fwht = next_quant
                        && want_hc_xn_fwht_q8(
                            dev,
                            &weights.layers[local_il + 1].attn_hc,
                            batch,
                            hc,
                            h,
                            scratch,
                        );
                    if next_xn_fwht {
                        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &scratch.residual,
                            &scratch.q4_block_out,
                            &scratch.q4_hc_inj,
                            &weights.layers[local_il + 1].attn_hc.norm,
                            Some(&scratch.q4_xn),
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                            hc,
                            h,
                            eps,
                        );
                    } else {
                        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                            dev,
                            &scratch.residual,
                            &scratch.q4_block_out,
                            &scratch.q4_hc_inj,
                            &weights.layers[local_il + 1].attn_hc.norm,
                            Some(&scratch.q4_xn),
                            if next_quant {
                                Some(&scratch.x_q8_qs)
                            } else {
                                None
                            },
                            if next_quant {
                                Some(&scratch.x_q8_scales)
                            } else {
                                None
                            },
                            batch,
                            hc,
                            h,
                            eps,
                        );
                    }
                    xn_ready = true;
                    xn_fwht_q8_ready = next_xn_fwht;
                }
            } else if !run_lm_head || batch > 1 || (pp_dist.is_some() && pp_rank + 1 < pp_ws) {
                hyperconn::qwen4_hc_inject(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    batch,
                    hc,
                    h,
                );
                xn_ready = false;
                xn_fwht_q8_ready = false;
            } else {
                let head_quant = dev.supports_f16 && h.is_multiple_of(32);
                hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    if head_quant {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if head_quant {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    1,
                    hc,
                    h,
                    eps,
                );
                xn_ready = true;
                xn_fwht_q8_ready = false;
            }
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc3) {
                let _ = dev.sync();
                prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            *xn_r = xn_ready;
            *xn_f = xn_fwht_q8_ready;
        };
        if can_graph_gdn {
            let in_xn = xn_ready;
            let in_fwht = xn_fwht_q8_ready;
            let gkey = 0x30000usize | (il << 2) | ((in_xn as usize) << 1) | (in_fwht as usize);
            let cached = seqs[0].gpu_graphs.get(&gkey).cloned();
            let mut ran = false;
            if let Some(g) = cached {
                match unsafe { g.replay() } {
                    Ok(()) => {
                        let meta = seqs[0].gpu_graph_meta.get(&gkey).copied().unwrap_or(0);
                        xn_ready = (meta & 1) != 0;
                        xn_fwht_q8_ready = (meta & 2) != 0;
                        ran = true;
                    }
                    Err(e) => {
                        eprintln!(
                            "dubu: qwen4 gpu graph replay failed at L{il}: {e:?}; disabling graphs"
                        );
                        seqs[0].gpu_graph_disabled = true;
                        seqs[0].clear_gpu_graphs();
                    }
                }
            }
            if !ran {
                if !seqs[0].gpu_graph_disabled && seqs[0].gpu_graph_warmed.contains(&gkey) {
                    let before_gen = scratch.byte_len();
                    if let Err(e) = dev.graph_prepare() {
                        eprintln!("dubu: qwen4 graph_prepare failed: {e}; disabling graphs");
                        seqs[0].gpu_graph_disabled = true;
                        seqs[0].clear_gpu_graphs();
                        run_q4_layer(
                            seqs,
                            scratch,
                            &mut profile,
                            &mut verify_ckpts,
                            &mut xn_ready,
                            &mut xn_fwht_q8_ready,
                        );
                    } else {
                        run_q4_layer(
                            seqs,
                            scratch,
                            &mut profile,
                            &mut verify_ckpts,
                            &mut xn_ready,
                            &mut xn_fwht_q8_ready,
                        );
                        if scratch.byte_len() != before_gen {
                            seqs[0].sync_gpu_graph_gen(scratch.byte_len());
                        } else if let Err(e) = dev.start_capture() {
                            eprintln!(
                                "dubu: qwen4 start_capture failed at L{il}: {e}; disabling graphs"
                            );
                            seqs[0].gpu_graph_disabled = true;
                            seqs[0].clear_gpu_graphs();
                        } else {
                            let (mut cap_xn, mut cap_fwht) = (in_xn, in_fwht);
                            run_q4_layer(
                                seqs,
                                scratch,
                                &mut profile,
                                &mut verify_ckpts,
                                &mut cap_xn,
                                &mut cap_fwht,
                            );
                            match dev.stop_capture() {
                                Ok(g) => {
                                    if scratch.byte_len() == before_gen {
                                        let meta =
                                            (xn_ready as u8) | ((xn_fwht_q8_ready as u8) << 1);
                                        seqs[0].gpu_graphs.insert(gkey, g);
                                        seqs[0].gpu_graph_meta.insert(gkey, meta);
                                    } else {
                                        seqs[0].sync_gpu_graph_gen(scratch.byte_len());
                                    }
                                }
                                Err(e) => {
                                    eprintln!(
                                        "dubu: qwen4 stop_capture failed at L{il}: {e}; disabling graphs"
                                    );
                                    seqs[0].gpu_graph_disabled = true;
                                    seqs[0].clear_gpu_graphs();
                                }
                            }
                        }
                    }
                } else {
                    run_q4_layer(
                        seqs,
                        scratch,
                        &mut profile,
                        &mut verify_ckpts,
                        &mut xn_ready,
                        &mut xn_fwht_q8_ready,
                    );
                    if !seqs[0].gpu_graph_disabled {
                        let cur_gen = scratch.byte_len();
                        seqs[0].sync_gpu_graph_gen(cur_gen);
                        seqs[0].gpu_graph_warmed.insert(gkey);
                    }
                }
            }
        } else {
            run_q4_layer(
                seqs,
                scratch,
                &mut profile,
                &mut verify_ckpts,
                &mut xn_ready,
                &mut xn_fwht_q8_ready,
            );
        }

        let is_qsa = matches!(&layer.attn, Qwen4AttnWeights::Qsa { .. });
        let layer_kind = if is_qsa {
            "qwen4-qsa"
        } else {
            "qwen4-deltanet"
        };
        let layer_active_bytes = layer.gpu_bytes(cfg.n_experts_used);

        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if let (Some(before), Some(after)) = (layer_prof_before, profile.as_deref()) {
                let _ = dev.sync();
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: il,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: after.hc_ms - before.hc_ms,
                    rope_kv_ms: 0.0,
                    indexer_ms: 0.0,
                    attn_ms: (after.deltanet_ms - before.deltanet_ms)
                        + (after.qsa_ms - before.qsa_ms),
                    o_proj_ms: 0.0,
                    ffn_norm_ms: after.ple_ms - before.ple_ms,
                    ffn_or_moe_ms: (after.moe_router_ms - before.moe_router_ms)
                        + (after.moe_shared_ms - before.moe_shared_ms)
                        + (after.moe_experts_ms - before.moe_experts_ms),
                    comm_ms: 0.0,
                    other_ms: 0.0,
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * hc_dim;
                sc.layer_hidden.push((il, full[start..start + h].to_vec()));
            }
        }
        if batch > 1
            && profile.is_none()
            && dev.profile.needs_periodic_batch_sync()
            && (local_il + 1).is_multiple_of(4)
        {
            let _ = dev.sync();
        }
    }

    if let Some(d) = pp_dist
        && pp_rank + 1 < pp_ws
    {
        let res_buf = scratch.residual.clone();
        crate::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            pp_rank + 1,
            PP_TAG_QWEN4,
            &res_buf,
            scratch,
            batch * hc_dim,
        )?;
        if is_batched {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.seq_len += 1;
                s.token_history.push(tokens[b]);
            }
        } else {
            let seq = &mut seqs[0];
            if start_pos < seq.token_history.len() {
                seq.token_history.truncate(start_pos);
            }
            seq.token_history.extend_from_slice(tokens);
            seq.seq_len = start_pos + batch;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_before);
        }
        return Ok(());
    }

    // Output HC Head + LM Head on final `verify_k` token(s)
    if run_lm_head {
        let t_lm = profile.as_ref().map(|_| Instant::now());
        if verify_k == 1 {
            if !xn_ready {
                if batch > 1 {
                    copy_slice(
                        dev,
                        &scratch.residual,
                        &scratch.x,
                        (batch - 1) * hc_dim,
                        0,
                        hc_dim,
                    );
                    copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, hc_dim);
                }
                let head_quant = dev.supports_f16 && h.is_multiple_of(32);
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    if head_quant {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if head_quant {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    1,
                    hc,
                    h,
                    eps,
                );
            }

            let head_lr = weights.hc_head_down.rows();
            if dev.supports_f16 && weights.hc_head_down.can_gemv_q8_0_b1() {
                weights.hc_head_down.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_hc_lo,
                );
            } else {
                weights.hc_head_down.linear_with_q8_1(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_lo,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                );
            }
            let need_up_q8 = dev.supports_f16 && weights.hc_head_up.can_gemv_q8_0_b1();
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo,
                if need_up_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo_inj)
                },
                &scratch.q4_hc_inj,
                if need_up_q8 {
                    Some(&scratch.x_q8_qs_alt)
                } else {
                    None
                },
                if need_up_q8 {
                    Some(&scratch.x_q8_scales_alt)
                } else {
                    None
                },
                1,
                head_lr,
                0,
                hc,
            );
            if need_up_q8 {
                weights.hc_head_up.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.q4_hc_gate,
                );
            } else {
                weights.hc_head_up.linear_with_q8_1(
                    dev,
                    &scratch.q4_hc_lo_inj,
                    &scratch.q4_hc_gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    1,
                );
            }

            let can_q8_lm = dev.supports_f16 && lm_head.can_gemv_q8_0_b1() && h.is_multiple_of(32);
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_gate,
                Some(&scratch.q4_cur),
                if can_q8_lm {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_lm {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                1,
                hc,
                h,
                weights.hc_head_up.rows() == hc_dim,
            );

            if can_q8_lm {
                lm_head.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.logits,
                );
            } else {
                lm_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
        } else {
            if batch > verify_k {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (batch - verify_k) * hc_dim,
                    0,
                    verify_k * hc_dim,
                );
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.x,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    None,
                    None,
                    verify_k,
                    hc,
                    h,
                    eps,
                );
            } else {
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    None,
                    None,
                    verify_k,
                    hc,
                    h,
                    eps,
                );
            }
            let head_lr = weights.hc_head_down.rows();
            weights.hc_head_down.linear_with_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                verify_k,
            );
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo,
                Some(&scratch.q4_hc_lo_inj),
                &scratch.q4_hc_inj,
                None,
                None,
                verify_k,
                head_lr,
                0,
                hc,
            );
            weights.hc_head_up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                verify_k,
            );
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_gate,
                Some(&scratch.q4_cur),
                None,
                None,
                verify_k,
                hc,
                h,
                weights.hc_head_up.rows() == hc_dim,
            );
            scratch.ensure_verify_logits(dev, verify_k, cfg.vocab_size);
            lm_head.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                verify_k,
            );
        }
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_lm) {
            let _ = dev.sync();
            prof.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += weights.hc_head_down.gpu_bytes()
                + weights.hc_head_up.gpu_bytes()
                + lm_head.gpu_bytes();
        }
    }

    if let Some(prof) = profile {
        let _ = dev.sync();
        prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        prof.kernel_launches = (dev.launch_count() - launches_before) as usize;
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = prof.embed_ms;
            sc.profile.lm_head_ms = prof.lm_head_ms;
            sc.profile.total_ms = prof.total_ms;
            sc.profile.total_kernel_launches = prof.kernel_launches as u64;
        }
    } else if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_before);
    }

    if is_batched {
        for (b, s) in seqs.iter_mut().enumerate() {
            s.seq_len += 1;
            s.token_history.push(tokens[b]);
        }
    } else {
        let seq = &mut seqs[0];
        if start_pos < seq.token_history.len() {
            seq.token_history.truncate(start_pos);
        }
        seq.token_history.extend_from_slice(tokens);
        seq.seq_len = start_pos + batch;
    }
    Ok(())
}

/// Forward Qwen 4 returning `(logits_vec, last_hc_stream_state_vec)` for MTP & parity tests.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    gpu_forward_qwen4_into_scratch(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, None,
    )?;
    let logits = dev.read_f32(&scratch.logits)?;
    let hc_dim = cfg.frontier.qwen4.hc_mult.max(1) * cfg.hidden_size;
    let last_streams = if cfg.frontier.qwen4.has_mtp {
        let raw = dev.read_f32(&scratch.residual)?;
        raw[..hc_dim].to_vec()
    } else {
        Vec::new()
    };
    Ok((logits, last_streams))
}

/// Forward Qwen 4 embedded MTP head (`blk.{n_layers}.nextn.*`).
/// `pos` is the draft KV position (`0` for the first MTP step on layer `cfg.n_layers`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_mtp(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    next_token: u32,
    prev_hc_streams: &[f32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| ModelError::Unsupported("qwen4 model has no MTP head".into()))?;
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;

    kv.ensure_capacity(dev, seq, pos + 1)?;
    scratch.upload_tokens(dev, &[next_token]);
    token_embd.embed_gather(dev, &scratch.token_ids_buf, &scratch.x, 1);
    norm::rms_norm(dev, &scratch.x, &mtp.enorm, &scratch.normed, 1, h, eps);

    let g_hs = dev.create_f32(prev_hc_streams);
    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &g_hs,
        &mtp.hnorm,
        Some(&scratch.q4_xn),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );

    hyperconn::hc_expand_init(dev, &scratch.normed, &scratch.q4_hc_gate, 1, hc, h);
    let eh_in = dev.empty_f32(hc * 2 * h);
    crate::arch::interleave_pair(dev, &scratch.q4_hc_gate, &scratch.q4_xn, &eh_in, hc, h);
    mtp.eh_proj.linear_with_q8_1(
        dev,
        &eh_in,
        &scratch.residual,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        hc,
    );

    gpu_q4_hc_mix_into(
        dev,
        &mtp.attn_hc,
        1,
        hc,
        h,
        eps,
        true,
        false,
        scratch,
        true,
        true,
    );
    let qsa_layer = cfg.n_layers;
    gpu_run_qsa_layer_into_scratch(
        dev,
        cfg,
        &mtp.attn,
        qsa_layer,
        1,
        kv,
        &mut [seq],
        pos,
        None,
        true,
        false,
        scratch,
        None,
        false,
        None,
    );
    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        &mtp.ffn_hc.norm,
        Some(&scratch.q4_xn),
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        1,
        hc,
        h,
        eps,
    );
    gpu_q4_hc_mix_from_xn(dev, &mtp.ffn_hc, 1, hc, h, true, scratch, true, true);
    gpu_run_qwen4_ffn_into_scratch(
        dev,
        cfg,
        &mtp.ffn,
        1,
        h.is_multiple_of(32),
        false,
        None,
        scratch,
        qsa_layer,
        None,
    );
    hyperconn::qwen4_hc_inject(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        1,
        hc,
        h,
    );

    let out_streams = dev.read_f32(&scratch.residual)?[..hc_dim].to_vec();
    let head_norm = mtp.hc_head_norm.as_ref().unwrap_or(&weights.hc_head_norm);
    let head_down = mtp.hc_head_down.as_ref().unwrap_or(&weights.hc_head_down);
    let head_up = mtp.hc_head_up.as_ref().unwrap_or(&weights.hc_head_up);
    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        head_norm,
        Some(&scratch.q4_xn),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );
    head_down.linear_with_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_lo,
        &scratch.partial_scratch,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        1,
    );
    hyperconn::qwen4_hc_silu_scale_q8_1(
        dev,
        &scratch.q4_hc_lo,
        Some(&scratch.q4_hc_lo_inj),
        &scratch.q4_hc_inj,
        None,
        None,
        1,
        head_down.rows(),
        0,
        hc,
    );
    head_up.linear_with_q8_1(
        dev,
        &scratch.q4_hc_lo_inj,
        &scratch.q4_hc_gate,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        1,
    );
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        Some(&scratch.q4_cur),
        None,
        None,
        1,
        hc,
        h,
        head_up.rows() == hc_dim,
    );
    lm_head.linear_with_q8_1_blocksum(
        dev,
        &scratch.q4_cur,
        &scratch.logits,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        1,
    );
    let logits = dev.read_f32(&scratch.logits)?;
    Ok((logits, out_streams))
}

/// Zero-allocation GPU-resident Qwen 4 MTP forward step: reads `scratch.q4_mtp_prev_hc`,
/// writes the updated HC streams back to `scratch.q4_mtp_prev_hc` on GPU, and returns
/// the greedy draft token ID via a 4-byte `argmax_out` readback.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_mtp_token_gpu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    next_token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<u32> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| ModelError::Unsupported("qwen4 model has no MTP head".into()))?;
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;

    kv.ensure_capacity(dev, seq, pos + 1)?;
    token_embd.embed_gather_tokens(dev, &[next_token], &scratch.q4_mtp_te);
    norm::rms_norm(
        dev,
        &scratch.q4_mtp_te,
        &mtp.enorm,
        &scratch.q4_mtp_te_n,
        1,
        h,
        eps,
    );

    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &scratch.q4_mtp_prev_hc,
        &mtp.hnorm,
        Some(&scratch.q4_mtp_hs_n),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );

    hyperconn::hc_expand_init(dev, &scratch.q4_mtp_te_n, &scratch.q4_mtp_te_rep, 1, hc, h);
    crate::arch::interleave_pair(
        dev,
        &scratch.q4_mtp_te_rep,
        &scratch.q4_mtp_hs_n,
        &scratch.q4_mtp_eh_in,
        hc,
        h,
    );
    mtp.eh_proj.linear_with_q8_1(
        dev,
        &scratch.q4_mtp_eh_in,
        &scratch.residual,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        hc,
    );

    gpu_q4_hc_mix_into(
        dev,
        &mtp.attn_hc,
        1,
        hc,
        h,
        eps,
        true,
        false,
        scratch,
        true,
        true,
    );
    let qsa_layer = cfg.n_layers;
    gpu_run_qsa_layer_into_scratch(
        dev,
        cfg,
        &mtp.attn,
        qsa_layer,
        1,
        kv,
        &mut [seq],
        pos,
        None,
        true,
        false,
        scratch,
        None,
        false,
        None,
    );
    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        &mtp.ffn_hc.norm,
        Some(&scratch.q4_xn),
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        1,
        hc,
        h,
        eps,
    );
    gpu_q4_hc_mix_from_xn(dev, &mtp.ffn_hc, 1, hc, h, true, scratch, true, true);
    gpu_run_qwen4_ffn_into_scratch(
        dev,
        cfg,
        &mtp.ffn,
        1,
        h.is_multiple_of(32),
        false,
        None,
        scratch,
        qsa_layer,
        None,
    );
    hyperconn::qwen4_hc_inject(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        1,
        hc,
        h,
    );

    // Update GPU-resident `q4_mtp_prev_hc` in place for chained multi-step MTP drafting.
    copy_slice(
        dev,
        &scratch.residual,
        &scratch.q4_mtp_prev_hc,
        0,
        0,
        hc_dim,
    );

    let head_norm = mtp.hc_head_norm.as_ref().unwrap_or(&weights.hc_head_norm);
    let head_down = mtp.hc_head_down.as_ref().unwrap_or(&weights.hc_head_down);
    let head_up = mtp.hc_head_up.as_ref().unwrap_or(&weights.hc_head_up);
    let head_quant = dev.supports_f16 && h.is_multiple_of(32);
    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        head_norm,
        Some(&scratch.q4_xn),
        if head_quant {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if head_quant {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        1,
        hc,
        h,
        eps,
    );
    if head_quant && head_down.can_gemv_q8_0_b1() {
        head_down.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.q4_hc_lo,
        );
    } else {
        head_down.linear_with_q8_1(
            dev,
            &scratch.q4_xn,
            &scratch.q4_hc_lo,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
        );
    }
    let need_up_q8 = dev.supports_f16 && head_up.can_gemv_q8_0_b1();
    hyperconn::qwen4_hc_silu_scale_q8_1(
        dev,
        &scratch.q4_hc_lo,
        if need_up_q8 {
            None
        } else {
            Some(&scratch.q4_hc_lo_inj)
        },
        &scratch.q4_hc_inj,
        if need_up_q8 {
            Some(&scratch.x_q8_qs_alt)
        } else {
            None
        },
        if need_up_q8 {
            Some(&scratch.x_q8_scales_alt)
        } else {
            None
        },
        1,
        head_down.rows(),
        0,
        hc,
    );
    if need_up_q8 {
        head_up.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_hc_gate,
        );
    } else {
        head_up.linear_with_q8_1(
            dev,
            &scratch.q4_hc_lo_inj,
            &scratch.q4_hc_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            1,
        );
    }
    let can_q8_lm = dev.supports_f16 && lm_head.can_gemv_q8_0_b1() && h.is_multiple_of(32);
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        Some(&scratch.q4_cur),
        if can_q8_lm {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if can_q8_lm {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        1,
        hc,
        h,
        head_up.rows() == hc_dim,
    );
    if can_q8_lm {
        lm_head.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.logits,
        );
    } else {
        lm_head.linear_with_q8_1_blocksum(
            dev,
            &scratch.q4_cur,
            &scratch.logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
        );
    }
    sampling::argmax_f32_batch_with_scratch(
        dev,
        &scratch.logits,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.argmax_out,
        1,
        cfg.vocab_size,
    );
    let id = dev.read_u32(&scratch.argmax_out)?;
    Ok(id[0])
}

// ---------- CPU Reference (Exact Parity Check) ----------

pub struct CpuQwen4HcMix {
    pub norm: Vec<f32>,
    pub down: Option<Vec<f32>>,
    pub down_rows: usize,
    pub up: Vec<f32>,
    pub up_rows: usize,
    pub inject: Option<Vec<f32>>,
    pub down_inject: Option<Vec<f32>>,
}

pub enum CpuQwen4Attn {
    Linear {
        wqkv: Vec<f32>,
        wqkv_gate: Vec<f32>,
        ssm_beta: Vec<f32>,
        ssm_alpha: Vec<f32>,
        ssm_dt: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_conv1d: Vec<f32>,
        ssm_norm: Vec<f32>,
        ssm_out: Vec<f32>,
    },
    Qsa {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        index_q_proj: Option<Vec<f32>>,
        index_k_proj: Option<Vec<f32>>,
        index_q_norm: Option<Vec<f32>>,
        index_k_norm: Option<Vec<f32>>,
    },
}

pub type CpuQwen4Shared = (Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>);

pub struct CpuQwen4Moe {
    pub router: Vec<f32>,
    pub gate_exps: Vec<Vec<f32>>,
    pub up_exps: Vec<Vec<f32>>,
    pub down_exps: Vec<Vec<f32>>,
    pub shared: Option<CpuQwen4Shared>,
}

pub struct CpuQwen4Ple {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>,
}

pub struct CpuQwen4Layer {
    attn_hc: CpuQwen4HcMix,
    attn: CpuQwen4Attn,
    ffn_hc: CpuQwen4HcMix,
    ffn: CpuQwen4Moe,
    ple: Option<CpuQwen4Ple>,
}

pub struct CpuQwen4Mtp {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Vec<f32>,
    hc_head_norm: Option<Vec<f32>>,
    hc_head_down: Option<Vec<f32>>,
    hc_head_down_rows: usize,
    hc_head_up: Option<Vec<f32>>,
    hc_head_up_rows: usize,
    attn_hc: CpuQwen4HcMix,
    attn: CpuQwen4Attn,
    ffn_hc: CpuQwen4HcMix,
    ffn: CpuQwen4Moe,
}

pub struct CpuQwen4Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output: Vec<f32>,
    pub per_layer_tok_embd: Option<(Vec<f32>, usize)>,
    pub per_layer_tok_embd_scale: f32,
    pub hc_head_norm: Vec<f32>,
    pub hc_head_down: Vec<f32>,
    pub hc_head_down_rows: usize,
    pub hc_head_up: Vec<f32>,
    pub hc_head_up_rows: usize,
    pub layers: Vec<CpuQwen4Layer>,
    pub mtp: Option<CpuQwen4Mtp>,
}

fn cpu_load_mat_any(gguf: &GgufFile, names: &[&str]) -> Result<(Vec<f32>, usize)> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let (rows, _) = gguf.tensor_info(name)?.matrix_shape()?;
            return Ok((cpu_load_matrix(gguf, name)?, rows));
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing cpu matrix: {}",
        names.join(" | ")
    )))
}

fn cpu_load_opt_mat_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<(Vec<f32>, usize)>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let (rows, _) = gguf.tensor_info(name)?.matrix_shape()?;
            return Ok(Some((cpu_load_matrix(gguf, name)?, rows)));
        }
    }
    Ok(None)
}

fn cpu_load_hc_norm_any(gguf: &GgufFile, names: &[&str], h: usize, hc: usize) -> Result<Vec<f32>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let mut v = read_f32_vector(gguf, name)?;
            if v.len() == h && hc > 1 {
                let mut rep = Vec::with_capacity(hc * h);
                for _ in 0..hc {
                    rep.extend_from_slice(&v);
                }
                v = rep;
            }
            return Ok(v);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing cpu norm: {}",
        names.join(" | ")
    )))
}

fn cpu_load_hc_mix(
    gguf: &GgufFile,
    prefix: &str,
    alt_prefix: Option<&str>,
    cfg: &ModelConfig,
) -> Result<CpuQwen4HcMix> {
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);
    let norm_a = format!("{prefix}_norm.weight");
    let norm_b = alt_prefix.map(|p| format!("{p}_norm.weight"));
    let norm = if let Some(nb) = norm_b.as_deref() {
        cpu_load_hc_norm_any(gguf, &[&norm_a, nb], h, hc)?
    } else {
        cpu_load_hc_norm_any(gguf, &[&norm_a], h, hc)?
    };
    let up_a = format!("{prefix}_up.weight");
    let up_b = alt_prefix.map(|p| format!("{p}_up.weight"));
    let (up, up_rows) = if let Some(ub) = up_b.as_deref() {
        cpu_load_mat_any(gguf, &[&up_a, ub])?
    } else {
        cpu_load_mat_any(gguf, &[&up_a])?
    };

    let di_a = format!("{prefix}_down_inject.weight");
    let di_b = alt_prefix.map(|p| format!("{p}_down_inject.weight"));
    let chosen_di = if gguf.tensors.contains_key(&di_a) {
        Some(di_a)
    } else {
        di_b.filter(|b| gguf.tensors.contains_key(b))
    };
    let (down_inject, chosen_di_name) = if let Some(name) = chosen_di {
        (Some(cpu_load_matrix(gguf, &name)?), Some(name))
    } else {
        (None, None)
    };
    let (down, down_rows, inject) = if let Some(ref di) = down_inject {
        let (rows, _) = gguf
            .tensor_info(chosen_di_name.as_deref().unwrap())?
            .matrix_shape()?;
        let _ = di;
        (None, rows.saturating_sub(hc), None)
    } else {
        let d_a = format!("{prefix}_down.weight");
        let d_b = alt_prefix.map(|p| format!("{p}_down.weight"));
        let (d, dr) = if let Some(db) = d_b.as_deref() {
            cpu_load_mat_any(gguf, &[&d_a, db])?
        } else {
            cpu_load_mat_any(gguf, &[&d_a])?
        };
        let inj_a = format!("{prefix}_inject.weight");
        let inj_b = alt_prefix.map(|p| format!("{p}_inject.weight"));
        let inj = if gguf.tensors.contains_key(&inj_a) {
            Some(cpu_load_matrix(gguf, &inj_a)?)
        } else if let Some(ib) = inj_b.filter(|b| gguf.tensors.contains_key(b)) {
            Some(cpu_load_matrix(gguf, &ib)?)
        } else {
            None
        };
        (Some(d), dr, inj)
    };

    Ok(CpuQwen4HcMix {
        norm,
        down,
        down_rows,
        up,
        up_rows,
        inject,
        down_inject,
    })
}

fn cpu_load_qsa(gguf: &GgufFile, l: usize) -> Result<CpuQwen4Attn> {
    let opt_mat = |names: &[&str]| -> Result<Option<Vec<f32>>> {
        for &n in names {
            if gguf.tensors.contains_key(n) {
                return Ok(Some(cpu_load_matrix(gguf, n)?));
            }
        }
        Ok(None)
    };
    let opt_vec = |names: &[&str]| -> Result<Option<Vec<f32>>> {
        for &n in names {
            if gguf.tensors.contains_key(n) {
                return Ok(Some(read_f32_vector(gguf, n)?));
            }
        }
        Ok(None)
    };
    Ok(CpuQwen4Attn::Qsa {
        wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
        wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
        wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
        wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
        q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
        k_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
        index_q_proj: opt_mat(&[
            &format!("blk.{l}.indexer.q_proj.weight"),
            &format!("blk.{l}.attn_indexer_q.weight"),
            &format!("blk.{l}.index_q_proj.weight"),
        ])?,
        index_k_proj: opt_mat(&[
            &format!("blk.{l}.indexer.k_proj.weight"),
            &format!("blk.{l}.attn_indexer_k.weight"),
            &format!("blk.{l}.index_k_proj.weight"),
        ])?,
        index_q_norm: opt_vec(&[
            &format!("blk.{l}.indexer.q_norm.weight"),
            &format!("blk.{l}.attn_indexer_q_norm.weight"),
            &format!("blk.{l}.index_q_norm.weight"),
        ])?,
        index_k_norm: opt_vec(&[
            &format!("blk.{l}.indexer.k_norm.weight"),
            &format!("blk.{l}.attn_indexer_k_norm.weight"),
            &format!("blk.{l}.index_k_norm.weight"),
        ])?,
    })
}

fn cpu_load_qwen4_moe(gguf: &GgufFile, l: usize, n_exp: usize) -> Result<CpuQwen4Moe> {
    let router = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;
    let load_3d_or_per = |packed: &str, prefix: &str| -> Result<Vec<Vec<f32>>> {
        if gguf.tensors.contains_key(packed) {
            crate::arch::cpu_load_3d_slices(gguf, packed)
        } else {
            let mut v = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                v.push(cpu_load_matrix(gguf, &format!("{prefix}.{e}.weight"))?);
            }
            Ok(v)
        }
    };
    let gate_exps = load_3d_or_per(
        &format!("blk.{l}.ffn_gate_exps.weight"),
        &format!("blk.{l}.ffn_gate"),
    )?;
    let up_exps = load_3d_or_per(
        &format!("blk.{l}.ffn_up_exps.weight"),
        &format!("blk.{l}.ffn_up"),
    )?;
    let down_exps = load_3d_or_per(
        &format!("blk.{l}.ffn_down_exps.weight"),
        &format!("blk.{l}.ffn_down"),
    )?;

    let gs = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_gate_shexp.weight"))?;
    let us = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_up_shexp.weight"))?;
    let ds = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_down_shexp.weight"))?;
    let shared = match (gs, us, ds) {
        (Some(g), Some(u), Some(d)) => {
            let giname = format!("blk.{l}.ffn_gate_inp_shexp.weight");
            let gi = if gguf.tensors.contains_key(&giname) {
                Some(read_f32_vector(gguf, &giname)?)
            } else {
                None
            };
            Some((g, u, d, gi))
        }
        _ => None,
    };
    Ok(CpuQwen4Moe {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
    })
}

impl CpuQwen4Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let q4 = &cfg.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let h = cfg.hidden_size;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let per_layer_tok_embd = if gguf.tensors.contains_key("per_layer_token_embd.weight") {
            let info = gguf.tensor_info("per_layer_token_embd.weight")?;
            let (_, cols) = info.matrix_shape()?;
            Some((cpu_load_matrix(gguf, "per_layer_token_embd.weight")?, cols))
        } else if gguf.tensors.contains_key("per_layer_tok_embd.weight") {
            let info = gguf.tensor_info("per_layer_tok_embd.weight")?;
            let (_, cols) = info.matrix_shape()?;
            Some((cpu_load_matrix(gguf, "per_layer_tok_embd.weight")?, cols))
        } else {
            None
        };
        let per_layer_tok_embd_scale = if gguf.tensors.contains_key("per_layer_token_embd.scale") {
            read_f32_vector(gguf, "per_layer_token_embd.scale")?
                .into_iter()
                .next()
                .unwrap_or(1.0)
        } else {
            1.0
        };

        let hc_head_norm = cpu_load_hc_norm_any(
            gguf,
            &["output_hc_norm.weight", "hc_head_norm.weight"],
            h,
            hc,
        )?;
        let (hc_head_down, hc_head_down_rows) =
            cpu_load_mat_any(gguf, &["output_hc_down.weight", "hc_head_down.weight"])?;
        let (hc_head_up, hc_head_up_rows) =
            cpu_load_mat_any(gguf, &["output_hc_up.weight", "hc_head_up.weight"])?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_hc = cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_attn"), None, &cfg)?;
            let attn = if q4.is_recurrent_layer(l) {
                let kdim = q4.ssm_k_heads * q4.ssm_d_k;
                let vdim = q4.ssm_v_heads * q4.ssm_d_v;
                let conv_ch = 2 * kdim + vdim;
                let (wqkv, wqkv_gate) = if gguf
                    .tensors
                    .contains_key(&format!("blk.{l}.attn_qkv_gate.weight"))
                {
                    let merged = cpu_load_matrix(gguf, &format!("blk.{l}.attn_qkv_gate.weight"))?;
                    let qkvr = merged[..conv_ch * h].to_vec();
                    let gr = merged[conv_ch * h..].to_vec();
                    (qkvr, gr)
                } else {
                    (
                        cpu_load_matrix(gguf, &format!("blk.{l}.attn_qkv.weight"))?,
                        cpu_load_matrix(gguf, &format!("blk.{l}.attn_gate.weight"))?,
                    )
                };
                let (ssm_beta, ssm_alpha) = if gguf
                    .tensors
                    .contains_key(&format!("blk.{l}.ssm_beta_alpha.weight"))
                {
                    let ba = cpu_load_matrix(gguf, &format!("blk.{l}.ssm_beta_alpha.weight"))?;
                    let nvh = q4.ssm_v_heads;
                    (ba[..nvh * h].to_vec(), ba[nvh * h..].to_vec())
                } else {
                    (
                        cpu_load_matrix(gguf, &format!("blk.{l}.ssm_beta.weight"))?,
                        cpu_load_matrix(gguf, &format!("blk.{l}.ssm_alpha.weight"))?,
                    )
                };
                CpuQwen4Attn::Linear {
                    wqkv,
                    wqkv_gate,
                    ssm_beta,
                    ssm_alpha,
                    ssm_dt: read_f32_vector(gguf, &format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_a: read_f32_vector(gguf, &format!("blk.{l}.ssm_a"))?,
                    ssm_conv1d: read_f32_vector(gguf, &format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_norm: read_f32_vector(gguf, &format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: cpu_load_matrix(gguf, &format!("blk.{l}.ssm_out.weight"))?,
                }
            } else {
                cpu_load_qsa(gguf, l)?
            };
            let ffn_hc = cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_ffn"), None, &cfg)?;
            let ffn = cpu_load_qwen4_moe(gguf, l, cfg.n_experts)?;
            let ple = if q4.ple_layers.contains(&l) {
                Some(CpuQwen4Ple {
                    key: cpu_load_matrix(gguf, &format!("blk.{l}.ple_key.weight"))?,
                    value: cpu_load_matrix(gguf, &format!("blk.{l}.ple_value.weight"))?,
                    norm_key: cpu_load_hc_norm_any(
                        gguf,
                        &[&format!("blk.{l}.ple_norm_key.weight")],
                        h,
                        hc,
                    )?,
                    norm_query: cpu_load_hc_norm_any(
                        gguf,
                        &[&format!("blk.{l}.ple_norm_query.weight")],
                        h,
                        hc,
                    )?,
                    norm_conv: cpu_load_hc_norm_any(
                        gguf,
                        &[&format!("blk.{l}.ple_norm_conv.weight")],
                        h,
                        hc,
                    )?,
                    conv1d: read_f32_vector(gguf, &format!("blk.{l}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(CpuQwen4Layer {
                attn_hc,
                attn,
                ffn_hc,
                ffn,
                ple,
            });
        }

        let mtp = if q4.has_mtp {
            let ml = cfg.n_layers;
            let eh_proj_name = format!("blk.{ml}.nextn.eh_proj.weight");
            if gguf.tensors.contains_key(&eh_proj_name) {
                let hn_opt =
                    cpu_load_opt_mat_any(gguf, &[&format!("blk.{ml}.nextn.hc_head_down.weight")])?;
                let hu_opt =
                    cpu_load_opt_mat_any(gguf, &[&format!("blk.{ml}.nextn.hc_head_up.weight")])?;
                let hnorm_opt = if gguf
                    .tensors
                    .contains_key(&format!("blk.{ml}.nextn.hc_head_norm.weight"))
                {
                    Some(cpu_load_hc_norm_any(
                        gguf,
                        &[&format!("blk.{ml}.nextn.hc_head_norm.weight")],
                        h,
                        hc,
                    )?)
                } else {
                    None
                };
                Some(CpuQwen4Mtp {
                    enorm: read_f32_vector(gguf, &format!("blk.{ml}.nextn.enorm.weight"))?,
                    hnorm: cpu_load_hc_norm_any(
                        gguf,
                        &[&format!("blk.{ml}.nextn.hnorm.weight")],
                        h,
                        hc,
                    )?,
                    eh_proj: cpu_load_matrix(gguf, &eh_proj_name)?,
                    hc_head_norm: hnorm_opt,
                    hc_head_down: hn_opt.as_ref().map(|v| v.0.clone()),
                    hc_head_down_rows: hn_opt.as_ref().map_or(hc_head_down_rows, |v| v.1),
                    hc_head_up: hu_opt.as_ref().map(|v| v.0.clone()),
                    hc_head_up_rows: hu_opt.as_ref().map_or(hc_head_up_rows, |v| v.1),
                    attn_hc: cpu_load_hc_mix(
                        gguf,
                        &format!("blk.{ml}.nextn.hc_attn"),
                        Some(&format!("blk.{ml}.hc_attn")),
                        &cfg,
                    )?,
                    attn: cpu_load_qsa(gguf, ml)?,
                    ffn_hc: cpu_load_hc_mix(
                        gguf,
                        &format!("blk.{ml}.nextn.hc_ffn"),
                        Some(&format!("blk.{ml}.hc_ffn")),
                        &cfg,
                    )?,
                    ffn: cpu_load_qwen4_moe(gguf, ml, cfg.n_experts)?,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            cfg,
            token_embd,
            output,
            per_layer_tok_embd,
            per_layer_tok_embd_scale,
            hc_head_norm,
            hc_head_down,
            hc_head_down_rows,
            hc_head_up,
            hc_head_up_rows,
            layers,
            mtp,
        })
    }

    fn cpu_hc_mix(
        streams: &[f32],
        mix: &CpuQwen4HcMix,
        batch: usize,
        hc: usize,
        h: usize,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let hc_dim = hc * h;
        let mut xn = vec![0.0f32; batch * hc_dim];
        for t in 0..batch {
            for s in 0..hc {
                let r_off = (t * hc + s) * h;
                let w = &mix.norm[s * h..(s + 1) * h];
                let rn = cpu_rms_norm(&streams[r_off..r_off + h], w, eps);
                xn[r_off..r_off + h].copy_from_slice(&rn);
            }
        }
        let lr = mix.down_rows;
        let inv_hc = 1.0 / (hc as f32);
        let (mut lo, inj) = if let Some(di) = &mix.down_inject {
            let mut li = cpu_matmul(&xn, di, batch, lr + hc, hc_dim);
            for v in &mut li {
                *v *= inv_hc;
            }
            let mut l = vec![0.0f32; batch * lr];
            let mut j = vec![0.0f32; batch * hc];
            for t in 0..batch {
                l[t * lr..(t + 1) * lr].copy_from_slice(&li[t * (lr + hc)..t * (lr + hc) + lr]);
                j[t * hc..(t + 1) * hc]
                    .copy_from_slice(&li[t * (lr + hc) + lr..(t + 1) * (lr + hc)]);
            }
            (l, j)
        } else {
            let d = mix.down.as_ref().unwrap();
            let mut l = cpu_matmul(&xn, d, batch, lr, hc_dim);
            for v in &mut l {
                *v *= inv_hc;
            }
            let mut j = if let Some(iw) = &mix.inject {
                cpu_matmul(&xn, iw, batch, hc, hc_dim)
            } else {
                vec![0.0f32; batch * hc]
            };
            for v in &mut j {
                *v *= inv_hc;
            }
            (l, j)
        };
        for v in &mut lo {
            *v = *v * cpu_sigmoid(*v);
        }
        let gate = cpu_matmul(&lo, &mix.up, batch, mix.up_rows, lr);
        let full_ch = mix.up_rows == hc_dim;
        let mut cur = vec![0.0f32; batch * h];
        for t in 0..batch {
            for d in 0..h {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let g = if full_ch {
                        gate[(t * hc + s) * h + d]
                    } else {
                        gate[t * hc + s]
                    };
                    acc += xn[(t * hc + s) * h + d] * cpu_sigmoid(g);
                }
                cur[t * h + d] = acc * inv_hc;
            }
        }
        (cur, inj)
    }

    fn cpu_hc_inject(
        streams: &mut [f32],
        block_out: &[f32],
        inj: &[f32],
        batch: usize,
        hc: usize,
        h: usize,
    ) {
        for t in 0..batch {
            for s in 0..hc {
                let w = 2.0 * cpu_sigmoid(inj[t * hc + s]);
                let off = (t * hc + s) * h;
                for d in 0..h {
                    streams[off + d] += block_out[t * h + d] * w;
                }
            }
        }
    }

    fn cpu_run_moe(&self, moe: &CpuQwen4Moe, cur: &[f32], batch: usize) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let n_exp = self.cfg.n_experts;
        let d_ff = self.cfg.expert_intermediate_size;
        let k_used = self.cfg.n_experts_used.min(n_exp);
        let logits = cpu_matmul(cur, &moe.router, batch, n_exp, h);
        let mut out = vec![0.0f32; batch * h];

        for t in 0..batch {
            let row_l = &logits[t * n_exp..(t + 1) * n_exp];
            let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row_l.iter().map(|&v| (v - mx).exp()).collect();
            let sm: f32 = exps.iter().sum();
            let mut scored: Vec<(usize, f32)> =
                exps.iter().enumerate().map(|(i, &e)| (i, e / sm)).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let wsum: f32 = scored[..k_used].iter().map(|&(_, w)| w).sum();
            let scale = self.cfg.frontier.expert_weights_scale;
            for &(ex, w) in &scored[..k_used] {
                let ew = if self.cfg.frontier.expert_weights_norm && k_used > 1 {
                    (w / wsum.max(1e-9)) * scale
                } else {
                    w * scale
                };
                let g = cpu_matmul(&cur[t * h..(t + 1) * h], &moe.gate_exps[ex], 1, d_ff, h);
                let u = cpu_matmul(&cur[t * h..(t + 1) * h], &moe.up_exps[ex], 1, d_ff, h);
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| gv * cpu_sigmoid(gv) * uv)
                    .collect();
                let d_out = cpu_matmul(&act, &moe.down_exps[ex], 1, h, d_ff);
                for d in 0..h {
                    out[t * h + d] += ew * d_out[d];
                }
            }
            if let Some((sg, su, sd, sgi)) = &moe.shared {
                let s_inter = sg.len() / h;
                let g = cpu_matmul(&cur[t * h..(t + 1) * h], sg, 1, s_inter, h);
                let u = cpu_matmul(&cur[t * h..(t + 1) * h], su, 1, s_inter, h);
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| gv * cpu_sigmoid(gv) * uv)
                    .collect();
                let mut d_out = cpu_matmul(&act, sd, 1, h, s_inter);
                if let Some(gi) = sgi {
                    let dot: f32 = cur[t * h..(t + 1) * h]
                        .iter()
                        .zip(gi.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let sig = cpu_sigmoid(dot);
                    for v in &mut d_out {
                        *v *= sig;
                    }
                }
                for d in 0..h {
                    out[t * h + d] += d_out[d];
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_run_qsa(
        &self,
        attn: &CpuQwen4Attn,
        cur: &[f32],
        batch: usize,
        layer_idx: usize,
        k_acc: &mut Vec<f32>,
        v_acc: &mut Vec<f32>,
        ik_raw_acc: &mut Vec<f32>,
    ) -> Vec<f32> {
        let CpuQwen4Attn::Qsa {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            index_q_proj,
            index_k_proj,
            index_q_norm,
            index_k_norm,
        } = attn
        else {
            unreachable!();
        };
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let eps = self.cfg.rms_norm_eps;
        let q4 = &self.cfg.frontier.qwen4;
        let rot_dim = self.cfg.frontier.rope_dim.min(hd);
        let neox = self.cfg.rope_neox;
        let pos_start = k_acc.len() / kvdim;

        let q_full = cpu_matmul(cur, wq, batch, 2 * qdim, self.cfg.hidden_size);
        let mut q = vec![0.0f32; batch * qdim];
        let mut q_gate = vec![0.0f32; batch * qdim];
        for t in 0..batch {
            for h_i in 0..nh {
                let src = (t * nh + h_i) * 2 * hd;
                let dst = (t * nh + h_i) * hd;
                q[dst..dst + hd].copy_from_slice(&q_full[src..src + hd]);
                q_gate[dst..dst + hd].copy_from_slice(&q_full[src + hd..src + 2 * hd]);
            }
        }
        let mut k = cpu_matmul(cur, wk, batch, kvdim, self.cfg.hidden_size);
        let v = cpu_matmul(cur, wv, batch, kvdim, self.cfg.hidden_size);

        for t in 0..batch {
            let pos = pos_start + t;
            for h_i in 0..nh {
                let sl = &mut q[(t * nh + h_i) * hd..(t * nh + h_i + 1) * hd];
                let n = cpu_rms_norm(sl, q_norm, eps);
                sl.copy_from_slice(&n);
                cpu_rope_ex(sl, pos, rot_dim, 0, self.cfg.rope_theta, neox, false, None);
            }
            for kh in 0..nkv {
                let sl = &mut k[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
                let n = cpu_rms_norm(sl, k_norm, eps);
                sl.copy_from_slice(&n);
                cpu_rope_ex(sl, pos, rot_dim, 0, self.cfg.rope_theta, neox, false, None);
            }
        }
        k_acc.extend_from_slice(&k);
        v_acc.extend_from_slice(&v);

        let total_len = pos_start + batch;
        let idx_dim = q4.qsa_indexer_dim;
        let n_idx_h = q4.qsa_indexer_heads;
        let ratio = q4.compress_ratio_for_layer(layer_idx);
        let pooled_masks: Option<Vec<Vec<usize>>> = if let (Some(iqw), Some(ikw)) =
            (index_q_proj, index_k_proj)
        {
            let ik_new = cpu_matmul(cur, ikw, batch, idx_dim, self.cfg.hidden_size);
            ik_raw_acc.extend_from_slice(&ik_new);

            let n_pools = total_len / ratio;
            if total_len > q4.qsa_top_k {
                let mut iq = cpu_matmul(cur, iqw, batch, n_idx_h * idx_dim, self.cfg.hidden_size);
                for t in 0..batch {
                    for ih in 0..n_idx_h {
                        let sl =
                            &mut iq[(t * n_idx_h + ih) * idx_dim..(t * n_idx_h + ih + 1) * idx_dim];
                        if let Some(qnw) = index_q_norm {
                            let rn = cpu_rms_norm(sl, qnw, eps);
                            sl.copy_from_slice(&rn);
                        }
                        cpu_rope_ex(
                            sl,
                            pos_start + t,
                            rot_dim.min(idx_dim),
                            0,
                            self.cfg.rope_theta,
                            neox,
                            false,
                            None,
                        );
                    }
                }

                // Pool FIRST, then k_norm + RoPE at blk * ratio (exact qwen4exp.cpp order)
                let mut pools = vec![0.0f32; n_pools * idx_dim];
                for b in 0..n_pools {
                    for d in 0..idx_dim {
                        let mut sum = 0.0f32;
                        for r in 0..ratio {
                            sum += ik_raw_acc[(b * ratio + r) * idx_dim + d];
                        }
                        pools[b * idx_dim + d] = sum / (ratio as f32);
                    }
                    let sl = &mut pools[b * idx_dim..(b + 1) * idx_dim];
                    if let Some(knw) = index_k_norm {
                        let rn = cpu_rms_norm(sl, knw, eps);
                        sl.copy_from_slice(&rn);
                    }
                    cpu_rope_ex(
                        sl,
                        b * ratio,
                        rot_dim.min(idx_dim),
                        0,
                        self.cfg.rope_theta,
                        neox,
                        false,
                        None,
                    );
                }

                let inv_sd = 1.0 / (idx_dim as f32).sqrt();
                let n_top_pools = (q4.qsa_top_k / ratio).max(1);
                let tail_start = n_pools * ratio;
                let mut masks = Vec::with_capacity(batch);
                for t in 0..batch {
                    let pos_q = pos_start + t;
                    let mut scores = Vec::with_capacity(n_pools);
                    for p in 0..n_pools {
                        if (p + 1) * ratio > pos_q + 1 {
                            scores.push(-1.0e30f32);
                            continue;
                        }
                        let mut s = 0.0f32;
                        for ih in 0..n_idx_h {
                            let qh =
                                &iq[(t * n_idx_h + ih) * idx_dim..(t * n_idx_h + ih + 1) * idx_dim];
                            let kh = &pools[p * idx_dim..(p + 1) * idx_dim];
                            let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                            s += dot.max(0.0);
                        }
                        scores.push(s * inv_sd);
                    }
                    let mut chosen = Vec::new();
                    for p in indexer::select_top_k_indices(&scores, n_top_pools) {
                        for r in 0..ratio {
                            let p_idx = p * ratio + r;
                            if p_idx <= pos_q {
                                chosen.push(p_idx);
                            }
                        }
                    }
                    for p_idx in tail_start..=pos_q {
                        if !chosen.contains(&p_idx) {
                            chosen.push(p_idx);
                        }
                    }
                    chosen.sort_unstable();
                    chosen.dedup();
                    masks.push(chosen);
                }
                Some(masks)
            } else {
                None
            }
        } else {
            None
        };

        let attn_scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());
        let gqa = (nh / nkv).max(1);
        let mut attn_out = vec![0.0f32; batch * qdim];
        for t in 0..batch {
            let pos_q = pos_start + t;
            let allowed: Vec<usize> = if let Some(ref m) = pooled_masks {
                m[t].clone()
            } else {
                (0..=pos_q).collect()
            };
            for h_i in 0..nh {
                let kh = h_i / gqa;
                let qv = &q[(t * nh + h_i) * hd..(t * nh + h_i + 1) * hd];
                let mut scores = Vec::with_capacity(allowed.len());
                let mut mx = f32::NEG_INFINITY;
                for &kp in &allowed {
                    let kv_sl = &k_acc[(kp * nkv + kh) * hd..(kp * nkv + kh + 1) * hd];
                    let sc =
                        qv.iter().zip(kv_sl.iter()).map(|(a, b)| a * b).sum::<f32>() * attn_scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sm: f32 = exps.iter().sum();
                let out_sl = &mut attn_out[(t * nh + h_i) * hd..(t * nh + h_i + 1) * hd];
                for (&ev, &kp) in exps.iter().zip(&allowed) {
                    let p = ev / sm;
                    let vv = &v_acc[(kp * nkv + kh) * hd..(kp * nkv + kh + 1) * hd];
                    for d in 0..hd {
                        out_sl[d] += p * vv[d];
                    }
                }
            }
        }
        let gated: Vec<f32> = attn_out
            .iter()
            .zip(q_gate.iter())
            .map(|(&a, &g)| a * cpu_sigmoid(g))
            .collect();
        cpu_matmul(&gated, wo, batch, self.cfg.hidden_size, qdim)
    }

    pub fn forward_with_mtp(
        &self,
        tokens: &[u32],
        next_tok: Option<u32>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let q4 = &self.cfg.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let hc_dim = hc * h;
        let eps = self.cfg.rms_norm_eps;
        let mut streams = vec![0.0f32; batch * hc_dim];
        for (t, &tok) in tokens.iter().enumerate() {
            let te = &self.token_embd[(tok as usize) * h..((tok as usize) + 1) * h];
            for s in 0..hc {
                streams[(t * hc + s) * h..(t * hc + s + 1) * h].copy_from_slice(te);
            }
        }

        let ple_emb = self.per_layer_tok_embd.as_ref().map(|(tbl, col_dim)| {
            let idx = compute_ngram_hash_indices(
                &[],
                tokens,
                None,
                q4.ple_ngram_size,
                q4.ple_n_heads,
                q4.ple_heads_per_ngram,
                &q4.ple_multipliers,
                &q4.ple_vocab_sizes,
                &q4.ple_offsets,
                q4.ple_pad_token(),
            );
            let mut gathered = vec![0.0f32; batch * q4.ple_n_heads * col_dim];
            for (i, &row) in idx.iter().enumerate() {
                let r = row as usize;
                for c in 0..*col_dim {
                    gathered[i * col_dim + c] =
                        tbl[r * col_dim + c] * self.per_layer_tok_embd_scale;
                }
            }
            (gathered, *col_dim)
        });

        for (il, layer) in self.layers.iter().enumerate() {
            if let (Some(ple), Some((pemb, pcols))) = (&layer.ple, &ple_emb) {
                let key = cpu_matmul(pemb, &ple.key, batch, hc_dim, q4.ple_n_heads * pcols);
                let val = cpu_matmul(pemb, &ple.value, batch, h, q4.ple_n_heads * pcols);
                let mut key_n = vec![0.0f32; batch * hc_dim];
                let mut qry_n = vec![0.0f32; batch * hc_dim];
                for i in 0..batch * hc {
                    let s = i % hc;
                    key_n[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &key[i * h..(i + 1) * h],
                        &ple.norm_key[s * h..(s + 1) * h],
                        eps,
                    ));
                    qry_n[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &streams[i * h..(i + 1) * h],
                        &ple.norm_query[s * h..(s + 1) * h],
                        eps,
                    ));
                }
                let inv_sh = 1.0 / (h as f32).sqrt();
                let mut gated = vec![0.0f32; batch * hc_dim];
                for t in 0..batch {
                    for s in 0..hc {
                        let off = (t * hc + s) * h;
                        let dot: f32 = key_n[off..off + h]
                            .iter()
                            .zip(&qry_n[off..off + h])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * inv_sh;
                        let sig = cpu_sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
                        for d in 0..h {
                            gated[off + d] = val[t * h + d] * sig;
                        }
                    }
                }
                let mut conv_in = vec![0.0f32; batch * hc_dim];
                for i in 0..batch * hc {
                    let s = i % hc;
                    conv_in[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &gated[i * h..(i + 1) * h],
                        &ple.norm_conv[s * h..(s + 1) * h],
                        eps,
                    ));
                }
                let kern = q4.ple_conv_kernel;
                let dil = q4.ple_ngram_size;
                let mut conv_out = vec![0.0f32; batch * hc_dim];
                for t in 0..batch {
                    for c in 0..hc_dim {
                        let mut acc = 0.0f32;
                        for k in 0..kern {
                            let lag = (kern - 1 - k) * dil;
                            let xv = if t >= lag {
                                conv_in[(t - lag) * hc_dim + c]
                            } else {
                                0.0
                            };
                            acc += xv * ple.conv1d[c * kern + k];
                        }
                        conv_out[t * hc_dim + c] = acc * cpu_sigmoid(acc);
                    }
                }
                for i in 0..batch * hc_dim {
                    streams[i] += gated[i] + conv_out[i];
                }
            }

            let (cur, inj) = Self::cpu_hc_mix(&streams, &layer.attn_hc, batch, hc, h, eps);
            let attn_out = match &layer.attn {
                CpuQwen4Attn::Linear {
                    wqkv,
                    wqkv_gate,
                    ssm_beta,
                    ssm_alpha,
                    ssm_dt,
                    ssm_a,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                } => {
                    let dk = q4.ssm_d_k;
                    let dv = q4.ssm_d_v;
                    let nkh = q4.ssm_k_heads;
                    let nvh = q4.ssm_v_heads;
                    let conv_ch = dk * nkh * 2 + dv * nvh;
                    let val_dim = dv * nvh;
                    let d_conv = q4.ssm_d_conv;
                    let qkv = cpu_matmul(&cur, wqkv, batch, conv_ch, h);
                    let z = cpu_matmul(&cur, wqkv_gate, batch, val_dim, h);
                    let b_raw = cpu_matmul(&cur, ssm_beta, batch, nvh, h);
                    let a_raw = cpu_matmul(&cur, ssm_alpha, batch, nvh, h);

                    let mut conv_out = vec![0.0f32; batch * conv_ch];
                    for t in 0..batch {
                        for c in 0..conv_ch {
                            let mut acc = 0.0f32;
                            for k in 0..d_conv {
                                let lag = d_conv - 1 - k;
                                let xv = if t >= lag {
                                    qkv[(t - lag) * conv_ch + c]
                                } else {
                                    0.0
                                };
                                acc += xv * ssm_conv1d[c * d_conv + k];
                            }
                            conv_out[t * conv_ch + c] = acc * cpu_sigmoid(acc);
                        }
                    }

                    let mut state = vec![0.0f32; nvh * dk * dv];
                    let mut dn_out = vec![0.0f32; batch * val_dim];
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    for t in 0..batch {
                        let row = &conv_out[t * conv_ch..(t + 1) * conv_ch];
                        let kdim_t = nkh * dk;
                        let mut q_tok = vec![0.0f32; kdim_t];
                        let mut k_tok = vec![0.0f32; kdim_t];
                        for kh in 0..nkh {
                            q_tok[kh * dk..(kh + 1) * dk]
                                .copy_from_slice(&cpu_l2_norm(&row[kh * dk..(kh + 1) * dk], eps));
                            k_tok[kh * dk..(kh + 1) * dk].copy_from_slice(&cpu_l2_norm(
                                &row[kdim_t + kh * dk..kdim_t + (kh + 1) * dk],
                                eps,
                            ));
                        }
                        let v_tok = &row[2 * kdim_t..];
                        for vh in 0..nvh {
                            let kh = vh % nkh;
                            let beta_v = cpu_sigmoid(b_raw[t * nvh + vh]);
                            let a_in = a_raw[t * nvh + vh] + ssm_dt[vh];
                            let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                            let decay = (sp * ssm_a[vh]).exp();
                            let sb = vh * dk * dv;
                            for j in 0..dv {
                                let mut pred = 0.0f32;
                                for i in 0..dk {
                                    state[sb + i * dv + j] *= decay;
                                    pred += state[sb + i * dv + j] * k_tok[kh * dk + i];
                                }
                                let delta = beta_v * (v_tok[vh * dv + j] - pred);
                                let mut y = 0.0f32;
                                for i in 0..dk {
                                    state[sb + i * dv + j] += k_tok[kh * dk + i] * delta;
                                    y += state[sb + i * dv + j] * (q_tok[kh * dk + i] * q_scale);
                                }
                                dn_out[t * val_dim + vh * dv + j] = y;
                            }
                            let rn = cpu_rms_norm(
                                &dn_out[t * val_dim + vh * dv..t * val_dim + (vh + 1) * dv],
                                ssm_norm,
                                eps,
                            );
                            for j in 0..dv {
                                let zv = z[t * val_dim + vh * dv + j];
                                dn_out[t * val_dim + vh * dv + j] = rn[j] * cpu_sigmoid(zv);
                            }
                        }
                    }
                    cpu_matmul(&dn_out, ssm_out, batch, h, val_dim)
                }
                CpuQwen4Attn::Qsa { .. } => {
                    let mut ka = Vec::new();
                    let mut va = Vec::new();
                    let mut ik = Vec::new();
                    self.cpu_run_qsa(&layer.attn, &cur, batch, il, &mut ka, &mut va, &mut ik)
                }
            };
            Self::cpu_hc_inject(&mut streams, &attn_out, &inj, batch, hc, h);

            let (cur_f, inj_f) = Self::cpu_hc_mix(&streams, &layer.ffn_hc, batch, hc, h, eps);
            let ffn_out = self.cpu_run_moe(&layer.ffn, &cur_f, batch);
            Self::cpu_hc_inject(&mut streams, &ffn_out, &inj_f, batch, hc, h);
        }

        let last_streams = &streams[(batch - 1) * hc * h..batch * hc * h];
        let head_mix = CpuQwen4HcMix {
            norm: self.hc_head_norm.clone(),
            down: Some(self.hc_head_down.clone()),
            down_rows: self.hc_head_down_rows,
            up: self.hc_head_up.clone(),
            up_rows: self.hc_head_up_rows,
            inject: None,
            down_inject: None,
        };
        let (head_cur, _) = Self::cpu_hc_mix(last_streams, &head_mix, 1, hc, h, eps);
        let logits = cpu_matmul(&head_cur, &self.output, 1, self.cfg.vocab_size, h);

        let mtp_logits = if let (Some(nt), Some(mtp)) = (next_tok, &self.mtp) {
            let te = &self.token_embd[(nt as usize) * h..((nt as usize) + 1) * h];
            let en = cpu_rms_norm(te, &mtp.enorm, eps);
            let mut eh_in = vec![0.0f32; hc * 2 * h];
            for s in 0..hc {
                let hr = cpu_rms_norm(
                    &last_streams[s * h..(s + 1) * h],
                    &mtp.hnorm[s * h..(s + 1) * h],
                    eps,
                );
                eh_in[s * 2 * h..s * 2 * h + h].copy_from_slice(&en);
                eh_in[s * 2 * h + h..(s + 1) * 2 * h].copy_from_slice(&hr);
            }
            let mut mstreams = cpu_matmul(&eh_in, &mtp.eh_proj, hc, h, 2 * h);
            let (mc, mi) = Self::cpu_hc_mix(&mstreams, &mtp.attn_hc, 1, hc, h, eps);
            let mut ka = Vec::new();
            let mut va = Vec::new();
            let mut ik = Vec::new();
            let mao = self.cpu_run_qsa(
                &mtp.attn,
                &mc,
                1,
                self.cfg.n_layers,
                &mut ka,
                &mut va,
                &mut ik,
            );
            Self::cpu_hc_inject(&mut mstreams, &mao, &mi, 1, hc, h);
            let (mcf, mif) = Self::cpu_hc_mix(&mstreams, &mtp.ffn_hc, 1, hc, h, eps);
            let mfo = self.cpu_run_moe(&mtp.ffn, &mcf, 1);
            Self::cpu_hc_inject(&mut mstreams, &mfo, &mif, 1, hc, h);
            let mtp_head_mix = CpuQwen4HcMix {
                norm: mtp
                    .hc_head_norm
                    .clone()
                    .unwrap_or_else(|| self.hc_head_norm.clone()),
                down: Some(
                    mtp.hc_head_down
                        .clone()
                        .unwrap_or_else(|| self.hc_head_down.clone()),
                ),
                down_rows: mtp.hc_head_down_rows,
                up: mtp
                    .hc_head_up
                    .clone()
                    .unwrap_or_else(|| self.hc_head_up.clone()),
                up_rows: mtp.hc_head_up_rows,
                inject: None,
                down_inject: None,
            };
            let (mh, _) = Self::cpu_hc_mix(&mstreams, &mtp_head_mix, 1, hc, h, eps);
            Some(cpu_matmul(&mh, &self.output, 1, self.cfg.vocab_size, h))
        } else {
            None
        };

        (logits, mtp_logits)
    }
}
