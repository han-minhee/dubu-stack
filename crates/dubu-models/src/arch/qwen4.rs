use std::time::Instant;

use dubu_core::{DubuShardFile, TargetFamily};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, moe,
    norm, rope, sampling, uma_quant_kernels,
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
    cpu_sigmoid, load_matrix, load_opt_matrix, load_packed_moe_proj, signed_sqrt_dot_gate,
    split_deltanet_qkv,
};
use crate::config::{ModelConfig, ModelError, Result};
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
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub per_layer_tok_embd_scale: f32,
    pub hc_head_norm: GpuBuffer,
    pub hc_head_down: WeightMatrix,
    pub hc_head_up: WeightMatrix,
    pub mtp: Option<Qwen4MtpWeights>,
}

impl Qwen4Weights {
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
}

fn load_matrix_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_matrix(dev, gguf, name, opts, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required matrix tensor: {}",
        names.join(" | ")
    )))
}

fn load_opt_matrix_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_matrix(dev, gguf, name, opts, bytes);
        }
    }
    Ok(None)
}

fn load_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let v = read_f32_vector(gguf, name)?;
            *bytes += (v.len() * 4) as u64;
            return Ok(dev.create_f32(&v));
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required vector tensor: {}",
        names.join(" | ")
    )))
}

fn load_opt_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let v = read_f32_vector(gguf, name)?;
            *bytes += (v.len() * 4) as u64;
            return Ok(Some(dev.create_f32(&v)));
        }
    }
    Ok(None)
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

fn load_qwen4_ffn(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4FfnWeights> {
    let n_exp = cfg.n_experts;
    let router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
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
    let shared = match (gate_sh, up_sh, down_sh) {
        (Some(gate), Some(up), Some(down)) => {
            let gate_inp = load_1d_or_matrix_opt(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                cfg.hidden_size,
                opts,
                bytes,
            )?;
            Some(Qwen4SharedExpertWeights {
                gate,
                up,
                down,
                gate_inp,
            })
        }
        _ => None,
    };
    Ok(Qwen4FfnWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
    })
}

pub fn load_qwen4_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let h = cfg.hidden_size;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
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
            let qkv_gate = load_opt_matrix(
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

            let beta_alpha = load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ssm_beta_alpha.weight"),
                opts,
                bytes,
            )?;
            let (ssm_beta, ssm_alpha) = if beta_alpha.is_some() {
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
        let ffn = load_qwen4_ffn(dev, gguf, l, cfg, opts, bytes)?;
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
        layers.push(Qwen4LayerWeights {
            attn_hc,
            attn,
            ffn_hc,
            ffn,
            ple,
        });
    }

    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any_with_opts(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
    )?;
    let per_layer_tok_embd_scale = if gguf.tensors.contains_key("per_layer_token_embd.scale") {
        read_f32_vector(gguf, "per_layer_token_embd.scale")?
            .into_iter()
            .next()
            .unwrap_or(1.0)
    } else {
        1.0
    };

    let hc_head_norm = load_hc_norm_any(
        dev,
        gguf,
        &["output_hc_norm.weight", "hc_head_norm.weight"],
        h,
        hc,
        bytes,
    )?;
    let hc_head_down = load_matrix_any(
        dev,
        gguf,
        &["output_hc_down.weight", "hc_head_down.weight"],
        opts,
        bytes,
    )?;
    let hc_head_up = load_matrix_any(
        dev,
        gguf,
        &["output_hc_up.weight", "hc_head_up.weight"],
        opts,
        bytes,
    )?;

    let mtp = if q4.has_mtp {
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
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
        hc_head_norm,
        hc_head_down,
        hc_head_up,
        mtp,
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
            "unsupported 1D dubu-shard dtype {other:?} for {name}"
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
        "missing required dubu-shard matrix: {}",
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
        "missing required dubu-shard vector: {}",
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
        "missing required dubu-shard HC norm: {}",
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

fn load_shard_qwen4_ffn(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<Qwen4FfnWeights> {
    let router =
        load_shard_matrix_advise(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
    let g_name = format!("blk.{l}.ffn_gate_exps.weight");
    let u_name = format!("blk.{l}.ffn_up_exps.weight");
    let d_name = format!("blk.{l}.ffn_down_exps.weight");
    let gate_exps = load_shard_packed_moe(dev, shard, &g_name, bytes)?;
    shard.advise_dontneed_tensor(&g_name);
    let up_exps = load_shard_packed_moe(dev, shard, &u_name, bytes)?;
    shard.advise_dontneed_tensor(&u_name);
    let down_exps = load_shard_packed_moe(dev, shard, &d_name, bytes)?;
    shard.advise_dontneed_tensor(&d_name);
    let gate_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_gate_shexp.weight"), bytes)?;
    let up_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_up_shexp.weight"), bytes)?;
    let down_sh =
        load_shard_opt_matrix_advise(dev, shard, &format!("blk.{l}.ffn_down_shexp.weight"), bytes)?;
    let shared = match (gate_sh, up_sh, down_sh) {
        (Some(gate), Some(up), Some(down)) => {
            let gate_inp = load_shard_1d_or_matrix_opt(
                dev,
                shard,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                cfg.hidden_size,
                bytes,
            )?;
            Some(Qwen4SharedExpertWeights {
                gate,
                up,
                down,
                gate_inp,
            })
        }
        _ => None,
    };
    Ok(Qwen4FfnWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
    })
}

pub fn load_qwen4_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    dev.with_persistent_allocations(|| -> Result<Qwen4Weights> {
        let q4 = &cfg.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let h = cfg.hidden_size;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_hc =
                load_shard_hc_mix(dev, shard, &format!("blk.{l}.hc_attn"), None, cfg, bytes)?;
            let attn = if q4.is_recurrent_layer(l) {
                let qkv_gate = load_shard_opt_matrix_advise(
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
                let beta_alpha = load_shard_opt_matrix_advise(
                    dev,
                    shard,
                    &format!("blk.{l}.ssm_beta_alpha.weight"),
                    bytes,
                )?;
                let (ssm_beta, ssm_alpha) = if beta_alpha.is_some() {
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
            let ffn = load_shard_qwen4_ffn(dev, shard, l, cfg, bytes)?;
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
            layers.push(Qwen4LayerWeights {
                attn_hc,
                attn,
                ffn_hc,
                ffn,
                ple,
            });
        }

        let per_layer_tok_embd = HostEmbeddingTable::load_shard_opt_any_with_opts(
            shard,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
            &opts.ssd_offload,
        )?;
        let per_layer_tok_embd_scale = if shard.has_tensor("per_layer_token_embd.scale") {
            read_shard_f32_vec(shard, "per_layer_token_embd.scale")?
                .into_iter()
                .next()
                .unwrap_or(1.0)
        } else {
            1.0
        };

        let hc_head_norm = load_shard_hc_norm_any(
            dev,
            shard,
            &["output_hc_norm.weight", "hc_head_norm.weight"],
            h,
            hc,
            bytes,
        )?;
        let hc_head_down = load_shard_matrix_any(
            dev,
            shard,
            &["output_hc_down.weight", "hc_head_down.weight"],
            bytes,
        )?;
        let hc_head_up = load_shard_matrix_any(
            dev,
            shard,
            &["output_hc_up.weight", "hc_head_up.weight"],
            bytes,
        )?;

        let mtp = if q4.has_mtp {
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
            per_layer_tok_embd,
            per_layer_tok_embd_scale,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            mtp,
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
    let hc_dim = hc * h;
    let hc_lr = mix.hc_lr;

    if let Some(di) = &mix.down_inject {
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
        let use_b1_q8 = batch == 1 && dev.supports_f16 && mix.up.can_gemv_q8_0_b1();
        let use_prefill_q8 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_cmma_i8_i32
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let need_up_q8 = use_b1_q8 || use_prefill_q8;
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
        let can_q8_cur =
            emit_q8_1_cur && h.is_multiple_of(32) && (dev.supports_f16 || dev.supports_cmma_i8_i32);
        if use_prefill_q8
            && mix.full_channel_gate
            && h.is_multiple_of(128)
            && hc_lr.is_multiple_of(64)
            && dev.profile.plane_dim == 64
            && matches!(
                dev.profile.family,
                TargetFamily::AmdRdnaUma | TargetFamily::QualcommAdreno
            )
            && dev.supports_cmma_i8_i32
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
            return;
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
            gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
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
                hc,
                h,
                hc_lr,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            let _ = hc_dim;
            return;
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
    if !xn_ready {
        let quant_xn = h.is_multiple_of(32)
            && ((batch == 1 && dev.supports_f16)
                || (batch > dev.profile.dense_gemv_max_batch.min(8)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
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
    }
    gpu_q4_hc_mix_from_xn(
        dev,
        mix,
        batch,
        hc,
        h,
        want_inject,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
    );
}

#[allow(clippy::too_many_arguments)]
fn gpu_run_qsa_layer_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    qsa: &Qwen4AttnWeights,
    layer_idx: usize,
    batch: usize,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    cur_already_q8_1: bool,
    scratch: &mut ExecutionScratch,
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
    let reuse_q8 = cur_already_q8_1 || (batch == 1 && dev.supports_f16 && wq.can_gemv_q8_0_b1());
    if wq.expects_fwht_input()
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
        if cur_already_q8_1 && batch == 1 && dev.supports_f16 && wq.can_gemv_q8_0_b1() {
            wq.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.gate);
        } else if cur_already_q8_1 {
            wq.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else {
            wq.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        }

        for (w_mat, out_buf) in [(wk, &scratch.k), (wv, &scratch.v)] {
            if reuse_q8 && batch == 1 && dev.supports_f16 && w_mat.can_gemv_q8_0_b1() {
                w_mat.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    out_buf,
                );
            } else if reuse_q8 {
                w_mat.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                );
            } else {
                w_mat.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                );
            }
        }
    }

    // Fused split(Q_and_gate) + Q/K RMSNorm + NeoX RoPE + Paged KV Write (replaces split_interleaved_q_gate + fused_rope_kv_write_ex)
    rope::fused_qwen4_qsa_qkv_norm_rope_kv_write(
        dev,
        &scratch.gate,
        &scratch.k,
        &scratch.v,
        &scratch.q,
        &scratch.q4_q_gate,
        Some(q_norm),
        Some(k_norm),
        &seq.gpu_table,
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

    // Maintain pooled indexer keys cleanly (even if dense path skips scoring).
    let ratio = q4.compress_ratio_for_layer(layer_idx);
    let idx_dim = q4.qsa_indexer_dim;
    let n_idx_h = q4.qsa_indexer_heads;
    let n_top_pools = (q4.qsa_top_k / ratio).max(1);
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
        let alloc_raw = total_len.next_power_of_two().max(512) * idx_dim;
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
        let alloc_pools = (total_len.next_power_of_two().max(512) / ratio + 1) * idx_dim;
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

    let scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    if use_sparse_mask {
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
        let n_top_pools = (q4.qsa_top_k / ratio).max(1);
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
        attention::sparse_flash_attention(
            dev,
            &scratch.q,
            &seq.gpu_table,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            &scratch.q4_qsa_sel_pos,
            &scratch.q4_qsa_sel_cnt,
            &scratch.attn_out,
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

    if batch == 1 && dev.supports_f16 && wo.can_gemv_q8_0_b1() && qdim.is_multiple_of(32) {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            None,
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
            None,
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
    } else {
        activation::sigmoid_mul(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            &scratch.q,
            batch * qdim,
        );
        wo.linear_with_q8_1(
            dev,
            &scratch.q,
            &scratch.q4_block_out,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_run_qwen4_ffn_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
) {
    let h = cfg.hidden_size;
    let n_exp = ffn.gate_exps.n_experts();
    let d_ff = ffn.gate_exps.rows_per_expert();
    let k_used = cfg.n_experts_used.min(n_exp).max(1);
    let scale = cfg.frontier.expert_weights_scale;
    let renorm = cfg.frontier.expert_weights_norm;

    // 1. Router logits -> 100% GPU top-k softmax
    let t_rt = profile.as_ref().map(|_| {
        let _ = dev.sync();
        Instant::now()
    });
    if cur_already_q8_1 && batch == 1 && dev.supports_f16 && ffn.router.can_gemv_q8_0_b1() {
        ffn.router.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.moe_router_logits,
        );
    } else {
        ffn.router.linear_with_q8_1(
            dev,
            &scratch.q4_cur,
            &scratch.moe_router_logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
        );
    }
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
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_rt) {
        let _ = dev.sync();
        prof.moe_router_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Shared expert (SwiGLU + scalar gate logit)
    let t_sh = profile.as_ref().map(|_| Instant::now());
    let shared_opt = if let Some(sh) = &ffn.shared {
        let use_fused_b1 = batch == 1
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
            activation::fused_swiglu(
                dev,
                &scratch.gate,
                &scratch.up,
                &scratch.gate,
                batch * sh.gate.rows(),
            );
            sh.down.linear_with_q8_1(
                dev,
                &scratch.gate,
                &scratch.q4_moe_sh_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
        } else {
            if cur_already_q8_1 {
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
                sh.gate.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    batch,
                );
                sh.up.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.up,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    batch,
                );
            }
            activation::fused_swiglu(
                dev,
                &scratch.gate,
                &scratch.up,
                &scratch.gate,
                batch * sh.gate.rows(),
            );
            sh.down.linear_with_q8_1(
                dev,
                &scratch.gate,
                &scratch.q4_moe_sh_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
        }

        if let Some(gi) = &sh.gate_inp {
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
    };

    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_sh) {
        let _ = dev.sync();
        prof.moe_shared_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 3. Routed MoE experts (100% GPU: Q8_0xQ8_1 direct for batch<=16, bucket-sorted grouped for batch>16)
    let t_ex = profile.as_ref().map(|_| Instant::now());
    match (&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps) {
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
            if !cur_already_q8_1 || (batch > 1 && batch <= dev.profile.dense_gemv_max_batch.min(8))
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
            if batch <= 16 {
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
                    &scratch.q4_moe_top_idx,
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
                    &scratch.q4_moe_top_idx,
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
                    n_exp,
                    h,
                    d_ff,
                    k_used,
                    *gu_qstride,
                    *gu_sstride,
                    *dn_qstride,
                    *dn_sstride,
                );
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
                &scratch.q4_moe_top_idx,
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
            let needs_x_rot = matches!(
                &ffn.gate_exps,
                PackedMoeProj::UProg24 { .. } | PackedMoeProj::U3Tmac64 { .. }
            ) || matches!(
                &ffn.up_exps,
                PackedMoeProj::UProg24 { .. } | PackedMoeProj::U3Tmac64 { .. }
            );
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
            match (&ffn.gate_exps, &ffn.up_exps) {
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
                    moe::moe_stage1_uprog24(
                        dev,
                        g_hi,
                        g_lo,
                        g_sc,
                        u_hi,
                        u_lo,
                        u_sc,
                        x_rot.expect("uprog24 requires FWHT input"),
                        &scratch.q4_moe_top_idx,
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
                (
                    PackedMoeProj::U3Tmac64 {
                        bitplanes: g_bp,
                        scales: g_sc,
                        ..
                    },
                    PackedMoeProj::U3Tmac64 {
                        bitplanes: u_bp,
                        scales: u_sc,
                        ..
                    },
                ) => {
                    moe::moe_stage1_u3_tmac_64(
                        dev,
                        g_bp,
                        g_sc,
                        u_bp,
                        u_sc,
                        x_rot.expect("u3_tmac_64 requires FWHT input"),
                        &scratch.q4_moe_top_idx,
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
                    moe::moe_stage1_q8_0_soa_f32(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.q4_cur,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_act,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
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
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_act,
                        batch,
                        h,
                        d_ff,
                        k_used,
                    );
                }
                _ => panic!("mismatched or unsupported gate/up PackedMoeProj in Qwen4"),
            }

            if matches!(
                &ffn.down_exps,
                PackedMoeProj::UProg24 { .. } | PackedMoeProj::U3Tmac64 { .. }
            ) {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k_used * d_ff,
                );
            }
            match &ffn.down_exps {
                PackedMoeProj::UProg24 {
                    plane_hi: d_hi,
                    plane_lo: d_lo,
                    scales: d_sc,
                    ..
                } => {
                    moe::moe_stage2_uprog24(
                        dev,
                        d_hi,
                        d_lo,
                        d_sc,
                        &scratch.q4_moe_act_rot,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        None,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                    );
                }
                PackedMoeProj::U3Tmac64 {
                    bitplanes: d_bp,
                    scales: d_sc,
                    ..
                } => {
                    moe::moe_stage2_u3_tmac_64(
                        dev,
                        d_bp,
                        d_sc,
                        &scratch.q4_moe_act_rot,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        None,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                    );
                }
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => {
                    moe::moe_stage2_q8_0_soa_f32(
                        dev,
                        d_qs,
                        d_sc,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_top_idx,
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
                PackedMoeProj::GgmlRaw {
                    raw_u32: d_raw,
                    dtype: d_dt,
                    ..
                } => {
                    moe::moe_stage2_ggml_raw(
                        dev,
                        d_raw,
                        *d_dt,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                    );
                }
                _ => panic!("unsupported down_exps PackedMoeProj in Qwen4"),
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
        }
    }

    // If shared expert had no gate_inp (rare legacy test), add un-gated shared_out.
    if let Some(sh) = &ffn.shared
        && sh.gate_inp.is_none()
    {
        add_inplace(
            dev,
            &scratch.q4_block_out,
            &scratch.q4_moe_sh_out,
            batch * h,
        );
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
    gpu_forward_qwen4_core(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, 1, profile,
        None,
    )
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
    gpu_forward_qwen4_core(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, verify_k,
        None, None,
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
    let k = tokens.len();
    assert!(
        (1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&k),
        "qwen4 verify_last_k batch {k} exceeds MAX_SPEC_VERIFY_K"
    );
    gpu_forward_qwen4_core(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, k, None, None,
    )?;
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
    gpu_forward_qwen4_core(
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
        1,
        None,
        Some(scoped),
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
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let batch = tokens.len();
    let verify_k = verify_k.clamp(1, batch);
    let h = cfg.hidden_size;
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;
    let launches_before = dev.launch_count();
    let t_total = Instant::now();
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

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

    let prev_len = seq.token_history.len();
    let hist_slice = if start_pos <= prev_len {
        &seq.token_history[..start_pos]
    } else {
        &seq.token_history[..]
    };

    // Start async SSD/host PLE lookup before GPU token_embd + hc_expand_init so I/O overlaps.
    let mut ple_prefetch = if let Some(ple_tbl) = &weights.per_layer_tok_embd {
        let any_ple_layer = weights.layers.iter().enumerate().any(|(il, l)| {
            l.ple.is_some() && scoped.as_ref().is_none_or(|s| s.should_run_layer(il))
        });
        if any_ple_layer {
            let pad_tok = q4.ple_pad_token();
            let idx = compute_ngram_hash_indices(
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
            );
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
        token_embd.embed_gather_tokens(dev, tokens, &scratch.x);
        hyperconn::hc_expand_init(dev, &scratch.x, &scratch.residual, batch, hc, h);
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_emb) {
            let _ = dev.sync();
            prof.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let mut ple_emb_gpu: Option<GpuBuffer> = None;

    let layer_has_ple = |idx: usize| -> bool {
        idx < weights.layers.len()
            && weights.layers[idx].ple.is_some()
            && weights.per_layer_tok_embd.is_some()
    };

    let mut xn_ready = false;

    for (il, layer) in weights.layers.iter().enumerate() {
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(il)
        {
            xn_ready = false;
            continue;
        }
        if layer.ple.is_some()
            && ple_emb_gpu.is_none()
            && let Some(pf) = ple_prefetch.take()
        {
            let gathered = pf.wait()?;
            ple_emb_gpu = Some(dev.create_f32(&gathered));
        }
        let layer_prof_before = profile.as_deref().cloned();
        let layer_launches_before = dev.launch_count();
        let layer_t0 = Instant::now();
        if let (Some(ple), Some(pemb)) = (&layer.ple, &ple_emb_gpu) {
            let t_ple = profile.as_ref().map(|_| Instant::now());
            ple.key.linear_with_q8_1(
                dev,
                pemb,
                &scratch.q4_ple_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
            ple.value.linear_with_q8_1(
                dev,
                pemb,
                &scratch.q4_ple_v,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
            hyperconn::grouped_rms_norm_q8_1(
                dev,
                &scratch.q4_ple_k,
                &ple.norm_key,
                Some(&scratch.q4_xn),
                None,
                None,
                batch,
                hc,
                h,
                eps,
            );
            hyperconn::grouped_rms_norm_q8_1(
                dev,
                &scratch.residual,
                &ple.norm_query,
                Some(&scratch.q4_ple_q),
                None,
                None,
                batch,
                hc,
                h,
                eps,
            );
            // gated = value * sigmoid(signed_sqrt(sum_h(key_n * qry_n) / sqrt(h)))
            signed_sqrt_dot_gate(
                dev,
                &scratch.q4_ple_q,
                &scratch.q4_xn,
                None,
                &scratch.q4_ple_v,
                &scratch.q4_hc_gate,
                batch,
                hc,
                h,
                false,
            );
            hyperconn::grouped_rms_norm_q8_1(
                dev,
                &scratch.q4_hc_gate,
                &ple.norm_conv,
                Some(&scratch.q4_ple_conv),
                None,
                None,
                batch,
                hc,
                h,
                eps,
            );

            let hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
            let ple_slot = 10_000 + il;
            let cstate = seq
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
            add_inplace(dev, &scratch.residual, &scratch.q4_hc_gate, batch * hc_dim);
            add_inplace(dev, &scratch.residual, &scratch.q4_xn, batch * hc_dim);
            xn_ready = false;
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_ple) {
                let _ = dev.sync();
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // Attention HC mix (collapsed cur -> scratch.q4_cur + scratch.x_q8_{qs,scales})
        let t_hc1 = profile.as_ref().map(|_| Instant::now());
        let skip_attn_cur_f32 = matches!(
            &layer.attn,
            Qwen4AttnWeights::Linear {
                qkv_gate: Some(WeightMatrix::Q8_0SoA { .. }),
                beta_alpha: Some(WeightMatrix::Q8_0SoA { .. }),
                ..
            }
        ) && batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_cmma_i8_i32
            && h.is_multiple_of(32);
        gpu_q4_hc_mix_into(
            dev,
            &layer.attn_hc,
            batch,
            hc,
            h,
            eps,
            true,
            xn_ready,
            scratch,
            true,
            !skip_attn_cur_f32,
        );
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc1) {
            let _ = dev.sync();
            prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        match &layer.attn {
            Qwen4AttnWeights::Linear {
                qkv_gate,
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
                let reuse_cur_q8 = (batch == 1 && dev.supports_f16 && h.is_multiple_of(32))
                    || batch > dev.profile.dense_gemv_max_batch.min(8);

                let x_stride = if let Some(m) = qkv_gate {
                    if reuse_cur_q8 && batch == 1 && dev.supports_f16 && m.can_gemv_q8_0_b1() {
                        m.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q,
                        );
                    } else if reuse_cur_q8 {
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
                        m.linear_with_q8_1(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            batch,
                        );
                    }
                    conv_ch + v_dim
                } else {
                    let mq = wqkv.as_ref().unwrap();
                    let mg = wqkv_gate.as_ref().unwrap();
                    for (mat, dst) in [(mq, &scratch.q), (mg, &scratch.q4_q_gate)] {
                        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mat.can_gemv_q8_0_b1()
                        {
                            mat.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                dst,
                            );
                        } else if reuse_cur_q8 {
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
                            mat.linear_with_q8_1(
                                dev,
                                &scratch.q4_cur,
                                dst,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                batch,
                            );
                        }
                    }
                    conv_ch
                };

                if let Some(mba) = beta_alpha {
                    if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mba.can_gemv_q8_0_b1() {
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

                let hist = q4.ssm_d_conv - 1;
                let cstate = seq
                    .conv_states
                    .entry(il)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                let pdim = dev.profile.plane_dim as usize;
                if dk <= 4 * pdim && dv <= 4 * pdim && dk <= 128 && dv <= 128 {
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

                let sstate = seq
                    .ssm_states
                    .entry(il)
                    .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
                let q_scale = 1.0 / (dk as f32).sqrt();
                if beta_alpha.is_some()
                    && dk == 128
                    && batch == 1
                    && dv.is_multiple_of(8)
                    && (dev.profile.plane_dim == 64
                        || (dev.profile.plane_dim == 32
                            && scratch.q4_dn_q.len.is_multiple_of(4)
                            && scratch.q4_dn_k.len.is_multiple_of(4)
                            && sstate.len.is_multiple_of(4)))
                {
                    deltanet::gated_delta_rule_step_fused_gates(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        &scratch.q4_ba,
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
                    );
                } else if beta_alpha.is_some()
                    && dk == 128
                    && ((batch > 1 && dv.is_multiple_of(16) && dev.profile.plane_dim == 64)
                        || (dv.is_multiple_of(32) && dev.profile.plane_dim >= 8 && batch > 1))
                {
                    deltanet::gated_delta_rule_prefill_4col(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        &scratch.q4_ba,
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
                    );
                } else if beta_alpha.is_some()
                    && dk == 128
                    && dv.is_multiple_of(8)
                    && dev.profile.plane_dim == 64
                {
                    deltanet::gated_delta_rule_step_fused_gates(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        &scratch.q4_ba,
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
                    );
                } else {
                    if beta_alpha.is_some() {
                        // Fallback split gates when dk != 128 in small synthetic tests.
                        // Compute on tiny host buffer only for small synthetic dk != 128 fallback.
                        let ba_host = dev.read_f32(&scratch.q4_ba).unwrap_or_default();
                        let dt_host = dev.read_f32(ssm_dt).unwrap_or_default();
                        let sa_host = dev.read_f32(ssm_a).unwrap_or_default();
                        let mut b_h = vec![0.0f32; batch * nvh];
                        let mut g_h = vec![0.0f32; batch * nvh];
                        for t in 0..batch {
                            for vh in 0..nvh {
                                b_h[t * nvh + vh] = cpu_sigmoid(ba_host[t * 2 * nvh + vh]);
                                let ain = ba_host[t * 2 * nvh + nvh + vh] + dt_host[vh];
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

                let (z_buf, z_off, z_str) = if qkv_gate.is_some() {
                    (&scratch.q, conv_ch, conv_ch + v_dim)
                } else {
                    (&scratch.q4_q_gate, 0, v_dim)
                };
                if batch == 1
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
                        None,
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
                        None,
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
                    ssm_out.linear_with_q8_1(
                        dev,
                        &scratch.attn_out,
                        &scratch.q4_block_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        batch,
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
                    seq,
                    start_pos,
                    true,
                    scratch,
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
            && ((batch == 1 && dev.supports_f16)
                || (batch > dev.profile.dense_gemv_max_batch.min(8)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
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
        gpu_q4_hc_mix_from_xn(dev, &layer.ffn_hc, batch, hc, h, true, scratch, true, true);
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc2) {
            let _ = dev.sync();
            prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // MoE FFN
        gpu_run_qwen4_ffn_into_scratch(
            dev,
            cfg,
            &layer.ffn,
            batch,
            h.is_multiple_of(32),
            profile.as_deref_mut(),
            scratch,
        );

        // Fuse FFN HC inject + next HC norm (or head HC norm after final trunk layer) unless next layer has PLE
        let next_runs = il + 1 < weights.layers.len()
            && scoped.as_ref().is_none_or(|s| s.should_run_layer(il + 1));
        let t_hc3 = profile.as_ref().map(|_| Instant::now());
        if il + 1 < weights.layers.len() {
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
            } else {
                let next_quant = h.is_multiple_of(32)
                    && ((batch == 1 && dev.supports_f16)
                        || (batch > dev.profile.dense_gemv_max_batch.min(8)
                            && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
                hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    &weights.layers[il + 1].attn_hc.norm,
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
                xn_ready = true;
            }
        } else if !run_lm_head || batch > 1 {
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
        }
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc3) {
            let _ = dev.sync();
            prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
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
                lm_head.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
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

    if start_pos < seq.token_history.len() {
        seq.token_history.truncate(start_pos);
    }
    seq.token_history.extend_from_slice(tokens);
    seq.seq_len = start_pos + batch;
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
        dev, cfg, &mtp.attn, qsa_layer, 1, kv, seq, pos, true, scratch,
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
    gpu_run_qwen4_ffn_into_scratch(dev, cfg, &mtp.ffn, 1, h.is_multiple_of(32), None, scratch);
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
    lm_head.linear_with_q8_1(
        dev,
        &scratch.q4_cur,
        &scratch.logits,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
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
        dev, cfg, &mtp.attn, qsa_layer, 1, kv, seq, pos, true, scratch,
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
    gpu_run_qwen4_ffn_into_scratch(dev, cfg, &mtp.ffn, 1, h.is_multiple_of(32), None, scratch);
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
        lm_head.linear_with_q8_1(
            dev,
            &scratch.q4_cur,
            &scratch.logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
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
