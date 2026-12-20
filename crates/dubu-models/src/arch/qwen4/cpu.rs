#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    HostEmbeddingTable, PackedMoeProj, add_inplace, compute_ngram_hash_indices, copy_slice,
    cpu_l2_norm, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm, cpu_rope_ex,
    cpu_sigmoid, load_matrix, load_matrix_any, load_opt_matrix, load_opt_matrix_any,
    load_opt_vec_any, load_packed_moe_proj, load_vec_any, split_deltanet_qkv,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::lora::{
    LoraAdapter, LoraExecMode, LoraPair, LoraRuntimeContext, merge_moe_proj_q8_0,
    merge_weight_matrix_bf16, merge_weight_matrix_q8_0,
};
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
#[allow(unused_imports)]
use dubu_core::DubuShardFile;
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, lora,
    moe, norm, rope, sampling, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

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

pub(super) fn cpu_load_mat_any(gguf: &GgufFile, names: &[&str]) -> Result<(Vec<f32>, usize)> {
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

pub(super) fn cpu_load_opt_mat_any(
    gguf: &GgufFile,
    names: &[&str],
) -> Result<Option<(Vec<f32>, usize)>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let (rows, _) = gguf.tensor_info(name)?.matrix_shape()?;
            return Ok(Some((cpu_load_matrix(gguf, name)?, rows)));
        }
    }
    Ok(None)
}

pub(super) fn cpu_load_hc_norm_any(
    gguf: &GgufFile,
    names: &[&str],
    h: usize,
    hc: usize,
) -> Result<Vec<f32>> {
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

pub(super) fn cpu_load_hc_mix(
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

pub(super) fn cpu_load_qsa(gguf: &GgufFile, l: usize) -> Result<CpuQwen4Attn> {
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

pub(super) fn cpu_load_qwen4_moe(gguf: &GgufFile, l: usize, n_exp: usize) -> Result<CpuQwen4Moe> {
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
