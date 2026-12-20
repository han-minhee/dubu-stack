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

pub(super) fn expand_hc_norm(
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
pub(super) fn load_hc_norm_any(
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
pub(super) fn load_1d_or_matrix_opt(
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

pub(super) fn load_hc_mix(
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

pub(super) fn load_qsa_layer(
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

pub(super) fn try_concat_q8_0_soa_rows(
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

pub(super) fn try_concat_f32_rows(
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

pub(super) fn load_qwen4_ffn_hot(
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

pub(super) fn load_qwen4_ffn_experts(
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

pub(super) fn load_qwen4_ffn(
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

pub(super) fn read_shard_f32_vec(shard: &DubuShardFile, name: &str) -> Result<Vec<f32>> {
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

pub(super) fn load_shard_matrix_advise(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let wm = load_shard_matrix(dev, shard, name, bytes)?;
    shard.advise_dontneed_tensor(name);
    Ok(wm)
}

pub(super) fn load_shard_opt_matrix_advise(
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

pub(super) fn load_shard_matrix_any(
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

pub(super) fn load_shard_opt_matrix_any(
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

pub(super) fn load_shard_vec_any(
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

pub(super) fn load_shard_opt_vec_any(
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

pub(super) fn load_shard_hc_norm_any(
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

pub(super) fn load_shard_1d_or_matrix_opt(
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

pub(super) fn load_shard_hc_mix(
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

pub(super) fn load_shard_qsa_layer(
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

pub(super) fn load_shard_qwen4_ffn_hot(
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

pub(super) fn load_shard_qwen4_ffn_experts(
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

pub(super) fn load_shard_qwen4_ffn(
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
