#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, add_into, copy_slice, cpu_apply_ffn_act, cpu_dequant_slice,
    cpu_load_3d_slices, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, load_matrix,
    load_matrix_any, load_opt_vec, load_packed_moe_proj, load_vec, load_vec_any,
    scatter_strided_cols,
};
#[allow(unused_imports)]
use crate::arch::minimax_m3::{all_reduce_mm_comm_inplace, load_gguf_matrix_sharded};
#[allow(unused_imports)]
use crate::arch::offload_table::HostEmbeddingTable;
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, prepare_raw_slice, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    activation, attention,
    attention::AttnConfig,
    backend::{GpuBuffer, UmaDevice},
    gemv, hyperconn, indexer, moe, norm, rope,
    rope::RopeConfig,
    sampling, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{KvDType, PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn load_vec_f32_flat(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    load_vec(dev, gguf, name, bytes)
}

pub(super) fn load_hy4_3d_head_matrix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let info = gguf.tensor_info(name)?;
    let (total_heads, rows_per_head, cols_per_head) = info.shape_3d()?;
    if !total_heads.is_multiple_of(ws) {
        return Err(ModelError::Unsupported(format!(
            "{name} n_heads={total_heads} not divisible by TP={ws}"
        )));
    }
    let local_nh = total_heads / ws;
    let h_start = rank * local_nh;
    let total_rows = local_nh * rows_per_head;
    let dt = info.ggml_type.to_dtype()?;

    if ws <= 1 {
        let raw = gguf.tensor_bytes(name)?;
        let prep = prepare_raw_slice(
            name,
            info.ggml_type,
            total_rows,
            cols_per_head,
            raw,
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        return Ok(wm);
    }

    let slice_bytes = rows_per_head * dt.row_bytes(cols_per_head)?;
    let mut sharded = Vec::with_capacity(local_nh * slice_bytes);
    for h in h_start..h_start + local_nh {
        let s = gguf.tensor_3d_slice_bytes(name, h)?;
        sharded.extend_from_slice(&s[..slice_bytes]);
    }
    let prep = prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        info.ggml_type,
        total_rows,
        cols_per_head,
        &sharded,
        opts.repack_soa,
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub(super) fn load_hy4_3d_moe_exps(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    n_experts: usize,
    shard_axis: Option<u8>,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<PackedMoeProj> {
    if ws <= 1 || shard_axis.is_none() {
        return load_packed_moe_proj(dev, gguf, name, "", n_experts, bytes);
    }
    let info = gguf.tensor_info(name)?;
    let dt = info.ggml_type.to_dtype()?;
    let dims = &info.dims;
    if dims.len() != 3 {
        return Err(ModelError::Unsupported(format!(
            "{name} expected 3D tensor for TP sharding, got dims {dims:?}"
        )));
    }
    let cols = dims[0] as usize;
    let rows_per_exp = dims[1] as usize;
    let actual_exp = dims[2] as usize;
    if actual_exp != n_experts {
        return Err(ModelError::Unsupported(format!(
            "{name} expert count {actual_exp} != {n_experts}"
        )));
    }
    let row_bytes = dt.row_bytes(cols)?;
    let exp_bytes = rows_per_exp * row_bytes;
    let raw = gguf.tensor_bytes(name)?;

    let (local_rows, local_cols, sharded) = match shard_axis.unwrap() {
        0 => {
            if !rows_per_exp.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} rows={rows_per_exp} not divisible by TP={ws}"
                )));
            }
            let lr = rows_per_exp / ws;
            let chunk_bytes = lr * row_bytes;
            let start = rank * chunk_bytes;
            let mut buf = Vec::with_capacity(n_experts * chunk_bytes);
            for e in 0..n_experts {
                let base = e * exp_bytes + start;
                buf.extend_from_slice(&raw[base..base + chunk_bytes]);
            }
            (lr, cols, buf)
        }
        1 => {
            if !cols.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} cols={cols} not divisible by TP={ws}"
                )));
            }
            let lc = cols / ws;
            if !lc.is_multiple_of(dt.block_size()) {
                return Err(ModelError::Unsupported(format!(
                    "{name} local cols {lc} not aligned to {:?} block_size {}",
                    dt,
                    dt.block_size()
                )));
            }
            let shard_rb = dt.row_bytes(lc)?;
            let col_byte_off = rank * shard_rb;
            let mut buf = Vec::with_capacity(n_experts * rows_per_exp * shard_rb);
            for e in 0..n_experts {
                let e_base = e * exp_bytes;
                for r in 0..rows_per_exp {
                    let r_base = e_base + r * row_bytes + col_byte_off;
                    buf.extend_from_slice(&raw[r_base..r_base + shard_rb]);
                }
            }
            (rows_per_exp, lc, buf)
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "invalid shard axis {other} for {name}"
            )));
        }
    };

    if matches!(dt, DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::Q5_0) {
        return Ok(crate::arch::make_moe_proj_budgeted(
            dev,
            crate::arch::HostMoeLayout::GgmlRaw { dtype: dt },
            n_experts,
            local_rows,
            local_cols,
            local_rows,
            vec![std::borrow::Cow::Owned(sharded)],
            bytes,
        ));
    }

    if dt == DType::Q8_0 {
        let ggml_t = dubu_gguf::GgmlType::from_dtype(dt)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let prep = prepare_raw_slice(
            &format!("{name}.tp{rank}"),
            ggml_t,
            n_experts * local_rows,
            local_cols,
            &sharded,
            true,
        )?;
        match upload_matrix(dev, prep) {
            WeightMatrix::Q8_0SoA {
                qs,
                scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                *bytes += (qs.byte_len() + scales.byte_len()) as u64;
                return Ok(PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    n_experts,
                    rows_per_expert: local_rows,
                    cols: local_cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                });
            }
            WeightMatrix::HostSpilled(h) => {
                return Ok(PackedMoeProj::HostSpilled(Box::new(
                    crate::arch::HostSpilledMoeProj {
                        layout: match h.layout {
                            crate::scratch::HostMatrixLayout::Q8_0SoA {
                                qs_row_stride_u32,
                                scales_per_row_u32,
                            } => crate::arch::HostMoeLayout::Q8_0SoA {
                                qs_row_stride_u32,
                                scales_per_row_u32,
                            },
                            other => {
                                return Err(ModelError::Unsupported(format!(
                                    "unexpected spilled layout for Q8_0 MoE exps {name}: {other:?}"
                                )));
                            }
                        },
                        n_experts,
                        rows_per_expert: local_rows,
                        cols: local_cols,
                        padded_rows: local_rows,
                        planes: h.planes,
                    },
                )));
            }
            other => {
                return Err(ModelError::Unsupported(format!(
                    "unexpected upload variant for Q8_0 MoE exps {name}: {}",
                    other.rows()
                )));
            }
        }
    }

    let mut f32_all = Vec::with_capacity(n_experts * local_rows * local_cols);
    let one_exp = local_rows * dt.row_bytes(local_cols)?;
    for e in 0..n_experts {
        let dec = cpu_dequant_slice(
            dt,
            &sharded[e * one_exp..(e + 1) * one_exp],
            local_rows,
            local_cols,
        )?;
        f32_all.extend_from_slice(&dec);
    }
    Ok(crate::arch::make_moe_proj_budgeted(
        dev,
        crate::arch::HostMoeLayout::F32,
        n_experts,
        local_rows,
        local_cols,
        local_rows,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_all).to_vec(),
        )],
        bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_hy4_mla_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    total_nh: usize,
    is_swa: bool,
    has_indexer: bool,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashMlaWeights> {
    let local_nh = total_nh / ws;
    let pfx = format!("blk.{l}");

    let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
    let sinks_full = read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?;
    let sink_start = rank * local_nh;
    let sinks_slice = &sinks_full[sink_start..sink_start + local_nh];
    *bytes += (sinks_slice.len() * 4) as u64;
    let attn_sinks = dev.create_f32(sinks_slice);

    let wq_a = load_matrix(dev, gguf, &format!("{pfx}.attn_q_a.weight"), opts, bytes)?;
    let q_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
    let wq_b = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_q_b.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wkv_a_mqa = load_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_kv_a_mqa.weight"),
        opts,
        bytes,
    )?;
    let kv_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
    let wk_b = load_hy4_3d_head_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_k_b.weight"),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wv_b = load_hy4_3d_head_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_v_b.weight"),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wo = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_output.weight"),
        Some(1),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wqkv_gate = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_gate.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let post_norm = load_vec(
        dev,
        gguf,
        &format!("{pfx}.post_attention_norm.weight"),
        bytes,
    )?;

    let indexer = if has_indexer {
        let ape_vals = read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_ape.weight"))?;
        *bytes += (ape_vals.len() * 4) as u64;
        Some(Hy4FlashIndexerWeights {
            attn_k: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
                opts,
                bytes,
            )?,
            k_norm: load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.weight"), bytes)?,
            comp_val: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_value.weight"),
                opts,
                bytes,
            )?,
            comp_gate: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_gate.weight"),
                opts,
                bytes,
            )?,
            comp_ape: dev.create_f32(&ape_vals),
            comp_norm: load_vec(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_norm.weight"),
                bytes,
            )?,
            attn_q_b: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                opts,
                bytes,
            )?,
            proj: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.proj.weight"),
                opts,
                bytes,
            )?,
        })
    } else {
        None
    };

    Ok(Hy4FlashMlaWeights {
        attn_norm,
        attn_sinks,
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        wk_b,
        wv_b,
        wo,
        wqkv_gate,
        post_norm,
        indexer,
        local_nh,
        is_swa,
    })
}

pub(super) fn load_hy4_ffn_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    l: usize,
    is_dense: bool,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashFfnWeights> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let gate = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_gate.weight"),
            Some(0),
            rank,
            ws,
            opts,
            bytes,
        )?;
        let up = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_up.weight"),
            Some(0),
            rank,
            ws,
            opts,
            bytes,
        )?;
        let down = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_down.weight"),
            Some(1),
            rank,
            ws,
            opts,
            bytes,
        )?;
        return Ok(Hy4FlashFfnWeights::Dense { gate, up, down });
    }

    let gate_inp = load_matrix(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let exp_probs_b = load_opt_vec(dev, gguf, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
    let routed_down = if gguf
        .tensors
        .contains_key(&format!("{pfx}.ffn_routed_down.weight"))
    {
        Some(load_matrix(
            dev,
            gguf,
            &format!("{pfx}.ffn_routed_down.weight"),
            opts,
            bytes,
        )?)
    } else {
        None
    };
    let routed_up = if gguf
        .tensors
        .contains_key(&format!("{pfx}.ffn_routed_up.weight"))
    {
        Some(load_matrix(
            dev,
            gguf,
            &format!("{pfx}.ffn_routed_up.weight"),
            opts,
            bytes,
        )?)
    } else {
        None
    };

    let n_exp = cfg.n_experts;
    let gate_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_exps.weight"),
        n_exp,
        Some(0),
        rank,
        ws,
        bytes,
    )?;
    let up_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_up_exps.weight"),
        n_exp,
        Some(0),
        rank,
        ws,
        bytes,
    )?;
    let down_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_down_exps.weight"),
        n_exp,
        Some(1),
        rank,
        ws,
        bytes,
    )?;

    let shexp_gate = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_shexp.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let shexp_up = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_up_shexp.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let shexp_down = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_down_shexp.weight"),
        Some(1),
        rank,
        ws,
        opts,
        bytes,
    )?;

    Ok(Hy4FlashFfnWeights::LatentMoe {
        gate_inp,
        exp_probs_b,
        routed_down,
        routed_up,
        gate_exps,
        up_exps,
        down_exps,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}

pub fn load_hy4_flash_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashWeights> {
    load_hy4_flash_weights_with_dist(dev, gguf, cfg, opts, bytes, None)
}

pub fn load_hy4_flash_weights_with_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
    dist: Option<&DistContext>,
) -> Result<Hy4FlashWeights> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let rank = tp_dist.map_or(0, DistContext::rank);
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let hy = &cfg.frontier.hy4;

    let hc_head_fn = load_matrix_any(
        dev,
        gguf,
        &["output_hc_fn.weight", "hc_head_fn.weight"],
        opts,
        bytes,
    )?;
    let hc_head_base = load_vec_any(
        dev,
        gguf,
        &["output_hc_base.weight", "hc_head_base.weight"],
        bytes,
    )?;
    let hc_head_scale = load_vec_any(
        dev,
        gguf,
        &["output_hc_scale.weight", "hc_head_scale.weight"],
        bytes,
    )?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let total_nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
        let has_engram = hy.engram_layers.contains(&l)
            && gguf
                .tensors
                .contains_key(&format!("{pfx}.engram_kv.weight"));

        let hc_attn_fn = load_matrix(dev, gguf, &format!("{pfx}.hc_attn_fn.weight"), opts, bytes)?;
        let hc_attn_base = load_vec(dev, gguf, &format!("{pfx}.hc_attn_base.weight"), bytes)?;
        let hc_attn_scale = load_vec(dev, gguf, &format!("{pfx}.hc_attn_scale.weight"), bytes)?;
        let hc_ffn_fn = load_matrix(dev, gguf, &format!("{pfx}.hc_ffn_fn.weight"), opts, bytes)?;
        let hc_ffn_base = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_base.weight"), bytes)?;
        let hc_ffn_scale = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_scale.weight"), bytes)?;

        let engram = if has_engram {
            Some(Hy4FlashEngramWeights {
                kv: load_matrix(dev, gguf, &format!("{pfx}.engram_kv.weight"), opts, bytes)?,
                kv_b: load_vec_f32_flat(dev, gguf, &format!("{pfx}.engram_kv_b.weight"), bytes)?,
                gate: load_vec_f32_flat(dev, gguf, &format!("{pfx}.engram_gate.weight"), bytes)?,
                lookup_norm: load_vec_f32_flat(
                    dev,
                    gguf,
                    &format!("{pfx}.engram_lookup_norm.weight"),
                    bytes,
                )?,
                pre_gamma: load_vec(dev, gguf, &format!("{pfx}.engram_pre_gamma.weight"), bytes)?,
                hc_scale: load_vec_f32_flat(
                    dev,
                    gguf,
                    &format!("{pfx}.engram_hc_scale.weight"),
                    bytes,
                )?,
            })
        } else {
            None
        };

        let mla = load_hy4_mla_weights(
            dev, gguf, cfg, l, total_nh, is_swa, has_idx, rank, ws, opts, bytes,
        )?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let is_dense = l < cfg.frontier.n_layer_dense_lead;
        let ffn = load_hy4_ffn_weights(dev, gguf, cfg, l, is_dense, rank, ws, opts, bytes)?;
        let ffn_post_norm = load_vec(dev, gguf, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0);

        layers.push(Hy4FlashLayerWeights {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            engram,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        });
    }

    let mtp = if hy.has_mtp {
        let ml = cfg.n_layers;
        let pfx = format!("blk.{ml}");
        let mtp_nh = if hy.nextn_head_count > 0 {
            hy.nextn_head_count
        } else {
            cfg.n_heads
        };
        let enorm = load_vec(dev, gguf, &format!("{pfx}.nextn.enorm.weight"), bytes)?;
        let hnorm = load_vec(dev, gguf, &format!("{pfx}.nextn.hnorm.weight"), bytes)?;
        let eh_proj = load_matrix(
            dev,
            gguf,
            &format!("{pfx}.nextn.eh_proj.weight"),
            opts,
            bytes,
        )?;
        let shared_head_norm = load_vec(
            dev,
            gguf,
            &format!("{pfx}.nextn.shared_head_norm.weight"),
            bytes,
        )?;
        let mla = load_hy4_mla_weights(
            dev,
            gguf,
            cfg,
            ml,
            mtp_nh,
            hy.nextn_is_swa,
            !hy.nextn_is_swa,
            rank,
            ws,
            opts,
            bytes,
        )?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn = load_hy4_ffn_weights(dev, gguf, cfg, ml, false, rank, ws, opts, bytes)?;
        let ffn_post_norm = load_vec(dev, gguf, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0);
        Some(Hy4FlashMtpWeights {
            enorm,
            hnorm,
            eh_proj,
            shared_head_norm,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        })
    } else {
        None
    };

    let uma_budget = dubu_core::UmaMemoryBudget::for_system_uma(
        dubu_core::UmaMemoryBudget::detect_system_ram().max(8 << 30),
    );
    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any_with_budget(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        *bytes,
        uma_budget.allocatable_bytes(),
    )?;

    Ok(Hy4FlashWeights {
        per_layer_tok_embd,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
        mtp,
    })
}

pub(super) fn load_hy4_shard_matrix_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_matrix(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required hy4-flash shard matrix: {}",
        names.join(" | ")
    )))
}

pub(super) fn load_hy4_shard_vec_any(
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
        "missing required hy4-flash shard vector: {}",
        names.join(" | ")
    )))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_hy4_mla_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    total_nh: usize,
    is_swa: bool,
    has_indexer: bool,
    ws: usize,
    bytes: &mut u64,
) -> Result<Hy4FlashMlaWeights> {
    let local_nh = total_nh / ws;
    let pfx = format!("blk.{l}");

    let attn_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?;
    let attn_sinks = load_shard_vec(dev, shard, &format!("{pfx}.attn_sinks.weight"), bytes)?;
    let wq_a = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_a.weight"), bytes)?;
    let q_a_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
    let wq_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_b.weight"), bytes)?;
    let wkv_a_mqa = load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv_a_mqa.weight"), bytes)?;
    let kv_a_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
    let wk_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_k_b.weight"), bytes)?;
    let wv_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_v_b.weight"), bytes)?;
    let wo = load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?;
    let wqkv_gate = load_shard_matrix(dev, shard, &format!("{pfx}.attn_gate.weight"), bytes)?;
    let post_norm = load_shard_vec(
        dev,
        shard,
        &format!("{pfx}.post_attention_norm.weight"),
        bytes,
    )?;

    let indexer = if has_indexer {
        Some(Hy4FlashIndexerWeights {
            attn_k: load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_k.weight"), bytes)?,
            k_norm: load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.weight"), bytes)?,
            comp_val: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_value.weight"),
                bytes,
            )?,
            comp_gate: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_gate.weight"),
                bytes,
            )?,
            comp_ape: load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_ape.weight"),
                bytes,
            )?,
            comp_norm: load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_norm.weight"),
                bytes,
            )?,
            attn_q_b: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                bytes,
            )?,
            proj: load_shard_matrix(dev, shard, &format!("{pfx}.indexer.proj.weight"), bytes)?,
        })
    } else {
        None
    };

    Ok(Hy4FlashMlaWeights {
        attn_norm,
        attn_sinks,
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        wk_b,
        wv_b,
        wo,
        wqkv_gate,
        post_norm,
        indexer,
        local_nh,
        is_swa,
    })
}

pub(super) fn load_hy4_ffn_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    is_dense: bool,
    bytes: &mut u64,
) -> Result<Hy4FlashFfnWeights> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let gate = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate.weight"), bytes)?;
        let up = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up.weight"), bytes)?;
        let down = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down.weight"), bytes)?;
        return Ok(Hy4FlashFfnWeights::Dense { gate, up, down });
    }

    let gate_inp = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate_inp.weight"), bytes)?;
    let exp_probs_b = load_shard_opt_vec(dev, shard, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
    let routed_down =
        load_shard_opt_matrix(dev, shard, &format!("{pfx}.ffn_routed_down.weight"), bytes)?;
    let routed_up =
        load_shard_opt_matrix(dev, shard, &format!("{pfx}.ffn_routed_up.weight"), bytes)?;
    let gate_exps =
        load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_gate_exps.weight"), bytes)?;
    let up_exps = load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_up_exps.weight"), bytes)?;
    let down_exps =
        load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_down_exps.weight"), bytes)?;
    let shexp_gate = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate_shexp.weight"), bytes)?;
    let shexp_up = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up_shexp.weight"), bytes)?;
    let shexp_down = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down_shexp.weight"), bytes)?;

    Ok(Hy4FlashFfnWeights::LatentMoe {
        gate_inp,
        exp_probs_b,
        routed_down,
        routed_up,
        gate_exps,
        up_exps,
        down_exps,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}

pub fn load_hy4_flash_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Hy4FlashWeights> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let hy = &cfg.frontier.hy4;

    let hc_head_fn = load_hy4_shard_matrix_any(
        dev,
        shard,
        &["output_hc_fn.weight", "hc_head_fn.weight"],
        bytes,
    )?;
    let hc_head_base = load_hy4_shard_vec_any(
        dev,
        shard,
        &["output_hc_base.weight", "hc_head_base.weight"],
        bytes,
    )?;
    let hc_head_scale = load_hy4_shard_vec_any(
        dev,
        shard,
        &["output_hc_scale.weight", "hc_head_scale.weight"],
        bytes,
    )?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let total_nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
        let has_engram =
            hy.engram_layers.contains(&l) && shard.has_tensor(&format!("{pfx}.engram_kv.weight"));

        let hc_attn_fn = load_shard_matrix(dev, shard, &format!("{pfx}.hc_attn_fn.weight"), bytes)?;
        let hc_attn_base =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_base.weight"), bytes)?;
        let hc_attn_scale =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_scale.weight"), bytes)?;
        let hc_ffn_fn = load_shard_matrix(dev, shard, &format!("{pfx}.hc_ffn_fn.weight"), bytes)?;
        let hc_ffn_base = load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_base.weight"), bytes)?;
        let hc_ffn_scale =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_scale.weight"), bytes)?;

        let engram = if has_engram {
            Some(Hy4FlashEngramWeights {
                kv: load_shard_matrix(dev, shard, &format!("{pfx}.engram_kv.weight"), bytes)?,
                kv_b: load_shard_vec(dev, shard, &format!("{pfx}.engram_kv_b.weight"), bytes)?,
                gate: load_shard_vec(dev, shard, &format!("{pfx}.engram_gate.weight"), bytes)?,
                lookup_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_lookup_norm.weight"),
                    bytes,
                )?,
                pre_gamma: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_pre_gamma.weight"),
                    bytes,
                )?,
                hc_scale: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_hc_scale.weight"),
                    bytes,
                )?,
            })
        } else {
            None
        };

        let mla = load_hy4_mla_weights_shard(dev, shard, l, total_nh, is_swa, has_idx, ws, bytes)?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let is_dense = l < cfg.frontier.n_layer_dense_lead;
        let ffn = load_hy4_ffn_weights_shard(dev, shard, l, is_dense, bytes)?;
        let ffn_post_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0);

        layers.push(Hy4FlashLayerWeights {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            engram,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        });
    }

    let ml = cfg.n_layers;
    let mtp = if hy.has_mtp && shard.has_tensor(&format!("blk.{ml}.nextn.eh_proj.weight")) {
        let pfx = format!("blk.{ml}");
        let mtp_nh = if hy.nextn_head_count > 0 {
            hy.nextn_head_count
        } else {
            cfg.n_heads
        };
        let enorm = load_shard_vec(dev, shard, &format!("{pfx}.nextn.enorm.weight"), bytes)?;
        let hnorm = load_shard_vec(dev, shard, &format!("{pfx}.nextn.hnorm.weight"), bytes)?;
        let eh_proj = load_shard_matrix(dev, shard, &format!("{pfx}.nextn.eh_proj.weight"), bytes)?;
        let shared_head_norm = load_shard_vec(
            dev,
            shard,
            &format!("{pfx}.nextn.shared_head_norm.weight"),
            bytes,
        )?;
        let mla = load_hy4_mla_weights_shard(
            dev,
            shard,
            ml,
            mtp_nh,
            hy.nextn_is_swa,
            !hy.nextn_is_swa,
            ws,
            bytes,
        )?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn = load_hy4_ffn_weights_shard(dev, shard, ml, false, bytes)?;
        let ffn_post_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0);
        Some(Hy4FlashMtpWeights {
            enorm,
            hnorm,
            eh_proj,
            shared_head_norm,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        })
    } else {
        None
    };

    let topo = dubu_core::MemoryTopology::detect();
    let uma_budget = dubu_core::UmaMemoryBudget::for_topology(&topo);
    let per_layer_tok_embd = HostEmbeddingTable::load_shard_opt_any_with_topology(
        shard,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        *bytes,
        uma_budget.allocatable_bytes(),
        Some(&topo),
    )?;

    Ok(Hy4FlashWeights {
        per_layer_tok_embd,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
        mtp,
    })
}
