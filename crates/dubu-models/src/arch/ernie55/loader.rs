#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_3d_slices, cpu_load_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
    extract_strided_cols, load_3d_matrix_slices, load_matrix, load_packed_moe_proj, load_vec,
    scatter_strided_cols, upload_q8_0_soa_moe,
};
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
    LoadOptions, load_shard_matrix, load_shard_packed_moe, load_shard_vec, prepare_raw_slice,
    read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::f32::consts::PI;
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn load_gguf_matrix_sharded(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    axis: Option<u8>,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    if ws <= 1 || axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes);
    }
    let ax = axis.unwrap();
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let rb = dt.row_bytes(cols)?;
    let mut f32_all = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dubu_core::dequantize_row(
            dt,
            &raw[r * rb..(r + 1) * rb],
            &mut f32_all[r * cols..(r + 1) * cols],
        )?;
    }
    let (sr, sc, sub) = match ax {
        0 => {
            if !rows.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} rows={rows} not divisible by ws={ws}"
                )));
            }
            let sr = rows / ws;
            let r0 = rank * sr;
            (sr, cols, f32_all[r0 * cols..(r0 + sr) * cols].to_vec())
        }
        1 => {
            if !cols.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} cols={cols} not divisible by ws={ws}"
                )));
            }
            let sc = cols / ws;
            let c0 = rank * sc;
            let mut sub = Vec::with_capacity(rows * sc);
            for r in 0..rows {
                sub.extend_from_slice(&f32_all[r * cols + c0..r * cols + c0 + sc]);
            }
            (rows, sc, sub)
        }
        _ => unreachable!(),
    };
    let raw_bytes: Vec<u8> = sub.iter().flat_map(|v| v.to_le_bytes()).collect();
    let prep = prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        dubu_gguf::GgmlType::F32,
        sr,
        sc,
        &raw_bytes,
        false,
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub(super) fn load_gguf_sharded_moe(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    shard_axis: u8,
    n_experts: usize,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<PackedMoeProj> {
    if ws <= 1 {
        return load_packed_moe_proj(dev, gguf, name, "", n_experts, bytes);
    }
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    let exp_bytes = rows * rb;

    let (sr, sc) = if shard_axis == 0 {
        if !rows.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} expert rows={rows} not divisible by ws={ws}"
            )));
        }
        (rows / ws, cols)
    } else {
        if !cols.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} expert cols={cols} not divisible by ws={ws}"
            )));
        }
        (rows, cols / ws)
    };

    if dt == DType::Q8_0 && sc.is_multiple_of(32) {
        let sub_rb = dt.row_bytes(sc)?;
        let mut cat = Vec::with_capacity(slices * sr * sub_rb);
        for e in 0..slices {
            let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
            if shard_axis == 0 {
                let r0 = rank * sr;
                cat.extend_from_slice(&eraw[r0 * rb..(r0 + sr) * rb]);
            } else {
                let c0_blk = (rank * sc) / 32;
                let sub_blks = sc / 32;
                let blk_b = 34usize;
                for r in 0..rows {
                    let row_raw = &eraw[r * rb..(r + 1) * rb];
                    cat.extend_from_slice(&row_raw[c0_blk * blk_b..(c0_blk + sub_blks) * blk_b]);
                }
            }
        }
        return upload_q8_0_soa_moe(dev, &[(&cat, slices * sr)], slices, sr, sc, bytes);
    }

    let mut f32_sub = Vec::with_capacity(slices * sr * sc);
    let mut row_tmp = vec![0.0f32; cols];
    for e in 0..slices {
        let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        if shard_axis == 0 {
            let r0 = rank * sr;
            for r in r0..r0 + sr {
                dubu_core::dequantize_row(dt, &eraw[r * rb..(r + 1) * rb], &mut row_tmp)?;
                f32_sub.extend_from_slice(&row_tmp);
            }
        } else {
            let c0 = rank * sc;
            for r in 0..rows {
                dubu_core::dequantize_row(dt, &eraw[r * rb..(r + 1) * rb], &mut row_tmp)?;
                f32_sub.extend_from_slice(&row_tmp[c0..c0 + sc]);
            }
        }
    }
    Ok(crate::arch::make_moe_proj_budgeted(
        dev,
        crate::arch::HostMoeLayout::F32,
        slices,
        sr,
        sc,
        sr,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_sub).to_vec(),
        )],
        bytes,
    ))
}

pub(super) fn load_ernie55_mhc(
    dev: &UmaDevice,
    gguf: &GgufFile,
    prefix: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Ernie55MhcWeights> {
    Ok(Ernie55MhcWeights {
        fn_w: load_matrix(dev, gguf, &format!("{prefix}_fn.weight"), opts, bytes)?,
        base: load_vec(dev, gguf, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_vec(dev, gguf, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

pub(super) fn load_ernie55_mhc_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    prefix: &str,
    bytes: &mut u64,
) -> Result<Ernie55MhcWeights> {
    Ok(Ernie55MhcWeights {
        fn_w: load_shard_matrix(dev, shard, &format!("{prefix}_fn.weight"), bytes)?,
        base: load_shard_vec(dev, shard, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_shard_vec(dev, shard, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

pub fn load_ernie55_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ernie55Weights> {
    let e55 = &cfg.frontier.ernie55;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let rank = if is_tp {
        dist.map_or(0, DistContext::rank)
    } else {
        0
    };
    let ws = if is_tp {
        dist.map_or(1, DistContext::world_size)
    } else {
        1
    };
    let is_pp = dist.is_some_and(DistContext::is_pp);
    let layer_range = if is_pp {
        dist.map_or(0..cfg.n_layers, |d| d.layer_range.clone())
    } else {
        0..cfg.n_layers
    };

    let hc_head_fn = load_matrix(dev, gguf, "output_hc_fn.weight", opts, bytes)?;
    let hc_head_base = load_vec(dev, gguf, "output_hc_base.weight", bytes)?;
    let hc_head_scale = load_vec(dev, gguf, "output_hc_scale.weight", bytes)?;

    let yarn_freqs = ernie55_yarn_freqs(
        cfg.frontier.rope_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    )
    .map(|f| {
        let b = dev.create_f32(&f);
        *bytes += b.byte_len() as u64;
        b
    });

    let local_heads = cfg.n_heads / ws;
    let head_off = rank * local_heads;
    let local_o_groups = e55.o_groups / ws;
    let group_off = rank * local_o_groups;

    let mut layers = Vec::with_capacity(layer_range.len());
    for l in layer_range {
        let pfx = format!("blk.{l}");
        let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let sinks_all = read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?;
        let sinks_buf = dev.create_f32(&sinks_all[head_off..head_off + local_heads]);
        *bytes += sinks_buf.byte_len() as u64;

        let vha_info = gguf.tensor_info(&format!("{pfx}.attn_vha.weight"))?;
        let (vha_rows, vha_cols) = vha_info.matrix_shape()?;
        assert_eq!(vha_rows, cfg.n_heads);
        assert_eq!(vha_cols, cfg.n_heads);
        let vha_all = read_f32_vector(gguf, &format!("{pfx}.attn_vha.weight"))?;
        let vha_sub = if ws > 1 {
            let mut sub = Vec::with_capacity(vha_rows * local_heads);
            for r in 0..vha_rows {
                sub.extend_from_slice(
                    &vha_all[r * vha_cols + head_off..r * vha_cols + head_off + local_heads],
                );
            }
            sub
        } else {
            vha_all
        };
        let attn_vha = dev.create_f32(&vha_sub);
        *bytes += attn_vha.byte_len() as u64;

        let wq_a = load_matrix(dev, gguf, &format!("{pfx}.attn_q_a.weight"), opts, bytes)?;
        let attn_q_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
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

        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let wkv = load_matrix(dev, gguf, &format!("{pfx}.attn_kv.weight"), opts, bytes)?;
            let kv_norm_name = if gguf
                .tensors
                .contains_key(&format!("{pfx}.attn_kv_a_norm.weight"))
            {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            let attn_kv_norm = load_vec(dev, gguf, &kv_norm_name, bytes)?;
            let mut wo_a = load_3d_matrix_slices(
                dev,
                gguf,
                &format!("{pfx}.attn_output_a.weight"),
                opts,
                bytes,
            )?;
            if ws > 1 {
                wo_a = wo_a
                    .into_iter()
                    .skip(group_off)
                    .take(local_o_groups)
                    .collect();
            }
            let wo_b = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_output_b.weight"),
                Some(1),
                rank,
                ws,
                opts,
                bytes,
            )?;
            let comp_wkv = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_kv.weight"),
                opts,
                bytes,
            )?;
            let comp_wgate = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_gate.weight"),
                opts,
                bytes,
            )?;
            let comp_ape = load_vec(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_ape.weight"),
                bytes,
            )?;
            let comp_norm = load_vec(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_norm.weight"),
                bytes,
            )?;
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            }
        } else {
            let wkv_a_mqa = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_kv_a_mqa.weight"),
                opts,
                bytes,
            )?;
            let attn_kv_a_norm =
                load_vec(dev, gguf, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
            let mut wk_b =
                load_3d_matrix_slices(dev, gguf, &format!("{pfx}.attn_k_b.weight"), opts, bytes)?;
            let mut wv_b =
                load_3d_matrix_slices(dev, gguf, &format!("{pfx}.attn_v_b.weight"), opts, bytes)?;
            if ws > 1 {
                wk_b = wk_b.into_iter().skip(head_off).take(local_heads).collect();
                wv_b = wv_b.into_iter().skip(head_off).take(local_heads).collect();
            }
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
            let indexer_attn_k = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
                opts,
                bytes,
            )?;
            let indexer_k_norm =
                load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.weight"), bytes)?;
            let indexer_k_norm_b =
                load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.bias"), bytes)?;
            let indexer_attn_q_b = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                opts,
                bytes,
            )?;
            let indexer_proj = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.proj.weight"),
                opts,
                bytes,
            )?;
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            }
        };

        let attn_mhc = load_ernie55_mhc(dev, gguf, &format!("{pfx}.hc_attn"), opts, bytes)?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn_mhc = load_ernie55_mhc(dev, gguf, &format!("{pfx}.hc_ffn"), opts, bytes)?;

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55FfnWeights::Dense {
                gate: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_gate.weight"),
                    Some(0),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
                up: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_up.weight"),
                    Some(0),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
                down: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_down.weight"),
                    Some(1),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
            }
        } else {
            let gate_inp = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_inp.weight"),
                opts,
                bytes,
            )?;
            let exp_probs_b = load_vec(dev, gguf, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
            let exp_scale = load_vec(dev, gguf, &format!("{pfx}.exp_scale.weight"), bytes)?;
            let routed_down = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_routed_down.weight"),
                opts,
                bytes,
            )?;
            let routed_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_routed_norm.weight"), bytes)?;
            let routed_up = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_routed_up.weight"),
                opts,
                bytes,
            )?;
            let gate_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_exps.weight"),
                0,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let up_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_exps.weight"),
                0,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let down_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_exps.weight"),
                1,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let shexp_gate = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_shexp.weight"),
                opts,
                bytes,
            )?;
            let shexp_up = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_shexp.weight"),
                opts,
                bytes,
            )?;
            let shexp_down = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_shexp.weight"),
                opts,
                bytes,
            )?;
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                exp_probs_b,
                exp_scale,
                routed_down,
                routed_norm,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            }
        };

        layers.push(Ernie55LayerWeights {
            global_layer_idx: l,
            attn_norm,
            attn_sinks: sinks_buf,
            attn_vha,
            wq_a,
            attn_q_a_norm,
            wq_b,
            wqkv_gate,
            attn,
            attn_mhc,
            ffn_norm,
            ffn_mhc,
            ffn,
        });
    }

    Ok(Ernie55Weights {
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        yarn_freqs,
        layers,
    })
}

pub fn load_ernie55_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ernie55Weights> {
    let e55 = &cfg.frontier.ernie55;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let ws = if is_tp {
        dist.map_or(1, DistContext::world_size)
    } else {
        1
    };
    let local_heads = cfg.n_heads / ws;
    let local_o_groups = e55.o_groups / ws;

    let hc_head_fn = load_shard_matrix(dev, shard, "output_hc_fn.weight", bytes)?;
    let hc_head_base = load_shard_vec(dev, shard, "output_hc_base.weight", bytes)?;
    let hc_head_scale = load_shard_vec(dev, shard, "output_hc_scale.weight", bytes)?;

    let yarn_freqs = ernie55_yarn_freqs(
        cfg.frontier.rope_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    )
    .map(|f| {
        let b = dev.create_f32(&f);
        *bytes += b.byte_len() as u64;
        b
    });

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let attn_sinks = load_shard_vec(dev, shard, &format!("{pfx}.attn_sinks.weight"), bytes)?;
        let attn_vha = load_shard_vec(dev, shard, &format!("{pfx}.attn_vha.weight"), bytes)?;
        let wq_a = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_a.weight"), bytes)?;
        let attn_q_a_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
        let wq_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_b.weight"), bytes)?;
        let wqkv_gate = load_shard_matrix(dev, shard, &format!("{pfx}.attn_gate.weight"), bytes)?;

        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let wkv = load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv.weight"), bytes)?;
            let kv_norm_name = if shard.has_tensor(&format!("{pfx}.attn_kv_a_norm.weight")) {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            let attn_kv_norm = load_shard_vec(dev, shard, &kv_norm_name, bytes)?;
            let mut wo_a = Vec::with_capacity(local_o_groups);
            for g in 0..local_o_groups {
                wo_a.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_output_a.{g}.weight"),
                    bytes,
                )?);
            }
            let wo_b =
                load_shard_matrix(dev, shard, &format!("{pfx}.attn_output_b.weight"), bytes)?;
            let comp_wkv = load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_kv.weight"),
                bytes,
            )?;
            let comp_wgate = load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_gate.weight"),
                bytes,
            )?;
            let comp_ape = load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_ape.weight"),
                bytes,
            )?;
            let comp_norm = load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_norm.weight"),
                bytes,
            )?;
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            }
        } else {
            let wkv_a_mqa =
                load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv_a_mqa.weight"), bytes)?;
            let attn_kv_a_norm =
                load_shard_vec(dev, shard, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
            let mut wk_b = Vec::with_capacity(local_heads);
            let mut wv_b = Vec::with_capacity(local_heads);
            for h_idx in 0..local_heads {
                wk_b.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_k_b.{h_idx}.weight"),
                    bytes,
                )?);
                wv_b.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_v_b.{h_idx}.weight"),
                    bytes,
                )?);
            }
            let wo = load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?;
            let indexer_attn_k =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_k.weight"), bytes)?;
            let indexer_k_norm =
                load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.weight"), bytes)?;
            let indexer_k_norm_b =
                load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.bias"), bytes)?;
            let indexer_attn_q_b =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_q_b.weight"), bytes)?;
            let indexer_proj =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.proj.weight"), bytes)?;
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            }
        };

        let attn_mhc = load_ernie55_mhc_shard(dev, shard, &format!("{pfx}.hc_attn"), bytes)?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn_mhc = load_ernie55_mhc_shard(dev, shard, &format!("{pfx}.hc_ffn"), bytes)?;

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55FfnWeights::Dense {
                gate: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate.weight"), bytes)?,
                up: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up.weight"), bytes)?,
                down: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down.weight"), bytes)?,
            }
        } else {
            Ernie55FfnWeights::LatentMoe {
                gate_inp: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_inp.weight"),
                    bytes,
                )?,
                exp_probs_b: load_shard_vec(dev, shard, &format!("{pfx}.exp_probs_b.bias"), bytes)?,
                exp_scale: load_shard_vec(dev, shard, &format!("{pfx}.exp_scale.weight"), bytes)?,
                routed_down: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_down.weight"),
                    bytes,
                )?,
                routed_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_norm.weight"),
                    bytes,
                )?,
                routed_up: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_up.weight"),
                    bytes,
                )?,
                gate_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_exps.weight"),
                    bytes,
                )?,
                up_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_up_exps.weight"),
                    bytes,
                )?,
                down_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_down_exps.weight"),
                    bytes,
                )?,
                shexp_gate: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_shexp.weight"),
                    bytes,
                )?,
                shexp_up: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_up_shexp.weight"),
                    bytes,
                )?,
                shexp_down: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_down_shexp.weight"),
                    bytes,
                )?,
            }
        };

        layers.push(Ernie55LayerWeights {
            global_layer_idx: l,
            attn_norm,
            attn_sinks,
            attn_vha,
            wq_a,
            attn_q_a_norm,
            wq_b,
            wqkv_gate,
            attn,
            attn_mhc,
            ffn_norm,
            ffn_mhc,
            ffn,
        });
    }

    Ok(Ernie55Weights {
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        yarn_freqs,
        layers,
    })
}
