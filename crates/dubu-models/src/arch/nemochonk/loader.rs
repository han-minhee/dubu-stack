#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_matrix, cpu_matmul,
    cpu_rms_norm, cpu_sigmoid, linear_blocksum, linear_normed_group, load_matrix,
    load_packed_moe_proj, load_vec, scatter_strided_cols, tp_allreduce_f32_inplace,
    upload_q8_0_soa_moe,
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
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn load_gguf_matrix_sharded(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<usize>,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    if ws <= 1 || shard_axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes);
    }
    let axis = shard_axis.unwrap();
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    if axis == 0 {
        if !rows.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} rows={rows} not divisible by ws={ws}"
            )));
        }
        let sr = rows / ws;
        let off = rank * sr * rb;
        let prep = prepare_raw_slice(
            &format!("{name}.tp{rank}"),
            info.ggml_type,
            sr,
            cols,
            &raw[off..off + sr * rb],
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        return Ok(wm);
    }
    if axis == 1 {
        if !cols.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} cols={cols} not divisible by ws={ws}"
            )));
        }
        let sc = cols / ws;
        let c0 = rank * sc;
        if sc.is_multiple_of(dt.block_size()) {
            let sub_rb = dt.row_bytes(sc)?;
            let col_byte_off = dt.row_bytes(c0)?;
            let mut sub_raw = Vec::with_capacity(rows * sub_rb);
            for r in 0..rows {
                let row_off = r * rb + col_byte_off;
                sub_raw.extend_from_slice(&raw[row_off..row_off + sub_rb]);
            }
            let prep = prepare_raw_slice(
                &format!("{name}.tp{rank}"),
                info.ggml_type,
                rows,
                sc,
                &sub_raw,
                opts.repack_soa,
            )?;
            let wm = upload_matrix(dev, prep);
            *bytes += wm.gpu_bytes();
            return Ok(wm);
        }
        let mut f32_sub = Vec::with_capacity(rows * sc);
        let mut row_tmp = vec![0.0f32; cols];
        for r in 0..rows {
            dubu_core::dequantize_row(dt, &raw[r * rb..(r + 1) * rb], &mut row_tmp)?;
            f32_sub.extend_from_slice(&row_tmp[c0..c0 + sc]);
        }
        let prep = prepare_raw_slice(
            &format!("{name}.tp{rank}"),
            dubu_gguf::GgmlType::F32,
            rows,
            sc,
            bytemuck::cast_slice(&f32_sub),
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        return Ok(wm);
    }
    Err(ModelError::Unsupported(format!(
        "invalid shard axis {axis} for {name}"
    )))
}

/// Slice a `[r_steps * n_heads * dim_per_head, cols]` matrix along the middle `n_heads` axis.
pub(super) fn load_gguf_gdp_head_repeated_sharded(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    r_steps: usize,
    n_heads: usize,
    dim_per_head: usize,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    if ws <= 1 {
        return load_matrix(dev, gguf, name, opts, bytes);
    }
    if !n_heads.is_multiple_of(ws) {
        return Err(ModelError::Unsupported(format!(
            "{name} n_heads={n_heads} not divisible by ws={ws}"
        )));
    }
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    let h_local = n_heads / ws;
    let step_rows = n_heads * dim_per_head;
    let local_step_rows = h_local * dim_per_head;
    let expected_rows = r_steps * step_rows;
    if rows != expected_rows {
        return Err(ModelError::Unsupported(format!(
            "{name} expected {expected_rows} rows, got {rows}"
        )));
    }
    let mut sub_raw = Vec::with_capacity(r_steps * local_step_rows * rb);
    for u in 0..r_steps {
        let r0 = u * step_rows + rank * local_step_rows;
        sub_raw.extend_from_slice(&raw[r0 * rb..(r0 + local_step_rows) * rb]);
    }
    let prep = prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        info.ggml_type,
        r_steps * local_step_rows,
        cols,
        &sub_raw,
        opts.repack_soa,
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub(super) fn load_gguf_moe_sharded_mxfp4_aware(
    dev: &UmaDevice,
    gguf: &GgufFile,
    packed_name: &str,
    per_exp_prefix: &str,
    n_experts: usize,
    shard_axis: Option<usize>,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<PackedMoeProj> {
    if ws <= 1 || shard_axis.is_none() || !gguf.tensors.contains_key(packed_name) {
        return load_packed_moe_proj(dev, gguf, packed_name, per_exp_prefix, n_experts, bytes);
    }
    let axis = shard_axis.unwrap();
    let info = gguf.tensor_info(packed_name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(packed_name)?;
    let exp_bytes = rows * rb;
    let (sr, sc) = if axis == 0 {
        if !rows.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{packed_name} expert rows={rows} not divisible by ws={ws}"
            )));
        }
        (rows / ws, cols)
    } else {
        if !cols.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{packed_name} expert cols={cols} not divisible by ws={ws}"
            )));
        }
        (rows, cols / ws)
    };
    let sub_rb = dt.row_bytes(sc)?;
    let block_bytes = dt.block_bytes();
    let blk_sz = dt.block_size();
    let slice_bytes = |dst: &mut Vec<u8>| -> Result<()> {
        for e in 0..slices {
            let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
            if axis == 0 {
                let r0 = rank * sr;
                dst.extend_from_slice(&eraw[r0 * rb..(r0 + sr) * rb]);
            } else {
                let c0_blk = (rank * sc) / blk_sz;
                let sub_blks = sc / blk_sz;
                for r in 0..rows {
                    let row_raw = &eraw[r * rb..(r + 1) * rb];
                    dst.extend_from_slice(
                        &row_raw[c0_blk * block_bytes..(c0_blk + sub_blks) * block_bytes],
                    );
                }
            }
        }
        Ok(())
    };
    if matches!(
        dt,
        DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::Q5_0
            | DType::IQ3_XXS
            | DType::IQ4_NL
            | DType::MXFP4
    ) && sc.is_multiple_of(blk_sz)
    {
        let mut cat = Vec::with_capacity(slices * sr * sub_rb);
        slice_bytes(&mut cat)?;
        let gpu = dev.create_u32_from_bytes(&cat);
        *bytes += gpu.byte_len() as u64;
        return Ok(PackedMoeProj::GgmlRaw {
            raw_u32: gpu,
            dtype: dt,
            n_experts: slices,
            rows_per_expert: sr,
            cols: sc,
        });
    }
    if dt == DType::Q8_0 && sc.is_multiple_of(32) {
        let mut cat = Vec::with_capacity(slices * sr * sub_rb);
        slice_bytes(&mut cat)?;
        return upload_q8_0_soa_moe(dev, &[(&cat, slices * sr)], slices, sr, sc, bytes);
    }
    let mut f32_sub = Vec::with_capacity(slices * sr * sc);
    let mut row_tmp = vec![0.0f32; cols];
    for e in 0..slices {
        let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        if axis == 0 {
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
    *bytes += (f32_sub.len() * 4) as u64;
    Ok(PackedMoeProj::F32 {
        buf: dev.create_f32(&f32_sub),
        n_experts: slices,
        rows_per_expert: sr,
        cols: sc,
    })
}

pub(super) fn load_gguf_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_vec(dev, gguf, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing expected tensor among {:?}",
        names
    )))
}

pub(super) fn load_gguf_vec_slice(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    off: usize,
    len: usize,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            let full = read_f32_vector(gguf, name)?;
            if off + len > full.len() {
                return Err(ModelError::Unsupported(format!(
                    "{name} slice [{off}..{}] out of bounds (len={})",
                    off + len,
                    full.len()
                )));
            }
            let gpu = dev.create_f32(&full[off..off + len]);
            *bytes += gpu.byte_len() as u64;
            return Ok(gpu);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing expected tensor among {:?}",
        names
    )))
}

pub(super) fn load_gguf_gdp_conv1d(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    r_steps: usize,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    conv_k: usize,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    let full = read_f32_vector(gguf, name)?;
    if ws <= 1 {
        let gpu = dev.create_f32(&full);
        *bytes += gpu.byte_len() as u64;
        return Ok(gpu);
    }
    let h_local = n_heads / ws;
    let total_ch = n_heads * (d_k + r_steps * (d_k + d_v));
    if full.len() != total_ch * conv_k {
        return Err(ModelError::Unsupported(format!(
            "{name} expected {} elems, got {}",
            total_ch * conv_k,
            full.len()
        )));
    }
    let mut sub = Vec::with_capacity(h_local * (d_k + r_steps * (d_k + d_v)) * conv_k);
    // q block: [h, d_k]
    let q0 = rank * h_local * d_k;
    sub.extend_from_slice(&full[q0 * conv_k..(q0 + h_local * d_k) * conv_k]);
    // k block: [r, h, d_k]
    let k_base = n_heads * d_k;
    for u in 0..r_steps {
        let r0 = k_base + u * n_heads * d_k + rank * h_local * d_k;
        sub.extend_from_slice(&full[r0 * conv_k..(r0 + h_local * d_k) * conv_k]);
    }
    // v block: [r, h, d_v]
    let v_base = k_base + r_steps * n_heads * d_k;
    for u in 0..r_steps {
        let r0 = v_base + u * n_heads * d_v + rank * h_local * d_v;
        sub.extend_from_slice(&full[r0 * conv_k..(r0 + h_local * d_v) * conv_k]);
    }
    let gpu = dev.create_f32(&sub);
    *bytes += gpu.byte_len() as u64;
    Ok(gpu)
}

pub fn load_nemochonk_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
    dist: Option<&DistContext>,
) -> Result<NemoChonkWeights> {
    let nc = &cfg.frontier.nemochonk;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let rank = dist.map_or(0, |d| d.rank());
    let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
    let layer_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());
    let has_tp = |axis: usize| is_tp.then_some(axis);

    let hc_head_read = load_vec(dev, gguf, "hc_head_read.weight", bytes)?;
    let mut layers = Vec::with_capacity(layer_range.len());

    let dk = nc.ssm_d_k;
    let dv = nc.ssm_d_v;
    let nh_ssm = nc.ssm_n_heads;
    let r_steps = nc.ssm_r_steps;
    let conv_k = nc.ssm_conv_kernel;
    let nh_ssm_local = nh_ssm / tp_ws;
    let mqa_heads_local = cfg.n_heads / tp_ws;

    for l in layer_range {
        let pfx = format!("blk.{l}");
        let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let hc_attn_read = load_vec(dev, gguf, &format!("{pfx}.hc_attn_read.weight"), bytes)?;
        let hc_attn_write = load_vec(dev, gguf, &format!("{pfx}.hc_attn_write.weight"), bytes)?;
        let hc_attn_mix = load_vec(dev, gguf, &format!("{pfx}.hc_attn_mix.weight"), bytes)?;

        let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
        let attn = if is_gdp {
            let wq = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_q.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wk = load_gguf_gdp_head_repeated_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_k.weight"),
                r_steps,
                nh_ssm,
                dk,
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wv = load_gguf_gdp_head_repeated_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_v.weight"),
                r_steps,
                nh_ssm,
                dv,
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wg = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_gate.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wo = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_output.weight"),
                has_tp(1),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let ssm_conv1d = load_gguf_gdp_conv1d(
                dev,
                gguf,
                &format!("{pfx}.ssm_conv1d.weight"),
                r_steps,
                nh_ssm,
                dk,
                dv,
                conv_k,
                rank,
                tp_ws,
                bytes,
            )?;
            let ssm_alpha = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.ssm_alpha.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let ssm_beta = load_gguf_gdp_head_repeated_sharded(
                dev,
                gguf,
                &format!("{pfx}.ssm_beta.weight"),
                r_steps,
                nh_ssm,
                1,
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let ssm_a = load_gguf_vec_slice(
                dev,
                gguf,
                &[&format!("{pfx}.ssm_a.weight"), &format!("{pfx}.ssm_a")],
                rank * nh_ssm_local,
                nh_ssm_local,
                bytes,
            )?;
            let ssm_dt_b = load_gguf_vec_slice(
                dev,
                gguf,
                &[
                    &format!("{pfx}.ssm_dt.bias"),
                    &format!("{pfx}.ssm_dt_b.weight"),
                ],
                rank * nh_ssm_local,
                nh_ssm_local,
                bytes,
            )?;
            let ssm_norm = load_gguf_vec_slice(
                dev,
                gguf,
                &[&format!("{pfx}.ssm_norm.weight")],
                rank * nh_ssm_local * dv,
                nh_ssm_local * dv,
                bytes,
            )?;
            NemoChonkAttnWeights::Gdp {
                wq,
                wk,
                wv,
                wg,
                wo,
                ssm_conv1d,
                ssm_alpha,
                ssm_beta,
                ssm_a,
                ssm_dt_b,
                ssm_norm,
                n_heads_local: nh_ssm_local,
                d_k: dk,
                d_v: dv,
                r_steps,
                conv_k,
            }
        } else {
            let wq = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_q.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wk = load_matrix(dev, gguf, &format!("{pfx}.attn_k.weight"), opts, bytes)?;
            let wv = load_matrix(dev, gguf, &format!("{pfx}.attn_v.weight"), opts, bytes)?;
            let wo = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_output.weight"),
                has_tp(1),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let indexer_q_norm =
                load_vec(dev, gguf, &format!("{pfx}.indexer.q_norm.weight"), bytes)?;
            let indexer_q_norm_b =
                load_vec(dev, gguf, &format!("{pfx}.indexer.q_norm.bias"), bytes)?;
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
            let indexer_attn_k = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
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
            NemoChonkAttnWeights::Mqa {
                wq,
                wk,
                wv,
                wo,
                indexer_q_norm,
                indexer_q_norm_b,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_attn_k,
                indexer_proj,
                local_heads: mqa_heads_local,
            }
        };

        let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
        let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
        let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if n_ff == 0 && n_ff_exp == 0 {
            (None, None, None, None, None)
        } else {
            let fnorm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
            let hfr = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_read.weight"), bytes)?;
            let hfw = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_write.weight"), bytes)?;
            let hfm = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_mix.weight"), bytes)?;
            let f = if n_ff_exp == 0 {
                let up = load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_up.weight"),
                    has_tp(0),
                    rank,
                    tp_ws,
                    opts,
                    bytes,
                )?;
                let down = load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_down.weight"),
                    has_tp(1),
                    rank,
                    tp_ws,
                    opts,
                    bytes,
                )?;
                NemoChonkFfnWeights::Dense { up, down }
            } else {
                let hc_moe_read = Some(load_vec(
                    dev,
                    gguf,
                    &format!("{pfx}.hc_moe_read.weight"),
                    bytes,
                )?);
                let pre_exp_norm = Some(load_vec(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_pre_exp_norm.weight"),
                    bytes,
                )?);
                let gate_inp = load_matrix(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_gate_inp.weight"),
                    opts,
                    bytes,
                )?;
                let exp_probs_b = load_gguf_vec_any(
                    dev,
                    gguf,
                    &[
                        &format!("{pfx}.exp_probs_b.bias"),
                        &format!("{pfx}.ffn_exp_probs_b.bias"),
                    ],
                    bytes,
                )?;
                let latent_down = load_matrix(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_latent_down.weight"),
                    opts,
                    bytes,
                )?;
                let latent_up = load_matrix(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_latent_up.weight"),
                    opts,
                    bytes,
                )?;
                let routed_norm =
                    load_vec(dev, gguf, &format!("{pfx}.ffn_routed_norm.weight"), bytes)?;
                let up_exps = load_gguf_moe_sharded_mxfp4_aware(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_up_exps.weight"),
                    &format!("{pfx}.ffn_up"),
                    cfg.n_experts,
                    has_tp(0),
                    rank,
                    tp_ws,
                    bytes,
                )?;
                let down_exps = load_gguf_moe_sharded_mxfp4_aware(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_down_exps.weight"),
                    &format!("{pfx}.ffn_down"),
                    cfg.n_experts,
                    has_tp(1),
                    rank,
                    tp_ws,
                    bytes,
                )?;
                let shexp_up = load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_up_shexp.weight"),
                    has_tp(0),
                    rank,
                    tp_ws,
                    opts,
                    bytes,
                )?;
                let shexp_down = load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_down_shexp.weight"),
                    has_tp(1),
                    rank,
                    tp_ws,
                    opts,
                    bytes,
                )?;
                NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read,
                    pre_exp_norm,
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up_exps,
                    down_exps,
                    shexp_up,
                    shexp_down,
                }
            };
            (Some(fnorm), Some(hfr), Some(hfw), Some(hfm), Some(f))
        };

        layers.push(NemoChonkLayerWeights {
            global_layer_idx: l,
            attn_norm,
            hc_attn_read,
            hc_attn_write,
            hc_attn_mix,
            attn,
            ffn_norm,
            hc_ffn_read,
            hc_ffn_write,
            hc_ffn_mix,
            ffn,
        });
    }

    let owns_last = dist
        .filter(|d| d.is_pp())
        .is_none_or(|d| d.rank() + 1 == d.world_size());
    let mtp = if nc.mtp_layers > 0 && owns_last {
        let ml = cfg.n_layers;
        let pfx = format!("blk.{ml}");
        if gguf
            .tensors
            .contains_key(&format!("{pfx}.nextn.eh_proj.weight"))
        {
            let eh_proj = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.nextn.eh_proj.weight"),
                opts,
                bytes,
            )?;
            let enorm = load_vec(dev, gguf, &format!("{pfx}.nextn.enorm.weight"), bytes)?;
            let hnorm = load_vec(dev, gguf, &format!("{pfx}.nextn.hnorm.weight"), bytes)?;
            let shared_head_norm = load_vec(
                dev,
                gguf,
                &format!("{pfx}.nextn.shared_head_norm.weight"),
                bytes,
            )?;
            let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
            let wq = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_q.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let wk = load_matrix(dev, gguf, &format!("{pfx}.attn_k.weight"), opts, bytes)?;
            let wv = load_matrix(dev, gguf, &format!("{pfx}.attn_v.weight"), opts, bytes)?;
            let wo = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_output.weight"),
                has_tp(1),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let indexer_q_norm =
                load_vec(dev, gguf, &format!("{pfx}.indexer.q_norm.weight"), bytes)?;
            let indexer_q_norm_b =
                load_vec(dev, gguf, &format!("{pfx}.indexer.q_norm.bias"), bytes)?;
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
            let indexer_attn_k = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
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
            let attn = NemoChonkAttnWeights::Mqa {
                wq,
                wk,
                wv,
                wo,
                indexer_q_norm,
                indexer_q_norm_b,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_attn_k,
                indexer_proj,
                local_heads: mqa_heads_local,
            };
            let ffn_norm = Some(load_vec(
                dev,
                gguf,
                &format!("{pfx}.ffn_norm.weight"),
                bytes,
            )?);
            let pre_exp_norm = if gguf
                .tensors
                .contains_key(&format!("{pfx}.ffn_pre_exp_norm.weight"))
            {
                Some(load_vec(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_pre_exp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            };
            let gate_inp = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_inp.weight"),
                opts,
                bytes,
            )?;
            let exp_probs_b = load_gguf_vec_any(
                dev,
                gguf,
                &[
                    &format!("{pfx}.exp_probs_b.bias"),
                    &format!("{pfx}.ffn_exp_probs_b.bias"),
                ],
                bytes,
            )?;
            let latent_down = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_latent_down.weight"),
                opts,
                bytes,
            )?;
            let latent_up = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_latent_up.weight"),
                opts,
                bytes,
            )?;
            let routed_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_routed_norm.weight"), bytes)?;
            let up_exps = load_gguf_moe_sharded_mxfp4_aware(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_exps.weight"),
                &format!("{pfx}.ffn_up"),
                cfg.n_experts,
                has_tp(0),
                rank,
                tp_ws,
                bytes,
            )?;
            let down_exps = load_gguf_moe_sharded_mxfp4_aware(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_exps.weight"),
                &format!("{pfx}.ffn_down"),
                cfg.n_experts,
                has_tp(1),
                rank,
                tp_ws,
                bytes,
            )?;
            let shexp_up = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_shexp.weight"),
                has_tp(0),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            let shexp_down = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_shexp.weight"),
                has_tp(1),
                rank,
                tp_ws,
                opts,
                bytes,
            )?;
            Some(NemoChonkMtpWeights {
                eh_proj,
                enorm,
                hnorm,
                shared_head_norm,
                attn_norm,
                attn,
                ffn_norm,
                ffn: Some(NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read: None,
                    pre_exp_norm,
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up_exps,
                    down_exps,
                    shexp_up,
                    shexp_down,
                }),
            })
        } else {
            None
        }
    } else {
        None
    };

    Ok(NemoChonkWeights {
        hc_head_read,
        layers,
        mtp,
    })
}

pub fn load_nemochonk_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<NemoChonkWeights> {
    let nc = &cfg.frontier.nemochonk;
    let hc_head_read = load_shard_vec(dev, shard, "hc_head_read.weight", bytes)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let hc_attn_read =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_read.weight"), bytes)?;
        let hc_attn_write =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_write.weight"), bytes)?;
        let hc_attn_mix = load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_mix.weight"), bytes)?;

        let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
        let attn = if is_gdp {
            let ssm_a_name = if shard.tensor(&format!("{pfx}.ssm_a.weight")).is_ok() {
                format!("{pfx}.ssm_a.weight")
            } else {
                format!("{pfx}.ssm_a")
            };
            NemoChonkAttnWeights::Gdp {
                wq: load_shard_matrix(dev, shard, &format!("{pfx}.attn_q.weight"), bytes)?,
                wk: load_shard_matrix(dev, shard, &format!("{pfx}.attn_k.weight"), bytes)?,
                wv: load_shard_matrix(dev, shard, &format!("{pfx}.attn_v.weight"), bytes)?,
                wg: load_shard_matrix(dev, shard, &format!("{pfx}.attn_gate.weight"), bytes)?,
                wo: load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?,
                ssm_conv1d: load_shard_vec(dev, shard, &format!("{pfx}.ssm_conv1d.weight"), bytes)?,
                ssm_alpha: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ssm_alpha.weight"),
                    bytes,
                )?,
                ssm_beta: load_shard_matrix(dev, shard, &format!("{pfx}.ssm_beta.weight"), bytes)?,
                ssm_a: load_shard_vec(dev, shard, &ssm_a_name, bytes)?,
                ssm_dt_b: load_shard_vec(dev, shard, &format!("{pfx}.ssm_dt.bias"), bytes)?,
                ssm_norm: load_shard_vec(dev, shard, &format!("{pfx}.ssm_norm.weight"), bytes)?,
                n_heads_local: nc.ssm_n_heads,
                d_k: nc.ssm_d_k,
                d_v: nc.ssm_d_v,
                r_steps: nc.ssm_r_steps,
                conv_k: nc.ssm_conv_kernel,
            }
        } else {
            NemoChonkAttnWeights::Mqa {
                wq: load_shard_matrix(dev, shard, &format!("{pfx}.attn_q.weight"), bytes)?,
                wk: load_shard_matrix(dev, shard, &format!("{pfx}.attn_k.weight"), bytes)?,
                wv: load_shard_matrix(dev, shard, &format!("{pfx}.attn_v.weight"), bytes)?,
                wo: load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?,
                indexer_q_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.q_norm.weight"),
                    bytes,
                )?,
                indexer_q_norm_b: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.q_norm.bias"),
                    bytes,
                )?,
                indexer_k_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.k_norm.weight"),
                    bytes,
                )?,
                indexer_k_norm_b: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.k_norm.bias"),
                    bytes,
                )?,
                indexer_attn_q_b: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.attn_q_b.weight"),
                    bytes,
                )?,
                indexer_attn_k: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.attn_k.weight"),
                    bytes,
                )?,
                indexer_proj: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.indexer.proj.weight"),
                    bytes,
                )?,
                local_heads: cfg.n_heads,
            }
        };

        let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
        let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
        let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if n_ff == 0 && n_ff_exp == 0 {
            (None, None, None, None, None)
        } else {
            let fnorm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
            let hfr = load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_read.weight"), bytes)?;
            let hfw = load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_write.weight"), bytes)?;
            let hfm = load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_mix.weight"), bytes)?;
            let f = if n_ff_exp == 0 {
                NemoChonkFfnWeights::Dense {
                    up: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up.weight"), bytes)?,
                    down: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down.weight"), bytes)?,
                }
            } else {
                NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read: Some(load_shard_vec(
                        dev,
                        shard,
                        &format!("{pfx}.hc_moe_read.weight"),
                        bytes,
                    )?),
                    pre_exp_norm: Some(load_shard_vec(
                        dev,
                        shard,
                        &format!("{pfx}.ffn_pre_exp_norm.weight"),
                        bytes,
                    )?),
                    gate_inp: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{pfx}.ffn_gate_inp.weight"),
                        bytes,
                    )?,
                    exp_probs_b: {
                        let cand = format!("{pfx}.exp_probs_b.bias");
                        let key = if shard.tensor(&cand).is_ok() {
                            cand
                        } else {
                            format!("{pfx}.ffn_exp_probs_b.bias")
                        };
                        load_shard_vec(dev, shard, &key, bytes)?
                    },
                    latent_down: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{pfx}.ffn_latent_down.weight"),
                        bytes,
                    )?,
                    latent_up: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{pfx}.ffn_latent_up.weight"),
                        bytes,
                    )?,
                    routed_norm: load_shard_vec(
                        dev,
                        shard,
                        &format!("{pfx}.ffn_routed_norm.weight"),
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
            (Some(fnorm), Some(hfr), Some(hfw), Some(hfm), Some(f))
        };

        layers.push(NemoChonkLayerWeights {
            global_layer_idx: l,
            attn_norm,
            hc_attn_read,
            hc_attn_write,
            hc_attn_mix,
            attn,
            ffn_norm,
            hc_ffn_read,
            hc_ffn_write,
            hc_ffn_mix,
            ffn,
        });
    }

    Ok(NemoChonkWeights {
        hc_head_read,
        layers,
        mtp: None,
    })
}
