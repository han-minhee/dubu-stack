use std::collections::HashMap;
use std::time::Instant;

use dubu_core::{DType, DubuShardFile};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};

use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_matrix, cpu_matmul,
    cpu_rms_norm, cpu_sigmoid, load_matrix, load_packed_moe_proj, load_vec, scatter_strided_cols,
    tp_allreduce_f32_inplace, upload_q8_0_soa_moe,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_packed_moe, load_shard_vec, prepare_raw_slice,
    read_f32_vector, upload_matrix,
};

#[allow(clippy::large_enum_variant)]
pub enum NemoChonkAttnWeights {
    Gdp {
        wq: WeightMatrix,        // [local_h * d_k, H] (col-parallel)
        wk: WeightMatrix,        // [r * local_h * d_k, H] (head-strided col-parallel)
        wv: WeightMatrix,        // [r * local_h * d_v, H] (head-strided col-parallel)
        wg: WeightMatrix,        // [local_h * d_v, H] (col-parallel)
        wo: WeightMatrix,        // [H, local_h * d_v] (row-parallel)
        ssm_conv1d: GpuBuffer,   // [local_channels * conv_k] (F32)
        ssm_alpha: WeightMatrix, // [local_h, H] (col-parallel)
        ssm_beta: WeightMatrix,  // [r * local_h, H] (head-strided col-parallel)
        ssm_a: GpuBuffer,        // [local_h] (F32)
        ssm_dt_b: GpuBuffer,     // [local_h] (F32)
        ssm_norm: GpuBuffer,     // [local_h * d_v] (F32)
        n_heads_local: usize,
        d_k: usize,
        d_v: usize,
        r_steps: usize,
        conv_k: usize,
    },
    Mqa {
        wq: WeightMatrix,               // [local_heads * head_dim, H] (col-parallel)
        wk: WeightMatrix,               // [head_dim, H] (replicated)
        wv: WeightMatrix,               // [head_dim, H] (replicated)
        wo: WeightMatrix,               // [H, local_heads * head_dim] (row-parallel)
        indexer_q_norm: GpuBuffer,      // [H]
        indexer_q_norm_b: GpuBuffer,    // [H]
        indexer_k_norm: GpuBuffer,      // [idx_dim]
        indexer_k_norm_b: GpuBuffer,    // [idx_dim]
        indexer_attn_q_b: WeightMatrix, // [idx_heads * idx_dim, H] (replicated)
        indexer_attn_k: WeightMatrix,   // [idx_dim, H] (replicated)
        indexer_proj: WeightMatrix,     // [idx_heads, H] (replicated)
        local_heads: usize,
    },
}

#[allow(clippy::large_enum_variant)]
pub enum NemoChonkFfnWeights {
    Dense {
        up: WeightMatrix,   // [local_inter, H] (col-parallel)
        down: WeightMatrix, // [H, local_inter] (row-parallel)
    },
    LatentMoe {
        hc_moe_read: Option<GpuBuffer>,  // [hc_mult] (None for MTP)
        pre_exp_norm: Option<GpuBuffer>, // [H]
        gate_inp: WeightMatrix,          // [n_experts, H] (replicated)
        exp_probs_b: GpuBuffer,          // [n_experts] (F32)
        latent_down: WeightMatrix,       // [moe_latent_size, H] (replicated)
        latent_up: WeightMatrix,         // [H, moe_latent_size] (replicated)
        routed_norm: GpuBuffer,          // [moe_latent_size] (F32)
        up_exps: PackedMoeProj,          // [n_experts, local_moe_inter, moe_latent_size]
        down_exps: PackedMoeProj,        // [n_experts, moe_latent_size, local_moe_inter]
        shexp_up: WeightMatrix,          // [local_moe_inter, H] (col-parallel)
        shexp_down: WeightMatrix,        // [H, local_moe_inter] (row-parallel)
    },
}

pub struct NemoChonkLayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub hc_attn_read: GpuBuffer,
    pub hc_attn_write: GpuBuffer,
    pub hc_attn_mix: GpuBuffer,
    pub attn: NemoChonkAttnWeights,
    pub ffn_norm: Option<GpuBuffer>,
    pub hc_ffn_read: Option<GpuBuffer>,
    pub hc_ffn_write: Option<GpuBuffer>,
    pub hc_ffn_mix: Option<GpuBuffer>,
    pub ffn: Option<NemoChonkFfnWeights>,
}

pub struct NemoChonkMtpWeights {
    pub eh_proj: WeightMatrix,       // [H, 2*H]
    pub enorm: GpuBuffer,            // [H]
    pub hnorm: GpuBuffer,            // [H]
    pub shared_head_norm: GpuBuffer, // [H]
    pub attn_norm: GpuBuffer,        // [H]
    pub attn: NemoChonkAttnWeights,  // Mqa
    pub ffn_norm: Option<GpuBuffer>, // [H]
    pub ffn: Option<NemoChonkFfnWeights>,
}

pub struct NemoChonkWeights {
    pub hc_head_read: GpuBuffer, // [hc_mult]
    pub layers: Vec<NemoChonkLayerWeights>,
    pub mtp: Option<NemoChonkMtpWeights>,
}

impl NemoChonkAttnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Gdp {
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
                ..
            } => {
                wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wg.gpu_bytes()
                    + wo.gpu_bytes()
                    + ssm_alpha.gpu_bytes()
                    + ssm_beta.gpu_bytes()
                    + (ssm_conv1d.byte_len()
                        + ssm_a.byte_len()
                        + ssm_dt_b.byte_len()
                        + ssm_norm.byte_len()) as u64
            }
            Self::Mqa {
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
                ..
            } => {
                wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wo.gpu_bytes()
                    + indexer_attn_q_b.gpu_bytes()
                    + indexer_attn_k.gpu_bytes()
                    + indexer_proj.gpu_bytes()
                    + (indexer_q_norm.byte_len()
                        + indexer_q_norm_b.byte_len()
                        + indexer_k_norm.byte_len()
                        + indexer_k_norm_b.byte_len()) as u64
            }
        }
    }
}

impl NemoChonkFfnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Dense { up, down } => up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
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
            } => {
                gate_inp.gpu_bytes()
                    + latent_down.gpu_bytes()
                    + latent_up.gpu_bytes()
                    + up_exps.byte_size()
                    + down_exps.byte_size()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + hc_moe_read.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + pre_exp_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + (exp_probs_b.byte_len() + routed_norm.byte_len()) as u64
            }
        }
    }

    pub fn active_decode_bytes(&self, k_used: usize) -> u64 {
        match self {
            Self::Dense { up, down } => up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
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
            } => {
                gate_inp.gpu_bytes()
                    + latent_down.gpu_bytes()
                    + latent_up.gpu_bytes()
                    + up_exps.active_gpu_bytes(k_used)
                    + down_exps.active_gpu_bytes(k_used)
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + hc_moe_read.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + pre_exp_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + (exp_probs_b.byte_len() + routed_norm.byte_len()) as u64
            }
        }
    }
}

impl NemoChonkLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        (self.attn_norm.byte_len()
            + self.hc_attn_read.byte_len()
            + self.hc_attn_write.byte_len()
            + self.hc_attn_mix.byte_len()
            + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_read.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_write.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_mix.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self.ffn.as_ref().map_or(0, NemoChonkFfnWeights::gpu_bytes)
    }

    pub fn active_decode_bytes(&self, k_used: usize) -> u64 {
        (self.attn_norm.byte_len()
            + self.hc_attn_read.byte_len()
            + self.hc_attn_write.byte_len()
            + self.hc_attn_mix.byte_len()
            + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_read.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_write.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_mix.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self
                .ffn
                .as_ref()
                .map_or(0, |f| f.active_decode_bytes(k_used))
    }
}

impl NemoChonkMtpWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.eh_proj.gpu_bytes()
            + (self.enorm.byte_len()
                + self.hnorm.byte_len()
                + self.shared_head_norm.byte_len()
                + self.attn_norm.byte_len()
                + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self.ffn.as_ref().map_or(0, NemoChonkFfnWeights::gpu_bytes)
    }
}

impl NemoChonkWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_head_read.byte_len() as u64
            + self
                .layers
                .iter()
                .map(NemoChonkLayerWeights::gpu_bytes)
                .sum::<u64>()
            + self.mtp.as_ref().map_or(0, NemoChonkMtpWeights::gpu_bytes)
    }

    pub fn active_decode_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_head_read.byte_len() as u64
            + self
                .layers
                .iter()
                .map(|l| l.active_decode_bytes(n_experts_used))
                .sum::<u64>()
    }
}

fn load_gguf_matrix_sharded(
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
fn load_gguf_gdp_head_repeated_sharded(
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

fn load_gguf_moe_sharded_mxfp4_aware(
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

fn load_gguf_vec_any(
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

fn load_gguf_vec_slice(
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

fn load_gguf_gdp_conv1d(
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

fn gpu_forward_nemochonk_routed_moe(
    dev: &UmaDevice,
    up_exps: &PackedMoeProj,
    down_exps: &PackedMoeProj,
    inp: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff: usize,
    n_experts: usize,
    k_used: usize,
    limit: f32,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let act_kind = 4u32;
    let total_slots = batch * k_used;
    if scratch.q4_moe_act.len < total_slots * d_ff {
        scratch.q4_moe_act = dev.empty_f32((total_slots * d_ff).next_power_of_two());
    }
    if (up_exps.expects_fwht_input() || down_exps.expects_fwht_input())
        && scratch.mm_normed_fwht.len < batch * in_dim
    {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    if down_exps.expects_fwht_input() && scratch.q4_moe_act_rot.len < total_slots * d_ff {
        scratch.q4_moe_act_rot = dev.empty_f32((total_slots * d_ff).next_power_of_two());
    }

    if let (
        PackedMoeProj::GgmlRaw {
            raw_u32: up_raw,
            dtype: up_dt,
            ..
        },
        PackedMoeProj::GgmlRaw {
            raw_u32: dn_raw,
            dtype: dn_dt,
            ..
        },
    ) = (up_exps, down_exps)
    {
        if batch >= 8 {
            scratch.ensure_hy4_moe_grouped(dev, batch, n_experts, k_used, d_ff, in_dim);
            moe::moe_forward_ggml_raw_ungated_relu_sqr_grouped(
                dev,
                up_raw,
                *up_dt,
                dn_raw,
                *dn_dt,
                inp,
                top_idx,
                top_w,
                &scratch.q4_moe_expert_offsets,
                &scratch.q4_moe_sorted_tok,
                &scratch.q4_moe_sorted_w,
                &scratch.q4_moe_slot_to_sorted,
                &scratch.hy4_moe_act,
                &scratch.q4_moe_grouped_out,
                out_buf,
                batch,
                n_experts,
                in_dim,
                d_ff,
                k_used,
                limit,
            );
            return Ok(());
        }
        moe::moe_stage1_ggml_raw_ungated_relu_sqr(
            dev,
            up_raw,
            *up_dt,
            inp,
            top_idx,
            &scratch.q4_moe_act,
            batch,
            in_dim,
            d_ff,
            k_used,
            limit,
        );
        scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
        moe::moe_stage2_ggml_raw_with_scratch(
            dev,
            dn_raw,
            *dn_dt,
            &scratch.q4_moe_act,
            top_idx,
            top_w,
            out_buf,
            Some(&scratch.mm_moe_slot_out),
            batch,
            in_dim,
            d_ff,
            k_used,
        );
        return Ok(());
    }

    if let (PackedMoeProj::F32 { buf: u_f32, .. }, PackedMoeProj::F32 { buf: d_f32, .. }) =
        (up_exps, down_exps)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            u_f32,
            u_f32,
            d_f32,
            inp,
            top_idx,
            top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff,
            k_used,
            0.0,
            limit,
            act_kind,
        );
        return Ok(());
    }

    if up_exps.expects_fwht_input() {
        uma_quant_kernels::fwht_rows_block32(dev, inp, &scratch.mm_normed_fwht, batch * in_dim);
    }

    let max_tiles = (total_slots / 16 + 512).min(total_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };

    match up_exps {
        PackedMoeProj::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            moe::moe_stage1_q8_0_soa_f32_act(
                dev,
                qs,
                scales,
                qs,
                scales,
                inp,
                top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
                0.0,
                limit,
                act_kind,
            );
        }
        PackedMoeProj::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            ..
        } => {
            moe::moe_stage1_uprog24_act(
                dev,
                plane_hi,
                plane_lo,
                scales,
                plane_hi,
                plane_lo,
                scales,
                &scratch.mm_normed_fwht,
                top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_exps.expects_fwht_input() {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
                false,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            ..
        } => {
            moe::moe_stage1_u3_sliced(
                dev,
                plane_b2,
                plane_b1,
                scales,
                plane_b2,
                plane_b1,
                scales,
                &scratch.mm_normed_fwht,
                top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2, scales, ..
        } => {
            moe::moe_stage1_u2_i8(
                dev,
                plane_b2,
                scales,
                plane_b2,
                scales,
                &scratch.mm_normed_fwht,
                top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
            );
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "NemoChonk MoE Stage 1 unsupported projection format: {:?}",
                other.n_experts()
            )));
        }
    }

    let stage2_needs_standalone_fwht =
        down_exps.expects_fwht_input() && !matches!(up_exps, PackedMoeProj::UProg24 { .. });
    if stage2_needs_standalone_fwht {
        uma_quant_kernels::fwht_rows_block32(
            dev,
            &scratch.q4_moe_act,
            &scratch.q4_moe_act_rot,
            total_slots * d_ff,
        );
    }

    match down_exps {
        PackedMoeProj::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                qs,
                scales,
                &scratch.q4_moe_act,
                top_idx,
                top_w,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
        }
        PackedMoeProj::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            ..
        } => {
            scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
            moe::moe_stage2_uprog24_ex(
                dev,
                plane_hi,
                plane_lo,
                scales,
                &scratch.q4_moe_act_rot,
                top_idx,
                top_w,
                None,
                Some(&scratch.mm_moe_slot_out),
                None,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                false,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            ..
        } => {
            moe::moe_stage2_u3_sliced(
                dev,
                plane_b2,
                plane_b1,
                scales,
                &scratch.q4_moe_act_rot,
                top_idx,
                top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2, scales, ..
        } => {
            moe::moe_stage2_u2_i8(
                dev,
                plane_b2,
                scales,
                &scratch.q4_moe_act_rot,
                top_idx,
                top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
            );
        }
        PackedMoeProj::GgmlRaw { raw_u32, dtype, .. } => {
            scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
            moe::moe_stage2_ggml_raw_with_scratch(
                dev,
                raw_u32,
                *dtype,
                &scratch.q4_moe_act,
                top_idx,
                top_w,
                out_buf,
                Some(&scratch.mm_moe_slot_out),
                batch,
                in_dim,
                d_ff,
                k_used,
            );
        }
        PackedMoeProj::F32 { buf, .. } => {
            // Fallback for mixed F32 down with non-F32 stage1
            let act_host = dev.read_f32(&scratch.q4_moe_act)?;
            let idx_host = dev.read_u32(top_idx)?;
            let w_host = dev.read_f32(top_w)?;
            let d_host = dev.read_f32(buf)?;
            let mut out_host = vec![0.0f32; batch * in_dim];
            for t in 0..batch {
                for s in 0..k_used {
                    let ex = idx_host[t * k_used + s] as usize;
                    let w = w_host[t * k_used + s];
                    let a = &act_host[(t * k_used + s) * d_ff..(t * k_used + s + 1) * d_ff];
                    for r in 0..in_dim {
                        let d_row = &d_host[(ex * in_dim + r) * d_ff..(ex * in_dim + r + 1) * d_ff];
                        let dot: f32 = a.iter().zip(d_row).map(|(x, y)| x * y).sum();
                        out_host[t * in_dim + r] += w * dot;
                    }
                }
            }
            dev.write_bytes(out_buf, bytemuck::cast_slice(&out_host));
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Stage 2 MoE weight format in NemoChonk".into(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_nemochonk_attn(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    layer_idx: usize,
    attn: &NemoChonkAttnWeights,
    normed_in: &GpuBuffer,
    o_out: &GpuBuffer,
    kv: &PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let eps = cfg.rms_norm_eps;
    let h = cfg.hidden_size;

    match attn {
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
            n_heads_local,
            d_k,
            d_v,
            r_steps,
            conv_k,
        } => {
            let nh_l = *n_heads_local;
            let dk = *d_k;
            let dv = *d_v;
            let r = *r_steps;
            let ck = *conv_k;
            let q_dim_l = nh_l * dk;
            let k_dim_l = r * nh_l * dk;
            let v_dim_l = r * nh_l * dv;
            let channels_l = q_dim_l + k_dim_l + v_dim_l;
            let steps = batch * r;

            let q_proj = dev.empty_f32(batch * q_dim_l);
            let k_proj = dev.empty_f32(batch * k_dim_l);
            let v_proj = dev.empty_f32(batch * v_dim_l);
            wq.linear(dev, normed_in, &q_proj, &scratch.partial_scratch, batch);
            wk.linear(dev, normed_in, &k_proj, &scratch.partial_scratch, batch);
            wv.linear(dev, normed_in, &v_proj, &scratch.partial_scratch, batch);

            let qkv_buf = dev.empty_f32(batch * channels_l);
            let mixed_buf = dev.empty_f32(batch * channels_l);
            scatter_strided_cols(dev, &q_proj, &qkv_buf, batch, channels_l, 0, q_dim_l);
            scatter_strided_cols(dev, &k_proj, &qkv_buf, batch, channels_l, q_dim_l, k_dim_l);
            scatter_strided_cols(
                dev,
                &v_proj,
                &qkv_buf,
                batch,
                channels_l,
                q_dim_l + k_dim_l,
                v_dim_l,
            );

            let hist = ck.saturating_sub(1).max(1);
            let cstate = seq
                .conv_states
                .entry(layer_idx)
                .or_insert_with(|| dev.zeros_f32(hist * channels_l));
            deltanet::ssm_conv1d(
                dev, &qkv_buf, cstate, ssm_conv1d, &mixed_buf, batch, channels_l, ck, 1, true,
            );

            let alpha_buf = dev.empty_f32(batch * nh_l);
            let beta_raw_buf = dev.empty_f32(steps * nh_l);
            ssm_alpha.linear(dev, normed_in, &alpha_buf, &scratch.partial_scratch, batch);
            ssm_beta.linear(
                dev,
                normed_in,
                &beta_raw_buf,
                &scratch.partial_scratch,
                batch,
            );

            if scratch.q4_dn_q.len < steps * nh_l * dk {
                scratch.q4_dn_q = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
            }
            if scratch.q4_dn_k.len < steps * nh_l * dk {
                scratch.q4_dn_k = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
            }
            if scratch.q4_dn_v.len < steps * nh_l * dv {
                scratch.q4_dn_v = dev.empty_f32((steps * nh_l * dv).next_power_of_two().max(4));
            }
            if scratch.q4_dn_g.len < steps * nh_l {
                scratch.q4_dn_g = dev.empty_f32((steps * nh_l).next_power_of_two());
            }
            if scratch.q4_dn_beta.len < steps * nh_l {
                scratch.q4_dn_beta = dev.empty_f32((steps * nh_l).next_power_of_two());
            }
            if scratch.q4_dn_out.len < steps * nh_l * dv {
                scratch.q4_dn_out = dev.empty_f32((steps * nh_l * dv).next_power_of_two());
            }

            deltanet::gdp_split_l2norm_expand(
                dev,
                &mixed_buf,
                &alpha_buf,
                &beta_raw_buf,
                ssm_dt_b,
                ssm_a,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                &scratch.q4_dn_g,
                &scratch.q4_dn_beta,
                batch,
                nh_l,
                dk,
                dv,
                r,
                1e-6,
                nc.ssm_decay_min,
            );

            let sstate = seq
                .ssm_states
                .entry(layer_idx)
                .or_insert_with(|| dev.zeros_f32(nh_l * dv * dk));
            let q_scale = 1.0 / (dk as f32).sqrt();
            if steps > 32
                && dk == 128
                && dv.is_multiple_of(8)
                && dev.plane_size_min >= 16
                && scratch.q4_dn_q.len.is_multiple_of(4)
                && scratch.q4_dn_k.len.is_multiple_of(4)
                && sstate.len.is_multiple_of(4)
            {
                let wy_w = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
                let wy_u = dev.empty_f32((steps * nh_l * dv).next_power_of_two().max(4));
                let wy_gcum = dev.empty_f32(steps * nh_l);
                deltanet::gated_delta_rule_prefill_chunked_wy(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &scratch.q4_dn_beta,
                    &scratch.q4_dn_g,
                    &wy_w,
                    &wy_u,
                    &wy_gcum,
                    sstate,
                    &scratch.q4_dn_out,
                    steps,
                    nh_l,
                    nh_l,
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
                    steps,
                    nh_l,
                    nh_l,
                    dk,
                    dv,
                    q_scale,
                );
            }

            let v_tot_l = nh_l * dv;
            let gate_buf = dev.empty_f32(batch * v_tot_l);
            let gated_out = dev.empty_f32(batch * v_tot_l);
            wg.linear(dev, normed_in, &gate_buf, &scratch.partial_scratch, batch);
            deltanet::gdp_extract_gate_rmsnorm(
                dev,
                &scratch.q4_dn_out,
                &gate_buf,
                ssm_norm,
                &gated_out,
                batch,
                nh_l,
                dv,
                r,
                eps,
            );
            wo.linear(dev, &gated_out, o_out, &scratch.partial_scratch, batch);
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                o_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            Ok(())
        }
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
            local_heads,
        } => {
            let lnh = *local_heads;
            let hd = cfg.head_dim;
            let idx_dim = nc.indexer_head_dim;
            let idx_nh = nc.indexer_n_heads;
            let kv_q8 = kv.config.dtype.is_q8();
            if !matches!(
                kv.config.dtype,
                dubu_kv::KvDType::F16 | dubu_kv::KvDType::Q8_0
            ) {
                return Err(ModelError::Unsupported(format!(
                    "NemoChonk MQA supports F16/Q8_0 KV cache, got {:?}",
                    kv.config.dtype
                )));
            }
            let block_size = kv.config.block_size;
            let row_stride_u32 = kv.layer_row_strides[layer_idx];

            wq.linear(dev, normed_in, &scratch.q, &scratch.partial_scratch, batch);
            wk.linear(dev, normed_in, &scratch.k, &scratch.partial_scratch, batch);
            wv.linear(dev, normed_in, &scratch.v, &scratch.partial_scratch, batch);

            rope::kv_write_only(
                dev,
                &scratch.k,
                &scratch.v,
                &seq.gpu_table,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                start_pos,
                batch,
                1,
                hd,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            // Cache indexer keys LayerNorm(indexer_k(cur), eps=1e-6) without RoPE.
            let max_len = (kv.config.block_size * kv.config.max_blocks).max(start_pos + batch + 1);
            indexer_attn_k.linear(
                dev,
                normed_in,
                &scratch.hy4_idx_iv,
                &scratch.partial_scratch,
                batch,
            );
            norm::layer_norm(
                dev,
                &scratch.hy4_idx_iv,
                indexer_k_norm,
                Some(indexer_k_norm_b),
                &scratch.hy4_idx_k,
                batch,
                idx_dim,
                nc.layer_norm_eps,
            );
            let ik_cache = seq
                .indexer_k_raw
                .entry(layer_idx)
                .or_insert_with(|| dev.zeros_f32(max_len * idx_dim))
                .clone();
            copy_slice(
                dev,
                &scratch.hy4_idx_k,
                &ik_cache,
                0,
                start_pos * idx_dim,
                batch * idx_dim,
            );

            let total_kv = start_pos + batch;
            let attn_scale = 1.0 / (hd as f32).sqrt();
            if total_kv <= nc.indexer_top_k {
                attention::flash_attention_with_split(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    start_pos,
                    batch,
                    lnh,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );
            } else {
                let qn_buf = dev.empty_f32(batch * h);
                norm::layer_norm(
                    dev,
                    normed_in,
                    indexer_q_norm,
                    Some(indexer_q_norm_b),
                    &qn_buf,
                    batch,
                    h,
                    nc.layer_norm_eps,
                );
                indexer_attn_q_b.linear(
                    dev,
                    &qn_buf,
                    &scratch.hy4_idx_q,
                    &scratch.partial_scratch,
                    batch,
                );
                indexer_proj.linear(
                    dev,
                    normed_in,
                    &scratch.hy4_idx_w,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::scale_inplace(
                    dev,
                    &scratch.hy4_idx_w,
                    batch * idx_nh,
                    1.0 / ((idx_nh * idx_dim) as f32).sqrt(),
                );
                if scratch.hy4_idx_scores.len < batch * total_kv {
                    scratch.hy4_idx_scores = dev.empty_f32((batch * total_kv).next_power_of_two());
                }
                indexer::ernie_dsa_lightning_score(
                    dev,
                    &scratch.hy4_idx_q,
                    &ik_cache,
                    &scratch.hy4_idx_w,
                    &scratch.hy4_idx_scores,
                    batch,
                    start_pos,
                    idx_nh,
                    idx_dim,
                    total_kv,
                    0,
                );
                let k_sel = nc.indexer_top_k.min(total_kv);
                if scratch.hy4_idx_sel_pos.len < batch * k_sel {
                    scratch.hy4_idx_sel_pos = dev.empty_u32((batch * k_sel).next_power_of_two());
                }
                if scratch.hy4_idx_sel_cnt.len < batch {
                    scratch.hy4_idx_sel_cnt = dev.empty_u32(batch.next_power_of_two());
                }
                if k_sel <= 256 {
                    indexer::msa_topk_blocks_gpu_ex(
                        dev,
                        &scratch.hy4_idx_scores,
                        &scratch.hy4_idx_sel_pos,
                        None,
                        batch,
                        1,
                        total_kv,
                        k_sel,
                    );
                } else {
                    let scores_host = dev.read_f32(&scratch.hy4_idx_scores)?;
                    let mut sel_host = vec![0u32; batch * k_sel];
                    for t in 0..batch {
                        let valid_kv = (start_pos + t + 1).min(total_kv);
                        let row = &scores_host[t * total_kv..t * total_kv + valid_kv];
                        let top = indexer::select_top_k_indices(row, k_sel.min(valid_kv));
                        for (s, idx) in top.into_iter().enumerate() {
                            sel_host[t * k_sel + s] = idx as u32;
                        }
                    }
                    dev.write_u32(&scratch.hy4_idx_sel_pos, &sel_host);
                }
                let cnts: Vec<u32> = (0..batch)
                    .map(|t| (start_pos + t + 1).min(k_sel) as u32)
                    .collect();
                dev.write_u32(&scratch.hy4_idx_sel_cnt, &cnts);
                attention::sparse_flash_attention(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.hy4_idx_sel_pos,
                    &scratch.hy4_idx_sel_cnt,
                    &scratch.attn_out,
                    batch,
                    lnh,
                    1,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    k_sel,
                    kv_q8,
                    attention::AttnConfig {
                        scale: attn_scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
            }

            wo.linear(
                dev,
                &scratch.attn_out,
                o_out,
                &scratch.partial_scratch,
                batch,
            );
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                o_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_nemochonk_ffn(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &NemoChonkFfnWeights,
    cur_normed: &GpuBuffer,
    routed_normed: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let limit = nc.relu_sqr_limit;

    match ffn {
        NemoChonkFfnWeights::Dense { up, down } => {
            let inter_l = up.rows();
            let act_buf = dev.empty_f32(batch * inter_l);
            up.linear(dev, cur_normed, &act_buf, &scratch.partial_scratch, batch);
            activation::relu_sqr_tanh_clamp_inplace(dev, &act_buf, batch * inter_l, limit);
            down.linear(dev, &act_buf, out_buf, &scratch.partial_scratch, batch);
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                out_buf,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            Ok(())
        }
        NemoChonkFfnWeights::LatentMoe {
            gate_inp,
            exp_probs_b,
            latent_down,
            latent_up,
            routed_norm,
            up_exps,
            down_exps,
            shexp_up,
            shexp_down,
            ..
        } => {
            let routed_inp = routed_normed.unwrap_or(cur_normed);
            let latent_d = nc.moe_latent_size;
            let k_used = cfg.n_experts_used;
            let n_exp = cfg.n_experts;
            let d_ff_l = down_exps.cols();

            let logits = dev.empty_f32(batch * n_exp);
            gate_inp.linear(dev, routed_inp, &logits, &scratch.partial_scratch, batch);
            moe::moe_topk_sigmoid_bias_space(
                dev,
                &logits,
                Some(exp_probs_b),
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                batch,
                n_exp,
                k_used,
                nc.router_norm,
                nc.router_scale,
                nc.router_bias_on_logits,
            );

            let latent_in = dev.empty_f32(batch * latent_d);
            let routed_lat = dev.empty_f32(batch * latent_d);
            latent_down.linear(dev, routed_inp, &latent_in, &scratch.partial_scratch, batch);

            let top_idx_buf = scratch.q4_moe_top_idx.clone();
            let top_w_buf = scratch.q4_moe_top_w.clone();
            gpu_forward_nemochonk_routed_moe(
                dev,
                up_exps,
                down_exps,
                &latent_in,
                &top_idx_buf,
                &top_w_buf,
                &routed_lat,
                batch,
                latent_d,
                d_ff_l,
                n_exp,
                k_used,
                limit,
                scratch,
            )?;
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &routed_lat,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * latent_d,
            )?;

            let lat_norm = dev.empty_f32(batch * latent_d);
            norm::rms_norm(
                dev,
                &routed_lat,
                routed_norm,
                &lat_norm,
                batch,
                latent_d,
                cfg.rms_norm_eps,
            );
            latent_up.linear(dev, &lat_norm, out_buf, &scratch.partial_scratch, batch);

            let sh_inter_l = shexp_up.rows();
            let sh_act = dev.empty_f32(batch * sh_inter_l);
            let sh_out = dev.empty_f32(batch * h);
            shexp_up.linear(dev, cur_normed, &sh_act, &scratch.partial_scratch, batch);
            activation::relu_sqr_tanh_clamp_inplace(dev, &sh_act, batch * sh_inter_l, limit);
            shexp_down.linear(dev, &sh_act, &sh_out, &scratch.partial_scratch, batch);
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &sh_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            add_inplace(dev, out_buf, &sh_out, batch * h);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_nemochonk_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_scoped(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_nemochonk_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        Some(scoped),
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_nemochonk_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let mut scoped = scoped;
    let batch = tokens.len();
    if batch == 0 {
        return Ok(());
    }
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let hc = nc.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let tp_dist = dist.filter(|d| d.is_tp());
    let pp_non_first = dist.is_some_and(|d| d.is_pp() && d.rank() > 0);
    let pp_non_last = dist.is_some_and(|d| d.is_pp() && d.rank() + 1 < d.world_size());
    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);
    let launches_start = dev.launch_count();
    let t_total = Instant::now();

    if run_embed && !pp_non_first {
        let t0 = Instant::now();
        if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &scratch.x,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            tp_allreduce_f32_inplace(
                dev,
                Some(d),
                &scratch.x,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.x);
        }
        hyperconn::hc_expand_init(dev, &scratch.x, &scratch.residual, batch, hc, h);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let filter = scoped
        .as_ref()
        .and_then(|s| s.opts.layer_indices.as_deref());

    for layer in &weights.layers {
        let gl = layer.global_layer_idx;
        if let Some(allowed) = filter
            && !allowed.contains(&gl)
        {
            continue;
        }
        let l_start = dev.launch_count();
        let t_layer = Instant::now();
        let is_gdp = matches!(layer.attn, NemoChonkAttnWeights::Gdp { .. });
        let layer_kind = if is_gdp { "gdp" } else { "mqa-dsa" };

        let t0 = Instant::now();
        hyperconn::wide_res_read(
            dev,
            &scratch.residual,
            &layer.hc_attn_read,
            &scratch.x,
            batch,
            h,
            hc,
        );
        norm::rms_norm(
            dev,
            &scratch.x,
            &layer.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );

        // Read shortcut MoE stream BEFORE attention updates streams.
        let shortcut_norm = match &layer.ffn {
            Some(NemoChonkFfnWeights::LatentMoe {
                hc_moe_read: Some(moe_r),
                pre_exp_norm: Some(pre_n),
                ..
            }) => {
                let sc_raw = dev.empty_f32(batch * h);
                let sc_norm = dev.empty_f32(batch * h);
                hyperconn::wide_res_read(dev, &scratch.residual, moe_r, &sc_raw, batch, h, hc);
                norm::rms_norm(dev, &sc_raw, pre_n, &sc_norm, batch, h, eps);
                Some(sc_norm)
            }
            _ => None,
        };
        if sync_prof {
            let _ = dev.sync();
        }
        let attn_norm_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let normed_buf = scratch.normed.clone();
        let attn_res_buf = scratch.ffn_out.clone();
        gpu_forward_nemochonk_attn(
            dev,
            cfg,
            gl,
            &layer.attn,
            &normed_buf,
            &attn_res_buf,
            kv,
            seq,
            start_pos,
            batch,
            scratch,
            tp_dist,
        )?;
        hyperconn::wide_res_write_inplace(
            dev,
            &scratch.residual,
            &layer.hc_attn_mix,
            &layer.hc_attn_write,
            &attn_res_buf,
            batch,
            h,
            hc,
        );
        if sync_prof {
            let _ = dev.sync();
        }
        let attn_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        if let (Some(ffn), Some(ffn_norm), Some(hc_r), Some(hc_w), Some(hc_m)) = (
            &layer.ffn,
            &layer.ffn_norm,
            &layer.hc_ffn_read,
            &layer.hc_ffn_write,
            &layer.hc_ffn_mix,
        ) {
            hyperconn::wide_res_read(dev, &scratch.residual, hc_r, &scratch.x, batch, h, hc);
            norm::rms_norm(dev, &scratch.x, ffn_norm, &scratch.normed, batch, h, eps);
            let normed_ffn_buf = scratch.normed.clone();
            let ffn_out = dev.empty_f32(batch * h);
            gpu_forward_nemochonk_ffn(
                dev,
                cfg,
                ffn,
                &normed_ffn_buf,
                shortcut_norm.as_ref(),
                &ffn_out,
                batch,
                scratch,
                tp_dist,
            )?;
            hyperconn::wide_res_write_inplace(
                dev,
                &scratch.residual,
                hc_m,
                hc_w,
                &ffn_out,
                batch,
                h,
                hc,
            );
        }
        if sync_prof {
            let _ = dev.sync();
        }
        let ffn_ms = t2.elapsed().as_secs_f64() * 1e3;

        if capture_hidden {
            let collapsed = dev.empty_f32(batch * h);
            hyperconn::wide_res_read(
                dev,
                &scratch.residual,
                &weights.hc_head_read,
                &collapsed,
                batch,
                h,
                hc,
            );
            let host = dev.read_f32(&collapsed)?;
            let last_start = (batch - 1) * h;
            if let Some(sc) = scoped.as_mut() {
                sc.layer_hidden
                    .push((gl, host[last_start..last_start + h].to_vec()));
            }
        }
        if let Some(sc) = scoped.as_mut() {
            let launches = dev.launch_count().saturating_sub(l_start);
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: gl,
                layer_kind: layer_kind.to_owned(),
                total_ms: t_layer.elapsed().as_secs_f64() * 1e3,
                attn_norm_qkv_ms: attn_norm_ms,
                attn_ms,
                ffn_or_moe_ms: ffn_ms,
                kernel_launches: launches,
                active_bytes: layer.active_decode_bytes(cfg.n_experts_used),
                ..Default::default()
            });
        }
    }

    if run_lm_head && !pp_non_last {
        let t_head = Instant::now();
        let last_streams = dev.empty_f32(hc * h);
        let last_in = dev.empty_f32(h);
        copy_slice(
            dev,
            &scratch.residual,
            &last_streams,
            (batch - 1) * hc * h,
            0,
            hc * h,
        );
        hyperconn::wide_res_read(
            dev,
            &last_streams,
            &weights.hc_head_read,
            &last_in,
            1,
            h,
            hc,
        );
        norm::rms_norm(dev, &last_in, output_norm, &scratch.normed, 1, h, eps);
        output_head.linear(
            dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_head.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    }

    seq.seq_len = start_pos + batch;

    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }

    Ok(())
}

// ---------- CPU Reference Implementation (Parity & Golden Diffs) ----------

pub enum CpuNemoChonkAttn {
    Gdp {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wg: Vec<f32>,
        wo: Vec<f32>,
        ssm_conv1d: Vec<f32>,
        ssm_alpha: Vec<f32>,
        ssm_beta: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_dt_b: Vec<f32>,
        ssm_norm: Vec<f32>,
        n_heads: usize,
        d_k: usize,
        d_v: usize,
        r_steps: usize,
        conv_k: usize,
    },
    Mqa {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        indexer_q_norm: Vec<f32>,
        indexer_q_norm_b: Vec<f32>,
        indexer_k_norm: Vec<f32>,
        indexer_k_norm_b: Vec<f32>,
        indexer_attn_q_b: Vec<f32>,
        indexer_attn_k: Vec<f32>,
        indexer_proj: Vec<f32>,
    },
}

#[allow(clippy::large_enum_variant)]
pub enum CpuNemoChonkFfn {
    Dense {
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    LatentMoe {
        hc_moe_read: Option<Vec<f32>>,
        pre_exp_norm: Option<Vec<f32>>,
        gate_inp: Vec<f32>,
        exp_probs_b: Vec<f32>,
        latent_down: Vec<f32>,
        latent_up: Vec<f32>,
        routed_norm: Vec<f32>,
        up_exps: Vec<f32>,
        down_exps: Vec<f32>,
        shexp_up: Vec<f32>,
        shexp_down: Vec<f32>,
        d_ff_exp: usize,
    },
}

pub struct CpuNemoChonkLayer {
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    pub hc_attn_mix: Vec<f32>,
    pub attn: CpuNemoChonkAttn,
    pub ffn_norm: Option<Vec<f32>>,
    pub hc_ffn_read: Option<Vec<f32>>,
    pub hc_ffn_write: Option<Vec<f32>>,
    pub hc_ffn_mix: Option<Vec<f32>>,
    pub ffn: Option<CpuNemoChonkFfn>,
}

pub struct CpuNemoChonkWeights {
    pub embed: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<CpuNemoChonkLayer>,
}

#[derive(Default)]
pub struct CpuNemoChonkState {
    pub conv_states: HashMap<usize, Vec<f32>>,
    pub ssm_states: HashMap<usize, Vec<f32>>,
    pub k_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub v_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub ik_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub pos: usize,
}

fn cpu_load_3d_all(gguf: &GgufFile, name: &str) -> Result<(Vec<f32>, usize, usize, usize)> {
    let info = gguf.tensor_info(name)?;
    let (s, r, c) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let f32s = cpu_dequant_slice(dt, raw, s * r, c)?;
    Ok((f32s, s, r, c))
}

fn cpu_rms_norm_batch(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let batch = x.len() / n;
    let mut out = Vec::with_capacity(x.len());
    for t in 0..batch {
        out.extend_from_slice(&cpu_rms_norm(&x[t * n..(t + 1) * n], w, eps));
    }
    out
}

fn cpu_layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let batch = x.len() / n;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..batch {
        let row = &x[t * n..(t + 1) * n];
        let mean: f32 = row.iter().sum::<f32>() / (n as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for d in 0..n {
            out[t * n + d] = (row[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}

fn cpu_relu_sqr_clamped(x: f32, limit: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let c = limit * (x / limit).tanh();
        c * c
    }
}

pub fn cpu_load_nemochonk_weights(
    gguf: &GgufFile,
    cfg: &ModelConfig,
) -> Result<CpuNemoChonkWeights> {
    let nc = &cfg.frontier.nemochonk;
    let embed = cpu_load_matrix(gguf, "token_embd.weight")?;
    let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
    let output = if gguf.tensors.contains_key("output.weight") {
        cpu_load_matrix(gguf, "output.weight")?
    } else {
        embed.clone()
    };
    let hc_head_read = read_f32_vector(gguf, "hc_head_read.weight")?;
    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_norm = read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?;
        let hc_attn_read = read_f32_vector(gguf, &format!("{pfx}.hc_attn_read.weight"))?;
        let hc_attn_write = read_f32_vector(gguf, &format!("{pfx}.hc_attn_write.weight"))?;
        let hc_attn_mix = read_f32_vector(gguf, &format!("{pfx}.hc_attn_mix.weight"))?;

        let attn = if nc.is_gdp.get(l).copied().unwrap_or(false) {
            let ssm_a = if gguf.tensors.contains_key(&format!("{pfx}.ssm_a.weight")) {
                read_f32_vector(gguf, &format!("{pfx}.ssm_a.weight"))?
            } else {
                read_f32_vector(gguf, &format!("{pfx}.ssm_a"))?
            };
            CpuNemoChonkAttn::Gdp {
                wq: cpu_load_matrix(gguf, &format!("{pfx}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("{pfx}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("{pfx}.attn_v.weight"))?,
                wg: cpu_load_matrix(gguf, &format!("{pfx}.attn_gate.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
                ssm_conv1d: read_f32_vector(gguf, &format!("{pfx}.ssm_conv1d.weight"))?,
                ssm_alpha: cpu_load_matrix(gguf, &format!("{pfx}.ssm_alpha.weight"))?,
                ssm_beta: cpu_load_matrix(gguf, &format!("{pfx}.ssm_beta.weight"))?,
                ssm_a,
                ssm_dt_b: read_f32_vector(gguf, &format!("{pfx}.ssm_dt.bias"))?,
                ssm_norm: read_f32_vector(gguf, &format!("{pfx}.ssm_norm.weight"))?,
                n_heads: nc.ssm_n_heads,
                d_k: nc.ssm_d_k,
                d_v: nc.ssm_d_v,
                r_steps: nc.ssm_r_steps,
                conv_k: nc.ssm_conv_kernel,
            }
        } else {
            CpuNemoChonkAttn::Mqa {
                wq: cpu_load_matrix(gguf, &format!("{pfx}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("{pfx}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("{pfx}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
                indexer_q_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.q_norm.weight"))?,
                indexer_q_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.q_norm.bias"))?,
                indexer_k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
                indexer_k_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.bias"))?,
                indexer_attn_q_b: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_q_b.weight"))?,
                indexer_attn_k: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
                indexer_proj: cpu_load_matrix(gguf, &format!("{pfx}.indexer.proj.weight"))?,
            }
        };

        let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
        let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
        let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if n_ff == 0 && n_ff_exp == 0 {
            (None, None, None, None, None)
        } else {
            let fnorm = read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?;
            let hfr = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_read.weight"))?;
            let hfw = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_write.weight"))?;
            let hfm = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_mix.weight"))?;
            let f = if n_ff_exp == 0 {
                let up = cpu_load_matrix(gguf, &format!("{pfx}.ffn_up.weight"))?;
                let down = cpu_load_matrix(gguf, &format!("{pfx}.ffn_down.weight"))?;
                CpuNemoChonkFfn::Dense {
                    up,
                    down,
                    inter: n_ff,
                }
            } else {
                let (up_exps, _, d_ff_exp, _) =
                    cpu_load_3d_all(gguf, &format!("{pfx}.ffn_up_exps.weight"))?;
                let (down_exps, _, _, _) =
                    cpu_load_3d_all(gguf, &format!("{pfx}.ffn_down_exps.weight"))?;
                CpuNemoChonkFfn::LatentMoe {
                    hc_moe_read: Some(read_f32_vector(gguf, &format!("{pfx}.hc_moe_read.weight"))?),
                    pre_exp_norm: Some(read_f32_vector(
                        gguf,
                        &format!("{pfx}.ffn_pre_exp_norm.weight"),
                    )?),
                    gate_inp: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
                    exp_probs_b: {
                        let cand = format!("{pfx}.exp_probs_b.bias");
                        let key = if gguf.tensors.contains_key(&cand) {
                            cand
                        } else {
                            format!("{pfx}.ffn_exp_probs_b.bias")
                        };
                        read_f32_vector(gguf, &key)?
                    },
                    latent_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_latent_down.weight"))?,
                    latent_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_latent_up.weight"))?,
                    routed_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_routed_norm.weight"))?,
                    up_exps,
                    down_exps,
                    shexp_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
                    shexp_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
                    d_ff_exp,
                }
            };
            (Some(fnorm), Some(hfr), Some(hfw), Some(hfm), Some(f))
        };

        layers.push(CpuNemoChonkLayer {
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

    Ok(CpuNemoChonkWeights {
        embed,
        output_norm,
        output,
        hc_head_read,
        layers,
    })
}

fn cpu_wide_res_read(streams: &[f32], w: &[f32], batch: usize, h: usize, hc: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * h];
    for t in 0..batch {
        for d in 0..h {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += w[s] * streams[(t * hc + s) * h + d];
            }
            out[t * h + d] = acc;
        }
    }
    out
}

fn cpu_wide_res_write(
    streams: &mut [f32],
    mix: &[f32],
    w: &[f32],
    upd: &[f32],
    batch: usize,
    h: usize,
    hc: usize,
) {
    let orig = streams.to_vec();
    for t in 0..batch {
        for d in 0..h {
            let u = upd[t * h + d];
            for s in 0..hc {
                let mut acc = w[s] * u;
                for k in 0..hc {
                    acc += mix[s * hc + k] * orig[(t * hc + k) * h + d];
                }
                streams[(t * hc + s) * h + d] = acc;
            }
        }
    }
}

pub fn cpu_forward_nemochonk(
    cfg: &ModelConfig,
    w: &CpuNemoChonkWeights,
    tokens: &[u32],
    state: &mut CpuNemoChonkState,
) -> Vec<f32> {
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let hc = nc.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let batch = tokens.len();

    let mut streams = vec![0.0f32; batch * hc * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let emb = &w.embed[tok as usize * h..(tok as usize + 1) * h];
        for s in 0..hc {
            streams[(t * hc + s) * h..(t * hc + s + 1) * h].copy_from_slice(emb);
        }
    }

    for (l, layer) in w.layers.iter().enumerate() {
        let cur_in = cpu_wide_res_read(&streams, &layer.hc_attn_read, batch, h, hc);
        let cur_normed = cpu_rms_norm_batch(&cur_in, &layer.attn_norm, eps);
        let shortcut_normed = match &layer.ffn {
            Some(CpuNemoChonkFfn::LatentMoe {
                hc_moe_read: Some(mr),
                pre_exp_norm: Some(pn),
                ..
            }) => {
                let sr = cpu_wide_res_read(&streams, mr, batch, h, hc);
                Some(cpu_rms_norm_batch(&sr, pn, eps))
            }
            _ => None,
        };

        let attn_out = match &layer.attn {
            CpuNemoChonkAttn::Gdp {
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
                n_heads,
                d_k,
                d_v,
                r_steps,
                conv_k,
            } => {
                let nh = *n_heads;
                let dk = *d_k;
                let dv = *d_v;
                let r = *r_steps;
                let ck = *conv_k;
                let q_dim = nh * dk;
                let k_dim = r * nh * dk;
                let v_dim = r * nh * dv;
                let channels = q_dim + k_dim + v_dim;

                let qp = cpu_matmul(&cur_normed, wq, batch, q_dim, h);
                let kp = cpu_matmul(&cur_normed, wk, batch, k_dim, h);
                let vp = cpu_matmul(&cur_normed, wv, batch, v_dim, h);
                let mut qkv = vec![0.0f32; batch * channels];
                for t in 0..batch {
                    qkv[t * channels..t * channels + q_dim]
                        .copy_from_slice(&qp[t * q_dim..(t + 1) * q_dim]);
                    qkv[t * channels + q_dim..t * channels + q_dim + k_dim]
                        .copy_from_slice(&kp[t * k_dim..(t + 1) * k_dim]);
                    qkv[t * channels + q_dim + k_dim..t * channels + channels]
                        .copy_from_slice(&vp[t * v_dim..(t + 1) * v_dim]);
                }

                let hist = ck - 1;
                let cstate = state
                    .conv_states
                    .entry(l)
                    .or_insert_with(|| vec![0.0f32; hist * channels]);
                let mut mixed = vec![0.0f32; batch * channels];
                for t in 0..batch {
                    for c in 0..channels {
                        let mut acc = 0.0f32;
                        for k in 0..ck {
                            let xv = if t + k >= hist {
                                qkv[(t + k - hist) * channels + c]
                            } else {
                                cstate[(t + k) * channels + c]
                            };
                            acc += xv * ssm_conv1d[c * ck + k];
                        }
                        mixed[t * channels + c] = acc * cpu_sigmoid(acc);
                    }
                }
                for s in 0..hist {
                    let row = if batch + s >= hist {
                        let src_t = batch + s - hist;
                        qkv[src_t * channels..(src_t + 1) * channels].to_vec()
                    } else {
                        cstate[(batch + s) * channels..(batch + s + 1) * channels].to_vec()
                    };
                    cstate[s * channels..(s + 1) * channels].copy_from_slice(&row);
                }

                let alpha = cpu_matmul(&cur_normed, ssm_alpha, batch, nh, h);
                let beta_raw = cpu_matmul(&cur_normed, ssm_beta, batch, r * nh, h);
                let sstate = state
                    .ssm_states
                    .entry(l)
                    .or_insert_with(|| vec![0.0f32; nh * dv * dk]);
                let q_scale = 1.0 / (dk as f32).sqrt();
                let mut gdp_y = vec![0.0f32; batch * nh * dv];

                for t in 0..batch {
                    let mb = t * channels;
                    for h_i in 0..nh {
                        let q_slice = &mixed[mb + h_i * dk..mb + (h_i + 1) * dk];
                        let qn = (q_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let qv: Vec<f32> = q_slice.iter().map(|v| v / qn * q_scale).collect();
                        let st = &mut sstate[h_i * dv * dk..(h_i + 1) * dv * dk];

                        for u in 0..r {
                            let k_off = mb + q_dim + (u * nh + h_i) * dk;
                            let ks = &mixed[k_off..k_off + dk];
                            let kn = (ks.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                            let kv: Vec<f32> = ks.iter().map(|v| v / kn).collect();

                            let v_off = mb + q_dim + k_dim + (u * nh + h_i) * dv;
                            let vs = &mixed[v_off..v_off + dv];

                            let beta = cpu_sigmoid(beta_raw[(t * r + u) * nh + h_i]);
                            let g_log = if u == 0 {
                                let a_in = alpha[t * nh + h_i] + ssm_dt_b[h_i];
                                let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                                let mut gv = sp * ssm_a[h_i];
                                if nc.ssm_decay_min < 0.0 {
                                    gv = gv.clamp(nc.ssm_decay_min, 0.0);
                                }
                                gv
                            } else {
                                0.0
                            };
                            let decay = g_log.exp();
                            for sv in st.iter_mut() {
                                *sv *= decay;
                            }
                            for j in 0..dv {
                                let row = &mut st[j * dk..(j + 1) * dk];
                                let pred: f32 = row.iter().zip(&kv).map(|(a, b)| a * b).sum();
                                let dval = beta * (vs[j] - pred);
                                for i in 0..dk {
                                    row[i] += kv[i] * dval;
                                }
                                if u == r - 1 {
                                    let out_v: f32 = row.iter().zip(&qv).map(|(a, b)| a * b).sum();
                                    gdp_y[(t * nh + h_i) * dv + j] = out_v;
                                }
                            }
                        }
                    }
                }

                let gate = cpu_matmul(&cur_normed, wg, batch, nh * dv, h);
                let mut gated = vec![0.0f32; batch * nh * dv];
                for t in 0..batch {
                    for h_i in 0..nh {
                        let base = (t * nh + h_i) * dv;
                        let mut ss = 0.0f32;
                        let mut tmp = vec![0.0f32; dv];
                        for d in 0..dv {
                            let gv = gate[base + d];
                            let v = gdp_y[base + d] * (gv * cpu_sigmoid(gv));
                            tmp[d] = v;
                            ss += v * v;
                        }
                        let inv = 1.0 / (ss / dv as f32 + eps).sqrt();
                        for d in 0..dv {
                            gated[base + d] = tmp[d] * inv * ssm_norm[h_i * dv + d];
                        }
                    }
                }
                cpu_matmul(&gated, wo, batch, h, nh * dv)
            }
            CpuNemoChonkAttn::Mqa {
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
            } => {
                let nh = cfg.n_heads;
                let hd = cfg.head_dim;
                let idx_dim = nc.indexer_head_dim;
                let idx_nh = nc.indexer_n_heads;

                let q = cpu_matmul(&cur_normed, wq, batch, nh * hd, h);
                let k = cpu_matmul(&cur_normed, wk, batch, hd, h);
                let v = cpu_matmul(&cur_normed, wv, batch, hd, h);

                let ik_pre = cpu_matmul(&cur_normed, indexer_attn_k, batch, idx_dim, h);
                let ik =
                    cpu_layer_norm(&ik_pre, indexer_k_norm, indexer_k_norm_b, nc.layer_norm_eps);
                let iq_n = cpu_layer_norm(
                    &cur_normed,
                    indexer_q_norm,
                    indexer_q_norm_b,
                    nc.layer_norm_eps,
                );
                let iq = cpu_matmul(&iq_n, indexer_attn_q_b, batch, idx_nh * idx_dim, h);
                let iw_raw = cpu_matmul(&cur_normed, indexer_proj, batch, idx_nh, h);
                let iw_scale = 1.0 / ((idx_nh * idx_dim) as f32).sqrt();

                let kc = state.k_cache.entry(l).or_default();
                let vc = state.v_cache.entry(l).or_default();
                let ikc = state.ik_cache.entry(l).or_default();
                for t in 0..batch {
                    kc.push(k[t * hd..(t + 1) * hd].to_vec());
                    vc.push(v[t * hd..(t + 1) * hd].to_vec());
                    ikc.push(ik[t * idx_dim..(t + 1) * idx_dim].to_vec());
                }

                let total_kv = kc.len();
                let attn_scale = 1.0 / (hd as f32).sqrt();
                let mut a_out = vec![0.0f32; batch * nh * hd];
                for t in 0..batch {
                    let pos_q = state.pos + t;
                    let selected: Vec<usize> = if total_kv <= nc.indexer_top_k {
                        (0..=pos_q).collect()
                    } else {
                        let mut scores = vec![f32::NEG_INFINITY; pos_q + 1];
                        for kp in 0..=pos_q {
                            let mut sum_h = 0.0f32;
                            for hi in 0..idx_nh {
                                let qs = &iq
                                    [(t * idx_nh + hi) * idx_dim..(t * idx_nh + hi + 1) * idx_dim];
                                let dot: f32 = qs.iter().zip(&ikc[kp]).map(|(a, b)| a * b).sum();
                                sum_h += (iw_raw[t * idx_nh + hi] * iw_scale) * dot.max(0.0);
                            }
                            scores[kp] = sum_h;
                        }
                        indexer::select_top_k_indices(&scores, nc.indexer_top_k.min(pos_q + 1))
                    };

                    for head in 0..nh {
                        let qs = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                        let mut logits = Vec::with_capacity(selected.len());
                        let mut mx = f32::NEG_INFINITY;
                        for &kp in &selected {
                            let dot: f32 = qs.iter().zip(&kc[kp]).map(|(a, b)| a * b).sum();
                            let s = dot * attn_scale;
                            mx = mx.max(s);
                            logits.push(s);
                        }
                        let exps: Vec<f32> = logits.iter().map(|&s| (s - mx).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        for (&kp, &ev) in selected.iter().zip(&exps) {
                            let p = ev / sum;
                            for d in 0..hd {
                                a_out[(t * nh + head) * hd + d] += p * vc[kp][d];
                            }
                        }
                    }
                }
                cpu_matmul(&a_out, wo, batch, h, nh * hd)
            }
        };

        cpu_wide_res_write(
            &mut streams,
            &layer.hc_attn_mix,
            &layer.hc_attn_write,
            &attn_out,
            batch,
            h,
            hc,
        );

        if let (Some(ffn), Some(ffn_norm), Some(hc_r), Some(hc_w), Some(hc_m)) = (
            &layer.ffn,
            &layer.ffn_norm,
            &layer.hc_ffn_read,
            &layer.hc_ffn_write,
            &layer.hc_ffn_mix,
        ) {
            let cur_f = cpu_wide_res_read(&streams, hc_r, batch, h, hc);
            let cur_fn = cpu_rms_norm_batch(&cur_f, ffn_norm, eps);
            let ffn_out = match ffn {
                CpuNemoChonkFfn::Dense { up, down, inter } => {
                    let u: Vec<f32> = cpu_matmul(&cur_fn, up, batch, *inter, h)
                        .into_iter()
                        .map(|v| cpu_relu_sqr_clamped(v, nc.relu_sqr_limit))
                        .collect();
                    cpu_matmul(&u, down, batch, h, *inter)
                }
                CpuNemoChonkFfn::LatentMoe {
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up_exps,
                    down_exps,
                    shexp_up,
                    shexp_down,
                    d_ff_exp,
                    ..
                } => {
                    let r_inp = shortcut_normed.as_deref().unwrap_or(&cur_fn);
                    let lat_d = nc.moe_latent_size;
                    let n_exp = cfg.n_experts;
                    let k_used = cfg.n_experts_used;
                    let router_logits = cpu_matmul(r_inp, gate_inp, batch, n_exp, h);
                    let lat_in = cpu_matmul(r_inp, latent_down, batch, lat_d, h);
                    let mut routed_lat = vec![0.0f32; batch * lat_d];

                    for t in 0..batch {
                        let row = &router_logits[t * n_exp..(t + 1) * n_exp];
                        let mut cands: Vec<(usize, f32, f32)> = (0..n_exp)
                            .map(|e| {
                                let sig = cpu_sigmoid(row[e]);
                                if nc.router_bias_on_logits {
                                    (e, cpu_sigmoid(row[e] + exp_probs_b[e]), sig)
                                } else {
                                    (e, sig + exp_probs_b[e], sig)
                                }
                            })
                            .collect();
                        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let top = &cands[..k_used];
                        let wsum: f32 = top.iter().map(|c| c.2).sum();
                        let scale = if nc.router_norm && wsum > 0.0 {
                            nc.router_scale / wsum
                        } else {
                            nc.router_scale
                        };
                        let x = &lat_in[t * lat_d..(t + 1) * lat_d];
                        for &(ex, _, sig) in top {
                            let ew = sig * scale;
                            let mut act = vec![0.0f32; *d_ff_exp];
                            for r in 0..*d_ff_exp {
                                let u_row = &up_exps[(ex * *d_ff_exp + r) * lat_d
                                    ..(ex * *d_ff_exp + r + 1) * lat_d];
                                let dot: f32 = x.iter().zip(u_row).map(|(a, b)| a * b).sum();
                                act[r] = cpu_relu_sqr_clamped(dot, nc.relu_sqr_limit);
                            }
                            for d in 0..lat_d {
                                let d_row = &down_exps[(ex * lat_d + d) * *d_ff_exp
                                    ..(ex * lat_d + d + 1) * *d_ff_exp];
                                let dot: f32 = act.iter().zip(d_row).map(|(a, b)| a * b).sum();
                                routed_lat[t * lat_d + d] += ew * dot;
                            }
                        }
                    }

                    let lat_norm = cpu_rms_norm_batch(&routed_lat, routed_norm, eps);
                    let mut total = cpu_matmul(&lat_norm, latent_up, batch, h, lat_d);
                    let sh_u: Vec<f32> = cpu_matmul(&cur_fn, shexp_up, batch, *d_ff_exp, h)
                        .into_iter()
                        .map(|v| cpu_relu_sqr_clamped(v, nc.relu_sqr_limit))
                        .collect();
                    let sh_out = cpu_matmul(&sh_u, shexp_down, batch, h, *d_ff_exp);
                    for (dst, src) in total.iter_mut().zip(&sh_out) {
                        *dst += *src;
                    }
                    total
                }
            };
            cpu_wide_res_write(&mut streams, hc_m, hc_w, &ffn_out, batch, h, hc);
        }
    }

    state.pos += batch;
    let out_raw = cpu_wide_res_read(&streams, &w.hc_head_read, batch, h, hc);
    let out_normed = cpu_rms_norm_batch(&out_raw, &w.output_norm, eps);
    cpu_matmul(&out_normed, &w.output, batch, cfg.vocab_size, h)
}
