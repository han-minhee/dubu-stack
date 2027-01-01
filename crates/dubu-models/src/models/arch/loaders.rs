use super::*;

use crate::models::config::{ModelError, Result};
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{LoadOptions, prepare_raw_slice, read_f32_vector, upload_matrix};
use dubu_core::core::DType;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::{Device, GpuBuffer};
use half::bf16;
use rayon::prelude::*;

// ---------- Weight Loading Helpers (GPU + CPU) ----------

pub fn load_matrix(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let raw = gguf.tensor_bytes(name)?;
    let prep = prepare_raw_slice(name, info.ggml_type, rows, cols, raw, opts.repack_soa)?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub fn load_opt_matrix(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_matrix(dev, gguf, name, opts, bytes)?))
    } else {
        Ok(None)
    }
}

pub fn load_vec(dev: &Device, gguf: &GgufFile, name: &str, bytes: &mut u64) -> Result<GpuBuffer> {
    let v = read_f32_vector(gguf, name)?;
    let buf = dev.create_f32(&v);
    *bytes += buf.byte_len() as u64;
    Ok(buf)
}

pub fn load_opt_vec(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_vec(dev, gguf, name, bytes)?))
    } else {
        Ok(None)
    }
}

pub fn load_matrix_any(
    dev: &Device,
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
        "missing matrix tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn load_opt_matrix_any(
    dev: &Device,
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

pub fn load_vec_any(
    dev: &Device,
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
        "missing vector tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn load_opt_vec_any(
    dev: &Device,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_vec(dev, gguf, name, bytes);
        }
    }
    Ok(None)
}

pub fn load_opt_host_vec(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(read_f32_vector(gguf, name)?))
    } else {
        Ok(None)
    }
}

pub fn load_3d_matrix_slices(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Vec<WeightMatrix>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        let prep = prepare_raw_slice(
            &format!("{name}.{s}"),
            info.ggml_type,
            rows,
            cols,
            raw,
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        out.push(wm);
    }
    Ok(out)
}

pub fn upload_q8_0_soa_moe(
    dev: &Device,
    parts: &[(&[u8], usize)],
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    let rep = dubu_core::core::repack::repack_q8_0_multi_into(
        parts,
        cols,
        false,
        Vec::new(),
        Vec::new(),
    )?;
    Ok(make_moe_proj_budgeted(
        dev,
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32: rep.qs_row_stride_u32,
            scales_per_row_u32: rep.scales_per_row_u32,
        },
        n_experts,
        rows_per_expert,
        cols,
        rows_per_expert,
        vec![
            std::borrow::Cow::Owned(rep.qs),
            std::borrow::Cow::Owned(rep.scales),
        ],
        bytes_out,
    ))
}

pub fn requant_views_to_q8_0_soa_moe(
    dev: &Device,
    views: &[(&[u8], DType)],
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    let q8_rb = DType::Q8_0.row_bytes(cols)?;
    let total_rows = n_experts * rows_per_expert;
    let mut q8_all = vec![0u8; total_rows * q8_rb];
    let chunk_rows = 256usize;
    for (view_idx, &(raw, dt)) in views.iter().enumerate() {
        let src_rb = dt.row_bytes(cols)?;
        let expected_src = rows_per_expert * src_rb;
        if raw.len() < expected_src {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "moe tensor view {view_idx} too short: {} < {expected_src} ({dt:?}, cols={cols})",
                raw.len()
            )));
        }
        let view_dst = &mut q8_all
            [view_idx * rows_per_expert * q8_rb..(view_idx + 1) * rows_per_expert * q8_rb];
        view_dst
            .par_chunks_mut(chunk_rows * q8_rb)
            .enumerate()
            .try_for_each(|(chunk_idx, dst_chunk)| -> Result<()> {
                let row_start = chunk_idx * chunk_rows;
                let n_chunk = dst_chunk.len() / q8_rb;
                let mut f32_row = vec![0.0f32; cols];
                for i in 0..n_chunk {
                    let r = row_start + i;
                    dubu_core::core::dequantize_row(
                        dt,
                        &raw[r * src_rb..(r + 1) * src_rb],
                        &mut f32_row,
                    )?;
                    let q8_row = dubu_core::core::quantize_q8_0_row(&f32_row)?;
                    dst_chunk[i * q8_rb..(i + 1) * q8_rb].copy_from_slice(&q8_row);
                }
                Ok(())
            })?;
    }
    upload_q8_0_soa_moe(
        dev,
        &[(&q8_all, total_rows)],
        n_experts,
        rows_per_expert,
        cols,
        bytes_out,
    )
}

pub fn load_packed_moe_proj(
    dev: &Device,
    gguf: &GgufFile,
    packed_name: &str,
    per_exp_prefix: &str,
    n_experts: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    if gguf.tensors.contains_key(packed_name) {
        let info = gguf.tensor_info(packed_name)?;
        let raw = gguf.tensor_bytes(packed_name)?;
        let dims = &info.dims;
        let (cols, rows_per_expert, actual_exp) = match dims.len() {
            3 => (dims[0] as usize, dims[1] as usize, dims[2] as usize),
            2 => (dims[0] as usize, dims[1] as usize, 1usize),
            _ => {
                return Err(crate::models::config::ModelError::Unsupported(format!(
                    "expected 2D or 3D expert tensor {packed_name}, got {}D",
                    dims.len()
                )));
            }
        };
        let dtype = info.ggml_type.to_dtype()?;
        if dtype == DType::Q8_0 && cols.is_multiple_of(32) {
            return upload_q8_0_soa_moe(
                dev,
                &[(raw, actual_exp * rows_per_expert)],
                actual_exp,
                rows_per_expert,
                cols,
                bytes_out,
            );
        }
        if matches!(
            dtype,
            DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q5_0
                | DType::IQ3_XXS
                | DType::IQ4_NL
                | DType::MXFP4
        ) && cols.is_multiple_of(dtype.block_size())
        {
            return Ok(make_moe_proj_budgeted(
                dev,
                HostMoeLayout::GgmlRaw { dtype },
                actual_exp,
                rows_per_expert,
                cols,
                rows_per_expert,
                vec![std::borrow::Cow::Borrowed(raw)],
                bytes_out,
            ));
        }
        if matches!(
            dtype,
            DType::Q4_0 | DType::Q5_1 | DType::Q2_K | DType::Q3_K | DType::IQ4_XS
        ) && cols.is_multiple_of(32)
        {
            return requant_views_to_q8_0_soa_moe(
                dev,
                &[(raw, dtype)],
                1,
                actual_exp * rows_per_expert,
                cols,
                bytes_out,
            )
            .map(|p| match p {
                PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    n_experts: actual_exp,
                    rows_per_expert,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
                PackedMoeProj::HostSpilled(mut h) => {
                    h.n_experts = actual_exp;
                    h.rows_per_expert = rows_per_expert;
                    h.padded_rows = rows_per_expert;
                    PackedMoeProj::HostSpilled(h)
                }
                other => other,
            });
        }
        let data = cpu_dequant_slice(dtype, raw, actual_exp * rows_per_expert, cols)?;
        return Ok(make_moe_proj_budgeted(
            dev,
            HostMoeLayout::F32,
            actual_exp,
            rows_per_expert,
            cols,
            rows_per_expert,
            vec![std::borrow::Cow::Owned(
                bytemuck::cast_slice(&data).to_vec(),
            )],
            bytes_out,
        ));
    }

    // Per-expert fallback (`blk.{l}.ffn_{gate,up,down}.{e}.weight`).
    let mut views = Vec::with_capacity(n_experts);
    let mut cols = 0usize;
    let mut rows_per_expert = 0usize;
    let mut first_dtype = None;
    for e in 0..n_experts {
        let name = format!("{per_exp_prefix}.{e}.weight");
        let info = gguf.tensor_info(&name)?;
        let raw = gguf.tensor_bytes(&name)?;
        let (r, c) = info.matrix_shape()?;
        let dt = info.ggml_type.to_dtype()?;
        if e == 0 {
            cols = c;
            rows_per_expert = r;
            first_dtype = Some(dt);
        }
        views.push((raw, dt));
    }
    if first_dtype == Some(DType::Q8_0)
        && cols.is_multiple_of(32)
        && views.iter().all(|(_, dt)| *dt == DType::Q8_0)
    {
        let parts: Vec<(&[u8], usize)> = views
            .iter()
            .map(|&(raw, _)| (raw, rows_per_expert))
            .collect();
        return upload_q8_0_soa_moe(dev, &parts, n_experts, rows_per_expert, cols, bytes_out);
    }
    if let Some(dt) = first_dtype
        && matches!(
            dt,
            DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q5_0
                | DType::IQ3_XXS
                | DType::IQ4_NL
                | DType::MXFP4
        )
        && cols.is_multiple_of(dt.block_size())
        && views.iter().all(|(_, d)| *d == dt)
    {
        let total_b: usize = views.iter().map(|(raw, _)| raw.len()).sum();
        let mut cat = Vec::with_capacity(total_b);
        for &(raw, _) in &views {
            cat.extend_from_slice(raw);
        }
        return Ok(make_moe_proj_budgeted(
            dev,
            HostMoeLayout::GgmlRaw { dtype: dt },
            n_experts,
            rows_per_expert,
            cols,
            rows_per_expert,
            vec![std::borrow::Cow::Owned(cat)],
            bytes_out,
        ));
    }
    if let Some(dt) = first_dtype
        && matches!(
            dt,
            DType::Q4_0 | DType::Q5_1 | DType::Q2_K | DType::Q3_K | DType::IQ4_XS
        )
        && cols.is_multiple_of(32)
        && views.iter().all(|(_, d)| *d == dt)
    {
        return requant_views_to_q8_0_soa_moe(
            dev,
            &views,
            n_experts,
            rows_per_expert,
            cols,
            bytes_out,
        );
    }

    let mut f32_all = Vec::with_capacity(n_experts * rows_per_expert * cols);
    for &(raw, dt) in &views {
        f32_all.extend_from_slice(&cpu_dequant_slice(dt, raw, rows_per_expert, cols)?);
    }
    Ok(make_moe_proj_budgeted(
        dev,
        HostMoeLayout::F32,
        n_experts,
        rows_per_expert,
        cols,
        rows_per_expert,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_all).to_vec(),
        )],
        bytes_out,
    ))
}

/// Load a 2D matrix from GGUF, optionally slicing rows (`axis = 0`) or columns (`axis = 1`) for TP.
/// Block-aligned column slices stay packed in their original dtype; unaligned slices fall back to F32.
#[allow(clippy::too_many_arguments)]
pub fn load_gguf_matrix_sharded(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<u8>,
    rank: usize,
    world_size: usize,
    opts: &LoadOptions,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    load_gguf_matrix_sharded_inner(
        dev, gguf, name, shard_axis, rank, world_size, opts, false, bytes_out,
    )
}

/// Same as `load_gguf_matrix_sharded`, packing column slices (`axis = 1`) as `Bf16Packed`.
#[allow(clippy::too_many_arguments)]
pub fn load_gguf_matrix_sharded_bf16(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<u8>,
    rank: usize,
    world_size: usize,
    opts: &LoadOptions,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    load_gguf_matrix_sharded_inner(
        dev, gguf, name, shard_axis, rank, world_size, opts, true, bytes_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_gguf_matrix_sharded_inner(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<u8>,
    rank: usize,
    world_size: usize,
    opts: &LoadOptions,
    col_as_bf16: bool,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    if world_size <= 1 || shard_axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes_out);
    }
    let axis = shard_axis.unwrap();
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let row_bytes = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    match axis {
        0 => {
            if !rows.is_multiple_of(world_size) {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name} rows {rows} not divisible by TP world_size={world_size}"
                )));
            }
            let shard_rows = rows / world_size;
            let off = rank * shard_rows * row_bytes;
            let prep = prepare_raw_slice(
                name,
                info.ggml_type,
                shard_rows,
                cols,
                &raw[off..off + shard_rows * row_bytes],
                opts.repack_soa,
            )?;
            let wm = upload_matrix(dev, prep);
            *bytes_out += wm.gpu_bytes();
            Ok(wm)
        }
        1 => {
            if !cols.is_multiple_of(world_size) {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name} cols {cols} not divisible by TP world_size={world_size}"
                )));
            }
            let shard_cols = cols / world_size;
            let c0 = rank * shard_cols;
            if !col_as_bf16 && shard_cols.is_multiple_of(dt.block_size()) {
                let sub_rb = dt.row_bytes(shard_cols)?;
                let col_byte_off = dt.row_bytes(c0)?;
                let mut sub_raw = Vec::with_capacity(rows * sub_rb);
                for r in 0..rows {
                    let row_off = r * row_bytes + col_byte_off;
                    sub_raw.extend_from_slice(&raw[row_off..row_off + sub_rb]);
                }
                let prep = prepare_raw_slice(
                    name,
                    info.ggml_type,
                    rows,
                    shard_cols,
                    &sub_raw,
                    opts.repack_soa,
                )?;
                let wm = upload_matrix(dev, prep);
                *bytes_out += wm.gpu_bytes();
                return Ok(wm);
            }
            let mut tmp = vec![0.0f32; cols];
            let mut sub = Vec::with_capacity(rows * shard_cols);
            for r in 0..rows {
                dubu_core::core::dequantize_row(
                    dt,
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &mut tmp,
                )?;
                sub.extend_from_slice(&tmp[c0..c0 + shard_cols]);
            }
            if col_as_bf16 {
                let mut bf_bytes = Vec::with_capacity(sub.len() * 2);
                for &v in &sub {
                    bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                let buf = dev.create_u32_from_vec_u8(bf_bytes);
                let wm = WeightMatrix::Bf16Packed {
                    buf,
                    rows,
                    cols: shard_cols,
                };
                *bytes_out += wm.gpu_bytes();
                Ok(wm)
            } else {
                let prep = prepare_raw_slice(
                    name,
                    dubu_core::gguf::GgmlType::F32,
                    rows,
                    shard_cols,
                    bytemuck::cast_slice(&sub),
                    opts.repack_soa,
                )?;
                let wm = upload_matrix(dev, prep);
                *bytes_out += wm.gpu_bytes();
                Ok(wm)
            }
        }
        _ => Err(ModelError::Unsupported(format!(
            "invalid shard axis {axis} for {name}"
        ))),
    }
}
