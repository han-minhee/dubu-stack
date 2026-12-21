#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::HostMoeLayout;
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::{HostMatrixLayout, HostSpilledMatrix, WeightMatrix};
#[allow(unused_imports)]
use dubu_core::{
    AsyncBlockStore, AsyncBlockStoreBackend, ColdExpertSsdTier, CrossLayerRouterPredictor, DType,
    DirectBlockFile, DubuCacheFile, DubuCacheStreamWriter, DubuCacheTensorSpec, DubuShardFile,
    SsdOffloadConfig, SsdOffloadStats, StorageTier, TierStats, f32_to_f16_bits,
    q8_0_repack_byte_sizes, repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k,
    repack_q8_0_multi_into, should_stream_ssd_refinement,
};
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile};
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;
#[allow(unused_imports)]
use std::path::PathBuf;

pub(crate) struct PreparedTensor {
    pub(super) name: String,
    pub(super) dtype: DType,
    pub(super) rows: usize,
    pub(super) cols: usize,
    /// Word stream 1 (`f32` words, packed `f16` words, `qs` words, or direct `raw_u32`).
    pub(super) words_a: Vec<u32>,
    /// Word stream 2 (`scales` or `scales_mins` for SoA, or `qh` for Q5KSoA/Q6KSoA).
    pub(super) words_b: Vec<u32>,
    /// Optional word stream 3 (`scales_mins` for Q5KSoA, `scales` for Q6KSoA).
    pub(super) words_c: Vec<u32>,
    /// Zero-copy byte streams (used for parallel page-fault-free `Q8_0` upload).
    pub(super) bytes_a: Vec<u8>,
    pub(super) bytes_b: Vec<u8>,
    pub(super) qs_row_stride_u32: usize,
    pub(super) scales_per_row_u32: usize,
    pub(super) is_direct_q4k: bool,
    pub(super) is_direct_q6k: bool,
}

impl PreparedTensor {
    pub(crate) fn from_words_a(
        name: impl Into<String>,
        dtype: DType,
        rows: usize,
        cols: usize,
        words_a: Vec<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            rows,
            cols,
            words_a,
            words_b: Vec::new(),
            words_c: Vec::new(),
            bytes_a: Vec::new(),
            bytes_b: Vec::new(),
            qs_row_stride_u32: 0,
            scales_per_row_u32: 0,
            is_direct_q4k: false,
            is_direct_q6k: false,
        }
    }

    pub(super) fn from_q8_bytes(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        bytes_a: Vec<u8>,
        bytes_b: Vec<u8>,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Self {
        Self {
            bytes_a,
            bytes_b,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..Self::from_words_a(name, DType::Q8_0, rows, cols, Vec::new())
        }
    }
}

pub(crate) fn cache_path_for(gguf: &GgufFile) -> PathBuf {
    let mut p = gguf.path.clone();
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    p.set_file_name(format!("{name}.dubu-cache"));
    p
}

pub(crate) fn read_f32_vector(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes(name)?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, c) in raw[..n * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "1D vector {name} has unsupported type {other:?}"
            )));
        }
    }
    Ok(out)
}

pub(super) fn q8_0_pad_pow2() -> bool {
    static PAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PAD.get_or_init(|| {
        !matches!(
            std::env::var("DUBU_Q8_PAD_POW2")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0") | Some("false") | Some("no")
        )
    })
}

pub(crate) fn matrix_q8_0_repack_byte_sizes_tp(
    gguf: &GgufFile,
    name: &str,
    tp_ws: usize,
    col_split: bool,
) -> (usize, usize) {
    let Ok(info) = gguf.tensor_info(name) else {
        return (0, 0);
    };
    if info.ggml_type != GgmlType::Q8_0 {
        return (0, 0);
    }
    let Ok((rows, cols)) = info.matrix_shape() else {
        return (0, 0);
    };
    let tp = tp_ws.max(1);
    let (local_rows, local_cols) = if col_split {
        (rows, cols / tp)
    } else {
        (rows / tp, cols)
    };
    q8_0_repack_byte_sizes(local_rows, local_cols, q8_0_pad_pow2())
}

pub(crate) fn qkv_q8_0_repack_byte_sizes_tp(
    gguf: &GgufFile,
    q_name: &str,
    k_name: Option<&str>,
    v_name: Option<&str>,
    tp_ws: usize,
    repack_soa: bool,
) -> (usize, usize) {
    let Ok(q_info) = gguf.tensor_info(q_name) else {
        return (0, 0);
    };
    if q_info.ggml_type != GgmlType::Q8_0 {
        return (0, 0);
    }
    let Ok((q_rows, q_cols)) = q_info.matrix_shape() else {
        return (0, 0);
    };
    let tp = tp_ws.max(1);
    let Some(kn) = k_name.filter(|n| gguf.tensors.contains_key(*n)) else {
        return q8_0_repack_byte_sizes(q_rows / tp, q_cols, q8_0_pad_pow2());
    };
    if !repack_soa {
        return (0, 0);
    }
    let Ok(k_info) = gguf.tensor_info(kn) else {
        return (0, 0);
    };
    let Ok((k_rows, k_cols)) = k_info.matrix_shape() else {
        return (0, 0);
    };
    if k_info.ggml_type != GgmlType::Q8_0 || k_cols != q_cols {
        return (0, 0);
    }
    let mut total_rows = (q_rows + k_rows) / tp;
    if let Some(vn) = v_name.filter(|n| gguf.tensors.contains_key(*n)) {
        let Ok(v_info) = gguf.tensor_info(vn) else {
            return (0, 0);
        };
        let Ok((v_rows, v_cols)) = v_info.matrix_shape() else {
            return (0, 0);
        };
        if v_info.ggml_type != GgmlType::Q8_0 || v_cols != q_cols {
            return (0, 0);
        }
        total_rows += v_rows / tp;
    }
    q8_0_repack_byte_sizes(total_rows, q_cols, q8_0_pad_pow2())
}

pub(crate) fn prepare_matrix_into(
    gguf: &GgufFile,
    name: &str,
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    prepare_matrix_tp_into(gguf, name, 0, 1, false, repack_soa, qs_buf, sc_buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_matrix_tp_into(
    gguf: &GgufFile,
    name: &str,
    rank: usize,
    tp_ws: usize,
    col_split: bool,
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let raw = gguf.tensor_bytes(name)?;
    if tp_ws <= 1 {
        return prepare_raw_slice_into(
            name,
            info.ggml_type,
            rows,
            cols,
            raw,
            repack_soa,
            qs_buf,
            sc_buf,
        );
    }
    let dt = info.ggml_type.to_dtype()?;
    if !col_split {
        if !rows.is_multiple_of(tp_ws) {
            return Err(ModelError::Unsupported(format!(
                "TP={tp_ws} column-parallel rows ({rows}) on {name} must be divisible by {tp_ws}"
            )));
        }
        let local_rows = rows / tp_ws;
        let row_off = rank * local_rows;
        let rb = dt.row_bytes(cols)?;
        return prepare_raw_slice_into(
            name,
            info.ggml_type,
            local_rows,
            cols,
            &raw[row_off * rb..(row_off + local_rows) * rb],
            repack_soa,
            qs_buf,
            sc_buf,
        );
    }
    if !cols.is_multiple_of(tp_ws) {
        return Err(ModelError::Unsupported(format!(
            "TP={tp_ws} row-parallel cols ({cols}) on {name} must be divisible by {tp_ws}"
        )));
    }
    let local_cols = cols / tp_ws;
    let col_off = rank * local_cols;
    let full_rb = dt.row_bytes(cols)?;
    let bs = dt.block_size();
    if !local_cols.is_multiple_of(bs) || !col_off.is_multiple_of(bs) {
        return Err(ModelError::Unsupported(format!(
            "TP={tp_ws} col slice ({col_off}+{local_cols}) on {name} must align to block size {bs}"
        )));
    }
    let col_byte_off = (col_off / bs) * dt.block_bytes();
    let local_rb = (local_cols / bs) * dt.block_bytes();
    let mut sliced = Vec::with_capacity(rows * local_rb);
    for r in 0..rows {
        let base = r * full_rb + col_byte_off;
        sliced.extend_from_slice(&raw[base..base + local_rb]);
    }
    prepare_raw_slice_into(
        name,
        info.ggml_type,
        rows,
        local_cols,
        &sliced,
        repack_soa,
        qs_buf,
        sc_buf,
    )
}

pub(super) fn slice_prepared_rows(
    gguf: &GgufFile,
    name: &str,
    row_offset: usize,
    n_rows: usize,
    repack_soa: bool,
) -> Result<PreparedTensor> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    if row_offset + n_rows > rows {
        return Err(ModelError::Unsupported(format!(
            "slice_prepared_rows out of bounds for {name}: {row_offset}+{n_rows} > {rows}"
        )));
    }
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    prepare_raw_slice(
        name,
        info.ggml_type,
        n_rows,
        cols,
        &raw[row_offset * rb..(row_offset + n_rows) * rb],
        repack_soa,
    )
}

pub(crate) fn prepare_matrix_from_gguf(
    gguf: &GgufFile,
    name: &str,
    repack_soa: bool,
) -> Result<PreparedTensor> {
    prepare_matrix_into(gguf, name, repack_soa, Vec::new(), Vec::new())
}

pub(crate) fn prepare_raw_slice(
    name: &str,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    raw: &[u8],
    repack_soa: bool,
) -> Result<PreparedTensor> {
    prepare_raw_slice_into(
        name,
        ggml_type,
        rows,
        cols,
        raw,
        repack_soa,
        Vec::new(),
        Vec::new(),
    )
}

pub(crate) fn direct_q4k_enabled() -> bool {
    static DIRECT_Q4K_OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *DIRECT_Q4K_OVERRIDE.get_or_init(|| match std::env::var("DUBU_Q4K_DIRECT") {
        Ok(v) => match v.trim() {
            "0" | "false" | "off" => Some(false),
            "1" | "true" | "on" => Some(true),
            _ => None,
        },
        Err(_) => None,
    }) {
        Some(v) => v,
        None => DIRECT_Q4K_DEV_DEFAULT.load(std::sync::atomic::Ordering::Relaxed),
    }
}

static DIRECT_Q4K_DEV_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_direct_q4k_device_default(dev: &UmaDevice) {
    let supported = dev.supports_native_dp4a
        && ((dev.supports_cmma_f16_f32 && dev.profile.plane_dim == 32)
            || dev.supports_cmma_xmx_f16_f32);
    DIRECT_Q4K_DEV_DEFAULT.store(supported, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn should_use_direct_q4k(name: &str, repack_soa: bool, cols: usize) -> bool {
    if !cols.is_multiple_of(256) {
        return false;
    }
    if !repack_soa {
        return true;
    }
    direct_q4k_enabled() && !name.contains("embd") && !name.contains("embed")
}

pub(crate) fn direct_q6k_enabled() -> bool {
    static DIRECT_Q6K_OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *DIRECT_Q6K_OVERRIDE.get_or_init(|| match std::env::var("DUBU_Q6K_DIRECT") {
        Ok(v) => match v.trim() {
            "0" | "false" | "off" => Some(false),
            "1" | "true" | "on" => Some(true),
            _ => None,
        },
        Err(_) => None,
    }) {
        Some(v) => v,
        None => DIRECT_Q6K_DEV_DEFAULT.load(std::sync::atomic::Ordering::Relaxed),
    }
}

static DIRECT_Q6K_DEV_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_direct_q6k_device_default(_dev: &UmaDevice) {
    // Keep Q6KDirect opt-in (DUBU_Q6K_DIRECT=1): Q6KSoA achieves 7.79 tg / 236.69 pp (97.5% BW)
    // vs Q6KDirect 5.80 tg / 202.34 pp (70.4% BW) on gfx1151 and diverged on greedy parity.
    DIRECT_Q6K_DEV_DEFAULT.store(false, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn should_use_direct_q6k(name: &str, repack_soa: bool, cols: usize) -> bool {
    if !repack_soa || !cols.is_multiple_of(512) {
        return false;
    }
    direct_q6k_enabled() && !name.contains("embd") && !name.contains("embed")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_raw_slice_into(
    name: &str,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    raw: &[u8],
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    let dtype = ggml_type.to_dtype()?;

    match dtype {
        DType::F32 => {
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F32,
                rows,
                cols,
                words,
            ))
        }
        DType::F16 => {
            if !cols.is_multiple_of(2) {
                // Convert odd-col F16 to F32 for simplicity.
                let words: Vec<u32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32().to_bits())
                    .collect();
                return Ok(PreparedTensor::from_words_a(
                    name,
                    DType::F32,
                    rows,
                    cols,
                    words,
                ));
            }
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F16,
                rows,
                cols,
                words,
            ))
        }
        DType::BF16 => {
            // Convert BF16 weights to packed F16 on load for fast portable GPU execution.
            let mut words = Vec::with_capacity((rows * cols) / 2);
            for pair in raw.as_chunks::<4>().0 {
                let v0 = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                let v1 = bf16::from_le_bytes([pair[2], pair[3]]).to_f32();
                let packed = (f32_to_f16_bits(v0) as u32) | ((f32_to_f16_bits(v1) as u32) << 16);
                words.push(packed);
            }
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F16,
                rows,
                cols,
                words,
            ))
        }
        DType::Q4_0 => {
            let rep = repack_q4_0(raw, rows, cols)?;
            Ok(PreparedTensor {
                words_b: rep.scales,
                scales_per_row_u32: rep.scales_per_row_u32,
                ..PreparedTensor::from_words_a(name, DType::Q4_0, rows, cols, rep.qs)
            })
        }
        DType::Q8_0 => {
            let rep =
                repack_q8_0_multi_into(&[(raw, rows)], cols, q8_0_pad_pow2(), qs_buf, sc_buf)?;
            Ok(PreparedTensor::from_q8_bytes(
                name,
                rows,
                cols,
                rep.qs,
                rep.scales,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            ))
        }
        DType::Q4_K => {
            if should_use_direct_q4k(name, repack_soa, cols) {
                let (chunks, rem) = raw.as_chunks::<4>();
                let mut words = Vec::with_capacity(chunks.len() + usize::from(!rem.is_empty()));
                words.extend(chunks.iter().map(|c| u32::from_le_bytes(*c)));
                if !rem.is_empty() {
                    let mut b = [0u8; 4];
                    b[..rem.len()].copy_from_slice(rem);
                    words.push(u32::from_le_bytes(b));
                }
                Ok(PreparedTensor {
                    is_direct_q4k: true,
                    ..PreparedTensor::from_words_a(name, DType::Q4_K, rows, cols, words)
                })
            } else {
                let rep = repack_q4_k(raw, rows, cols)?;
                Ok(PreparedTensor {
                    words_b: rep.scales_mins,
                    ..PreparedTensor::from_words_a(name, DType::Q4_K, rows, cols, rep.qs)
                })
            }
        }
        DType::Q5_K if repack_soa && cols.is_multiple_of(256) => {
            let rep = repack_q5_k(raw, rows, cols)?;
            Ok(PreparedTensor {
                words_b: rep.qh,
                words_c: rep.scales_mins,
                ..PreparedTensor::from_words_a(name, DType::Q5_K, rows, cols, rep.qs)
            })
        }
        DType::Q6_K if repack_soa && cols.is_multiple_of(256) => {
            if should_use_direct_q6k(name, repack_soa, cols) {
                let (chunks, rem) = raw.as_chunks::<4>();
                let mut words = Vec::with_capacity(chunks.len() + usize::from(!rem.is_empty()));
                words.extend(chunks.iter().map(|c| u32::from_le_bytes(*c)));
                if !rem.is_empty() {
                    let mut b = [0u8; 4];
                    b[..rem.len()].copy_from_slice(rem);
                    words.push(u32::from_le_bytes(b));
                }
                Ok(PreparedTensor {
                    is_direct_q6k: true,
                    ..PreparedTensor::from_words_a(name, DType::Q6_K, rows, cols, words)
                })
            } else {
                let rep = repack_q6_k(raw, rows, cols)?;
                Ok(PreparedTensor {
                    words_b: rep.qh,
                    words_c: rep.scales,
                    ..PreparedTensor::from_words_a(name, DType::Q6_K, rows, cols, rep.ql)
                })
            }
        }
        DType::Q3_K
        | DType::Q5_0
        | DType::Q5_1
        | DType::IQ3_XXS
        | DType::IQ4_NL
        | DType::Q5_K
        | DType::Q6_K
        | DType::NVFP4
        | DType::MXFP4
        | DType::F8_E4M3 => {
            if matches!(
                dtype,
                DType::Q3_K | DType::Q5_0 | DType::Q5_1 | DType::Q5_K | DType::Q6_K
            ) && cols.is_multiple_of(32)
            {
                // Repack non-Q4_K GGML matrices into Q8_0SoA (~8.5 bpw vs 16 bpw F16) to preserve quality
                // and fit 24/32 GB VRAM while using native Q8_0SoA GPU kernels.
                let row_bytes = dtype.row_bytes(cols)?;
                let q8_row_bytes = (cols / 32) * 34;
                let mut f32_row = vec![0.0f32; cols];
                let mut q8_raw = Vec::with_capacity(rows * q8_row_bytes);
                for r in 0..rows {
                    dubu_core::dequantize_row(
                        dtype,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut f32_row,
                    )?;
                    let q8_r = dubu_core::quantize_q8_0_row(&f32_row)?;
                    q8_raw.extend_from_slice(&q8_r);
                }
                let rep = repack_q8_0_multi_into(
                    &[(&q8_raw, rows)],
                    cols,
                    q8_0_pad_pow2(),
                    qs_buf,
                    sc_buf,
                )?;
                Ok(PreparedTensor::from_q8_bytes(
                    name,
                    rows,
                    cols,
                    rep.qs,
                    rep.scales,
                    rep.qs_row_stride_u32,
                    rep.scales_per_row_u32,
                ))
            } else {
                let row_bytes = dtype.row_bytes(cols)?;
                let mut f32_row = vec![0.0f32; cols];
                let mut words = Vec::with_capacity((rows * cols) / 2);
                for r in 0..rows {
                    dubu_core::dequantize_row(
                        dtype,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut f32_row,
                    )?;
                    for pair in f32_row.as_chunks::<2>().0 {
                        let packed = (f32_to_f16_bits(pair[0]) as u32)
                            | ((f32_to_f16_bits(pair[1]) as u32) << 16);
                        words.push(packed);
                    }
                }
                Ok(PreparedTensor::from_words_a(
                    name,
                    DType::F16,
                    rows,
                    cols,
                    words,
                ))
            }
        }
        other @ (DType::DQ4
        | DType::DQ2
        | DType::DQ2_64
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8) => Err(ModelError::Unsupported(format!(
            "packed UMA dtype {other:?} in {name} must be loaded via .dubu"
        ))),
    }
}

pub(crate) fn upload_matrix(dev: &UmaDevice, p: PreparedTensor) -> WeightMatrix {
    let words_to_bytes = |w: Vec<u32>| -> Vec<u8> { bytemuck::cast_slice(&w).to_vec() };
    match p.dtype {
        DType::F32 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::F32,
            p.rows,
            p.cols,
            p.rows,
            vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
        ),
        DType::F16 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::F16Packed,
            p.rows,
            p.cols,
            p.rows,
            vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
        ),
        DType::Q4_0 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::Q4_0SoA {
                scales_per_row_u32: p.scales_per_row_u32,
            },
            p.rows,
            p.cols,
            p.rows,
            vec![
                std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
            ],
        ),
        DType::Q8_0 => {
            let qs_row_stride_u32 = if p.qs_row_stride_u32 > 0 {
                p.qs_row_stride_u32
            } else {
                p.cols / 4
            };
            if !p.bytes_a.is_empty() {
                make_q8_0_matrix_or_spilled(
                    dev,
                    &p.bytes_a,
                    &p.bytes_b,
                    p.rows,
                    p.cols,
                    qs_row_stride_u32,
                    p.scales_per_row_u32,
                )
            } else {
                let qb = words_to_bytes(p.words_a);
                let sb = words_to_bytes(p.words_b);
                make_q8_0_matrix_or_spilled(
                    dev,
                    &qb,
                    &sb,
                    p.rows,
                    p.cols,
                    qs_row_stride_u32,
                    p.scales_per_row_u32,
                )
            }
        }
        DType::Q4_K => {
            if p.is_direct_q4k {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q4KDirect,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
                )
            } else {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q4KSoA,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![
                        std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                        std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                    ],
                )
            }
        }
        DType::Q5_K => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::Q5KSoA,
            p.rows,
            p.cols,
            p.rows,
            vec![
                std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_c)),
            ],
        ),
        DType::Q6_K => {
            if p.is_direct_q6k {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q6KDirect,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
                )
            } else {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q6KSoA,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![
                        std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                        std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                        std::borrow::Cow::Owned(words_to_bytes(p.words_c)),
                    ],
                )
            }
        }
        DType::BF16
        | DType::Q3_K
        | DType::Q5_0
        | DType::Q5_1
        | DType::IQ3_XXS
        | DType::IQ4_NL
        | DType::NVFP4
        | DType::MXFP4
        | DType::F8_E4M3 => {
            unreachable!("converted during prepare_matrix_from_gguf")
        }
        other @ (DType::DQ4
        | DType::DQ2
        | DType::DQ2_64
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8) => unreachable!("packed UMA dtype {other:?} handled by shard loader"),
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn prepare_qkv_or_merge_tp_into(
    gguf: &GgufFile,
    q_name: &str,
    k_name: Option<&str>,
    v_name: Option<&str>,
    rank: usize,
    tp_ws: usize,
    opts: &LoadOptions,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<(
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    bool,
)> {
    let tp = tp_ws.max(1);
    let slice_rows_bytes =
        |name: &str, rows: usize, cols: usize, dt: DType| -> Result<(usize, &[u8])> {
            let raw = gguf.tensor_bytes(name)?;
            if tp == 1 {
                return Ok((rows, raw));
            }
            if !rows.is_multiple_of(tp) {
                return Err(ModelError::Unsupported(format!(
                    "TP={tp} QKV rows ({rows}) on {name} must be divisible by {tp}"
                )));
            }
            let lr = rows / tp;
            let off = rank * lr;
            let rb = dt.row_bytes(cols)?;
            Ok((lr, &raw[off * rb..(off + lr) * rb]))
        };

    let q_info = gguf.tensor_info(q_name)?;
    let (q_rows, q_cols) = q_info.matrix_shape()?;
    let (q_local_rows, q_raw) =
        slice_rows_bytes(q_name, q_rows, q_cols, q_info.ggml_type.to_dtype()?)?;
    let Some(kn) = k_name.filter(|n| gguf.tensors.contains_key(*n)) else {
        let q_prep = prepare_raw_slice_into(
            q_name,
            q_info.ggml_type,
            q_local_rows,
            q_cols,
            q_raw,
            opts.repack_soa,
            qs_buf,
            sc_buf,
        )?;
        return Ok((None, Some(q_prep), None, None, true));
    };

    let k_info = gguf.tensor_info(kn)?;
    let (k_rows, k_cols) = k_info.matrix_shape()?;
    let (k_local_rows, k_raw) = slice_rows_bytes(kn, k_rows, k_cols, k_info.ggml_type.to_dtype()?)?;
    let v_meta = if let Some(vn) = v_name.filter(|n| gguf.tensors.contains_key(*n)) {
        let vi = gguf.tensor_info(vn)?;
        let (vr, vc) = vi.matrix_shape()?;
        let (v_local_rows, v_raw) = slice_rows_bytes(vn, vr, vc, vi.ggml_type.to_dtype()?)?;
        Some((vn, vi, v_local_rows, vc, v_raw))
    } else {
        None
    };
    let tie_k_v = v_meta.is_none();

    if opts.repack_soa
        && q_info.ggml_type == GgmlType::Q8_0
        && k_info.ggml_type == GgmlType::Q8_0
        && k_cols == q_cols
        && v_meta
            .as_ref()
            .is_none_or(|(_, vi, _, vc, _)| vi.ggml_type == GgmlType::Q8_0 && *vc == q_cols)
    {
        let mut parts = Vec::with_capacity(3);
        parts.push((q_raw, q_local_rows));
        parts.push((k_raw, k_local_rows));
        if let Some((_, _, vr, _, v_raw)) = v_meta {
            parts.push((v_raw, vr));
        }
        let rep = repack_q8_0_multi_into(&parts, q_cols, q8_0_pad_pow2(), qs_buf, sc_buf)?;
        let merged = PreparedTensor::from_q8_bytes(
            format!("{q_name}+qkv"),
            rep.rows,
            rep.cols,
            rep.qs,
            rep.scales,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        return Ok((Some(merged), None, None, None, tie_k_v));
    }

    let q_prep = prepare_raw_slice(
        q_name,
        q_info.ggml_type,
        q_local_rows,
        q_cols,
        q_raw,
        opts.repack_soa,
    )?;
    let k_prep = prepare_raw_slice(
        kn,
        k_info.ggml_type,
        k_local_rows,
        k_cols,
        k_raw,
        opts.repack_soa,
    )?;
    let v_prep = if let Some((vn, vi, vr, vc, v_raw)) = v_meta {
        Some(prepare_raw_slice(
            vn,
            vi.ggml_type,
            vr,
            vc,
            v_raw,
            opts.repack_soa,
        )?)
    } else {
        None
    };

    let can_merge = opts.repack_soa
        && matches!(q_prep.dtype, DType::Q4_0)
        && k_prep.dtype == q_prep.dtype
        && !q_prep.words_b.is_empty()
        && !k_prep.words_b.is_empty()
        && q_prep.cols == k_prep.cols
        && q_prep.scales_per_row_u32 == k_prep.scales_per_row_u32
        && v_prep.as_ref().is_none_or(|vp| {
            vp.dtype == q_prep.dtype
                && !vp.words_b.is_empty()
                && vp.cols == q_prep.cols
                && vp.scales_per_row_u32 == q_prep.scales_per_row_u32
        });

    if can_merge {
        let v_a_len = v_prep.as_ref().map_or(0, |vp| vp.words_a.len());
        let v_b_len = v_prep.as_ref().map_or(0, |vp| vp.words_b.len());
        let mut total_rows = q_prep.rows + k_prep.rows;
        let mut words_a = Vec::with_capacity(q_prep.words_a.len() + k_prep.words_a.len() + v_a_len);
        words_a.extend_from_slice(&q_prep.words_a);
        words_a.extend_from_slice(&k_prep.words_a);
        let mut words_b = Vec::with_capacity(q_prep.words_b.len() + k_prep.words_b.len() + v_b_len);
        words_b.extend_from_slice(&q_prep.words_b);
        words_b.extend_from_slice(&k_prep.words_b);
        if let Some(vp) = v_prep {
            total_rows += vp.rows;
            words_a.extend_from_slice(&vp.words_a);
            words_b.extend_from_slice(&vp.words_b);
        }
        let merged = PreparedTensor {
            words_b,
            scales_per_row_u32: q_prep.scales_per_row_u32,
            ..PreparedTensor::from_words_a(
                format!("{q_name}+qkv"),
                q_prep.dtype,
                total_rows,
                q_prep.cols,
                words_a,
            )
        };
        Ok((Some(merged), None, None, None, tie_k_v))
    } else {
        Ok((None, Some(q_prep), Some(k_prep), v_prep, tie_k_v))
    }
}
