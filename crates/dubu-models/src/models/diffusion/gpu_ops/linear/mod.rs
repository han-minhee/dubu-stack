mod forward;
mod upload;

pub use forward::{forward_shared_input, forward_swiglu_pair};
#[cfg(not(test))]
use upload::read_comfy_quant_meta;
#[cfg(test)]
pub(super) use upload::read_comfy_quant_meta;
use upload::{upload_fp8_e4m3_packed, upload_q8_0_raw, upload_w8a8_per_row_packed};

use std::collections::BTreeMap;
use std::fs::File;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use std::sync::Mutex;

use crate::models::diffusion::ops::LinearLayer;
use crate::models::scratch::WeightMatrix;
use dubu_core::core::media_quant::{
    DEFAULT_CONVROT_GROUP_SIZE, SvdQuantLoraDelta, SvdQuantW4A4Result, dequantize_fp8_e4m3_scaled,
    dequantize_w8a8_int8_convrot, quantize_fp8_e4m3_scaled, quantize_w8a8_int8_convrot,
    select_convrot_group_size, svdquant_lora_compat_check, validate_svdquant_rank,
};
use dubu_core::core::{f32_to_f16_bits, quantize_q8_0_row};
use dubu_core::gguf::{GgmlType, GgufFile};
use dubu_kernels::kernels::{Device, GpuBuffer};

use super::io::{
    StTensorMeta, decode_st_bytes_to_f32, dequant_gguf_matrix_f32, read_gguf_f32_vec, read_st_f32,
    read_st_raw_bytes,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuWeightFormat {
    /// Full FP32 dense weights.
    F32,
    /// Packed FP16 (`2×f16` per `u32`), dispatches FP16 WMMA GEMM.
    F16Packed,
    /// Packed BF16 (`2×bf16` per `u32`), dispatches BF16 WMMA GEMM.
    Bf16Packed,
    /// GGML `Q8_0` Structure-of-Arrays (32-element blocks), dispatches INT8/FP16 T1 WMMA GEMM.
    Q8_0SoA,
    /// Per-row W8A8 INT8 weights (`I8` + `weight_scale`) packed into `Q8_0SoA` for INT8 WMMA GEMM.
    W8A8Int8,
    /// Speed-first W8A8 INT8 with regular Hadamard `convrot` outlier rotation (`G in {16, 64, 256}`),
    /// matching `dubu quantize --recipe media-speed` and `comfy-kitchen` (`int8_tensorwise`).
    W8A8Int8ConvRot { group_size: usize },
    /// Scaled OCP FP8 E4M3FN (`F8_E4M3`, 1 byte/weight packed into `u32` + FP32 scale),
    /// matching `dubu quantize --recipe media-speed-fp8` and ComfyUI `float8_e4m3fn`.
    Fp8E4M3Scaled,
    /// Direct GGUF `Q4_K` super-block weights, dispatches `gemm_q4k_direct`.
    Q4KDirect,
    /// SVDQuant W4A4 (`r in {16, 32, 64}`): INT4 residual + FP16 low-rank branch.
    /// Construct via [`GpuLinear::from_svdquant_w4a4`].
    SvdQuantW4A4 { rank: usize },
}

/// Pre-allocated scratch buffers reused across all GEMMs in a diffusion forward step.
pub struct GpuGemmScratch {
    pub partial: GpuBuffer,
    pub x_q8_qs: GpuBuffer,
    pub x_q8_scales: GpuBuffer,
    /// Reusable buffer holding Hadamard-rotated activations for `W8A8Int8ConvRot` projections
    /// (requires at least `batch * in_dim` `f32` elements to avoid per-call fallback allocations)
    /// and reused as packed FP16 activation storage for `Fp8E4M3Scaled` HIP fast paths (requires
    /// at least `(batch * in_dim).div_ceil(2)` `f32` words).
    pub rot_x: GpuBuffer,
    /// Lazily allocated SVDQuant low-rank hidden scratch (`[batch, rank]`).
    pub svd_hidden: Mutex<Option<GpuBuffer>>,
    /// Lazily allocated SVDQuant low-rank output scratch (`[batch, out_dim]`).
    pub svd_low_out: Mutex<Option<GpuBuffer>>,
}

impl GpuGemmScratch {
    /// Allocate reusable GEMM scratch for batches up to `max_batch` tokens and
    /// input/output widths up to `max_cols` / `max_rows`.
    ///
    /// Allocates `rot_x` with `(max_batch.max(1) * max_cols.max(32)).max(256)` `f32` elements so
    /// `W8A8Int8ConvRot` projections never fall back to temporary per-call allocations when
    /// `batch * in_dim <= rot_x.len`.
    pub fn new(dev: &Device, max_batch: usize, max_cols: usize, max_rows: usize) -> Self {
        let b = max_batch.max(1);
        let c = max_cols.max(32);
        let r = max_rows.max(32);
        // Reserve modest split-K partial scratch (enough for small-batch split-K without
        // ballooning VRAM on large DiT batches where `k_split == 1`).
        let partial_elems = (b.min(64) * r * 4).max(4096);
        let qs_elems = (b * (c.div_ceil(4))).max(256);
        let sc_elems = (b * (c.div_ceil(32))).max(64);
        Self {
            partial: dev.empty_f32(partial_elems),
            x_q8_qs: dev.empty_u32(qs_elems),
            x_q8_scales: dev.empty_f32(sc_elems),
            rot_x: dev.empty_f32((b * c).max(256)),
            svd_hidden: Mutex::new(None),
            svd_low_out: Mutex::new(None),
        }
    }

    /// Pre-allocate SVDQuant low-rank scratch buffers up front so steady-state forward passes
    /// avoid allocation overhead inside the mutex.
    pub fn preallocate_svd_scratch(
        &mut self,
        dev: &Device,
        max_batch: usize,
        max_rank: usize,
        max_out_dim: usize,
    ) {
        let hidden_elems = max_batch.max(1).saturating_mul(max_rank.max(1));
        let low_elems = max_batch.max(1).saturating_mul(max_out_dim.max(1));
        *self.svd_hidden.get_mut().unwrap_or_else(|p| p.into_inner()) =
            Some(dev.empty_f32(hidden_elems));
        *self
            .svd_low_out
            .get_mut()
            .unwrap_or_else(|p| p.into_inner()) = Some(dev.empty_f32(low_elems));
    }
}

fn weight_matrix_vram_bytes(wm: &WeightMatrix) -> u64 {
    match wm {
        WeightMatrix::F32 { buf, .. }
        | WeightMatrix::F16Packed { buf, .. }
        | WeightMatrix::Bf16Packed { buf, .. } => (buf.len as u64) * 4,
        WeightMatrix::Q8_0SoA { qs, scales, .. } => (qs.len as u64) * 4 + (scales.len as u64) * 4,
        WeightMatrix::Q4_0SoA { qs, scales, .. } => (qs.len as u64) * 4 + (scales.len as u64) * 4,
        WeightMatrix::Q4KDirect { raw_u32, .. } => (raw_u32.len as u64) * 4,
        WeightMatrix::Q4KSoA {
            qs, scales_mins, ..
        } => (qs.len as u64) * 4 + (scales_mins.len as u64) * 4,
        WeightMatrix::Q5KSoA {
            qs,
            qh,
            scales_mins,
            ..
        } => (qs.len as u64) * 4 + (qh.len as u64) * 4 + (scales_mins.len as u64) * 4,
        WeightMatrix::Q6KSoA { ql, qh, scales, .. } => {
            (ql.len as u64) * 4 + (qh.len as u64) * 4 + (scales.len as u64) * 4
        }
        _ => 0,
    }
}

/// Backing storage for a GPU-resident diffusion linear projection.
#[allow(clippy::large_enum_variant)]
pub enum GpuLinearBacking {
    /// Standard `WeightMatrix` (`F32`, `F16Packed`, `Bf16Packed`, `Q8_0SoA`, `Q4KDirect`).
    Matrix(WeightMatrix),
    /// Per-row symmetric INT8 (`4` signed `i8` weights per `u32`, exact `1.0 B/weight` VRAM)
    /// + per-row FP32 scales `[rows]`. Dispatches pure-`i32` `128×128×64` INT8 WMMA on RDNA 3/4.
    W8A8PerRowPacked {
        packed_u32: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    /// Packed OCP FP8 E4M3FN (`4` weights per `u32`, exact `1.0 B/weight` VRAM) + FP32 scale(s).
    Fp8E4M3Packed {
        packed_u32: GpuBuffer,
        scales: GpuBuffer,
        per_row_scale: bool,
        rows: usize,
        cols: usize,
    },
    /// SVDQuant W4A4: Q4 residual branch (existing Q4_0 SoA GEMM path with per-row
    /// f16 scales) + FP16 low-rank `L * R` branch executed as two FP16 GEMMs.
    SvdQuantW4A4 {
        residual: Box<WeightMatrix>,
        low_rank_r: Box<WeightMatrix>,
        low_rank_l: Box<WeightMatrix>,
        rank: usize,
    },
}

/// GPU-resident linear projection (`y = x * W^T + bias`) supporting dense, quantized,
/// `W8A8 INT8 convrot`, and native `FP8 E4M3FN` execution.
pub struct GpuLinear {
    pub backing: GpuLinearBacking,
    pub bias: Option<GpuBuffer>,
    pub out_dim: usize,
    pub in_dim: usize,
    pub format: GpuWeightFormat,
    /// When `Some(g)`, activations are transformed by regular Hadamard `H_g` prior to GEMM.
    pub convrot_group_size: Option<usize>,
}

impl GpuLinear {
    /// GPU VRAM bytes occupied by this layer's weight (and optional bias) buffers.
    pub fn vram_bytes(&self) -> u64 {
        let weight_bytes = match &self.backing {
            GpuLinearBacking::Matrix(wm) => match wm {
                WeightMatrix::F32 { buf, .. } => (buf.len as u64) * 4,
                WeightMatrix::F16Packed { buf, .. } | WeightMatrix::Bf16Packed { buf, .. } => {
                    (buf.len as u64) * 4
                }
                WeightMatrix::Q8_0SoA { qs, scales, .. } => {
                    (qs.len as u64) * 4 + (scales.len as u64) * 4
                }
                WeightMatrix::Q4KDirect { raw_u32, .. } => (raw_u32.len as u64) * 4,
                WeightMatrix::Q4_0SoA { qs, scales, .. } => {
                    (qs.len as u64) * 4 + (scales.len as u64) * 4
                }
                WeightMatrix::Q4KSoA {
                    qs, scales_mins, ..
                } => (qs.len as u64) * 4 + (scales_mins.len as u64) * 4,
                WeightMatrix::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    ..
                } => (qs.len as u64) * 4 + (qh.len as u64) * 4 + (scales_mins.len as u64) * 4,
                WeightMatrix::Q6KSoA { ql, qh, scales, .. } => {
                    (ql.len as u64) * 4 + (qh.len as u64) * 4 + (scales.len as u64) * 4
                }
                _ => (self.out_dim as u64) * (self.in_dim as u64),
            },
            GpuLinearBacking::W8A8PerRowPacked {
                packed_u32, scales, ..
            }
            | GpuLinearBacking::Fp8E4M3Packed {
                packed_u32, scales, ..
            } => (packed_u32.len as u64) * 4 + (scales.len as u64) * 4,
            GpuLinearBacking::SvdQuantW4A4 {
                residual,
                low_rank_r,
                low_rank_l,
                ..
            } => {
                weight_matrix_vram_bytes(residual)
                    + weight_matrix_vram_bytes(low_rank_r)
                    + weight_matrix_vram_bytes(low_rank_l)
            }
        };
        let bias_bytes = self.bias.as_ref().map_or(0u64, |b| (b.len as u64) * 4);
        weight_bytes + bias_bytes
    }

    /// Upload an FP32 row-major `[out_dim, in_dim]` matrix in the requested [`GpuWeightFormat`].
    ///
    /// Automatically falls back to `Bf16Packed`/`F16Packed`/`F32` when `in_dim` does not satisfy
    /// the alignment requirement of a quantized format (e.g., `in_dim % 32 != 0` on tiny tests
    /// or patch input projections).
    pub fn from_f32(
        dev: &Device,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        requested: GpuWeightFormat,
    ) -> Result<Self> {
        ensure!(
            weight.len() == out_dim * in_dim,
            "GpuLinear weight len ({}) != {out_dim}*{in_dim}",
            weight.len()
        );
        if let Some(b) = bias {
            ensure!(
                b.len() == out_dim,
                "GpuLinear bias len ({}) != {out_dim}",
                b.len()
            );
        }
        let bias_buf = bias.map(|b| dev.create_f32(b));

        let effective = match requested {
            GpuWeightFormat::W8A8Int8ConvRot { group_size } if in_dim.is_multiple_of(32) => {
                if let Some(g) = select_convrot_group_size(in_dim, group_size) {
                    GpuWeightFormat::W8A8Int8ConvRot { group_size: g }
                } else {
                    GpuWeightFormat::W8A8Int8
                }
            }
            GpuWeightFormat::Fp8E4M3Scaled if in_dim.is_multiple_of(4) => {
                GpuWeightFormat::Fp8E4M3Scaled
            }
            GpuWeightFormat::Q8_0SoA | GpuWeightFormat::W8A8Int8 if in_dim.is_multiple_of(32) => {
                requested
            }
            GpuWeightFormat::F16Packed if in_dim.is_multiple_of(2) => GpuWeightFormat::F16Packed,
            GpuWeightFormat::Bf16Packed if in_dim.is_multiple_of(2) => GpuWeightFormat::Bf16Packed,
            GpuWeightFormat::Q8_0SoA
            | GpuWeightFormat::W8A8Int8
            | GpuWeightFormat::W8A8Int8ConvRot { .. }
            | GpuWeightFormat::Fp8E4M3Scaled
            | GpuWeightFormat::Q4KDirect => {
                if in_dim.is_multiple_of(2) {
                    GpuWeightFormat::Bf16Packed
                } else {
                    GpuWeightFormat::F32
                }
            }
            GpuWeightFormat::SvdQuantW4A4 { .. } => {
                bail!("SvdQuantW4A4 requires GpuLinear::from_svdquant_w4a4 rather than from_f32")
            }
            _ => GpuWeightFormat::F32,
        };

        let mut convrot_group_size = None;
        let backing = match effective {
            GpuWeightFormat::F32 => GpuLinearBacking::Matrix(WeightMatrix::F32 {
                buf: dev.create_f32(weight),
                rows: out_dim,
                cols: in_dim,
            }),
            GpuWeightFormat::F16Packed => {
                let words: Vec<u32> = weight
                    .par_chunks_exact(2)
                    .map(|pair| {
                        let lo = f32_to_f16_bits(pair[0]) as u32;
                        let hi = f32_to_f16_bits(pair[1]) as u32;
                        lo | (hi << 16)
                    })
                    .collect();
                GpuLinearBacking::Matrix(WeightMatrix::F16Packed {
                    buf: dev.create_u32(&words),
                    rows: out_dim,
                    cols: in_dim,
                })
            }
            GpuWeightFormat::Bf16Packed => {
                let words: Vec<u32> = weight
                    .par_chunks_exact(2)
                    .map(|pair| {
                        let lo = bf16::from_f32(pair[0]).to_bits() as u32;
                        let hi = bf16::from_f32(pair[1]).to_bits() as u32;
                        lo | (hi << 16)
                    })
                    .collect();
                GpuLinearBacking::Matrix(WeightMatrix::Bf16Packed {
                    buf: dev.create_u32(&words),
                    rows: out_dim,
                    cols: in_dim,
                })
            }
            GpuWeightFormat::Q8_0SoA => {
                let row_bytes = (in_dim / 32) * 34;
                let mut q8_raw = vec![0u8; out_dim * row_bytes];
                q8_raw
                    .par_chunks_exact_mut(row_bytes)
                    .enumerate()
                    .try_for_each(|(r, dst)| -> Result<()> {
                        let row = &weight[r * in_dim..(r + 1) * in_dim];
                        let q = quantize_q8_0_row(row)
                            .map_err(|e| anyhow::anyhow!("q8_0 quantize row {r}: {e}"))?;
                        dst.copy_from_slice(&q);
                        Ok(())
                    })?;
                GpuLinearBacking::Matrix(upload_q8_0_raw(dev, &q8_raw, out_dim, in_dim)?)
            }
            GpuWeightFormat::W8A8Int8 => {
                // Per-row symmetric INT8 quantization (1.000 B/weight + per-row F32 scale).
                let mut i8_w = vec![0i8; out_dim * in_dim];
                let mut scales = vec![0.0f32; out_dim];
                i8_w.par_chunks_exact_mut(in_dim)
                    .zip(scales.par_iter_mut())
                    .enumerate()
                    .for_each(|(r, (dst_row, sc_slot))| {
                        let row = &weight[r * in_dim..(r + 1) * in_dim];
                        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        *sc_slot = scale;
                        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        for (dst, &val) in dst_row.iter_mut().zip(row) {
                            *dst = (val * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    });
                upload_w8a8_per_row_packed(dev, out_dim, in_dim, &i8_w, &scales)?
            }
            GpuWeightFormat::W8A8Int8ConvRot { group_size } => {
                let (i8_w, scales) =
                    quantize_w8a8_int8_convrot(weight, out_dim, in_dim, group_size)?;
                convrot_group_size = Some(group_size);
                upload_w8a8_per_row_packed(dev, out_dim, in_dim, &i8_w, &scales)?
            }
            GpuWeightFormat::Fp8E4M3Scaled => {
                let (fp8_bytes, scale) = quantize_fp8_e4m3_scaled(weight);
                upload_fp8_e4m3_packed(dev, out_dim, in_dim, &fp8_bytes, &[scale])?
            }
            GpuWeightFormat::Q4KDirect => {
                bail!("Q4KDirect requires raw GGUF Q4_K bytes rather than FP32 upload")
            }
            GpuWeightFormat::SvdQuantW4A4 { .. } => {
                bail!("SvdQuantW4A4 requires GpuLinear::from_svdquant_w4a4 rather than from_f32")
            }
        };

        Ok(Self {
            backing,
            bias: bias_buf,
            out_dim,
            in_dim,
            format: effective,
            convrot_group_size,
        })
    }

    /// Upload a host [`LinearLayer`] to GPU in the requested [`GpuWeightFormat`].
    pub fn from_linear_layer(
        dev: &Device,
        layer: &LinearLayer,
        requested: GpuWeightFormat,
    ) -> Result<Self> {
        Self::from_f32(
            dev,
            layer.out_dim,
            layer.in_dim,
            &layer.weight,
            layer.bias.as_deref(),
            requested,
        )
    }

    /// Construct an SVDQuant W4A4 GPU linear layer from a host quantization result.
    ///
    /// The INT4 residual branch is packed into the existing UMA `Q4_0` SoA layout (per-row
    /// f16 scale replicated per 32-element block for exact scale semantics) and the FP16
    /// `L * R` low-rank branch is executed as two FP16 GEMMs (`x * R^T`, then `* L^T`).
    pub fn from_svdquant_w4a4(
        dev: &Device,
        result: &SvdQuantW4A4Result,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        validate_svdquant_rank(result.rank)?;
        let rows = result.rows;
        let cols = result.cols;
        let rank = result.rank;
        ensure!(rows > 0 && cols > 0, "SVDQuant rows/cols must be > 0");
        ensure!(
            cols.is_multiple_of(32),
            "SVDQuant GPU upload requires cols ({cols}) to be a multiple of 32"
        );
        let packed_cols = cols / 2;
        ensure!(
            result.packed_cols == packed_cols,
            "SVDQuant packed_cols {} != cols/2 ({packed_cols})",
            result.packed_cols
        );
        ensure!(
            result.packed_q.len() == rows * result.packed_cols,
            "SVDQuant packed_q length mismatch"
        );
        ensure!(
            result.scales.len() == rows,
            "SVDQuant scales length mismatch"
        );
        ensure!(
            result.scales.iter().all(|s| s.is_finite()),
            "SVDQuant scales contain NaN/Inf"
        );
        ensure!(
            result.l_f16.len() == rows * rank && result.r_f16.len() == rank * cols,
            "SVDQuant low-rank factor length mismatch"
        );
        ensure!(
            result
                .l_f16
                .iter()
                .chain(result.r_f16.iter())
                .all(|v| v.to_f32().is_finite()),
            "SVDQuant low-rank factors contain NaN/Inf"
        );
        if let Some(b) = bias {
            ensure!(
                b.len() == rows,
                "GpuLinear bias len ({}) != {rows}",
                b.len()
            );
        }

        let blocks_per_row = cols / 32;
        let scales_per_row_u32 = blocks_per_row.div_ceil(2);
        let mut qs = vec![0u32; rows * blocks_per_row * 4];
        let mut scale_words = vec![0u32; rows * scales_per_row_u32];
        for r in 0..rows {
            let scale_f16 = f16::from_f32(result.scales[r]);
            ensure!(
                scale_f16.to_f32().is_finite(),
                "SVDQuant row scale {r} overflowed FP16"
            );
            let bits = u32::from(scale_f16.to_bits());
            for b in 0..blocks_per_row {
                let word_idx = b / 2;
                if b.is_multiple_of(2) {
                    scale_words[r * scales_per_row_u32 + word_idx] = bits;
                } else {
                    scale_words[r * scales_per_row_u32 + word_idx] |= bits << 16;
                }
                let row_packed = &result.packed_q[r * packed_cols..(r + 1) * packed_cols];
                let base_col = b * 32;
                let mut byte_block = [0u8; 16];
                for (i, slot) in byte_block.iter_mut().enumerate() {
                    let nibble_for = |col: usize| -> u8 {
                        let byte = row_packed[col / 2];
                        let nib = if col.is_multiple_of(2) {
                            byte & 0x0F
                        } else {
                            (byte >> 4) & 0x0F
                        };
                        let signed = ((nib << 4) as i8) >> 4;
                        (signed.clamp(-7, 7) + 8) as u8
                    };
                    let lo = nibble_for(base_col + i);
                    let hi = nibble_for(base_col + 16 + i);
                    *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
                let q_base = (r * blocks_per_row + b) * 4;
                for w in 0..4 {
                    qs[q_base + w] = u32::from_le_bytes([
                        byte_block[w * 4],
                        byte_block[w * 4 + 1],
                        byte_block[w * 4 + 2],
                        byte_block[w * 4 + 3],
                    ]);
                }
            }
        }
        let residual = WeightMatrix::Q4_0SoA {
            qs: dev.create_u32(&qs),
            scales: dev.create_u32(&scale_words),
            rows,
            cols,
            scales_per_row_u32,
        };

        let pack_f16 = |vals: &[f16], out_dim: usize, in_dim: usize| -> Result<WeightMatrix> {
            let (pairs, rem) = vals.as_chunks::<2>();
            ensure!(rem.is_empty(), "SVDQuant FP16 packing length mismatch");
            let words: Vec<u32> = pairs
                .iter()
                .map(|pair| u32::from(pair[0].to_bits()) | (u32::from(pair[1].to_bits()) << 16))
                .collect();
            Ok(WeightMatrix::F16Packed {
                buf: dev.create_u32(&words),
                rows: out_dim,
                cols: in_dim,
            })
        };
        // R is `[rank, cols]` (`x * R^T -> [batch, rank]`) and L is `[rows, rank]`
        // (`hidden * L^T -> [batch, rows]`).
        let low_rank_r = pack_f16(&result.r_f16, rank, cols)?;
        let low_rank_l = pack_f16(&result.l_f16, rows, rank)?;
        Ok(Self {
            backing: GpuLinearBacking::SvdQuantW4A4 {
                residual: Box::new(residual),
                low_rank_r: Box::new(low_rank_r),
                low_rank_l: Box::new(low_rank_l),
                rank,
            },
            bias: bias.map(|b| dev.create_f32(b)),
            out_dim: rows,
            in_dim: cols,
            format: GpuWeightFormat::SvdQuantW4A4 { rank },
            convrot_group_size: None,
        })
    }

    /// Upload an SVDQuant W4A4 projection with an optional FP16 LoRA delta composed additively
    /// inside the low-rank branch (`[L_base, scale * L_lora] @ [R_base; R_lora]`) without
    /// re-quantizing the INT4 residual branch.
    pub fn from_svdquant_w4a4_with_lora(
        dev: &Device,
        result: &SvdQuantW4A4Result,
        lora: Option<&SvdQuantLoraDelta>,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let Some(delta) = lora else {
            return Self::from_svdquant_w4a4(dev, result, bias);
        };
        svdquant_lora_compat_check(result, Some(delta))?;
        let rows = result.rows;
        let cols = result.cols;
        let base_r = result.rank;
        let lora_r = delta.rank;
        let fused_r = base_r + lora_r;
        // Require even combined rank for packed f16 pair words (u32).
        let pad_r = usize::from(!fused_r.is_multiple_of(2));
        let eff_r = fused_r + pad_r;

        let mut l_fused = vec![f16::ZERO; rows * eff_r];
        for r in 0..rows {
            let dst = &mut l_fused[r * eff_r..(r + 1) * eff_r];
            dst[..base_r].copy_from_slice(&result.l_f16[r * base_r..(r + 1) * base_r]);
            for k in 0..lora_r {
                let scaled = delta.l_f16[r * lora_r + k].to_f32() * delta.scale;
                ensure!(scaled.is_finite(), "LoRA scaled L factor overflowed f32");
                dst[base_r + k] = f16::from_f32(scaled);
            }
        }
        let mut r_fused = vec![f16::ZERO; eff_r * cols];
        r_fused[..base_r * cols].copy_from_slice(&result.r_f16);
        r_fused[base_r * cols..fused_r * cols].copy_from_slice(&delta.r_f16);

        let mut base = Self::from_svdquant_w4a4(dev, result, bias)?;
        let pack_f16 = |vals: &[f16], out_dim: usize, in_dim: usize| -> Result<WeightMatrix> {
            let (pairs, rem) = vals.as_chunks::<2>();
            ensure!(rem.is_empty(), "SVDQuant+LoRA FP16 packing length mismatch");
            let words: Vec<u32> = pairs
                .iter()
                .map(|pair| u32::from(pair[0].to_bits()) | (u32::from(pair[1].to_bits()) << 16))
                .collect();
            Ok(WeightMatrix::F16Packed {
                buf: dev.create_u32(&words),
                rows: out_dim,
                cols: in_dim,
            })
        };
        let low_rank_r = pack_f16(&r_fused, eff_r, cols)?;
        let low_rank_l = pack_f16(&l_fused, rows, eff_r)?;
        if let GpuLinearBacking::SvdQuantW4A4 {
            low_rank_r: ref mut rr,
            low_rank_l: ref mut ll,
            rank: ref mut rk,
            ..
        } = base.backing
        {
            **rr = low_rank_r;
            **ll = low_rank_l;
            *rk = eff_r;
        }
        base.format = GpuWeightFormat::SvdQuantW4A4 { rank: eff_r };
        Ok(base)
    }

    /// Upload per-row W8A8 INT8 weights (`I8` `[out_dim, in_dim]` + `F32` `row_scales` `[out_dim]`)
    /// into `Q8_0SoA` for native INT8 WMMA execution.
    pub fn from_i8_per_row(
        dev: &Device,
        out_dim: usize,
        in_dim: usize,
        i8_weights: &[i8],
        row_scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        Self::from_i8_per_row_with_convrot(dev, out_dim, in_dim, i8_weights, row_scales, bias, None)
    }

    /// Upload per-row W8A8 INT8 weights with optional regular Hadamard `convrot` rotation metadata.
    pub fn from_i8_per_row_with_convrot(
        dev: &Device,
        out_dim: usize,
        in_dim: usize,
        i8_weights: &[i8],
        row_scales: &[f32],
        bias: Option<&[f32]>,
        convrot_group_size: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            i8_weights.len() == out_dim * in_dim,
            "I8 weight len ({}) != {out_dim}*{in_dim}",
            i8_weights.len()
        );
        ensure!(
            row_scales.len() == out_dim || row_scales.len() == 1,
            "I8 weight_scale len ({}) must be {out_dim} or 1",
            row_scales.len()
        );
        let expanded: Vec<f32> = if row_scales.len() == 1 {
            vec![row_scales[0]; out_dim]
        } else {
            row_scales.to_vec()
        };
        let bias_buf = bias.map(|b| dev.create_f32(b));
        if in_dim.is_multiple_of(32) {
            if let Some(g) = convrot_group_size {
                ensure!(
                    matches!(g, 16 | 64 | 256) && in_dim.is_multiple_of(g),
                    "unsupported convrot_groupsize={g} for in_dim={in_dim}"
                );
            }
            let backing = upload_w8a8_per_row_packed(dev, out_dim, in_dim, i8_weights, &expanded)?;
            let format = match convrot_group_size {
                Some(group_size) => GpuWeightFormat::W8A8Int8ConvRot { group_size },
                None => GpuWeightFormat::W8A8Int8,
            };
            return Ok(Self {
                backing,
                bias: bias_buf,
                out_dim,
                in_dim,
                format,
                convrot_group_size,
            });
        }
        // Fallback for unaligned columns: dequantize (inverting convrot if set) to F32.
        let f32_w = if let Some(g) = convrot_group_size {
            dequantize_w8a8_int8_convrot(i8_weights, &expanded, out_dim, in_dim, g)?
        } else {
            let mut out = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                let sc = expanded[r];
                for c in 0..in_dim {
                    out[r * in_dim + c] = (i8_weights[r * in_dim + c] as f32) * sc;
                }
            }
            out
        };
        Self::from_f32(dev, out_dim, in_dim, &f32_w, bias, GpuWeightFormat::F32)
    }

    /// Upload scaled OCP FP8 E4M3FN weights (`F8_E4M3` `[out_dim, in_dim]` + scalar or per-row
    /// `F32` scale) directly into packed 1-byte/weight GPU storage.
    pub fn from_fp8_e4m3(
        dev: &Device,
        out_dim: usize,
        in_dim: usize,
        fp8_bytes: &[u8],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        ensure!(
            fp8_bytes.len() == out_dim * in_dim,
            "FP8 weight len ({}) != {out_dim}*{in_dim}",
            fp8_bytes.len()
        );
        ensure!(
            scales.len() == 1 || scales.len() == out_dim,
            "FP8 scale len ({}) must be 1 or {out_dim}",
            scales.len()
        );
        let bias_buf = bias.map(|b| dev.create_f32(b));
        if in_dim.is_multiple_of(4) {
            let backing = upload_fp8_e4m3_packed(dev, out_dim, in_dim, fp8_bytes, scales)?;
            return Ok(Self {
                backing,
                bias: bias_buf,
                out_dim,
                in_dim,
                format: GpuWeightFormat::Fp8E4M3Scaled,
                convrot_group_size: None,
            });
        }
        let mut f32_w = if scales.len() == 1 {
            dequantize_fp8_e4m3_scaled(fp8_bytes, scales[0])
        } else {
            let mut out = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                let row =
                    dequantize_fp8_e4m3_scaled(&fp8_bytes[r * in_dim..(r + 1) * in_dim], scales[r]);
                out[r * in_dim..(r + 1) * in_dim].copy_from_slice(&row);
            }
            out
        };
        if f32_w.is_empty() {
            f32_w = Vec::new();
        }
        Self::from_f32(dev, out_dim, in_dim, &f32_w, bias, GpuWeightFormat::F32)
    }

    /// Load a 2D weight tensor directly from a [`GgufFile`] onto GPU, preserving native
    /// `Q8_0`, `Q4_K`, `BF16`, `F16`, or `F32` layout unless `override_fmt` is specified.
    pub fn from_gguf_tensor(
        dev: &Device,
        gguf: &GgufFile,
        weight_name: &str,
        bias_name: Option<&str>,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let info = gguf
            .tensor_info(weight_name)
            .map_err(|e| anyhow::anyhow!("gguf tensor '{weight_name}': {e}"))?;
        let (out_dim, in_dim) = info
            .matrix_shape()
            .map_err(|e| anyhow::anyhow!("gguf matrix_shape '{weight_name}': {e}"))?;
        let raw = gguf
            .tensor_bytes(weight_name)
            .map_err(|e| anyhow::anyhow!("gguf bytes '{weight_name}': {e}"))?;
        let bias_vec = if let Some(bn) = bias_name {
            if gguf.tensors.contains_key(bn) {
                Some(read_gguf_f32_vec(gguf, bn)?)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(fmt) = override_fmt {
            let f32_w = dequant_gguf_matrix_f32(info.ggml_type, raw, out_dim, in_dim)?;
            return Self::from_f32(dev, out_dim, in_dim, &f32_w, bias_vec.as_deref(), fmt);
        }

        let bias_buf = bias_vec.as_deref().map(|b| dev.create_f32(b));
        match info.ggml_type {
            GgmlType::Q8_0 if in_dim.is_multiple_of(32) => {
                let wm = upload_q8_0_raw(dev, raw, out_dim, in_dim)?;
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(wm),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::Q8_0SoA,
                    convrot_group_size: None,
                })
            }
            GgmlType::Q4_K if in_dim.is_multiple_of(256) => {
                let (chunks, rem) = raw.as_chunks::<4>();
                let mut words = Vec::with_capacity(chunks.len() + usize::from(!rem.is_empty()));
                words.extend(chunks.iter().map(|c| u32::from_le_bytes(*c)));
                if !rem.is_empty() {
                    let mut b = [0u8; 4];
                    b[..rem.len()].copy_from_slice(rem);
                    words.push(u32::from_le_bytes(b));
                }
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::Q4KDirect {
                        raw_u32: dev.create_u32(&words),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::Q4KDirect,
                    convrot_group_size: None,
                })
            }
            GgmlType::BF16 if in_dim.is_multiple_of(2) => {
                let words: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::Bf16Packed {
                        buf: dev.create_u32(&words),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::Bf16Packed,
                    convrot_group_size: None,
                })
            }
            GgmlType::F16 if in_dim.is_multiple_of(2) => {
                let words: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::F16Packed {
                        buf: dev.create_u32(&words),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::F16Packed,
                    convrot_group_size: None,
                })
            }
            GgmlType::F32 => {
                let vals: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::F32 {
                        buf: dev.create_f32(&vals),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::F32,
                    convrot_group_size: None,
                })
            }
            other => {
                let f32_w = dequant_gguf_matrix_f32(other, raw, out_dim, in_dim)?;
                Self::from_f32(
                    dev,
                    out_dim,
                    in_dim,
                    &f32_w,
                    bias_vec.as_deref(),
                    GpuWeightFormat::F32,
                )
            }
        }
    }

    /// Load a 2D weight tensor directly from an opened safetensors file onto GPU,
    /// supporting `BF16`, `F16`, `F32`, `I8` + `weight_scale` (plain W8A8 & `comfy_quant`
    /// regular Hadamard `convrot`), and `F8_E4M3` + `weight_scale` (scaled OCP FP8 E4M3FN).
    #[allow(clippy::too_many_arguments)]
    pub fn from_safetensors_tensor(
        dev: &Device,
        file: &mut File,
        data_base: u64,
        tensors: &BTreeMap<String, StTensorMeta>,
        weight_name: &str,
        bias_name: Option<&str>,
        scale_name: Option<&str>,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let meta = tensors
            .get(weight_name)
            .with_context(|| format!("missing safetensors tensor '{weight_name}'"))?;
        ensure!(
            meta.shape.len() >= 2,
            "expected >=2D tensor for '{weight_name}', got shape {:?}",
            meta.shape
        );
        let out_dim = meta.shape[0];
        let in_dim: usize = meta.shape[1..].iter().product();
        let raw = read_st_raw_bytes(file, data_base, meta)?;
        let bias_vec = if let Some(bn) = bias_name {
            if tensors.contains_key(bn) {
                Some(read_st_f32(file, data_base, tensors, bn)?)
            } else {
                None
            }
        } else {
            None
        };

        let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        let comfy_meta = read_comfy_quant_meta(file, data_base, tensors, prefix)?;

        if meta.dtype == "I8" {
            let sname = scale_name
                .map(str::to_string)
                .unwrap_or_else(|| format!("{prefix}.weight_scale"));
            let scales = read_st_f32(file, data_base, tensors, &sname)?;
            let i8_w: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
            let convrot_g = comfy_meta.as_ref().and_then(|m| {
                if m.convrot {
                    Some(m.convrot_groupsize.unwrap_or(DEFAULT_CONVROT_GROUP_SIZE))
                } else {
                    None
                }
            });
            return Self::from_i8_per_row_with_convrot(
                dev,
                out_dim,
                in_dim,
                &i8_w,
                &scales,
                bias_vec.as_deref(),
                convrot_g,
            );
        }

        if meta.dtype == "F8_E4M3" {
            let sname = scale_name
                .map(str::to_string)
                .unwrap_or_else(|| format!("{prefix}.weight_scale"));
            let scales = if tensors.contains_key(&sname) {
                read_st_f32(file, data_base, tensors, &sname)?
            } else {
                vec![1.0f32]
            };
            return Self::from_fp8_e4m3(dev, out_dim, in_dim, &raw, &scales, bias_vec.as_deref());
        }

        if let Some(fmt) = override_fmt {
            let f32_w = decode_st_bytes_to_f32(&meta.dtype, &raw, weight_name)?;
            return Self::from_f32(dev, out_dim, in_dim, &f32_w, bias_vec.as_deref(), fmt);
        }

        let bias_buf = bias_vec.as_deref().map(|b| dev.create_f32(b));
        match meta.dtype.as_str() {
            "BF16" if in_dim.is_multiple_of(2) => {
                let words: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::Bf16Packed {
                        buf: dev.create_u32(&words),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::Bf16Packed,
                    convrot_group_size: None,
                })
            }
            "F16" if in_dim.is_multiple_of(2) => {
                let words: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::F16Packed {
                        buf: dev.create_u32(&words),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::F16Packed,
                    convrot_group_size: None,
                })
            }
            "F32" => {
                let vals: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    backing: GpuLinearBacking::Matrix(WeightMatrix::F32 {
                        buf: dev.create_f32(&vals),
                        rows: out_dim,
                        cols: in_dim,
                    }),
                    bias: bias_buf,
                    out_dim,
                    in_dim,
                    format: GpuWeightFormat::F32,
                    convrot_group_size: None,
                })
            }
            _ => {
                let f32_w = decode_st_bytes_to_f32(&meta.dtype, &raw, weight_name)?;
                Self::from_f32(
                    dev,
                    out_dim,
                    in_dim,
                    &f32_w,
                    bias_vec.as_deref(),
                    GpuWeightFormat::F32,
                )
            }
        }
    }
}
