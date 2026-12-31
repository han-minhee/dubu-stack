use std::collections::BTreeMap;
use std::fs::File;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use rayon::prelude::*;
use serde::Deserialize;

use crate::core::{f32_to_f16_bits, quantize_q8_0_row, repack_q8_0_bytes};
use crate::gguf::{GgmlType, GgufFile};
use crate::kernels::{Device, GpuBuffer, gemm};
use crate::models::diffusion::minimax_h3_ops::LinearLayer;
use crate::models::scratch::WeightMatrix;
use crate::quant::media::{
    DEFAULT_CONVROT_GROUP_SIZE, dequantize_fp8_e4m3_scaled, dequantize_w8a8_int8_convrot,
    quantize_fp8_e4m3_scaled, quantize_w8a8_int8_convrot, select_convrot_group_size,
};

use super::fp8_w8a8::{gemm_fp8_e4m3_gpu, gemm_w8a8_per_row_f32_gpu};
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::hiprtc as hiprtc_diffusion;
use super::io::{
    StTensorMeta, decode_st_bytes_to_f32, dequant_gguf_matrix_f32, read_gguf_f32_vec, read_st_f32,
    read_st_raw_bytes,
};
use super::kernels::{add_bias_rows, fused_swiglu_chunked, regular_hadamard_rows_gpu};

/// Weight storage format for GPU-resident diffusion linear layers.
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
}

/// Pre-allocated scratch buffers reused across all GEMMs in a diffusion forward step.
pub struct GpuGemmScratch {
    pub partial: GpuBuffer,
    pub x_q8_qs: GpuBuffer,
    pub x_q8_scales: GpuBuffer,
    /// Reusable buffer holding Hadamard-rotated activations for `W8A8Int8ConvRot` projections.
    pub rot_x: GpuBuffer,
}

impl GpuGemmScratch {
    /// Allocate reusable GEMM scratch for batches up to `max_batch` tokens and
    /// input/output widths up to `max_cols` / `max_rows`.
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
        }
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

#[derive(Debug, Deserialize)]
struct ComfyQuantMeta {
    #[serde(default)]
    format: String,
    #[serde(default)]
    convrot: bool,
    #[serde(default)]
    convrot_groupsize: Option<usize>,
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

    /// Execute `out = x * W^T + bias` on GPU (`x: [batch, in_dim]`, `out: [batch, out_dim]`).
    ///
    /// Automatically dispatches pure-`i32` `128×128×64` INT8 WMMA (`118 TOPS` on `gfx1151`)
    /// with single-pass fused regular Hadamard `convrot` + per-row INT8 quantization and fused
    /// bias epilogue for `W8A8Int8ConvRot` / `W8A8Int8`, native HIPRTC `128×128×64` FP8->FP16
    /// WMMA for `Fp8E4M3Scaled`, and portable CubeCL kernels everywhere else.
    pub fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) {
        if batch == 0 {
            return;
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if self.try_forward_hip_fast(dev, x, out, scratch, batch) {
            return;
        }
        if let Some(g) = self.convrot_group_size {
            let need = batch * self.in_dim;
            if scratch.rot_x.len >= need {
                regular_hadamard_rows_gpu(dev, x, &scratch.rot_x, batch, self.in_dim, g);
                self.forward_pre_rotated(dev, &scratch.rot_x, out, scratch, batch);
            } else {
                let tmp = dev.empty_f32(need);
                regular_hadamard_rows_gpu(dev, x, &tmp, batch, self.in_dim, g);
                self.forward_pre_rotated(dev, &tmp, out, scratch, batch);
            }
            return;
        }
        self.forward_pre_rotated(dev, x, out, scratch, batch);
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    fn try_forward_hip_fast(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) -> bool {
        if batch < 16 || self.out_dim < 16 || !self.in_dim.is_multiple_of(64) {
            return false;
        }
        match &self.backing {
            GpuLinearBacking::W8A8PerRowPacked {
                packed_u32,
                scales,
                rows,
                cols,
            } => {
                if scratch.x_q8_qs.len < batch * (*cols / 4) || scratch.x_q8_scales.len < batch {
                    return false;
                }
                let q_ok = match self.convrot_group_size {
                    Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                        g,
                    ),
                    None => hiprtc_diffusion::try_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                    ),
                };
                if !q_ok {
                    return false;
                }
                hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    packed_u32,
                    scales,
                    self.bias.as_ref(),
                    out,
                    batch,
                    *rows,
                    *cols,
                )
            }
            GpuLinearBacking::Fp8E4M3Packed {
                packed_u32,
                scales,
                per_row_scale,
                rows,
                cols,
            } => {
                if scratch.rot_x.len * 2 < batch * (*cols) {
                    return false;
                }
                if !hiprtc_diffusion::try_cvt_f32_to_f16(dev, x, &scratch.rot_x, batch * (*cols)) {
                    return false;
                }
                hiprtc_diffusion::try_gemm_fp8_e4m3_f16(
                    dev,
                    &scratch.rot_x,
                    packed_u32,
                    scales,
                    self.bias.as_ref(),
                    out,
                    batch,
                    *rows,
                    *cols,
                    *per_row_scale,
                )
            }
            GpuLinearBacking::Matrix(_) => false,
        }
    }

    /// Execute `out = x_in * W^T + bias` assuming `x_in` has already been Hadamard-rotated
    /// (when `convrot_group_size.is_some()`). Allows sibling projections (`q/k/v/gate` or
    /// `mlp_gate/mlp_up`) to share one GPU Hadamard rotation per block.
    pub fn forward_pre_rotated(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) {
        if batch == 0 {
            return;
        }
        match &self.backing {
            GpuLinearBacking::W8A8PerRowPacked {
                packed_u32,
                scales,
                rows,
                cols,
            } => {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                if batch >= 16
                    && *rows >= 16
                    && cols.is_multiple_of(64)
                    && scratch.x_q8_qs.len >= batch * (*cols / 4)
                    && scratch.x_q8_scales.len >= batch
                    && hiprtc_diffusion::try_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                    )
                    && hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        packed_u32,
                        scales,
                        self.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                    )
                {
                    return;
                }
                gemm_w8a8_per_row_f32_gpu(dev, packed_u32, scales, x, out, batch, *rows, *cols);
            }
            GpuLinearBacking::Fp8E4M3Packed {
                packed_u32,
                scales,
                per_row_scale,
                rows,
                cols,
            } => {
                gemm_fp8_e4m3_gpu(
                    dev,
                    packed_u32,
                    scales,
                    x,
                    out,
                    batch,
                    *rows,
                    *cols,
                    *per_row_scale,
                );
            }
            GpuLinearBacking::Matrix(weight) => {
                let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
                if batch > gemv_max
                    && let WeightMatrix::Q8_0SoA {
                        qs,
                        scales,
                        rows,
                        cols,
                        qs_row_stride_u32,
                        scales_per_row_u32,
                    } = weight
                {
                    let need_qs = batch * (*cols / 4);
                    let need_sc = batch * (*cols / 32);
                    let x_qs = if scratch.x_q8_qs.len >= need_qs {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    };
                    let x_sc = if scratch.x_q8_scales.len >= need_sc {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    };
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if let (Some(xq), Some(xs)) = (x_qs, x_sc)
                        && crate::kernels::hiprtc::try_gemm_q8_0_soa_i8_quantizing_into(
                            dev,
                            qs,
                            scales,
                            x,
                            xq,
                            xs,
                            out,
                            batch,
                            *rows,
                            *cols,
                            *qs_row_stride_u32,
                            *scales_per_row_u32,
                        )
                    {
                        if let Some(b) = &self.bias {
                            add_bias_rows(dev, out, b, batch, self.out_dim);
                        }
                        return;
                    }
                    gemm::gemm_q8_0_soa_with_scratch(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        Some(&scratch.partial),
                        x_qs,
                        x_sc,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                } else {
                    weight.linear(dev, x, out, &scratch.partial, batch);
                }
            }
        }

        if let Some(b) = &self.bias {
            add_bias_rows(dev, out, b, batch, self.out_dim);
        }
    }
}

/// Execute multiple sibling [`GpuLinear`] projections sharing the exact same input activation `x`.
///
/// On RDNA 3/3.5/4 HIP:
/// - When all targets are `W8A8PerRowPacked` with identical `convrot_group_size`, performs
///   single-pass fused Hadamard + per-row INT8 quantization **once** into
///   `(scratch.x_q8_qs, scratch.x_q8_scales)` and dispatches every target directly through
///   pure-`i32` `128×128×64` INT8 WMMA with fused bias epilogue.
/// - When all targets are `Fp8E4M3Packed`, converts `x -> f16` **once** into `scratch.rot_x`
///   and dispatches every target directly through native `128×128×64` FP8->FP16 WMMA.
pub fn forward_shared_input(
    dev: &Device,
    x: &GpuBuffer,
    targets: &[(&GpuLinear, &GpuBuffer)],
    scratch: &GpuGemmScratch,
    batch: usize,
) {
    if batch == 0 || targets.is_empty() {
        return;
    }
    let first = targets[0].0;
    let in_dim = first.in_dim;
    let shared_rot = first.convrot_group_size;
    let all_same_rot = targets
        .iter()
        .all(|(lin, _)| lin.in_dim == in_dim && lin.convrot_group_size == shared_rot);

    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 16 && in_dim.is_multiple_of(64) {
        let all_w8a8 = all_same_rot
            && scratch.x_q8_qs.len >= batch * (in_dim / 4)
            && scratch.x_q8_scales.len >= batch
            && targets.iter().all(|(lin, _)| {
                lin.out_dim >= 16
                    && matches!(lin.backing, GpuLinearBacking::W8A8PerRowPacked { .. })
            });
        if all_w8a8 {
            let q_ok = match shared_rot {
                Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                    in_dim,
                    g,
                ),
                None => hiprtc_diffusion::try_quant_per_row_i8(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                    in_dim,
                ),
            };
            if q_ok {
                let mut all_ok = true;
                for (idx, (lin, out)) in targets.iter().enumerate() {
                    let dispatched = if let GpuLinearBacking::W8A8PerRowPacked {
                        packed_u32,
                        scales,
                        rows,
                        cols,
                    } = &lin.backing
                    {
                        hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            packed_u32,
                            scales,
                            lin.bias.as_ref(),
                            out,
                            batch,
                            *rows,
                            *cols,
                        )
                    } else {
                        false
                    };
                    if !dispatched {
                        for (rem_lin, rem_out) in &targets[idx..] {
                            rem_lin.forward(dev, x, rem_out, scratch, batch);
                        }
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    return;
                }
            }
        }

        let all_fp8 = scratch.rot_x.len * 2 >= batch * in_dim
            && targets.iter().all(|(lin, _)| {
                lin.in_dim == in_dim
                    && lin.out_dim >= 16
                    && lin.convrot_group_size.is_none()
                    && matches!(lin.backing, GpuLinearBacking::Fp8E4M3Packed { .. })
            });
        if all_fp8 && hiprtc_diffusion::try_cvt_f32_to_f16(dev, x, &scratch.rot_x, batch * in_dim) {
            let mut all_ok = true;
            for (idx, (lin, out)) in targets.iter().enumerate() {
                let dispatched = if let GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32,
                    scales,
                    per_row_scale,
                    rows,
                    cols,
                } = &lin.backing
                {
                    hiprtc_diffusion::try_gemm_fp8_e4m3_f16(
                        dev,
                        &scratch.rot_x,
                        packed_u32,
                        scales,
                        lin.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                        *per_row_scale,
                    )
                } else {
                    false
                };
                if !dispatched {
                    for (rem_lin, rem_out) in &targets[idx..] {
                        rem_lin.forward(dev, x, rem_out, scratch, batch);
                    }
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }

        let all_q8_soa = all_same_rot
            && shared_rot.is_none()
            && batch >= 32
            && scratch.x_q8_qs.len >= batch * (in_dim / 4)
            && scratch.x_q8_scales.len >= batch * (in_dim / 32)
            && targets.iter().all(|(lin, _)| {
                lin.out_dim >= 16
                    && matches!(
                        lin.backing,
                        GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA { .. })
                    )
            });
        if all_q8_soa
            && crate::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                dev,
                x,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch * (in_dim / 32),
            )
        {
            let mut all_ok = true;
            for (idx, (lin, out)) in targets.iter().enumerate() {
                let dispatched = if let GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                }) = &lin.backing
                {
                    if crate::kernels::hiprtc::try_gemm_q8_0_soa_preq_i8(
                        dev,
                        qs,
                        scales,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    ) {
                        if let Some(b) = &lin.bias {
                            add_bias_rows(dev, out, b, batch, lin.out_dim);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !dispatched {
                    for (rem_lin, rem_out) in &targets[idx..] {
                        rem_lin.forward(dev, x, rem_out, scratch, batch);
                    }
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }
    }

    if all_same_rot
        && let Some(g) = shared_rot
        && scratch.rot_x.len >= batch * in_dim
    {
        regular_hadamard_rows_gpu(dev, x, &scratch.rot_x, batch, in_dim, g);
        for (lin, out) in targets {
            lin.forward_pre_rotated(dev, &scratch.rot_x, out, scratch, batch);
        }
        return;
    }

    for (lin, out) in targets {
        lin.forward(dev, x, out, scratch, batch);
    }
}

/// Execute `act_out = silu(gate(x)) * up(x)` using fused `128×64×64` pure-`i32` INT8 WMMA
/// (`W8A8PerRowPacked`) or fused `128×64×64` FP8->FP16 WMMA (`Fp8E4M3Packed`) on RDNA 3/3.5/4
/// HIP, eliminating intermediate `gate_buf`/`up_buf` VRAM writes and reads.
#[allow(clippy::too_many_arguments)]
pub fn forward_swiglu_pair(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuLinear,
    up: &GpuLinear,
    gate_buf: &GpuBuffer,
    up_buf: &GpuBuffer,
    act_out: &GpuBuffer,
    scratch: &GpuGemmScratch,
    batch: usize,
) {
    if batch == 0 {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if gate.in_dim == up.in_dim
        && gate.out_dim == up.out_dim
        && gate.convrot_group_size == up.convrot_group_size
        && batch >= 16
        && gate.out_dim >= 32
        && gate.in_dim.is_multiple_of(64)
    {
        match (&gate.backing, &up.backing) {
            (
                GpuLinearBacking::W8A8PerRowPacked {
                    packed_u32: g_w,
                    scales: g_sc,
                    rows,
                    cols,
                },
                GpuLinearBacking::W8A8PerRowPacked {
                    packed_u32: u_w,
                    scales: u_sc,
                    ..
                },
            ) if scratch.x_q8_qs.len >= batch * (*cols / 4) && scratch.x_q8_scales.len >= batch => {
                let q_ok = match gate.convrot_group_size {
                    Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                        g,
                    ),
                    None => hiprtc_diffusion::try_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                    ),
                };
                if q_ok
                    && hiprtc_diffusion::try_gemm_w8a8_per_row_gate_up_swiglu_i8(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        g_w,
                        g_sc,
                        gate.bias.as_ref(),
                        u_w,
                        u_sc,
                        up.bias.as_ref(),
                        act_out,
                        batch,
                        *rows,
                        *cols,
                    )
                {
                    return;
                }
            }
            (
                GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32: g_w,
                    scales: g_sc,
                    per_row_scale: g_pr,
                    rows,
                    cols,
                },
                GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32: u_w,
                    scales: u_sc,
                    per_row_scale: u_pr,
                    ..
                },
            ) if g_pr == u_pr
                && gate.convrot_group_size.is_none()
                && scratch.rot_x.len * 2 >= batch * (*cols) =>
            {
                if hiprtc_diffusion::try_cvt_f32_to_f16(dev, x, &scratch.rot_x, batch * (*cols))
                    && hiprtc_diffusion::try_gemm_fp8_e4m3_gate_up_swiglu_f16(
                        dev,
                        &scratch.rot_x,
                        g_w,
                        g_sc,
                        gate.bias.as_ref(),
                        u_w,
                        u_sc,
                        up.bias.as_ref(),
                        act_out,
                        batch,
                        *rows,
                        *cols,
                        *g_pr,
                    )
                {
                    return;
                }
            }
            (
                GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs: g_qs,
                    scales: g_scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                }),
                GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs: u_qs,
                    scales: u_scales,
                    qs_row_stride_u32: u_stride,
                    scales_per_row_u32: u_sc_stride,
                    ..
                }),
            ) if gate.bias.is_none()
                && up.bias.is_none()
                && gate.convrot_group_size.is_none()
                && batch >= 32
                && qs_row_stride_u32 == u_stride
                && scales_per_row_u32 == u_sc_stride
                && scratch.x_q8_qs.len >= batch * (*cols / 4)
                && scratch.x_q8_scales.len >= batch * (*cols / 32) =>
            {
                if crate::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch * (*cols / 32),
                ) && crate::kernels::hiprtc::try_gemm_q8_0_soa_gate_up_act_preq_i8(
                    dev,
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    act_out,
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    0,
                ) {
                    return;
                }
            }
            _ => {}
        }
    }

    forward_shared_input(dev, x, &[(gate, gate_buf), (up, up_buf)], scratch, batch);
    fused_swiglu_chunked(dev, gate_buf, up_buf, act_out, batch * gate.out_dim);
}

fn read_comfy_quant_meta(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    prefix: &str,
) -> Result<Option<ComfyQuantMeta>> {
    let key = format!("{prefix}.comfy_quant");
    let Some(meta) = tensors.get(&key) else {
        return Ok(None);
    };
    let raw = read_st_raw_bytes(file, data_base, meta)?;
    let parsed: ComfyQuantMeta = serde_json::from_slice(&raw)
        .with_context(|| format!("parse comfy_quant JSON for '{key}'"))?;
    let _ = &parsed.format;
    Ok(Some(parsed))
}

fn upload_fp8_e4m3_packed(
    dev: &Device,
    rows: usize,
    cols: usize,
    fp8_bytes: &[u8],
    scales: &[f32],
) -> Result<GpuLinearBacking> {
    ensure!(
        cols.is_multiple_of(4),
        "Fp8E4M3Packed requires cols % 4 == 0, got {cols}"
    );
    ensure!(
        fp8_bytes.len() == rows * cols,
        "FP8 byte len ({}) != {rows}*{cols}",
        fp8_bytes.len()
    );
    let per_row_scale = scales.len() == rows && rows > 1;
    // Sanitize OCP FP8 E4M3FN NaN encodings (`0x7F` / `0xFF`) to `0x00` once at upload time
    // so GPU decode kernels can use branchless 2-op/byte bit-shift scaling (`sc * 256.0`) with
    // bit-exact parity across all 256 byte values.
    let packed_u32 = if fp8_bytes.iter().any(|&b| (b & 0x7F) == 0x7F) {
        let sanitized: Vec<u8> = fp8_bytes
            .iter()
            .map(|&b| if (b & 0x7F) == 0x7F { 0u8 } else { b })
            .collect();
        dev.create_u32_from_vec_u8(sanitized)
    } else {
        dev.create_u32_from_bytes(fp8_bytes)
    };
    let scales_buf = dev.create_f32(scales);
    Ok(GpuLinearBacking::Fp8E4M3Packed {
        packed_u32,
        scales: scales_buf,
        per_row_scale,
        rows,
        cols,
    })
}

fn upload_w8a8_per_row_packed(
    dev: &Device,
    rows: usize,
    cols: usize,
    i8_weights: &[i8],
    row_scales: &[f32],
) -> Result<GpuLinearBacking> {
    ensure!(
        cols.is_multiple_of(4),
        "W8A8PerRowPacked requires cols % 4 == 0, got {cols}"
    );
    ensure!(
        i8_weights.len() == rows * cols,
        "I8 weight len ({}) != {rows}*{cols}",
        i8_weights.len()
    );
    ensure!(
        row_scales.len() == rows,
        "I8 row_scales len ({}) != {rows}",
        row_scales.len()
    );
    let raw_bytes: Vec<u8> = i8_weights.iter().map(|&v| v as u8).collect();
    let packed_u32 = dev.create_u32_from_vec_u8(raw_bytes);
    let scales = dev.create_f32(row_scales);
    Ok(GpuLinearBacking::W8A8PerRowPacked {
        packed_u32,
        scales,
        rows,
        cols,
    })
}

fn upload_q8_0_raw(dev: &Device, raw: &[u8], rows: usize, cols: usize) -> Result<WeightMatrix> {
    let rep = repack_q8_0_bytes(raw, rows, cols, true)
        .map_err(|e| anyhow::anyhow!("repack_q8_0_bytes({rows}x{cols}): {e}"))?;
    Ok(WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        rows,
        cols,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}
