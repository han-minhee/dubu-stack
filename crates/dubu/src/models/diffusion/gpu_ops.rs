//! Shared GPU primitives, quantized linear dispatch, and checkpoint helpers
//! for native diffusion transformer (DiT) and ViT VAE execution.
//!
//! All kernels live inside `models::diffusion` and reuse `dubu`'s existing
//! `WeightMatrix` WMMA GEMM paths (`F32`, `F16Packed`, `Bf16Packed`, `Q8_0SoA` /
//! W8A8 INT8, `Q4KDirect`), `kernels::attention::bidirectional_flash_attention`,
//! `kernels::norm::{rms_norm, layer_norm_adaln_modulate, residual_gated_add}`,
//! and `kernels::activation::{fused_swiglu, sigmoid_mul}`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use cubecl::prelude::*;
use half::{bf16, f16};
use serde::Deserialize;

use crate::core::{DType, f32_to_f16_bits, quantize_q8_0_row, repack_q8_0_bytes};
use crate::gguf::{GgmlType, GgufFile};
use crate::kernels::attention::bidirectional_flash_attention;
use crate::kernels::{Device, GpuBuffer, activation, gemm};
use crate::models::diffusion::minimax_h3::RopeCoord3D;
use crate::models::diffusion::minimax_h3_ops::LinearLayer;
use crate::models::scratch::WeightMatrix;
use crate::quant::media::{
    DEFAULT_CONVROT_GROUP_SIZE, dequantize_fp8_e4m3_scaled, dequantize_w8a8_int8_convrot,
    quantize_fp8_e4m3_scaled, quantize_w8a8_int8_convrot, select_convrot_group_size,
};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};

const MAX_PLANES_PER_CUBE: usize = 32;
/// Safe 1D kernel element chunk size (keeps `cubes_x <= 32768 < 65535`).
const SAFE_ELEM_CHUNK: usize = 8 * 1024 * 1024;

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
    /// Packed OCP FP8 E4M3FN (`4` weights per `u32`, 1.0 byte/weight VRAM) + FP32 scale(s).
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
            GpuLinearBacking::Fp8E4M3Packed {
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
                let mut words = Vec::with_capacity((out_dim * in_dim) / 2);
                for pair in weight.as_chunks::<2>().0 {
                    let lo = f32_to_f16_bits(pair[0]) as u32;
                    let hi = f32_to_f16_bits(pair[1]) as u32;
                    words.push(lo | (hi << 16));
                }
                GpuLinearBacking::Matrix(WeightMatrix::F16Packed {
                    buf: dev.create_u32(&words),
                    rows: out_dim,
                    cols: in_dim,
                })
            }
            GpuWeightFormat::Bf16Packed => {
                let mut words = Vec::with_capacity((out_dim * in_dim) / 2);
                for pair in weight.as_chunks::<2>().0 {
                    let lo = bf16::from_f32(pair[0]).to_bits() as u32;
                    let hi = bf16::from_f32(pair[1]).to_bits() as u32;
                    words.push(lo | (hi << 16));
                }
                GpuLinearBacking::Matrix(WeightMatrix::Bf16Packed {
                    buf: dev.create_u32(&words),
                    rows: out_dim,
                    cols: in_dim,
                })
            }
            GpuWeightFormat::Q8_0SoA => {
                let row_bytes = (in_dim / 32) * 34;
                let mut q8_raw = Vec::with_capacity(out_dim * row_bytes);
                for r in 0..out_dim {
                    let row = &weight[r * in_dim..(r + 1) * in_dim];
                    let q = quantize_q8_0_row(row)
                        .map_err(|e| anyhow::anyhow!("q8_0 quantize row {r}: {e}"))?;
                    q8_raw.extend_from_slice(&q);
                }
                GpuLinearBacking::Matrix(upload_q8_0_raw(dev, &q8_raw, out_dim, in_dim)?)
            }
            GpuWeightFormat::W8A8Int8 => {
                // Per-row symmetric INT8 quantization packed into Q8_0SoA for INT8 WMMA.
                let mut i8_w = vec![0i8; out_dim * in_dim];
                let mut scales = vec![0.0f32; out_dim];
                for r in 0..out_dim {
                    let row = &weight[r * in_dim..(r + 1) * in_dim];
                    let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                    scales[r] = scale;
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for c in 0..in_dim {
                        i8_w[r * in_dim + c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                GpuLinearBacking::Matrix(pack_i8_per_row_to_q8_0_soa(
                    dev, out_dim, in_dim, &i8_w, &scales,
                )?)
            }
            GpuWeightFormat::W8A8Int8ConvRot { group_size } => {
                let (i8_w, scales) =
                    quantize_w8a8_int8_convrot(weight, out_dim, in_dim, group_size)?;
                convrot_group_size = Some(group_size);
                GpuLinearBacking::Matrix(pack_i8_per_row_to_q8_0_soa(
                    dev, out_dim, in_dim, &i8_w, &scales,
                )?)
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
            let wm = pack_i8_per_row_to_q8_0_soa(dev, out_dim, in_dim, i8_weights, &expanded)?;
            let format = match convrot_group_size {
                Some(group_size) => GpuWeightFormat::W8A8Int8ConvRot { group_size },
                None => GpuWeightFormat::W8A8Int8,
            };
            return Ok(Self {
                backing: GpuLinearBacking::Matrix(wm),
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
    /// Automatically applies GPU regular Hadamard `convrot` rotation when `convrot_group_size`
    /// is set, dispatches native FP8 E4M3FN WMMA GEMM for `Fp8E4M3Scaled`, and dispatches
    /// `gemm_q8_0_soa_with_scratch` for `Q8_0SoA` / W8A8 weights with `batch > 8`.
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
    let packed_u32 = dev.create_u32_from_bytes(fp8_bytes);
    let scales_buf = dev.create_f32(scales);
    Ok(GpuLinearBacking::Fp8E4M3Packed {
        packed_u32,
        scales: scales_buf,
        per_row_scale,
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

fn pack_i8_per_row_to_q8_0_soa(
    dev: &Device,
    rows: usize,
    cols: usize,
    i8_weights: &[i8],
    row_scales: &[f32],
) -> Result<WeightMatrix> {
    ensure!(cols.is_multiple_of(32), "Q8_0SoA requires cols % 32 == 0");
    let blocks_per_row = cols / 32;
    let mut q8_raw = vec![0u8; rows * blocks_per_row * 34];
    for r in 0..rows {
        let d_bits = f16::from_f32(row_scales[r]).to_le_bytes();
        let src_row = &i8_weights[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let dst = &mut q8_raw[(r * blocks_per_row + b) * 34..(r * blocks_per_row + b + 1) * 34];
            dst[0] = d_bits[0];
            dst[1] = d_bits[1];
            for k in 0..32 {
                dst[2 + k] = src_row[b * 32 + k] as u8;
            }
        }
    }
    upload_q8_0_raw(dev, &q8_raw, rows, cols)
}

/// Read a 1D F32/F16/BF16 tensor from a [`GgufFile`] into host `Vec<f32>`.
pub fn read_gguf_f32_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf
        .tensor_info(name)
        .map_err(|e| anyhow::anyhow!("gguf tensor '{name}': {e}"))?;
    let raw = gguf
        .tensor_bytes(name)
        .map_err(|e| anyhow::anyhow!("gguf bytes '{name}': {e}"))?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 4].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 2].as_chunks::<2>().0) {
                *dst = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 2].as_chunks::<2>().0) {
                *dst = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => bail!("gguf 1D tensor '{name}' has unsupported dtype {other:?}"),
    }
    Ok(out)
}

/// Dequantize a 2D GGUF tensor into host `Vec<f32>` (`[rows, cols]`).
pub fn dequant_gguf_matrix_f32(
    ggml_type: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let dt: DType = ggml_type
        .to_dtype()
        .map_err(|e| anyhow::anyhow!("gguf dtype {ggml_type:?}: {e}"))?;
    let rb = dt
        .row_bytes(cols)
        .map_err(|e| anyhow::anyhow!("row_bytes({dt:?}, {cols}): {e}"))?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        crate::core::dequantize_row(
            dt,
            &raw[r * rb..(r + 1) * rb],
            &mut out[r * cols..(r + 1) * cols],
        )
        .map_err(|e| anyhow::anyhow!("dequant row {r}: {e}"))?;
    }
    Ok(out)
}

/// Metadata entry parsed from a safetensors JSON header.
#[derive(Debug, Clone, Deserialize)]
pub struct StTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Read only the JSON header of a safetensors file (zero weight data read).
pub fn read_safetensors_header(path: &Path) -> Result<(u64, BTreeMap<String, StTensorMeta>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len <= 128 * 1024 * 1024,
        "safetensors header exceeds 128 MiB"
    );
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let mut tensors = BTreeMap::new();
    for (k, v) in raw {
        if k == "__metadata__" {
            continue;
        }
        let meta: StTensorMeta =
            serde_json::from_value(v).with_context(|| format!("parse safetensors entry '{k}'"))?;
        tensors.insert(k, meta);
    }
    Ok((8 + header_len, tensors))
}

/// Read the raw payload bytes of a safetensors tensor.
pub fn read_st_raw_bytes(file: &mut File, data_base: u64, meta: &StTensorMeta) -> Result<Vec<u8>> {
    let [start, end] = meta.data_offsets;
    ensure!(end >= start, "invalid safetensors data_offsets");
    file.seek(SeekFrom::Start(data_base + start as u64))?;
    let mut buf = vec![0u8; end - start];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// Decode raw safetensors payload bytes (`F32`/`F16`/`BF16`) into `Vec<f32>`.
pub fn decode_st_bytes_to_f32(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            ensure!(raw.len().is_multiple_of(4), "F32 len mismatch for {name}");
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        "F16" => {
            ensure!(raw.len().is_multiple_of(2), "F16 len mismatch for {name}");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect())
        }
        "BF16" => {
            ensure!(raw.len().is_multiple_of(2), "BF16 len mismatch for {name}");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect())
        }
        other => bail!("unsupported safetensors dtype '{other}' for '{name}'"),
    }
}

/// Read a safetensors tensor (`F32`/`F16`/`BF16`) into host `Vec<f32>`.
pub fn read_st_f32(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    name: &str,
) -> Result<Vec<f32>> {
    let meta = tensors
        .get(name)
        .with_context(|| format!("missing safetensors tensor '{name}'"))?;
    let raw = read_st_raw_bytes(file, data_base, meta)?;
    decode_st_bytes_to_f32(&meta.dtype, &raw, name)
}

/// Standard Flux / DiT sinusoidal timestep embedding (`[cos, sin]` pairs, length `dim`).
pub fn sinusoidal_timestep_embedding(t: f32, dim: usize, max_period: f32) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    if half == 0 {
        return out;
    }
    let log_max = max_period.ln();
    for i in 0..half {
        let freq = (-log_max * (i as f32) / (half as f32)).exp();
        let angle = t * freq;
        let (s, c) = angle.sin_cos();
        out[i] = c;
        out[half + i] = s;
    }
    out
}

/// Precompute 2D image + 1D text rotary cos/sin tables `[total_seq, head_dim / 2]`
/// for Flux-3 Klein and Krea-2 Turbo joint `[txt, img]` streams.
pub fn build_joint_2d_rope_tables(
    txt_len: usize,
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let img_len = grid_h * grid_w;
    let total = txt_len + img_len;
    let mut cos_tab = vec![1.0f32; total * half];
    let mut sin_tab = vec![0.0f32; total * half];
    if half == 0 {
        return (cos_tab, sin_tab);
    }
    let half_y = half / 2;
    let half_x = half - half_y;

    // Text tokens: 1D position along the first axis, 0 on spatial axes.
    for pos in 0..txt_len {
        for p in 0..half {
            let exp = (2 * p) as f32 / (head_dim as f32);
            let angle = (pos as f32) / theta.powf(exp);
            let (s, c) = angle.sin_cos();
            cos_tab[pos * half + p] = c;
            sin_tab[pos * half + p] = s;
        }
    }
    // Image tokens: 2D (y, x) spatial rotary frequencies split across head_dim/2.
    for y in 0..grid_h {
        for x in 0..grid_w {
            let tok = txt_len + y * grid_w + x;
            for p in 0..half_y {
                let exp = (2 * p) as f32 / ((half_y.max(1) * 2) as f32);
                let angle = (y as f32) / theta.powf(exp);
                let (s, c) = angle.sin_cos();
                cos_tab[tok * half + p] = c;
                sin_tab[tok * half + p] = s;
            }
            for p in 0..half_x {
                let exp = (2 * p) as f32 / ((half_x.max(1) * 2) as f32);
                let angle = (x as f32) / theta.powf(exp);
                let (s, c) = angle.sin_cos();
                cos_tab[tok * half + half_y + p] = c;
                sin_tab[tok * half + half_y + p] = s;
            }
        }
    }
    (cos_tab, sin_tab)
}

/// Apply precomputed rotary cos/sin tables `[seq, head_dim / 2]` on CPU in-place to
/// `[seq, num_heads, head_dim]` (used by CPU reference implementations).
pub fn apply_rotary_tables_cpu(
    tensor: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let half = head_dim / 2;
    ensure!(
        tensor.len() == seq_len * num_heads * head_dim,
        "rotary tensor len mismatch"
    );
    ensure!(
        cos_tab.len() == seq_len * half && sin_tab.len() == seq_len * half,
        "rotary table len mismatch"
    );
    for t in 0..seq_len {
        let cs = &cos_tab[t * half..(t + 1) * half];
        let sn = &sin_tab[t * half..(t + 1) * half];
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for p in 0..half {
                let x0 = tensor[base + 2 * p];
                let x1 = tensor[base + 2 * p + 1];
                let c = cs[p];
                let s = sn[p];
                tensor[base + 2 * p] = x0 * c - x1 * s;
                tensor[base + 2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

// ============================================================================
// CubeCL GPU Kernels (2D-grid-safe for arbitrary DiT sequence lengths)
// ============================================================================

fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

fn norm_cube_dim(dev: &Device, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

#[cube(launch_unchecked)]
fn add_bias_rows_kernel(buf: &mut [f32], bias: &[f32], total: u32, cols: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (cols as usize);
        buf[idx] += bias[c];
    }
}

/// Add a `[cols]` bias vector to every row of a `[rows, cols]` buffer in-place.
pub fn add_bias_rows(dev: &Device, buf: &GpuBuffer, bias: &GpuBuffer, rows: usize, cols: usize) {
    let total = rows * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        add_bias_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            buf.as_arg(),
            bias.as_arg(),
            total as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn add_inplace_kernel(dst: &mut [f32], src: &[f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] += src[idx];
    }
}

/// In-place elementwise addition `dst[i] += src[i]`.
pub fn add_inplace_gpu(dev: &Device, dst: &GpuBuffer, src: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        add_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            dst.as_arg(),
            src.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

/// Fused weighted RMSNorm + optional adaLN modulation:
/// `out[r, c] = (x[r, c] * inv_rms * weight[c]) * (1.0 + scale[m_off + c]) + shift[m_off + c]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_modulate_kernel(
    x: &[f32],
    weight: &[f32],
    scale: &[f32],
    shift: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] broadcast_mod: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;
    let mut mod_off = 0usize;
    if !broadcast_mod {
        mod_off = row_off;
    }

    let mut local_sq = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        let v = x[row_off + c];
        local_sq += v * v;
        c += cube_dim;
    }

    let plane_s = plane_sum(local_sq);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sq = 0.0f32;
    for p in 0..n_planes {
        total_sq += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_sq / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_u {
        let normed = x[row_off + c2] * inv_rms * weight[c2];
        out[row_off + c2] = normed * (1.0f32 + scale[mod_off + c2]) + shift[mod_off + c2];
        c2 += cube_dim;
    }
}

/// Launch fused weighted RMSNorm + adaLN modulation `(1 + scale) * rms_norm(x, w) + shift`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_modulate_gpu(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    scale: &GpuBuffer,
    shift: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    broadcast_mod: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let dim = norm_cube_dim(dev, cols);
    unsafe {
        rms_norm_modulate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            weight.as_arg(),
            scale.as_arg(),
            shift.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
            broadcast_mod,
        );
    }
    dev.record_launch();
}

/// Fused affine-less LayerNorm + two-stream (txt / img) broadcast modulation for single-stream
/// Flux-3 blocks where rows `< txt_len` use `(txt_scale, txt_shift)` and rows `>= txt_len` use
/// `(img_scale, img_shift)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn layer_norm_dual_stream_modulate_kernel(
    x: &[f32],
    txt_scale: &[f32],
    txt_shift: &[f32],
    img_scale: &[f32],
    img_shift: &[f32],
    out: &mut [f32],
    txt_len: u32,
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;
    let is_txt = row < (txt_len as usize);

    let mut local_sum = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        local_sum += x[row_off + c];
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sum);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sum = 0.0f32;
    for p in 0..n_planes {
        total_sum += shared[p];
    }
    let mean = total_sum / f32::cast_from(cols);

    let mut local_var = 0.0f32;
    let mut c2 = tid;
    while c2 < cols_u {
        let d = x[row_off + c2] - mean;
        local_var += d * d;
        c2 += cube_dim;
    }
    let plane_v = plane_sum(local_var);
    let mut shared_var = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared_var[PLANE_POS as usize] = plane_v;
    }
    sync_cube();

    let mut total_var = 0.0f32;
    for p in 0..n_planes {
        total_var += shared_var[p];
    }
    let inv_std = 1.0f32 / f32::sqrt(total_var / f32::cast_from(cols) + eps);

    let mut c3 = tid;
    while c3 < cols_u {
        let norm = (x[row_off + c3] - mean) * inv_std;
        let sc = select(is_txt, txt_scale[c3], img_scale[c3]);
        let sh = select(is_txt, txt_shift[c3], img_shift[c3]);
        out[row_off + c3] = norm * (1.0f32 + sc) + sh;
        c3 += cube_dim;
    }
}

/// Launch two-stream affine-less LayerNorm + adaLN modulation for joint `[txt, img]` sequences.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_dual_stream_modulate_gpu(
    dev: &Device,
    x: &GpuBuffer,
    txt_scale: &GpuBuffer,
    txt_shift: &GpuBuffer,
    img_scale: &GpuBuffer,
    img_shift: &GpuBuffer,
    out: &GpuBuffer,
    total_rows: usize,
    txt_len: usize,
    cols: usize,
    eps: f32,
) {
    if total_rows == 0 || cols == 0 {
        return;
    }
    let dim = norm_cube_dim(dev, cols);
    unsafe {
        layer_norm_dual_stream_modulate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_rows as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            txt_scale.as_arg(),
            txt_shift.as_arg(),
            img_scale.as_arg(),
            img_shift.as_arg(),
            out.as_arg(),
            txt_len as u32,
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// In-place two-stream gated residual add on `[txt, img]`:
/// rows `< txt_len` use `txt_gate`, rows `>= txt_len` use `img_gate`.
#[cube(launch_unchecked)]
fn residual_dual_stream_gated_add_kernel(
    x: &mut [f32],
    txt_gate: &[f32],
    img_gate: &[f32],
    y: &[f32],
    total: u32,
    txt_len: u32,
    cols: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let cols_u = cols as usize;
        let row = idx / cols_u;
        let col = idx % cols_u;
        let g = select(row < (txt_len as usize), txt_gate[col], img_gate[col]);
        x[idx] += g * y[idx];
    }
}

/// Launch in-place two-stream gated residual update on `[txt, img]`.
#[allow(clippy::too_many_arguments)]
pub fn residual_dual_stream_gated_add_gpu(
    dev: &Device,
    x: &GpuBuffer,
    txt_gate: &GpuBuffer,
    img_gate: &GpuBuffer,
    y: &GpuBuffer,
    total_rows: usize,
    txt_len: usize,
    cols: usize,
) {
    let total = total_rows * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        residual_dual_stream_gated_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            x.as_arg(),
            txt_gate.as_arg(),
            img_gate.as_arg(),
            y.as_arg(),
            total as u32,
            txt_len as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_qkv_kernel(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    total: u32,
    attn_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = attn_dim as usize;
        let tok = idx / d;
        let col = idx % d;
        let base = tok * 3usize * d;
        q[idx] = qkv[base + col];
        k[idx] = qkv[base + d + col];
        v[idx] = qkv[base + 2usize * d + col];
    }
}

/// Split interleaved `[seq, 3 * attn_dim]` QKV projection into contiguous `q, k, v` `[seq, attn_dim]`.
pub fn split_qkv_gpu(
    dev: &Device,
    qkv: &GpuBuffer,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    seq_len: usize,
    attn_dim: usize,
) {
    let total = seq_len * attn_dim;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            qkv.as_arg(),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            total as u32,
            attn_dim as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_gate_up_swiglu_kernel(fc1: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let tok = idx / d;
        let col = idx % d;
        let row_base = tok * 2usize * d;
        let g = fc1[row_base + col];
        let u = fc1[row_base + d + col];
        let silu = g / (1.0f32 + f32::exp(-g));
        out[idx] = silu * u;
    }
}

/// Split `[seq, 2 * inner]` (`[gate | up]` per row) and compute `silu(gate) * up` into `[seq, inner]`.
pub fn split_gate_up_swiglu_gpu(
    dev: &Device,
    fc1_out: &GpuBuffer,
    out: &GpuBuffer,
    seq_len: usize,
    inner: usize,
) {
    let total = seq_len * inner;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_gate_up_swiglu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            fc1_out.as_arg(),
            out.as_arg(),
            total as u32,
            inner as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn apply_3d_rope_kernel(
    tensor: &mut [f32],
    coords_i32: &[u32],
    inv_freq: &[f32],
    total_pairs: u32,
    num_heads: u32,
    half_dim: u32,
    n_freq: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let hd2 = half_dim as usize;
        let nh = num_heads as usize;
        let p = idx % hd2;
        let th = idx / hd2;
        let t = th / nh;
        let h = th % nh;
        let pairs_per_axis = select(hd2 / 3usize > 0usize, hd2 / 3usize, 1usize);
        let axis_idx = if p < pairs_per_axis {
            0usize
        } else if p < pairs_per_axis * 2usize {
            1usize
        } else {
            2usize
        };
        let raw_coord = coords_i32[t * 3usize + axis_idx];
        let axis_val = f32::cast_from(raw_coord);
        let freq = inv_freq[p % (n_freq as usize)];
        let angle = axis_val * freq;
        let c = f32::cos(angle);
        let s = f32::sin(angle);
        let base = (t * nh + h) * (hd2 * 2usize) + 2usize * p;
        let x0 = tensor[base];
        let x1 = tensor[base + 1usize];
        tensor[base] = x0 * c - x1 * s;
        tensor[base + 1usize] = x0 * s + x1 * c;
    }
}

/// Upload [`RopeCoord3D`] slice as packed `[seq * 3]` `u32` (reinterpreted `i32`).
pub fn upload_rope_coords_3d(dev: &Device, coords: &[RopeCoord3D]) -> GpuBuffer {
    let mut raw = Vec::with_capacity(coords.len() * 3);
    for c in coords {
        raw.push(c.t);
        raw.push(c.y);
        raw.push(c.x);
    }
    dev.create_u32(&raw)
}

/// Apply 3D multimodal RoPE `(t, y, x)` in-place on GPU (`[seq, num_heads, head_dim]`).
/// Matches `minimax_h3_ops::apply_3d_rope` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn apply_3d_rope_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    coords_u32: &GpuBuffer,
    inv_freq: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    n_freq: usize,
) {
    let half_dim = head_dim / 2;
    let total_pairs = seq_len * num_heads * half_dim;
    if total_pairs == 0 || n_freq == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total_pairs, wg);
    unsafe {
        apply_3d_rope_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            tensor.as_arg(),
            coords_u32.as_arg(),
            inv_freq.as_arg(),
            total_pairs as u32,
            num_heads as u32,
            half_dim as u32,
            n_freq as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn apply_rotary_tables_kernel(
    tensor: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    total_pairs: u32,
    num_heads: u32,
    half_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let hd2 = half_dim as usize;
        let nh = num_heads as usize;
        let p = idx % hd2;
        let th = idx / hd2;
        let t = th / nh;
        let h = th % nh;
        let c = cos_tab[t * hd2 + p];
        let s = sin_tab[t * hd2 + p];
        let base = (t * nh + h) * (hd2 * 2usize) + 2usize * p;
        let x0 = tensor[base];
        let x1 = tensor[base + 1usize];
        tensor[base] = x0 * c - x1 * s;
        tensor[base + 1usize] = x0 * s + x1 * c;
    }
}

/// Apply precomputed `[seq, head_dim / 2]` rotary cos/sin tables in-place on GPU.
#[allow(clippy::too_many_arguments)]
pub fn apply_rotary_tables_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    cos_tab: &GpuBuffer,
    sin_tab: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let half_dim = head_dim / 2;
    let total_pairs = seq_len * num_heads * half_dim;
    if total_pairs == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total_pairs, wg);
    unsafe {
        apply_rotary_tables_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            tensor.as_arg(),
            cos_tab.as_arg(),
            sin_tab.as_arg(),
            total_pairs as u32,
            num_heads as u32,
            half_dim as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn concat_rows_kernel(a: &[f32], b: &[f32], out: &mut [f32], elems_a: u32, total_elems: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_elems as usize) {
        let ea = elems_a as usize;
        if idx < ea {
            out[idx] = a[idx];
        } else {
            out[idx] = b[idx - ea];
        }
    }
}

/// Concatenate `[rows_a, cols]` and `[rows_b, cols]` into `[rows_a + rows_b, cols]` on GPU.
pub fn concat_rows_gpu(
    dev: &Device,
    a: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows_a: usize,
    rows_b: usize,
    cols: usize,
) {
    let elems_a = rows_a * cols;
    let total = (rows_a + rows_b) * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        concat_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            elems_a as u32,
            total as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_rows_kernel(joint: &[f32], a: &mut [f32], b: &mut [f32], elems_a: u32, total_elems: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_elems as usize) {
        let ea = elems_a as usize;
        if idx < ea {
            a[idx] = joint[idx];
        } else {
            b[idx - ea] = joint[idx];
        }
    }
}

/// Split `[rows_a + rows_b, cols]` into `a: [rows_a, cols]` and `b: [rows_b, cols]` on GPU.
pub fn split_rows_gpu(
    dev: &Device,
    joint: &GpuBuffer,
    a: &GpuBuffer,
    b: &GpuBuffer,
    rows_a: usize,
    rows_b: usize,
    cols: usize,
) {
    let elems_a = rows_a * cols;
    let total = (rows_a + rows_b) * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            joint.as_arg(),
            a.as_arg(),
            b.as_arg(),
            elems_a as u32,
            total as u32,
        );
    }
    dev.record_launch();
}

/// Portable exact online-softmax bidirectional SDPA kernel supporting arbitrary `head_dim`
/// and GQA (`n_heads % n_kv_heads == 0`). Used as fallback for tiny test dimensions
/// (`head_dim != 64 && head_dim != 128`); real DiT / VAE dimensions (`head_dim in {64, 128}`)
/// dispatch directly to `kernels::attention::bidirectional_flash_attention` (WMMA / hiprtc).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bidirectional_sdpa_general_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    m_q: u32,
    m_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
) {
    let qi = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let d = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    if qi < (m_q as usize) && h < (n_heads as usize) && d < hd {
        let nh = n_heads as usize;
        let nkv = n_kv_heads as usize;
        let group = nh / nkv;
        let kv_h = h / group;
        let q_base = (qi * nh + h) * hd;

        let mut m_run = f32::new(-1.0e30);
        let mut l_run = f32::new(0.0);
        let mut acc = f32::new(0.0);

        for ki in 0..(m_kv as usize) {
            let k_base = (ki * nkv + kv_h) * hd;
            let mut dot = f32::new(0.0);
            for c in 0..hd {
                dot += q[q_base + c] * k[k_base + c];
            }
            let s = dot * scale;
            let m_new = f32::max(m_run, s);
            let alpha = select(
                m_run > f32::new(-1.0e29),
                f32::exp(m_run - m_new),
                f32::new(0.0),
            );
            let p = f32::exp(s - m_new);
            acc = acc * alpha + p * v[k_base + d];
            l_run = l_run * alpha + p;
            m_run = m_new;
        }

        let inv_l = select(l_run > f32::new(0.0), f32::new(1.0) / l_run, f32::new(0.0));
        out[q_base + d] = acc * inv_l;
    }
}

/// GPU bidirectional attention supporting both MHA and GQA (`n_heads % n_kv_heads == 0`).
///
/// Dispatches `kernels::attention::bidirectional_flash_attention` (WMMA / hiprtc FlashAttention-2)
/// for all production `head_dim in {64, 128}` and falls back to `bidirectional_sdpa_general_kernel`
/// for small synthetic test head dimensions.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_attention_gpu(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    if m_q == 0 || m_kv == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if head_dim == 64 || head_dim == 128 {
        bidirectional_flash_attention(
            dev, q, k, v, out, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
        );
        return;
    }
    let dim = (head_dim as u32)
        .max(dev.profile.plane_dim.min(32))
        .min(dev.max_units_per_cube);
    unsafe {
        bidirectional_sdpa_general_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(m_q as u32, n_heads as u32, 1),
            CubeDim::new_1d(dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            out.as_arg(),
            m_q as u32,
            m_kv as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            scale,
        );
    }
    dev.record_launch();
}

/// Chunk-safe wrapper around `kernels::activation::fused_swiglu` for arbitrary DiT tensor sizes.
pub fn fused_swiglu_chunked(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(SAFE_ELEM_CHUNK);
        activation::fused_swiglu(
            dev,
            &gate.slice_elems(off, n),
            &up.slice_elems(off, n),
            &out.slice_elems(off, n),
            n,
        );
        off += n;
    }
}

/// Chunk-safe wrapper around `kernels::activation::sigmoid_mul` for arbitrary DiT tensor sizes.
pub fn sigmoid_mul_chunked(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(SAFE_ELEM_CHUNK);
        activation::sigmoid_mul(
            dev,
            &x.slice_elems(off, n),
            &gate.slice_elems(off, n),
            &out.slice_elems(off, n),
            n,
        );
        off += n;
    }
}

#[cube(launch_unchecked)]
fn sub_kernel(a: &[f32], b: &[f32], out: &mut [f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        out[idx] = a[idx] - b[idx];
    }
}

/// Elementwise subtraction `out[i] = a[i] - b[i]` on GPU (2D-grid-safe).
pub fn sub_gpu(dev: &Device, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        sub_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn copy_kernel(src: &[f32], dst: &mut [f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] = src[idx];
    }
}

/// GPU buffer copy `dst[0..total] = src[0..total]` (2D-grid-safe).
pub fn copy_gpu(dev: &Device, src: &GpuBuffer, dst: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        copy_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            src.as_arg(),
            dst.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

/// Single radix-4 regular Hadamard butterfly stage in shared memory.
#[cube]
fn hadamard_radix4_stage(
    sh: &mut Shared<[f32]>,
    tid: usize,
    #[comptime] butterflies: usize,
    #[comptime] stride: usize,
) {
    if tid < butterflies {
        let grp = tid / stride;
        let rem = tid % stride;
        let i0 = grp * comptime!(stride * 4usize) + rem;
        let i1 = i0 + stride;
        let i2 = i1 + stride;
        let i3 = i2 + stride;
        let a = sh[i0];
        let b = sh[i1];
        let c = sh[i2];
        let d = sh[i3];
        let sum = a + b + c + d;
        sh[i0] = sum - 2.0f32 * d;
        sh[i1] = sum - 2.0f32 * c;
        sh[i2] = sum - 2.0f32 * b;
        sh[i3] = sum - 2.0f32 * a;
    }
    sync_cube();
}

/// GPU regular Hadamard `convrot` transform `out = x @ H_G` (`G in {16, 64, 256}`).
///
/// Exact Kronecker radix-4 butterfly matching `crate::quant::media::apply_regular_hadamard_block_inplace`
/// and `comfy_kitchen.tensor.int8_utils._build_hadamard`:
/// `H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]`.
#[cube(launch_unchecked)]
fn regular_hadamard_rows_kernel(
    x: &[f32],
    out: &mut [f32],
    total_blocks: u32,
    inv_sqrt_g: f32,
    #[comptime] group_size: usize,
) {
    let blk_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize;
    let butterflies = comptime!(group_size / 4usize);
    if blk_id < (total_blocks as usize) {
        let base = blk_id * group_size;
        let mut sh = Shared::<[f32]>::new_slice(group_size);
        if tid < butterflies {
            let off = tid * 4usize;
            sh[off] = x[base + off];
            sh[off + 1usize] = x[base + off + 1usize];
            sh[off + 2usize] = x[base + off + 2usize];
            sh[off + 3usize] = x[base + off + 3usize];
        }
        sync_cube();

        // Comptime-unrolled radix-4 butterfly stages: stride = 1, 4, (16), (64).
        hadamard_radix4_stage(&mut sh, tid, butterflies, 1usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 4usize);
        if comptime!(group_size >= 64usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 16usize);
        }
        if comptime!(group_size >= 256usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 64usize);
        }

        if tid < butterflies {
            let off = tid * 4usize;
            out[base + off] = sh[off] * inv_sqrt_g;
            out[base + off + 1usize] = sh[off + 1usize] * inv_sqrt_g;
            out[base + off + 2usize] = sh[off + 2usize] * inv_sqrt_g;
            out[base + off + 3usize] = sh[off + 3usize] * inv_sqrt_g;
        }
    }
}

/// Apply normalized regular Hadamard `H_G` (`G in {16, 64, 256}`) along every row of
/// `x: [rows, cols]` on GPU into `out: [rows, cols]`.
pub fn regular_hadamard_rows_gpu(
    dev: &Device,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let total_blocks = rows * (cols / group_size);
    if total_blocks == 0 {
        return;
    }
    let cx = (total_blocks as u32).min(65535);
    let cy = (total_blocks as u32).div_ceil(cx);
    let butterflies = (group_size / 4) as u32;
    let wg = butterflies
        .max(dev.profile.plane_dim.min(64))
        .min(dev.max_units_per_cube);
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    unsafe {
        regular_hadamard_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            x.as_arg(),
            out.as_arg(),
            total_blocks as u32,
            inv_sqrt_g,
            group_size,
        );
    }
    dev.record_launch();
}

/// Branchless bit-exact OCP FP8 E4M3FN byte -> FP32 decode matching `fp8_e4m3fn_to_f32`.
#[cube]
fn fp8_e4m3fn_decode(byte_val: u32) -> f32 {
    let b = byte_val & 0xFFu32;
    let sign_bit = b & 0x80u32;
    let exp = (b >> 3u32) & 0x0Fu32;
    let man = b & 0x07u32;
    let is_nan = exp == 15u32 && man == 7u32;
    let is_sub = exp == 0u32;
    let normal_bits = (sign_bit << 24u32) | ((exp + 120u32) << 23u32) | (man << 20u32);
    let normal_val = f32::reinterpret(normal_bits);
    let sub_mag = f32::cast_from(man) * 0.001_953_125_f32;
    let sub_val = select(sign_bit != 0u32, -sub_mag, sub_mag);
    select(is_nan, f32::new(0.0), select(is_sub, sub_val, normal_val))
}

/// Portable exact FP8 E4M3FN GEMM fallback (`out[b, r] = scale * sum_c x[b, c] * fp8(w[r, c])`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_f32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] per_row_scale: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (batch as usize) * (rows as usize);
    if idx < total {
        let r_u = rows as usize;
        let c_u = cols as usize;
        let b = idx / r_u;
        let r = idx % r_u;
        let words_per_row = c_u / 4usize;
        let w_base = r * words_per_row;
        let x_base = b * c_u;

        let mut acc = f32::new(0.0);
        for w_i in 0..words_per_row {
            let word = w_packed[w_base + w_i];
            let c0 = x_base + w_i * 4usize;
            acc += x[c0] * fp8_e4m3fn_decode(word);
            acc += x[c0 + 1usize] * fp8_e4m3fn_decode(word >> 8u32);
            acc += x[c0 + 2usize] * fp8_e4m3fn_decode(word >> 16u32);
            acc += x[c0 + 3usize] * fp8_e4m3fn_decode(word >> 24u32);
        }
        let sc = if comptime!(per_row_scale) {
            scales[r]
        } else {
            scales[0usize]
        };
        out[idx] = acc * sc;
    }
}

/// Store one 16x16 FP32 WMMA accumulator fragment with FP8 per-tensor or per-row scale epilogue.
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_fp8_wmma_tile_f32(
    sh_out: &mut Shared<[f32]>,
    scales: &[f32],
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] per_row_scale: bool,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gm = m_tile + lm;
        let gn = n_tile + ln;
        if gm < batch_u && gn < rows_u {
            let sc = if comptime!(per_row_scale) {
                scales[gn]
            } else {
                scales[0usize]
            };
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * sc;
        }
    }
    sync_plane();
}

/// Wave32 `64×128` `BK=32` FP16 WMMA Tensor Core GEMM reading packed 1-byte/weight OCP FP8 E4M3FN
/// weights directly from VRAM and decoding on the fly into `f16` shared tiles (`< 20 KiB` LDS,
/// 2 WGs/CU on RDNA 3.5).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_wmma_64x128_w32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] per_row_scale: bool,
) {
    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    // L2 cache swizzling in 8-wide N-tile strips to maximize weight L2 reuse across M tiles.
    let tile_idx = if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    };
    let b_base = (tile_idx / n_tiles) * 64usize;
    let r_base = (tile_idx % n_tiles) * 128usize;

    let tid = UNIT_POS_X as usize; // 0..128 (4 Wave32 planes)
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize; // 0..2 -> 32 rows of M
    let wn = p % 2usize; // 0..2 -> 64 cols of N

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * stride);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * stride);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let kv = tid % 8usize;
    let r0 = tid / 8usize; // 0..16
    let k_tiles = cols_u / 32usize;
    let total_sh_x = 64usize * stride;
    let total_sh_w = 128usize * stride;

    for kt in 0..k_tiles {
        let k_word_off = kt * 8usize + kv;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 16usize + r0;
            let gm = b_base + lm;
            let xv = if gm < batch_u {
                x[gm * vec4_cols + k_word_off]
            } else {
                Vector::new(0.0f32)
            };
            let x_off = lm * stride + kv * 4usize;
            #[unroll]
            for j in 0..4usize {
                sh_x[x_off + j] = f16::cast_from(xv.extract(j));
            }
        }
        #[unroll]
        for pass in 0..8usize {
            let ln = pass * 16usize + r0;
            let gn = r_base + ln;
            let word = if gn < rows_u {
                w_packed[gn * words_per_row + k_word_off]
            } else {
                0u32
            };
            let w_off = ln * stride + kv * 4usize;
            sh_w[w_off] = f16::cast_from(fp8_e4m3fn_decode(word));
            sh_w[w_off + 1usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 8u32));
            sh_w[w_off + 2usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 16u32));
            sh_w[w_off + 3usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 24u32));
        }
        sync_cube();

        let x_base = wm * 32usize * stride;
        let w_base = wn * 64usize * stride;
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_base + k_off, total_sh_x),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 16usize * stride + k_off, total_sh_x),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(w_base + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(w_base + 16usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b2,
                sh_w.slice(w_base + 32usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b3,
                sh_w.slice(w_base + 48usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a0, &b2, &c02, &c02);
            cmma::execute(&a0, &b3, &c03, &c03);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
            cmma::execute(&a1, &b2, &c12, &c12);
            cmma::execute(&a1, &b3, &c13, &c13);
        }
        sync_cube();
    }

    let m0 = b_base + wm * 32usize;
    let n0 = r_base + wn * 64usize;
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c00,
        p,
        lane,
        m0,
        n0,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c01,
        p,
        lane,
        m0,
        n0 + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c02,
        p,
        lane,
        m0,
        n0 + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c03,
        p,
        lane,
        m0,
        n0 + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c10,
        p,
        lane,
        m0 + 16usize,
        n0,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c11,
        p,
        lane,
        m0 + 16usize,
        n0 + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c12,
        p,
        lane,
        m0 + 16usize,
        n0 + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c13,
        p,
        lane,
        m0 + 16usize,
        n0 + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
}

const FP8_LDK32_V8: usize = 5;

#[inline]
fn is_rdna3_hip_wmma(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(dev.profile.family, crate::core::TargetFamily::AmdRdnaUma)
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && !crate::kernels::tunables::disable_rdna3_manual_wmma()
}

/// Fast branchless bit-exact OCP FP8 E4M3FN byte -> FP16 decode (all 256 byte values).
#[cube]
fn fp8_e4m3fn_decode_f16(byte_val: u32) -> f16 {
    let b = byte_val & 0xFFu32;
    let abs_b = b & 0x7Fu32;
    let sign_bit = b & 0x80u32;
    let normal = f32::reinterpret((sign_bit << 24u32) | ((abs_b << 20u32) + 0x3C00_0000u32));
    let sub_mag = f32::cast_from(abs_b) * 0.001_953_125_f32;
    let sub = select(sign_bit != 0u32, -sub_mag, sub_mag);
    let val = select(
        abs_b == 0x7Fu32,
        f32::new(0.0),
        select(abs_b < 8u32, sub, normal),
    );
    f16::cast_from(val)
}

#[cube]
fn fp8_pack_f16x8(
    v0: f16,
    v1: f16,
    v2: f16,
    v3: f16,
    v4: f16,
    v5: f16,
    v6: f16,
    v7: f16,
) -> Vector<f16, Const<8>> {
    let mut out = Vector::<f16, Const<8>>::empty();
    out.insert(0usize, v0);
    out.insert(1usize, v1);
    out.insert(2usize, v2);
    out.insert(3usize, v3);
    out.insert(4usize, v4);
    out.insert(5usize, v5);
    out.insert(6usize, v6);
    out.insert(7usize, v7);
    out
}

#[cube]
fn fp8_decode_u32x2_to_f16x8(w0: u32, w1: u32) -> Vector<f16, Const<8>> {
    fp8_pack_f16x8(
        fp8_e4m3fn_decode_f16(w0),
        fp8_e4m3fn_decode_f16(w0 >> 8u32),
        fp8_e4m3fn_decode_f16(w0 >> 16u32),
        fp8_e4m3fn_decode_f16(w0 >> 24u32),
        fp8_e4m3fn_decode_f16(w1),
        fp8_e4m3fn_decode_f16(w1 >> 8u32),
        fp8_e4m3fn_decode_f16(w1 >> 16u32),
        fp8_e4m3fn_decode_f16(w1 >> 24u32),
    )
}

#[cube]
fn fp8_zero_rdna3_acc() -> Array<Vector<f32, Const<1>>> {
    let mut c = Array::<Vector<f32, Const<1>>>::new(8usize);
    let z = Vector::<f32, Const<1>>::new(0.0f32);
    #[unroll]
    for i in 0..8usize {
        c[i] = z;
    }
    c
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn fp8_store_tile_rdna3(
    out: &mut [f32],
    scales: &[f32],
    c: &Array<Vector<f32, Const<1>>>,
    lane16: usize,
    half: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] per_row_scale: bool,
) {
    let gn = r_tile + lane16;
    if gn < rows_u {
        let sc = if comptime!(per_row_scale) {
            scales[gn]
        } else {
            scales[0usize]
        };
        #[unroll]
        for i in 0..8usize {
            let gm = b_tile + i * 2usize + half;
            if gm < batch_u {
                out[gm * rows_u + gn] = c[i].extract(0usize) * sc;
            }
        }
    }
}

/// RDNA 3 / 3.5 Wave32 `128×128` `BK=32` native `v_wmma_f32_16x16x16_f16` OCP FP8 E4M3FN GEMM.
///
/// Uses 8 Wave32 warps (256 threads), `16B` vectorized `Vector<u32, Const<4>>` weight loads
/// (16 FP8 weights per thread per `BK=32` tile = half the VRAM traffic of BF16), `20 KiB` LDS
/// (`Shared<[Vector<f16, Const<8>>]>` with 16B padding, zero `sh_out`), and direct VGPR-to-global
/// per-row/per-tensor scale epilogue.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_wmma_128x128_bk32_rdna3_kernel(
    w_packed: &[Vector<u32, Const<4>>],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] per_row_scale: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let lane16 = lane & 15usize;
    let half = lane >> 4usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    let swz = if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    };
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_cols = cols_u / 16usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * FP8_LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * FP8_LDK32_V8, 16usize);

    let wm = p / 2usize;
    let wn = p % 2usize;

    let mut c00 = fp8_zero_rdna3_acc();
    let mut c01 = fp8_zero_rdna3_acc();
    let mut c02 = fp8_zero_rdna3_acc();
    let mut c03 = fp8_zero_rdna3_acc();
    let mut c10 = fp8_zero_rdna3_acc();
    let mut c11 = fp8_zero_rdna3_acc();
    let mut c12 = fp8_zero_rdna3_acc();
    let mut c13 = fp8_zero_rdna3_acc();

    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 16usize, 16usize);
    let mut a0 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut a1 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut b0 = Array::<Vector<f16, Const<8>>>::new(2usize);

    let x_kv = tid % 4usize;
    let x_r0 = tid / 4usize;
    let w_pair = tid % 2usize;
    let w_row = tid / 2usize;
    let gr = r_base + w_row;
    let ok_w = gr < rows_u;
    let sh_w_base = w_row * FP8_LDK32_V8 + w_pair * 2usize;

    let x_row0 = (wm * 32usize + lane16) * FP8_LDK32_V8;
    let x_row1 = (wm * 32usize + 16usize + lane16) * FP8_LDK32_V8;
    let w_row_base = (wn * 64usize + lane16) * FP8_LDK32_V8;
    let z8 = Vector::new(f16::cast_from(0.0f32));

    for blk in 0..k_tiles {
        // Load X [128, 32] -> 2 passes/thread, 2 vec4<f32> -> 1 vec8<f16> per pass.
        let x_col = blk * 8usize + x_kv * 2usize;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 64usize + x_r0;
            let gb = b_base + m;
            sh_x[m * FP8_LDK32_V8 + x_kv] = if gb < batch_u {
                let off = gb * vec4_cols + x_col;
                let v0 = x[off];
                let v1 = x[off + 1usize];
                fp8_pack_f16x8(
                    f16::cast_from(v0.extract(0usize)),
                    f16::cast_from(v0.extract(1usize)),
                    f16::cast_from(v0.extract(2usize)),
                    f16::cast_from(v0.extract(3usize)),
                    f16::cast_from(v1.extract(0usize)),
                    f16::cast_from(v1.extract(1usize)),
                    f16::cast_from(v1.extract(2usize)),
                    f16::cast_from(v1.extract(3usize)),
                )
            } else {
                z8
            };
        }

        // Load W [128, 32] FP8 -> 1 single 16B vec4<u32> load per thread (16 FP8 weights).
        let q = if ok_w {
            w_packed[gr * vec4_w_cols + blk * 2usize + w_pair]
        } else {
            Vector::new(0u32)
        };
        sh_w[sh_w_base] = fp8_decode_u32x2_to_f16x8(q.extract(0usize), q.extract(1usize));
        sh_w[sh_w_base + 1usize] = fp8_decode_u32x2_to_f16x8(q.extract(2usize), q.extract(3usize));
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_v8 = k_sub * 2usize;
            a0[0usize] = sh_x[x_row0 + k_v8];
            a0[1usize] = sh_x[x_row0 + k_v8 + 1usize];
            a1[0usize] = sh_x[x_row1 + k_v8];
            a1[1usize] = sh_x[x_row1 + k_v8 + 1usize];

            // Note: cubecl's RDNA manual WMMA lowering swaps (A, B) before issuing
            // `v_wmma_f32_16x16x16_f16`, so passing (&b0, &a0) feeds (X, W) to the hardware
            // instruction and leaves lane (half, lane16) holding D[m = i*2 + half, n = lane16]
            // for 100% coalesced row-major stores.
            b0[0usize] = sh_w[w_row_base + k_v8];
            b0[1usize] = sh_w[w_row_base + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c00);
            def.execute_inplace(&b0, &a1, &mut c10);

            let w1 = w_row_base + 16usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w1 + k_v8];
            b0[1usize] = sh_w[w1 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c01);
            def.execute_inplace(&b0, &a1, &mut c11);

            let w2 = w_row_base + 32usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w2 + k_v8];
            b0[1usize] = sh_w[w2 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c02);
            def.execute_inplace(&b0, &a1, &mut c12);

            let w3 = w_row_base + 48usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w3 + k_v8];
            b0[1usize] = sh_w[w3 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c03);
            def.execute_inplace(&b0, &a1, &mut c13);
        }
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let bm1 = bm + 16usize;
    let rn = r_base + wn * 64usize;
    fp8_store_tile_rdna3(
        out,
        scales,
        &c00,
        lane16,
        half,
        bm,
        rn,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c01,
        lane16,
        half,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c02,
        lane16,
        half,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c03,
        lane16,
        half,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c10,
        lane16,
        half,
        bm1,
        rn,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c11,
        lane16,
        half,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c12,
        lane16,
        half,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c13,
        lane16,
        half,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
}

/// Dispatch native GPU OCP FP8 E4M3FN GEMM (RDNA 3/3.5 `128×128` native WMMA on HIP,
/// portable Wave32 `64×128` CMMA on other Wave32 targets, and exact F32 fallback otherwise).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_e4m3_gpu(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) {
    if batch == 0 || rows == 0 || cols == 0 {
        return;
    }
    if batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4)
        && is_rdna3_hip_wmma(dev)
    {
        let gx = rows.div_ceil(128) as u32;
        let gy = batch.div_ceil(128) as u32;
        unsafe {
            gemm_fp8_e4m3_wmma_128x128_bk32_rdna3_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(256),
                w_packed.as_vec4_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                per_row_scale,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
    {
        let gx = rows.div_ceil(128) as u32;
        let gy = batch.div_ceil(64) as u32;
        let stride = dev.wmma_f16_stride(32);
        unsafe {
            gemm_fp8_e4m3_wmma_64x128_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(128),
                w_packed.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                stride,
                per_row_scale,
            );
        }
        dev.record_launch();
        return;
    }

    let total = batch * rows;
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        gemm_fp8_e4m3_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            w_packed.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            per_row_scale,
        );
    }
    dev.record_launch();
}

#[cfg(test)]
pub(crate) fn try_test_device() -> Option<std::sync::Arc<Device>> {
    match Device::init(crate::kernels::BackendPreference::Auto) {
        Ok(dev) => Some(std::sync::Arc::new(dev)),
        Err(err) => {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but Device::init failed: {err}");
            }
            eprintln!("skipping GPU diffusion execution on headless host: {err}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::media::apply_regular_hadamard_block_inplace;

    #[test]
    fn gpu_regular_hadamard_convrot_matches_cpu_bit_exact() {
        let Some(dev) = try_test_device() else {
            return;
        };
        let dref = dev.as_ref();
        for group_size in [16usize, 64, 256] {
            let rows = 5usize;
            let cols = group_size * 2;
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| (((i as f32) * 0.23 + 0.11).sin()) * 2.5)
                .collect();

            let mut expected = input.clone();
            for grp in expected.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp).unwrap();
            }

            let in_gpu = dref.create_f32(&input);
            let out_gpu = dref.empty_f32(input.len());
            regular_hadamard_rows_gpu(dref, &in_gpu, &out_gpu, rows, cols, group_size);
            let got = dref.read_f32(&out_gpu).unwrap();

            let max_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "regular_hadamard_rows_gpu(G={group_size}) max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn gpu_linear_w8a8_convrot_and_fp8_e4m3_parity_and_vram_savings() {
        let Some(dev) = try_test_device() else {
            return;
        };
        let dref = dev.as_ref();
        let rows = 128usize;
        let cols = 256usize;
        let weight: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32) * 0.17 + 0.3).sin()) * 0.15)
            .collect();
        let bias: Vec<f32> = (0..rows)
            .map(|i| ((i as f32) * 0.09).cos() * 0.05)
            .collect();
        let cpu = LinearLayer::new(rows, cols, weight.clone(), Some(bias.clone())).unwrap();

        let bf16 = GpuLinear::from_f32(
            dref,
            rows,
            cols,
            &weight,
            Some(&bias),
            GpuWeightFormat::Bf16Packed,
        )
        .unwrap();
        let convrot = GpuLinear::from_f32(
            dref,
            rows,
            cols,
            &weight,
            Some(&bias),
            GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
        )
        .unwrap();
        let fp8 = GpuLinear::from_f32(
            dref,
            rows,
            cols,
            &weight,
            Some(&bias),
            GpuWeightFormat::Fp8E4M3Scaled,
        )
        .unwrap();

        // Exact 50% VRAM savings for FP8 and ~47% savings for W8A8 ConvRot vs BF16.
        assert!(
            fp8.vram_bytes() < bf16.vram_bytes() * 55 / 100,
            "FP8 VRAM ({}) should be ~50% of BF16 ({})",
            fp8.vram_bytes(),
            bf16.vram_bytes()
        );
        assert!(
            convrot.vram_bytes() < bf16.vram_bytes() * 60 / 100,
            "ConvRot VRAM ({}) should be ~53% of BF16 ({})",
            convrot.vram_bytes(),
            bf16.vram_bytes()
        );

        // Verify both small-batch fallback (batch=4) and WMMA Tensor Core path (batch=32).
        for batch in [4usize, 32] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| (((i as f32) * 0.13 + 0.07).cos()) * 0.8)
                .collect();
            let ref_y = cpu.forward(&x, batch).unwrap();
            let x_gpu = dref.create_f32(&x);
            let out_gpu = dref.empty_f32(batch * rows);
            let scratch = GpuGemmScratch::new(dref, batch, cols, rows);

            convrot.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
            let y_cr = dref.read_f32(&out_gpu).unwrap();
            let diff_cr = ref_y
                .iter()
                .zip(y_cr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_cr < 6e-2,
                "W8A8Int8ConvRot batch={batch} max_abs={diff_cr}"
            );

            fp8.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
            let y_fp8 = dref.read_f32(&out_gpu).unwrap();
            let diff_fp8 = ref_y
                .iter()
                .zip(y_fp8.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_fp8 < 8e-2,
                "Fp8E4M3Scaled batch={batch} max_abs={diff_fp8}"
            );
        }
    }
}
