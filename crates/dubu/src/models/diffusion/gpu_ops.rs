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
use rayon::prelude::*;
use serde::Deserialize;

use crate::core::{DType, f32_to_f16_bits, quantize_q8_0_row, repack_q8_0_bytes};
use crate::gguf::{GgmlType, GgufFile};
use crate::kernels::attention::bidirectional_flash_attention;
use crate::kernels::{Device, GpuBuffer, activation, gemm, norm};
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

/// Fused single-pass weighted RMSNorm + precomputed rotary cos/sin table application for
/// Wave32 targets (`head_dim in {64, 128}`). Packs 8 heads per 256-thread workgroup (8 Wave32
/// planes) to avoid RDNA workgroup-launch bottlenecks while eliminating 2x VRAM roundtrips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_rotary_tables_w32_kernel(
    tensor: &mut [f32],
    weight: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    total_heads: u32,
    num_heads: u32,
    eps: f32,
    #[comptime] head_dim: usize,
) {
    let head_idx =
        ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize) * 8usize + (PLANE_POS as usize);
    if head_idx < (total_heads as usize) {
        let nh = num_heads as usize;
        let t = head_idx / nh;
        let h = head_idx % nh;
        let lane = UNIT_POS_PLANE as usize; // 0..32
        let hd2 = comptime!(head_dim / 2usize);
        let base = (t * nh + h) * head_dim;
        let tab_base = t * hd2;

        if comptime!(head_dim == 64usize) {
            let p = lane;
            let x0 = tensor[base + 2usize * p];
            let x1 = tensor[base + 2usize * p + 1usize];
            let sq = plane_sum(x0 * x0 + x1 * x1);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 64.0f32) + eps);
            let n0 = x0 * inv_rms * weight[2usize * p];
            let n1 = x1 * inv_rms * weight[2usize * p + 1usize];
            let c = cos_tab[tab_base + p];
            let s = sin_tab[tab_base + p];
            tensor[base + 2usize * p] = n0 * c - n1 * s;
            tensor[base + 2usize * p + 1usize] = n0 * s + n1 * c;
        } else {
            // head_dim == 128 -> 2 rotary pairs per Wave32 lane.
            let p0 = lane;
            let p1 = lane + 32usize;
            let x0a = tensor[base + 2usize * p0];
            let x1a = tensor[base + 2usize * p0 + 1usize];
            let x0b = tensor[base + 2usize * p1];
            let x1b = tensor[base + 2usize * p1 + 1usize];
            let sq = plane_sum(x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 128.0f32) + eps);

            let n0a = x0a * inv_rms * weight[2usize * p0];
            let n1a = x1a * inv_rms * weight[2usize * p0 + 1usize];
            let ca = cos_tab[tab_base + p0];
            let sa = sin_tab[tab_base + p0];
            tensor[base + 2usize * p0] = n0a * ca - n1a * sa;
            tensor[base + 2usize * p0 + 1usize] = n0a * sa + n1a * ca;

            let n0b = x0b * inv_rms * weight[2usize * p1];
            let n1b = x1b * inv_rms * weight[2usize * p1 + 1usize];
            let cb = cos_tab[tab_base + p1];
            let sb = sin_tab[tab_base + p1];
            tensor[base + 2usize * p1] = n0b * cb - n1b * sb;
            tensor[base + 2usize * p1 + 1usize] = n0b * sb + n1b * cb;
        }
    }
}

/// Fused in-place per-head RMSNorm + precomputed rotary `(cos, sin)` tables on GPU.
/// Dispatches the single-pass 8-wave Wave32 register kernel for `head_dim in {64, 128}` and falls
/// back to `norm::rms_norm` + `apply_rotary_tables_gpu` for tiny/non-Wave32 configurations.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rotary_tables_inplace_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    weight: &GpuBuffer,
    cos_tab: &GpuBuffer,
    sin_tab: &GpuBuffer,
    tmp_out: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    if seq_len == 0 || num_heads == 0 || head_dim == 0 {
        return;
    }
    let total_heads = seq_len * num_heads;
    if (head_dim == 64 || head_dim == 128)
        && dev.profile.plane_dim == 32
        && dev.max_units_per_cube >= 256
    {
        let (cx, cy) = grid_2d(total_heads, 8);
        unsafe {
            rms_norm_rotary_tables_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(256),
                tensor.as_arg(),
                weight.as_arg(),
                cos_tab.as_arg(),
                sin_tab.as_arg(),
                total_heads as u32,
                num_heads as u32,
                eps,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    norm::rms_norm(dev, tensor, weight, tmp_out, total_heads, head_dim, eps);
    copy_gpu(dev, tmp_out, tensor, total_heads * head_dim);
    apply_rotary_tables_gpu(dev, tensor, cos_tab, sin_tab, seq_len, num_heads, head_dim);
}

/// Fused single-pass weighted RMSNorm + 3D multimodal RoPE `(t, y, x)` for Wave32 targets
/// (`head_dim in {64, 128}`, 8 heads per 256-thread workgroup).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_3d_rope_w32_kernel(
    tensor: &mut [f32],
    weight: &[f32],
    coords_u32: &[u32],
    inv_freq: &[f32],
    total_heads: u32,
    num_heads: u32,
    n_freq: u32,
    eps: f32,
    #[comptime] head_dim: usize,
) {
    let head_idx =
        ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize) * 8usize + (PLANE_POS as usize);
    if head_idx < (total_heads as usize) {
        let nh = num_heads as usize;
        let t = head_idx / nh;
        let h = head_idx % nh;
        let lane = UNIT_POS_PLANE as usize;
        let hd2 = comptime!(head_dim / 2usize);
        let pairs_per_axis = comptime!(if hd2 / 3usize > 0usize {
            hd2 / 3usize
        } else {
            1usize
        });
        let base = (t * nh + h) * head_dim;
        let nf = n_freq as usize;

        if comptime!(head_dim == 64usize) {
            let p = lane;
            let x0 = tensor[base + 2usize * p];
            let x1 = tensor[base + 2usize * p + 1usize];
            let sq = plane_sum(x0 * x0 + x1 * x1);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 64.0f32) + eps);
            let n0 = x0 * inv_rms * weight[2usize * p];
            let n1 = x1 * inv_rms * weight[2usize * p + 1usize];
            let axis_idx = if p < pairs_per_axis {
                0usize
            } else if p < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let angle = f32::cast_from(coords_u32[t * 3usize + axis_idx]) * inv_freq[p % nf];
            let c = f32::cos(angle);
            let s = f32::sin(angle);
            tensor[base + 2usize * p] = n0 * c - n1 * s;
            tensor[base + 2usize * p + 1usize] = n0 * s + n1 * c;
        } else {
            let p0 = lane;
            let p1 = lane + 32usize;
            let x0a = tensor[base + 2usize * p0];
            let x1a = tensor[base + 2usize * p0 + 1usize];
            let x0b = tensor[base + 2usize * p1];
            let x1b = tensor[base + 2usize * p1 + 1usize];
            let sq = plane_sum(x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 128.0f32) + eps);

            let n0a = x0a * inv_rms * weight[2usize * p0];
            let n1a = x1a * inv_rms * weight[2usize * p0 + 1usize];
            let axis_a = if p0 < pairs_per_axis {
                0usize
            } else if p0 < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let ang_a = f32::cast_from(coords_u32[t * 3usize + axis_a]) * inv_freq[p0 % nf];
            let ca = f32::cos(ang_a);
            let sa = f32::sin(ang_a);
            tensor[base + 2usize * p0] = n0a * ca - n1a * sa;
            tensor[base + 2usize * p0 + 1usize] = n0a * sa + n1a * ca;

            let n0b = x0b * inv_rms * weight[2usize * p1];
            let n1b = x1b * inv_rms * weight[2usize * p1 + 1usize];
            let axis_b = if p1 < pairs_per_axis {
                0usize
            } else if p1 < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let ang_b = f32::cast_from(coords_u32[t * 3usize + axis_b]) * inv_freq[p1 % nf];
            let cb = f32::cos(ang_b);
            let sb = f32::sin(ang_b);
            tensor[base + 2usize * p1] = n0b * cb - n1b * sb;
            tensor[base + 2usize * p1 + 1usize] = n0b * sb + n1b * cb;
        }
    }
}

/// Fused in-place per-head RMSNorm + 3D multimodal RoPE on GPU.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_3d_rope_inplace_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    weight: &GpuBuffer,
    coords_u32: &GpuBuffer,
    inv_freq: &GpuBuffer,
    tmp_out: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    n_freq: usize,
    eps: f32,
) {
    if seq_len == 0 || num_heads == 0 || head_dim == 0 || n_freq == 0 {
        return;
    }
    let total_heads = seq_len * num_heads;
    if (head_dim == 64 || head_dim == 128)
        && dev.profile.plane_dim == 32
        && dev.max_units_per_cube >= 256
    {
        let (cx, cy) = grid_2d(total_heads, 8);
        unsafe {
            rms_norm_3d_rope_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(256),
                tensor.as_arg(),
                weight.as_arg(),
                coords_u32.as_arg(),
                inv_freq.as_arg(),
                total_heads as u32,
                num_heads as u32,
                n_freq as u32,
                eps,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    norm::rms_norm(dev, tensor, weight, tmp_out, total_heads, head_dim, eps);
    copy_gpu(dev, tmp_out, tensor, total_heads * head_dim);
    apply_3d_rope_gpu(
        dev, tensor, coords_u32, inv_freq, seq_len, num_heads, head_dim, n_freq,
    );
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

/// Fused GPU regular Hadamard `convrot` (`G in {64, 256}`) + block-32 `Q8_1` activation
/// quantization into `(q8_qs, q8_scales)` in a single pass with zero F32 intermediate VRAM traffic.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn regular_hadamard_quantize_q8_1_kernel(
    x: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    total_blocks: u32,
    inv_sqrt_g: f32,
    #[comptime] group_size: usize,
) {
    let blk_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize; // 0..group_size (64 or 256)
    let butterflies = comptime!(group_size / 4usize);
    if blk_id < (total_blocks as usize) {
        let base = blk_id * group_size;
        let mut sh = Shared::<[f32]>::new_slice(group_size);
        sh[tid] = x[base + tid];
        sync_cube();

        hadamard_radix4_stage(&mut sh, tid, butterflies, 1usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 4usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 16usize);
        if comptime!(group_size >= 256usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 64usize);
        }

        // Quantize each 32-element sub-block directly from shared memory using XOR-shuffle
        // reductions (works identically on both plane_dim == 32 and plane_dim == 64).
        let v = sh[tid] * inv_sqrt_g;
        let lane32 = (tid & 31usize) as u32;
        let sub_blk = tid >> 5usize;
        let q8_blk = blk_id * comptime!(group_size / 32usize) + sub_blk;

        let mut amax = f32::abs(v);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let scale = amax * (1.0f32 / 127.0f32);
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(v * inv_d), -127.0f32, 127.0f32));
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);

        if (lane32 & 3u32) == 0u32 {
            q8_qs[q8_blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
        if lane32 == 0u32 {
            q8_scales[q8_blk] = scale;
        }
    }
}

/// Fused regular Hadamard `H_G` (`G in {64, 256}`) + block-32 `Q8_1` quantization on GPU.
pub fn regular_hadamard_quantize_q8_1_gpu(
    dev: &Device,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) {
    if rows == 0 || cols == 0 || !(group_size == 64 || group_size == 256) {
        return;
    }
    let total_blocks = rows * (cols / group_size);
    if total_blocks == 0 {
        return;
    }
    let cx = (total_blocks as u32).min(65535);
    let cy = (total_blocks as u32).div_ceil(cx);
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    unsafe {
        regular_hadamard_quantize_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(group_size as u32),
            x.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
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
fn fp8_lut_u32x2_to_f16x8(lut: &Shared<[f16]>, w0: u32, w1: u32) -> Vector<f16, Const<8>> {
    fp8_pack_f16x8(
        lut[(w0 & 0xFFu32) as usize],
        lut[((w0 >> 8u32) & 0xFFu32) as usize],
        lut[((w0 >> 16u32) & 0xFFu32) as usize],
        lut[(w0 >> 24u32) as usize],
        lut[(w1 & 0xFFu32) as usize],
        lut[((w1 >> 8u32) & 0xFFu32) as usize],
        lut[((w1 >> 16u32) & 0xFFu32) as usize],
        lut[(w1 >> 24u32) as usize],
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

/// RDNA 3 / 3.5 Wave32 `128×128` `BK=32` software-pipelined native `v_wmma_f32_16x16x16_f16`
/// OCP FP8 E4M3FN GEMM.
///
/// Uses 8 Wave32 warps (256 threads), `16B` vectorized `Vector<u32, Const<4>>` weight loads
/// (16 FP8 weights per thread per `BK=32` tile = half the VRAM traffic of BF16), a 256-entry
/// shared-memory `f16` decode LUT (`512 B`, initialized once across all 256 threads; `20.5 KiB`
/// total LDS = 3 WGs/CU), register-prefetched software pipelining overlapping next-tile global
/// loads with all 16 WMMA ops, and direct VGPR-to-global coalesced scale epilogue.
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
    let mut sh_lut = Shared::<[f16]>::new_slice(256usize);
    sh_lut[tid] = fp8_e4m3fn_decode_f16(tid as u32);
    sync_cube();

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
    let gb0 = b_base + x_r0;
    let gb1 = b_base + x_r0 + 64usize;
    let ok_x0 = gb0 < batch_u;
    let ok_x1 = gb1 < batch_u;
    let sh_x0 = x_r0 * FP8_LDK32_V8 + x_kv;
    let sh_x1 = (x_r0 + 64usize) * FP8_LDK32_V8 + x_kv;

    let w_pair = tid % 2usize;
    let w_row = tid / 2usize;
    let gr = r_base + w_row;
    let ok_w = gr < rows_u;
    let sh_w_base = w_row * FP8_LDK32_V8 + w_pair * 2usize;

    let x_row0 = (wm * 32usize + lane16) * FP8_LDK32_V8;
    let x_row1 = (wm * 32usize + 16usize + lane16) * FP8_LDK32_V8;
    let w_row_base = (wn * 64usize + lane16) * FP8_LDK32_V8;
    let z4 = Vector::new(0.0f32);
    let zu4 = Vector::new(0u32);

    // Prologue: load tile 0 into registers and store to LDS.
    let mut xv0a = if ok_x0 {
        x[gb0 * vec4_cols + x_kv * 2usize]
    } else {
        z4
    };
    let mut xv0b = if ok_x0 {
        x[gb0 * vec4_cols + x_kv * 2usize + 1usize]
    } else {
        z4
    };
    let mut xv1a = if ok_x1 {
        x[gb1 * vec4_cols + x_kv * 2usize]
    } else {
        z4
    };
    let mut xv1b = if ok_x1 {
        x[gb1 * vec4_cols + x_kv * 2usize + 1usize]
    } else {
        z4
    };
    let mut wq = if ok_w {
        w_packed[gr * vec4_w_cols + w_pair]
    } else {
        zu4
    };

    sh_x[sh_x0] = fp8_pack_f16x8(
        f16::cast_from(xv0a.extract(0usize)),
        f16::cast_from(xv0a.extract(1usize)),
        f16::cast_from(xv0a.extract(2usize)),
        f16::cast_from(xv0a.extract(3usize)),
        f16::cast_from(xv0b.extract(0usize)),
        f16::cast_from(xv0b.extract(1usize)),
        f16::cast_from(xv0b.extract(2usize)),
        f16::cast_from(xv0b.extract(3usize)),
    );
    sh_x[sh_x1] = fp8_pack_f16x8(
        f16::cast_from(xv1a.extract(0usize)),
        f16::cast_from(xv1a.extract(1usize)),
        f16::cast_from(xv1a.extract(2usize)),
        f16::cast_from(xv1a.extract(3usize)),
        f16::cast_from(xv1b.extract(0usize)),
        f16::cast_from(xv1b.extract(1usize)),
        f16::cast_from(xv1b.extract(2usize)),
        f16::cast_from(xv1b.extract(3usize)),
    );
    sh_w[sh_w_base] = fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(0usize), wq.extract(1usize));
    sh_w[sh_w_base + 1usize] =
        fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(2usize), wq.extract(3usize));
    sync_cube();

    for blk in 0..k_tiles {
        let next_blk = blk + 1usize;
        let has_next = next_blk < k_tiles;
        // Software-pipelined prefetch: issue global loads for `next_blk` BEFORE the 16 WMMAs.
        if has_next {
            let x_col = next_blk * 8usize + x_kv * 2usize;
            if ok_x0 {
                let off0 = gb0 * vec4_cols + x_col;
                xv0a = x[off0];
                xv0b = x[off0 + 1usize];
            }
            if ok_x1 {
                let off1 = gb1 * vec4_cols + x_col;
                xv1a = x[off1];
                xv1b = x[off1 + 1usize];
            }
            if ok_w {
                wq = w_packed[gr * vec4_w_cols + next_blk * 2usize + w_pair];
            }
        }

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

        if has_next {
            sync_cube();
            sh_x[sh_x0] = fp8_pack_f16x8(
                f16::cast_from(xv0a.extract(0usize)),
                f16::cast_from(xv0a.extract(1usize)),
                f16::cast_from(xv0a.extract(2usize)),
                f16::cast_from(xv0a.extract(3usize)),
                f16::cast_from(xv0b.extract(0usize)),
                f16::cast_from(xv0b.extract(1usize)),
                f16::cast_from(xv0b.extract(2usize)),
                f16::cast_from(xv0b.extract(3usize)),
            );
            sh_x[sh_x1] = fp8_pack_f16x8(
                f16::cast_from(xv1a.extract(0usize)),
                f16::cast_from(xv1a.extract(1usize)),
                f16::cast_from(xv1a.extract(2usize)),
                f16::cast_from(xv1a.extract(3usize)),
                f16::cast_from(xv1b.extract(0usize)),
                f16::cast_from(xv1b.extract(1usize)),
                f16::cast_from(xv1b.extract(2usize)),
                f16::cast_from(xv1b.extract(3usize)),
            );
            sh_w[sh_w_base] =
                fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(0usize), wq.extract(1usize));
            sh_w[sh_w_base + 1usize] =
                fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(2usize), wq.extract(3usize));
            sync_cube();
        }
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
    if dev.profile.backend_name == "cuda"
        && crate::kernels::cuda::gemm_f8_e4m3_cp_async_wmma_cuda(
            dev,
            w_packed,
            per_row_scale.then_some(scales),
            x,
            out,
            batch,
            rows,
            cols,
        )
    {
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

/// Portable exact per-row W8A8 INT8 GEMM (`out[b, r] = scales[r] * sum_c x[b, c] * i8(w[r, c])`).
#[cube]
fn unpack_i8_from_u32(word: u32, shift: u32) -> f32 {
    let byte = (word >> shift) & 0xFFu32;
    let signed = select(
        byte >= 128u32,
        i32::cast_from(byte) - 256i32,
        i32::cast_from(byte),
    );
    f32::cast_from(signed)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_w8a8_per_row_f32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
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
            acc += x[c0] * unpack_i8_from_u32(word, 0u32);
            acc += x[c0 + 1usize] * unpack_i8_from_u32(word, 8u32);
            acc += x[c0 + 2usize] * unpack_i8_from_u32(word, 16u32);
            acc += x[c0 + 3usize] * unpack_i8_from_u32(word, 24u32);
        }
        out[idx] = acc * scales[r];
    }
}

/// Portable exact per-row W8A8 INT8 GEMM fallback (used on non-HIP targets or small/unaligned shapes).
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8_per_row_f32_gpu(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    let total = batch * rows;
    if total == 0 || cols == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        gemm_w8a8_per_row_f32_kernel::launch_unchecked(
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
        );
    }
    dev.record_launch();
}

/// Self-contained RDNA 3 / 3.5 / 4 (`gfx11*` and `gfx120*`) HIPRTC kernels for peak-speed
/// diffusion `W8A8` pure-`i32` INT8 WMMA (`118 TOPS` on `gfx1151`, 2 WGs/CU) and native
/// `FP8 E4M3FN -> FP16` WMMA (branchless register decode, zero LDS LUT bank conflicts).
#[cfg(all(feature = "hip", target_os = "linux"))]
mod hiprtc_diffusion {
    use std::collections::HashMap;
    use std::ffi::{CString, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    use cubecl::hip::compute::HipServer;
    use cubecl::server::{Handle, ServerError};

    use crate::kernels::hiprtc::ffi::{
        self, HIP_SUCCESS, HipApi, HipDevicePtr, HipFunction, HipModule, HipStream,
    };
    use crate::kernels::hiprtc::{can_use_hiprtc, hiprtc_gemm_enabled};
    use crate::kernels::{Device, GpuBuffer};

    const DIFFUSION_HIPRTC_SRC: &str = r#"
#ifdef __HIPCC_RTC__
using __hip_internal::int8_t;
using __hip_internal::int32_t;
using __hip_internal::int64_t;
using __hip_internal::uint8_t;
using __hip_internal::uint16_t;
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
#else
#include <stdint.h>
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
#define DUBU_DIFF_WMMA_GFX11 1
#else
#define DUBU_DIFF_WMMA_GFX11 0
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define DUBU_DIFF_WMMA_GFX12 1
#else
#define DUBU_DIFF_WMMA_GFX12 0
#endif

#define DUBU_DIFF_HAS_WMMA (DUBU_DIFF_WMMA_GFX11 || DUBU_DIFF_WMMA_GFX12)

typedef float f32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t i32x2_t __attribute__((ext_vector_type(2)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));
typedef int8_t i8x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void lds_barrier() {
#if DUBU_DIFF_WMMA_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif DUBU_DIFF_WMMA_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if DUBU_DIFF_WMMA_GFX12
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

static __device__ __forceinline__ int wmma_k_offset(int hi) {
#if DUBU_DIFF_WMMA_GFX12
    return 8 * hi;
#else
    (void)hi;
    return 0;
#endif
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

struct WmmaI8Ops {
#if DUBU_DIFF_WMMA_GFX12
    using frag_t = i32x2_t;
    static __device__ __forceinline__ frag_t load_frag(const int8_t* p) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const uint32_t w[2] = {v.x, v.y};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#elif DUBU_DIFF_WMMA_GFX11
    using frag_t = i8x16_t;
    static __device__ __forceinline__ frag_t load_frag(const int8_t* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    }
#endif
};

struct WmmaF16Ops {
#if DUBU_DIFF_WMMA_GFX12
    using frag_t = f16x8_t;
    static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif DUBU_DIFF_WMMA_GFX11
    using frag_t = f16x16_t;
    static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#endif
};

// Bit-exact 2-op/byte OCP FP8 E4M3FN -> 2^-8 * IEEE FP16 (epilogue multiplies scale by 256.0f).
// Exact for 0x00, all 240 normals, and all 14 subnormals (0x7F/0xFF NaNs are sanitized to 0 on upload).
static __device__ __forceinline__ uint32_t fp8_2_to_f16_2_scaled(uint32_t u) {
    return ((u & 0x00800080u) << 8) | ((u & 0x007F007Fu) << 7);
}

static __device__ __forceinline__ void fp8_u4_to_f16_u4x2_scaled(uint4 w, uint4& out0, uint4& out1) {
    out0.x = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.x, 0x04010400u));
    out0.y = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.x, 0x04030402u));
    out0.z = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.y, 0x04010400u));
    out0.w = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.y, 0x04030402u));
    out1.x = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.z, 0x04010400u));
    out1.y = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.z, 0x04030402u));
    out1.z = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.w, 0x04010400u));
    out1.w = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.w, 0x04030402u));
}

static __device__ __forceinline__ void h4_reg(float& a, float& b, float& c, float& d) {
    const float s = a + b + c + d;
    const float na = s - 2.0f * d;
    const float nb = s - 2.0f * c;
    const float nc = s - 2.0f * b;
    const float nd = s - 2.0f * a;
    a = na; b = nb; c = nc; d = nd;
}

static __device__ __forceinline__ float h4_shfl(float v, int m1, int m2) {
    const float p1 = __shfl_xor(v, m1);
    const float p2 = __shfl_xor(v, m2);
    const float p3 = __shfl_xor(v, m1 | m2);
    return (v + p1 + p2 + p3) - 2.0f * p3;
}

static __device__ __forceinline__ uint32_t pack4_i8_from_f32(
    float v0, float v1, float v2, float v3, float inv_d)
{
    const int q0 = static_cast<int>(rintf(fminf(fmaxf(v0 * inv_d, -127.0f), 127.0f)));
    const int q1 = static_cast<int>(rintf(fminf(fmaxf(v1 * inv_d, -127.0f), 127.0f)));
    const int q2 = static_cast<int>(rintf(fminf(fmaxf(v2 * inv_d, -127.0f), 127.0f)));
    const int q3 = static_cast<int>(rintf(fminf(fmaxf(v3 * inv_d, -127.0f), 127.0f)));
    return (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

// 1. Fast float4 -> 4 x _Float16 activation conversion for FP8 WMMA.
extern "C" __global__ void __launch_bounds__(256)
cvt_f32_to_f16_vec4_diff(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = src[idx];
    _Float16 h[4] = {
        static_cast<_Float16>(v.x),
        static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z),
        static_cast<_Float16>(v.w),
    };
    dst[idx] = *reinterpret_cast<const uint2*>(h);
}

// 2. Per-row symmetric INT8 activation quantization (256 threads / row, vectorized float4).
extern "C" __global__ void __launch_bounds__(256)
quant_per_row_i8_w32(
    const float* __restrict__ x,
    uint32_t* __restrict__ x_i8,
    float* __restrict__ x_scales,
    int K)
{
    __shared__ float sh_red[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int vec4_k = K >> 2;
    const float4* x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(m) * K);

    float amax = 0.0f;
    for (int i = tid; i < vec4_k; i += 256) {
        const float4 v = x_row[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    if (lane == 0) sh_red[wave] = amax;
    lds_barrier();

    float row_amax = sh_red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) row_amax = fmaxf(row_amax, sh_red[w]);
    const float scale = row_amax * (1.0f / 127.0f);
    const float inv_d = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) x_scales[m] = scale;

    uint32_t* dst_row = x_i8 + static_cast<int64_t>(m) * vec4_k;
    for (int i = tid; i < vec4_k; i += 256) {
        const float4 v = x_row[i];
        dst_row[i] = pack4_i8_from_f32(v.x, v.y, v.z, v.w, inv_d);
    }
}

// 3. Single-pass Wave32 Register-Shuffle Regular Hadamard H_G (G in {16, 64, 256}) + per-row INT8
//    quantization (`K % 256 == 0`, `K <= 16384`).
//    Processes 2,048 elements/iteration across 8 independent Wave32 planes with ZERO workgroup
//    barriers in the Hadamard loop (3.13x faster than LDS-butterfly at K=16384).
//    Dynamic shared memory layout:
//    [0..32): float sh_red[8]
//    [32..):  float sh_row_f32[K] (use_bf16 == 0, K <= 4096) OR uint16_t sh_row_bf16[K] (K <= 16384)
extern "C" __global__ void __launch_bounds__(256)
hadamard_quant_per_row_i8_w32(
    const float* __restrict__ x,
    uint32_t* __restrict__ x_i8,
    float* __restrict__ x_scales,
    int K,
    int group_size,
    float inv_sqrt_g,
    int use_bf16)
{
    extern __shared__ uint8_t smem[];
    float* sh_red = reinterpret_cast<float*>(smem);
    float* sh_row_f32 = reinterpret_cast<float*>(smem + 32);
    uint16_t* sh_row_bf16 = reinterpret_cast<uint16_t*>(smem + 32);

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const float4* x_row4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(m) * K);

    float local_amax = 0.0f;
    for (int off = wave * 256; off < K; off += 2048) {
        const int l4 = (off >> 2) + lane * 2;
        float4 a = x_row4[l4];
        float4 b = x_row4[l4 + 1];

        // Stage 1 (stride 1, bits 1..0): pure in-lane radix-4 butterfly.
        h4_reg(a.x, a.y, a.z, a.w);
        h4_reg(b.x, b.y, b.z, b.w);

        // Stage 2 (stride 4, bits 3..2): bit 2 is (a vs b), bit 3 is (lane ^ 1).
        auto s2 = [](float& lo, float& hi) {
            const float lo_p = __shfl_xor(lo, 1);
            const float hi_p = __shfl_xor(hi, 1);
            const float sum = lo + hi + lo_p + hi_p;
            lo = sum - 2.0f * hi_p;
            hi = sum - 2.0f * lo_p;
        };
        s2(a.x, b.x);
        s2(a.y, b.y);
        s2(a.z, b.z);
        s2(a.w, b.w);

        // Stage 3 (stride 16, bits 5..4): lane XOR masks 2 and 4.
        if (group_size >= 64) {
            a.x = h4_shfl(a.x, 2, 4); a.y = h4_shfl(a.y, 2, 4);
            a.z = h4_shfl(a.z, 2, 4); a.w = h4_shfl(a.w, 2, 4);
            b.x = h4_shfl(b.x, 2, 4); b.y = h4_shfl(b.y, 2, 4);
            b.z = h4_shfl(b.z, 2, 4); b.w = h4_shfl(b.w, 2, 4);
        }

        // Stage 4 (stride 64, bits 7..6): lane XOR masks 8 and 16.
        if (group_size >= 256) {
            a.x = h4_shfl(a.x, 8, 16); a.y = h4_shfl(a.y, 8, 16);
            a.z = h4_shfl(a.z, 8, 16); a.w = h4_shfl(a.w, 8, 16);
            b.x = h4_shfl(b.x, 8, 16); b.y = h4_shfl(b.y, 8, 16);
            b.z = h4_shfl(b.z, 8, 16); b.w = h4_shfl(b.w, 8, 16);
        }

        a.x *= inv_sqrt_g; a.y *= inv_sqrt_g; a.z *= inv_sqrt_g; a.w *= inv_sqrt_g;
        b.x *= inv_sqrt_g; b.y *= inv_sqrt_g; b.z *= inv_sqrt_g; b.w *= inv_sqrt_g;

        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));

        const int base = off + lane * 8;
        if (use_bf16) {
            sh_row_bf16[base + 0] = f32_to_bf16_bits(a.x);
            sh_row_bf16[base + 1] = f32_to_bf16_bits(a.y);
            sh_row_bf16[base + 2] = f32_to_bf16_bits(a.z);
            sh_row_bf16[base + 3] = f32_to_bf16_bits(a.w);
            sh_row_bf16[base + 4] = f32_to_bf16_bits(b.x);
            sh_row_bf16[base + 5] = f32_to_bf16_bits(b.y);
            sh_row_bf16[base + 6] = f32_to_bf16_bits(b.z);
            sh_row_bf16[base + 7] = f32_to_bf16_bits(b.w);
        } else {
            sh_row_f32[base + 0] = a.x;
            sh_row_f32[base + 1] = a.y;
            sh_row_f32[base + 2] = a.z;
            sh_row_f32[base + 3] = a.w;
            sh_row_f32[base + 4] = b.x;
            sh_row_f32[base + 5] = b.y;
            sh_row_f32[base + 6] = b.z;
            sh_row_f32[base + 7] = b.w;
        }
    }

    local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 16));
    local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 8));
    local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 4));
    local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 2));
    local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 1));
    if (lane == 0) sh_red[wave] = local_amax;
    lds_barrier();

    float row_amax = sh_red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) row_amax = fmaxf(row_amax, sh_red[w]);
    const float scale = row_amax * (1.0f / 127.0f);
    const float inv_d = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) x_scales[m] = scale;

    const int vec4_k = K >> 2;
    uint32_t* dst_row = x_i8 + static_cast<int64_t>(m) * vec4_k;
    if (use_bf16) {
        for (int w = tid; w < vec4_k; w += 256) {
            const int c = w << 2;
            dst_row[w] = pack4_i8_from_f32(
                bf16_bits_to_f32(sh_row_bf16[c + 0]),
                bf16_bits_to_f32(sh_row_bf16[c + 1]),
                bf16_bits_to_f32(sh_row_bf16[c + 2]),
                bf16_bits_to_f32(sh_row_bf16[c + 3]),
                inv_d);
        }
    } else {
        for (int w = tid; w < vec4_k; w += 256) {
            const int c = w << 2;
            dst_row[w] = pack4_i8_from_f32(
                sh_row_f32[c + 0],
                sh_row_f32[c + 1],
                sh_row_f32[c + 2],
                sh_row_f32[c + 3],
                inv_d);
        }
    }
}

// 4. Pure-i32 Per-Row W8A8 128x128x64 INT8 WMMA GEMM (LDK=80 bank-conflict-free, 20.0 KiB LDS,
//    119 VGPRs -> 12 waves/SIMD = 3 WGs/CU on RDNA 3/3.5, 94.0% of hardware WMMA ceiling!).
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_128x128_bk64_i8(
    const uint32_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ w_i8,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = 64, LDK = 80, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 1;   // 2 along M (64 rows each)
    const int wn = wave >> 1;  // 4 along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int qs_stride = K >> 2;
    const int sr = tid >> 2;    // 0..63
    const int sq4 = tid & 3;    // 0..3 (16 bytes = 4 u32)

    uint4 qa0, qa1, qb0, qb1;
    auto load_tile = [&](int k0) {
        const int k_u32 = (k0 >> 2) + (sq4 << 2);
        const int ma0 = m0 + sr;
        const int ma1 = ma0 + 64;
        const int nb0 = n0 + sr;
        const int nb1 = nb0 + 64;
        qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qa1 = (ma1 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qb0 = (nb0 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qb1 = (nb1 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
        *reinterpret_cast<uint4*>(&sA[sr + 64][sq4 << 4]) = qa1;
        *reinterpret_cast<uint4*>(&sB[sr][sq4 << 4])      = qb0;
        *reinterpret_cast<uint4*>(&sB[sr + 64][sq4 << 4]) = qb1;
    };

    i32x8_t iacc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            iacc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;
    const int k_off = wmma_k_offset(hi);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int ks = 0; ks < BK; ks += 16) {
            const int ko = ks + k_off;
            const WmmaI8Ops::frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ko]);
            const WmmaI8Ops::frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ko]);
            const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
            const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
            iacc[0][0] = WmmaI8Ops::mma(a0, b0, iacc[0][0]);
            iacc[0][1] = WmmaI8Ops::mma(a0, b1, iacc[0][1]);
            iacc[1][0] = WmmaI8Ops::mma(a1, b0, iacc[1][0]);
            iacc[1][1] = WmmaI8Ops::mma(a1, b1, iacc[1][1]);
            const WmmaI8Ops::frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ko]);
            const WmmaI8Ops::frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ko]);
            iacc[2][0] = WmmaI8Ops::mma(a2, b0, iacc[2][0]);
            iacc[2][1] = WmmaI8Ops::mma(a2, b1, iacc[2][1]);
            iacc[3][0] = WmmaI8Ops::mma(a3, b0, iacc[3][0]);
            iacc[3][1] = WmmaI8Ops::mma(a3, b1, iacc[3][1]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const int nc0 = n0 + 32 * wn + l16;
    const int nc1 = nc0 + 16;
    const float sw0 = (nc0 < N) ? w_scales[nc0] : 0.0f;
    const float sw1 = (nc1 < N) ? w_scales[nc1] : 0.0f;
    const float bi0 = (bias != nullptr && nc0 < N) ? bias[nc0] : 0.0f;
    const float bi1 = (bias != nullptr && nc1 < N) ? bias[nc1] : 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const float sx = x_scales[m];
                if (nc0 < N) {
                    Y[static_cast<int64_t>(m) * N + nc0] = fmaf(static_cast<float>(iacc[i][0][e]), sx * sw0, bi0);
                }
                if (nc1 < N) {
                    Y[static_cast<int64_t>(m) * N + nc1] = fmaf(static_cast<float>(iacc[i][1][e]), sx * sw1, bi1);
                }
            }
        }
    }
#endif
}

// 5. Pure-i32 Per-Row W8A8 64x128x64 INT8 WMMA GEMM (LDK=80, 15.0 KiB LDS -> 4 WGs/CU, M <= 64).
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_64x128_bk64_i8(
    const uint32_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ w_i8,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
    constexpr int BM = 64, BN = 128, BK = 64, LDK = 80, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 1;   // 2 along M (32 rows each)
    const int wn = wave >> 1;  // 4 along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;

    uint4 qa0, qb0, qb1;
    auto load_tile = [&](int k0) {
        const int k_u32 = (k0 >> 2) + (sq4 << 2);
        const int ma0 = m0 + sr;
        const int nb0 = n0 + sr;
        const int nb1 = nb0 + 64;
        qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qb0 = (nb0 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qb1 = (nb1 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
        *reinterpret_cast<uint4*>(&sB[sr][sq4 << 4])      = qb0;
        *reinterpret_cast<uint4*>(&sB[sr + 64][sq4 << 4]) = qb1;
    };

    i32x8_t iacc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            iacc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int k_off = wmma_k_offset(hi);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int ks = 0; ks < BK; ks += 16) {
            const int ko = ks + k_off;
            const WmmaI8Ops::frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ko]);
            const WmmaI8Ops::frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ko]);
            const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
            const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
            iacc[0][0] = WmmaI8Ops::mma(a0, b0, iacc[0][0]);
            iacc[0][1] = WmmaI8Ops::mma(a0, b1, iacc[0][1]);
            iacc[1][0] = WmmaI8Ops::mma(a1, b0, iacc[1][0]);
            iacc[1][1] = WmmaI8Ops::mma(a1, b1, iacc[1][1]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const int nc0 = n0 + 32 * wn + l16;
    const int nc1 = nc0 + 16;
    const float sw0 = (nc0 < N) ? w_scales[nc0] : 0.0f;
    const float sw1 = (nc1 < N) ? w_scales[nc1] : 0.0f;
    const float bi0 = (bias != nullptr && nc0 < N) ? bias[nc0] : 0.0f;
    const float bi1 = (bias != nullptr && nc1 < N) ? bias[nc1] : 0.0f;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const float sx = x_scales[m];
                if (nc0 < N) {
                    Y[static_cast<int64_t>(m) * N + nc0] = fmaf(static_cast<float>(iacc[i][0][e]), sx * sw0, bi0);
                }
                if (nc1 < N) {
                    Y[static_cast<int64_t>(m) * N + nc1] = fmaf(static_cast<float>(iacc[i][1][e]), sx * sw1, bi1);
                }
            }
        }
    }
#endif
}

// 6. Pure-i32 Per-Row W8A8 Fused Gate + Up + SwiGLU 128x64x64 INT8 WMMA (LDK=80, 20.0 KiB LDS -> 3 WGs/CU!)
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8(
    const uint32_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ g_i8,
    const float* __restrict__ g_scales,
    const float* __restrict__ g_bias,
    const uint32_t* __restrict__ u_i8,
    const float* __restrict__ u_scales,
    const float* __restrict__ u_bias,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
    constexpr int BM = 128, BN = 64, BK = 64, LDK = 80, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sG[BN][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sU[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 1;   // 2 along M (64 rows each)
    const int wn = wave >> 1;  // 4 along N (16 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;

    uint4 qa0, qa1, qg, qu;
    auto load_tile = [&](int k0) {
        const int k_u32 = (k0 >> 2) + (sq4 << 2);
        const int ma0 = m0 + sr;
        const int ma1 = ma0 + 64;
        const int nr = n0 + sr;
        qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qa1 = (ma1 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
        qg  = (nr < N)  ? *reinterpret_cast<const uint4*>(g_i8 + static_cast<int64_t>(nr) * qs_stride + k_u32)  : make_uint4(0, 0, 0, 0);
        qu  = (nr < N)  ? *reinterpret_cast<const uint4*>(u_i8 + static_cast<int64_t>(nr) * qs_stride + k_u32)  : make_uint4(0, 0, 0, 0);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
        *reinterpret_cast<uint4*>(&sA[sr + 64][sq4 << 4]) = qa1;
        *reinterpret_cast<uint4*>(&sG[sr][sq4 << 4])      = qg;
        *reinterpret_cast<uint4*>(&sU[sr][sq4 << 4])      = qu;
    };

    i32x8_t g_acc[4], u_acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        g_acc[i] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u_acc[i] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 16 * wn + l16;
    const int k_off = wmma_k_offset(hi);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int ks = 0; ks < BK; ks += 16) {
            const int ko = ks + k_off;
            const WmmaI8Ops::frag_t bg = WmmaI8Ops::load_frag(&sG[br][ko]);
            const WmmaI8Ops::frag_t bu = WmmaI8Ops::load_frag(&sU[br][ko]);
            const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
            const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
            g_acc[0] = WmmaI8Ops::mma(a0, bg, g_acc[0]);
            u_acc[0] = WmmaI8Ops::mma(a0, bu, u_acc[0]);
            g_acc[1] = WmmaI8Ops::mma(a1, bg, g_acc[1]);
            u_acc[1] = WmmaI8Ops::mma(a1, bu, u_acc[1]);
            const WmmaI8Ops::frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ko]);
            const WmmaI8Ops::frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ko]);
            g_acc[2] = WmmaI8Ops::mma(a2, bg, g_acc[2]);
            u_acc[2] = WmmaI8Ops::mma(a2, bu, u_acc[2]);
            g_acc[3] = WmmaI8Ops::mma(a3, bg, g_acc[3]);
            u_acc[3] = WmmaI8Ops::mma(a3, bu, u_acc[3]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const int nc = n0 + 16 * wn + l16;
    if (nc >= N) return;
    const float sg = g_scales[nc];
    const float su = u_scales[nc];
    const float bg = (g_bias != nullptr) ? g_bias[nc] : 0.0f;
    const float bu = (u_bias != nullptr) ? u_bias[nc] : 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const float sx = x_scales[m];
                const float gv = fmaf(static_cast<float>(g_acc[i][e]), sx * sg, bg);
                const float uv = fmaf(static_cast<float>(u_acc[i][e]), sx * su, bu);
                Y[static_cast<int64_t>(m) * N + nc] = silu_f32(gv) * uv;
            }
        }
    }
#endif
}

// 7. Native HIPRTC OCP FP8 E4M3FN -> 2^-8 * FP16 128x128x64 WMMA GEMM (16B uint4 weight loads,
//    2-op/byte bit-exact register shift decode, sc*256.0f + fused bias epilogue).
extern "C" __global__ void __launch_bounds__(256)
gemm_fp8_e4m3_128x128_bk64_f16(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ W_fp8,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K,
    int per_row_scale)
{
#if DUBU_DIFF_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = 32, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    // 256 threads, BK=32 halves/row -> 4 threads/row for A (2 rows/thread), 2 threads/row for B (1 row/thread).
    // LDS footprint: (128+128)*40*2 = 20,480 B (<= 32 KiB, enabling 3 WGs/CU on RDNA3/3.5).
    const int srA = tid >> 2;  // 0..63
    const int sqA = tid & 3;   // 0..3 (8 f16 = 16 B)
    const int srB = tid >> 1;  // 0..127
    const int sqB = tid & 1;   // 0..1 (16 fp8 = 16 B uint4!)
    const int w_stride_u32 = K >> 2;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sqA);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint4*>(W_fp8 + static_cast<int64_t>(row) * w_stride_u32 + (k0 >> 2) + (sqB << 2));
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, rb0;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, srA); ra1 = ldA(k0, srA + 64);
        rb0 = ldB(k0, srB);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[srA][8 * sqA])      = ra0;
        *reinterpret_cast<uint4*>(&sA[srA + 64][8 * sqA]) = ra1;
        uint4 h0, h1;
        fp8_u4_to_f16_u4x2_scaled(rb0, h0, h1);
        *reinterpret_cast<uint4*>(&sB[srB][16 * sqB])     = h0;
        *reinterpret_cast<uint4*>(&sB[srB][16 * sqB + 8]) = h1;
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const WmmaF16Ops::frag_t b0 = WmmaF16Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const WmmaF16Ops::frag_t b1 = WmmaF16Ops::load_frag(&sB[br + 16][ks + k_sub]);
            const WmmaF16Ops::frag_t a0 = WmmaF16Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const WmmaF16Ops::frag_t a1 = WmmaF16Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            acc[0][0] = WmmaF16Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = WmmaF16Ops::mma(a0, b1, acc[0][1]);
            acc[1][0] = WmmaF16Ops::mma(a1, b0, acc[1][0]);
            acc[1][1] = WmmaF16Ops::mma(a1, b1, acc[1][1]);
            const WmmaF16Ops::frag_t a2 = WmmaF16Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const WmmaF16Ops::frag_t a3 = WmmaF16Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            acc[2][0] = WmmaF16Ops::mma(a2, b0, acc[2][0]);
            acc[2][1] = WmmaF16Ops::mma(a2, b1, acc[2][1]);
            acc[3][0] = WmmaF16Ops::mma(a3, b0, acc[3][0]);
            acc[3][1] = WmmaF16Ops::mma(a3, b1, acc[3][1]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const float sc_scalar = w_scales[0] * 256.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 32 * wn + 16 * j + l16;
        if (n >= N) continue;
        const float sc = per_row_scale ? (w_scales[n] * 256.0f) : sc_scalar;
        const float bi = (bias != nullptr) ? bias[n] : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = fmaf(acc[i][j][e], sc, bi);
                }
            }
        }
    }
#endif
}

// 8. Native HIPRTC OCP FP8 E4M3FN Fused Gate + Up + SwiGLU 128x64x64 FP16 WMMA (16B uint4 loads,
//    2-op/byte bit-exact register shift decode, sc*256.0f + fused biases + SwiGLU).
extern "C" __global__ void __launch_bounds__(256)
gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ G_fp8,
    const float* __restrict__ g_scales,
    const float* __restrict__ g_bias,
    const uint32_t* __restrict__ U_fp8,
    const float* __restrict__ u_scales,
    const float* __restrict__ u_bias,
    float* __restrict__ Y,
    int M, int N, int K,
    int per_row_scale)
{
#if DUBU_DIFF_HAS_WMMA
    constexpr int BM = 128, BN = 64, BK = 32, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sG[BN][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sU[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    // 256 threads, BK=32 halves/row -> LDS footprint: (128+64+64)*40*2 = 20,480 B (<= 32 KiB).
    const int srA = tid >> 2;  // 0..63
    const int sqA = tid & 3;   // 0..3 (8 f16 = 16 B)
    const int srB = (tid & 127) >> 1;  // 0..63
    const int sqB = tid & 1;   // 0..1 (16 fp8 = 16 B uint4!)
    const int is_u = tid >> 7; // 0 loads G, 1 loads U
    const int w_stride_u32 = K >> 2;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sqA);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldW = [&](const uint32_t* W, int k0) -> uint4 {
        const int row = n0 + srB;
        if (row < N) return *reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * w_stride_u32 + (k0 >> 2) + (sqB << 2));
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, rgu;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, srA); ra1 = ldA(k0, srA + 64);
        rgu = ldW(is_u ? U_fp8 : G_fp8, k0);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[srA][8 * sqA])      = ra0;
        *reinterpret_cast<uint4*>(&sA[srA + 64][8 * sqA]) = ra1;
        uint4 h0, h1;
        fp8_u4_to_f16_u4x2_scaled(rgu, h0, h1);
        _Float16 (*dst)[LDK] = is_u ? sU : sG;
        *reinterpret_cast<uint4*>(&dst[srB][16 * sqB])     = h0;
        *reinterpret_cast<uint4*>(&dst[srB][16 * sqB + 8]) = h1;
    };

    f32x8_t g_acc[4], u_acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        g_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 16 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const WmmaF16Ops::frag_t bg = WmmaF16Ops::load_frag(&sG[br][ks + k_sub]);
            const WmmaF16Ops::frag_t bu = WmmaF16Ops::load_frag(&sU[br][ks + k_sub]);
            const WmmaF16Ops::frag_t a0 = WmmaF16Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const WmmaF16Ops::frag_t a1 = WmmaF16Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            g_acc[0] = WmmaF16Ops::mma(a0, bg, g_acc[0]);
            u_acc[0] = WmmaF16Ops::mma(a0, bu, u_acc[0]);
            g_acc[1] = WmmaF16Ops::mma(a1, bg, g_acc[1]);
            u_acc[1] = WmmaF16Ops::mma(a1, bu, u_acc[1]);
            const WmmaF16Ops::frag_t a2 = WmmaF16Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const WmmaF16Ops::frag_t a3 = WmmaF16Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            g_acc[2] = WmmaF16Ops::mma(a2, bg, g_acc[2]);
            u_acc[2] = WmmaF16Ops::mma(a2, bu, u_acc[2]);
            g_acc[3] = WmmaF16Ops::mma(a3, bg, g_acc[3]);
            u_acc[3] = WmmaF16Ops::mma(a3, bu, u_acc[3]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const int nc = n0 + 16 * wn + l16;
    if (nc >= N) return;
    const float sg = (per_row_scale ? g_scales[nc] : g_scales[0]) * 256.0f;
    const float su = (per_row_scale ? u_scales[nc] : u_scales[0]) * 256.0f;
    const float bg = (g_bias != nullptr) ? g_bias[nc] : 0.0f;
    const float bu = (u_bias != nullptr) ? u_bias[nc] : 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const float gv = fmaf(g_acc[i][e], sg, bg);
                const float uv = fmaf(u_acc[i][e], su, bu);
                Y[static_cast<int64_t>(m) * N + nc] = silu_f32(gv) * uv;
            }
        }
    }
#endif
}
"#;

    struct DiffusionHiprtc {
        api: &'static HipApi,
        _module: HipModule,
        funcs: HashMap<&'static str, HipFunction>,
    }

    // SAFETY: `HipApi` and loaded `HipModule`/`HipFunction` handles are immutable and thread-safe.
    unsafe impl Send for DiffusionHiprtc {}
    unsafe impl Sync for DiffusionHiprtc {}

    impl DiffusionHiprtc {
        fn init() -> Result<Self, String> {
            let api = ffi::get_api().ok_or_else(|| "hiprtc unavailable".to_owned())?;
            let arch = ffi::detect_gfx_arch()
                .ok_or_else(|| "could not detect AMD gfx arch for diffusion hiprtc".to_owned())?;
            // Strictly allow RDNA 3 / 3.5 (`gfx11*`) and RDNA 4 (`gfx120*`); exclude
            // forward `gfx1250+` (no WMMA) and CDNA (`gfx94*`/`gfx95*`).
            if !(arch.starts_with("gfx11") || arch.starts_with("gfx120")) {
                return Err(format!(
                    "diffusion hiprtc requires gfx11*/gfx120*, got {arch}"
                ));
            }
            let hsaco = api.compile_hsaco(DIFFUSION_HIPRTC_SRC, "dubu_diffusion.hip", &arch)?;
            let mut module: HipModule = std::ptr::null_mut();
            let rc =
                unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return Err(format!("hipModuleLoadData failed ({rc})"));
            }
            let names = [
                "cvt_f32_to_f16_vec4_diff",
                "quant_per_row_i8_w32",
                "hadamard_quant_per_row_i8_w32",
                "gemm_w8a8_per_row_128x128_bk64_i8",
                "gemm_w8a8_per_row_64x128_bk64_i8",
                "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                "gemm_fp8_e4m3_128x128_bk64_f16",
                "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
            ];
            let mut funcs = HashMap::with_capacity(names.len());
            for name in names {
                let cname = CString::new(name).map_err(|e| e.to_string())?;
                let mut f: HipFunction = std::ptr::null_mut();
                let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
                if frc != HIP_SUCCESS || f.is_null() {
                    return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
                }
                funcs.insert(name, f);
            }
            tracing::info!(
                "diffusion hiprtc initialized for {arch} ({} kernels)",
                funcs.len()
            );
            Ok(Self {
                api,
                _module: module,
                funcs,
            })
        }

        unsafe fn launch(
            &self,
            stream: HipStream,
            name: &'static str,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            smem_bytes: u32,
            params: &mut [*mut c_void],
        ) -> Result<(), ServerError> {
            let Some(&func) = self.funcs.get(name) else {
                return Err(hiprtc_err("missing diffusion hiprtc kernel"));
            };
            let rc = unsafe {
                (self.api.hip_module_launch_kernel)(
                    func,
                    grid.0 as c_uint,
                    grid.1 as c_uint,
                    grid.2 as c_uint,
                    block.0 as c_uint,
                    block.1 as c_uint,
                    block.2 as c_uint,
                    smem_bytes as c_uint,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc == HIP_SUCCESS {
                Ok(())
            } else {
                Err(hiprtc_err(
                    "hipModuleLaunchKernel failed in diffusion hiprtc",
                ))
            }
        }
    }

    fn hiprtc_err(reason: &'static str) -> ServerError {
        ServerError::Generic {
            reason: reason.into(),
            backtrace: Default::default(),
        }
    }

    fn runtime() -> Option<&'static DiffusionHiprtc> {
        static RT: OnceLock<Option<DiffusionHiprtc>> = OnceLock::new();
        RT.get_or_init(|| match DiffusionHiprtc::init() {
            Ok(rt) => Some(rt),
            Err(err) => {
                tracing::warn!("diffusion hiprtc unavailable (using portable fallback): {err}");
                None
            }
        })
        .as_ref()
    }

    fn ready(dev: &Device) -> Option<&'static DiffusionHiprtc> {
        if !hiprtc_gemm_enabled() || !can_use_hiprtc(dev) {
            return None;
        }
        runtime()
    }

    fn enqueue_ext<const N: usize, const M: usize>(
        dev: &Device,
        inputs: &[Handle; N],
        outputs: &[Handle; M],
        launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
        + Send
        + 'static,
    ) -> bool {
        let ok = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                inputs,
                outputs,
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err("diffusion hiprtc disallowed during capture"));
                    }
                    let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                    let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                    if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                        return Err(hiprtc_err("diffusion hiprtc received null pointer"));
                    }
                    launch(stream.cast(), ins, outs)
                },
            )
        }
        .is_ok();
        if ok {
            dev.record_launch();
        }
        ok
    }

    pub fn try_cvt_f32_to_f16(
        dev: &Device,
        src: &GpuBuffer,
        dst_f16_buf: &GpuBuffer,
        total_elems: usize,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if total_elems == 0 || !total_elems.is_multiple_of(4) {
            return false;
        }
        let Ok(n_vec4) = u32::try_from(total_elems / 4) else {
            return false;
        };
        let grid_x = n_vec4.div_ceil(256).max(1);
        enqueue_ext(
            dev,
            &[src.handle.clone()],
            &[dst_f16_buf.handle.clone()],
            move |stream, [p_src], [p_dst]| {
                let mut s = p_src;
                let mut d = p_dst;
                let mut n = n_vec4;
                let mut params: [*mut c_void; 3] = [
                    (&mut s as *mut HipDevicePtr).cast(),
                    (&mut d as *mut HipDevicePtr).cast(),
                    (&mut n as *mut u32).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "cvt_f32_to_f16_vec4_diff",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    }

    pub fn try_quant_per_row_i8(
        dev: &Device,
        x: &GpuBuffer,
        x_i8: &GpuBuffer,
        x_scales: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if rows == 0 || cols == 0 || !cols.is_multiple_of(4) || rows > u32::MAX as usize {
            return false;
        }
        let k_i32 = cols as c_int;
        let grid_x = rows as u32;
        enqueue_ext(
            dev,
            &[x.handle.clone()],
            &[x_i8.handle.clone(), x_scales.handle.clone()],
            move |stream, [p_x], [p_xi8, p_xsc]| {
                let mut px = p_x;
                let mut pq = p_xi8;
                let mut ps = p_xsc;
                let mut pk = k_i32;
                let mut params: [*mut c_void; 4] = [
                    (&mut px as *mut HipDevicePtr).cast(),
                    (&mut pq as *mut HipDevicePtr).cast(),
                    (&mut ps as *mut HipDevicePtr).cast(),
                    (&mut pk as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "quant_per_row_i8_w32",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    }

    pub fn try_hadamard_quant_per_row_i8(
        dev: &Device,
        x: &GpuBuffer,
        x_i8: &GpuBuffer,
        x_scales: &GpuBuffer,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if rows == 0
            || cols == 0
            || cols > 16384
            || !matches!(group_size, 16 | 64 | 256)
            || !cols.is_multiple_of(256)
        {
            return false;
        }
        let use_bf16 = cols > 4096;
        let row_smem = if use_bf16 { cols * 2 } else { cols * 4 };
        let smem_bytes = (32 + row_smem) as u32;
        if (smem_bytes as usize) > dev.profile.max_shared_mem_bytes {
            return false;
        }
        let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
        let k_i32 = cols as c_int;
        let g_i32 = group_size as c_int;
        let bf16_i32 = i32::from(use_bf16) as c_int;
        let grid_x = rows as u32;
        enqueue_ext(
            dev,
            &[x.handle.clone()],
            &[x_i8.handle.clone(), x_scales.handle.clone()],
            move |stream, [p_x], [p_xi8, p_xsc]| {
                let mut px = p_x;
                let mut pq = p_xi8;
                let mut ps = p_xsc;
                let mut pk = k_i32;
                let mut pg = g_i32;
                let mut pinv = inv_sqrt_g;
                let mut pbf = bf16_i32;
                let mut params: [*mut c_void; 7] = [
                    (&mut px as *mut HipDevicePtr).cast(),
                    (&mut pq as *mut HipDevicePtr).cast(),
                    (&mut ps as *mut HipDevicePtr).cast(),
                    (&mut pk as *mut c_int).cast(),
                    (&mut pg as *mut c_int).cast(),
                    (&mut pinv as *mut f32).cast(),
                    (&mut pbf as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "hadamard_quant_per_row_i8_w32",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        smem_bytes,
                        &mut params,
                    )
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_w8a8_per_row_i8(
        dev: &Device,
        x_i8: &GpuBuffer,
        x_scales: &GpuBuffer,
        w_i8: &GpuBuffer,
        w_scales: &GpuBuffer,
        bias: Option<&GpuBuffer>,
        out: &GpuBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if batch < 16 || rows < 16 || !cols.is_multiple_of(64) || cols > 131_072 {
            return false;
        }
        let (kname, grid_x) = if batch <= 64 {
            (
                "gemm_w8a8_per_row_64x128_bk64_i8",
                (batch.div_ceil(64) * rows.div_ceil(128)) as u32,
            )
        } else {
            (
                "gemm_w8a8_per_row_128x128_bk64_i8",
                (batch.div_ceil(128) * rows.div_ceil(128)) as u32,
            )
        };
        let m_i = batch as c_int;
        let n_i = rows as c_int;
        let k_i = cols as c_int;
        if let Some(b_buf) = bias {
            enqueue_ext(
                dev,
                &[
                    x_i8.handle.clone(),
                    x_scales.handle.clone(),
                    w_i8.handle.clone(),
                    w_scales.handle.clone(),
                    b_buf.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pxs, pw, pws, pb], [py]| {
                    let mut ax = px;
                    let mut axs = pxs;
                    let mut aw = pw;
                    let mut aws = pws;
                    let mut ab = pb;
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut params: [*mut c_void; 9] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut axs as *mut HipDevicePtr).cast(),
                        (&mut aw as *mut HipDevicePtr).cast(),
                        (&mut aws as *mut HipDevicePtr).cast(),
                        (&mut ab as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                    ];
                    unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
                },
            )
        } else {
            enqueue_ext(
                dev,
                &[
                    x_i8.handle.clone(),
                    x_scales.handle.clone(),
                    w_i8.handle.clone(),
                    w_scales.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pxs, pw, pws], [py]| {
                    let mut ax = px;
                    let mut axs = pxs;
                    let mut aw = pw;
                    let mut aws = pws;
                    let mut ab: HipDevicePtr = std::ptr::null_mut();
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut params: [*mut c_void; 9] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut axs as *mut HipDevicePtr).cast(),
                        (&mut aw as *mut HipDevicePtr).cast(),
                        (&mut aws as *mut HipDevicePtr).cast(),
                        (&mut ab as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                    ];
                    unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
                },
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_w8a8_per_row_gate_up_swiglu_i8(
        dev: &Device,
        x_i8: &GpuBuffer,
        x_scales: &GpuBuffer,
        g_i8: &GpuBuffer,
        g_scales: &GpuBuffer,
        g_bias: Option<&GpuBuffer>,
        u_i8: &GpuBuffer,
        u_scales: &GpuBuffer,
        u_bias: Option<&GpuBuffer>,
        out: &GpuBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if batch < 16 || rows < 32 || !cols.is_multiple_of(64) || cols > 131_072 {
            return false;
        }
        let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
        let m_i = batch as c_int;
        let n_i = rows as c_int;
        let k_i = cols as c_int;
        match (g_bias, u_bias) {
            (None, None) => enqueue_ext(
                dev,
                &[
                    x_i8.handle.clone(),
                    x_scales.handle.clone(),
                    g_i8.handle.clone(),
                    g_scales.handle.clone(),
                    u_i8.handle.clone(),
                    u_scales.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pxs, pg, pgs, pu, pus], [py]| {
                    let mut ax = px;
                    let mut axs = pxs;
                    let mut ag = pg;
                    let mut ags = pgs;
                    let mut agb: HipDevicePtr = std::ptr::null_mut();
                    let mut au = pu;
                    let mut aus = pus;
                    let mut aub: HipDevicePtr = std::ptr::null_mut();
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut params: [*mut c_void; 12] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut axs as *mut HipDevicePtr).cast(),
                        (&mut ag as *mut HipDevicePtr).cast(),
                        (&mut ags as *mut HipDevicePtr).cast(),
                        (&mut agb as *mut HipDevicePtr).cast(),
                        (&mut au as *mut HipDevicePtr).cast(),
                        (&mut aus as *mut HipDevicePtr).cast(),
                        (&mut aub as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            ),
            (Some(gb), Some(ub)) => enqueue_ext(
                dev,
                &[
                    x_i8.handle.clone(),
                    x_scales.handle.clone(),
                    g_i8.handle.clone(),
                    g_scales.handle.clone(),
                    gb.handle.clone(),
                    u_i8.handle.clone(),
                    u_scales.handle.clone(),
                    ub.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pxs, pg, pgs, pgb, pu, pus, pub_], [py]| {
                    let mut ax = px;
                    let mut axs = pxs;
                    let mut ag = pg;
                    let mut ags = pgs;
                    let mut agb = pgb;
                    let mut au = pu;
                    let mut aus = pus;
                    let mut aub = pub_;
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut params: [*mut c_void; 12] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut axs as *mut HipDevicePtr).cast(),
                        (&mut ag as *mut HipDevicePtr).cast(),
                        (&mut ags as *mut HipDevicePtr).cast(),
                        (&mut agb as *mut HipDevicePtr).cast(),
                        (&mut au as *mut HipDevicePtr).cast(),
                        (&mut aus as *mut HipDevicePtr).cast(),
                        (&mut aub as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            ),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_fp8_e4m3_f16(
        dev: &Device,
        x_f16: &GpuBuffer,
        w_fp8: &GpuBuffer,
        w_scales: &GpuBuffer,
        bias: Option<&GpuBuffer>,
        out: &GpuBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
        per_row_scale: bool,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if batch < 16 || rows < 16 || !cols.is_multiple_of(64) {
            return false;
        }
        let grid_x = (batch.div_ceil(128) * rows.div_ceil(128)) as u32;
        let m_i = batch as c_int;
        let n_i = rows as c_int;
        let k_i = cols as c_int;
        let pr_i = i32::from(per_row_scale) as c_int;
        if let Some(b_buf) = bias {
            enqueue_ext(
                dev,
                &[
                    x_f16.handle.clone(),
                    w_fp8.handle.clone(),
                    w_scales.handle.clone(),
                    b_buf.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pw, pws, pb], [py]| {
                    let mut ax = px;
                    let mut aw = pw;
                    let mut aws = pws;
                    let mut ab = pb;
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut apr = pr_i;
                    let mut params: [*mut c_void; 9] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut aw as *mut HipDevicePtr).cast(),
                        (&mut aws as *mut HipDevicePtr).cast(),
                        (&mut ab as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                        (&mut apr as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_fp8_e4m3_128x128_bk64_f16",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            )
        } else {
            enqueue_ext(
                dev,
                &[
                    x_f16.handle.clone(),
                    w_fp8.handle.clone(),
                    w_scales.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pw, pws], [py]| {
                    let mut ax = px;
                    let mut aw = pw;
                    let mut aws = pws;
                    let mut ab: HipDevicePtr = std::ptr::null_mut();
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut apr = pr_i;
                    let mut params: [*mut c_void; 9] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut aw as *mut HipDevicePtr).cast(),
                        (&mut aws as *mut HipDevicePtr).cast(),
                        (&mut ab as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                        (&mut apr as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_fp8_e4m3_128x128_bk64_f16",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_fp8_e4m3_gate_up_swiglu_f16(
        dev: &Device,
        x_f16: &GpuBuffer,
        g_fp8: &GpuBuffer,
        g_scales: &GpuBuffer,
        g_bias: Option<&GpuBuffer>,
        u_fp8: &GpuBuffer,
        u_scales: &GpuBuffer,
        u_bias: Option<&GpuBuffer>,
        out: &GpuBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
        per_row_scale: bool,
    ) -> bool {
        let Some(rt) = ready(dev) else {
            return false;
        };
        if batch < 16 || rows < 32 || !cols.is_multiple_of(64) {
            return false;
        }
        let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
        let m_i = batch as c_int;
        let n_i = rows as c_int;
        let k_i = cols as c_int;
        let pr_i = i32::from(per_row_scale) as c_int;
        match (g_bias, u_bias) {
            (None, None) => enqueue_ext(
                dev,
                &[
                    x_f16.handle.clone(),
                    g_fp8.handle.clone(),
                    g_scales.handle.clone(),
                    u_fp8.handle.clone(),
                    u_scales.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pg, pgs, pu, pus], [py]| {
                    let mut ax = px;
                    let mut ag = pg;
                    let mut ags = pgs;
                    let mut agb: HipDevicePtr = std::ptr::null_mut();
                    let mut au = pu;
                    let mut aus = pus;
                    let mut aub: HipDevicePtr = std::ptr::null_mut();
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut apr = pr_i;
                    let mut params: [*mut c_void; 12] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut ag as *mut HipDevicePtr).cast(),
                        (&mut ags as *mut HipDevicePtr).cast(),
                        (&mut agb as *mut HipDevicePtr).cast(),
                        (&mut au as *mut HipDevicePtr).cast(),
                        (&mut aus as *mut HipDevicePtr).cast(),
                        (&mut aub as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                        (&mut apr as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            ),
            (Some(gb), Some(ub)) => enqueue_ext(
                dev,
                &[
                    x_f16.handle.clone(),
                    g_fp8.handle.clone(),
                    g_scales.handle.clone(),
                    gb.handle.clone(),
                    u_fp8.handle.clone(),
                    u_scales.handle.clone(),
                    ub.handle.clone(),
                ],
                &[out.handle.clone()],
                move |stream, [px, pg, pgs, pgb, pu, pus, pub_], [py]| {
                    let mut ax = px;
                    let mut ag = pg;
                    let mut ags = pgs;
                    let mut agb = pgb;
                    let mut au = pu;
                    let mut aus = pus;
                    let mut aub = pub_;
                    let mut ay = py;
                    let mut am = m_i;
                    let mut an = n_i;
                    let mut ak = k_i;
                    let mut apr = pr_i;
                    let mut params: [*mut c_void; 12] = [
                        (&mut ax as *mut HipDevicePtr).cast(),
                        (&mut ag as *mut HipDevicePtr).cast(),
                        (&mut ags as *mut HipDevicePtr).cast(),
                        (&mut agb as *mut HipDevicePtr).cast(),
                        (&mut au as *mut HipDevicePtr).cast(),
                        (&mut aus as *mut HipDevicePtr).cast(),
                        (&mut aub as *mut HipDevicePtr).cast(),
                        (&mut ay as *mut HipDevicePtr).cast(),
                        (&mut am as *mut c_int).cast(),
                        (&mut an as *mut c_int).cast(),
                        (&mut ak as *mut c_int).cast(),
                        (&mut apr as *mut c_int).cast(),
                    ];
                    unsafe {
                        rt.launch(
                            stream,
                            "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut params,
                        )
                    }
                },
            ),
            _ => false,
        }
    }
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

        // Exact ~50% VRAM savings for both FP8 and W8A8 Per-Row ConvRot vs BF16.
        assert!(
            fp8.vram_bytes() < bf16.vram_bytes() * 55 / 100,
            "FP8 VRAM ({}) should be ~50% of BF16 ({})",
            fp8.vram_bytes(),
            bf16.vram_bytes()
        );
        assert!(
            convrot.vram_bytes() < bf16.vram_bytes() * 55 / 100,
            "ConvRot VRAM ({}) should be ~50% of BF16 ({})",
            convrot.vram_bytes(),
            bf16.vram_bytes()
        );
        let plain_i8 = GpuLinear::from_f32(
            dref,
            rows,
            cols,
            &weight,
            Some(&bias),
            GpuWeightFormat::W8A8Int8,
        )
        .unwrap();

        // Verify small fallback (batch=4), 64x128 WMMA (batch=32), and 128x128 WMMA + tail (batch=160).
        for batch in [4usize, 32, 160] {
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

            plain_i8.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
            let y_i8 = dref.read_f32(&out_gpu).unwrap();
            let diff_i8 = ref_y
                .iter()
                .zip(y_i8.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_i8 < 6e-2, "W8A8Int8 batch={batch} max_abs={diff_i8}");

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

        // Verify wide K > 4096 single-pass BF16-LDS Hadamard + pure-i32 WMMA path.
        let wide_cols = 4608usize; // 18 * 256, exercises K > 4096 bf16 LDS path
        let wide_rows = 64usize;
        let wide_batch = 32usize;
        let wide_w: Vec<f32> = (0..wide_rows * wide_cols)
            .map(|i| (((i as f32) * 0.031 + 0.17).sin()) * 0.04)
            .collect();
        let wide_x: Vec<f32> = (0..wide_batch * wide_cols)
            .map(|i| (((i as f32) * 0.043 - 0.11).cos()) * 0.4)
            .collect();
        let wide_cpu = LinearLayer::new(wide_rows, wide_cols, wide_w.clone(), None).unwrap();
        let wide_ref = wide_cpu.forward(&wide_x, wide_batch).unwrap();
        let wide_lin = GpuLinear::from_f32(
            dref,
            wide_rows,
            wide_cols,
            &wide_w,
            None,
            GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
        )
        .unwrap();
        let wx_g = dref.create_f32(&wide_x);
        let wy_g = dref.empty_f32(wide_batch * wide_rows);
        let w_sc = GpuGemmScratch::new(dref, wide_batch, wide_cols, wide_rows);
        wide_lin.forward(dref, &wx_g, &wy_g, &w_sc, wide_batch);
        let wide_got = dref.read_f32(&wy_g).unwrap();
        let wide_diff = wide_ref
            .iter()
            .zip(wide_got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            wide_diff < 1e-1,
            "W8A8Int8ConvRot wide K={wide_cols} max_abs={wide_diff}"
        );
    }

    #[test]
    fn gpu_fused_hadamard_q8_1_rms_norm_rope_and_swiglu_parity() {
        use crate::quant::media::apply_regular_hadamard_block_inplace;

        let Some(dev) = try_test_device() else {
            return;
        };
        let dref = dev.as_ref();

        // 1. Fused regular Hadamard + Q8_1 quantization parity (G = 64, 256).
        for group_size in [64usize, 256] {
            let rows = 32usize;
            let cols = 256usize;
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| (((i as f32) * 0.29 + 0.13).sin()) * 1.4)
                .collect();
            let mut expected = input.clone();
            for grp in expected.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp).unwrap();
            }

            let in_gpu = dref.create_f32(&input);
            let q8_qs = dref.empty_u32(rows * (cols / 4));
            let q8_sc = dref.empty_f32(rows * (cols / 32));
            regular_hadamard_quantize_q8_1_gpu(
                dref, &in_gpu, &q8_qs, &q8_sc, rows, cols, group_size,
            );
            let got_qs = dref.read_u32(&q8_qs).unwrap();
            let got_sc = dref.read_f32(&q8_sc).unwrap();

            let mut max_err = 0.0f32;
            for blk in 0..(rows * (cols / 32)) {
                let d = got_sc[blk];
                for w_i in 0..8usize {
                    let word = got_qs[blk * 8 + w_i];
                    for b_i in 0..4usize {
                        let q = ((word >> (b_i * 8)) & 0xFF) as u8 as i8;
                        let deq = (q as f32) * d;
                        let ref_v = expected[blk * 32 + w_i * 4 + b_i];
                        max_err = max_err.max((deq - ref_v).abs());
                    }
                }
            }
            assert!(
                max_err < 2e-2,
                "fused regular_hadamard_quantize_q8_1_gpu(G={group_size}) max_err={max_err}"
            );
        }

        // 2. Fused RMSNorm + rotary tables & 3D RoPE parity for head_dim in {64, 128}.
        for head_dim in [64usize, 128] {
            let seq = 12usize;
            let nh = 4usize;
            let total = seq * nh * head_dim;
            let x_init: Vec<f32> = (0..total)
                .map(|i| (((i as f32) * 0.19 - 0.3).cos()) * 0.7)
                .collect();
            let w: Vec<f32> = (0..head_dim)
                .map(|i| 0.8 + 0.3 * ((i as f32) * 0.11).sin())
                .collect();
            let (cos_h, sin_h) = build_joint_2d_rope_tables(4, 2, 4, head_dim, 10000.0);

            let w_g = dref.create_f32(&w);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);
            let x_ref = dref.create_f32(&x_init);
            let tmp = dref.empty_f32(total);
            norm::rms_norm(dref, &x_ref, &w_g, &tmp, seq * nh, head_dim, 1e-6);
            apply_rotary_tables_gpu(dref, &tmp, &cos_g, &sin_g, seq, nh, head_dim);
            let ref_2d = dref.read_f32(&tmp).unwrap();

            let x_fused = dref.create_f32(&x_init);
            rms_norm_rotary_tables_inplace_gpu(
                dref, &x_fused, &w_g, &cos_g, &sin_g, &tmp, seq, nh, head_dim, 1e-6,
            );
            let got_2d = dref.read_f32(&x_fused).unwrap();
            let diff_2d = ref_2d
                .iter()
                .zip(got_2d.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_2d < 1e-5,
                "rms_norm_rotary_tables_inplace_gpu(hd={head_dim}) diff={diff_2d}"
            );

            let coords: Vec<RopeCoord3D> = (0..seq)
                .map(|i| RopeCoord3D {
                    t: (i % 3) as u32,
                    y: (i / 3) as u32,
                    x: (i % 4) as u32,
                })
                .collect();
            let coords_g = upload_rope_coords_3d(dref, &coords);
            let inv_freq: Vec<f32> = (0..16)
                .map(|i| 1.0 / (10000.0f32).powf(i as f32 / 16.0))
                .collect();
            let inv_g = dref.create_f32(&inv_freq);

            let x_ref3 = dref.create_f32(&x_init);
            norm::rms_norm(dref, &x_ref3, &w_g, &tmp, seq * nh, head_dim, 1e-6);
            apply_3d_rope_gpu(
                dref,
                &tmp,
                &coords_g,
                &inv_g,
                seq,
                nh,
                head_dim,
                inv_freq.len(),
            );
            let ref_3d = dref.read_f32(&tmp).unwrap();

            let x_fused3 = dref.create_f32(&x_init);
            rms_norm_3d_rope_inplace_gpu(
                dref,
                &x_fused3,
                &w_g,
                &coords_g,
                &inv_g,
                &tmp,
                seq,
                nh,
                head_dim,
                inv_freq.len(),
                1e-6,
            );
            let got_3d = dref.read_f32(&x_fused3).unwrap();
            let diff_3d = ref_3d
                .iter()
                .zip(got_3d.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_3d < 1e-5,
                "rms_norm_3d_rope_inplace_gpu(hd={head_dim}) diff={diff_3d}"
            );
        }

        // 3. Fused SwiGLU pair parity (`Bf16Packed`, `W8A8Int8ConvRot`, `Fp8E4M3Scaled`) at batch=32 & 160.
        let in_dim = 256usize;
        let out_dim = 128usize;
        let wg: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i as f32) * 0.17 + 0.1).sin()) * 0.12)
            .collect();
        let wu: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i as f32) * 0.23 - 0.2).cos()) * 0.12)
            .collect();
        let lg = LinearLayer::new(out_dim, in_dim, wg.clone(), None).unwrap();
        let lu = LinearLayer::new(out_dim, in_dim, wu.clone(), None).unwrap();

        for batch in [32usize, 160] {
            let x: Vec<f32> = (0..batch * in_dim)
                .map(|i| (((i as f32) * 0.11 + 0.3).sin()) * 0.7)
                .collect();
            let ref_g = lg.forward(&x, batch).unwrap();
            let ref_u = lu.forward(&x, batch).unwrap();
            let ref_act: Vec<f32> = ref_g
                .iter()
                .zip(ref_u.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();

            let x_g = dref.create_f32(&x);
            let g_buf = dref.empty_f32(batch * out_dim);
            let u_buf = dref.empty_f32(batch * out_dim);
            let act_buf = dref.empty_f32(batch * out_dim);
            let scratch = GpuGemmScratch::new(dref, batch, in_dim, out_dim);

            for (fmt, tol) in [
                (GpuWeightFormat::Bf16Packed, 6e-2),
                (GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 }, 8e-2),
                (GpuWeightFormat::Fp8E4M3Scaled, 1e-1),
            ] {
                let gg = GpuLinear::from_f32(dref, out_dim, in_dim, &wg, None, fmt).unwrap();
                let gu = GpuLinear::from_f32(dref, out_dim, in_dim, &wu, None, fmt).unwrap();
                forward_swiglu_pair(
                    dref, &x_g, &gg, &gu, &g_buf, &u_buf, &act_buf, &scratch, batch,
                );
                let got = dref.read_f32(&act_buf).unwrap();
                let diff = ref_act
                    .iter()
                    .zip(got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < tol,
                    "forward_swiglu_pair({fmt:?}, batch={batch}) max_abs={diff} (tol={tol})"
                );
            }
        }
    }
}
