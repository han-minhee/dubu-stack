use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use dubu_core::{
    DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes, repack_q8_0_multi_bytes,
};
use dubu_gguf::{GgmlType, GgufFile, GgufWriter};
use dubu_kernels::lora::{
    LoraGpuDtype, lora_bgmv_batch_y_strided, lora_expand_add_strided, lora_fused_apply_y_strided,
    lora_moe_topk_fused, lora_packed_expand_2, lora_packed_expand_3, lora_shrink,
};
use dubu_kernels::{GpuBuffer, UmaDevice};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::arch::PackedMoeProj;
use crate::config::{ModelConfig, ModelError, Result};
use crate::scratch::WeightMatrix;

/// LoRA storage precision on GPU (`>= 16-bit` F16/BF16/F32).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoraDtype {
    F32,
    F16,
    Bf16,
}

impl LoraDtype {
    pub const fn to_gpu(self) -> LoraGpuDtype {
        match self {
            Self::F32 => LoraGpuDtype::F32,
            Self::F16 => LoraGpuDtype::F16,
            Self::Bf16 => LoraGpuDtype::Bf16,
        }
    }
}

impl FromStr for LoraDtype {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            other => Err(ModelError::Unsupported(format!(
                "unsupported LoRA dtype '{other}' (expected f16, bf16, or f32)"
            ))),
        }
    }
}

/// Execution strategy for LoRA evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LoraExecMode {
    #[default]
    Auto,
    Naive,
    ScaleFolded,
    FusedWave32,
    PackedMultiTarget,
    MultiLoraBgmv,
    MoeLoraFused,
    MergedQ8,
    MergedBf16,
}

impl LoraExecMode {
    pub fn is_merged(self) -> bool {
        matches!(self, Self::MergedQ8 | Self::MergedBf16)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Naive => "naive",
            Self::ScaleFolded => "scale-folded",
            Self::FusedWave32 => "fused-w32",
            Self::PackedMultiTarget => "packed",
            Self::MultiLoraBgmv => "bgmv",
            Self::MoeLoraFused => "moe-fused",
            Self::MergedQ8 => "merged-q8",
            Self::MergedBf16 => "merged-bf16",
        }
    }
}

impl FromStr for LoraExecMode {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "naive" => Ok(Self::Naive),
            "scale-folded" | "scale_folded" => Ok(Self::ScaleFolded),
            "fused-w32" | "fused_w32" | "fused" => Ok(Self::FusedWave32),
            "packed" | "packed-multi" | "packed_multi_target" => Ok(Self::PackedMultiTarget),
            "bgmv" | "multi-lora-bgmv" | "multi_lora_bgmv" => Ok(Self::MultiLoraBgmv),
            "moe-fused" | "moe_fused" | "moe-lora-fused" => Ok(Self::MoeLoraFused),
            "merged-q8" | "merged_q8" | "merge-q8" => Ok(Self::MergedQ8),
            "merged-bf16" | "merged_bf16" | "merge-bf16" => Ok(Self::MergedBf16),
            other => Err(ModelError::Unsupported(format!(
                "unsupported LoRA mode '{other}'"
            ))),
        }
    }
}

/// Target module preset for synthetic LoRA generation and benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LoraTargetPreset {
    Attn,
    AttnDn,
    #[default]
    AttnDnShared,
    FullMoe,
}

impl FromStr for LoraTargetPreset {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "attn" => Ok(Self::Attn),
            "attn-dn" | "attn_dn" => Ok(Self::AttnDn),
            "attn-dn-shared" | "attn_dn_shared" => Ok(Self::AttnDnShared),
            "full-moe" | "full_moe" | "full" => Ok(Self::FullMoe),
            other => Err(ModelError::Unsupported(format!(
                "unsupported synthetic LoRA target preset '{other}'"
            ))),
        }
    }
}

fn encode_f32_to_words(data: &[f32], dtype: LoraDtype) -> Vec<u32> {
    match dtype {
        LoraDtype::F32 => data.iter().map(|v| v.to_bits()).collect(),
        LoraDtype::F16 => {
            let mut words = vec![0u32; data.len().div_ceil(2).max(1)];
            for (i, &v) in data.iter().enumerate() {
                let bits = f16::from_f32(v).to_bits() as u32;
                if (i & 1) == 0 {
                    words[i / 2] |= bits;
                } else {
                    words[i / 2] |= bits << 16;
                }
            }
            words
        }
        LoraDtype::Bf16 => {
            let mut words = vec![0u32; data.len().div_ceil(2).max(1)];
            for (i, &v) in data.iter().enumerate() {
                let bits = bf16::from_f32(v).to_bits() as u32;
                if (i & 1) == 0 {
                    words[i / 2] |= bits;
                } else {
                    words[i / 2] |= bits << 16;
                }
            }
            words
        }
    }
}

fn decode_words_to_f32(words: &[u32], len: usize, dtype: LoraDtype) -> Vec<f32> {
    match dtype {
        LoraDtype::F32 => words[..len].iter().map(|&w| f32::from_bits(w)).collect(),
        LoraDtype::F16 => (0..len)
            .map(|i| {
                let w = words[i / 2];
                let bits = if (i & 1) == 0 {
                    (w & 0xFFFF) as u16
                } else {
                    (w >> 16) as u16
                };
                f16::from_bits(bits).to_f32()
            })
            .collect(),
        LoraDtype::Bf16 => (0..len)
            .map(|i| {
                let w = words[i / 2];
                let bits = if (i & 1) == 0 {
                    (w & 0xFFFF) as u16
                } else {
                    (w >> 16) as u16
                };
                bf16::from_bits(bits).to_f32()
            })
            .collect(),
    }
}

fn decode_raw_slice_to_f32(raw: &[u8], dtype: LoraDtype) -> Result<Vec<f32>> {
    let f32s = match dtype {
        LoraDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        LoraDtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect(),
        LoraDtype::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect(),
    };
    Ok(f32s)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// GPU LoRA matrix pair `(A: [E, r, in_dim], B: [E, out_dim, r])` targeting one GGUF weight matrix.
#[derive(Clone, Debug)]
pub struct LoraPair {
    pub target: String,
    pub r: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub n_experts: usize,
    pub alpha: f32,
    pub base_scale: f32,
    pub folded_user_scale: f32,
    pub dtype: LoraDtype,
    pub a_words: GpuBuffer,
    pub b_words: GpuBuffer,
    pub b_scaled_words: GpuBuffer,
}

impl LoraPair {
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_f32(
        dev: &UmaDevice,
        target: impl Into<String>,
        r: usize,
        in_dim: usize,
        out_dim: usize,
        n_experts: usize,
        alpha: f32,
        base_scale: f32,
        user_scale: f32,
        dtype: LoraDtype,
        a_f32: &[f32],
        b_f32: &[f32],
    ) -> Self {
        let a_words_v = encode_f32_to_words(a_f32, dtype);
        let b_words_v = encode_f32_to_words(b_f32, dtype);
        let eff_scale = base_scale * user_scale;
        let b_sc_f32: Vec<f32> = b_f32.iter().map(|&v| v * eff_scale).collect();
        let b_sc_words_v = encode_f32_to_words(&b_sc_f32, dtype);
        Self {
            target: target.into(),
            r,
            in_dim,
            out_dim,
            n_experts,
            alpha,
            base_scale,
            folded_user_scale: user_scale,
            dtype,
            a_words: dev.create_u32(&a_words_v),
            b_words: dev.create_u32(&b_words_v),
            b_scaled_words: dev.create_u32(&b_sc_words_v),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.a_words.byte_len() + self.b_words.byte_len() + self.b_scaled_words.byte_len()
    }

    /// Read A `[n_experts * r * in_dim]` and B `[n_experts * out_dim * r]` back to host F32.
    pub fn unpack_to_f32(&self, dev: &UmaDevice) -> Result<(Vec<f32>, Vec<f32>)> {
        let aw = dev.read_u32(&self.a_words)?;
        let bw = dev.read_u32(&self.b_words)?;
        let a_len = self.n_experts * self.r * self.in_dim;
        let b_len = self.n_experts * self.out_dim * self.r;
        Ok((
            decode_words_to_f32(&aw, a_len, self.dtype),
            decode_words_to_f32(&bw, b_len, self.dtype),
        ))
    }

    /// Apply 2D LoRA delta `y += (base_scale * user_scale) * B @ A @ x` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_single(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        y: &GpuBuffer,
        h_scratch: &GpuBuffer,
        batch: usize,
        y_stride: usize,
        mode: LoraExecMode,
        user_scale: f32,
    ) {
        if self.n_experts != 1 || self.r == 0 || (user_scale * self.base_scale).abs() < 1e-12 {
            return;
        }
        let dt = self.dtype.to_gpu();
        let eff_scale = self.base_scale * user_scale;
        let use_folded = (user_scale - self.folded_user_scale).abs() < 1e-6;
        match mode {
            LoraExecMode::Naive => {
                lora_shrink(
                    dev,
                    &self.a_words,
                    dt,
                    x,
                    h_scratch,
                    batch,
                    self.r,
                    self.in_dim,
                );
                lora_expand_add_strided(
                    dev,
                    &self.b_words,
                    dt,
                    h_scratch,
                    y,
                    batch,
                    self.out_dim,
                    y_stride,
                    self.r,
                    0,
                    self.r,
                    eff_scale,
                );
            }
            LoraExecMode::ScaleFolded | LoraExecMode::Auto => {
                lora_shrink(
                    dev,
                    &self.a_words,
                    dt,
                    x,
                    h_scratch,
                    batch,
                    self.r,
                    self.in_dim,
                );
                if use_folded {
                    lora_expand_add_strided(
                        dev,
                        &self.b_scaled_words,
                        dt,
                        h_scratch,
                        y,
                        batch,
                        self.out_dim,
                        y_stride,
                        self.r,
                        0,
                        self.r,
                        1.0,
                    );
                } else {
                    lora_expand_add_strided(
                        dev,
                        &self.b_words,
                        dt,
                        h_scratch,
                        y,
                        batch,
                        self.out_dim,
                        y_stride,
                        self.r,
                        0,
                        self.r,
                        eff_scale,
                    );
                }
            }
            LoraExecMode::FusedWave32 => {
                if use_folded {
                    lora_fused_apply_y_strided(
                        dev,
                        &self.a_words,
                        dt,
                        &self.b_scaled_words,
                        dt,
                        x,
                        h_scratch,
                        y,
                        batch,
                        self.in_dim,
                        self.out_dim,
                        y_stride,
                        self.r,
                        1.0,
                    );
                } else {
                    lora_fused_apply_y_strided(
                        dev,
                        &self.a_words,
                        dt,
                        &self.b_words,
                        dt,
                        x,
                        h_scratch,
                        y,
                        batch,
                        self.in_dim,
                        self.out_dim,
                        y_stride,
                        self.r,
                        eff_scale,
                    );
                }
            }
            _ => {
                if use_folded {
                    lora_fused_apply_y_strided(
                        dev,
                        &self.a_words,
                        dt,
                        &self.b_scaled_words,
                        dt,
                        x,
                        h_scratch,
                        y,
                        batch,
                        self.in_dim,
                        self.out_dim,
                        y_stride,
                        self.r,
                        1.0,
                    );
                } else {
                    lora_fused_apply_y_strided(
                        dev,
                        &self.a_words,
                        dt,
                        &self.b_words,
                        dt,
                        x,
                        h_scratch,
                        y,
                        batch,
                        self.in_dim,
                        self.out_dim,
                        y_stride,
                        self.r,
                        eff_scale,
                    );
                }
            }
        }
    }

    /// Apply 3D routed MoE LoRA for the active top-k experts.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_moe_topk(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        top_idx: &GpuBuffer,
        top_w: &GpuBuffer,
        y: &GpuBuffer,
        batch: usize,
        k_used: usize,
        user_scale: f32,
        x_per_slot: bool,
        sum_weighted_out: bool,
    ) {
        if self.n_experts <= 1 || self.r == 0 || (user_scale * self.base_scale).abs() < 1e-12 {
            return;
        }
        let dt = self.dtype.to_gpu();
        lora_moe_topk_fused(
            dev,
            &self.a_words,
            dt,
            &self.b_words,
            dt,
            x,
            top_idx,
            top_w,
            y,
            batch,
            self.in_dim,
            self.out_dim,
            self.r,
            k_used,
            self.base_scale * user_scale,
            x_per_slot,
            sum_weighted_out,
        );
    }
}

/// Pre-packed shared-input group (e.g. `Q+K+V` or `Gate+Up` sharing `x`).
#[derive(Clone, Debug)]
pub struct LoraPackedGroup {
    pub in_dim: usize,
    pub total_rank: usize,
    pub dtype: LoraDtype,
    pub a_packed_words: GpuBuffer,
    pub targets: Vec<LoraPackedSlice>,
}

#[derive(Clone, Debug)]
pub struct LoraPackedSlice {
    pub out_dim: usize,
    pub r: usize,
    pub h_offset: usize,
    pub base_scale: f32,
    pub b_words: GpuBuffer,
}

impl LoraPackedGroup {
    pub fn from_pairs(dev: &UmaDevice, pairs: &[&LoraPair]) -> Result<Self> {
        let dtype = pairs[0].dtype;
        let in_dim = pairs[0].in_dim;
        let mut a_cat = Vec::new();
        let mut total_rank = 0usize;
        let mut targets = Vec::with_capacity(pairs.len());
        for p in pairs {
            if p.in_dim != in_dim || p.n_experts != 1 {
                return Err(ModelError::Unsupported(format!(
                    "incompatible packed LoRA pair {}",
                    p.target
                )));
            }
            let (mut a_f32, b_f32) = p.unpack_to_f32(dev)?;
            a_cat.append(&mut a_f32);
            let b_words = dev.create_u32(&encode_f32_to_words(&b_f32, dtype));
            targets.push(LoraPackedSlice {
                out_dim: p.out_dim,
                r: p.r,
                h_offset: total_rank,
                base_scale: p.base_scale,
                b_words,
            });
            total_rank += p.r;
        }
        Ok(Self {
            in_dim,
            total_rank,
            dtype,
            a_packed_words: dev.create_u32(&encode_f32_to_words(&a_cat, dtype)),
            targets,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_2(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        h_scratch: &GpuBuffer,
        y0: &GpuBuffer,
        y1: &GpuBuffer,
        batch: usize,
        user_scale: f32,
    ) {
        let dt = self.dtype.to_gpu();
        lora_shrink(
            dev,
            &self.a_packed_words,
            dt,
            x,
            h_scratch,
            batch,
            self.total_rank,
            self.in_dim,
        );
        lora_packed_expand_2(
            dev,
            &self.targets[0].b_words,
            &self.targets[1].b_words,
            dt,
            h_scratch,
            y0,
            y1,
            batch,
            self.targets[0].out_dim,
            self.targets[1].out_dim,
            self.targets[0].r,
            self.targets[1].r,
            self.targets[0].base_scale * user_scale,
            self.targets[1].base_scale * user_scale,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_3(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        h_scratch: &GpuBuffer,
        y0: &GpuBuffer,
        y1: &GpuBuffer,
        y2: &GpuBuffer,
        batch: usize,
        user_scale: f32,
    ) {
        let dt = self.dtype.to_gpu();
        lora_shrink(
            dev,
            &self.a_packed_words,
            dt,
            x,
            h_scratch,
            batch,
            self.total_rank,
            self.in_dim,
        );
        lora_packed_expand_3(
            dev,
            &self.targets[0].b_words,
            &self.targets[1].b_words,
            &self.targets[2].b_words,
            dt,
            h_scratch,
            y0,
            y1,
            y2,
            batch,
            self.targets[0].out_dim,
            self.targets[1].out_dim,
            self.targets[2].out_dim,
            self.targets[0].r,
            self.targets[1].r,
            self.targets[2].r,
            self.targets[0].base_scale * user_scale,
            self.targets[1].base_scale * user_scale,
            self.targets[2].base_scale * user_scale,
        );
    }
}

/// Complete loaded LoRA adapter mapped onto GGUF target tensor keys.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    pub name: String,
    pub source: PathBuf,
    pub user_scale: f32,
    pub dtype: LoraDtype,
    pub exec_mode: LoraExecMode,
    pub pairs: HashMap<String, LoraPair>,
    pub packed_qkv: HashMap<usize, LoraPackedGroup>,
    pub packed_sh_gu: HashMap<usize, LoraPackedGroup>,
}

impl LoraAdapter {
    pub fn total_bytes(&self) -> usize {
        self.pairs.values().map(LoraPair::byte_len).sum()
    }

    pub fn load(
        dev: &UmaDevice,
        path: &Path,
        name: Option<String>,
        user_scale: f32,
        exec_mode: LoraExecMode,
        dtype_override: Option<LoraDtype>,
    ) -> Result<Self> {
        let inferred_name = name.unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty() && *s != "adapter_model")
                .or_else(|| {
                    path.parent()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                })
                .unwrap_or("adapter")
                .to_string()
        });
        if path.is_dir()
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            Self::from_peft(
                dev,
                path,
                inferred_name,
                user_scale,
                exec_mode,
                dtype_override,
            )
        } else {
            Self::from_gguf(
                dev,
                path,
                inferred_name,
                user_scale,
                exec_mode,
                dtype_override,
            )
        }
    }

    pub fn from_gguf(
        dev: &UmaDevice,
        path: &Path,
        name: String,
        user_scale: f32,
        exec_mode: LoraExecMode,
        dtype_override: Option<LoraDtype>,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        if let Some(ty) = gguf.metadata.get_str("adapter.type")
            && !ty.eq_ignore_ascii_case("lora")
        {
            return Err(ModelError::Unsupported(format!(
                "GGUF adapter.type='{ty}' is not 'lora'"
            )));
        }
        let default_alpha = gguf.metadata.get_f32("adapter.lora.alpha");

        struct RawTensor {
            dims: Vec<usize>,
            f32s: Vec<f32>,
            native_dtype: LoraDtype,
        }
        let mut by_target: BTreeMap<String, (Option<RawTensor>, Option<RawTensor>)> =
            BTreeMap::new();
        for info in gguf.tensors.values() {
            let (base, is_a) = if let Some(b) = info.name.strip_suffix(".lora_a") {
                (b.to_string(), true)
            } else if let Some(b) = info.name.strip_suffix(".lora_a.weight") {
                (b.to_string(), true)
            } else if let Some(b) = info.name.strip_suffix(".lora_b") {
                (b.to_string(), false)
            } else if let Some(b) = info.name.strip_suffix(".lora_b.weight") {
                (b.to_string(), false)
            } else {
                continue;
            };
            let dims_usize = info.dims.clone();
            let raw_bytes = gguf.tensor_bytes(&info.name)?;
            let (f32s, native_dtype) = match info.ggml_type {
                GgmlType::F32 => (
                    decode_raw_slice_to_f32(raw_bytes, LoraDtype::F32)?,
                    LoraDtype::F32,
                ),
                GgmlType::F16 => (
                    decode_raw_slice_to_f32(raw_bytes, LoraDtype::F16)?,
                    LoraDtype::F16,
                ),
                GgmlType::BF16 => (
                    decode_raw_slice_to_f32(raw_bytes, LoraDtype::Bf16)?,
                    LoraDtype::Bf16,
                ),
                GgmlType::Q8_0 => {
                    let cols = dims_usize.first().copied().unwrap_or(0);
                    let rows: usize = dims_usize.iter().skip(1).product::<usize>().max(1);
                    let row_bytes = DType::Q8_0.row_bytes(cols)?;
                    let mut out = vec![0.0f32; rows * cols];
                    for r in 0..rows {
                        dequantize_row(
                            DType::Q8_0,
                            &raw_bytes[r * row_bytes..(r + 1) * row_bytes],
                            &mut out[r * cols..(r + 1) * cols],
                        )?;
                    }
                    (out, LoraDtype::F16)
                }
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "unsupported LoRA GGUF dtype {other:?} for {}",
                        info.name
                    )));
                }
            };
            let entry = by_target.entry(base).or_default();
            let rt = RawTensor {
                dims: dims_usize,
                f32s,
                native_dtype,
            };
            if is_a {
                entry.0 = Some(rt);
            } else {
                entry.1 = Some(rt);
            }
        }

        let mut pairs = HashMap::new();
        let mut chosen_dtype = dtype_override.unwrap_or(LoraDtype::F16);
        for (target, (a_opt, b_opt)) in by_target {
            let (Some(a), Some(b)) = (a_opt, b_opt) else {
                continue;
            };
            let dt = dtype_override.unwrap_or(a.native_dtype);
            chosen_dtype = dt;
            let (n_experts, r, in_dim, out_dim, a_norm, b_norm) =
                if a.dims.len() == 3 && b.dims.len() == 3 {
                    // GGML 3D dims: ne[0] = inner, ne[1] = outer, ne[2] = experts
                    let n_exp = a.dims[2];
                    let (a_c, a_r) = (a.dims[0], a.dims[1]);
                    let (b_c, b_r) = (b.dims[0], b.dims[1]);
                    // Heuristic: rank r is <= 256 and shared between A and B.
                    let r_guess = if a_r == b_c || a_r == b_r { a_r } else { a_c };
                    let (r, in_d, a_needs_t) = if a_r == r_guess && a_c >= a_r {
                        (a_r, a_c, false)
                    } else {
                        (a_c, a_r, true)
                    };
                    let (out_d, b_needs_t) = if b_c == r { (b_r, false) } else { (b_c, true) };
                    let mut a_out = Vec::with_capacity(a.f32s.len());
                    let mut b_out = Vec::with_capacity(b.f32s.len());
                    for e in 0..n_exp {
                        let aslice = &a.f32s[e * r * in_d..(e + 1) * r * in_d];
                        if a_needs_t {
                            a_out.extend_from_slice(&transpose_2d(aslice, in_d, r));
                        } else {
                            a_out.extend_from_slice(aslice);
                        }
                        let bslice = &b.f32s[e * out_d * r..(e + 1) * out_d * r];
                        if b_needs_t {
                            b_out.extend_from_slice(&transpose_2d(bslice, r, out_d));
                        } else {
                            b_out.extend_from_slice(bslice);
                        }
                    }
                    (n_exp, r, in_d, out_d, a_out, b_out)
                } else {
                    // GGML 2D dims: [ne0, ne1] -> (rows=ne1, cols=ne0)
                    let (a_c, a_r) = (a.dims[0], a.dims.get(1).copied().unwrap_or(1));
                    let (b_c, b_r) = (b.dims[0], b.dims.get(1).copied().unwrap_or(1));
                    let r = [a_c, a_r]
                        .into_iter()
                        .filter(|d| *d == b_c || *d == b_r)
                        .min()
                        .unwrap_or_else(|| a_c.min(a_r));
                    let (in_d, a_norm) = if a_r == r {
                        (a_c, a.f32s)
                    } else {
                        (a_r, transpose_2d(&a.f32s, a_r, a_c))
                    };
                    let (out_d, b_norm) = if b_c == r {
                        (b_r, b.f32s)
                    } else {
                        (b_c, transpose_2d(&b.f32s, b_r, b_c))
                    };
                    (1usize, r, in_d, out_d, a_norm, b_norm)
                };

            let alpha = default_alpha.unwrap_or(r as f32);
            let base_scale = alpha / (r.max(1) as f32);
            let canonical_target = if target.ends_with(".weight") {
                target
            } else {
                format!("{target}.weight")
            };
            let pair = LoraPair::from_host_f32(
                dev,
                canonical_target.clone(),
                r,
                in_dim,
                out_dim,
                n_experts,
                alpha,
                base_scale,
                user_scale,
                dt,
                &a_norm,
                &b_norm,
            );
            pairs.insert(canonical_target, pair);
        }

        let mut adapter = Self {
            name,
            source: path.to_path_buf(),
            user_scale,
            dtype: chosen_dtype,
            exec_mode,
            pairs,
            packed_qkv: HashMap::new(),
            packed_sh_gu: HashMap::new(),
        };
        adapter.build_packed_groups(dev)?;
        Ok(adapter)
    }

    pub fn from_peft(
        dev: &UmaDevice,
        path: &Path,
        name: String,
        user_scale: f32,
        exec_mode: LoraExecMode,
        dtype_override: Option<LoraDtype>,
    ) -> Result<Self> {
        let (dir, st_path) = if path.is_dir() {
            (path.to_path_buf(), path.join("adapter_model.safetensors"))
        } else {
            (
                path.parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
                path.to_path_buf(),
            )
        };
        if !st_path.exists() {
            return Err(ModelError::Unsupported(format!(
                "PEFT safetensors not found at {}",
                st_path.display()
            )));
        }

        let cfg_path = dir.join("adapter_config.json");
        let (cfg_r, cfg_alpha, use_rslora) = if cfg_path.exists() {
            let txt = std::fs::read_to_string(&cfg_path)
                .map_err(|e| ModelError::Unsupported(format!("read adapter_config.json: {e}")))?;
            let v: Value = serde_json::from_str(&txt)
                .map_err(|e| ModelError::Unsupported(format!("parse adapter_config.json: {e}")))?;
            if v.get("use_dora").and_then(Value::as_bool) == Some(true) {
                return Err(ModelError::Unsupported(
                    "DoRA adapters (use_dora=true) are not supported; export standard LoRA".into(),
                ));
            }
            let r = v.get("r").and_then(Value::as_u64).unwrap_or(16) as usize;
            let alpha = v
                .get("lora_alpha")
                .and_then(Value::as_f64)
                .unwrap_or(r as f64) as f32;
            let rs = v
                .get("use_rslora")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            (r, alpha, rs)
        } else {
            (16, 16.0, false)
        };

        let bytes = std::fs::read(&st_path)
            .map_err(|e| ModelError::Unsupported(format!("read {}: {e}", st_path.display())))?;
        if bytes.len() < 8 {
            return Err(ModelError::Unsupported(
                "invalid safetensors file (< 8 bytes)".into(),
            ));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if 8 + header_len > bytes.len() {
            return Err(ModelError::Unsupported(
                "corrupt safetensors header length".into(),
            ));
        }
        let header_val: Value = serde_json::from_slice(&bytes[8..8 + header_len])
            .map_err(|e| ModelError::Unsupported(format!("parse safetensors header JSON: {e}")))?;
        let data_start = 8 + header_len;
        let obj = header_val.as_object().ok_or_else(|| {
            ModelError::Unsupported("safetensors header is not JSON object".into())
        })?;

        struct PeftRaw {
            shape: Vec<usize>,
            f32s: Vec<f32>,
            native: LoraDtype,
        }
        let mut standard_pairs: BTreeMap<String, (Option<PeftRaw>, Option<PeftRaw>)> =
            BTreeMap::new();
        // Group per-expert `blk.{l}.ffn_{gate,up,down}_exps.{e}` -> BTreeMap<expert_id, ...>
        let mut expert_pairs: BTreeMap<(String, usize), (Option<PeftRaw>, Option<PeftRaw>)> =
            BTreeMap::new();

        for (key, meta) in obj {
            if key == "__metadata__" {
                continue;
            }
            let Some(m) = meta.as_object() else {
                continue;
            };
            let dtype_str = m.get("dtype").and_then(Value::as_str).unwrap_or("F32");
            let native = match dtype_str {
                "F32" => LoraDtype::F32,
                "F16" => LoraDtype::F16,
                "BF16" => LoraDtype::Bf16,
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "unsupported safetensors LoRA dtype '{other}' on {key}"
                    )));
                }
            };
            let shape: Vec<usize> = m
                .get("shape")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let offsets = m
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ModelError::Unsupported(format!("missing data_offsets for {key}"))
                })?;
            if offsets.len() != 2 {
                continue;
            }
            let s0 = offsets[0].as_u64().unwrap_or(0) as usize + data_start;
            let s1 = offsets[1].as_u64().unwrap_or(0) as usize + data_start;
            if s1 > bytes.len() || s0 > s1 {
                return Err(ModelError::Unsupported(format!(
                    "invalid data_offsets for {key}"
                )));
            }
            let f32s = decode_raw_slice_to_f32(&bytes[s0..s1], native)?;

            let (prefix, is_a) = if let Some(p) = key.strip_suffix(".lora_A.weight") {
                (p, true)
            } else if let Some(p) = key.strip_suffix(".lora_A.default.weight") {
                (p, true)
            } else if let Some(p) = key.strip_suffix(".lora_B.weight") {
                (p, false)
            } else if let Some(p) = key.strip_suffix(".lora_B.default.weight") {
                (p, false)
            } else {
                continue;
            };

            let raw = PeftRaw {
                shape,
                f32s,
                native,
            };
            match map_hf_lora_key_to_gguf(prefix) {
                Some(MappedTarget::Matrix(gguf_name)) => {
                    let e = standard_pairs.entry(gguf_name).or_default();
                    if is_a {
                        e.0 = Some(raw);
                    } else {
                        e.1 = Some(raw);
                    }
                }
                Some(MappedTarget::ExpertSlice(gguf_name, ex_id)) => {
                    let e = expert_pairs.entry((gguf_name, ex_id)).or_default();
                    if is_a {
                        e.0 = Some(raw);
                    } else {
                        e.1 = Some(raw);
                    }
                }
                None => {}
            }
        }

        let mut pairs = HashMap::new();
        let mut chosen_dtype = dtype_override.unwrap_or(LoraDtype::F16);

        for (target, (a_opt, b_opt)) in standard_pairs {
            let (Some(a), Some(b)) = (a_opt, b_opt) else {
                continue;
            };
            if a.shape.len() != 2 || b.shape.len() != 2 {
                continue;
            }
            let r = a.shape[0].max(1);
            let in_dim = a.shape[1];
            let out_dim = b.shape[0];
            let dt = dtype_override.unwrap_or(a.native);
            chosen_dtype = dt;
            let base_scale = if use_rslora {
                cfg_alpha / (r as f32).sqrt()
            } else {
                cfg_alpha / (r as f32)
            };
            let pair = LoraPair::from_host_f32(
                dev,
                target.clone(),
                r,
                in_dim,
                out_dim,
                1,
                cfg_alpha,
                base_scale,
                user_scale,
                dt,
                &a.f32s,
                &b.f32s,
            );
            pairs.insert(target, pair);
        }

        // Pack per-expert slices (`mlp.experts.{e}.*`) into contiguous 3D tensors if present.
        let mut by_exp_tensor: BTreeMap<String, Vec<(usize, PeftRaw, PeftRaw)>> = BTreeMap::new();
        for ((name, ex_id), (a_opt, b_opt)) in expert_pairs {
            if let (Some(a), Some(b)) = (a_opt, b_opt) {
                by_exp_tensor.entry(name).or_default().push((ex_id, a, b));
            }
        }
        for (target, mut list) in by_exp_tensor {
            list.sort_by_key(|(id, _, _)| *id);
            let Some((_, first_a, first_b)) = list.first() else {
                continue;
            };
            if first_a.shape.len() != 2 || first_b.shape.len() != 2 {
                continue;
            }
            let max_ex = list.last().map(|(id, _, _)| id + 1).unwrap_or(0);
            let r = first_a.shape[0].max(cfg_r).min(first_a.shape[0]).max(1);
            let in_dim = first_a.shape[1];
            let out_dim = first_b.shape[0];
            let dt = dtype_override.unwrap_or(first_a.native);
            let mut a3d = vec![0.0f32; max_ex * r * in_dim];
            let mut b3d = vec![0.0f32; max_ex * out_dim * r];
            for (ex_id, a, b) in list {
                let ao = ex_id * r * in_dim;
                let bo = ex_id * out_dim * r;
                if a.f32s.len() == r * in_dim && b.f32s.len() == out_dim * r {
                    a3d[ao..ao + r * in_dim].copy_from_slice(&a.f32s);
                    b3d[bo..bo + out_dim * r].copy_from_slice(&b.f32s);
                }
            }
            let base_scale = if use_rslora {
                cfg_alpha / (r as f32).sqrt()
            } else {
                cfg_alpha / (r as f32)
            };
            let pair = LoraPair::from_host_f32(
                dev,
                target.clone(),
                r,
                in_dim,
                out_dim,
                max_ex,
                cfg_alpha,
                base_scale,
                user_scale,
                dt,
                &a3d,
                &b3d,
            );
            pairs.insert(target, pair);
        }

        let mut adapter = Self {
            name,
            source: path.to_path_buf(),
            user_scale,
            dtype: chosen_dtype,
            exec_mode,
            pairs,
            packed_qkv: HashMap::new(),
            packed_sh_gu: HashMap::new(),
        };
        adapter.build_packed_groups(dev)?;
        Ok(adapter)
    }

    fn build_packed_groups(&mut self, dev: &UmaDevice) -> Result<()> {
        let mut max_layer = 0usize;
        for k in self.pairs.keys() {
            if let Some(rest) = k.strip_prefix("blk.")
                && let Some((num_s, _)) = rest.split_once('.')
                && let Ok(l) = num_s.parse::<usize>()
            {
                max_layer = max_layer.max(l + 1);
            }
        }
        for l in 0..max_layer {
            if let (Some(q), Some(k), Some(v)) = (
                self.pairs.get(&format!("blk.{l}.attn_q.weight")),
                self.pairs.get(&format!("blk.{l}.attn_k.weight")),
                self.pairs.get(&format!("blk.{l}.attn_v.weight")),
            ) && q.dtype == k.dtype
                && k.dtype == v.dtype
                && q.in_dim == k.in_dim
                && k.in_dim == v.in_dim
                && let Ok(grp) = LoraPackedGroup::from_pairs(dev, &[q, k, v])
            {
                self.packed_qkv.insert(l, grp);
            }
            if let (Some(g), Some(u)) = (
                self.pairs.get(&format!("blk.{l}.ffn_gate_shexp.weight")),
                self.pairs.get(&format!("blk.{l}.ffn_up_shexp.weight")),
            ) && g.dtype == u.dtype
                && g.in_dim == u.in_dim
                && let Ok(grp) = LoraPackedGroup::from_pairs(dev, &[g, u])
            {
                self.packed_sh_gu.insert(l, grp);
            }
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
enum MappedTarget {
    Matrix(String),
    ExpertSlice(String, usize),
}

fn map_hf_lora_key_to_gguf(raw_prefix: &str) -> Option<MappedTarget> {
    let p = raw_prefix
        .strip_prefix("base_model.model.")
        .unwrap_or(raw_prefix);
    let p = p.strip_prefix("model.").unwrap_or(p);
    let rest = p.strip_prefix("layers.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let l: usize = l_str.parse().ok()?;
    let mapped = match tail {
        "self_attn.q_proj" => format!("blk.{l}.attn_q.weight"),
        "self_attn.k_proj" => format!("blk.{l}.attn_k.weight"),
        "self_attn.v_proj" => format!("blk.{l}.attn_v.weight"),
        "self_attn.o_proj" => format!("blk.{l}.attn_output.weight"),
        "linear_attn.in_proj_qkv" => format!("blk.{l}.attn_qkv.weight"),
        "linear_attn.in_proj_z" => format!("blk.{l}.attn_gate.weight"),
        "linear_attn.in_proj_qkvz" => format!("blk.{l}.attn_qkv_gate.weight"),
        "linear_attn.in_proj_ba" => format!("blk.{l}.ssm_beta_alpha.weight"),
        "linear_attn.in_proj_b" => format!("blk.{l}.ssm_beta.weight"),
        "linear_attn.in_proj_a" => format!("blk.{l}.ssm_alpha.weight"),
        "linear_attn.out_proj" => format!("blk.{l}.ssm_out.weight"),
        "mlp.gate_proj" => format!("blk.{l}.ffn_gate.weight"),
        "mlp.up_proj" => format!("blk.{l}.ffn_up.weight"),
        "mlp.down_proj" => format!("blk.{l}.ffn_down.weight"),
        "mlp.shared_expert.gate_proj" => format!("blk.{l}.ffn_gate_shexp.weight"),
        "mlp.shared_expert.up_proj" => format!("blk.{l}.ffn_up_shexp.weight"),
        "mlp.shared_expert.down_proj" => format!("blk.{l}.ffn_down_shexp.weight"),
        other => {
            if let Some(ex_rest) = other.strip_prefix("mlp.experts.")
                && let Some((e_str, proj)) = ex_rest.split_once('.')
                && let Ok(e_id) = e_str.parse::<usize>()
            {
                let g_proj = match proj {
                    "gate_proj" => format!("blk.{l}.ffn_gate_exps.weight"),
                    "up_proj" => format!("blk.{l}.ffn_up_exps.weight"),
                    "down_proj" => format!("blk.{l}.ffn_down_exps.weight"),
                    _ => return None,
                };
                return Some(MappedTarget::ExpertSlice(g_proj, e_id));
            }
            return None;
        }
    };
    Some(MappedTarget::Matrix(mapped))
}

/// Shadow-merge a 2D `WeightMatrix` into `WeightMatrix::Q8_0SoA` (`>= Q8_0`).
pub fn merge_weight_matrix_q8_0(
    dev: &UmaDevice,
    base: &WeightMatrix,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<WeightMatrix> {
    let WeightMatrix::Q8_0SoA {
        qs,
        scales,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    } = base
    else {
        return Err(ModelError::Unsupported(format!(
            "merge_weight_matrix_q8_0 requires Q8_0SoA base matrix for {}",
            pair.target
        )));
    };
    if *rows < pair.out_dim || *cols != pair.in_dim {
        return Err(ModelError::Unsupported(format!(
            "merge_weight_matrix_q8_0 shape mismatch on {}: base=({rows},{cols}), lora=({},{})",
            pair.target, pair.out_dim, pair.in_dim
        )));
    }
    let pad_pow2 = *qs_row_stride_u32 != (*cols / 32) * 8;
    let qs_host = dev.read_u32(qs)?;
    let sc_host = dev.read_u32(scales)?;
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;
    let c = *cols;
    let q_row_stride = *qs_row_stride_u32;
    let s_row_stride = *scales_per_row_u32;

    let merged_rows: Vec<Vec<u8>> = (0..*rows)
        .into_par_iter()
        .map(|row| {
            let mut row_f = vec![0.0f32; c];
            let qs_off = row * q_row_stride;
            let sc_off = row * s_row_stride;
            let blocks = c / 32;
            for blk in 0..blocks {
                let sc_word = sc_host[sc_off + blk / 2];
                let d_bits = if (blk & 1) == 0 {
                    (sc_word & 0xFFFF) as u16
                } else {
                    (sc_word >> 16) as u16
                };
                let d = f16::from_bits(d_bits).to_f32();
                for wi in 0..8 {
                    let qword = qs_host[qs_off + blk * 8 + wi];
                    for b in 0..4 {
                        let iv = ((qword >> (b * 8)) & 0xFF) as i8 as f32;
                        row_f[blk * 32 + wi * 4 + b] = iv * d;
                    }
                }
            }
            if row < pair.out_dim {
                for rk in 0..r {
                    let b_w = b_f32[row * r + rk] * scale;
                    let a_slice = &a_f32[rk * c..(rk + 1) * c];
                    for col in 0..c {
                        row_f[col] += b_w * a_slice[col];
                    }
                }
            }
            quantize_q8_0_row(&row_f).unwrap()
        })
        .collect();

    let mut raw_q8 = Vec::with_capacity((*rows) * (c / 32) * 34);
    for rb in merged_rows {
        raw_q8.extend_from_slice(&rb);
    }
    let rep = repack_q8_0_bytes(&raw_q8, *rows, c, pad_pow2)?;
    Ok(WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        rows: *rows,
        cols: c,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}

/// Shadow-merge a 2D `WeightMatrix` (`Q8_0SoA`/`Bf16Packed`/`F16Packed`/`F32`) into `WeightMatrix::Bf16Packed`.
pub fn merge_weight_matrix_bf16(
    dev: &UmaDevice,
    base: &WeightMatrix,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<WeightMatrix> {
    let rows = base.rows();
    let cols = base.cols();
    if rows < pair.out_dim || cols != pair.in_dim || !cols.is_multiple_of(2) {
        return Err(ModelError::Unsupported(format!(
            "BF16 merge unsupported shape on {}: ({rows},{cols}) vs lora ({},{})",
            pair.target, pair.out_dim, pair.in_dim
        )));
    }
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;

    let base_f32: Vec<f32> = match base {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            let qs_host = dev.read_u32(qs)?;
            let sc_host = dev.read_u32(scales)?;
            let blocks = cols / 32;
            (0..rows)
                .into_par_iter()
                .flat_map_iter(|row| {
                    let mut out = vec![0.0f32; cols];
                    let qs_off = row * qs_row_stride_u32;
                    let sc_off = row * scales_per_row_u32;
                    for blk in 0..blocks {
                        let sc_w = sc_host[sc_off + blk / 2];
                        let d_bits = if (blk & 1) == 0 {
                            (sc_w & 0xFFFF) as u16
                        } else {
                            (sc_w >> 16) as u16
                        };
                        let d = f16::from_bits(d_bits).to_f32();
                        for wi in 0..8 {
                            let qw = qs_host[qs_off + blk * 8 + wi];
                            for b in 0..4 {
                                out[blk * 32 + wi * 4 + b] =
                                    ((qw >> (b * 8)) & 0xFF) as i8 as f32 * d;
                            }
                        }
                    }
                    out
                })
                .collect()
        }
        WeightMatrix::Bf16Packed { buf, .. } => {
            let ws = dev.read_u32(buf)?;
            decode_words_to_f32(&ws, rows * cols, LoraDtype::Bf16)
        }
        WeightMatrix::F16Packed { buf, .. } => {
            let ws = dev.read_u32(buf)?;
            decode_words_to_f32(&ws, rows * cols, LoraDtype::F16)
        }
        WeightMatrix::F32 { buf, .. } => dev.read_f32(buf)?,
        _ => {
            return Err(ModelError::Unsupported(format!(
                "BF16 merge unsupported base matrix format for {}",
                pair.target
            )));
        }
    };

    let packed_words: Vec<u32> = (0..rows)
        .into_par_iter()
        .flat_map_iter(|row| {
            let mut row_f = base_f32[row * cols..(row + 1) * cols].to_vec();
            if row < pair.out_dim {
                for rk in 0..r {
                    let bw = b_f32[row * r + rk] * scale;
                    let a_row = &a_f32[rk * cols..(rk + 1) * cols];
                    for c in 0..cols {
                        row_f[c] += bw * a_row[c];
                    }
                }
            }
            (0..cols / 2).map(move |p| {
                let lo = bf16::from_f32(row_f[2 * p]).to_bits() as u32;
                let hi = bf16::from_f32(row_f[2 * p + 1]).to_bits() as u32;
                lo | (hi << 16)
            })
        })
        .collect();

    Ok(WeightMatrix::Bf16Packed {
        buf: dev.create_u32(&packed_words),
        rows,
        cols,
    })
}

/// Shadow-merge a 3D `PackedMoeProj::Q8_0SoA` with a 3D MoE LoRA pair (`[E, r, in_dim]`, `[E, out_dim, r]`).
pub fn merge_moe_proj_q8_0(
    dev: &UmaDevice,
    base: &PackedMoeProj,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<PackedMoeProj> {
    let PackedMoeProj::Q8_0SoA {
        qs,
        scales,
        n_experts,
        rows_per_expert,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    } = base
    else {
        return Err(ModelError::Unsupported(format!(
            "merge_moe_proj_q8_0 requires Q8_0SoA base experts for {}",
            pair.target
        )));
    };
    if *n_experts != pair.n_experts || *rows_per_expert != pair.out_dim || *cols != pair.in_dim {
        return Err(ModelError::Unsupported(format!(
            "3D MoE LoRA merge shape mismatch on {}: base=({n_experts},{rows_per_expert},{cols}) vs ({},{},{})",
            pair.target, pair.n_experts, pair.out_dim, pair.in_dim
        )));
    }
    let pad_pow2 = *qs_row_stride_u32 != (*cols / 32) * 8;
    let qs_host = dev.read_u32(qs)?;
    let sc_host = dev.read_u32(scales)?;
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;
    let c = *cols;
    let rows_exp = *rows_per_expert;
    let q_row_stride = *qs_row_stride_u32;
    let s_row_stride = *scales_per_row_u32;
    let total_rows = (*n_experts) * rows_exp;

    let merged_rows: Vec<Vec<u8>> = (0..total_rows)
        .into_par_iter()
        .map(|g_row| {
            let ex = g_row / rows_exp;
            let row = g_row % rows_exp;
            let mut row_f = vec![0.0f32; c];
            let qs_off = g_row * q_row_stride;
            let sc_off = g_row * s_row_stride;
            let blocks = c / 32;
            for blk in 0..blocks {
                let sc_w = sc_host[sc_off + blk / 2];
                let d_bits = if (blk & 1) == 0 {
                    (sc_w & 0xFFFF) as u16
                } else {
                    (sc_w >> 16) as u16
                };
                let d = f16::from_bits(d_bits).to_f32();
                for wi in 0..8 {
                    let qw = qs_host[qs_off + blk * 8 + wi];
                    for b in 0..4 {
                        row_f[blk * 32 + wi * 4 + b] = ((qw >> (b * 8)) & 0xFF) as i8 as f32 * d;
                    }
                }
            }
            for rk in 0..r {
                let b_w = b_f32[(ex * rows_exp + row) * r + rk] * scale;
                let a_off = (ex * r + rk) * c;
                let a_slice = &a_f32[a_off..a_off + c];
                for col in 0..c {
                    row_f[col] += b_w * a_slice[col];
                }
            }
            quantize_q8_0_row(&row_f).unwrap()
        })
        .collect();

    let exp_bytes = rows_exp * (c / 32) * 34;
    let mut raw_q8 = Vec::with_capacity((*n_experts) * exp_bytes);
    for rb in merged_rows {
        raw_q8.extend_from_slice(&rb);
    }
    let slices: Vec<(&[u8], usize)> = (0..*n_experts)
        .map(|e| (&raw_q8[e * exp_bytes..(e + 1) * exp_bytes], rows_exp))
        .collect();
    let rep = repack_q8_0_multi_bytes(&slices, c, pad_pow2)?;
    Ok(PackedMoeProj::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        n_experts: *n_experts,
        rows_per_expert: rows_exp,
        cols: c,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}

/// Packed Multi-LoRA BGMV target pool across all adapters loaded in a [`LoraRegistry`].
#[derive(Clone, Debug)]
pub struct LoraBgmvTargetPool {
    pub dtype: LoraDtype,
    pub in_dim: usize,
    pub out_dim: usize,
    pub pool_a_words: GpuBuffer,
    pub pool_b_words: GpuBuffer,
    /// Map `adapter_name -> (a_elem_off, b_elem_off, rank, base_scale)`
    pub entries: HashMap<String, (usize, usize, usize, f32)>,
}

/// Registry holding loaded LoRA adapters plus optional packed BGMV pools for continuous batching.
#[derive(Clone, Debug, Default)]
pub struct LoraRegistry {
    pub adapters: HashMap<String, LoraAdapter>,
    pub bgmv_pools: HashMap<String, LoraBgmvTargetPool>,
    pub active_default: Option<String>,
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, dev: &UmaDevice, adapter: LoraAdapter) -> Result<()> {
        let name = adapter.name.clone();
        if self.active_default.is_none() {
            self.active_default = Some(name.clone());
        }
        self.adapters.insert(name, adapter);
        self.rebuild_bgmv_pools(dev)
    }

    pub fn remove(&mut self, dev: &UmaDevice, name: &str) -> Result<Option<LoraAdapter>> {
        let removed = self.adapters.remove(name);
        if self.active_default.as_deref() == Some(name) {
            self.active_default = self.adapters.keys().next().cloned();
        }
        self.rebuild_bgmv_pools(dev)?;
        Ok(removed)
    }

    pub fn get(&self, name: &str) -> Option<&LoraAdapter> {
        self.adapters.get(name)
    }

    pub fn rebuild_bgmv_pools(&mut self, dev: &UmaDevice) -> Result<()> {
        self.bgmv_pools.clear();
        let mut by_target: BTreeMap<String, Vec<(&str, &LoraPair)>> = BTreeMap::new();
        for (aname, adapter) in &self.adapters {
            for (tname, pair) in &adapter.pairs {
                if pair.n_experts == 1 && pair.r <= 64 {
                    by_target
                        .entry(tname.clone())
                        .or_default()
                        .push((aname.as_str(), pair));
                }
            }
        }
        for (target, items) in by_target {
            if items.is_empty() {
                continue;
            }
            let first = items[0].1;
            let dtype = first.dtype;
            let in_dim = first.in_dim;
            let out_dim = first.out_dim;
            if items
                .iter()
                .any(|(_, p)| p.dtype != dtype || p.in_dim != in_dim || p.out_dim != out_dim)
            {
                continue;
            }
            let mut pool_a = Vec::new();
            let mut pool_b = Vec::new();
            let mut entries = HashMap::new();
            for (aname, p) in items {
                let (mut af, mut bf) = p.unpack_to_f32(dev)?;
                let a_off = pool_a.len();
                let b_off = pool_b.len();
                pool_a.append(&mut af);
                pool_b.append(&mut bf);
                entries.insert(aname.to_string(), (a_off, b_off, p.r, p.base_scale));
            }
            let pool_a_words = dev.create_u32(&encode_f32_to_words(&pool_a, dtype));
            let pool_b_words = dev.create_u32(&encode_f32_to_words(&pool_b, dtype));
            self.bgmv_pools.insert(
                target,
                LoraBgmvTargetPool {
                    dtype,
                    in_dim,
                    out_dim,
                    pool_a_words,
                    pool_b_words,
                    entries,
                },
            );
        }
        Ok(())
    }

    /// Apply per-slot heterogeneous LoRA for one 2D projection (`MultiLoraBgmv` or single fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_bgmv(
        &self,
        dev: &UmaDevice,
        target: &str,
        x: &GpuBuffer,
        y: &GpuBuffer,
        slot_adapters: &[Option<String>],
        y_stride: usize,
    ) {
        let Some(pool) = self.bgmv_pools.get(target) else {
            return;
        };
        let batch = slot_adapters.len();
        let mut a_off = Vec::with_capacity(batch);
        let mut b_off = Vec::with_capacity(batch);
        let mut r_vec = Vec::with_capacity(batch);
        let mut s_vec = Vec::with_capacity(batch);
        let mut any_active = false;
        for name_opt in slot_adapters {
            if let Some(name) = name_opt
                && let Some(&(ao, bo, r, base_sc)) = pool.entries.get(name)
            {
                let u_scale = self.adapters.get(name).map_or(1.0, |a| a.user_scale);
                a_off.push(ao as u32);
                b_off.push(bo as u32);
                r_vec.push(r as u32);
                s_vec.push(base_sc * u_scale);
                any_active = true;
            } else {
                a_off.push(0);
                b_off.push(0);
                r_vec.push(0);
                s_vec.push(0.0);
            }
        }
        if !any_active {
            return;
        }
        let ga_off = dev.create_u32(&a_off);
        let gb_off = dev.create_u32(&b_off);
        let gr = dev.create_u32(&r_vec);
        let gs = dev.create_f32(&s_vec);
        let dt = pool.dtype.to_gpu();
        lora_bgmv_batch_y_strided(
            dev,
            &pool.pool_a_words,
            dt,
            &pool.pool_b_words,
            dt,
            x,
            y,
            &ga_off,
            &gb_off,
            &gr,
            &gs,
            batch,
            pool.in_dim,
            pool.out_dim,
            y_stride,
        );
    }
}

/// Active LoRA dispatch handle threaded into model forward execution.
#[derive(Clone, Copy, Debug)]
pub enum LoraRuntimeContext<'a> {
    Single(&'a LoraAdapter),
    BatchBgmv {
        registry: &'a LoraRegistry,
        slot_adapters: &'a [Option<String>],
    },
}

impl<'a> LoraRuntimeContext<'a> {
    pub fn has_target(&self, target: &str) -> bool {
        match self {
            Self::Single(adapter) => {
                !adapter.exec_mode.is_merged() && adapter.pairs.contains_key(target)
            }
            Self::BatchBgmv {
                registry,
                slot_adapters,
            } => registry.bgmv_pools.get(target).is_some_and(|pool| {
                slot_adapters
                    .iter()
                    .any(|s| s.as_ref().is_some_and(|n| pool.entries.contains_key(n)))
            }),
        }
    }
}

/// Inspect target tensor shapes `(out_dim, in_dim, n_experts)` directly from a base GGUF header (no weights loaded).
pub fn inspect_gguf_target_shapes(
    gguf_path: &Path,
) -> Result<BTreeMap<String, (usize, usize, usize)>> {
    let gguf = GgufFile::open(gguf_path)?;
    let mut map = BTreeMap::new();
    for info in gguf.tensors.values() {
        if info.dims.len() == 2 {
            let (rows, cols) = info.matrix_shape()?;
            map.insert(info.name.clone(), (rows, cols, 1));
        } else if info.dims.len() == 3 {
            let (n_exp, rows, cols) = info.shape_3d()?;
            map.insert(info.name.clone(), (rows, cols, n_exp));
        }
    }
    Ok(map)
}

fn match_preset(name: &str, preset: LoraTargetPreset) -> bool {
    let is_qsa = name.contains(".attn_q.")
        || name.contains(".attn_k.")
        || name.contains(".attn_v.")
        || name.contains(".attn_output.");
    let is_dn = name.contains(".attn_qkv_gate.")
        || name.contains(".attn_qkv.")
        || name.contains(".attn_gate.")
        || name.contains(".ssm_beta_alpha.")
        || name.contains(".ssm_out.");
    let is_shared = name.contains("_shexp.")
        || name.ends_with(".ffn_gate.weight")
        || name.ends_with(".ffn_up.weight")
        || name.ends_with(".ffn_down.weight");
    let is_moe = name.contains("_exps.");
    match preset {
        LoraTargetPreset::Attn => is_qsa,
        LoraTargetPreset::AttnDn => is_qsa || is_dn,
        LoraTargetPreset::AttnDnShared => is_qsa || is_dn || is_shared,
        LoraTargetPreset::FullMoe => is_qsa || is_dn || is_shared || is_moe,
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn collect_synthetic_lora_entries(
    base_gguf: Option<&Path>,
    cfg_fallback: Option<&ModelConfig>,
    rank: usize,
    dtype: LoraDtype,
    preset: LoraTargetPreset,
    weight_std: f32,
    seed: u64,
    max_layers: Option<usize>,
) -> Result<(
    Vec<(String, usize, usize, usize, Vec<u8>, Vec<u8>)>,
    usize,
    usize,
)> {
    let shapes: BTreeMap<String, (usize, usize, usize)> = if let Some(p) = base_gguf {
        inspect_gguf_target_shapes(p)?
    } else if let Some(cfg) = cfg_fallback {
        let mut m = BTreeMap::new();
        let h = cfg.hidden_size;
        let n_layers = max_layers.unwrap_or(cfg.n_layers).min(cfg.n_layers);
        for l in 0..n_layers {
            m.insert(format!("blk.{l}.attn_q.weight"), (cfg.q_dim(), h, 1));
            m.insert(format!("blk.{l}.attn_k.weight"), (cfg.kv_dim(), h, 1));
            m.insert(format!("blk.{l}.attn_v.weight"), (cfg.kv_dim(), h, 1));
            m.insert(
                format!("blk.{l}.attn_output.weight"),
                (h, cfg.n_heads * cfg.head_dim, 1),
            );
            m.insert(
                format!("blk.{l}.ffn_gate.weight"),
                (cfg.intermediate_size, h, 1),
            );
            m.insert(
                format!("blk.{l}.ffn_up.weight"),
                (cfg.intermediate_size, h, 1),
            );
            m.insert(
                format!("blk.{l}.ffn_down.weight"),
                (h, cfg.intermediate_size, 1),
            );
        }
        m
    } else {
        return Err(ModelError::Unsupported(
            "synthetic lora generator requires base_gguf or cfg_fallback".into(),
        ));
    };

    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next_f32 = |scale: f32| -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32);
        (u - 0.5f32) * 2.0f32 * scale
    };

    let encode_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::new();
        match dtype {
            LoraDtype::F32 => {
                out.reserve(vals.len() * 4);
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            LoraDtype::F16 => {
                out.reserve(vals.len() * 2);
                for &v in vals {
                    out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            LoraDtype::Bf16 => {
                out.reserve(vals.len() * 2);
                for &v in vals {
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        out
    };

    let mut tensor_count = 0usize;
    let mut total_elems = 0usize;
    let mut encoded: Vec<(String, usize, usize, usize, Vec<u8>, Vec<u8>)> = Vec::new();
    for (name, (out_dim, in_dim, n_exp)) in shapes {
        if !match_preset(&name, preset) {
            continue;
        }
        if let Some(lim) = max_layers
            && let Some(rest) = name.strip_prefix("blk.")
            && let Some((ls, _)) = rest.split_once('.')
            && let Ok(l) = ls.parse::<usize>()
            && l >= lim
        {
            continue;
        }
        let a_vals: Vec<f32> = (0..n_exp * rank * in_dim)
            .map(|_| next_f32(weight_std))
            .collect();
        let b_vals: Vec<f32> = (0..n_exp * out_dim * rank)
            .map(|_| next_f32(weight_std))
            .collect();
        let a_bytes = encode_bytes(&a_vals);
        let b_bytes = encode_bytes(&b_vals);
        total_elems += a_vals.len() + b_vals.len();
        tensor_count += 2;
        encoded.push((name, in_dim, out_dim, n_exp, a_bytes, b_bytes));
    }
    Ok((encoded, tensor_count, total_elems))
}

fn map_gguf_lora_key_to_hf(gguf_name: &str) -> Option<String> {
    let rest = gguf_name.strip_prefix("blk.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let suffix = match tail {
        "attn_q.weight" => "self_attn.q_proj",
        "attn_k.weight" => "self_attn.k_proj",
        "attn_v.weight" => "self_attn.v_proj",
        "attn_output.weight" => "self_attn.o_proj",
        "attn_qkv.weight" => "linear_attn.in_proj_qkv",
        "attn_gate.weight" => "linear_attn.in_proj_z",
        "attn_qkv_gate.weight" => "linear_attn.in_proj_qkvz",
        "ssm_beta_alpha.weight" => "linear_attn.in_proj_ba",
        "ssm_beta.weight" => "linear_attn.in_proj_b",
        "ssm_alpha.weight" => "linear_attn.in_proj_a",
        "ssm_out.weight" => "linear_attn.out_proj",
        "ffn_gate.weight" => "mlp.gate_proj",
        "ffn_up.weight" => "mlp.up_proj",
        "ffn_down.weight" => "mlp.down_proj",
        "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj",
        _ => return None,
    };
    Some(format!("base_model.model.model.layers.{l_str}.{suffix}"))
}

/// Generate a deterministic synthetic GGUF LoRA file matching a real base GGUF or [`ModelConfig`].
#[allow(clippy::too_many_arguments)]
pub fn generate_synthetic_lora_gguf(
    base_gguf: Option<&Path>,
    cfg_fallback: Option<&ModelConfig>,
    out_path: &Path,
    rank: usize,
    alpha: f32,
    dtype: LoraDtype,
    preset: LoraTargetPreset,
    weight_std: f32,
    seed: u64,
    max_layers: Option<usize>,
) -> Result<(usize, usize)> {
    let (encoded, tensor_count, total_elems) = collect_synthetic_lora_entries(
        base_gguf,
        cfg_fallback,
        rank,
        dtype,
        preset,
        weight_std,
        seed,
        max_layers,
    )?;

    let ggml_ty = match dtype {
        LoraDtype::F32 => GgmlType::F32,
        LoraDtype::F16 => GgmlType::F16,
        LoraDtype::Bf16 => GgmlType::BF16,
    };

    let mut writer = GgufWriter::new();
    writer.add_str("general.type", "adapter");
    writer.add_str("adapter.type", "lora");
    writer.add_f32("adapter.lora.alpha", alpha);

    for (name, in_dim, out_dim, n_exp, a_bytes, b_bytes) in &encoded {
        if *n_exp > 1 {
            writer.add_tensor_3d(
                format!("{name}.lora_a"),
                ggml_ty,
                *in_dim,
                rank,
                *n_exp,
                a_bytes,
            );
            writer.add_tensor_3d(
                format!("{name}.lora_b"),
                ggml_ty,
                rank,
                *out_dim,
                *n_exp,
                b_bytes,
            );
        } else {
            writer.add_tensor(
                format!("{name}.lora_a"),
                vec![*in_dim, rank],
                ggml_ty,
                a_bytes,
            );
            writer.add_tensor(
                format!("{name}.lora_b"),
                vec![rank, *out_dim],
                ggml_ty,
                b_bytes,
            );
        }
    }

    writer.write_to(out_path)?;
    Ok((tensor_count, total_elems))
}

/// Generate a deterministic synthetic HuggingFace PEFT directory
/// (`adapter_config.json` + `adapter_model.safetensors`) matching a real base GGUF or [`ModelConfig`].
#[allow(clippy::too_many_arguments)]
pub fn generate_synthetic_lora_peft(
    base_gguf: Option<&Path>,
    cfg_fallback: Option<&ModelConfig>,
    out_dir: &Path,
    rank: usize,
    alpha: f32,
    dtype: LoraDtype,
    preset: LoraTargetPreset,
    weight_std: f32,
    seed: u64,
    max_layers: Option<usize>,
) -> Result<(usize, usize)> {
    let (encoded, _, _) = collect_synthetic_lora_entries(
        base_gguf,
        cfg_fallback,
        rank,
        dtype,
        preset,
        weight_std,
        seed,
        max_layers,
    )?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ModelError::Unsupported(format!("create peft dir: {e}")))?;
    std::fs::write(
        out_dir.join("adapter_config.json"),
        serde_json::json!({
            "r": rank,
            "lora_alpha": alpha,
            "peft_type": "LORA",
            "use_rslora": false,
            "use_dora": false
        })
        .to_string(),
    )
    .map_err(|e| ModelError::Unsupported(format!("write adapter_config.json: {e}")))?;

    let st_dtype = match dtype {
        LoraDtype::F32 => "F32",
        LoraDtype::F16 => "F16",
        LoraDtype::Bf16 => "BF16",
    };
    let elem_bytes = match dtype {
        LoraDtype::F32 => 4usize,
        LoraDtype::F16 | LoraDtype::Bf16 => 2usize,
    };

    let mut hdr = serde_json::Map::new();
    let mut raw_data = Vec::new();
    let mut tensor_count = 0usize;
    let mut total_elems = 0usize;
    for (name, in_dim, out_dim, n_exp, a_bytes, b_bytes) in &encoded {
        if *n_exp > 1 {
            let ex_base = match name.as_str() {
                s if s.contains("ffn_gate_exps") => ("gate_proj", true),
                s if s.contains("ffn_up_exps") => ("up_proj", true),
                s if s.contains("ffn_down_exps") => ("down_proj", true),
                _ => ("", false),
            };
            if !ex_base.1 {
                continue;
            }
            let layer_str = name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .map(|(l, _)| l)
                .unwrap_or("0");
            let a_chunk = rank * in_dim * elem_bytes;
            let b_chunk = out_dim * rank * elem_bytes;
            for e in 0..*n_exp {
                let prefix = format!(
                    "base_model.model.model.layers.{layer_str}.mlp.experts.{e}.{}",
                    ex_base.0
                );
                let a0 = raw_data.len();
                raw_data.extend_from_slice(&a_bytes[e * a_chunk..(e + 1) * a_chunk]);
                let a1 = raw_data.len();
                hdr.insert(
                    format!("{prefix}.lora_A.weight"),
                    serde_json::json!({"dtype": st_dtype, "shape": [rank, in_dim], "data_offsets": [a0, a1]}),
                );
                let b0 = raw_data.len();
                raw_data.extend_from_slice(&b_bytes[e * b_chunk..(e + 1) * b_chunk]);
                let b1 = raw_data.len();
                hdr.insert(
                    format!("{prefix}.lora_B.weight"),
                    serde_json::json!({"dtype": st_dtype, "shape": [out_dim, rank], "data_offsets": [b0, b1]}),
                );
                tensor_count += 2;
                total_elems += rank * in_dim + out_dim * rank;
            }
        } else if let Some(prefix) = map_gguf_lora_key_to_hf(name) {
            let a0 = raw_data.len();
            raw_data.extend_from_slice(a_bytes);
            let a1 = raw_data.len();
            hdr.insert(
                format!("{prefix}.lora_A.weight"),
                serde_json::json!({"dtype": st_dtype, "shape": [rank, in_dim], "data_offsets": [a0, a1]}),
            );
            let b0 = raw_data.len();
            raw_data.extend_from_slice(b_bytes);
            let b1 = raw_data.len();
            hdr.insert(
                format!("{prefix}.lora_B.weight"),
                serde_json::json!({"dtype": st_dtype, "shape": [out_dim, rank], "data_offsets": [b0, b1]}),
            );
            tensor_count += 2;
            total_elems += rank * in_dim + out_dim * rank;
        }
    }
    let hdr_bytes = serde_json::Value::Object(hdr).to_string().into_bytes();
    let mut out_bytes = Vec::with_capacity(8 + hdr_bytes.len() + raw_data.len());
    out_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out_bytes.extend_from_slice(&hdr_bytes);
    out_bytes.extend_from_slice(&raw_data);
    std::fs::write(out_dir.join("adapter_model.safetensors"), out_bytes)
        .map_err(|e| ModelError::Unsupported(format!("write adapter_model.safetensors: {e}")))?;
    Ok((tensor_count, total_elems))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_kernels::BackendPreference;

    #[test]
    fn hf_lora_key_mapping_covers_qwen4_and_moe() {
        assert_eq!(
            map_hf_lora_key_to_gguf("base_model.model.model.layers.3.self_attn.q_proj"),
            Some(MappedTarget::Matrix("blk.3.attn_q.weight".into()))
        );
        assert_eq!(
            map_hf_lora_key_to_gguf("model.layers.0.linear_attn.in_proj_qkvz"),
            Some(MappedTarget::Matrix("blk.0.attn_qkv_gate.weight".into()))
        );
        assert_eq!(
            map_hf_lora_key_to_gguf("model.layers.5.linear_attn.out_proj"),
            Some(MappedTarget::Matrix("blk.5.ssm_out.weight".into()))
        );
        assert_eq!(
            map_hf_lora_key_to_gguf("model.layers.2.mlp.shared_expert.down_proj"),
            Some(MappedTarget::Matrix("blk.2.ffn_down_shexp.weight".into()))
        );
        assert_eq!(
            map_hf_lora_key_to_gguf("model.layers.1.mlp.experts.42.gate_proj"),
            Some(MappedTarget::ExpertSlice(
                "blk.1.ffn_gate_exps.weight".into(),
                42
            ))
        );
    }

    #[test]
    fn synthetic_gguf_and_peft_safetensors_roundtrip() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let dir = std::env::temp_dir().join("dubu_lora_loader_test");
        let _ = std::fs::create_dir_all(&dir);

        // 1. PEFT safetensors directory roundtrip
        let r = 8usize;
        let in_dim = 64usize;
        let out_dim = 128usize;
        let alpha = 16.0f32;
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::json!({
                "r": r,
                "lora_alpha": alpha,
                "use_rslora": false,
                "use_dora": false
            })
            .to_string(),
        )
        .unwrap();

        let a_vals: Vec<f32> = (0..r * in_dim)
            .map(|i| (i as f32 * 0.01).sin() * 0.1)
            .collect();
        let b_vals: Vec<f32> = (0..out_dim * r)
            .map(|i| (i as f32 * 0.02).cos() * 0.1)
            .collect();
        let mut raw_data = Vec::new();
        for &v in &a_vals {
            raw_data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let b_start = raw_data.len();
        for &v in &b_vals {
            raw_data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let hdr_str = serde_json::json!({
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F16",
                "shape": [r, in_dim],
                "data_offsets": [0, b_start]
            },
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": "F16",
                "shape": [out_dim, r],
                "data_offsets": [b_start, raw_data.len()]
            }
        })
        .to_string();
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hdr_str.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr_str.as_bytes());
        st_bytes.extend_from_slice(&raw_data);
        std::fs::write(dir.join("adapter_model.safetensors"), st_bytes).unwrap();

        let peft = LoraAdapter::load(&dev, &dir, None, 1.0, LoraExecMode::Auto, None).unwrap();
        let q_pair = peft.pairs.get("blk.0.attn_q.weight").unwrap();
        assert_eq!(q_pair.r, 8);
        assert_eq!(q_pair.in_dim, 64);
        assert_eq!(q_pair.out_dim, 128);
        assert!((q_pair.base_scale - 2.0).abs() < 1e-6);

        // 2. MergedQ8 & MergedBf16 shadow merge parity on Q8_0SoA
        let mut raw_q8 = Vec::new();
        let mut base_f32 = vec![0.0f32; out_dim * in_dim];
        for row in 0..out_dim {
            let vf: Vec<f32> = (0..in_dim)
                .map(|c| (((row * 17 + c * 11) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let rb = quantize_q8_0_row(&vf).unwrap();
            dequantize_row(
                DType::Q8_0,
                &rb,
                &mut base_f32[row * in_dim..(row + 1) * in_dim],
            )
            .unwrap();
            raw_q8.extend_from_slice(&rb);
        }
        let rep = repack_q8_0_bytes(&raw_q8, out_dim, in_dim, false).unwrap();
        let base_mat = WeightMatrix::Q8_0SoA {
            qs: dev.create_u32_from_vec_u8(rep.qs),
            scales: dev.create_u32_from_vec_u8(rep.scales),
            rows: out_dim,
            cols: in_dim,
            qs_row_stride_u32: rep.qs_row_stride_u32,
            scales_per_row_u32: rep.scales_per_row_u32,
        };
        let merged_q8 = merge_weight_matrix_q8_0(&dev, &base_mat, q_pair, 1.0).unwrap();
        let merged_bf16 = merge_weight_matrix_bf16(&dev, &base_mat, q_pair, 1.0).unwrap();
        assert!(matches!(merged_q8, WeightMatrix::Q8_0SoA { .. }));
        assert!(matches!(merged_bf16, WeightMatrix::Bf16Packed { .. }));

        let x = dev.create_f32(
            &(0..in_dim)
                .map(|i| (i as f32 * 0.05).sin())
                .collect::<Vec<_>>(),
        );
        let y_unmerged = dev.empty_f32(out_dim);
        base_mat.linear(&dev, &x, &y_unmerged, &dev.empty_f32(1024), 1);
        q_pair.apply_single(
            &dev,
            &x,
            &y_unmerged,
            &dev.empty_f32(64),
            1,
            out_dim,
            LoraExecMode::Auto,
            1.0,
        );
        let y_mq8 = dev.empty_f32(out_dim);
        merged_q8.linear(&dev, &x, &y_mq8, &dev.empty_f32(1024), 1);
        let y_mbf = dev.empty_f32(out_dim);
        merged_bf16.linear(&dev, &x, &y_mbf, &dev.empty_f32(1024), 1);

        let hu = dev.read_f32(&y_unmerged).unwrap();
        let hq = dev.read_f32(&y_mq8).unwrap();
        let hb = dev.read_f32(&y_mbf).unwrap();
        let d_q8 = hu
            .iter()
            .zip(hq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let d_bf = hu
            .iter()
            .zip(hb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d_q8 < 5e-2, "MergedQ8 diff={d_q8}");
        assert!(d_bf < 5e-2, "MergedBf16 diff={d_bf}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
