use super::*;

use crate::models::config::{ModelError, Result};
use dubu_core::core::{DType, dequantize_row};
use dubu_core::gguf::{GgmlType, GgufFile};
use dubu_kernels::kernels::lora::{
    lora_expand_add_strided, lora_fused_apply_y_strided, lora_moe_topk_fused, lora_packed_expand_2,
    lora_packed_expand_3, lora_shrink,
};
use dubu_kernels::kernels::{Device, GpuBuffer};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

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
        dev: &Device,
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
    pub fn unpack_to_f32(&self, dev: &Device) -> Result<(Vec<f32>, Vec<f32>)> {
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
        dev: &Device,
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
        let mode = if matches!(mode, LoraExecMode::FusedWave32 | LoraExecMode::Auto)
            && !dev.has_fixed_plane_dim(32)
        {
            LoraExecMode::ScaleFolded
        } else {
            mode
        };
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
                if !dev.has_fixed_plane_dim(32) {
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
                        if use_folded {
                            &self.b_scaled_words
                        } else {
                            &self.b_words
                        },
                        dt,
                        h_scratch,
                        y,
                        batch,
                        self.out_dim,
                        y_stride,
                        self.r,
                        0,
                        self.r,
                        if use_folded { 1.0 } else { eff_scale },
                    );
                } else if use_folded {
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
        dev: &Device,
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
    pub fn from_pairs(dev: &Device, pairs: &[&LoraPair]) -> Result<Self> {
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
        dev: &Device,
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
        dev: &Device,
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
        dev: &Device,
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
        dev: &Device,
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
        dev: &Device,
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

    fn build_packed_groups(&mut self, dev: &Device) -> Result<()> {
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
pub(super) enum MappedTarget {
    Matrix(String),
    ExpertSlice(String, usize),
}

pub(super) fn map_hf_lora_key_to_gguf(raw_prefix: &str) -> Option<MappedTarget> {
    let p = raw_prefix
        .strip_prefix("base_model.model.")
        .unwrap_or(raw_prefix);
    let p = p.strip_prefix("model.").unwrap_or(p);
    let p = p.strip_prefix("language_model.").unwrap_or(p);
    let p = p.strip_prefix("model.").unwrap_or(p);
    let rest = p.strip_prefix("layers.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let l: usize = l_str.parse().ok()?;
    let mapped = match tail {
        "self_attn.q_proj" => format!("blk.{l}.attn_q.weight"),
        "self_attn.k_proj" => format!("blk.{l}.attn_k.weight"),
        "self_attn.v_proj" => format!("blk.{l}.attn_v.weight"),
        "self_attn.o_proj" | "self_attn.out_proj" => format!("blk.{l}.attn_output.weight"),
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
        "mlp.shared_expert.gate_proj" | "mlp.shared_experts.gate_proj" => {
            format!("blk.{l}.ffn_gate_shexp.weight")
        }
        "mlp.shared_expert.up_proj" | "mlp.shared_experts.up_proj" => {
            format!("blk.{l}.ffn_up_shexp.weight")
        }
        "mlp.shared_expert.down_proj" | "mlp.shared_experts.down_proj" => {
            format!("blk.{l}.ffn_down_shexp.weight")
        }
        "mlp.fc2_latent_proj" | "mlp.routed_expert_up_proj" => {
            format!("blk.{l}.ffn_latent_up.weight")
        }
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
