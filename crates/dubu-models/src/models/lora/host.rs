use super::adapter::{LoraPair, MappedTarget, map_hf_lora_key_to_gguf};
use super::codec::decode_raw_slice_to_f32;
use super::{LoraAdapter, LoraDtype, LoraExecMode};
use crate::models::config::{ModelArch, ModelConfig, ModelError, Result};
use dubu_core::gguf::{GgmlType, GgufFile, GgufWriter};
use dubu_kernels::kernels::Device;
use half::{bf16, f16};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// Pure-CPU LoRA matrix pair `(A: [r, in_dim], B: [out_dim, r])` targeting one GGUF weight matrix.
/// Usable without initializing a GPU [`Device`] (e.g. during `dubu quantize --lora` or native merges).
#[derive(Clone, Debug)]
pub struct HostLoraPair {
    pub target: String,
    pub r: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pub a_f32: Vec<f32>,
    pub b_f32: Vec<f32>,
}

impl HostLoraPair {
    pub fn base_scale(&self) -> f32 {
        if self.r == 0 {
            return 0.0;
        }
        if self.use_rslora {
            self.alpha / (self.r as f32).sqrt()
        } else {
            self.alpha / (self.r as f32)
        }
    }
}

fn encode_f32_bytes(vals: &[f32], dtype: LoraDtype) -> Vec<u8> {
    match dtype {
        LoraDtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        LoraDtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        LoraDtype::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
    }
}

fn parse_dtype_tag(s: &str) -> Result<LoraDtype> {
    match s {
        "F32" => Ok(LoraDtype::F32),
        "F16" => Ok(LoraDtype::F16),
        "BF16" => Ok(LoraDtype::Bf16),
        other => Err(ModelError::Unsupported(format!(
            "unsupported safetensors LoRA dtype {other}"
        ))),
    }
}

fn parse_lora_pair_suffix(key: &str) -> Option<(&str, bool)> {
    if let Some(p) = key.strip_suffix(".lora_A.weight") {
        Some((p, true))
    } else if let Some(p) = key.strip_suffix(".lora_A.default.weight") {
        Some((p, true))
    } else if let Some(p) = key.strip_suffix(".lora_B.weight") {
        Some((p, false))
    } else {
        key.strip_suffix(".lora_B.default.weight")
            .map(|p| (p, false))
    }
}

fn resolve_module_alpha_r(
    cfg: &Value,
    raw_prefix: &str,
    default_r: usize,
    default_alpha: f32,
) -> (usize, f32) {
    let norm = raw_prefix
        .strip_prefix("base_model.model.")
        .unwrap_or(raw_prefix);
    let r = cfg
        .get("rank_pattern")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(norm).or_else(|| m.get(raw_prefix)))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default_r);
    let alpha = cfg
        .get("alpha_pattern")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(norm).or_else(|| m.get(raw_prefix)))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default_alpha);
    (r, alpha)
}

/// Load 2D LoRA pairs purely on CPU from a GGUF LoRA file or a PEFT directory / `.safetensors` file.
pub fn load_lora_host_f32(path: &Path) -> Result<BTreeMap<String, HostLoraPair>> {
    if path.is_dir()
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        load_lora_host_peft(path)
    } else {
        load_lora_host_gguf(path)
    }
}

fn load_lora_host_gguf(path: &Path) -> Result<BTreeMap<String, HostLoraPair>> {
    let gguf = GgufFile::open(path)?;
    if let Some(ty) = gguf.metadata.get_str("adapter.type")
        && !ty.eq_ignore_ascii_case("lora")
    {
        return Err(ModelError::Unsupported(format!(
            "GGUF adapter.type='{ty}' is not 'lora'"
        )));
    }
    let default_alpha = gguf.metadata.get_f32("adapter.lora.alpha");
    struct Raw {
        dims: Vec<usize>,
        f32s: Vec<f32>,
    }
    let mut by_target: BTreeMap<String, (Option<Raw>, Option<Raw>)> = BTreeMap::new();
    for (name, info) in &gguf.tensors {
        let (raw_target, is_a) = if let Some(t) = name
            .strip_suffix(".lora_a")
            .or_else(|| name.strip_suffix(".lora_a.weight"))
        {
            (t, true)
        } else if let Some(t) = name
            .strip_suffix(".lora_b")
            .or_else(|| name.strip_suffix(".lora_b.weight"))
        {
            (t, false)
        } else {
            continue;
        };
        let target = if raw_target.ends_with(".weight") {
            raw_target.to_owned()
        } else {
            format!("{raw_target}.weight")
        };
        if info.dims.is_empty() || info.dims.len() > 2 {
            continue;
        }
        let dt = info.ggml_type.to_dtype()?;
        let raw = gguf.tensor_bytes(name)?;
        let n_elems: usize = info.dims.iter().product();
        let mut f32s = vec![0.0f32; n_elems];
        dubu_core::core::dequantize_row(dt, raw, &mut f32s)?;
        let entry = by_target.entry(target).or_default();
        let r = Raw {
            dims: info.dims.clone(),
            f32s,
        };
        if is_a {
            entry.0 = Some(r);
        } else {
            entry.1 = Some(r);
        }
    }
    let mut out = BTreeMap::new();
    for (target, (a_opt, b_opt)) in by_target {
        let (Some(a), Some(b)) = (a_opt, b_opt) else {
            continue;
        };
        // GGML 2D dims: [in_dim, r] for A, [r, out_dim] for B (row-major [r, in_dim] & [out_dim, r]).
        // GgufFile::open strips trailing singleton dims, so rank-1 A ([in_dim, 1]) arrives as 1D [in_dim].
        let (in_dim, r) = (a.dims[0], a.dims.get(1).copied().unwrap_or(1));
        let (r_b, out_dim) = (b.dims[0], b.dims.get(1).copied().unwrap_or(1));
        if r == 0 || r != r_b {
            return Err(ModelError::Unsupported(format!(
                "rank mismatch loading GGUF LoRA {target}: A rank={r}, B rank={r_b}"
            )));
        }
        let alpha = default_alpha.unwrap_or(r as f32);
        out.insert(
            target.clone(),
            HostLoraPair {
                target,
                r,
                in_dim,
                out_dim,
                alpha,
                use_rslora: false,
                a_f32: a.f32s,
                b_f32: b.f32s,
            },
        );
    }
    Ok(out)
}

fn load_lora_host_peft(path: &Path) -> Result<BTreeMap<String, HostLoraPair>> {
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
    let cfg_path = dir.join("adapter_config.json");
    let cfg_val: Value = if cfg_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| ModelError::Unsupported(format!("read adapter_config.json: {e}")))?;
        serde_json::from_str(&raw)
            .map_err(|e| ModelError::Unsupported(format!("parse adapter_config.json: {e}")))?
    } else {
        Value::Object(serde_json::Map::new())
    };
    let default_r = cfg_val.get("r").and_then(Value::as_u64).unwrap_or(0) as usize;
    let default_alpha = cfg_val
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .unwrap_or(default_r as f64) as f32;
    let use_rslora = cfg_val
        .get("use_rslora")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let data = std::fs::read(&st_path)
        .map_err(|e| ModelError::Unsupported(format!("read {}: {e}", st_path.display())))?;
    if data.len() < 8 {
        return Err(ModelError::Unsupported("truncated safetensors".into()));
    }
    let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    if 8 + hlen > data.len() {
        return Err(ModelError::Unsupported(
            "invalid safetensors header length".into(),
        ));
    }
    let header: Value = serde_json::from_slice(&data[8..8 + hlen])
        .map_err(|e| ModelError::Unsupported(format!("parse safetensors header: {e}")))?;
    let obj = header
        .as_object()
        .ok_or_else(|| ModelError::Unsupported("safetensors header is not an object".into()))?;
    let body = &data[8 + hlen..];

    struct Raw {
        shape: Vec<usize>,
        f32s: Vec<f32>,
        alpha: f32,
        r_cfg: usize,
    }
    let mut by_target: BTreeMap<String, (Option<Raw>, Option<Raw>)> = BTreeMap::new();
    for (key, meta) in obj {
        if key == "__metadata__" {
            continue;
        }
        let Some((prefix, is_a)) = parse_lora_pair_suffix(key) else {
            continue;
        };
        let Some(MappedTarget::Matrix(gguf_name)) = map_hf_lora_key_to_gguf(prefix) else {
            continue;
        };
        let dt_str = meta.get("dtype").and_then(Value::as_str).unwrap_or("");
        let dt = parse_dtype_tag(dt_str)?;
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        if shape.len() != 2 {
            continue;
        }
        let offs = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| ModelError::Unsupported(format!("missing data_offsets for {key}")))?;
        let s0 = offs[0].as_u64().unwrap_or(0) as usize;
        let s1 = offs[1].as_u64().unwrap_or(0) as usize;
        if s1 > body.len() || s0 > s1 {
            return Err(ModelError::Unsupported(format!(
                "invalid data_offsets for {key}"
            )));
        }
        let f32s = decode_raw_slice_to_f32(&body[s0..s1], dt)?;
        let (r_cfg, alpha) = resolve_module_alpha_r(&cfg_val, prefix, default_r, default_alpha);
        let entry = by_target.entry(gguf_name).or_default();
        let raw = Raw {
            shape,
            f32s,
            alpha,
            r_cfg,
        };
        if is_a {
            entry.0 = Some(raw);
        } else {
            entry.1 = Some(raw);
        }
    }

    let mut out = BTreeMap::new();
    for (target, (a_opt, b_opt)) in by_target {
        let (Some(a), Some(b)) = (a_opt, b_opt) else {
            continue;
        };
        let (r, in_dim) = (a.shape[0], a.shape[1]);
        let (out_dim, r_b) = (b.shape[0], b.shape[1]);
        if r == 0 || r != r_b {
            return Err(ModelError::Unsupported(format!(
                "rank mismatch loading PEFT LoRA {target}: A rank={r}, B rank={r_b}"
            )));
        }
        let alpha = if a.r_cfg > 0 { a.alpha } else { r as f32 };
        out.insert(
            target.clone(),
            HostLoraPair {
                target,
                r,
                in_dim,
                out_dim,
                alpha,
                use_rslora,
                a_f32: a.f32s,
                b_f32: b.f32s,
            },
        );
    }
    Ok(out)
}

/// Architecture-aware mapping from a GGUF 2D tensor key to a Hugging Face PEFT module prefix.
pub fn map_gguf_lora_key_to_hf_for_arch(
    gguf_name: &str,
    arch: ModelArch,
    cfg: &ModelConfig,
) -> Option<String> {
    let rest = gguf_name.strip_prefix("blk.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let l: usize = l_str.parse().ok()?;
    match arch {
        ModelArch::NemoChonk => {
            let is_gdp = cfg
                .frontier
                .nemochonk
                .is_gdp
                .get(l)
                .copied()
                .unwrap_or(false);
            let suffix = match tail {
                "attn_output.weight" if is_gdp => "self_attn.out_proj",
                "attn_output.weight" => "self_attn.o_proj",
                "ffn_down.weight" => "mlp.down_proj",
                "ffn_down_shexp.weight" => "mlp.shared_experts.down_proj",
                "ffn_latent_up.weight" => "mlp.fc2_latent_proj",
                _ => return None,
            };
            Some(format!(
                "base_model.model.model.language_model.layers.{l}.{suffix}"
            ))
        }
        ModelArch::MuseGlimmer => {
            let suffix = match tail {
                "attn_q.weight" => "self_attn.q_proj",
                "attn_k.weight" => "self_attn.k_proj",
                "attn_v.weight" => "self_attn.v_proj",
                "attn_output.weight" => "self_attn.o_proj",
                "ffn_gate.weight" => "mlp.gate_proj",
                "ffn_up.weight" => "mlp.up_proj",
                "ffn_down.weight" => "mlp.down_proj",
                _ => return None,
            };
            Some(format!(
                "base_model.model.model.language_model.layers.{l}.{suffix}"
            ))
        }
        _ => super::synthetic::map_gguf_lora_key_to_hf(gguf_name),
    }
}

/// Write host LoRA pairs to a GGUF adapter file readable by [`LoraAdapter::from_gguf`].
pub fn save_lora_gguf(pairs: &[HostLoraPair], dtype: LoraDtype, out_path: &Path) -> Result<()> {
    if pairs.is_empty() {
        return Err(ModelError::Unsupported(
            "cannot save empty GGUF LoRA adapter".into(),
        ));
    }
    let ggml_ty = match dtype {
        LoraDtype::F32 => GgmlType::F32,
        LoraDtype::F16 => GgmlType::F16,
        LoraDtype::Bf16 => GgmlType::BF16,
    };
    let default_alpha = pairs[0].alpha;
    let mut encoded: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(pairs.len() * 2);
    for pair in pairs {
        if pair.a_f32.len() != pair.r * pair.in_dim || pair.b_f32.len() != pair.out_dim * pair.r {
            return Err(ModelError::Unsupported(format!(
                "shape mismatch saving GGUF LoRA {}",
                pair.target
            )));
        }
        let target_scale = default_alpha / (pair.r.max(1) as f32);
        let pair_scale = pair.base_scale();
        let b_adj: Vec<f32> = if (pair_scale - target_scale).abs() > 1e-7 && target_scale > 0.0 {
            let mult = pair_scale / target_scale;
            pair.b_f32.iter().map(|&v| v * mult).collect()
        } else {
            pair.b_f32.clone()
        };
        encoded.push((
            format!("{}.lora_a", pair.target),
            vec![pair.in_dim, pair.r],
            encode_f32_bytes(&pair.a_f32, dtype),
        ));
        encoded.push((
            format!("{}.lora_b", pair.target),
            vec![pair.r, pair.out_dim],
            encode_f32_bytes(&b_adj, dtype),
        ));
    }
    let mut writer = GgufWriter::new();
    writer.add_str("general.type", "adapter");
    writer.add_str("adapter.type", "lora");
    // Preserve exact per-pair scaling when ranks vary by folding into B relative to default_alpha.
    writer.add_f32("adapter.lora.alpha", default_alpha);
    for (name, dims, bytes) in &encoded {
        writer.add_tensor(name.clone(), dims.clone(), ggml_ty, bytes.as_slice());
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| ModelError::Unsupported(format!("create lora parent dir: {e}")))?;
    }
    writer.write_to(out_path)?;
    Ok(())
}

/// Write host LoRA pairs to a Hugging Face PEFT directory (`adapter_config.json` + `adapter_model.safetensors`).
pub fn save_lora_peft(
    pairs: &[HostLoraPair],
    arch: ModelArch,
    cfg: &ModelConfig,
    dtype: LoraDtype,
    out_dir: &Path,
) -> Result<()> {
    if pairs.is_empty() {
        return Err(ModelError::Unsupported(
            "cannot save empty PEFT LoRA adapter".into(),
        ));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ModelError::Unsupported(format!("create peft dir: {e}")))?;

    let default_r = pairs[0].r;
    let default_alpha = pairs[0].alpha;
    let use_rslora = pairs[0].use_rslora;
    let st_dtype = match dtype {
        LoraDtype::F32 => "F32",
        LoraDtype::F16 => "F16",
        LoraDtype::Bf16 => "BF16",
    };

    let mut hdr = serde_json::Map::new();
    let mut raw_data = Vec::new();
    let mut target_modules = BTreeSet::new();
    let mut rank_pattern = serde_json::Map::new();
    let mut alpha_pattern = serde_json::Map::new();

    for pair in pairs {
        let hf_prefix =
            map_gguf_lora_key_to_hf_for_arch(&pair.target, arch, cfg).ok_or_else(|| {
                ModelError::Unsupported(format!(
                    "no HF PEFT mapping for {} on {:?}",
                    pair.target, arch
                ))
            })?;
        let bare_prefix = hf_prefix
            .strip_prefix("base_model.model.")
            .unwrap_or(&hf_prefix);
        if let Some((_, leaf)) = bare_prefix.rsplit_once('.') {
            target_modules.insert(leaf.to_owned());
        }
        if pair.r != default_r {
            rank_pattern.insert(bare_prefix.to_owned(), serde_json::json!(pair.r));
        }
        if (pair.alpha - default_alpha).abs() > 1e-6 {
            alpha_pattern.insert(bare_prefix.to_owned(), serde_json::json!(pair.alpha));
        }
        let a_bytes = encode_f32_bytes(&pair.a_f32, dtype);
        let b_bytes = encode_f32_bytes(&pair.b_f32, dtype);
        let a0 = raw_data.len();
        raw_data.extend_from_slice(&a_bytes);
        let a1 = raw_data.len();
        hdr.insert(
            format!("{hf_prefix}.lora_A.weight"),
            serde_json::json!({
                "dtype": st_dtype,
                "shape": [pair.r, pair.in_dim],
                "data_offsets": [a0, a1],
            }),
        );
        let b0 = raw_data.len();
        raw_data.extend_from_slice(&b_bytes);
        let b1 = raw_data.len();
        hdr.insert(
            format!("{hf_prefix}.lora_B.weight"),
            serde_json::json!({
                "dtype": st_dtype,
                "shape": [pair.out_dim, pair.r],
                "data_offsets": [b0, b1],
            }),
        );
    }

    let cfg_json = serde_json::json!({
        "r": default_r,
        "lora_alpha": default_alpha,
        "peft_type": "LORA",
        "use_rslora": use_rslora,
        "use_dora": false,
        "target_modules": target_modules.into_iter().collect::<Vec<_>>(),
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
    });
    std::fs::write(
        out_dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&cfg_json)
            .map_err(|e| ModelError::Unsupported(format!("serialize adapter_config.json: {e}")))?,
    )
    .map_err(|e| ModelError::Unsupported(format!("write adapter_config.json: {e}")))?;

    let hdr_bytes = serde_json::Value::Object(hdr).to_string().into_bytes();
    let mut out_bytes = Vec::with_capacity(8 + hdr_bytes.len() + raw_data.len());
    out_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out_bytes.extend_from_slice(&hdr_bytes);
    out_bytes.extend_from_slice(&raw_data);
    std::fs::write(out_dir.join("adapter_model.safetensors"), out_bytes)
        .map_err(|e| ModelError::Unsupported(format!("write adapter_model.safetensors: {e}")))?;
    Ok(())
}

impl LoraAdapter {
    /// Build a GPU [`LoraAdapter`] directly from in-memory [`HostLoraPair`]s (zero disk I/O).
    pub fn from_host_pairs(
        dev: &Device,
        name: impl Into<String>,
        host_pairs: &[HostLoraPair],
        dtype: LoraDtype,
        exec_mode: LoraExecMode,
        user_scale: f32,
    ) -> Result<Self> {
        let mut pairs = HashMap::with_capacity(host_pairs.len());
        for hp in host_pairs {
            if hp.r == 0 {
                continue;
            }
            if hp.a_f32.len() != hp.r * hp.in_dim || hp.b_f32.len() != hp.out_dim * hp.r {
                return Err(ModelError::Unsupported(format!(
                    "shape mismatch uploading LoRA pair {}",
                    hp.target
                )));
            }
            let pair = LoraPair::from_host_f32(
                dev,
                hp.target.clone(),
                hp.r,
                hp.in_dim,
                hp.out_dim,
                1,
                hp.alpha,
                hp.base_scale(),
                user_scale,
                dtype,
                &hp.a_f32,
                &hp.b_f32,
            );
            pairs.insert(hp.target.clone(), pair);
        }
        Ok(Self {
            name: name.into(),
            source: PathBuf::from("<in-memory>"),
            user_scale,
            dtype,
            exec_mode,
            pairs,
            packed_qkv: HashMap::new(),
            packed_sh_gu: HashMap::new(),
        })
    }
}
