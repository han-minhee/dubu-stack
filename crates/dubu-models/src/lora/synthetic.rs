#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::PackedMoeProj;
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::WeightMatrix;
#[allow(unused_imports)]
use dubu_core::{
    DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes, repack_q8_0_multi_bytes,
};
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile, GgufWriter};
#[allow(unused_imports)]
use dubu_kernels::lora::{
    LoraGpuDtype, lora_bgmv_batch_y_strided, lora_expand_add_strided, lora_fused_apply_y_strided,
    lora_moe_topk_fused, lora_packed_expand_2, lora_packed_expand_3, lora_shrink,
};
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;
#[allow(unused_imports)]
use serde::{Deserialize, Serialize};
#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap};
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::str::FromStr;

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

pub(super) fn match_preset(name: &str, preset: LoraTargetPreset) -> bool {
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
pub(super) fn collect_synthetic_lora_entries(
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

pub(super) fn map_gguf_lora_key_to_hf(gguf_name: &str) -> Option<String> {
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
