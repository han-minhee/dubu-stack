//! Native pure-Rust engine for `inclusionAI/GroovaMusic` (Producer AR LM + CFM FlowHead DiT +
//! 48 kHz stereo `MSVAE` BigVGAN-v2 waveform decoder).
//!
//! Verified against `inclusionAI/GroovaMusic`:
//! - `groova/config.json`: Qwen2.5 `base_lm` (`hidden=1536, ffn=8960, vocab=151936, QKV bias`),
//!   `residual_lm` (`no_rope=true`), `feat_encoder` (`64 -> 1024 -> 1536`),
//!   `dit_config` (`16` layers, `hidden=1536, ffn=6144, num_heads=16`,
//!   `cond_history_patches=4`, `cond_free_layers=5`), `abc_enabled=true`
//! - `msvae/bigvgan_v2_48khz_25hz_base_vae64.json`: `num_mels=64, out_channels=2`,
//!   `upsample_rates=[5,4,4,3,2,2,2]` (`1920x` -> `48 kHz` from `25 Hz`),
//!   `upsample_initial_channel=1536`, `resblock_kernel_sizes=[3,7,11]`, `snake_logscale=true`

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::read_safetensors_header;

mod cfm_dit;
mod msvae;
mod producer;
#[cfg(test)]
mod tests;

pub use cfm_dit::{
    ApgConfig, CfmMomentumBuffer, FlowHeadBlock, GroovaFlowHead, apg_combine, optimized_scale,
};
pub use msvae::{
    AmpBlock1, MsvaeBigVganConfig, MsvaeBigVganDecoder, MsvaeSafetensorsReport,
    inspect_msvae_safetensors,
};
pub use producer::{GroovaMusicProducer, GroovaProducerLayer, scalar_quantize_fsq};

/// Configuration for the `inclusionAI/GroovaMusic` Producer model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroovaMusicConfig {
    pub feat_dim: usize,
    pub patch_size: usize,
    pub lm_hidden_size: usize,
    pub lm_intermediate_size: usize,
    pub lm_num_layers: usize,
    pub lm_num_heads: usize,
    pub lm_num_kv_heads: usize,
    pub lm_vocab_size: usize,
    pub residual_lm_num_layers: usize,
    pub residual_lm_no_rope: bool,
    pub encoder_hidden_dim: usize,
    pub dit_hidden_dim: usize,
    pub dit_ffn_dim: usize,
    pub dit_num_heads: usize,
    pub dit_num_layers: usize,
    pub cond_history_patches: usize,
    pub cond_free_layers: usize,
    pub history_noise_mean: Vec<f32>,
    pub history_noise_std: Vec<f32>,
    pub abc_enabled: bool,
    pub abc_max_tokens: usize,
    pub max_length: usize,
}

impl GroovaMusicConfig {
    /// Production `inclusionAI/GroovaMusic` Producer configuration.
    pub fn groova_base() -> Self {
        Self {
            feat_dim: 64,
            patch_size: 1,
            lm_hidden_size: 1536,
            lm_intermediate_size: 8960,
            lm_num_layers: 28,
            lm_num_heads: 12,
            lm_num_kv_heads: 2,
            lm_vocab_size: 151936,
            residual_lm_num_layers: 8,
            residual_lm_no_rope: true,
            encoder_hidden_dim: 1024,
            dit_hidden_dim: 1536,
            dit_ffn_dim: 6144,
            dit_num_heads: 16,
            dit_num_layers: 16,
            cond_history_patches: 4,
            cond_free_layers: 5,
            history_noise_mean: vec![0.0; 64],
            history_noise_std: vec![0.23; 64],
            abc_enabled: true,
            abc_max_tokens: 8192,
            max_length: 9000,
        }
    }

    /// Compact synthetic configuration for unit & CPU-vs-GPU parity tests.
    pub fn tiny_for_test() -> Self {
        Self {
            feat_dim: 8,
            patch_size: 1,
            lm_hidden_size: 16,
            lm_intermediate_size: 32,
            lm_num_layers: 2,
            lm_num_heads: 2,
            lm_num_kv_heads: 1,
            lm_vocab_size: 32,
            residual_lm_num_layers: 1,
            residual_lm_no_rope: true,
            encoder_hidden_dim: 12,
            dit_hidden_dim: 16,
            dit_ffn_dim: 32,
            dit_num_heads: 2,
            dit_num_layers: 2,
            cond_history_patches: 2,
            cond_free_layers: 1,
            history_noise_mean: vec![0.0; 8],
            history_noise_std: vec![0.2; 8],
            abc_enabled: true,
            abc_max_tokens: 64,
            max_length: 128,
        }
    }

    /// Parse `groova/config.json`.
    pub fn from_config_json(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).context("parse GroovaMusic groova/config.json")?;
        let lm = v.get("lm_config");
        let dit = v.get("dit_config");
        let cfm = dit.and_then(|d| d.get("cfm_config"));
        let enc = v.get("encoder_config");
        let get_u = |obj: Option<&serde_json::Value>, k: &str, def: usize| -> usize {
            obj.and_then(|o| o.get(k))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(def as u64) as usize
        };
        let feat_dim = get_u(Some(&v), "feat_dim", 64);
        let read_vec = |k: &str, def: f32| -> Vec<f32> {
            cfm.and_then(|c| c.get(k))
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|x| x.as_f64().unwrap_or(def as f64) as f32)
                        .collect()
                })
                .unwrap_or_else(|| vec![def; feat_dim])
        };
        let cfg = Self {
            feat_dim,
            patch_size: get_u(Some(&v), "patch_size", 1),
            lm_hidden_size: get_u(lm, "hidden_size", 1536),
            lm_intermediate_size: get_u(lm, "intermediate_size", 8960),
            lm_num_layers: get_u(lm, "num_hidden_layers", 28),
            lm_num_heads: get_u(lm, "num_attention_heads", 12),
            lm_num_kv_heads: get_u(lm, "num_key_value_heads", 2),
            lm_vocab_size: get_u(lm, "vocab_size", 151936),
            residual_lm_num_layers: get_u(Some(&v), "residual_lm_num_layers", 8),
            residual_lm_no_rope: v
                .get("residual_lm_no_rope")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            encoder_hidden_dim: get_u(enc, "hidden_dim", 1024),
            dit_hidden_dim: get_u(dit, "hidden_dim", 1536),
            dit_ffn_dim: get_u(dit, "ffn_dim", 6144),
            dit_num_heads: get_u(dit, "num_heads", 16),
            dit_num_layers: get_u(dit, "num_layers", 16),
            cond_history_patches: get_u(dit, "cond_history_patches", 4),
            cond_free_layers: get_u(dit, "cond_free_layers", 5),
            history_noise_mean: read_vec("history_noise_mean", 0.0),
            history_noise_std: read_vec("history_noise_std", 0.23),
            abc_enabled: v
                .get("abc_enabled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            abc_max_tokens: get_u(Some(&v), "abc_max_tokens", 8192),
            max_length: get_u(Some(&v), "max_length", 9000),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.feat_dim > 0 && self.lm_hidden_size > 0,
            "dims must be > 0"
        );
        ensure!(
            self.dit_hidden_dim
                .is_multiple_of(self.dit_num_heads.max(1)),
            "dit_hidden_dim must be divisible by dit_num_heads"
        );
        ensure!(
            self.history_noise_mean.len() == self.feat_dim
                && self.history_noise_std.len() == self.feat_dim,
            "history_noise stats must match feat_dim"
        );
        Ok(())
    }
}

/// Header report for `groova/model.safetensors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroovaSafetensorsReport {
    pub path: String,
    pub total_tensors: usize,
    pub has_base_lm: bool,
    pub has_residual_lm: bool,
    pub has_feat_decoder: bool,
    pub has_abc_head: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect `groova/model.safetensors` header without loading tensor payloads.
pub fn inspect_groova_safetensors(path: &Path) -> Result<GroovaSafetensorsReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for meta in tensors.values() {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
    }
    Ok(GroovaSafetensorsReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        has_base_lm: tensors.contains_key("base_lm._model.embed_tokens.weight"),
        has_residual_lm: tensors.keys().any(|k| k.starts_with("residual_lm.")),
        has_feat_decoder: tensors.keys().any(|k| k.starts_with("feat_decoder.")),
        has_abc_head: tensors.contains_key("abc_head.weight"),
        dtype_counts: dtypes,
    })
}
