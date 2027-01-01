//! Native pure-Rust engine for `TelegramMessenger/TinyASR` (`TZF3` INT4 Zipformer2 &
//! `zapformer_v10`, plus `tinylid` 78-language spoken LID).
//!
//! Verified against `TelegramMessenger/TinyASR` (`en-ru-uk` `TZF3` config & 574-tensor float32
//! safetensors checkpoint):
//! - 6-stack multi-rate Zipformer2 encoder (`downsampling_factor = [1,2,4,8,4,2]`,
//!   `encoder_dim = [192,256,384,512,384,256]`, `num_heads = [4,4,4,8,4,4]`,
//!   `cnn_module_kernel = [31,31,15,15,15,31]`, `pos_dim = 48`)
//! - Causal `zapformer_v10` encoder variant with `Swash` activation
//! - Stateless RNN-T / TDT transducer decoder (`context = 2`, `decoder_dim = 512`, `joiner_dim = 512`)
//! - Runtime-dispatched SIMD INT4 dot-product kernels (`AVX2` / `ARM64 NEON` / scalar) plus
//!   optional GPU/NPU batch dispatch

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

mod decoder;
#[cfg(test)]
mod tests;
mod tzf;
mod zipformer;

pub use decoder::{
    TinyAsrDecoder, TinyAsrStream, TinyAsrTranscript, WordTimestamp, beam_search_transducer,
    greedy_transducer,
};
pub use tzf::{
    Int4BlockMatrix, TinyAsrSafetensorsReport, TinyAsrTzfReport, inspect_tinyasr_safetensors,
    inspect_tinyasr_tzf, inspect_tinyasr_tzf_gz, int4_gemm_simd, quantize_int4_blockwise,
};
pub use zipformer::{TinyAsrEncoder, TinyAsrEncoderLayer, TinyAsrStack, swash_inplace};

/// Encoder architecture family shipped by `TelegramMessenger/TinyASR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TinyAsrArch {
    Zipformer2,
    ZapformerV10,
}

/// Model configuration for a `TinyASR` language pack (`TZF3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyAsrConfig {
    pub format: String,
    pub architecture: TinyAsrArch,
    pub n_mels: usize,
    pub vocab_size: usize,
    pub blank_id: u32,
    pub shared: usize,
    pub lang_size: usize,
    pub languages: Vec<String>,
    pub pos_dim: usize,
    pub decoder_dim: usize,
    pub joiner_dim: usize,
    pub context_size: usize,
    pub left_context: usize,
    pub chunk_size: usize,
    pub num_encoder_layers: Vec<usize>,
    pub downsampling_factor: Vec<usize>,
    pub feedforward_dim: Vec<usize>,
    pub num_heads: Vec<usize>,
    pub encoder_dim: Vec<usize>,
    pub query_head_dim: Vec<usize>,
    pub value_head_dim: Vec<usize>,
    pub pos_head_dim: Vec<usize>,
    pub cnn_module_kernel: Vec<usize>,
}

impl TinyAsrConfig {
    /// Production `en-ru-uk` 6-stack Zipformer2 configuration verified against HF `config.json`.
    pub fn zipformer_en_ru_uk() -> Self {
        Self {
            format: "TZF3".to_owned(),
            architecture: TinyAsrArch::Zipformer2,
            n_mels: 80,
            vocab_size: 3104,
            blank_id: 0,
            shared: 32,
            lang_size: 1024,
            languages: vec!["en".into(), "ru".into(), "uk".into()],
            pos_dim: 48,
            decoder_dim: 512,
            joiner_dim: 512,
            context_size: 2,
            left_context: 128,
            chunk_size: 16,
            num_encoder_layers: vec![2, 2, 3, 3, 3, 2],
            downsampling_factor: vec![1, 2, 4, 8, 4, 2],
            feedforward_dim: vec![512, 768, 1024, 1536, 1024, 768],
            num_heads: vec![4, 4, 4, 8, 4, 4],
            encoder_dim: vec![192, 256, 384, 512, 384, 256],
            query_head_dim: vec![32; 6],
            value_head_dim: vec![12; 6],
            pos_head_dim: vec![4; 6],
            cnn_module_kernel: vec![31, 31, 15, 15, 15, 31],
        }
    }

    /// Compact synthetic config for unit and streaming parity tests.
    pub fn tiny_for_test(arch: TinyAsrArch) -> Self {
        Self {
            format: "TZF3".to_owned(),
            architecture: arch,
            n_mels: 16,
            vocab_size: 12,
            blank_id: 0,
            shared: 4,
            lang_size: 8,
            languages: vec!["en".into()],
            pos_dim: 8,
            decoder_dim: 16,
            joiner_dim: 16,
            context_size: 2,
            left_context: 8,
            chunk_size: 4,
            num_encoder_layers: vec![1, 1],
            downsampling_factor: vec![1, 2],
            feedforward_dim: vec![32, 32],
            num_heads: vec![2, 2],
            encoder_dim: vec![16, 16],
            query_head_dim: vec![8, 8],
            value_head_dim: vec![8, 8],
            pos_head_dim: vec![4, 4],
            cnn_module_kernel: vec![5, 3],
        }
    }

    /// Parse `checkpoints/float32/<pack>/config.json`.
    pub fn from_config_json(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).context("parse TinyASR config.json")?;
        let rc = v
            .get("runtime_config")
            .and_then(serde_json::Value::as_object)
            .context("missing runtime_config")?;
        let get_u = |k: &str, def: usize| -> usize {
            rc.get(k)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(def as u64) as usize
        };
        let n_stacks = get_u("n_stacks", 6);
        let read_vec = |prefix: &str, def: usize| -> Vec<usize> {
            (0..n_stacks)
                .map(|i| get_u(&format!("{prefix}.{i}"), def))
                .collect()
        };
        let arch = match v
            .get("architecture")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("zipformer")
        {
            s if s.contains("zapformer") => TinyAsrArch::ZapformerV10,
            _ => TinyAsrArch::Zipformer2,
        };
        let mut langs = Vec::new();
        if let Some(tc) = v.get("text_config").and_then(serde_json::Value::as_object) {
            let mut indexed: BTreeMap<usize, String> = BTreeMap::new();
            for (k, val) in tc {
                if let Some(rest) = k.strip_prefix("lang.")
                    && !rest.contains('.')
                    && let Ok(idx) = rest.parse::<usize>()
                    && let Some(s) = val.as_str()
                {
                    indexed.insert(idx, s.to_owned());
                }
            }
            langs = indexed.into_values().collect();
        }
        let cfg = Self {
            format: v
                .get("format")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("TZF3")
                .to_owned(),
            architecture: arch,
            n_mels: 80,
            vocab_size: get_u("vocab", 3104),
            blank_id: get_u("blank", 0) as u32,
            shared: get_u("shared", 32),
            lang_size: get_u("lang_size", 1024),
            languages: langs,
            pos_dim: get_u("pos_dim", 48),
            decoder_dim: get_u("decoder_dim", 512),
            joiner_dim: get_u("joiner_dim", 512),
            context_size: get_u("context", 2),
            left_context: get_u("left_context", 128),
            chunk_size: get_u("chunk", 16),
            num_encoder_layers: read_vec("num_encoder_layers", 2),
            downsampling_factor: read_vec("downsampling_factor", 1),
            feedforward_dim: read_vec("feedforward_dim", 512),
            num_heads: read_vec("num_heads", 4),
            encoder_dim: read_vec("encoder_dim", 256),
            query_head_dim: read_vec("query_head_dim", 32),
            value_head_dim: read_vec("value_head_dim", 12),
            pos_head_dim: read_vec("pos_head_dim", 4),
            cnn_module_kernel: read_vec("cnn_module_kernel", 15),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.num_encoder_layers.len();
        ensure!(n > 0, "TinyASR requires at least 1 encoder stack");
        ensure!(
            self.downsampling_factor.len() == n
                && self.feedforward_dim.len() == n
                && self.num_heads.len() == n
                && self.encoder_dim.len() == n
                && self.cnn_module_kernel.len() == n,
            "TinyASR encoder stack array lengths must match"
        );
        ensure!(self.vocab_size > 0, "vocab_size must be > 0");
        Ok(())
    }
}

/// Configuration for `tinylid` (78-language 4-bit Whisper-tiny spoken LID).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TinyLidConfig {
    pub num_languages: usize,
    pub n_mels: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_heads: usize,
    pub sample_rate: u32,
}

impl Default for TinyLidConfig {
    fn default() -> Self {
        Self {
            num_languages: 78,
            n_mels: 80,
            d_model: 384,
            encoder_layers: 4,
            encoder_heads: 6,
            sample_rate: 16_000,
        }
    }
}
