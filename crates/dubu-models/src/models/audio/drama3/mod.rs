//! Native pure-Rust engine for `fishaudio/drama-3` (`fish_omni`, 35B MoE / 3B active).
//!
//! Verified against `fishaudio/drama-3/config.json` and `model.safetensors.index.json`
//! (`62,245` tensors across 15 shards, `~39.6 GB` total):
//! - **Text Backbone** (`40` layers, 3:1 Gated DeltaNet : Full GQA):
//!   - `hidden_size = 2048`, `zero-centered RMSNorm` (`(1 + weight) * rms_norm(x)`)
//!   - `256` experts top-8 (`moe_intermediate_size = 512`), natively stored in blockwise
//!     `[128, 128]` OCP FP8 E4M3FN (`bsgemm-moe`), plus sigmoid-gated shared expert
//!   - `10` full GQA layers (`16H / 2KVH`, `head_dim = 256`, `attn_output_gate = true`,
//!     25% partial RoPE `rope_theta = 1e7`)
//!   - `vocab_size = 252288`, `semantic_start = 248099..252194`, `audio_pad = 248076`, `eos = 248046`
//! - **Codebook-MTP Audio Decoder** (`10` codebooks, `vocab = 4096`):
//!   - `4` shared enrichment layers (`audio_decoder_mtp_shared.layers.0..3`)
//!   - `9` causal codebook MTP layers (`audio_decoder_mtp.layers.0..8`, `heads.0..8`)
//! - **Codec:** 44.1 kHz RVQ/DAC decoder (`codec.pth`)
//! - **Prompt format:** `reference-bracket-v1` with `<|speaker:0|>`..`<|speaker:15|>` & point tags

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

mod audio_decoder;
mod backbone;
mod codec;
mod prompt;
#[cfg(test)]
mod tests;

pub use audio_decoder::Drama3AudioDecoderMtp;
pub use backbone::{
    Drama3DeltaNetState, Drama3TextBackbone, Fp8BlockMatrix, zero_centered_rms_norm,
};
pub use codec::{Drama3CodecConfig, Drama3CodecDecoder};
pub use prompt::{
    Drama3ReferenceClip, Drama3SpeechRequest, MAX_DRAMA3_SPEAKERS, chunk_long_text,
    format_reference_bracket_v1, validate_speaker_tags,
};

/// Architectural configuration for `fishaudio/drama-3`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Drama3Config {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub full_attn_interval: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_head_dim: usize,
    pub linear_conv_kernel: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub fp8_block_size: [usize; 2],
    pub vocab_size: usize,
    pub semantic_start_token_id: u32,
    pub semantic_end_token_id: u32,
    pub audio_pad_token_id: u32,
    pub eos_token_id: u32,
    pub num_codebooks: usize,
    pub codebook_vocab_size: usize,
    pub shared_enrichment_layers: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl Drama3Config {
    /// Production `fishaudio/drama-3` configuration verified against HF `config.json`.
    pub fn drama3_35b_a3b() -> Self {
        Self {
            hidden_size: 2048,
            num_layers: 40,
            full_attn_interval: 4,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            linear_key_heads: 16,
            linear_value_heads: 32,
            linear_head_dim: 128,
            linear_conv_kernel: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_intermediate_size: 512,
            fp8_block_size: [128, 128],
            vocab_size: 252288,
            semantic_start_token_id: 248099,
            semantic_end_token_id: 252194,
            audio_pad_token_id: 248076,
            eos_token_id: 248046,
            num_codebooks: 10,
            codebook_vocab_size: 4096,
            shared_enrichment_layers: 4,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            hidden_size: 16,
            num_layers: 4,
            full_attn_interval: 4,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            partial_rotary_factor: 0.25,
            linear_key_heads: 2,
            linear_value_heads: 2,
            linear_head_dim: 8,
            linear_conv_kernel: 4,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 8,
            shared_intermediate_size: 8,
            fp8_block_size: [8, 8],
            vocab_size: 64,
            semantic_start_token_id: 32,
            semantic_end_token_id: 47,
            audio_pad_token_id: 31,
            eos_token_id: 2,
            num_codebooks: 4,
            codebook_vocab_size: 16,
            shared_enrichment_layers: 1,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

/// Validation report for `fishaudio/drama-3/model.safetensors.index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drama3IndexReport {
    pub path: String,
    pub total_tensors: usize,
    pub shard_count: usize,
    pub total_size_bytes: u64,
    pub has_language_model: bool,
    pub has_audio_decoder_mtp: bool,
    pub has_audio_decoder_shared: bool,
    pub fp8_scale_tensors: usize,
}

/// Validate a Drama 3 `model.safetensors.index.json` without loading multi-GB shards.
pub fn inspect_drama3_index(path: &Path) -> Result<Drama3IndexReport> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&raw).context("parse drama-3 index json")?;
    let wm = v
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .context("missing weight_map")?;
    let mut shards = BTreeSet::new();
    let mut has_lm = false;
    let mut has_mtp = false;
    let mut has_sh = false;
    let mut fp8_scales = 0usize;
    for (k, val) in wm {
        if let Some(s) = val.as_str() {
            shards.insert(s.to_owned());
        }
        if k.starts_with("model.language_model.") {
            has_lm = true;
        }
        if k.starts_with("audio_decoder_mtp.") {
            has_mtp = true;
        }
        if k.starts_with("audio_decoder_mtp_shared.") {
            has_sh = true;
        }
        if k.ends_with(".weight_scale_inv") {
            fp8_scales += 1;
        }
    }
    let total_size_bytes = v
        .get("metadata")
        .and_then(|m| m.get("total_size"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    Ok(Drama3IndexReport {
        path: path.display().to_string(),
        total_tensors: wm.len(),
        shard_count: shards.len(),
        total_size_bytes,
        has_language_model: has_lm,
        has_audio_decoder_mtp: has_mtp,
        has_audio_decoder_shared: has_sh,
        fp8_scale_tensors: fp8_scales,
    })
}
