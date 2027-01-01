//! Native pure-Rust full-duplex speech-to-speech engine for `inclusionAI/LLaDA3.0-Live`.
//!
//! Architecture verified against `inclusionAI/LLaDA3.0-Live`:
//! - **Thinker** (`7.9B` MoE, `1.3B` active):
//!   - Streaming Whisper-style audio encoder (`32` layers, `d_model=1280`, `20` heads, `ffn=5120`,
//!     `400 ms` 16 kHz mono chunk -> `5` embeddings) + 2-layer GELU projector (`1280 -> 1536`)
//!   - `24`-layer 3:1 **BiKDA** (`q/k/v_conv1d [2048,1,4]` causal + `conv1d_right [2048,1,3]`
//!     bidirectional preview) : **MLA** (`q_lora_rank=256`, `kv_lora_rank=512`, `qk_nope=128`,
//!     `qk_rope=64`, `v=128`, head-wise gate) + `128`-expert top-8 sigmoid group MoE
//!   - Self-speculative block-diffusion decoding (`llada_hybrid_bikda_ar2bd_v1`, `block_size=8`)
//!     with exact checkpoint/rollback state
//! - **Talker** (`28`-layer GQA, `hidden=2048, 16H/8KVH, head_dim=128`) +
//!   `TemporalCodebookMTP` (`4` shared + `15` residual codebook layers, `dim=1024`) +
//!   FP32 rotary delta KV-reindex for constant-memory infinite streaming
//! - **Code2Wav** (`24 kHz`, `12.5 Hz` frames = `1920` samples/`80 ms`, `1` semantic `4096` +
//!   `15` acoustic `2048` RVQ codebooks -> `8`-layer SWA `window=72` transformer -> `ConvTranspose1d`
//!   upsample `[8,5,4,3]` with `SnakeBeta`)

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::read_safetensors_header;

mod code2wav;
mod duplex;
mod talker;
#[cfg(test)]
mod tests;
mod thinker;

pub use code2wav::{Code2WavConfig, Code2WavDecoder};
pub use duplex::{
    DUPLEX_ATTRIBUTES, DelegationEvent, DelegationStream, DuplexChunk, DuplexIds, DuplexState,
};
pub use talker::{
    Llada3TalkerConfig, Llada3TalkerEngine, TalkerKvCache, rotate_keys_half_delta_fp32,
    rotate_keys_interleaved_delta_fp32,
};
pub use thinker::{BiKdaState, Llada3ThinkerConfig, Llada3ThinkerEngine, SelfSpecVerifyResult};

/// Top-level configuration bundling Thinker, Talker, Code2Wav, and Duplex protocol IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3LiveFullConfig {
    pub duplex: DuplexIds,
    pub thinker: Llada3ThinkerConfig,
    pub talker: Llada3TalkerConfig,
    pub code2wav: Code2WavConfig,
}

impl Llada3LiveFullConfig {
    pub fn production() -> Self {
        Self {
            duplex: DuplexIds::default(),
            thinker: Llada3ThinkerConfig::production(),
            talker: Llada3TalkerConfig::production(),
            code2wav: Code2WavConfig::production(),
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            duplex: DuplexIds::default(),
            thinker: Llada3ThinkerConfig::tiny_for_test(),
            talker: Llada3TalkerConfig::tiny_for_test(),
            code2wav: Code2WavConfig::tiny_for_test(),
        }
    }
}

/// Header report for `thinker/model.safetensors` or `talker/model.safetensors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3SafetensorsReport {
    pub path: String,
    pub total_tensors: usize,
    pub has_audio_encoder: bool,
    pub has_bikda_right_conv: bool,
    pub has_mtp_residual: bool,
    pub has_feedback_embeddings: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a `LLaDA3.0-Live` Thinker safetensors header without reading payload bytes.
pub fn inspect_llada3_thinker_safetensors(path: &Path) -> Result<Llada3SafetensorsReport> {
    inspect_llada3_safetensors(path)
}

/// Inspect a `LLaDA3.0-Live` Talker safetensors header without reading payload bytes.
pub fn inspect_llada3_talker_safetensors(path: &Path) -> Result<Llada3SafetensorsReport> {
    inspect_llada3_safetensors(path)
}

fn inspect_llada3_safetensors(path: &Path) -> Result<Llada3SafetensorsReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for meta in tensors.values() {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
    }
    Ok(Llada3SafetensorsReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        has_audio_encoder: tensors.keys().any(|k| k.contains("audio_encoder.")),
        has_bikda_right_conv: tensors.keys().any(|k| k.contains("conv1d_right")),
        has_mtp_residual: tensors.keys().any(|k| k.starts_with("mtp.residual.")),
        has_feedback_embeddings: tensors
            .keys()
            .any(|k| k.starts_with("feedback.embeddings.")),
        dtype_counts: dtypes,
    })
}
