use crate::engine::samplers::SamplerParams;
use crate::grammar::GrammarSpec;
pub use dubu_core::core::{DraftStrategyKind, SpeculativeConfig};
use dubu_core::core::{MemoryTiersConfig, NpuOffloadConfig, NpuRuntimeStats};
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::RwLockReadGuard;
use thiserror::Error;

use crate::engine::*;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] dubu_core::core::CoreError),
    #[error("distributed error: {0}")]
    Dist(#[from] dubu_dist::dist::DistError),
    #[error("GGUF error: {0}")]
    Gguf(#[from] dubu_core::gguf::GgufError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] dubu_tokenizer::tokenizer::TokenizerError),
    #[error("model error: {0}")]
    Model(#[from] dubu_models::models::ModelError),
    #[error("KV error: {0}")]
    Kv(#[from] dubu_kv::kv::KvError),
    #[error("kernel error: {0}")]
    Kernel(#[from] dubu_kernels::kernels::KernelError),
    #[error("NPU error: {0}")]
    Npu(#[from] dubu_npu::npu::NpuError),
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCompactionMode {
    #[default]
    Off,
    SinkSliding,
    AttentionMatching,
    ShadowKv,
    DeltaKv,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KvCompactionParams {
    pub mode: KvCompactionMode,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub target_tokens: usize,
    pub trigger_tokens: usize,
    /// Low-rank basis rank for `KvCompactionMode::ShadowKv` (`0` = `head_dim / 8`).
    pub shadow_rank: usize,
    /// Anchor interval for `KvCompactionMode::DeltaKv` (`0` = `8`).
    pub delta_anchor_stride: usize,
    /// Sparse V outlier retention fraction for `KvCompactionMode::ShadowKv` (`0.0` = `0.0025`).
    pub outlier_fraction: f32,
}

impl Default for KvCompactionParams {
    fn default() -> Self {
        Self {
            mode: KvCompactionMode::Off,
            sink_tokens: 64,
            recent_tokens: 256,
            target_tokens: 0,
            trigger_tokens: 0,
            shadow_rank: 0,
            delta_anchor_stride: 0,
            outlier_fraction: 0.0,
        }
    }
}

/// Scheduling priority class for [`ContinuousBatcher`] admission and preemption.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RequestPriority {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

fn default_one_usize() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub speculative: SpeculativeConfig,
    #[serde(default)]
    pub lora_adapter: Option<String>,
    #[serde(default)]
    pub kv_compaction: KvCompactionParams,
    #[serde(default)]
    pub sampler: SamplerParams,
    #[serde(default)]
    pub grammar: Option<GrammarSpec>,
    #[serde(default)]
    pub priority: RequestPriority,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: usize,
    #[serde(default)]
    pub prompt_logprobs: usize,
    #[serde(default = "default_one_usize")]
    pub n: usize,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            stop_tokens: Vec::new(),
            speculative: SpeculativeConfig::default(),
            lora_adapter: None,
            kv_compaction: KvCompactionParams::default(),
            sampler: SamplerParams::default(),
            grammar: None,
            priority: RequestPriority::Normal,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: 0,
            n: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub prefix_reused_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    #[serde(default)]
    pub tpot_ms: f64,
    #[serde(default)]
    pub itl_ms: Vec<f64>,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub effective_bandwidth_gbs: f64,
    pub peak_bandwidth_pct: f64,
    pub kernel_launches: u64,
    pub draft_accepted_tokens: usize,
    pub draft_proposed_tokens: usize,
    pub comm_ms: f64,
    pub rdma_tx_bytes: u64,
    pub rdma_rx_bytes: u64,
    pub allreduce_calls: u64,
    #[serde(default)]
    pub kv_compactions: usize,
    #[serde(default)]
    pub kv_tokens_evicted: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_compression_ratio: Option<f64>,
    #[serde(default)]
    pub npu: Option<NpuRuntimeStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchGenerationStats {
    pub slots: usize,
    pub total_prompt_tokens: usize,
    pub total_decode_tokens: usize,
    pub prefill_tok_s: f64,
    pub aggregate_decode_tok_s: f64,
    pub per_slot_decode_tok_s: f64,
    pub effective_bandwidth_gbs: f64,
}

#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub token_id: u32,
    pub text: String,
    pub finished: bool,
}

#[derive(Debug, Clone)]
pub struct LoraLoadSpec {
    pub path: PathBuf,
    pub name: Option<String>,
    pub scale: f32,
    pub mode: LoraExecMode,
    pub dtype: Option<LoraDtype>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraAdapterInfo {
    pub name: String,
    pub source: String,
    pub mode: String,
    pub dtype: String,
    pub scale: f32,
    pub n_targets: usize,
    pub total_bytes: usize,
    pub is_merged: bool,
    pub is_default: bool,
}

pub struct EngineConfig {
    pub load_options: LoadOptions,
    pub max_context_len: usize,
    pub kv_dtype: KvDType,
    pub kv_dtype_explicit: bool,
    pub max_batch: usize,
    pub loras: Vec<LoraLoadSpec>,
    pub npu_offload: NpuOffloadConfig,
    pub memory_tiers: MemoryTiersConfig,
    pub reserve_ram_fraction: Option<f64>,
    pub moe_spec_expert_budget: Option<usize>,
    pub recipe: String,
    pub custom_recipes:
        std::collections::BTreeMap<String, dubu_core::core::ExecutionRecipeOverride>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            load_options: LoadOptions::default(),
            max_context_len: 4096,
            kv_dtype: KvDType::Q8,
            kv_dtype_explicit: false,
            max_batch: 128,
            loras: Vec::new(),
            npu_offload: NpuOffloadConfig::default(),
            memory_tiers: MemoryTiersConfig::default(),
            reserve_ram_fraction: None,
            moe_spec_expert_budget: None,
            recipe: "auto".to_owned(),
            custom_recipes: std::collections::BTreeMap::new(),
        }
    }
}

pub struct Qwen4PrefixSnapshot {
    pub prefix_hashes: Vec<u64>,
    pub prefix_tokens: usize,
    pub pinned: bool,
    pub conv_states: Vec<(usize, Vec<f32>)>,
    pub ssm_states: Vec<(usize, Vec<f32>)>,
    pub indexer_k_raw: Vec<(usize, Vec<f32>)>,
    pub indexer_k_pool: Vec<(usize, Vec<f32>)>,
    pub indexer_k_pooled_blocks: Vec<(usize, usize)>,
}

pub enum ResolvedLora<'a> {
    None,
    Dyn(RwLockReadGuard<'a, LoraRegistry>, String),
    Model(&'a LoraAdapter),
}

impl<'a> ResolvedLora<'a> {
    pub fn context(&self) -> Option<LoraRuntimeContext<'_>> {
        match self {
            Self::None => None,
            Self::Dyn(reg, name) => reg.get(name).map(LoraRuntimeContext::Single),
            Self::Model(ad) => Some(LoraRuntimeContext::Single(ad)),
        }
    }
}
