pub use batcher::{BatcherConfig, BatcherStats, ContinuousBatcher};
use dubu_core::{
    DeviceProfile, NpuMode, NpuOffloadConfig, NpuRuntimeStats, SsdOffloadStats, UmaMemoryBudget,
};
use dubu_dist::{
    CommBackend, DistConfig, HeteroPolicy, NodeCapability, ParallelMode, WorkerCommand,
};
use dubu_gguf::GgufFile;
use dubu_kernels::UmaDevice;
use dubu_kv::{
    KvCompactionPolicy, KvCompactionStats, KvDType, KvOffloadStats, KvRopeShiftSpec,
    KvSsdSpillOptions, PagedKvCache, RecurrentStateSnapshot,
};
use dubu_models::{
    ExecutionScratch, Gemma4DecodeProfile, Hy4FlashDecodeProfile, LayerSpec, LoadOptions,
    MAX_SPEC_VERIFY_K, MiniMaxM3DecodeProfile, ModelArch, Qwen4DecodeProfile, ScopedForwardOptions,
    ScopedForwardOutput, ScopedForwardProfile, TransformerModel,
};
pub use dubu_models::{
    LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
};
use dubu_npu::NpuSession;
use dubu_tokenizer::{ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;
use thiserror::Error;
use tokio::sync::mpsc;

#[allow(unused_imports)]
use crate::*;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] dubu_core::CoreError),
    #[error("distributed error: {0}")]
    Dist(#[from] dubu_dist::DistError),
    #[error("GGUF error: {0}")]
    Gguf(#[from] dubu_gguf::GgufError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] dubu_tokenizer::TokenizerError),
    #[error("model error: {0}")]
    Model(#[from] dubu_models::ModelError),
    #[error("KV error: {0}")]
    Kv(#[from] dubu_kv::KvError),
    #[error("kernel error: {0}")]
    Kernel(#[from] dubu_kernels::KernelError),
    #[error("NPU error: {0}")]
    Npu(#[from] dubu_npu::NpuError),
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCompactionMode {
    #[default]
    Off,
    SinkSliding,
    AttentionMatching,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KvCompactionParams {
    pub mode: KvCompactionMode,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub target_tokens: usize,
    pub trigger_tokens: usize,
}

impl Default for KvCompactionParams {
    fn default() -> Self {
        Self {
            mode: KvCompactionMode::Off,
            sink_tokens: 64,
            recent_tokens: 256,
            target_tokens: 0,
            trigger_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    pub speculative_ngram: bool,
    pub speculative_mtp: bool,
    pub speculative_self_draft: bool,
    pub speculative_draft_k: usize,
    #[serde(default)]
    pub lora_adapter: Option<String>,
    #[serde(default)]
    pub kv_compaction: KvCompactionParams,
    /// Optional MoE-Spec active-expert union cap per layer during speculative verification.
    #[serde(default)]
    pub moe_spec_expert_budget: Option<usize>,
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
            speculative_ngram: false,
            speculative_mtp: false,
            speculative_self_draft: false,
            speculative_draft_k: 0,
            lora_adapter: None,
            kv_compaction: KvCompactionParams::default(),
            moe_spec_expert_budget: None,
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
    pub max_batch: usize,
    pub loras: Vec<LoraLoadSpec>,
    pub npu_offload: NpuOffloadConfig,
    pub reserve_ram_fraction: Option<f64>,
    pub moe_spec_expert_budget: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            load_options: LoadOptions::default(),
            max_context_len: 4096,
            kv_dtype: KvDType::Q8,
            max_batch: 128,
            loras: Vec::new(),
            npu_offload: NpuOffloadConfig::default(),
            reserve_ram_fraction: None,
            moe_spec_expert_budget: None,
        }
    }
}

pub(crate) struct Qwen4PrefixSnapshot {
    pub(crate) prefix_hashes: Vec<u64>,
    pub(crate) prefix_tokens: usize,
    pub(crate) pinned: bool,
    pub(crate) conv_states: Vec<(usize, Vec<f32>)>,
    pub(crate) ssm_states: Vec<(usize, Vec<f32>)>,
    pub(crate) indexer_k_raw: Vec<(usize, Vec<f32>)>,
    pub(crate) indexer_k_pool: Vec<(usize, Vec<f32>)>,
    pub(crate) indexer_k_pooled_blocks: Vec<(usize, usize)>,
}

pub(crate) enum ResolvedLora<'a> {
    None,
    Dyn(RwLockReadGuard<'a, LoraRegistry>, String),
    Model(&'a LoraAdapter),
}

impl<'a> ResolvedLora<'a> {
    pub(crate) fn context(&self) -> Option<LoraRuntimeContext<'_>> {
        match self {
            Self::None => None,
            Self::Dyn(reg, name) => reg.get(name).map(LoraRuntimeContext::Single),
            Self::Model(ad) => Some(LoraRuntimeContext::Single(ad)),
        }
    }
}
