//! Inference engine lifecycle, request scheduler, admission control, and layer inspection.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, RwLock};

use crate::core::MemoryBudget;
use crate::kernels::Device;
use crate::kv::PagedKvCache;
use crate::models::{ExecutionScratch, TransformerModel};
use crate::npu::NpuSession;
use crate::tokenizer::Tokenizer;

mod batcher;
mod generate;
mod helpers;
mod inspect;
mod lifecycle;
mod pooling;
pub mod runtime;
mod samplers;
mod sampling;
#[cfg(test)]
mod tests;
mod types;

pub use crate::grammar::{
    GrammarError, GrammarSession, GrammarSpec, StructuralTagRule, VocabMaskIndex,
};
pub use crate::models::{
    LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
};
pub use crate::spec::{
    GlobalSuffixTree, RejectionResult, SpeculativeRejectionSampler, SuffixConfig, SuffixStats,
};
pub use batcher::{
    BatcherConfig, BatcherScheduleOptions, BatcherStats, ContinuousBatcher, LatencyHistogram,
    SequenceOutput,
};
pub use lifecycle::EngineBuilder;
pub use pooling::{
    EmbeddingOptions, PoolingMode, RerankResult, cosine_similarity, pool_hidden_rows,
    rerank_scores, truncate_and_normalize,
};
pub use runtime::TopologyRuntimeSummary;
pub use samplers::{
    MirostatV2State, SampledToken, SamplerChain, SamplerParams, TopLogprob, compute_raw_logprobs,
};
pub use sampling::{LcgRng, sample_top_k_p, sample_top_k_p_pairs};
pub use types::{
    BatchGenerationStats, DraftStrategyKind, EngineConfig, EngineError, GenerateParams,
    GenerationStats, KvCompactionMode, KvCompactionParams, LoraAdapterInfo, LoraLoadSpec,
    RequestPriority, Result, SpeculativeConfig, TokenEvent,
};

pub(crate) use generate::qwen4_pinned_boundaries;
pub(crate) use helpers::{
    HERETIC_DEQUANT_TAG, HERETIC_IO_TAG, PP_TAG_STREAM_TOK0, PP_TAG_STREAM_TOK1,
    broadcast_u32_slice, cluster_min_batch, collect_slot_seqs_mut, decode_dtype_bytes_to_f32,
    encode_f32_to_dtype_bytes, lora_dtype_from_u8, lora_dtype_to_u8, lora_exec_mode_from_u8,
    lora_exec_mode_to_u8, pack_heretic_io_frame, recv_chunked_bytes, recv_len_prefixed_bytes,
    recv_u32_slice, resolve_model_path, send_chunked_bytes, send_len_prefixed_bytes,
    send_u32_slice, unpack_heretic_io_frame,
};
pub(crate) use sampling::{ngram_draft_smart, ngram_draft_smart_capped};
pub(crate) use types::{Qwen4PrefixSnapshot, ResolvedLora};

/// Thread-safe UMA inference engine owning the loaded model, paged KV cache,
/// pre-allocated scratch buffers, and tokenizer.
pub struct Engine {
    pub dev: Device,
    pub model: TransformerModel,
    pub tokenizer: Tokenizer,
    pub budget: MemoryBudget,
    pub npu: Arc<NpuSession>,
    draft_engine: Option<Arc<Engine>>,
    npu_draft_source: Option<Mutex<Box<dyn crate::npu::DraftTokenSource>>>,
    kv: Mutex<PagedKvCache>,
    context_len: usize,
    kv_block_size: usize,
    has_recurrent_layers: bool,
    chat_blocks: Arc<tokio::sync::Semaphore>,
    scratch: Mutex<ExecutionScratch>,
    qwen4_prefix_cache: Mutex<VecDeque<Qwen4PrefixSnapshot>>,
    dynamic_lora: RwLock<LoraRegistry>,
    moe_spec_expert_budget: Option<usize>,
    execution_recipe: crate::core::ExecutionRecipe,
    pub topology: runtime::RuntimeTopologyState,
}

impl Engine {
    /// Active [`crate::core::ExecutionRecipe`] resolved for this engine and device.
    pub fn execution_recipe(&self) -> &crate::core::ExecutionRecipe {
        &self.execution_recipe
    }
}
