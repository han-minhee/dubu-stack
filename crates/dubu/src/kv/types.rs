use crate::core::{DeviceProfile, SsdOffloadConfig, align_up};
use crate::kernels::{Device, GpuBuffer, sampling};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use thiserror::Error;

pub(crate) static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum KvError {
    #[error("KV cache out of physical blocks (requested {requested}, free {free})")]
    OutOfBlocks { requested: usize, free: usize },
    #[error("invalid KV cache config: {0}")]
    InvalidConfig(String),
    #[error("KV SSD spill I/O error: {0}")]
    SpillIo(String),
}

/// Priority class controlling prefix-cache eviction protection order.
///
/// Higher-value classes (`Interactive`) are protected behind lower-value classes
/// (`Background`, then `Normal`) when reclaiming physical KV blocks.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EvictionClass {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

/// LoRA-scoped prefix cache key: `(lora_scope, block_hash)`.
///
/// `lora_scope == 0` identifies the unadapted base model.
pub type PrefixKey = (u64, u64);

/// Read-only result returned by [`PagedKvCache::match_prefix_len`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixMatchInfo {
    /// Tokens matched contiguously from position 0 that are currently resident in RAM/VRAM.
    pub ram_tokens: usize,
    /// Tokens matched contiguously from position 0 that reside only on the SSD tier.
    pub ssd_tokens: usize,
    /// Total contiguous prefix tokens matched (`ram_tokens + ssd_tokens`).
    pub total_tokens: usize,
}

/// Configuration for content-addressed persistent NVMe KV prefix caching across restarts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPersistOptions {
    pub dir: PathBuf,
    pub model_fingerprint: String,
    /// Minimum prefix hit count required before opportunistic spill writes persist a block.
    #[serde(default = "default_min_hits_to_persist")]
    pub min_hits_to_persist: u32,
}

const fn default_min_hits_to_persist() -> u32 {
    2
}

/// Telemetry for the persistent NVMe KV prefix cache manifest and data store.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPersistStats {
    pub enabled: bool,
    pub persisted_blocks: u64,
    pub loaded_blocks: u64,
    pub skipped_low_hits: u64,
    pub rejected_corrupt: u64,
    pub manifest_saves: u64,
    pub recurrent_ckpts_persisted: u64,
    pub tbw_suppressed: u64,
    pub fingerprint_mismatch: bool,
    pub manifest_path: Option<PathBuf>,
}

/// Telemetry for prefix LRU eviction and optional SSD KV block spilling/restoring.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvOffloadStats {
    pub prefix_evictions: u64,
    pub ssd_spills: u64,
    pub ssd_restores: u64,
    pub ssd_bytes_written: u64,
    pub ssd_bytes_read: u64,
    pub ssd_cached_blocks: usize,
    #[serde(default)]
    pub ssd_direct_io_active: bool,
    #[serde(default)]
    pub ssd_async_writes_inflight: usize,
    #[serde(default)]
    pub ssd_inflight_hits: u64,
    #[serde(default)]
    pub ssd_batch_restores: u64,
    #[serde(default)]
    pub tbw_suppressed_spills: u64,
    #[serde(default)]
    pub stale_cqe_drops: u64,
    #[serde(default)]
    pub retired_pending_blocks: usize,
    #[serde(default)]
    pub recompute_skips: u64,
    #[serde(default)]
    pub prefix_lookup_tokens: u64,
    #[serde(default)]
    pub prefix_reused_tokens: u64,
    #[serde(default)]
    pub priority_evictions_background: u64,
    #[serde(default)]
    pub priority_evictions_normal: u64,
    #[serde(default)]
    pub priority_evictions_interactive: u64,
    #[serde(default)]
    pub persist_stats: Option<KvPersistStats>,
    #[serde(default)]
    pub spill_tier_stats: Vec<crate::core::TierChannelStats>,
}

impl KvOffloadStats {
    /// Ratio of reused prefix tokens to looked-up prompt tokens (`0.0` when no lookups occurred).
    pub fn prefix_hit_rate(&self) -> f64 {
        if self.prefix_lookup_tokens == 0 {
            0.0
        } else {
            self.prefix_reused_tokens as f64 / self.prefix_lookup_tokens as f64
        }
    }
}

/// Target hibernation depth for [`PagedKvCache::release_pool_for_sleep`] and `Engine::sleep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepLevel {
    /// Flush dirty prefixes to persistent storage, drop active KV & shrink scratch, retain
    /// weights/tokenizer/NPU session for fast wake.
    Level1Hibernate,
    /// Flush persistent KV manifest and mark the engine ready for full weight eviction.
    Level2Discard,
}

/// Current lifecycle residency state of an engine or paged KV pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepState {
    #[default]
    Awake,
    SleepingLevel1,
    SleepingLevel2,
}

/// Summary returned when transitioning an engine/KV pool into sleep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepReport {
    pub level: Option<SleepLevel>,
    pub freed_kv_blocks: usize,
    pub persisted_blocks: usize,
    pub advised_cold_bytes: u64,
}

/// Analytical cost model inputs for gating SSD prefix loads against recomputation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefixCostModel {
    pub active_params: f64,
    pub eff_flops_per_sec: f64,
    pub link_eff_bw_bytes_per_sec: f64,
}

/// Configuration for `PagedKvCache` SSD prefix block spilling and async writeback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KvSsdSpillOptions {
    pub max_bytes: u64,
    pub io_threads: usize,
    pub use_direct_io: bool,
    pub max_inflight_writes: usize,
    /// Optional daily NVMe write budget (bytes) to suppress opportunistic KV prefix spills.
    #[serde(default)]
    pub daily_tbw_budget_bytes: Option<u64>,
    /// Conservative-off by default (RFC Section D.7 / Tumkur et al. 2026).
    #[serde(default)]
    pub decode_kv_prefetch_enabled: bool,
    /// When `Some`, bypasses unlink-on-drop and persists blocks + manifest across restarts.
    #[serde(default)]
    pub persist: Option<KvPersistOptions>,
}

impl Default for KvSsdSpillOptions {
    fn default() -> Self {
        Self {
            max_bytes: 0,
            io_threads: 4,
            use_direct_io: true,
            max_inflight_writes: 16,
            daily_tbw_budget_bytes: None,
            decode_kv_prefetch_enabled: false,
            persist: None,
        }
    }
}

impl KvSsdSpillOptions {
    pub fn from_offload_config(cfg: &SsdOffloadConfig) -> Self {
        Self {
            max_bytes: cfg.kv_spill_max_bytes,
            io_threads: cfg.effective_io_threads(),
            use_direct_io: cfg.use_direct_io,
            max_inflight_writes: 16,
            daily_tbw_budget_bytes: None,
            decode_kv_prefetch_enabled: false,
            persist: None,
        }
    }
}

pub type Result<T> = std::result::Result<T, KvError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvDType {
    /// Packed IEEE-754 F16 (2 elements per `u32`).
    F16,
    /// Per-32-element Q8 blocks (9 `u32` words per 32 elements: 1 scale + 8 i8x4).
    Q8,
    /// Block-32 Hadamard 4-bit + UE5M3 scales (`17 u32` = `68 B` per 128 elements).
    Q4,
    /// Asymmetric KV: Keys in `Q4` (`17 u32` / 128 elems), Values in fixed Lloyd-Max 3-bit (`13 u32` = `52 B` / 128 elems).
    K4V3,
    /// Asymmetric KV: Keys in `Q4` (`17 u32` / 128 elems), Values in fixed Lloyd-Max 2-bit (`9 u32` = `36 B` / 128 elems).
    K4V2,
}

impl KvDType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::K4V3 => "k4v3",
            Self::K4V2 => "k4v2",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" => Ok(Self::F16),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            "k4v3" => Ok(Self::K4V3),
            "k4v2" => Ok(Self::K4V2),
            other => Err(KvError::InvalidConfig(format!(
                "unsupported kv-dtype '{other}' (expected f16, q8, q4, k4v3, or k4v2)"
            ))),
        }
    }

    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8)
    }

    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4)
    }

    pub const fn is_asymmetric_v3(self) -> bool {
        matches!(self, Self::K4V3 | Self::K4V2)
    }

    pub const fn uses_fwht(self) -> bool {
        matches!(self, Self::Q4 | Self::K4V3 | Self::K4V2)
    }

    pub const fn v_q_bits(self) -> u32 {
        match self {
            Self::K4V3 => 3,
            Self::K4V2 => 2,
            _ => 4,
        }
    }

    pub const fn min_words_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::F16 => head_dim / 2,
            Self::Q8 => (head_dim / 32) * 9,
            Self::Q4 | Self::K4V3 | Self::K4V2 => {
                let nb = head_dim.div_ceil(32);
                nb.div_ceil(4) + nb * 4
            }
        }
    }

    pub const fn v_min_words_per_head(self, head_dim: usize) -> usize {
        let nb = head_dim.div_ceil(32);
        match self {
            Self::F16 | Self::Q8 | Self::Q4 => self.min_words_per_head(head_dim),
            // 3b = 96 bits = 3 u32/blk + packed UE5M3 scales (`13 u32` / 128 elems).
            Self::K4V3 => nb.div_ceil(4) + nb * 3,
            // 2b = 64 bits = 2 u32/blk + packed UE5M3 scales (`9 u32` / 128 elems).
            Self::K4V2 => nb.div_ceil(4) + nb * 2,
        }
    }
}

/// Per-layer (or per-visit in looped models) KV cache specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerKvSpec {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// If `Some(src)`, shares K/V GPU storage with layer `src` (Gemma 4 / DeepSeek V4.1 KV sharing).
    pub shared_source: Option<usize>,
    /// If `true`, V cache aliases K cache (DeepSeek V4.1 MLA latent `K==V`, Gemma 4 alt-attention).
    pub kv_tied_k_v: bool,
    /// If `true`, layer uses recurrent SSM/DeltaNet state instead of attention KV cache.
    pub is_recurrent: bool,
    /// `0` = full causal, `> 0` = sliding window size.
    pub window_size: usize,
    /// Optional MSA indexer key dimension (`0` = no `IK_Q4_H` cache; e.g. `128` for MiniMax M3).
    #[serde(default)]
    pub indexer_k_dim: usize,
}

impl LayerKvSpec {
    pub const fn standard(n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            n_kv_heads,
            head_dim,
            shared_source: None,
            kv_tied_k_v: false,
            is_recurrent: false,
            window_size: 0,
            indexer_k_dim: 0,
        }
    }

    pub const fn recurrent() -> Self {
        Self {
            n_kv_heads: 0,
            head_dim: 0,
            shared_source: None,
            kv_tied_k_v: false,
            is_recurrent: true,
            window_size: 0,
            indexer_k_dim: 0,
        }
    }

    pub const fn mla_latent(head_dim: usize) -> Self {
        Self {
            n_kv_heads: 1,
            head_dim,
            shared_source: None,
            kv_tied_k_v: true,
            is_recurrent: false,
            window_size: 0,
            indexer_k_dim: 0,
        }
    }

    pub const fn with_indexer_k(mut self, indexer_k_dim: usize) -> Self {
        self.indexer_k_dim = indexer_k_dim;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCacheConfig {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub max_blocks: usize,
    pub dtype: KvDType,
    pub row_pad_bytes: usize,
    pub layer_specs: Vec<LayerKvSpec>,
}

impl KvCacheConfig {
    pub fn for_model(
        profile: &DeviceProfile,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        dtype: KvDType,
    ) -> Result<Self> {
        let specs = vec![LayerKvSpec::standard(n_kv_heads, head_dim); n_layers];
        Self::heterogeneous(profile, specs, max_seq_len, dtype)
    }

    pub fn heterogeneous(
        profile: &DeviceProfile,
        layer_specs: Vec<LayerKvSpec>,
        max_seq_len: usize,
        dtype: KvDType,
    ) -> Result<Self> {
        if layer_specs.is_empty() {
            return Err(KvError::InvalidConfig(
                "layer_specs must not be empty".into(),
            ));
        }
        for (idx, spec) in layer_specs.iter().enumerate() {
            if spec.is_recurrent {
                continue;
            }
            if let Some(src) = spec.shared_source
                && (src >= idx || layer_specs[src].is_recurrent)
            {
                return Err(KvError::InvalidConfig(format!(
                    "layer {idx} shared_source={src} invalid or references a recurrent layer"
                )));
            }
            let hd = spec.head_dim;
            let valid_hd = match dtype {
                KvDType::F16 => (8..=1024).contains(&hd) && hd.is_multiple_of(8),
                KvDType::Q8 | KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => {
                    (32..=1024).contains(&hd) && hd.is_multiple_of(32)
                }
            };
            if spec.kv_tied_k_v && dtype.is_asymmetric_v3() {
                return Err(KvError::InvalidConfig(format!(
                    "layer {idx} has tied K==V (MLA latent) which cannot use asymmetric {dtype:?}; use Q8 or F16"
                )));
            }
            if !valid_hd {
                return Err(KvError::InvalidConfig(format!(
                    "layer {idx} head_dim={hd} incompatible with {dtype:?}"
                )));
            }
            if spec.n_kv_heads == 0 {
                return Err(KvError::InvalidConfig(format!(
                    "layer {idx} n_kv_heads must be > 0"
                )));
            }
        }

        let block_size = 16usize;
        let max_blocks = max_seq_len.div_ceil(block_size).max(4);
        let first_attn = layer_specs
            .iter()
            .find(|s| !s.is_recurrent)
            .cloned()
            .unwrap_or_else(|| LayerKvSpec::standard(1, 32));
        Ok(Self {
            n_layers: layer_specs.len(),
            n_kv_heads: first_attn.n_kv_heads,
            head_dim: first_attn.head_dim,
            block_size,
            max_blocks,
            dtype,
            row_pad_bytes: profile.kv_row_pad_bytes,
            layer_specs,
        })
    }

    pub fn row_stride_u32_for(&self, head_dim: usize) -> usize {
        let raw = self.dtype.min_words_per_head(head_dim).max(1);
        // Q4 and asymmetric K4V3/K4V2 stay tightly packed without padding bloat.
        if matches!(self.dtype, KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2) {
            return raw;
        }
        let pad_words = (self.row_pad_bytes / 4).max(1);
        if pad_words > 1 {
            align_up(raw, pad_words)
        } else {
            raw
        }
    }

    pub fn v_row_stride_u32_for(&self, head_dim: usize) -> usize {
        let raw = self.dtype.v_min_words_per_head(head_dim).max(1);
        if matches!(self.dtype, KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2) {
            return raw;
        }
        let pad_words = (self.row_pad_bytes / 4).max(1);
        if pad_words > 1 {
            align_up(raw, pad_words)
        } else {
            raw
        }
    }

    pub fn layer_v_row_stride_u32(&self, layer_idx: usize) -> usize {
        let spec = &self.layer_specs[layer_idx];
        if spec.is_recurrent {
            return 1;
        }
        self.v_row_stride_u32_for(spec.head_dim)
    }

    pub fn layer_v_block_words(&self, layer_idx: usize) -> usize {
        let spec = &self.layer_specs[layer_idx];
        if spec.is_recurrent {
            return 1;
        }
        self.block_size * spec.n_kv_heads * self.layer_v_row_stride_u32(layer_idx)
    }

    /// Protect single-latent MLA caches (`kv_tied_k_v && n_kv_heads == 1`) from < 8-bit corruption.
    pub fn effective_layer_kv_dtype(&self, layer_idx: usize) -> KvDType {
        let spec = &self.layer_specs[layer_idx];
        if spec.kv_tied_k_v
            && spec.n_kv_heads == 1
            && !matches!(self.dtype, KvDType::F16 | KvDType::Q8)
        {
            KvDType::Q8
        } else {
            self.dtype
        }
    }

    pub fn indexer_row_stride_u32(&self, layer_idx: usize) -> usize {
        let dim = self.layer_specs[layer_idx].indexer_k_dim;
        if dim == 0 {
            0
        } else {
            KvDType::Q4.min_words_per_head(dim)
        }
    }

    pub fn row_stride_u32(&self) -> usize {
        self.row_stride_u32_for(self.head_dim)
    }

    pub fn layer_row_stride_u32(&self, layer_idx: usize) -> usize {
        let spec = &self.layer_specs[layer_idx];
        if spec.is_recurrent {
            return 1;
        }
        self.row_stride_u32_for(spec.head_dim)
    }

    pub fn block_words(&self) -> usize {
        self.block_size * self.n_kv_heads * self.row_stride_u32()
    }

    pub fn layer_block_words(&self, layer_idx: usize) -> usize {
        let spec = &self.layer_specs[layer_idx];
        if spec.is_recurrent {
            return 1;
        }
        self.block_size * spec.n_kv_heads * self.layer_row_stride_u32(layer_idx)
    }

    pub fn total_bytes(&self) -> u64 {
        let mut total = 0u64;
        for (idx, spec) in self.layer_specs.iter().enumerate() {
            if spec.is_recurrent || spec.shared_source.is_some() {
                continue;
            }
            let per_layer_k_words =
                (self.max_blocks as u64).saturating_mul(self.layer_block_words(idx) as u64);
            let per_layer_v_words = if spec.kv_tied_k_v {
                0u64
            } else {
                (self.max_blocks as u64).saturating_mul(self.layer_v_block_words(idx) as u64)
            };
            total = total.saturating_add(
                per_layer_k_words
                    .saturating_add(per_layer_v_words)
                    .saturating_mul(4),
            );
            if spec.indexer_k_dim > 0 {
                let ik_words = (self.max_blocks as u64)
                    .saturating_mul(self.block_size as u64)
                    .saturating_mul(self.indexer_row_stride_u32(idx) as u64);
                total = total.saturating_add(ik_words.saturating_mul(4));
            }
        }
        total
    }
}

/// Per-sequence block table, speculative decoding checkpoint state, and frontier recurrent/indexer caches.
#[derive(Debug, Clone)]
pub struct SequenceKv {
    pub block_table: Vec<u32>,
    pub gpu_table: GpuBuffer,
    pub seq_len: usize,
    pub prefix_hashes: Vec<u64>,
    /// Full token ID history up to `seq_len` (for Qwen 4 PLE & DeepSeek V4.1 Engram rolling n-gram hashes).
    pub token_history: Vec<u32>,
    /// Recurrent Conv1D state rings keyed by logical conv slot ID (DeltaNet, PLE conv, ShortConv).
    pub conv_states: HashMap<usize, GpuBuffer>,
    /// Recurrent Gated DeltaNet state matrices `[n_v_heads, d_k, d_v]` keyed by layer ID.
    pub ssm_states: HashMap<usize, GpuBuffer>,
    /// Raw indexer keys `[max_seq_len, idx_dim]` keyed by layer ID (QSA/MSA/CSA2).
    pub indexer_k_raw: HashMap<usize, GpuBuffer>,
    /// Pooled indexer keys `[max_pools, idx_dim]` keyed by layer ID (QSA).
    pub indexer_k_pool: HashMap<usize, GpuBuffer>,
    /// Number of completed pooled indexer blocks already reduced for layer ID.
    pub indexer_k_pooled_blocks: HashMap<usize, usize>,
    /// CSA2 compressed KV latent cache `[max_comp, kv_dim]` keyed by layer ID.
    pub comp_kv_cache: HashMap<usize, GpuBuffer>,
    /// CSA2 compressed indexer keys `[max_comp, idx_dim]` keyed by layer ID.
    pub comp_ik_cache: HashMap<usize, GpuBuffer>,
    /// CSA2 token-level uncompressed KV/IK/gate staging buffers keyed by layer ID.
    pub comp_staging_kv: HashMap<usize, GpuBuffer>,
    pub comp_staging_ik: HashMap<usize, GpuBuffer>,
    pub comp_staging_gates: HashMap<usize, GpuBuffer>,
    pub comp_blocks_done: HashMap<usize, usize>,
    /// Transient per-step selected sparse indices shared across DeepSeek V4.1 `topk_src` consumers.
    pub shared_sparse_sel: HashMap<usize, (GpuBuffer, GpuBuffer, usize)>,
    /// Reusable GPU buffers for DeepSeek V4.1 CSA2 top-k selection (not cleared per step).
    pub sparse_sel_pool: HashMap<usize, (GpuBuffer, GpuBuffer)>,
    /// Reusable GPU scratch buffers for zero-sync Qwen4 QSA block scoring & selection.
    pub qsa_scores: Option<GpuBuffer>,
    pub qsa_sel_pos: Option<GpuBuffer>,
    pub qsa_sel_cnt: Option<GpuBuffer>,
    /// Captured hardware execution graphs (HIP/CUDA) keyed by sublayer/layer tag.
    pub gpu_graphs: HashMap<usize, crate::kernels::GpuGraph>,
    /// Invalidated graphs retained for in-place `hipGraphExecUpdate` on re-capture.
    pub stale_gpu_graphs: HashMap<usize, crate::kernels::GpuGraph>,
    /// Keys whose scratch pools have been warmed at least once and are ready for capture.
    pub gpu_graph_warmed: std::collections::HashSet<usize>,
    /// Compact post-replay metadata per graph key (e.g., Qwen4 `(xn_ready, xn_fwht_q8_ready)`).
    pub gpu_graph_meta: HashMap<usize, u8>,
    /// Permanently disables graph capture/replay for this sequence after a capture/replay error.
    pub gpu_graph_disabled: bool,
    /// Last observed `ExecutionScratch::byte_len()`; changes invalidate captured graphs.
    pub gpu_graph_gen: u64,
}

impl SequenceKv {
    pub fn has_recurrent_states(&self) -> bool {
        !self.conv_states.is_empty()
            || !self.ssm_states.is_empty()
            || !self.comp_blocks_done.is_empty()
    }

    pub fn ensure_qsa_buffers(
        &mut self,
        dev: &Device,
        scores_len: usize,
        sel_pos_len: usize,
        batch: usize,
    ) -> (&GpuBuffer, &GpuBuffer, &GpuBuffer) {
        if self.qsa_scores.as_ref().is_none_or(|b| b.len < scores_len) {
            self.qsa_scores = Some(dev.empty_f32(scores_len.next_power_of_two().max(64)));
        }
        if self
            .qsa_sel_pos
            .as_ref()
            .is_none_or(|b| b.len < sel_pos_len)
        {
            self.qsa_sel_pos = Some(dev.empty_u32(sel_pos_len.next_power_of_two().max(64)));
        }
        if self.qsa_sel_cnt.as_ref().is_none_or(|b| b.len < batch) {
            self.qsa_sel_cnt = Some(dev.empty_u32(batch.next_power_of_two().max(16)));
        }
        (
            self.qsa_scores.as_ref().unwrap(),
            self.qsa_sel_pos.as_ref().unwrap(),
            self.qsa_sel_cnt.as_ref().unwrap(),
        )
    }

    pub fn ensure_sparse_sel_buffers(
        &mut self,
        dev: &Device,
        key: usize,
        ids_len: usize,
        cnt_len: usize,
    ) -> (GpuBuffer, GpuBuffer) {
        let entry = self.sparse_sel_pool.entry(key).or_insert_with(|| {
            (
                dev.empty_u32(ids_len.next_power_of_two().max(64)),
                dev.empty_u32(cnt_len.next_power_of_two().max(16)),
            )
        });
        if entry.0.len < ids_len {
            entry.0 = dev.empty_u32(ids_len.next_power_of_two().max(64));
        }
        if entry.1.len < cnt_len {
            entry.1 = dev.empty_u32(cnt_len.next_power_of_two().max(16));
        }
        (entry.0.clone(), entry.1.clone())
    }

    pub fn clear_step_caches(&mut self) {
        self.shared_sparse_sel.clear();
    }

    pub fn clear_gpu_graphs(&mut self) {
        self.gpu_graphs.clear();
        self.stale_gpu_graphs.clear();
        self.gpu_graph_warmed.clear();
        self.gpu_graph_meta.clear();
    }

    pub fn sync_gpu_graph_gen(&mut self, cur_gen: u64) {
        if self.gpu_graph_gen != cur_gen {
            self.stale_gpu_graphs.extend(self.gpu_graphs.drain());
            self.gpu_graph_warmed.clear();
            self.gpu_graph_meta.clear();
            self.gpu_graph_gen = cur_gen;
        }
    }

    pub fn clear_recurrent_states(&mut self) {
        self.token_history.clear();
        self.conv_states.clear();
        self.ssm_states.clear();
        self.indexer_k_raw.clear();
        self.indexer_k_pool.clear();
        self.indexer_k_pooled_blocks.clear();
        self.comp_kv_cache.clear();
        self.comp_ik_cache.clear();
        self.comp_staging_kv.clear();
        self.comp_staging_ik.clear();
        self.comp_staging_gates.clear();
        self.comp_blocks_done.clear();
        self.shared_sparse_sel.clear();
        self.sparse_sel_pool.clear();
        self.clear_gpu_graphs();
    }

    /// Snapshot all recurrent GPU states (`conv_states`, `ssm_states`) via device-to-device copies,
    /// reusing preallocated buffers in `dst` when lengths match.
    pub fn snapshot_recurrent_states(&self, dev: &Device, dst: &mut RecurrentStateSnapshot) {
        clone_gpu_state_map(dev, &self.conv_states, &mut dst.conv_states);
        clone_gpu_state_map(dev, &self.ssm_states, &mut dst.ssm_states);
    }

    /// Restore all recurrent GPU states (`conv_states`, `ssm_states`) from `src` via device-to-device copies.
    pub fn restore_recurrent_states(&mut self, dev: &Device, src: &RecurrentStateSnapshot) {
        clone_gpu_state_map(dev, &src.conv_states, &mut self.conv_states);
        clone_gpu_state_map(dev, &src.ssm_states, &mut self.ssm_states);
        self.clear_gpu_graphs();
    }
}

/// Snapshot of all GPU recurrent buffers (`conv_states` + `ssm_states`) for a sequence prefix or rollback point.
#[derive(Default)]
pub struct RecurrentStateSnapshot {
    pub conv_states: HashMap<usize, GpuBuffer>,
    pub ssm_states: HashMap<usize, GpuBuffer>,
}

impl RecurrentStateSnapshot {
    /// Copy one layer/slot's `conv_state` buffer into this snapshot via GPU D2D transfer,
    /// reusing preallocated buffers when lengths match.
    pub fn copy_conv_entry(&mut self, dev: &Device, slot: usize, src: &GpuBuffer) {
        copy_single_gpu_state(dev, slot, src, &mut self.conv_states);
    }

    /// Copy one layer's `ssm_state` buffer into this snapshot via GPU D2D transfer,
    /// reusing preallocated buffers when lengths match.
    pub fn copy_ssm_entry(&mut self, dev: &Device, layer: usize, src: &GpuBuffer) {
        copy_single_gpu_state(dev, layer, src, &mut self.ssm_states);
    }
}

pub(super) fn copy_single_gpu_state(
    dev: &Device,
    key: usize,
    src: &GpuBuffer,
    dst: &mut HashMap<usize, GpuBuffer>,
) {
    let needs_alloc = dst.get(&key).is_none_or(|b| b.len != src.len);
    if needs_alloc {
        dst.insert(key, dev.empty_f32(src.len));
    }
    let target = dst.get(&key).expect("inserted");
    sampling::copy_u32_range(dev, src, target, 0, 0, src.len);
}

pub(super) fn clone_gpu_state_map(
    dev: &Device,
    src: &HashMap<usize, GpuBuffer>,
    dst: &mut HashMap<usize, GpuBuffer>,
) {
    dst.retain(|k, _| src.contains_key(k));
    for (&k, v) in src {
        let needs_alloc = dst.get(&k).is_none_or(|b| b.len != v.len);
        if needs_alloc {
            dst.insert(k, dev.empty_f32(v.len));
        }
        let target = dst.get(&k).expect("inserted");
        sampling::copy_u32_range(dev, v, target, 0, 0, v.len);
    }
}
