use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dubu_core::{
    BlockIoEngine, BlockReadOp, DeviceProfile, DirectBlockFile, KV_BLOCK_ALIGN_BYTES,
    SsdOffloadConfig, align_up,
};
use dubu_kernels::{GpuBuffer, UmaDevice, sampling};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod compact;
pub use compact::{KvCompactionPolicy, KvCompactionReport, KvCompactionStats, KvRopeShiftSpec};
pub mod sparse_ssd;
pub use sparse_ssd::{
    SparseKvSsdConfig, SparseKvSsdStats, SparseKvSsdStore, SparseLayerReadReq, SparseReadBatch,
    SparseReadSummary,
};
mod write_tracker;
use write_tracker::AsyncWriteTracker;

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum KvError {
    #[error("KV cache out of physical blocks (requested {requested}, free {free})")]
    OutOfBlocks { requested: usize, free: usize },
    #[error("invalid KV cache config: {0}")]
    InvalidConfig(String),
    #[error("KV SSD spill I/O error: {0}")]
    SpillIo(String),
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
}

/// Configuration for `PagedKvCache` SSD prefix block spilling and async writeback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KvSsdSpillOptions {
    pub max_bytes: u64,
    pub io_threads: usize,
    pub use_direct_io: bool,
    pub max_inflight_writes: usize,
}

impl Default for KvSsdSpillOptions {
    fn default() -> Self {
        Self {
            max_bytes: 0,
            io_threads: 4,
            use_direct_io: true,
            max_inflight_writes: 16,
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
    pub gpu_graphs: HashMap<usize, dubu_kernels::GpuGraph>,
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
        dev: &UmaDevice,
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
        dev: &UmaDevice,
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
        self.gpu_graph_warmed.clear();
        self.gpu_graph_meta.clear();
    }

    pub fn sync_gpu_graph_gen(&mut self, cur_gen: u64) {
        if self.gpu_graph_gen != cur_gen {
            self.clear_gpu_graphs();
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
    pub fn snapshot_recurrent_states(&self, dev: &UmaDevice, dst: &mut RecurrentStateSnapshot) {
        clone_gpu_state_map(dev, &self.conv_states, &mut dst.conv_states);
        clone_gpu_state_map(dev, &self.ssm_states, &mut dst.ssm_states);
    }

    /// Restore all recurrent GPU states (`conv_states`, `ssm_states`) from `src` via device-to-device copies.
    pub fn restore_recurrent_states(&mut self, dev: &UmaDevice, src: &RecurrentStateSnapshot) {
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
    pub fn copy_conv_entry(&mut self, dev: &UmaDevice, slot: usize, src: &GpuBuffer) {
        copy_single_gpu_state(dev, slot, src, &mut self.conv_states);
    }

    /// Copy one layer's `ssm_state` buffer into this snapshot via GPU D2D transfer,
    /// reusing preallocated buffers when lengths match.
    pub fn copy_ssm_entry(&mut self, dev: &UmaDevice, layer: usize, src: &GpuBuffer) {
        copy_single_gpu_state(dev, layer, src, &mut self.ssm_states);
    }
}

fn copy_single_gpu_state(
    dev: &UmaDevice,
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

fn clone_gpu_state_map(
    dev: &UmaDevice,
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

/// Amortized O(1) generation-stamped LRU index keyed by `K`.
pub(crate) struct LruIndex<K = u64> {
    seq: u64,
    gen_map: HashMap<K, u64>,
    queue: VecDeque<(K, u64)>,
}

impl<K: Eq + Hash + Copy> Default for LruIndex<K> {
    fn default() -> Self {
        Self {
            seq: 0,
            gen_map: HashMap::new(),
            queue: VecDeque::new(),
        }
    }
}

impl<K: Eq + Hash + Copy> LruIndex<K> {
    pub(crate) fn touch(&mut self, key: K) {
        self.seq = self.seq.wrapping_add(1);
        self.gen_map.insert(key, self.seq);
        self.queue.push_back((key, self.seq));
        if self.queue.len() > self.gen_map.len().saturating_mul(4).saturating_add(256) {
            let gen_map = &self.gen_map;
            self.queue.retain(|(k, g)| gen_map.get(k) == Some(g));
        }
    }

    pub(crate) fn remove(&mut self, key: K) {
        self.gen_map.remove(&key);
    }

    pub(crate) fn pop_oldest_matching<F>(&mut self, mut pred: F) -> Option<K>
    where
        F: FnMut(K) -> bool,
    {
        let mut skipped_live = Vec::new();
        let mut chosen = None;
        while let Some((k, g)) = self.queue.pop_front() {
            if self.gen_map.get(&k) != Some(&g) {
                continue;
            }
            if pred(k) {
                self.gen_map.remove(&k);
                chosen = Some(k);
                break;
            }
            skipped_live.push((k, g));
        }
        for item in skipped_live.into_iter().rev() {
            self.queue.push_front(item);
        }
        chosen
    }

    pub(crate) fn len(&self) -> usize {
        self.gen_map.len()
    }
}

pub(crate) struct SpillFileGuard(pub(crate) PathBuf);

impl Drop for SpillFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Clone, Copy)]
struct LayerBlockLayout {
    layer_idx: usize,
    k_words: usize,
    v_words: usize,
    has_v: bool,
    ik_words: usize,
}

struct KvSsdSpillStore {
    file: Arc<DirectBlockFile>,
    engine: BlockIoEngine,
    layouts: Vec<LayerBlockLayout>,
    record_bytes: usize,
    slot_bytes: usize,
    max_slots: usize,
    next_slot: usize,
    free_slots: Vec<usize>,
    lru: LruIndex<u64>,
    map: HashMap<u64, usize>,
    writes: AsyncWriteTracker<u64>,
    staging_buf: GpuBuffer,
    host_buf: Vec<u8>,
    // Declared last so `Drop::drop` flushes writes and `file` closes before `SpillFileGuard` unlinks on Windows.
    _guard: SpillFileGuard,
}

impl Drop for KvSsdSpillStore {
    fn drop(&mut self) {
        let _ = self.flush_writes();
    }
}

impl KvSsdSpillStore {
    fn new(
        dev: &UmaDevice,
        config: &KvCacheConfig,
        layer_row_strides: &[usize],
        indexer_row_strides: &[usize],
        spill_dir: &Path,
        opts: &KvSsdSpillOptions,
    ) -> Result<Self> {
        std::fs::create_dir_all(spill_dir).map_err(|e| {
            KvError::SpillIo(format!("create spill dir {}: {e}", spill_dir.display()))
        })?;
        let seq_id = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = spill_dir.join(format!("dubu-kv-spill-{}-{seq_id}.bin", std::process::id()));
        let file = Arc::new(
            DirectBlockFile::create_new(&path, opts.use_direct_io).map_err(|e| {
                KvError::SpillIo(format!("open spill file {}: {e}", path.display()))
            })?,
        );
        let engine = BlockIoEngine::new(opts.io_threads, 1);

        let mut layouts = Vec::new();
        let mut total_words = 0usize;
        for (idx, spec) in config.layer_specs.iter().enumerate() {
            if spec.is_recurrent || spec.shared_source.is_some() {
                continue;
            }
            let k_words = config.block_size * spec.n_kv_heads * layer_row_strides[idx];
            let has_v = !spec.kv_tied_k_v;
            let v_words = if has_v {
                config.layer_v_block_words(idx)
            } else {
                0
            };
            let ik_words = if indexer_row_strides[idx] > 0 {
                config.block_size * indexer_row_strides[idx]
            } else {
                0
            };
            total_words += k_words + v_words + ik_words;
            layouts.push(LayerBlockLayout {
                layer_idx: idx,
                k_words,
                v_words,
                has_v,
                ik_words,
            });
        }
        let record_bytes = total_words * 4;
        let slot_bytes = align_up(record_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let max_slots = (opts.max_bytes as usize) / slot_bytes;
        let staging_buf = dev.empty_u32(total_words.max(1));

        Ok(Self {
            file,
            engine,
            layouts,
            record_bytes,
            slot_bytes,
            max_slots,
            next_slot: 0,
            free_slots: Vec::new(),
            lru: LruIndex::default(),
            map: HashMap::new(),
            writes: AsyncWriteTracker::new(opts.max_inflight_writes),
            staging_buf,
            host_buf: vec![0u8; record_bytes],
            _guard: SpillFileGuard(path),
        })
    }

    fn reap_completed_writes(&mut self) -> Result<()> {
        self.writes
            .reap_completed(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    fn wait_slot_idle(&mut self, slot: usize) -> Result<()> {
        self.writes
            .wait_slot_idle(slot, &mut self.map, &mut self.lru, &mut self.free_slots)
    }

    fn flush_writes(&mut self) -> Result<()> {
        self.writes
            .flush(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    fn write_block_async(&mut self, hash: u64, payload: Vec<u8>) -> Result<bool> {
        if self.max_slots == 0 || self.record_bytes == 0 {
            return Ok(false);
        }
        self.writes
            .ensure_capacity(&mut self.map, &mut self.lru, &mut self.free_slots)?;

        let slot = if let Some(&existing_slot) = self.map.get(&hash) {
            self.writes.cancel_key_and_wait(&hash);
            self.wait_slot_idle(existing_slot)?;
            existing_slot
        } else if let Some(s) = self.free_slots.pop() {
            self.wait_slot_idle(s)?;
            s
        } else if self.next_slot < self.max_slots {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        } else {
            let map = &self.map;
            let Some(old_hash) = self.lru.pop_oldest_matching(|h| map.contains_key(&h)) else {
                return Ok(false);
            };
            let s = self.map.remove(&old_hash).expect("matched in map");
            self.writes.cancel_key_and_wait(&old_hash);
            self.wait_slot_idle(s)?;
            s
        };

        let data = Arc::new(payload);
        let handle = self.engine.submit_write(
            &self.file,
            (slot * self.slot_bytes) as u64,
            Arc::clone(&data),
        );
        self.map.insert(hash, slot);
        self.lru.touch(hash);
        self.writes.record_write(hash, slot, data, handle);
        Ok(true)
    }

    fn contains_hash(&self, hash: u64) -> bool {
        self.map.contains_key(&hash)
    }
}

/// Paged + UMA-row-padded KV cache with prefix block reuse, LRU eviction, optional SSD spilling,
/// speculative rollback, and heterogeneous/shared/tied/recurrent per-layer backing storage.
pub struct PagedKvCache {
    pub config: KvCacheConfig,
    pub row_stride_u32: usize,
    pub layer_row_strides: Vec<usize>,
    pub k_layers: Vec<GpuBuffer>,
    pub v_layers: Vec<GpuBuffer>,
    pub indexer_k_layers: Vec<GpuBuffer>,
    pub indexer_row_strides: Vec<usize>,
    free_blocks: Vec<u32>,
    ref_counts: Vec<usize>,
    prefix_map: HashMap<u64, u32>,
    prefix_phys_to_hash: HashMap<u32, u64>,
    prefix_lru: LruIndex,
    recurrent_checkpoints: HashMap<u64, RecurrentStateSnapshot>,
    recurrent_lru: LruIndex,
    max_recurrent_checkpoints: usize,
    ssd_spill: Option<KvSsdSpillStore>,
    offload_stats: KvOffloadStats,
    compaction_stats: KvCompactionStats,
}

impl PagedKvCache {
    pub fn new(dev: &UmaDevice, config: KvCacheConfig) -> Result<Self> {
        Self::create_inner(dev, config, None)
    }

    pub fn with_ssd_spill(
        dev: &UmaDevice,
        config: KvCacheConfig,
        spill_dir: impl AsRef<Path>,
        max_bytes: u64,
    ) -> Result<Self> {
        let opts = KvSsdSpillOptions {
            max_bytes,
            ..Default::default()
        };
        Self::with_ssd_spill_options(dev, config, spill_dir, opts)
    }

    pub fn with_ssd_spill_options(
        dev: &UmaDevice,
        config: KvCacheConfig,
        spill_dir: impl AsRef<Path>,
        opts: KvSsdSpillOptions,
    ) -> Result<Self> {
        Self::create_inner(dev, config, Some((spill_dir.as_ref(), &opts)))
    }

    pub fn flush_ssd_spills(&mut self) -> Result<()> {
        if let Some(store) = &mut self.ssd_spill {
            store.flush_writes()?;
        }
        Ok(())
    }

    fn create_inner(
        dev: &UmaDevice,
        config: KvCacheConfig,
        spill: Option<(&Path, &KvSsdSpillOptions)>,
    ) -> Result<Self> {
        let row_stride_u32 = config.row_stride_u32();
        let mut layer_row_strides = Vec::with_capacity(config.n_layers);
        let mut k_layers = Vec::with_capacity(config.n_layers);
        let mut v_layers = Vec::with_capacity(config.n_layers);
        let mut indexer_k_layers = Vec::with_capacity(config.n_layers);
        let mut indexer_row_strides = Vec::with_capacity(config.n_layers);

        for idx in 0..config.n_layers {
            let spec = &config.layer_specs[idx];
            if spec.is_recurrent {
                layer_row_strides.push(1);
                k_layers.push(dev.empty_u32(1));
                v_layers.push(dev.empty_u32(1));
                indexer_row_strides.push(0);
                indexer_k_layers.push(dev.empty_u32(1));
            } else if let Some(src) = spec.shared_source {
                layer_row_strides.push(layer_row_strides[src]);
                k_layers.push(k_layers[src].clone());
                v_layers.push(v_layers[src].clone());
                indexer_row_strides.push(0);
                indexer_k_layers.push(dev.empty_u32(1));
            } else {
                let stride = config.layer_row_stride_u32(idx);
                let per_layer_k_words = config.max_blocks * config.layer_block_words(idx);
                let per_layer_v_words = config.max_blocks * config.layer_v_block_words(idx);
                layer_row_strides.push(stride);
                let k_buf = dev.empty_u32(per_layer_k_words);
                let v_buf = if spec.kv_tied_k_v {
                    k_buf.clone()
                } else {
                    dev.empty_u32(per_layer_v_words)
                };
                k_layers.push(k_buf);
                v_layers.push(v_buf);
                let ik_stride = config.indexer_row_stride_u32(idx);
                indexer_row_strides.push(ik_stride);
                if ik_stride > 0 {
                    let ik_words = config.max_blocks * config.block_size * ik_stride;
                    indexer_k_layers.push(dev.empty_u32(ik_words));
                } else {
                    indexer_k_layers.push(dev.empty_u32(1));
                }
            }
        }

        let free_blocks = (0..config.max_blocks as u32).rev().collect();
        let ref_counts = vec![0usize; config.max_blocks];
        let ssd_spill = match spill {
            Some((dir, opts)) if opts.max_bytes > 0 => Some(KvSsdSpillStore::new(
                dev,
                &config,
                &layer_row_strides,
                &indexer_row_strides,
                dir,
                opts,
            )?),
            _ => None,
        };
        let has_recurrent = config.layer_specs.iter().any(|s| s.is_recurrent);
        let max_recurrent_checkpoints = if has_recurrent { 4 } else { 0 };
        Ok(Self {
            config,
            row_stride_u32,
            layer_row_strides,
            k_layers,
            v_layers,
            indexer_k_layers,
            indexer_row_strides,
            free_blocks,
            ref_counts,
            prefix_map: HashMap::new(),
            prefix_phys_to_hash: HashMap::new(),
            prefix_lru: LruIndex::default(),
            recurrent_checkpoints: HashMap::new(),
            recurrent_lru: LruIndex::default(),
            max_recurrent_checkpoints,
            ssd_spill,
            offload_stats: KvOffloadStats::default(),
            compaction_stats: KvCompactionStats::default(),
        })
    }

    pub fn offload_stats(&self) -> KvOffloadStats {
        let mut st = self.offload_stats.clone();
        if let Some(store) = &self.ssd_spill {
            st.ssd_cached_blocks = store.map.len();
            st.ssd_direct_io_active = store.file.is_direct_io();
            st.ssd_async_writes_inflight = store.writes.active_count();
        }
        st
    }

    pub fn compaction_stats(&self) -> KvCompactionStats {
        self.compaction_stats.clone()
    }

    fn touch_prefix(&mut self, hash: u64) {
        self.prefix_lru.touch(hash);
    }

    fn evict_one_prefix_block(&mut self, dev: &UmaDevice) -> Result<Option<u32>> {
        let ref_counts = &self.ref_counts;
        let prefix_map = &self.prefix_map;
        let Some(hash) = self.prefix_lru.pop_oldest_matching(|h| {
            prefix_map
                .get(&h)
                .is_some_and(|&phys| ref_counts[phys as usize] == 1)
        }) else {
            return Ok(None);
        };
        let phys = self
            .prefix_map
            .remove(&hash)
            .expect("matched in prefix_map");
        self.prefix_phys_to_hash.remove(&phys);
        self.ref_counts[phys as usize] = 0;
        self.offload_stats.prefix_evictions += 1;
        if self.ssd_spill.is_none() {
            self.recurrent_checkpoints.remove(&hash);
            self.recurrent_lru.remove(hash);
        }

        if let Some(store) = &mut self.ssd_spill
            && store.max_slots > 0
            && store.record_bytes > 0
        {
            let mut dst_off = 0usize;
            for layout in &store.layouts {
                let l = layout.layer_idx;
                let k_off = (phys as usize) * layout.k_words;
                sampling::copy_u32_range(
                    dev,
                    &self.k_layers[l],
                    &store.staging_buf,
                    k_off,
                    dst_off,
                    layout.k_words,
                );
                dst_off += layout.k_words;
                if layout.has_v {
                    let v_off = (phys as usize) * layout.v_words;
                    sampling::copy_u32_range(
                        dev,
                        &self.v_layers[l],
                        &store.staging_buf,
                        v_off,
                        dst_off,
                        layout.v_words,
                    );
                    dst_off += layout.v_words;
                }
                if layout.ik_words > 0 {
                    let ik_off = (phys as usize) * layout.ik_words;
                    sampling::copy_u32_range(
                        dev,
                        &self.indexer_k_layers[l],
                        &store.staging_buf,
                        ik_off,
                        dst_off,
                        layout.ik_words,
                    );
                    dst_off += layout.ik_words;
                }
            }
            if let Err(e) =
                dev.read_bytes_into(&store.staging_buf, store.record_bytes, &mut store.host_buf)
            {
                self.free_blocks.push(phys);
                return Err(KvError::SpillIo(e.to_string()));
            }
            let payload = store.host_buf[..store.record_bytes].to_vec();
            let written_bytes = store.record_bytes as u64;
            match store.write_block_async(hash, payload) {
                Ok(true) => {
                    self.offload_stats.ssd_spills += 1;
                    self.offload_stats.ssd_bytes_written += written_bytes;
                }
                Ok(false) => {}
                Err(err) => {
                    self.free_blocks.push(phys);
                    return Err(err);
                }
            }
        }

        Ok(Some(phys))
    }

    fn alloc_block(&mut self, dev: &UmaDevice) -> Result<u32> {
        if let Some(blk) = self.free_blocks.pop() {
            return Ok(blk);
        }
        if let Some(blk) = self.evict_one_prefix_block(dev)? {
            return Ok(blk);
        }
        Err(KvError::OutOfBlocks {
            requested: 1,
            free: 0,
        })
    }

    pub fn free_block_count(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn max_blocks(&self) -> usize {
        self.config.max_blocks
    }

    pub fn evictable_prefix_block_count(&self) -> usize {
        self.prefix_map
            .values()
            .filter(|&&phys| self.ref_counts[phys as usize] == 1)
            .count()
    }

    pub fn available_block_count(&self) -> usize {
        self.free_blocks.len() + self.evictable_prefix_block_count()
    }

    pub fn new_sequence(&self, dev: &UmaDevice) -> SequenceKv {
        let gpu_table = dev.empty_u32(self.config.max_blocks.max(1));
        SequenceKv {
            block_table: Vec::new(),
            gpu_table,
            seq_len: 0,
            prefix_hashes: Vec::new(),
            token_history: Vec::new(),
            conv_states: HashMap::new(),
            ssm_states: HashMap::new(),
            indexer_k_raw: HashMap::new(),
            indexer_k_pool: HashMap::new(),
            indexer_k_pooled_blocks: HashMap::new(),
            comp_kv_cache: HashMap::new(),
            comp_ik_cache: HashMap::new(),
            comp_staging_kv: HashMap::new(),
            comp_staging_ik: HashMap::new(),
            comp_staging_gates: HashMap::new(),
            comp_blocks_done: HashMap::new(),
            shared_sparse_sel: HashMap::new(),
            sparse_sel_pool: HashMap::new(),
            qsa_scores: None,
            qsa_sel_pos: None,
            qsa_sel_cnt: None,
            gpu_graphs: HashMap::new(),
            gpu_graph_warmed: std::collections::HashSet::new(),
            gpu_graph_meta: HashMap::new(),
            gpu_graph_disabled: false,
            gpu_graph_gen: 0,
        }
    }

    /// Match full prefix blocks against cached blocks (radix/hash prefix reuse) and
    /// allocate blocks needed up to `target_len`. Returns the number of prefix tokens reused.
    pub fn prepare_for_tokens(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_inner(dev, seq, all_tokens, false)
    }

    /// Variant permitting KV prefix matching on recurrent (DeltaNet / Qwen4) models when the caller
    /// separately snapshots and restores recurrent conv/SSM/indexer state for matched prefixes.
    pub fn prepare_for_tokens_with_recurrent(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_inner(dev, seq, all_tokens, true)
    }

    /// Attach already-computed prefix block hashes (used by TP/distributed worker ranks receiving
    /// `WorkerCommand::MatchPrefix` from rank 0).
    pub fn prepare_for_prefix_hashes(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        hashes: &[u64],
    ) -> Result<usize> {
        if seq.seq_len != 0 || hashes.is_empty() {
            return Ok(0);
        }
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        let reused_tokens =
            self.attach_candidate_prefix_blocks(dev, seq, hashes.to_vec(), false, has_recurrent)?;
        seq.token_history.resize(reused_tokens, 0);
        Ok(reused_tokens)
    }

    fn attach_candidate_prefix_blocks(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        mut candidate_hashes: Vec<u64>,
        allow_recurrent: bool,
        has_recurrent: bool,
    ) -> Result<usize> {
        let old_len = seq.block_table.len();
        let bs = self.config.block_size;
        let use_internal_ckpt = has_recurrent && !allow_recurrent;
        if use_internal_ckpt {
            while let Some(&last_h) = candidate_hashes.last() {
                if self.recurrent_checkpoints.contains_key(&last_h) {
                    break;
                }
                candidate_hashes.pop();
            }
        }

        let target_ckpt_hash = if use_internal_ckpt {
            candidate_hashes.last().copied()
        } else {
            None
        };

        let ram_candidate_phys: HashSet<u32> = candidate_hashes
            .iter()
            .filter_map(|h| self.prefix_map.get(h).copied())
            .collect();
        let evictable = self
            .prefix_map
            .values()
            .filter(|&&phys| {
                self.ref_counts[phys as usize] == 1 && !ram_candidate_phys.contains(&phys)
            })
            .count();
        let max_ssd_restore = self.free_blocks.len() + evictable;

        let mut ssd_hashes_to_restore: Vec<u64> = Vec::new();
        let mut seen_ssd: HashSet<u64> = HashSet::new();
        for &h in &candidate_hashes {
            if self.prefix_map.contains_key(&h) || seen_ssd.contains(&h) {
                continue;
            }
            if self.ssd_spill.as_ref().is_some_and(|s| s.contains_hash(h)) {
                if ssd_hashes_to_restore.len() >= max_ssd_restore {
                    break;
                }
                seen_ssd.insert(h);
                ssd_hashes_to_restore.push(h);
            }
        }

        let mut restored_payloads: HashMap<u64, Arc<Vec<u8>>> = HashMap::new();
        let mut ssd_layouts: Vec<LayerBlockLayout> = Vec::new();
        let mut ssd_record_bytes = 0usize;
        if !ssd_hashes_to_restore.is_empty()
            && let Some(store) = &mut self.ssd_spill
        {
            store.reap_completed_writes()?;
            ssd_layouts = store.layouts.clone();
            ssd_record_bytes = store.record_bytes;

            let mut disk_reqs: Vec<(u64, usize)> = Vec::new();
            let mut read_ops: Vec<BlockReadOp> = Vec::new();
            let mut released_slots: Vec<usize> = Vec::new();

            let mut first_err: Option<KvError> = None;
            for h in ssd_hashes_to_restore {
                if let Some((slot, payload)) = store.writes.take_inflight_for_read(&h) {
                    store.map.remove(&h);
                    store.lru.remove(h);
                    released_slots.push(slot);
                    restored_payloads.insert(h, payload);
                    self.offload_stats.ssd_inflight_hits += 1;
                } else if let Some(slot) = store.map.remove(&h) {
                    store.lru.remove(h);
                    released_slots.push(slot);
                    if let Err(e) = store.writes.wait_slot_writer(slot) {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        continue;
                    }
                    read_ops.push(BlockReadOp {
                        offset: (slot * store.slot_bytes) as u64,
                        byte_len: store.record_bytes,
                    });
                    disk_reqs.push((h, slot));
                }
            }

            if !read_ops.is_empty() {
                let batch = store.engine.submit_reads(&store.file, &read_ops);
                let results = batch.finish();
                for ((h, _slot), res) in disk_reqs.into_iter().zip(results) {
                    match res {
                        Ok(bytes) => {
                            restored_payloads.insert(h, Arc::new(bytes));
                        }
                        Err(e) if first_err.is_none() => {
                            first_err = Some(KvError::SpillIo(e.to_string()));
                        }
                        Err(_) => {}
                    }
                }
            }
            store.free_slots.extend(released_slots);
            if let Some(err) = first_err {
                return Err(err);
            }
        }

        let expected_reused = candidate_hashes.len() * bs;
        let mut reused_tokens = 0usize;
        let mut restored_uploads: Vec<(u32, Arc<Vec<u8>>)> = Vec::new();
        for h in candidate_hashes {
            if let Some(&phys) = self.prefix_map.get(&h) {
                self.ref_counts[phys as usize] += 1;
                self.touch_prefix(h);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
            } else if let Some(payload) = restored_payloads.get(&h).cloned() {
                let Ok(phys) = self.alloc_block(dev) else {
                    break;
                };
                restored_uploads.push((phys, payload));
                // Pinned once by `prefix_map` and once by `seq`.
                self.ref_counts[phys as usize] = 2;
                self.prefix_map.insert(h, phys);
                self.prefix_phys_to_hash.insert(phys, h);
                self.touch_prefix(h);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
            } else {
                break;
            }
        }

        if !restored_uploads.is_empty() && ssd_record_bytes > 0 {
            let record_words = ssd_record_bytes / 4;
            let mut combined = Vec::with_capacity(restored_uploads.len() * ssd_record_bytes);
            for (_, payload) in &restored_uploads {
                combined.extend_from_slice(&payload[..ssd_record_bytes]);
            }
            let upload = dev.create_u32_from_bytes(&combined);
            for (blk_idx, &(phys, _)) in restored_uploads.iter().enumerate() {
                let mut src_off = blk_idx * record_words;
                for layout in &ssd_layouts {
                    let l = layout.layer_idx;
                    let k_off = (phys as usize) * layout.k_words;
                    sampling::copy_u32_range(
                        dev,
                        &upload,
                        &self.k_layers[l],
                        src_off,
                        k_off,
                        layout.k_words,
                    );
                    src_off += layout.k_words;
                    if layout.has_v {
                        let v_off = (phys as usize) * layout.v_words;
                        sampling::copy_u32_range(
                            dev,
                            &upload,
                            &self.v_layers[l],
                            src_off,
                            v_off,
                            layout.v_words,
                        );
                        src_off += layout.v_words;
                    }
                    if layout.ik_words > 0 {
                        let ik_off = (phys as usize) * layout.ik_words;
                        sampling::copy_u32_range(
                            dev,
                            &upload,
                            &self.indexer_k_layers[l],
                            src_off,
                            ik_off,
                            layout.ik_words,
                        );
                        src_off += layout.ik_words;
                    }
                }
            }
            let restored_cnt = restored_uploads.len() as u64;
            self.offload_stats.ssd_restores += restored_cnt;
            self.offload_stats.ssd_bytes_read += restored_cnt * (ssd_record_bytes as u64);
            self.offload_stats.ssd_batch_restores += 1;
        }

        if reused_tokens > 0
            && let Some(ckpt_h) = target_ckpt_hash
            && seq.prefix_hashes.last().copied() == Some(ckpt_h)
            && reused_tokens == expected_reused
        {
            if let Some(ckpt) = self.recurrent_checkpoints.get(&ckpt_h) {
                seq.restore_recurrent_states(dev, ckpt);
                self.recurrent_lru.touch(ckpt_h);
            }
        } else if has_recurrent
            && let Some(ckpt_h) = target_ckpt_hash
            && seq.prefix_hashes.last().copied() != Some(ckpt_h)
        {
            self.rollback(seq, 0);
            reused_tokens = 0;
        }
        Self::sync_gpu_table_range(dev, seq, old_len);
        seq.seq_len = reused_tokens;
        Ok(reused_tokens)
    }

    fn sync_gpu_table_range(dev: &UmaDevice, seq: &mut SequenceKv, start_idx: usize) {
        let total = seq.block_table.len();
        if start_idx >= total {
            return;
        }
        let count = total - start_idx;
        if seq.gpu_table.len >= total {
            if count == 1 {
                sampling::write_u32_at(dev, &seq.gpu_table, start_idx, seq.block_table[start_idx]);
            } else {
                let patch = dev.create_u32(&seq.block_table[start_idx..total]);
                sampling::copy_u32_range(dev, &patch, &seq.gpu_table, 0, start_idx, count);
            }
        } else {
            seq.gpu_table = dev.create_u32(&seq.block_table);
        }
    }

    fn prepare_for_tokens_inner(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
        allow_recurrent: bool,
    ) -> Result<usize> {
        let bs = self.config.block_size;
        let mut reused_tokens = 0usize;

        // Prefix reuse applies to stateless attention models, callers managing external recurrent
        // snapshots (`allow_recurrent`), or built-in hybrid recurrent checkpoints.
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        if seq.seq_len == 0
            && all_tokens.len() > bs
            && (allow_recurrent || !has_recurrent || self.max_recurrent_checkpoints > 0)
        {
            let full_blocks = (all_tokens.len() - 1) / bs;
            let mut candidate_hashes = Vec::with_capacity(full_blocks);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in 0..full_blocks {
                let chunk = &all_tokens[b * bs..(b + 1) * bs];
                h = hash_block(h, chunk);
                let in_ram = self.prefix_map.contains_key(&h);
                let in_ssd = self.ssd_spill.as_ref().is_some_and(|s| s.contains_hash(h));
                if in_ram || in_ssd {
                    candidate_hashes.push(h);
                } else {
                    break;
                }
            }
            reused_tokens = self.attach_candidate_prefix_blocks(
                dev,
                seq,
                candidate_hashes,
                allow_recurrent,
                has_recurrent,
            )?;
            seq.token_history = all_tokens[..reused_tokens].to_vec();
        }

        if let Err(err) = self.ensure_capacity(dev, seq, all_tokens.len()) {
            self.rollback(seq, 0);
            return Err(err);
        }
        Ok(reused_tokens)
    }

    pub fn ensure_capacity(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        needed_tokens: usize,
    ) -> Result<()> {
        // Copy-on-Write if the caller is appending into a partial tail block shared by another ref.
        let bs = self.config.block_size;
        if needed_tokens > seq.seq_len && !seq.seq_len.is_multiple_of(bs) {
            let tail_idx = seq.seq_len / bs;
            if tail_idx < seq.block_table.len() {
                let phys = seq.block_table[tail_idx];
                if self.ref_counts[phys as usize] > 1 {
                    let new_phys = self.alloc_block(dev)?;
                    let max_bw = self
                        .config
                        .layer_specs
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| !s.is_recurrent && s.shared_source.is_none())
                        .map(|(l, _)| self.config.layer_block_words(l))
                        .max()
                        .unwrap_or(0);
                    let tmp = if max_bw > 0 {
                        Some(dev.empty_u32(max_bw))
                    } else {
                        None
                    };
                    for (l, spec) in self.config.layer_specs.iter().enumerate() {
                        if spec.is_recurrent || spec.shared_source.is_some() {
                            continue;
                        }
                        let bw = self.config.layer_block_words(l);
                        let src_off = (phys as usize) * bw;
                        let dst_off = (new_phys as usize) * bw;
                        if let Some(ref tmp_buf) = tmp
                            && bw > 0
                        {
                            sampling::copy_u32_range(
                                dev,
                                &self.k_layers[l],
                                tmp_buf,
                                src_off,
                                0,
                                bw,
                            );
                            sampling::copy_u32_range(
                                dev,
                                tmp_buf,
                                &self.k_layers[l],
                                0,
                                dst_off,
                                bw,
                            );
                            if !spec.kv_tied_k_v {
                                let v_bw = self.config.layer_v_block_words(l);
                                let v_src = (phys as usize) * v_bw;
                                let v_dst = (new_phys as usize) * v_bw;
                                sampling::copy_u32_range(
                                    dev,
                                    &self.v_layers[l],
                                    tmp_buf,
                                    v_src,
                                    0,
                                    v_bw,
                                );
                                sampling::copy_u32_range(
                                    dev,
                                    tmp_buf,
                                    &self.v_layers[l],
                                    0,
                                    v_dst,
                                    v_bw,
                                );
                            }
                        }
                        let ik_stride = self.config.indexer_row_stride_u32(l);
                        if ik_stride > 0 {
                            let ik_words = bs * ik_stride;
                            let ik_tmp = dev.empty_u32(ik_words);
                            sampling::copy_u32_range(
                                dev,
                                &self.indexer_k_layers[l],
                                &ik_tmp,
                                (phys as usize) * ik_words,
                                0,
                                ik_words,
                            );
                            sampling::copy_u32_range(
                                dev,
                                &ik_tmp,
                                &self.indexer_k_layers[l],
                                0,
                                (new_phys as usize) * ik_words,
                                ik_words,
                            );
                        }
                    }
                    self.ref_counts[phys as usize] -= 1;
                    self.ref_counts[new_phys as usize] = 1;
                    seq.block_table[tail_idx] = new_phys;
                    Self::sync_gpu_table_range(dev, seq, tail_idx);
                }
            }
        }

        let needed_blocks = needed_tokens.div_ceil(bs);
        let old_len = seq.block_table.len();
        if needed_blocks > old_len {
            let add = needed_blocks - old_len;
            let mut allocated = Vec::with_capacity(add);
            for _ in 0..add {
                match self.alloc_block(dev) {
                    Ok(blk) => {
                        self.ref_counts[blk as usize] = 1;
                        allocated.push(blk);
                    }
                    Err(err) => {
                        for blk in allocated {
                            self.ref_counts[blk as usize] = 0;
                            self.free_blocks.push(blk);
                        }
                        return match err {
                            KvError::SpillIo(_) => Err(err),
                            _ => Err(KvError::OutOfBlocks {
                                requested: add,
                                free: self.free_blocks.len(),
                            }),
                        };
                    }
                }
            }
            seq.block_table.extend_from_slice(&allocated);
            Self::sync_gpu_table_range(dev, seq, old_len);
        }
        Ok(())
    }

    /// Record completed full prefix blocks for cross-request prefix reuse.
    pub fn commit_prefix_blocks(&mut self, seq: &mut SequenceKv, tokens: &[u32]) {
        let bs = self.config.block_size;
        let full_blocks = tokens.len() / bs;
        let mut h = *seq
            .prefix_hashes
            .last()
            .unwrap_or(&0xcbf2_9ce4_8422_2325u64);
        for b in seq.prefix_hashes.len()..full_blocks {
            if b >= seq.block_table.len() {
                break;
            }
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            let phys = seq.block_table[b];
            if !self.prefix_map.contains_key(&h) && !self.prefix_phys_to_hash.contains_key(&phys) {
                self.ref_counts[phys as usize] += 1;
                self.prefix_map.insert(h, phys);
                self.prefix_phys_to_hash.insert(phys, h);
            }
            self.touch_prefix(h);
            seq.prefix_hashes.push(h);
        }
    }

    /// Pin full KV blocks up to `tokens` and snapshot GPU recurrent states (`ssm_states` + `conv_states`)
    /// at the final block boundary (`tokens.len() % block_size == 0`) for hybrid GDN/SSM prefix reuse.
    pub fn save_recurrent_checkpoint(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        tokens: &[u32],
    ) {
        if self.max_recurrent_checkpoints == 0
            || tokens.is_empty()
            || !tokens.len().is_multiple_of(self.config.block_size)
        {
            return;
        }
        self.commit_prefix_blocks(seq, tokens);
        let target_blocks = tokens.len() / self.config.block_size;
        let Some(&last_h) = seq.prefix_hashes.get(target_blocks - 1) else {
            return;
        };
        if self.recurrent_checkpoints.contains_key(&last_h) {
            self.recurrent_lru.touch(last_h);
            return;
        }
        let mut snap = if self.recurrent_lru.len() >= self.max_recurrent_checkpoints
            && let Some(evict_h) = self.recurrent_lru.pop_oldest_matching(|_| true)
        {
            self.recurrent_checkpoints
                .remove(&evict_h)
                .unwrap_or_default()
        } else {
            RecurrentStateSnapshot::default()
        };
        seq.snapshot_recurrent_states(dev, &mut snap);
        self.recurrent_checkpoints.insert(last_h, snap);
        self.recurrent_lru.touch(last_h);
    }

    /// Rollback sequence length to `checkpoint_len` (for speculative decoding draft rejection).
    pub fn rollback(&mut self, seq: &mut SequenceKv, checkpoint_len: usize) {
        let keep_blocks = checkpoint_len.div_ceil(self.config.block_size);
        let full_prefix_blocks = checkpoint_len / self.config.block_size;
        if checkpoint_len >= seq.seq_len && seq.block_table.len() <= keep_blocks {
            seq.prefix_hashes.truncate(full_prefix_blocks);
            return;
        }
        if checkpoint_len < seq.seq_len {
            seq.seq_len = checkpoint_len;
            seq.token_history.truncate(checkpoint_len);
            seq.indexer_k_pooled_blocks.clear();
        }
        self.truncate_blocks(seq, keep_blocks);
        seq.prefix_hashes.truncate(full_prefix_blocks);
        // Unpin partial tail block from prefix_map if solely owned by prefix_map + this sequence.
        if !checkpoint_len.is_multiple_of(self.config.block_size) && keep_blocks > 0 {
            let tail_phys = seq.block_table[keep_blocks - 1];
            if self.ref_counts[tail_phys as usize] == 2
                && let Some(h) = self.prefix_phys_to_hash.remove(&tail_phys)
            {
                self.prefix_map.remove(&h);
                self.prefix_lru.remove(h);
                self.ref_counts[tail_phys as usize] = 1;
            }
        }
    }

    fn truncate_blocks(&mut self, seq: &mut SequenceKv, keep_blocks: usize) {
        while seq.block_table.len() > keep_blocks {
            if let Some(blk) = seq.block_table.pop() {
                let rc = &mut self.ref_counts[blk as usize];
                if *rc > 0 {
                    *rc -= 1;
                }
                if *rc == 0 {
                    self.free_blocks.push(blk);
                }
            }
        }
        seq.prefix_hashes.truncate(keep_blocks);
    }

    /// Release all blocks owned by a finished sequence.
    pub fn free_sequence(&mut self, seq: &mut SequenceKv) {
        seq.seq_len = 0;
        seq.token_history.clear();
        seq.indexer_k_pooled_blocks.clear();
        self.truncate_blocks(seq, 0);
        seq.clear_recurrent_states();
    }

    /// Number of currently allocated KV blocks across active sequences and prefix cache.
    pub fn used_blocks(&self) -> usize {
        self.config
            .max_blocks
            .saturating_sub(self.free_blocks.len())
    }
}

fn hash_block(seed: u64, tokens: &[u32]) -> u64 {
    let mut h = seed;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_kernels::BackendPreference;

    #[test]
    fn paged_kv_prefix_reuse_and_rollback() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 2, 2, 64, 128, KvDType::Q8).unwrap();
        let total_blocks = cfg.max_blocks;
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        let mut seq1 = cache.new_sequence(&dev);
        let prompt: Vec<u32> = (0..36).collect();
        let reused1 = cache.prepare_for_tokens(&dev, &mut seq1, &prompt).unwrap();
        assert_eq!(reused1, 0);
        assert_eq!(seq1.block_table.len(), 3);
        seq1.seq_len = prompt.len();
        cache.commit_prefix_blocks(&mut seq1, &prompt);
        cache.free_sequence(&mut seq1);

        let mut seq2 = cache.new_sequence(&dev);
        let mut prompt2: Vec<u32> = (0..32).collect();
        prompt2.extend_from_slice(&[99, 100, 101]);
        let reused2 = cache.prepare_for_tokens(&dev, &mut seq2, &prompt2).unwrap();
        assert_eq!(reused2, 32);
        assert_eq!(seq2.block_table.len(), 3);

        seq2.seq_len = 35;
        cache.rollback(&mut seq2, 32);
        assert_eq!(seq2.block_table.len(), 2);
        cache.free_sequence(&mut seq2);
        assert!(cache.free_block_count() <= total_blocks);
    }

    #[test]
    fn heterogeneous_shared_tied_and_recurrent_kv_savings() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![
            LayerKvSpec {
                n_kv_heads: 2,
                head_dim: 64,
                shared_source: None,
                kv_tied_k_v: false,
                is_recurrent: true, // DeltaNet layer: zero KV allocation
                window_size: 0,
                indexer_k_dim: 0,
            },
            LayerKvSpec {
                n_kv_heads: 2,
                head_dim: 128,
                shared_source: None,
                kv_tied_k_v: true, // MLA / K==V tied: 1 buffer instead of 2
                is_recurrent: false,
                window_size: 64,
                indexer_k_dim: 0,
            },
            LayerKvSpec {
                n_kv_heads: 2,
                head_dim: 128,
                shared_source: Some(1), // Shared KV trailing layer: 0 extra bytes
                kv_tied_k_v: true,
                is_recurrent: false,
                window_size: 64,
                indexer_k_dim: 0,
            },
        ];
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::F16).unwrap();
        let single_layer_k_bytes = (cfg.max_blocks * cfg.layer_block_words(1) * 4) as u64;
        assert_eq!(cfg.total_bytes(), single_layer_k_bytes);

        let cache = PagedKvCache::new(&dev, cfg).unwrap();
        assert_eq!(cache.k_layers[2].len, cache.k_layers[1].len);
        assert_eq!(cache.k_layers[1].len, cache.v_layers[1].len);
        assert_eq!(cache.k_layers[0].len, 1);
    }

    #[test]
    fn kv_q4h_and_ik_q4h_1m_ctx_footprint_is_exact() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![LayerKvSpec::standard(2, 128).with_indexer_k(128); 60];
        let cfg =
            KvCacheConfig::heterogeneous(&dev.profile, specs, 1_048_576, KvDType::Q4).unwrap();
        assert_eq!(cfg.row_stride_u32(), 17);
        assert_eq!(cfg.indexer_row_stride_u32(0), 17);
        let expected = 60u64 * 1_048_576 * (2 * 2 * 68 + 68);
        assert_eq!(cfg.total_bytes(), expected);
    }

    #[test]
    fn asymmetric_k4v3h_and_k4v2h_savings_and_mla_protection() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![LayerKvSpec::standard(4, 128); 4];
        let q4h =
            KvCacheConfig::heterogeneous(&dev.profile, specs.clone(), 128, KvDType::Q4).unwrap();
        let k4v3h =
            KvCacheConfig::heterogeneous(&dev.profile, specs.clone(), 128, KvDType::K4V3).unwrap();
        let k4v2h = KvCacheConfig::heterogeneous(&dev.profile, specs, 128, KvDType::K4V2).unwrap();
        assert_eq!(q4h.row_stride_u32(), 17);
        assert_eq!(k4v3h.layer_v_row_stride_u32(0), 13);
        assert_eq!(k4v2h.layer_v_row_stride_u32(0), 9);
        assert!(k4v3h.total_bytes() < q4h.total_bytes());
        assert!(k4v2h.total_bytes() < k4v3h.total_bytes());
        let frac_v3 = k4v3h.total_bytes() as f64 / q4h.total_bytes() as f64;
        let frac_v2 = k4v2h.total_bytes() as f64 / q4h.total_bytes() as f64;
        assert!((frac_v3 - (30.0 / 34.0)).abs() < 1e-6);
        assert!((frac_v2 - (26.0 / 34.0)).abs() < 1e-6);

        let mla_specs = vec![LayerKvSpec::mla_latent(576)];
        assert!(
            KvCacheConfig::heterogeneous(&dev.profile, mla_specs.clone(), 64, KvDType::K4V2)
                .is_err()
        );
        let q8 = KvCacheConfig::heterogeneous(&dev.profile, mla_specs, 64, KvDType::Q8).unwrap();
        assert_eq!(q8.effective_layer_kv_dtype(0), KvDType::Q8);
    }

    #[test]
    fn paged_kv_prefix_lru_eviction_prevents_oom() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8).unwrap();
        assert_eq!(cfg.max_blocks, 4);
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        // Sequence 1 pins 3 blocks in the prefix cache (out of 4 total blocks).
        let p1: Vec<u32> = (0..48).collect();
        let mut s1 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
        s1.seq_len = p1.len();
        cache.commit_prefix_blocks(&mut s1, &p1);
        cache.free_sequence(&mut s1);

        // Sequence 2 requests 4 brand-new blocks; LRU prefix eviction must reclaim s1's blocks without OutOfBlocks.
        let p2: Vec<u32> = (1000..1060).collect();
        let mut s2 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 0);
        s2.seq_len = p2.len();
        cache.commit_prefix_blocks(&mut s2, &p2);
        cache.free_sequence(&mut s2);

        let st = cache.offload_stats();
        assert!(st.prefix_evictions >= 3);
        assert_eq!(st.ssd_spills, 0);
    }

    #[test]
    fn paged_kv_ssd_spill_and_bit_exact_restore() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![LayerKvSpec::standard(1, 32).with_indexer_k(32)];
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
        assert_eq!(cfg.max_blocks, 4);

        let spill_dir =
            std::env::temp_dir().join(format!("dubu_kv_spill_test_dir_{}", std::process::id()));
        let mut cache =
            PagedKvCache::with_ssd_spill(&dev, cfg, &spill_dir, 64 * 1024 * 1024).unwrap();

        let k_words = cache.config.layer_block_words(0);
        let ik_words = cache.config.block_size * cache.indexer_row_strides[0];

        // Sequence 1 commits 2 prefix blocks with deterministic GPU data patterns.
        let p1: Vec<u32> = (10..42).collect();
        let mut s1 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
        assert_eq!(s1.block_table.len(), 2);

        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        let mut expected_ik = Vec::new();
        for (bi, &phys) in s1.block_table.iter().enumerate() {
            let k_pat: Vec<u32> = (0..k_words)
                .map(|i| 0xA000_0000 + (bi as u32) * 10_000 + i as u32)
                .collect();
            let v_pat: Vec<u32> = (0..k_words)
                .map(|i| 0xB000_0000 + (bi as u32) * 10_000 + i as u32)
                .collect();
            let ik_pat: Vec<u32> = (0..ik_words)
                .map(|i| 0xC000_0000 + (bi as u32) * 10_000 + i as u32)
                .collect();
            let gk = dev.create_u32(&k_pat);
            let gv = dev.create_u32(&v_pat);
            let gik = dev.create_u32(&ik_pat);
            sampling::copy_u32_range(
                &dev,
                &gk,
                &cache.k_layers[0],
                0,
                (phys as usize) * k_words,
                k_words,
            );
            sampling::copy_u32_range(
                &dev,
                &gv,
                &cache.v_layers[0],
                0,
                (phys as usize) * k_words,
                k_words,
            );
            sampling::copy_u32_range(
                &dev,
                &gik,
                &cache.indexer_k_layers[0],
                0,
                (phys as usize) * ik_words,
                ik_words,
            );
            expected_k.push(k_pat);
            expected_v.push(v_pat);
            expected_ik.push(ik_pat);
        }
        dev.sync().unwrap();

        s1.seq_len = p1.len();
        cache.commit_prefix_blocks(&mut s1, &p1);
        cache.free_sequence(&mut s1);

        // Sequence 2 allocates all 4 blocks, forcing s1's 2 prefix blocks to spill to SSD.
        let p2: Vec<u32> = (500..560).collect();
        let mut s2 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 0);
        // Overwrite GPU buffers for s2 so RAM/GPU definitely no longer holds s1's data.
        let zeros_k = dev.zeros_u32(4 * k_words);
        let zeros_ik = dev.zeros_u32(4 * ik_words);
        sampling::copy_u32_range(&dev, &zeros_k, &cache.k_layers[0], 0, 0, 4 * k_words);
        sampling::copy_u32_range(&dev, &zeros_k, &cache.v_layers[0], 0, 0, 4 * k_words);
        sampling::copy_u32_range(
            &dev,
            &zeros_ik,
            &cache.indexer_k_layers[0],
            0,
            0,
            4 * ik_words,
        );
        dev.sync().unwrap();
        s2.seq_len = p2.len();
        cache.commit_prefix_blocks(&mut s2, &p2);
        cache.free_sequence(&mut s2);

        let st_mid = cache.offload_stats();
        assert!(st_mid.ssd_spills >= 2);
        assert!(st_mid.ssd_bytes_written > 0);

        // Sequence 3 arrives with s1's prefix + 1 new token -> must restore both blocks bit-for-bit from SSD!
        let mut p3 = p1.clone();
        p3.push(999);
        let mut s3 = cache.new_sequence(&dev);
        let reused = cache.prepare_for_tokens(&dev, &mut s3, &p3).unwrap();
        assert_eq!(reused, 32);
        dev.sync().unwrap();

        let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
        let all_v = dev.read_u32(&cache.v_layers[0]).unwrap();
        let all_ik = dev.read_u32(&cache.indexer_k_layers[0]).unwrap();
        for bi in 0..2 {
            let phys = s3.block_table[bi] as usize;
            assert_eq!(
                &all_k[phys * k_words..(phys + 1) * k_words],
                &expected_k[bi][..]
            );
            assert_eq!(
                &all_v[phys * k_words..(phys + 1) * k_words],
                &expected_v[bi][..]
            );
            assert_eq!(
                &all_ik[phys * ik_words..(phys + 1) * ik_words],
                &expected_ik[bi][..]
            );
        }

        let st_end = cache.offload_stats();
        assert!(st_end.ssd_restores >= 2);
        assert!(st_end.ssd_bytes_read > 0);

        cache.free_sequence(&mut s3);
        drop(cache);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    fn rollback_and_error_cleanup_do_not_leak_blocks_when_seq_len_zero() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8).unwrap();
        assert_eq!(cfg.max_blocks, 4);
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        // Sequence commits 2 prefix blocks (`ref_counts == 1` in `prefix_map`).
        let p1: Vec<u32> = (0..32).collect();
        let mut s1 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
        s1.seq_len = p1.len();
        cache.commit_prefix_blocks(&mut s1, &p1);
        cache.free_sequence(&mut s1);
        assert_eq!(cache.free_block_count(), 2);

        // Request 5 blocks (> 4 max_blocks) reusing p1: `ensure_capacity` must roll back `s2` so
        // the reused prefix blocks do not stay pinned at `ref_counts == 2`.
        let p_too_long: Vec<u32> = (0..80).collect();
        let mut s2 = cache.new_sequence(&dev);
        assert!(
            cache
                .prepare_for_tokens(&dev, &mut s2, &p_too_long)
                .is_err()
        );
        assert_eq!(cache.free_block_count(), 2);

        // Allocate 3 blocks for `s3` (`seq.seq_len == 0`), then `free_sequence` without ever advancing `seq_len`.
        let mut s3 = cache.new_sequence(&dev);
        cache.ensure_capacity(&dev, &mut s3, 48).unwrap();
        assert_eq!(s3.seq_len, 0);
        cache.free_sequence(&mut s3);

        // All 4 blocks must still be evictable/allocatable for a subsequent 4-block sequence.
        let p_full: Vec<u32> = (1000..1064).collect();
        let mut s4 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s4, &p_full).unwrap(), 0);
        cache.free_sequence(&mut s4);
    }

    #[test]
    fn paged_kv_hybrid_recurrent_checkpoint_and_o1_lru() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![LayerKvSpec::recurrent(), LayerKvSpec::standard(1, 32)];
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        let p1: Vec<u32> = (1..=20).collect();
        let mut s1 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
        let c_pat: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 + 1.0).collect();
        let s_pat: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5 - 3.0).collect();
        s1.conv_states.insert(0, dev.create_f32(&c_pat));
        s1.ssm_states.insert(0, dev.create_f32(&s_pat));
        s1.seq_len = 16;
        cache.save_recurrent_checkpoint(&dev, &mut s1, &p1[..16]);
        dev.sync().unwrap();
        cache.free_sequence(&mut s1);

        // Turn 2 shares the first 16 tokens plus new tokens -> must restore block + GPU recurrent buffers bit-for-bit.
        let mut p2 = p1[..16].to_vec();
        p2.extend_from_slice(&[99, 100, 101, 102]);
        let mut s2 = cache.new_sequence(&dev);
        let reused = cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap();
        assert_eq!(reused, 16);
        assert_eq!(s2.seq_len, 16);
        assert_eq!(dev.read_f32(&s2.conv_states[&0]).unwrap(), c_pat);
        assert_eq!(dev.read_f32(&s2.ssm_states[&0]).unwrap(), s_pat);
        cache.free_sequence(&mut s2);

        // O(1) LruIndex touch updates recency cleanly
        let mut lru = LruIndex::default();
        lru.touch(10);
        lru.touch(20);
        lru.touch(10); // moves 10 after 20
        assert_eq!(lru.pop_oldest_matching(|_| true), Some(20));
        assert_eq!(lru.pop_oldest_matching(|_| true), Some(10));
        assert_eq!(lru.pop_oldest_matching(|_| true), None);
    }

    #[test]
    fn prefix_reuse_and_prefix_hashes_sync_gpu_table() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let mut cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 128, 64, KvDType::Q4).unwrap();
        cfg.block_size = 16;
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        let p1: Vec<u32> = (10..30).collect();
        let mut s1 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
        cache.commit_prefix_blocks(&mut s1, &p1);

        let mut p2 = p1[..16].to_vec();
        p2.extend_from_slice(&[101, 102, 103, 104]);
        let mut s2 = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 16);
        let gpu_bt2 = dev.read_u32(&s2.gpu_table).unwrap();
        assert_eq!(gpu_bt2[..s2.block_table.len()], s2.block_table[..]);

        // Simulate TP worker receiving hashes first, then ensure_capacity during Forward.
        let hashes = s2.prefix_hashes.clone();
        let mut s_worker = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_prefix_hashes(&dev, &mut s_worker, &hashes)
                .unwrap(),
            16
        );
        let gpu_w_pre = dev.read_u32(&s_worker.gpu_table).unwrap();
        assert_eq!(
            gpu_w_pre[..s_worker.block_table.len()],
            s_worker.block_table[..]
        );

        cache
            .ensure_capacity(&dev, &mut s_worker, p2.len())
            .unwrap();
        let gpu_w_post = dev.read_u32(&s_worker.gpu_table).unwrap();
        assert_eq!(
            gpu_w_post[..s_worker.block_table.len()],
            s_worker.block_table[..]
        );

        cache.free_sequence(&mut s_worker);
        cache.free_sequence(&mut s2);
        cache.free_sequence(&mut s1);
    }

    #[test]
    fn kv_compaction_sink_sliding_zero_copy_preserves_sinks_and_frees_blocks() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 128, KvDType::F16).unwrap();
        let block_words = cfg.layer_block_words(0);
        let tok_words = cfg.layer_row_stride_u32(0);
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        let prompt: Vec<u32> = (0..96).collect(); // 6 blocks * 16
        let mut seq = cache.new_sequence(&dev);
        assert_eq!(
            cache.prepare_for_tokens(&dev, &mut seq, &prompt).unwrap(),
            0
        );
        assert_eq!(seq.block_table.len(), 6);
        let free_before = cache.free_block_count();

        // Write distinct token markers into K and V caches so we verify sink + recent preservation.
        for pos in 0..96usize {
            let blk = seq.block_table[pos / 16] as usize;
            let slot = pos % 16;
            let word_off = (blk * 16 + slot) * tok_words;
            let k_val = half::f16::from_f32((pos as f32) + 1.0).to_bits() as u32;
            let v_val = half::f16::from_f32((pos as f32) + 1001.0).to_bits() as u32;
            let gk = dev.create_u32(&vec![k_val; tok_words]);
            let gv = dev.create_u32(&vec![v_val; tok_words]);
            sampling::copy_u32_range(&dev, &gk, &cache.k_layers[0], 0, word_off, tok_words);
            sampling::copy_u32_range(&dev, &gv, &cache.v_layers[0], 0, word_off, tok_words);
        }
        dev.sync().unwrap();
        seq.seq_len = 96;
        seq.token_history = prompt.clone();

        let report = cache
            .compact_sequence(
                &dev,
                &mut seq,
                KvCompactionPolicy::SinkSliding {
                    sink_tokens: 16,
                    recent_tokens: 32,
                },
                None,
                None,
            )
            .unwrap();
        assert!(report.zero_copy_block_shift);
        assert_eq!(report.tokens_before, 96);
        assert_eq!(report.tokens_after, 48);
        assert_eq!(report.tokens_evicted, 48);
        assert_eq!(report.blocks_freed, 3);
        assert_eq!(seq.seq_len, 48);
        assert_eq!(seq.block_table.len(), 3);
        assert_eq!(cache.free_block_count(), free_before + 3);
        assert_eq!(seq.token_history.len(), 48);
        assert_eq!(&seq.token_history[..16], &prompt[..16]);
        assert_eq!(&seq.token_history[16..], &prompt[64..96]);

        let gpu_bt = dev.read_u32(&seq.gpu_table).unwrap();
        assert_eq!(&gpu_bt[..3], &seq.block_table[..]);

        let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
        let check_pos = |new_pos: usize, orig_pos: usize| {
            let blk = seq.block_table[new_pos / 16] as usize;
            let slot = new_pos % 16;
            let w = all_k[(blk * 16 + slot) * tok_words];
            let decoded = half::f16::from_bits((w & 0xFFFF) as u16).to_f32();
            assert!((decoded - ((orig_pos as f32) + 1.0)).abs() < 1e-2);
        };
        check_pos(0, 0);
        check_pos(15, 15);
        check_pos(16, 64);
        check_pos(47, 95);
        assert_eq!(cache.compaction_stats().compactions, 1);
        let _ = block_words;

        cache.free_sequence(&mut seq);
    }

    #[test]
    fn kv_compaction_attention_matching_merges_values_and_shifts_rope_f16_and_q8() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        for dtype in [KvDType::F16, KvDType::Q8] {
            let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, dtype).unwrap();
            let stride = cfg.layer_row_stride_u32(0);
            let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

            let seq_len = 48usize;
            let prompt: Vec<u32> = (0..seq_len as u32).collect();
            let mut seq = cache.new_sequence(&dev);
            cache.prepare_for_tokens(&dev, &mut seq, &prompt).unwrap();
            seq.seq_len = seq_len;
            seq.token_history = prompt.clone();

            // Craft deterministic K and V vectors across 48 tokens:
            // Middle tokens 10..32 have matching keys on pairs (10..20) & (20..30) so merging triggers.
            for pos in 0..seq_len {
                let blk = seq.block_table[pos / 16] as usize;
                let slot = pos % 16;
                let row_base = (blk * 16 + slot) * stride;
                let mut k_f32 = vec![0.0f32; 32];
                let mut v_f32 = vec![0.0f32; 32];
                for d in 0..32 {
                    k_f32[d] = if (8..32).contains(&pos) {
                        ((pos % 4) as f32 + 1.0) * ((d as f32 + 1.0) * 0.1)
                    } else {
                        ((pos as f32) + 1.0) * 0.05
                    };
                    v_f32[d] = (pos as f32) + 1.0;
                }
                let (k_words, v_words) = match dtype {
                    KvDType::F16 => {
                        let enc = |xs: &[f32]| -> Vec<u32> {
                            (0..16)
                                .map(|i| {
                                    let lo = half::f16::from_f32(xs[i * 2]).to_bits() as u32;
                                    let hi = half::f16::from_f32(xs[i * 2 + 1]).to_bits() as u32;
                                    lo | (hi << 16)
                                })
                                .collect()
                        };
                        (enc(&k_f32), enc(&v_f32))
                    }
                    KvDType::Q8 => {
                        let enc = |xs: &[f32]| -> Vec<u32> {
                            let max_abs = xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let mut out = vec![0u32; 9];
                            out[0] = half::f16::from_f32(d).to_bits() as u32;
                            for w in 0..8 {
                                let mut p = 0u32;
                                for bi in 0..4 {
                                    let q =
                                        (xs[w * 4 + bi] * inv_d).round().clamp(-127.0, 127.0) as i8;
                                    p |= ((q as u8) as u32) << (bi * 8);
                                }
                                out[1 + w] = p;
                            }
                            out
                        };
                        (enc(&k_f32), enc(&v_f32))
                    }
                    KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => unreachable!(),
                };
                let gk = dev.create_u32(&k_words);
                let gv = dev.create_u32(&v_words);
                sampling::copy_u32_range(&dev, &gk, &cache.k_layers[0], 0, row_base, k_words.len());
                sampling::copy_u32_range(&dev, &gv, &cache.v_layers[0], 0, row_base, v_words.len());
            }
            dev.sync().unwrap();

            let report = cache
                .compact_sequence(
                    &dev,
                    &mut seq,
                    KvCompactionPolicy::AttentionMatching {
                        sink_tokens: 8,
                        recent_tokens: 16,
                        budget_tokens: 32,
                    },
                    Some(KvRopeShiftSpec {
                        rot_dim: 32,
                        rope_offset: 0,
                        theta: 10_000.0,
                        neox: true,
                    }),
                    None,
                )
                .unwrap();
            assert!(!report.zero_copy_block_shift);
            assert_eq!(report.tokens_before, 48);
            assert_eq!(report.tokens_after, 32);
            assert_eq!(report.tokens_evicted, 16);
            assert!(
                report.tokens_merged > 0,
                "expected value merges for {dtype:?}"
            );
            assert_eq!(seq.seq_len, 32);
            assert_eq!(seq.block_table.len(), 2);
            assert_eq!(seq.token_history.len(), 32);
            assert_eq!(&seq.token_history[..8], &prompt[..8]);
            assert_eq!(&seq.token_history[8 + 8..], &prompt[32..48]);

            cache.free_sequence(&mut seq);
        }
    }

    #[test]
    fn kv_compaction_succeeds_under_zero_free_blocks_and_preserves_shared_prefix() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::F16).unwrap();
        assert_eq!(cfg.max_blocks, 4);
        let tok_words = cfg.layer_row_stride_u32(0);
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        // Sequence 1 commits a shared 1-block (16-token) prefix.
        let prefix_toks: Vec<u32> = (100..116).collect();
        let mut s1 = cache.new_sequence(&dev);
        cache
            .prepare_for_tokens(&dev, &mut s1, &prefix_toks)
            .unwrap();
        let p0_blk = s1.block_table[0];
        let sentinel = half::f16::from_f32(77.5).to_bits() as u32;
        let gs = dev.create_u32(&vec![sentinel; tok_words]);
        sampling::copy_u32_range(
            &dev,
            &gs,
            &cache.k_layers[0],
            0,
            (p0_blk as usize) * 16 * tok_words,
            tok_words,
        );
        dev.sync().unwrap();
        s1.seq_len = 16;
        cache.commit_prefix_blocks(&mut s1, &prefix_toks);

        // Sequence 2 reuses the shared prefix block and fills all remaining 3 blocks (0 free blocks!).
        let mut full_toks = prefix_toks.clone();
        full_toks.extend(200..248);
        let mut s2 = cache.new_sequence(&dev);
        assert_eq!(
            cache.prepare_for_tokens(&dev, &mut s2, &full_toks).unwrap(),
            16
        );
        s2.seq_len = 64;
        s2.token_history = full_toks;
        assert_eq!(cache.free_block_count(), 0);

        // Compact s2 with non-block-aligned sink (sink=4 < 16) while free_block_count() == 0.
        // Copy-on-write MUST NOT overwrite shared block `p0_blk` in place and must NOT deadlock on OutOfBlocks.
        let report = cache
            .compact_sequence(
                &dev,
                &mut s2,
                KvCompactionPolicy::AttentionMatching {
                    sink_tokens: 4,
                    recent_tokens: 16,
                    budget_tokens: 32,
                },
                None,
                None,
            )
            .unwrap();
        assert_eq!(report.tokens_after, 32);
        assert_eq!(s2.block_table.len(), 2);
        assert!(!s2.block_table.contains(&p0_blk));

        let k_all = dev.read_u32(&cache.k_layers[0]).unwrap();
        assert_eq!(k_all[(p0_blk as usize) * 16 * tok_words], sentinel);

        cache.free_sequence(&mut s2);
        cache.free_sequence(&mut s1);
    }

    #[test]
    fn paged_kv_ssd_batched_parallel_restore_and_async_writeback() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let specs = vec![LayerKvSpec::standard(1, 32).with_indexer_k(32)];
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
        assert_eq!(cfg.max_blocks, 4);

        let spill_dir = std::env::temp_dir().join(format!(
            "dubu_kv_batch_spill_test_dir_{}",
            std::process::id()
        ));
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg,
            &spill_dir,
            KvSsdSpillOptions {
                max_bytes: 64 * 1024 * 1024,
                io_threads: 2,
                use_direct_io: true,
                max_inflight_writes: 8,
            },
        )
        .unwrap();

        let k_words = cache.config.layer_block_words(0);
        let ik_words = cache.config.block_size * cache.indexer_row_strides[0];

        let fill_seq = |cache: &mut PagedKvCache, tokens: &[u32], seed: u32| {
            let mut s = cache.new_sequence(&dev);
            assert_eq!(cache.prepare_for_tokens(&dev, &mut s, tokens).unwrap(), 0);
            let mut exp = Vec::new();
            for (bi, &phys) in s.block_table.iter().enumerate() {
                let k_pat: Vec<u32> = (0..k_words)
                    .map(|i| seed + 0x1000_0000 + (bi as u32) * 1000 + i as u32)
                    .collect();
                let v_pat: Vec<u32> = (0..k_words)
                    .map(|i| seed + 0x2000_0000 + (bi as u32) * 1000 + i as u32)
                    .collect();
                let ik_pat: Vec<u32> = (0..ik_words)
                    .map(|i| seed + 0x3000_0000 + (bi as u32) * 1000 + i as u32)
                    .collect();
                sampling::copy_u32_range(
                    &dev,
                    &dev.create_u32(&k_pat),
                    &cache.k_layers[0],
                    0,
                    (phys as usize) * k_words,
                    k_words,
                );
                sampling::copy_u32_range(
                    &dev,
                    &dev.create_u32(&v_pat),
                    &cache.v_layers[0],
                    0,
                    (phys as usize) * k_words,
                    k_words,
                );
                sampling::copy_u32_range(
                    &dev,
                    &dev.create_u32(&ik_pat),
                    &cache.indexer_k_layers[0],
                    0,
                    (phys as usize) * ik_words,
                    ik_words,
                );
                exp.push((k_pat, v_pat, ik_pat));
            }
            dev.sync().unwrap();
            s.seq_len = tokens.len();
            cache.commit_prefix_blocks(&mut s, tokens);
            cache.free_sequence(&mut s);
            exp
        };

        // Seq A commits 3 prefix blocks, then Seq B allocates 4 blocks -> spills A's 3 blocks asynchronously.
        let p_a: Vec<u32> = (100..150).collect();
        let exp_a = fill_seq(&mut cache, &p_a, 0x0100_0000);
        let p_b: Vec<u32> = (1000..1060).collect();
        let _exp_b = fill_seq(&mut cache, &p_b, 0x0200_0000);

        // Immediate restore without explicit flush exercises both in-flight coherency and batched restore.
        let mut p_a_next = p_a[..48].to_vec();
        p_a_next.push(777);
        let mut s_a2 = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_tokens(&dev, &mut s_a2, &p_a_next)
                .unwrap(),
            48
        );
        dev.sync().unwrap();
        let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
        let all_v = dev.read_u32(&cache.v_layers[0]).unwrap();
        let all_ik = dev.read_u32(&cache.indexer_k_layers[0]).unwrap();
        for bi in 0..3 {
            let phys = s_a2.block_table[bi] as usize;
            assert_eq!(
                &all_k[phys * k_words..(phys + 1) * k_words],
                &exp_a[bi].0[..]
            );
            assert_eq!(
                &all_v[phys * k_words..(phys + 1) * k_words],
                &exp_a[bi].1[..]
            );
            assert_eq!(
                &all_ik[phys * ik_words..(phys + 1) * ik_words],
                &exp_a[bi].2[..]
            );
        }
        cache.free_sequence(&mut s_a2);

        // Now force Seq B's 3 prefix blocks to spill, flush async writes to disk, and verify batched parallel restore.
        let p_c: Vec<u32> = (2000..2060).collect();
        let _ = fill_seq(&mut cache, &p_c, 0x0300_0000);
        cache.flush_ssd_spills().unwrap();
        assert_eq!(cache.offload_stats().ssd_async_writes_inflight, 0);

        let mut p_b_next = p_b[..48].to_vec();
        p_b_next.push(888);
        let mut s_b2 = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_tokens(&dev, &mut s_b2, &p_b_next)
                .unwrap(),
            48
        );
        cache.free_sequence(&mut s_b2);
        cache.flush_ssd_spills().unwrap();

        let st = cache.offload_stats();
        assert!(st.ssd_spills >= 6);
        assert!(st.ssd_restores >= 6);
        assert!(st.ssd_batch_restores >= 2);
        assert_eq!(st.ssd_async_writes_inflight, 0);

        drop(cache);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    fn kv_dtype_parse_and_names() {
        assert_eq!(KvDType::F16.name(), "f16");
        assert_eq!(KvDType::Q8.name(), "q8");
        assert_eq!(KvDType::Q4.name(), "q4");
        assert_eq!(KvDType::K4V3.name(), "k4v3");
        assert_eq!(KvDType::K4V2.name(), "k4v2");

        for (raw, expected) in [
            ("f16", KvDType::F16),
            ("q8", KvDType::Q8),
            ("q4", KvDType::Q4),
            ("k4v3", KvDType::K4V3),
            ("k4v2", KvDType::K4V2),
        ] {
            assert_eq!(KvDType::parse(raw).unwrap(), expected, "raw={raw}");
        }
        for legacy in [
            "fp16", "q8_0", "q4h", "q4_h", "k4v3h", "k4_v3_h", "k4v2h", "k4_v2_h",
        ] {
            assert!(
                KvDType::parse(legacy).is_err(),
                "legacy alias {legacy} must be rejected"
            );
        }
        assert!(KvDType::parse("unknown_kv").is_err());
    }
}
