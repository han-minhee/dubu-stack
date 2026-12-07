use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dubu_core::{DeviceProfile, align_up, pread_exact, pwrite_all};
use dubu_kernels::{GpuBuffer, UmaDevice, sampling};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
}

pub type Result<T> = std::result::Result<T, KvError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDType {
    /// Packed IEEE-754 F16 (2 elements per `u32`).
    F16,
    /// Per-32-element Q8_0 blocks (9 `u32` words per 32 elements: 1 scale + 8 i8x4).
    Q8_0,
    /// Block-32 Hadamard 4-bit + UE5M3 scales (`17 u32` = `68 B` per 128 elements).
    Q4H,
}

impl KvDType {
    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8_0)
    }

    pub const fn is_q4h(self) -> bool {
        matches!(self, Self::Q4H)
    }

    pub const fn min_words_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::F16 => head_dim / 2,
            Self::Q8_0 => (head_dim / 32) * 9,
            Self::Q4H => {
                let nb = head_dim.div_ceil(32);
                nb.div_ceil(4) + nb * 4
            }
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
                && src >= idx
            {
                return Err(KvError::InvalidConfig(format!(
                    "layer {idx} shared_source={src} must precede layer"
                )));
            }
            let hd = spec.head_dim;
            let valid_hd = match dtype {
                KvDType::F16 => (8..=512).contains(&hd) && hd.is_multiple_of(8),
                KvDType::Q8_0 | KvDType::Q4H => (32..=512).contains(&hd) && hd.is_multiple_of(32),
            };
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
        // Q4H stays tightly packed (68B per 128 elements) so 1M-token context fits without padding bloat.
        if self.dtype == KvDType::Q4H {
            return raw;
        }
        let pad_words = (self.row_pad_bytes / 4).max(1);
        if pad_words > 1 {
            align_up(raw, pad_words)
        } else {
            raw
        }
    }

    pub fn indexer_row_stride_u32(&self, layer_idx: usize) -> usize {
        let dim = self.layer_specs[layer_idx].indexer_k_dim;
        if dim == 0 {
            0
        } else {
            KvDType::Q4H.min_words_per_head(dim)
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
            let per_layer_words = (self.max_blocks * self.layer_block_words(idx)) as u64;
            let n_bufs = if spec.kv_tied_k_v { 1u64 } else { 2u64 };
            total += n_bufs * per_layer_words * 4;
            if spec.indexer_k_dim > 0 {
                let ik_words =
                    (self.max_blocks * self.block_size * self.indexer_row_stride_u32(idx)) as u64;
                total += ik_words * 4;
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
}

impl SequenceKv {
    pub fn has_recurrent_states(&self) -> bool {
        !self.conv_states.is_empty()
            || !self.ssm_states.is_empty()
            || !self.comp_blocks_done.is_empty()
    }

    pub fn clear_step_caches(&mut self) {
        self.shared_sparse_sel.clear();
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
    }
}

struct SpillFileGuard(PathBuf);

impl Drop for SpillFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Clone, Copy)]
struct LayerBlockLayout {
    layer_idx: usize,
    k_words: usize,
    has_v: bool,
    ik_words: usize,
}

struct KvSsdSpillStore {
    file: File,
    layouts: Vec<LayerBlockLayout>,
    record_bytes: usize,
    slot_bytes: usize,
    max_slots: usize,
    next_slot: usize,
    free_slots: Vec<usize>,
    lru: VecDeque<u64>,
    map: HashMap<u64, usize>,
    staging_buf: GpuBuffer,
    host_buf: Vec<u8>,
    // Declared last so `file` closes before `SpillFileGuard` deletes the file on Windows.
    _guard: SpillFileGuard,
}

impl KvSsdSpillStore {
    fn new(
        dev: &UmaDevice,
        config: &KvCacheConfig,
        layer_row_strides: &[usize],
        indexer_row_strides: &[usize],
        spill_dir: &Path,
        max_bytes: u64,
    ) -> Result<Self> {
        std::fs::create_dir_all(spill_dir).map_err(|e| {
            KvError::SpillIo(format!("create spill dir {}: {e}", spill_dir.display()))
        })?;
        let seq_id = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = spill_dir.join(format!("dubu-kv-spill-{}-{seq_id}.bin", std::process::id()));
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| KvError::SpillIo(format!("open spill file {}: {e}", path.display())))?;

        let mut layouts = Vec::new();
        let mut total_words = 0usize;
        for (idx, spec) in config.layer_specs.iter().enumerate() {
            if spec.is_recurrent || spec.shared_source.is_some() {
                continue;
            }
            let k_words = config.block_size * spec.n_kv_heads * layer_row_strides[idx];
            let has_v = !spec.kv_tied_k_v;
            let ik_words = if indexer_row_strides[idx] > 0 {
                config.block_size * indexer_row_strides[idx]
            } else {
                0
            };
            total_words += k_words + if has_v { k_words } else { 0 } + ik_words;
            layouts.push(LayerBlockLayout {
                layer_idx: idx,
                k_words,
                has_v,
                ik_words,
            });
        }
        let record_bytes = total_words * 4;
        let slot_bytes = align_up(record_bytes.max(1), 4096);
        let max_slots = (max_bytes as usize) / slot_bytes;
        let staging_buf = dev.empty_u32(total_words.max(1));

        Ok(Self {
            file,
            layouts,
            record_bytes,
            slot_bytes,
            max_slots,
            next_slot: 0,
            free_slots: Vec::new(),
            lru: VecDeque::new(),
            map: HashMap::new(),
            staging_buf,
            host_buf: vec![0u8; record_bytes],
            _guard: SpillFileGuard(path),
        })
    }

    fn touch(&mut self, hash: u64) {
        self.lru.retain(|&h| h != hash);
        self.lru.push_back(hash);
    }

    fn write_block(&mut self, hash: u64) -> Result<bool> {
        if self.max_slots == 0 || self.record_bytes == 0 {
            return Ok(false);
        }
        if let Some(&slot) = self.map.get(&hash) {
            pwrite_all(
                &self.file,
                (slot * self.slot_bytes) as u64,
                &self.host_buf[..self.record_bytes],
            )
            .map_err(|e| KvError::SpillIo(e.to_string()))?;
            self.touch(hash);
            return Ok(true);
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else if self.next_slot < self.max_slots {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        } else if let Some(old_hash) = self.lru.pop_front() {
            self.map.remove(&old_hash).unwrap_or(0)
        } else {
            return Ok(false);
        };

        pwrite_all(
            &self.file,
            (slot * self.slot_bytes) as u64,
            &self.host_buf[..self.record_bytes],
        )
        .map_err(|e| KvError::SpillIo(e.to_string()))?;
        self.map.insert(hash, slot);
        self.lru.push_back(hash);
        Ok(true)
    }

    fn take_slot(&mut self, hash: u64) -> Option<usize> {
        if let Some(slot) = self.map.remove(&hash) {
            self.lru.retain(|&h| h != hash);
            self.free_slots.push(slot);
            Some(slot)
        } else {
            None
        }
    }

    fn read_slot_vec(&self, slot: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; self.record_bytes];
        pread_exact(&self.file, (slot * self.slot_bytes) as u64, &mut buf)
            .map_err(|e| KvError::SpillIo(e.to_string()))?;
        Ok(buf)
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
    prefix_lru: VecDeque<u64>,
    ssd_spill: Option<KvSsdSpillStore>,
    offload_stats: KvOffloadStats,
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
        Self::create_inner(dev, config, Some((spill_dir.as_ref(), max_bytes)))
    }

    fn create_inner(
        dev: &UmaDevice,
        config: KvCacheConfig,
        spill: Option<(&Path, u64)>,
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
                let per_layer_words = config.max_blocks * config.layer_block_words(idx);
                layer_row_strides.push(stride);
                let k_buf = dev.empty_u32(per_layer_words);
                let v_buf = if spec.kv_tied_k_v {
                    k_buf.clone()
                } else {
                    dev.empty_u32(per_layer_words)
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
            Some((dir, max_bytes)) if max_bytes > 0 => Some(KvSsdSpillStore::new(
                dev,
                &config,
                &layer_row_strides,
                &indexer_row_strides,
                dir,
                max_bytes,
            )?),
            _ => None,
        };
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
            prefix_lru: VecDeque::new(),
            ssd_spill,
            offload_stats: KvOffloadStats::default(),
        })
    }

    pub fn offload_stats(&self) -> KvOffloadStats {
        let mut st = self.offload_stats.clone();
        st.ssd_cached_blocks = self.ssd_spill.as_ref().map_or(0, |s| s.map.len());
        st
    }

    fn touch_prefix(&mut self, hash: u64) {
        self.prefix_lru.retain(|&h| h != hash);
        self.prefix_lru.push_back(hash);
    }

    fn evict_one_prefix_block(&mut self, dev: &UmaDevice) -> Result<Option<u32>> {
        let victim = self.prefix_lru.iter().enumerate().find_map(|(pos, &h)| {
            let &phys = self.prefix_map.get(&h)?;
            (self.ref_counts[phys as usize] == 1).then_some((pos, h, phys))
        });
        let Some((pos, hash, phys)) = victim else {
            return Ok(None);
        };

        self.prefix_lru.remove(pos);
        self.prefix_map.remove(&hash);
        self.prefix_phys_to_hash.remove(&phys);
        self.ref_counts[phys as usize] = 0;
        self.offload_stats.prefix_evictions += 1;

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
                    sampling::copy_u32_range(
                        dev,
                        &self.v_layers[l],
                        &store.staging_buf,
                        k_off,
                        dst_off,
                        layout.k_words,
                    );
                    dst_off += layout.k_words;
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
            dev.read_bytes_into(&store.staging_buf, store.record_bytes, &mut store.host_buf)
                .map_err(|e| KvError::SpillIo(e.to_string()))?;
            if store.write_block(hash)? {
                self.offload_stats.ssd_spills += 1;
                self.offload_stats.ssd_bytes_written += store.record_bytes as u64;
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

    fn prepare_for_tokens_inner(
        &mut self,
        dev: &UmaDevice,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
        allow_recurrent: bool,
    ) -> Result<usize> {
        let bs = self.config.block_size;
        let mut reused_tokens = 0usize;

        // Prefix reuse only applies to stateless attention models unless the caller snapshots recurrent states.
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        if (allow_recurrent || !has_recurrent) && seq.seq_len == 0 && all_tokens.len() > bs {
            let full_blocks = (all_tokens.len() - 1) / bs;
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in 0..full_blocks {
                let chunk = &all_tokens[b * bs..(b + 1) * bs];
                h = hash_block(h, chunk);
                if let Some(&phys) = self.prefix_map.get(&h) {
                    self.ref_counts[phys as usize] += 1;
                    self.touch_prefix(h);
                    seq.block_table.push(phys);
                    seq.prefix_hashes.push(h);
                    reused_tokens += bs;
                } else if let Some(slot) =
                    self.ssd_spill.as_ref().and_then(|s| s.map.get(&h).copied())
                {
                    let (local_buf, layouts, record_bytes) = {
                        let store = self.ssd_spill.as_ref().expect("checked");
                        let buf = store.read_slot_vec(slot)?;
                        (buf, store.layouts.clone(), store.record_bytes)
                    };
                    let Ok(phys) = self.alloc_block(dev) else {
                        break;
                    };
                    if let Some(store) = &mut self.ssd_spill {
                        let _ = store.take_slot(h);
                    }
                    let upload = dev.create_u32_from_bytes(&local_buf);
                    let mut src_off = 0usize;
                    for layout in &layouts {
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
                            sampling::copy_u32_range(
                                dev,
                                &upload,
                                &self.v_layers[l],
                                src_off,
                                k_off,
                                layout.k_words,
                            );
                            src_off += layout.k_words;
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
                    self.offload_stats.ssd_restores += 1;
                    self.offload_stats.ssd_bytes_read += record_bytes as u64;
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
            seq.seq_len = reused_tokens;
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
        let needed_blocks = needed_tokens.div_ceil(self.config.block_size);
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
                    Err(_) => {
                        for blk in allocated {
                            self.ref_counts[blk as usize] = 0;
                            self.free_blocks.push(blk);
                        }
                        return Err(KvError::OutOfBlocks {
                            requested: add,
                            free: self.free_blocks.len(),
                        });
                    }
                }
            }
            seq.block_table.extend_from_slice(&allocated);
            if seq.gpu_table.len >= seq.block_table.len() {
                if allocated.len() == 1 {
                    sampling::write_u32_at(dev, &seq.gpu_table, old_len, allocated[0]);
                } else {
                    let patch = dev.create_u32(&allocated);
                    sampling::copy_u32_range(dev, &patch, &seq.gpu_table, 0, old_len, add);
                }
            } else {
                seq.gpu_table = dev.create_u32(&seq.block_table);
            }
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
            if !self.prefix_map.contains_key(&h) {
                self.ref_counts[phys as usize] += 1;
                self.prefix_map.insert(h, phys);
                self.prefix_phys_to_hash.insert(phys, h);
            }
            self.touch_prefix(h);
            seq.prefix_hashes.push(h);
        }
    }

    /// Rollback sequence length to `checkpoint_len` (for speculative decoding draft rejection).
    pub fn rollback(&mut self, seq: &mut SequenceKv, checkpoint_len: usize) {
        let keep_blocks = checkpoint_len.div_ceil(self.config.block_size);
        if checkpoint_len >= seq.seq_len && seq.block_table.len() <= keep_blocks {
            return;
        }
        if checkpoint_len < seq.seq_len {
            seq.seq_len = checkpoint_len;
            seq.token_history.truncate(checkpoint_len);
        }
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
        self.rollback(seq, 0);
        seq.clear_recurrent_states();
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
        let cfg = KvCacheConfig::for_model(&dev.profile, 2, 2, 64, 128, KvDType::Q8_0).unwrap();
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
            KvCacheConfig::heterogeneous(&dev.profile, specs, 1_048_576, KvDType::Q4H).unwrap();
        assert_eq!(cfg.row_stride_u32(), 17);
        assert_eq!(cfg.indexer_row_stride_u32(0), 17);
        let expected = 60u64 * 1_048_576 * (2 * 2 * 68 + 68);
        assert_eq!(cfg.total_bytes(), expected);
    }

    #[test]
    fn paged_kv_prefix_lru_eviction_prevents_oom() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8_0).unwrap();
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
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8_0).unwrap();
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
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8_0).unwrap();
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
}
