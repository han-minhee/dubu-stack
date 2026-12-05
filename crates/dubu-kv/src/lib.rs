use std::collections::HashMap;

use dubu_core::{DeviceProfile, align_up};
use dubu_kernels::{GpuBuffer, UmaDevice};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum KvError {
    #[error("KV cache out of physical blocks (requested {requested}, free {free})")]
    OutOfBlocks { requested: usize, free: usize },
    #[error("invalid KV cache config: {0}")]
    InvalidConfig(String),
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

/// Paged + UMA-row-padded KV cache with prefix block reuse, speculative rollback,
/// and heterogeneous/shared/tied/recurrent per-layer backing storage.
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
}

impl PagedKvCache {
    pub fn new(dev: &UmaDevice, config: KvCacheConfig) -> Result<Self> {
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
        let bs = self.config.block_size;
        let mut reused_tokens = 0usize;

        // Prefix reuse only applies to stateless attention models (models without recurrent conv/SSM states).
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        if !has_recurrent && seq.seq_len == 0 && all_tokens.len() > bs {
            let full_blocks = (all_tokens.len() - 1) / bs;
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in 0..full_blocks {
                let chunk = &all_tokens[b * bs..(b + 1) * bs];
                h = hash_block(h, chunk);
                if let Some(&phys) = self.prefix_map.get(&h) {
                    self.ref_counts[phys as usize] += 1;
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

        self.ensure_capacity(dev, seq, all_tokens.len())?;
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
            if self.free_blocks.len() < add {
                return Err(KvError::OutOfBlocks {
                    requested: add,
                    free: self.free_blocks.len(),
                });
            }
            for _ in 0..add {
                let blk = self.free_blocks.pop().expect("checked length");
                self.ref_counts[blk as usize] = 1;
                seq.block_table.push(blk);
            }
            seq.gpu_table = dev.create_u32(&seq.block_table);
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
            self.prefix_map.entry(h).or_insert_with(|| {
                self.ref_counts[phys as usize] += 1;
                phys
            });
            seq.prefix_hashes.push(h);
        }
    }

    /// Rollback sequence length to `checkpoint_len` (for speculative decoding draft rejection).
    pub fn rollback(&mut self, seq: &mut SequenceKv, checkpoint_len: usize) {
        if checkpoint_len >= seq.seq_len {
            return;
        }
        seq.seq_len = checkpoint_len;
        seq.token_history.truncate(checkpoint_len);
        let keep_blocks = checkpoint_len.div_ceil(self.config.block_size);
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
}
