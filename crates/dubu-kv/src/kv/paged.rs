use dubu_core::core::{SpillAccessPath, SpillTierConfig, TierChannelRegistry};
use dubu_core::hal::HalProgress;
use dubu_core::objects::{FenceToken, InstanceRef, KvState, KvTransitionError};
use dubu_core::plan::{PrefixKvDecision, decide_prefix_kv};
use dubu_kernels::kernels::hal::TRANSFER_D2H_QUEUE;
use dubu_kernels::kernels::{Device, GpuBuffer, sampling};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use super::persist::{
    deserialize_recurrent_snapshot, read_gpu_kv_block_bytes, serialize_recurrent_snapshot,
};
use super::radix::RadixPrefixIndex;
use super::spill::*;
use super::types::*;
use crate::kv::*;

mod eviction;
mod lifecycle;
mod sequence;

#[derive(Debug, Clone, Copy)]
pub(super) struct PrefixBlockMeta {
    hits: u32,
    eviction_class: EvictionClass,
    parent_hash: Option<u64>,
}

/// Paged + UMA-row-padded KV cache with LoRA-scoped radix prefix reuse, priority-protected LRU
/// eviction, optional persistent NVMe SSD spilling, fenced reclamation, speculative rollback,
/// sleep/wake pool release, and heterogeneous/shared/tied/recurrent per-layer backing storage.
pub struct PagedKvCache {
    pub config: KvCacheConfig,
    pub row_stride_u32: usize,
    pub layer_row_strides: Vec<usize>,
    pub k_layers: Vec<GpuBuffer>,
    pub v_layers: Vec<GpuBuffer>,
    pub indexer_k_layers: Vec<GpuBuffer>,
    pub indexer_row_strides: Vec<usize>,
    pub(super) free_blocks: Vec<u32>,
    pub(super) ref_counts: Vec<usize>,
    pub(super) block_states: Vec<KvState>,
    pub(super) block_generations: Vec<u32>,
    pub(super) current_epoch: u64,
    pub(super) retired_blocks: VecDeque<(u32, FenceToken)>,
    pub(super) prefix_map: HashMap<PrefixKey, u32>,
    pub(super) prefix_phys_to_hash: HashMap<u32, PrefixKey>,
    pub(super) prefix_meta: HashMap<PrefixKey, PrefixBlockMeta>,
    pub(super) prefix_lru_bg: LruIndex<PrefixKey>,
    pub(super) prefix_lru_normal: LruIndex<PrefixKey>,
    pub(super) prefix_lru_interactive: LruIndex<PrefixKey>,
    pub(super) radix_index: RadixPrefixIndex,
    pub(super) recurrent_checkpoints: HashMap<PrefixKey, RecurrentStateSnapshot>,
    pub(super) recurrent_lru: LruIndex<PrefixKey>,
    pub(super) max_recurrent_checkpoints: usize,
    pub(super) ssd_spill: Option<KvSpillBackend>,
    pub(super) prefix_cost_model: Option<PrefixCostModel>,
    pub(super) sleep_state: SleepState,
    pub saved_scratch_batch: Option<usize>,
    pub(super) offload_stats: KvOffloadStats,
    pub(super) compaction_stats: KvCompactionStats,
}

fn allocate_layer_buffers(
    dev: &Device,
    config: &KvCacheConfig,
) -> (
    Vec<usize>,
    Vec<GpuBuffer>,
    Vec<GpuBuffer>,
    Vec<GpuBuffer>,
    Vec<usize>,
) {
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
    (
        layer_row_strides,
        k_layers,
        v_layers,
        indexer_k_layers,
        indexer_row_strides,
    )
}

fn rebuild_radix_from_persisted(radix: &mut RadixPrefixIndex, entries: &[PersistedKeyMeta]) {
    if entries.is_empty() {
        return;
    }
    let mut by_scope: HashMap<u64, HashMap<Option<u64>, Vec<&PersistedKeyMeta>>> = HashMap::new();
    for entry in entries {
        by_scope
            .entry(entry.lora_scope)
            .or_default()
            .entry(entry.parent_hash)
            .or_default()
            .push(entry);
    }
    for (scope, children_map) in by_scope {
        let mut stack: Vec<(u64, Vec<u64>, EvictionClass)> = Vec::new();
        if let Some(roots) = children_map.get(&None) {
            for r in roots {
                stack.push((r.block_hash, vec![r.block_hash], r.eviction_class));
            }
        }
        let mut visited: HashSet<u64> = HashSet::new();
        while let Some((cur_hash, path, min_class)) = stack.pop() {
            if !visited.insert(cur_hash) {
                continue;
            }
            if let Some(kids) = children_map.get(&Some(cur_hash))
                && !kids.is_empty()
            {
                for kid in kids {
                    let mut next = path.clone();
                    next.push(kid.block_hash);
                    let cls = min_class.min(kid.eviction_class);
                    stack.push((kid.block_hash, next, cls));
                }
            } else {
                radix.insert_chain(scope, &path, false, true, min_class, false);
            }
        }
        // Re-apply per-block exact eviction class and hit count without adding spurious root edges.
        for entry in entries.iter().filter(|e| e.lora_scope == scope) {
            if visited.contains(&entry.block_hash) {
                let key = (scope, entry.block_hash);
                radix.set_eviction_class(key, entry.eviction_class);
                radix.set_hits(key, entry.hits);
            }
        }
    }
}

pub(super) fn hash_block(seed: u64, tokens: &[u32]) -> u64 {
    let mut h = seed;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}
