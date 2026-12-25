use crate::core::{SpillAccessPath, SpillTierConfig, TierChannelRegistry};
use crate::hal::HalProgress;
use crate::kernels::hal::TRANSFER_D2H_QUEUE;
use crate::kernels::{Device, GpuBuffer, sampling};
use crate::objects::{FenceToken, InstanceRef, KvState, KvTransitionError};
use crate::plan::{PrefixKvDecision, decide_prefix_kv};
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
    pub(crate) saved_scratch_batch: Option<usize>,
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

impl PagedKvCache {
    pub fn new(dev: &Device, config: KvCacheConfig) -> Result<Self> {
        Self::create_inner(dev, config, None, None)
    }

    pub fn with_ssd_spill(
        dev: &Device,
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
        dev: &Device,
        config: KvCacheConfig,
        spill_dir: impl AsRef<Path>,
        opts: KvSsdSpillOptions,
    ) -> Result<Self> {
        Self::create_inner(dev, config, Some((spill_dir.as_ref(), &opts)), None)
    }

    /// Construct a paged KV cache backed by an ordered cascade of spill tiers (e.g. slow RAM,
    /// NVMe SSD, SATA SSD, and custom registered tiers such as HDD), preserving CoW speculative
    /// guards, fence-safe reclamation, and TBW endurance budgets across both backends.
    pub fn with_spill_tiers(
        dev: &Device,
        config: KvCacheConfig,
        tiers: &[SpillTierConfig],
        registry: Option<&TierChannelRegistry>,
    ) -> Result<Self> {
        let default_reg = TierChannelRegistry::new();
        let reg = registry.unwrap_or(&default_reg);
        let eligible: Vec<&SpillTierConfig> = tiers
            .iter()
            .filter(|t| {
                t.is_enabled() && (t.effective_access().is_implemented() || reg.has_override(t))
            })
            .collect();
        if eligible.is_empty() {
            return Self::new(dev, config);
        }
        if eligible.len() == 1 {
            let t = eligible[0];
            if !t.kind.is_volatile()
                && !reg.has_override(t)
                && let Some(dir) = t.path.as_deref()
            {
                let max_bytes = t.effective_capacity_bytes();
                if max_bytes > 0 {
                    let opts = KvSsdSpillOptions {
                        max_bytes,
                        io_threads: t.io_threads.unwrap_or(4).clamp(1, 16),
                        use_direct_io: t
                            .direct_io
                            .unwrap_or(t.effective_access() == SpillAccessPath::DirectBlockIo),
                        max_inflight_writes: 16,
                        daily_tbw_budget_bytes: t.effective_tbw_budget_bytes(),
                        decode_kv_prefetch_enabled: false,
                        persist: None,
                    };
                    return Self::create_inner(dev, config, Some((dir, &opts)), None);
                }
            }
        }
        Self::create_inner(dev, config, None, Some((&eligible, reg)))
    }

    pub fn flush_ssd_spills(&mut self) -> Result<()> {
        if let Some(store) = &mut self.ssd_spill {
            store.flush_writes()?;
        }
        Ok(())
    }

    /// Persist all currently RAM-resident committed prefix blocks (and any associated recurrent
    /// checkpoints) to the configured persistent NVMe store and save the atomic manifest.
    ///
    /// Returns the number of blocks newly written to persistent storage.
    pub fn flush_kv_cache(&mut self, dev: &Device) -> Result<usize> {
        let Some(ref mut store) = self.ssd_spill else {
            return Ok(0);
        };
        if !store.can_accept_writes() {
            return Ok(0);
        }
        let keys_to_flush: Vec<(PrefixKey, u32, PrefixBlockMeta)> = self
            .prefix_map
            .iter()
            .filter_map(|(&key, &phys)| {
                let st = self.block_states.get(phys as usize)?;
                if !st.can_spill_to_storage() {
                    return None;
                }
                let meta = self
                    .prefix_meta
                    .get(&key)
                    .copied()
                    .unwrap_or(PrefixBlockMeta {
                        hits: 1,
                        eviction_class: EvictionClass::Normal,
                        parent_hash: None,
                    });
                Some((key, phys, meta))
            })
            .collect();

        let layouts = store.layouts().to_vec();
        let record_bytes = store.record_bytes();
        let mut persisted = 0usize;

        for (key, phys, meta) in keys_to_flush {
            let payload = {
                let (staging_buf, host_buf) = store.staging_and_host_mut();
                read_gpu_kv_block_bytes(
                    dev,
                    &self.k_layers,
                    &self.v_layers,
                    &self.indexer_k_layers,
                    &layouts,
                    phys,
                    staging_buf,
                    host_buf,
                    record_bytes,
                )?
            };
            match store.write_block_with_meta(
                key,
                payload,
                meta.hits,
                meta.eviction_class,
                meta.parent_hash,
                true,
            ) {
                Ok(true) => {
                    persisted += 1;
                    self.offload_stats.ssd_spills += 1;
                    self.offload_stats.ssd_bytes_written += record_bytes as u64;
                    self.radix_index.mark_ssd_state(key, true);
                }
                Ok(false) => {
                    self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                }
                Err(e) => return Err(e),
            }
            if let Some(snap) = self.recurrent_checkpoints.get(&key)
                && store.is_persistent()
                && let Ok(blob) = serialize_recurrent_snapshot(dev, snap)
            {
                let _ = store.write_recurrent_ckpt(key, &blob)?;
            }
        }
        store.flush_writes()?;
        if store.is_persistent() {
            store.save_manifest()?;
        }
        Ok(persisted)
    }

    /// Force an atomic manifest write on the persistent KV store (no-op if non-persistent).
    pub fn save_kv_manifest(&mut self) -> Result<()> {
        if let Some(store) = &mut self.ssd_spill {
            store.save_manifest()?;
        }
        Ok(())
    }

    /// Return persistent KV cache statistics (returns `enabled: false` if persistence is off).
    pub fn persist_stats(&self) -> KvPersistStats {
        self.ssd_spill
            .as_ref()
            .map_or_else(KvPersistStats::default, KvSpillBackend::persist_stats)
    }

    /// Configure the analytical crossover model used by `attach_candidate_prefix_blocks`
    /// to decide whether loading a sealed SSD prefix beats recomputing it.
    pub fn set_prefix_cost_model(
        &mut self,
        active_params: f64,
        eff_flops_per_sec: f64,
        link_eff_bw_bytes_per_sec: f64,
    ) {
        self.prefix_cost_model = Some(PrefixCostModel {
            active_params,
            eff_flops_per_sec,
            link_eff_bw_bytes_per_sec,
        });
    }

    /// Current sleep/residency state of this KV pool.
    pub fn sleep_state(&self) -> SleepState {
        self.sleep_state
    }

    /// Release GPU KV buffers for hibernation (`Level1Hibernate`) or full eviction (`Level2Discard`),
    /// flushing dirty committed prefix blocks to the persistent store when enabled.
    pub fn release_pool_for_sleep(
        &mut self,
        dev: &Device,
        level: SleepLevel,
    ) -> Result<SleepReport> {
        let persisted_blocks = if self
            .ssd_spill
            .as_ref()
            .is_some_and(KvSpillBackend::is_persistent)
        {
            self.flush_kv_cache(dev)?
        } else {
            let _ = self.flush_ssd_spills();
            0
        };

        let freed_kv_blocks = self.used_blocks();
        let advised_cold_bytes = self
            .ssd_spill
            .as_ref()
            .map_or(0, KvSpillBackend::advise_host_buf_cold);

        for buf in &mut self.k_layers {
            *buf = dev.empty_u32(1);
        }
        for buf in &mut self.v_layers {
            *buf = dev.empty_u32(1);
        }
        for buf in &mut self.indexer_k_layers {
            *buf = dev.empty_u32(1);
        }
        if let Some(store) = &mut self.ssd_spill {
            store.release_staging_for_sleep(dev);
        }

        self.free_blocks.clear();
        self.ref_counts.clear();
        self.block_states.clear();
        self.block_generations.clear();
        self.retired_blocks.clear();
        self.prefix_map.clear();
        self.prefix_phys_to_hash.clear();
        self.prefix_meta.clear();
        self.prefix_lru_bg = LruIndex::default();
        self.prefix_lru_normal = LruIndex::default();
        self.prefix_lru_interactive = LruIndex::default();
        self.recurrent_checkpoints.clear();
        self.recurrent_lru = LruIndex::default();
        self.radix_index.clear_ram_keep_ssd();

        self.sleep_state = match level {
            SleepLevel::Level1Hibernate => SleepState::SleepingLevel1,
            SleepLevel::Level2Discard => SleepState::SleepingLevel2,
        };

        Ok(SleepReport {
            level: Some(level),
            freed_kv_blocks,
            persisted_blocks,
            advised_cold_bytes,
        })
    }

    /// Re-allocate GPU KV buffers after sleep and restore SSD-resident prefix index entries.
    pub fn rehydrate_pool_after_wake(&mut self, dev: &Device) -> Result<()> {
        if self.sleep_state == SleepState::Awake && !self.free_blocks.is_empty() {
            return Ok(());
        }
        let (layer_row_strides, k_layers, v_layers, indexer_k_layers, indexer_row_strides) =
            allocate_layer_buffers(dev, &self.config);
        self.layer_row_strides = layer_row_strides;
        self.k_layers = k_layers;
        self.v_layers = v_layers;
        self.indexer_k_layers = indexer_k_layers;
        self.indexer_row_strides = indexer_row_strides;
        self.free_blocks = (0..self.config.max_blocks as u32).rev().collect();
        self.ref_counts = vec![0usize; self.config.max_blocks];
        self.block_states = vec![KvState::Draft; self.config.max_blocks];
        self.block_generations = vec![1u32; self.config.max_blocks];
        self.retired_blocks.clear();
        if let Some(store) = &mut self.ssd_spill {
            store.rehydrate_staging(dev);
            let persisted = store.known_persisted_keys();
            rebuild_radix_from_persisted(&mut self.radix_index, &persisted);
        }
        self.sleep_state = SleepState::Awake;
        Ok(())
    }

    fn create_inner(
        dev: &Device,
        config: KvCacheConfig,
        spill: Option<(&Path, &KvSsdSpillOptions)>,
        tiered: Option<(&[&SpillTierConfig], &TierChannelRegistry)>,
    ) -> Result<Self> {
        let row_stride_u32 = config.row_stride_u32();
        let (layer_row_strides, k_layers, v_layers, indexer_k_layers, indexer_row_strides) =
            allocate_layer_buffers(dev, &config);

        let free_blocks = (0..config.max_blocks as u32).rev().collect();
        let ref_counts = vec![0usize; config.max_blocks];
        let block_states = vec![KvState::Draft; config.max_blocks];
        let block_generations = vec![1u32; config.max_blocks];
        let ssd_spill = match (spill, tiered) {
            (Some((dir, opts)), _) if opts.max_bytes > 0 => {
                Some(KvSpillBackend::SingleSsd(Box::new(KvSsdSpillStore::new(
                    dev,
                    &config,
                    &layer_row_strides,
                    &indexer_row_strides,
                    dir,
                    opts,
                )?)))
            }
            (_, Some((tiers, reg))) => KvTieredSpillStore::new(
                dev,
                &config,
                &layer_row_strides,
                &indexer_row_strides,
                tiers,
                reg,
            )?
            .map(|s| KvSpillBackend::Tiered(Box::new(s))),
            _ => None,
        };
        let mut radix_index = RadixPrefixIndex::new(config.block_size);
        if let Some(store) = &ssd_spill {
            let persisted = store.known_persisted_keys();
            rebuild_radix_from_persisted(&mut radix_index, &persisted);
        }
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
            block_states,
            block_generations,
            current_epoch: 0,
            retired_blocks: VecDeque::new(),
            prefix_map: HashMap::new(),
            prefix_phys_to_hash: HashMap::new(),
            prefix_meta: HashMap::new(),
            prefix_lru_bg: LruIndex::default(),
            prefix_lru_normal: LruIndex::default(),
            prefix_lru_interactive: LruIndex::default(),
            radix_index,
            recurrent_checkpoints: HashMap::new(),
            recurrent_lru: LruIndex::default(),
            max_recurrent_checkpoints,
            ssd_spill,
            prefix_cost_model: None,
            sleep_state: SleepState::Awake,
            saved_scratch_batch: None,
            offload_stats: KvOffloadStats::default(),
            compaction_stats: KvCompactionStats::default(),
        })
    }

    pub fn offload_stats(&self) -> KvOffloadStats {
        let mut st = self.offload_stats.clone();
        st.retired_pending_blocks = self.retired_blocks.len();
        if let Some(store) = &self.ssd_spill {
            store.populate_stats(&mut st);
        }
        st
    }

    pub fn block_state(&self, phys: u32) -> Option<KvState> {
        self.block_states.get(phys as usize).copied()
    }

    pub fn block_generation(&self, phys: u32) -> Option<u32> {
        self.block_generations.get(phys as usize).copied()
    }

    /// Read-only contiguous prefix match against the compressed LoRA-scoped radix index.
    /// Does not mutate LRU ordering or allocate KV blocks.
    pub fn match_prefix_len(&self, tokens: &[u32], lora_scope: u64) -> PrefixMatchInfo {
        let bs = self.config.block_size.max(1);
        let full_blocks = tokens.len() / bs;
        if full_blocks == 0 {
            return PrefixMatchInfo::default();
        }
        let mut hashes = Vec::with_capacity(full_blocks);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in 0..full_blocks {
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            hashes.push(h);
        }
        self.radix_index.match_hashes(lora_scope, &hashes)
    }

    /// Mark blocks `[start_block..]` of `seq` as speculative drafts on `branch_id` so they
    /// are never opportunistically flushed to storage before being sealed/committed.
    pub fn mark_speculative_blocks(
        &mut self,
        seq: &SequenceKv,
        start_block: usize,
        branch_id: u32,
    ) {
        for &phys in seq.block_table.iter().skip(start_block) {
            let idx = phys as usize;
            if idx < self.block_states.len()
                && let Ok(next) =
                    self.block_states[idx].branch_speculative(self.current_epoch, branch_id)
            {
                self.block_states[idx] = next;
            }
        }
    }

    /// Retire `phys` behind a monotonic hardware [`FenceToken`], bumping its generation immediately
    /// so any delayed CQE for the old generation is dropped cleanly.
    pub fn retire_block_fenced(&mut self, phys: u32, last_use_fence: FenceToken) {
        let idx = phys as usize;
        if idx >= self.block_states.len() {
            return;
        }
        self.block_generations[idx] = self.block_generations[idx].wrapping_add(1);
        self.block_states[idx] = self.block_states[idx].invalidate();
        self.retired_blocks.push_back((phys, last_use_fence));
    }

    /// Sweep retired blocks whose `last_use_fence` has completed and return them to `free_blocks`.
    pub fn reclaim_retired_blocks(&mut self, hal: &dyn HalProgress) -> usize {
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.retired_blocks.len());
        while let Some((phys, fence)) = self.retired_blocks.pop_front() {
            if hal.completed_fence(fence.queue_id) >= fence.value {
                let idx = phys as usize;
                if idx < self.ref_counts.len() {
                    self.ref_counts[idx] = 0;
                    self.free_blocks.push(phys);
                    reclaimed += 1;
                }
            } else {
                remaining.push_back((phys, fence));
            }
        }
        self.retired_blocks = remaining;
        reclaimed
    }

    /// Transition `phys` into `Restoring` with a fresh generation token before async SSD read.
    pub fn begin_block_restore(
        &mut self,
        phys: u32,
        src: InstanceRef,
    ) -> std::result::Result<u32, KvTransitionError> {
        let idx = phys as usize;
        let next_gen = self.block_generations[idx].wrapping_add(1);
        let next_state = self.block_states[idx].begin_restore(next_gen, src)?;
        self.block_generations[idx] = next_gen;
        self.block_states[idx] = next_state;
        Ok(next_gen)
    }

    /// Complete an async SSD restore iff `cqe_gen` matches the block's target generation.
    /// Returns `false` and increments `stale_cqe_drops` when a stale completion arrives.
    pub fn handle_async_restore_completion(&mut self, phys: u32, cqe_gen: u32) -> bool {
        let idx = phys as usize;
        if idx >= self.block_states.len() {
            self.offload_stats.stale_cqe_drops += 1;
            return false;
        }
        match self.block_states[idx].complete_restore(cqe_gen, self.current_epoch) {
            Ok((next_state, true)) => {
                self.block_states[idx] = next_state;
                true
            }
            _ => {
                self.offload_stats.stale_cqe_drops += 1;
                false
            }
        }
    }

    /// Evaluate the analytical load-vs-recompute crossover (and daily NVMe TBW saturation)
    /// before reading a sealed prefix block back from SSD.
    pub fn should_load_prefix_from_ssd(
        &mut self,
        kv_bytes_per_token: f64,
        active_params: f64,
        eff_flops_per_sec: f64,
        link_eff_bw_bytes_per_sec: f64,
    ) -> bool {
        let tbw_saturated = self
            .ssd_spill
            .as_ref()
            .is_some_and(|s| s.is_tbw_saturated(s.record_bytes() as u64));
        match decide_prefix_kv(
            kv_bytes_per_token,
            active_params,
            eff_flops_per_sec,
            link_eff_bw_bytes_per_sec,
            tbw_saturated,
        ) {
            PrefixKvDecision::Load => true,
            PrefixKvDecision::Recompute => {
                self.offload_stats.recompute_skips += 1;
                false
            }
        }
    }

    /// Forward a 1 Hz Linux cgroup v2 memory accounting sample to the spill store controller.
    pub fn observe_cgroup_sample(
        &mut self,
        sample: crate::ledger::CgroupMemorySample,
    ) -> Option<crate::ledger::DualPathRoutingAdvice> {
        self.ssd_spill
            .as_mut()
            .map(|store| store.observe_cgroup_sample(sample))
    }

    pub fn compaction_stats(&self) -> KvCompactionStats {
        self.compaction_stats.clone()
    }

    fn lru_for_class_mut(&mut self, class: EvictionClass) -> &mut LruIndex<PrefixKey> {
        match class {
            EvictionClass::Background => &mut self.prefix_lru_bg,
            EvictionClass::Normal => &mut self.prefix_lru_normal,
            EvictionClass::Interactive => &mut self.prefix_lru_interactive,
        }
    }

    fn remove_from_all_lrus(&mut self, key: PrefixKey) {
        self.prefix_lru_bg.remove(key);
        self.prefix_lru_normal.remove(key);
        self.prefix_lru_interactive.remove(key);
    }

    fn touch_prefix_key(&mut self, key: PrefixKey, class: EvictionClass) {
        let (effective_class, promoted) = {
            let meta = self.prefix_meta.entry(key).or_insert(PrefixBlockMeta {
                hits: 0,
                eviction_class: class,
                parent_hash: None,
            });
            if class > meta.eviction_class {
                meta.eviction_class = class;
                (class, true)
            } else {
                (meta.eviction_class, false)
            }
        };
        if promoted {
            self.remove_from_all_lrus(key);
        }
        self.lru_for_class_mut(effective_class).touch(key);
    }

    fn pop_evictable_key(&mut self) -> Option<(PrefixKey, EvictionClass)> {
        let ref_counts = &self.ref_counts;
        let prefix_map = &self.prefix_map;
        let pred = |k: &PrefixKey| {
            prefix_map
                .get(k)
                .is_some_and(|&phys| ref_counts[phys as usize] == 1)
        };
        if let Some(k) = self.prefix_lru_bg.pop_oldest_matching(|k| pred(&k)) {
            self.offload_stats.priority_evictions_background += 1;
            return Some((k, EvictionClass::Background));
        }
        if let Some(k) = self.prefix_lru_normal.pop_oldest_matching(|k| pred(&k)) {
            self.offload_stats.priority_evictions_normal += 1;
            return Some((k, EvictionClass::Normal));
        }
        if let Some(k) = self
            .prefix_lru_interactive
            .pop_oldest_matching(|k| pred(&k))
        {
            self.offload_stats.priority_evictions_interactive += 1;
            return Some((k, EvictionClass::Interactive));
        }
        None
    }

    fn evict_one_prefix_block(&mut self, dev: &Device) -> Result<Option<u32>> {
        let Some((key, _evicted_class)) = self.pop_evictable_key() else {
            return Ok(None);
        };
        let phys = self.prefix_map.remove(&key).expect("matched in prefix_map");
        self.prefix_phys_to_hash.remove(&phys);
        let meta = self.prefix_meta.remove(&key).unwrap_or(PrefixBlockMeta {
            hits: 1,
            eviction_class: EvictionClass::Normal,
            parent_hash: None,
        });
        let can_spill = self.block_states[phys as usize].can_spill_to_storage();
        self.offload_stats.prefix_evictions += 1;
        if self.ssd_spill.is_none() {
            self.recurrent_checkpoints.remove(&key);
            self.recurrent_lru.remove(key);
            self.radix_index.remove_key(key);
        } else {
            self.radix_index.mark_ram_state(key, false);
        }

        let mut spilled_ok = false;
        let d2h_fence = dev.hal_progress().advance_submitted(TRANSFER_D2H_QUEUE);
        if can_spill
            && let Some(store) = &mut self.ssd_spill
            && store.can_accept_writes()
        {
            let record_bytes = store.record_bytes();
            if store.is_tbw_saturated(record_bytes as u64) {
                store.record_tbw_suppressed();
                self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                self.retire_block_fenced(phys, d2h_fence);
                dev.hal_progress().mark_completed(d2h_fence);
                let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                return Ok(self.free_blocks.pop());
            }
            let payload_res = {
                let layouts = store.layouts().to_vec();
                let (staging_buf, host_buf) = store.staging_and_host_mut();
                read_gpu_kv_block_bytes(
                    dev,
                    &self.k_layers,
                    &self.v_layers,
                    &self.indexer_k_layers,
                    &layouts,
                    phys,
                    staging_buf,
                    host_buf,
                    record_bytes,
                )
            };
            let payload = match payload_res {
                Ok(p) => p,
                Err(e) => {
                    self.retire_block_fenced(phys, d2h_fence);
                    dev.hal_progress().mark_completed(d2h_fence);
                    let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                    return Err(e);
                }
            };
            match store.write_block_with_meta(
                key,
                payload,
                meta.hits,
                meta.eviction_class,
                meta.parent_hash,
                false,
            ) {
                Ok(true) => {
                    spilled_ok = true;
                    self.offload_stats.ssd_spills += 1;
                    self.offload_stats.ssd_bytes_written += record_bytes as u64;
                    self.radix_index.mark_ssd_state(key, true);
                }
                Ok(false) => {
                    self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                    if store.contains_key(key) {
                        self.radix_index.mark_ssd_state(key, true);
                    } else {
                        self.radix_index.remove_key(key);
                    }
                }
                Err(err) => {
                    self.retire_block_fenced(phys, d2h_fence);
                    dev.hal_progress().mark_completed(d2h_fence);
                    let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                    return Err(err);
                }
            }
            if spilled_ok
                && store.is_persistent()
                && let Some(snap) = self.recurrent_checkpoints.get(&key)
                && let Ok(blob) = serialize_recurrent_snapshot(dev, snap)
            {
                let _ = store.write_recurrent_ckpt(key, &blob);
            }
        }
        // Retire through the fence-safe queue; the synchronous D2H copy above has already completed.
        self.retire_block_fenced(phys, d2h_fence);
        dev.hal_progress().mark_completed(d2h_fence);
        let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
        Ok(self.free_blocks.pop())
    }

    pub(super) fn alloc_block(&mut self, dev: &Device) -> Result<u32> {
        let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
        if let Some(blk) = self.free_blocks.pop() {
            self.block_states[blk as usize] = KvState::Draft;
            return Ok(blk);
        }
        if let Some(blk) = self.evict_one_prefix_block(dev)? {
            self.block_states[blk as usize] = KvState::Draft;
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

    pub fn new_sequence(&self, dev: &Device) -> SequenceKv {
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
            stale_gpu_graphs: HashMap::new(),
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
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_scoped(dev, seq, all_tokens, 0, EvictionClass::Normal, false)
    }

    /// Variant permitting KV prefix matching on recurrent (DeltaNet / Qwen4) models when the caller
    /// separately snapshots and restores recurrent conv/SSM/indexer state for matched prefixes.
    pub fn prepare_for_tokens_with_recurrent(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_scoped(dev, seq, all_tokens, 0, EvictionClass::Normal, true)
    }

    /// LoRA-scoped, priority-aware prefix reuse and block allocation.
    pub fn prepare_for_tokens_scoped(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
        allow_recurrent: bool,
    ) -> Result<usize> {
        self.offload_stats.prefix_lookup_tokens = self
            .offload_stats
            .prefix_lookup_tokens
            .saturating_add(all_tokens.len() as u64);
        let bs = self.config.block_size;
        let mut reused_tokens = 0usize;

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
                let key = (lora_scope, h);
                let in_ram = self.prefix_map.contains_key(&key);
                let in_ssd = self.ssd_spill.as_ref().is_some_and(|s| s.contains_key(key));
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
                lora_scope,
                class,
                allow_recurrent,
                has_recurrent,
            )?;
            seq.token_history = all_tokens[..reused_tokens].to_vec();
        }

        if let Err(err) = self.ensure_capacity(dev, seq, all_tokens.len()) {
            self.rollback(seq, 0);
            return Err(err);
        }
        self.offload_stats.prefix_reused_tokens = self
            .offload_stats
            .prefix_reused_tokens
            .saturating_add(reused_tokens as u64);
        Ok(reused_tokens)
    }

    /// Attach already-computed prefix block hashes (used by TP/distributed worker ranks receiving
    /// `WorkerCommand::MatchPrefix` from rank 0).
    pub fn prepare_for_prefix_hashes(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        hashes: &[u64],
    ) -> Result<usize> {
        if seq.seq_len != 0 || hashes.is_empty() {
            return Ok(0);
        }
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        let reused_tokens = self.attach_candidate_prefix_blocks(
            dev,
            seq,
            hashes.to_vec(),
            0,
            EvictionClass::Normal,
            false,
            has_recurrent,
        )?;
        seq.token_history.resize(reused_tokens, 0);
        Ok(reused_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn attach_candidate_prefix_blocks(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        mut candidate_hashes: Vec<u64>,
        lora_scope: u64,
        class: EvictionClass,
        allow_recurrent: bool,
        has_recurrent: bool,
    ) -> Result<usize> {
        let old_len = seq.block_table.len();
        let bs = self.config.block_size;
        let use_internal_ckpt = has_recurrent && !allow_recurrent;
        if use_internal_ckpt {
            while let Some(&last_h) = candidate_hashes.last() {
                let key = (lora_scope, last_h);
                let in_ram_ckpt = self.recurrent_checkpoints.contains_key(&key);
                let on_disk_ckpt = self
                    .ssd_spill
                    .as_ref()
                    .is_some_and(|s| s.is_persistent() && s.has_recurrent_ckpt(key));
                if in_ram_ckpt || on_disk_ckpt {
                    break;
                }
                candidate_hashes.pop();
            }
        }

        let target_ckpt_key = if use_internal_ckpt {
            candidate_hashes.last().copied().map(|h| (lora_scope, h))
        } else {
            None
        };

        let ram_candidate_phys: HashSet<u32> = candidate_hashes
            .iter()
            .filter_map(|&h| self.prefix_map.get(&(lora_scope, h)).copied())
            .collect();
        let evictable = self
            .prefix_map
            .values()
            .filter(|&&phys| {
                self.ref_counts[phys as usize] == 1 && !ram_candidate_phys.contains(&phys)
            })
            .count();
        let max_ssd_restore = self.free_blocks.len() + evictable;

        let mut ssd_keys_to_restore: Vec<PrefixKey> = Vec::new();
        let mut seen_ssd: HashSet<PrefixKey> = HashSet::new();
        for &h in &candidate_hashes {
            let key = (lora_scope, h);
            if self.prefix_map.contains_key(&key) || seen_ssd.contains(&key) {
                continue;
            }
            if self.ssd_spill.as_ref().is_some_and(|s| s.contains_key(key)) {
                if ssd_keys_to_restore.len() >= max_ssd_restore {
                    break;
                }
                seen_ssd.insert(key);
                ssd_keys_to_restore.push(key);
            }
        }

        if !ssd_keys_to_restore.is_empty()
            && let Some(cm) = self.prefix_cost_model
        {
            let kv_bytes_per_tok = self
                .ssd_spill
                .as_ref()
                .map_or(0.0, |s| s.record_bytes() as f64 / bs.max(1) as f64);
            if !self.should_load_prefix_from_ssd(
                kv_bytes_per_tok,
                cm.active_params,
                cm.eff_flops_per_sec,
                cm.link_eff_bw_bytes_per_sec,
            ) {
                ssd_keys_to_restore.clear();
            }
        }

        let (restored_payloads, ssd_layouts, ssd_record_bytes) = if !ssd_keys_to_restore.is_empty()
            && let Some(store) = &mut self.ssd_spill
        {
            store.restore_hashes(&ssd_keys_to_restore, &mut self.offload_stats)?
        } else {
            (HashMap::new(), Vec::new(), 0usize)
        };

        // Drop any requested keys from radix SSD view if restore failed (e.g., CRC mismatch).
        for &k in &ssd_keys_to_restore {
            if !restored_payloads.contains_key(&k) {
                self.radix_index.mark_ssd_state(k, false);
            }
        }

        let expected_reused = candidate_hashes.len() * bs;
        let mut reused_tokens = 0usize;
        let mut restored_uploads: Vec<(u32, Arc<Vec<u8>>)> = Vec::new();
        let mut prev_h: Option<u64> = None;
        for h in candidate_hashes {
            let key = (lora_scope, h);
            if let Some(&phys) = self.prefix_map.get(&key) {
                self.ref_counts[phys as usize] += 1;
                if let Some(meta) = self.prefix_meta.get_mut(&key) {
                    meta.hits = meta.hits.saturating_add(1);
                }
                self.touch_prefix_key(key, class);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
                prev_h = Some(h);
            } else if let Some(payload) = restored_payloads.get(&key).cloned() {
                let Ok(phys) = self.alloc_block(dev) else {
                    break;
                };
                restored_uploads.push((phys, payload));
                // Pinned once by `prefix_map` and once by `seq`.
                self.ref_counts[phys as usize] = 2;
                self.block_states[phys as usize] = KvState::Committed {
                    epoch: self.current_epoch,
                };
                self.prefix_map.insert(key, phys);
                self.prefix_phys_to_hash.insert(phys, key);
                self.prefix_meta.insert(
                    key,
                    PrefixBlockMeta {
                        hits: self.radix_index.hits(key).saturating_add(1).max(1),
                        eviction_class: class,
                        parent_hash: prev_h,
                    },
                );
                self.touch_prefix_key(key, class);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
                prev_h = Some(h);
            } else {
                break;
            }
        }

        if !seq.prefix_hashes.is_empty() {
            let keep_ssd = self
                .ssd_spill
                .as_ref()
                .is_some_and(KvSpillBackend::is_persistent);
            self.radix_index.insert_chain(
                lora_scope,
                &seq.prefix_hashes,
                true,
                keep_ssd,
                class,
                true,
            );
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
            && let Some(ckpt_key) = target_ckpt_key
            && seq.prefix_hashes.last().copied() == Some(ckpt_key.1)
            && reused_tokens == expected_reused
        {
            if !self.recurrent_checkpoints.contains_key(&ckpt_key)
                && let Some(store) = &mut self.ssd_spill
                && let Some(blob) = store.read_recurrent_ckpt(ckpt_key)
                && let Some(snap) = deserialize_recurrent_snapshot(dev, &blob)
            {
                self.recurrent_checkpoints.insert(ckpt_key, snap);
                self.recurrent_lru.touch(ckpt_key);
            }
            if let Some(ckpt) = self.recurrent_checkpoints.get(&ckpt_key) {
                seq.restore_recurrent_states(dev, ckpt);
                self.recurrent_lru.touch(ckpt_key);
            } else {
                self.rollback(seq, 0);
                reused_tokens = 0;
            }
        } else if has_recurrent
            && let Some(ckpt_key) = target_ckpt_key
            && seq.prefix_hashes.last().copied() != Some(ckpt_key.1)
        {
            self.rollback(seq, 0);
            reused_tokens = 0;
        }
        Self::sync_gpu_table_range(dev, seq, old_len);
        seq.seq_len = reused_tokens;
        Ok(reused_tokens)
    }

    pub(super) fn sync_gpu_table_range(dev: &Device, seq: &mut SequenceKv, start_idx: usize) {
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
            let cap = total.max(256).next_power_of_two();
            let mut padded = Vec::with_capacity(cap);
            padded.extend_from_slice(&seq.block_table);
            padded.resize(cap, 0u32);
            seq.gpu_table = dev.create_u32(&padded);
            seq.clear_gpu_graphs();
        }
    }

    pub fn ensure_capacity(
        &mut self,
        dev: &Device,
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

    /// Record completed full prefix blocks for cross-request prefix reuse (base model, `Normal`).
    pub fn commit_prefix_blocks(&mut self, seq: &mut SequenceKv, tokens: &[u32]) {
        self.commit_prefix_blocks_scoped(seq, tokens, 0, EvictionClass::Normal);
    }

    /// Record completed full prefix blocks scoped to `lora_scope` with eviction protection `class`.
    pub fn commit_prefix_blocks_scoped(
        &mut self,
        seq: &mut SequenceKv,
        tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
    ) {
        let bs = self.config.block_size;
        let full_blocks = tokens.len() / bs;
        let mut h = *seq
            .prefix_hashes
            .last()
            .unwrap_or(&0xcbf2_9ce4_8422_2325u64);
        let mut prev_h = seq.prefix_hashes.last().copied();
        for b in seq.prefix_hashes.len()..full_blocks {
            if b >= seq.block_table.len() {
                break;
            }
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            let key = (lora_scope, h);
            let phys = seq.block_table[b];
            if !self.prefix_map.contains_key(&key) && !self.prefix_phys_to_hash.contains_key(&phys)
            {
                self.current_epoch = self.current_epoch.wrapping_add(1);
                self.ref_counts[phys as usize] += 1;
                self.block_states[phys as usize] = KvState::Committed {
                    epoch: self.current_epoch,
                };
                self.prefix_map.insert(key, phys);
                self.prefix_phys_to_hash.insert(phys, key);
                self.prefix_meta.insert(
                    key,
                    PrefixBlockMeta {
                        hits: 1,
                        eviction_class: class,
                        parent_hash: prev_h,
                    },
                );
            } else if let Some(meta) = self.prefix_meta.get_mut(&key) {
                meta.hits = meta.hits.saturating_add(1);
                if meta.parent_hash.is_none() {
                    meta.parent_hash = prev_h;
                }
            }
            self.touch_prefix_key(key, class);
            seq.prefix_hashes.push(h);
            prev_h = Some(h);
        }
        if !seq.prefix_hashes.is_empty() {
            self.radix_index.insert_chain(
                lora_scope,
                &seq.prefix_hashes,
                true,
                false,
                class,
                false,
            );
        }
    }

    /// Pin full KV blocks up to `tokens` and snapshot GPU recurrent states (`ssm_states` + `conv_states`)
    /// at the final block boundary (`tokens.len() % block_size == 0`) for hybrid GDN/SSM prefix reuse.
    pub fn save_recurrent_checkpoint(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        tokens: &[u32],
    ) {
        self.save_recurrent_checkpoint_scoped(dev, seq, tokens, 0, EvictionClass::Normal);
    }

    /// LoRA-scoped, priority-aware recurrent checkpoint save.
    pub fn save_recurrent_checkpoint_scoped(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
    ) {
        if self.max_recurrent_checkpoints == 0
            || tokens.is_empty()
            || !tokens.len().is_multiple_of(self.config.block_size)
        {
            return;
        }
        self.commit_prefix_blocks_scoped(seq, tokens, lora_scope, class);
        let target_blocks = tokens.len() / self.config.block_size;
        let Some(&last_h) = seq.prefix_hashes.get(target_blocks - 1) else {
            return;
        };
        let key = (lora_scope, last_h);
        if self.recurrent_checkpoints.contains_key(&key) {
            self.recurrent_lru.touch(key);
            return;
        }
        let mut snap = if self.recurrent_lru.len() >= self.max_recurrent_checkpoints
            && let Some(evict_key) = self.recurrent_lru.pop_oldest_matching(|_| true)
        {
            self.recurrent_checkpoints
                .remove(&evict_key)
                .unwrap_or_default()
        } else {
            RecurrentStateSnapshot::default()
        };
        seq.snapshot_recurrent_states(dev, &mut snap);
        self.recurrent_checkpoints.insert(key, snap);
        self.recurrent_lru.touch(key);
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
                && let Some(key) = self.prefix_phys_to_hash.remove(&tail_phys)
            {
                self.prefix_map.remove(&key);
                self.prefix_meta.remove(&key);
                self.remove_from_all_lrus(key);
                self.radix_index.mark_ram_state(key, false);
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
                    self.block_generations[blk as usize] =
                        self.block_generations[blk as usize].wrapping_add(1);
                    self.block_states[blk as usize] = self.block_states[blk as usize].invalidate();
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
