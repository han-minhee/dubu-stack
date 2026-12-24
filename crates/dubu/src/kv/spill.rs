use crate::core::{
    BlockIoEngine, BlockReadOp, DirectBlockFile, KV_BLOCK_ALIGN_BYTES, PromotionPolicy,
    SpillTierConfig, TierChannelRegistry, TieredBlockCascade, align_up,
};
use crate::hal::SequentialLbaAllocator;
use crate::kernels::{Device, GpuBuffer};
use crate::ledger::{CgroupMemorySample, DualPathRoutingAdvice, PageCacheBudgetController};
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use write_tracker::AsyncWriteTracker;

use super::types::*;
use crate::kv::*;

/// Amortized O(1) generation-stamped LRU index keyed by `K`.
pub(crate) struct LruIndex<K = u64> {
    pub(super) seq: u64,
    pub(super) gen_map: HashMap<K, u64>,
    pub(super) queue: VecDeque<(K, u64)>,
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
pub(super) struct LayerBlockLayout {
    pub(super) layer_idx: usize,
    pub(super) k_words: usize,
    pub(super) v_words: usize,
    pub(super) has_v: bool,
    pub(super) ik_words: usize,
}

pub(super) struct KvSsdSpillStore {
    pub(super) file: Arc<DirectBlockFile>,
    pub(super) engine: BlockIoEngine,
    pub(super) layouts: Vec<LayerBlockLayout>,
    pub(super) record_bytes: usize,
    pub(super) slot_bytes: usize,
    pub(super) max_slots: usize,
    pub(super) next_slot: usize,
    pub(super) free_slots: Vec<usize>,
    pub(super) slot_offsets: HashMap<usize, u64>,
    pub(super) lba_alloc: SequentialLbaAllocator,
    pub(super) page_cache_ctrl: PageCacheBudgetController,
    pub(super) daily_tbw_budget_bytes: Option<u64>,
    pub(super) daily_bytes_written: u64,
    pub(super) tbw_suppressed_spills: u64,
    pub(super) lru: LruIndex<u64>,
    pub(super) map: HashMap<u64, usize>,
    pub(super) writes: AsyncWriteTracker<u64>,
    pub(super) staging_buf: GpuBuffer,
    pub(super) host_buf: Vec<u8>,
    // Declared last so `Drop::drop` flushes writes and `file` closes before `SpillFileGuard` unlinks on Windows.
    pub(super) _guard: SpillFileGuard,
}

impl Drop for KvSsdSpillStore {
    fn drop(&mut self) {
        let _ = self.flush_writes();
    }
}

impl KvSsdSpillStore {
    pub(super) fn new(
        dev: &Device,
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

        let (layouts, total_words) =
            build_layer_layouts(config, layer_row_strides, indexer_row_strides);
        let record_bytes = total_words * 4;
        let slot_bytes = align_up(record_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let max_slots = (opts.max_bytes as usize) / slot_bytes;
        let capacity_bytes = (max_slots as u64).saturating_mul(slot_bytes as u64);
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
            slot_offsets: HashMap::new(),
            lba_alloc: SequentialLbaAllocator::new(capacity_bytes, KV_BLOCK_ALIGN_BYTES as u64),
            page_cache_ctrl: PageCacheBudgetController::default(),
            daily_tbw_budget_bytes: opts.daily_tbw_budget_bytes,
            daily_bytes_written: 0,
            tbw_suppressed_spills: 0,
            lru: LruIndex::default(),
            map: HashMap::new(),
            writes: AsyncWriteTracker::new(opts.max_inflight_writes),
            staging_buf,
            host_buf: vec![0u8; record_bytes],
            _guard: SpillFileGuard(path),
        })
    }

    pub(super) fn reap_completed_writes(&mut self) -> Result<()> {
        self.writes
            .reap_completed(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    fn wait_slot_idle(&mut self, slot: usize) -> Result<()> {
        self.writes
            .wait_slot_idle(slot, &mut self.map, &mut self.lru, &mut self.free_slots)
    }

    pub(super) fn flush_writes(&mut self) -> Result<()> {
        self.writes
            .flush(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    pub(super) fn slot_offset(&self, slot: usize) -> u64 {
        self.slot_offsets
            .get(&slot)
            .copied()
            .unwrap_or((slot * self.slot_bytes) as u64)
    }

    pub(super) fn is_tbw_saturated(&self, next_bytes: u64) -> bool {
        self.daily_tbw_budget_bytes
            .is_some_and(|budget| self.daily_bytes_written.saturating_add(next_bytes) > budget)
    }

    pub(super) fn observe_cgroup_sample(
        &mut self,
        sample: CgroupMemorySample,
    ) -> DualPathRoutingAdvice {
        self.page_cache_ctrl.ingest_sample(sample)
    }

    pub(super) fn write_block_async(&mut self, hash: u64, payload: Vec<u8>) -> Result<bool> {
        if self.max_slots == 0 || self.record_bytes == 0 {
            return Ok(false);
        }
        let payload_bytes = payload.len() as u64;
        if self.is_tbw_saturated(payload_bytes) {
            self.tbw_suppressed_spills += 1;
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
            let Some(offset) = self.lba_alloc.alloc_extent(self.slot_bytes as u64) else {
                return Ok(false);
            };
            let s = self.next_slot;
            self.next_slot += 1;
            self.slot_offsets.insert(s, offset);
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

        let offset = self.slot_offset(slot);
        let data = Arc::new(payload);
        let handle = self
            .engine
            .submit_write(&self.file, offset, Arc::clone(&data));
        self.daily_bytes_written = self.daily_bytes_written.saturating_add(payload_bytes);
        self.map.insert(hash, slot);
        self.lru.touch(hash);
        self.writes.record_write(hash, slot, data, handle);
        Ok(true)
    }

    pub(super) fn contains_hash(&self, hash: u64) -> bool {
        self.map.contains_key(&hash)
    }
}

pub(super) fn build_layer_layouts(
    config: &KvCacheConfig,
    layer_row_strides: &[usize],
    indexer_row_strides: &[usize],
) -> (Vec<LayerBlockLayout>, usize) {
    let mut layouts = Vec::with_capacity(config.n_layers);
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
    (layouts, total_words)
}

pub(super) struct KvTieredSpillStore {
    pub(super) cascade: TieredBlockCascade,
    pub(super) page_cache_ctrl: PageCacheBudgetController,
    pub(super) layouts: Vec<LayerBlockLayout>,
    pub(super) record_bytes: usize,
    pub(super) staging_buf: GpuBuffer,
    pub(super) host_buf: Vec<u8>,
}

impl Drop for KvTieredSpillStore {
    fn drop(&mut self) {
        let _ = self.cascade.flush();
    }
}

impl KvTieredSpillStore {
    pub(super) fn new(
        dev: &Device,
        config: &KvCacheConfig,
        layer_row_strides: &[usize],
        indexer_row_strides: &[usize],
        tiers: &[&SpillTierConfig],
        registry: &TierChannelRegistry,
    ) -> Result<Option<Self>> {
        let (layouts, total_words) =
            build_layer_layouts(config, layer_row_strides, indexer_row_strides);
        let record_bytes = total_words * 4;
        if record_bytes == 0 {
            return Ok(None);
        }
        let cascade = registry
            .open_cascade(
                tiers,
                record_bytes,
                "dubu-kv-tier",
                PromotionPolicy::PromoteOneLevel,
            )
            .map_err(|e| KvError::SpillIo(e.to_string()))?;
        if cascade.is_empty() {
            return Ok(None);
        }
        let staging_buf = dev.empty_u32(total_words.max(1));
        Ok(Some(Self {
            cascade,
            page_cache_ctrl: PageCacheBudgetController::default(),
            layouts,
            record_bytes,
            staging_buf,
            host_buf: vec![0u8; record_bytes],
        }))
    }
}

pub(super) type RestoredBatch = (HashMap<u64, Arc<Vec<u8>>>, Vec<LayerBlockLayout>, usize);

pub(super) enum KvSpillBackend {
    SingleSsd(Box<KvSsdSpillStore>),
    Tiered(Box<KvTieredSpillStore>),
}

impl KvSpillBackend {
    pub(super) fn layouts(&self) -> &[LayerBlockLayout] {
        match self {
            Self::SingleSsd(s) => &s.layouts,
            Self::Tiered(t) => &t.layouts,
        }
    }

    pub(super) fn record_bytes(&self) -> usize {
        match self {
            Self::SingleSsd(s) => s.record_bytes,
            Self::Tiered(t) => t.record_bytes,
        }
    }

    pub(super) fn staging_and_host_mut(&mut self) -> (&GpuBuffer, &mut Vec<u8>) {
        match self {
            Self::SingleSsd(s) => (&s.staging_buf, &mut s.host_buf),
            Self::Tiered(t) => (&t.staging_buf, &mut t.host_buf),
        }
    }

    pub(super) fn can_accept_writes(&self) -> bool {
        match self {
            Self::SingleSsd(s) => s.max_slots > 0 && s.record_bytes > 0,
            Self::Tiered(t) => !t.cascade.is_empty() && t.record_bytes > 0,
        }
    }

    pub(super) fn contains_hash(&self, hash: u64) -> bool {
        match self {
            Self::SingleSsd(s) => s.contains_hash(hash),
            Self::Tiered(t) => t.cascade.contains(hash),
        }
    }

    pub(super) fn is_tbw_saturated(&self, next_bytes: u64) -> bool {
        match self {
            Self::SingleSsd(s) => s.is_tbw_saturated(next_bytes),
            Self::Tiered(_) => false,
        }
    }

    pub(super) fn record_tbw_suppressed(&mut self) {
        if let Self::SingleSsd(s) = self {
            s.tbw_suppressed_spills += 1;
        }
    }

    pub(super) fn tbw_suppressed_spills(&self) -> u64 {
        match self {
            Self::SingleSsd(s) => s.tbw_suppressed_spills,
            Self::Tiered(t) => t
                .cascade
                .stats()
                .iter()
                .map(|s| s.tbw_suppressed_puts)
                .sum(),
        }
    }

    pub(super) fn observe_cgroup_sample(
        &mut self,
        sample: CgroupMemorySample,
    ) -> DualPathRoutingAdvice {
        match self {
            Self::SingleSsd(s) => s.observe_cgroup_sample(sample),
            Self::Tiered(t) => t.page_cache_ctrl.ingest_sample(sample),
        }
    }

    pub(super) fn flush_writes(&mut self) -> Result<()> {
        match self {
            Self::SingleSsd(s) => s.flush_writes(),
            Self::Tiered(t) => t
                .cascade
                .flush()
                .map_err(|e| KvError::SpillIo(e.to_string())),
        }
    }

    pub(super) fn write_block(&mut self, hash: u64, payload: Vec<u8>) -> Result<bool> {
        match self {
            Self::SingleSsd(s) => s.write_block_async(hash, payload),
            Self::Tiered(t) => {
                let before: u64 = t
                    .cascade
                    .stats()
                    .iter()
                    .map(|s| s.tbw_suppressed_puts)
                    .sum();
                t.cascade
                    .put(hash, Arc::new(payload))
                    .map_err(|e| KvError::SpillIo(e.to_string()))?;
                let after: u64 = t
                    .cascade
                    .stats()
                    .iter()
                    .map(|s| s.tbw_suppressed_puts)
                    .sum();
                Ok(after == before)
            }
        }
    }

    pub(super) fn restore_hashes(
        &mut self,
        hashes: &[u64],
        offload_stats: &mut KvOffloadStats,
    ) -> Result<RestoredBatch> {
        let mut restored_payloads: HashMap<u64, Arc<Vec<u8>>> = HashMap::new();
        match self {
            Self::SingleSsd(store) => {
                store.reap_completed_writes()?;
                let ssd_layouts = store.layouts.clone();
                let ssd_record_bytes = store.record_bytes;

                let mut disk_reqs: Vec<(u64, usize)> = Vec::new();
                let mut read_ops: Vec<BlockReadOp> = Vec::new();
                let mut released_slots: Vec<usize> = Vec::new();
                let mut first_err: Option<KvError> = None;

                for &h in hashes {
                    if let Some((slot, payload)) = store.writes.take_inflight_for_read(&h) {
                        store.map.remove(&h);
                        store.lru.remove(h);
                        released_slots.push(slot);
                        restored_payloads.insert(h, payload);
                        offload_stats.ssd_inflight_hits += 1;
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
                            offset: store.slot_offset(slot),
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
                Ok((restored_payloads, ssd_layouts, ssd_record_bytes))
            }
            Self::Tiered(store) => {
                let layouts = store.layouts.clone();
                let record_bytes = store.record_bytes;
                for &h in hashes {
                    if let Some((_tier_idx, payload)) = store
                        .cascade
                        .get(h)
                        .map_err(|e| KvError::SpillIo(e.to_string()))?
                    {
                        let _ = store
                            .cascade
                            .remove(h)
                            .map_err(|e| KvError::SpillIo(e.to_string()))?;
                        restored_payloads.insert(h, payload);
                    }
                }
                Ok((restored_payloads, layouts, record_bytes))
            }
        }
    }

    pub(super) fn populate_stats(&self, st: &mut KvOffloadStats) {
        match self {
            Self::SingleSsd(store) => {
                st.ssd_cached_blocks = store.map.len();
                st.ssd_direct_io_active = store.file.is_direct_io();
                st.ssd_async_writes_inflight = store.writes.active_count();
                st.tbw_suppressed_spills = store.tbw_suppressed_spills;
            }
            Self::Tiered(store) => {
                let per_tier = store.cascade.stats();
                st.ssd_cached_blocks = per_tier.iter().map(|t| t.stored_blocks).sum();
                st.ssd_direct_io_active = per_tier.iter().any(|t| t.direct_io_active);
                st.ssd_async_writes_inflight = 0;
                st.tbw_suppressed_spills = per_tier.iter().map(|t| t.tbw_suppressed_puts).sum();
                st.spill_tier_stats = per_tier;
            }
        }
    }
}
