use dubu_core::{BlockIoEngine, DirectBlockFile, KV_BLOCK_ALIGN_BYTES, align_up};
use dubu_hal::SequentialLbaAllocator;
use dubu_kernels::{Device, GpuBuffer};
use dubu_ledger::{CgroupMemorySample, DualPathRoutingAdvice, PageCacheBudgetController};
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use write_tracker::AsyncWriteTracker;

use super::types::*;
use crate::*;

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
