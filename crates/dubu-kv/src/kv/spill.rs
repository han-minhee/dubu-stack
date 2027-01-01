use dubu_core::core::{
    BlockIoEngine, BlockReadOp, DirectBlockFile, KV_BLOCK_ALIGN_BYTES, PromotionPolicy,
    SpillTierConfig, TierChannelRegistry, TieredBlockCascade, align_up, pread_exact, pwrite_all,
};
use dubu_core::hal::SequentialLbaAllocator;
use dubu_core::ledger::{CgroupMemorySample, DualPathRoutingAdvice, PageCacheBudgetController};
use dubu_kernels::kernels::{Device, GpuBuffer};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use write_tracker::AsyncWriteTracker;

use super::persist::{
    KvManifest, KvManifestEntry, RecurrentCkptRef, crc32, load_manifest, manifest_path,
    recurrent_store_path, save_manifest_atomic, store_path,
};
use super::types::*;
use crate::kv::*;

/// Amortized O(1) generation-stamped LRU index keyed by `K`.
pub struct LruIndex<K = u64> {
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
    pub fn touch(&mut self, key: K) {
        self.seq = self.seq.wrapping_add(1);
        self.gen_map.insert(key, self.seq);
        self.queue.push_back((key, self.seq));
        if self.queue.len() > self.gen_map.len().saturating_mul(4).saturating_add(256) {
            let gen_map = &self.gen_map;
            self.queue.retain(|(k, g)| gen_map.get(k) == Some(g));
        }
    }

    pub fn remove(&mut self, key: K) {
        self.gen_map.remove(&key);
    }

    pub fn pop_oldest_matching<F>(&mut self, mut pred: F) -> Option<K>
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

    pub fn len(&self) -> usize {
        self.gen_map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gen_map.is_empty()
    }
}

pub struct SpillFileGuard(pub PathBuf);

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

#[inline]
pub(super) fn cascade_key((lora_scope, block_hash): PrefixKey) -> u64 {
    if lora_scope == 0 {
        block_hash
    } else {
        let mut h = lora_scope ^ 0x9e37_79b9_7f4a_7c15u64;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
        h ^ block_hash.rotate_left(17)
    }
}

fn cascade_contains_exact(
    cascade: &TieredBlockCascade,
    key_by_cascade: &HashMap<u64, PrefixKey>,
    key: PrefixKey,
) -> bool {
    let ck = cascade_key(key);
    key_by_cascade.get(&ck) == Some(&key) && cascade.contains(ck)
}

fn cascade_put_exact(
    cascade: &TieredBlockCascade,
    key_by_cascade: &mut HashMap<u64, PrefixKey>,
    key: PrefixKey,
    payload: Vec<u8>,
) -> Result<bool> {
    let ck = cascade_key(key);
    if cascade.contains(ck) && key_by_cascade.get(&ck) != Some(&key) {
        return Ok(false);
    }
    cascade
        .put(ck, Arc::new(payload))
        .map_err(|e| KvError::SpillIo(e.to_string()))?;
    if cascade.contains(ck) {
        key_by_cascade.insert(ck, key);
    } else {
        key_by_cascade.remove(&ck);
    }
    let live_blocks: usize = cascade
        .stats()
        .iter()
        .map(|s| s.stored_blocks)
        .fold(0usize, usize::saturating_add);
    if key_by_cascade.len() > live_blocks.saturating_mul(2).saturating_add(64) {
        key_by_cascade.retain(|&candidate, _| cascade.contains(candidate));
    }
    Ok(true)
}

fn cascade_take_exact(
    cascade: &TieredBlockCascade,
    key_by_cascade: &mut HashMap<u64, PrefixKey>,
    key: PrefixKey,
) -> Result<Option<Arc<Vec<u8>>>> {
    let ck = cascade_key(key);
    if key_by_cascade.get(&ck) != Some(&key) {
        return Ok(None);
    }
    let payload = cascade
        .get(ck)
        .map_err(|e| KvError::SpillIo(e.to_string()))?;
    let Some((_tier_idx, payload)) = payload else {
        key_by_cascade.remove(&ck);
        return Ok(None);
    };
    let _ = cascade
        .remove(ck)
        .map_err(|e| KvError::SpillIo(e.to_string()))?;
    key_by_cascade.remove(&ck);
    Ok(Some(payload))
}

/// Hint the OS that pages strictly inside `bytes` are cold and may be reclaimed without
/// discarding contents. Returns the number of page-aligned bytes advised.
pub fn advise_host_bytes_cold(bytes: &[u8]) -> u64 {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        if bytes.is_empty() {
            return 0;
        }
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return 0;
        }
        let page = page_size as usize;
        let base = bytes.as_ptr() as usize;
        let end = match base.checked_add(bytes.len()) {
            Some(e) => e,
            None => return 0,
        };
        let start_aligned = align_up(base, page);
        let end_aligned = end & !(page - 1);
        if end_aligned <= start_aligned {
            return 0;
        }
        let len = end_aligned - start_aligned;
        #[cfg(target_os = "linux")]
        let advice = libc::MADV_COLD;
        #[cfg(target_os = "macos")]
        let advice = libc::MADV_FREE_REUSABLE;
        let rc = unsafe { libc::madvise(start_aligned as *mut libc::c_void, len, advice) };
        if rc == 0 { len as u64 } else { 0 }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = bytes;
        0
    }
}

/// Metadata reconstructed from a persisted manifest to rebuild `RadixPrefixIndex` chains.
#[derive(Debug, Clone)]
pub(super) struct PersistedKeyMeta {
    pub(super) lora_scope: u64,
    pub(super) block_hash: u64,
    pub(super) parent_hash: Option<u64>,
    pub(super) eviction_class: EvictionClass,
    pub(super) hits: u32,
}

pub(super) struct KvSsdSpillStore {
    pub(super) file: Option<Arc<DirectBlockFile>>,
    pub(super) engine: Option<BlockIoEngine>,
    pub(super) persist_file: Option<Arc<File>>,
    pub(super) recurrent_file: Option<Arc<File>>,
    pub(super) persist_dir: Option<PathBuf>,
    pub(super) persist_opts: Option<KvPersistOptions>,
    pub(super) manifest: Option<KvManifest>,
    pub(super) persist_entries: HashMap<PrefixKey, KvManifestEntry>,
    pub(super) persist_stats: KvPersistStats,
    pub(super) persist_next_offset: u64,
    pub(super) recurrent_next_offset: u64,
    pub(super) manifest_dirty: bool,
    pub(super) max_bytes: u64,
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
    pub(super) lru: LruIndex<PrefixKey>,
    pub(super) map: HashMap<PrefixKey, usize>,
    pub(super) writes: AsyncWriteTracker<PrefixKey>,
    pub(super) staging_buf: GpuBuffer,
    pub(super) host_buf: Vec<u8>,
    // Declared last so `Drop::drop` flushes writes and `file` closes before `SpillFileGuard` unlinks on Windows.
    pub(super) _guard: Option<SpillFileGuard>,
}

impl Drop for KvSsdSpillStore {
    fn drop(&mut self) {
        let _ = self.flush_writes();
    }
}

fn drop_persisted_entry(store: &mut KvSsdSpillStore, key: PrefixKey) {
    if let Some(slot) = store.map.remove(&key) {
        store.lru.remove(key);
        store.free_slots.push(slot);
    }
    store.persist_entries.remove(&key);
    store.persist_stats.rejected_corrupt += 1;
    store.manifest_dirty = true;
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
        let (layouts, total_words) =
            build_layer_layouts(config, layer_row_strides, indexer_row_strides);
        let record_bytes = total_words * 4;
        let slot_bytes = align_up(record_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let max_slots = (opts.max_bytes as usize) / slot_bytes;
        let capacity_bytes = (max_slots as u64).saturating_mul(slot_bytes as u64);
        let staging_buf = dev.empty_u32(total_words.max(1));

        if let Some(ref persist_opts) = opts.persist {
            let dir = &persist_opts.dir;
            std::fs::create_dir_all(dir).map_err(|e| {
                KvError::SpillIo(format!("create persist dir {}: {e}", dir.display()))
            })?;
            let sp = store_path(dir);
            let rp = recurrent_store_path(dir);
            let store_file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&sp)
                .map_err(|e| {
                    KvError::SpillIo(format!("open persist store {}: {e}", sp.display()))
                })?;
            let rec_file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&rp)
                .map_err(|e| {
                    KvError::SpillIo(format!("open recurrent store {}: {e}", rp.display()))
                })?;
            let store_len = store_file
                .metadata()
                .map_err(|e| KvError::SpillIo(format!("stat persist store {}: {e}", sp.display())))?
                .len();
            let rec_len = rec_file
                .metadata()
                .map_err(|e| {
                    KvError::SpillIo(format!("stat recurrent store {}: {e}", rp.display()))
                })?
                .len();
            let loaded = load_manifest(
                dir,
                &persist_opts.model_fingerprint,
                config,
                record_bytes,
                slot_bytes,
                store_len,
                rec_len,
            );
            if loaded.fingerprint_mismatch {
                store_file.set_len(0).map_err(|e| {
                    KvError::SpillIo(format!("truncate persist store {}: {e}", sp.display()))
                })?;
                rec_file.set_len(0).map_err(|e| {
                    KvError::SpillIo(format!("truncate recurrent store {}: {e}", rp.display()))
                })?;
            }

            let mut map = HashMap::new();
            let mut lru = LruIndex::default();
            let mut slot_offsets = HashMap::new();
            let mut persist_entries = HashMap::new();
            let mut next_slot = 0usize;
            let mut persist_next_offset = loaded.manifest.next_offset;
            let mut recurrent_next_offset = 0u64;
            let mut rec_ckpt_count = 0u64;

            for entry in loaded.manifest.entries.iter().cloned() {
                let key = (entry.lora_scope, entry.block_hash);
                let slot = next_slot;
                next_slot += 1;
                slot_offsets.insert(slot, entry.offset);
                let entry_end = entry.offset.saturating_add(slot_bytes as u64);
                if entry_end > persist_next_offset {
                    persist_next_offset = entry_end;
                }
                if let Some(rc) = entry.recurrent_ckpt {
                    let rc_end = rc.offset.saturating_add(rc.len as u64);
                    if rc_end > recurrent_next_offset {
                        recurrent_next_offset = rc_end;
                    }
                    rec_ckpt_count += 1;
                }
                map.insert(key, slot);
                lru.touch(key);
                persist_entries.insert(key, entry);
            }
            let daily_bytes_written = loaded.manifest.daily_bytes_written;
            let loaded_count = persist_entries.len() as u64;
            let mpath = manifest_path(dir);
            let persist_stats = KvPersistStats {
                enabled: true,
                persisted_blocks: loaded_count,
                loaded_blocks: loaded_count,
                skipped_low_hits: 0,
                rejected_corrupt: loaded.rejected_corrupt,
                manifest_saves: 0,
                recurrent_ckpts_persisted: rec_ckpt_count,
                tbw_suppressed: 0,
                fingerprint_mismatch: loaded.fingerprint_mismatch,
                manifest_path: Some(mpath),
            };
            let manifest_dirty = loaded.rejected_corrupt > 0;
            return Ok(Self {
                file: None,
                engine: None,
                persist_file: Some(Arc::new(store_file)),
                recurrent_file: Some(Arc::new(rec_file)),
                persist_dir: Some(dir.clone()),
                persist_opts: Some(persist_opts.clone()),
                manifest: Some(loaded.manifest),
                persist_entries,
                persist_stats,
                persist_next_offset,
                recurrent_next_offset,
                manifest_dirty,
                max_bytes: capacity_bytes,
                layouts,
                record_bytes,
                slot_bytes,
                max_slots,
                next_slot,
                free_slots: Vec::new(),
                slot_offsets,
                lba_alloc: SequentialLbaAllocator::new(capacity_bytes, KV_BLOCK_ALIGN_BYTES as u64),
                page_cache_ctrl: PageCacheBudgetController::default(),
                daily_tbw_budget_bytes: opts.daily_tbw_budget_bytes,
                daily_bytes_written,
                tbw_suppressed_spills: 0,
                lru,
                map,
                writes: AsyncWriteTracker::new(opts.max_inflight_writes),
                staging_buf,
                host_buf: vec![0u8; record_bytes],
                _guard: None,
            });
        }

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

        Ok(Self {
            file: Some(file),
            engine: Some(engine),
            persist_file: None,
            recurrent_file: None,
            persist_dir: None,
            persist_opts: None,
            manifest: None,
            persist_entries: HashMap::new(),
            persist_stats: KvPersistStats::default(),
            persist_next_offset: 0,
            recurrent_next_offset: 0,
            manifest_dirty: false,
            max_bytes: capacity_bytes,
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
            _guard: Some(SpillFileGuard(path)),
        })
    }

    pub(super) fn is_persistent(&self) -> bool {
        self.persist_opts.is_some()
    }

    pub(super) fn known_persisted_keys(&self) -> Vec<PersistedKeyMeta> {
        self.persist_entries
            .values()
            .map(|e| PersistedKeyMeta {
                lora_scope: e.lora_scope,
                block_hash: e.block_hash,
                parent_hash: e.parent_hash,
                eviction_class: e.eviction_class,
                hits: e.hits,
            })
            .collect()
    }

    pub(super) fn reap_completed_writes(&mut self) -> Result<()> {
        if self.is_persistent() {
            return Ok(());
        }
        self.writes
            .reap_completed(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    fn wait_slot_idle(&mut self, slot: usize) -> Result<()> {
        if self.is_persistent() {
            return Ok(());
        }
        self.writes
            .wait_slot_idle(slot, &mut self.map, &mut self.lru, &mut self.free_slots)
    }

    pub(super) fn flush_writes(&mut self) -> Result<()> {
        if self.is_persistent() {
            if let Some(ref f) = self.persist_file {
                f.sync_data()
                    .map_err(|e| KvError::SpillIo(format!("sync KV store: {e}")))?;
            }
            if let Some(ref rf) = self.recurrent_file {
                rf.sync_data()
                    .map_err(|e| KvError::SpillIo(format!("sync recurrent store: {e}")))?;
            }
            if self.manifest_dirty {
                self.save_manifest()?;
            }
            return Ok(());
        }
        self.writes
            .flush(&mut self.map, &mut self.lru, &mut self.free_slots)
    }

    pub(super) fn save_manifest(&mut self) -> Result<()> {
        let (Some(dir), Some(manifest)) = (self.persist_dir.as_ref(), self.manifest.as_mut())
        else {
            return Ok(());
        };
        if let Some(ref f) = self.persist_file {
            f.sync_data()
                .map_err(|e| KvError::SpillIo(format!("sync KV store: {e}")))?;
        }
        if let Some(ref rf) = self.recurrent_file {
            rf.sync_data()
                .map_err(|e| KvError::SpillIo(format!("sync recurrent store: {e}")))?;
        }
        manifest.next_offset = self.persist_next_offset;
        manifest.daily_bytes_written = self.daily_bytes_written;
        manifest.entries = self.persist_entries.values().cloned().collect();
        manifest
            .entries
            .sort_by_key(|e| (e.lora_scope, e.block_hash));
        save_manifest_atomic(dir, manifest)?;
        self.persist_stats.persisted_blocks = manifest.entries.len() as u64;
        self.persist_stats.manifest_saves += 1;
        self.manifest_dirty = false;
        Ok(())
    }

    pub(super) fn slot_offset(&self, slot: usize) -> u64 {
        self.slot_offsets
            .get(&slot)
            .copied()
            .unwrap_or((slot as u64).saturating_mul(self.slot_bytes as u64))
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

    pub(super) fn write_block_with_meta(
        &mut self,
        key: PrefixKey,
        payload: Vec<u8>,
        hits: u32,
        eviction_class: EvictionClass,
        parent_hash: Option<u64>,
        force_persist: bool,
    ) -> Result<bool> {
        if self.max_slots == 0 || self.record_bytes == 0 {
            return Ok(false);
        }
        validate_write_payload_len(self.record_bytes, payload.len())?;
        if self.is_persistent() {
            return self.write_block_persistent(
                key,
                payload,
                hits,
                eviction_class,
                parent_hash,
                force_persist,
            );
        }
        self.write_block_ephemeral(key, payload)
    }

    fn write_block_persistent(
        &mut self,
        key: PrefixKey,
        payload: Vec<u8>,
        hits: u32,
        eviction_class: EvictionClass,
        parent_hash: Option<u64>,
        force_persist: bool,
    ) -> Result<bool> {
        let min_hits = self
            .persist_opts
            .as_ref()
            .map_or(1, |p| p.min_hits_to_persist);
        if !force_persist && hits < min_hits {
            self.persist_stats.skipped_low_hits += 1;
            return Ok(false);
        }
        let payload_len = payload.len();
        if payload_len != self.record_bytes {
            return Err(KvError::SpillIo(format!(
                "KV persist record size mismatch: got {payload_len}, expected {}",
                self.record_bytes
            )));
        }
        let checksum = crc32(&payload);
        if let Some(existing) = self.persist_entries.get_mut(&key)
            && existing.crc32 == checksum
            && existing.len == payload_len as u32
        {
            if hits > existing.hits {
                existing.hits = hits;
                self.manifest_dirty = true;
            }
            if eviction_class > existing.eviction_class {
                existing.eviction_class = eviction_class;
                self.manifest_dirty = true;
            }
            if existing.parent_hash.is_none() && parent_hash.is_some() {
                existing.parent_hash = parent_hash;
                self.manifest_dirty = true;
            }
            self.lru.touch(key);
            return Ok(false);
        }

        let payload_bytes = payload_len as u64;
        if self.is_tbw_saturated(payload_bytes) {
            self.tbw_suppressed_spills += 1;
            self.persist_stats.tbw_suppressed += 1;
            return Ok(false);
        }

        let slot = if let Some(&existing_slot) = self.map.get(&key) {
            existing_slot
        } else if let Some(s) = self.free_slots.pop() {
            s
        } else if self
            .persist_next_offset
            .saturating_add(self.slot_bytes as u64)
            <= self.max_bytes
        {
            let s = self.next_slot;
            self.next_slot += 1;
            let off = self.persist_next_offset;
            self.persist_next_offset = off.saturating_add(self.slot_bytes as u64);
            self.slot_offsets.insert(s, off);
            s
        } else {
            let map = &self.map;
            let Some(old_key) = self.lru.pop_oldest_matching(|k| map.contains_key(&k)) else {
                return Ok(false);
            };
            let s = self.map.remove(&old_key).expect("matched in map");
            self.persist_entries.remove(&old_key);
            s
        };

        let offset = self.slot_offset(slot);
        let Some(ref store_file) = self.persist_file else {
            return Err(KvError::SpillIo("persistent store file missing".into()));
        };
        pwrite_all(store_file, offset, &payload)
            .map_err(|e| KvError::SpillIo(format!("persist KV block write: {e}")))?;

        let prev_ckpt = self
            .persist_entries
            .get(&key)
            .and_then(|e| e.recurrent_ckpt);
        self.daily_bytes_written = self.daily_bytes_written.saturating_add(payload_bytes);
        self.map.insert(key, slot);
        self.lru.touch(key);
        self.persist_entries.insert(
            key,
            KvManifestEntry {
                lora_scope: key.0,
                block_hash: key.1,
                offset,
                len: payload_len as u32,
                crc32: checksum,
                hits: hits.max(1),
                eviction_class,
                parent_hash,
                recurrent_ckpt: prev_ckpt,
            },
        );
        self.persist_stats.persisted_blocks = self.persist_entries.len() as u64;
        self.manifest_dirty = true;
        Ok(true)
    }

    fn write_block_ephemeral(&mut self, key: PrefixKey, payload: Vec<u8>) -> Result<bool> {
        let payload_bytes = payload.len() as u64;
        if self.is_tbw_saturated(payload_bytes) {
            self.tbw_suppressed_spills += 1;
            return Ok(false);
        }
        self.writes
            .ensure_capacity(&mut self.map, &mut self.lru, &mut self.free_slots)?;

        let slot = if let Some(&existing_slot) = self.map.get(&key) {
            self.writes.cancel_key_and_wait(&key);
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
            let Some(old_key) = self.lru.pop_oldest_matching(|k| map.contains_key(&k)) else {
                return Ok(false);
            };
            let s = self.map.remove(&old_key).expect("matched in map");
            self.writes.cancel_key_and_wait(&old_key);
            self.wait_slot_idle(s)?;
            s
        };

        let offset = self.slot_offset(slot);
        let data = Arc::new(payload);
        let (Some(engine), Some(file)) = (self.engine.as_ref(), self.file.as_ref()) else {
            return Err(KvError::SpillIo("ephemeral spill backend missing".into()));
        };
        let handle = engine.submit_write(file, offset, Arc::clone(&data));
        self.daily_bytes_written = self.daily_bytes_written.saturating_add(payload_bytes);
        self.map.insert(key, slot);
        self.lru.touch(key);
        self.writes.record_write(key, slot, data, handle);
        Ok(true)
    }

    pub(super) fn write_recurrent_ckpt(&mut self, key: PrefixKey, blob: &[u8]) -> Result<bool> {
        let Some(ref rec_file) = self.recurrent_file else {
            return Ok(false);
        };
        if !self.persist_entries.contains_key(&key) {
            return Ok(false);
        }
        let len_u32 = u32::try_from(blob.len())
            .map_err(|_| KvError::SpillIo("recurrent snapshot exceeds u32 length".into()))?;
        let checksum = crc32(blob);
        let existing = self
            .persist_entries
            .get(&key)
            .and_then(|e| e.recurrent_ckpt);
        if let Some(existing) = existing
            && existing.crc32 == checksum
            && existing.len == len_u32
        {
            return Ok(false);
        }
        let bytes = blob.len() as u64;
        if self.is_tbw_saturated(bytes) {
            self.tbw_suppressed_spills += 1;
            self.persist_stats.tbw_suppressed += 1;
            return Ok(false);
        }
        let offset = self.recurrent_next_offset;
        let next_offset = offset
            .checked_add(bytes)
            .ok_or_else(|| KvError::SpillIo("recurrent snapshot offset overflow".into()))?;
        pwrite_all(rec_file, offset, blob)
            .map_err(|e| KvError::SpillIo(format!("persist recurrent snapshot: {e}")))?;
        self.recurrent_next_offset = next_offset;
        self.daily_bytes_written = self.daily_bytes_written.saturating_add(bytes);
        if let Some(entry) = self.persist_entries.get_mut(&key) {
            let was_none = entry.recurrent_ckpt.is_none();
            entry.recurrent_ckpt = Some(RecurrentCkptRef {
                offset,
                len: len_u32,
                crc32: checksum,
            });
            if was_none {
                self.persist_stats.recurrent_ckpts_persisted += 1;
            }
            self.manifest_dirty = true;
        }
        Ok(true)
    }

    pub(super) fn read_recurrent_ckpt(&mut self, key: PrefixKey) -> Option<Vec<u8>> {
        let rec_file = self.recurrent_file.as_ref()?;
        let ckpt = self.persist_entries.get(&key)?.recurrent_ckpt?;
        let mut buf = vec![0u8; ckpt.len as usize];
        if pread_exact(rec_file, ckpt.offset, &mut buf).is_err() || crc32(&buf) != ckpt.crc32 {
            self.persist_stats.rejected_corrupt += 1;
            if let Some(entry) = self.persist_entries.get_mut(&key) {
                entry.recurrent_ckpt = None;
                self.manifest_dirty = true;
            }
            return None;
        }
        Some(buf)
    }

    pub(super) fn contains_key(&self, key: PrefixKey) -> bool {
        self.map.contains_key(&key)
    }

    pub(super) fn has_recurrent_ckpt(&self, key: PrefixKey) -> bool {
        self.persist_entries
            .get(&key)
            .is_some_and(|e| e.recurrent_ckpt.is_some())
    }

    pub(super) fn persist_stats(&self) -> KvPersistStats {
        let mut st = self.persist_stats.clone();
        if st.enabled {
            st.persisted_blocks = self.persist_entries.len() as u64;
        }
        st
    }

    pub(super) fn advise_host_buf_cold(&self) -> u64 {
        advise_host_bytes_cold(&self.host_buf)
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
    pub(super) key_by_cascade: HashMap<u64, PrefixKey>,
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
            key_by_cascade: HashMap::new(),
            page_cache_ctrl: PageCacheBudgetController::default(),
            layouts,
            record_bytes,
            staging_buf,
            host_buf: vec![0u8; record_bytes],
        }))
    }
}

pub(super) type RestoredBatch = (
    HashMap<PrefixKey, Arc<Vec<u8>>>,
    Vec<LayerBlockLayout>,
    usize,
);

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

    pub(super) fn is_persistent(&self) -> bool {
        match self {
            Self::SingleSsd(s) => s.is_persistent(),
            Self::Tiered(_) => false,
        }
    }

    pub(super) fn known_persisted_keys(&self) -> Vec<PersistedKeyMeta> {
        match self {
            Self::SingleSsd(s) => s.known_persisted_keys(),
            Self::Tiered(_) => Vec::new(),
        }
    }

    pub(super) fn can_accept_writes(&self) -> bool {
        match self {
            Self::SingleSsd(s) => s.max_slots > 0 && s.record_bytes > 0,
            Self::Tiered(t) => !t.cascade.is_empty() && t.record_bytes > 0,
        }
    }

    pub(super) fn contains_key(&self, key: PrefixKey) -> bool {
        match self {
            Self::SingleSsd(s) => s.contains_key(key),
            Self::Tiered(t) => cascade_contains_exact(&t.cascade, &t.key_by_cascade, key),
        }
    }

    pub(super) fn has_recurrent_ckpt(&self, key: PrefixKey) -> bool {
        match self {
            Self::SingleSsd(s) => s.has_recurrent_ckpt(key),
            Self::Tiered(_) => false,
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
            if s.is_persistent() {
                s.persist_stats.tbw_suppressed += 1;
            }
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

    pub(super) fn save_manifest(&mut self) -> Result<()> {
        match self {
            Self::SingleSsd(s) => s.save_manifest(),
            Self::Tiered(_) => Ok(()),
        }
    }

    pub(super) fn write_block_with_meta(
        &mut self,
        key: PrefixKey,
        payload: Vec<u8>,
        hits: u32,
        eviction_class: EvictionClass,
        parent_hash: Option<u64>,
        force_persist: bool,
    ) -> Result<bool> {
        match self {
            Self::SingleSsd(s) => s.write_block_with_meta(
                key,
                payload,
                hits,
                eviction_class,
                parent_hash,
                force_persist,
            ),
            Self::Tiered(t) => {
                let before: u64 = t
                    .cascade
                    .stats()
                    .iter()
                    .map(|s| s.tbw_suppressed_puts)
                    .sum();
                let accepted = cascade_put_exact(&t.cascade, &mut t.key_by_cascade, key, payload)?;
                let after: u64 = t
                    .cascade
                    .stats()
                    .iter()
                    .map(|s| s.tbw_suppressed_puts)
                    .sum();
                Ok(accepted && after == before)
            }
        }
    }

    pub(super) fn write_recurrent_ckpt(&mut self, key: PrefixKey, blob: &[u8]) -> Result<bool> {
        match self {
            Self::SingleSsd(s) => s.write_recurrent_ckpt(key, blob),
            Self::Tiered(_) => Ok(false),
        }
    }

    pub(super) fn read_recurrent_ckpt(&mut self, key: PrefixKey) -> Option<Vec<u8>> {
        match self {
            Self::SingleSsd(s) => s.read_recurrent_ckpt(key),
            Self::Tiered(_) => None,
        }
    }

    pub(super) fn restore_hashes(
        &mut self,
        keys: &[PrefixKey],
        offload_stats: &mut KvOffloadStats,
    ) -> Result<RestoredBatch> {
        let mut restored_payloads: HashMap<PrefixKey, Arc<Vec<u8>>> = HashMap::new();
        match self {
            Self::SingleSsd(store) if store.is_persistent() => {
                let layouts = store.layouts.clone();
                let record_bytes = store.record_bytes;
                let Some(store_file) = store.persist_file.clone() else {
                    return Ok((restored_payloads, layouts, record_bytes));
                };
                for &k in keys {
                    let Some(entry) = store.persist_entries.get(&k).cloned() else {
                        continue;
                    };
                    let mut buf = vec![0u8; record_bytes];
                    if let Err(e) = pread_exact(&store_file, entry.offset, &mut buf) {
                        tracing::warn!(
                            lora_scope = k.0,
                            block_hash = k.1,
                            error = %e,
                            "failed reading persisted KV block; dropping entry"
                        );
                        drop_persisted_entry(store, k);
                        continue;
                    }
                    if crc32(&buf) != entry.crc32 {
                        tracing::warn!(
                            lora_scope = k.0,
                            block_hash = k.1,
                            "CRC32 mismatch on persisted KV block; dropping corrupt entry"
                        );
                        drop_persisted_entry(store, k);
                        continue;
                    }
                    store.lru.touch(k);
                    restored_payloads.insert(k, Arc::new(buf));
                }
                store.persist_stats.persisted_blocks = store.persist_entries.len() as u64;
                Ok((restored_payloads, layouts, record_bytes))
            }
            Self::SingleSsd(store) => {
                store.reap_completed_writes()?;
                let ssd_layouts = store.layouts.clone();
                let ssd_record_bytes = store.record_bytes;

                let mut disk_reqs: Vec<(PrefixKey, usize)> = Vec::new();
                let mut read_ops: Vec<BlockReadOp> = Vec::new();
                let mut released_slots: Vec<usize> = Vec::new();
                let mut first_err: Option<KvError> = None;

                for &k in keys {
                    if let Some((slot, payload)) = store.writes.take_inflight_for_read(&k) {
                        store.map.remove(&k);
                        store.lru.remove(k);
                        released_slots.push(slot);
                        restored_payloads.insert(k, payload);
                        offload_stats.ssd_inflight_hits += 1;
                    } else if let Some(slot) = store.map.remove(&k) {
                        store.lru.remove(k);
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
                        disk_reqs.push((k, slot));
                    }
                }

                if !read_ops.is_empty()
                    && let (Some(engine), Some(file)) = (store.engine.as_ref(), store.file.as_ref())
                {
                    let batch = engine.submit_reads(file, &read_ops);
                    let results = batch.finish();
                    for ((k, _slot), res) in disk_reqs.into_iter().zip(results) {
                        match res {
                            Ok(bytes) => {
                                restored_payloads.insert(k, Arc::new(bytes));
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
                for &k in keys {
                    if let Some(payload) =
                        cascade_take_exact(&store.cascade, &mut store.key_by_cascade, k)?
                    {
                        restored_payloads.insert(k, payload);
                    }
                }
                Ok((restored_payloads, layouts, record_bytes))
            }
        }
    }

    pub(super) fn persist_stats(&self) -> KvPersistStats {
        match self {
            Self::SingleSsd(s) => s.persist_stats(),
            Self::Tiered(_) => KvPersistStats::default(),
        }
    }

    pub(super) fn advise_host_buf_cold(&self) -> u64 {
        match self {
            Self::SingleSsd(s) => s.advise_host_buf_cold(),
            Self::Tiered(t) => advise_host_bytes_cold(&t.host_buf),
        }
    }

    pub(super) fn rehydrate_staging(&mut self, dev: &Device) {
        let total_words = (self.record_bytes() / 4).max(1);
        match self {
            Self::SingleSsd(s) => {
                if s.staging_buf.len < total_words {
                    s.staging_buf = dev.empty_u32(total_words);
                }
            }
            Self::Tiered(t) => {
                if t.staging_buf.len < total_words {
                    t.staging_buf = dev.empty_u32(total_words);
                }
            }
        }
    }

    pub(super) fn release_staging_for_sleep(&mut self, dev: &Device) {
        match self {
            Self::SingleSsd(s) => {
                s.staging_buf = dev.empty_u32(1);
            }
            Self::Tiered(t) => {
                t.staging_buf = dev.empty_u32(1);
            }
        }
    }

    pub(super) fn populate_stats(&self, st: &mut KvOffloadStats) {
        match self {
            Self::SingleSsd(store) => {
                st.ssd_cached_blocks = store.map.len();
                st.ssd_direct_io_active = store.file.as_ref().is_some_and(|f| f.is_direct_io());
                st.ssd_async_writes_inflight = if store.is_persistent() {
                    0
                } else {
                    store.writes.active_count()
                };
                st.tbw_suppressed_spills = store.tbw_suppressed_spills;
                if store.is_persistent() {
                    st.persist_stats = Some(store.persist_stats());
                }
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

fn validate_write_payload_len(record_bytes: usize, payload_len: usize) -> Result<()> {
    if payload_len != record_bytes {
        return Err(KvError::SpillIo(format!(
            "KV write payload len {payload_len} != record_bytes {record_bytes}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_payload_size_must_match_record_bytes() {
        for bad in [63usize, 65] {
            let err = validate_write_payload_len(64, bad).unwrap_err();
            assert!(
                matches!(err, KvError::SpillIo(_)),
                "len={bad} should be rejected with SpillIo, got {err:?}"
            );
        }
        assert!(validate_write_payload_len(64, 64).is_ok());
    }

    fn collide_block_hash_for_scope_one(target_block_hash: u64) -> u64 {
        // cascade_key((0, h)) == h; invert cascade_key((1, h2)) == target.
        let scope_mix = (1u64 ^ 0x9e37_79b9_7f4a_7c15u64).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
        (target_block_hash ^ scope_mix).rotate_right(17)
    }

    #[test]
    fn tiered_cascade_collision_is_scope_safe() {
        let tier = SpillTierConfig {
            id: "ram".to_owned(),
            kind: dubu_core::core::SpillTierKind::SlowRam,
            access: Some(dubu_core::core::SpillAccessPath::BufferedFileIo),
            capacity_gib: Some(1.0 / 1024.0),
            bandwidth_gbs: None,
            latency_us: None,
            path: None,
            cache_mb: None,
            io_threads: None,
            direct_io: None,
            daily_tbw_budget_gb: None,
            enabled: Some(true),
        };
        let cascade = TieredBlockCascade::new(
            vec![Box::new(dubu_core::core::RamLruChannel::new(
                &tier,
                1 << 20,
            ))],
            PromotionPolicy::None,
        );

        let k1: PrefixKey = (0, 0x1234_5678_9abc_def0);
        let k2: PrefixKey = (1, collide_block_hash_for_scope_one(k1.1));
        assert_ne!(k1, k2);
        assert_eq!(cascade_key(k1), cascade_key(k2));

        let mut key_by_cascade = HashMap::new();
        let p1 = vec![0xA1u8; 64];
        let p2 = vec![0xB2u8; 64];

        assert!(cascade_put_exact(&cascade, &mut key_by_cascade, k1, p1.clone()).unwrap());
        assert!(cascade_contains_exact(&cascade, &key_by_cascade, k1));
        assert!(!cascade_contains_exact(&cascade, &key_by_cascade, k2));

        // Colliding scope cannot overwrite or alias the existing owner.
        assert!(!cascade_put_exact(&cascade, &mut key_by_cascade, k2, p2.clone()).unwrap());
        assert!(
            cascade_take_exact(&cascade, &mut key_by_cascade, k2)
                .unwrap()
                .is_none()
        );
        assert!(cascade_contains_exact(&cascade, &key_by_cascade, k1));

        let restored_k1 = cascade_take_exact(&cascade, &mut key_by_cascade, k1)
            .unwrap()
            .expect("owner payload must remain intact");
        assert_eq!(*restored_k1, p1);
        assert!(!cascade.contains(cascade_key(k1)));
        assert!(!cascade_contains_exact(&cascade, &key_by_cascade, k1));

        // Once the owner is removed, the freed cascade slot can be reused safely.
        assert!(cascade_put_exact(&cascade, &mut key_by_cascade, k2, p2.clone()).unwrap());
        assert!(cascade_contains_exact(&cascade, &key_by_cascade, k2));
        assert!(!cascade_contains_exact(&cascade, &key_by_cascade, k1));
        let restored_k2 = cascade_take_exact(&cascade, &mut key_by_cascade, k2)
            .unwrap()
            .expect("reused slot must leak only its own scope");
        assert_eq!(*restored_k2, p2);
    }
}
