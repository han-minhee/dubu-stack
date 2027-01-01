use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use dubu_core::core::{
    BlockIoEngine, BlockReadBatch, BlockReadOp, DirectBlockFile, KV_BLOCK_ALIGN_BYTES,
    SsdOffloadConfig, align_up,
};
use dubu_kernels::kernels::{Device, GpuBuffer, sampling};
use serde::{Deserialize, Serialize};

use crate::kv::write_tracker::AsyncWriteTracker;
use crate::kv::{KvError, LruIndex, PagedKvCache, Result, SPILL_FILE_SEQ, SpillFileGuard};

/// Logical `(layer_idx, block_id)` key for per-layer sparse KV SSD tiering.
pub type SparseBlockKey = (usize, u64);

/// Configuration for `SparseKvSsdStore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SparseKvSsdConfig {
    pub max_ssd_bytes: u64,
    pub hot_cache_blocks: usize,
    pub io_threads: usize,
    pub use_direct_io: bool,
    pub max_inflight_writes: usize,
}

impl Default for SparseKvSsdConfig {
    fn default() -> Self {
        Self {
            max_ssd_bytes: 4 * 1024 * 1024 * 1024,
            hot_cache_blocks: 256,
            io_threads: 4,
            use_direct_io: true,
            max_inflight_writes: 16,
        }
    }
}

impl SparseKvSsdConfig {
    pub fn from_offload_config(cfg: &SsdOffloadConfig, hot_cache_blocks: usize) -> Self {
        Self {
            max_ssd_bytes: cfg.kv_spill_max_bytes,
            hot_cache_blocks,
            io_threads: cfg.effective_io_threads(),
            use_direct_io: cfg.use_direct_io,
            max_inflight_writes: 16,
        }
    }
}

/// Telemetry for per-layer 4 KiB-aligned sparse KV SSD tiering and hot RAM caching.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SparseKvSsdStats {
    pub hot_cache_hits: u64,
    pub inflight_hits: u64,
    pub ssd_reads: u64,
    pub ssd_writes: u64,
    pub ssd_bytes_read: u64,
    pub ssd_bytes_written: u64,
    pub ssd_cached_blocks: usize,
    pub hot_cached_blocks: usize,
    pub inflight_writes: usize,
    pub direct_io_active: bool,
}

/// Request to stage a `(layer_idx, block_id)` KV block into GPU slot `dst_phys_block`.
#[derive(Debug, Clone, Copy)]
pub struct SparseLayerReadReq {
    pub layer_idx: usize,
    pub block_id: u64,
    pub dst_phys_block: u32,
}

/// Summary returned by `SparseKvSsdStore::finish_layer_reads`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SparseReadSummary {
    pub total_reqs: usize,
    pub hot_hits: usize,
    pub inflight_hits: usize,
    pub ssd_fetches: usize,
    pub missing: usize,
}

struct PendingImmediate {
    layer_idx: usize,
    dst_phys_block: u32,
    payload: Arc<Vec<u8>>,
    from_inflight: bool,
}

struct PendingMiss {
    layer_idx: usize,
    block_id: u64,
    dst_phys_block: u32,
    slot: usize,
    record_bytes: usize,
}

/// Opaque in-flight read wave returned by `SparseKvSsdStore::submit_layer_reads`.
///
/// The caller owns this handle without borrowing `SparseKvSsdStore` so compute can overlap
/// between `submit_layer_reads` and `finish_layer_reads`.
pub struct SparseReadBatch {
    total_reqs: usize,
    immediate: Vec<PendingImmediate>,
    misses: Vec<PendingMiss>,
    missing: usize,
    read_batch: BlockReadBatch,
}

impl SparseReadBatch {
    pub fn ssd_miss_count(&self) -> usize {
        self.misses.len()
    }
}

#[derive(Clone, Copy)]
struct LayerLayout {
    active: bool,
    k_words: usize,
    has_v: bool,
    record_bytes: usize,
}

pub struct SparseKvSsdStore {
    file: Arc<DirectBlockFile>,
    engine: BlockIoEngine,
    layouts: Vec<LayerLayout>,
    slot_bytes: usize,
    max_slots: usize,
    next_slot: usize,
    free_slots: Vec<usize>,
    ssd_lru: LruIndex<SparseBlockKey>,
    ssd_map: HashMap<SparseBlockKey, usize>,
    hot_cache: HashMap<SparseBlockKey, Arc<Vec<u8>>>,
    hot_lru: LruIndex<SparseBlockKey>,
    hot_cache_blocks: usize,
    pinned_read_slots: HashMap<usize, usize>,
    writes: AsyncWriteTracker<SparseBlockKey>,
    staging_buf: GpuBuffer,
    host_buf: Vec<u8>,
    stats: SparseKvSsdStats,
    // Declared last so `Drop::drop` flushes writes and `file` closes before unlinking on Windows.
    _guard: SpillFileGuard,
}

impl Drop for SparseKvSsdStore {
    fn drop(&mut self) {
        let _ = self.flush_writes();
    }
}

impl SparseKvSsdStore {
    pub fn new(
        dev: &Device,
        kv: &PagedKvCache,
        spill_dir: impl AsRef<Path>,
        cfg: SparseKvSsdConfig,
    ) -> Result<Self> {
        let spill_dir = spill_dir.as_ref();
        std::fs::create_dir_all(spill_dir).map_err(|e| {
            KvError::SpillIo(format!("create sparse dir {}: {e}", spill_dir.display()))
        })?;
        let seq_id = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = spill_dir.join(format!(
            "dubu-kv-sparse-{}-{seq_id}.bin",
            std::process::id()
        ));
        let file = Arc::new(
            DirectBlockFile::create_new(&path, cfg.use_direct_io).map_err(|e| {
                KvError::SpillIo(format!("open sparse file {}: {e}", path.display()))
            })?,
        );
        let engine = BlockIoEngine::new(cfg.io_threads, 1);

        let mut layouts = Vec::with_capacity(kv.config.n_layers);
        let mut max_words = 0usize;
        for (idx, spec) in kv.config.layer_specs.iter().enumerate() {
            if spec.is_recurrent || spec.shared_source.is_some() {
                layouts.push(LayerLayout {
                    active: false,
                    k_words: 0,
                    has_v: false,
                    record_bytes: 0,
                });
                continue;
            }
            let k_words = kv.config.block_size * spec.n_kv_heads * kv.layer_row_strides[idx];
            let has_v = !spec.kv_tied_k_v;
            let words = k_words + if has_v { k_words } else { 0 };
            max_words = max_words.max(words);
            layouts.push(LayerLayout {
                active: words > 0,
                k_words,
                has_v,
                record_bytes: words * 4,
            });
        }

        let max_record_bytes = max_words * 4;
        let slot_bytes = align_up(max_record_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let max_slots = if max_record_bytes == 0 {
            0
        } else {
            (cfg.max_ssd_bytes as usize) / slot_bytes
        };
        let staging_buf = dev.empty_u32(max_words.max(1));

        Ok(Self {
            file,
            engine,
            layouts,
            slot_bytes,
            max_slots,
            next_slot: 0,
            free_slots: Vec::new(),
            ssd_lru: LruIndex::default(),
            ssd_map: HashMap::new(),
            hot_cache: HashMap::new(),
            hot_lru: LruIndex::default(),
            hot_cache_blocks: cfg.hot_cache_blocks,
            pinned_read_slots: HashMap::new(),
            writes: AsyncWriteTracker::new(cfg.max_inflight_writes),
            staging_buf,
            host_buf: vec![0u8; max_record_bytes],
            stats: SparseKvSsdStats::default(),
            _guard: SpillFileGuard(path),
        })
    }

    pub fn stats(&self) -> SparseKvSsdStats {
        let mut st = self.stats.clone();
        st.ssd_cached_blocks = self.ssd_map.len();
        st.hot_cached_blocks = self.hot_cache.len();
        st.inflight_writes = self.writes.active_count();
        st.direct_io_active = self.file.is_direct_io();
        st
    }

    fn insert_hot(&mut self, key: SparseBlockKey, payload: Arc<Vec<u8>>) {
        if self.hot_cache_blocks == 0 {
            return;
        }
        if !self.hot_cache.contains_key(&key) {
            while self.hot_cache.len() >= self.hot_cache_blocks {
                let cache = &self.hot_cache;
                let Some(evict) = self.hot_lru.pop_oldest_matching(|k| cache.contains_key(&k))
                else {
                    break;
                };
                self.hot_cache.remove(&evict);
            }
        }
        self.hot_cache.insert(key, payload);
        self.hot_lru.touch(key);
    }

    fn reap_completed_writes(&mut self) -> Result<()> {
        self.writes
            .reap_completed(&mut self.ssd_map, &mut self.ssd_lru, &mut self.free_slots)
    }

    fn wait_slot_idle(&mut self, slot: usize) -> Result<()> {
        self.writes.wait_slot_idle(
            slot,
            &mut self.ssd_map,
            &mut self.ssd_lru,
            &mut self.free_slots,
        )
    }

    pub fn flush_writes(&mut self) -> Result<()> {
        self.writes
            .flush(&mut self.ssd_map, &mut self.ssd_lru, &mut self.free_slots)
    }

    /// Copy one `(layer_idx, src_phys_block)` KV block from GPU and queue an async 4 KiB-aligned SSD write.
    pub fn evict_layer_block_async(
        &mut self,
        dev: &Device,
        kv: &PagedKvCache,
        layer_idx: usize,
        block_id: u64,
        src_phys_block: u32,
    ) -> Result<bool> {
        let Some(&layout) = self.layouts.get(layer_idx) else {
            return Ok(false);
        };
        if !layout.active || self.max_slots == 0 {
            return Ok(false);
        }

        let k_off = (src_phys_block as usize) * layout.k_words;
        sampling::copy_u32_range(
            dev,
            &kv.k_layers[layer_idx],
            &self.staging_buf,
            k_off,
            0,
            layout.k_words,
        );
        if layout.has_v {
            sampling::copy_u32_range(
                dev,
                &kv.v_layers[layer_idx],
                &self.staging_buf,
                k_off,
                layout.k_words,
                layout.k_words,
            );
        }
        dev.read_bytes_into(&self.staging_buf, layout.record_bytes, &mut self.host_buf)
            .map_err(|e| KvError::SpillIo(e.to_string()))?;
        let payload = Arc::new(self.host_buf[..layout.record_bytes].to_vec());

        self.writes
            .ensure_capacity(&mut self.ssd_map, &mut self.ssd_lru, &mut self.free_slots)?;

        let key = (layer_idx, block_id);
        self.hot_cache.remove(&key);
        self.hot_lru.remove(key);
        let slot = if let Some(&existing_slot) = self.ssd_map.get(&key) {
            if self.pinned_read_slots.contains_key(&existing_slot) {
                return Ok(false);
            }
            self.writes.cancel_key_and_wait(&key);
            self.wait_slot_idle(existing_slot)?;
            existing_slot
        } else if let Some(idx) = self
            .free_slots
            .iter()
            .rposition(|s| !self.pinned_read_slots.contains_key(s))
        {
            let s = self.free_slots.swap_remove(idx);
            self.wait_slot_idle(s)?;
            s
        } else if self.next_slot < self.max_slots {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        } else {
            let ssd_map = &self.ssd_map;
            let pinned = &self.pinned_read_slots;
            let Some(old_key) = self.ssd_lru.pop_oldest_matching(|k| {
                ssd_map
                    .get(&k)
                    .is_some_and(|slot| !pinned.contains_key(slot))
            }) else {
                return Ok(false);
            };
            let s = self.ssd_map.remove(&old_key).expect("matched in ssd_map");
            self.writes.cancel_key_and_wait(&old_key);
            self.wait_slot_idle(s)?;
            s
        };

        let handle = self.engine.submit_write(
            &self.file,
            (slot * self.slot_bytes) as u64,
            Arc::clone(&payload),
        );
        self.ssd_map.insert(key, slot);
        self.ssd_lru.touch(key);
        self.writes.record_write(key, slot, payload, handle);
        self.stats.ssd_writes += 1;
        self.stats.ssd_bytes_written += layout.record_bytes as u64;
        Ok(true)
    }

    /// Phase 1 (submit): resolve hot RAM / in-flight hits and enqueue SSD misses onto `read_pool`.
    pub fn submit_layer_reads(&mut self, reqs: &[SparseLayerReadReq]) -> Result<SparseReadBatch> {
        self.reap_completed_writes()?;

        let mut immediate = Vec::new();
        let mut misses = Vec::new();
        let mut read_ops = Vec::new();
        let mut wait_slots: HashSet<usize> = HashSet::new();
        let mut missing = 0usize;

        for &req in reqs {
            let Some(&layout) = self.layouts.get(req.layer_idx) else {
                missing += 1;
                continue;
            };
            if !layout.active {
                missing += 1;
                continue;
            }
            let key = (req.layer_idx, req.block_id);
            if let Some(payload) = self.hot_cache.get(&key).cloned() {
                self.hot_lru.touch(key);
                immediate.push(PendingImmediate {
                    layer_idx: req.layer_idx,
                    dst_phys_block: req.dst_phys_block,
                    payload,
                    from_inflight: false,
                });
            } else if let Some(payload) = self.writes.get_payload(&key) {
                self.ssd_lru.touch(key);
                immediate.push(PendingImmediate {
                    layer_idx: req.layer_idx,
                    dst_phys_block: req.dst_phys_block,
                    payload,
                    from_inflight: true,
                });
            } else if let Some(&slot) = self.ssd_map.get(&key) {
                self.ssd_lru.touch(key);
                wait_slots.insert(slot);
                *self.pinned_read_slots.entry(slot).or_insert(0) += 1;
                read_ops.push(BlockReadOp {
                    offset: (slot * self.slot_bytes) as u64,
                    byte_len: layout.record_bytes,
                });
                misses.push(PendingMiss {
                    layer_idx: req.layer_idx,
                    block_id: req.block_id,
                    dst_phys_block: req.dst_phys_block,
                    slot,
                    record_bytes: layout.record_bytes,
                });
            } else {
                missing += 1;
            }
        }

        for slot in wait_slots {
            self.writes.wait_slot_writer(slot)?;
        }

        let read_batch = self.engine.submit_reads(&self.file, &read_ops);
        Ok(SparseReadBatch {
            total_reqs: reqs.len(),
            immediate,
            misses,
            missing,
            read_batch,
        })
    }

    /// Phase 2 (finish): complete SSD reads, upload fetched payloads to GPU, and warm hot cache.
    pub fn finish_layer_reads(
        &mut self,
        dev: &Device,
        kv: &mut PagedKvCache,
        batch: SparseReadBatch,
    ) -> Result<SparseReadSummary> {
        let SparseReadBatch {
            total_reqs,
            immediate,
            misses,
            missing,
            read_batch,
        } = batch;

        let disk_results = read_batch.finish();
        for miss in &misses {
            if let Some(cnt) = self.pinned_read_slots.get_mut(&miss.slot) {
                *cnt -= 1;
                if *cnt == 0 {
                    self.pinned_read_slots.remove(&miss.slot);
                }
            }
        }

        let mut uploads: Vec<(usize, u32, Arc<Vec<u8>>)> =
            Vec::with_capacity(immediate.len() + misses.len());
        let mut hot_hits = 0usize;
        let mut inflight_hits = 0usize;
        for item in immediate {
            if item.from_inflight {
                inflight_hits += 1;
            } else {
                hot_hits += 1;
            }
            uploads.push((item.layer_idx, item.dst_phys_block, item.payload));
        }

        let mut ssd_fetches = 0usize;
        let mut ssd_bytes_read = 0u64;
        for (miss, res) in misses.into_iter().zip(disk_results) {
            let bytes = res.map_err(|e| KvError::SpillIo(e.to_string()))?;
            let payload = Arc::new(bytes);
            self.insert_hot((miss.layer_idx, miss.block_id), Arc::clone(&payload));
            ssd_bytes_read += miss.record_bytes as u64;
            ssd_fetches += 1;
            uploads.push((miss.layer_idx, miss.dst_phys_block, payload));
        }

        if !uploads.is_empty() {
            let total_bytes: usize = uploads.iter().map(|(_, _, p)| p.len()).sum();
            let mut combined = Vec::with_capacity(total_bytes);
            for (_, _, p) in &uploads {
                combined.extend_from_slice(p);
            }
            let gpu_upload = dev.create_u32_from_bytes(&combined);
            let mut word_off = 0usize;
            for (layer_idx, dst_phys_block, payload) in &uploads {
                let layout = self.layouts[*layer_idx];
                let k_off = (*dst_phys_block as usize) * layout.k_words;
                sampling::copy_u32_range(
                    dev,
                    &gpu_upload,
                    &kv.k_layers[*layer_idx],
                    word_off,
                    k_off,
                    layout.k_words,
                );
                word_off += layout.k_words;
                if layout.has_v {
                    sampling::copy_u32_range(
                        dev,
                        &gpu_upload,
                        &kv.v_layers[*layer_idx],
                        word_off,
                        k_off,
                        layout.k_words,
                    );
                    word_off += layout.k_words;
                }
                debug_assert_eq!(payload.len(), layout.record_bytes);
            }
        }

        self.stats.hot_cache_hits += hot_hits as u64;
        self.stats.inflight_hits += inflight_hits as u64;
        self.stats.ssd_reads += ssd_fetches as u64;
        self.stats.ssd_bytes_read += ssd_bytes_read;

        Ok(SparseReadSummary {
            total_reqs,
            hot_hits,
            inflight_hits,
            ssd_fetches,
            missing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::{KvCacheConfig, KvDType, LayerKvSpec};
    use dubu_kernels::kernels::BackendPreference;

    #[test]
    fn sparse_kv_ssd_per_layer_two_phase_roundtrip_and_hot_cache() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let specs = vec![
            LayerKvSpec::recurrent(),
            LayerKvSpec {
                n_kv_heads: 1,
                head_dim: 32,
                shared_source: None,
                kv_tied_k_v: true,
                is_recurrent: false,
                window_size: 0,
                indexer_k_dim: 0,
            },
            LayerKvSpec::standard(1, 32),
        ];
        let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
        let mut kv = PagedKvCache::new(&dev, cfg).unwrap();

        let dir = std::env::temp_dir().join(format!("dubu_kv_sparse_test_{}", std::process::id()));
        let mut store = SparseKvSsdStore::new(
            &dev,
            &kv,
            &dir,
            SparseKvSsdConfig {
                max_ssd_bytes: 16 * 1024 * 1024,
                hot_cache_blocks: 8,
                io_threads: 2,
                use_direct_io: true,
                max_inflight_writes: 8,
            },
        )
        .unwrap();

        let k_words_l1 = kv.config.layer_block_words(1);
        let k_words_l2 = kv.config.layer_block_words(2);

        let pat_l1: Vec<u32> = (0..k_words_l1).map(|i| 0x1100_0000 + i as u32).collect();
        let pat_l2_k: Vec<u32> = (0..k_words_l2).map(|i| 0x2200_0000 + i as u32).collect();
        let pat_l2_v: Vec<u32> = (0..k_words_l2).map(|i| 0x3300_0000 + i as u32).collect();

        let g1 = dev.create_u32(&pat_l1);
        let g2k = dev.create_u32(&pat_l2_k);
        let g2v = dev.create_u32(&pat_l2_v);
        sampling::copy_u32_range(&dev, &g1, &kv.k_layers[1], 0, 0, k_words_l1);
        sampling::copy_u32_range(&dev, &g2k, &kv.k_layers[2], 0, k_words_l2, k_words_l2);
        sampling::copy_u32_range(&dev, &g2v, &kv.v_layers[2], 0, k_words_l2, k_words_l2);
        dev.sync().unwrap();

        // Layer 0 is recurrent and should safely no-op.
        assert!(!store.evict_layer_block_async(&dev, &kv, 0, 7, 0).unwrap());
        assert!(store.evict_layer_block_async(&dev, &kv, 1, 10, 0).unwrap());
        assert!(store.evict_layer_block_async(&dev, &kv, 2, 20, 1).unwrap());

        // Flush to force disk reads in the first two-phase read wave.
        store.flush_writes().unwrap();

        // Clobber GPU blocks so reads must come from SSD.
        let zero1 = dev.zeros_u32(4 * k_words_l1);
        let zero2 = dev.zeros_u32(4 * k_words_l2);
        sampling::copy_u32_range(&dev, &zero1, &kv.k_layers[1], 0, 0, 4 * k_words_l1);
        sampling::copy_u32_range(&dev, &zero2, &kv.k_layers[2], 0, 0, 4 * k_words_l2);
        sampling::copy_u32_range(&dev, &zero2, &kv.v_layers[2], 0, 0, 4 * k_words_l2);
        dev.sync().unwrap();

        let reqs = vec![
            SparseLayerReadReq {
                layer_idx: 1,
                block_id: 10,
                dst_phys_block: 2,
            },
            SparseLayerReadReq {
                layer_idx: 2,
                block_id: 20,
                dst_phys_block: 3,
            },
            SparseLayerReadReq {
                layer_idx: 2,
                block_id: 999,
                dst_phys_block: 0,
            },
        ];
        let batch = store.submit_layer_reads(&reqs).unwrap();
        assert_eq!(batch.ssd_miss_count(), 2);
        // Simulate independent compute while SSD read wave is in flight.
        let summary = store.finish_layer_reads(&dev, &mut kv, batch).unwrap();
        dev.sync().unwrap();

        assert_eq!(
            summary,
            SparseReadSummary {
                total_reqs: 3,
                hot_hits: 0,
                inflight_hits: 0,
                ssd_fetches: 2,
                missing: 1,
            }
        );

        let all_l1 = dev.read_u32(&kv.k_layers[1]).unwrap();
        let all_l2k = dev.read_u32(&kv.k_layers[2]).unwrap();
        let all_l2v = dev.read_u32(&kv.v_layers[2]).unwrap();
        assert_eq!(&all_l1[2 * k_words_l1..3 * k_words_l1], &pat_l1[..]);
        assert_eq!(&all_l2k[3 * k_words_l2..4 * k_words_l2], &pat_l2_k[..]);
        assert_eq!(&all_l2v[3 * k_words_l2..4 * k_words_l2], &pat_l2_v[..]);

        // Second read wave for the same blocks must hit the hot RAM cache with zero SSD I/O.
        let batch2 = store
            .submit_layer_reads(&[
                SparseLayerReadReq {
                    layer_idx: 1,
                    block_id: 10,
                    dst_phys_block: 0,
                },
                SparseLayerReadReq {
                    layer_idx: 2,
                    block_id: 20,
                    dst_phys_block: 0,
                },
            ])
            .unwrap();
        assert_eq!(batch2.ssd_miss_count(), 0);
        let summary2 = store.finish_layer_reads(&dev, &mut kv, batch2).unwrap();
        assert_eq!(summary2.hot_hits, 2);
        assert_eq!(summary2.ssd_fetches, 0);

        let st = store.stats();
        assert_eq!(st.ssd_reads, 2);
        assert_eq!(st.hot_cache_hits, 2);
        assert_eq!(st.hot_cached_blocks, 2);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
