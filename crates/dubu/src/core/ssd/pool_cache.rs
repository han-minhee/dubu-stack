use crate::core::dtype::{CoreError, Result};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::config::{CACHE_SHARDS, CACHE_WAYS};
use super::*;

/// One-shot async job handle returned by `SsdIoPool::spawn_job`.
pub struct PrefetchHandle<T> {
    pub(super) slot: Arc<(Mutex<Option<std::thread::Result<T>>>, Condvar)>,
}

impl<T> PrefetchHandle<T> {
    pub fn is_ready(&self) -> bool {
        let (lock, _) = &*self.slot;
        let guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.is_some()
    }

    pub fn try_take(&self) -> Option<T> {
        let (lock, _) = &*self.slot;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.take()? {
            Ok(val) => Some(val),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    pub fn wait(self) -> T {
        let (lock, cv) = &*self.slot;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.is_none() {
            guard = cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        match guard.take().expect("value verified present") {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

pub(super) type IoJob = Box<dyn FnOnce() + Send>;

pub(super) struct IoPoolShared {
    pub(super) queue: Mutex<(VecDeque<IoJob>, bool)>,
    pub(super) cv: Condvar,
}

/// Bounded persistent worker pool for parallel SSD reads and background lookahead prefetching.
pub struct SsdIoPool {
    pub(super) shared: Arc<IoPoolShared>,
    pub(super) workers: Vec<JoinHandle<()>>,
}

impl SsdIoPool {
    pub fn new(num_threads: usize) -> Self {
        Self::new_named(num_threads, "dubu-ssd-io")
    }

    pub fn new_named(num_threads: usize, prefix: &str) -> Self {
        let n = num_threads.clamp(1, 16);
        let shared = Arc::new(IoPoolShared {
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n);
        for idx in 0..n {
            let st = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("{prefix}-{idx}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let mut guard = st
                                .queue
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            while guard.0.is_empty() && !guard.1 {
                                guard = st
                                    .cv
                                    .wait(guard)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            if guard.1 && guard.0.is_empty() {
                                return;
                            }
                            guard.0.pop_front()
                        };
                        if let Some(f) = job {
                            f();
                        }
                    }
                })
                .expect("spawn dubu-ssd-io worker");
            workers.push(handle);
        }
        Self { shared, workers }
    }

    pub fn spawn_job<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> PrefetchHandle<T> {
        let slot = Arc::new((Mutex::new(None), Condvar::new()));
        let slot_w = Arc::clone(&slot);
        let task: IoJob = Box::new(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let (lock, cv) = &*slot_w;
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(res);
            cv.notify_one();
        });
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0.push_back(task);
        }
        self.shared.cv.notify_one();
        PrefetchHandle { slot }
    }

    /// Execute `jobs` across the pool in parallel; runs `jobs[0]` on caller to avoid self-deadlock.
    pub fn execute_parallel<T: Send + 'static>(
        &self,
        mut jobs: Vec<Box<dyn FnOnce() -> T + Send>>,
    ) -> Vec<T> {
        if jobs.is_empty() {
            return Vec::new();
        }
        if jobs.len() == 1 {
            let job = jobs.pop().expect("len == 1");
            return vec![job()];
        }
        let first = jobs.remove(0);
        let handles: Vec<PrefetchHandle<T>> =
            jobs.into_iter().map(|job| self.spawn_job(job)).collect();
        let mut out = Vec::with_capacity(1 + handles.len());
        out.push(first());
        for h in handles {
            out.push(h.wait());
        }
        out
    }
}

impl Drop for SsdIoPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.1 = true;
        }
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CacheMeta {
    pub(super) tag: u32,
    pub(super) score: u8,
    pub(super) valid: bool,
}

pub(super) struct CacheShard {
    pub(super) n_sets: usize,
    pub(super) row_bytes: usize,
    pub(super) hands: Vec<u8>,
    pub(super) meta: Vec<CacheMeta>,
    pub(super) slab: Vec<u8>,
}

impl CacheShard {
    fn new(n_sets: usize, row_bytes: usize) -> Self {
        let slots = n_sets * CACHE_WAYS;
        Self {
            n_sets,
            row_bytes,
            hands: vec![0u8; n_sets],
            meta: vec![
                CacheMeta {
                    tag: 0,
                    score: 0,
                    valid: false,
                };
                slots
            ],
            slab: vec![0u8; slots * row_bytes],
        }
    }

    fn get_into(&mut self, row_idx: u32, set_idx: usize, dst: &mut [u8]) -> bool {
        let base = set_idx * CACHE_WAYS;
        for w in 0..CACHE_WAYS {
            let m = &mut self.meta[base + w];
            if m.valid && m.tag == row_idx {
                m.score = m.score.saturating_add(1).min(3);
                let off = (base + w) * self.row_bytes;
                dst.copy_from_slice(&self.slab[off..off + self.row_bytes]);
                return true;
            }
        }
        false
    }

    fn insert(&mut self, row_idx: u32, set_idx: usize, src: &[u8]) {
        let base = set_idx * CACHE_WAYS;
        // 1. Update in-place or fill an empty slot first.
        for w in 0..CACHE_WAYS {
            let m = &mut self.meta[base + w];
            if (m.valid && m.tag == row_idx) || !m.valid {
                m.tag = row_idx;
                m.score = 1;
                m.valid = true;
                let off = (base + w) * self.row_bytes;
                self.slab[off..off + self.row_bytes].copy_from_slice(src);
                return;
            }
        }
        // 2. Scan-resistant Clock-LFU eviction.
        let mut hand = self.hands[set_idx] as usize % CACHE_WAYS;
        loop {
            let m = &mut self.meta[base + hand];
            if m.score == 0 {
                m.tag = row_idx;
                m.score = 1;
                m.valid = true;
                let off = (base + hand) * self.row_bytes;
                self.slab[off..off + self.row_bytes].copy_from_slice(src);
                self.hands[set_idx] = ((hand + 1) % CACHE_WAYS) as u8;
                return;
            }
            m.score -= 1;
            hand = (hand + 1) % CACHE_WAYS;
        }
    }

    fn allocated_bytes(&self) -> u64 {
        (self.slab.len() + self.meta.len() * size_of::<CacheMeta>() + self.hands.len()) as u64
    }
}

/// Bounded, sharded 4-way set-associative Clock-LFU DRAM cache over a flat byte slab.
pub struct RowHotCache {
    pub(super) row_bytes: usize,
    pub(super) shards: Vec<Mutex<CacheShard>>,
    pub(super) allocated: u64,
}

impl RowHotCache {
    pub fn new(dram_budget_bytes: u64, row_bytes: usize, max_rows: usize) -> Self {
        if row_bytes == 0 || max_rows == 0 || dram_budget_bytes < (CACHE_WAYS * row_bytes) as u64 {
            return Self {
                row_bytes,
                shards: Vec::new(),
                allocated: 0,
            };
        }
        let max_slots_by_budget = (dram_budget_bytes as usize) / row_bytes;
        let target_slots = max_slots_by_budget.min(max_rows);
        let total_sets = (target_slots / CACHE_WAYS).max(1);
        let n_shards = CACHE_SHARDS.min(total_sets).max(1);
        let sets_per_shard = (total_sets / n_shards).max(1);
        let mut shards = Vec::with_capacity(n_shards);
        let mut allocated = 0u64;
        for _ in 0..n_shards {
            let sh = CacheShard::new(sets_per_shard, row_bytes);
            allocated += sh.allocated_bytes();
            shards.push(Mutex::new(sh));
        }
        Self {
            row_bytes,
            shards,
            allocated,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.shards.is_empty()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    #[inline]
    fn route(&self, row_idx: u32) -> (usize, usize) {
        let mut h = (row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        let shard_idx = (h as usize) % self.shards.len();
        let set_mix = (h >> 16) as usize;
        (shard_idx, set_mix)
    }

    pub fn get_into(&self, row_idx: u32, dst: &mut [u8]) -> bool {
        if self.shards.is_empty() || dst.len() != self.row_bytes {
            return false;
        }
        let (shard_idx, set_mix) = self.route(row_idx);
        let mut guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let set_idx = set_mix % guard.n_sets;
        guard.get_into(row_idx, set_idx, dst)
    }

    pub fn insert(&self, row_idx: u32, src: &[u8]) {
        if self.shards.is_empty() || src.len() != self.row_bytes {
            return;
        }
        let (shard_idx, set_mix) = self.route(row_idx);
        let mut guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let set_idx = set_mix % guard.n_sets;
        guard.insert(row_idx, set_idx, src);
    }
}

// `.dubu` SSD-Offload Co-Design Primitives

/// Compute the batch-size crossover `B*(Δbpw)` where NVMe progressive bit-plane read time
/// equals effective GPU compute time:
/// `B*(Δbpw) = (Δbpw / 16) * (EffectiveTFLOPS * 1000 / BW_ssd_GBs)`.
#[inline]
pub fn compute_ssd_refinement_crossover_batch(
    delta_bpw: f64,
    effective_tflops: f64,
    ssd_bw_gbs: f64,
) -> f64 {
    if delta_bpw <= 0.0 || effective_tflops <= 0.0 || ssd_bw_gbs <= 0.0 {
        return f64::INFINITY;
    }
    (delta_bpw / 16.0) * (effective_tflops * 1000.0 / ssd_bw_gbs)
}

/// Return `true` only when `batch >= ceil(B*(Δbpw))` so streaming progressive SSD refinement
/// slices hides NVMe latency behind matrix compute without stalling decode.
#[inline]
pub fn should_stream_ssd_refinement(
    batch: usize,
    delta_bpw: f64,
    effective_tflops: f64,
    ssd_bw_gbs: f64,
) -> bool {
    if batch == 0 {
        return false;
    }
    let threshold = compute_ssd_refinement_crossover_batch(delta_bpw, effective_tflops, ssd_bw_gbs);
    threshold.is_finite() && (batch as f64) >= threshold
}

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
pub(super) struct Page4K([u8; 4096]);

pub(super) struct FixedPoolSlot {
    pub(super) pages: Vec<Page4K>,
    pub(super) generation: u64,
    pub(super) in_use: bool,
}

/// Generation-tagged lease token returned by [`FixedBufferPool`].
/// Because storage ownership stays solely inside the pool, even `std::mem::forget(lease)` or
/// dropped async futures cannot cause use-after-free or DMA corruption.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLease {
    pub slot: usize,
    pub generation: u64,
    pub len: usize,
}

/// Pre-allocated pool of 4 KiB-aligned buffers owned exclusively by the storage subsystem.
pub struct FixedBufferPool {
    pub(super) slot_bytes: usize,
    pub(super) slots: Mutex<Vec<FixedPoolSlot>>,
}

impl FixedBufferPool {
    pub fn new(num_slots: usize, slot_bytes: usize) -> Self {
        let aligned_bytes = crate::core::dtype::align_up(slot_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let n_pages = aligned_bytes / KV_BLOCK_ALIGN_BYTES;
        let n_slots = num_slots.max(1);
        let slots = (0..n_slots)
            .map(|_| FixedPoolSlot {
                pages: vec![Page4K([0u8; 4096]); n_pages],
                generation: 1,
                in_use: false,
            })
            .collect();
        Self {
            slot_bytes: aligned_bytes,
            slots: Mutex::new(slots),
        }
    }

    pub fn slot_alignment(&self) -> usize {
        KV_BLOCK_ALIGN_BYTES
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn capacity(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub fn active_leases(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|s| s.in_use)
            .count()
    }

    pub fn slot_ptr_is_4k_aligned(&self, slot: usize) -> bool {
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(slot)
            .is_some_and(|s| (s.pages.as_ptr() as usize).is_multiple_of(KV_BLOCK_ALIGN_BYTES))
    }

    pub fn acquire(&self, requested_len: usize) -> Result<BufferLease> {
        if requested_len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(format!(
                "requested lease len {requested_len} exceeds FixedBufferPool slot_bytes {}",
                self.slot_bytes
            )));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (idx, s) in guard.iter_mut().enumerate() {
            if !s.in_use {
                s.in_use = true;
                return Ok(BufferLease {
                    slot: idx,
                    generation: s.generation,
                    len: requested_len,
                });
            }
        }
        Err(CoreError::CacheError(
            "FixedBufferPool exhausted all pre-registered slots".into(),
        ))
    }

    pub fn write_lease(&self, lease: &BufferLease, src: &[u8]) -> Result<()> {
        if src.len() > lease.len || lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease write size out of bounds".into(),
            ));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                slot.pages.as_mut_ptr() as *mut u8,
                slot.pages.len() * KV_BLOCK_ALIGN_BYTES,
            )
        };
        bytes[..src.len()].copy_from_slice(src);
        Ok(())
    }

    /// Fill a leased slot in place without allocating an intermediate scratch `Vec`.
    pub fn fill_lease<E>(
        &self,
        lease: &BufferLease,
        f: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<(), E>> {
        if lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease write size out of bounds".into(),
            ));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                slot.pages.as_mut_ptr() as *mut u8,
                slot.pages.len() * KV_BLOCK_ALIGN_BYTES,
            )
        };
        Ok(f(&mut bytes[..lease.len]))
    }

    pub fn read_lease(&self, lease: &BufferLease, dst: &mut [u8]) -> Result<()> {
        if dst.len() > lease.len || lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease read size out of bounds".into(),
            ));
        }
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(
                slot.pages.as_ptr() as *const u8,
                slot.pages.len() * KV_BLOCK_ALIGN_BYTES,
            )
        };
        dst.copy_from_slice(&bytes[..dst.len()]);
        Ok(())
    }

    pub fn release(&self, lease: BufferLease) -> Result<()> {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease double release or stale generation".into(),
            ));
        }
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1);
        Ok(())
    }

    /// Reclaim a leaked/cancelled slot safely by incrementing its generation so any
    /// outstanding forgotten `BufferLease` for that slot is permanently invalidated.
    pub fn force_reclaim_slot(&self, slot_idx: usize) -> Result<()> {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(slot_idx)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn registered_iovecs(&self) -> Vec<(usize, usize)> {
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .iter()
            .map(|s| {
                (
                    s.pages.as_ptr() as usize,
                    s.pages.len() * KV_BLOCK_ALIGN_BYTES,
                )
            })
            .collect()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn slot_ptr_for_lease(&self, lease: &BufferLease) -> Result<*mut u8> {
        if lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease len exceeds slot_bytes".into(),
            ));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        Ok(slot.pages.as_mut_ptr() as *mut u8)
    }
}
