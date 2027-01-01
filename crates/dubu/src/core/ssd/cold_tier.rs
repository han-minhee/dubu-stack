#[cfg(target_os = "linux")]
use super::linux_uring;
use crate::core::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::direct_io::*;
use super::pool_cache::*;

/// Kernel `io_uring_params.sq_thread_idle` is expressed in **milliseconds**.
/// `1` ms is the minimum non-zero value; `0` selects the kernel's 1000 ms default,
/// which keeps an SQPOLL core awake longer and hurts APU PPT budgets.
pub(crate) const DEFAULT_SQ_THREAD_IDLE_MS: u32 = 1;
/// Maximum user-space busy-poll window before blocking in `IORING_ENTER_GETEVENTS`.
pub(crate) const DEFAULT_POLL_BUDGET_US: u32 = 150;

/// Platform storage backend classification for UMA zero-copy SSD streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsyncBlockStoreBackend {
    LinuxIoUringSqpollIopoll,
    LinuxIoUringSqpoll,
    LinuxIoUring,
    MacOsMtlIo,
    WindowsDirectStorage,
    DirectBlockPool,
}

impl AsyncBlockStoreBackend {
    pub fn detect_for_host() -> Self {
        // Advertise only the verified baseline backend until runtime probes confirm
        // platform-specific async storage paths (e.g. Linux io_uring in AsyncBlockStore::new).
        Self::DirectBlockPool
    }

    pub fn is_io_uring(self) -> bool {
        matches!(
            self,
            Self::LinuxIoUringSqpollIopoll | Self::LinuxIoUringSqpoll | Self::LinuxIoUring
        )
    }
}

/// Cross-platform 4 KiB-aligned asynchronous SSD block store backed by [`FixedBufferPool`] and
/// kernel `io_uring` fixed-buffer I/O on Linux (probing `SQPOLL|IOPOLL -> SQPOLL -> plain io_uring`)
/// with automatic [`DirectBlockFile`] / [`SsdIoPool`] fallback.
pub struct AsyncBlockStore {
    pub(super) file: Arc<DirectBlockFile>,
    #[cfg(target_os = "linux")]
    pub(super) uring: Option<Arc<linux_uring::IoUringContext>>,
    pub(super) pool: Arc<FixedBufferPool>,
    pub(super) io: Arc<SsdIoPool>,
    pub(super) backend: AsyncBlockStoreBackend,
    pub(super) reads_completed: Arc<AtomicU64>,
    pub(super) bytes_read: Arc<AtomicU64>,
    pub(super) stall_ns: Arc<AtomicU64>,
}

impl AsyncBlockStore {
    pub fn new(
        file: Arc<DirectBlockFile>,
        num_slots: usize,
        slot_bytes: usize,
        io_threads: usize,
    ) -> Self {
        let pool = Arc::new(FixedBufferPool::new(num_slots, slot_bytes));
        #[cfg(target_os = "linux")]
        let (uring, backend) = {
            let iovecs = pool.registered_iovecs();
            let qd = (num_slots.max(8) * 2).min(256) as u32;
            // dm-crypt device-mapper queues cannot service IOPOLL; keep O_DIRECT + fixed
            // registered buffers (READ_FIXED) and drop IOPOLL proactively.
            let allow_iopoll = file.is_direct_io() && !file.is_dm_crypt();
            if let Some(ctx) = linux_uring::IoUringContext::new(qd, &iovecs, allow_iopoll) {
                let b = ctx.backend();
                (Some(Arc::new(ctx)), b)
            } else {
                (None, AsyncBlockStoreBackend::DirectBlockPool)
            }
        };
        #[cfg(not(target_os = "linux"))]
        let backend = AsyncBlockStoreBackend::detect_for_host();

        Self {
            file,
            #[cfg(target_os = "linux")]
            uring,
            pool,
            io: Arc::new(SsdIoPool::new(io_threads.max(1))),
            backend,
            reads_completed: Arc::new(AtomicU64::new(0)),
            bytes_read: Arc::new(AtomicU64::new(0)),
            stall_ns: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn backend(&self) -> AsyncBlockStoreBackend {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring
            && u.is_broken()
        {
            return AsyncBlockStoreBackend::DirectBlockPool;
        }
        self.backend
    }

    pub fn fixed_buffers_registered(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return !u.is_broken() && u.buffers_registered();
        }
        false
    }

    /// Whether the backing file sits on Linux `dm-crypt`.
    pub fn is_dm_crypt(&self) -> bool {
        self.file.is_dm_crypt()
    }

    /// Whether `O_DIRECT` (Linux) or `F_NOCACHE` (macOS) direct I/O is active.
    pub fn direct_io_active(&self) -> bool {
        self.file.is_direct_io()
    }

    pub fn io_uring_iopoll_enabled(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return u.iopoll_enabled();
        }
        false
    }

    pub fn io_uring_sqpoll_enabled(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return u.sqpoll_enabled();
        }
        false
    }

    pub fn registered_buffer_count(&self) -> usize {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return if u.is_broken() {
                0
            } else {
                u.registered_buffers_count()
            };
        }
        0
    }

    pub fn sq_thread_idle_ms(&self) -> u32 {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return u.config().sq_thread_idle_ms;
        }
        DEFAULT_SQ_THREAD_IDLE_MS
    }

    pub fn poll_budget_us(&self) -> u32 {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return u.config().poll_budget_us;
        }
        DEFAULT_POLL_BUDGET_US
    }

    pub fn pool(&self) -> &Arc<FixedBufferPool> {
        &self.pool
    }

    pub fn reads_completed(&self) -> u64 {
        self.reads_completed.load(Ordering::Relaxed)
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn stall_ns(&self) -> u64 {
        self.stall_ns.load(Ordering::Relaxed)
    }

    pub fn write_aligned(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        self.file.write_block_at(offset, src)
    }

    pub fn read_into_lease(&self, offset: u64, byte_len: usize) -> Result<BufferLease> {
        let t0 = std::time::Instant::now();
        let lease = self.pool.acquire(byte_len)?;
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring
            && !u.is_broken()
        {
            let (bfd, dfd) = self.file.raw_fds();
            if let Ok(ptr) = self.pool.slot_ptr_for_lease(&lease)
                && u.submit_reads_fixed(
                    bfd,
                    dfd,
                    &[(lease.slot, offset, byte_len, ptr, self.pool.slot_bytes())],
                )
                .is_ok()
            {
                self.reads_completed.fetch_add(1, Ordering::Relaxed);
                self.bytes_read
                    .fetch_add(byte_len as u64, Ordering::Relaxed);
                self.stall_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return Ok(lease);
            }
        }
        if let Err(err) = self
            .pool
            .fill_lease(&lease, |dst| self.file.read_block_at(offset, dst))?
        {
            let _ = self.pool.release(lease);
            return Err(CoreError::CacheError(err.to_string()));
        }
        self.reads_completed.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        self.stall_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(lease)
    }

    pub fn submit_reads_into_leases(
        &self,
        ops: &[BlockReadOp],
    ) -> PrefetchHandle<Vec<Result<BufferLease>>> {
        let file = Arc::clone(&self.file);
        let pool = Arc::clone(&self.pool);
        #[cfg(target_os = "linux")]
        let uring = self.uring.clone();
        let reads_completed = Arc::clone(&self.reads_completed);
        let bytes_read = Arc::clone(&self.bytes_read);
        let owned_ops = ops.to_vec();
        self.io.spawn_job(move || {
            execute_batch_reads(
                &file,
                #[cfg(target_os = "linux")]
                uring.as_ref(),
                &pool,
                &reads_completed,
                &bytes_read,
                &owned_ops,
            )
            .0
        })
    }

    /// Synchronous batch read into [`FixedBufferPool`] leases on the caller thread,
    /// returning `(results, used_io_uring)` so callers report the actual I/O path used.
    pub fn read_batch_into_leases_with_path(
        &self,
        ops: &[BlockReadOp],
    ) -> (Vec<Result<BufferLease>>, bool) {
        execute_batch_reads(
            &self.file,
            #[cfg(target_os = "linux")]
            self.uring.as_ref(),
            &self.pool,
            &self.reads_completed,
            &self.bytes_read,
            ops,
        )
    }

    /// Synchronous batch read into [`FixedBufferPool`] leases on the caller thread.
    ///
    /// On Linux this issues `IORING_REGISTER_BUFFERS` + `IORING_OP_READ_FIXED` (zero-copy into
    /// 4 KiB-aligned pool slabs) and falls back to positional direct/buffered reads on failure.
    /// On macOS it uses the `F_NOCACHE` aligned path. Exposed for the HAL cold-tier reader.
    pub fn read_batch_into_leases(&self, ops: &[BlockReadOp]) -> Vec<Result<BufferLease>> {
        self.read_batch_into_leases_with_path(ops).0
    }
}

fn execute_batch_reads(
    file: &Arc<DirectBlockFile>,
    #[cfg(target_os = "linux")] uring: Option<&Arc<linux_uring::IoUringContext>>,
    pool: &Arc<FixedBufferPool>,
    reads_completed: &Arc<AtomicU64>,
    bytes_read: &Arc<AtomicU64>,
    owned_ops: &[BlockReadOp],
) -> (Vec<Result<BufferLease>>, bool) {
    #[cfg(target_os = "linux")]
    if let Some(u) = uring
        && !u.is_broken()
        && !owned_ops.is_empty()
    {
        let mut leases = Vec::with_capacity(owned_ops.len());
        let mut reqs = Vec::with_capacity(owned_ops.len());
        let mut all_acquired = true;
        for op in owned_ops {
            match pool.acquire(op.byte_len) {
                Ok(lease) => match pool.slot_ptr_for_lease(&lease) {
                    Ok(ptr) => {
                        reqs.push((lease.slot, op.offset, op.byte_len, ptr, pool.slot_bytes()));
                        leases.push(lease);
                    }
                    Err(_) => {
                        let _ = pool.release(lease);
                        all_acquired = false;
                        break;
                    }
                },
                Err(_) => {
                    all_acquired = false;
                    break;
                }
            }
        }
        if all_acquired {
            let (bfd, dfd) = file.raw_fds();
            let (res, safe_to_release) = u.submit_reads_fixed_checked(bfd, dfd, &reqs);
            if res.is_ok() {
                let total_bytes: u64 = owned_ops.iter().map(|o| o.byte_len as u64).sum();
                reads_completed.fetch_add(owned_ops.len() as u64, Ordering::Relaxed);
                bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
                return (leases.into_iter().map(Ok).collect(), true);
            }
            if !safe_to_release {
                // Kernel may still hold in-flight DMA references to these slab slots; keep them
                // quarantined (unreleased) so the pool cannot recycle them underneath the kernel.
                let err_msg = res
                    .err()
                    .map_or_else(|| "io_uring undrained error".to_owned(), |e| e.to_string());
                std::mem::forget(leases);
                return (
                    owned_ops
                        .iter()
                        .map(|_| Err(CoreError::CacheError(err_msg.clone())))
                        .collect(),
                    false,
                );
            }
        }
        for lease in leases {
            let _ = pool.release(lease);
        }
    }

    let results = owned_ops
        .iter()
        .map(|op| {
            let lease = pool.acquire(op.byte_len)?;
            if let Err(err) = pool.fill_lease(&lease, |dst| file.read_block_at(op.offset, dst))? {
                let _ = pool.release(lease);
                return Err(CoreError::CacheError(err.to_string()));
            }
            reads_completed.fetch_add(1, Ordering::Relaxed);
            bytes_read.fetch_add(op.byte_len as u64, Ordering::Relaxed);
            Ok(lease)
        })
        .collect();
    (results, false)
}

/// Compact linear router predictor (`d_model x n_experts`) evaluated on layer `l-1` hidden states
/// to predict layer `l` top-`(K+1)` cold experts early for cross-layer SSD prefetching.
#[derive(Debug, Clone)]
pub struct CrossLayerRouterPredictor {
    pub d_model: usize,
    pub n_experts: usize,
    pub weights: Vec<f32>,
}

impl CrossLayerRouterPredictor {
    pub fn new(d_model: usize, n_experts: usize, weights: Vec<f32>) -> Result<Self> {
        let expected = d_model.saturating_mul(n_experts);
        if d_model == 0 || n_experts == 0 || weights.len() != expected {
            return Err(CoreError::ShapeMismatch(format!(
                "CrossLayerRouterPredictor expected {expected} weights ({n_experts}x{d_model}), got {}",
                weights.len()
            )));
        }
        Ok(Self {
            d_model,
            n_experts,
            weights,
        })
    }

    /// Predict the top `k_plus_one` expert IDs ranked by descending predicted router logit.
    pub fn predict_top_k(&self, hidden: &[f32], k_plus_one: usize) -> Vec<usize> {
        let len = hidden.len().min(self.d_model);
        let mut scores: Vec<(usize, f32)> = (0..self.n_experts)
            .map(|e| {
                let row = &self.weights[e * self.d_model..e * self.d_model + len];
                let dot: f32 = row
                    .iter()
                    .zip(hidden[..len].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (e, dot)
            })
            .collect();
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scores
            .into_iter()
            .take(k_plus_one.min(self.n_experts))
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Residency and cache-hit telemetry for the 3-tier MoE UMA+SSD storage hierarchy.
#[derive(Debug, Clone, Copy, Default)]
pub struct TierStats {
    pub tier0_hits: u64,
    pub tier1_hits: u64,
    pub tier2_misses: u64,
    pub prefetch_hits: u64,
    pub ssd_reads: u64,
    pub ssd_bytes_read: u64,
    pub ssd_stall_ns: u64,
}

impl TierStats {
    pub fn hit_rate(&self) -> f64 {
        let hits = self.tier0_hits + self.tier1_hits;
        let total = hits + self.tier2_misses;
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    pub fn stall_pct(&self, total_step_ns: u64) -> f64 {
        if total_step_ns == 0 {
            0.0
        } else {
            (self.ssd_stall_ns as f64 / total_step_ns as f64) * 100.0
        }
    }
}

pub(super) struct ClockLfuEntry {
    pub(super) exp_id: usize,
    pub(super) freq: u8,
    pub(super) data: Arc<Vec<u8>>,
}

/// Three-tier MoE residency controller:
/// - **Tier 0**: permanently pinned hot experts in UMA RAM.
/// - **Tier 1**: fixed-capacity Clock-LFU UMA cache for medium-frequency session experts.
/// - **Tier 2**: 4 KiB-aligned coalesced `(gate+up+down)` expert blocks streamed asynchronously
///   from NVMe SSD via [`AsyncBlockStore`].
pub struct ColdExpertSsdTier {
    pub(super) store: Arc<AsyncBlockStore>,
    pub(super) tier0: HashMap<usize, Arc<Vec<u8>>>,
    pub(super) tier1_cap: usize,
    pub(super) tier1_slots: Vec<ClockLfuEntry>,
    pub(super) tier1_index: HashMap<usize, usize>,
    pub(super) clock_hand: usize,
    pub(super) tier2_spans: HashMap<usize, (u64, usize)>,
    pub(super) inflight_prefetch: HashMap<usize, PrefetchHandle<Vec<Result<BufferLease>>>>,
    pub(super) stats: TierStats,
}

impl ColdExpertSsdTier {
    pub fn new(store: Arc<AsyncBlockStore>, tier1_capacity_experts: usize) -> Self {
        Self {
            store,
            tier0: HashMap::new(),
            tier1_cap: tier1_capacity_experts,
            tier1_slots: Vec::with_capacity(tier1_capacity_experts),
            tier1_index: HashMap::new(),
            clock_hand: 0,
            tier2_spans: HashMap::new(),
            inflight_prefetch: HashMap::new(),
            stats: TierStats::default(),
        }
    }

    pub fn seed_tier0_expert(&mut self, exp_id: usize, payload: Vec<u8>) {
        self.tier0.insert(exp_id, Arc::new(payload));
    }

    pub fn register_cold_expert(&mut self, exp_id: usize, file_offset: u64, byte_len: usize) {
        self.tier2_spans.insert(exp_id, (file_offset, byte_len));
    }

    pub fn prefetch_experts(&mut self, exp_ids: &[usize]) -> usize {
        let mut issued = 0usize;
        for &exp_id in exp_ids {
            if self.tier0.contains_key(&exp_id)
                || self.tier1_index.contains_key(&exp_id)
                || self.inflight_prefetch.contains_key(&exp_id)
            {
                continue;
            }
            if let Some(&(offset, byte_len)) = self.tier2_spans.get(&exp_id) {
                let handle = self
                    .store
                    .submit_reads_into_leases(&[BlockReadOp { offset, byte_len }]);
                self.inflight_prefetch.insert(exp_id, handle);
                issued += 1;
            }
        }
        issued
    }

    fn insert_tier1(&mut self, exp_id: usize, data: Arc<Vec<u8>>) {
        if self.tier1_cap == 0 {
            return;
        }
        if let Some(&slot) = self.tier1_index.get(&exp_id) {
            self.tier1_slots[slot].data = data;
            self.tier1_slots[slot].freq = self.tier1_slots[slot].freq.saturating_add(1).min(3);
            return;
        }
        if self.tier1_slots.len() < self.tier1_cap {
            let slot = self.tier1_slots.len();
            self.tier1_slots.push(ClockLfuEntry {
                exp_id,
                freq: 1,
                data,
            });
            self.tier1_index.insert(exp_id, slot);
            return;
        }
        loop {
            let idx = self.clock_hand % self.tier1_slots.len();
            self.clock_hand = (idx + 1) % self.tier1_slots.len();
            if self.tier1_slots[idx].freq == 0 {
                let evicted = self.tier1_slots[idx].exp_id;
                self.tier1_index.remove(&evicted);
                self.tier1_slots[idx] = ClockLfuEntry {
                    exp_id,
                    freq: 1,
                    data,
                };
                self.tier1_index.insert(exp_id, idx);
                return;
            }
            self.tier1_slots[idx].freq -= 1;
        }
    }

    pub fn fetch_expert(&mut self, exp_id: usize) -> Result<Arc<Vec<u8>>> {
        if let Some(p) = self.tier0.get(&exp_id) {
            self.stats.tier0_hits += 1;
            return Ok(Arc::clone(p));
        }
        if let Some(&slot) = self.tier1_index.get(&exp_id) {
            self.tier1_slots[slot].freq = self.tier1_slots[slot].freq.saturating_add(1).min(3);
            self.stats.tier1_hits += 1;
            return Ok(Arc::clone(&self.tier1_slots[slot].data));
        }
        if let Some(handle) = self.inflight_prefetch.remove(&exp_id) {
            let t0 = std::time::Instant::now();
            let mut leases = handle.wait();
            let wait_ns = t0.elapsed().as_nanos() as u64;
            if let Some(res) = leases.pop() {
                let lease = res?;
                let mut buf = vec![0u8; lease.len];
                self.store.pool().read_lease(&lease, &mut buf)?;
                let _ = self.store.pool().release(lease);
                let arc = Arc::new(buf);
                self.insert_tier1(exp_id, Arc::clone(&arc));
                self.stats.prefetch_hits += 1;
                self.stats.tier2_misses += 1;
                self.stats.ssd_stall_ns += wait_ns;
                self.stats.ssd_reads += 1;
                self.stats.ssd_bytes_read += arc.len() as u64;
                return Ok(arc);
            }
        }
        let &(offset, byte_len) = self.tier2_spans.get(&exp_id).ok_or_else(|| {
            CoreError::ShapeMismatch(format!("ColdExpertSsdTier missing expert {exp_id}"))
        })?;
        let t0 = std::time::Instant::now();
        let lease = self.store.read_into_lease(offset, byte_len)?;
        let wait_ns = t0.elapsed().as_nanos() as u64;
        let mut buf = vec![0u8; lease.len];
        let read_res = self.store.pool().read_lease(&lease, &mut buf);
        let _ = self.store.pool().release(lease);
        read_res?;
        let arc = Arc::new(buf);
        self.insert_tier1(exp_id, Arc::clone(&arc));
        self.stats.tier2_misses += 1;
        self.stats.ssd_stall_ns += wait_ns;
        self.stats.ssd_reads += 1;
        self.stats.ssd_bytes_read += arc.len() as u64;
        Ok(arc)
    }

    pub fn backend(&self) -> AsyncBlockStoreBackend {
        self.store.backend()
    }

    pub fn stats(&self) -> TierStats {
        self.stats
    }

    pub fn tier0_ids(&self) -> HashSet<usize> {
        self.tier0.keys().copied().collect()
    }
}
