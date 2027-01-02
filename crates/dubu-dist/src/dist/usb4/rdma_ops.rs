use super::*;

/// Hard 2 MiB cap mirroring `crates/dubu/src/kernels/hiprtc/rdma.rs::MAX_COHERENT_AR_RING_BYTES`.
/// Coherent/zero-copy AllReduce staging fast paths only apply to small TP2 payloads
/// (decode vectors ~10-14 KiB and <= 1 MiB ARs), never weights/KV.
pub(super) const MAX_COHERENT_AR_RING_BYTES: usize = 2 * 1024 * 1024;

/// Pointer alignment required by the vectorized zero-copy AR pack/unpack kernels.
pub(super) const TP2_ZERO_COPY_AR_ALIGN: usize = 16;

/// Bounded spin window for small TP2 decode ARs before yielding/sleeping, so wake-ups do
/// not add jitter to low-latency decode collectives while timeouts remain finite.
const FAST_AR_POLL_SPIN_BUDGET: Duration = Duration::from_millis(10);

/// Eligibility predicate for the direct zero-copy TP2 AllReduce MR fast path.
///
/// Requires `world_size == 2`, a non-empty payload within the explicit 2 MiB coherent AR
/// cap, power-of-two pointer alignment at `alignment` bytes, and bounds inside both MRs.
pub(super) fn tp2_zero_copy_ar_eligible(
    world_size: usize,
    nbytes: usize,
    send_ptr: *const u8,
    send_len: usize,
    recv_ptr: *const u8,
    recv_len: usize,
    alignment: usize,
) -> bool {
    if world_size != 2
        || nbytes == 0
        || nbytes > MAX_COHERENT_AR_RING_BYTES
        || nbytes > send_len
        || nbytes > recv_len
        || alignment == 0
        || !alignment.is_power_of_two()
    {
        return false;
    }
    if send_ptr.is_null() || recv_ptr.is_null() {
        return false;
    }
    let send_addr = send_ptr as usize;
    let recv_addr = recv_ptr as usize;
    if send_addr.checked_add(nbytes).is_none() || recv_addr.checked_add(nbytes).is_none() {
        return false;
    }
    send_addr.is_multiple_of(alignment) && recv_addr.is_multiple_of(alignment)
}

/// Bounds-checked eligibility for sending a TP2 AllReduce chunk from an AR staging
/// ring's payload region. Returns `(payload_offset, available_bytes)` when eligible.
pub(super) fn tp2_ar_ring_send_range_eligible(
    world_size: usize,
    nbytes: usize,
    ring_base: *const u8,
    ring_len: usize,
    payload_offset: usize,
    recv_ptr: *const u8,
    recv_len: usize,
    alignment: usize,
) -> Option<(usize, usize)> {
    if alignment == 0 || !alignment.is_power_of_two() || !payload_offset.is_multiple_of(alignment) {
        return None;
    }
    let available = ring_len.checked_sub(payload_offset)?;
    let send_ptr = ring_base.wrapping_add(payload_offset);
    tp2_zero_copy_ar_eligible(
        world_size, nbytes, send_ptr, available, recv_ptr, recv_len, alignment,
    )
    .then_some((payload_offset, available))
}

/// Borrowed send MR slice plus byte offset for the active coherent AR ring path.
pub(super) enum ArRingSendView<'a> {
    Shared { mr: &'a OwnedMr, offset: usize },
    Coherent { mr: &'a BorrowedMr, offset: usize },
}

/// Read-only ABI view of the GPU-published AllReduce timeout sentinel mailbox.
///
/// Layout matches `kernels::hiprtc::rdma::HostTimeoutMailbox` and the device offsets in
/// `13_dist_rdma_fused.hip` (64-byte aligned, 64 bytes): offset 0 status, 4 error_code,
/// 8 timeout_count, 16 last_seq, 24 last_elapsed_cycles, 32..64 reserved.
#[repr(C, align(64))]
#[allow(dead_code)]
pub struct TimeoutMailboxAbi {
    status: AtomicU32,
    error_code: AtomicU32,
    timeout_count: AtomicU32,
    _pad0: AtomicU32,
    last_seq: AtomicU64,
    last_elapsed_cycles: AtomicU64,
    _reserved: [AtomicU64; 4],
}

const MAILBOX_STATUS_IDLE: u32 = 0;
const MAILBOX_STATUS_WAITING: u32 = 1;
const MAILBOX_STATUS_TIMEOUT: u32 = 2;
const MAILBOX_STATUS_ERROR: u32 = 3;
#[cfg_attr(not(test), allow(dead_code))]
const MAILBOX_ERR_NONE: u32 = 0;
#[cfg_attr(not(test), allow(dead_code))]
const MAILBOX_ERR_WAIT_TIMEOUT: u32 = 1;

impl TimeoutMailboxAbi {
    #[allow(dead_code)]
    pub(super) fn new() -> Self {
        Self {
            status: AtomicU32::new(MAILBOX_STATUS_IDLE),
            error_code: AtomicU32::new(MAILBOX_ERR_NONE),
            timeout_count: AtomicU32::new(0),
            _pad0: AtomicU32::new(0),
            last_seq: AtomicU64::new(0),
            last_elapsed_cycles: AtomicU64::new(0),
            _reserved: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Acquire-load the terminal mailbox status and map timeout/device errors into `DistError`.
    /// Payload fields are only read AFTER observing a terminal `status`, matching the GPU's
    /// `__threadfence_system()` + `status` release store publication order.
    fn check_error(&self) -> Option<DistError> {
        let status = self.status.load(Ordering::Acquire);
        if status == MAILBOX_STATUS_IDLE || status == MAILBOX_STATUS_WAITING {
            return None;
        }
        let error_code = self.error_code.load(Ordering::Acquire);
        let timeout_count = self.timeout_count.load(Ordering::Acquire);
        let last_seq = self.last_seq.load(Ordering::Acquire);
        let last_elapsed_cycles = self.last_elapsed_cycles.load(Ordering::Acquire);
        if status == MAILBOX_STATUS_TIMEOUT {
            return Some(DistError::Timeout(format!(
                "GPU AllReduce wait timeout sentinel fired: seq={last_seq}, elapsed_cycles={last_elapsed_cycles}, timeout_count={timeout_count}, error_code={error_code}"
            )));
        }
        if status == MAILBOX_STATUS_ERROR {
            return Some(DistError::Protocol(format!(
                "GPU AllReduce wait sentinel error: status={status}, error_code={error_code}, seq={last_seq}, elapsed_cycles={last_elapsed_cycles}, timeout_count={timeout_count}"
            )));
        }
        Some(DistError::Protocol(format!(
            "GPU AllReduce wait sentinel returned unknown status {status}"
        )))
    }
}

impl Default for TimeoutMailboxAbi {
    fn default() -> Self {
        Self::new()
    }
}

impl Usb4Inner {
    /// Eligibility check for staging a TP2 AllReduce chunk through the active
    /// `<= 2 MiB` coherent AR ring instead of `send_mr`.
    pub(super) fn tp2_ar_ring_send_view(&self, nbytes: usize) -> Option<ArRingSendView<'_>> {
        if self.world_size != 2 || nbytes == 0 || nbytes > MAX_COHERENT_AR_RING_BYTES {
            return None;
        }
        let recv_ptr = self.recv_mr.as_ptr();
        match self.ar_ring.as_ref()? {
            ArRingPath::Shared(alloc) => {
                let (offset, _) = tp2_ar_ring_send_range_eligible(
                    self.world_size,
                    nbytes,
                    alloc.mr.as_ptr(),
                    alloc.len,
                    alloc.payload_offset,
                    recv_ptr,
                    self.tp2_half_cap,
                    TP2_ZERO_COPY_AR_ALIGN,
                )?;
                Some(ArRingSendView::Shared {
                    mr: &alloc.mr,
                    offset,
                })
            }
            ArRingPath::Coherent(slot) => {
                let (offset, _) = tp2_ar_ring_send_range_eligible(
                    self.world_size,
                    nbytes,
                    slot.coherent_ring.host_ptr(),
                    slot.len,
                    slot.payload_offset,
                    recv_ptr,
                    self.tp2_half_cap,
                    TP2_ZERO_COPY_AR_ALIGN,
                )?;
                Some(ArRingSendView::Coherent {
                    mr: &slot.local_mr,
                    offset,
                })
            }
        }
    }

    /// Stage an AllReduce chunk into the coherent AR ring payload (rounding in place
    /// exactly like the `send_mr` path) when the ring path is eligible.
    pub(super) fn stage_tp2_ar_chunk_via_ring(
        &self,
        chunk: &mut [f32],
        wire: WireDType,
    ) -> Result<Option<ArRingSendView<'_>>> {
        let nbytes = chunk.len().saturating_mul(wire_elem_bytes(wire));
        let Some(view) = self.tp2_ar_ring_send_view(nbytes) else {
            if let Some(ring) = self.ar_ring.as_ref()
                && self.world_size == 2
                && nbytes > 0
            {
                tracing::debug!(
                    "usb4 TP2 AR payload {nbytes} B is not eligible for the coherent AR ring (len={} B, cap={} B); falling back to send_mr staging",
                    ring.len(),
                    MAX_COHERENT_AR_RING_BYTES
                );
            }
            return Ok(None);
        };
        match &view {
            ArRingSendView::Shared { mr, offset } => {
                // Only DMA-BUF-synced MRs require `OwnedMr::write_bytes` (DMA_BUF_IOCTL_SYNC).
                // Regular memfd/shared MRs pack directly in-place with zero bounce copy.
                if !mr.is_dmabuf_synced()
                    && let Some(base) = mr.as_mut_ptr()
                {
                    // SAFETY: `op_lock` serializes TP2 AR staging; `view` eligibility verified
                    // the payload range is in bounds and 16-byte aligned.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(*offset), nbytes) };
                    pack_and_round_wire_floats_in_place(chunk, wire, dst);
                } else if nbytes <= 16 * 1024 {
                    let mut staged = [0u8; 16 * 1024];
                    pack_and_round_wire_floats_in_place(chunk, wire, &mut staged[..nbytes]);
                    mr.write_bytes(*offset, &staged[..nbytes])
                        .map_err(map_rdma_err)?;
                } else {
                    let mut staged = vec![0u8; nbytes];
                    pack_and_round_wire_floats_in_place(chunk, wire, &mut staged);
                    mr.write_bytes(*offset, &staged).map_err(map_rdma_err)?;
                }
            }
            ArRingSendView::Coherent { mr, offset } => {
                let base = mr.as_mut_ptr();
                // SAFETY: `op_lock` serializes TP2 AR staging; `view` eligibility verified
                // the payload range is in bounds and 16-byte aligned for the coherent host ring.
                let dst = unsafe { std::slice::from_raw_parts_mut(base.add(*offset), nbytes) };
                pack_and_round_wire_floats_in_place(chunk, wire, dst);
            }
        }
        Ok(Some(view))
    }

    /// True when this endpoint can use the direct zero-copy TP2 AR fast path for
    /// `send_mr[send_off..] -> peer recv slot`.
    #[inline]
    pub(super) fn tp2_zero_copy_ar_mr_eligible(&self, send_off: usize, nbytes: usize) -> bool {
        if self.world_size != 2 || nbytes == 0 || send_off > self.send_mr.len() {
            return false;
        }
        if !send_off.is_multiple_of(TP2_ZERO_COPY_AR_ALIGN)
            || !self.tp2_half_cap.is_multiple_of(TP2_ZERO_COPY_AR_ALIGN)
        {
            return false;
        }
        let send_len = self.send_mr.len() - send_off;
        let send_ptr = self.send_mr.as_ptr().wrapping_add(send_off);
        let recv_ptr = self.recv_mr.as_ptr();
        tp2_zero_copy_ar_eligible(
            self.world_size,
            nbytes,
            send_ptr,
            send_len,
            recv_ptr,
            self.tp2_half_cap,
            TP2_ZERO_COPY_AR_ALIGN,
        )
    }

    #[inline]
    pub(super) fn poll_send_and_recv_tp2_ar(
        &self,
        p: &PeerRdma,
        nbytes: usize,
        timeout: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        if self.tp2_zero_copy_ar_mr_eligible(0, nbytes) {
            Self::poll_send_and_recv_low_latency_with_sentinel(p, timeout, self.ar_ring_mailbox())
        } else {
            Self::poll_send_and_recv_with_sentinel(p, timeout, self.ar_ring_mailbox())
        }
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub fn exchange_peer_mr_no_refill(&self, nbytes: usize) -> Result<usize> {
        self.exchange_peer_mr_fast_or_full(0, nbytes)
    }

    /// Small `<= 2 MiB` TP2 AllReduce payloads use validated direct MR posting with a bounded
    /// low-latency poll; larger payloads or non-2-rank collectives use the existing full-MR path.
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub fn exchange_peer_mr_fast_or_full(&self, send_off: usize, nbytes: usize) -> Result<usize> {
        let fast = self.tp2_zero_copy_ar_mr_eligible(send_off, nbytes);
        self.exchange_peer_mr_inner(send_off, nbytes, fast, false)
    }

    /// Exchange direct MR range and consume/refill standing recv counters while holding `op_lock`.
    #[inline]
    pub fn exchange_peer_mr_fast_and_refill(
        &self,
        send_off: usize,
        nbytes: usize,
    ) -> Result<usize> {
        let fast = self.tp2_zero_copy_ar_mr_eligible(send_off, nbytes);
        self.exchange_peer_mr_inner(send_off, nbytes, fast, true)
    }

    /// Exchange `send_mr[send_off..send_off + nbytes]` into the peer's next ping-pong `recv_mr`
    /// slot without refilling standing recvs yet (enables overlapped GPU epilogue or Async Tile-TP).
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub fn exchange_peer_mr_at_offset(&self, send_off: usize, nbytes: usize) -> Result<usize> {
        self.exchange_peer_mr_fast_or_full(send_off, nbytes)
    }

    fn exchange_peer_mr_inner(
        &self,
        send_off: usize,
        nbytes: usize,
        fast_zero_copy: bool,
        refill_imm_recv: bool,
    ) -> Result<usize> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_mr_at_offset requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            return Ok(0);
        }
        let peer_rank = 1 - self.rank;
        let p = self.peer(peer_rank)?;
        let half_cap = self.tp2_half_cap;
        if send_off.saturating_add(nbytes) > self.send_mr.len() || nbytes > half_cap {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_mr_at_offset off={send_off} len={nbytes} exceeds MR send={} half_recv={half_cap}",
                self.send_mr.len()
            )));
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.next_pingpong_offset(half_cap);
        let t0 = Instant::now();
        let wr_send = self.alloc_wr();
        p.ensure_send_healthy()?;
        // Direct MR slice posting: `send_mr` is already populated (GPU or host) and the peer
        // writes straight into our registered `recv_mr` slot without any host bounce copy.
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.send_mr,
            send_off..send_off + nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        if fast_zero_copy {
            Self::poll_send_and_recv_low_latency(p, Duration::from_secs(600))?;
        } else {
            Self::poll_send_and_recv(p, Duration::from_secs(600))?;
        }
        self.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        if refill_imm_recv {
            self.consume_and_refill_imm_recv(p)?;
        }
        Ok(remote_off)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub fn finish_imm_recv_refill(&self) -> Result<()> {
        if self.world_size != 2 {
            return Ok(());
        }
        let p = self.peer(1 - self.rank)?;
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let rem = decrement_posted_imm_recv(&p.posted_imm_recvs)?;
        if rem > self.standing_imm_refill_at {
            return Ok(());
        }
        self.refill_standing_imm_recvs(p, false)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub fn send_mr_raw(&self, dst_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        if nbytes > self.send_mr.len() {
            return Err(DistError::Unsupported(format!(
                "send_mr_raw len {nbytes} exceeds send_mr {}",
                self.send_mr.len()
            )));
        }
        let t0 = Instant::now();
        let p = self.peer(dst_rank)?;
        p.ensure_send_healthy()?;
        let wr = self.alloc_wr();
        p.qp.post_send(wr, &self.send_mr, 0..nbytes, tag)
            .map_err(map_rdma_err)?;
        Self::poll_one_blocking(p, true, Some(Duration::from_secs(300)), "usb4 send_mr_raw")?;
        self.stats
            .record(false, nbytes as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub fn recv_mr_raw(&self, src_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        if tag == 0 {
            return Err(DistError::Unsupported(
                "recv_mr_raw requires non-zero tag".into(),
            ));
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        if nbytes > self.recv_mr.len() {
            return Err(DistError::Unsupported(format!(
                "recv_mr_raw len {nbytes} exceeds recv_mr {}",
                self.recv_mr.len()
            )));
        }
        let t0 = Instant::now();
        let p = self.peer(src_rank)?;
        let wr = self.alloc_wr();
        p.qp.post_standing_recv(wr, &self.recv_mr, 0..nbytes, tag)
            .map_err(map_rdma_err)?;
        Self::poll_one_blocking(
            p,
            false,
            Some(Duration::from_secs(3600)),
            "usb4 recv_mr_raw",
        )?;
        self.stats
            .record(false, 0, nbytes as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    #[inline]
    pub(super) fn consume_and_refill_imm_recv(&self, p: &PeerRdma) -> Result<()> {
        let rem = decrement_posted_imm_recv(&p.posted_imm_recvs)?;
        if rem <= self.standing_imm_refill_at {
            self.refill_standing_imm_recvs(p, false)?;
        }
        Ok(())
    }

    pub(super) fn refill_standing_imm_recvs(&self, p: &PeerRdma, initial: bool) -> Result<()> {
        let mut posted = p.posted_imm_recvs.load(Ordering::Relaxed);
        while posted < self.standing_imm_recvs {
            let wr = self.alloc_wr();
            match p.qp.post_standing_recv(wr, &self.recv_mr, 0..0, 0) {
                Ok(()) => posted += 1,
                Err(usb4_rdma_core::Error::Exhausted) if !initial || posted > 0 => break,
                Err(err) => return Err(map_rdma_err(err)),
            }
        }
        p.posted_imm_recvs.store(posted, Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    pub(super) fn alloc_wr(&self) -> u64 {
        self.next_wr_id.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn next_pingpong_offset(&self, half_cap: usize) -> usize {
        let slot = (self.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        slot * half_cap
    }

    #[inline]
    pub(super) fn peer(&self, r: usize) -> Result<&PeerRdma> {
        self.peers
            .get(r)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| DistError::InvalidArg(format!("no usb4 peer rank {r}")))
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) fn send_mr_slice_mut(&self, len: usize) -> Result<&mut [u8]> {
        if len > self.send_mr.len() {
            return Err(DistError::InvalidArg(format!(
                "send len {len} exceeds send_mr {}",
                self.send_mr.len()
            )));
        }
        let ptr = self
            .send_mr
            .as_mut_ptr()
            .ok_or_else(|| DistError::Protocol("send_mr not writable".into()))?;
        // SAFETY: `send_mr` is exclusively owned for synchronous collective/send packing
        // before posting RDMA and `len <= self.send_mr.len()`.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub(super) fn recv_mr_slice(&self, offset: usize, len: usize) -> Result<&[u8]> {
        if offset.saturating_add(len) > self.recv_mr.len() {
            return Err(DistError::InvalidArg("recv_mr slice out of bounds".into()));
        }
        let ptr = self.recv_mr.as_ptr();
        // SAFETY: `recv_mr` has completed inbound RDMA write / recv before reading.
        Ok(unsafe { std::slice::from_raw_parts(ptr.add(offset), len) })
    }

    pub(super) fn poll_send_and_recv(
        p: &PeerRdma,
        timeout: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        Self::poll_send_and_recv_with_sentinel(p, timeout, None)
    }

    pub(super) fn poll_send_and_recv_with_sentinel(
        p: &PeerRdma,
        timeout: Duration,
        sentinel: Option<&TimeoutMailboxAbi>,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        Self::poll_send_and_recv_inner(p, timeout, sentinel, resolve_spin_budget())
    }

    pub(super) fn poll_send_and_recv_low_latency_with_sentinel(
        p: &PeerRdma,
        timeout: Duration,
        sentinel: Option<&TimeoutMailboxAbi>,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        let spin_budget = resolve_spin_budget().min(FAST_AR_POLL_SPIN_BUDGET);
        Self::poll_send_and_recv_inner(p, timeout, sentinel, spin_budget)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn poll_send_and_recv_low_latency(
        p: &PeerRdma,
        timeout: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        Self::poll_send_and_recv_low_latency_with_sentinel(p, timeout, None)
    }

    fn poll_send_and_recv_inner(
        p: &PeerRdma,
        timeout: Duration,
        sentinel: Option<&TimeoutMailboxAbi>,
        spin_budget: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        if let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error) {
            p.mark_send_poisoned();
            return Err(err);
        }
        let mut s_done: Option<WorkCompletion> = p.pop_overflow_send();
        let mut r_done: Option<WorkCompletion> = p.pop_overflow_recv();
        if let (Some(sw), Some(rw)) = (s_done, r_done) {
            let sw = check_wc(sw, "rdma_write_imm send").inspect_err(|_| p.mark_send_poisoned())?;
            let rw = check_wc(rw, "rdma_write_imm recv").inspect_err(|_| p.mark_send_poisoned())?;
            return Ok((sw, rw));
        }
        let start = Instant::now();
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];

        loop {
            let n =
                p.cq.poll(&mut batch)
                    .map_err(map_rdma_err)
                    .inspect_err(|_| p.mark_send_poisoned())?;
            for wc in batch.iter().copied().take(n) {
                if is_send_opcode(wc.opcode) {
                    if s_done.is_none() {
                        s_done = Some(wc);
                    } else {
                        p.push_overflow(wc);
                    }
                } else if r_done.is_none() {
                    r_done = Some(wc);
                } else {
                    p.push_overflow(wc);
                }
            }
            if let (Some(sw), Some(rw)) = (s_done, r_done) {
                if let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error) {
                    p.mark_send_poisoned();
                    return Err(err);
                }
                let sw =
                    check_wc(sw, "rdma_write_imm send").inspect_err(|_| p.mark_send_poisoned())?;
                let rw =
                    check_wc(rw, "rdma_write_imm recv").inspect_err(|_| p.mark_send_poisoned())?;
                return Ok((sw, rw));
            }
            spins = spins.wrapping_add(1);
            // Bounded sentinel check every 16 spins (acquire-loaded coherent mailbox).
            if (spins & 15) == 0
                && let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error)
            {
                p.mark_send_poisoned();
                return Err(err);
            }
            if (spins & 31) == 0 {
                let elapsed = start.elapsed();
                if elapsed >= timeout {
                    p.mark_send_poisoned();
                    return Err(DistError::Timeout(
                        "usb4-rdma collective poll timed out".into(),
                    ));
                }
                match escalating_backoff(elapsed, spin_budget) {
                    BackoffAction::Spin => {}
                    BackoffAction::Yield => std::thread::yield_now(),
                    BackoffAction::Sleep(delay) => std::thread::sleep(delay),
                }
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn poll_one_blocking(
        p: &PeerRdma,
        expect_send: bool,
        timeout: Option<Duration>,
        what: &str,
    ) -> Result<WorkCompletion> {
        Self::poll_one_blocking_with_sentinel(p, expect_send, timeout, what, None)
    }

    pub(super) fn poll_one_blocking_with_sentinel(
        p: &PeerRdma,
        expect_send: bool,
        timeout: Option<Duration>,
        what: &str,
        sentinel: Option<&TimeoutMailboxAbi>,
    ) -> Result<WorkCompletion> {
        let poison_if_send = |p: &PeerRdma| {
            if expect_send {
                p.mark_send_poisoned();
            }
        };
        if let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error) {
            poison_if_send(p);
            return Err(err);
        }
        if let Some(wc) = if expect_send {
            p.pop_overflow_send()
        } else {
            p.pop_overflow_recv()
        } {
            return check_wc(wc, what).inspect_err(|_| poison_if_send(p));
        }
        let start = Instant::now();
        let spin_budget = resolve_spin_budget();
        let idle_sleep = resolve_idle_sleep();
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];
        loop {
            let n =
                p.cq.poll(&mut batch)
                    .map_err(map_rdma_err)
                    .inspect_err(|_| poison_if_send(p))?;
            let mut matched: Option<WorkCompletion> = None;
            for wc in batch.iter().copied().take(n) {
                if matched.is_none() && is_send_opcode(wc.opcode) == expect_send {
                    matched = Some(wc);
                } else {
                    p.push_overflow(wc);
                }
            }
            if let Some(wc) = matched {
                if let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error) {
                    poison_if_send(p);
                    return Err(err);
                }
                return check_wc(wc, what).inspect_err(|_| poison_if_send(p));
            }
            spins = spins.wrapping_add(1);
            if (spins & 15) == 0
                && let Some(err) = sentinel.and_then(TimeoutMailboxAbi::check_error)
            {
                poison_if_send(p);
                return Err(err);
            }
            if (spins & 31) == 0 {
                let elapsed = start.elapsed();
                if let Some(limit) = timeout
                    && elapsed >= limit
                {
                    poison_if_send(p);
                    return Err(DistError::Timeout(format!("{what} timed out")));
                }
                let action = if elapsed >= spin_budget {
                    if timeout.is_none()
                        || timeout.is_some_and(|limit| limit >= Duration::from_secs(1))
                    {
                        BackoffAction::Sleep(idle_sleep)
                    } else {
                        escalating_backoff(elapsed, spin_budget)
                    }
                } else {
                    BackoffAction::Spin
                };
                match action {
                    BackoffAction::Spin => {}
                    BackoffAction::Yield => std::thread::yield_now(),
                    BackoffAction::Sleep(delay) => std::thread::sleep(delay),
                }
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn recv_bytes_with_timeout(
        &self,
        src_rank: usize,
        tag: u64,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<()> {
        let t0 = Instant::now();
        let p = self.peer(src_rank)?;
        let cap = self.recv_mr.len();
        let mut off = 0usize;
        while off < buf.len() {
            let chunk = (buf.len() - off).min(cap);
            let wr = self.alloc_wr();
            p.qp.post_standing_recv(wr, &self.recv_mr, 0..chunk, tag)
                .map_err(map_rdma_err)?;
            Self::poll_one_blocking(p, false, timeout, "usb4 recv")?;
            buf[off..off + chunk].copy_from_slice(self.recv_mr_slice(0, chunk)?);
            off += chunk;
        }
        self.stats
            .record(false, 0, buf.len() as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherent_ar_ring_cap_matches_rdma_side() {
        assert_eq!(MAX_COHERENT_AR_RING_BYTES, 2 * 1024 * 1024);
        assert!(MAX_COHERENT_AR_RING_BYTES.is_multiple_of(TP2_ZERO_COPY_AR_ALIGN));
    }

    #[test]
    fn tp2_zero_copy_ar_fast_path_eligibility() {
        let send = 0x1000_0000usize as *const u8;
        let recv = 0x2000_0000usize as *const u8;
        let cap = MAX_COHERENT_AR_RING_BYTES;

        for nbytes in [1usize, 10 * 1024, 14 * 1024, 1024 * 1024, cap] {
            assert!(
                tp2_zero_copy_ar_eligible(2, nbytes, send, cap, recv, cap, 16),
                "expected {nbytes} B TP2 payload to be eligible"
            );
        }
        // Reject: non-TP2 world sizes.
        assert!(!tp2_zero_copy_ar_eligible(1, 8, send, cap, recv, cap, 16));
        assert!(!tp2_zero_copy_ar_eligible(3, 8, send, cap, recv, cap, 16));
        // Reject: zero or over-cap payloads.
        assert!(!tp2_zero_copy_ar_eligible(2, 0, send, cap, recv, cap, 16));
        assert!(!tp2_zero_copy_ar_eligible(
            2,
            cap + 1,
            send,
            cap + 1,
            recv,
            cap + 1,
            16
        ));
        // Reject: bounds not covered by send/recv MRs.
        assert!(!tp2_zero_copy_ar_eligible(
            2, 1024, send, 1023, recv, cap, 16
        ));
        assert!(!tp2_zero_copy_ar_eligible(
            2, 1024, send, cap, recv, 1023, 16
        ));
        // Reject: null/misaligned pointers and bad alignment arguments.
        assert!(!tp2_zero_copy_ar_eligible(
            2,
            8,
            std::ptr::null(),
            cap,
            recv,
            cap,
            16
        ));
        assert!(!tp2_zero_copy_ar_eligible(
            2,
            8,
            send,
            cap,
            std::ptr::null(),
            cap,
            16
        ));
        assert!(!tp2_zero_copy_ar_eligible(2, 8, send, cap, recv, cap, 0));
        assert!(!tp2_zero_copy_ar_eligible(2, 8, send, cap, recv, cap, 3));
        assert!(!tp2_zero_copy_ar_eligible(
            2,
            8,
            (0x1000_0001usize) as *const u8,
            cap,
            recv,
            cap,
            16
        ));
        assert!(!tp2_zero_copy_ar_eligible(
            2,
            8,
            send,
            cap,
            (0x2000_0004usize) as *const u8,
            cap,
            16
        ));
        assert!(tp2_zero_copy_ar_eligible(
            2,
            8,
            0x1000_0008usize as *const u8,
            cap,
            0x2000_0018usize as *const u8,
            cap,
            8
        ));
    }

    #[test]
    fn timeout_mailbox_abi_layout_and_error_mapping() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(align_of::<TimeoutMailboxAbi>(), 64);
        assert_eq!(size_of::<TimeoutMailboxAbi>(), 64);
        assert_eq!(offset_of!(TimeoutMailboxAbi, status), 0);
        assert_eq!(offset_of!(TimeoutMailboxAbi, error_code), 4);
        assert_eq!(offset_of!(TimeoutMailboxAbi, timeout_count), 8);
        assert_eq!(offset_of!(TimeoutMailboxAbi, _pad0), 12);
        assert_eq!(offset_of!(TimeoutMailboxAbi, last_seq), 16);
        assert_eq!(offset_of!(TimeoutMailboxAbi, last_elapsed_cycles), 24);
        assert_eq!(offset_of!(TimeoutMailboxAbi, _reserved), 32);

        let mb = TimeoutMailboxAbi::new();
        assert!(mb.check_error().is_none());
        mb.status.store(MAILBOX_STATUS_WAITING, Ordering::Release);
        assert!(mb.check_error().is_none());

        mb.error_code
            .store(MAILBOX_ERR_WAIT_TIMEOUT, Ordering::Release);
        // Must NOT trigger before terminal `status` is release-published.
        assert!(mb.check_error().is_none());
        mb.last_seq.store(17, Ordering::Release);
        mb.last_elapsed_cycles.store(5_000_123, Ordering::Release);
        mb.timeout_count.store(1, Ordering::Release);
        mb.status.store(MAILBOX_STATUS_TIMEOUT, Ordering::Release);
        let err = mb.check_error().expect("timeout must map to DistError");
        assert!(matches!(err, DistError::Timeout(_)));
        let msg = err.to_string();
        assert!(msg.contains("seq=17"), "unexpected timeout message: {msg}");
        assert!(msg.contains("elapsed_cycles=5000123"), "unexpected: {msg}");

        let mb_err = TimeoutMailboxAbi::new();
        mb_err.status.store(MAILBOX_STATUS_ERROR, Ordering::Release);
        mb_err.error_code.store(2, Ordering::Release);
        assert!(matches!(mb_err.check_error(), Some(DistError::Protocol(_))));

        let unknown = TimeoutMailboxAbi::new();
        unknown.status.store(77, Ordering::Release);
        assert!(matches!(
            unknown.check_error(),
            Some(DistError::Protocol(_))
        ));

        assert!(FAST_AR_POLL_SPIN_BUDGET >= Duration::from_millis(5));
        assert!(FAST_AR_POLL_SPIN_BUDGET <= Duration::from_millis(50));
    }

    #[test]
    fn tp2_ar_ring_send_range_enforces_cap_alignment_and_bounds() {
        let ring = vec![0u128; 16];
        let ring_ptr = ring.as_ptr().cast::<u8>();
        let ring_len = ring.len() * std::mem::size_of::<u128>();
        let recv = 0x2000_0000usize as *const u8;
        let align = TP2_ZERO_COPY_AR_ALIGN;
        let cap = MAX_COHERENT_AR_RING_BYTES;

        let (offset, available) =
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, 64, recv, cap, align)
                .expect("aligned ring payload should be eligible");
        assert_eq!(offset, 64);
        assert_eq!(available, ring_len - 64);
        assert!(
            tp2_ar_ring_send_range_eligible(2, 1, ring_ptr, ring_len, 64, recv, cap, align)
                .is_some()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(2, 192, ring_ptr, ring_len, 64, recv, cap, align)
                .is_some()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(2, 193, ring_ptr, ring_len, 64, recv, cap, align)
                .is_none()
        );
        // Cap applies to payload size even when the ring advertises more room.
        assert!(
            tp2_ar_ring_send_range_eligible(2, cap, ring_ptr, cap + 64, 64, recv, cap, align)
                .is_some()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(
                2,
                cap + 1,
                ring_ptr,
                cap + 128,
                64,
                recv,
                cap + 1,
                align,
            )
            .is_none()
        );
        // Reject zero payload, non-TP2 world sizes, and undersized recv slots.
        assert!(
            tp2_ar_ring_send_range_eligible(2, 0, ring_ptr, ring_len, 64, recv, cap, align)
                .is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(1, 8, ring_ptr, ring_len, 64, recv, cap, align)
                .is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(3, 8, ring_ptr, ring_len, 64, recv, cap, align)
                .is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, 64, recv, 4, align).is_none()
        );
        // Reject misaligned payload offsets, misaligned base/recv pointers, and bad align.
        assert!(
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, 63, recv, cap, align)
                .is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, 128, recv, cap, 0).is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, 128, recv, cap, 3).is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(
                2,
                8,
                ring_ptr.wrapping_add(1),
                ring_len,
                64,
                recv,
                cap,
                align,
            )
            .is_none()
        );
        assert!(
            tp2_ar_ring_send_range_eligible(
                2,
                8,
                ring_ptr,
                ring_len,
                64,
                (0x2000_0004usize) as *const u8,
                cap,
                align,
            )
            .is_none()
        );
        // Reject payload offsets past the ring end.
        assert!(
            tp2_ar_ring_send_range_eligible(2, 8, ring_ptr, ring_len, ring_len, recv, cap, align)
                .is_none()
        );
    }

    #[test]
    fn tp2_ar_ring_staging_preserves_exact_f32_sum() {
        let mut local = vec![1.5f32, -2.25, 3.0, 0.0];
        let peer = vec![2.5f32, 4.25, -1.0, 0.0];
        let wire = WireDType::F32;
        let nbytes = local.len() * wire_elem_bytes(wire);
        let mut ring = vec![0u128; 256];
        let ring_ptr = ring.as_mut_ptr().cast::<u8>();
        let ring_len = ring.len() * std::mem::size_of::<u128>();
        let recv_ptr = 0x2000_0000usize as *const u8;
        let (offset, available) = tp2_ar_ring_send_range_eligible(
            2,
            nbytes,
            ring_ptr,
            ring_len,
            AR_RING_MAILBOX_BYTES,
            recv_ptr,
            2048,
            TP2_ZERO_COPY_AR_ALIGN,
        )
        .expect("ring payload eligible");
        assert_eq!(offset, AR_RING_MAILBOX_BYTES);
        assert!(available >= nbytes);

        // SAFETY: offset/nbytes were bounds-checked by the eligibility helper above.
        let staged = unsafe { std::slice::from_raw_parts_mut(ring_ptr.add(offset), nbytes) };
        pack_and_round_wire_floats_in_place(&mut local, wire, staged);
        let mut staged_f32 = vec![0.0f32; local.len()];
        unpack_wire_floats(staged, wire, &mut staged_f32);
        assert_eq!(staged_f32, vec![1.5, -2.25, 3.0, 0.0]);

        let mut peer_wire = vec![0u8; nbytes];
        let mut peer_rounded = peer;
        pack_and_round_wire_floats_in_place(&mut peer_rounded, wire, &mut peer_wire);
        add_wire_floats(&peer_wire, wire, &mut local);
        assert_eq!(local, vec![4.0, 2.0, 2.0, 0.0]);
    }
}
