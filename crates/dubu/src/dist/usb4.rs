use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use usb4_rdma_core::{
    AccessFlags, CompletionQueue, Context, EndpointHandle, OwnedMr, ProtectionDomain, QueuePair,
    WcOpcode, WcStatus, WorkCompletion,
};

use crate::dist::bootstrap::{BootstrapCtrl, BootstrapPeer, exchange_peers_with_ctrl};
use crate::dist::{
    AtomicCommStats, CommBackend, CommStats, DistError, NodeCapability, Result, WireDType,
    add_wire_floats, decode_cmd_frame_len, encode_argmax_pair, pack_argmax_batch, pack_wire_floats,
    peer_slot_layout, peer_slot_offset, reduce_argmax_batch, reduce_argmax_pair,
    sum_bf16_slices_to_bf16, unpack_wire_floats, validate_argmax_batch, wire_elem_bytes,
};

const DEFAULT_MR_BYTES: usize = 48 * 1024 * 1024;
const CTRL_TAG_BASE: u64 = 0x554D_4100_0000_0000;
const STANDING_IMM_RECVS: u32 = 6;
const STANDING_IMM_REFILL_AT: u32 = 3;

#[inline]
fn resolve_standing_imm_watermarks() -> (u32, u32) {
    let recvs = std::env::var("DUBU_USB4_STANDING_RECVS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(2, 64))
        .unwrap_or(STANDING_IMM_RECVS);
    let refill_at = std::env::var("DUBU_USB4_STANDING_REFILL_AT")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(1, recvs - 1))
        .unwrap_or_else(|| STANDING_IMM_REFILL_AT.min(recvs - 1).max(1));
    (recvs, refill_at)
}

#[inline]
fn is_send_opcode(op: WcOpcode) -> bool {
    matches!(
        op,
        WcOpcode::Send | WcOpcode::RdmaWrite | WcOpcode::RdmaRead
    )
}

#[inline]
fn empty_wc() -> WorkCompletion {
    WorkCompletion {
        wr_id: 0,
        status: WcStatus::Success,
        opcode: WcOpcode::Send,
        byte_len: 0,
        tag_or_imm: 0,
        has_imm: false,
        qp_id: 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MrKey {
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
}

fn fast_mr_registry() -> &'static Mutex<HashMap<MrKey, Weak<Usb4Inner>>> {
    static REG: OnceLock<Mutex<HashMap<MrKey, Weak<Usb4Inner>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

struct PeerRdma {
    qp: QueuePair,
    /// Single shared CQ bound to both send and recv sides of `qp` so one `poll(&mut [wc; 4])`
    /// drives progress and drains both `RdmaWrite` + `RecvRdmaWithImm` under a single lock.
    cq: CompletionQueue,
    has_overflow_send: AtomicBool,
    has_overflow_recv: AtomicBool,
    overflow_send: Mutex<VecDeque<WorkCompletion>>,
    overflow_recv: Mutex<VecDeque<WorkCompletion>>,
    remote_rkey: u64,
    remote_mr_len: usize,
    posted_imm_recvs: AtomicU32,
}

impl PeerRdma {
    fn new(qp: QueuePair, cq: CompletionQueue, remote_rkey: u64, remote_mr_len: usize) -> Self {
        Self {
            qp,
            cq,
            has_overflow_send: AtomicBool::new(false),
            has_overflow_recv: AtomicBool::new(false),
            overflow_send: Mutex::new(VecDeque::new()),
            overflow_recv: Mutex::new(VecDeque::new()),
            remote_rkey,
            remote_mr_len,
            posted_imm_recvs: AtomicU32::new(0),
        }
    }

    #[inline]
    fn push_overflow(&self, wc: WorkCompletion) {
        if is_send_opcode(wc.opcode) {
            if let Ok(mut q) = self.overflow_send.lock() {
                q.push_back(wc);
                self.has_overflow_send.store(true, Ordering::Release);
            }
        } else if let Ok(mut q) = self.overflow_recv.lock() {
            q.push_back(wc);
            self.has_overflow_recv.store(true, Ordering::Release);
        }
    }

    #[inline]
    fn pop_overflow_send(&self) -> Option<WorkCompletion> {
        if !self.has_overflow_send.load(Ordering::Acquire) {
            return None;
        }
        let mut q = self.overflow_send.lock().ok()?;
        let wc = q.pop_front();
        if q.is_empty() {
            self.has_overflow_send.store(false, Ordering::Release);
        }
        wc
    }

    #[inline]
    fn pop_overflow_recv(&self) -> Option<WorkCompletion> {
        if !self.has_overflow_recv.load(Ordering::Acquire) {
            return None;
        }
        let mut q = self.overflow_recv.lock().ok()?;
        let wc = q.pop_front();
        if q.is_empty() {
            self.has_overflow_recv.store(false, Ordering::Release);
        }
        wc
    }
}

pub(crate) struct Usb4Inner {
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    rank: usize,
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    world_size: usize,
    _ctx: Context,
    _pd: ProtectionDomain,
    send_mr: OwnedMr,
    recv_mr: OwnedMr,
    peers: Vec<Option<PeerRdma>>,
    tp2_half_cap: usize,
    standing_imm_recvs: u32,
    standing_imm_refill_at: u32,
    next_wr_id: AtomicU64,
    recv_slot: AtomicU64,
    op_lock: Mutex<()>,
    stats: AtomicCommStats,
    mr_key: Option<MrKey>,
}

// SAFETY: `Usb4Inner` synchronizes all mutable QP/MR access via `op_lock` and atomics,
// matching `Usb4Comm`'s existing `Send + Sync` guarantees.
unsafe impl Send for Usb4Inner {}
unsafe impl Sync for Usb4Inner {}

impl Drop for Usb4Inner {
    fn drop(&mut self) {
        if let Some(key) = self.mr_key.take() {
            if let Ok(mut reg) = fast_mr_registry().lock()
                && reg.get(&key).is_some_and(|w| w.strong_count() == 0)
            {
                reg.remove(&key);
            }
            #[cfg(all(feature = "hip", target_os = "linux"))]
            crate::kernels::hiprtc::unregister_rdma_mr(
                key.send_hptr,
                key.send_len,
                key.recv_hptr,
                key.recv_len,
            );
        }
    }
}

/// Zero-copy `usb4-rdma-core` collective & point-to-point communication backend.
///
/// Uses persistent daemon-shared `OwnedMr` regions (`memfd`) and full-duplex
/// one-sided `RDMA_WRITE_WITH_IMM` for AllReduce / AllGather plus tagged `SEND`/`RECV`
/// for control broadcasts and pipeline point-to-point frames.
pub struct Usb4Comm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    inner: Arc<Usb4Inner>,
    capabilities: Vec<NodeCapability>,
    ctrl: BootstrapCtrl,
}

fn map_rdma_err(err: usb4_rdma_core::Error) -> DistError {
    DistError::Protocol(format!("usb4-rdma error: {err}"))
}

fn check_wc(wc: WorkCompletion, what: &str) -> Result<WorkCompletion> {
    if wc.status == WcStatus::Success {
        Ok(wc)
    } else {
        Err(DistError::Protocol(format!(
            "{what} failed with status {:?}",
            wc.status
        )))
    }
}

impl Usb4Comm {
    pub fn connect(
        rank: usize,
        world_size: usize,
        socket_path: &str,
        bootstrap_addr: &str,
        wire: WireDType,
    ) -> Result<Self> {
        Self::connect_with_capability(rank, world_size, socket_path, bootstrap_addr, wire, None)
    }

    pub fn connect_with_capability(
        rank: usize,
        world_size: usize,
        socket_path: &str,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        let mr_bytes = std::env::var("DUBU_RDMA_MR_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64 * 1024)
            .unwrap_or(DEFAULT_MR_BYTES);

        let ctx = Context::open(socket_path).map_err(map_rdma_err)?;
        let pd = ctx.alloc_pd();
        let access = AccessFlags::LOCAL_READ
            | AccessFlags::LOCAL_WRITE
            | AccessFlags::REMOTE_READ
            | AccessFlags::REMOTE_WRITE;
        let send_mr = pd.alloc_mr(mr_bytes, access).map_err(map_rdma_err)?;
        let recv_mr = pd.alloc_mr(mr_bytes, access).map_err(map_rdma_err)?;
        let listener = pd.listen().map_err(map_rdma_err)?;
        let local_handle = listener.handle();

        let advertised_cap = local_cap.map(|mut c| {
            c.has_usb4_rdma = true;
            c
        });
        let (all_peers, ctrl) = exchange_peers_with_ctrl(
            rank,
            world_size,
            bootstrap_addr,
            BootstrapPeer {
                rank,
                endpoint_handle: local_handle.to_bytes(),
                mr_rkey: recv_mr.rkey(),
                mr_len: recv_mr.len() as u64,
                tcp_addr: String::new(),
                capability: advertised_cap,
            },
        )?;

        let capabilities: Vec<NodeCapability> = if all_peers.iter().all(|p| p.capability.is_some())
        {
            all_peers
                .iter()
                .filter_map(|p| p.capability.clone())
                .collect()
        } else {
            Vec::new()
        };

        let mut peers: Vec<Option<PeerRdma>> = (0..world_size).map(|_| None).collect();

        // Establish full-mesh QPs deterministically:
        // lower rank initiates connect() to higher rank's listener.
        for peer in &all_peers {
            if peer.rank > rank {
                let cq = ctx.create_cq().map_err(map_rdma_err)?;
                let remote_handle =
                    EndpointHandle::from_bytes(&peer.endpoint_handle).map_err(map_rdma_err)?;
                let qp = pd.connect(&remote_handle, &cq, &cq).map_err(map_rdma_err)?;
                // Send local rank ID so acceptor maps QP -> peer rank unambiguously.
                let mut rank_buf = [0u8; 4];
                rank_buf.copy_from_slice(&(rank as u32).to_le_bytes());
                send_mr.write_bytes(0, &rank_buf).map_err(map_rdma_err)?;
                qp.post_send(1, &send_mr, 0..4, CTRL_TAG_BASE)
                    .map_err(map_rdma_err)?;
                check_wc(
                    cq.poll_blocking(Duration::from_secs(15))
                        .map_err(map_rdma_err)?,
                    "handshake send",
                )?;
                peers[peer.rank] = Some(PeerRdma::new(qp, cq, peer.mr_rkey, peer.mr_len as usize));
            }
        }

        for _ in 0..rank {
            let cq = ctx.create_cq().map_err(map_rdma_err)?;
            let qp = listener
                .accept(&cq, &cq, Duration::from_secs(30))
                .map_err(map_rdma_err)?;
            qp.post_recv(1, &recv_mr, 0..4, CTRL_TAG_BASE)
                .map_err(map_rdma_err)?;
            check_wc(
                cq.poll_blocking(Duration::from_secs(15))
                    .map_err(map_rdma_err)?,
                "handshake recv",
            )?;
            let mut rank_buf = [0u8; 4];
            recv_mr.read_bytes(0, &mut rank_buf).map_err(map_rdma_err)?;
            let peer_rank = u32::from_le_bytes(rank_buf) as usize;
            let p_info = all_peers
                .get(peer_rank)
                .ok_or_else(|| DistError::Protocol(format!("invalid peer rank {peer_rank}")))?;
            peers[peer_rank] = Some(PeerRdma::new(
                qp,
                cq,
                p_info.mr_rkey,
                p_info.mr_len as usize,
            ));
        }

        drop(listener);

        let mr_key = (world_size == 2)
            .then(|| {
                let sp = send_mr.as_mut_ptr()?;
                Some(MrKey {
                    send_hptr: sp as usize,
                    send_len: send_mr.len(),
                    recv_hptr: recv_mr.as_ptr() as usize,
                    recv_len: recv_mr.len(),
                })
            })
            .flatten();

        let tp2_half_cap = if world_size == 2 {
            peers
                .get(1 - rank)
                .and_then(|p| p.as_ref())
                .map(|p| recv_mr.len().min(p.remote_mr_len) / 2)
                .unwrap_or(0)
        } else {
            0
        };
        let (standing_imm_recvs, standing_imm_refill_at) = resolve_standing_imm_watermarks();

        let inner = Arc::new(Usb4Inner {
            rank,
            world_size,
            _ctx: ctx,
            _pd: pd,
            send_mr,
            recv_mr,
            peers,
            tp2_half_cap,
            standing_imm_recvs,
            standing_imm_refill_at,
            next_wr_id: AtomicU64::new(10),
            recv_slot: AtomicU64::new(0),
            op_lock: Mutex::new(()),
            stats: AtomicCommStats::default(),
            mr_key,
        });
        if let Some(key) = mr_key {
            let mut reg = fast_mr_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.retain(|_, w| w.strong_count() > 0);
            reg.insert(key, Arc::downgrade(&inner));
        }

        let comm = Self {
            rank,
            world_size,
            wire,
            inner,
            capabilities,
            ctrl,
        };
        for peer_rank in 0..comm.world_size {
            if peer_rank != comm.rank
                && let Some(p) = comm.inner.peers[peer_rank].as_ref()
            {
                comm.inner.refill_standing_imm_recvs(p, true)?;
            }
        }
        comm.barrier()?;
        Ok(comm)
    }

    /// Look up the live `Usb4Inner` owning the given `(send_hptr, send_len, recv_hptr, recv_len)`
    /// mapping so `&dyn CommBackend` callers can use zero-copy HIPRTC RDMA without trait changes.
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn lookup_fast_handle(
        ptrs: (*mut u8, usize, *const u8, usize),
    ) -> Option<Arc<Usb4Inner>> {
        let key = MrKey {
            send_hptr: ptrs.0 as usize,
            send_len: ptrs.1,
            recv_hptr: ptrs.2 as usize,
            recv_len: ptrs.3,
        };
        let reg = fast_mr_registry().lock().ok()?;
        reg.get(&key)?.upgrade()
    }
}

impl Usb4Inner {
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn exchange_peer_mr_no_refill(&self, nbytes: usize) -> Result<usize> {
        self.exchange_peer_mr_at_offset(0, nbytes)
    }

    /// Exchange `send_mr[send_off..send_off + nbytes]` into the peer's next ping-pong `recv_mr`
    /// slot without refilling standing recvs yet (enables overlapped GPU epilogue or Async Tile-TP).
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn exchange_peer_mr_at_offset(
        &self,
        send_off: usize,
        nbytes: usize,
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
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.send_mr,
            send_off..send_off + nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Self::poll_send_and_recv(p, Duration::from_secs(600))?;
        self.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        Ok(remote_off)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn finish_imm_recv_refill(&self) -> Result<()> {
        if self.world_size != 2 {
            return Ok(());
        }
        let p = self.peer(1 - self.rank)?;
        let prev = p.posted_imm_recvs.fetch_sub(1, Ordering::Relaxed);
        let rem = prev.saturating_sub(1);
        if rem > self.standing_imm_refill_at {
            return Ok(());
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        self.refill_standing_imm_recvs(p, false)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn send_mr_raw(&self, dst_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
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
        let wr = self.alloc_wr();
        p.qp.post_send(wr, &self.send_mr, 0..nbytes, tag)
            .map_err(map_rdma_err)?;
        Self::poll_one_blocking(p, true, Some(Duration::from_secs(300)), "usb4 send_mr_raw")?;
        self.stats
            .record(false, nbytes as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recv_mr_raw(&self, src_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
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
    fn consume_and_refill_imm_recv(&self, p: &PeerRdma) -> Result<()> {
        let prev = p.posted_imm_recvs.fetch_sub(1, Ordering::Relaxed);
        let rem = prev.saturating_sub(1);
        if rem <= self.standing_imm_refill_at {
            self.refill_standing_imm_recvs(p, false)?;
        }
        Ok(())
    }

    fn refill_standing_imm_recvs(&self, p: &PeerRdma, initial: bool) -> Result<()> {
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
    fn alloc_wr(&self) -> u64 {
        self.next_wr_id.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    fn next_pingpong_offset(&self, half_cap: usize) -> usize {
        let slot = (self.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        slot * half_cap
    }

    #[inline]
    fn peer(&self, r: usize) -> Result<&PeerRdma> {
        self.peers
            .get(r)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| DistError::InvalidArg(format!("no usb4 peer rank {r}")))
    }

    #[allow(clippy::mut_from_ref)]
    fn send_mr_slice_mut(&self, len: usize) -> Result<&mut [u8]> {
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

    fn recv_mr_slice(&self, offset: usize, len: usize) -> Result<&[u8]> {
        if offset.saturating_add(len) > self.recv_mr.len() {
            return Err(DistError::InvalidArg("recv_mr slice out of bounds".into()));
        }
        let ptr = self.recv_mr.as_ptr();
        // SAFETY: `recv_mr` has completed inbound RDMA write / recv before reading.
        Ok(unsafe { std::slice::from_raw_parts(ptr.add(offset), len) })
    }

    fn poll_send_and_recv(
        p: &PeerRdma,
        timeout: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        let spin_budget = Duration::from_millis(50);
        let mut s_done: Option<WorkCompletion> = p.pop_overflow_send();
        let mut r_done: Option<WorkCompletion> = p.pop_overflow_recv();
        if let (Some(sw), Some(rw)) = (s_done, r_done) {
            return Ok((
                check_wc(sw, "rdma_write_imm send")?,
                check_wc(rw, "rdma_write_imm recv")?,
            ));
        }
        let mut start: Option<Instant> = None;
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];

        loop {
            let n = p.cq.poll(&mut batch).map_err(map_rdma_err)?;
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
                return Ok((
                    check_wc(sw, "rdma_write_imm send")?,
                    check_wc(rw, "rdma_write_imm recv")?,
                ));
            }
            spins = spins.wrapping_add(1);
            if (spins & 255) == 0 {
                let s = *start.get_or_insert_with(Instant::now);
                let elapsed = s.elapsed();
                if elapsed >= timeout {
                    return Err(DistError::Timeout(
                        "usb4-rdma collective poll timed out".into(),
                    ));
                }
                if elapsed >= spin_budget {
                    std::thread::sleep(Duration::from_micros(5));
                }
            }
            std::hint::spin_loop();
        }
    }

    fn poll_one_blocking(
        p: &PeerRdma,
        expect_send: bool,
        timeout: Option<Duration>,
        what: &str,
    ) -> Result<WorkCompletion> {
        if let Some(wc) = if expect_send {
            p.pop_overflow_send()
        } else {
            p.pop_overflow_recv()
        } {
            return check_wc(wc, what);
        }
        let mut start: Option<Instant> = None;
        let spin_budget = Duration::from_millis(50);
        let idle_backoff_threshold = Duration::from_secs(1);
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];
        loop {
            let n = p.cq.poll(&mut batch).map_err(map_rdma_err)?;
            let mut matched: Option<WorkCompletion> = None;
            for wc in batch.iter().copied().take(n) {
                if matched.is_none() && is_send_opcode(wc.opcode) == expect_send {
                    matched = Some(wc);
                } else {
                    p.push_overflow(wc);
                }
            }
            if let Some(wc) = matched {
                return check_wc(wc, what);
            }
            spins = spins.wrapping_add(1);
            if (spins & 255) == 0 {
                let s = *start.get_or_insert_with(Instant::now);
                let elapsed = s.elapsed();
                if let Some(limit) = timeout
                    && elapsed >= limit
                {
                    return Err(DistError::Timeout(format!("{what} timed out")));
                }
                if timeout.is_none() && elapsed >= idle_backoff_threshold {
                    std::thread::sleep(Duration::from_micros(250));
                } else if elapsed >= spin_budget {
                    std::thread::sleep(Duration::from_micros(5));
                }
            }
            std::hint::spin_loop();
        }
    }

    fn recv_bytes_with_timeout(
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

impl CommBackend for Usb4Comm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "usb4-rdma"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let elem_sz = wire_elem_bytes(self.wire);
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        let max_chunk_bytes = self.inner.send_mr.len().min(eff_cap);
        let max_chunk_elems = (max_chunk_bytes / elem_sz).max(1);

        let mut tx = 0u64;
        let mut rx = 0u64;

        if self.world_size == 2 {
            let peer_rank = 1 - self.rank;
            let p = self.inner.peer(peer_rank)?;
            for chunk in data.chunks_mut(max_chunk_elems) {
                let nbytes = chunk.len() * elem_sz;
                let remote_off = self.inner.next_pingpong_offset(half_cap);
                {
                    let smr = self.inner.send_mr_slice_mut(nbytes)?;
                    pack_wire_floats(chunk, self.wire, smr);
                }
                let wr_send = self.inner.alloc_wr();
                p.qp.post_rdma_write_imm(
                    wr_send,
                    &self.inner.send_mr,
                    0..nbytes,
                    p.remote_rkey,
                    remote_off as u64,
                    wr_send,
                )
                .map_err(map_rdma_err)?;

                // Overlap local BF16 round-trip unpack with RDMA wire flight.
                if self.wire != WireDType::F32 {
                    let smr = self.inner.send_mr_slice_mut(nbytes)?;
                    unpack_wire_floats(smr, self.wire, chunk);
                }

                Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
                let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
                add_wire_floats(rmr, self.wire, chunk);
                self.inner.consume_and_refill_imm_recv(p)?;
                tx += nbytes as u64;
                rx += nbytes as u64;
            }
        } else {
            // Full-mesh non-overlapping pairwise exchange for world_size >= 3 (2..8+ nodes).
            for chunk in data.chunks_mut(max_chunk_elems) {
                let nbytes = chunk.len() * elem_sz;
                let mut acc = vec![0.0f32; chunk.len()];
                {
                    let smr = self.inner.send_mr_slice_mut(nbytes)?;
                    pack_wire_floats(chunk, self.wire, smr);
                    if self.wire == WireDType::F32 {
                        acc.copy_from_slice(chunk);
                    } else {
                        unpack_wire_floats(smr, self.wire, &mut acc);
                    }
                }
                let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
                let remote_off = peer_slot_offset(self.rank, slot, slot_cap);
                for peer_rank in 0..self.world_size {
                    if peer_rank == self.rank {
                        continue;
                    }
                    let p = self.inner.peer(peer_rank)?;
                    let wr_send = self.inner.alloc_wr();
                    p.qp.post_rdma_write_imm(
                        wr_send,
                        &self.inner.send_mr,
                        0..nbytes,
                        p.remote_rkey,
                        remote_off as u64,
                        wr_send,
                    )
                    .map_err(map_rdma_err)?;
                }
                for peer_rank in 0..self.world_size {
                    if peer_rank == self.rank {
                        continue;
                    }
                    let p = self.inner.peer(peer_rank)?;
                    Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
                    let local_off = peer_slot_offset(peer_rank, slot, slot_cap);
                    let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
                    add_wire_floats(rmr, self.wire, &mut acc);
                    self.inner.consume_and_refill_imm_recv(p)?;
                    tx += nbytes as u64;
                    rx += nbytes as u64;
                }
                chunk.copy_from_slice(&acc);
            }
        }

        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        {
            let smr = self.inner.send_mr_slice_mut(8)?;
            smr.copy_from_slice(&encode_argmax_pair(val, idx));
        }
        let mut best_v = val;
        let mut best_i = idx;
        let mut tx = 0u64;
        let mut rx = 0u64;

        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..8,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, 8)?;
            reduce_argmax_pair(rmr, &mut best_v, &mut best_i);
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += 8;
            rx += 8;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok((best_v, best_i))
    }

    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        let n = validate_argmax_batch(vals, idxs, out)?;
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let nbytes = n * 8;
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            pack_argmax_batch(vals, idxs, out, smr);
        }
        let mut tx = 0u64;
        let mut rx = 0u64;
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        if nbytes > eff_cap {
            return Err(DistError::InvalidArg(format!(
                "all_reduce_argmax_batch payload {nbytes} exceeds recv slot {eff_cap}"
            )));
        }
        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
            reduce_argmax_batch(rmr, out);
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += nbytes as u64;
            rx += nbytes as u64;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let n = send.len();
        if recv.len() != n * self.world_size {
            return Err(DistError::InvalidArg(
                "all_gather recv length mismatch".into(),
            ));
        }
        let elem_sz = wire_elem_bytes(self.wire);
        let nbytes = n * elem_sz;
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            pack_wire_floats(send, self.wire, smr);
            unpack_wire_floats(
                smr,
                self.wire,
                &mut recv[self.rank * n..(self.rank + 1) * n],
            );
        }

        let mut tx = 0u64;
        let mut rx = 0u64;
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        if nbytes > eff_cap {
            return Err(DistError::InvalidArg(format!(
                "all_gather_f32 payload {nbytes} exceeds recv slot {eff_cap}"
            )));
        }
        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
            unpack_wire_floats(
                rmr,
                self.wire,
                &mut recv[peer_rank * n..(peer_rank + 1) * n],
            );
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += nbytes as u64;
            rx += nbytes as u64;
        }
        self.inner
            .stats
            .record(false, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.rank == root {
            for peer_rank in 0..self.world_size {
                if peer_rank != root {
                    self.send_bytes(peer_rank, CTRL_TAG_BASE + 1, buf)?;
                }
            }
        } else {
            self.recv_bytes(root, CTRL_TAG_BASE + 1, buf)?;
        }
        Ok(())
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let p = self.inner.peer(dst_rank)?;
        let cap = self.inner.send_mr.len();
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(cap);
            self.inner
                .send_mr_slice_mut(chunk)?
                .copy_from_slice(&data[off..off + chunk]);
            let wr = self.inner.alloc_wr();
            p.qp.post_send(wr, &self.inner.send_mr, 0..chunk, tag)
                .map_err(map_rdma_err)?;
            Usb4Inner::poll_one_blocking(p, true, Some(Duration::from_secs(300)), "usb4 send")?;
            off += chunk;
        }
        self.inner
            .stats
            .record(false, data.len() as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        self.inner
            .recv_bytes_with_timeout(src_rank, tag, buf, Some(Duration::from_secs(3600)))
    }

    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank == root {
            return self.broadcast_vec(root, data);
        }
        let mut len_buf = [0u8; 8];
        // Wait indefinitely for the next command header while idle; peer crashes
        // still surface immediately as ConnectionClosed / TransportReset in CQ.
        self.inner
            .recv_bytes_with_timeout(root, CTRL_TAG_BASE + 1, &mut len_buf, None)?;
        let len = decode_cmd_frame_len(len_buf)?;
        let mut out = vec![0u8; len];
        if len > 0 {
            self.inner.recv_bytes_with_timeout(
                root,
                CTRL_TAG_BASE + 1,
                &mut out,
                Some(Duration::from_secs(3600)),
            )?;
        }
        Ok(out)
    }

    fn barrier(&self) -> Result<()> {
        self.ctrl.barrier()
    }

    fn exchange_peer_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes requires world_size == 2".into(),
            ));
        }
        if send.len() != recv.len() {
            return Err(DistError::InvalidArg(format!(
                "exchange_peer_bytes len mismatch: {} vs {}",
                send.len(),
                recv.len()
            )));
        }
        if send.is_empty() {
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        let mut off = 0usize;
        while off < send.len() {
            let nbytes = (send.len() - off).min(max_chunk);
            let remote_off = self.inner.next_pingpong_offset(half_cap);
            self.inner
                .send_mr_slice_mut(nbytes)?
                .copy_from_slice(&send[off..off + nbytes]);
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
            recv[off..off + nbytes].copy_from_slice(rmr);
            self.inner.consume_and_refill_imm_recv(p)?;
            off += nbytes;
        }
        self.inner.stats.record(
            true,
            send.len() as u64,
            recv.len() as u64,
            t0.elapsed().as_micros() as u64,
        );
        Ok(())
    }

    fn exchange_peer_bytes_in_place_recv(
        &self,
        send: &[u8],
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes_in_place_recv requires world_size == 2".into(),
            ));
        }
        if send.is_empty() {
            on_recv(&[]);
            return Ok(());
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if send.len() > max_chunk {
            let mut tmp = vec![0u8; send.len()];
            self.exchange_peer_bytes(send, &mut tmp)?;
            on_recv(&tmp);
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let nbytes = send.len();
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        self.inner.send_mr_slice_mut(nbytes)?.copy_from_slice(send);
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
        let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(rmr);
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(())
    }

    fn exchange_peer_bytes_direct(
        &self,
        nbytes: usize,
        fill_send: &mut dyn FnMut(&mut [u8]) -> Result<()>,
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes_direct requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            on_recv(&[]);
            return Ok(());
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if nbytes > max_chunk {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_bytes_direct len {nbytes} exceeds MR chunk {max_chunk}"
            )));
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            fill_send(smr)?;
        }
        let t0 = Instant::now();
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
        let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(rmr);
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(())
    }

    fn rdma_mr_ptrs(&self) -> Option<(*mut u8, usize, *const u8, usize)> {
        if self.world_size != 2 {
            return None;
        }
        let send_ptr = self.inner.send_mr.as_mut_ptr()?;
        Some((
            send_ptr,
            self.inner.send_mr.len(),
            self.inner.recv_mr.as_ptr(),
            self.inner.recv_mr.len(),
        ))
    }

    fn exchange_peer_mr_raw(&self, nbytes: usize) -> Result<usize> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_mr_raw requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            return Ok(0);
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if nbytes > max_chunk {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_mr_raw len {nbytes} exceeds MR chunk {max_chunk}"
            )));
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        let t0 = Instant::now();
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(remote_off)
    }

    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size == 2 {
            return self.exchange_peer_bytes_in_place_recv(send_bf16, on_peer_sum);
        }
        if send_bf16.is_empty() {
            on_peer_sum(&[]);
            return Ok(());
        }
        if !send_bf16.len().is_multiple_of(2) {
            return Err(DistError::InvalidArg(
                "exchange_all_peers_bf16_sum_in_place payload must be even length".into(),
            ));
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (_, slot_cap) = peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let chunk_cap = (self.inner.send_mr.len().min(slot_cap) & !1usize).max(2);
        let mut peer_sum_out = vec![0u8; send_bf16.len()];
        let mut tx = 0u64;
        let mut rx = 0u64;
        let mut off = 0usize;
        for chunk in send_bf16.chunks(chunk_cap) {
            let nbytes = chunk.len();
            self.inner.send_mr_slice_mut(nbytes)?.copy_from_slice(chunk);
            let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
            let remote_off = peer_slot_offset(self.rank, slot, slot_cap);
            for peer_rank in 0..self.world_size {
                if peer_rank == self.rank {
                    continue;
                }
                let p = self.inner.peer(peer_rank)?;
                let wr_send = self.inner.alloc_wr();
                p.qp.post_rdma_write_imm(
                    wr_send,
                    &self.inner.send_mr,
                    0..nbytes,
                    p.remote_rkey,
                    remote_off as u64,
                    wr_send,
                )
                .map_err(map_rdma_err)?;
            }
            let mut peer_slices: Vec<&[u8]> = Vec::with_capacity(self.world_size.saturating_sub(1));
            for peer_rank in 0..self.world_size {
                if peer_rank == self.rank {
                    continue;
                }
                let p = self.inner.peer(peer_rank)?;
                Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
                let local_off = peer_slot_offset(peer_rank, slot, slot_cap);
                let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
                peer_slices.push(rmr);
                tx += nbytes as u64;
                rx += nbytes as u64;
            }
            sum_bf16_slices_to_bf16(&peer_slices, &mut peer_sum_out[off..off + nbytes]);
            for peer_rank in 0..self.world_size {
                if peer_rank != self.rank {
                    self.inner
                        .consume_and_refill_imm_recv(self.inner.peer(peer_rank)?)?;
                }
            }
            off += nbytes;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        on_peer_sum(&peer_sum_out);
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.inner.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.inner.stats.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mr_key_registry_prunes_dead_entries() {
        let key = MrKey {
            send_hptr: 0x1000_0000,
            send_len: 4096,
            recv_hptr: 0x2000_0000,
            recv_len: 4096,
        };
        let dead: Weak<Usb4Inner> = Weak::new();
        {
            let mut reg = fast_mr_registry().lock().unwrap();
            reg.insert(key, dead);
            reg.retain(|_, w| w.strong_count() > 0);
            assert!(!reg.contains_key(&key));
        }
        assert!(
            Usb4Comm::lookup_fast_handle((
                key.send_hptr as *mut u8,
                key.send_len,
                key.recv_hptr as *const u8,
                key.recv_len,
            ))
            .is_none()
        );
    }

    #[test]
    fn standing_imm_recv_watermarks_leave_headroom() {
        assert!(STANDING_IMM_RECVS >= 4);
        assert!(STANDING_IMM_REFILL_AT >= 1);
        assert!(STANDING_IMM_REFILL_AT < STANDING_IMM_RECVS);
        let (recvs, refill_at) = resolve_standing_imm_watermarks();
        assert!(recvs >= 2 && recvs <= 64);
        assert!(refill_at >= 1 && refill_at < recvs);
    }

    #[test]
    fn shared_cq_opcode_classification_splits_send_and_recv() {
        assert!(is_send_opcode(WcOpcode::Send));
        assert!(is_send_opcode(WcOpcode::RdmaWrite));
        assert!(is_send_opcode(WcOpcode::RdmaRead));
        assert!(!is_send_opcode(WcOpcode::Recv));
        assert!(!is_send_opcode(WcOpcode::RecvRdmaWithImm));
    }
}
