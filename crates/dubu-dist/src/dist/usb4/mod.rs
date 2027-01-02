//! Zero-copy `usb4-rdma-core` collective & point-to-point communication backend.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use usb4_rdma_core::{
    AccessFlags, BorrowedMr, CompletionQueue, Context, EndpointHandle, OwnedMr, ProtectionDomain,
    QueuePair, WcStatus, WorkCompletion,
};

use crate::dist::bootstrap::{BootstrapCtrl, BootstrapPeer, exchange_peers_with_ctrl};
use crate::dist::{
    AtomicCommStats, CommBackend, CommStats, DistError, NodeCapability, Result, WireDType,
    add_wire_floats, decode_cmd_frame_len, encode_argmax_pair, pack_and_round_wire_floats_in_place,
    pack_argmax_batch, pack_wire_floats, peer_slot_layout, peer_slot_offset, reduce_argmax_batch,
    reduce_argmax_pair, sum_bf16_slices_to_bf16, unpack_wire_floats, validate_argmax_batch,
    wire_elem_bytes,
};

mod ar_ring;
mod comm_impl;
pub mod configfs;
mod hip_dmabuf;
mod poll;
mod rdma_ops;
#[cfg(test)]
mod tests;

pub use ar_ring::{
    AR_RING_MAILBOX_BYTES, ArMrAllocation, ArMrRegistrar, ArRingMode, ArRingPath, CoherentArRing,
    CoherentArRingFactory, CoherentHostRingSlot, MAX_COHERENT_AR_RING_BYTES, MR_TEARDOWN_ORDER,
    MrTeardownPhase, Usb4ArRing, alloc_ar_mr_with_coherent_ring, alloc_ar_mr_with_fallback,
    validate_ar_ring_len,
};
pub use configfs::{
    USB4STREAM_CONFIGFS_ROOT, Usb4BusyPollReport, Usb4ConfigFsEndpoint, inspect_usb4_busy_poll,
    inspect_usb4_busy_poll_at,
};
pub use rdma_ops::TimeoutMailboxAbi;

use ar_ring::{
    cleanup_mr_registrations, resolve_ar_dmabuf_fd_from_env, resolve_optional_ar_ring_bytes,
};
use hip_dmabuf::DefaultCoherentArRingFactory;
use poll::{
    BackoffAction, decrement_posted_imm_recv, empty_wc, escalating_backoff, is_send_opcode,
    resolve_idle_sleep, resolve_spin_budget, resolve_standing_imm_watermarks,
    validate_slot_capacity,
};

const DEFAULT_MR_BYTES: usize = 48 * 1024 * 1024;
const CTRL_TAG_BASE: u64 = 0x554D_4100_0000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct MrKey {
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
}

pub(super) fn fast_mr_registry() -> &'static Mutex<HashMap<MrKey, Weak<Usb4Inner>>> {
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
    /// Set once a posted RDMA write/send fails or times out without confirmed completion;
    /// prevents subsequent collectives from overwriting potentially in-flight staging memory.
    send_poisoned: AtomicBool,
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
            send_poisoned: AtomicBool::new(false),
        }
    }

    #[inline]
    fn mark_send_poisoned(&self) {
        self.send_poisoned.store(true, Ordering::Release);
    }

    #[inline]
    fn ensure_send_healthy(&self) -> Result<()> {
        if self.send_poisoned.load(Ordering::Acquire) {
            return Err(DistError::Protocol(
                "usb4 peer endpoint poisoned after incomplete or failed RDMA send; refusing to reuse potentially in-flight staging buffer".into(),
            ));
        }
        Ok(())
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

pub struct Usb4Inner {
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    rank: usize,
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    world_size: usize,
    _ctx: Context,
    _pd: ProtectionDomain,
    send_mr: OwnedMr,
    recv_mr: OwnedMr,
    /// Optional `<= 2 MiB` coherent TP2 AR staging path (`ExternalDmaBuf`,
    /// `ExternalFd`, `StandardAlloc`, or direct mapped `CoherentHostRing`).
    ar_ring: Option<Usb4ArRing>,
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
        // 1. Remove fast registry entry and unregister hipHostRegister ranges while
        //    send_mr/recv_mr mappings are still live.
        // 2. If any peer is poisoned, drop QPs first and quarantine `ar_ring` via
        //    `mem::forget` so an in-flight RDMA op cannot touch freed coherent memory.
        // 3. Otherwise drop fields in declaration order (inside `CoherentHostRingSlot`,
        //    `local_mr` drops before `coherent_ring`).
        cleanup_mr_registrations(self.mr_key.take(), |_| {});
        let any_poisoned = self
            .peers
            .iter()
            .flatten()
            .any(|p| p.send_poisoned.load(Ordering::Acquire));
        if any_poisoned {
            tracing::error!(
                "usb4 teardown detected poisoned peer endpoint with potentially in-flight RDMA send; dropping QPs first and quarantining coherent AR ring allocation"
            );
            self.peers.clear();
            if let Some(ring) = self.ar_ring.take() {
                std::mem::forget(ring);
            }
        }
    }
}

impl Usb4Inner {
    /// Telemetry getter for the coherent AR staging ring allocation strategy.
    #[allow(dead_code)]
    pub fn ar_ring_mode(&self) -> ArRingMode {
        self.ar_ring
            .as_ref()
            .map_or(ArRingMode::StandardAlloc, ArRingPath::mode)
    }

    /// Configured coherent AR staging ring length, if enabled via `DUBU_USB4_AR_RING_BYTES`.
    #[allow(dead_code)]
    pub fn ar_ring_len(&self) -> Option<usize> {
        self.ar_ring.as_ref().map(ArRingPath::len)
    }

    /// Non-silent fallback chain recorded when the AR staging path was selected.
    #[allow(dead_code)]
    pub fn ar_ring_fallback_reason(&self) -> Option<&str> {
        self.ar_ring.as_ref().and_then(ArRingPath::fallback_reason)
    }

    /// GPU-visible device pointer of the active coherent AR ring, if available (`W3-2b`).
    #[allow(dead_code)]
    pub fn ar_ring_device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        self.ar_ring.as_ref().and_then(ArRingPath::device_ptr)
    }

    /// Leading 64-byte timeout sentinel mailbox on the active coherent AR ring, if available.
    pub(super) fn ar_ring_mailbox(&self) -> Option<&TimeoutMailboxAbi> {
        self.ar_ring.as_ref().and_then(ArRingPath::mailbox)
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

        configfs::log_busy_poll_guidance_once();

        let ctx = Context::open(socket_path).map_err(map_rdma_err)?;
        let pd = ctx.alloc_pd();
        let access = AccessFlags::LOCAL_READ
            | AccessFlags::LOCAL_WRITE
            | AccessFlags::REMOTE_READ
            | AccessFlags::REMOTE_WRITE;
        let send_mr = pd.alloc_mr(mr_bytes, access).map_err(map_rdma_err)?;
        let recv_mr = pd.alloc_mr(mr_bytes, access).map_err(map_rdma_err)?;
        let ar_ring = match resolve_optional_ar_ring_bytes() {
            Some(len) => {
                let dmabuf_fd = match resolve_ar_dmabuf_fd_from_env() {
                    Ok(fd) => fd,
                    Err(reason) => {
                        tracing::info!(
                            "usb4 coherent AR staging ring DMA-BUF hook unavailable: {reason}; trying coherent host ring/shared fallback"
                        );
                        None
                    }
                };
                let factory = DefaultCoherentArRingFactory;
                let alloc =
                    alloc_ar_mr_with_coherent_ring(&pd, len, access, dmabuf_fd, Some(&factory))?;
                tracing::info!(
                    "usb4 coherent AR staging ring ready: mode={} len={} dmabuf_dev_ptr={} fallback={:?}",
                    alloc.mode().as_str(),
                    alloc.len(),
                    alloc.device_ptr().is_some(),
                    alloc.fallback_reason()
                );
                Some(alloc)
            }
            None => None,
        };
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

        // Lower rank initiates connect() to higher rank's listener deterministically.
        for peer in &all_peers {
            if peer.rank > rank {
                let cq = ctx.create_cq().map_err(map_rdma_err)?;
                let remote_handle =
                    EndpointHandle::from_bytes(&peer.endpoint_handle).map_err(map_rdma_err)?;
                let qp = pd.connect(&remote_handle, &cq, &cq).map_err(map_rdma_err)?;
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
            ar_ring,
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
    pub fn lookup_fast_handle(ptrs: (*mut u8, usize, *const u8, usize)) -> Option<Arc<Usb4Inner>> {
        let key = MrKey {
            send_hptr: ptrs.0 as usize,
            send_len: ptrs.1,
            recv_hptr: ptrs.2 as usize,
            recv_len: ptrs.3,
        };
        let reg = fast_mr_registry().lock().ok()?;
        reg.get(&key)?.upgrade()
    }

    /// Telemetry: allocation strategy backing the coherent AR staging ring.
    pub fn ar_ring_mode(&self) -> ArRingMode {
        self.inner.ar_ring_mode()
    }

    /// Telemetry: configured coherent AR staging ring byte length, if enabled.
    #[allow(dead_code)]
    pub fn ar_ring_len(&self) -> Option<usize> {
        self.inner.ar_ring_len()
    }

    /// Telemetry: explicit fallback chain recorded for the AR staging ring path.
    #[allow(dead_code)]
    pub fn ar_ring_fallback_reason(&self) -> Option<&str> {
        self.inner.ar_ring_fallback_reason()
    }

    /// GPU-visible device pointer of the active coherent AR ring, if available (`W3-2b`).
    #[allow(dead_code)]
    pub fn ar_ring_device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        self.inner.ar_ring_device_ptr()
    }
}
