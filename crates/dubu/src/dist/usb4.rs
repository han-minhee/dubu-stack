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
    add_wire_floats, decode_cmd_frame_len, encode_argmax_pair, pack_and_round_wire_floats_in_place,
    pack_argmax_batch, pack_wire_floats, peer_slot_layout, peer_slot_offset, reduce_argmax_batch,
    reduce_argmax_pair, sum_bf16_slices_to_bf16, unpack_wire_floats, validate_argmax_batch,
    wire_elem_bytes,
};

mod comm_impl;
mod rdma_ops;

const DEFAULT_MR_BYTES: usize = 48 * 1024 * 1024;
const CTRL_TAG_BASE: u64 = 0x554D_4100_0000_0000;
const STANDING_IMM_RECVS: u32 = 6;
const STANDING_IMM_REFILL_AT: u32 = 3;
const DEFAULT_SPIN_US: u64 = 2_000;
const DEFAULT_IDLE_SLEEP_US: u64 = 500;
const MAX_SPIN_US: u64 = 50_000;
const MAX_IDLE_SLEEP_US: u64 = 10_000;

#[inline]
fn parse_micros(raw: Option<&str>, default_us: u64, min_us: u64, max_us: u64) -> u64 {
    let value = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default_us);
    value.clamp(min_us, max_us)
}

#[inline]
fn env_duration_micros(name: &str, default_us: u64, min_us: u64, max_us: u64) -> Duration {
    let raw = std::env::var(name).ok();
    Duration::from_micros(parse_micros(raw.as_deref(), default_us, min_us, max_us))
}

#[inline]
fn resolve_spin_budget() -> Duration {
    static CACHED: OnceLock<Duration> = OnceLock::new();
    *CACHED
        .get_or_init(|| env_duration_micros("DUBU_USB4_SPIN_US", DEFAULT_SPIN_US, 0, MAX_SPIN_US))
}

#[inline]
fn resolve_idle_sleep() -> Duration {
    static CACHED: OnceLock<Duration> = OnceLock::new();
    *CACHED.get_or_init(|| {
        env_duration_micros(
            "DUBU_USB4_IDLE_SLEEP_US",
            DEFAULT_IDLE_SLEEP_US,
            50,
            MAX_IDLE_SLEEP_US,
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackoffAction {
    Spin,
    Yield,
    Sleep(Duration),
}

#[inline]
fn escalating_backoff(elapsed: Duration, spin_budget: Duration) -> BackoffAction {
    if elapsed < spin_budget {
        return BackoffAction::Spin;
    }
    let over = elapsed - spin_budget;
    if over < Duration::from_micros(25) {
        BackoffAction::Yield
    } else if over < Duration::from_millis(1) {
        BackoffAction::Sleep(Duration::from_micros(50))
    } else if over < Duration::from_millis(5) {
        BackoffAction::Sleep(Duration::from_micros(200))
    } else {
        BackoffAction::Sleep(Duration::from_micros(500))
    }
}

#[inline]
fn validate_slot_capacity(eff_cap: usize, payload_bytes: usize, op: &str) -> Result<()> {
    if payload_bytes > eff_cap {
        return Err(DistError::InvalidArg(format!(
            "{op} payload {payload_bytes} exceeds recv slot {eff_cap}"
        )));
    }
    Ok(())
}

#[inline]
fn decrement_posted_imm_recv(counter: &AtomicU32) -> Result<u32> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur > 0).then(|| cur - 1)
        })
        .map(|prev| prev - 1)
        .map_err(|_| DistError::Protocol("usb4 imm recv underflow: posted counter is zero".into()))
}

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
        const {
            assert!(STANDING_IMM_RECVS >= 4);
            assert!(STANDING_IMM_REFILL_AT >= 1);
            assert!(STANDING_IMM_REFILL_AT < STANDING_IMM_RECVS);
        }
        let (recvs, refill_at) = resolve_standing_imm_watermarks();
        assert!((2..=64).contains(&recvs));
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

    #[test]
    fn usb4_slot_capacity_guard_rejects_zero_and_sub_element_slots() {
        assert_eq!(peer_slot_layout(0, 0, 2), (0, 0));
        assert!(matches!(
            validate_slot_capacity(0, wire_elem_bytes(WireDType::Bf16), "all_reduce_sum_f32"),
            Err(DistError::InvalidArg(_))
        ));
        assert_eq!(peer_slot_layout(8, 8, 8).1, 0);
        assert!(matches!(
            validate_slot_capacity(0, 8, "all_reduce_argmax"),
            Err(DistError::InvalidArg(_))
        ));
        assert!(validate_slot_capacity(8, 8, "all_reduce_argmax").is_ok());
        assert!(validate_slot_capacity(4, 2, "all_reduce_sum_f32").is_ok());
    }

    #[test]
    fn imm_recv_counter_rejects_underflow_without_wrapping() {
        let counter = AtomicU32::new(0);
        assert!(matches!(
            decrement_posted_imm_recv(&counter),
            Err(DistError::Protocol(_))
        ));
        assert_eq!(counter.load(Ordering::Relaxed), 0);

        counter.store(2, Ordering::Relaxed);
        assert_eq!(decrement_posted_imm_recv(&counter).unwrap(), 1);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert_eq!(decrement_posted_imm_recv(&counter).unwrap(), 0);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert!(matches!(
            decrement_posted_imm_recv(&counter),
            Err(DistError::Protocol(_))
        ));
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn poll_backoff_defaults_escalate_and_cap() {
        assert_eq!(parse_micros(None, DEFAULT_SPIN_US, 0, MAX_SPIN_US), 2_000);
        assert_eq!(
            parse_micros(Some("250"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
            250
        );
        assert_eq!(
            parse_micros(Some("bad"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
            2_000
        );
        assert_eq!(
            parse_micros(Some("999999"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
            MAX_SPIN_US
        );
        assert_eq!(
            parse_micros(None, DEFAULT_IDLE_SLEEP_US, 50, MAX_IDLE_SLEEP_US),
            500
        );

        let budget = Duration::from_micros(DEFAULT_SPIN_US);
        assert_eq!(
            escalating_backoff(Duration::from_micros(1_999), budget),
            BackoffAction::Spin
        );
        assert_eq!(
            escalating_backoff(Duration::from_micros(2_000), budget),
            BackoffAction::Yield
        );
        assert_eq!(
            escalating_backoff(Duration::from_micros(2_050), budget),
            BackoffAction::Sleep(Duration::from_micros(50))
        );
        assert_eq!(
            escalating_backoff(Duration::from_millis(4), budget),
            BackoffAction::Sleep(Duration::from_micros(200))
        );
        assert_eq!(
            escalating_backoff(Duration::from_millis(10), budget),
            BackoffAction::Sleep(Duration::from_micros(500))
        );
        assert_eq!(
            escalating_backoff(Duration::from_secs(1), budget),
            BackoffAction::Sleep(Duration::from_micros(500))
        );
    }
}
