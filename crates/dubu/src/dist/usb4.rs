use std::collections::{HashMap, VecDeque};
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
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

/// Hard cap for coherent AR staging MR rings (mirrors `rdma_ops` and
/// `kernels::hiprtc::rdma::CoherentArRing`). Coherent/external staging rings must
/// never back model weights or KV/GDN state transfers.
pub(crate) const MAX_COHERENT_AR_RING_BYTES: usize = rdma_ops::MAX_COHERENT_AR_RING_BYTES;

/// Allocation strategy used for a coherent AR staging memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArRingMode {
    /// Registered from a caller-supplied Linux DMA-BUF `OwnedFd` via `reg_mr_dmabuf`.
    ExternalDmaBuf,
    /// Registered from a memfd `OwnedFd` via `reg_mr_fd`.
    ExternalFd,
    /// Registered through the standard `ProtectionDomain::alloc_mr` path.
    StandardAlloc,
}

impl ArRingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExternalDmaBuf => "external-dmabuf",
            Self::ExternalFd => "external-fd",
            Self::StandardAlloc => "standard-alloc",
        }
    }
}

impl std::fmt::Display for ArRingMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Backend abstraction for coherent AR MR registration so strategy/fallback logic is
/// testable without a live `usb4-rdma-daemon`.
pub(crate) trait ArMrRegistrar {
    type Mr;
    fn register_dmabuf(
        &self,
        fd: OwnedFd,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::Mr>;
    fn register_fd(
        &self,
        fd: OwnedFd,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::Mr>;
    fn allocate(&self, len: usize, access: AccessFlags) -> usb4_rdma_core::Result<Self::Mr>;
    fn create_backing_fd(&self, len: usize) -> std::result::Result<OwnedFd, String> {
        create_memfd_for_mr(len, "dubu-usb4-ar-ring")
    }
}

impl ArMrRegistrar for ProtectionDomain {
    type Mr = OwnedMr;

    fn register_dmabuf(
        &self,
        fd: OwnedFd,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<OwnedMr> {
        self.reg_mr_dmabuf(fd, len, access)
    }

    fn register_fd(
        &self,
        fd: OwnedFd,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<OwnedMr> {
        self.reg_mr_fd(fd, len, access)
    }

    fn allocate(&self, len: usize, access: AccessFlags) -> usb4_rdma_core::Result<OwnedMr> {
        self.alloc_mr(len, access)
    }
}

/// Registered coherent AR staging MR plus its selected allocation telemetry.
#[derive(Debug)]
pub(crate) struct ArMrAllocation<M> {
    pub(crate) mr: M,
    pub(crate) mode: ArRingMode,
    pub(crate) len: usize,
    pub(crate) fallback_reason: Option<String>,
}

#[inline]
pub(crate) fn validate_ar_ring_len(len: usize) -> Result<()> {
    if len == 0 {
        return Err(DistError::InvalidArg(
            "usb4 coherent AR staging ring size must be > 0".into(),
        ));
    }
    if len > MAX_COHERENT_AR_RING_BYTES {
        return Err(DistError::InvalidArg(format!(
            "usb4 coherent AR staging ring size {len} exceeds hard cap {MAX_COHERENT_AR_RING_BYTES} B (2 MiB); coherent rings are never weights/KV"
        )));
    }
    Ok(())
}

/// Validate an external DMA-BUF/FD backing before registration. `usb4-rdma-core`
/// maps the entire backing FD, so the actual file size must cover the requested
/// slice without exceeding the coherent AR MR cap. Accepts regular files (e.g.
/// `memfd`) and anonymous DMA-BUF inodes (`st_mode & S_IFMT == 0`).
fn validate_backing_fd_size(fd: &OwnedFd, requested_len: usize) -> std::result::Result<(), String> {
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `fd` is a live descriptor and `stat` points to valid writable memory.
    let rc = unsafe { libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!("fstat failed: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `fstat` returned 0 and initialized `stat`.
    let stat = unsafe { stat.assume_init() };
    let file_type = stat.st_mode & libc::S_IFMT;
    if file_type != libc::S_IFREG && file_type != 0 {
        return Err(format!(
            "backing fd is not a regular file or anonymous dma-buf inode (mode={:#o})",
            stat.st_mode
        ));
    }
    if stat.st_size < 0 {
        return Err(format!("backing fd has negative size {}", stat.st_size));
    }
    let size = stat.st_size as u64;
    if size > MAX_COHERENT_AR_RING_BYTES as u64 {
        return Err(format!(
            "backing fd size {size} B exceeds coherent AR MR cap {MAX_COHERENT_AR_RING_BYTES} B (2 MiB); usb4-rdma-core maps the entire FD, not only the requested {requested_len} B"
        ));
    }
    if size < requested_len as u64 {
        return Err(format!(
            "backing fd size {size} B is smaller than requested {requested_len} B"
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn create_memfd_for_mr(len: usize, name: &str) -> std::result::Result<OwnedFd, String> {
    let c_name = std::ffi::CString::new(name).map_err(|_| "invalid memfd name".to_owned())?;
    // SAFETY: `c_name` is a valid NUL-terminated string and `memfd_create` returns a new fd or -1.
    let fd = unsafe { libc::memfd_create(c_name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!(
            "memfd_create({name}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd` is a freshly created file descriptor owned exclusively by this function.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: `owned` is live and `ftruncate` only operates on its descriptor.
    let rc = unsafe { libc::ftruncate(owned.as_raw_fd(), len as libc::off_t) };
    if rc != 0 {
        return Err(format!(
            "ftruncate({len}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(owned)
}

/// Resolve an optional coherent AR staging ring length from `DUBU_USB4_AR_RING_BYTES`.
/// Unset/empty disables the separate ring (existing MR behavior is unchanged).
fn resolve_optional_ar_ring_bytes() -> Option<usize> {
    let raw = std::env::var("DUBU_USB4_AR_RING_BYTES").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(len) if validate_ar_ring_len(len).is_ok() => Some(len),
        Ok(len) => {
            tracing::info!(
                "DUBU_USB4_AR_RING_BYTES={len} rejected by coherent AR cap {MAX_COHERENT_AR_RING_BYTES} B; ring disabled"
            );
            None
        }
        Err(_) => {
            tracing::info!(
                "DUBU_USB4_AR_RING_BYTES={raw:?} is not a byte count; coherent AR ring disabled"
            );
            None
        }
    }
}

/// Duplicate an optional DMA-BUF fd from `DUBU_USB4_AR_DMABUF_FD` into an `OwnedFd`.
/// Callers may also pass an fd directly to [`alloc_ar_mr_with_fallback`].
fn resolve_ar_dmabuf_fd_from_env() -> std::result::Result<Option<OwnedFd>, String> {
    let raw = match std::env::var("DUBU_USB4_AR_DMABUF_FD") {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let fd = trimmed
        .parse::<i32>()
        .map_err(|_| format!("DUBU_USB4_AR_DMABUF_FD={raw:?} is not an integer file descriptor"))?;
    if fd < 0 {
        return Err(format!("DUBU_USB4_AR_DMABUF_FD={fd} must be >= 0"));
    }
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` duplicates a caller-supplied fd into a new owned
    // descriptor or returns -1 on error; the source fd is not consumed.
    let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        return Err(format!(
            "duplicating DUBU_USB4_AR_DMABUF_FD={fd} failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `dup` was just created by `fcntl` and is exclusively owned here.
    Ok(Some(unsafe { OwnedFd::from_raw_fd(dup) }))
}

/// Allocate a coherent `<= 2 MiB` AR staging MR with an explicit fallback chain:
/// `reg_mr_dmabuf(external OwnedFd)` -> `reg_mr_fd(memfd)` -> `pd.alloc_mr`.
///
/// External DMA-BUF/FD backings are validated with `fstat` to be regular files or
/// anonymous DMA-BUF inodes no larger than the 2 MiB cap and at least the requested
/// length, since the backend maps the whole FD. External callers own the backing contents; zero-initialization
/// is not assumed or provided. Every fallback logs an explicit reason at info/debug
/// level and is recorded in `ArMrAllocation::fallback_reason`; no fallback is silent.
/// Sizes `0` or above the 2 MiB coherent cap are rejected before touching the backend.
pub(crate) fn alloc_ar_mr_with_fallback<B: ArMrRegistrar>(
    backend: &B,
    len: usize,
    access: AccessFlags,
    dmabuf_fd: Option<OwnedFd>,
) -> Result<ArMrAllocation<B::Mr>> {
    validate_ar_ring_len(len)?;
    let mut fallbacks: Vec<String> = Vec::new();

    if let Some(fd) = dmabuf_fd {
        if let Err(err) = validate_backing_fd_size(&fd, len) {
            let reason = format!("external DMA-BUF rejected: {err}");
            tracing::info!(
                "usb4 coherent AR staging MR {reason} (len={len} B); falling back to reg_mr_fd"
            );
            fallbacks.push(reason);
        } else {
            match backend.register_dmabuf(fd, len, access) {
                Ok(mr) => {
                    tracing::info!(
                        "usb4 coherent AR staging MR allocated via reg_mr_dmabuf (len={len} B, cap={MAX_COHERENT_AR_RING_BYTES} B)"
                    );
                    return Ok(ArMrAllocation {
                        mr,
                        mode: ArRingMode::ExternalDmaBuf,
                        len,
                        fallback_reason: None,
                    });
                }
                Err(err) => {
                    let reason = format!("reg_mr_dmabuf failed: {err}");
                    tracing::info!(
                        "usb4 coherent AR staging MR {reason} (len={len} B); falling back to reg_mr_fd"
                    );
                    fallbacks.push(reason);
                }
            }
        }
    } else {
        let reason = "no external DMA-BUF OwnedFd provided".to_owned();
        tracing::debug!("usb4 coherent AR staging MR {reason}; trying reg_mr_fd (len={len} B)");
        fallbacks.push(reason);
    }

    match backend.create_backing_fd(len) {
        Ok(fd) => {
            if let Err(err) = validate_backing_fd_size(&fd, len) {
                let reason = format!("backing memfd rejected: {err}");
                tracing::info!(
                    "usb4 coherent AR staging MR {reason} (len={len} B); falling back to pd.alloc_mr"
                );
                fallbacks.push(reason);
            } else {
                match backend.register_fd(fd, len, access) {
                    Ok(mr) => {
                        let reason = fallbacks.join("; ");
                        tracing::info!(
                            "usb4 coherent AR staging MR allocated via reg_mr_fd (len={len} B, fallback={reason})"
                        );
                        return Ok(ArMrAllocation {
                            mr,
                            mode: ArRingMode::ExternalFd,
                            len,
                            fallback_reason: Some(reason),
                        });
                    }
                    Err(err) => {
                        let reason = format!("reg_mr_fd failed: {err}");
                        tracing::info!(
                            "usb4 coherent AR staging MR {reason} (len={len} B); falling back to pd.alloc_mr"
                        );
                        fallbacks.push(reason);
                    }
                }
            }
        }
        Err(err) => {
            let reason = format!("memfd creation failed: {err}");
            tracing::info!(
                "usb4 coherent AR staging MR {reason} (len={len} B); falling back to pd.alloc_mr"
            );
            fallbacks.push(reason);
        }
    }

    match backend.allocate(len, access) {
        Ok(mr) => {
            let reason = fallbacks.join("; ");
            tracing::info!(
                "usb4 coherent AR staging MR allocated via pd.alloc_mr (len={len} B, fallback={reason})"
            );
            Ok(ArMrAllocation {
                mr,
                mode: ArRingMode::StandardAlloc,
                len,
                fallback_reason: Some(reason),
            })
        }
        Err(err) => {
            let reason = fallbacks.join("; ");
            tracing::error!(
                "usb4 coherent AR staging MR allocation failed (len={len} B, fallbacks={reason}): {err}"
            );
            Err(DistError::Protocol(format!(
                "usb4 coherent AR staging MR allocation failed (len={len} B): {err}; fallback chain: {reason}"
            )))
        }
    }
}

/// Ordered teardown phases for `Usb4Inner`. Hip host registrations MUST be
/// unregistered before `send_mr`/`recv_mr` mappings are dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum MrTeardownPhase {
    RemoveFastRegistryEntry,
    UnregisterHipHostRegistrations,
    DropSendMr,
    DropRecvMr,
    DropArRingMr,
}

/// Declared drop order contract for `Usb4Inner` (checked by unit tests).
#[allow(dead_code)]
pub(crate) const MR_TEARDOWN_ORDER: [MrTeardownPhase; 5] = [
    MrTeardownPhase::RemoveFastRegistryEntry,
    MrTeardownPhase::UnregisterHipHostRegistrations,
    MrTeardownPhase::DropSendMr,
    MrTeardownPhase::DropRecvMr,
    MrTeardownPhase::DropArRingMr,
];

fn cleanup_mr_registrations(key: Option<MrKey>, mut observe: impl FnMut(MrTeardownPhase)) {
    let Some(key) = key else {
        return;
    };
    if let Ok(mut reg) = fast_mr_registry().lock()
        && reg.get(&key).is_some_and(|w| w.strong_count() == 0)
    {
        reg.remove(&key);
    }
    observe(MrTeardownPhase::RemoveFastRegistryEntry);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    crate::kernels::hiprtc::unregister_rdma_mr(
        key.send_hptr,
        key.send_len,
        key.recv_hptr,
        key.recv_len,
    );
    observe(MrTeardownPhase::UnregisterHipHostRegistrations);
}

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
    /// Optional `<= 2 MiB` coherent AR staging MR allocated through
    /// `alloc_ar_mr_with_fallback`; kept alive for staging telemetry.
    ar_ring: Option<ArMrAllocation<OwnedMr>>,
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
        // Exact teardown ordering:
        // 1. `cleanup_mr_registrations` removes the fast `MrKey` registry entry and calls
        //    `kernels::hiprtc::unregister_rdma_mr(send_hptr, ..., recv_hptr, ...)` while
        //    `send_mr`/`recv_mr` mappings are still live (no use-after-free of registered
        //    hipHostRegister ranges).
        // 2. Only after this `Drop::drop` body returns are fields dropped in declaration
        //    order: `send_mr`, `recv_mr`, `ar_ring`, then `peers`/queue pairs. Each
        //    `OwnedMr` retains its own `Arc<Mutex<ContextInner>>`, and `_ctx`/`_pd` handles
        //    are dropped without unmapping MR memory early.
        // 3. `ar_ring` (when configured) may be backed by an external DMA-BUF/FD; the
        //    external caller owns its backing contents and zero-initialization is not assumed.
        cleanup_mr_registrations(self.mr_key.take(), |_| {});
    }
}

impl Usb4Inner {
    /// Telemetry getter for the coherent AR staging ring allocation strategy.
    #[allow(dead_code)]
    pub(crate) fn ar_ring_mode(&self) -> ArRingMode {
        self.ar_ring
            .as_ref()
            .map_or(ArRingMode::StandardAlloc, |ring| ring.mode)
    }

    /// Configured coherent AR staging ring length, if enabled via `DUBU_USB4_AR_RING_BYTES`.
    #[allow(dead_code)]
    pub(crate) fn ar_ring_len(&self) -> Option<usize> {
        self.ar_ring.as_ref().map(|ring| ring.mr.len())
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
        let ar_ring = match resolve_optional_ar_ring_bytes() {
            Some(len) => {
                let dmabuf_fd = match resolve_ar_dmabuf_fd_from_env() {
                    Ok(fd) => fd,
                    Err(reason) => {
                        tracing::info!(
                            "usb4 coherent AR staging ring DMA-BUF hook unavailable: {reason}; falling back to reg_mr_fd/alloc_mr"
                        );
                        None
                    }
                };
                let alloc = alloc_ar_mr_with_fallback(&pd, len, access, dmabuf_fd)?;
                tracing::info!(
                    "usb4 coherent AR staging ring ready: mode={} len={} fallback={:?}",
                    alloc.mode.as_str(),
                    alloc.len,
                    alloc.fallback_reason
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

    /// Telemetry: allocation strategy backing the coherent AR staging ring.
    /// `StandardAlloc` when no separate coherent ring was requested.
    pub fn ar_ring_mode(&self) -> ArRingMode {
        self.inner.ar_ring_mode()
    }

    /// Telemetry: configured coherent AR staging ring byte length, if enabled.
    #[allow(dead_code)]
    pub fn ar_ring_len(&self) -> Option<usize> {
        self.inner.ar_ring_len()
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

    #[derive(Debug)]
    struct MockMr(&'static str);

    struct MockRegistrar {
        dmabuf_ok: bool,
        fd_ok: bool,
        alloc_ok: bool,
        fail_fd_creation: bool,
        calls: std::cell::RefCell<Vec<&'static str>>,
    }

    impl MockRegistrar {
        fn new(dmabuf_ok: bool, fd_ok: bool, alloc_ok: bool) -> Self {
            Self {
                dmabuf_ok,
                fd_ok,
                alloc_ok,
                fail_fd_creation: false,
                calls: std::cell::RefCell::new(Vec::new()),
            }
        }
    }

    impl ArMrRegistrar for MockRegistrar {
        type Mr = MockMr;

        fn register_dmabuf(
            &self,
            _fd: OwnedFd,
            _len: usize,
            _access: AccessFlags,
        ) -> usb4_rdma_core::Result<Self::Mr> {
            self.calls.borrow_mut().push("dmabuf");
            if self.dmabuf_ok {
                Ok(MockMr("dmabuf"))
            } else {
                Err(usb4_rdma_core::Error::InvalidArg("mock dmabuf failure"))
            }
        }

        fn register_fd(
            &self,
            _fd: OwnedFd,
            _len: usize,
            _access: AccessFlags,
        ) -> usb4_rdma_core::Result<Self::Mr> {
            self.calls.borrow_mut().push("fd");
            if self.fd_ok {
                Ok(MockMr("fd"))
            } else {
                Err(usb4_rdma_core::Error::InvalidArg("mock fd failure"))
            }
        }

        fn allocate(&self, _len: usize, _access: AccessFlags) -> usb4_rdma_core::Result<Self::Mr> {
            self.calls.borrow_mut().push("alloc");
            if self.alloc_ok {
                Ok(MockMr("alloc"))
            } else {
                Err(usb4_rdma_core::Error::Exhausted)
            }
        }

        fn create_backing_fd(&self, len: usize) -> std::result::Result<OwnedFd, String> {
            self.calls.borrow_mut().push("memfd");
            if self.fail_fd_creation {
                Err("mock memfd failure".into())
            } else {
                create_memfd_for_mr(len, "dubu-test-ar-ring")
            }
        }
    }

    fn test_access() -> AccessFlags {
        AccessFlags::LOCAL_READ | AccessFlags::LOCAL_WRITE | AccessFlags::REMOTE_READ
    }

    #[test]
    fn alloc_ar_mr_rejects_zero_and_over_cap_before_allocation() {
        let backend = MockRegistrar::new(true, true, true);
        let zero = alloc_ar_mr_with_fallback(&backend, 0, test_access(), None).unwrap_err();
        assert!(matches!(zero, DistError::InvalidArg(_)));
        let over = alloc_ar_mr_with_fallback(
            &backend,
            MAX_COHERENT_AR_RING_BYTES + 1,
            test_access(),
            None,
        )
        .unwrap_err();
        assert!(matches!(over, DistError::InvalidArg(_)));
        assert!(over.to_string().contains("2 MiB"));
        assert!(
            backend.calls.borrow().is_empty(),
            "cap validation must reject before backend registration"
        );
        let cap =
            alloc_ar_mr_with_fallback(&backend, MAX_COHERENT_AR_RING_BYTES, test_access(), None)
                .unwrap();
        assert_eq!(cap.len, MAX_COHERENT_AR_RING_BYTES);
        assert_eq!(cap.mr.0, "fd");
    }

    #[test]
    fn alloc_ar_mr_rejects_oversized_or_short_backing_fds() {
        // Oversized backing FD (> 2 MiB) must be rejected before dmabuf registration
        // even when the requested slice is well under the cap.
        let backend = MockRegistrar::new(true, true, true);
        let oversized =
            create_memfd_for_mr(MAX_COHERENT_AR_RING_BYTES + 4096, "test-oversized-dmabuf")
                .unwrap();
        let alloc =
            alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(oversized)).unwrap();
        assert_eq!(alloc.mode, ArRingMode::ExternalFd);
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("exceeds coherent AR MR cap"));
        assert!(
            !backend.calls.borrow().iter().any(|&call| call == "dmabuf"),
            "oversized backing FD must not reach reg_mr_dmabuf"
        );
        assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);

        // Backing FD smaller than the requested slice must also be rejected.
        let backend = MockRegistrar::new(true, true, true);
        let short = create_memfd_for_mr(1024, "test-short-dmabuf").unwrap();
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(short)).unwrap();
        assert_eq!(alloc.mode, ArRingMode::ExternalFd);
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("smaller than requested"));
        assert!(!backend.calls.borrow().iter().any(|&call| call == "dmabuf"));
    }

    #[test]
    fn alloc_ar_mr_fallback_chain_telemetry_labels() {
        // 1. External DMA-BUF registration succeeds directly.
        let backend = MockRegistrar::new(true, true, true);
        let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
        assert_eq!(alloc.mode, ArRingMode::ExternalDmaBuf);
        assert_eq!(alloc.mode.as_str(), "external-dmabuf");
        assert_eq!(alloc.mr.0, "dmabuf");
        assert!(alloc.fallback_reason.is_none());
        assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);

        // 2. No DMA-BUF fd -> memfd reg_mr_fd fallback with explicit reason.
        let backend = MockRegistrar::new(true, true, true);
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap();
        assert_eq!(alloc.mode, ArRingMode::ExternalFd);
        assert_eq!(alloc.mode.as_str(), "external-fd");
        assert_eq!(alloc.mr.0, "fd");
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("no external DMA-BUF OwnedFd"));
        assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);

        // 3. DMA-BUF fails -> memfd reg_mr_fd succeeds; both reasons retained.
        let backend = MockRegistrar::new(false, true, true);
        let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
        assert_eq!(alloc.mode, ArRingMode::ExternalFd);
        assert_eq!(alloc.mr.0, "fd");
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("reg_mr_dmabuf failed"));
        assert_eq!(*backend.calls.borrow(), vec!["dmabuf", "memfd", "fd"]);

        // 4. DMA-BUF + reg_mr_fd both fail -> standard alloc with full chain telemetry.
        let backend = MockRegistrar::new(false, false, true);
        let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
        assert_eq!(alloc.mode, ArRingMode::StandardAlloc);
        assert_eq!(alloc.mode.as_str(), "standard-alloc");
        assert_eq!(alloc.mr.0, "alloc");
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("reg_mr_dmabuf failed"));
        assert!(reason.contains("reg_mr_fd failed"));
        assert_eq!(
            *backend.calls.borrow(),
            vec!["dmabuf", "memfd", "fd", "alloc"]
        );

        // 5. memfd creation fails -> standard alloc with explicit creation reason.
        let mut backend = MockRegistrar::new(false, false, true);
        backend.fail_fd_creation = true;
        let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap();
        assert_eq!(alloc.mode, ArRingMode::StandardAlloc);
        assert_eq!(alloc.mr.0, "alloc");
        let reason = alloc.fallback_reason.expect("fallback reason recorded");
        assert!(reason.contains("memfd creation failed"));

        // 6. Entire chain fails -> explicit protocol error, never silent success.
        let backend = MockRegistrar::new(false, false, false);
        let err = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap_err();
        assert!(matches!(err, DistError::Protocol(_)));
        assert!(err.to_string().contains("fallback chain"));
    }

    #[test]
    fn drop_order_unregisters_hip_host_mrs_before_mr_mappings() {
        let order = MR_TEARDOWN_ORDER;
        assert_eq!(
            order,
            [
                MrTeardownPhase::RemoveFastRegistryEntry,
                MrTeardownPhase::UnregisterHipHostRegistrations,
                MrTeardownPhase::DropSendMr,
                MrTeardownPhase::DropRecvMr,
                MrTeardownPhase::DropArRingMr,
            ]
        );
        let pos = |phase| order.iter().position(|&p| p == phase).unwrap();
        assert!(
            pos(MrTeardownPhase::UnregisterHipHostRegistrations) < pos(MrTeardownPhase::DropSendMr)
        );
        assert!(
            pos(MrTeardownPhase::UnregisterHipHostRegistrations) < pos(MrTeardownPhase::DropRecvMr)
        );
        assert!(
            pos(MrTeardownPhase::UnregisterHipHostRegistrations)
                < pos(MrTeardownPhase::DropArRingMr)
        );

        let key = MrKey {
            send_hptr: 0x3100_0000,
            send_len: 4096,
            recv_hptr: 0x3200_0000,
            recv_len: 4096,
        };
        let mut observed = Vec::new();
        cleanup_mr_registrations(Some(key), |phase| observed.push(phase));
        assert_eq!(
            observed,
            vec![
                MrTeardownPhase::RemoveFastRegistryEntry,
                MrTeardownPhase::UnregisterHipHostRegistrations,
            ]
        );
        let mut none_observed = Vec::new();
        cleanup_mr_registrations(None, |phase| none_observed.push(phase));
        assert!(none_observed.is_empty());
    }
}
