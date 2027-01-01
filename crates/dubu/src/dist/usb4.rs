use std::collections::{HashMap, VecDeque};
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use usb4_rdma_core::{
    AccessFlags, BorrowedMr, CompletionQueue, Context, EndpointHandle, OwnedMr, ProtectionDomain,
    QueuePair, WcOpcode, WcStatus, WorkCompletion,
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
    /// Directly registered from a mapped coherent host staging ring (HIP
    /// `hipHostMalloc(COHERENT|MAPPED)`), without an intermediate FD.
    CoherentHostRing,
}

impl ArRingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExternalDmaBuf => "external-dmabuf",
            Self::ExternalFd => "external-fd",
            Self::StandardAlloc => "standard-alloc",
            Self::CoherentHostRing => "coherent-host-ring",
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
    type LocalMr;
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
    /// Directly register a mapped coherent host ring pointer for local RDMA use.
    fn register_local(
        &self,
        ptr: *mut u8,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::LocalMr>;
    fn create_backing_fd(&self, len: usize) -> std::result::Result<OwnedFd, String> {
        create_memfd_for_mr(len, "dubu-usb4-ar-ring")
    }
}

impl ArMrRegistrar for ProtectionDomain {
    type Mr = OwnedMr;
    type LocalMr = BorrowedMr;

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

    fn register_local(
        &self,
        ptr: *mut u8,
        len: usize,
        access: AccessFlags,
    ) -> usb4_rdma_core::Result<BorrowedMr> {
        // SAFETY: callers retain the coherent ring guard until every RDMA operation
        // referencing the borrowed pointer has completed and this MR is dropped.
        unsafe { self.reg_mr_local(ptr, len, access) }
    }
}

/// Coherent, GPU-mapped host staging ring contract (mirrors
/// `kernels::hiprtc::rdma::CoherentArRing`, which lives behind a private module).
///
/// Rings are strictly `<= 2 MiB` and are never weights/KV backing storage.
pub(crate) const AR_RING_MAILBOX_BYTES: usize = 64;

pub(crate) trait CoherentArRing: Send + std::fmt::Debug {
    fn len(&self) -> usize;
    fn host_ptr(&self) -> *const u8;
    fn payload_offset(&self) -> usize {
        AR_RING_MAILBOX_BYTES.min(self.len())
    }
    /// Attempt a real DMA-BUF export. Implementations must not fake success; if the
    /// platform/driver cannot export an FD they return an explicit reason.
    fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
        Err("platform/driver does not export DMA-BUF FDs for coherent AR rings".to_owned())
    }
}

pub(crate) trait CoherentArRingFactory {
    fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String>;
}

/// Registered coherent AR staging MR plus its selected allocation telemetry.
#[derive(Debug)]
pub(crate) struct ArMrAllocation<M> {
    /// Optional coherent ring guard kept alive while `mr` maps/borrows its pages.
    /// Declared before `mr` so the guard drops first during teardown.
    #[allow(dead_code)]
    pub(crate) coherent_guard: Option<Box<dyn CoherentArRing>>,
    pub(crate) mr: M,
    pub(crate) mode: ArRingMode,
    pub(crate) len: usize,
    pub(crate) fallback_reason: Option<String>,
    pub(crate) payload_offset: usize,
}

/// Coherent host ring directly registered as a local RDMA MR (no exported FD).
#[derive(Debug)]
pub(crate) struct CoherentHostRingSlot<L> {
    /// Declared before `coherent_ring` so `BorrowedMr` deregisters before the
    /// coherent HIP allocation is freed.
    pub(crate) local_mr: L,
    pub(crate) coherent_ring: Box<dyn CoherentArRing>,
    pub(crate) len: usize,
    pub(crate) fallback_reason: Option<String>,
    pub(crate) payload_offset: usize,
}

/// Selected live TP2 AllReduce staging path.
#[derive(Debug)]
pub(crate) enum ArRingPath<M, L> {
    Shared(ArMrAllocation<M>),
    Coherent(CoherentHostRingSlot<L>),
}

pub(crate) type Usb4ArRing = ArRingPath<OwnedMr, BorrowedMr>;

impl<M, L> ArRingPath<M, L> {
    pub(crate) fn mode(&self) -> ArRingMode {
        match self {
            Self::Shared(alloc) => alloc.mode,
            Self::Coherent(_) => ArRingMode::CoherentHostRing,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Shared(alloc) => alloc.len,
            Self::Coherent(slot) => slot.len,
        }
    }

    pub(crate) fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::Shared(alloc) => alloc.fallback_reason.as_deref(),
            Self::Coherent(slot) => slot.fallback_reason.as_deref(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn payload_offset(&self) -> usize {
        match self {
            Self::Shared(alloc) => alloc.payload_offset,
            Self::Coherent(slot) => slot.payload_offset,
        }
    }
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
                        coherent_guard: None,
                        mr,
                        mode: ArRingMode::ExternalDmaBuf,
                        len,
                        fallback_reason: None,
                        payload_offset: 0,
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
                            coherent_guard: None,
                            mr,
                            mode: ArRingMode::ExternalFd,
                            len,
                            fallback_reason: Some(reason),
                            payload_offset: 0,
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
                coherent_guard: None,
                mr,
                mode: ArRingMode::StandardAlloc,
                len,
                fallback_reason: Some(reason),
                payload_offset: 0,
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

#[cfg(all(feature = "hip", target_os = "linux"))]
type HsaExportDmabufFn =
    unsafe extern "C" fn(*const std::ffi::c_void, usize, *mut i32, *mut u64) -> i32;

#[cfg(all(feature = "hip", target_os = "linux"))]
fn hsa_export_symbol() -> Option<HsaExportDmabufFn> {
    static SYM: OnceLock<Option<HsaExportDmabufFn>> = OnceLock::new();
    *SYM.get_or_init(|| {
        let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
        for name in [
            "libhsa-runtime64.so.1",
            "libhsa-runtime64.so",
            "/opt/rocm/lib/libhsa-runtime64.so.1",
            "/opt/rocm/lib/libhsa-runtime64.so",
        ] {
            let Ok(c_name) = std::ffi::CString::new(name) else {
                continue;
            };
            // SAFETY: candidate library names are NUL-terminated and `dlopen` returns
            // either a process-global handle or null.
            let candidate =
                unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !candidate.is_null() {
                handle = candidate;
                break;
            }
        }
        if handle.is_null() {
            return None;
        }
        let sym_name = std::ffi::CString::new("hsa_amd_portable_export_dmabuf").ok()?;
        // SAFETY: `handle` is a live dlopen handle and `sym_name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        // SAFETY: `hsa_amd_portable_export_dmabuf` has the exact ROCm HSA ABI signature
        // `hsa_status_t(const void*, size_t, int*, uint64_t*)`.
        Some(unsafe { std::mem::transmute_copy(&sym) })
    })
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn try_hsa_export_dmabuf(ptr: *const u8, len: usize) -> std::result::Result<OwnedFd, String> {
    let Some(export_fn) = hsa_export_symbol() else {
        return Err(
            "hsa_amd_portable_export_dmabuf unavailable in libhsa-runtime64; driver does not expose DMA-BUF export"
                .to_owned(),
        );
    };
    let mut fd: i32 = -1;
    let mut offset: u64 = 0;
    // SAFETY: `ptr` is the live coherent ring base and `fd`/`offset` are valid
    // out-pointers for the ROCm HSA portable DMA-BUF export API.
    let status = unsafe { export_fn(ptr.cast(), len, &mut fd, &mut offset) };
    if status != 0 || fd < 0 {
        return Err(format!(
            "hsa_amd_portable_export_dmabuf(status={status}, fd={fd}) failed; driver does not export a DMA-BUF FD"
        ));
    }
    if offset != 0 {
        // SAFETY: `fd` was just opened by `hsa_amd_portable_export_dmabuf` and is unowned here.
        let _ = unsafe { libc::close(fd) };
        return Err(format!(
            "hsa_amd_portable_export_dmabuf returned non-zero offset {offset}; whole-ring MR registration unsupported"
        ));
    }
    // SAFETY: `fd` was just created by the export call and is uniquely owned here.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// HIP coherent/mapped host AR staging ring used by the live TP2 path.
///
/// Mirrors `kernels::hiprtc::rdma::CoherentArRing` (same 2 MiB cap, coherent+mapped
/// flags, zero-init and payload offset) because that module is private to `hiprtc`.
#[cfg(all(feature = "hip", target_os = "linux"))]
struct HipCoherentArRing {
    host_ptr: *mut u8,
    #[allow(dead_code)]
    dev_ptr: crate::kernels::hiprtc::ffi::HipDevicePtr,
    len: usize,
    free_fn: unsafe extern "C" fn(*mut std::ffi::c_void) -> crate::kernels::hiprtc::ffi::HipError,
}

// SAFETY: the ring uniquely owns its coherent host mapping and derived device pointer;
// callers synchronize all GPU/RDMA operations before dropping it.
#[cfg(all(feature = "hip", target_os = "linux"))]
unsafe impl Send for HipCoherentArRing {}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl std::fmt::Debug for HipCoherentArRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipCoherentArRing")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl HipCoherentArRing {
    fn new(size: usize) -> std::result::Result<Self, String> {
        use crate::kernels::hiprtc::ffi::{
            HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED, HIP_SUCCESS,
        };
        validate_ar_ring_len(size).map_err(|err| err.to_string())?;
        let api = crate::kernels::hiprtc::ffi::get_api()
            .ok_or_else(|| "HIP runtime API unavailable for coherent AR ring".to_owned())?;
        let Some(malloc) = api.hip_host_malloc else {
            return Err("hipHostMalloc unavailable".to_owned());
        };
        let Some(free) = api.hip_host_free else {
            return Err("hipHostFree unavailable".to_owned());
        };
        let Some(get_dptr) = api.hip_host_get_device_pointer else {
            return Err("hipHostGetDevicePointer unavailable".to_owned());
        };
        let flags = HIP_HOST_MALLOC_COHERENT | HIP_HOST_MALLOC_MAPPED;
        let mut host_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `host_ptr` is a valid out-pointer and `size` was cap-validated above.
        let rc = unsafe { malloc(&mut host_ptr, size, flags) };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            return Err(format!(
                "hipHostMalloc(coherent, {size} B) failed: {}",
                api.hip_err_str(rc)
            ));
        }
        let mut dev_ptr: crate::kernels::hiprtc::ffi::HipDevicePtr = std::ptr::null_mut();
        // SAFETY: `host_ptr` came from hipHostMalloc and `dev_ptr` is a valid out-pointer.
        let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr, 0) };
        if grc != HIP_SUCCESS || dev_ptr.is_null() {
            // SAFETY: `host_ptr` is owned here and not yet wrapped/returned.
            let _ = unsafe { free(host_ptr) };
            return Err(format!(
                "hipHostGetDevicePointer({size} B) failed: {}",
                api.hip_err_str(grc)
            ));
        }
        // SAFETY: `host_ptr` is a freshly allocated uniquely owned `size`-byte mapping.
        unsafe { std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, size) };
        Ok(Self {
            host_ptr: host_ptr.cast::<u8>(),
            dev_ptr,
            len: size,
            free_fn: free,
        })
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl CoherentArRing for HipCoherentArRing {
    fn len(&self) -> usize {
        self.len
    }

    fn host_ptr(&self) -> *const u8 {
        self.host_ptr.cast_const()
    }

    fn payload_offset(&self) -> usize {
        AR_RING_MAILBOX_BYTES.min(self.len)
    }

    fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
        try_hsa_export_dmabuf(self.host_ptr.cast_const(), self.len)
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl Drop for HipCoherentArRing {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            // SAFETY: `host_ptr` was returned by hipHostMalloc and is freed exactly once here.
            let _ = unsafe { (self.free_fn)(self.host_ptr.cast()) };
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// Production coherent ring factory; on non-HIP builds it fails closed with an explicit
/// reason so the FD/shared fallback chain stays observable and logged.
struct DefaultCoherentArRingFactory;

impl CoherentArRingFactory for DefaultCoherentArRingFactory {
    fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            HipCoherentArRing::new(len).map(|ring| Box::new(ring) as Box<dyn CoherentArRing>)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = len;
            Err("HIP feature disabled; coherent AR staging ring requires `hip` on Linux".to_owned())
        }
    }
}

/// Allocate a `<= 2 MiB` coherent TP2 AllReduce staging path with an explicit,
/// non-silent fallback chain:
/// 1. caller-supplied DMA-BUF `OwnedFd` (`reg_mr_dmabuf`),
/// 2. HIP coherent ring: attempted HSA DMA-BUF export (`reg_mr_dmabuf`), then
///    direct mapped host pointer registration (`CoherentHostRing`),
/// 3. memfd `reg_mr_fd` (`ExternalFd`) and finally `pd.alloc_mr` (`StandardAlloc`).
///
/// Every skipped step is logged and recorded in the returned allocation telemetry.
pub(crate) fn alloc_ar_mr_with_coherent_ring<B, F>(
    backend: &B,
    len: usize,
    access: AccessFlags,
    mut dmabuf_fd: Option<OwnedFd>,
    coherent_factory: Option<&F>,
) -> Result<ArRingPath<B::Mr, B::LocalMr>>
where
    B: ArMrRegistrar,
    F: CoherentArRingFactory,
{
    validate_ar_ring_len(len)?;
    let mut fallbacks: Vec<String> = Vec::new();

    if let Some(fd) = dmabuf_fd.take() {
        if let Err(err) = validate_backing_fd_size(&fd, len) {
            let reason = format!("external DMA-BUF rejected: {err}");
            tracing::info!(
                "usb4 coherent AR staging ring {reason} (len={len} B); trying coherent host ring/shared fallback"
            );
            fallbacks.push(reason);
        } else {
            match backend.register_dmabuf(fd, len, access) {
                Ok(mr) => {
                    let reason = (!fallbacks.is_empty()).then(|| fallbacks.join("; "));
                    tracing::info!(
                        "usb4 coherent AR staging ring allocated via reg_mr_dmabuf (len={len} B, cap={MAX_COHERENT_AR_RING_BYTES} B)"
                    );
                    return Ok(ArRingPath::Shared(ArMrAllocation {
                        coherent_guard: None,
                        mr,
                        mode: ArRingMode::ExternalDmaBuf,
                        len,
                        fallback_reason: reason,
                        payload_offset: 0,
                    }));
                }
                Err(err) => {
                    let reason = format!("reg_mr_dmabuf failed: {err}");
                    tracing::info!(
                        "usb4 coherent AR staging ring {reason} (len={len} B); trying coherent host ring/shared fallback"
                    );
                    fallbacks.push(reason);
                }
            }
        }
    }

    if let Some(factory) = coherent_factory {
        match factory.create(len) {
            Ok(ring) => {
                let mut exported_fd: Option<OwnedFd> = None;
                match ring.try_export_dmabuf() {
                    Ok(fd) => {
                        tracing::info!(
                            "usb4 coherent AR staging ring exported DMA-BUF FD for reg_mr_dmabuf handoff (len={len} B, ring_len={} B)",
                            ring.len()
                        );
                        exported_fd = Some(fd);
                    }
                    Err(err) => {
                        let reason = format!("coherent ring DMA-BUF export unavailable: {err}");
                        tracing::info!(
                            "usb4 coherent AR staging ring {reason} (len={len} B); trying direct mapped host MR registration"
                        );
                        fallbacks.push(reason);
                    }
                }
                if let Some(fd) = exported_fd {
                    let registration = match validate_backing_fd_size(&fd, len) {
                        Ok(()) => backend.register_dmabuf(fd, len, access).map_err(|err| {
                            format!("exported coherent ring reg_mr_dmabuf failed: {err}")
                        }),
                        Err(err) => Err(format!("exported coherent ring DMA-BUF rejected: {err}")),
                    };
                    match registration {
                        Ok(mr) => {
                            let reason = (!fallbacks.is_empty()).then(|| fallbacks.join("; "));
                            tracing::info!(
                                "usb4 coherent AR staging ring allocated via exported reg_mr_dmabuf (len={len} B, cap={MAX_COHERENT_AR_RING_BYTES} B)"
                            );
                            let payload_offset = ring.payload_offset();
                            return Ok(ArRingPath::Shared(ArMrAllocation {
                                coherent_guard: Some(ring),
                                mr,
                                mode: ArRingMode::ExternalDmaBuf,
                                len,
                                fallback_reason: reason,
                                payload_offset,
                            }));
                        }
                        Err(reason) => {
                            tracing::info!(
                                "usb4 coherent AR staging ring {reason} (len={len} B); trying direct mapped host MR registration"
                            );
                            fallbacks.push(reason);
                        }
                    }
                }
                let local_access = AccessFlags::LOCAL_READ | AccessFlags::LOCAL_WRITE;
                match backend.register_local(ring.host_ptr().cast_mut(), len, local_access) {
                    Ok(local_mr) => {
                        let reason = (!fallbacks.is_empty()).then(|| fallbacks.join("; "));
                        let payload_offset = ring.payload_offset();
                        tracing::info!(
                            "usb4 coherent AR staging ring allocated via CoherentHostRing direct mapped host MR (len={len} B, payload_offset={payload_offset}, fallback={reason:?})"
                        );
                        return Ok(ArRingPath::Coherent(CoherentHostRingSlot {
                            coherent_ring: ring,
                            local_mr,
                            len,
                            fallback_reason: reason,
                            payload_offset,
                        }));
                    }
                    Err(err) => {
                        let reason = format!("coherent host MR registration failed: {err}");
                        tracing::info!(
                            "usb4 coherent AR staging ring {reason} (len={len} B); falling back to reg_mr_fd/pd.alloc_mr"
                        );
                        fallbacks.push(reason);
                    }
                }
            }
            Err(err) => {
                let reason = format!("coherent AR ring allocation failed: {err}");
                tracing::info!(
                    "usb4 coherent AR staging ring {reason} (len={len} B); falling back to reg_mr_fd/pd.alloc_mr"
                );
                fallbacks.push(reason);
            }
        }
    }

    match alloc_ar_mr_with_fallback(backend, len, access, None) {
        Ok(mut alloc) => {
            if !fallbacks.is_empty() {
                let prefix = fallbacks.join("; ");
                alloc.fallback_reason = Some(match alloc.fallback_reason.take() {
                    Some(existing) => format!("{prefix}; {existing}"),
                    None => prefix,
                });
            }
            Ok(ArRingPath::Shared(alloc))
        }
        Err(err) => Err(err),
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

pub(crate) struct Usb4Inner {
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
        // Exact teardown ordering:
        // 1. `cleanup_mr_registrations` removes the fast `MrKey` registry entry and calls
        //    `kernels::hiprtc::unregister_rdma_mr(send_hptr, ..., recv_hptr, ...)` while
        //    `send_mr`/`recv_mr` mappings are still live (no use-after-free of registered
        //    hipHostRegister ranges).
        // 2. If any peer is poisoned (a posted RDMA send failed or timed out without
        //    confirmed completion), drop QPs first and quarantine `ar_ring` via
        //    `mem::forget` so an in-flight RDMA op cannot access freed coherent memory.
        // 3. Otherwise fields drop in declaration order: `send_mr`, `recv_mr`, `ar_ring`,
        //    then `peers`/queue pairs. Inside `CoherentHostRingSlot`, `local_mr` drops
        //    before `coherent_ring`. Each `OwnedMr` retains its own
        //    `Arc<Mutex<ContextInner>>`, and `_ctx`/`_pd` drop without unmapping MR memory early.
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
    pub(crate) fn ar_ring_mode(&self) -> ArRingMode {
        self.ar_ring
            .as_ref()
            .map_or(ArRingMode::StandardAlloc, ArRingPath::mode)
    }

    /// Configured coherent AR staging ring length, if enabled via `DUBU_USB4_AR_RING_BYTES`.
    #[allow(dead_code)]
    pub(crate) fn ar_ring_len(&self) -> Option<usize> {
        self.ar_ring.as_ref().map(ArRingPath::len)
    }

    /// Non-silent fallback chain recorded when the AR staging path was selected.
    #[allow(dead_code)]
    pub(crate) fn ar_ring_fallback_reason(&self) -> Option<&str> {
        self.ar_ring.as_ref().and_then(ArRingPath::fallback_reason)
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
                            "usb4 coherent AR staging ring DMA-BUF hook unavailable: {reason}; trying coherent host ring/shared fallback"
                        );
                        None
                    }
                };
                let factory = DefaultCoherentArRingFactory;
                let alloc =
                    alloc_ar_mr_with_coherent_ring(&pd, len, access, dmabuf_fd, Some(&factory))?;
                tracing::info!(
                    "usb4 coherent AR staging ring ready: mode={} len={} fallback={:?}",
                    alloc.mode().as_str(),
                    alloc.len(),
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

    /// Telemetry: explicit fallback chain recorded for the AR staging ring path.
    #[allow(dead_code)]
    pub fn ar_ring_fallback_reason(&self) -> Option<&str> {
        self.inner.ar_ring_fallback_reason()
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
        local_ok: bool,
        fail_fd_creation: bool,
        calls: std::cell::RefCell<Vec<&'static str>>,
    }

    impl MockRegistrar {
        fn new(dmabuf_ok: bool, fd_ok: bool, alloc_ok: bool) -> Self {
            Self {
                dmabuf_ok,
                fd_ok,
                alloc_ok,
                local_ok: true,
                fail_fd_creation: false,
                calls: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn with_local_ok(mut self, local_ok: bool) -> Self {
            self.local_ok = local_ok;
            self
        }
    }

    impl ArMrRegistrar for MockRegistrar {
        type Mr = MockMr;
        type LocalMr = MockMr;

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

        fn register_local(
            &self,
            _ptr: *mut u8,
            _len: usize,
            _access: AccessFlags,
        ) -> usb4_rdma_core::Result<Self::LocalMr> {
            self.calls.borrow_mut().push("local");
            if self.local_ok {
                Ok(MockMr("local"))
            } else {
                Err(usb4_rdma_core::Error::InvalidArg(
                    "mock local register failure",
                ))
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

    struct AlignedBuf {
        ptr: *mut u8,
        alloc_len: usize,
    }

    impl AlignedBuf {
        fn new(len: usize) -> Self {
            let alloc_len = len.max(1);
            let layout = std::alloc::Layout::from_size_align(alloc_len, 64).unwrap();
            // SAFETY: layout has non-zero size and a valid power-of-two alignment.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            Self { ptr, alloc_len }
        }
    }

    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            let layout = std::alloc::Layout::from_size_align(self.alloc_len, 64).unwrap();
            // SAFETY: `self.ptr` came from `alloc_zeroed` with the same layout above.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }

    // SAFETY: test-only aligned buffer is exclusively owned by its ring wrapper.
    unsafe impl Send for AlignedBuf {}

    type DropLog = Arc<Mutex<Vec<&'static str>>>;

    #[derive(Clone)]
    enum ExportMode {
        Fail(&'static str),
        Memfd,
    }

    struct MockCoherentRing {
        buf: AlignedBuf,
        len: usize,
        export: ExportMode,
        drop_log: Option<DropLog>,
    }

    impl MockCoherentRing {
        fn new(len: usize, export: ExportMode, drop_log: Option<DropLog>) -> Self {
            Self {
                buf: AlignedBuf::new(len),
                len,
                export,
                drop_log,
            }
        }
    }

    impl std::fmt::Debug for MockCoherentRing {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockCoherentRing")
                .field("len", &self.len)
                .finish_non_exhaustive()
        }
    }

    impl CoherentArRing for MockCoherentRing {
        fn len(&self) -> usize {
            self.len
        }

        fn host_ptr(&self) -> *const u8 {
            self.buf.ptr.cast_const()
        }

        fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
            match &self.export {
                ExportMode::Fail(reason) => Err((*reason).to_owned()),
                ExportMode::Memfd => create_memfd_for_mr(self.len, "mock-coherent-ring-export"),
            }
        }
    }

    impl Drop for MockCoherentRing {
        fn drop(&mut self) {
            if let Some(log) = &self.drop_log {
                log.lock().unwrap().push("coherent-ring-drop");
            }
        }
    }

    struct MockCoherentRingFactory {
        export: ExportMode,
        create_error: Option<&'static str>,
        drop_log: Option<DropLog>,
        calls: std::cell::RefCell<Vec<usize>>,
    }

    impl MockCoherentRingFactory {
        fn new(export: ExportMode) -> Self {
            Self {
                export,
                create_error: None,
                drop_log: None,
                calls: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn with_create_error(mut self, reason: &'static str) -> Self {
            self.create_error = Some(reason);
            self
        }
    }

    impl CoherentArRingFactory for MockCoherentRingFactory {
        fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String> {
            self.calls.borrow_mut().push(len);
            if let Some(reason) = self.create_error {
                return Err(reason.to_owned());
            }
            Ok(Box::new(MockCoherentRing::new(
                len,
                self.export.clone(),
                self.drop_log.clone(),
            )))
        }
    }

    struct TrackedMr {
        name: &'static str,
        events: DropLog,
    }

    impl std::fmt::Debug for TrackedMr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.name)
        }
    }

    impl Drop for TrackedMr {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.name);
        }
    }

    #[test]
    fn coherent_ar_ring_rejects_zero_and_over_cap_before_factory() {
        let backend = MockRegistrar::new(true, true, true);
        let factory = MockCoherentRingFactory::new(ExportMode::Fail("unused"));
        for len in [0usize, MAX_COHERENT_AR_RING_BYTES + 1] {
            let err =
                alloc_ar_mr_with_coherent_ring(&backend, len, test_access(), None, Some(&factory))
                    .unwrap_err();
            assert!(matches!(err, DistError::InvalidArg(_)));
        }
        assert!(factory.calls.borrow().is_empty());
        assert!(backend.calls.borrow().is_empty());
    }

    #[test]
    fn coherent_ar_ring_direct_host_registration_with_export_fallback_telemetry() {
        let backend = MockRegistrar::new(true, true, true);
        let factory = MockCoherentRingFactory::new(ExportMode::Fail(
            "hsa_amd_portable_export_dmabuf unavailable",
        ));
        let path =
            alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
                .unwrap();
        assert_eq!(path.mode(), ArRingMode::CoherentHostRing);
        assert_eq!(path.mode().as_str(), "coherent-host-ring");
        assert_eq!(path.len(), 4096);
        assert_eq!(path.payload_offset(), AR_RING_MAILBOX_BYTES);
        let reason = path.fallback_reason().expect("fallback reason recorded");
        assert!(reason.contains("DMA-BUF export unavailable"));
        assert!(reason.contains("hsa_amd_portable_export_dmabuf unavailable"));
        assert_eq!(*factory.calls.borrow(), vec![4096]);
        assert_eq!(*backend.calls.borrow(), vec!["local"]);
    }

    #[test]
    fn coherent_ar_ring_dmabuf_export_uses_reg_mr_dmabuf() {
        let backend = MockRegistrar::new(true, true, true);
        let factory = MockCoherentRingFactory::new(ExportMode::Memfd);
        let path =
            alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
                .unwrap();
        assert_eq!(path.mode(), ArRingMode::ExternalDmaBuf);
        assert_eq!(path.mode().as_str(), "external-dmabuf");
        assert_eq!(path.len(), 4096);
        assert!(path.fallback_reason().is_none());
        assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);

        // Caller-provided DMA-BUF FD takes precedence and skips coherent ring creation.
        let backend = MockRegistrar::new(true, true, true);
        let factory = MockCoherentRingFactory::new(ExportMode::Fail("unused"));
        let fd = create_memfd_for_mr(4096, "caller-dmabuf").unwrap();
        let path =
            alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), Some(fd), Some(&factory))
                .unwrap();
        assert_eq!(path.mode(), ArRingMode::ExternalDmaBuf);
        assert!(factory.calls.borrow().is_empty());
        assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);
    }

    #[test]
    fn coherent_ar_ring_falls_back_to_shared_mr_chain_with_reasons() {
        let backend = MockRegistrar::new(true, true, true).with_local_ok(false);
        let factory = MockCoherentRingFactory::new(ExportMode::Fail("no dma-buf export"));
        let path =
            alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
                .unwrap();
        assert_eq!(path.mode(), ArRingMode::ExternalFd);
        let reason = path.fallback_reason().expect("fallback reason recorded");
        assert!(reason.contains("coherent ring DMA-BUF export unavailable"));
        assert!(reason.contains("coherent host MR registration failed"));
        assert_eq!(*backend.calls.borrow(), vec!["local", "memfd", "fd"]);

        // Coherent ring creation failure still records an explicit fallback reason.
        let backend = MockRegistrar::new(true, true, true);
        let factory = MockCoherentRingFactory::new(ExportMode::Memfd)
            .with_create_error("hipHostMalloc unavailable");
        let path =
            alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
                .unwrap();
        assert_eq!(path.mode(), ArRingMode::ExternalFd);
        let reason = path.fallback_reason().expect("fallback reason recorded");
        assert!(reason.contains("hipHostMalloc unavailable"));
        assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);
    }

    #[test]
    fn coherent_teardown_unregisters_then_drops_ring_then_backing_mr() {
        let events: DropLog = Arc::new(Mutex::new(Vec::new()));
        let key = MrKey {
            send_hptr: 0x4100_0000,
            send_len: 4096,
            recv_hptr: 0x4200_0000,
            recv_len: 4096,
        };
        cleanup_mr_registrations(Some(key), |phase| {
            if phase == MrTeardownPhase::UnregisterHipHostRegistrations {
                events.lock().unwrap().push("unregister_rdma_mr");
            }
        });
        let slot = CoherentHostRingSlot {
            coherent_ring: Box::new(MockCoherentRing::new(
                4096,
                ExportMode::Fail("unused"),
                Some(events.clone()),
            )),
            local_mr: TrackedMr {
                name: "backing-mr",
                events: events.clone(),
            },
            len: 4096,
            fallback_reason: None,
            payload_offset: AR_RING_MAILBOX_BYTES,
        };
        drop(slot);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["unregister_rdma_mr", "backing-mr", "coherent-ring-drop"]
        );

        // Shared DMA-BUF allocation also drops its coherent ring guard before the MR.
        let shared_events: DropLog = Arc::new(Mutex::new(Vec::new()));
        let alloc = ArMrAllocation {
            coherent_guard: Some(Box::new(MockCoherentRing::new(
                4096,
                ExportMode::Fail("unused"),
                Some(shared_events.clone()),
            ))),
            mr: TrackedMr {
                name: "shared-backing-mr",
                events: shared_events.clone(),
            },
            mode: ArRingMode::ExternalDmaBuf,
            len: 4096,
            fallback_reason: None,
            payload_offset: AR_RING_MAILBOX_BYTES,
        };
        drop(alloc);
        assert_eq!(
            *shared_events.lock().unwrap(),
            vec!["coherent-ring-drop", "shared-backing-mr"]
        );
    }
}
