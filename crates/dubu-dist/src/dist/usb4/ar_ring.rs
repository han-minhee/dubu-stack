use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use usb4_rdma_core::{AccessFlags, BorrowedMr, OwnedMr, ProtectionDomain};

use super::rdma_ops::{self, TimeoutMailboxAbi};
use super::{MrKey, fast_mr_registry};
use crate::dist::{DistError, Result};

/// Hard cap for coherent AR staging MR rings (mirrors `rdma_ops` and
/// `kernels::hiprtc::rdma::CoherentArRing`). Coherent/external staging rings must
/// never back model weights or KV/GDN state transfers.
pub const MAX_COHERENT_AR_RING_BYTES: usize = rdma_ops::MAX_COHERENT_AR_RING_BYTES;

/// Reserved leading mailbox byte count (matches `TimeoutMailboxAbi` / `HostTimeoutMailbox`).
pub const AR_RING_MAILBOX_BYTES: usize = 64;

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
pub trait ArMrRegistrar {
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

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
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
pub trait CoherentArRing: Send + std::fmt::Debug {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn host_ptr(&self) -> *const u8;
    fn payload_offset(&self) -> usize {
        AR_RING_MAILBOX_BYTES.min(self.len())
    }
    /// Optional GPU-visible device address for direct HIPRTC kernel access (`W3-2b`).
    fn device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        None
    }
    /// Optional read-only view of the leading 64-byte `TimeoutMailboxAbi` sentinel.
    fn mailbox(&self) -> Option<&TimeoutMailboxAbi> {
        if self.len() < std::mem::size_of::<TimeoutMailboxAbi>() {
            return None;
        }
        let ptr = self.host_ptr().cast::<TimeoutMailboxAbi>();
        if ptr.is_null() || !ptr.is_aligned() {
            return None;
        }
        // SAFETY: ring implementations zero-initialize at least `len()` bytes and
        // keep the mapping alive for `&self`; the leading 64 B are strictly disjoint
        // from payload starting at `payload_offset()`.
        Some(unsafe { &*ptr })
    }
    /// Attempt a real DMA-BUF export. Implementations must not fake success; if the
    /// platform/driver cannot export an FD they return an explicit reason.
    fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
        Err("platform/driver does not export DMA-BUF FDs for coherent AR rings".to_owned())
    }
}

pub trait CoherentArRingFactory {
    fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String>;
}

/// Registered coherent AR staging MR plus its selected allocation telemetry.
#[derive(Debug)]
pub struct ArMrAllocation<M> {
    /// Optional coherent ring guard kept alive while `mr` maps/borrows its pages.
    /// Declared before `mr` so the guard drops first during teardown.
    #[allow(dead_code)]
    pub coherent_guard: Option<Box<dyn CoherentArRing>>,
    pub mr: M,
    pub mode: ArRingMode,
    pub len: usize,
    pub fallback_reason: Option<String>,
    pub payload_offset: usize,
}

/// Coherent host ring directly registered as a local RDMA MR (no exported FD).
#[derive(Debug)]
pub struct CoherentHostRingSlot<L> {
    /// Declared before `coherent_ring` so `BorrowedMr` deregisters before the
    /// coherent HIP allocation is freed.
    pub local_mr: L,
    pub coherent_ring: Box<dyn CoherentArRing>,
    pub len: usize,
    pub fallback_reason: Option<String>,
    pub payload_offset: usize,
}

/// Selected live TP2 AllReduce staging path.
#[derive(Debug)]
pub enum ArRingPath<M, L> {
    Shared(ArMrAllocation<M>),
    Coherent(CoherentHostRingSlot<L>),
}

pub type Usb4ArRing = ArRingPath<OwnedMr, BorrowedMr>;

impl<M, L> ArRingPath<M, L> {
    pub fn mode(&self) -> ArRingMode {
        match self {
            Self::Shared(alloc) => alloc.mode,
            Self::Coherent(_) => ArRingMode::CoherentHostRing,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Shared(alloc) => alloc.len,
            Self::Coherent(slot) => slot.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::Shared(alloc) => alloc.fallback_reason.as_deref(),
            Self::Coherent(slot) => slot.fallback_reason.as_deref(),
        }
    }

    #[allow(dead_code)]
    pub fn payload_offset(&self) -> usize {
        match self {
            Self::Shared(alloc) => alloc.payload_offset,
            Self::Coherent(slot) => slot.payload_offset,
        }
    }

    /// GPU-visible device pointer of the underlying coherent AR ring, if backed by one (`W3-2b`).
    #[allow(dead_code)]
    pub fn device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        match self {
            Self::Shared(alloc) => alloc.coherent_guard.as_deref().and_then(|r| r.device_ptr()),
            Self::Coherent(slot) => slot.coherent_ring.device_ptr(),
        }
    }

    /// Leading 64-byte timeout mailbox sentinel view, if backed by a coherent ring.
    pub(super) fn mailbox(&self) -> Option<&TimeoutMailboxAbi> {
        match self {
            Self::Shared(alloc) => alloc.coherent_guard.as_deref().and_then(|r| r.mailbox()),
            Self::Coherent(slot) => slot.coherent_ring.mailbox(),
        }
    }
}

#[inline]
pub fn validate_ar_ring_len(len: usize) -> Result<()> {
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
pub(super) fn validate_backing_fd_size(
    fd: &OwnedFd,
    requested_len: usize,
) -> std::result::Result<(), String> {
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
pub(super) fn create_memfd_for_mr(len: usize, name: &str) -> std::result::Result<OwnedFd, String> {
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
pub(super) fn resolve_optional_ar_ring_bytes() -> Option<usize> {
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
pub(super) fn resolve_ar_dmabuf_fd_from_env() -> std::result::Result<Option<OwnedFd>, String> {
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
pub fn alloc_ar_mr_with_fallback<B: ArMrRegistrar>(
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

/// Allocate a `<= 2 MiB` coherent TP2 AllReduce staging path with an explicit,
/// non-silent fallback chain:
/// 1. caller-supplied DMA-BUF `OwnedFd` (`reg_mr_dmabuf`),
/// 2. HIP coherent ring: attempted HSA DMA-BUF export (`reg_mr_dmabuf`), then
///    direct mapped host pointer registration (`CoherentHostRing`),
/// 3. memfd `reg_mr_fd` (`ExternalFd`) and finally `pd.alloc_mr` (`StandardAlloc`).
pub fn alloc_ar_mr_with_coherent_ring<B, F>(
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
pub enum MrTeardownPhase {
    RemoveFastRegistryEntry,
    UnregisterHipHostRegistrations,
    DropSendMr,
    DropRecvMr,
    DropArRingMr,
}

/// Declared drop order contract for `Usb4Inner` (checked by unit tests).
#[allow(dead_code)]
pub const MR_TEARDOWN_ORDER: [MrTeardownPhase; 5] = [
    MrTeardownPhase::RemoveFastRegistryEntry,
    MrTeardownPhase::UnregisterHipHostRegistrations,
    MrTeardownPhase::DropSendMr,
    MrTeardownPhase::DropRecvMr,
    MrTeardownPhase::DropArRingMr,
];

pub(super) fn cleanup_mr_registrations(
    key: Option<MrKey>,
    mut observe: impl FnMut(MrTeardownPhase),
) {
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
    crate::dist::hiprtc::unregister_rdma_mr(
        key.send_hptr,
        key.send_len,
        key.recv_hptr,
        key.recv_len,
    );
    observe(MrTeardownPhase::UnregisterHipHostRegistrations);
}
