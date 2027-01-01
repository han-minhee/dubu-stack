use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::ffi::{
    self, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED, HIP_HOST_REGISTER_MAPPED, HIP_SUCCESS,
    HipApi, HipDevicePtr,
};

/// Strict hard cap for the coherent AllReduce staging ring (2 MiB).
///
/// `HIP_HOST_MALLOC_COHERENT` is only safe/intended for small AllReduce staging/control
/// rings on gfx1151; it must never back model weights or KV cache allocations.
pub(crate) const MAX_COHERENT_AR_RING_BYTES: usize = 2 * 1024 * 1024;

/// 50 ms at the nominal 100 MHz gfx1151 `wall_clock64` frequency.
/// Must match `DIST_WAIT_TIMEOUT_CYCLES_DEFAULT` in `13_dist_rdma_fused.hip`.
#[allow(dead_code)]
pub(crate) const DIST_WAIT_TIMEOUT_CYCLES_DEFAULT: u64 = 5_000_000;

/// Nominal gfx1151 constant wall-clock counter rate (Hz).
#[allow(dead_code)]
pub(crate) const NOMINAL_WALL_CLOCK_HZ: u64 = 100_000_000;

pub(crate) const DIST_MAILBOX_STATUS_IDLE: u32 = 0;
pub(crate) const DIST_MAILBOX_STATUS_WAITING: u32 = 1;
pub(crate) const DIST_MAILBOX_STATUS_TIMEOUT: u32 = 2;
pub(crate) const DIST_MAILBOX_STATUS_ERROR: u32 = 3;

pub(crate) const DIST_MAILBOX_ERR_NONE: u32 = 0;
pub(crate) const DIST_MAILBOX_ERR_WAIT_TIMEOUT: u32 = 1;
pub(crate) const DIST_MAILBOX_ERR_INVALID_ARG: u32 = 2;

/// Convert a clock rate in Hz (queried via `hipDeviceAttributeWallClockRate * 1000`,
/// not assumed unconditionally) to hardware counter cycles spanning 50 ms.
/// Rejects `clock_hz == 0` and overflow instead of saturating to `u64::MAX` (which
/// would effectively disable the timeout sentinel).
#[allow(dead_code)]
#[inline]
pub(crate) fn cycles_for_50ms(clock_hz: u64) -> Result<u64, String> {
    if clock_hz == 0 {
        return Err("wall-clock frequency must be > 0".into());
    }
    let scaled = clock_hz
        .checked_mul(50)
        .ok_or_else(|| format!("wall-clock frequency {clock_hz} Hz overflows 50 ms cycle count"))?;
    let cycles = scaled / 1_000;
    if cycles == 0 {
        return Err(format!(
            "wall-clock frequency {clock_hz} Hz yields zero cycles for 50 ms"
        ));
    }
    Ok(cycles)
}

/// Validate the coherent AllReduce staging ring size cap.
#[inline]
pub(crate) fn validate_coherent_ar_ring_size(size: usize) -> Result<(), String> {
    if size == 0 {
        return Err("coherent AllReduce ring size must be > 0".into());
    }
    if size > MAX_COHERENT_AR_RING_BYTES {
        return Err(format!(
            "coherent AllReduce ring size {size} exceeds hard cap {MAX_COHERENT_AR_RING_BYTES} B (2 MiB); coherent flags are restricted to small AR staging rings, never weights/KV"
        ));
    }
    Ok(())
}

/// Host-visible ABI layout published by the GPU timeout sentinel.
///
/// Layout matches `13_dist_rdma_fused.hip` byte-for-byte (64-byte aligned, 64 bytes):
/// offset 0 status, 4 error_code, 8 timeout_count, 12 pad, 16 last_seq,
/// 24 last_elapsed_cycles, 32..64 reserved.
#[repr(C, align(64))]
#[allow(dead_code)]
pub(crate) struct HostTimeoutMailbox {
    status: AtomicU32,
    error_code: AtomicU32,
    timeout_count: AtomicU32,
    _pad0: AtomicU32,
    last_seq: AtomicU64,
    last_elapsed_cycles: AtomicU64,
    _reserved: [AtomicU64; 4],
}

impl HostTimeoutMailbox {
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        Self {
            status: AtomicU32::new(DIST_MAILBOX_STATUS_IDLE),
            error_code: AtomicU32::new(DIST_MAILBOX_ERR_NONE),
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

    /// Reset terminal state before launching a new wait; `timeout_count` stays monotonic.
    #[allow(dead_code)]
    pub(crate) fn reset_for_launch(&self) {
        self.error_code
            .store(DIST_MAILBOX_ERR_NONE, Ordering::Release);
        self.last_seq.store(0, Ordering::Release);
        self.last_elapsed_cycles.store(0, Ordering::Release);
        self.status
            .store(DIST_MAILBOX_STATUS_IDLE, Ordering::Release);
    }

    #[allow(dead_code)]
    pub(crate) fn status(&self) -> u32 {
        self.status.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn error_code(&self) -> u32 {
        self.error_code.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn timeout_count(&self) -> u32 {
        self.timeout_count.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn last_seq(&self) -> u64 {
        self.last_seq.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn last_elapsed_cycles(&self) -> u64 {
        self.last_elapsed_cycles.load(Ordering::Acquire)
    }

    /// Record a GPU-equivalent terminal timeout/error record (used by host fault injection/tests).
    #[allow(dead_code)]
    pub(crate) fn record_fault(
        &self,
        status: MailboxStatus,
        error_code: u32,
        last_seq: u64,
        elapsed_cycles: u64,
    ) {
        self.error_code.store(error_code, Ordering::Release);
        self.last_seq.store(last_seq, Ordering::Release);
        self.last_elapsed_cycles
            .store(elapsed_cycles, Ordering::Release);
        if status == MailboxStatus::Timeout {
            self.timeout_count.fetch_add(1, Ordering::AcqRel);
        }
        self.status.store(status.encode(), Ordering::Release);
    }

    /// Decode the published mailbox state into a typed status or mapped error.
    /// Strictly gates reads of payload fields (`error_code`, `last_seq`,
    /// `last_elapsed_cycles`, `timeout_count`) on Acquire-loading a terminal
    /// `status`, matching the GPU's release publication order.
    #[allow(dead_code)]
    pub(crate) fn decode_error(&self) -> Result<MailboxStatus, MailboxError> {
        let status = self.status();
        match MailboxStatus::decode(status) {
            Some(MailboxStatus::Idle) => return Ok(MailboxStatus::Idle),
            Some(MailboxStatus::Waiting) => return Ok(MailboxStatus::Waiting),
            Some(MailboxStatus::Timeout) | Some(MailboxStatus::Error) => {}
            None => return Err(MailboxError::UnknownStatus(status)),
        }
        decode_mailbox_state(
            status,
            self.error_code(),
            self.timeout_count(),
            self.last_seq(),
            self.last_elapsed_cycles(),
        )
    }

    /// Map any pending GPU-side timeout/error sentinel into a `DistError` for host polling.
    #[allow(dead_code)]
    pub(crate) fn check_dist_error(&self) -> Option<crate::dist::DistError> {
        self.decode_error().err().map(MailboxError::into_dist_error)
    }
}

impl Default for HostTimeoutMailbox {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum MailboxStatus {
    Idle,
    Waiting,
    Timeout,
    Error,
}

impl MailboxStatus {
    #[inline]
    pub(crate) const fn encode(self) -> u32 {
        match self {
            Self::Idle => DIST_MAILBOX_STATUS_IDLE,
            Self::Waiting => DIST_MAILBOX_STATUS_WAITING,
            Self::Timeout => DIST_MAILBOX_STATUS_TIMEOUT,
            Self::Error => DIST_MAILBOX_STATUS_ERROR,
        }
    }

    #[inline]
    pub(crate) const fn decode(code: u32) -> Option<Self> {
        match code {
            DIST_MAILBOX_STATUS_IDLE => Some(Self::Idle),
            DIST_MAILBOX_STATUS_WAITING => Some(Self::Waiting),
            DIST_MAILBOX_STATUS_TIMEOUT => Some(Self::Timeout),
            DIST_MAILBOX_STATUS_ERROR => Some(Self::Error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct MailboxTimeout {
    pub(crate) error_code: u32,
    pub(crate) timeout_count: u32,
    pub(crate) last_seq: u64,
    pub(crate) last_elapsed_cycles: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum MailboxError {
    Timeout(MailboxTimeout),
    DeviceError {
        error_code: u32,
        last_seq: u64,
        last_elapsed_cycles: u64,
    },
    UnknownStatus(u32),
    UnknownErrorCode(u32),
}

impl std::fmt::Display for MailboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout(t) => write!(
                f,
                "GPU AllReduce wait timeout sentinel fired: seq={}, elapsed_cycles={}, timeout_count={}, error_code={}",
                t.last_seq, t.last_elapsed_cycles, t.timeout_count, t.error_code
            ),
            Self::DeviceError {
                error_code,
                last_seq,
                last_elapsed_cycles,
            } => write!(
                f,
                "GPU AllReduce wait sentinel error: error_code={error_code}, seq={last_seq}, elapsed_cycles={last_elapsed_cycles}"
            ),
            Self::UnknownStatus(code) => {
                write!(f, "GPU AllReduce wait mailbox status {code} unknown")
            }
            Self::UnknownErrorCode(code) => {
                write!(f, "GPU AllReduce wait mailbox error code {code} unknown")
            }
        }
    }
}

impl MailboxError {
    #[allow(dead_code)]
    pub(crate) fn into_dist_error(self) -> crate::dist::DistError {
        match self {
            Self::Timeout(_) => crate::dist::DistError::Timeout(self.to_string()),
            _ => crate::dist::DistError::Protocol(self.to_string()),
        }
    }
}

/// Decode the raw GPU mailbox fields into a status or typed error.
#[allow(dead_code)]
pub(crate) fn decode_mailbox_state(
    status_code: u32,
    error_code: u32,
    timeout_count: u32,
    last_seq: u64,
    last_elapsed_cycles: u64,
) -> Result<MailboxStatus, MailboxError> {
    let status =
        MailboxStatus::decode(status_code).ok_or(MailboxError::UnknownStatus(status_code))?;
    let timeout = MailboxTimeout {
        error_code,
        timeout_count,
        last_seq,
        last_elapsed_cycles,
    };
    if status == MailboxStatus::Timeout || error_code == DIST_MAILBOX_ERR_WAIT_TIMEOUT {
        return Err(MailboxError::Timeout(timeout));
    }
    if status == MailboxStatus::Error || error_code == DIST_MAILBOX_ERR_INVALID_ARG {
        return Err(MailboxError::DeviceError {
            error_code,
            last_seq,
            last_elapsed_cycles,
        });
    }
    if error_code != DIST_MAILBOX_ERR_NONE {
        return Err(MailboxError::UnknownErrorCode(error_code));
    }
    Ok(status)
}

/// Coherent `<= 2 MiB` AllReduce staging ring allocated with
/// `HIP_HOST_MALLOC_COHERENT | HIP_HOST_MALLOC_MAPPED` and resolved for zero-copy GPU access.
///
/// Coherent host-mapped allocations are strictly restricted to small AR staging/control
/// rings (hard cap `MAX_COHERENT_AR_RING_BYTES`, 2 MiB); they must never back weights or KV.
#[allow(dead_code)]
pub(crate) struct CoherentArRing {
    host_ptr: *mut u8,
    dev_ptr: HipDevicePtr,
    len: usize,
    free_fn: unsafe extern "C" fn(host_ptr: *mut c_void) -> ffi::HipError,
}

// SAFETY: `CoherentArRing` uniquely owns its coherent host mapping and derived device
// pointer for its entire lifetime; callers synchronize GPU use before drop, and moving the
// owner to another thread is safe because HIP host allocations are process-global.
unsafe impl Send for CoherentArRing {}

#[allow(dead_code)]
impl CoherentArRing {
    /// Allocate a coherent AllReduce staging ring, rejecting `size == 0` or `> 2 MiB`.
    #[allow(dead_code)]
    pub(crate) fn new(api: &HipApi, size: usize) -> Result<Self, String> {
        validate_coherent_ar_ring_size(size)?;
        let Some(malloc) = api.hip_host_malloc else {
            return Err("hipHostMalloc unavailable".into());
        };
        let Some(free) = api.hip_host_free else {
            return Err("hipHostFree unavailable".into());
        };
        let Some(get_dptr) = api.hip_host_get_device_pointer else {
            return Err("hipHostGetDevicePointer unavailable".into());
        };
        let flags = HIP_HOST_MALLOC_COHERENT | HIP_HOST_MALLOC_MAPPED;
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host_ptr` is a valid out-pointer and `size` is within the verified 2 MiB cap.
        let rc = unsafe { malloc(&mut host_ptr, size, flags) };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            return Err(format!(
                "hipHostMalloc(coherent, {size} B) failed: {}",
                api.hip_err_str(rc)
            ));
        }
        let mut dev_ptr: HipDevicePtr = std::ptr::null_mut();
        // SAFETY: `host_ptr` came from hipHostMalloc above and `dev_ptr` is a valid out-pointer.
        let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr, 0) };
        if grc != HIP_SUCCESS || dev_ptr.is_null() {
            // SAFETY: `host_ptr` was allocated by `hipHostMalloc` above and is not yet owned.
            let _ = unsafe { free(host_ptr) };
            return Err(format!(
                "hipHostGetDevicePointer({size} B) failed: {}",
                api.hip_err_str(grc)
            ));
        }
        // SAFETY: `host_ptr` is a newly allocated, uniquely owned `size`-byte host mapping.
        // Zero-initializing ensures `mailbox()` and `payload_slice()` never observe uninit bytes.
        unsafe { std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, size) };
        Ok(Self {
            host_ptr: host_ptr.cast::<u8>(),
            dev_ptr,
            len: size,
            free_fn: free,
        })
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn host_ptr(&self) -> *const u8 {
        self.host_ptr.cast_const()
    }

    /// Raw GPU-visible device pointer for this coherent ring.
    ///
    /// # Safety
    /// Callers must ensure all GPU kernels and RDMA operations referencing this
    /// pointer complete before `CoherentArRing` is dropped (no automatic in-flight
    /// fence is held by `Drop`).
    #[inline]
    pub(crate) unsafe fn device_ptr(&self) -> HipDevicePtr {
        self.dev_ptr
    }

    /// Byte offset where payload memory starts (strictly disjoint from the 64 B mailbox).
    #[inline]
    pub(crate) fn payload_offset(&self) -> usize {
        std::mem::size_of::<HostTimeoutMailbox>().min(self.len)
    }

    /// Safe host view of the payload region strictly past the 64 B `HostTimeoutMailbox`
    /// so payload borrows never alias mailbox atomics.
    #[inline]
    pub(crate) fn payload_slice(&self) -> &[u8] {
        let off = self.payload_offset();
        let len = self.len - off;
        if len == 0 {
            return &[];
        }
        // SAFETY: `host_ptr` is zero-initialized, owned, live until `Drop`, and `[off..self.len]`
        // is strictly disjoint from `mailbox()` at `[0..off]`.
        unsafe { std::slice::from_raw_parts(self.host_ptr.add(off), len) }
    }

    /// Safe exclusive host view of the payload region strictly past the 64 B mailbox.
    #[inline]
    pub(crate) fn payload_slice_mut(&mut self) -> &mut [u8] {
        let off = self.payload_offset();
        let len = self.len - off;
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `&mut self` guarantees exclusive access to the zero-initialized live
        // mapping, and `[off..self.len]` is strictly disjoint from `mailbox()` at `[0..off]`.
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr.add(off), len) }
    }

    /// Checked mailbox view at offset `0..64` when space/alignment allow it.
    #[inline]
    pub(crate) fn mailbox(&self) -> Option<&HostTimeoutMailbox> {
        if self.len < std::mem::size_of::<HostTimeoutMailbox>() {
            return None;
        }
        let ptr = self.host_ptr.cast::<HostTimeoutMailbox>();
        if !ptr.is_aligned() {
            return None;
        }
        // SAFETY: pointer is aligned, zero-initialized, in-bounds, and disjoint from payload views.
        Some(unsafe { &*ptr })
    }

    /// Mutable mailbox view at offset `0..64` when space/alignment allow it.
    #[inline]
    pub(crate) fn mailbox_mut(&mut self) -> Option<&mut HostTimeoutMailbox> {
        if self.len < std::mem::size_of::<HostTimeoutMailbox>() {
            return None;
        }
        let ptr = self.host_ptr.cast::<HostTimeoutMailbox>();
        if !ptr.is_aligned() {
            return None;
        }
        // SAFETY: unique borrow of the zero-initialized owned live mapping; aligned and in-bounds.
        Some(unsafe { &mut *ptr })
    }

    /// Bounds-checked device pointer for a byte sub-range of the ring.
    ///
    /// # Safety
    /// Callers must ensure all GPU kernels and RDMA operations referencing the
    /// returned pointer complete before `CoherentArRing` is dropped.
    #[inline]
    pub(crate) unsafe fn device_range(&self, offset: usize, len: usize) -> Option<HipDevicePtr> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        let base = self.dev_ptr.cast::<u8>();
        // SAFETY: `end <= self.len`, so offset stays within the owned device mapping.
        Some(unsafe { base.add(offset) }.cast::<c_void>())
    }
}

impl Drop for CoherentArRing {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            // SAFETY: `host_ptr` was returned by `hipHostMalloc` and is freed exactly once here.
            let _ = unsafe { (self.free_fn)(self.host_ptr.cast::<c_void>()) };
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

struct RegisteredMrEntry {
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    unreg_fn: Option<unsafe extern "C" fn(host_ptr: *mut c_void) -> ffi::HipError>,
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
    send_dptr: Option<HipDevicePtr>,
    recv_dptr: Option<HipDevicePtr>,
}

// SAFETY: Device pointers derived from `hipHostRegister` are process-global valid pointers
// while `owner` (or the owning `Usb4Inner` before explicit `unregister_rdma_mr`) keeps the
// backing `memfd` mappings alive.
unsafe impl Send for RegisteredMrEntry {}

fn rdma_mr_cache() -> &'static Mutex<Vec<RegisteredMrEntry>> {
    static CACHE: OnceLock<Mutex<Vec<RegisteredMrEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Explicitly unregister cached `hipHostRegister` RDMA MR mappings before `memfd` unmap.
#[cfg_attr(not(feature = "usb4-rdma"), allow(dead_code))]
pub(crate) fn unregister_rdma_mr(
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
) {
    let mut entries = rdma_mr_cache().lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < entries.len() {
        let e = &entries[i];
        if e.send_hptr == send_hptr
            && e.send_len == send_len
            && e.recv_hptr == recv_hptr
            && e.recv_len == recv_len
        {
            let removed = entries.swap_remove(i);
            if let Some(unreg) = removed.unreg_fn {
                if removed.send_dptr.is_some() {
                    // SAFETY: `unreg_fn` is the paired `hipHostUnregister` for this cached
                    // `hipHostRegister` entry and the backing mapping is still live here.
                    let _ = unsafe { unreg(removed.send_hptr as *mut c_void) };
                }
                if removed.recv_dptr.is_some() {
                    // SAFETY: paired unregister for the cached recv registration, still live.
                    let _ = unsafe { unreg(removed.recv_hptr as *mut c_void) };
                }
            }
        } else {
            i += 1;
        }
    }
}

const MAX_RDMA_NEGATIVE_CACHE: usize = 64;

fn get_or_register_rdma_mrs_inner(
    api: &HipApi,
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    if std::env::var_os("DUBU_DEV_NO_UMA_RDMA_REG").is_some() {
        return None;
    }
    let (Some(reg), Some(get_dptr)) = (api.hip_host_register, api.hip_host_get_device_pointer)
    else {
        return None;
    };
    let mut entries = rdma_mr_cache().lock().unwrap_or_else(|e| e.into_inner());

    // Prune and unregister any entries whose CommBackend has been dropped.
    entries.retain(|e| {
        if !e.explicit_unreg && e.owner.as_ref().is_none_or(|w| w.strong_count() == 0) {
            if let Some(unreg) = e.unreg_fn.or(api.hip_host_unregister) {
                if e.send_dptr.is_some() {
                    // SAFETY: entry's owner was dropped; unregister the live send registration.
                    let _ = unsafe { unreg(e.send_hptr as *mut c_void) };
                }
                if e.recv_dptr.is_some() {
                    // SAFETY: entry's owner was dropped; unregister the live recv registration.
                    let _ = unsafe { unreg(e.recv_hptr as *mut c_void) };
                }
            }
            false
        } else {
            true
        }
    });

    let sk = send_hptr as usize;
    let rk = recv_hptr as usize;
    if let Some(e) = entries.iter().find(|e| {
        e.send_hptr == sk && e.send_len == send_len && e.recv_hptr == rk && e.recv_len == recv_len
    }) {
        return match (e.send_dptr, e.recv_dptr) {
            (Some(s), Some(r)) => Some((s, r)),
            _ => None,
        };
    }

    let reg_one = |ptr: *mut c_void, len: usize| -> Option<HipDevicePtr> {
        // SAFETY: caller supplies a live host MR mapping and length; `hipHostRegister`
        // registers that exact range and returns a HIP error code on failure.
        let rc = unsafe { reg(ptr, len, HIP_HOST_REGISTER_MAPPED) };
        if rc != HIP_SUCCESS {
            tracing::debug!("hipHostRegister({len}) failed ({rc}); using async copy fallback");
            return None;
        }
        let mut dptr: HipDevicePtr = std::ptr::null_mut();
        // SAFETY: `ptr` was just successfully registered and `dptr` is a valid out-pointer.
        let grc = unsafe { get_dptr(&mut dptr, ptr, 0) };
        if grc != HIP_SUCCESS || dptr.is_null() {
            if let Some(unreg) = api.hip_host_unregister {
                // SAFETY: roll back the just-completed registration for `ptr`.
                let _ = unsafe { unreg(ptr) };
            }
            tracing::debug!("hipHostGetDevicePointer({len}) failed ({grc}); using fallback");
            return None;
        }
        Some(dptr)
    };

    let send_dptr = reg_one(send_hptr.cast::<c_void>(), send_len);
    let recv_dptr = if send_dptr.is_some() {
        reg_one(recv_hptr as *mut c_void, recv_len)
    } else {
        None
    };
    if send_dptr.is_some()
        && recv_dptr.is_none()
        && let Some(unreg) = api.hip_host_unregister
    {
        // SAFETY: roll back the successful send registration because recv failed.
        let _ = unsafe { unreg(send_hptr.cast::<c_void>()) };
    }
    match (send_dptr, recv_dptr) {
        (Some(s), Some(r)) => {
            tracing::info!(
                "hiprtc zero-copy UMA RDMA MRs registered (send={send_len}B, recv={recv_len}B)"
            );
            entries.push(RegisteredMrEntry {
                owner,
                explicit_unreg,
                unreg_fn: api.hip_host_unregister,
                send_hptr: sk,
                send_len,
                recv_hptr: rk,
                recv_len,
                send_dptr: Some(s),
                recv_dptr: Some(r),
            });
            Some((s, r))
        }
        _ => {
            // Cache failed registrations (bounded) so hot collectives do not retry
            // `hipHostRegister` syscalls on every step when pinning is unavailable.
            let neg_count = entries.iter().filter(|e| e.send_dptr.is_none()).count();
            if neg_count >= MAX_RDMA_NEGATIVE_CACHE
                && let Some(pos) = entries.iter().position(|e| e.send_dptr.is_none())
            {
                entries.remove(pos);
            }
            entries.push(RegisteredMrEntry {
                owner,
                explicit_unreg,
                unreg_fn: None,
                send_hptr: sk,
                send_len,
                recv_hptr: rk,
                recv_len,
                send_dptr: None,
                recv_dptr: None,
            });
            None
        }
    }
}

pub(super) fn get_or_register_rdma_mrs(
    api: &HipApi,
    comm: &Arc<dyn crate::dist::CommBackend>,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(
        api,
        Some(Arc::downgrade(comm)),
        false,
        send_hptr,
        send_len,
        recv_hptr,
        recv_len,
    )
}

#[cfg(feature = "usb4-rdma")]
pub(super) fn get_or_register_rdma_mrs_explicit(
    api: &HipApi,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(api, None, true, send_hptr, send_len, recv_hptr, recv_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherent_ar_ring_cap_enforced() {
        assert_eq!(MAX_COHERENT_AR_RING_BYTES, 2 * 1024 * 1024);
        for size in [
            1usize,
            16,
            64,
            std::mem::size_of::<HostTimeoutMailbox>(),
            10 * 1024,
            14 * 1024,
            1024 * 1024,
            MAX_COHERENT_AR_RING_BYTES,
        ] {
            assert!(
                validate_coherent_ar_ring_size(size).is_ok(),
                "expected {size} B coherent AR ring to be accepted"
            );
        }
        for size in [0usize, MAX_COHERENT_AR_RING_BYTES + 1, usize::MAX] {
            assert!(
                validate_coherent_ar_ring_size(size).is_err(),
                "expected {size} B coherent AR ring to be rejected"
            );
        }
        fn assert_send<T: Send>() {}
        assert_send::<CoherentArRing>();
    }

    #[test]
    fn host_timeout_mailbox_abi_layout_matches_gpu() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(align_of::<HostTimeoutMailbox>(), 64);
        assert_eq!(size_of::<HostTimeoutMailbox>(), 64);
        assert_eq!(offset_of!(HostTimeoutMailbox, status), 0);
        assert_eq!(offset_of!(HostTimeoutMailbox, error_code), 4);
        assert_eq!(offset_of!(HostTimeoutMailbox, timeout_count), 8);
        assert_eq!(offset_of!(HostTimeoutMailbox, _pad0), 12);
        assert_eq!(offset_of!(HostTimeoutMailbox, last_seq), 16);
        assert_eq!(offset_of!(HostTimeoutMailbox, last_elapsed_cycles), 24);
        assert_eq!(offset_of!(HostTimeoutMailbox, _reserved), 32);
        assert_eq!(DIST_MAILBOX_STATUS_IDLE, 0);
        assert_eq!(DIST_MAILBOX_STATUS_WAITING, 1);
        assert_eq!(DIST_MAILBOX_STATUS_TIMEOUT, 2);
        assert_eq!(DIST_MAILBOX_STATUS_ERROR, 3);
        assert_eq!(DIST_MAILBOX_ERR_NONE, 0);
        assert_eq!(DIST_MAILBOX_ERR_WAIT_TIMEOUT, 1);
        assert_eq!(DIST_MAILBOX_ERR_INVALID_ARG, 2);
    }

    #[test]
    fn mailbox_status_encode_decode_and_timeout_error_mapping() {
        for status in [
            MailboxStatus::Idle,
            MailboxStatus::Waiting,
            MailboxStatus::Timeout,
            MailboxStatus::Error,
        ] {
            assert_eq!(MailboxStatus::decode(status.encode()), Some(status));
        }
        assert_eq!(MailboxStatus::decode(99), None);

        let mb = HostTimeoutMailbox::new();
        assert_eq!(mb.status(), MailboxStatus::Idle.encode());
        assert!(mb.check_dist_error().is_none());
        mb.record_fault(MailboxStatus::Waiting, DIST_MAILBOX_ERR_NONE, 0, 0);
        assert!(mb.check_dist_error().is_none());

        mb.reset_for_launch();
        // Transient error_code while status is still WAITING must not fire prematurely.
        mb.status
            .store(DIST_MAILBOX_STATUS_WAITING, Ordering::Release);
        mb.error_code
            .store(DIST_MAILBOX_ERR_WAIT_TIMEOUT, Ordering::Release);
        assert_eq!(mb.decode_error(), Ok(MailboxStatus::Waiting));
        assert!(mb.check_dist_error().is_none());

        mb.reset_for_launch();
        mb.record_fault(
            MailboxStatus::Timeout,
            DIST_MAILBOX_ERR_WAIT_TIMEOUT,
            42,
            5_000_001,
        );
        assert_eq!(mb.timeout_count(), 1);
        assert_eq!(mb.last_seq(), 42);
        assert_eq!(mb.last_elapsed_cycles(), 5_000_001);
        let err = mb
            .check_dist_error()
            .expect("timeout must map to DistError");
        assert!(matches!(err, crate::dist::DistError::Timeout(_)));
        assert!(err.to_string().contains("seq=42"));

        // Timeout error code wins even if status was stale.
        let stale = decode_mailbox_state(
            DIST_MAILBOX_STATUS_WAITING,
            DIST_MAILBOX_ERR_WAIT_TIMEOUT,
            3,
            7,
            5_100_000,
        );
        assert!(matches!(
            stale,
            Err(MailboxError::Timeout(MailboxTimeout {
                last_seq: 7,
                timeout_count: 3,
                last_elapsed_cycles: 5_100_000,
                ..
            }))
        ));

        let dev = decode_mailbox_state(
            DIST_MAILBOX_STATUS_ERROR,
            DIST_MAILBOX_ERR_INVALID_ARG,
            0,
            0,
            0,
        )
        .expect_err("device error must not decode as Ok");
        assert!(matches!(
            dev.into_dist_error(),
            crate::dist::DistError::Protocol(_)
        ));
        assert!(matches!(
            decode_mailbox_state(77, DIST_MAILBOX_ERR_NONE, 0, 0, 0),
            Err(MailboxError::UnknownStatus(77))
        ));
        assert!(matches!(
            decode_mailbox_state(DIST_MAILBOX_STATUS_IDLE, 11, 0, 0, 0),
            Err(MailboxError::UnknownErrorCode(11))
        ));
    }

    #[test]
    fn cycles_for_50ms_realistic_clocks_and_overflow_error() {
        assert_eq!(cycles_for_50ms(100_000_000).unwrap(), 5_000_000);
        assert_eq!(cycles_for_50ms(1_000_000_000).unwrap(), 50_000_000);
        assert_eq!(cycles_for_50ms(2_900_000_000).unwrap(), 145_000_000);
        assert!(cycles_for_50ms(0).is_err());
        assert!(cycles_for_50ms(10).is_err());
        assert_eq!(
            DIST_WAIT_TIMEOUT_CYCLES_DEFAULT,
            cycles_for_50ms(NOMINAL_WALL_CLOCK_HZ).unwrap()
        );
        // Overflowing rates return an explicit error instead of disabling timeout.
        let max_safe_hz = u64::MAX / 50;
        assert_eq!(
            cycles_for_50ms(max_safe_hz).unwrap(),
            max_safe_hz * 50 / 1_000
        );
        assert!(cycles_for_50ms(max_safe_hz + 1).is_err());
        assert!(cycles_for_50ms(u64::MAX).is_err());
    }
}
