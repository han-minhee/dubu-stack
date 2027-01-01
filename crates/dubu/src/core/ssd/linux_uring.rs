use std::collections::HashSet;
use std::ffi::c_void;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use super::{AsyncBlockStoreBackend, KV_BLOCK_ALIGN_BYTES};

const SYS_IO_URING_SETUP: isize = 425;
const SYS_IO_URING_ENTER: isize = 426;
const SYS_IO_URING_REGISTER: isize = 427;

const IORING_SETUP_IOPOLL: u32 = 1 << 0;
const IORING_SETUP_SQPOLL: u32 = 1 << 1;

const IORING_SQ_NEED_WAKEUP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_SQ_WAKEUP: u32 = 1 << 1;

const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;

const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_READ: u8 = 22;

const IORING_OFF_SQ_RING: i64 = 0;
const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 0x01;
const MAP_FAILED: *mut c_void = (-1isize) as *mut c_void;

use super::cold_tier::{DEFAULT_POLL_BUDGET_US, DEFAULT_SQ_THREAD_IDLE_MS};

const MIN_SQ_THREAD_IDLE_MS: u32 = 1;
const MAX_SQ_THREAD_IDLE_MS: u32 = 1_000;
const MAX_POLL_BUDGET_US: u32 = 10_000;

/// Configuration for the kernel SQPOLL idle window and the bounded completion busy-poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IoUringConfig {
    /// `io_uring_params.sq_thread_idle` in kernel milliseconds (`1` ms minimum non-zero).
    pub sq_thread_idle_ms: u32,
    /// Maximum user-space busy-poll window (microseconds) before blocking in
    /// `IORING_ENTER_GETEVENTS` so the host thread yields instead of starving APU PPT.
    pub poll_budget_us: u32,
}

impl Default for IoUringConfig {
    fn default() -> Self {
        Self {
            sq_thread_idle_ms: DEFAULT_SQ_THREAD_IDLE_MS,
            poll_budget_us: DEFAULT_POLL_BUDGET_US,
        }
    }
}

impl IoUringConfig {
    /// Clamp to kernel-supported bounds: `sq_thread_idle_ms` is non-zero milliseconds in
    /// `1..=1000` (never `0`, which would let the kernel pick its 1000 ms default) and
    /// `poll_budget_us` never exceeds 10 ms.
    pub(crate) fn sanitized(self) -> Self {
        Self {
            sq_thread_idle_ms: self
                .sq_thread_idle_ms
                .clamp(MIN_SQ_THREAD_IDLE_MS, MAX_SQ_THREAD_IDLE_MS),
            poll_budget_us: self.poll_budget_us.min(MAX_POLL_BUDGET_US),
        }
    }

    pub(crate) fn is_valid(&self) -> bool {
        (MIN_SQ_THREAD_IDLE_MS..=MAX_SQ_THREAD_IDLE_MS).contains(&self.sq_thread_idle_ms)
            && self.poll_budget_us <= MAX_POLL_BUDGET_US
    }
}

/// Returns true when `path` resolves to a Linux block device backed by `dm-crypt`, either
/// directly or through a stacked device-mapper slave chain. dm-crypt queues do not implement
/// polling, so callers must drop `IORING_SETUP_IOPOLL` while keeping `O_DIRECT` +
/// `IORING_REGISTER_BUFFERS` (`READ_FIXED`).
pub(crate) fn path_backed_by_dm_crypt(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    use std::os::unix::fs::MetadataExt;
    let dev = meta.dev();
    // glibc/Linux 64-bit dev_t encoding (same as `gnu_dev_major` / `gnu_dev_minor`).
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    dm_crypt_from_sysfs(major as u32, minor as u32, Path::new("/sys"))
}

/// Testable sysfs-backed `dm-crypt` probe for a block device `major:minor`.
///
/// Walks `/sys/dev/block/<major>:<minor>`, checking `dm/uuid` for the `CRYPT-` prefix and
/// `/sys/block/<name>/dm/name` / `dm/name` as fallbacks, then recursively explores
/// `slaves/*` with a visited set so stacked device-mapper cycles cannot loop.
pub(crate) fn dm_crypt_from_sysfs(major: u32, minor: u32, sysfs_root: &Path) -> bool {
    let start = sysfs_root
        .join("dev")
        .join("block")
        .join(format!("{major}:{minor}"));
    if !start.exists() {
        return false;
    }
    let mut visited = HashSet::new();
    dm_crypt_walk(&start, sysfs_root, &mut visited, 0)
}

fn dm_crypt_walk(
    dev_dir: &Path,
    sysfs_root: &Path,
    visited: &mut HashSet<PathBuf>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let canonical = std::fs::canonicalize(dev_dir).unwrap_or_else(|_| dev_dir.to_path_buf());
    if !visited.insert(canonical.clone()) {
        return false;
    }
    if let Ok(uuid) = std::fs::read_to_string(canonical.join("dm").join("uuid"))
        && uuid.trim_start().starts_with("CRYPT-")
    {
        return true;
    }
    if let Some(name) = canonical.file_name().and_then(|n| n.to_str()) {
        let block_dm_name = sysfs_root.join("block").join(name).join("dm").join("name");
        if let Ok(dm_name) = std::fs::read_to_string(&block_dm_name)
            && dm_name.to_ascii_lowercase().contains("crypt")
        {
            return true;
        }
        if let Ok(dm_name) = std::fs::read_to_string(canonical.join("dm").join("name"))
            && dm_name.to_ascii_lowercase().contains("crypt")
        {
            return true;
        }
    }
    if let Ok(entries) = std::fs::read_dir(canonical.join("slaves")) {
        for entry in entries.flatten() {
            if dm_crypt_walk(&entry.path(), sysfs_root, visited, depth + 1) {
                return true;
            }
        }
    }
    false
}

unsafe extern "C" {
    fn syscall(number: isize, ...) -> isize;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn close(fd: i32) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad2: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

struct RingState {
    ring_fd: i32,
    setup_flags: u32,
    sq_ptr: *mut u8,
    sq_len: usize,
    cq_ptr: *mut u8,
    cq_len: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_len: usize,
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
    sq_mask: u32,
    cq_mask: u32,
    sq_entries: usize,
    buffers_registered: bool,
    n_registered: usize,
}

// SAFETY: Protected by `Mutex<RingState>`; kernel io_uring fds & mmaps are process-wide.
unsafe impl Send for RingState {}

impl Drop for RingState {
    fn drop(&mut self) {
        unsafe {
            if self.buffers_registered {
                let _ = syscall(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd,
                    IORING_UNREGISTER_BUFFERS,
                    null_mut::<c_void>(),
                    0u32,
                );
            }
            if !self.sqes_ptr.is_null() {
                let _ = munmap(self.sqes_ptr as *mut c_void, self.sqes_len);
            }
            if !self.cq_ptr.is_null() {
                let _ = munmap(self.cq_ptr as *mut c_void, self.cq_len);
            }
            if !self.sq_ptr.is_null() {
                let _ = munmap(self.sq_ptr as *mut c_void, self.sq_len);
            }
            if self.ring_fd >= 0 {
                let _ = close(self.ring_fd);
            }
        }
    }
}

#[inline]
fn encode_backend(b: AsyncBlockStoreBackend) -> u8 {
    match b {
        AsyncBlockStoreBackend::LinuxIoUringSqpollIopoll => 0,
        AsyncBlockStoreBackend::LinuxIoUringSqpoll => 1,
        AsyncBlockStoreBackend::LinuxIoUring => 2,
        AsyncBlockStoreBackend::MacOsMtlIo => 3,
        AsyncBlockStoreBackend::WindowsDirectStorage => 4,
        AsyncBlockStoreBackend::DirectBlockPool => 5,
    }
}

#[inline]
fn decode_backend(code: u8) -> AsyncBlockStoreBackend {
    match code {
        0 => AsyncBlockStoreBackend::LinuxIoUringSqpollIopoll,
        1 => AsyncBlockStoreBackend::LinuxIoUringSqpoll,
        2 => AsyncBlockStoreBackend::LinuxIoUring,
        3 => AsyncBlockStoreBackend::MacOsMtlIo,
        4 => AsyncBlockStoreBackend::WindowsDirectStorage,
        _ => AsyncBlockStoreBackend::DirectBlockPool,
    }
}

pub(crate) struct IoUringContext {
    ring: Mutex<RingState>,
    entries: u32,
    iovec_specs: Vec<(usize, usize)>,
    backend_code: std::sync::atomic::AtomicU8,
    config: IoUringConfig,
    broken: AtomicBool,
}

impl IoUringContext {
    pub(crate) fn new(
        entries: u32,
        iovec_specs: &[(usize, usize)],
        allow_iopoll: bool,
    ) -> Option<Self> {
        Self::new_with_config(entries, iovec_specs, allow_iopoll, IoUringConfig::default())
    }

    pub(crate) fn new_with_config(
        entries: u32,
        iovec_specs: &[(usize, usize)],
        allow_iopoll: bool,
        config: IoUringConfig,
    ) -> Option<Self> {
        let config = config.sanitized();
        debug_assert!(config.is_valid());
        let mut candidates = Vec::new();
        if allow_iopoll {
            candidates.push((
                IORING_SETUP_SQPOLL | IORING_SETUP_IOPOLL,
                AsyncBlockStoreBackend::LinuxIoUringSqpollIopoll,
            ));
        }
        candidates.push((
            IORING_SETUP_SQPOLL,
            AsyncBlockStoreBackend::LinuxIoUringSqpoll,
        ));
        candidates.push((0u32, AsyncBlockStoreBackend::LinuxIoUring));

        for (flags, backend) in candidates {
            if let Some(state) = Self::try_init(entries, flags, iovec_specs, config) {
                return Some(Self {
                    ring: Mutex::new(state),
                    entries,
                    iovec_specs: iovec_specs.to_vec(),
                    backend_code: std::sync::atomic::AtomicU8::new(encode_backend(backend)),
                    config,
                    broken: AtomicBool::new(false),
                });
            }
        }
        None
    }

    #[allow(dead_code)]
    pub(crate) fn new_plain(entries: u32) -> Option<Self> {
        let config = IoUringConfig::default();
        let state = Self::try_init(entries, 0u32, &[], config)?;
        Some(Self {
            ring: Mutex::new(state),
            entries,
            iovec_specs: Vec::new(),
            backend_code: std::sync::atomic::AtomicU8::new(encode_backend(
                AsyncBlockStoreBackend::LinuxIoUring,
            )),
            config,
            broken: AtomicBool::new(false),
        })
    }

    pub(crate) fn config(&self) -> IoUringConfig {
        self.config
    }

    fn try_init(
        entries: u32,
        flags: u32,
        iovec_specs: &[(usize, usize)],
        config: IoUringConfig,
    ) -> Option<RingState> {
        let mut params = IoUringParams {
            flags,
            // Kernel unit is milliseconds. 1 ms is the minimum non-zero value; 0 would
            // select the kernel default of 1000 ms (burning an extra core on APU PPT).
            sq_thread_idle: if (flags & IORING_SETUP_SQPOLL) != 0 {
                config.sq_thread_idle_ms.max(MIN_SQ_THREAD_IDLE_MS)
            } else {
                0
            },
            ..Default::default()
        };
        let fd = unsafe {
            syscall(
                SYS_IO_URING_SETUP,
                entries.max(8) as usize,
                &mut params as *mut IoUringParams,
            )
        };
        if fd < 0 {
            return None;
        }
        let ring_fd = fd as i32;

        let sq_len = params.sq_off.array as usize
            + (params.sq_entries as usize) * std::mem::size_of::<u32>();
        let cq_len = params.cq_off.cqes as usize
            + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let sqes_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();

        let sq_ptr = unsafe {
            mmap(
                null_mut(),
                sq_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ptr == MAP_FAILED {
            unsafe {
                let _ = close(ring_fd);
            }
            return None;
        }
        let cq_ptr = unsafe {
            mmap(
                null_mut(),
                cq_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                ring_fd,
                IORING_OFF_CQ_RING,
            )
        };
        if cq_ptr == MAP_FAILED {
            unsafe {
                let _ = munmap(sq_ptr, sq_len);
                let _ = close(ring_fd);
            }
            return None;
        }
        let sqes_ptr = unsafe {
            mmap(
                null_mut(),
                sqes_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                ring_fd,
                IORING_OFF_SQES,
            )
        };
        if sqes_ptr == MAP_FAILED {
            unsafe {
                let _ = munmap(cq_ptr, cq_len);
                let _ = munmap(sq_ptr, sq_len);
                let _ = close(ring_fd);
            }
            return None;
        }

        let sq_mask = unsafe {
            *(sq_ptr as *const u8)
                .add(params.sq_off.ring_mask as usize)
                .cast::<u32>()
        };
        let cq_mask = unsafe {
            *(cq_ptr as *const u8)
                .add(params.cq_off.ring_mask as usize)
                .cast::<u32>()
        };

        let mut buffers_registered = false;
        let mut n_registered = 0usize;
        if !iovec_specs.is_empty() {
            let iovecs: Vec<IoVec> = iovec_specs
                .iter()
                .map(|&(addr, len)| IoVec {
                    iov_base: addr as *mut c_void,
                    iov_len: len,
                })
                .collect();
            let reg_rc = unsafe {
                syscall(
                    SYS_IO_URING_REGISTER,
                    ring_fd,
                    IORING_REGISTER_BUFFERS,
                    iovecs.as_ptr(),
                    iovecs.len() as u32,
                )
            };
            if reg_rc == 0 {
                buffers_registered = true;
                n_registered = iovecs.len();
            }
        }

        Some(RingState {
            ring_fd,
            setup_flags: flags,
            sq_ptr: sq_ptr as *mut u8,
            sq_len,
            cq_ptr: cq_ptr as *mut u8,
            cq_len,
            sqes_ptr: sqes_ptr as *mut IoUringSqe,
            sqes_len,
            sq_off: params.sq_off,
            cq_off: params.cq_off,
            sq_mask,
            cq_mask,
            sq_entries: params.sq_entries as usize,
            buffers_registered,
            n_registered,
        })
    }

    pub(crate) fn backend(&self) -> AsyncBlockStoreBackend {
        decode_backend(self.backend_code.load(Ordering::Relaxed))
    }

    pub(crate) fn buffers_registered(&self) -> bool {
        let guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.buffers_registered
    }

    pub(crate) fn registered_buffers_count(&self) -> usize {
        let guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.buffers_registered {
            guard.n_registered
        } else {
            0
        }
    }

    pub(crate) fn iopoll_enabled(&self) -> bool {
        if self.broken.load(Ordering::Relaxed) {
            return false;
        }
        let guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.setup_flags & IORING_SETUP_IOPOLL) != 0
    }

    pub(crate) fn sqpoll_enabled(&self) -> bool {
        if self.broken.load(Ordering::Relaxed) {
            return false;
        }
        let guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.setup_flags & IORING_SETUP_SQPOLL) != 0
    }

    pub(crate) fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Relaxed)
    }

    /// Rebuild the ring without `IORING_SETUP_IOPOLL` after a filesystem/device rejects
    /// polled direct I/O (`EINVAL`/`EOPNOTSUPP`). Registered buffers are re-registered
    /// against the same backing slabs, so `READ_FIXED` keeps working without IOPOLL.
    pub(crate) fn downgrade_iopoll(&self) -> bool {
        if self.broken.load(Ordering::Relaxed) {
            return false;
        }
        let mut guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if (guard.setup_flags & IORING_SETUP_IOPOLL) == 0 {
            return true;
        }
        for (flags, backend) in [
            (
                IORING_SETUP_SQPOLL,
                AsyncBlockStoreBackend::LinuxIoUringSqpoll,
            ),
            (0u32, AsyncBlockStoreBackend::LinuxIoUring),
        ] {
            if let Some(new_state) =
                Self::try_init(self.entries, flags, &self.iovec_specs, self.config)
            {
                *guard = new_state;
                self.backend_code
                    .store(encode_backend(backend), Ordering::Relaxed);
                return true;
            }
        }
        self.broken.store(true, Ordering::Release);
        false
    }

    /// Execute a batch of reads using `IORING_OP_READ_FIXED` into pre-registered
    /// [`super::FixedBufferPool`] slots. Tuple: `(slot_idx, offset, byte_len, slot_ptr, slot_cap)`.
    pub(crate) fn submit_reads_fixed(
        &self,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        reqs: &[(usize, u64, usize, *mut u8, usize)],
    ) -> io::Result<()> {
        let (res, _safe_to_release) = self.submit_reads_fixed_checked(buffered_fd, direct_fd, reqs);
        res
    }

    /// Execute a batch of fixed-buffer reads, returning `(result, safe_to_release_buffers)`.
    ///
    /// When `safe_to_release_buffers` is `false`, at least one submitted SQE could not be
    /// drained from the CQ ring after an unrecoverable error; callers MUST keep those buffers
    /// pinned/quarantined so the kernel cannot DMA into recycled pool slots.
    pub(crate) fn submit_reads_fixed_checked(
        &self,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        reqs: &[(usize, u64, usize, *mut u8, usize)],
    ) -> (io::Result<()>, bool) {
        if reqs.is_empty() {
            return (Ok(()), true);
        }
        if self.broken.load(Ordering::Relaxed) {
            return (
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "io_uring disabled after filesystem rejection",
                )),
                true,
            );
        }

        let mut guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        match Self::submit_with_state(
            &guard,
            buffered_fd,
            direct_fd,
            reqs,
            self.config.poll_budget_us,
        ) {
            (Ok(()), safe) => (Ok(()), safe),
            (Err(err), safe_first) => {
                if !safe_first {
                    self.broken.store(true, Ordering::Release);
                    return (Err(err), false);
                }
                let is_unsup = err.kind() == io::ErrorKind::Unsupported
                    || matches!(err.raw_os_error(), Some(22) | Some(95));
                // Real NVMe/Linux filesystems without hardware poll queues often reject IOPOLL
                // at submit time (`EINVAL`/`EOPNOTSUPP`); downgrade once to non-IOPOLL io_uring.
                if is_unsup && (guard.setup_flags & IORING_SETUP_IOPOLL) != 0 {
                    for (flags, backend) in [
                        (
                            IORING_SETUP_SQPOLL,
                            AsyncBlockStoreBackend::LinuxIoUringSqpoll,
                        ),
                        (0u32, AsyncBlockStoreBackend::LinuxIoUring),
                    ] {
                        if let Some(new_state) =
                            Self::try_init(self.entries, flags, &self.iovec_specs, self.config)
                        {
                            *guard = new_state;
                            self.backend_code
                                .store(encode_backend(backend), Ordering::Relaxed);
                            match Self::submit_with_state(
                                &guard,
                                buffered_fd,
                                direct_fd,
                                reqs,
                                self.config.poll_budget_us,
                            ) {
                                (Ok(()), safe2) => return (Ok(()), safe2),
                                (Err(err2), safe2) => {
                                    let is_unsup2 = err2.kind() == io::ErrorKind::Unsupported
                                        || matches!(err2.raw_os_error(), Some(22) | Some(95));
                                    if !safe2 || is_unsup2 {
                                        self.broken.store(true, Ordering::Release);
                                    }
                                    return (Err(err2), safe2);
                                }
                            }
                        }
                    }
                }
                if is_unsup {
                    self.broken.store(true, Ordering::Release);
                }
                (Err(err), true)
            }
        }
    }

    fn submit_with_state(
        guard: &RingState,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        reqs: &[(usize, u64, usize, *mut u8, usize)],
        poll_budget_us: u32,
    ) -> (io::Result<()>, bool) {
        let is_iopoll = (guard.setup_flags & IORING_SETUP_IOPOLL) != 0;
        let sq_head_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.head as usize) as *const AtomicU32 };
        let sq_tail_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.tail as usize) as *const AtomicU32 };
        let sq_flags_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.flags as usize) as *const AtomicU32 };
        let sq_array_ptr = unsafe { guard.sq_ptr.add(guard.sq_off.array as usize) as *mut u32 };

        let cq_head_ptr =
            unsafe { guard.cq_ptr.add(guard.cq_off.head as usize) as *const AtomicU32 };
        let cq_tail_ptr =
            unsafe { guard.cq_ptr.add(guard.cq_off.tail as usize) as *const AtomicU32 };
        let cqes_ptr = unsafe { guard.cq_ptr.add(guard.cq_off.cqes as usize) as *const IoUringCqe };

        let is_sqpoll = (guard.setup_flags & IORING_SETUP_SQPOLL) != 0;
        let max_batch = guard.sq_entries.max(1);
        for chunk in reqs.chunks(max_batch) {
            let mut tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };
            let mut submitted_count = 0u32;
            for (i, &(slot_idx, offset, byte_len, slot_ptr, slot_cap)) in chunk.iter().enumerate() {
                if byte_len == 0 {
                    continue;
                }
                // Wait for SQ slot if SQPOLL kernel thread is still draining earlier entries.
                while tail.wrapping_sub(unsafe { (*sq_head_ptr).load(Ordering::Acquire) })
                    >= guard.sq_entries as u32
                {
                    std::hint::spin_loop();
                }
                let idx = (tail & guard.sq_mask) as usize;
                let use_direct = direct_fd.is_some()
                    && offset.is_multiple_of(KV_BLOCK_ALIGN_BYTES as u64)
                    && (byte_len.is_multiple_of(KV_BLOCK_ALIGN_BYTES) || is_iopoll);
                let fd = if use_direct {
                    direct_fd.unwrap_or(buffered_fd)
                } else if is_iopoll {
                    // IOPOLL strictly requires an O_DIRECT fd; nothing was published yet.
                    return (
                        Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "IORING_SETUP_IOPOLL requires 4KiB-aligned O_DIRECT file",
                        )),
                        true,
                    );
                } else {
                    buffered_fd
                };
                let read_len = if use_direct {
                    crate::core::dtype::align_up(byte_len, KV_BLOCK_ALIGN_BYTES).min(slot_cap)
                } else {
                    byte_len
                };
                let use_fixed = guard.buffers_registered && slot_idx < guard.n_registered;
                let sqe = IoUringSqe {
                    opcode: if use_fixed {
                        IORING_OP_READ_FIXED
                    } else {
                        IORING_OP_READ
                    },
                    flags: 0,
                    ioprio: 0,
                    fd,
                    off: offset,
                    addr: slot_ptr as u64,
                    len: read_len as u32,
                    rw_flags: 0,
                    user_data: i as u64 + 1,
                    buf_index: if use_fixed { slot_idx as u16 } else { 0 },
                    personality: 0,
                    splice_fd_in: 0,
                    pad2: [0, 0],
                };
                unsafe {
                    *guard.sqes_ptr.add(idx) = sqe;
                    *sq_array_ptr.add(idx) = idx as u32;
                }
                tail = tail.wrapping_add(1);
                submitted_count += 1;
            }

            if submitted_count == 0 {
                continue;
            }
            unsafe {
                (*sq_tail_ptr).store(tail, Ordering::Release);
            }

            let mut to_submit = submitted_count;
            let mut completed = 0u32;
            let mut first_err: Option<io::Error> = None;
            let poll_deadline = if poll_budget_us > 0 {
                Some(Instant::now() + Duration::from_micros(poll_budget_us as u64))
            } else {
                None
            };
            let mut busy_poll = poll_deadline.is_some();
            while completed < submitted_count {
                let sq_flags = unsafe { (*sq_flags_ptr).load(Ordering::Acquire) };
                let need_wakeup = is_sqpoll && (sq_flags & IORING_SQ_NEED_WAKEUP) != 0;
                let wake_flag = if need_wakeup {
                    IORING_ENTER_SQ_WAKEUP
                } else {
                    0
                };
                let rem = submitted_count - completed;
                // Bounded user-space poll peeks completions with `min_complete = 0` so
                // contend-free paths avoid an immediate blocking sleep. Once the
                // `poll_budget_us` window expires, block in GETEVENTS with `min_complete = rem`
                // so the host yields instead of spinning forever and starving APU PPT.
                let min_complete = if busy_poll { 0u32 } else { rem };
                let enter_flags = IORING_ENTER_GETEVENTS | wake_flag;
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        guard.ring_fd,
                        to_submit,
                        min_complete,
                        enter_flags,
                        null_mut::<c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    let os_err = io::Error::last_os_error();
                    if os_err.raw_os_error() == Some(4) {
                        // EINTR: retry preserving `to_submit`.
                        continue;
                    }
                    // Drain any already-submitted CQEs before declaring buffer safety.
                    // Under SQPOLL the kernel thread can consume published SQEs
                    // independently of `io_uring_enter`, so do not subtract `to_submit`
                    // on syscall failure.
                    let outstanding = if is_sqpoll {
                        submitted_count.saturating_sub(completed)
                    } else {
                        submitted_count.saturating_sub(to_submit + completed)
                    };
                    let mut drained_ok = outstanding == 0;
                    if outstanding > 0 {
                        let mut drain_rem = outstanding;
                        let mut drain_head = unsafe { (*cq_head_ptr).load(Ordering::Relaxed) };
                        for _ in 0..8 {
                            let drc = unsafe {
                                syscall(
                                    SYS_IO_URING_ENTER,
                                    guard.ring_fd,
                                    0u32,
                                    drain_rem,
                                    IORING_ENTER_GETEVENTS,
                                    null_mut::<c_void>(),
                                    0usize,
                                )
                            };
                            if drc < 0 {
                                if io::Error::last_os_error().raw_os_error() == Some(4) {
                                    continue;
                                }
                                break;
                            }
                            let cq_tail = unsafe { (*cq_tail_ptr).load(Ordering::Acquire) };
                            while drain_head != cq_tail {
                                drain_head = drain_head.wrapping_add(1);
                                drain_rem = drain_rem.saturating_sub(1);
                            }
                            unsafe {
                                (*cq_head_ptr).store(drain_head, Ordering::Release);
                            }
                            if drain_rem == 0 {
                                drained_ok = true;
                                break;
                            }
                        }
                    }
                    return (Err(os_err), drained_ok);
                }
                to_submit = to_submit.saturating_sub(rc as u32);

                let mut cq_head = unsafe { (*cq_head_ptr).load(Ordering::Relaxed) };
                let cq_tail = unsafe { (*cq_tail_ptr).load(Ordering::Acquire) };
                while cq_head != cq_tail {
                    let cqe = unsafe { *cqes_ptr.add((cq_head & guard.cq_mask) as usize) };
                    cq_head = cq_head.wrapping_add(1);
                    completed += 1;
                    if cqe.res < 0 && first_err.is_none() {
                        let errno = -cqe.res;
                        first_err = Some(io::Error::from_raw_os_error(errno));
                    } else if cqe.res >= 0 {
                        let req_idx = (cqe.user_data as usize).saturating_sub(1);
                        if let Some(&(_, _, need_len, _, _)) = chunk.get(req_idx)
                            && (cqe.res as usize) < need_len
                            && first_err.is_none()
                        {
                            first_err = Some(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                format!(
                                    "io_uring short read: got {} bytes, expected {need_len}",
                                    cqe.res
                                ),
                            ));
                        }
                    }
                }
                unsafe {
                    (*cq_head_ptr).store(cq_head, Ordering::Release);
                }
                if completed >= submitted_count {
                    break;
                }
                if busy_poll {
                    match poll_deadline {
                        Some(deadline) if Instant::now() < deadline => std::hint::spin_loop(),
                        _ => busy_poll = false,
                    }
                }
            }
            if let Some(err) = first_err {
                return (Err(err), true);
            }
        }
        (Ok(()), true)
    }

    /// Sliding-window pipelined `IORING_OP_READ` batch using up to `qd = sq_entries.min(256)`
    /// concurrent slots inside `slab_ptr` (`slot_cap` bytes per slot, 4 KiB-aligned).
    /// Invokes `on_span(span_idx, bytes)` at most once for every span that completes cleanly
    /// through the ring. Returns `(skipped_indices, saw_einval)` for any span that exceeded
    /// `slot_cap`, could not be 4 KiB-aligned under `O_DIRECT`, or hit `EINVAL` (which callers
    /// should satisfy via `pread` fallback).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn submit_reads_pipelined<F>(
        &self,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        spans: &[(u64, usize)],
        file_len: u64,
        slab_ptr: *mut u8,
        slab_slots: usize,
        slot_cap: usize,
        mut on_span: F,
    ) -> io::Result<(Vec<usize>, bool)>
    where
        F: FnMut(usize, &[u8]),
    {
        let mut skipped = Vec::new();
        if spans.is_empty() {
            return Ok((skipped, false));
        }
        if self.broken.load(Ordering::Relaxed) {
            skipped.extend(0..spans.len());
            return Ok((skipped, false));
        }

        let guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let qd = guard.sq_entries.min(slab_slots).max(1);
        let sq_head_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.head as usize) as *const AtomicU32 };
        let sq_tail_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.tail as usize) as *const AtomicU32 };
        let sq_flags_ptr =
            unsafe { guard.sq_ptr.add(guard.sq_off.flags as usize) as *const AtomicU32 };
        let sq_array_ptr = unsafe { guard.sq_ptr.add(guard.sq_off.array as usize) as *mut u32 };

        let cq_head_ptr =
            unsafe { guard.cq_ptr.add(guard.cq_off.head as usize) as *const AtomicU32 };
        let cq_tail_ptr =
            unsafe { guard.cq_ptr.add(guard.cq_off.tail as usize) as *const AtomicU32 };
        let cqes_ptr = unsafe { guard.cq_ptr.add(guard.cq_off.cqes as usize) as *const IoUringCqe };

        let is_sqpoll = (guard.setup_flags & IORING_SETUP_SQPOLL) != 0;
        let use_fixed = guard.buffers_registered && guard.n_registered > 0;
        let use_direct_base = direct_fd.is_some();
        let mut saw_einval = false;
        let mut first_err: Option<io::Error> = None;

        let mut free_slots: Vec<usize> = (0..qd).rev().collect();
        // (span_idx, head_pad, len, expected_read_len)
        let mut slot_meta: Vec<(usize, usize, usize, usize)> = vec![(0, 0, 0, 0); qd];
        let mut next_span = 0usize;
        let mut in_flight = 0usize;
        let mut pending_submit = 0u32;
        let mut sq_tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };

        while (next_span < spans.len() && !saw_einval && first_err.is_none()) || in_flight > 0 {
            let mut newly_enqueued = 0u32;
            while next_span < spans.len() && !saw_einval && first_err.is_none() && in_flight < qd {
                let sp_idx = next_span;
                next_span += 1;
                let (offset, len) = spans[sp_idx];
                if len == 0 {
                    on_span(sp_idx, &[]);
                    continue;
                }
                let (fd, req_off, req_len, head_pad) = if use_direct_base {
                    let aligned_off = offset & !((KV_BLOCK_ALIGN_BYTES as u64) - 1);
                    let hpad = (offset - aligned_off) as usize;
                    let alen = crate::core::dtype::align_up(hpad + len, KV_BLOCK_ALIGN_BYTES);
                    if alen > slot_cap || aligned_off + (alen as u64) > file_len {
                        skipped.push(sp_idx);
                        continue;
                    }
                    (direct_fd.unwrap_or(buffered_fd), aligned_off, alen, hpad)
                } else {
                    if len > slot_cap {
                        skipped.push(sp_idx);
                        continue;
                    }
                    (buffered_fd, offset, len, 0usize)
                };

                if sq_tail.wrapping_sub(unsafe { (*sq_head_ptr).load(Ordering::Acquire) })
                    >= guard.sq_entries as u32
                {
                    next_span = sp_idx;
                    break;
                }
                let Some(slot) = free_slots.pop() else {
                    next_span = sp_idx;
                    break;
                };
                let sq_idx = (sq_tail & guard.sq_mask) as usize;
                // SAFETY: `slot < qd <= slab_slots`, so `[slot * slot_cap .. (slot + 1) * slot_cap]`
                // is within the caller-owned `AlignedBuf` and exclusively owned while in flight.
                let addr = unsafe { slab_ptr.add(slot * slot_cap) } as u64;
                let sqe = IoUringSqe {
                    opcode: if use_fixed {
                        IORING_OP_READ_FIXED
                    } else {
                        IORING_OP_READ
                    },
                    flags: 0,
                    ioprio: 0,
                    fd,
                    off: req_off,
                    addr,
                    len: req_len as u32,
                    rw_flags: 0,
                    user_data: slot as u64 + 1,
                    buf_index: 0,
                    personality: 0,
                    splice_fd_in: 0,
                    pad2: [0, 0],
                };
                unsafe {
                    *guard.sqes_ptr.add(sq_idx) = sqe;
                    *sq_array_ptr.add(sq_idx) = sq_idx as u32;
                }
                slot_meta[slot] = (sp_idx, head_pad, len, req_len);
                sq_tail = sq_tail.wrapping_add(1);
                newly_enqueued += 1;
                pending_submit = pending_submit.saturating_add(1);
                in_flight += 1;
            }

            if newly_enqueued > 0 {
                unsafe {
                    (*sq_tail_ptr).store(sq_tail, Ordering::Release);
                }
            }
            if in_flight == 0 {
                continue;
            }

            let min_complete =
                if in_flight >= qd || next_span >= spans.len() || saw_einval || first_err.is_some()
                {
                    1u32
                } else {
                    0u32
                };
            let sq_flags = unsafe { (*sq_flags_ptr).load(Ordering::Acquire) };
            let need_wakeup = is_sqpoll && (sq_flags & IORING_SQ_NEED_WAKEUP) != 0;
            let enter_flags = if min_complete > 0 {
                IORING_ENTER_GETEVENTS
            } else {
                0
            } | if need_wakeup {
                IORING_ENTER_SQ_WAKEUP
            } else {
                0
            };
            if pending_submit > 0 || min_complete > 0 || need_wakeup {
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        guard.ring_fd,
                        pending_submit,
                        min_complete,
                        enter_flags,
                        null_mut::<c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    let os_err = io::Error::last_os_error();
                    if os_err.raw_os_error() == Some(4) {
                        // EINTR: keep `pending_submit` intact and retry on next loop pass.
                        continue;
                    }
                    // Drain any already-in-flight CQEs before exiting.
                    let mut rem = in_flight.saturating_sub(pending_submit as usize);
                    if rem > 0 {
                        let mut dhead = unsafe { (*cq_head_ptr).load(Ordering::Relaxed) };
                        for _ in 0..8 {
                            let drc = unsafe {
                                syscall(
                                    SYS_IO_URING_ENTER,
                                    guard.ring_fd,
                                    0u32,
                                    rem as u32,
                                    IORING_ENTER_GETEVENTS,
                                    null_mut::<c_void>(),
                                    0usize,
                                )
                            };
                            if drc < 0 {
                                if io::Error::last_os_error().raw_os_error() == Some(4) {
                                    continue;
                                }
                                self.broken.store(true, Ordering::Release);
                                break;
                            }
                            let dtail = unsafe { (*cq_tail_ptr).load(Ordering::Acquire) };
                            while dhead != dtail {
                                dhead = dhead.wrapping_add(1);
                                rem = rem.saturating_sub(1);
                            }
                            unsafe {
                                (*cq_head_ptr).store(dhead, Ordering::Release);
                            }
                            if rem == 0 {
                                break;
                            }
                        }
                        if rem > 0 {
                            self.broken.store(true, Ordering::Release);
                        }
                    }
                    if first_err.is_none() {
                        first_err = Some(os_err);
                    }
                    break;
                }
                pending_submit = pending_submit.saturating_sub(rc as u32);
            }

            // Guard CQ head publication so a panicking `on_span` callback never leaks CQ entries.
            struct CqHeadGuard {
                ptr: *const AtomicU32,
                head: u32,
            }
            impl Drop for CqHeadGuard {
                fn drop(&mut self) {
                    // SAFETY: `cq_head_ptr` lives for the entire `RingState` lock guard.
                    unsafe { (*self.ptr).store(self.head, Ordering::Release) };
                }
            }
            let mut cq_guard = CqHeadGuard {
                ptr: cq_head_ptr,
                head: unsafe { (*cq_head_ptr).load(Ordering::Relaxed) },
            };
            let cq_tail = unsafe { (*cq_tail_ptr).load(Ordering::Acquire) };
            while cq_guard.head != cq_tail {
                let cqe = unsafe { *cqes_ptr.add((cq_guard.head & guard.cq_mask) as usize) };
                cq_guard.head = cq_guard.head.wrapping_add(1);
                let slot = (cqe.user_data as usize).saturating_sub(1);
                if slot >= qd {
                    continue;
                }
                in_flight -= 1;
                let (sp_idx, head_pad, len, expected_len) = slot_meta[slot];
                if cqe.res < 0 {
                    let errno = -cqe.res;
                    if use_direct_base && errno == 22 {
                        saw_einval = true;
                        skipped.push(sp_idx);
                    } else if first_err.is_none() {
                        first_err = Some(io::Error::from_raw_os_error(errno));
                    }
                } else if (cqe.res as usize) < head_pad + len {
                    if first_err.is_none() {
                        first_err = Some(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "io_uring short read: got {} bytes, need {} (aligned {expected_len})",
                                cqe.res,
                                head_pad + len
                            ),
                        ));
                    }
                } else {
                    let slice = unsafe {
                        std::slice::from_raw_parts(slab_ptr.add(slot * slot_cap + head_pad), len)
                    };
                    on_span(sp_idx, slice);
                }
                free_slots.push(slot);
            }
            drop(cq_guard);
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        if saw_einval && next_span < spans.len() {
            skipped.extend(next_span..spans.len());
        }
        Ok((skipped, saw_einval))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "dubu_linux_uring_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dm_crypt_sysfs_detection_handles_uuid_slaves_cycles_and_name_fallback() {
        let root = unique_temp_dir("dmcrypt");
        let dev_block = root.join("dev").join("block");

        // Direct dm-crypt UUID prefix.
        let crypt_dir = dev_block.join("259:0").join("dm");
        fs::create_dir_all(&crypt_dir).unwrap();
        fs::write(crypt_dir.join("uuid"), "CRYPT-LUKS2-deadbeef\n").unwrap();
        assert!(dm_crypt_from_sysfs(259, 0, &root));

        // Non-crypt device-mapper UUID prefix.
        let lvm_dir = dev_block.join("253:0").join("dm");
        fs::create_dir_all(&lvm_dir).unwrap();
        fs::write(lvm_dir.join("uuid"), "LVM-abcdef\n").unwrap();
        assert!(!dm_crypt_from_sysfs(253, 0, &root));

        // Recursive slave walk finds stacked dm-crypt underneath.
        let top = dev_block.join("253:1").join("slaves").join("dm-0");
        fs::create_dir_all(top.join("dm")).unwrap();
        fs::write(top.join("dm").join("uuid"), "CRYPT-PLAIN-ok\n").unwrap();
        assert!(dm_crypt_from_sysfs(253, 1, &root));

        // Cycle-safe: symlinked slave loop must terminate and return false.
        let cyc = dev_block.join("253:2");
        fs::create_dir_all(cyc.join("slaves")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&cyc, cyc.join("slaves").join("loop")).unwrap();
        assert!(!dm_crypt_from_sysfs(253, 2, &root));

        // `/sys/block/<name>/dm/name` fallback.
        let named_dev = dev_block.join("253:3").join("dm");
        fs::create_dir_all(&named_dev).unwrap();
        fs::write(named_dev.join("name"), "cryptroot\n").unwrap();
        let block_fallback = root.join("block").join("253:3").join("dm");
        fs::create_dir_all(&block_fallback).unwrap();
        fs::write(block_fallback.join("name"), "cryptroot\n").unwrap();
        assert!(dm_crypt_from_sysfs(253, 3, &root));

        // Missing sysfs entry is a clean false.
        assert!(!dm_crypt_from_sysfs(8, 99, &root));
        // Real path probe over an ordinary temp file must not panic (non block device).
        let file = root.join("fake.bin");
        fs::write(&file, b"x").unwrap();
        let _ = path_backed_by_dm_crypt(&file);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sq_thread_idle_and_poll_budget_bounds_are_millisecond_accurate() {
        let default = IoUringConfig::default();
        assert_eq!(default.sq_thread_idle_ms, 1);
        assert!((100..=200).contains(&default.poll_budget_us));
        assert!(default.is_valid());

        // Zero would select the kernel 1000 ms default; sanitize must clamp to 1 ms.
        let clamped = IoUringConfig {
            sq_thread_idle_ms: 0,
            poll_budget_us: u32::MAX,
        }
        .sanitized();
        assert_eq!(clamped.sq_thread_idle_ms, 1);
        assert_eq!(clamped.poll_budget_us, MAX_POLL_BUDGET_US);

        let huge = IoUringConfig {
            sq_thread_idle_ms: u32::MAX,
            poll_budget_us: 0,
        }
        .sanitized();
        assert_eq!(huge.sq_thread_idle_ms, MAX_SQ_THREAD_IDLE_MS);
        assert_eq!(huge.poll_budget_us, 0);
        assert!(huge.is_valid());

        assert!(
            !IoUringConfig {
                sq_thread_idle_ms: 0,
                poll_budget_us: 150,
            }
            .is_valid()
        );
    }
}
