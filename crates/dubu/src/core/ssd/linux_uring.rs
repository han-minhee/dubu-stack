use std::ffi::c_void;
use std::io;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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
    broken: AtomicBool,
}

impl IoUringContext {
    pub(crate) fn new(
        entries: u32,
        iovec_specs: &[(usize, usize)],
        allow_iopoll: bool,
    ) -> Option<Self> {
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
            if let Some(state) = Self::try_init(entries, flags, iovec_specs) {
                return Some(Self {
                    ring: Mutex::new(state),
                    entries,
                    iovec_specs: iovec_specs.to_vec(),
                    backend_code: std::sync::atomic::AtomicU8::new(encode_backend(backend)),
                    broken: AtomicBool::new(false),
                });
            }
        }
        None
    }

    pub(crate) fn new_plain(entries: u32) -> Option<Self> {
        let state = Self::try_init(entries, 0u32, &[])?;
        Some(Self {
            ring: Mutex::new(state),
            entries,
            iovec_specs: Vec::new(),
            backend_code: std::sync::atomic::AtomicU8::new(encode_backend(
                AsyncBlockStoreBackend::LinuxIoUring,
            )),
            broken: AtomicBool::new(false),
        })
    }

    fn try_init(entries: u32, flags: u32, iovec_specs: &[(usize, usize)]) -> Option<RingState> {
        let mut params = IoUringParams {
            flags,
            sq_thread_idle: if (flags & IORING_SETUP_SQPOLL) != 0 {
                200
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

    pub(crate) fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Relaxed)
    }

    /// Execute a batch of reads using `IORING_OP_READ_FIXED` into pre-registered
    /// [`super::FixedBufferPool`] slots. Tuple: `(slot_idx, offset, byte_len, slot_ptr, slot_cap)`.
    pub(crate) fn submit_reads_fixed(
        &self,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        reqs: &[(usize, u64, usize, *mut u8, usize)],
    ) -> io::Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        if self.broken.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "io_uring disabled after filesystem rejection",
            ));
        }

        let mut guard = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        match Self::submit_with_state(&guard, buffered_fd, direct_fd, reqs) {
            Ok(()) => Ok(()),
            Err(err) => {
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
                            Self::try_init(self.entries, flags, &self.iovec_specs)
                        {
                            *guard = new_state;
                            self.backend_code
                                .store(encode_backend(backend), Ordering::Relaxed);
                            match Self::submit_with_state(&guard, buffered_fd, direct_fd, reqs) {
                                Ok(()) => return Ok(()),
                                Err(err2) => {
                                    let is_unsup2 = err2.kind() == io::ErrorKind::Unsupported
                                        || matches!(err2.raw_os_error(), Some(22) | Some(95));
                                    if is_unsup2 {
                                        self.broken.store(true, Ordering::Relaxed);
                                    }
                                    return Err(err2);
                                }
                            }
                        }
                    }
                }
                if is_unsup {
                    self.broken.store(true, Ordering::Relaxed);
                }
                Err(err)
            }
        }
    }

    fn submit_with_state(
        guard: &RingState,
        buffered_fd: i32,
        direct_fd: Option<i32>,
        reqs: &[(usize, u64, usize, *mut u8, usize)],
    ) -> io::Result<()> {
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

        let max_batch = guard.sq_entries.max(1);
        for chunk in reqs.chunks(max_batch) {
            let mut tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };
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
                    // IOPOLL strictly requires an O_DIRECT fd; allow downgrade/fallback.
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "IORING_SETUP_IOPOLL requires 4KiB-aligned O_DIRECT file",
                    ));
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
            }

            let submitted_count = chunk.iter().filter(|r| r.2 > 0).count() as u32;
            if submitted_count == 0 {
                continue;
            }
            unsafe {
                (*sq_tail_ptr).store(tail, Ordering::Release);
            }

            let mut to_submit = submitted_count;
            let mut completed = 0u32;
            let mut first_err: Option<io::Error> = None;
            while completed < submitted_count {
                let sq_flags = unsafe { (*sq_flags_ptr).load(Ordering::Acquire) };
                let need_wakeup = (guard.setup_flags & IORING_SETUP_SQPOLL) != 0
                    && (sq_flags & IORING_SQ_NEED_WAKEUP) != 0;
                let enter_flags = IORING_ENTER_GETEVENTS
                    | if need_wakeup {
                        IORING_ENTER_SQ_WAKEUP
                    } else {
                        0
                    };
                let rem = submitted_count - completed;
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        guard.ring_fd,
                        to_submit,
                        rem,
                        enter_flags,
                        null_mut::<c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    let os_err = io::Error::last_os_error();
                    if os_err.raw_os_error() == Some(4) {
                        // EINTR: retry
                        continue;
                    }
                    return Err(os_err);
                }
                to_submit = 0;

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
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }

    /// Sliding-window pipelined `IORING_OP_READ` batch using up to `qd = sq_entries.min(256)`
    /// concurrent slots inside `slab_ptr` (`slot_cap` bytes per slot, 4 KiB-aligned).
    /// Invokes `on_span(span_idx, bytes)` at most once for every span that completes cleanly
    /// through the ring. Returns `(skipped_indices, saw_einval)` for any span that exceeded
    /// `slot_cap`, could not be 4 KiB-aligned under `O_DIRECT`, or hit `EINVAL` (which callers
    /// should satisfy via `pread` fallback).
    #[allow(clippy::too_many_arguments)]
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
        let use_direct_base = direct_fd.is_some();
        let mut saw_einval = false;
        let mut first_err: Option<io::Error> = None;

        let mut free_slots: Vec<usize> = (0..qd).rev().collect();
        // (span_idx, head_pad, len, expected_read_len)
        let mut slot_meta: Vec<(usize, usize, usize, usize)> = vec![(0, 0, 0, 0); qd];
        let mut next_span = 0usize;
        let mut in_flight = 0usize;
        let mut sq_tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };

        while (next_span < spans.len() && !saw_einval && first_err.is_none()) || in_flight > 0 {
            let mut to_submit = 0u32;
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
                    opcode: IORING_OP_READ,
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
                to_submit += 1;
                in_flight += 1;
            }

            if to_submit > 0 {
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
            if to_submit > 0 || min_complete > 0 || need_wakeup {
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
                        continue;
                    }
                    if first_err.is_none() {
                        first_err = Some(os_err);
                    }
                    break;
                }
            }

            let mut cq_head = unsafe { (*cq_head_ptr).load(Ordering::Relaxed) };
            let cq_tail = unsafe { (*cq_tail_ptr).load(Ordering::Acquire) };
            while cq_head != cq_tail {
                let cqe = unsafe { *cqes_ptr.add((cq_head & guard.cq_mask) as usize) };
                cq_head = cq_head.wrapping_add(1);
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
            unsafe {
                (*cq_head_ptr).store(cq_head, Ordering::Release);
            }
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
