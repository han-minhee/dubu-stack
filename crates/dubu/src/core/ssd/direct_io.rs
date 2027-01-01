#[cfg(target_os = "linux")]
const DIRECT_ALIGN_BYTES: usize = super::config::PAGE_BYTES;
#[cfg(target_os = "macos")]
const DIRECT_ALIGN_BYTES: usize = super::KV_BLOCK_ALIGN_BYTES;
#[cfg(target_os = "linux")]
use super::linux_uring;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::core::dtype::align_up;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::alloc::{Layout, dealloc, handle_alloc_error};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::ptr::NonNull;
#[cfg(not(target_os = "linux"))]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "linux")]
use std::sync::{Arc, Mutex};

use super::pool_cache::*;

#[cfg(target_os = "linux")]
const BATCH_SLAB_BYTES: usize = 4 * 1024 * 1024;
#[cfg(target_os = "linux")]
const PIPELINED_SLOT_COUNT: usize = 64;
#[cfg(target_os = "linux")]
const PIPELINED_SLOT_CAP: usize = 16 * 1024;
#[cfg(target_os = "linux")]
const PIPELINED_SLAB_BYTES: usize = PIPELINED_SLOT_COUNT * PIPELINED_SLOT_CAP;

/// RAII 4 KiB-aligned buffer for direct / `F_NOCACHE` block reads and writes.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) struct AlignedBuf {
    pub(super) ptr: NonNull<u8>,
    pub(super) layout: Layout,
    pub(super) cap: usize,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
// SAFETY: `AlignedBuf` uniquely owns its heap allocation behind `ptr` and never aliases it.
unsafe impl Send for AlignedBuf {}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl AlignedBuf {
    fn new(cap: usize) -> Self {
        if cap == 0 {
            return Self {
                ptr: NonNull::dangling(),
                layout: Layout::new::<u8>(),
                cap: 0,
            };
        }
        let layout = Layout::from_size_align(cap, DIRECT_ALIGN_BYTES).expect("valid 4KiB layout");
        // SAFETY: `cap > 0` and alignment is a power of two (`DIRECT_ALIGN_BYTES`).
        // `alloc_zeroed` guarantees all bytes are initialized before `as_mut_slice` exposes them.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self { ptr, layout, cap }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.cap == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` is non-null, properly aligned, and valid for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.cap) }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            // SAFETY: `self.ptr` was allocated with `self.layout` and `self.cap > 0`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

#[cfg(target_os = "linux")]
fn open_uring_with_slab(
    entries: u32,
    slab_bytes: usize,
    allow_iopoll: bool,
) -> Option<(linux_uring::IoUringContext, AlignedBuf)> {
    let slab = AlignedBuf::new(slab_bytes);
    let specs = [(slab.ptr.as_ptr() as usize, slab.cap)];
    let ring = linux_uring::IoUringContext::new_with_config(
        entries,
        &specs,
        allow_iopoll,
        linux_uring::IoUringConfig::default(),
    )?;
    Some((ring, slab))
}

/// Cross-platform positional exact read (`pread` / `SeekRead`).
pub fn pread_exact(file: &File, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
    while !dst.is_empty() {
        let n = match pread_once(file, offset, dst) {
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF during positional read",
            ));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Cross-platform positional exact write (`pwrite` / `SeekWrite`).
pub fn pwrite_all(file: &File, mut offset: u64, mut src: &[u8]) -> io::Result<()> {
    while !src.is_empty() {
        let n = match pwrite_once(file, offset, src) {
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "zero-byte write during positional write",
            ));
        }
        offset += n as u64;
        src = &src[n..];
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(dst, offset)
}

#[cfg(windows)]
pub(super) fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(dst, offset)
}

#[cfg(unix)]
pub(super) fn pwrite_once(file: &File, offset: u64, src: &[u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.write_at(src, offset)
}

#[cfg(windows)]
pub(super) fn pwrite_once(file: &File, offset: u64, src: &[u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_write(src, offset)
}

#[cfg(target_os = "linux")]
pub(super) fn linux_advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    const POSIX_FADV_RANDOM: i32 = 1;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: Valid read-only fd; suppresses aggressive kernel readahead for random row lookups.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
}

#[cfg(target_os = "linux")]
pub(super) fn linux_advise_dontneed(file: &File, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    let aligned_off = offset & !((DIRECT_ALIGN_BYTES as u64) - 1);
    let end = offset.saturating_add(len as u64);
    let aligned_len = align_up(end.saturating_sub(aligned_off) as usize, DIRECT_ALIGN_BYTES);
    if aligned_len > 0 {
        // SAFETY: Valid read-only fd; POSIX_FADV_DONTNEED advises kernel to drop clean page cache.
        unsafe {
            let _ = posix_fadvise(
                file.as_raw_fd(),
                aligned_off as i64,
                aligned_len as i64,
                POSIX_FADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn linux_advise_dontneed(_file: &File, _offset: u64, _len: usize) {}

#[cfg(target_os = "linux")]
pub(super) fn linux_o_direct_flag() -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        0o40000
    }
    #[cfg(target_arch = "aarch64")]
    {
        0o200000
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

#[cfg(target_os = "macos")]
fn apply_mac_f_nocache(file: &File) -> bool {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file` owns a live open descriptor for the duration of the call; `fcntl` with
    // `F_NOCACHE` takes an `int` third argument and does not retain the descriptor or pointer.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) == 0 }
}

/// Safe dm-crypt probe re-exported for `hal/storage.rs` capability wiring.
pub(crate) fn is_dm_crypt_path(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        linux_uring::path_backed_by_dm_crypt(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Positional SSD reader with Linux `O_DIRECT` + high-QD batched `io_uring` + fallback to `pread` + `POSIX_FADV_DONTNEED`.
///
/// On macOS this uses `F_NOCACHE` on the descriptor plus 4096 B-aligned `pread` scratch buffers.
pub struct DirectFileReader {
    pub(super) buffered: Arc<File>,
    #[cfg(target_os = "linux")]
    pub(super) direct: Option<Arc<File>>,
    #[cfg(target_os = "linux")]
    pub(super) batch_uring: Option<linux_uring::IoUringContext>,
    #[cfg(target_os = "linux")]
    pub(super) batch_slab: Mutex<AlignedBuf>,
    #[cfg(target_os = "linux")]
    pub(super) parallel_urings: Vec<(linux_uring::IoUringContext, Mutex<AlignedBuf>)>,
    pub(super) direct_active: AtomicBool,
    pub(super) file_len: u64,
    pub(super) advise_dontneed: bool,
}

#[cfg(target_os = "linux")]
struct FixedReadMember {
    span_idx: usize,
    delta: usize,
    len: usize,
}

#[cfg(target_os = "linux")]
struct FixedAlignedRead {
    read_off: u64,
    read_len: usize,
    members: Vec<FixedReadMember>,
}

impl DirectFileReader {
    pub fn open(path: &Path, use_direct_io: bool) -> io::Result<Self> {
        let buffered = Arc::new(OpenOptions::new().read(true).open(path)?);
        let file_len = buffered.metadata()?.len();
        #[cfg(target_os = "linux")]
        let (direct, direct_active) = if use_direct_io && linux_o_direct_flag() != 0 {
            use std::os::unix::fs::OpenOptionsExt;
            match OpenOptions::new()
                .read(true)
                .custom_flags(linux_o_direct_flag())
                .open(path)
            {
                Ok(f) => (Some(Arc::new(f)), true),
                Err(_) => (None, false),
            }
        } else {
            (None, false)
        };
        #[cfg(target_os = "macos")]
        let direct_active = if use_direct_io {
            apply_mac_f_nocache(&buffered)
        } else {
            false
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let direct_active = {
            let _ = use_direct_io;
            false
        };

        #[cfg(target_os = "linux")]
        let (batch_uring, batch_slab, parallel_urings) = if linux_o_direct_flag() != 0 {
            let allow_iopoll = direct_active && !is_dm_crypt_path(path);
            match open_uring_with_slab(256, BATCH_SLAB_BYTES, allow_iopoll) {
                Some((ring, slab)) => {
                    let parallel = (0..8)
                        .filter_map(|_| {
                            open_uring_with_slab(256, PIPELINED_SLAB_BYTES, allow_iopoll)
                                .map(|(r, s)| (r, Mutex::new(s)))
                        })
                        .collect();
                    (Some(ring), Mutex::new(slab), parallel)
                }
                None => (None, Mutex::new(AlignedBuf::new(0)), Vec::new()),
            }
        } else {
            (None, Mutex::new(AlignedBuf::new(0)), Vec::new())
        };

        #[cfg(target_os = "linux")]
        if !direct_active {
            linux_advise_random(&buffered);
        }

        Ok(Self {
            buffered,
            #[cfg(target_os = "linux")]
            direct,
            #[cfg(target_os = "linux")]
            batch_uring,
            #[cfg(target_os = "linux")]
            batch_slab,
            #[cfg(target_os = "linux")]
            parallel_urings,
            direct_active: AtomicBool::new(direct_active),
            file_len,
            // Only drop OS page cache when direct I/O is active; sub-page buffered reads benefit
            // from page-cache hits across co-located rows in the same 4 KiB page.
            advise_dontneed: direct_active,
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_active.load(Ordering::Relaxed)
    }

    pub fn backend(&self) -> super::AsyncBlockStoreBackend {
        #[cfg(target_os = "linux")]
        {
            if let Some(ring) = &self.batch_uring
                && !ring.is_broken()
            {
                return ring.backend();
            }
            if let Some((ring, _)) = self.parallel_urings.iter().find(|(r, _)| !r.is_broken()) {
                return ring.backend();
            }
        }
        super::AsyncBlockStoreBackend::DirectBlockPool
    }

    pub fn has_batch_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.batch_uring
                .as_ref()
                .is_some_and(|ring| !ring.is_broken())
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    pub fn parallel_uring_count(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.parallel_urings
                .iter()
                .filter(|(ring, _)| !ring.is_broken())
                .count()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read offset overflow"))?;
        if end > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "read [{offset}..{end}] exceeds file length {}",
                    self.file_len
                ),
            ));
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.direct_active.load(Ordering::Relaxed) {
            #[cfg(target_os = "linux")]
            let direct_file = self.direct.as_deref();
            #[cfg(target_os = "macos")]
            let direct_file = Some(self.buffered.as_ref());
            if let Some(direct_file) = direct_file {
                match self.read_direct_aligned(direct_file, offset, dst) {
                    Ok(()) => return Ok(()),
                    Err(err) if err.raw_os_error() == Some(22) => {
                        // `EINVAL`: filesystem/device rejected direct I/O; fall back permanently.
                        self.disable_direct();
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        pread_exact(&self.buffered, offset, dst)?;
        if self.advise_dontneed {
            linux_advise_dontneed(&self.buffered, offset, dst.len());
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn read_direct_aligned(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        read_direct_aligned_file(file, &self.buffered, offset, dst)
    }

    fn disable_direct(&self) {
        self.direct_active.store(false, Ordering::Relaxed);
        #[cfg(target_os = "linux")]
        {
            if let Some(ring) = &self.batch_uring {
                let _ = ring.downgrade_iopoll();
            }
            for (ring, _) in &self.parallel_urings {
                let _ = ring.downgrade_iopoll();
            }
        }
    }

    fn read_spans_buffered<F>(
        &self,
        spans: &[(u64, usize)],
        done: &mut [bool],
        on_span: &mut F,
    ) -> io::Result<()>
    where
        F: FnMut(usize, &[u8]),
    {
        let mut tmp = Vec::new();
        for (idx, &(offset, len)) in spans.iter().enumerate() {
            if done[idx] {
                continue;
            }
            if len == 0 {
                done[idx] = true;
                on_span(idx, &[]);
                continue;
            }
            tmp.resize(len, 0u8);
            // Tail spans intentionally bypass O_DIRECT so reads crossing EOF never produce
            // short/unaligned direct transfers.
            pread_exact(&self.buffered, offset, &mut tmp)?;
            done[idx] = true;
            on_span(idx, &tmp);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn read_batch_with_fixed_ring<F>(
        &self,
        ring: &linux_uring::IoUringContext,
        slab: &mut AlignedBuf,
        spans: &[(u64, usize)],
        on_span: &mut F,
    ) -> io::Result<()>
    where
        F: FnMut(usize, &[u8]),
    {
        use std::os::unix::io::AsRawFd;
        let slab_cap = slab.cap;
        if slab_cap == 0 {
            let mut done = vec![false; spans.len()];
            return self.read_spans_buffered(spans, &mut done, on_span);
        }
        let use_direct = self.direct_active.load(Ordering::Relaxed) && self.direct.is_some();
        let mut done = vec![false; spans.len()];
        // (span_idx, read_off, read_len, span_off)
        let mut candidates: Vec<(usize, u64, usize, u64)> = Vec::with_capacity(spans.len());

        for (idx, &(offset, len)) in spans.iter().enumerate() {
            if len == 0 {
                done[idx] = true;
                on_span(idx, &[]);
                continue;
            }
            if use_direct {
                let aligned_off = offset & !((DIRECT_ALIGN_BYTES as u64) - 1);
                let head_pad = (offset - aligned_off) as usize;
                let aligned_len = align_up(head_pad + len, DIRECT_ALIGN_BYTES);
                if aligned_off.saturating_add(aligned_len as u64) <= self.file_len {
                    candidates.push((idx, aligned_off, aligned_len, offset));
                }
                // EOF tails stay `done = false` and are completed by `read_spans_buffered`.
            } else {
                candidates.push((idx, offset, len, offset));
            }
        }

        // Coalesce overlapping or adjacent page-aligned requests so rows in the same 4 KiB page
        // (including sub-4 KiB Q8_0 Engram rows) are fetched exactly once.
        candidates.sort_unstable_by_key(|&(_, off, _, _)| off);
        let mut merged: Vec<FixedAlignedRead> = Vec::with_capacity(candidates.len());
        for (idx, off, len, span_off) in candidates {
            if let Some(last) = merged.last_mut() {
                let last_end = last.read_off.saturating_add(last.read_len as u64);
                let end = off.saturating_add(len as u64);
                if off <= last_end {
                    let new_len = end.max(last_end).saturating_sub(last.read_off) as usize;
                    if new_len <= slab_cap {
                        last.read_len = new_len;
                        last.members.push(FixedReadMember {
                            span_idx: idx,
                            delta: (span_off - last.read_off) as usize,
                            len: spans[idx].1,
                        });
                        continue;
                    }
                }
            }
            merged.push(FixedAlignedRead {
                read_off: off,
                read_len: len,
                members: vec![FixedReadMember {
                    span_idx: idx,
                    delta: (span_off - off) as usize,
                    len: spans[idx].1,
                }],
            });
        }

        let buffered_fd = self.buffered.as_raw_fd();
        let direct_fd = if use_direct {
            self.direct.as_deref().map(AsRawFd::as_raw_fd)
        } else {
            None
        };
        let use_fixed = ring.registered_buffers_count() > 0;
        let base_ptr = slab.ptr.as_ptr();
        let mut cursor = 0usize;
        while cursor < merged.len() {
            let mut chunk_end = cursor;
            let mut slab_off = 0usize;
            while chunk_end < merged.len() && chunk_end - cursor < 256 {
                let r = &merged[chunk_end];
                if r.read_len > slab_cap || slab_off.saturating_add(r.read_len) > slab_cap {
                    break;
                }
                slab_off += r.read_len;
                chunk_end += 1;
            }
            if chunk_end == cursor {
                // Single span exceeds the registered slab; leave it for buffered fallback.
                cursor += 1;
                continue;
            }
            let mut reqs: Vec<(usize, u64, usize, *mut u8, usize)> =
                Vec::with_capacity(chunk_end - cursor);
            let mut off = 0usize;
            for r in &merged[cursor..chunk_end] {
                // SAFETY: `off + r.read_len <= slab_off <= slab.cap`.
                let ptr = unsafe { base_ptr.add(off) };
                let slot_idx = if use_fixed { 0 } else { usize::MAX };
                reqs.push((slot_idx, r.read_off, r.read_len, ptr, r.read_len));
                off += r.read_len;
            }
            let (res, safe_to_reuse) =
                ring.submit_reads_fixed_checked(buffered_fd, direct_fd, &reqs);
            match res {
                Ok(()) => {
                    let slab_bytes = slab.as_mut_slice();
                    let mut off = 0usize;
                    for r in &merged[cursor..chunk_end] {
                        let region = &slab_bytes[off..off + r.read_len];
                        for m in &r.members {
                            done[m.span_idx] = true;
                            on_span(m.span_idx, &region[m.delta..m.delta + m.len]);
                        }
                        off += r.read_len;
                    }
                }
                Err(err) => {
                    if use_direct && matches!(err.raw_os_error(), Some(22) | Some(95)) {
                        self.disable_direct();
                    }
                    if !safe_to_reuse {
                        // Quarantine the slab so dropping the reader cannot free memory
                        // still targeted by outstanding kernel O_DIRECT reads.
                        let leaked = std::mem::replace(slab, AlignedBuf::new(0));
                        std::mem::forget(leaked);
                        return Err(err);
                    }
                    // Fall back cleanly to buffered positional reads for every uncompleted span.
                    return self.read_spans_buffered(spans, &mut done, on_span);
                }
            }
            cursor = chunk_end;
        }
        self.read_spans_buffered(spans, &mut done, on_span)
    }

    fn validate_spans(&self, spans: &[(u64, usize)]) -> io::Result<()> {
        for &(offset, len) in spans {
            let end = offset.checked_add(len as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "read offset overflow")
            })?;
            if end > self.file_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "read [{offset}..{end}] exceeds file length {}",
                        self.file_len
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Execute a batch of positional reads (`(offset, byte_len)`), invoking `on_span(idx, bytes)`
    /// for each completed span. Uses Linux high-QD `io_uring` (`O_DIRECT` + `READ_FIXED` into
    /// pre-registered 4 KiB-aligned slabs with same-page coalescing, including sub-4 KiB rows)
    /// when available, with automatic buffered fallback for EOF tails and rejected direct I/O.
    pub fn read_batch_into<F>(&self, spans: &[(u64, usize)], mut on_span: F) -> io::Result<()>
    where
        F: FnMut(usize, &[u8]),
    {
        if spans.is_empty() {
            return Ok(());
        }
        self.validate_spans(spans)?;

        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.batch_uring
            && !ring.is_broken()
        {
            let mut slab = self
                .batch_slab
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return self.read_batch_with_fixed_ring(ring, &mut slab, spans, &mut on_span);
        }

        let mut tmp = Vec::new();
        for (idx, &(offset, len)) in spans.iter().enumerate() {
            if len == 0 {
                on_span(idx, &[]);
                continue;
            }
            tmp.resize(len, 0u8);
            self.read_exact_at(offset, &mut tmp)?;
            on_span(idx, &tmp);
        }
        Ok(())
    }

    /// Execute a batch of positional reads on a specific parallel `io_uring` ring
    /// (`ring_idx < self.parallel_uring_count()`), falling back to `read_batch_into` if out of range.
    pub fn read_batch_into_ring<F>(
        &self,
        ring_idx: usize,
        spans: &[(u64, usize)],
        mut on_span: F,
    ) -> io::Result<()>
    where
        F: FnMut(usize, &[u8]),
    {
        if spans.is_empty() {
            return Ok(());
        }
        self.validate_spans(spans)?;
        #[cfg(target_os = "linux")]
        if let Some((ring, slab_mu)) = self.parallel_urings.get(ring_idx)
            && !ring.is_broken()
        {
            let mut slab = slab_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return self.read_batch_with_fixed_ring(ring, &mut slab, spans, &mut on_span);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = ring_idx;
        self.read_batch_into(spans, on_span)
    }

    /// Convenience wrapper over [`Self::read_batch_into`] returning owned byte slices.
    pub fn read_batch_at(&self, spans: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = (0..spans.len()).map(|_| Vec::new()).collect();
        self.read_batch_into(spans, |idx, bytes| {
            out[idx] = bytes.to_vec();
        })?;
        Ok(out)
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn read_direct_aligned_file(
    file: &File,
    buffered: &File,
    offset: u64,
    dst: &mut [u8],
) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let aligned_off = offset & !((DIRECT_ALIGN_BYTES as u64) - 1);
    let head_pad = (offset - aligned_off) as usize;
    let needed_end = head_pad + dst.len();
    let aligned_len = align_up(needed_end, DIRECT_ALIGN_BYTES);
    let mut scratch = AlignedBuf::new(aligned_len);
    let buf = scratch.as_mut_slice();
    let mut filled = 0usize;
    while filled < needed_end {
        let n = match file.read_at(&mut buf[filled..], aligned_off + filled as u64) {
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF during O_DIRECT read",
            ));
        }
        filled += n;
        if filled < needed_end && !n.is_multiple_of(DIRECT_ALIGN_BYTES) {
            return pread_exact(buffered, offset, dst);
        }
    }
    dst.copy_from_slice(&buf[head_pad..head_pad + dst.len()]);
    Ok(())
}

/// 4 KiB-aligned read/write SSD block file using Linux `O_DIRECT` (or macOS `F_NOCACHE`)
/// with automatic `EINVAL` fallback to positional I/O + `POSIX_FADV_DONTNEED` so KV spills
/// and tiering do not pollute UMA page cache.
pub struct DirectBlockFile {
    pub(super) buffered: Arc<File>,
    #[cfg(target_os = "linux")]
    pub(super) direct: Option<Arc<File>>,
    pub(super) direct_active: AtomicBool,
    pub(super) advise_dontneed: bool,
    pub(super) dm_crypt: bool,
}

impl DirectBlockFile {
    pub fn create_new(path: &Path, use_direct_io: bool) -> io::Result<Self> {
        let buffered = Arc::new(
            OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)?,
        );
        #[cfg(target_os = "linux")]
        let (direct, direct_active) = if use_direct_io && linux_o_direct_flag() != 0 {
            use std::os::unix::fs::OpenOptionsExt;
            match OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(linux_o_direct_flag())
                .open(path)
            {
                Ok(f) => (Some(Arc::new(f)), true),
                Err(_) => (None, false),
            }
        } else {
            (None, false)
        };
        #[cfg(target_os = "macos")]
        let direct_active = if use_direct_io {
            apply_mac_f_nocache(&buffered)
        } else {
            false
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let direct_active = {
            let _ = use_direct_io;
            false
        };

        Ok(Self {
            buffered,
            #[cfg(target_os = "linux")]
            direct,
            direct_active: AtomicBool::new(direct_active),
            advise_dontneed: true,
            dm_crypt: is_dm_crypt_path(path),
        })
    }

    pub fn open_read_only(path: &Path, use_direct_io: bool) -> io::Result<Self> {
        let buffered = Arc::new(OpenOptions::new().read(true).open(path)?);
        #[cfg(target_os = "linux")]
        let (direct, direct_active) = if use_direct_io && linux_o_direct_flag() != 0 {
            use std::os::unix::fs::OpenOptionsExt;
            match OpenOptions::new()
                .read(true)
                .custom_flags(linux_o_direct_flag())
                .open(path)
            {
                Ok(f) => (Some(Arc::new(f)), true),
                Err(_) => (None, false),
            }
        } else {
            (None, false)
        };
        #[cfg(target_os = "macos")]
        let direct_active = if use_direct_io {
            apply_mac_f_nocache(&buffered)
        } else {
            false
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let direct_active = {
            let _ = use_direct_io;
            false
        };

        Ok(Self {
            buffered,
            #[cfg(target_os = "linux")]
            direct,
            direct_active: AtomicBool::new(direct_active),
            advise_dontneed: true,
            dm_crypt: is_dm_crypt_path(path),
        })
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_active.load(Ordering::Relaxed)
    }

    /// Whether this file's backing block device sits on Linux `dm-crypt`.
    pub fn is_dm_crypt(&self) -> bool {
        self.dm_crypt
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn raw_fds(&self) -> (i32, Option<i32>) {
        use std::os::fd::AsRawFd;
        let bfd = self.buffered.as_raw_fd();
        let dfd = if self.direct_active.load(Ordering::Relaxed) {
            self.direct.as_ref().map(|f| f.as_raw_fd())
        } else {
            None
        };
        (bfd, dfd)
    }

    pub fn write_block_at(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.direct_active.load(Ordering::Relaxed)
            && offset.is_multiple_of(DIRECT_ALIGN_BYTES as u64)
            && src.len().is_multiple_of(DIRECT_ALIGN_BYTES)
        {
            #[cfg(target_os = "linux")]
            let direct_file = self.direct.as_deref();
            #[cfg(target_os = "macos")]
            let direct_file = Some(self.buffered.as_ref());
            if let Some(direct_file) = direct_file {
                let mut scratch = AlignedBuf::new(src.len());
                let buf = scratch.as_mut_slice();
                buf.copy_from_slice(src);
                match pwrite_all(direct_file, offset, buf) {
                    Ok(()) => return Ok(()),
                    Err(err) if err.raw_os_error() == Some(22) => {
                        self.direct_active.store(false, Ordering::Relaxed);
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        pwrite_all(&self.buffered, offset, src)?;
        if self.advise_dontneed {
            linux_advise_dontneed(&self.buffered, offset, src.len());
        }
        Ok(())
    }

    pub fn read_block_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.direct_active.load(Ordering::Relaxed) {
            #[cfg(target_os = "linux")]
            let direct_file = self.direct.as_deref();
            #[cfg(target_os = "macos")]
            let direct_file = Some(self.buffered.as_ref());
            if let Some(direct_file) = direct_file {
                match read_direct_aligned_file(direct_file, &self.buffered, offset, dst) {
                    Ok(()) => return Ok(()),
                    Err(err) if err.raw_os_error() == Some(22) => {
                        self.direct_active.store(false, Ordering::Relaxed);
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        pread_exact(&self.buffered, offset, dst)?;
        if self.advise_dontneed {
            linux_advise_dontneed(&self.buffered, offset, dst.len());
        }
        Ok(())
    }
}

/// Descriptor for one SSD block read in a two-phase `BlockIoEngine` wave.
#[derive(Debug, Clone, Copy)]
pub struct BlockReadOp {
    pub offset: u64,
    pub byte_len: usize,
}

/// In-flight read batch returned by `BlockIoEngine::submit_reads`.
pub struct BlockReadBatch {
    pub(super) handles: Vec<PrefetchHandle<io::Result<Vec<u8>>>>,
}

impl BlockReadBatch {
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    pub fn finish(self) -> Vec<io::Result<Vec<u8>>> {
        self.handles.into_iter().map(|h| h.wait()).collect()
    }
}

/// Priority-separated two-phase block I/O engine with dedicated read and background write pools.
pub struct BlockIoEngine {
    pub(super) read_pool: Arc<SsdIoPool>,
    pub(super) write_pool: Arc<SsdIoPool>,
}

impl BlockIoEngine {
    pub fn new(read_threads: usize, write_threads: usize) -> Self {
        Self {
            read_pool: Arc::new(SsdIoPool::new_named(
                read_threads.clamp(1, 16),
                "dubu-ssd-read",
            )),
            write_pool: Arc::new(SsdIoPool::new_named(
                write_threads.clamp(1, 4),
                "dubu-ssd-write",
            )),
        }
    }

    pub fn submit_reads(&self, file: &Arc<DirectBlockFile>, ops: &[BlockReadOp]) -> BlockReadBatch {
        let handles = ops
            .iter()
            .map(|&op| {
                let f = Arc::clone(file);
                self.read_pool.spawn_job(move || {
                    let mut buf = vec![0u8; op.byte_len];
                    f.read_block_at(op.offset, &mut buf)?;
                    Ok(buf)
                })
            })
            .collect();
        BlockReadBatch { handles }
    }

    pub fn submit_write(
        &self,
        file: &Arc<DirectBlockFile>,
        offset: u64,
        data: Arc<Vec<u8>>,
    ) -> PrefetchHandle<io::Result<()>> {
        let f = Arc::clone(file);
        self.write_pool
            .spawn_job(move || f.write_block_at(offset, &data))
    }
}

/// One requested byte range tagged with its caller index.
#[derive(Debug, Clone, Copy)]
pub struct CoalescedSlice {
    pub req_idx: usize,
    pub rel_offset: usize,
    pub byte_len: usize,
}

/// A merged physical read span covering one or more requested slices.
#[derive(Debug, Clone)]
pub struct CoalescedGroup {
    pub file_offset: u64,
    pub span_len: usize,
    pub slices: Vec<CoalescedSlice>,
}

/// Sort requested `(req_idx, file_offset, byte_len)` ranges and coalesce nearby reads.
pub fn plan_coalesced_reads(
    reqs: &[(usize, u64, usize)],
    max_gap: usize,
    max_span: usize,
) -> Vec<CoalescedGroup> {
    if reqs.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, u64, usize)> = reqs.to_vec();
    sorted.sort_unstable_by_key(|&(_, off, _)| off);

    let eff_span = max_span.max(1);
    let mut groups: Vec<CoalescedGroup> = Vec::with_capacity(sorted.len());

    for (req_idx, off, len) in sorted {
        let req_end = off.saturating_add(len as u64);
        let can_merge = if let Some(last) = groups.last() {
            let last_end = last.file_offset.saturating_add(last.span_len as u64);
            let new_end = last_end.max(req_end);
            off <= last_end.saturating_add(max_gap as u64)
                && new_end.saturating_sub(last.file_offset) <= eff_span as u64
        } else {
            false
        };

        if can_merge {
            let last = groups.last_mut().expect("checked");
            let new_end = last
                .file_offset
                .saturating_add(last.span_len as u64)
                .max(req_end);
            last.span_len = new_end.saturating_sub(last.file_offset) as usize;
            last.slices.push(CoalescedSlice {
                req_idx,
                rel_offset: off.saturating_sub(last.file_offset) as usize,
                byte_len: len,
            });
        } else {
            groups.push(CoalescedGroup {
                file_offset: off,
                span_len: len,
                slices: vec![CoalescedSlice {
                    req_idx,
                    rel_offset: 0,
                    byte_len: len,
                }],
            });
        }
    }
    groups
}
