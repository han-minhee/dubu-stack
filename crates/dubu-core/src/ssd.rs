#[cfg(target_os = "linux")]
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

#[cfg(target_os = "linux")]
use crate::dtype::align_up;
use crate::dtype::{CoreError, Result};

#[cfg(target_os = "linux")]
const PAGE_BYTES: usize = 4096;
pub const KV_BLOCK_ALIGN_BYTES: usize = 4096;
const CACHE_SHARDS: usize = 16;
const CACHE_WAYS: usize = 4;

/// Offloading strategy for large host/Engram/PLE lookup tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SsdOffloadMode {
    /// Offload tables >= `auto_threshold_bytes` to SSD + DRAM hot cache; smaller tables use `MADV_RANDOM` mmap.
    #[default]
    Auto,
    /// Always use direct/positional SSD reads + bounded DRAM hot cache regardless of table size.
    ForceSsd,
    /// Always keep tables as OS-backed `mmap` with `MADV_RANDOM` hints (never spawn SSD I/O reader).
    HostMmap,
    /// Keep tables resident (GPU-resident for Engram, host-mmap for oversized PLE tables).
    Resident,
}

impl SsdOffloadMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ssd" | "force-ssd" | "force_ssd" => Ok(Self::ForceSsd),
            "mmap" | "host-mmap" | "host_mmap" => Ok(Self::HostMmap),
            "resident" => Ok(Self::Resident),
            other => Err(CoreError::CacheError(format!(
                "unsupported ssd-offload mode '{other}' (expected auto, ssd, mmap, or resident)"
            ))),
        }
    }
}

/// Configuration for tiered SSD offloading, bounded DRAM hot caching, and optional KV prefix spilling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SsdOffloadConfig {
    pub mode: SsdOffloadMode,
    /// Minimum table byte size to trigger SSD offloading in `SsdOffloadMode::Auto` (default: 512 MiB).
    pub auto_threshold_bytes: u64,
    /// Hard DRAM ceiling for the user-space hot-row cache per offloaded table (default: 256 MiB).
    pub dram_cache_bytes: u64,
    /// Worker threads for parallel positional SSD reads & async prefetching (clamped `1..=16`).
    pub io_threads: usize,
    /// Maximum byte gap between nearby missed rows to merge into a single coalesced NVMe read.
    pub coalesce_gap_bytes: usize,
    /// Maximum span of a single coalesced NVMe read.
    pub max_coalesced_read_bytes: usize,
    /// Attempt `O_DIRECT` on Linux (automatically falls back to `pread` + `POSIX_FADV_DONTNEED` on `EINVAL`).
    pub use_direct_io: bool,
    /// Optional directory for spilling cold paged KV prefix blocks to SSD.
    pub kv_spill_dir: Option<PathBuf>,
    /// Maximum SSD capacity for KV prefix block spilling (default: 4 GiB when `kv_spill_dir` is set).
    pub kv_spill_max_bytes: u64,
}

impl Default for SsdOffloadConfig {
    fn default() -> Self {
        Self {
            mode: SsdOffloadMode::Auto,
            auto_threshold_bytes: 512 * 1024 * 1024,
            dram_cache_bytes: 256 * 1024 * 1024,
            io_threads: 4,
            coalesce_gap_bytes: 16 * 1024,
            max_coalesced_read_bytes: 256 * 1024,
            use_direct_io: true,
            kv_spill_dir: None,
            kv_spill_max_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

impl SsdOffloadConfig {
    pub fn should_offload_table(&self, table_bytes: u64) -> bool {
        match self.mode {
            SsdOffloadMode::Auto => table_bytes >= self.auto_threshold_bytes,
            SsdOffloadMode::ForceSsd => true,
            SsdOffloadMode::HostMmap | SsdOffloadMode::Resident => false,
        }
    }

    /// Decide whether to SSD-offload a table given already-allocated UMA resident bytes
    /// and total allocatable UMA budget. In `Auto` mode, keeps the table host-mapped
    /// in RAM if `other_resident_bytes + table_bytes <= 85%` of `allocatable_uma_bytes`.
    pub fn should_offload_table_with_headroom(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
    ) -> bool {
        self.should_offload_table_with_ceiling(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
        )
    }

    /// Topology-aware SSD offload decision. On asymmetrical (Flex Mode) memory systems,
    /// `Auto` bounds host-mapped table residency by the fast dual/multi-channel interleaved
    /// memory ceiling instead of total OS RAM so large tables (e.g. 20 GiB Qwen4 PLE) do not
    /// evict hot GPU weights out of the fast interleaved zone.
    pub fn should_offload_table_for_topology(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: &crate::memory::MemoryTopology,
    ) -> bool {
        let effective_ram_budget =
            if topology.is_asymmetrical && topology.fast_interleaved_bytes > 0 {
                if allocatable_uma_bytes > 0 {
                    allocatable_uma_bytes.min(topology.fast_interleaved_bytes)
                } else {
                    topology.fast_interleaved_bytes
                }
            } else {
                allocatable_uma_bytes
            };
        self.should_offload_table_with_ceiling(
            table_bytes,
            other_resident_bytes,
            effective_ram_budget,
        )
    }

    fn should_offload_table_with_ceiling(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        ram_budget_bytes: u64,
    ) -> bool {
        match self.mode {
            SsdOffloadMode::Auto => {
                if ram_budget_bytes > 0 {
                    let ceiling = (ram_budget_bytes / 100).saturating_mul(85);
                    if other_resident_bytes.saturating_add(table_bytes) <= ceiling {
                        return false;
                    }
                }
                table_bytes >= self.auto_threshold_bytes
            }
            SsdOffloadMode::ForceSsd => true,
            SsdOffloadMode::HostMmap | SsdOffloadMode::Resident => false,
        }
    }

    pub fn effective_io_threads(&self) -> usize {
        self.io_threads.clamp(1, 16)
    }
}

/// Snapshot of runtime SSD offloading and hot-cache telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SsdOffloadStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub batch_dedup_hits: u64,
    pub ssd_reads: u64,
    pub ssd_coalesced_reads: u64,
    pub ssd_bytes_read: u64,
    pub prefetch_calls: u64,
    pub prefetch_wait_us: u64,
    pub direct_io_active: bool,
    pub dram_cache_bytes: u64,
    pub ssd_table_bytes: u64,
    #[serde(default)]
    pub ssd_stall_us: u64,
    #[serde(default)]
    pub ssd_backend: Option<AsyncBlockStoreBackend>,
}

impl SsdOffloadStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }
}

/// Thread-safe atomic counters shared across table lookups and async prefetch workers.
#[derive(Debug, Default)]
pub struct SsdOffloadCounters {
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub batch_dedup_hits: AtomicU64,
    pub ssd_reads: AtomicU64,
    pub ssd_coalesced_reads: AtomicU64,
    pub ssd_bytes_read: AtomicU64,
    pub prefetch_calls: AtomicU64,
    pub prefetch_wait_us: AtomicU64,
}

impl SsdOffloadCounters {
    pub fn snapshot(
        &self,
        direct_io_active: bool,
        dram_cache_bytes: u64,
        ssd_table_bytes: u64,
    ) -> SsdOffloadStats {
        SsdOffloadStats {
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            batch_dedup_hits: self.batch_dedup_hits.load(Ordering::Relaxed),
            ssd_reads: self.ssd_reads.load(Ordering::Relaxed),
            ssd_coalesced_reads: self.ssd_coalesced_reads.load(Ordering::Relaxed),
            ssd_bytes_read: self.ssd_bytes_read.load(Ordering::Relaxed),
            prefetch_calls: self.prefetch_calls.load(Ordering::Relaxed),
            prefetch_wait_us: self.prefetch_wait_us.load(Ordering::Relaxed),
            direct_io_active,
            dram_cache_bytes,
            ssd_table_bytes,
            ssd_stall_us: 0,
            ssd_backend: None,
        }
    }
}

/// RAII 4 KiB-aligned buffer for `O_DIRECT` block reads.
#[cfg(target_os = "linux")]
struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
    cap: usize,
}

#[cfg(target_os = "linux")]
impl AlignedBuf {
    fn new(cap: usize) -> Self {
        if cap == 0 {
            return Self {
                ptr: NonNull::dangling(),
                layout: Layout::new::<u8>(),
                cap: 0,
            };
        }
        let layout = Layout::from_size_align(cap, PAGE_BYTES).expect("valid 4KiB layout");
        // SAFETY: `cap > 0` and alignment is a power of two (`PAGE_BYTES`).
        let raw = unsafe { alloc(layout) };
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

#[cfg(target_os = "linux")]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            // SAFETY: `self.ptr` was allocated with `self.layout` and `self.cap > 0`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

/// Cross-platform positional exact read (`pread` / `SeekRead`).
pub fn pread_exact(file: &File, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
    while !dst.is_empty() {
        let n = pread_once(file, offset, dst)?;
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
        let n = pwrite_once(file, offset, src)?;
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
fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(dst, offset)
}

#[cfg(windows)]
fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(dst, offset)
}

#[cfg(unix)]
fn pwrite_once(file: &File, offset: u64, src: &[u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.write_at(src, offset)
}

#[cfg(windows)]
fn pwrite_once(file: &File, offset: u64, src: &[u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_write(src, offset)
}

#[cfg(target_os = "linux")]
fn linux_advise_dontneed(file: &File, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    let aligned_off = offset & !((PAGE_BYTES as u64) - 1);
    let end = offset.saturating_add(len as u64);
    let aligned_len = align_up(end.saturating_sub(aligned_off) as usize, PAGE_BYTES);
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
fn linux_advise_dontneed(_file: &File, _offset: u64, _len: usize) {}

#[cfg(target_os = "linux")]
fn linux_o_direct_flag() -> i32 {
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

/// Positional SSD reader with Linux `O_DIRECT` + automatic fallback to `pread` + `POSIX_FADV_DONTNEED`.
pub struct DirectFileReader {
    buffered: Arc<File>,
    #[cfg(target_os = "linux")]
    direct: Option<Arc<File>>,
    direct_active: AtomicBool,
    file_len: u64,
    advise_dontneed: bool,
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
        #[cfg(not(target_os = "linux"))]
        let direct_active = {
            let _ = use_direct_io;
            false
        };

        Ok(Self {
            buffered,
            #[cfg(target_os = "linux")]
            direct,
            direct_active: AtomicBool::new(direct_active),
            file_len,
            advise_dontneed: true,
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_active.load(Ordering::Relaxed)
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

        #[cfg(target_os = "linux")]
        if self.direct_active.load(Ordering::Relaxed)
            && let Some(direct_file) = &self.direct
        {
            match self.read_direct_aligned(direct_file, offset, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.raw_os_error() == Some(22) => {
                    // `EINVAL`: filesystem/device rejected O_DIRECT; fall back permanently.
                    self.direct_active.store(false, Ordering::Relaxed);
                }
                Err(err) => return Err(err),
            }
        }

        pread_exact(&self.buffered, offset, dst)?;
        if self.advise_dontneed {
            linux_advise_dontneed(&self.buffered, offset, dst.len());
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn read_direct_aligned(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        read_direct_aligned_file(file, &self.buffered, offset, dst)
    }
}

#[cfg(target_os = "linux")]
fn read_direct_aligned_file(
    file: &File,
    buffered: &File,
    offset: u64,
    dst: &mut [u8],
) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let aligned_off = offset & !((PAGE_BYTES as u64) - 1);
    let head_pad = (offset - aligned_off) as usize;
    let needed_end = head_pad + dst.len();
    let aligned_len = align_up(needed_end, PAGE_BYTES);
    let mut scratch = AlignedBuf::new(aligned_len);
    let buf = scratch.as_mut_slice();
    let mut filled = 0usize;
    while filled < needed_end {
        let n = file.read_at(&mut buf[filled..], aligned_off + filled as u64)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF during O_DIRECT read",
            ));
        }
        filled += n;
        if filled < needed_end && !n.is_multiple_of(PAGE_BYTES) {
            return pread_exact(buffered, offset, dst);
        }
    }
    dst.copy_from_slice(&buf[head_pad..head_pad + dst.len()]);
    Ok(())
}

/// 4 KiB-aligned read/write SSD block file using Linux `O_DIRECT` (with automatic `EINVAL` fallback
/// to positional I/O + `POSIX_FADV_DONTNEED`) so KV spills and tiering do not pollute UMA page cache.
pub struct DirectBlockFile {
    buffered: Arc<File>,
    #[cfg(target_os = "linux")]
    direct: Option<Arc<File>>,
    direct_active: AtomicBool,
    advise_dontneed: bool,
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
        #[cfg(not(target_os = "linux"))]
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
        #[cfg(not(target_os = "linux"))]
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
        })
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_active.load(Ordering::Relaxed)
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
        #[cfg(target_os = "linux")]
        if self.direct_active.load(Ordering::Relaxed)
            && offset.is_multiple_of(PAGE_BYTES as u64)
            && let Some(direct_file) = &self.direct
        {
            let aligned_len = align_up(src.len(), PAGE_BYTES);
            let mut scratch = AlignedBuf::new(aligned_len);
            let buf = scratch.as_mut_slice();
            buf[..src.len()].copy_from_slice(src);
            buf[src.len()..].fill(0);
            match pwrite_all(direct_file, offset, buf) {
                Ok(()) => return Ok(()),
                Err(err) if err.raw_os_error() == Some(22) => {
                    self.direct_active.store(false, Ordering::Relaxed);
                }
                Err(err) => return Err(err),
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
        #[cfg(target_os = "linux")]
        if self.direct_active.load(Ordering::Relaxed)
            && let Some(direct_file) = &self.direct
        {
            match read_direct_aligned_file(direct_file, &self.buffered, offset, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.raw_os_error() == Some(22) => {
                    self.direct_active.store(false, Ordering::Relaxed);
                }
                Err(err) => return Err(err),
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
    handles: Vec<PrefetchHandle<io::Result<Vec<u8>>>>,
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
    read_pool: Arc<SsdIoPool>,
    write_pool: Arc<SsdIoPool>,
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

/// One-shot async job handle returned by `SsdIoPool::spawn_job`.
pub struct PrefetchHandle<T> {
    slot: Arc<(Mutex<Option<std::thread::Result<T>>>, Condvar)>,
}

impl<T> PrefetchHandle<T> {
    pub fn is_ready(&self) -> bool {
        let (lock, _) = &*self.slot;
        let guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.is_some()
    }

    pub fn try_take(&self) -> Option<T> {
        let (lock, _) = &*self.slot;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.take()? {
            Ok(val) => Some(val),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    pub fn wait(self) -> T {
        let (lock, cv) = &*self.slot;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.is_none() {
            guard = cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        match guard.take().expect("value verified present") {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

type IoJob = Box<dyn FnOnce() + Send>;

struct IoPoolShared {
    queue: Mutex<(VecDeque<IoJob>, bool)>,
    cv: Condvar,
}

/// Bounded persistent worker pool for parallel SSD reads and background lookahead prefetching.
pub struct SsdIoPool {
    shared: Arc<IoPoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl SsdIoPool {
    pub fn new(num_threads: usize) -> Self {
        Self::new_named(num_threads, "dubu-ssd-io")
    }

    pub fn new_named(num_threads: usize, prefix: &str) -> Self {
        let n = num_threads.clamp(1, 16);
        let shared = Arc::new(IoPoolShared {
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n);
        for idx in 0..n {
            let st = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("{prefix}-{idx}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let mut guard = st
                                .queue
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            while guard.0.is_empty() && !guard.1 {
                                guard = st
                                    .cv
                                    .wait(guard)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            if guard.1 && guard.0.is_empty() {
                                return;
                            }
                            guard.0.pop_front()
                        };
                        if let Some(f) = job {
                            f();
                        }
                    }
                })
                .expect("spawn dubu-ssd-io worker");
            workers.push(handle);
        }
        Self { shared, workers }
    }

    pub fn spawn_job<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> PrefetchHandle<T> {
        let slot = Arc::new((Mutex::new(None), Condvar::new()));
        let slot_w = Arc::clone(&slot);
        let task: IoJob = Box::new(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let (lock, cv) = &*slot_w;
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(res);
            cv.notify_one();
        });
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0.push_back(task);
        }
        self.shared.cv.notify_one();
        PrefetchHandle { slot }
    }

    /// Execute `jobs` across the pool in parallel; runs `jobs[0]` on caller to avoid self-deadlock.
    pub fn execute_parallel<T: Send + 'static>(
        &self,
        mut jobs: Vec<Box<dyn FnOnce() -> T + Send>>,
    ) -> Vec<T> {
        if jobs.is_empty() {
            return Vec::new();
        }
        if jobs.len() == 1 {
            let job = jobs.pop().expect("len == 1");
            return vec![job()];
        }
        let first = jobs.remove(0);
        let handles: Vec<PrefetchHandle<T>> =
            jobs.into_iter().map(|job| self.spawn_job(job)).collect();
        let mut out = Vec::with_capacity(1 + handles.len());
        out.push(first());
        for h in handles {
            out.push(h.wait());
        }
        out
    }
}

impl Drop for SsdIoPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.1 = true;
        }
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[derive(Clone, Copy)]
struct CacheMeta {
    tag: u32,
    score: u8,
    valid: bool,
}

struct CacheShard {
    n_sets: usize,
    row_bytes: usize,
    hands: Vec<u8>,
    meta: Vec<CacheMeta>,
    slab: Vec<u8>,
}

impl CacheShard {
    fn new(n_sets: usize, row_bytes: usize) -> Self {
        let slots = n_sets * CACHE_WAYS;
        Self {
            n_sets,
            row_bytes,
            hands: vec![0u8; n_sets],
            meta: vec![
                CacheMeta {
                    tag: 0,
                    score: 0,
                    valid: false,
                };
                slots
            ],
            slab: vec![0u8; slots * row_bytes],
        }
    }

    fn get_into(&mut self, row_idx: u32, set_idx: usize, dst: &mut [u8]) -> bool {
        let base = set_idx * CACHE_WAYS;
        for w in 0..CACHE_WAYS {
            let m = &mut self.meta[base + w];
            if m.valid && m.tag == row_idx {
                m.score = m.score.saturating_add(1).min(3);
                let off = (base + w) * self.row_bytes;
                dst.copy_from_slice(&self.slab[off..off + self.row_bytes]);
                return true;
            }
        }
        false
    }

    fn insert(&mut self, row_idx: u32, set_idx: usize, src: &[u8]) {
        let base = set_idx * CACHE_WAYS;
        // 1. Update in-place or fill an empty slot first.
        for w in 0..CACHE_WAYS {
            let m = &mut self.meta[base + w];
            if (m.valid && m.tag == row_idx) || !m.valid {
                m.tag = row_idx;
                m.score = 1;
                m.valid = true;
                let off = (base + w) * self.row_bytes;
                self.slab[off..off + self.row_bytes].copy_from_slice(src);
                return;
            }
        }
        // 2. Scan-resistant Clock-LFU eviction.
        let mut hand = self.hands[set_idx] as usize % CACHE_WAYS;
        loop {
            let m = &mut self.meta[base + hand];
            if m.score == 0 {
                m.tag = row_idx;
                m.score = 1;
                m.valid = true;
                let off = (base + hand) * self.row_bytes;
                self.slab[off..off + self.row_bytes].copy_from_slice(src);
                self.hands[set_idx] = ((hand + 1) % CACHE_WAYS) as u8;
                return;
            }
            m.score -= 1;
            hand = (hand + 1) % CACHE_WAYS;
        }
    }

    fn allocated_bytes(&self) -> u64 {
        (self.slab.len() + self.meta.len() * size_of::<CacheMeta>() + self.hands.len()) as u64
    }
}

/// Bounded, sharded 4-way set-associative Clock-LFU DRAM cache over a flat byte slab.
pub struct RowHotCache {
    row_bytes: usize,
    shards: Vec<Mutex<CacheShard>>,
    allocated: u64,
}

impl RowHotCache {
    pub fn new(dram_budget_bytes: u64, row_bytes: usize, max_rows: usize) -> Self {
        if row_bytes == 0 || max_rows == 0 || dram_budget_bytes < (CACHE_WAYS * row_bytes) as u64 {
            return Self {
                row_bytes,
                shards: Vec::new(),
                allocated: 0,
            };
        }
        let max_slots_by_budget = (dram_budget_bytes as usize) / row_bytes;
        let target_slots = max_slots_by_budget.min(max_rows);
        let total_sets = (target_slots / CACHE_WAYS).max(1);
        let n_shards = CACHE_SHARDS.min(total_sets).max(1);
        let sets_per_shard = (total_sets / n_shards).max(1);
        let mut shards = Vec::with_capacity(n_shards);
        let mut allocated = 0u64;
        for _ in 0..n_shards {
            let sh = CacheShard::new(sets_per_shard, row_bytes);
            allocated += sh.allocated_bytes();
            shards.push(Mutex::new(sh));
        }
        Self {
            row_bytes,
            shards,
            allocated,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.shards.is_empty()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    #[inline]
    fn route(&self, row_idx: u32) -> (usize, usize) {
        let mut h = (row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        let shard_idx = (h as usize) % self.shards.len();
        let set_mix = (h >> 16) as usize;
        (shard_idx, set_mix)
    }

    pub fn get_into(&self, row_idx: u32, dst: &mut [u8]) -> bool {
        if self.shards.is_empty() || dst.len() != self.row_bytes {
            return false;
        }
        let (shard_idx, set_mix) = self.route(row_idx);
        let mut guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let set_idx = set_mix % guard.n_sets;
        guard.get_into(row_idx, set_idx, dst)
    }

    pub fn insert(&self, row_idx: u32, src: &[u8]) {
        if self.shards.is_empty() || src.len() != self.row_bytes {
            return;
        }
        let (shard_idx, set_mix) = self.route(row_idx);
        let mut guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let set_idx = set_mix % guard.n_sets;
        guard.insert(row_idx, set_idx, src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn direct_reader_exact_unaligned_and_eof_bounds() {
        let path =
            std::env::temp_dir().join(format!("dubu_core_ssd_test_{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..(32 * 1024 + 37)).map(|i| (i % 251) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.flush().unwrap();
        }

        let reader = DirectFileReader::open(&path, true).unwrap();
        assert_eq!(reader.file_len(), payload.len() as u64);

        for &(off, len) in &[
            (0usize, 13usize),
            (4095, 17),
            (4096, 4096),
            (8193, 9001),
            (payload.len() - 37, 37),
        ] {
            let mut got = vec![0u8; len];
            reader.read_exact_at(off as u64, &mut got).unwrap();
            assert_eq!(&got[..], &payload[off..off + len]);
        }

        let mut oob = [0u8; 8];
        assert!(
            reader
                .read_exact_at(payload.len() as u64 - 4, &mut oob)
                .is_err()
        );
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn coalesced_reads_merge_gaps_and_respect_max_span() {
        let reqs = vec![
            (0, 10_000u64, 512usize),
            (1, 1024, 512),
            (2, 2000, 512),
            (3, 12_000, 1024),
            (4, 100_000, 4096),
        ];
        let groups = plan_coalesced_reads(&reqs, 4096, 8192);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].file_offset, 1024);
        assert_eq!(groups[0].span_len, 2512 - 1024);
        assert_eq!(groups[0].slices.len(), 2);
        assert_eq!(groups[1].file_offset, 10_000);
        assert_eq!(groups[1].span_len, 13_024 - 10_000);
        assert_eq!(groups[2].file_offset, 100_000);
    }

    #[test]
    fn row_hot_cache_is_scan_resistant_and_bounded() {
        let row_bytes = 64;
        // Budget for 32 slots (8 sets x 4 ways across 1 shard or fewer sets across shards).
        let cache = RowHotCache::new(32 * row_bytes as u64, row_bytes, 10_000);
        assert!(cache.is_enabled());
        assert!(cache.allocated_bytes() <= (32 * (row_bytes + 16)) as u64);

        let hot_row = vec![0xAAu8; row_bytes];
        cache.insert(7, &hot_row);
        let mut probe = vec![0u8; row_bytes];
        // Pump score of row 7 up to 3.
        assert!(cache.get_into(7, &mut probe));
        assert!(cache.get_into(7, &mut probe));
        assert!(cache.get_into(7, &mut probe));
        assert_eq!(probe, hot_row);

        // Stream unique cold rows through the cache; hot row 7 must survive initial scan pressure
        // when at least one way has lower score.
        let mut cold_row = vec![0u8; row_bytes];
        for r in 100u32..112 {
            cold_row.fill((r & 0xFF) as u8);
            cache.insert(r, &cold_row);
        }
        assert!(cache.get_into(7, &mut probe));
        assert_eq!(probe, hot_row);
    }

    #[test]
    fn ssd_io_pool_runs_parallel_jobs_and_prefetch_handles() {
        let pool = SsdIoPool::new(2);
        let pf = pool.spawn_job(|| 21usize * 2);
        assert_eq!(pf.wait(), 42);

        let jobs: Vec<Box<dyn FnOnce() -> usize + Send>> =
            (0..8usize).map(|i| Box::new(move || i * i) as _).collect();
        let res = pool.execute_parallel(jobs);
        assert_eq!(res, vec![0, 1, 4, 9, 16, 25, 36, 49]);
    }

    #[test]
    fn direct_block_file_and_two_phase_batch_io_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "dubu_core_direct_block_test_{}.bin",
            std::process::id()
        ));
        let file = Arc::new(DirectBlockFile::create_new(&path, true).unwrap());
        let engine = BlockIoEngine::new(2, 1);

        // Include non-4KiB-multiple payload sizes to exercise 4 KiB-aligned padding/tail handling.
        let rec_bytes = 5000usize;
        let slot_bytes = crate::dtype::align_up(rec_bytes, KV_BLOCK_ALIGN_BYTES);
        assert_eq!(slot_bytes, 8192);

        let payloads: Vec<Vec<u8>> = (0..4usize)
            .map(|b| {
                (0..rec_bytes)
                    .map(|i| ((b * 37 + i * 13) & 0xFF) as u8)
                    .collect()
            })
            .collect();

        let mut write_handles = Vec::new();
        for (b, data) in payloads.iter().enumerate() {
            let off = (b * slot_bytes) as u64;
            write_handles.push(engine.submit_write(&file, off, Arc::new(data.clone())));
        }
        for h in write_handles {
            h.wait().unwrap();
        }

        let ops: Vec<BlockReadOp> = (0..4usize)
            .rev()
            .map(|b| BlockReadOp {
                offset: (b * slot_bytes) as u64,
                byte_len: rec_bytes,
            })
            .collect();
        let batch = engine.submit_reads(&file, &ops);
        assert_eq!(batch.len(), 4);
        let results = batch.finish();
        for (idx, res) in results.into_iter().enumerate() {
            let b = 3 - idx;
            assert_eq!(res.unwrap(), payloads[b]);
        }

        drop(engine);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ssd_refinement_crossover_matches_analytical_bounds() {
        // Strix Halo (~35 TF eff): Gen4 7 GB/s -> B*(+2b)=625, Gen5 14 GB/s -> 312.5, RAID0 26 GB/s -> ~168.3
        let b_gen5_2 = compute_ssd_refinement_crossover_batch(2.0, 35.0, 14.0);
        assert!((b_gen5_2 - 312.5).abs() < 1e-6);
        assert!(!should_stream_ssd_refinement(1, 2.0, 35.0, 14.0));
        assert!(!should_stream_ssd_refinement(8, 2.0, 35.0, 14.0));
        assert!(should_stream_ssd_refinement(320, 2.0, 35.0, 14.0));

        // Apple M4 (~3.6 TF FP16) on Gen5 NVMe (14 GB/s): B*(+1b) = 16.07
        let b_m4_1 = compute_ssd_refinement_crossover_batch(1.0, 3.6, 14.0);
        assert!((b_m4_1 - (3.6 * 1000.0 / (16.0 * 14.0))).abs() < 1e-6);
        assert!(should_stream_ssd_refinement(32, 1.0, 3.6, 14.0));
        assert!(!should_stream_ssd_refinement(0, 1.0, 3.6, 14.0));
    }

    #[test]
    fn fixed_buffer_pool_enforces_4k_alignment_and_leak_safety() {
        let pool = FixedBufferPool::new(2, 5000);
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.slot_alignment(), KV_BLOCK_ALIGN_BYTES);
        assert_eq!(pool.slot_bytes(), 8192);
        assert!(pool.slot_ptr_is_4k_aligned(0));
        assert!(pool.slot_ptr_is_4k_aligned(1));

        let lease0 = pool.acquire(4096).unwrap();
        let leaked_copy = BufferLease {
            slot: lease0.slot,
            generation: lease0.generation,
            len: lease0.len,
        };
        let payload = vec![0x5Au8; 4096];
        pool.write_lease(&lease0, &payload).unwrap();
        let mut back = vec![0u8; 4096];
        pool.read_lease(&lease0, &mut back).unwrap();
        assert_eq!(back, payload);
        pool.release(lease0).unwrap();

        // Forgotten/stale lease generation is rejected cleanly without UB.
        assert!(pool.read_lease(&leaked_copy, &mut back).is_err());

        // Simulate async cancellation / std::mem::forget of lease1, then explicit reclaim.
        let lease1 = pool.acquire(4096).unwrap();
        let forgotten_slot = lease1.slot;
        let stale_handle = BufferLease {
            slot: lease1.slot,
            generation: lease1.generation,
            len: lease1.len,
        };
        let _ = lease1;
        assert_eq!(pool.active_leases(), 1);
        pool.force_reclaim_slot(forgotten_slot).unwrap();
        assert_eq!(pool.active_leases(), 0);
        assert!(pool.read_lease(&stale_handle, &mut back).is_err());
    }

    #[test]
    fn async_block_store_predictor_and_cold_expert_ssd_tier_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "dubu_core_cold_tier_test_{}.bin",
            std::process::id()
        ));
        let file = Arc::new(DirectBlockFile::create_new(&path, true).unwrap());
        let store = Arc::new(AsyncBlockStore::new(file.clone(), 8, 8192, 2));

        let exp0_bytes = vec![0x11u8; 4096];
        let exp2_bytes = vec![0x22u8; 4096];
        let exp3_bytes = vec![0x33u8; 4096];
        store.write_aligned(0, &exp0_bytes).unwrap();
        store.write_aligned(4096, &exp2_bytes).unwrap();
        store.write_aligned(8192, &exp3_bytes).unwrap();

        // Linear router predictor (d_model=4, n_experts=4): picks experts [2, 3, 0] for hidden=[0, 0, 1, 0.5].
        let weights = vec![
            0.2, 0.1, 0.3, 0.1, // exp 0
            -1.0, 0.0, -0.5, 0.0, // exp 1
            0.0, 0.0, 2.0, 1.0, // exp 2
            0.0, 0.0, 1.0, 0.8, // exp 3
        ];
        let pred = CrossLayerRouterPredictor::new(4, 4, weights).unwrap();
        let top = pred.predict_top_k(&[0.0, 0.0, 1.0, 0.5], 3);
        assert_eq!(top, vec![2, 3, 0]);

        let mut tier = ColdExpertSsdTier::new(store.clone(), 2);
        tier.seed_tier0_expert(0, exp0_bytes.clone());
        tier.register_cold_expert(2, 4096, 4096);
        tier.register_cold_expert(3, 8192, 4096);

        let got0 = tier.fetch_expert(0).unwrap();
        assert_eq!(&*got0, &exp0_bytes);
        let pref = tier.prefetch_experts(&top[..2]);
        assert!(pref >= 1);
        let got2 = tier.fetch_expert(2).unwrap();
        assert_eq!(&*got2, &exp2_bytes);
        let got2_again = tier.fetch_expert(2).unwrap();
        assert_eq!(&*got2_again, &exp2_bytes);
        let st = tier.stats();
        assert_eq!(st.tier0_hits, 1);
        assert!(st.tier1_hits >= 1);
        assert!(st.hit_rate() > 0.5);
        assert!(st.ssd_reads >= 1);
        assert!(st.ssd_bytes_read >= 4096);
        assert!(store.reads_completed() >= 1);
        assert!(store.bytes_read() >= 4096);
        #[cfg(target_os = "linux")]
        {
            eprintln!(
                "linux ssd roundtrip backend={:?} io_uring={} fixed_buffers_registered={} reads={}",
                store.backend(),
                store.backend().is_io_uring(),
                store.fixed_buffers_registered(),
                store.reads_completed()
            );
            if store.backend().is_io_uring() {
                assert!(store.fixed_buffers_registered());
            }
        }

        drop(tier);
        drop(store);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ssd_open_read_only_and_fixed_buffer_batch_roundtrip() {
        let path =
            std::env::temp_dir().join(format!("dubu_core_ro_ssd_test_{}.bin", std::process::id()));
        let seed_file = DirectBlockFile::create_new(&path, false).unwrap();
        let blk0 = vec![0xA5u8; 4096];
        let blk1 = vec![0x5Cu8; 4096];
        seed_file.write_block_at(0, &blk0).unwrap();
        seed_file.write_block_at(4096, &blk1).unwrap();
        drop(seed_file);

        let ro = Arc::new(DirectBlockFile::open_read_only(&path, true).unwrap());
        let store = AsyncBlockStore::new(ro.clone(), 4, 4096, 2);
        #[cfg(target_os = "linux")]
        eprintln!(
            "linux ssd read_only backend={:?} io_uring={} fixed_buffers_registered={}",
            store.backend(),
            store.backend().is_io_uring(),
            store.fixed_buffers_registered()
        );
        let leases = store
            .submit_reads_into_leases(&[
                BlockReadOp {
                    offset: 0,
                    byte_len: 4096,
                },
                BlockReadOp {
                    offset: 4096,
                    byte_len: 4096,
                },
            ])
            .wait();
        let mut out0 = vec![0u8; 4096];
        let mut out1 = vec![0u8; 4096];
        let l0 = leases[0].as_ref().unwrap().clone();
        let l1 = leases[1].as_ref().unwrap().clone();
        store.pool().read_lease(&l0, &mut out0).unwrap();
        store.pool().read_lease(&l1, &mut out1).unwrap();
        store.pool().release(l0).unwrap();
        store.pool().release(l1).unwrap();
        assert_eq!(out0, blk0);
        assert_eq!(out1, blk1);
        assert_eq!(store.reads_completed(), 2);
        assert_eq!(store.bytes_read(), 8192);
        #[cfg(target_os = "linux")]
        eprintln!(
            "linux ssd read_only_post backend={:?} io_uring={} fixed_buffers_registered={}",
            store.backend(),
            store.backend().is_io_uring(),
            store.fixed_buffers_registered()
        );

        drop(store);
        drop(ro);
        let _ = std::fs::remove_file(&path);
    }
}

// ============================================================================
// Next-Gen `.dubu-shard` v3 SSD-Offload Co-Design Primitives
// ============================================================================

/// Compute the batch-size crossover `B*(Δbpw)` where NVMe progressive bit-plane read time
/// equals effective GPU compute time:
/// `B*(Δbpw) = (Δbpw / 16) * (EffectiveTFLOPS * 1000 / BW_ssd_GBs)`.
#[inline]
pub fn compute_ssd_refinement_crossover_batch(
    delta_bpw: f64,
    effective_tflops: f64,
    ssd_bw_gbs: f64,
) -> f64 {
    if delta_bpw <= 0.0 || effective_tflops <= 0.0 || ssd_bw_gbs <= 0.0 {
        return f64::INFINITY;
    }
    (delta_bpw / 16.0) * (effective_tflops * 1000.0 / ssd_bw_gbs)
}

/// Return `true` only when `batch >= ceil(B*(Δbpw))` so streaming progressive SSD refinement
/// slices hides NVMe latency behind matrix compute without stalling decode.
#[inline]
pub fn should_stream_ssd_refinement(
    batch: usize,
    delta_bpw: f64,
    effective_tflops: f64,
    ssd_bw_gbs: f64,
) -> bool {
    if batch == 0 {
        return false;
    }
    let threshold = compute_ssd_refinement_crossover_batch(delta_bpw, effective_tflops, ssd_bw_gbs);
    threshold.is_finite() && (batch as f64) >= threshold
}

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
struct Page4K([u8; 4096]);

struct FixedPoolSlot {
    pages: Vec<Page4K>,
    generation: u64,
    in_use: bool,
}

/// Generation-tagged lease token returned by [`FixedBufferPool`].
/// Because storage ownership stays solely inside the pool, even `std::mem::forget(lease)` or
/// dropped async futures cannot cause use-after-free or DMA corruption.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLease {
    pub slot: usize,
    pub generation: u64,
    pub len: usize,
}

/// Pre-allocated pool of 4 KiB-aligned buffers owned exclusively by the storage subsystem.
pub struct FixedBufferPool {
    slot_bytes: usize,
    slots: Mutex<Vec<FixedPoolSlot>>,
}

impl FixedBufferPool {
    pub fn new(num_slots: usize, slot_bytes: usize) -> Self {
        let aligned_bytes = crate::dtype::align_up(slot_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let n_pages = aligned_bytes / KV_BLOCK_ALIGN_BYTES;
        let n_slots = num_slots.max(1);
        let slots = (0..n_slots)
            .map(|_| FixedPoolSlot {
                pages: vec![Page4K([0u8; 4096]); n_pages],
                generation: 1,
                in_use: false,
            })
            .collect();
        Self {
            slot_bytes: aligned_bytes,
            slots: Mutex::new(slots),
        }
    }

    pub fn slot_alignment(&self) -> usize {
        KV_BLOCK_ALIGN_BYTES
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn capacity(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub fn active_leases(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|s| s.in_use)
            .count()
    }

    pub fn slot_ptr_is_4k_aligned(&self, slot: usize) -> bool {
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(slot)
            .is_some_and(|s| (s.pages.as_ptr() as usize).is_multiple_of(KV_BLOCK_ALIGN_BYTES))
    }

    pub fn acquire(&self, requested_len: usize) -> Result<BufferLease> {
        if requested_len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(format!(
                "requested lease len {requested_len} exceeds FixedBufferPool slot_bytes {}",
                self.slot_bytes
            )));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (idx, s) in guard.iter_mut().enumerate() {
            if !s.in_use {
                s.in_use = true;
                return Ok(BufferLease {
                    slot: idx,
                    generation: s.generation,
                    len: requested_len,
                });
            }
        }
        Err(CoreError::CacheError(
            "FixedBufferPool exhausted all pre-registered slots".into(),
        ))
    }

    pub fn write_lease(&self, lease: &BufferLease, src: &[u8]) -> Result<()> {
        if src.len() > lease.len || lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease write size out of bounds".into(),
            ));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                slot.pages.as_mut_ptr() as *mut u8,
                slot.pages.len() * KV_BLOCK_ALIGN_BYTES,
            )
        };
        bytes[..src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn read_lease(&self, lease: &BufferLease, dst: &mut [u8]) -> Result<()> {
        if dst.len() > lease.len || lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease read size out of bounds".into(),
            ));
        }
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(
                slot.pages.as_ptr() as *const u8,
                slot.pages.len() * KV_BLOCK_ALIGN_BYTES,
            )
        };
        dst.copy_from_slice(&bytes[..dst.len()]);
        Ok(())
    }

    pub fn release(&self, lease: BufferLease) -> Result<()> {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease double release or stale generation".into(),
            ));
        }
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1);
        Ok(())
    }

    /// Reclaim a leaked/cancelled slot safely by incrementing its generation so any
    /// outstanding forgotten `BufferLease` for that slot is permanently invalidated.
    pub fn force_reclaim_slot(&self, slot_idx: usize) -> Result<()> {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(slot_idx)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn registered_iovecs(&self) -> Vec<(usize, usize)> {
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .iter()
            .map(|s| {
                (
                    s.pages.as_ptr() as usize,
                    s.pages.len() * KV_BLOCK_ALIGN_BYTES,
                )
            })
            .collect()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn slot_ptr_for_lease(&self, lease: &BufferLease) -> Result<*mut u8> {
        if lease.len > self.slot_bytes {
            return Err(CoreError::ShapeMismatch(
                "BufferLease len exceeds slot_bytes".into(),
            ));
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(lease.slot)
            .ok_or_else(|| CoreError::ShapeMismatch("BufferLease invalid slot".into()))?;
        if !slot.in_use || slot.generation != lease.generation {
            return Err(CoreError::ShapeMismatch(
                "BufferLease stale generation or released slot".into(),
            ));
        }
        Ok(slot.pages.as_mut_ptr() as *mut u8)
    }
}

#[cfg(target_os = "linux")]
mod linux_uring {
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
    const IORING_OFF_CQ_RING: i64 = 0x8000_000;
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
                                match Self::submit_with_state(&guard, buffered_fd, direct_fd, reqs)
                                {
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
            let cqes_ptr =
                unsafe { guard.cq_ptr.add(guard.cq_off.cqes as usize) as *const IoUringCqe };

            let max_batch = guard.sq_entries.max(1);
            for chunk in reqs.chunks(max_batch) {
                let mut tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };
                for (i, &(slot_idx, offset, byte_len, slot_ptr, slot_cap)) in
                    chunk.iter().enumerate()
                {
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
                        crate::dtype::align_up(byte_len, KV_BLOCK_ALIGN_BYTES).min(slot_cap)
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
    }
}

#[cfg(test)]
#[allow(dead_code)]
fn _assert_linux_uring_uapi_ready() {}

/// Platform storage backend classification for UMA zero-copy SSD streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsyncBlockStoreBackend {
    LinuxIoUringSqpollIopoll,
    LinuxIoUringSqpoll,
    LinuxIoUring,
    MacOsMtlIo,
    WindowsDirectStorage,
    DirectBlockPool,
}

impl AsyncBlockStoreBackend {
    pub fn detect_for_host() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self::LinuxIoUringSqpoll
        }
        #[cfg(target_os = "macos")]
        {
            Self::MacOsMtlIo
        }
        #[cfg(target_os = "windows")]
        {
            Self::WindowsDirectStorage
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            Self::DirectBlockPool
        }
    }

    pub fn is_io_uring(self) -> bool {
        matches!(
            self,
            Self::LinuxIoUringSqpollIopoll | Self::LinuxIoUringSqpoll | Self::LinuxIoUring
        )
    }
}

/// Cross-platform 4 KiB-aligned asynchronous SSD block store backed by [`FixedBufferPool`] and
/// kernel `io_uring` fixed-buffer I/O on Linux (probing `SQPOLL|IOPOLL -> SQPOLL -> plain io_uring`)
/// with automatic [`DirectBlockFile`] / [`SsdIoPool`] fallback.
pub struct AsyncBlockStore {
    file: Arc<DirectBlockFile>,
    #[cfg(target_os = "linux")]
    uring: Option<Arc<linux_uring::IoUringContext>>,
    pool: Arc<FixedBufferPool>,
    io: Arc<SsdIoPool>,
    backend: AsyncBlockStoreBackend,
    reads_completed: Arc<AtomicU64>,
    bytes_read: Arc<AtomicU64>,
    stall_ns: Arc<AtomicU64>,
}

impl AsyncBlockStore {
    pub fn new(
        file: Arc<DirectBlockFile>,
        num_slots: usize,
        slot_bytes: usize,
        io_threads: usize,
    ) -> Self {
        let pool = Arc::new(FixedBufferPool::new(num_slots, slot_bytes));
        #[cfg(target_os = "linux")]
        let (uring, backend) = {
            let iovecs = pool.registered_iovecs();
            let qd = (num_slots.max(8) * 2).min(256) as u32;
            if let Some(ctx) = linux_uring::IoUringContext::new(qd, &iovecs, file.is_direct_io()) {
                let b = ctx.backend();
                (Some(Arc::new(ctx)), b)
            } else {
                (None, AsyncBlockStoreBackend::DirectBlockPool)
            }
        };
        #[cfg(not(target_os = "linux"))]
        let backend = AsyncBlockStoreBackend::detect_for_host();

        Self {
            file,
            #[cfg(target_os = "linux")]
            uring,
            pool,
            io: Arc::new(SsdIoPool::new(io_threads.max(1))),
            backend,
            reads_completed: Arc::new(AtomicU64::new(0)),
            bytes_read: Arc::new(AtomicU64::new(0)),
            stall_ns: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn backend(&self) -> AsyncBlockStoreBackend {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring
            && u.is_broken()
        {
            return AsyncBlockStoreBackend::DirectBlockPool;
        }
        self.backend
    }

    pub fn fixed_buffers_registered(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring {
            return !u.is_broken() && u.buffers_registered();
        }
        false
    }

    pub fn pool(&self) -> &Arc<FixedBufferPool> {
        &self.pool
    }

    pub fn reads_completed(&self) -> u64 {
        self.reads_completed.load(Ordering::Relaxed)
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn stall_ns(&self) -> u64 {
        self.stall_ns.load(Ordering::Relaxed)
    }

    pub fn write_aligned(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        self.file.write_block_at(offset, src)
    }

    pub fn read_into_lease(&self, offset: u64, byte_len: usize) -> Result<BufferLease> {
        let t0 = std::time::Instant::now();
        let lease = self.pool.acquire(byte_len)?;
        #[cfg(target_os = "linux")]
        if let Some(u) = &self.uring
            && !u.is_broken()
        {
            let (bfd, dfd) = self.file.raw_fds();
            if let Ok(ptr) = self.pool.slot_ptr_for_lease(&lease)
                && u.submit_reads_fixed(
                    bfd,
                    dfd,
                    &[(lease.slot, offset, byte_len, ptr, self.pool.slot_bytes())],
                )
                .is_ok()
            {
                self.reads_completed.fetch_add(1, Ordering::Relaxed);
                self.bytes_read
                    .fetch_add(byte_len as u64, Ordering::Relaxed);
                self.stall_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return Ok(lease);
            }
        }
        let mut scratch = vec![0u8; byte_len];
        if let Err(err) = self.file.read_block_at(offset, &mut scratch) {
            let _ = self.pool.release(lease);
            return Err(CoreError::CacheError(err.to_string()));
        }
        self.pool.write_lease(&lease, &scratch)?;
        self.reads_completed.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        self.stall_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(lease)
    }

    pub fn submit_reads_into_leases(
        &self,
        ops: &[BlockReadOp],
    ) -> PrefetchHandle<Vec<Result<BufferLease>>> {
        let file = Arc::clone(&self.file);
        let pool = Arc::clone(&self.pool);
        #[cfg(target_os = "linux")]
        let uring = self.uring.clone();
        let reads_completed = Arc::clone(&self.reads_completed);
        let bytes_read = Arc::clone(&self.bytes_read);
        let owned_ops = ops.to_vec();
        self.io.spawn_job(move || {
            #[cfg(target_os = "linux")]
            if let Some(u) = uring.as_ref()
                && !u.is_broken()
                && !owned_ops.is_empty()
            {
                let mut leases = Vec::with_capacity(owned_ops.len());
                let mut reqs = Vec::with_capacity(owned_ops.len());
                let mut all_acquired = true;
                for op in &owned_ops {
                    match pool.acquire(op.byte_len) {
                        Ok(lease) => match pool.slot_ptr_for_lease(&lease) {
                            Ok(ptr) => {
                                reqs.push((
                                    lease.slot,
                                    op.offset,
                                    op.byte_len,
                                    ptr,
                                    pool.slot_bytes(),
                                ));
                                leases.push(lease);
                            }
                            Err(_) => {
                                let _ = pool.release(lease);
                                all_acquired = false;
                                break;
                            }
                        },
                        Err(_) => {
                            all_acquired = false;
                            break;
                        }
                    }
                }
                if all_acquired {
                    let (bfd, dfd) = file.raw_fds();
                    if u.submit_reads_fixed(bfd, dfd, &reqs).is_ok() {
                        let total_bytes: u64 = owned_ops.iter().map(|o| o.byte_len as u64).sum();
                        reads_completed.fetch_add(owned_ops.len() as u64, Ordering::Relaxed);
                        bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
                        return leases.into_iter().map(Ok).collect();
                    }
                }
                for lease in leases {
                    let _ = pool.release(lease);
                }
            }

            owned_ops
                .into_iter()
                .map(|op| {
                    let lease = pool.acquire(op.byte_len)?;
                    let mut scratch = vec![0u8; op.byte_len];
                    if let Err(err) = file.read_block_at(op.offset, &mut scratch) {
                        let _ = pool.release(lease);
                        return Err(CoreError::CacheError(err.to_string()));
                    }
                    pool.write_lease(&lease, &scratch)?;
                    reads_completed.fetch_add(1, Ordering::Relaxed);
                    bytes_read.fetch_add(op.byte_len as u64, Ordering::Relaxed);
                    Ok(lease)
                })
                .collect()
        })
    }
}

/// Compact linear router predictor (`d_model x n_experts`) evaluated on layer `l-1` hidden states
/// to predict layer `l` top-`(K+1)` cold experts early for cross-layer SSD prefetching.
#[derive(Debug, Clone)]
pub struct CrossLayerRouterPredictor {
    pub d_model: usize,
    pub n_experts: usize,
    pub weights: Vec<f32>,
}

impl CrossLayerRouterPredictor {
    pub fn new(d_model: usize, n_experts: usize, weights: Vec<f32>) -> Result<Self> {
        let expected = d_model.saturating_mul(n_experts);
        if d_model == 0 || n_experts == 0 || weights.len() != expected {
            return Err(CoreError::ShapeMismatch(format!(
                "CrossLayerRouterPredictor expected {expected} weights ({n_experts}x{d_model}), got {}",
                weights.len()
            )));
        }
        Ok(Self {
            d_model,
            n_experts,
            weights,
        })
    }

    /// Predict the top `k_plus_one` expert IDs ranked by descending predicted router logit.
    pub fn predict_top_k(&self, hidden: &[f32], k_plus_one: usize) -> Vec<usize> {
        let len = hidden.len().min(self.d_model);
        let mut scores: Vec<(usize, f32)> = (0..self.n_experts)
            .map(|e| {
                let row = &self.weights[e * self.d_model..e * self.d_model + len];
                let dot: f32 = row
                    .iter()
                    .zip(hidden[..len].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (e, dot)
            })
            .collect();
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scores
            .into_iter()
            .take(k_plus_one.min(self.n_experts))
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Residency and cache-hit telemetry for the 3-tier MoE UMA+SSD storage hierarchy.
#[derive(Debug, Clone, Copy, Default)]
pub struct TierStats {
    pub tier0_hits: u64,
    pub tier1_hits: u64,
    pub tier2_misses: u64,
    pub prefetch_hits: u64,
    pub ssd_reads: u64,
    pub ssd_bytes_read: u64,
    pub ssd_stall_ns: u64,
}

impl TierStats {
    pub fn hit_rate(&self) -> f64 {
        let hits = self.tier0_hits + self.tier1_hits;
        let total = hits + self.tier2_misses;
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    pub fn stall_pct(&self, total_step_ns: u64) -> f64 {
        if total_step_ns == 0 {
            0.0
        } else {
            (self.ssd_stall_ns as f64 / total_step_ns as f64) * 100.0
        }
    }
}

struct ClockLfuEntry {
    exp_id: usize,
    freq: u8,
    data: Arc<Vec<u8>>,
}

/// Three-tier MoE residency controller:
/// - **Tier 0**: permanently pinned hot experts in UMA RAM.
/// - **Tier 1**: fixed-capacity Clock-LFU UMA cache for medium-frequency session experts.
/// - **Tier 2**: 4 KiB-aligned coalesced `(gate+up+down)` expert blocks streamed asynchronously
///   from NVMe SSD via [`AsyncBlockStore`].
pub struct ColdExpertSsdTier {
    store: Arc<AsyncBlockStore>,
    tier0: HashMap<usize, Arc<Vec<u8>>>,
    tier1_cap: usize,
    tier1_slots: Vec<ClockLfuEntry>,
    tier1_index: HashMap<usize, usize>,
    clock_hand: usize,
    tier2_spans: HashMap<usize, (u64, usize)>,
    inflight_prefetch: HashMap<usize, PrefetchHandle<Vec<Result<BufferLease>>>>,
    stats: TierStats,
}

impl ColdExpertSsdTier {
    pub fn new(store: Arc<AsyncBlockStore>, tier1_capacity_experts: usize) -> Self {
        Self {
            store,
            tier0: HashMap::new(),
            tier1_cap: tier1_capacity_experts,
            tier1_slots: Vec::with_capacity(tier1_capacity_experts),
            tier1_index: HashMap::new(),
            clock_hand: 0,
            tier2_spans: HashMap::new(),
            inflight_prefetch: HashMap::new(),
            stats: TierStats::default(),
        }
    }

    pub fn seed_tier0_expert(&mut self, exp_id: usize, payload: Vec<u8>) {
        self.tier0.insert(exp_id, Arc::new(payload));
    }

    pub fn register_cold_expert(&mut self, exp_id: usize, file_offset: u64, byte_len: usize) {
        self.tier2_spans.insert(exp_id, (file_offset, byte_len));
    }

    pub fn prefetch_experts(&mut self, exp_ids: &[usize]) -> usize {
        let mut issued = 0usize;
        for &exp_id in exp_ids {
            if self.tier0.contains_key(&exp_id)
                || self.tier1_index.contains_key(&exp_id)
                || self.inflight_prefetch.contains_key(&exp_id)
            {
                continue;
            }
            if let Some(&(offset, byte_len)) = self.tier2_spans.get(&exp_id) {
                let handle = self
                    .store
                    .submit_reads_into_leases(&[BlockReadOp { offset, byte_len }]);
                self.inflight_prefetch.insert(exp_id, handle);
                issued += 1;
            }
        }
        issued
    }

    fn insert_tier1(&mut self, exp_id: usize, data: Arc<Vec<u8>>) {
        if self.tier1_cap == 0 {
            return;
        }
        if let Some(&slot) = self.tier1_index.get(&exp_id) {
            self.tier1_slots[slot].data = data;
            self.tier1_slots[slot].freq = self.tier1_slots[slot].freq.saturating_add(1).min(3);
            return;
        }
        if self.tier1_slots.len() < self.tier1_cap {
            let slot = self.tier1_slots.len();
            self.tier1_slots.push(ClockLfuEntry {
                exp_id,
                freq: 1,
                data,
            });
            self.tier1_index.insert(exp_id, slot);
            return;
        }
        loop {
            let idx = self.clock_hand % self.tier1_slots.len();
            self.clock_hand = (idx + 1) % self.tier1_slots.len();
            if self.tier1_slots[idx].freq == 0 {
                let evicted = self.tier1_slots[idx].exp_id;
                self.tier1_index.remove(&evicted);
                self.tier1_slots[idx] = ClockLfuEntry {
                    exp_id,
                    freq: 1,
                    data,
                };
                self.tier1_index.insert(exp_id, idx);
                return;
            }
            self.tier1_slots[idx].freq -= 1;
        }
    }

    pub fn fetch_expert(&mut self, exp_id: usize) -> Result<Arc<Vec<u8>>> {
        if let Some(p) = self.tier0.get(&exp_id) {
            self.stats.tier0_hits += 1;
            return Ok(Arc::clone(p));
        }
        if let Some(&slot) = self.tier1_index.get(&exp_id) {
            self.tier1_slots[slot].freq = self.tier1_slots[slot].freq.saturating_add(1).min(3);
            self.stats.tier1_hits += 1;
            return Ok(Arc::clone(&self.tier1_slots[slot].data));
        }
        if let Some(handle) = self.inflight_prefetch.remove(&exp_id) {
            let t0 = std::time::Instant::now();
            let mut leases = handle.wait();
            let wait_ns = t0.elapsed().as_nanos() as u64;
            if let Some(res) = leases.pop() {
                let lease = res?;
                let mut buf = vec![0u8; lease.len];
                self.store.pool().read_lease(&lease, &mut buf)?;
                let _ = self.store.pool().release(lease);
                let arc = Arc::new(buf);
                self.insert_tier1(exp_id, Arc::clone(&arc));
                self.stats.prefetch_hits += 1;
                self.stats.tier2_misses += 1;
                self.stats.ssd_stall_ns += wait_ns;
                self.stats.ssd_reads += 1;
                self.stats.ssd_bytes_read += arc.len() as u64;
                return Ok(arc);
            }
        }
        let &(offset, byte_len) = self.tier2_spans.get(&exp_id).ok_or_else(|| {
            CoreError::ShapeMismatch(format!("ColdExpertSsdTier missing expert {exp_id}"))
        })?;
        let t0 = std::time::Instant::now();
        let lease = self.store.read_into_lease(offset, byte_len)?;
        let wait_ns = t0.elapsed().as_nanos() as u64;
        let mut buf = vec![0u8; lease.len];
        let read_res = self.store.pool().read_lease(&lease, &mut buf);
        let _ = self.store.pool().release(lease);
        read_res?;
        let arc = Arc::new(buf);
        self.insert_tier1(exp_id, Arc::clone(&arc));
        self.stats.tier2_misses += 1;
        self.stats.ssd_stall_ns += wait_ns;
        self.stats.ssd_reads += 1;
        self.stats.ssd_bytes_read += arc.len() as u64;
        Ok(arc)
    }

    pub fn backend(&self) -> AsyncBlockStoreBackend {
        self.store.backend()
    }

    pub fn stats(&self) -> TierStats {
        self.stats
    }

    pub fn tier0_ids(&self) -> HashSet<usize> {
        self.tier0.keys().copied().collect()
    }
}
