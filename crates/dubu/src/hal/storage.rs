use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::core::{
    AsyncBlockStore, BlockReadOp, BufferLease, DirectBlockFile, FixedBufferPool,
    KV_BLOCK_ALIGN_BYTES,
};
use crate::objects::InstanceRef;
use serde::{Deserialize, Serialize};

use crate::hal::progress::HalError;

/// Linux `io_uring_cmd` NVMe passthrough ABI constants and command descriptor (Linux 5.19+).
#[cfg(target_os = "linux")]
pub mod nvme_uring_abi {
    pub const IORING_SETUP_SQE128: u32 = 1 << 10;
    pub const IORING_SETUP_CQE32: u32 = 1 << 11;
    pub const IORING_OP_URING_CMD: u8 = 46;
    pub const NVME_URING_CMD_IO: u32 = 0xC050_4E80;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct NvmeUringCmd {
        pub opcode: u8,
        pub flags: u8,
        pub rsvd1: u16,
        pub nsid: u32,
        pub cdw2: u32,
        pub cdw3: u32,
        pub metadata: u64,
        pub addr: u64,
        pub metadata_len: u32,
        pub data_len: u32,
        pub cdw10: u32,
        pub cdw11: u32,
        pub cdw12: u32,
        pub cdw13: u32,
        pub cdw14: u32,
        pub cdw15: u32,
        pub timeout_ms: u32,
        pub rsvd2: u32,
    }
}

/// Verified runtime storage I/O capabilities. Unprobed backends always report `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageCapabilities {
    pub direct_io_verified: bool,
    pub io_uring_verified: bool,
    pub io_uring_cmd_verified: bool,
    pub gds_verified: bool,
    pub inline_file_bypass_verified: bool,
    pub block_align_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoragePathKind {
    BufferedPageCache,
    DirectIo,
    LinuxIoUringFixed,
    LinuxIoUringCmd,
    LinuxGdsCuFile,
}

#[derive(Debug, Clone)]
pub enum StorageIoOp {
    Read {
        offset: u64,
        len: usize,
        dst_inst: InstanceRef,
    },
    Write {
        offset: u64,
        data: Vec<u8>,
        src_inst: InstanceRef,
    },
}

#[derive(Debug, Clone)]
pub struct StorageIoCompletion {
    pub req_id: u64,
    pub inst: InstanceRef,
    pub bytes: usize,
    pub path_used: StoragePathKind,
    pub result: Result<(), HalError>,
}

pub trait StorageIoBackend: Send + Sync {
    fn capabilities(&self) -> StorageCapabilities;
    fn submit(&self, op: StorageIoOp, prefer_direct: bool) -> Result<u64, HalError>;
    fn poll_completions(&self, out: &mut Vec<StorageIoCompletion>);
    fn cancel(&self, req_id: u64);
}

/// Sequential-LBA aligned extent allocator avoiding random-read fragmentation for KV prefix blocks.
pub struct SequentialLbaAllocator {
    align_bytes: u64,
    cursor: u64,
    capacity_bytes: u64,
}

impl SequentialLbaAllocator {
    pub fn new(capacity_bytes: u64, align_bytes: u64) -> Self {
        let align = align_bytes.max(KV_BLOCK_ALIGN_BYTES as u64);
        Self {
            align_bytes: align,
            cursor: 0,
            capacity_bytes,
        }
    }

    pub fn alloc_extent(&mut self, byte_len: u64) -> Option<u64> {
        let align = self.align_bytes.max(1);
        let rem = byte_len % align;
        let aligned_len = if rem == 0 {
            byte_len
        } else {
            byte_len.checked_add(align - rem)?
        };
        let end = self.cursor.checked_add(aligned_len)?;
        if end > self.capacity_bytes {
            return None;
        }
        let offset = self.cursor;
        self.cursor = end;
        Some(offset)
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.cursor
    }
}

/// Runtime probe snapshot for the cold-tier direct fixed-buffer reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColdTierProbeReport {
    pub dm_crypt_detected: bool,
    pub iopoll_enabled: bool,
    pub sqpoll_enabled: bool,
    pub registered_buffers: usize,
    pub sq_thread_idle_ms: u32,
    pub poll_budget_us: u32,
    pub mac_f_nocache_active: bool,
    pub block_align_bytes: u64,
}

/// Safe zero-copy cold-tier reader backed by [`AsyncBlockStore`] / [`DirectBlockFile`] and
/// 4096 B-aligned [`FixedBufferPool`] slabs.
///
/// On Linux it uses `O_DIRECT` + `IORING_REGISTER_BUFFERS` (`READ_FIXED`), dropping `IOPOLL`
/// when the backing block device is `dm-crypt` or rejects poll queues. On macOS it uses
/// `F_NOCACHE` with 4096 B-aligned buffers.
pub struct ColdTierDirectReader {
    store: Arc<AsyncBlockStore>,
    file_len: u64,
    block_align_bytes: u64,
    next_req_id: AtomicU64,
    bytes_read: AtomicU64,
    completions: Mutex<VecDeque<StorageIoCompletion>>,
}

impl ColdTierDirectReader {
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, HalError> {
        Self::open_read_only_with_slots(path, 256)
    }

    pub fn open_read_only_with_slots(
        path: impl AsRef<Path>,
        num_slots: usize,
    ) -> Result<Self, HalError> {
        let path_ref = path.as_ref();
        let file = DirectBlockFile::open_read_only(path_ref, true).map_err(|e| {
            HalError::Io(format!(
                "open cold-tier direct reader {}: {e}",
                path_ref.display()
            ))
        })?;
        let file_len = std::fs::metadata(path_ref)
            .map_err(|e| HalError::Io(format!("stat {}: {e}", path_ref.display())))?
            .len();
        let store = Arc::new(AsyncBlockStore::new(
            Arc::new(file),
            num_slots.max(1),
            KV_BLOCK_ALIGN_BYTES,
            2,
        ));
        Ok(Self {
            store,
            file_len,
            block_align_bytes: KV_BLOCK_ALIGN_BYTES as u64,
            next_req_id: AtomicU64::new(1),
            bytes_read: AtomicU64::new(0),
            completions: Mutex::new(VecDeque::new()),
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn pool(&self) -> &Arc<FixedBufferPool> {
        self.store.pool()
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn probe_report(&self) -> ColdTierProbeReport {
        ColdTierProbeReport {
            dm_crypt_detected: self.store.is_dm_crypt(),
            iopoll_enabled: self.store.io_uring_iopoll_enabled(),
            sqpoll_enabled: self.store.io_uring_sqpoll_enabled(),
            registered_buffers: self.store.registered_buffer_count(),
            sq_thread_idle_ms: self.store.sq_thread_idle_ms(),
            poll_budget_us: self.store.poll_budget_us(),
            mac_f_nocache_active: cfg!(target_os = "macos") && self.store.direct_io_active(),
            block_align_bytes: self.block_align_bytes,
        }
    }

    pub fn active_path_kind(&self) -> StoragePathKind {
        if self.store.backend().is_io_uring() {
            StoragePathKind::LinuxIoUringFixed
        } else if self.store.direct_io_active() {
            StoragePathKind::DirectIo
        } else {
            StoragePathKind::BufferedPageCache
        }
    }

    fn validate_batch(&self, ops: &[BlockReadOp]) -> Result<(), HalError> {
        let align = self.block_align_bytes;
        if self.file_len < align {
            return Err(HalError::InlineFileBypassRejected {
                file_len: self.file_len,
                align,
            });
        }
        if ops.len() > self.store.pool().capacity() {
            return Err(HalError::Io(format!(
                "cold-tier batch of {} leases exceeds pool capacity {}",
                ops.len(),
                self.store.pool().capacity()
            )));
        }
        let slot_bytes = self.store.pool().slot_bytes() as u64;
        for op in ops {
            if op.byte_len == 0 {
                return Err(HalError::UnalignedIo {
                    offset: op.offset,
                    len: op.byte_len,
                    align,
                });
            }
            if !op.offset.is_multiple_of(align)
                || !(op.byte_len as u64).is_multiple_of(align)
                || (op.byte_len as u64) > slot_bytes
            {
                return Err(HalError::UnalignedIo {
                    offset: op.offset,
                    len: op.byte_len,
                    align,
                });
            }
            let start = op.offset;
            let end = start
                .checked_add(op.byte_len as u64)
                .ok_or_else(|| HalError::Io("cold-tier read offset overflow".into()))?;
            if end > self.file_len {
                return Err(HalError::Io(format!(
                    "read [{start}..{end}] exceeds file length {}",
                    self.file_len
                )));
            }
        }
        Ok(())
    }

    /// Read a batch of 4096 B-aligned extents into pre-registered fixed pool slabs.
    pub fn read_batch_aligned_fixed(
        &self,
        ops: &[BlockReadOp],
    ) -> Result<(Vec<BufferLease>, StoragePathKind), HalError> {
        self.validate_batch(ops)?;
        let (results, used_io_uring) = self.store.read_batch_into_leases_with_path(ops);
        let mut leases = Vec::with_capacity(results.len());
        let mut total_bytes = 0u64;
        let mut first_err: Option<HalError> = None;
        for res in results {
            match res {
                Ok(lease) => {
                    if first_err.is_some() {
                        let _ = self.store.pool().release(lease);
                    } else {
                        total_bytes = total_bytes.saturating_add(lease.len as u64);
                        leases.push(lease);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(HalError::Io(err.to_string()));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for lease in leases {
                let _ = self.store.pool().release(lease);
            }
            return Err(err);
        }
        self.bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
        let path_used = if used_io_uring {
            StoragePathKind::LinuxIoUringFixed
        } else if self.store.direct_io_active() {
            StoragePathKind::DirectIo
        } else {
            StoragePathKind::BufferedPageCache
        };
        Ok((leases, path_used))
    }

    /// Read a batch of 4 KiB blocks at `offsets`, using `io_uring` `READ_FIXED` into
    /// pre-registered 4096 B-aligned slabs on Linux or the `F_NOCACHE` aligned path on macOS.
    pub fn read_batch_4k_fixed(
        &self,
        offsets: &[u64],
    ) -> Result<(Vec<BufferLease>, StoragePathKind), HalError> {
        let ops: Vec<BlockReadOp> = offsets
            .iter()
            .map(|&offset| BlockReadOp {
                offset,
                byte_len: KV_BLOCK_ALIGN_BYTES,
            })
            .collect();
        self.read_batch_aligned_fixed(&ops)
    }
}

impl StorageIoBackend for ColdTierDirectReader {
    fn capabilities(&self) -> StorageCapabilities {
        let align = self.block_align_bytes;
        StorageCapabilities {
            direct_io_verified: self.store.direct_io_active(),
            io_uring_verified: self.store.backend().is_io_uring(),
            io_uring_cmd_verified: false,
            gds_verified: false,
            inline_file_bypass_verified: self.file_len >= align,
            block_align_bytes: align,
        }
    }

    fn submit(&self, op: StorageIoOp, prefer_direct: bool) -> Result<u64, HalError> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (inst, bytes, path_used, result) = match op {
            StorageIoOp::Read {
                offset,
                len,
                dst_inst,
            } => {
                let align = self.block_align_bytes;
                if prefer_direct {
                    if self.file_len < align {
                        return Err(HalError::InlineFileBypassRejected {
                            file_len: self.file_len,
                            align,
                        });
                    }
                    if !offset.is_multiple_of(align) || !(len as u64).is_multiple_of(align) {
                        return Err(HalError::UnalignedIo { offset, len, align });
                    }
                }
                if len > self.store.pool().slot_bytes() {
                    return Err(HalError::UnalignedIo {
                        offset,
                        len,
                        align: self.store.pool().slot_bytes() as u64,
                    });
                }
                let res = self
                    .store
                    .read_into_lease(offset, len)
                    .map(|lease| {
                        let _ = self.store.pool().release(lease);
                    })
                    .map_err(|e| HalError::Io(e.to_string()));
                if res.is_ok() {
                    self.bytes_read.fetch_add(len as u64, Ordering::Relaxed);
                }
                (dst_inst, len, self.active_path_kind(), res)
            }
            StorageIoOp::Write { .. } => {
                return Err(HalError::Unsupported(
                    "cold-tier direct reader is read-only".into(),
                ));
            }
        };
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.push_back(StorageIoCompletion {
            req_id,
            inst,
            bytes,
            path_used,
            result,
        });
        Ok(req_id)
    }

    fn poll_completions(&self, out: &mut Vec<StorageIoCompletion>) {
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(cqe) = q.pop_front() {
            out.push(cqe);
        }
    }

    fn cancel(&self, req_id: u64) {
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.retain(|c| c.req_id != req_id);
    }
}

/// Dual-path (buffered page-cache + direct aligned) storage backend over `crate::core::DirectBlockFile`.
///
/// Enforces alignment validation and sub-block inline-file bypass rejection, and never advertises
/// unprobed `io_uring_cmd` or GPUDirect Storage capabilities.
pub struct DualPathStorageBackend {
    direct_file: Option<Arc<DirectBlockFile>>,
    buffered_file: Arc<DirectBlockFile>,
    file_len: u64,
    caps: StorageCapabilities,
    next_req_id: AtomicU64,
    buffered_bytes: AtomicU64,
    direct_bytes: AtomicU64,
    written_bytes: AtomicU64,
    completions: Mutex<VecDeque<StorageIoCompletion>>,
}

impl DualPathStorageBackend {
    pub fn open_or_create(path: impl AsRef<Path>, initial_len: u64) -> Result<Self, HalError> {
        let path_ref = path.as_ref();
        let buffered = DirectBlockFile::create_new(path_ref, false)
            .map_err(|e| HalError::Io(format!("open buffered {}: {e}", path_ref.display())))?;
        let direct = DirectBlockFile::open_read_only(path_ref, true)
            .ok()
            .filter(|f| f.is_direct_io());
        let align = KV_BLOCK_ALIGN_BYTES as u64;
        let inline_bypass_ok = direct.is_some() && initial_len >= align;
        let caps = StorageCapabilities {
            direct_io_verified: direct.is_some(),
            io_uring_verified: false,
            io_uring_cmd_verified: false,
            gds_verified: false,
            inline_file_bypass_verified: inline_bypass_ok,
            block_align_bytes: align,
        };
        Ok(Self {
            direct_file: direct.map(Arc::new),
            buffered_file: Arc::new(buffered),
            file_len: initial_len,
            caps,
            next_req_id: AtomicU64::new(1),
            buffered_bytes: AtomicU64::new(0),
            direct_bytes: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            completions: Mutex::new(VecDeque::new()),
        })
    }

    pub fn validate_direct_request(&self, offset: u64, len: usize) -> Result<(), HalError> {
        let align = self.caps.block_align_bytes;
        if self.file_len < align {
            return Err(HalError::InlineFileBypassRejected {
                file_len: self.file_len,
                align,
            });
        }
        if !offset.is_multiple_of(align) || !(len as u64).is_multiple_of(align) {
            return Err(HalError::UnalignedIo { offset, len, align });
        }
        Ok(())
    }

    pub fn telemetry(&self) -> (u64, u64, u64) {
        (
            self.buffered_bytes.load(Ordering::Relaxed),
            self.direct_bytes.load(Ordering::Relaxed),
            self.written_bytes.load(Ordering::Relaxed),
        )
    }
}

impl StorageIoBackend for DualPathStorageBackend {
    fn capabilities(&self) -> StorageCapabilities {
        self.caps
    }

    fn submit(&self, op: StorageIoOp, prefer_direct: bool) -> Result<u64, HalError> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (inst, bytes, path_used, result) = match op {
            StorageIoOp::Read {
                offset,
                len,
                dst_inst,
            } => {
                if prefer_direct {
                    self.validate_direct_request(offset, len)?;
                }
                let use_direct = prefer_direct && self.direct_file.is_some();
                let mut buf = vec![0u8; len];
                let res = if use_direct {
                    let f = self.direct_file.as_ref().expect("checked");
                    f.read_block_at(offset, &mut buf)
                        .map_err(|e| HalError::Io(e.to_string()))
                } else {
                    self.buffered_file
                        .read_block_at(offset, &mut buf)
                        .map_err(|e| HalError::Io(e.to_string()))
                };
                if use_direct {
                    self.direct_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    (dst_inst, len, StoragePathKind::DirectIo, res)
                } else {
                    self.buffered_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    (dst_inst, len, StoragePathKind::BufferedPageCache, res)
                }
            }
            StorageIoOp::Write {
                offset,
                data,
                src_inst,
            } => {
                let len = data.len();
                if prefer_direct {
                    self.validate_direct_request(offset, len)?;
                }
                let res = self
                    .buffered_file
                    .write_block_at(offset, &data)
                    .map_err(|e| HalError::Io(e.to_string()));
                if res.is_ok() {
                    self.written_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    if prefer_direct {
                        self.direct_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    } else {
                        self.buffered_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    }
                }
                let path = if prefer_direct && self.caps.direct_io_verified {
                    StoragePathKind::DirectIo
                } else {
                    StoragePathKind::BufferedPageCache
                };
                (src_inst, len, path, res)
            }
        };
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.push_back(StorageIoCompletion {
            req_id,
            inst,
            bytes,
            path_used,
            result,
        });
        Ok(req_id)
    }

    fn poll_completions(&self, out: &mut Vec<StorageIoCompletion>) {
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(cqe) = q.pop_front() {
            out.push(cqe);
        }
    }

    fn cancel(&self, req_id: u64) {
        let mut q = self
            .completions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.retain(|c| c.req_id != req_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::Instant;

    fn temp_bench_file(tag: &str) -> std::path::PathBuf {
        let dir = match std::env::var_os("DUBU_STORAGE_BENCH_DIR") {
            Some(d) => {
                let p = std::path::PathBuf::from(d);
                let _ = std::fs::create_dir_all(&p);
                p
            }
            None => std::env::temp_dir(),
        };
        dir.join(format!(
            "dubu_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ))
    }

    #[test]
    fn cold_tier_direct_reader_validates_alignment_and_reads_4k_batches() {
        let path = temp_bench_file("cold_reader_unit");
        let payload: Vec<u8> = (0..(2 * 4096 + 17))
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }

        let reader = ColdTierDirectReader::open_read_only_with_slots(&path, 8).unwrap();
        let report = reader.probe_report();
        assert_eq!(report.block_align_bytes, 4096);
        assert_eq!(report.sq_thread_idle_ms, 1);
        assert!((100..=200).contains(&report.poll_budget_us));

        // Unaligned offset rejected.
        assert!(matches!(
            reader.read_batch_4k_fixed(&[512]),
            Err(HalError::UnalignedIo { .. })
        ));

        let (leases, path_kind) = reader.read_batch_4k_fixed(&[0, 4096]).unwrap();
        assert_ne!(path_kind, StoragePathKind::LinuxIoUringCmd);
        assert_eq!(leases.len(), 2);
        let mut buf = vec![0u8; 4096];
        for (i, lease) in leases.iter().enumerate() {
            reader.pool().read_lease(lease, &mut buf).unwrap();
            assert_eq!(&buf[..], &payload[i * 4096..(i + 1) * 4096]);
        }
        for lease in leases {
            reader.pool().release(lease).unwrap();
        }
        assert_eq!(reader.bytes_read(), 8192);

        // Inline/sub-block file rejected for direct bypass.
        let small_path = temp_bench_file("cold_reader_small");
        std::fs::write(&small_path, vec![0u8; 512]).unwrap();
        let small = ColdTierDirectReader::open_read_only(&small_path).unwrap();
        assert!(matches!(
            small.read_batch_4k_fixed(&[0]),
            Err(HalError::InlineFileBypassRejected { .. })
        ));

        drop(reader);
        drop(small);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&small_path);
    }

    fn expected_byte(block: u64, off: usize) -> u8 {
        let x = block.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (off as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((x ^ (x >> 29)) & 0xFF) as u8
    }

    fn next_xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn percentile_us(sorted: &[f64], pct: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx =
            (((pct / 100.0) * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    }

    /// Ignored manual microbenchmark: 16 x 4 KiB random cold `O_DIRECT` + `io_uring` READ_FIXED
    /// batches over a 64 MiB file. Run with:
    /// `cargo test --release -p dubu bench_cold_batch_16x4k -- --ignored --nocapture`
    #[test]
    #[ignore = "manual storage microbenchmark"]
    fn bench_cold_batch_16x4k() {
        const FILE_BYTES: usize = 64 * 1024 * 1024;
        const BLOCK_BYTES: usize = 4096;
        const BLOCKS: u64 = (FILE_BYTES / BLOCK_BYTES) as u64;
        const BATCH: usize = 16;
        const WARMUP_ITERS: usize = 32;
        const ITERS: usize = 240;

        let path = temp_bench_file("cold_batch_16x4k");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            let mut block = vec![0u8; BLOCK_BYTES];
            for b in 0..BLOCKS {
                for (off, slot) in block.iter_mut().enumerate() {
                    *slot = expected_byte(b, off);
                }
                f.write_all(&block).unwrap();
            }
            f.sync_all().unwrap();
        }

        let reader = ColdTierDirectReader::open_read_only_with_slots(&path, 64).unwrap();
        let probe = reader.probe_report();
        let path_kind = reader.active_path_kind();

        let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
        let mut latencies_us: Vec<f64> = Vec::with_capacity(ITERS);
        let mut verify = vec![0u8; BLOCK_BYTES];

        for iter in 0..(WARMUP_ITERS + ITERS) {
            let mut blocks = [0u64; BATCH];
            let mut offsets = [0u64; BATCH];
            for i in 0..BATCH {
                let b = next_xorshift(&mut rng_state) % BLOCKS;
                blocks[i] = b;
                offsets[i] = b * BLOCK_BYTES as u64;
            }
            let t0 = Instant::now();
            let (leases, used_path) = reader.read_batch_4k_fixed(&offsets).unwrap();
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
            if iter == 0 {
                assert_ne!(used_path, StoragePathKind::LinuxIoUringCmd);
            }
            for (i, lease) in leases.iter().enumerate() {
                reader.pool().read_lease(lease, &mut verify).unwrap();
                for (off, &byte) in verify.iter().enumerate() {
                    assert_eq!(
                        byte,
                        expected_byte(blocks[i], off),
                        "mismatch block={} off={}",
                        blocks[i],
                        off
                    );
                }
            }
            for lease in leases {
                reader.pool().release(lease).unwrap();
            }
            if iter >= WARMUP_ITERS {
                latencies_us.push(elapsed_us);
            }
        }

        latencies_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "bench_cold_batch_16x4k file={} bytes={} iterations={} warmup={} backend={:?} path={:?} dm_crypt_detected={} iopoll_enabled={} sqpoll_enabled={} registered_buffers={} sq_thread_idle_ms={} poll_budget_us={} mac_f_nocache_active={} p50_us={:.1} p95_us={:.1} p99_us={:.1} p99_9_us={:.1}",
            path.display(),
            FILE_BYTES,
            ITERS,
            WARMUP_ITERS,
            path_kind,
            path_kind,
            probe.dm_crypt_detected,
            probe.iopoll_enabled,
            probe.sqpoll_enabled,
            probe.registered_buffers,
            probe.sq_thread_idle_ms,
            probe.poll_budget_us,
            probe.mac_f_nocache_active,
            percentile_us(&latencies_us, 50.0),
            percentile_us(&latencies_us, 95.0),
            percentile_us(&latencies_us, 99.0),
            percentile_us(&latencies_us, 99.9),
        );

        drop(reader);
        let _ = std::fs::remove_file(&path);
    }
}
