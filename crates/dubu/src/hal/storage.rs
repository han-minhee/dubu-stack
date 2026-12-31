use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::core::{DirectBlockFile, KV_BLOCK_ALIGN_BYTES};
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
