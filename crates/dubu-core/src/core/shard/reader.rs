use super::{
    DUBU_FORMAT_VERSION, DUBU_MAGIC, PREAMBLE_BYTES, PREAMBLE_HEADER_LEN, PREAMBLE_HEADER_OFF,
    PREAMBLE_HEADER_SHA256_END, PREAMBLE_HEADER_SHA256_START, PREAMBLE_VERSION_OFFSET, ShardHeader,
    ShardTensorEntry, cache_err,
};
use crate::core::dtype::{CoreError, Result};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn read_u32_le(buf: &[u8], off: usize, what: &str) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| CoreError::CacheError(format!("{what} offset overflow")))?;
    let bytes = buf
        .get(off..end)
        .ok_or_else(|| CoreError::CacheError(format!("{what} truncated")))?;
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| CoreError::CacheError(format!("{what} truncated")))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], off: usize, what: &str) -> Result<u64> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| CoreError::CacheError(format!("{what} offset overflow")))?;
    let bytes = buf
        .get(off..end)
        .ok_or_else(|| CoreError::CacheError(format!("{what} truncated")))?;
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| CoreError::CacheError(format!("{what} truncated")))?;
    Ok(u64::from_le_bytes(arr))
}

/// File-backed byte region for one plane of a `.dubu` tensor.
#[derive(Debug, Clone)]
pub struct ShardPlaneRegion {
    pub path: PathBuf,
    pub offset: u64,
    pub byte_len: u64,
    pub file_len: u64,
}
/// Zero-copy mmap slice view into one plane of a `.dubu` tensor.
pub struct ShardPlaneView {
    mmap: Arc<Mmap>,
    start: usize,
    len: usize,
}
impl ShardPlaneView {
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.start..self.start + self.len]
    }

    pub fn advise_random(&self) {
        #[cfg(unix)]
        {
            const PAGE: usize = 4096;
            let aligned_start = self.start & !(PAGE - 1);
            let end = self.start.saturating_add(self.len).min(self.mmap.len());
            let aligned_len = end.saturating_sub(aligned_start);
            if aligned_len > 0 {
                let _ = self
                    .mmap
                    .advise_range(memmap2::Advice::Random, aligned_start, aligned_len);
            }
        }
    }
}
/// Zero-copy memory-mapped `.dubu` reader.
pub struct ShardFile {
    path: PathBuf,
    file_len: u64,
    mmap: Arc<Mmap>,
    pub header: ShardHeader,
    index: HashMap<String, usize>,
}
impl ShardFile {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_shard_file<P: AsRef<Path>>(path: P) -> bool {
        let Ok(mut f) = File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut f, &mut magic).is_ok() && &magic == DUBU_MAGIC
    }

    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(cache_err)?;
        let file_len = file.metadata().map_err(cache_err)?.len();
        let mmap = Arc::new(unsafe { Mmap::map(&file).map_err(cache_err)? });
        #[cfg(all(unix, not(target_os = "macos")))]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        if mmap.len() < PREAMBLE_BYTES {
            return Err(CoreError::CacheError("dubu file truncated".into()));
        }
        if &mmap[0..4] != DUBU_MAGIC {
            return Err(CoreError::CacheError("invalid dubu magic".into()));
        }
        let version = read_u32_le(&mmap, PREAMBLE_VERSION_OFFSET, ".dubu version")?;
        if version != 0 && version != DUBU_FORMAT_VERSION {
            return Err(CoreError::CacheError(format!(
                "unsupported .dubu version {version} (expected 0 or {DUBU_FORMAT_VERSION})"
            )));
        }
        let header_offset_u64 = read_u64_le(&mmap, PREAMBLE_HEADER_OFF, ".dubu header offset")?;
        let header_len_u64 = read_u64_le(&mmap, PREAMBLE_HEADER_LEN, ".dubu header length")?;
        const MAX_SHARD_HEADER_BYTES: u64 = 64 * 1024 * 1024;
        if header_len_u64 > MAX_SHARD_HEADER_BYTES {
            return Err(CoreError::CacheError(format!(
                ".dubu header_len {header_len_u64} exceeds {MAX_SHARD_HEADER_BYTES} bytes"
            )));
        }
        let header_offset = usize::try_from(header_offset_u64)
            .map_err(|_| CoreError::CacheError(".dubu header offset overflow".into()))?;
        let header_len = header_len_u64 as usize;
        let header_end = header_offset
            .checked_add(header_len)
            .ok_or_else(|| CoreError::CacheError(".dubu header overflow".into()))?;
        if header_end > mmap.len() {
            return Err(CoreError::CacheError(
                ".dubu header extends beyond EOF".into(),
            ));
        }
        let header_bytes = &mmap[header_offset..header_end];
        if version >= 1 {
            let expected_sha = &mmap[PREAMBLE_HEADER_SHA256_START..PREAMBLE_HEADER_SHA256_END];
            if expected_sha.iter().any(|&b| b != 0) {
                let actual_sha = Sha256::digest(header_bytes);
                if actual_sha.as_slice() != expected_sha {
                    return Err(CoreError::CacheError(format!(
                        ".dubu header SHA-256 checksum mismatch (expected {}, got {})",
                        hex::encode(expected_sha),
                        hex::encode(actual_sha)
                    )));
                }
            }
        }
        let header: ShardHeader = serde_json::from_slice(header_bytes)
            .map_err(|e| CoreError::CacheError(format!("invalid .dubu header json: {e}")))?;
        if header.min_reader_version > DUBU_FORMAT_VERSION {
            return Err(CoreError::CacheError(format!(
                ".dubu requires reader version {} (supported <= {DUBU_FORMAT_VERSION}); reader upgrade required",
                header.min_reader_version
            )));
        }
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, t) in header.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            path: path_buf,
            file_len,
            mmap,
            header,
            index,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&ShardTensorEntry> {
        let &idx = self.index.get(name).ok_or_else(|| {
            CoreError::CacheError(format!("missing tensor '{name}' in .dubu file"))
        })?;
        Ok(&self.header.tensors[idx])
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Lowest file byte offset across all planes of `name`, or `u64::MAX` if absent.
    pub fn tensor_start_offset(&self, name: &str) -> u64 {
        self.index
            .get(name)
            .and_then(|&idx| {
                self.header.tensors[idx]
                    .planes
                    .iter()
                    .map(|p| p.offset)
                    .min()
            })
            .unwrap_or(u64::MAX)
    }

    /// Hint the OS page cache to drop interior pages of a finished tensor's planes.
    pub fn advise_dontneed_tensor(&self, name: &str) {
        #[cfg(unix)]
        if let Some(&idx) = self.index.get(name) {
            let page = {
                static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                *PAGE_SIZE.get_or_init(|| {
                    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                    if n > 0 {
                        n as usize
                    } else if cfg!(target_os = "macos") {
                        16384
                    } else {
                        4096
                    }
                })
            };
            for plane in &self.header.tensors[idx].planes {
                let start = plane.offset as usize;
                let end = start
                    .saturating_add(plane.byte_len as usize)
                    .min(self.mmap.len());
                let aligned_start = start.next_multiple_of(page);
                let aligned_end = end & !(page - 1);
                if aligned_end > aligned_start {
                    // SAFETY: File-backed read-only mmap; DontNeed only discards clean interior pages
                    // after GPU upload completes, leaving surrounding tensor boundary pages untouched.
                    let _ = unsafe {
                        self.mmap.unchecked_advise_range(
                            memmap2::UncheckedAdvice::DontNeed,
                            aligned_start,
                            aligned_end - aligned_start,
                        )
                    };
                }
            }
        }
        #[cfg(not(unix))]
        let _ = name;
    }

    pub fn mmap_arc(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    pub fn plane_range(
        &self,
        entry: &ShardTensorEntry,
        plane_name: &str,
    ) -> Result<(usize, usize)> {
        let plane = entry
            .planes
            .iter()
            .find(|p| p.plane_name == plane_name)
            .ok_or_else(|| {
                CoreError::CacheError(format!(
                    "tensor '{}' missing plane '{plane_name}'",
                    entry.name
                ))
            })?;
        let start = plane.offset as usize;
        let len = plane.byte_len as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| CoreError::CacheError(".dubu plane offset overflow".into()))?;
        if end > self.mmap.len() {
            return Err(CoreError::CacheError(format!(
                "tensor '{}' plane '{plane_name}' out of bounds",
                entry.name
            )));
        }
        Ok((start, len))
    }

    pub fn plane_view(&self, entry: &ShardTensorEntry, plane_name: &str) -> Result<ShardPlaneView> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(ShardPlaneView {
            mmap: Arc::clone(&self.mmap),
            start,
            len,
        })
    }

    pub fn plane_region(
        &self,
        entry: &ShardTensorEntry,
        plane_name: &str,
    ) -> Result<ShardPlaneRegion> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(ShardPlaneRegion {
            path: self.path.clone(),
            offset: start as u64,
            byte_len: len as u64,
            file_len: self.file_len,
        })
    }

    pub fn plane_bytes(&self, entry: &ShardTensorEntry, plane_name: &str) -> Result<&[u8]> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(&self.mmap[start..start + len])
    }

    pub fn plane_u32_vec(&self, entry: &ShardTensorEntry, plane_name: &str) -> Result<Vec<u32>> {
        let bytes = self.plane_bytes(entry, plane_name)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(CoreError::CacheError(format!(
                "tensor '{}' plane '{plane_name}' len {} not multiple of 4",
                entry.name,
                bytes.len()
            )));
        }
        let mut out = vec![0u32; bytes.len() / 4];
        bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(bytes);
        Ok(out)
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.header
            .tensors
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.total_bytes()))
    }
}
