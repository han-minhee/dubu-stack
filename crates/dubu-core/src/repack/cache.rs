use crate::dtype::{CoreError, DType, Result, align_up};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const CACHE_MAGIC: &[u8; 4] = b"DBUC";
const CACHE_VERSION: u32 = 1;
/// Entry describing a pre-repacked UMA SoA tensor stored inside a `.dubu-cache` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs_offset: usize,
    pub qs_len_bytes: usize,
    pub scales_offset: usize,
    pub scales_len_bytes: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheHeader {
    pub source_fingerprint: u64,
    pub tensors: Vec<CacheTensorEntry>,
}
/// In-memory payload to write into `.dubu-cache`.
pub struct CacheTensorData<'a> {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs: &'a [u32],
    pub scales: &'a [u32],
}
/// Metadata describing a tensor to be written via [`CacheStreamWriter`].
pub struct CacheTensorSpec {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs_len_bytes: usize,
    pub scales_len_bytes: usize,
}
/// Streaming `.dubu-cache` writer that writes the header upfront and appends each tensor
/// sequentially so callers do not have to hold all repacked tensors in RAM simultaneously.
pub struct CacheStreamWriter {
    writer: BufWriter<File>,
    header: CacheHeader,
    data_base: usize,
    cursor: usize,
    next_idx: usize,
}
impl CacheStreamWriter {
    pub fn create(path: &Path, source_fingerprint: u64, specs: &[CacheTensorSpec]) -> Result<Self> {
        let mut entries = Vec::with_capacity(specs.len());
        let mut data_offset = 0usize;
        for s in specs {
            let qs_offset = align_up(data_offset, 64);
            let scales_offset = align_up(qs_offset + s.qs_len_bytes, 64);
            data_offset = scales_offset + s.scales_len_bytes;
            entries.push(CacheTensorEntry {
                name: s.name.clone(),
                dtype: s.dtype,
                rows: s.rows,
                cols: s.cols,
                qs_offset,
                qs_len_bytes: s.qs_len_bytes,
                scales_offset,
                scales_len_bytes: s.scales_len_bytes,
            });
        }

        let header = CacheHeader {
            source_fingerprint,
            tensors: entries,
        };
        let header_bytes = serde_json::to_vec(&header)
            .map_err(|e| CoreError::CacheError(format!("serialize header: {e}")))?;

        let file = File::create(path)
            .map_err(|e| CoreError::CacheError(format!("create {}: {e}", path.display())))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(CACHE_MAGIC)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&CACHE_VERSION.to_le_bytes())
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&header_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;

        let header_end = 16 + header_bytes.len();
        let data_base = align_up(header_end, 64);
        let mut cursor = header_end;
        let pad = [0u8; 64];
        if data_base > cursor {
            writer
                .write_all(&pad[..data_base - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = data_base;
        }

        Ok(Self {
            writer,
            header,
            data_base,
            cursor,
            next_idx: 0,
        })
    }

    pub fn write_next(&mut self, name: &str, qs: &[u32], scales: &[u32]) -> Result<()> {
        let entry =
            self.header.tensors.get(self.next_idx).ok_or_else(|| {
                CoreError::CacheError("stream cache write past end of specs".into())
            })?;
        if entry.name != name {
            return Err(CoreError::CacheError(format!(
                "stream cache tensor order mismatch: expected {}, got {name}",
                entry.name
            )));
        }
        let qs_bytes: &[u8] = bytemuck::cast_slice(qs);
        let sc_bytes: &[u8] = bytemuck::cast_slice(scales);
        if qs_bytes.len() != entry.qs_len_bytes || sc_bytes.len() != entry.scales_len_bytes {
            return Err(CoreError::CacheError(format!(
                "stream cache tensor byte size mismatch for {name}"
            )));
        }
        let pad = [0u8; 64];
        let abs_qs = self.data_base + entry.qs_offset;
        if abs_qs > self.cursor {
            self.writer
                .write_all(&pad[..abs_qs - self.cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            self.cursor = abs_qs;
        }
        self.writer
            .write_all(qs_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        self.cursor += entry.qs_len_bytes;

        let abs_sc = self.data_base + entry.scales_offset;
        if abs_sc > self.cursor {
            self.writer
                .write_all(&pad[..abs_sc - self.cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            self.cursor = abs_sc;
        }
        self.writer
            .write_all(sc_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        self.cursor += entry.scales_len_bytes;
        self.next_idx += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if self.next_idx != self.header.tensors.len() {
            return Err(CoreError::CacheError(format!(
                "stream cache incomplete: wrote {}/{} tensors",
                self.next_idx,
                self.header.tensors.len()
            )));
        }
        self.writer
            .flush()
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        Ok(())
    }
}
/// Write a `.dubu-cache` file with 64-byte aligned SoA tensor streams for zero-copy mmap reload.
pub fn write_cache(
    path: &Path,
    source_fingerprint: u64,
    tensors: &[CacheTensorData<'_>],
) -> Result<()> {
    let mut entries = Vec::with_capacity(tensors.len());
    let mut data_offset = 0usize;
    for t in tensors {
        let qs_offset = align_up(data_offset, 64);
        let qs_len_bytes = std::mem::size_of_val(t.qs);
        let scales_offset = align_up(qs_offset + qs_len_bytes, 64);
        let scales_len_bytes = std::mem::size_of_val(t.scales);
        data_offset = scales_offset + scales_len_bytes;
        entries.push(CacheTensorEntry {
            name: t.name.clone(),
            dtype: t.dtype,
            rows: t.rows,
            cols: t.cols,
            qs_offset,
            qs_len_bytes,
            scales_offset,
            scales_len_bytes,
        });
    }

    let header = CacheHeader {
        source_fingerprint,
        tensors: entries,
    };
    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| CoreError::CacheError(format!("serialize header: {e}")))?;

    let file = File::create(path)
        .map_err(|e| CoreError::CacheError(format!("create {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    w.write_all(CACHE_MAGIC)
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&CACHE_VERSION.to_le_bytes())
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&header_bytes)
        .map_err(|e| CoreError::CacheError(e.to_string()))?;

    let header_end = 16 + header_bytes.len();
    let data_base = align_up(header_end, 64);
    let mut cursor = header_end;
    let pad = [0u8; 64];
    if data_base > cursor {
        w.write_all(&pad[..data_base - cursor])
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor = data_base;
    }

    for (t, entry) in tensors.iter().zip(header.tensors.iter()) {
        let abs_qs = data_base + entry.qs_offset;
        if abs_qs > cursor {
            w.write_all(&pad[..abs_qs - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = abs_qs;
        }
        w.write_all(bytemuck::cast_slice(t.qs))
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor += entry.qs_len_bytes;

        let abs_sc = data_base + entry.scales_offset;
        if abs_sc > cursor {
            w.write_all(&pad[..abs_sc - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = abs_sc;
        }
        w.write_all(bytemuck::cast_slice(t.scales))
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor += entry.scales_len_bytes;
    }

    w.flush()
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    Ok(())
}
/// Memory-mapped `.dubu-cache` reader providing zero-copy slices to pre-repacked SoA tensors.
pub struct CacheFile {
    mmap: Mmap,
    pub header: CacheHeader,
    data_base: usize,
}
impl CacheFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| CoreError::CacheError(format!("open {}: {e}", path.display())))?;
        // Safety: cache file is immutable while mapped by the engine.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| CoreError::CacheError(format!("mmap {}: {e}", path.display())))?;
        if mmap.len() < 16 || &mmap[..4] != CACHE_MAGIC {
            return Err(CoreError::CacheError("invalid UMAC magic".into()));
        }
        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        if version != CACHE_VERSION {
            return Err(CoreError::CacheError(format!(
                "unsupported UMAC version {version}"
            )));
        }
        let header_len = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15],
        ]) as usize;
        if mmap.len() < 16 + header_len {
            return Err(CoreError::CacheError("truncated UMAC header".into()));
        }
        let header: CacheHeader = serde_json::from_slice(&mmap[16..16 + header_len])
            .map_err(|e| CoreError::CacheError(format!("parse UMAC header: {e}")))?;
        let data_base = align_up(16 + header_len, 64);
        Ok(Self {
            mmap,
            header,
            data_base,
        })
    }

    pub fn tensor_slices(&self, entry: &CacheTensorEntry) -> Result<(&[u8], &[u8])> {
        let qs_start = self.data_base + entry.qs_offset;
        let qs_end = qs_start + entry.qs_len_bytes;
        let sc_start = self.data_base + entry.scales_offset;
        let sc_end = sc_start + entry.scales_len_bytes;
        if qs_end > self.mmap.len() || sc_end > self.mmap.len() {
            return Err(CoreError::CacheError(format!(
                "tensor {} out of bounds in UMAC file",
                entry.name
            )));
        }
        Ok((&self.mmap[qs_start..qs_end], &self.mmap[sc_start..sc_end]))
    }
}
