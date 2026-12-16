use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, DType, Result, align_up};

pub const SHARD_MAGIC: &[u8; 4] = b"DBUS";
pub const SHARD_FORMAT_VERSION: u32 = 3;
pub const SHARD_ALIGN: usize = 64;
pub const SHARD_SSD_ALIGN: usize = 4096;
pub const SHARD_SSD_EXTENT_ALIGN: usize = 16384;
const PREAMBLE_BYTES: usize = 64;

/// Storage tier assignment for `.dubu-shard` v3 tensors and progressive planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageTier {
    /// Pinned permanently in GPU-accessible UMA memory (64-byte alignment).
    #[default]
    UmaPinned,
    /// Dynamic Clock-LFU UMA cache pool.
    UmaCache,
    /// Cold tail MoE expert cluster on NVMe SSD (4 KiB-aligned coalesced blocks).
    SsdColdTail,
    /// Progressive refinement plane streamed from NVMe SSD when `B >= B*`.
    SsdRefinement,
}

fn default_plane_align() -> usize {
    SHARD_ALIGN
}

/// A named sub-buffer (plane) within a quantized or dense tensor stored in a `.dubu-shard` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubuShardPlane {
    pub plane_name: String,
    pub offset: u64,
    pub byte_len: u64,
    #[serde(default = "default_plane_align")]
    pub align_bytes: usize,
}

/// Metadata descriptor for one tensor inside a `.dubu-shard` v2/v3 file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubuShardTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub padded_rows: usize,
    /// `None` = replicated on all ranks, `Some(0)` = sharded on rows/dim 0, `Some(1)` = sharded on cols/dim 1.
    pub shard_axis: Option<u8>,
    #[serde(default)]
    pub storage_tier: StorageTier,
    #[serde(default)]
    pub ssd_tierable: bool,
    #[serde(default)]
    pub expert_cluster_bytes: u64,
    pub planes: Vec<DubuShardPlane>,
}

impl DubuShardTensorEntry {
    pub fn total_bytes(&self) -> u64 {
        self.planes
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.byte_len))
    }
}

/// Self-contained JSON header embedded at `header_offset` in `.dubu-shard` v2 files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubuShardHeader {
    pub format_version: u32,
    pub arch: String,
    pub rank: usize,
    pub world_size: usize,
    pub parallel_mode: String,
    pub recipe: String,
    pub metadata_json: serde_json::Value,
    pub tensors: Vec<DubuShardTensorEntry>,
}

fn cache_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::CacheError(e.to_string())
}

/// Streaming file-backed byte source for a single plane in [`DubuShardWriter::add_tensor_streaming`].
#[derive(Debug, Clone, Copy)]
pub struct DubuShardStreamingPlane<'a> {
    pub plane_name: &'a str,
    pub path: &'a Path,
    pub offset: u64,
    pub byte_len: u64,
}

/// Streaming `.dubu-shard` v2 writer (64B-aligned payloads starting at offset 64, header appended at EOF).
pub struct DubuShardWriter {
    writer: BufWriter<File>,
    cursor: u64,
    header: DubuShardHeader,
}

impl DubuShardWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        arch: impl Into<String>,
        rank: usize,
        world_size: usize,
        parallel_mode: impl Into<String>,
        recipe: impl Into<String>,
        metadata_json: serde_json::Value,
    ) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .map_err(cache_err)?;
        let mut writer = BufWriter::with_capacity(4 << 20, file);
        let mut preamble = [0u8; PREAMBLE_BYTES];
        preamble[0..4].copy_from_slice(SHARD_MAGIC);
        preamble[4..8].copy_from_slice(&SHARD_FORMAT_VERSION.to_le_bytes());
        writer.write_all(&preamble).map_err(cache_err)?;
        Ok(Self {
            writer,
            cursor: PREAMBLE_BYTES as u64,
            header: DubuShardHeader {
                format_version: SHARD_FORMAT_VERSION,
                arch: arch.into(),
                rank,
                world_size,
                parallel_mode: parallel_mode.into(),
                recipe: recipe.into(),
                metadata_json,
                tensors: Vec::new(),
            },
        })
    }

    pub fn header_mut(&mut self) -> &mut DubuShardHeader {
        &mut self.header
    }

    fn pad_to_align(&mut self, align: usize) -> Result<()> {
        let eff_align = align.max(SHARD_ALIGN);
        let aligned = align_up(self.cursor as usize, eff_align) as u64;
        if aligned > self.cursor {
            let mut remaining = (aligned - self.cursor) as usize;
            let zeros = [0u8; 4096];
            while remaining > 0 {
                let n = remaining.min(zeros.len());
                self.writer.write_all(&zeros[..n]).map_err(cache_err)?;
                remaining -= n;
            }
            self.cursor = aligned;
        }
        Ok(())
    }

    /// Append one tensor with 64-byte aligned plane buffers directly to disk.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        padded_rows: usize,
        shard_axis: Option<u8>,
        planes: &[(&str, &[u8])],
    ) -> Result<()> {
        self.add_tensor_aligned(
            name,
            dtype,
            shape,
            padded_rows,
            shard_axis,
            SHARD_ALIGN,
            StorageTier::UmaPinned,
            planes,
        )
    }

    /// Append one tensor with explicit plane alignment (e.g. `4096` bytes for SSD-tierable chunks)
    /// and `.dubu-shard` v3 `StorageTier` metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tensor_aligned(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        padded_rows: usize,
        shard_axis: Option<u8>,
        plane_align: usize,
        storage_tier: StorageTier,
        planes: &[(&str, &[u8])],
    ) -> Result<()> {
        let eff_align = plane_align.max(SHARD_ALIGN);
        let mut recorded_planes = Vec::with_capacity(planes.len());
        for &(plane_name, bytes) in planes {
            self.pad_to_align(eff_align)?;
            let offset = self.cursor;
            self.writer.write_all(bytes).map_err(cache_err)?;
            self.cursor += bytes.len() as u64;
            recorded_planes.push(DubuShardPlane {
                plane_name: plane_name.to_owned(),
                offset,
                byte_len: bytes.len() as u64,
                align_bytes: eff_align,
            });
        }
        let ssd_tierable = eff_align >= SHARD_SSD_ALIGN
            || matches!(
                storage_tier,
                StorageTier::SsdColdTail | StorageTier::SsdRefinement
            );
        let expert_cluster_bytes = recorded_planes
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.byte_len));
        self.header.tensors.push(DubuShardTensorEntry {
            name: name.into(),
            dtype,
            shape,
            padded_rows,
            shard_axis,
            storage_tier,
            ssd_tierable,
            expert_cluster_bytes,
            planes: recorded_planes,
        });
        Ok(())
    }

    /// Append a coalesced `(gate + up + down)` MoE expert cluster aligned to `4096` bytes (`SHARD_SSD_ALIGN`)
    /// so `O_DIRECT` / `io_uring` fetches an entire cold expert with zero read amplification.
    #[allow(clippy::too_many_arguments)]
    pub fn add_coalesced_expert_cluster(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        padded_rows: usize,
        shard_axis: Option<u8>,
        storage_tier: StorageTier,
        coalesced_payload: &[u8],
    ) -> Result<()> {
        self.add_tensor_aligned(
            name,
            dtype,
            shape,
            padded_rows,
            shard_axis,
            SHARD_SSD_ALIGN,
            storage_tier,
            &[("expert_cluster", coalesced_payload)],
        )
    }

    /// Append one tensor by streaming each plane directly from an existing file range using an 8 MiB buffer.
    pub fn add_tensor_streaming(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        padded_rows: usize,
        shard_axis: Option<u8>,
        planes: &[DubuShardStreamingPlane<'_>],
    ) -> Result<()> {
        let mut recorded_planes = Vec::with_capacity(planes.len());
        let mut buf = vec![0u8; 8 << 20];
        for p in planes {
            self.pad_to_align(SHARD_ALIGN)?;
            let offset = self.cursor;
            let mut src = File::open(p.path).map_err(cache_err)?;
            src.seek(SeekFrom::Start(p.offset)).map_err(cache_err)?;
            let mut remaining = p.byte_len;
            while remaining > 0 {
                let want = (remaining.min(buf.len() as u64)) as usize;
                let n = src.read(&mut buf[..want]).map_err(cache_err)?;
                if n == 0 {
                    return Err(CoreError::CacheError(format!(
                        "unexpected EOF streaming plane '{}' from {} ({} bytes left)",
                        p.plane_name,
                        p.path.display(),
                        remaining
                    )));
                }
                self.writer.write_all(&buf[..n]).map_err(cache_err)?;
                self.cursor += n as u64;
                remaining -= n as u64;
            }
            recorded_planes.push(DubuShardPlane {
                plane_name: p.plane_name.to_owned(),
                offset,
                byte_len: p.byte_len,
                align_bytes: SHARD_ALIGN,
            });
        }
        self.header.tensors.push(DubuShardTensorEntry {
            name: name.into(),
            dtype,
            shape,
            padded_rows,
            shard_axis,
            storage_tier: StorageTier::UmaPinned,
            ssd_tierable: false,
            expert_cluster_bytes: 0,
            planes: recorded_planes,
        });
        Ok(())
    }

    /// Flush payloads, append JSON header, and patch preamble pointers at bytes `8..24`.
    pub fn finish(mut self) -> Result<DubuShardHeader> {
        let aligned = align_up(self.cursor as usize, SHARD_ALIGN) as u64;
        if aligned > self.cursor {
            let pad = (aligned - self.cursor) as usize;
            let zeros = [0u8; SHARD_ALIGN];
            self.writer.write_all(&zeros[..pad]).map_err(cache_err)?;
            self.cursor = aligned;
        }
        let header_offset = self.cursor;
        let json = serde_json::to_vec(&self.header).map_err(cache_err)?;
        let header_len = json.len() as u64;
        self.writer.write_all(&json).map_err(cache_err)?;
        self.writer.flush().map_err(cache_err)?;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| cache_err(e.into_error()))?;
        file.seek(SeekFrom::Start(8)).map_err(cache_err)?;
        file.write_all(&header_offset.to_le_bytes())
            .map_err(cache_err)?;
        file.write_all(&header_len.to_le_bytes())
            .map_err(cache_err)?;
        file.flush().map_err(cache_err)?;
        Ok(self.header)
    }
}

/// File-backed byte region for one plane of a `.dubu-shard` v2 tensor.
#[derive(Debug, Clone)]
pub struct DubuShardPlaneRegion {
    pub path: PathBuf,
    pub offset: u64,
    pub byte_len: u64,
    pub file_len: u64,
}

/// Zero-copy mmap slice view into one plane of a `.dubu-shard` v2 tensor.
pub struct DubuShardPlaneView {
    mmap: Arc<Mmap>,
    start: usize,
    len: usize,
}

impl DubuShardPlaneView {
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

/// Zero-copy memory-mapped `.dubu-shard` v2 reader.
pub struct DubuShardFile {
    path: PathBuf,
    file_len: u64,
    mmap: Arc<Mmap>,
    pub header: DubuShardHeader,
    index: HashMap<String, usize>,
}

impl DubuShardFile {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_dubu_shard<P: AsRef<Path>>(path: P) -> bool {
        let Ok(mut f) = File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut f, &mut magic).is_ok() && &magic == SHARD_MAGIC
    }

    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(cache_err)?;
        let file_len = file.metadata().map_err(cache_err)?.len();
        let mmap = Arc::new(unsafe { Mmap::map(&file).map_err(cache_err)? });
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        if mmap.len() < PREAMBLE_BYTES {
            return Err(CoreError::CacheError("dubu-shard file truncated".into()));
        }
        if &mmap[0..4] != SHARD_MAGIC {
            return Err(CoreError::CacheError("invalid dubu-shard magic".into()));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != 2 && version != SHARD_FORMAT_VERSION {
            return Err(CoreError::CacheError(format!(
                "unsupported dubu-shard version {version}"
            )));
        }
        let header_offset_u64 = u64::from_le_bytes(mmap[8..16].try_into().unwrap());
        let header_len_u64 = u64::from_le_bytes(mmap[16..24].try_into().unwrap());
        const MAX_SHARD_HEADER_BYTES: u64 = 64 * 1024 * 1024;
        if header_len_u64 > MAX_SHARD_HEADER_BYTES {
            return Err(CoreError::CacheError(format!(
                "dubu-shard header_len {header_len_u64} exceeds {MAX_SHARD_HEADER_BYTES} bytes"
            )));
        }
        let header_offset = usize::try_from(header_offset_u64)
            .map_err(|_| CoreError::CacheError("dubu-shard header offset overflow".into()))?;
        let header_len = header_len_u64 as usize;
        let header_end = header_offset
            .checked_add(header_len)
            .ok_or_else(|| CoreError::CacheError("dubu-shard header overflow".into()))?;
        if header_end > mmap.len() {
            return Err(CoreError::CacheError(
                "dubu-shard header extends beyond EOF".into(),
            ));
        }
        let header: DubuShardHeader = serde_json::from_slice(&mmap[header_offset..header_end])
            .map_err(|e| CoreError::CacheError(format!("invalid dubu-shard header json: {e}")))?;
        if header.format_version != version {
            return Err(CoreError::CacheError(format!(
                "dubu-shard header version {} mismatches preamble version {version}",
                header.format_version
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

    pub fn tensor(&self, name: &str) -> Result<&DubuShardTensorEntry> {
        let &idx = self.index.get(name).ok_or_else(|| {
            CoreError::CacheError(format!("missing tensor '{name}' in dubu-shard"))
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
            const PAGE: usize = 4096;
            for plane in &self.header.tensors[idx].planes {
                let start = plane.offset as usize;
                let end = start
                    .saturating_add(plane.byte_len as usize)
                    .min(self.mmap.len());
                let aligned_start = start.next_multiple_of(PAGE);
                let aligned_end = end & !(PAGE - 1);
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
        entry: &DubuShardTensorEntry,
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
            .ok_or_else(|| CoreError::CacheError("dubu-shard plane offset overflow".into()))?;
        if end > self.mmap.len() {
            return Err(CoreError::CacheError(format!(
                "tensor '{}' plane '{plane_name}' out of bounds",
                entry.name
            )));
        }
        Ok((start, len))
    }

    pub fn plane_view(
        &self,
        entry: &DubuShardTensorEntry,
        plane_name: &str,
    ) -> Result<DubuShardPlaneView> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(DubuShardPlaneView {
            mmap: Arc::clone(&self.mmap),
            start,
            len,
        })
    }

    pub fn plane_region(
        &self,
        entry: &DubuShardTensorEntry,
        plane_name: &str,
    ) -> Result<DubuShardPlaneRegion> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(DubuShardPlaneRegion {
            path: self.path.clone(),
            offset: start as u64,
            byte_len: len as u64,
            file_len: self.file_len,
        })
    }

    pub fn plane_bytes(&self, entry: &DubuShardTensorEntry, plane_name: &str) -> Result<&[u8]> {
        let (start, len) = self.plane_range(entry, plane_name)?;
        Ok(&self.mmap[start..start + len])
    }

    pub fn plane_u32_vec(
        &self,
        entry: &DubuShardTensorEntry,
        plane_name: &str,
    ) -> Result<Vec<u32>> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_tensor_streaming_matches_in_memory_writer() {
        let dir = std::env::temp_dir().join(format!(
            "dubu_shard_stream_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("src.bin");
        let w_bytes: Vec<u8> = (0u8..=255).cycle().take(19 * 1024 + 17).collect();
        let s_bytes: Vec<u8> = (37u8..=211).cycle().take(4099).collect();
        let mut blob = vec![0xAAu8; 123];
        let w_off = blob.len() as u64;
        blob.extend_from_slice(&w_bytes);
        blob.extend_from_slice(&[0x55u8; 7]);
        let s_off = blob.len() as u64;
        blob.extend_from_slice(&s_bytes);
        std::fs::write(&src_path, &blob).unwrap();

        let stream_path = dir.join("stream.dubu-shard");
        let mut sw = DubuShardWriter::create(
            &stream_path,
            "deepseek41",
            0,
            1,
            "tp",
            "deepseek41-2node-hq",
            serde_json::json!({}),
        )
        .unwrap();
        sw.add_tensor_streaming(
            "blk.1.engram_embd.weight",
            DType::F8_E4M3,
            vec![16, 128],
            16,
            None,
            &[
                DubuShardStreamingPlane {
                    plane_name: "weight",
                    path: &src_path,
                    offset: w_off,
                    byte_len: w_bytes.len() as u64,
                },
                DubuShardStreamingPlane {
                    plane_name: "scales",
                    path: &src_path,
                    offset: s_off,
                    byte_len: s_bytes.len() as u64,
                },
            ],
        )
        .unwrap();
        sw.finish().unwrap();

        let sf = DubuShardFile::open(&stream_path).unwrap();
        assert_eq!(sf.header.format_version, SHARD_FORMAT_VERSION);
        let entry = sf.tensor("blk.1.engram_embd.weight").unwrap();
        assert_eq!(entry.dtype, DType::F8_E4M3);
        assert_eq!(sf.plane_bytes(entry, "weight").unwrap(), w_bytes.as_slice());
        assert_eq!(sf.plane_bytes(entry, "scales").unwrap(), s_bytes.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_ssd_4kib_alignment_and_v2_compat() {
        let dir = std::env::temp_dir().join(format!(
            "dubu_shard_v3_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Write v3 with 64B UMA tensor + 4096B SSD-tierable cold expert cluster
        let v3_path = dir.join("v3.dubu-shard");
        let uma_data = vec![0x11u8; 128];
        let cold_cluster = vec![0x22u8; 5120];
        let mut sw = DubuShardWriter::create(
            &v3_path,
            "qwen4",
            0,
            1,
            "tp",
            "v3-budget",
            serde_json::json!({}),
        )
        .unwrap();
        sw.add_tensor(
            "blk.0.attn_q.weight",
            DType::U_PROG24,
            vec![32, 32],
            32,
            None,
            &[("plane_hi", &uma_data)],
        )
        .unwrap();
        sw.add_coalesced_expert_cluster(
            "blk.5.ffn_exps.42",
            DType::U2_I8,
            vec![32, 32],
            32,
            None,
            StorageTier::SsdColdTail,
            &cold_cluster,
        )
        .unwrap();
        sw.finish().unwrap();

        let sf3 = DubuShardFile::open(&v3_path).unwrap();
        assert_eq!(sf3.header.format_version, 3);
        let t_uma = sf3.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t_uma.storage_tier, StorageTier::UmaPinned);
        assert!(!t_uma.ssd_tierable);
        assert_eq!(t_uma.planes[0].offset % 64, 0);

        let t_cold = sf3.tensor("blk.5.ffn_exps.42").unwrap();
        assert_eq!(t_cold.storage_tier, StorageTier::SsdColdTail);
        assert!(t_cold.ssd_tierable);
        assert_eq!(t_cold.planes[0].offset % 4096, 0);
        assert_eq!(
            sf3.plane_bytes(t_cold, "expert_cluster").unwrap(),
            cold_cluster.as_slice()
        );

        // 2. Construct a synthetic v2 shard (without v3 fields in JSON) and confirm open() reads it
        let v2_path = dir.join("v2.dubu-shard");
        let v2_json = serde_json::json!({
            "format_version": 2,
            "arch": "gemma4",
            "rank": 0,
            "world_size": 1,
            "parallel_mode": "tp",
            "recipe": "budget",
            "metadata_json": {},
            "tensors": [{
                "name": "blk.0.attn_q.weight",
                "dtype": "U_PROG24",
                "shape": [32, 32],
                "padded_rows": 32,
                "shard_axis": null,
                "planes": [{
                    "plane_name": "plane_hi",
                    "offset": 64,
                    "byte_len": 128
                }]
            }]
        });
        let json_bytes = serde_json::to_vec(&v2_json).unwrap();
        let mut raw = vec![0u8; 64 + 128];
        raw[0..4].copy_from_slice(SHARD_MAGIC);
        raw[4..8].copy_from_slice(&2u32.to_le_bytes());
        raw[8..16].copy_from_slice(&(192u64).to_le_bytes());
        raw[16..24].copy_from_slice(&(json_bytes.len() as u64).to_le_bytes());
        raw[64..192].copy_from_slice(&uma_data);
        raw.extend_from_slice(&json_bytes);
        std::fs::write(&v2_path, &raw).unwrap();

        let sf2 = DubuShardFile::open(&v2_path).unwrap();
        assert_eq!(sf2.header.format_version, 2);
        let t2 = sf2.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t2.storage_tier, StorageTier::UmaPinned);
        assert_eq!(t2.planes[0].align_bytes, 64);
        assert_eq!(
            sf2.plane_bytes(t2, "plane_hi").unwrap(),
            uma_data.as_slice()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
