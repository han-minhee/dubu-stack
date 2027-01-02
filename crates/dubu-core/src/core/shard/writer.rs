use super::{
    DUBU_FORMAT_VERSION, DUBU_MAGIC, PREAMBLE_BYTES, PREAMBLE_HEADER_OFF,
    PREAMBLE_HEADER_SHA256_END, PREAMBLE_HEADER_SHA256_START, PREAMBLE_VERSION_OFFSET, SHARD_ALIGN,
    SHARD_SSD_ALIGN, ShardHeader, ShardPlane, ShardTensorEntry, StorageTier, cache_err,
};
use crate::core::dtype::{CoreError, DType, Result, align_up};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Streaming file-backed byte source for a single plane in [`ShardWriter::add_tensor_streaming`].
#[derive(Debug, Clone, Copy)]
pub struct ShardStreamingPlane<'a> {
    pub plane_name: &'a str,
    pub path: &'a Path,
    pub offset: u64,
    pub byte_len: u64,
}
/// Streaming `.dubu` writer (64B-aligned payloads starting at offset 64, header appended at EOF).
pub struct ShardWriter {
    writer: BufWriter<File>,
    cursor: u64,
    header: ShardHeader,
}
impl ShardWriter {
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
        let mut hdr_preamble = [0u8; PREAMBLE_BYTES];
        hdr_preamble[0..4].copy_from_slice(DUBU_MAGIC);
        hdr_preamble[PREAMBLE_VERSION_OFFSET..PREAMBLE_VERSION_OFFSET + 4]
            .copy_from_slice(&DUBU_FORMAT_VERSION.to_le_bytes());
        writer.write_all(&hdr_preamble).map_err(cache_err)?;
        Ok(Self {
            writer,
            cursor: PREAMBLE_BYTES as u64,
            header: ShardHeader {
                format_version: DUBU_FORMAT_VERSION,
                min_reader_version: DUBU_FORMAT_VERSION,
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

    pub fn header_mut(&mut self) -> &mut ShardHeader {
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
    /// and `.dubu` `StorageTier` metadata.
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
            recorded_planes.push(ShardPlane {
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
        self.header.tensors.push(ShardTensorEntry {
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
        planes: &[ShardStreamingPlane<'_>],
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
            recorded_planes.push(ShardPlane {
                plane_name: p.plane_name.to_owned(),
                offset,
                byte_len: p.byte_len,
                align_bytes: SHARD_ALIGN,
            });
        }
        self.header.tensors.push(ShardTensorEntry {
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

    /// Append one tensor by streaming bytes generated by `write_fn` through a byte-counting writer.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tensor_streaming_fn<F>(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        padded_rows: usize,
        shard_axis: Option<u8>,
        plane_name: &str,
        mut write_fn: F,
    ) -> Result<()>
    where
        F: FnMut(&mut dyn Write) -> Result<()>,
    {
        struct CountingWriter<'a> {
            inner: &'a mut dyn Write,
            written: u64,
        }
        impl Write for CountingWriter<'_> {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let n = self.inner.write(buf)?;
                self.written = self.written.saturating_add(n as u64);
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.inner.flush()
            }
        }

        self.pad_to_align(SHARD_ALIGN)?;
        let offset = self.cursor;
        let written = {
            let mut cw = CountingWriter {
                inner: &mut self.writer,
                written: 0,
            };
            write_fn(&mut cw)?;
            cw.written
        };
        self.cursor += written;
        self.header.tensors.push(ShardTensorEntry {
            name: name.into(),
            dtype,
            shape,
            padded_rows,
            shard_axis,
            storage_tier: StorageTier::UmaPinned,
            ssd_tierable: false,
            expert_cluster_bytes: 0,
            planes: vec![ShardPlane {
                plane_name: plane_name.to_owned(),
                offset,
                byte_len: written,
                align_bytes: SHARD_ALIGN,
            }],
        });
        Ok(())
    }

    /// Flush payloads, append JSON header, and patch preamble pointers (`8..24`) and SHA-256 (`24..56`).
    pub fn finish(mut self) -> Result<ShardHeader> {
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
        let header_sha256 = Sha256::digest(&json);
        debug_assert_eq!(
            header_sha256.len(),
            PREAMBLE_HEADER_SHA256_END - PREAMBLE_HEADER_SHA256_START
        );
        self.writer.write_all(&json).map_err(cache_err)?;
        self.writer.flush().map_err(cache_err)?;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| cache_err(e.into_error()))?;
        file.seek(SeekFrom::Start(PREAMBLE_HEADER_OFF as u64))
            .map_err(cache_err)?;
        file.write_all(&header_offset.to_le_bytes())
            .map_err(cache_err)?;
        file.write_all(&header_len.to_le_bytes())
            .map_err(cache_err)?;
        file.seek(SeekFrom::Start(PREAMBLE_HEADER_SHA256_START as u64))
            .map_err(cache_err)?;
        file.write_all(header_sha256.as_slice())
            .map_err(cache_err)?;
        file.flush().map_err(cache_err)?;
        Ok(self.header)
    }
}
