use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::core::align_up;
use memmap2::Mmap;

use crate::gguf::types::{GgmlType, GgufError, GgufMetadata, GgufTensorInfo, GgufValue, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_ARRAY_DEPTH: usize = 16;
const MAX_GGUF_DIMS: usize = 8;
const MAX_SHARD_DISCOVERY: usize = 1024;

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            GgufError::InvalidFormat(format!(
                "offset overflow at {} (need {n} bytes, len {})",
                self.pos,
                self.buf.len()
            ))
        })?;
        if end > self.buf.len() {
            return Err(GgufError::InvalidFormat(format!(
                "unexpected EOF at offset {} (need {n} bytes, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let b = self.read_bytes(N)?;
        Ok(b.try_into().expect("slice length matches const generic N"))
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(i8::from_le_bytes(self.read_array()?))
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array()?))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_array()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            GgufError::InvalidFormat(format!("string length {len_u64} overflows usize"))
        })?;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, ty: u32, depth: usize) -> Result<GgufValue> {
        if depth > MAX_ARRAY_DEPTH {
            return Err(GgufError::InvalidFormat(format!(
                "gguf nested array depth exceeds {MAX_ARRAY_DEPTH}"
            )));
        }
        match ty {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_ty = self.read_u32()?;
                let count_u64 = self.read_u64()?;
                let count = usize::try_from(count_u64).map_err(|_| {
                    GgufError::InvalidFormat(format!("array count {count_u64} overflows usize"))
                })?;
                if count > self.remaining() {
                    return Err(GgufError::InvalidFormat(format!(
                        "array count {count} exceeds remaining {} bytes",
                        self.remaining()
                    )));
                }
                let mut arr = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    arr.push(self.read_value(elem_ty, depth + 1)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(GgufError::Unsupported(format!(
                "gguf metadata value type {other}"
            ))),
        }
    }
}

struct MappedShard {
    path: PathBuf,
    file_len: u64,
    mmap: Arc<Mmap>,
    data_offset: usize,
}

/// File-backed byte region descriptor for positional/direct SSD reads of a GGUF tensor.
#[derive(Debug, Clone)]
pub struct FileTensorRegion {
    pub path: PathBuf,
    pub offset: u64,
    pub byte_len: u64,
    pub file_len: u64,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

/// Owned zero-copy view into a memory-mapped GGUF tensor payload (used for host-resident lazy PLE tables).
#[derive(Clone)]
pub struct MappedTensorView {
    mmap: Arc<Mmap>,
    start: usize,
    byte_len: usize,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl MappedTensorView {
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.start..self.start + self.byte_len]
    }

    pub fn advise_random(&self) {
        #[cfg(unix)]
        {
            const PAGE: usize = 4096;
            let aligned_start = self.start & !(PAGE - 1);
            let end = self
                .start
                .saturating_add(self.byte_len)
                .min(self.mmap.len());
            let aligned_len = end.saturating_sub(aligned_start);
            if aligned_len > 0 {
                let _ = self
                    .mmap
                    .advise_range(memmap2::Advice::Random, aligned_start, aligned_len);
            }
        }
    }
}

/// Zero-copy memory-mapped GGUF reader supporting single and multi-shard GGUF files.
pub struct GgufFile {
    shards: Vec<MappedShard>,
    pub metadata: GgufMetadata,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    pub path: PathBuf,
}

impl GgufFile {
    /// Open a GGUF file (automatically discovering `-00002-of-0000N.gguf` shards if present).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let first_path = path.as_ref().to_path_buf();
        let shard_paths = discover_shards(&first_path);
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut combined_kv = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut version = 3u32;
        let mut alignment = 32usize;

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path)?;
            let file_len = file.metadata()?.len();
            // Safety: model files are read-only while mapped for inference.
            let mmap = Arc::new(unsafe { Mmap::map(&file)? });
            #[cfg(all(unix, not(target_os = "macos")))]
            let _ = mmap.advise(memmap2::Advice::Sequential);
            let (shard_meta, shard_tensors, data_offset) = parse_shard(&mmap, shard_idx)?;
            if shard_idx == 0 {
                version = shard_meta.version;
                alignment = shard_meta.alignment;
                combined_kv = shard_meta.kv;
            }
            for t in shard_tensors {
                tensors.insert(t.name.clone(), t);
            }
            shards.push(MappedShard {
                path: shard_path.clone(),
                file_len,
                mmap,
                data_offset,
            });
        }

        Ok(Self {
            shards,
            metadata: GgufMetadata {
                version,
                alignment,
                kv: combined_kv,
            },
            tensors,
            path: first_path,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::Missing(format!("tensor {name}")))
    }

    /// Zero-copy slice into the memory-mapped GGUF tensor payload.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let shard = self
            .shards
            .get(info.shard_index)
            .ok_or_else(|| GgufError::InvalidFormat("bad shard index".into()))?;
        let start = shard
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} offset overflow")))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} end overflow")))?;
        if end > shard.mmap.len() {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} [{start}..{end}] exceeds shard length {}",
                shard.mmap.len()
            )));
        }
        Ok(&shard.mmap[start..end])
    }

    /// Hint the OS page cache to drop clean interior pages of a finished tensor.
    pub fn advise_dontneed_tensor(&self, name: &str) {
        #[cfg(unix)]
        if let Ok(info) = self.tensor_info(name)
            && let Some(shard) = self.shards.get(info.shard_index)
            && let Some(start) = shard.data_offset.checked_add(info.offset)
            && let Some(end) = start.checked_add(info.byte_len)
        {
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
            let end = end.min(shard.mmap.len());
            let aligned_start = start.next_multiple_of(page);
            let aligned_end = end & !(page - 1);
            if aligned_end > aligned_start {
                // SAFETY: File-backed read-only mmap; DontNeed only discards clean interior pages
                // after GPU upload completes, leaving surrounding tensor boundary pages untouched.
                let _ = unsafe {
                    shard.mmap.unchecked_advise_range(
                        memmap2::UncheckedAdvice::DontNeed,
                        aligned_start,
                        aligned_end - aligned_start,
                    )
                };
            }
        }
        #[cfg(not(unix))]
        let _ = name;
    }

    /// Return an owned, zero-copy `MappedTensorView` for lazy host-resident row lookups (e.g., large PLE tables).
    pub fn mapped_tensor_view(&self, name: &str) -> Result<MappedTensorView> {
        let info = self.tensor_info(name)?;
        let (rows, cols) = info.matrix_shape()?;
        let shard = self
            .shards
            .get(info.shard_index)
            .ok_or_else(|| GgufError::InvalidFormat("bad shard index".into()))?;
        let start = shard
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} offset overflow")))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} end overflow")))?;
        if end > shard.mmap.len() {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} [{start}..{end}] exceeds shard length {}",
                shard.mmap.len()
            )));
        }
        Ok(MappedTensorView {
            mmap: Arc::clone(&shard.mmap),
            start,
            byte_len: info.byte_len,
            ggml_type: info.ggml_type,
            rows,
            cols,
        })
    }

    /// Return file path and exact byte offset/length for positional/direct SSD reads of a 2D tensor.
    pub fn file_tensor_region(&self, name: &str) -> Result<FileTensorRegion> {
        let info = self.tensor_info(name)?;
        let (rows, cols) = info.matrix_shape()?;
        let shard = self
            .shards
            .get(info.shard_index)
            .ok_or_else(|| GgufError::InvalidFormat("bad shard index".into()))?;
        let start = shard
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} offset overflow")))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {name} end overflow")))?;
        if end > shard.mmap.len() {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} [{start}..{end}] exceeds shard length {}",
                shard.mmap.len()
            )));
        }
        Ok(FileTensorRegion {
            path: shard.path.clone(),
            offset: start as u64,
            byte_len: info.byte_len as u64,
            file_len: shard.file_len,
            ggml_type: info.ggml_type,
            rows,
            cols,
        })
    }

    /// Zero-copy 2D `[rows, cols]` slice inside a packed 3D tensor `[cols, rows, slices]`.
    pub fn tensor_3d_slice_bytes(&self, name: &str, slice_idx: usize) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let (slices, _rows, _cols) = info.shape_3d()?;
        if slice_idx >= slices {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} slice {slice_idx} out of range (slices={slices})"
            )));
        }
        let slice_bytes = info.slice_byte_size()?;
        let raw = self.tensor_bytes(name)?;
        let start = slice_idx
            .checked_mul(slice_bytes)
            .ok_or_else(|| GgufError::InvalidFormat("tensor 3d slice offset overflow".into()))?;
        let end = start
            .checked_add(slice_bytes)
            .ok_or_else(|| GgufError::InvalidFormat("tensor 3d slice end overflow".into()))?;
        if end > raw.len() {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} slice {slice_idx} exceeds tensor payload"
            )));
        }
        Ok(&raw[start..end])
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors
            .values()
            .fold(0usize, |acc, t| acc.saturating_add(t.byte_len))
    }
}

fn discover_shards(first: &Path) -> Vec<PathBuf> {
    let Some(name) = first.file_name().and_then(|s| s.to_str()) else {
        return vec![first.to_path_buf()];
    };
    if let Some(pos) = name.find("-00001-of-")
        && let Some(suffix) = name.get(pos + 10..)
        && let Some(count_str) = suffix.strip_suffix(".gguf")
        && let Ok(total) = count_str.parse::<usize>()
        && total > 1
        && total <= MAX_SHARD_DISCOVERY
    {
        let prefix = &name[..pos];
        let parent = first.parent().unwrap_or_else(|| Path::new("."));
        let mut out = Vec::with_capacity(total.min(64));
        for i in 1..=total {
            let candidate = parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
            if candidate.exists() {
                out.push(candidate);
            } else {
                return vec![first.to_path_buf()];
            }
        }
        return out;
    }
    vec![first.to_path_buf()]
}

fn parse_shard(buf: &[u8], shard_idx: usize) -> Result<(GgufMetadata, Vec<GgufTensorInfo>, usize)> {
    let mut c = Cursor::new(buf);
    let magic = c.read_bytes(4)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidFormat("missing GGUF magic".into()));
    }
    let version = c.read_u32()?;
    if version != 3 {
        return Err(GgufError::Unsupported(format!(
            "GGUF version {version} (only v3 is supported)"
        )));
    }
    let tensor_count_u64 = c.read_u64()?;
    let kv_count_u64 = c.read_u64()?;
    let tensor_count = usize::try_from(tensor_count_u64).map_err(|_| {
        GgufError::InvalidFormat(format!("tensor_count {tensor_count_u64} overflows usize"))
    })?;
    let kv_count = usize::try_from(kv_count_u64).map_err(|_| {
        GgufError::InvalidFormat(format!("kv_count {kv_count_u64} overflows usize"))
    })?;
    if kv_count > c.remaining() {
        return Err(GgufError::InvalidFormat(format!(
            "kv_count {kv_count} exceeds remaining {} bytes",
            c.remaining()
        )));
    }

    let mut kv = BTreeMap::new();
    for _ in 0..kv_count {
        let key = c.read_string()?;
        let vtype = c.read_u32()?;
        let val = c.read_value(vtype, 0)?;
        kv.insert(key, val);
    }

    let alignment = kv
        .get("general.alignment")
        .and_then(GgufValue::as_u32)
        .unwrap_or(32) as usize;
    if !alignment.is_power_of_two() || alignment == 0 {
        return Err(GgufError::InvalidFormat(format!(
            "non-power-of-two general.alignment {alignment}"
        )));
    }

    // Each tensor descriptor requires at least 20 bytes (name len + n_dims + ggml_type + offset).
    if tensor_count > c.remaining() / 16 {
        return Err(GgufError::InvalidFormat(format!(
            "tensor_count {tensor_count} exceeds remaining {} bytes",
            c.remaining()
        )));
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = c.read_string()?;
        let n_dims = c.read_u32()? as usize;
        if n_dims > MAX_GGUF_DIMS {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} n_dims {n_dims} exceeds {MAX_GGUF_DIMS}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d_u64 = c.read_u64()?;
            let d = usize::try_from(d_u64).map_err(|_| {
                GgufError::InvalidFormat(format!("tensor {name} dim {d_u64} overflows usize"))
            })?;
            dims.push(d);
        }
        // GGML writers may pad 1D/2D tensors with trailing singleton dimensions (e.g. [K, M, 1, 1]).
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        let ggml_type = GgmlType::from_u32(c.read_u32()?)?;
        let offset_u64 = c.read_u64()?;
        let offset = usize::try_from(offset_u64).map_err(|_| {
            GgufError::InvalidFormat(format!("tensor {name} offset {offset_u64} overflows usize"))
        })?;
        let dtype = ggml_type.to_dtype()?;
        let n_elems: usize = if dims.is_empty() {
            1
        } else {
            dims.iter()
                .try_fold(1usize, |acc, &d| {
                    if d == 0 {
                        return None;
                    }
                    acc.checked_mul(d)
                })
                .ok_or_else(|| {
                    GgufError::InvalidFormat(format!(
                        "tensor {name} dims {dims:?} invalid or overflow"
                    ))
                })?
        };
        let bs = dtype.block_size();
        if !n_elems.is_multiple_of(bs) {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {name} elements {n_elems} not divisible by block size {bs}"
            )));
        }
        let byte_len = (n_elems / bs)
            .checked_mul(dtype.block_bytes())
            .ok_or_else(|| {
                GgufError::InvalidFormat(format!("tensor {name} byte_len overflows usize"))
            })?;
        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            shard_index: shard_idx,
            byte_len,
        });
    }

    let data_offset = if tensor_count == 0 {
        c.pos
    } else {
        align_up(c.pos, alignment)
    };
    if data_offset > buf.len() {
        return Err(GgufError::InvalidFormat(format!(
            "gguf data_offset {data_offset} exceeds file length {}",
            buf.len()
        )));
    }
    Ok((
        GgufMetadata {
            version,
            alignment,
            kv,
        },
        tensors,
        data_offset,
    ))
}
