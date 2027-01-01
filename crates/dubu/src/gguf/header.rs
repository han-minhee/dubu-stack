use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::gguf::types::{GgufError, Result};

const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TENSOR_COUNT: u64 = 200_000;
const MAX_FIELD_COUNT: u64 = 100_000;
const MAX_STRING_BYTES: u64 = 1024 * 1024;
const MAX_SKIPPED_ARRAY_ITEMS: u64 = 4_000_000;
const MAX_RETAINED_ARRAY_ITEMS: u64 = 32_768;
const MAX_ALIGNMENT: u64 = 16_384;

/// Returns `(block_width, block_bytes)` for a raw GGML tensor type code (`0..=43`).
///
/// This covers storage codes that are not yet mapped to `crate::core::DType` so header
/// validation and KV geometry checks can inspect any valid GGUF v3 file.
pub fn ggml_block_geometry(kind: u32) -> Option<(u128, u128)> {
    Some(match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 | 43 => (1, 1),
        25 => (1, 2),
        26 | 27 => (1, 4),
        28 => (1, 8),
        29 => (256, 56),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        _ => return None,
    })
}

/// Computes the byte size of one row of `columns` elements stored in raw GGML type `kind`.
pub fn ggml_row_bytes(columns: u128, kind: u32) -> Result<u128> {
    let (width, bytes) = ggml_block_geometry(kind)
        .ok_or_else(|| GgufError::Unsupported(format!("unsupported GGML tensor type {kind}")))?;
    if !columns.is_multiple_of(width) {
        return Err(GgufError::InvalidFormat(format!(
            "invalid GGML block geometry: columns={columns} not divisible by block width {width} for type {kind}"
        )));
    }
    (columns / width)
        .checked_mul(bytes)
        .ok_or_else(|| GgufError::InvalidFormat("GGML row size overflow".into()))
}

/// Lightweight metadata value decoded from a GGUF header without mapping tensor payloads.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufHeaderValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufHeaderValue>),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Placeholder recorded for intentionally skipped large metadata fields.
    Skipped,
}

impl GgufHeaderValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufHeaderValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

/// Validated tensor directory entry from a GGUF v3 header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHeaderTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Exact byte length computed from `dims` and `ggml_block_geometry(ggml_type)`.
    pub byte_len: u64,
}

/// Validated GGUF v3 header parsed with buffered reads (never maps tensor payloads).
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
    pub fields: BTreeMap<String, GgufHeaderValue>,
    pub tensors: BTreeMap<String, GgufHeaderTensor>,
}

impl GgufHeader {
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.fields.get(key).and_then(GgufHeaderValue::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.fields.get(key).and_then(GgufHeaderValue::as_str)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.fields.get(key).and_then(GgufHeaderValue::as_bool)
    }
}

struct HeaderCursor {
    file: BufReader<File>,
    remaining: u64,
    offset: u64,
}

impl HeaderCursor {
    fn advance(&mut self, count: u64) -> Result<()> {
        if count > self.remaining {
            return Err(GgufError::InvalidFormat(
                "GGUF header exceeds bounds".into(),
            ));
        }
        self.remaining -= count;
        self.offset += count;
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.advance(buf.len() as u64)?;
        self.file.read_exact(buf)?;
        Ok(())
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn skip(&mut self, count: u64) -> Result<()> {
        self.advance(count)?;
        let delta = i64::try_from(count)
            .map_err(|_| GgufError::InvalidFormat("GGUF skip length overflow".into()))?;
        self.file.seek(SeekFrom::Current(delta))?;
        Ok(())
    }

    fn read_string(&mut self, retain: bool) -> Result<String> {
        let len = self.read_u64()?;
        if !retain {
            self.skip(len)?;
            return Ok(String::new());
        }
        if len > MAX_STRING_BYTES {
            return Err(GgufError::InvalidFormat(
                "GGUF string exceeds bounds".into(),
            ));
        }
        let mut data = vec![0u8; len as usize];
        self.read_exact(&mut data)?;
        String::from_utf8(data)
            .map_err(|e| GgufError::InvalidFormat(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_value(&mut self, kind: u32, retain: bool) -> Result<GgufHeaderValue> {
        Ok(match kind {
            0 => GgufHeaderValue::U8(self.read_array::<1>()?[0]),
            1 => GgufHeaderValue::I8(i8::from_le_bytes(self.read_array()?)),
            2 => GgufHeaderValue::U16(u16::from_le_bytes(self.read_array()?)),
            3 => GgufHeaderValue::I16(i16::from_le_bytes(self.read_array()?)),
            4 => GgufHeaderValue::U32(self.read_u32()?),
            5 => GgufHeaderValue::I32(i32::from_le_bytes(self.read_array()?)),
            6 => GgufHeaderValue::F32(f32::from_le_bytes(self.read_array()?)),
            7 => GgufHeaderValue::Bool(self.read_array::<1>()?[0] != 0),
            8 => {
                let s = self.read_string(retain)?;
                if retain {
                    GgufHeaderValue::String(s)
                } else {
                    GgufHeaderValue::Skipped
                }
            }
            9 => {
                let inner = self.read_u32()?;
                let count = self.read_u64()?;
                let width: u64 = match inner {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 => 0,
                    10..=12 => 8,
                    _ => {
                        return Err(GgufError::Unsupported(format!(
                            "unsupported GGUF array element type {inner}"
                        )));
                    }
                };
                if count > MAX_SKIPPED_ARRAY_ITEMS {
                    return Err(GgufError::InvalidFormat(
                        "GGUF array count exceeds bounds".into(),
                    ));
                }
                if !retain {
                    if width == 0 {
                        for _ in 0..count {
                            self.read_string(false)?;
                        }
                    } else {
                        let skip_bytes = count.checked_mul(width).ok_or_else(|| {
                            GgufError::InvalidFormat("GGUF array byte size overflow".into())
                        })?;
                        self.skip(skip_bytes)?;
                    }
                    return Ok(GgufHeaderValue::Skipped);
                }
                if count > MAX_RETAINED_ARRAY_ITEMS {
                    return Err(GgufError::InvalidFormat(
                        "GGUF metadata array too large".into(),
                    ));
                }
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.read_value(inner, true)?);
                }
                GgufHeaderValue::Array(items)
            }
            10 => GgufHeaderValue::U64(self.read_u64()?),
            11 => GgufHeaderValue::I64(i64::from_le_bytes(self.read_array()?)),
            12 => GgufHeaderValue::F64(f64::from_le_bytes(self.read_array()?)),
            _ => {
                return Err(GgufError::Unsupported(format!(
                    "unsupported GGUF metadata type {kind}"
                )));
            }
        })
    }
}

fn default_retain_field(key: &str) -> bool {
    !key.starts_with("tokenizer.")
        && !matches!(
            key,
            "deepseek41.engram.token_map" | "hy_v4_flash.engram.token_map"
        )
}

/// Validates and parses the header of a GGUF v3 file using buffered reads.
///
/// Large tokenizer and engram lookup-table fields are skipped without allocation.
pub fn inspect_gguf_header(path: &Path) -> Result<GgufHeader> {
    inspect_gguf_header_with(path, default_retain_field)
}

/// Validates and parses a GGUF v3 header with a caller-provided field retention predicate.
pub fn inspect_gguf_header_with(
    path: &Path,
    retain_field: impl Fn(&str) -> bool,
) -> Result<GgufHeader> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    inspect_gguf_header_file(file, file_size, retain_field)
}

/// Validates and parses a GGUF v3 header from an already-opened file and known byte size.
pub fn inspect_gguf_header_file(
    file: File,
    file_size: u64,
    retain_field: impl Fn(&str) -> bool,
) -> Result<GgufHeader> {
    let mut cursor = HeaderCursor {
        file: BufReader::new(file),
        remaining: file_size.min(MAX_HEADER_BYTES),
        offset: 0,
    };
    let magic = cursor.read_array::<4>()?;
    let version = cursor.read_u32()?;
    if &magic != b"GGUF" || version != 3 {
        return Err(GgufError::InvalidFormat(
            "expected little-endian GGUF v3".into(),
        ));
    }
    let tensor_count = cursor.read_u64()?;
    let field_count = cursor.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT || field_count > MAX_FIELD_COUNT {
        return Err(GgufError::InvalidFormat(
            "GGUF header counts out of range".into(),
        ));
    }

    let mut fields = BTreeMap::new();
    for _ in 0..field_count {
        let key = cursor.read_string(true)?;
        let kind = cursor.read_u32()?;
        let retain = retain_field(&key);
        if fields.contains_key(&key) {
            return Err(GgufError::InvalidFormat(format!(
                "duplicate GGUF field {key}"
            )));
        }
        let value = cursor.read_value(kind, retain)?;
        fields.insert(key, value);
    }

    let is_split_lead = fields.get("split.no").and_then(GgufHeaderValue::as_u64) == Some(0)
        && fields
            .get("split.count")
            .and_then(GgufHeaderValue::as_u64)
            .is_some_and(|n| n > 1);
    if tensor_count == 0 && !is_split_lead {
        return Err(GgufError::InvalidFormat("GGUF has no tensors".into()));
    }

    let alignment = match fields.get("general.alignment") {
        None => 32,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| GgufError::InvalidFormat("invalid GGUF alignment".into()))?,
    };
    if !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(GgufError::InvalidFormat("invalid GGUF alignment".into()));
    }

    let mut tensors = BTreeMap::new();
    let mut ranges = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = cursor.read_string(true)?;
        let rank = cursor.read_u32()?;
        if !(1..=4).contains(&rank) {
            return Err(GgufError::InvalidFormat("invalid GGUF tensor rank".into()));
        }
        let mut dims = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            dims.push(cursor.read_u64()?);
        }
        let ggml_type = cursor.read_u32()?;
        let offset = cursor.read_u64()?;
        if !offset.is_multiple_of(alignment) || dims.contains(&0) {
            return Err(GgufError::InvalidFormat("invalid tensor geometry".into()));
        }
        let first_row = ggml_row_bytes(u128::from(dims[0]), ggml_type)?;
        let total = dims[1..].iter().try_fold(first_row, |acc, &dim| {
            acc.checked_mul(u128::from(dim))
                .ok_or_else(|| GgufError::InvalidFormat("GGUF tensor size overflow".into()))
        })?;
        let byte_len = u64::try_from(total)
            .map_err(|_| GgufError::InvalidFormat("GGUF tensor size overflow".into()))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| GgufError::InvalidFormat("GGUF tensor range overflow".into()))?;
        if tensors
            .insert(
                name.clone(),
                GgufHeaderTensor {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_len,
                },
            )
            .is_some()
        {
            return Err(GgufError::InvalidFormat("duplicate GGUF tensor".into()));
        }
        ranges.push((offset, end));
    }

    let data_offset = cursor.offset.div_ceil(alignment) * alignment;
    let mut prev_end = 0u64;
    ranges.sort_unstable();
    for (start, stop) in ranges {
        if start < prev_end || data_offset.checked_add(stop).is_none_or(|n| n > file_size) {
            return Err(GgufError::InvalidFormat(
                "overlapping or truncated GGUF tensor payload".into(),
            ));
        }
        prev_end = stop;
    }

    Ok(GgufHeader {
        alignment,
        data_offset,
        file_size,
        fields,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_single_tensor_gguf(
        arch: &str,
        columns: u64,
        ggml_type: u32,
        payload_bytes: usize,
        extra_bytes_delta: isize,
    ) -> Vec<u8> {
        let mut out = Vec::from(*b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, arch);
        push_str(&mut out, "test.weight");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&columns.to_le_bytes());
        out.extend_from_slice(&ggml_type.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let target_len =
            (out.len().next_multiple_of(32) + payload_bytes) as isize + extra_bytes_delta;
        out.resize(target_len.max(0) as usize, 0);
        out
    }

    #[test]
    fn accepts_iq3_s_type_21_with_dtype_mapping() {
        let data = build_single_tensor_gguf("nemochonk", 256, 21, 110, 0);
        let path = std::env::temp_dir().join("dubu_gguf_header_iq3s_test.gguf");
        std::fs::write(&path, data).unwrap();
        let header = inspect_gguf_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let tensor = header.tensors.get("test.weight").unwrap();
        assert_eq!(tensor.ggml_type, 21);
        assert_eq!(tensor.byte_len, 110);
        assert_eq!(ggml_block_geometry(21), Some((256, 110)));
    }

    #[test]
    fn accepts_iq1_s_type_19_without_dtype_mapping() {
        let data = build_single_tensor_gguf("minimax-m3", 256, 19, 50, 0);
        let path = std::env::temp_dir().join("dubu_gguf_header_iq1s_test.gguf");
        std::fs::write(&path, data).unwrap();
        let header = inspect_gguf_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(header.get_str("general.architecture"), Some("minimax-m3"));
        let tensor = header.tensors.get("test.weight").unwrap();
        assert_eq!(tensor.ggml_type, 19);
        assert_eq!(tensor.byte_len, 50);
    }

    #[test]
    fn rejects_truncated_tensor_payload() {
        let data = build_single_tensor_gguf("llama", 256, 19, 50, -1);
        let path = std::env::temp_dir().join("dubu_gguf_header_trunc_test.gguf");
        std::fs::write(&path, data).unwrap();
        let err = inspect_gguf_header(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.to_string().contains("overlapping or truncated"));
    }

    #[test]
    fn rejects_overlapping_tensor_payloads() {
        let mut out = Vec::from(*b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for (name, offset) in [("a.weight", 0u64), ("b.weight", 32u64)] {
            push_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes()); // Q8_0: 34 bytes > 32 stride
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32) + 128, 0);
        let path = std::env::temp_dir().join("dubu_gguf_header_overlap_test.gguf");
        let mut f = File::create(&path).unwrap();
        f.write_all(&out).unwrap();
        drop(f);
        let err = inspect_gguf_header(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.to_string().contains("overlapping or truncated"));
    }

    #[test]
    fn skips_tokenizer_and_engram_arrays() {
        let mut out = Vec::from(*b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut out, "hy_v4_flash.engram.token_map");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&33_000u64.to_le_bytes());
        out.resize(out.len() + 33_000 * 8, 0);
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "hy_v4_flash");
        push_str(&mut out, "test.weight");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.resize(out.len().next_multiple_of(32) + 34, 0);
        let path = std::env::temp_dir().join("dubu_gguf_header_skip_test.gguf");
        std::fs::write(&path, out).unwrap();
        let header = inspect_gguf_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            header.fields.get("hy_v4_flash.engram.token_map"),
            Some(&GgufHeaderValue::Skipped)
        );
        assert_eq!(header.get_str("general.architecture"), Some("hy_v4_flash"));
    }

    #[test]
    fn block_geometry_table_covers_0_through_43() {
        assert_eq!(ggml_block_geometry(0), Some((1, 4)));
        assert_eq!(ggml_block_geometry(19), Some((256, 50)));
        assert_eq!(ggml_block_geometry(39), Some((32, 17)));
        assert_eq!(ggml_block_geometry(43), Some((1, 1)));
        assert_eq!(ggml_block_geometry(44), None);
    }
}
