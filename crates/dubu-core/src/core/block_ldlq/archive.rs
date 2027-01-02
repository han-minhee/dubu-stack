use super::*;

/// Magic bytes for binary Hessian archive sidecars (`.dubu-hes`).
pub const HESSIAN_ARCHIVE_MAGIC: &[u8; 8] = b"DUBUHES1";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveEntry {
    name: String,
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    offset: u64,
    len: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveHeader {
    version: u32,
    entries: Vec<HessianArchiveEntry>,
}

/// Compact deterministic binary archive (`DUBUHES1`) holding symmetric activation Hessians
/// (`f32` upper-triangular packed payloads) indexed by tensor name.
#[derive(Debug, Clone, Default)]
pub struct HessianArchive {
    entries: std::collections::BTreeMap<String, StoredHessian>,
}

#[derive(Debug, Clone)]
struct StoredHessian {
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    upper_f32: Vec<f32>,
}

impl HessianArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert(
        &mut self,
        name: impl Into<String>,
        h: &HessianMatrix,
        is_rotated: bool,
    ) -> Result<()> {
        let c = h.cols;
        if c == 0 || h.data.len() != c * c {
            return Err(CoreError::ShapeMismatch(format!(
                "HessianArchive insert shape mismatch: cols={c}, len={}",
                h.data.len()
            )));
        }
        let tri_len = c * (c + 1) / 2;
        let mut upper = Vec::with_capacity(tri_len);
        for i in 0..c {
            for j in i..c {
                let avg = 0.5 * (h.data[i * c + j] + h.data[j * c + i]);
                upper.push(avg as f32);
            }
        }
        self.entries.insert(
            name.into(),
            StoredHessian {
                cols: c,
                token_count: h.token_count,
                is_rotated,
                upper_f32: upper,
            },
        );
        Ok(())
    }

    pub fn write_to<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("create Hessian archive: {e}")))?;
        // Reserve 16-byte preamble: magic (8B) + header_offset (8B).
        file.write_all(HESSIAN_ARCHIVE_MAGIC)
            .map_err(|e| CoreError::CacheError(format!("write Hessian magic: {e}")))?;
        file.write_all(&0u64.to_le_bytes()).map_err(|e| {
            CoreError::CacheError(format!("write Hessian header offset placeholder: {e}"))
        })?;

        let mut offset = 16u64;
        let mut index = Vec::with_capacity(self.entries.len());
        for (name, stored) in &self.entries {
            let bytes = bytemuck::cast_slice::<f32, u8>(&stored.upper_f32);
            file.write_all(bytes)
                .map_err(|e| CoreError::CacheError(format!("write Hessian payload {name}: {e}")))?;
            index.push(HessianArchiveEntry {
                name: name.clone(),
                cols: stored.cols,
                token_count: stored.token_count,
                is_rotated: stored.is_rotated,
                offset,
                len: bytes.len() as u64,
            });
            offset += bytes.len() as u64;
        }
        let header = HessianArchiveHeader {
            version: 1,
            entries: index,
        };
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| CoreError::CacheError(format!("serialize Hessian header: {e}")))?;
        file.write_all(&header_json)
            .map_err(|e| CoreError::CacheError(format!("write Hessian header: {e}")))?;
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(8))
            .map_err(|e| CoreError::CacheError(format!("seek Hessian offset: {e}")))?;
        file.write_all(&offset.to_le_bytes())
            .map_err(|e| CoreError::CacheError(format!("patch Hessian offset: {e}")))?;
        file.flush()
            .map_err(|e| CoreError::CacheError(format!("flush Hessian archive: {e}")))?;
        Ok(())
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("read Hessian archive: {e}")))?;
        if bytes.len() < 16 || &bytes[0..8] != HESSIAN_ARCHIVE_MAGIC {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: bad DUBUHES1 magic".into(),
            ));
        }
        let header_off_bytes: [u8; 8] = bytes
            .get(8..16)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                CoreError::CacheError("invalid Hessian archive: truncated header offset".into())
            })?;
        let header_off = usize::try_from(u64::from_le_bytes(header_off_bytes)).map_err(|_| {
            CoreError::CacheError("invalid Hessian archive: header offset overflow".into())
        })?;
        if header_off < 16 || header_off > bytes.len() {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: header offset out of range".into(),
            ));
        }
        let header: HessianArchiveHeader = serde_json::from_slice(&bytes[header_off..])
            .map_err(|e| CoreError::CacheError(format!("parse Hessian header: {e}")))?;
        if header.version != 1 {
            return Err(CoreError::CacheError(format!(
                "unsupported Hessian archive version {}",
                header.version
            )));
        }
        let mut entries = std::collections::BTreeMap::new();
        for meta in header.entries {
            let tri_len = meta
                .cols
                .checked_mul(meta.cols.saturating_add(1))
                .map(|v| v / 2)
                .ok_or_else(|| CoreError::CacheError("Hessian entry size overflow".into()))?;
            let expected_bytes = tri_len
                .checked_mul(4)
                .ok_or_else(|| CoreError::CacheError("Hessian entry byte overflow".into()))?;
            let start = meta.offset as usize;
            let end = start
                .checked_add(meta.len as usize)
                .ok_or_else(|| CoreError::CacheError("Hessian payload range overflow".into()))?;
            if meta.len as usize != expected_bytes || end > header_off {
                return Err(CoreError::CacheError(format!(
                    "corrupt Hessian entry {} (len={}, expected={}, end={}, header_off={header_off})",
                    meta.name, meta.len, expected_bytes, end
                )));
            }
            let mut upper = vec![0.0f32; tri_len];
            for (dst, chunk) in upper.iter_mut().zip(bytes[start..end].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            entries.insert(
                meta.name,
                StoredHessian {
                    cols: meta.cols,
                    token_count: meta.token_count,
                    is_rotated: meta.is_rotated,
                    upper_f32: upper,
                },
            );
        }
        Ok(Self { entries })
    }

    pub fn get_rotated(&self, name: &str, cols: usize) -> Result<Option<HessianMatrix>> {
        let Some(stored) = self.entries.get(name) else {
            return Ok(None);
        };
        if stored.cols != cols {
            return Err(CoreError::ShapeMismatch(format!(
                "Hessian {name} cols {} != requested {cols}",
                stored.cols
            )));
        }
        let mut h = HessianMatrix::zeros(cols);
        h.token_count = stored.token_count;
        let mut idx = 0usize;
        for i in 0..cols {
            for j in i..cols {
                let v = stored.upper_f32[idx] as f64;
                h.data[i * cols + j] = v;
                h.data[j * cols + i] = v;
                idx += 1;
            }
        }
        if stored.is_rotated {
            Ok(Some(h))
        } else {
            Ok(Some(h.rotate_fwht32()?))
        }
    }
}
