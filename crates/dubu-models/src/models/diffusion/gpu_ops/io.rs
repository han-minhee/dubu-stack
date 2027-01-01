use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use serde::Deserialize;

use dubu_core::core::DType;
use dubu_core::gguf::{GgmlType, GgufFile};

/// Read a 1D F32/F16/BF16 tensor from a [`GgufFile`] into host `Vec<f32>`.
pub fn read_gguf_f32_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf
        .tensor_info(name)
        .map_err(|e| anyhow::anyhow!("gguf tensor '{name}': {e}"))?;
    let raw = gguf
        .tensor_bytes(name)
        .map_err(|e| anyhow::anyhow!("gguf bytes '{name}': {e}"))?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 4].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 2].as_chunks::<2>().0) {
                *dst = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (dst, c) in out.iter_mut().zip(raw[..n * 2].as_chunks::<2>().0) {
                *dst = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => bail!("gguf 1D tensor '{name}' has unsupported dtype {other:?}"),
    }
    Ok(out)
}

/// Dequantize a 2D GGUF tensor into host `Vec<f32>` (`[rows, cols]`).
pub fn dequant_gguf_matrix_f32(
    ggml_type: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let dt: DType = ggml_type
        .to_dtype()
        .map_err(|e| anyhow::anyhow!("gguf dtype {ggml_type:?}: {e}"))?;
    let rb = dt
        .row_bytes(cols)
        .map_err(|e| anyhow::anyhow!("row_bytes({dt:?}, {cols}): {e}"))?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dubu_core::core::dequantize_row(
            dt,
            &raw[r * rb..(r + 1) * rb],
            &mut out[r * cols..(r + 1) * cols],
        )
        .map_err(|e| anyhow::anyhow!("dequant row {r}: {e}"))?;
    }
    Ok(out)
}

/// Metadata entry parsed from a safetensors JSON header.
#[derive(Debug, Clone, Deserialize)]
pub struct StTensorMeta {
    pub dtype: String,
    #[serde(default)]
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Read only the JSON header of a safetensors file (zero weight data read).
pub fn read_safetensors_header(path: &Path) -> Result<(u64, BTreeMap<String, StTensorMeta>)> {
    read_safetensors_header_with_limit(path, 128 * 1024 * 1024)
}

/// Read only the JSON header of a safetensors file enforcing a caller-specified byte cap.
pub fn read_safetensors_header_with_limit(
    path: &Path,
    max_header_bytes: u64,
) -> Result<(u64, BTreeMap<String, StTensorMeta>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len <= max_header_bytes,
        "safetensors header exceeds {} MiB",
        max_header_bytes / (1024 * 1024)
    );
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let mut tensors = BTreeMap::new();
    for (k, v) in raw {
        if k == "__metadata__" {
            continue;
        }
        let meta: StTensorMeta =
            serde_json::from_value(v).with_context(|| format!("parse safetensors entry '{k}'"))?;
        tensors.insert(k, meta);
    }
    let data_base = 8u64
        .checked_add(header_len)
        .context("safetensors header offset overflow")?;
    Ok((data_base, tensors))
}

/// Read the raw payload bytes of a safetensors tensor with EOF and overflow checks.
pub fn read_st_raw_bytes(file: &mut File, data_base: u64, meta: &StTensorMeta) -> Result<Vec<u8>> {
    let [start, end] = meta.data_offsets;
    ensure!(end >= start, "invalid safetensors data_offsets");
    let byte_len = end - start;
    let abs_start = data_base
        .checked_add(u64::try_from(start).context("safetensors start offset overflow")?)
        .context("safetensors offset overflow")?;
    let file_len = file.metadata()?.len();
    let byte_len_u64 = u64::try_from(byte_len).context("safetensors tensor length overflow")?;
    let abs_end = abs_start
        .checked_add(byte_len_u64)
        .context("safetensors end offset overflow")?;
    ensure!(
        abs_end <= file_len,
        "safetensors tensor range [{abs_start}, {abs_end}) exceeds file length {file_len}"
    );
    file.seek(SeekFrom::Start(abs_start))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// Decode raw safetensors payload bytes (`F32`/`F16`/`BF16`) into `Vec<f32>`.
pub fn decode_st_bytes_to_f32(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            ensure!(raw.len().is_multiple_of(4), "F32 len mismatch for {name}");
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        "F16" => {
            ensure!(raw.len().is_multiple_of(2), "F16 len mismatch for {name}");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect())
        }
        "BF16" => {
            ensure!(raw.len().is_multiple_of(2), "BF16 len mismatch for {name}");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect())
        }
        other => bail!("unsupported safetensors dtype '{other}' for '{name}'"),
    }
}

/// Read a safetensors tensor (`F32`/`F16`/`BF16`) into host `Vec<f32>`.
pub fn read_st_f32(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    name: &str,
) -> Result<Vec<f32>> {
    let meta = tensors
        .get(name)
        .with_context(|| format!("missing safetensors tensor '{name}'"))?;
    let raw = read_st_raw_bytes(file, data_base, meta)
        .with_context(|| format!("read safetensors tensor '{name}'"))?;
    decode_st_bytes_to_f32(&meta.dtype, &raw, name)
}

/// Read an optional safetensors tensor: returns `Ok(None)` only when absent, propagating errors.
pub fn read_opt_st_f32(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    name: &str,
) -> Result<Option<Vec<f32>>> {
    if !tensors.contains_key(name) {
        return Ok(None);
    }
    read_st_f32(file, data_base, tensors, name).map(Some)
}
