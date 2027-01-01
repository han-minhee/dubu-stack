use std::collections::BTreeMap;
use std::fs::File;

use anyhow::{Context, Result, ensure};

use crate::models::scratch::WeightMatrix;
use dubu_core::core::repack_q8_0_bytes;
use dubu_kernels::kernels::Device;

use super::super::io::{StTensorMeta, read_st_raw_bytes};
use super::{ComfyQuantMeta, GpuLinearBacking};

pub(super) fn read_comfy_quant_meta(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    prefix: &str,
) -> Result<Option<ComfyQuantMeta>> {
    let key = format!("{prefix}.comfy_quant");
    let Some(meta) = tensors.get(&key) else {
        return Ok(None);
    };
    let raw = read_st_raw_bytes(file, data_base, meta)?;
    let parsed: ComfyQuantMeta = serde_json::from_slice(&raw)
        .with_context(|| format!("parse comfy_quant JSON for '{key}'"))?;
    let _ = &parsed.format;
    Ok(Some(parsed))
}

pub(super) fn upload_fp8_e4m3_packed(
    dev: &Device,
    rows: usize,
    cols: usize,
    fp8_bytes: &[u8],
    scales: &[f32],
) -> Result<GpuLinearBacking> {
    ensure!(
        cols.is_multiple_of(4),
        "Fp8E4M3Packed requires cols % 4 == 0, got {cols}"
    );
    ensure!(
        fp8_bytes.len() == rows * cols,
        "FP8 byte len ({}) != {rows}*{cols}",
        fp8_bytes.len()
    );
    let per_row_scale = scales.len() == rows && rows > 1;
    // Sanitize OCP FP8 E4M3FN NaN encodings (`0x7F` / `0xFF`) to `0x00` once at upload time
    // so GPU decode kernels can use branchless 2-op/byte bit-shift scaling (`sc * 256.0`) with
    // bit-exact parity across all 256 byte values.
    let packed_u32 = if fp8_bytes.iter().any(|&b| (b & 0x7F) == 0x7F) {
        let sanitized: Vec<u8> = fp8_bytes
            .iter()
            .map(|&b| if (b & 0x7F) == 0x7F { 0u8 } else { b })
            .collect();
        dev.create_u32_from_vec_u8(sanitized)
    } else {
        dev.create_u32_from_bytes(fp8_bytes)
    };
    let scales_buf = dev.create_f32(scales);
    Ok(GpuLinearBacking::Fp8E4M3Packed {
        packed_u32,
        scales: scales_buf,
        per_row_scale,
        rows,
        cols,
    })
}

pub(super) fn upload_w8a8_per_row_packed(
    dev: &Device,
    rows: usize,
    cols: usize,
    i8_weights: &[i8],
    row_scales: &[f32],
) -> Result<GpuLinearBacking> {
    ensure!(
        cols.is_multiple_of(4),
        "W8A8PerRowPacked requires cols % 4 == 0, got {cols}"
    );
    ensure!(
        i8_weights.len() == rows * cols,
        "I8 weight len ({}) != {rows}*{cols}",
        i8_weights.len()
    );
    ensure!(
        row_scales.len() == rows,
        "I8 row_scales len ({}) != {rows}",
        row_scales.len()
    );
    let raw_bytes: Vec<u8> = i8_weights.iter().map(|&v| v as u8).collect();
    let packed_u32 = dev.create_u32_from_vec_u8(raw_bytes);
    let scales = dev.create_f32(row_scales);
    Ok(GpuLinearBacking::W8A8PerRowPacked {
        packed_u32,
        scales,
        rows,
        cols,
    })
}

pub(super) fn upload_q8_0_raw(
    dev: &Device,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<WeightMatrix> {
    let rep = repack_q8_0_bytes(raw, rows, cols, true)
        .map_err(|e| anyhow::anyhow!("repack_q8_0_bytes({rows}x{cols}): {e}"))?;
    Ok(WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        rows,
        cols,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}
