use crate::npu::error::{NpuError, Result};
use dubu_core::core::f16_bits_to_f32;

#[derive(Debug, Clone, PartialEq)]
/// Symmetric INT8 weights + `f16` / `f32` per-block-32 scales formatted for Intel NPU Level Zero / OpenVINO.
pub struct IntelPackedW8 {
    pub rows: usize,
    pub cols: usize,
    pub weights_i8: Vec<i8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Symmetric INT4 packed nibbles (2 weights per byte, zero-point 0 / signed `-8..=7` via `0..15` bias)
/// + per-block-32 scales formatted for Intel NPU (`I4` weight compression).
#[derive(Debug, Clone, PartialEq)]
pub struct IntelPackedW4 {
    pub rows: usize,
    pub cols: usize,
    pub nibbles_u8: Vec<u8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Repack DUBU `Q8_0SoA` into contiguous row-major `i8` + block-32 scales for Intel NPU execution.
pub fn pack_q8_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW8> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q8_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if qs_row_stride_u32 < blocks_per_row * 8
        || scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * qs_row_stride_u32
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q8_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut weights_i8 = Vec::with_capacity(rows * cols);
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * qs_row_stride_u32..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));
            for w in 0..8 {
                let bytes = q_row[b * 8 + w].to_le_bytes();
                for byte in bytes {
                    weights_i8.push(byte as i8);
                }
            }
        }
    }

    Ok(IntelPackedW8 {
        rows,
        cols,
        weights_i8,
        block_scales_f16,
        block_scales_f32,
    })
}

/// Repack DUBU `Q4_0SoA` split-half nibbles into sequential `(2k, 2k+1)` packed INT4 bytes + block-32
/// scales for Intel NPU (`NPU_COMPILER_TYPE=DRIVER` / OpenVINO `SYM_INT4` group-32).
pub fn pack_q4_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW4> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q4_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * blocks_per_row * 4
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q4_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut nibbles_u8 = vec![0u8; rows * (cols / 2)];
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * blocks_per_row * 4..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        let dst_row = &mut nibbles_u8[r * (cols / 2)..(r + 1) * (cols / 2)];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));

            let mut vals = [0u8; 32];
            for w in 0..4 {
                let bytes = q_row[b * 4 + w].to_le_bytes();
                for (j, byte) in bytes.into_iter().enumerate() {
                    let idx = w * 4 + j;
                    vals[idx] = byte & 0x0F;
                    vals[idx + 16] = byte >> 4;
                }
            }
            let dst_blk = &mut dst_row[b * 16..(b + 1) * 16];
            for k in 0..16 {
                dst_blk[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }
        }
    }

    Ok(IntelPackedW4 {
        rows,
        cols,
        nibbles_u8,
        block_scales_f16,
        block_scales_f32,
    })
}

#[allow(dead_code)]
pub fn quant_graphs_enabled_from_val(val: Option<&str>) -> bool {
    val != Some("0")
}

#[allow(dead_code)]
pub fn quant_graphs_enabled() -> bool {
    quant_graphs_enabled_from_val(std::env::var("DUBU_NPU_QUANT_GRAPHS").ok().as_deref())
}

/// Unpack offset-8 sequential 4-bit weights `[rows, k_blocks, block_bytes]` and scales `[rows, k_blocks]`
/// into transposed `W4A16` OpenVINO `DequantizeLinear(axis=0)` inputs `W_q: i8 [cols, rows]` and
/// `W_scale: f16 [k_blocks, rows]`.
#[allow(dead_code)]
pub fn unpack_q4_to_w4a16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<(Vec<i8>, Vec<u16>)> {
    let bs = block_size.max(16);
    let k_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(k_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(k_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q4_packed.len(),
            w_scales_f16.len()
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_kn = vec![0u16; k_blocks * rows];
    for r in 0..rows {
        for blk in 0..k_blocks {
            w_scale_kn[blk * rows + r] = w_scales_f16[r * k_blocks + blk];
            let k_start = blk * bs;
            let k_end = (k_start + bs).min(cols);
            for (within, c) in (k_start..k_end).enumerate() {
                let byte = w_q4_packed[(r * k_blocks + blk) * block_bytes + (within / 2)];
                let nib = if (within & 1) == 0 {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                w_q_kn[c * rows + r] = (nib as i32 - 8) as i8;
            }
        }
    }
    Ok((w_q_kn, w_scale_kn))
}

#[allow(dead_code)]
pub fn dequant_q4_packed_to_f16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<Vec<u16>> {
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let w_kn = crate::npu::backend::dequant_q4_packed_to_f16_kn_tiled(
        w_q4_packed,
        w_scales_f16,
        cols,
        rows,
        bs,
    );
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn dequant_q8_to_f16_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<Vec<u16>> {
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let w_kn = crate::npu::backend::dequant_q8_to_f16_kn_tiled(w_q8, w_scales_f16, cols, rows, bs);
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn pack_w8_weights_per_channel_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<(Vec<i8>, Vec<u16>)> {
    use dubu_core::core::f32_to_f16_bits;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_n = vec![0u16; rows];
    if n_blocks == 1 {
        for r in 0..rows {
            w_scale_n[r] = w_scales_f16[r];
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            for c in 0..cols {
                w_q_kn[c * rows + r] = src_row[c];
            }
        }
    } else {
        // Requantize block-scaled rows into per-output-channel INT8 for `DequantizeLinear(axis=1)`.
        for r in 0..rows {
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            let s_row = &w_scales_f16[r * n_blocks..(r + 1) * n_blocks];
            let mut max_abs = 0.0f32;
            for (c, &q) in src_row.iter().enumerate() {
                let d = f16_bits_to_f32(s_row[c / bs]);
                max_abs = max_abs.max((d * (q as f32)).abs());
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
                let inv = 1.0 / f16_bits_to_f32(s_bits);
                w_scale_n[r] = s_bits;
                for (c, &q) in src_row.iter().enumerate() {
                    let v = f16_bits_to_f32(s_row[c / bs]) * (q as f32);
                    w_q_kn[c * rows + r] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    Ok((w_q_kn, w_scale_n))
}

#[allow(dead_code)]
pub fn quantize_activations_per_row_i8(
    x_f32: &[f32],
    m: usize,
    bucket_m: usize,
    k: usize,
) -> (Vec<i8>, Vec<u16>) {
    use dubu_core::core::f32_to_f16_bits;

    let mut x_q = vec![0i8; bucket_m * k];
    let mut x_scale = vec![0u16; bucket_m];
    for r in 0..m {
        let src = &x_f32[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs > 0.0 && max_abs.is_finite() {
            let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
            let inv = 1.0 / f16_bits_to_f32(s_bits);
            x_scale[r] = s_bits;
            let dst = &mut x_q[r * k..(r + 1) * k];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (x_q, x_scale)
}
