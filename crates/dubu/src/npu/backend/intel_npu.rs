use crate::core::f16_bits_to_f32;

use crate::npu::error::{NpuError, Result};

/// Standard static sequence-length buckets for Intel NPU (Level Zero / OpenVINO) graph compilation.
pub const INTEL_NPU_STATIC_BUCKETS: &[usize] = &[1, 32, 64, 128, 256];

/// Required byte alignment for Intel Level Zero USM host/shared buffers (`zeMemAllocHost` / `zeMemAllocShared`).
pub const INTEL_NPU_USM_ALIGN_BYTES: usize = 64;

/// Level Zero graph extension format constants (`ze_graph_format_t`).
pub const ZE_GRAPH_FORMAT_NGRAPH_LITE: u32 = 1;
pub const ZE_GRAPH_FORMAT_NATIVE: u32 = 2;

/// Linux `DRM_IOCTL_BASE` (`'d'`) for `drivers/accel/ivpu` (`intel_vpu`).
pub const IVPU_DRM_IOCTL_BASE: u8 = b'd';

/// Select the smallest static Intel NPU prefill/decode bucket `>= seq_len`.
pub fn select_intel_bucket(seq_len: usize) -> Option<usize> {
    INTEL_NPU_STATIC_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= seq_len)
}

/// Align byte size up to Intel NPU Level Zero USM 64-byte alignment.
pub fn intel_usm_aligned_bytes(bytes: usize) -> usize {
    let rem = bytes % INTEL_NPU_USM_ALIGN_BYTES;
    if rem == 0 {
        bytes.max(INTEL_NPU_USM_ALIGN_BYTES)
    } else {
        bytes + (INTEL_NPU_USM_ALIGN_BYTES - rem)
    }
}

/// Symmetric INT8 weights + `f16` / `f32` per-block-32 scales formatted for Intel NPU Level Zero / OpenVINO.
#[derive(Debug, Clone, PartialEq)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

    #[test]
    fn intel_npu_buckets_usm_alignment_and_packing() {
        assert_eq!(select_intel_bucket(1), Some(1));
        assert_eq!(select_intel_bucket(24), Some(32));
        assert_eq!(select_intel_bucket(128), Some(128));
        assert_eq!(select_intel_bucket(300), None);

        assert_eq!(intel_usm_aligned_bytes(1), 64);
        assert_eq!(intel_usm_aligned_bytes(64), 64);
        assert_eq!(intel_usm_aligned_bytes(65), 128);

        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let raw_q8 = quantize_q8_0_row(&src).unwrap();
        let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
        let packed_w8 = pack_q8_0_for_intel_npu(
            &rep_q8.qs,
            &rep_q8.scales,
            1,
            64,
            16,
            rep_q8.scales_per_row_u32,
        )
        .unwrap();
        assert_eq!(packed_w8.weights_i8.len(), 64);
        assert_eq!(packed_w8.block_scales_f16.len(), 2);
        assert_eq!(packed_w8.block_scales_f32.len(), 2);

        let raw_q4 = quantize_q4_0_row(&src).unwrap();
        let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
        let packed_w4 =
            pack_q4_0_for_intel_npu(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
                .unwrap();
        assert_eq!(packed_w4.nibbles_u8.len(), 32);
        assert_eq!(packed_w4.block_scales_f16.len(), 2);
    }
}
