use super::super::*;

use crate::core::DType;
use crate::kernels::{Device, GpuBuffer};

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match *self {
            Self::F32 { rows, .. }
            | Self::F16Packed { rows, .. }
            | Self::Bf16Packed { rows, .. }
            | Self::Q4_0SoA { rows, .. }
            | Self::Q8_0SoA { rows, .. }
            | Self::Q4KSoA { rows, .. }
            | Self::Q5KSoA { rows, .. }
            | Self::Q6KSoA { rows, .. }
            | Self::Q6KDirect { rows, .. }
            | Self::Q4KDirect { rows, .. }
            | Self::UProg24 { rows, .. }
            | Self::U2I8 { rows, .. }
            | Self::U2I8_64 { rows, .. }
            | Self::U3Sliced { rows, .. }
            | Self::USpq3Ldlq { rows, .. }
            | Self::URes24 { rows, .. }
            | Self::UProg45 { rows, .. }
            | Self::UProg46 { rows, .. }
            | Self::U8H { rows, .. }
            | Self::RowChunked { rows, .. } => rows,
            Self::HostSpilled(ref h) => h.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match *self {
            Self::F32 { cols, .. }
            | Self::F16Packed { cols, .. }
            | Self::Bf16Packed { cols, .. }
            | Self::Q4_0SoA { cols, .. }
            | Self::Q8_0SoA { cols, .. }
            | Self::Q4KSoA { cols, .. }
            | Self::Q5KSoA { cols, .. }
            | Self::Q6KSoA { cols, .. }
            | Self::Q6KDirect { cols, .. }
            | Self::Q4KDirect { cols, .. }
            | Self::UProg24 { cols, .. }
            | Self::U2I8 { cols, .. }
            | Self::U2I8_64 { cols, .. }
            | Self::U3Sliced { cols, .. }
            | Self::USpq3Ldlq { cols, .. }
            | Self::URes24 { cols, .. }
            | Self::UProg45 { cols, .. }
            | Self::UProg46 { cols, .. }
            | Self::U8H { cols, .. }
            | Self::RowChunked { cols, .. } => cols,
            Self::HostSpilled(ref h) => h.cols,
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::F32 { .. } => DType::F32,
            Self::F16Packed { .. } => DType::F16,
            Self::Bf16Packed { .. } => DType::BF16,
            Self::Q4_0SoA { .. } => DType::Q4_0,
            Self::Q8_0SoA { .. } => DType::Q8_0,
            Self::Q4KSoA { .. } | Self::Q4KDirect { .. } => DType::Q4_K,
            Self::Q5KSoA { .. } => DType::Q5_K,
            Self::Q6KSoA { .. } | Self::Q6KDirect { .. } => DType::Q6_K,
            Self::UProg24 { .. } => DType::DQ4,
            Self::U2I8 { .. } => DType::DQ2,
            Self::U2I8_64 { .. } => DType::DQ2_64,
            Self::U3Sliced { .. } => DType::DQ3,
            Self::USpq3Ldlq { .. } => DType::DQ3X,
            Self::URes24 { .. } => DType::DQ4R,
            Self::UProg45 { .. } => DType::DQ5,
            Self::UProg46 { .. } => DType::DQ6,
            Self::U8H { .. } => DType::DQ8,
            Self::RowChunked { dtype, .. } => *dtype,
            Self::HostSpilled(h) => h.layout.dtype(),
        }
    }

    pub fn expects_fwht_input(&self) -> bool {
        match self {
            Self::RowChunked { chunks, .. } => chunks.first().is_some_and(Self::expects_fwht_input),
            Self::HostSpilled(h) => h.layout.expects_fwht_input(),
            _ => matches!(
                self,
                Self::UProg24 { .. }
                    | Self::U2I8 { .. }
                    | Self::U2I8_64 { .. }
                    | Self::U3Sliced { .. }
                    | Self::USpq3Ldlq { .. }
                    | Self::URes24 { .. }
                    | Self::UProg45 { .. }
                    | Self::UProg46 { .. }
                    | Self::U8H { .. }
            ),
        }
    }

    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::F32 { buf, .. }
            | Self::F16Packed { buf, .. }
            | Self::Bf16Packed { buf, .. }
            | Self::Q4KDirect { raw_u32: buf, .. }
            | Self::Q6KDirect { raw_u32: buf, .. } => buf.byte_len() as u64,
            Self::Q4_0SoA { qs, scales, .. }
            | Self::Q8_0SoA { qs, scales, .. }
            | Self::U2I8 {
                plane_b2: qs,
                scales,
                ..
            }
            | Self::U2I8_64 {
                plane_b2: qs,
                scales,
                ..
            }
            | Self::U8H { qs, scales, .. } => (qs.byte_len() + scales.byte_len()) as u64,
            Self::Q4KSoA {
                qs, scales_mins, ..
            } => (qs.byte_len() + scales_mins.byte_len()) as u64,
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                ..
            }
            | Self::U3Sliced {
                plane_b2: plane_hi,
                plane_b1: plane_lo,
                scales,
                ..
            }
            | Self::UProg45 {
                plane_b4: plane_hi,
                plane_b1: plane_lo,
                scales,
                ..
            }
            | Self::UProg46 {
                plane_b4: plane_hi,
                plane_b2: plane_lo,
                scales,
                ..
            }
            | Self::Q5KSoA {
                qs: plane_hi,
                qh: plane_lo,
                scales_mins: scales,
                ..
            }
            | Self::Q6KSoA {
                ql: plane_hi,
                qh: plane_lo,
                scales,
                ..
            } => (plane_hi.byte_len() + plane_lo.byte_len() + scales.byte_len()) as u64,
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                ..
            } => {
                (plane_b2.byte_len()
                    + plane_b1.byte_len()
                    + scales.byte_len()
                    + outliers.byte_len()) as u64
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                ..
            } => {
                (plane_base.byte_len()
                    + scales_base.byte_len()
                    + plane_res.byte_len()
                    + scales_res.byte_len()) as u64
            }
            Self::RowChunked { chunks, .. } => chunks.iter().map(Self::gpu_bytes).sum(),
            Self::HostSpilled(_) => 0,
        }
    }

    /// Bytes held in Host RAM outside WDDM's GPU memory heap.
    pub fn host_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            Self::RowChunked { chunks, .. } => chunks.iter().map(Self::host_bytes).sum(),
            _ => 0,
        }
    }

    pub(super) fn copy_chunk_rows_out(
        dev: &Device,
        tmp: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        c_rows: usize,
        total_rows: usize,
        row_off: usize,
    ) {
        if batch == 1 {
            crate::models::arch::copy_slice(dev, tmp, out, 0, row_off, c_rows);
        } else {
            crate::kernels::sampling::copy_rows_strided_2d(
                dev, tmp, out, batch, c_rows, total_rows, row_off,
            );
        }
    }

    /// Return whether this matrix is eligible for `b=1` `Q8_0 x Q8_1` dp4a GEMV (`rows >= 64`).
    pub fn can_gemv_q8_0_b1(&self) -> bool {
        matches!(
            self,
            Self::Q8_0SoA {
                qs,
                rows,
                cols,
                qs_row_stride_u32,
                ..
            } if *rows >= 64
                && cols.is_multiple_of(32)
                && qs.len.is_multiple_of(4)
                && qs_row_stride_u32.is_multiple_of(4)
        )
    }

    /// Return whether this matrix is eligible for `b=1` `Q4_K x Q8_1` dp4a GEMV (`rows >= 64`).
    pub fn can_gemv_q4k_q8_1_b1(&self) -> bool {
        matches!(
            self,
            Self::Q4KSoA { qs, rows, cols, .. }
                if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && qs.len.is_multiple_of(4)
        ) || matches!(
            self,
            Self::Q4KDirect { raw_u32, rows, cols }
                if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && raw_u32.len.is_multiple_of(4)
        )
    }
}
