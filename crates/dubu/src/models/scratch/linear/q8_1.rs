use super::super::*;

use crate::core::DType;
use crate::kernels::{Device, GpuBuffer, gemv, quant};

/// Pure dispatch predicate for the bit-exact batched `Q8_1_BlockSum` verify path.
/// Matches the `batch == 1` `UProg45` / `UProg46` kernel selection and a `2..=16` verify batch.
pub(crate) fn batched_blocksum_dtype_supported(
    dtype: DType,
    rows: usize,
    cols: usize,
    batch: usize,
    fixed_plane_dim_32: bool,
    cube_dim_256: u32,
) -> bool {
    (2..=quant::BATCHED_BLOCKSUM_MAX_BATCH).contains(&batch)
        && match dtype {
            DType::DQ5 => quant::uprog45_q8_1_blocksum_rp_eligible(
                fixed_plane_dim_32,
                rows,
                cols,
                cube_dim_256,
            ),
            DType::DQ6 => quant::uprog46_q8_1_blocksum_batched_eligible(cols),
            _ => false,
        }
}

impl WeightMatrix {
    /// Execute `batch == 1` `Q8_0 x Q8_1` or `Q4_K x Q8_1` dp4a GEMV consuming pre-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_q8_1(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_q8_1(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
            && dev.supports_f16
            && *rows >= 64
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q8_0_q8_1_b1(
                dev,
                qs,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            return true;
        }
        if let Self::RowChunked { chunks, rows, .. } = self
            && !chunks.is_empty()
        {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_q8_1(dev, x_q8_qs, x_q8_scales, &tmp) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, 1, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        if let Self::Q4KSoA {
            qs,
            scales_mins,
            rows,
            cols,
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        if let Self::Q4KDirect {
            raw_u32,
            rows,
            cols,
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_direct_q8_1_b1(dev, raw_u32, x_q8_qs, x_q8_scales, out, *rows, *cols);
            return true;
        }
        static KQUANT_DP4A_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let kquant_dp4a_on = *KQUANT_DP4A_ON.get_or_init(|| {
            std::env::var("DUBU_KQUANT_DP4A")
                .ok()
                .as_deref()
                .map(str::trim)
                != Some("0")
        });
        if kquant_dp4a_on
            && dev.supports_native_dp4a
            && dev.supports_f16
            && x_q8_qs.len.is_multiple_of(4)
        {
            match self {
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && qs.len.is_multiple_of(4) =>
                {
                    gemv::gemv_q5k_soa_q8_1_b1(
                        dev,
                        qs,
                        qh,
                        scales_mins,
                        x_q8_qs,
                        x_q8_scales,
                        out,
                        *rows,
                        *cols,
                    );
                    return true;
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } if *rows >= 64 && *cols >= 256 && cols.is_multiple_of(256) => {
                    gemv::gemv_q6k_soa_q8_1_b1(
                        dev,
                        ql,
                        qh,
                        scales,
                        x_q8_qs,
                        x_q8_scales,
                        out,
                        *rows,
                        *cols,
                    );
                    return true;
                }
                Self::Q6KDirect {
                    raw_u32,
                    rows,
                    cols,
                } if *rows >= 64 && *cols >= 512 && cols.is_multiple_of(512) => {
                    gemv::gemv_q6k_direct_q8_1_b1(
                        dev,
                        raw_u32,
                        x_q8_qs,
                        x_q8_scales,
                        out,
                        *rows,
                        *cols,
                    );
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    /// Execute `batch == 1` plain `Q8_1` `dp4a` GEMV consuming pre-quantized `(x_q8_qs, x_q8_scales, x_q8_sums)`.
    /// Uses precomputed `i32` block sums for `Q4KDirect` / `Q5KSoA` to eliminate `dp4a(ones, ...)` inside every row.
    pub fn linear_prequantized_q8_1_sums(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_q8_1_sums(dev, x_q8_qs, x_q8_scales, x_q8_sums, out);
        }
        if dev.supports_native_dp4a && dev.supports_f16 && x_q8_qs.len.is_multiple_of(4) {
            match self {
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && raw_u32.len.is_multiple_of(4) =>
                {
                    gemv::gemv_q4k_direct_q8_1_sums_b1(
                        dev,
                        raw_u32,
                        x_q8_qs,
                        x_q8_scales,
                        x_q8_sums,
                        out,
                        *rows,
                        *cols,
                    );
                    return true;
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && qs.len.is_multiple_of(4) =>
                {
                    gemv::gemv_q5k_soa_q8_1_sums_b1(
                        dev,
                        qs,
                        qh,
                        scales_mins,
                        x_q8_qs,
                        x_q8_scales,
                        x_q8_sums,
                        out,
                        *rows,
                        *cols,
                    );
                    return true;
                }
                _ => {}
            }
        }
        self.linear_prequantized_q8_1(dev, x_q8_qs, x_q8_scales, out)
    }

    /// Whether this matrix supports pre-quantized `batch == 1` plain `Q8_1` (+ `i32` block sums) `dp4a` GEMV.
    pub fn supports_plain_q8_1_sums_b1(&self, dev: &Device) -> bool {
        if !dev.supports_native_dp4a || !dev.supports_f16 {
            return false;
        }
        match self {
            Self::Q8_0SoA {
                qs,
                rows,
                cols,
                qs_row_stride_u32,
                ..
            } => {
                *rows >= 64
                    && cols.is_multiple_of(32)
                    && qs.len.is_multiple_of(4)
                    && qs_row_stride_u32.is_multiple_of(4)
            }
            Self::Q4KDirect {
                raw_u32,
                rows,
                cols,
            } => {
                *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && raw_u32.len.is_multiple_of(4)
            }
            Self::Q4KSoA { qs, rows, cols, .. } | Self::Q5KSoA { qs, rows, cols, .. } => {
                *rows >= 64 && *cols >= 256 && cols.is_multiple_of(256) && qs.len.is_multiple_of(4)
            }
            Self::Q6KSoA { rows, cols, .. } => {
                *rows >= 64 && *cols >= 256 && cols.is_multiple_of(256)
            }
            Self::Q6KDirect { rows, cols, .. } => {
                *rows >= 64 && *cols >= 512 && cols.is_multiple_of(512)
            }
            _ => false,
        }
    }

    /// Execute `Q8_0 x Q8_1` `dp4a` GEMV for `batch in 1..=gemv_max` consuming pre-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_q8_1_batch(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_q8_1_batch(dev, x_q8_qs, x_q8_scales, out, batch);
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if (1..=gemv_max).contains(&batch)
            && let Self::RowChunked { chunks, rows, .. } = self
            && !chunks.is_empty()
        {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_q8_1_batch(dev, x_q8_qs, x_q8_scales, &tmp, batch) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        if (1..=gemv_max).contains(&batch)
            && dev.supports_f16
            && let Self::Q8_0SoA {
                qs,
                scales,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            } = self
            && *rows >= 64
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            if batch == 1 {
                gemv::gemv_q8_0_q8_1_b1(
                    dev,
                    qs,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            } else {
                gemv::gemv_q8_0_q8_1_small_batch(
                    dev,
                    qs,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    batch,
                );
            }
            return true;
        }
        if batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        if batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q6KDirect {
                raw_u32,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 512
            && cols.is_multiple_of(512)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q6k_direct_q8_1_b1(dev, raw_u32, x_q8_qs, x_q8_scales, out, *rows, *cols);
            return true;
        }
        if batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q4KDirect {
                raw_u32,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_direct_q8_1_b1(dev, raw_u32, x_q8_qs, x_q8_scales, out, *rows, *cols);
            return true;
        }
        false
    }

    /// Execute `batch == 1` `U_PROG24` `dp4a` GEMV consuming pre-FWHT-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_fwht_q8_1(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
        {
            quant::gemv_uprog24_full_q8_1_dp4a(
                dev,
                plane_hi,
                plane_lo,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
    }

    /// Return whether `batch == 1` native `dp4a + Q8_1_BlockSum` GEMV is supported on `dev`.
    pub fn supports_fwht_q8_1_dp4a(&self, dev: &Device) -> bool {
        if !dev.supports_native_dp4a
            || !dev.supports_f16
            || dev.plane_size_min < 16
            || !self.cols().is_multiple_of(32)
        {
            return false;
        }
        match self {
            Self::RowChunked { chunks, .. } => {
                !chunks.is_empty() && chunks.iter().all(|c| c.supports_fwht_q8_1_dp4a(dev))
            }
            Self::UProg24 {
                plane_hi, plane_lo, ..
            } => plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2),
            Self::U2I8 { .. }
            | Self::U2I8_64 { .. }
            | Self::U3Sliced { .. }
            | Self::USpq3Ldlq { .. }
            | Self::URes24 { .. }
            | Self::UProg45 { .. }
            | Self::UProg46 { .. }
            | Self::U8H { .. } => true,
            _ => false,
        }
    }

    /// Execute `batch == 1` `UProg24` `dp4a + Q8_1_BlockSum` GEMV reading starting at `x_blk_offset`
    /// (`32`-element blocks into `x_q8_*`) and writing starting at `y_offset` elements in `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_prequantized_fwht_q8_1_blocksum_offset(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        out: &GpuBuffer,
        x_blk_offset: usize,
        y_offset: usize,
    ) -> bool {
        if !dev.supports_native_dp4a
            || !dev.supports_f16
            || dev.plane_size_min < 16
            || !self.cols().is_multiple_of(32)
            || !x_q8_qs.len.is_multiple_of(4)
        {
            return false;
        }
        match self {
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                cols,
                ..
            } if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2) => {
                quant::gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    *cols,
                    x_blk_offset,
                    y_offset,
                );
                true
            }
            _ => false,
        }
    }

    /// Execute `batch == 1` `dp4a + Q8_1_BlockSum` GEMV consuming pre-FWHT-quantized
    /// `(x_q8_qs, x_q8_scales, x_q8_sums)` across all UMA formats (and `RowChunked`).
    pub fn linear_prequantized_fwht_q8_1_blocksum(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if !dev.supports_native_dp4a
            || !dev.supports_f16
            || dev.plane_size_min < 16
            || !self.cols().is_multiple_of(32)
            || !x_q8_qs.len.is_multiple_of(4)
        {
            return false;
        }
        if let Self::RowChunked { chunks, rows, .. } = self {
            if !self.supports_fwht_q8_1_dp4a(dev) {
                return false;
            }
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            if max_c_rows == 0 {
                return false;
            }
            let tmp = dev.empty_f32(max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    &tmp,
                ) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, 1, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        let cols = self.cols();
        match self {
            Self::U2I8 {
                plane_b2,
                scales,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_u2_i8_q8_1_dp4a(
                    dev,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::U2I8_64 {
                plane_b2,
                scales,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_u2_i8_q8_1_dp4a(
                    dev,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    true,
                );
                true
            }
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_u3_sliced_q8_1_dp4a(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_uspq3_ldlq_q8_1_dp4a(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    outliers,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                ..
            } if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2) => {
                quant::gemv_uprog24_full_q8_1_blocksum_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_ures24_q8_1_dp4a(
                    dev,
                    plane_base,
                    scales_base,
                    plane_res,
                    scales_res,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_uprog45_q8_1_dp4a(
                    dev,
                    plane_b4,
                    plane_b1,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                ..
            } => {
                crate::kernels::quant::gemv_uprog46_q8_1_dp4a(
                    dev,
                    plane_b4,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    6,
                );
                true
            }
            Self::U8H {
                qs, scales, rows, ..
            } => {
                crate::kernels::quant::gemv_u8_h_q8_1_dp4a(
                    dev,
                    qs,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            _ => false,
        }
    }

    /// Whether this matrix supports the bit-exact batched `Q8_1_BlockSum` verify path
    /// (`UProg45` / `UProg46`, `2 <= batch <= 16`).
    pub fn supports_batched_fwht_q8_1_blocksum(&self, dev: &Device, batch: usize) -> bool {
        if !dev.supports_native_dp4a || !dev.supports_f16 || dev.plane_size_min < 16 {
            return false;
        }
        let (dtype, rows, cols) = match *self {
            Self::UProg45 { rows, cols, .. } => (DType::DQ5, rows, cols),
            Self::UProg46 { rows, cols, .. } => (DType::DQ6, rows, cols),
            Self::HostSpilled(ref h) => match h.layout {
                HostMatrixLayout::UProg45 => (DType::DQ5, h.rows, h.cols),
                HostMatrixLayout::UProg46 => (DType::DQ6, h.rows, h.cols),
                _ => return false,
            },
            _ => return false,
        };
        batched_blocksum_dtype_supported(
            dtype,
            rows,
            cols,
            batch,
            dev.has_fixed_plane_dim(32),
            dev.cube_dim_1d(256),
        )
    }

    /// Execute the bit-exact batched `Q8_1_BlockSum` verify GEMV for `UProg45` / `UProg46`.
    /// Each output row matches the `batch == 1` `Q8_1_BlockSum` projection numerics.
    pub fn linear_prequantized_fwht_q8_1_blocksum_batched(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1_blocksum_batched(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                batch,
            );
        }
        if !dev.supports_native_dp4a || !dev.supports_f16 || dev.plane_size_min < 16 {
            return false;
        }
        match self {
            Self::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => quant::gemv_uprog45_q8_1_blocksum_batched(
                dev,
                plane_b4,
                plane_b1,
                scales,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                *rows,
                *cols,
                batch,
                false,
            ),
            Self::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => quant::gemv_uprog46_q8_1_blocksum_batched(
                dev,
                plane_b4,
                plane_b2,
                scales,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                *rows,
                *cols,
                batch,
            ),
            _ => false,
        }
    }

    /// Dispatch pre-FWHT `Q8_1` linear projection for `UProg24` across `batch == 1` (GEMV),
    /// `batch in 2..=15` (multi-token verify GEMV), or `batch >= 16` (`64×64` DP4A GEMM).
    pub fn linear_prequantized_fwht_q8_1_batch(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1_batch(
                dev,
                x_q8_qs,
                x_q8_scales,
                out,
                batch,
            );
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
        {
            if batch == 1
                && plane_hi.len.is_multiple_of(2)
                && plane_lo.len.is_multiple_of(2)
                && x_q8_qs.len.is_multiple_of(4)
            {
                quant::gemv_uprog24_full_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                );
                return true;
            }
            if (2..=15).contains(&batch)
                && plane_hi.len.is_multiple_of(2)
                && plane_lo.len.is_multiple_of(2)
                && x_q8_qs.len.is_multiple_of(4)
            {
                quant::gemv_uprog24_verify_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                    batch,
                );
                return true;
            }
            if batch >= 16 && !dev.supports_cmma_f16_f32 {
                quant::gemm_uprog24_full_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    batch,
                    *rows,
                    *cols,
                );
                return true;
            }
        }
        false
    }

    /// Dispatch pre-FWHT `Q8_1` `2.25 bpw` draft (`plane_hi` only) GEMV for `UProg24` (`batch == 1`).
    pub fn linear_prequantized_fwht_q8_1_draft(
        &self,
        dev: &Device,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1_draft(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::UProg24 {
            plane_hi,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
        {
            quant::gemv_uprog24_draft_q8_1_dp4a(
                dev,
                plane_hi,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_blocksum_dispatch_selection() {
        // DQ6/DQ5 verify batches in 2..=16 are eligible on Wave64 (non-fixed-32) GPUs.
        for batch in [2usize, 4, 5, 8, 9, 16] {
            assert!(batched_blocksum_dtype_supported(
                DType::DQ6,
                5376,
                5376,
                batch,
                false,
                256
            ));
            assert!(batched_blocksum_dtype_supported(
                DType::DQ5,
                21504,
                5376,
                batch,
                false,
                256
            ));
        }
        // Single-token decode, out-of-range batches, other formats, odd cols, and the
        // fixed-32 multi-wave shape keep the existing path.
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ6,
            5376,
            5376,
            1,
            false,
            256
        ));
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ6,
            5376,
            5376,
            17,
            false,
            256
        ));
        assert!(!batched_blocksum_dtype_supported(
            DType::Q8_0,
            5376,
            5376,
            4,
            false,
            256
        ));
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ4,
            8192,
            5376,
            4,
            false,
            256
        ));
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ6,
            16,
            48,
            4,
            false,
            256
        ));
        // UProg45 fixed-32 small-row/wide-col shapes select the batch-1 multi-wave kernel.
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ5,
            64,
            4096,
            4,
            true,
            256
        ));
        assert!(!batched_blocksum_dtype_supported(
            DType::DQ5,
            8,
            4096,
            4,
            true,
            256
        ));
        assert!(batched_blocksum_dtype_supported(
            DType::DQ5,
            1024,
            4096,
            4,
            true,
            256
        ));
        assert!(batched_blocksum_dtype_supported(
            DType::DQ5,
            64,
            1024,
            4,
            true,
            256
        ));
    }
}
