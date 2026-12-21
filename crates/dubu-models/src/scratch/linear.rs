#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::config::ModelConfig;
#[allow(unused_imports)]
use dubu_core::DType;
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice, embedding, gemm, gemv, sampling, uma_quant_kernels};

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

    fn copy_chunk_rows_out(
        dev: &UmaDevice,
        tmp: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        c_rows: usize,
        total_rows: usize,
        row_off: usize,
    ) {
        if batch == 1 {
            crate::arch::copy_slice(dev, tmp, out, 0, row_off, c_rows);
        } else {
            dubu_kernels::sampling::copy_rows_strided_2d(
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

    /// Execute `batch == 1` `Q8_0 x Q8_1` or `Q4_K x Q8_1` dp4a GEMV consuming pre-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_q8_1(
        &self,
        dev: &UmaDevice,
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
        dev: &UmaDevice,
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
    pub fn supports_plain_q8_1_sums_b1(&self, dev: &UmaDevice) -> bool {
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
        dev: &UmaDevice,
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
        dev: &UmaDevice,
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
            uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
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
    pub fn supports_fwht_q8_1_dp4a(&self, dev: &UmaDevice) -> bool {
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
        dev: &UmaDevice,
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
                uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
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
        dev: &UmaDevice,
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
                dubu_kernels::uma_quant_kernels::gemv_u2_i8_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_u2_i8_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_u3_sliced_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_uspq3_ldlq_q8_1_dp4a(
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
                uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_ures24_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_uprog45_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_uprog46_q8_1_dp4a(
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
                dubu_kernels::uma_quant_kernels::gemv_u8_h_q8_1_dp4a(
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

    /// Dispatch pre-FWHT `Q8_1` linear projection for `UProg24` across `batch == 1` (GEMV),
    /// `batch in 2..=15` (multi-token verify GEMV), or `batch >= 16` (`64×64` DP4A GEMM).
    pub fn linear_prequantized_fwht_q8_1_batch(
        &self,
        dev: &UmaDevice,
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
                uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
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
                uma_quant_kernels::gemv_uprog24_verify_q8_1_dp4a(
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
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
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
        dev: &UmaDevice,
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
            uma_quant_kernels::gemv_uprog24_draft_q8_1_dp4a(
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

    /// Dispatch linear projection using `Q8_1` activation quantization for `Q8_0` weights
    /// on `batch == 1` (`dp4a` GEMV) and `batch > gemv_max` (WMMA / Split-K `dp4a` GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
            return;
        }
        if self.expects_fwht_input()
            && (batch > 1 || !dev.supports_native_dp4a || !dev.supports_f16)
        {
            self.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear_with_q8_1(dev, x, &tmp, partial_scratch, x_q8_qs, x_q8_scales, batch);
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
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
            && x.len.is_multiple_of(4)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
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
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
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
            && x.len.is_multiple_of(4)
            && raw_u32.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
            gemv::gemv_q4k_direct_q8_1_b1(dev, raw_u32, x_q8_qs, x_q8_scales, out, *rows, *cols);
            return;
        }
        static KQUANT_DP4A_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let kquant_dp4a_on = *KQUANT_DP4A_ON.get_or_init(|| {
            std::env::var("DUBU_KQUANT_DP4A")
                .ok()
                .as_deref()
                .map(str::trim)
                != Some("0")
        });
        if batch == 1
            && kquant_dp4a_on
            && use_dp4a_unfused_gemv(dev)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && x.len.is_multiple_of(4)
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
                    gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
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
                    return;
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } if *rows >= 64 && *cols >= 256 && cols.is_multiple_of(256) => {
                    gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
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
                    return;
                }
                Self::Q6KDirect {
                    raw_u32,
                    rows,
                    cols,
                } if *rows >= 64 && *cols >= 512 && cols.is_multiple_of(512) => {
                    gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
                    gemv::gemv_q6k_direct_q8_1_b1(
                        dev,
                        raw_u32,
                        x_q8_qs,
                        x_q8_scales,
                        out,
                        *rows,
                        *cols,
                    );
                    return;
                }
                _ => {}
            }
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
        {
            if (1..=gemv_max).contains(&batch)
                && use_dp4a_unfused_gemv(dev)
                && *rows >= 64
                && cols.is_multiple_of(32)
                && x.len.is_multiple_of(4)
                && qs.len.is_multiple_of(4)
                && qs_row_stride_u32.is_multiple_of(4)
            {
                gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, batch, *cols);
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
                return;
            }
            if batch > gemv_max {
                gemm::gemm_q8_0_soa_with_scratch(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    Some(partial_scratch),
                    Some(x_q8_qs),
                    Some(x_q8_scales),
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
                return;
            }
        }
        if let Self::UProg24 { cols, .. } = self
            && dev.supports_native_dp4a
            && !dev.supports_cmma_f16_f32
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && x.len.is_multiple_of(4)
            && x_q8_qs.len >= (batch * cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= batch * cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, batch * *cols);
            if self.linear_prequantized_fwht_q8_1_batch(dev, x_q8_qs, x_q8_scales, out, batch) {
                return;
            }
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && x.len.is_multiple_of(4)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, *cols);
            uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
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
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch linear projection using online FWHT + `Q8_1_BlockSum` for UMA formats when
    /// `batch == 1` on `dp4a` targets, falling back cleanly to [`Self::linear_with_q8_1`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_blocksum(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        if batch == 1
            && self.supports_fwht_q8_1_dp4a(dev)
            && x.len.is_multiple_of(4)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
            && x_q8_sums.len >= cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                x,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                cols,
            );
            if self.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
            ) {
                return;
            }
        }
        self.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Reuse precomputed `(x_q8_qs, x_q8_scales, x_q8_sums)` for paired UMA projections at `batch == 1`,
    /// falling back to [`Self::linear_with_q8_1_reuse_x`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x_blocksum(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        if batch == 1
            && self.supports_fwht_q8_1_dp4a(dev)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
            && x_q8_sums.len >= cols / 32
            && self.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
            )
        {
            return;
        }
        self.linear_with_q8_1_reuse_x(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Dispatch linear projection like [`Self::linear_with_q8_1`], reusing pre-quantized `(x_q8_qs, x_q8_scales)`
    /// for `batch > dense_gemv_max_batch` (avoiding duplicate `Q8_1` quantization across paired projections).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear_with_q8_1_reuse_x(
                dev,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
            );
            return;
        }
        if self.expects_fwht_input()
            && (batch > 1 || !dev.supports_native_dp4a || !dev.supports_f16)
        {
            self.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear_with_q8_1_reuse_x(
                    dev,
                    x,
                    &tmp,
                    partial_scratch,
                    x_q8_qs,
                    x_q8_scales,
                    batch,
                );
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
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
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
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
            return;
        }
        static KQUANT_DP4A_ON_REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let kquant_dp4a_on = *KQUANT_DP4A_ON_REUSE.get_or_init(|| {
            std::env::var("DUBU_KQUANT_DP4A")
                .ok()
                .as_deref()
                .map(str::trim)
                != Some("0")
        });
        if batch == 1
            && kquant_dp4a_on
            && use_dp4a_unfused_gemv(dev)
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
                    return;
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
                    return;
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
                    return;
                }
                _ => {}
            }
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
        {
            if (1..=gemv_max).contains(&batch)
                && use_dp4a_unfused_gemv(dev)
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
                return;
            }
            if batch > gemv_max {
                gemm::gemm_q8_0_soa_with_prequantized_scratch(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    Some(partial_scratch),
                    Some(x_q8_qs),
                    Some(x_q8_scales),
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
                return;
            }
        }
        self.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Dispatch linear projection on an ALREADY block-32 FWHT-rotated activation `x_rot`.
    /// For non-FWHT weight formats, callers must pass unrotated input via [`Self::linear`].
    pub fn linear_pre_fwht(
        &self,
        dev: &UmaDevice,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
            }
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    uma_quant_kernels::gemv_uprog24_full(
                        dev, plane_hi, plane_lo, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    uma_quant_kernels::gemm_uprog24_full(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U2I8 {
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_u2_i8(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_u2_i8(
                        dev, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U2I8_64 {
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_u2_i8_64(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_u2_i8_64(
                        dev, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_uspq3_ldlq(
                        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_uspq3_ldlq(
                        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_ures24(
                        dev,
                        plane_base,
                        scales_base,
                        plane_res,
                        scales_res,
                        x_rot,
                        out,
                        *rows,
                        *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_ures24(
                        dev,
                        plane_base,
                        scales_base,
                        plane_res,
                        scales_res,
                        x_rot,
                        out,
                        batch,
                        *rows,
                        *cols,
                    );
                }
            }
            Self::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, *rows, *cols, 6,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U8H {
                qs,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_kernels::gemv_u8_h(
                        dev, qs, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_kernels::gemm_u8_h(
                        dev, qs, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::RowChunked { chunks, rows, .. } => {
                let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
                let tmp = dev.empty_f32(batch * max_c_rows);
                let mut row_off = 0usize;
                for chunk in chunks {
                    let c_rows = chunk.rows();
                    chunk.linear_pre_fwht(dev, x_rot, &tmp, partial_scratch, batch);
                    Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                    row_off += c_rows;
                }
            }
            _ => self.linear(dev, x_rot, out, partial_scratch, batch),
        }
    }

    /// Draft-mode `linear_pre_fwht`: for progressive formats at `batch == 1`, reads only base prefix planes.
    pub fn linear_draft_pre_fwht(
        &self,
        dev: &UmaDevice,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if batch == 1 {
            match self {
                Self::HostSpilled(h) => {
                    let staged = h.materialize_staged(dev);
                    staged.linear_draft_pre_fwht(dev, x_rot, out, partial_scratch, batch);
                    return;
                }
                Self::UProg24 {
                    plane_hi,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    uma_quant_kernels::gemv_uprog24_draft(
                        dev, plane_hi, scales, x_rot, out, *rows, *cols,
                    );
                    return;
                }
                Self::U3Sliced {
                    plane_b2,
                    plane_b1,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_kernels::gemv_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, *rows, *cols, true,
                    );
                    return;
                }
                Self::URes24 {
                    plane_base,
                    scales_base,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_kernels::gemv_ures24_draft(
                        dev,
                        plane_base,
                        scales_base,
                        x_rot,
                        out,
                        *rows,
                        *cols,
                    );
                    return;
                }
                Self::UProg45 {
                    plane_b4,
                    plane_b1,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_kernels::gemv_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, *rows, *cols, true,
                    );
                    return;
                }
                Self::UProg46 {
                    plane_b4,
                    plane_b2,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_kernels::gemv_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, *rows, *cols, 4,
                    );
                    return;
                }
                _ => {}
            }
        }
        self.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
    }

    /// Dispatch linear projection `out = x * W^T`, optionally offloading compute-bound prefill
    /// projections (all `WeightMatrix` formats via `npu_bridge` + bounded FP16 cache) through
    /// an active [`dubu_npu::NpuSession`].
    /// Falls back transparently to CubeCL GPU kernels on any mismatch or runtime error.
    pub fn linear_maybe_npu(
        &self,
        dev: &UmaDevice,
        npu: Option<&dubu_npu::NpuSession>,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::npu_bridge::try_linear_npu(dev, session, self, x, out, batch, false)
        {
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch pre-FWHT linear projection `out = x_rot * W^T`, optionally offloading compute-bound
    /// prefill projections through an active [`dubu_npu::NpuSession`].
    pub fn linear_pre_fwht_maybe_npu(
        &self,
        dev: &UmaDevice,
        npu: Option<&dubu_npu::NpuSession>,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::npu_bridge::try_linear_npu(dev, session, self, x_rot, out, batch, true)
        {
            return;
        }
        self.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
    }

    /// Dispatch linear projection `out = x * W^T` selecting GEMV (`<= dense_gemv_max_batch`)
    /// or tiled shared-memory GEMM (`> dense_gemv_max_batch`).
    pub fn linear(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        if self.expects_fwht_input() {
            let needed = batch * self.cols();
            if partial_scratch.len >= needed {
                uma_quant_kernels::fwht_rows_block32(dev, x, partial_scratch, needed);
                self.linear_pre_fwht(dev, partial_scratch, out, partial_scratch, batch);
            } else {
                let tmp_rot = dev.empty_f32(needed);
                uma_quant_kernels::fwht_rows_block32(dev, x, &tmp_rot, needed);
                self.linear_pre_fwht(dev, &tmp_rot, out, partial_scratch, batch);
            }
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear(dev, x, &tmp, partial_scratch, batch);
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch <= gemv_max {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemv::gemv_f32(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemv::gemv_f16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemv::gemv_bf16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    // Use K-splitting only for decode/tiny-batch wide matrices exceeding LLC.
                    let use_ksplit = if *cols >= 2048
                        && (*rows * *cols) > (dev.profile.last_level_cache_bytes / 2)
                    {
                        dev.profile.q4k_ksplit
                    } else {
                        1
                    };
                    gemv::gemv_q4k_soa(
                        dev,
                        qs,
                        scales_mins,
                        x,
                        out,
                        Some(partial_scratch),
                        *rows,
                        *cols,
                        batch,
                        use_ksplit,
                    );
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q4k_direct(dev, raw_u32, x, out, *rows, *cols, batch);
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q5k_soa(dev, qs, qh, scales_mins, x, out, *rows, *cols, batch);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q6k_soa(dev, ql, qh, scales, x, out, *rows, *cols, batch);
                }
                Self::Q6KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q6k_direct(dev, raw_u32, x, out, *rows, *cols, batch);
                }
                Self::UProg24 { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        } else {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemm::gemm_f32(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemm::gemm_f16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemm::gemm_bf16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q4k_soa(dev, qs, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q4k_direct(dev, raw_u32, x, out, batch, *rows, *cols);
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q5k_soa(dev, qs, qh, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, *rows, *cols);
                }
                Self::Q6KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q6k_direct(dev, raw_u32, x, out, batch, *rows, *cols);
                }
                Self::UProg24 { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        }
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`), supporting vocab sharding.
    pub fn embed_gather_sharded(
        &self,
        dev: &UmaDevice,
        token_ids: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        vocab_offset: usize,
        local_vocab: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather_sharded(dev, token_ids, out, batch, vocab_offset, local_vocab);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut wrote = false;
                let mut chunk_off = 0usize;
                let tmp = dev.empty_f32(len);
                for chunk in chunks {
                    let c_rows = chunk.rows();
                    let lo = chunk_off.max(vocab_offset);
                    let hi = (chunk_off + c_rows).min(vocab_offset + local_vocab);
                    if lo < hi {
                        let dst = if !wrote { out } else { &tmp };
                        chunk.embed_gather_sharded(dev, token_ids, dst, batch, lo, hi - lo);
                        if wrote {
                            crate::arch::add_inplace(dev, out, &tmp, len);
                        } else {
                            wrote = true;
                        }
                    }
                    chunk_off += c_rows;
                }
            }
            Self::Bf16Packed { buf, cols, .. } => {
                embedding::embedding_bf16_sharded(
                    dev,
                    buf,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    vocab_offset,
                    local_vocab,
                );
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_sharded(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    vocab_offset,
                    local_vocab,
                );
            }
            _ => {
                assert_eq!(
                    vocab_offset,
                    0,
                    "vocab-sharded embedding requires BF16Packed or Q8_0SoA (got {:?})",
                    self.dtype()
                );
                let _ = local_vocab;
                self.embed_gather(dev, token_ids, out, batch);
            }
        }
    }

    /// Gather token embeddings for `tokens` into `out` (`[tokens.len(), cols]`).
    /// Uses scalar kernel-arg dispatch for `tokens.len() == 1` to avoid per-step GPU buffer allocation.
    pub fn embed_gather_tokens(&self, dev: &UmaDevice, tokens: &[u32], out: &GpuBuffer) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.embed_gather_tokens(dev, tokens, out);
            return;
        }
        if tokens.len() == 1 {
            let tok = tokens[0];
            match self {
                Self::F32 { buf, cols, .. } => {
                    embedding::embedding_f32_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::F16Packed { buf, cols, .. } => {
                    embedding::embedding_f16_packed_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    embedding::embedding_bf16_sharded_single(dev, buf, tok, out, *cols, 0, *rows);
                    return;
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => {
                    embedding::embedding_q8_0_soa_strided_single(
                        dev,
                        qs,
                        scales,
                        tok,
                        out,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                    return;
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    cols,
                    ..
                } => {
                    embedding::embedding_q4k_soa_single(dev, qs, scales_mins, tok, out, *cols);
                    return;
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    cols,
                    ..
                } => {
                    embedding::embedding_q5k_soa_single(dev, qs, qh, scales_mins, tok, out, *cols);
                    return;
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    cols,
                    ..
                } => {
                    embedding::embedding_q6k_soa_single(dev, ql, qh, scales, tok, out, *cols);
                    return;
                }
                Self::RowChunked { chunks, rows, .. } => {
                    let tok_u = tok as usize;
                    assert!(
                        tok_u < *rows,
                        "RowChunked embed_gather_tokens out of range: tok={tok_u} rows={rows}"
                    );
                    let mut row_off = 0usize;
                    for chunk in chunks {
                        let c_rows = chunk.rows();
                        if tok_u < row_off + c_rows {
                            chunk.embed_gather_tokens(dev, &[(tok_u - row_off) as u32], out);
                            return;
                        }
                        row_off += c_rows;
                    }
                    unreachable!();
                }
                _ => {}
            }
        }
        let g_tok = dev.create_u32(tokens);
        self.embed_gather(dev, &g_tok, out, tokens.len());
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`).
    pub fn embed_gather(
        &self,
        dev: &UmaDevice,
        token_ids: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather(dev, token_ids, out, batch);
            }
            Self::F32 { buf, cols, .. } => {
                embedding::embedding_f32(dev, buf, token_ids, out, batch, *cols);
            }
            Self::F16Packed { buf, cols, .. } => {
                embedding::embedding_f16_packed(dev, buf, token_ids, out, batch, *cols);
            }
            Self::Bf16Packed { buf, rows, cols } => {
                embedding::embedding_bf16_sharded(dev, buf, token_ids, out, batch, *cols, 0, *rows);
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_strided(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
            Self::Q4KSoA {
                qs,
                scales_mins,
                cols,
                ..
            } => {
                embedding::embedding_q4k_soa(dev, qs, scales_mins, token_ids, out, batch, *cols);
            }
            Self::Q5KSoA {
                qs,
                qh,
                scales_mins,
                cols,
                ..
            } => {
                embedding::embedding_q5k_soa(
                    dev,
                    qs,
                    qh,
                    scales_mins,
                    token_ids,
                    out,
                    batch,
                    *cols,
                );
            }
            Self::Q6KSoA {
                ql,
                qh,
                scales,
                cols,
                ..
            } => {
                embedding::embedding_q6k_soa(dev, ql, qh, scales, token_ids, out, batch, *cols);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut row_off = 0usize;
                let tmp = dev.empty_f32(len);
                for (ci, chunk) in chunks.iter().enumerate() {
                    let c_rows = chunk.rows();
                    let dst = if ci == 0 { out } else { &tmp };
                    chunk.embed_gather_sharded(dev, token_ids, dst, batch, row_off, c_rows);
                    if ci > 0 {
                        crate::arch::add_inplace(dev, out, &tmp, len);
                    }
                    row_off += c_rows;
                }
            }
            Self::Q4_0SoA { .. }
            | Self::Q4KDirect { .. }
            | Self::Q6KDirect { .. }
            | Self::UProg24 { .. }
            | Self::U2I8 { .. }
            | Self::U2I8_64 { .. }
            | Self::U3Sliced { .. }
            | Self::USpq3Ldlq { .. }
            | Self::URes24 { .. }
            | Self::UProg45 { .. }
            | Self::UProg46 { .. }
            | Self::U8H { .. } => {
                panic!("unsupported embedding dtype {:?}", self.dtype());
            }
        }
    }
}
