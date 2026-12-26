use super::super::*;

use crate::kernels::{Device, GpuBuffer, gemm, gemv, moe, quant};

impl WeightMatrix {
    /// Q4_K SoA prefill DP4A dispatch (`DUBU_Q4K_PREFILL_DP4A=1` or default on validated
    /// gemma4, Adreno wgpu only; `=2` exact fallback bypasses this path). Quantizes the
    /// activation to Q8_1 + integer sums when `quantize_x`, then launches the
    /// `dot4I8Packed` tile GEMM. Returns false when the mode/predicate/shape/site gate fails.
    #[allow(clippy::too_many_arguments)]
    fn try_q4k_soa_dp4a_prefill(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
        site: gemm::Q4kPrefillSite,
        quantize_x: bool,
    ) -> bool {
        let Self::Q4KSoA {
            qs,
            scales_mins,
            rows,
            cols,
        } = self
        else {
            return false;
        };
        if !gemm::q4k_prefill_dp4a_site_allowed(site) {
            return false;
        }
        if !gemm::q4k_prefill_dp4a_ready(
            dev,
            batch,
            *rows,
            *cols,
            qs.len,
            scales_mins.len,
            x.len,
            x_q8_qs.len,
            x_q8_scales.len,
            x_q8_sums.len,
            site,
        ) {
            return false;
        }
        if quantize_x {
            moe::quantize_f32_to_q8_1_sums(dev, x, x_q8_qs, x_q8_scales, x_q8_sums, batch * *cols);
        }
        gemm::gemm_q4k_soa_dp4a(
            dev,
            qs,
            scales_mins,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            out,
            Some(partial_scratch),
            batch,
            *rows,
            *cols,
        )
    }

    /// Dispatch linear projection using `Q8_1` activation quantization for `Q8_0` weights
    /// on `batch == 1` (`dp4a` GEMV) and `batch > gemv_max` (WMMA / Split-K `dp4a` GEMM),
    /// and for `Q4_K` SoA weights on prefill when `DUBU_Q4K_PREFILL_DP4A` enables it on
    /// Adreno wgpu (explicit `=1`, or model-gated default on validated gemma4).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear_with_q8_1(
                dev,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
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
                chunk.linear_with_q8_1(
                    dev,
                    x,
                    &tmp,
                    partial_scratch,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    batch,
                );
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if self.try_q4k_soa_dp4a_prefill(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
            gemm::Q4kPrefillSite::unspecified(),
            true,
        ) {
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
            quant::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, batch * *cols);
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
            quant::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, *cols);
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
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch linear projection using online FWHT + `Q8_1_BlockSum` for UMA formats when
    /// `batch == 1` on `dp4a` targets, falling back cleanly to [`Self::linear_with_q8_1`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_blocksum(
        &self,
        dev: &Device,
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
            quant::fwht_rows_block32_q8_1_blocksum(dev, x, x_q8_qs, x_q8_scales, x_q8_sums, cols);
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
        self.linear_with_q8_1(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
        );
    }

    /// Prefill entry for paths that normally call [`Self::linear`] (e.g. the Qwen3 standard
    /// transformer): dispatches the Q4_K SoA DP4A prefill GEMM when `DUBU_Q4K_PREFILL_DP4A`
    /// enables it (or on the validated gemma4 default) on Adreno wgpu, otherwise falls
    /// back to `linear` unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4k_dp4a_prefill(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
        site: gemm::Q4kPrefillSite,
    ) {
        if self.try_q4k_soa_dp4a_prefill(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
            site,
            true,
        ) {
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Reuse precomputed `(x_q8_qs, x_q8_scales, x_q8_sums)` for paired UMA projections at `batch == 1`,
    /// falling back to [`Self::linear_with_q8_1_reuse_x`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x_blocksum(
        &self,
        dev: &Device,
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
        self.linear_with_q8_1_reuse_x(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
        );
    }

    /// Dispatch linear projection like [`Self::linear_with_q8_1`], reusing pre-quantized `(x_q8_qs, x_q8_scales, x_q8_sums)`
    /// for `batch > dense_gemv_max_batch` (avoiding duplicate `Q8_1` quantization across paired projections).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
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
                x_q8_sums,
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
                    x_q8_sums,
                    batch,
                );
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if self.try_q4k_soa_dp4a_prefill(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
            gemm::Q4kPrefillSite::unspecified(),
            false,
        ) {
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
        self.linear_with_q8_1(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
        );
    }

    /// Verify-path variant of [`Self::linear_with_q8_1_blocksum`]: for `UProg45` / `UProg46`
    /// verify batches it quantizes the FWHT activation and runs the bit-exact batched
    /// `Q8_1_BlockSum` GEMV whose rows match the `batch == 1` decode projection. All other
    /// formats and batches keep the existing dispatch unchanged.
    pub fn linear_with_q8_1_blocksum_verify(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        let rows = self.rows();
        let q8_words = (batch * cols / 4).next_multiple_of(4);
        let q8_blocks = batch * (cols / 32);
        if batch > 1
            && self.supports_batched_fwht_q8_1_blocksum(dev, batch)
            && x.len >= batch * cols
            && out.len >= batch * rows
            && x_q8_qs.len >= q8_words
            && x_q8_scales.len >= q8_blocks
            && x_q8_sums.len >= q8_blocks
        {
            quant::fwht_rows_block32_q8_1_blocksum(
                dev,
                x,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                batch * cols,
            );
            if self.linear_prequantized_fwht_q8_1_blocksum_batched(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                batch,
            ) {
                return;
            }
        }
        self.linear_with_q8_1_blocksum(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
        );
    }

    /// Verify-path variant of [`Self::linear_with_q8_1_reuse_x_blocksum`]: reuses the pre-FWHT
    /// `Q8_1_BlockSum` activation written by the preceding verify projection and runs the
    /// bit-exact batched GEMV for `UProg45` / `UProg46`; other formats keep the existing dispatch.
    pub fn linear_with_q8_1_reuse_x_blocksum_verify(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        let rows = self.rows();
        let q8_words = (batch * cols / 4).next_multiple_of(4);
        let q8_blocks = batch * (cols / 32);
        if batch > 1
            && self.supports_batched_fwht_q8_1_blocksum(dev, batch)
            && out.len >= batch * rows
            && x_q8_qs.len >= q8_words
            && x_q8_scales.len >= q8_blocks
            && x_q8_sums.len >= q8_blocks
            && self.linear_prequantized_fwht_q8_1_blocksum_batched(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                batch,
            )
        {
            return;
        }
        self.linear_with_q8_1_reuse_x_blocksum(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
        );
    }

    /// Dispatch linear projection on an ALREADY block-32 FWHT-rotated activation `x_rot`.
    /// For non-FWHT weight formats, callers must pass unrotated input via [`Self::linear`].
    pub fn linear_pre_fwht(
        &self,
        dev: &Device,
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
                    quant::gemv_uprog24_full(
                        dev, plane_hi, plane_lo, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    quant::gemm_uprog24_full(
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
                    crate::kernels::quant::gemv_u2_i8(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    crate::kernels::quant::gemm_u2_i8(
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
                    crate::kernels::quant::gemv_u2_i8_64(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    crate::kernels::quant::gemm_u2_i8_64(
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
                    crate::kernels::quant::gemv_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    crate::kernels::quant::gemm_u3_sliced(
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
                    crate::kernels::quant::gemv_uspq3_ldlq(
                        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, *rows, *cols,
                    );
                } else {
                    crate::kernels::quant::gemm_uspq3_ldlq(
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
                    crate::kernels::quant::gemv_ures24(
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
                    crate::kernels::quant::gemm_ures24(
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
                    crate::kernels::quant::gemv_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    crate::kernels::quant::gemm_uprog45(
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
                    crate::kernels::quant::gemv_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, *rows, *cols, 6,
                    );
                } else {
                    crate::kernels::quant::gemm_uprog46(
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
                    crate::kernels::quant::gemv_u8_h(dev, qs, scales, x_rot, out, *rows, *cols);
                } else {
                    crate::kernels::quant::gemm_u8_h(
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
        dev: &Device,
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
                    quant::gemv_uprog24_draft(dev, plane_hi, scales, x_rot, out, *rows, *cols);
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
                    crate::kernels::quant::gemv_u3_sliced(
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
                    crate::kernels::quant::gemv_ures24_draft(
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
                    crate::kernels::quant::gemv_uprog45(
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
                    crate::kernels::quant::gemv_uprog46(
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
    /// an active [`crate::npu::NpuSession`].
    /// Falls back transparently to CubeCL GPU kernels on any mismatch or runtime error.
    pub fn linear_maybe_npu(
        &self,
        dev: &Device,
        npu: Option<&crate::npu::NpuSession>,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::models::npu_bridge::try_linear_npu(dev, session, self, x, out, batch, false)
        {
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch linear projection with NPU offload, Q4_K SoA DP4A prefill dispatch, and
    /// fallback to [`Self::linear`] (used by the standard prefill layer path).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4k_dp4a_prefill_maybe_npu(
        &self,
        dev: &Device,
        npu: Option<&crate::npu::NpuSession>,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
        site: gemm::Q4kPrefillSite,
    ) {
        if let Some(session) = npu
            && crate::models::npu_bridge::try_linear_npu(dev, session, self, x, out, batch, false)
        {
            return;
        }
        self.linear_q4k_dp4a_prefill(
            dev,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            batch,
            site,
        );
    }

    /// Dispatch pre-FWHT linear projection `out = x_rot * W^T`, optionally offloading compute-bound
    /// prefill projections through an active [`crate::npu::NpuSession`].
    pub fn linear_pre_fwht_maybe_npu(
        &self,
        dev: &Device,
        npu: Option<&crate::npu::NpuSession>,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::models::npu_bridge::try_linear_npu(
                dev, session, self, x_rot, out, batch, true,
            )
        {
            return;
        }
        self.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
    }
}
