use std::sync::atomic::Ordering;
use std::time::Instant;

use dubu_core::core::{DType, NpuBackendKind, NpuMode};

use super::helpers::{ZeroCopyGemmStatus, is_numerical_guard_error, npu_profile_enabled};
use super::session::NpuSession;

impl NpuSession {
    pub fn compute_m_split(
        &self,
        dtype: DType,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(usize, usize)> {
        if batch < 2
            || !self.config.parallel_split
            || !self.should_parallel_split_gemm(dtype, batch, rows, cols)
        {
            return None;
        }
        let cal = self.calibration_snapshot();
        let g_gf = cal.gpu_prefill_gflops.max(1.0);
        let n_gf = cal.npu_prefill_gflops;
        if !n_gf.is_finite() || n_gf <= 0.0 {
            return None;
        }
        let align = match self.capability.backend {
            NpuBackendKind::AmdXrt => 64usize,
            NpuBackendKind::QualcommQnnHtp | NpuBackendKind::IntelOpenVino => 32usize,
            _ => 16usize,
        };
        if batch < 2 * align {
            return None;
        }
        let max_npu = ((batch - 1) / align) * align;
        if max_npu < align {
            return None;
        }
        let npu_share = n_gf / (g_gf + n_gf);
        let raw_npu = ((batch as f64) * npu_share).round() as usize;
        let m_npu = ((raw_npu / align) * align).clamp(align, max_npu);
        if m_npu == 0 || m_npu >= batch {
            return None;
        }
        let m_gpu = batch - m_npu;
        let flop_per_tok = 2.0 * (rows as f64) * (cols as f64);
        let t_gpu_only_us = (flop_per_tok * (batch as f64)) / (g_gf * 1.0e3);
        let t_gpu_slice_us = (flop_per_tok * (m_gpu as f64)) / (g_gf * 1.0e3);
        let t_npu_slice_us =
            cal.handoff_overhead_us + (flop_per_tok * (m_npu as f64)) / (n_gf * 1.0e3);
        let eta =
            if cal.concurrent_contention_eta.is_finite() && cal.concurrent_contention_eta > 0.0 {
                cal.concurrent_contention_eta.clamp(0.1, 1.0)
            } else {
                1.0
            };
        let t_split_us = t_gpu_slice_us.max(t_npu_slice_us) / eta;
        if self.config.mode == NpuMode::Prefill
            || t_split_us * self.config.effective_min_speedup_ratio() < t_gpu_only_us
        {
            Some((m_gpu, m_npu))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_q8_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Option<Vec<f32>> {
        if !self.should_offload_prefill_gemm(DType::Q8_0, batch, rows, cols) {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_q8_0_soa(
            qs_u32,
            scales_u32,
            x_f32,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("q8_0 gemm fallback: {e}"));
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_q4_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    ) -> Option<Vec<f32>> {
        if !self.should_offload_prefill_gemm(DType::Q4_0, batch, rows, cols) {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_q4_0_soa(
            qs_u32,
            scales_u32,
            x_f32,
            batch,
            rows,
            cols,
            scales_per_row_u32,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("q4_0 gemm fallback: {e}"));
                None
            }
        }
    }

    fn run_f16_gemm_internal(
        &self,
        split: bool,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_f16_gemm() {
            return None;
        }
        let allowed = if split {
            self.should_parallel_split_gemm(DType::F16, batch, rows, cols)
        } else {
            self.should_offload_prefill_gemm(DType::F16, batch, rows, cols)
        };
        if !allowed {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_f16_weights(x_f32, w_kn_f16, batch, cols, rows) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=gemm_f16 split={split} [{batch}x{cols}x{rows}] total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                if is_numerical_guard_error(&e.to_string()) {
                    self.record_numerical_decline(format!("f16 gemm guard decline: {e}"));
                } else {
                    self.record_fallback(format!("f16 gemm fallback: {e}"));
                }
                None
            }
        }
    }

    /// Attempt zero-copy GPU-buffer GEMM execution distinguishing numerical guard declines
    /// from backend unavailability (prevents wasted GPU->CPU readback after outlier guard trips).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_gpu_buffers_ex(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> ZeroCopyGemmStatus {
        if !self.should_offload_prefill_gemm(DType::F16, batch, rows, cols) {
            return ZeroCopyGemmStatus::Unavailable;
        }
        let Some(_guard) = self.try_acquire_job() else {
            return ZeroCopyGemmStatus::Unavailable;
        };
        let Some(exec) = self.gemm_executor.as_ref() else {
            return ZeroCopyGemmStatus::Unavailable;
        };
        let t0 = Instant::now();
        let before = exec.zero_copy_profile();
        let status = exec.try_gemm_gpu_buffers_ex(dev, x, out, w_kn_f16, batch, cols, rows);
        if status == ZeroCopyGemmStatus::Executed {
            let us = t0.elapsed().as_micros() as u64;
            let after = exec.zero_copy_profile();
            let d_pack = after.1.saturating_sub(before.1);
            let d_exec = after.2.saturating_sub(before.2);
            let d_unpack = after.3.saturating_sub(before.3);
            if after.0 > before.0 {
                self.record_zero_copy_op(d_pack, d_exec, d_unpack);
            } else {
                self.record_zero_copy_op(0, us, 0);
            }
            self.consecutive_fallbacks.store(0, Ordering::Release);
            self.prefill_us.fetch_add(us, Ordering::Relaxed);
            self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
            if us > 0 {
                let gf =
                    (2.0 * (batch as f64) * (rows as f64) * (cols as f64)) / ((us as f64) * 1.0e3);
                self.measured_gflops_bits
                    .store(gf.to_bits(), Ordering::Relaxed);
            }
        } else if status == ZeroCopyGemmStatus::NumericalDecline {
            self.record_numerical_decline("zero-copy bfp16ebs8 GPU outlier guard triggered");
        }
        status
    }

    /// Attempt zero-copy GPU-buffer GEMM execution (no host activation round-trip) when the
    /// active backend implements it (e.g., AMD XDNA 2 HIP `dma-buf` / `hipHostRegister`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_gpu_buffers(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<bool> {
        match self.try_gemm_gpu_buffers_ex(dev, x, out, w_kn_f16, batch, rows, cols) {
            ZeroCopyGemmStatus::Executed => Some(true),
            ZeroCopyGemmStatus::NumericalDecline => Some(false),
            ZeroCopyGemmStatus::Unavailable => None,
        }
    }

    /// Execute an `f32 x f16` GEMM (`out[batch, rows] = x[batch, cols] * W_kn[cols, rows]`)
    /// on the active NPU executor when prefill offload policy permits.
    pub fn try_gemm_f32_with_f16_weights(
        &self,
        dtype: DType,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        let _ = dtype;
        self.run_f16_gemm_internal(false, x_f32, w_kn_f16, batch, rows, cols)
    }

    /// Execute an `f32 x f16` GEMM on the NPU for a concurrent GPU||NPU split branch.
    pub fn try_gemm_f32_with_f16_weights_split(
        &self,
        dtype: DType,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        let _ = dtype;
        self.run_f16_gemm_internal(true, x_f32, w_kn_f16, batch, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dual_f16_gemm_internal(
        &self,
        split: bool,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if !self.supports_f16_gemm() {
            return None;
        }
        let allowed = if split {
            self.should_parallel_split_gemm(DType::F16, batch, rows * 2, cols)
        } else {
            self.should_offload_prefill_gemm(DType::F16, batch, rows * 2, cols)
        };
        if !allowed {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_dual_f32_with_f16_weights(x_f32, w0_kn_f16, w1_kn_f16, batch, cols, rows) {
            Ok((y0, y1)) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(2, Ordering::Relaxed);
                if npu_profile_enabled() && us > 0 {
                    let gf = (4.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    eprintln!(
                        "[dubu-npu-profile] backend={} op=dual_gemm_f16 split={split} [{batch}x{cols}x{rows}] total={us}us tflops={:.2}",
                        exec.name(),
                        gf / 1000.0
                    );
                }
                Some((y0, y1))
            }
            Err(e) => {
                if is_numerical_guard_error(&e.to_string()) {
                    self.record_numerical_decline(format!("dual f16 gemm guard decline: {e}"));
                } else {
                    self.record_fallback(format!("dual f16 gemm fallback: {e}"));
                }
                None
            }
        }
    }

    /// Execute two projections sharing input `x_f32[batch, cols]` on the NPU (e.g. `Gate` + `Up`).
    pub fn try_gemm_dual_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.run_dual_f16_gemm_internal(false, x_f32, w0_kn_f16, w1_kn_f16, batch, rows, cols)
    }

    /// Execute two shared-input projections on the NPU for a concurrent MoE/shared-expert split.
    pub fn try_gemm_dual_f32_with_f16_weights_split(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.run_dual_f16_gemm_internal(true, x_f32, w0_kn_f16, w1_kn_f16, batch, rows, cols)
    }

    /// Returns `true` when the active executor supports native quantized weight graphs (`Q4_0` / `Q8_0`).
    pub fn supports_quantized_gemm(&self, dtype: DType) -> bool {
        self.gemm_executor
            .as_ref()
            .is_some_and(|e| e.supports_quantized_gemm(dtype))
    }

    /// Execute `out[batch, rows] = x[batch, cols] * dequant(W_q4)^T` on the active NPU executor
    /// when prefill offload policy and executor support permit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_f32_with_q4_weights(
        &self,
        x_f32: &[f32],
        w_q4_packed: &[u8],
        w_scales_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_quantized_gemm(DType::Q4_0)
            || !self.should_offload_prefill_gemm(DType::Q4_0, batch, rows, cols)
        {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_q4_weights(
            x_f32,
            w_q4_packed,
            w_scales_f16,
            batch,
            cols,
            rows,
            block_size,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                self.quant_ops.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=quant_q4_gemm [{batch}x{cols}x{rows}] bs={block_size} total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("quant Q4 gemm fallback: {e}"));
                None
            }
        }
    }

    /// Execute `out[batch, rows] = x[batch, cols] * dequant(W_q8)^T` on the active NPU executor
    /// when prefill offload policy and executor support permit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_f32_with_q8_weights(
        &self,
        x_f32: &[f32],
        w_q8: &[i8],
        w_scales_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_quantized_gemm(DType::Q8_0)
            || !self.should_offload_prefill_gemm(DType::Q8_0, batch, rows, cols)
        {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_q8_weights(
            x_f32,
            w_q8,
            w_scales_f16,
            batch,
            cols,
            rows,
            block_size,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                self.quant_ops.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=quant_q8_gemm [{batch}x{cols}x{rows}] bs={block_size} total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("quant Q8 gemm fallback: {e}"));
                None
            }
        }
    }
}
