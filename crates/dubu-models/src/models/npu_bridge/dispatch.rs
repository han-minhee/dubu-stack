//! Unified GPU||NPU linear dispatch (`M`-split, single GEMM, and dual-branch overlap).

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use crate::models::scratch::WeightMatrix;
use dubu_core::core::{DType, NpuBackendKind, NpuCalibration, NpuMode};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_npu::npu::{NpuSession, ZeroCopyGemmStatus};

use super::cache::{
    QuantWeightPayload, get_cached_kn_f16, get_cached_quant_payload, quant_graphs_enabled,
    weight_cache_key,
};
use super::read_x_for_npu;

struct NpuSliceScratch {
    device_token: Weak<AtomicU64>,
    x_gpu: GpuBuffer,
    out_gpu: GpuBuffer,
    x_npu: GpuBuffer,
    out_npu: GpuBuffer,
}

fn with_m_split_scratch<R>(
    dev: &Device,
    x_gpu_len: usize,
    out_gpu_len: usize,
    x_npu_len: usize,
    out_npu_len: usize,
    f: impl FnOnce(GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer) -> R,
) -> R {
    static SCRATCH: OnceLock<Mutex<Option<NpuSliceScratch>>> = OnceLock::new();
    let pool = SCRATCH.get_or_init(|| Mutex::new(None));
    // Hold the mutex guard across the entire M-split execution so concurrent callers never alias
    // the same GPU scratch views. Fall back to fresh owned buffers under active contention.
    if let Ok(mut guard) = pool.try_lock() {
        let reuse = guard.as_ref().is_some_and(|s| {
            s.device_token
                .upgrade()
                .is_some_and(|arc| Arc::ptr_eq(&arc, &dev.launch_count))
        });
        if !reuse {
            *guard = Some(NpuSliceScratch {
                device_token: Arc::downgrade(&dev.launch_count),
                x_gpu: dev.empty_f32(x_gpu_len.next_power_of_two()),
                out_gpu: dev.empty_f32(out_gpu_len.next_power_of_two()),
                x_npu: dev.empty_f32(x_npu_len.max(1).next_power_of_two()),
                out_npu: dev.empty_f32(out_npu_len.max(1).next_power_of_two()),
            });
        }
        if let Some(s) = guard.as_mut() {
            if s.x_gpu.len < x_gpu_len {
                s.x_gpu = dev.empty_f32(x_gpu_len.next_power_of_two());
            }
            if s.out_gpu.len < out_gpu_len {
                s.out_gpu = dev.empty_f32(out_gpu_len.next_power_of_two());
            }
            if s.x_npu.len < x_npu_len {
                s.x_npu = dev.empty_f32(x_npu_len.max(1).next_power_of_two());
            }
            if s.out_npu.len < out_npu_len {
                s.out_npu = dev.empty_f32(out_npu_len.max(1).next_power_of_two());
            }
            let xg = s.x_gpu.slice_elems(0, x_gpu_len);
            let og = s.out_gpu.slice_elems(0, out_gpu_len);
            let xn = s.x_npu.slice_elems(0, x_npu_len.max(1));
            let on = s.out_npu.slice_elems(0, out_npu_len.max(1));
            return f(xg, og, xn, on);
        }
    }
    f(
        dev.empty_f32(x_gpu_len),
        dev.empty_f32(out_gpu_len),
        dev.empty_f32(x_npu_len.max(1)),
        dev.empty_f32(out_npu_len.max(1)),
    )
}

#[inline]
fn run_gpu_linear(
    dev: &Device,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) {
    if x_is_pre_fwht {
        weight.linear_pre_fwht(dev, x, out, partial_scratch, batch);
    } else {
        weight.linear(dev, x, out, partial_scratch, batch);
    }
}

/// Fast non-blocking predicate returning `true` only when `linear_pair_gpu_npu` or
/// `dispatch_linear_gpu_npu` would actually attempt NPU execution for `w_b` at `batch`
/// (returns `false` on cold non-blocking `NpuMode::Auto` cache misses, circuit open, or
/// ineligible shapes so callers keep fused GPU kernels and exact `off` parity).
#[inline]
pub fn will_dispatch_pair_npu(npu: Option<&NpuSession>, w_b: &WeightMatrix, batch: usize) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if batch <= 1 || !session.supports_f16_gemm() || session.is_circuit_open() {
        return false;
    }
    let wkey = weight_cache_key(w_b);
    if session.is_weight_rejected(wkey) {
        return false;
    }
    let eligible = session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
        || session.should_offload_prefill_gemm(DType::F16, batch, w_b.rows(), w_b.cols());
    if !eligible {
        return false;
    }
    if session.should_use_nonblocking_weight_cache() {
        return session
            .get_cached_f16_object_if_ready(dubu_core::objects::ObjectId(wkey))
            .is_some();
    }
    true
}

/// Fast non-blocking predicate returning `true` only when `dispatch_linear_gpu_npu` would
/// actually attempt NPU execution for `weight` at `batch`.
#[inline]
pub fn will_dispatch_weight_npu(
    npu: Option<&NpuSession>,
    weight: &WeightMatrix,
    batch: usize,
) -> bool {
    will_dispatch_pair_npu(npu, weight, batch)
}

/// Unified single-projection GPU||NPU entry point: attempts token-dimension `M`-split first,
/// then full NPU offload, and returns `false` when the caller should run GPU-only.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_linear_gpu_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    try_linear_m_split_gpu_npu(
        dev,
        Some(session),
        weight,
        x,
        out,
        partial_scratch,
        batch,
        x_is_pre_fwht,
    ) || try_linear_npu(dev, session, weight, x, out, batch, x_is_pre_fwht)
}

/// Execute a single linear projection split along the token (`M`) dimension concurrently across
/// GPU (`[0..m_gpu]`) and NPU (`[m_gpu..batch]`) when calibrated throughput predicts overlap speedup.
/// Returns `true` when executed via `M`-split, or `false` so the caller falls through cleanly.
#[allow(clippy::too_many_arguments)]
pub fn try_linear_m_split_gpu_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if !session.supports_f16_gemm() || session.is_circuit_open() {
        return false;
    }
    let wkey = weight_cache_key(weight);
    if session.is_weight_rejected(wkey) {
        return false;
    }
    let rows = weight.rows();
    let cols = weight.cols();
    let zero_copy_capable =
        !(x_is_pre_fwht && weight.expects_fwht_input()) && session.supports_gpu_buffer_gemm();
    let split = if session.config.mode == dubu_core::core::NpuMode::Auto {
        session.plan_hetero_m_split(batch, rows, cols, zero_copy_capable)
    } else {
        session.compute_m_split(DType::F16, batch, rows, cols)
    };
    let Some((m_gpu, m_npu)) = split else {
        return false;
    };
    let Some(w_kn) = get_cached_kn_f16(dev, session, weight) else {
        return false;
    };
    with_m_split_scratch(
        dev,
        m_gpu * cols,
        m_gpu * rows,
        m_npu * cols,
        m_npu * rows,
        |x_gpu_slice, out_gpu_slice, x_npu_slice, out_npu_slice| {
            crate::models::arch::copy_slice(dev, x, &x_gpu_slice, 0, 0, m_gpu * cols);

            enum MSplitOutcome {
                ZeroCopy,
                Host(Vec<f32>),
                NumericalDecline,
                Failed,
            }

            let can_zero_copy = !(x_is_pre_fwht && weight.expects_fwht_input());
            if can_zero_copy {
                crate::models::arch::copy_slice(
                    dev,
                    x,
                    &x_npu_slice,
                    m_gpu * cols,
                    0,
                    m_npu * cols,
                );
                let _ = dev.sync();
                let outcome = std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        match session.try_gemm_gpu_buffers_ex(
                            dev,
                            &x_npu_slice,
                            &out_npu_slice,
                            &w_kn,
                            m_npu,
                            rows,
                            cols,
                        ) {
                            ZeroCopyGemmStatus::Executed => return MSplitOutcome::ZeroCopy,
                            ZeroCopyGemmStatus::NumericalDecline => {
                                return MSplitOutcome::NumericalDecline;
                            }
                            ZeroCopyGemmStatus::Unavailable => {}
                        }
                        let t_rd = Instant::now();
                        let x_npu = read_x_for_npu(dev, &x_npu_slice, m_npu, cols, false, false);
                        session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                        let Some(x_npu) = x_npu else {
                            return MSplitOutcome::Failed;
                        };
                        match session.try_gemm_f32_with_f16_weights_split(
                            weight.dtype(),
                            &x_npu,
                            &w_kn,
                            m_npu,
                            rows,
                            cols,
                        ) {
                            Some(res) => MSplitOutcome::Host(res),
                            None => MSplitOutcome::Failed,
                        }
                    });
                    run_gpu_linear(
                        dev,
                        weight,
                        &x_gpu_slice,
                        &out_gpu_slice,
                        partial_scratch,
                        m_gpu,
                        x_is_pre_fwht,
                    );
                    let _ = dev.sync();
                    h.join().unwrap_or(MSplitOutcome::Failed)
                });
                return match outcome {
                    MSplitOutcome::ZeroCopy => {
                        crate::models::arch::copy_slice(
                            dev,
                            &out_gpu_slice,
                            out,
                            0,
                            0,
                            m_gpu * rows,
                        );
                        crate::models::arch::copy_slice(
                            dev,
                            &out_npu_slice,
                            out,
                            0,
                            m_gpu * rows,
                            m_npu * rows,
                        );
                        session.record_concurrent_branch_op();
                        true
                    }
                    MSplitOutcome::Host(res_npu) => {
                        crate::models::arch::copy_slice(
                            dev,
                            &out_gpu_slice,
                            out,
                            0,
                            0,
                            m_gpu * rows,
                        );
                        let t_up = Instant::now();
                        dev.write_f32_inplace(&out_npu_slice, &res_npu);
                        crate::models::arch::copy_slice(
                            dev,
                            &out_npu_slice,
                            out,
                            0,
                            m_gpu * rows,
                            res_npu.len(),
                        );
                        session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                        session.record_concurrent_branch_op();
                        true
                    }
                    MSplitOutcome::NumericalDecline => {
                        run_gpu_linear(
                            dev,
                            weight,
                            &x_npu_slice,
                            &out_npu_slice,
                            partial_scratch,
                            m_npu,
                            x_is_pre_fwht,
                        );
                        crate::models::arch::copy_slice(
                            dev,
                            &out_gpu_slice,
                            out,
                            0,
                            0,
                            m_gpu * rows,
                        );
                        crate::models::arch::copy_slice(
                            dev,
                            &out_npu_slice,
                            out,
                            0,
                            m_gpu * rows,
                            m_npu * rows,
                        );
                        true
                    }
                    MSplitOutcome::Failed => false,
                };
            }

            let t_rd = Instant::now();
            let x_full = read_x_for_npu(
                dev,
                x,
                batch,
                cols,
                x_is_pre_fwht,
                weight.expects_fwht_input(),
            );
            session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
            let Some(x_full) = x_full else {
                return false;
            };
            let x_npu = &x_full[m_gpu * cols..batch * cols];

            let npu_res: Option<Vec<f32>> = std::thread::scope(|s| {
                let h = s.spawn(|| {
                    session.try_gemm_f32_with_f16_weights_split(
                        weight.dtype(),
                        x_npu,
                        &w_kn,
                        m_npu,
                        rows,
                        cols,
                    )
                });
                run_gpu_linear(
                    dev,
                    weight,
                    &x_gpu_slice,
                    &out_gpu_slice,
                    partial_scratch,
                    m_gpu,
                    x_is_pre_fwht,
                );
                let _ = dev.sync();
                h.join().ok().flatten()
            });
            let Some(res_npu) = npu_res else {
                return false;
            };
            crate::models::arch::copy_slice(dev, &out_gpu_slice, out, 0, 0, m_gpu * rows);
            let t_up = Instant::now();
            dev.write_f32_inplace(&out_npu_slice, &res_npu);
            crate::models::arch::copy_slice(
                dev,
                &out_npu_slice,
                out,
                0,
                m_gpu * rows,
                res_npu.len(),
            );
            session.record_handoff_us(t_up.elapsed().as_micros() as u64);
            session.record_concurrent_branch_op();
            true
        },
    )
}

/// Attempt to execute `out = x * weight^T` on the active [`NpuSession`], returning `true` if
/// NPU execution succeeded and wrote `out` back to GPU.
pub fn try_linear_npu(
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let rows = weight.rows();
    let cols = weight.cols();

    if !x_is_pre_fwht
        && quant_graphs_enabled()
        && matches!(
            weight,
            WeightMatrix::Q4_0SoA { .. } | WeightMatrix::Q8_0SoA { .. }
        )
        && session.supports_quantized_gemm(weight.dtype())
        && session.should_offload_prefill_gemm(weight.dtype(), batch, rows, cols)
        && let Some(payload) = get_cached_quant_payload(dev, session, weight)
    {
        let t_rd = Instant::now();
        let x_h = read_x_for_npu(dev, x, batch, cols, false, false);
        session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
        if let Some(x_h) = x_h {
            let res = match payload {
                QuantWeightPayload::Q4 {
                    q4_packed,
                    scales_f16,
                    block_size,
                } => session.try_gemm_f32_with_q4_weights(
                    &x_h,
                    &q4_packed,
                    &scales_f16,
                    batch,
                    rows,
                    cols,
                    block_size,
                ),
                QuantWeightPayload::Q8 {
                    q8,
                    scales_f16,
                    block_size,
                } => session.try_gemm_f32_with_q8_weights(
                    &x_h,
                    &q8,
                    &scales_f16,
                    batch,
                    rows,
                    cols,
                    block_size,
                ),
            };
            if let Some(res) = res {
                let t_up = Instant::now();
                let tmp = dev.create_f32(&res);
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                return true;
            }
        }
    }

    let check_dtype = if session.supports_f16_gemm() {
        DType::F16
    } else {
        weight.dtype()
    };
    if !session.should_offload_prefill_gemm(check_dtype, batch, rows, cols) {
        return false;
    }
    let cal = session.calibration_snapshot();
    let zero_copy_exec =
        !(x_is_pre_fwht && weight.expects_fwht_input()) && session.supports_gpu_buffer_gemm();
    if !npu_solo_beats_gpu(
        session.config.mode,
        &cal,
        zero_copy_exec,
        session.capability.backend,
        batch,
        rows,
        cols,
        false,
    ) {
        return false;
    }

    if session.supports_f16_gemm() {
        let wkey = weight_cache_key(weight);
        if session.is_weight_rejected(wkey) {
            return false;
        }
        let Some(w_kn) = get_cached_kn_f16(dev, session, weight) else {
            return false;
        };
        if !(x_is_pre_fwht && weight.expects_fwht_input()) {
            match session.try_gemm_gpu_buffers_ex(dev, x, out, &w_kn, batch, rows, cols) {
                ZeroCopyGemmStatus::Executed => return true,
                ZeroCopyGemmStatus::NumericalDecline => {
                    // Fast-skip wasted GPU->CPU readback when zero-copy outlier guard rejects.
                    if !session.is_circuit_open() {
                        session.mark_weight_rejected(wkey);
                    }
                    return false;
                }
                ZeroCopyGemmStatus::Unavailable => {}
            }
        }
        let t_rd = Instant::now();
        let x_h = read_x_for_npu(
            dev,
            x,
            batch,
            cols,
            x_is_pre_fwht,
            weight.expects_fwht_input(),
        );
        session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
        let Some(x_h) = x_h else {
            return false;
        };
        if let Some(res) =
            session.try_gemm_f32_with_f16_weights(weight.dtype(), &x_h, &w_kn, batch, rows, cols)
        {
            let t_up = Instant::now();
            let tmp = dev.create_f32(&res);
            crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
            session.record_handoff_us(t_up.elapsed().as_micros() as u64);
            return true;
        }
        if !session.is_circuit_open() {
            session.mark_weight_rejected(wkey);
        }
        return false;
    }

    if x_is_pre_fwht && weight.expects_fwht_input() {
        return false;
    }
    match weight {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            if let (Ok(qs_h), Ok(sc_h), Ok(x_h)) =
                (dev.read_u32(qs), dev.read_u32(scales), dev.read_f32(x))
                && let Some(res) = session.try_gemm_q8_0_soa(
                    &qs_h,
                    &sc_h,
                    &x_h,
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                )
            {
                let tmp = dev.create_f32(&res);
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                return true;
            }
        }
        WeightMatrix::Q4_0SoA {
            qs,
            scales,
            rows,
            cols,
            scales_per_row_u32,
        } => {
            if let (Ok(qs_h), Ok(sc_h), Ok(x_h)) =
                (dev.read_u32(qs), dev.read_u32(scales), dev.read_f32(x))
                && let Some(res) = session.try_gemm_q4_0_soa(
                    &qs_h,
                    &sc_h,
                    &x_h,
                    batch,
                    *rows,
                    *cols,
                    *scales_per_row_u32,
                )
            {
                let tmp = dev.create_f32(&res);
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                return true;
            }
        }
        _ => {}
    }
    false
}

/// Estimate host/interconnect handoff latency (µs) for an NPU GEMM call.
///
/// Only backends that implement direct GPU-buffer execution (`supports_gpu_buffer_gemm()`)
/// receive the low zero-copy estimate; host-staged backends (including CoreML `read_f32` ->
/// `create_f32` paths whose internal `IOSurface` is not shared with Metal) pay base dispatch
/// overhead plus activation I/O transfer cost.
pub(super) fn estimated_npu_handoff_us(
    zero_copy_exec: bool,
    backend: NpuBackendKind,
    cal: &NpuCalibration,
    batch: usize,
    cols: usize,
    rows: usize,
) -> f64 {
    if zero_copy_exec {
        return 20.0;
    }
    let base = if backend == NpuBackendKind::AppleCoreMl {
        cal.handoff_overhead_us.max(600.0)
    } else {
        cal.handoff_overhead_us.max(0.0)
    };
    let io_mb = ((batch.saturating_mul(cols.saturating_add(rows)) * 4) as f64) / (1024.0 * 1024.0);
    base + io_mb * 40.0
}

/// Returns `true` when solo NPU execution beats the GPU after accounting for handoff overhead
/// (or when `mode == NpuMode::Prefill` explicitly forces NPU offload).
#[allow(clippy::too_many_arguments)]
pub(super) fn npu_solo_beats_gpu(
    mode: NpuMode,
    cal: &NpuCalibration,
    zero_copy_exec: bool,
    backend: NpuBackendKind,
    batch: usize,
    rows: usize,
    cols: usize,
    dual: bool,
) -> bool {
    if mode == NpuMode::Prefill || cal.gpu_prefill_gflops <= 0.0 {
        return true;
    }
    if cal.npu_prefill_gflops <= 0.0 {
        return false;
    }
    let flops = (if dual { 4.0 } else { 2.0 }) * (batch as f64) * (rows as f64) * (cols as f64);
    let t_gpu_us = flops / (cal.gpu_prefill_gflops * 1.0e3);
    let out_rows = if dual { rows.saturating_mul(2) } else { rows };
    let handoff_us = estimated_npu_handoff_us(zero_copy_exec, backend, cal, batch, cols, out_rows);
    let t_npu_us = flops / (cal.npu_prefill_gflops * 1.0e3) + handoff_us;
    t_npu_us * 1.04 <= t_gpu_us
}

/// Dispatch a pair of linear projections (`w_a`, `w_b`) sharing input `x`:
/// - When `npu` is active, `parallel_split` is enabled, and GPU is competitive (`gpu_gflops >= 0.30 * npu_gflops`),
///   execute `w_a` on GPU concurrently with `w_b` on NPU inside `std::thread::scope`.
/// - When NPU strongly dominates GPU, fuse both through `try_gemm_dual_f32_with_f16_weights`
///   when shapes match, or offload each independently to NPU.
/// - Otherwise execute both on GPU cleanly.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair_gpu_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    w_a: &WeightMatrix,
    w_b: &WeightMatrix,
    x: &GpuBuffer,
    out_a: &GpuBuffer,
    out_b: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) {
    if let Some(session) = npu
        && session.supports_f16_gemm()
        && !session.is_circuit_open()
        && !session.is_weight_rejected(weight_cache_key(w_b))
        && (session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            || session.should_offload_prefill_gemm(DType::F16, batch, w_b.rows(), w_b.cols()))
    {
        let nonblocking_miss = session.should_use_nonblocking_weight_cache()
            && session
                .get_cached_f16_object_if_ready(dubu_core::objects::ObjectId(weight_cache_key(w_b)))
                .is_none();
        if nonblocking_miss {
            run_gpu_linear(dev, w_a, x, out_a, partial_scratch, batch, x_is_pre_fwht);
            run_gpu_linear(dev, w_b, x, out_b, partial_scratch, batch, x_is_pre_fwht);
            return;
        }
        let cal = session.calibration_snapshot();
        // Predict overlap wall time vs sequential GPU-only so slow host round-trips
        // (e.g. non-zero-copy ANE/QNN on small prompts) never regress prefill throughput.
        let can_zero_copy_pair =
            !(x_is_pre_fwht && w_b.expects_fwht_input()) && session.supports_gpu_buffer_gemm();
        let flop_b = 2.0 * (batch as f64) * (w_b.rows() as f64) * (w_b.cols() as f64);
        let flop_a = 2.0 * (batch as f64) * (w_a.rows() as f64) * (w_a.cols() as f64);
        let t_gpu_pair_us = if cal.gpu_prefill_gflops > 0.0 {
            (flop_a + flop_b) / (cal.gpu_prefill_gflops * 1.0e3)
        } else {
            0.0
        };
        let t_npu_branch_us = if cal.npu_prefill_gflops > 0.0 {
            let handoff_us = estimated_npu_handoff_us(
                can_zero_copy_pair,
                session.capability.backend,
                &cal,
                batch,
                w_b.cols(),
                w_b.rows(),
            );
            flop_b / (cal.npu_prefill_gflops * 1.0e3) + handoff_us
        } else {
            f64::INFINITY
        };
        let t_gpu_branch_us = if cal.gpu_prefill_gflops > 0.0 {
            flop_a / (cal.gpu_prefill_gflops * 1.0e3)
        } else {
            f64::INFINITY
        };
        let eta =
            if cal.concurrent_contention_eta.is_finite() && cal.concurrent_contention_eta > 0.0 {
                cal.concurrent_contention_eta.clamp(0.1, 1.0)
            } else {
                1.0
            };
        let t_overlap_us = t_gpu_branch_us.max(t_npu_branch_us) / eta;
        let overlap_beats_gpu = t_gpu_pair_us > 0.0 && t_overlap_us * 1.04 <= t_gpu_pair_us;
        let gpu_competitive = session.config.parallel_split
            && session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            && cal.gpu_prefill_gflops >= cal.npu_prefill_gflops * 0.30
            && overlap_beats_gpu;

        if gpu_competitive {
            if let Some(wb_kn) = get_cached_kn_f16(dev, session, w_b) {
                let can_zero_copy = !(x_is_pre_fwht && w_b.expects_fwht_input());
                if can_zero_copy && session.supports_gpu_buffer_gemm() {
                    let _ = dev.sync();
                    enum BranchOutcome {
                        ZeroCopy,
                        Host(Vec<f32>),
                        Failed,
                    }
                    let outcome = std::thread::scope(|s| {
                        let handle = s.spawn(|| {
                            match session.try_gemm_gpu_buffers_ex(
                                dev,
                                x,
                                out_b,
                                &wb_kn,
                                batch,
                                w_b.rows(),
                                w_b.cols(),
                            ) {
                                ZeroCopyGemmStatus::Executed => return BranchOutcome::ZeroCopy,
                                ZeroCopyGemmStatus::NumericalDecline => {
                                    return BranchOutcome::Failed;
                                }
                                ZeroCopyGemmStatus::Unavailable => {}
                            }
                            let t_rd = Instant::now();
                            let x_h = read_x_for_npu(dev, x, batch, w_b.cols(), false, false);
                            session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                            let Some(x_h) = x_h else {
                                return BranchOutcome::Failed;
                            };
                            match session.try_gemm_f32_with_f16_weights_split(
                                w_b.dtype(),
                                &x_h,
                                &wb_kn,
                                batch,
                                w_b.rows(),
                                w_b.cols(),
                            ) {
                                Some(res_b) => BranchOutcome::Host(res_b),
                                None => BranchOutcome::Failed,
                            }
                        });
                        run_gpu_linear(dev, w_a, x, out_a, partial_scratch, batch, x_is_pre_fwht);
                        let _ = dev.sync();
                        handle.join().unwrap_or(BranchOutcome::Failed)
                    });
                    match outcome {
                        BranchOutcome::ZeroCopy => {
                            session.record_concurrent_branch_op();
                            return;
                        }
                        BranchOutcome::Host(res_b) => {
                            let t_up = Instant::now();
                            dev.write_f32_inplace(out_b, &res_b);
                            session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                            session.record_concurrent_branch_op();
                            return;
                        }
                        BranchOutcome::Failed => {
                            run_gpu_linear(
                                dev,
                                w_b,
                                x,
                                out_b,
                                partial_scratch,
                                batch,
                                x_is_pre_fwht,
                            );
                            return;
                        }
                    }
                }
                let t_rd = Instant::now();
                let x_h = read_x_for_npu(
                    dev,
                    x,
                    batch,
                    w_b.cols(),
                    x_is_pre_fwht,
                    w_b.expects_fwht_input(),
                );
                session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                if let Some(x_h) = x_h {
                    let npu_res: Option<Vec<f32>> = std::thread::scope(|s| {
                        let handle = s.spawn(|| {
                            session.try_gemm_f32_with_f16_weights_split(
                                w_b.dtype(),
                                &x_h,
                                &wb_kn,
                                batch,
                                w_b.rows(),
                                w_b.cols(),
                            )
                        });
                        run_gpu_linear(dev, w_a, x, out_a, partial_scratch, batch, x_is_pre_fwht);
                        let _ = dev.sync();
                        handle.join().ok().flatten()
                    });
                    if let Some(res_b) = npu_res {
                        let t_up = Instant::now();
                        dev.write_f32_inplace(out_b, &res_b);
                        session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                        session.record_concurrent_branch_op();
                        return;
                    }
                    run_gpu_linear(dev, w_b, x, out_b, partial_scratch, batch, x_is_pre_fwht);
                    return;
                }
            }
        } else if session.should_offload_prefill_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            && npu_solo_beats_gpu(
                session.config.mode,
                &cal,
                false,
                session.capability.backend,
                batch,
                w_a.rows(),
                w_a.cols(),
                true,
            )
            && w_a.rows() == w_b.rows()
            && w_a.cols() == w_b.cols()
            && w_a.expects_fwht_input() == w_b.expects_fwht_input()
            && let Some(wa_kn) = get_cached_kn_f16(dev, session, w_a)
            && let Some(wb_kn) = get_cached_kn_f16(dev, session, w_b)
            && let Some(x_h) = read_x_for_npu(
                dev,
                x,
                batch,
                w_a.cols(),
                x_is_pre_fwht,
                w_a.expects_fwht_input(),
            )
            && let Some((res_a, res_b)) = session.try_gemm_dual_f32_with_f16_weights(
                &x_h,
                &wa_kn,
                &wb_kn,
                batch,
                w_a.rows(),
                w_a.cols(),
            )
        {
            let tmp_a = dev.create_f32(&res_a);
            let tmp_b = dev.create_f32(&res_b);
            crate::models::arch::copy_slice(dev, &tmp_a, out_a, 0, 0, res_a.len());
            crate::models::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
            return;
        }
    }

    if x_is_pre_fwht {
        w_a.linear_pre_fwht_maybe_npu(dev, npu, x, out_a, partial_scratch, batch);
        w_b.linear_pre_fwht_maybe_npu(dev, npu, x, out_b, partial_scratch, batch);
    } else {
        w_a.linear_maybe_npu(dev, npu, x, out_a, partial_scratch, batch);
        w_b.linear_maybe_npu(dev, npu, x, out_b, partial_scratch, batch);
    }
}
