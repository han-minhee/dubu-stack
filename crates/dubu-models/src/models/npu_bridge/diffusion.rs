//! Unified GPU||NPU linear and FFN dispatcher for native diffusion models
//! (`flux3_klein`, `krea2_turbo`, `magi2`, `minimax_h3`).
//!
//! Shares the exact same `NpuSession` bounded `HostFp16WeightCache`, zero-copy fast path,
//! numerical guard decline handling, and power-Pareto gating as LLM execution.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use dubu_core::core::DType;
use dubu_core::objects::ObjectId;
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_npu::npu::{NpuSession, ZeroCopyGemmStatus};

use super::cache::{raw_buf_cache_key, transpose_f32_rows_to_kn_f16};
use super::ffn::gelu_tanh_f32;

/// Fetch cached transposed `[K, N]` FP16 weights for a row-major FP32 diffusion weight buffer.
///
/// Honors `should_use_nonblocking_weight_cache()` (returns `None` on cold cache miss under
/// `NpuMode::Auto` so diffusion denoising never stalls on lazy CPU transposes).
pub fn get_cached_diffusion_f32_kn_f16(
    dev: &Device,
    session: &NpuSession,
    w_buf: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> Option<Arc<Vec<u16>>> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let key = raw_buf_cache_key(w_buf, rows, cols, 0xD1FF_0001);
    if session.should_use_nonblocking_weight_cache() {
        return session.get_cached_f16_object_if_ready(ObjectId(key));
    }
    let expected_bytes = (rows as u64).saturating_mul(cols as u64).saturating_mul(2);
    session
        .get_or_pin_f16_object(ObjectId(key), expected_bytes, || {
            let data = dev.read_f32(w_buf).map_err(|e| e.to_string())?;
            if data.len() < rows * cols {
                return Err("diffusion F32 weight buffer smaller than matrix".into());
            }
            Ok(transpose_f32_rows_to_kn_f16(
                &data[..rows * cols],
                rows,
                cols,
            ))
        })
        .ok()
        .flatten()
}

/// Pre-warm a slice of diffusion FP32 weight matrices `(buf, rows, cols)` into `session`'s
/// bounded FP16 weight cache.
pub fn prewarm_diffusion_f32_weights(
    dev: &Device,
    session: &NpuSession,
    weights: &[(&GpuBuffer, usize, usize)],
) -> usize {
    if !session.supports_f16_gemm() || session.is_circuit_open() {
        return 0;
    }
    let max_bytes = session
        .config
        .max_npu_ram_bytes
        .unwrap_or(2 * 1024 * 1024 * 1024);
    if max_bytes == 0 {
        return 0;
    }
    let mut warmed = 0usize;
    for &(w_buf, rows, cols) in weights {
        if rows == 0 || cols == 0 {
            continue;
        }
        let expected_bytes = (rows as u64).saturating_mul(cols as u64).saturating_mul(2);
        let key = raw_buf_cache_key(w_buf, rows, cols, 0xD1FF_0001);
        if session
            .get_cached_f16_object_if_ready(ObjectId(key))
            .is_some()
        {
            warmed += 1;
            continue;
        }
        if session
            .weight_cache_used_bytes()
            .saturating_add(expected_bytes)
            > max_bytes
        {
            break;
        }
        if let Ok(Some(_)) = session.get_or_pin_f16_object(ObjectId(key), expected_bytes, || {
            let data = dev.read_f32(w_buf).map_err(|e| e.to_string())?;
            if data.len() < rows * cols {
                return Err("diffusion F32 weight buffer smaller than matrix".into());
            }
            Ok(transpose_f32_rows_to_kn_f16(
                &data[..rows * cols],
                rows,
                cols,
            ))
        }) {
            warmed += 1;
        }
    }
    warmed
}

/// Attempt to execute a diffusion linear projection `out[batch, rows] = x[batch, cols] * W[rows, cols]^T`
/// on the active [`NpuSession`] using the shared zero-copy and host fallback paths.
///
/// Returns `true` when executed and written to `out`, or `false` so the caller runs its GPU kernel.
#[allow(clippy::too_many_arguments)]
pub fn try_diffusion_linear_f32_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    w_buf: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if batch <= 1
        || rows == 0
        || cols == 0
        || x.dtype != DType::F32
        || out.dtype != DType::F32
        || !session.supports_f16_gemm()
        || !session.should_offload_prefill_gemm(DType::F16, batch, rows, cols)
    {
        return false;
    }
    let wkey = raw_buf_cache_key(w_buf, rows, cols, 0xD1FF_0001);
    if session.is_weight_rejected(wkey) {
        return false;
    }
    let Some(w_kn) = get_cached_diffusion_f32_kn_f16(dev, session, w_buf, rows, cols) else {
        return false;
    };
    match session.try_gemm_gpu_buffers_ex(dev, x, out, &w_kn, batch, rows, cols) {
        ZeroCopyGemmStatus::Executed => return true,
        ZeroCopyGemmStatus::NumericalDecline => {
            if !session.is_circuit_open() {
                session.mark_weight_rejected(wkey);
            }
            return false;
        }
        ZeroCopyGemmStatus::Unavailable => {}
    }
    let t_rd = Instant::now();
    let Ok(mut x_h) = dev.read_f32(x) else {
        return false;
    };
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let need = batch * cols;
    if x_h.len() < need {
        return false;
    }
    x_h.truncate(need);
    if let Some(res) =
        session.try_gemm_f32_with_f16_weights(DType::F16, &x_h, &w_kn, batch, rows, cols)
    {
        let t_up = Instant::now();
        dev.write_f32_inplace(out, &res);
        session.record_handoff_us(t_up.elapsed().as_micros() as u64);
        return true;
    }
    if !session.is_circuit_open() {
        session.mark_weight_rejected(wkey);
    }
    false
}

/// Execute a diffusion gated FFN (`gate + up -> SwiGLU/GeGLU -> down`) in one NPU round-trip
/// when all three projections are cached/eligible. Returns `false` to fall back cleanly to GPU.
#[allow(clippy::too_many_arguments)]
pub fn try_diffusion_ffn_f32_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    gate_w: &GpuBuffer,
    up_w: &GpuBuffer,
    down_w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    inter: usize,
    use_geglu: bool,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if batch <= 1
        || hidden == 0
        || inter == 0
        || !session.supports_f16_gemm()
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter * 2, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, hidden, inter)
        || out.len < batch * hidden
    {
        return false;
    }
    let (Some(wg), Some(wu), Some(wd)) = (
        get_cached_diffusion_f32_kn_f16(dev, session, gate_w, inter, hidden),
        get_cached_diffusion_f32_kn_f16(dev, session, up_w, inter, hidden),
        get_cached_diffusion_f32_kn_f16(dev, session, down_w, hidden, inter),
    ) else {
        return false;
    };
    let t_rd = Instant::now();
    let Ok(mut x_h) = dev.read_f32(x) else {
        return false;
    };
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let need = batch * hidden;
    if x_h.len() < need {
        return false;
    }
    x_h.truncate(need);
    let Some((mut g_out, u_out)) =
        session.try_gemm_dual_f32_with_f16_weights(&x_h, &wg, &wu, batch, inter, hidden)
    else {
        return false;
    };
    if use_geglu {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| *g = gelu_tanh_f32(*g) * u);
    } else {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| {
                let gv = *g;
                *g = (gv / (1.0 + (-gv).exp())) * u;
            });
    }
    let Some(out_h) =
        session.try_gemm_f32_with_f16_weights(DType::F16, &g_out, &wd, batch, hidden, inter)
    else {
        return false;
    };
    let t_up = Instant::now();
    dev.write_f32_inplace(out, &out_h);
    session.record_handoff_us(t_up.elapsed().as_micros() as u64);
    session.record_fused_ffn_op();
    true
}

/// Dispatch a diffusion sibling projection pair `(w_a, w_b)` sharing input `x`:
/// when `npu` is active and `w_b` is cached/eligible, runs `w_b` on NPU concurrently with `w_a`
/// via the caller-provided GPU closure `run_a_on_gpu`. Returns `true` when `w_b` completed on NPU
/// (so the caller skips running `w_b` on GPU).
#[allow(clippy::too_many_arguments)]
pub fn try_diffusion_pair_split_gpu_npu<F>(
    dev: &Device,
    npu: Option<&NpuSession>,
    w_b_buf: &GpuBuffer,
    x: &GpuBuffer,
    out_b: &GpuBuffer,
    batch: usize,
    rows_b: usize,
    cols: usize,
    run_a_on_gpu: F,
) -> bool
where
    F: FnOnce(),
{
    let Some(session) = npu else {
        run_a_on_gpu();
        return false;
    };
    let cal = session.calibration_snapshot();
    let eta = if cal.concurrent_contention_eta.is_finite() && cal.concurrent_contention_eta > 0.0 {
        cal.concurrent_contention_eta.clamp(0.1, 1.0)
    } else {
        1.0
    };
    let overlap_viable = cal.gpu_prefill_gflops > 0.0
        && cal.npu_prefill_gflops > 0.0
        && (1.0 / cal.gpu_prefill_gflops).max(1.0 / cal.npu_prefill_gflops) / eta * 1.04
            <= 2.0 / cal.gpu_prefill_gflops;
    let eligible = session.supports_f16_gemm()
        && session.config.parallel_split
        && session.should_parallel_split_gemm(DType::F16, batch, rows_b, cols)
        && cal.gpu_prefill_gflops >= cal.npu_prefill_gflops * 0.30
        && overlap_viable;
    if !eligible {
        run_a_on_gpu();
        return false;
    }
    let Some(wb_kn) = get_cached_diffusion_f32_kn_f16(dev, session, w_b_buf, rows_b, cols) else {
        run_a_on_gpu();
        return false;
    };
    let t_rd = Instant::now();
    let Ok(mut x_h) = dev.read_f32(x) else {
        run_a_on_gpu();
        return false;
    };
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let need = batch * cols;
    if x_h.len() < need {
        run_a_on_gpu();
        return false;
    }
    x_h.truncate(need);
    let npu_res: Option<Vec<f32>> = std::thread::scope(|s| {
        let h = s.spawn(|| {
            session.try_gemm_f32_with_f16_weights_split(
                DType::F16,
                &x_h,
                &wb_kn,
                batch,
                rows_b,
                cols,
            )
        });
        run_a_on_gpu();
        let _ = dev.sync();
        h.join().ok().flatten()
    });
    if let Some(res_b) = npu_res {
        let t_up = Instant::now();
        dev.write_f32_inplace(out_b, &res_b);
        session.record_handoff_us(t_up.elapsed().as_micros() as u64);
        session.record_concurrent_branch_op();
        true
    } else {
        false
    }
}

/// Dispatch a diffusion [`GpuLinear`] backed by a standard `WeightMatrix` (`bias == None`,
/// `convrot_group_size == None`) through the unified GPU||NPU linear dispatcher.
/// Returns `true` when executed on NPU (or split GPU||NPU), or `false` to fall back to `lin.forward`.
pub fn try_diffusion_gpu_linear_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    lin: &crate::models::diffusion::gpu_ops::GpuLinear,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> bool {
    if batch <= 1 {
        return false;
    }
    if lin.bias.is_some() || lin.convrot_group_size.is_some() {
        tracing::debug!(
            target: "dubu::npu::diffusion",
            has_bias = lin.bias.is_some(),
            has_convrot = lin.convrot_group_size.is_some(),
            batch,
            "skipping NPU diffusion linear dispatch for biased/convrot layer"
        );
        return false;
    }
    let crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(ref w) = lin.backing else {
        return false;
    };
    super::dispatch::dispatch_linear_gpu_npu(dev, npu, w, x, out, partial_scratch, batch, false)
}

/// Dispatch a diffusion gated FFN backed by standard `WeightMatrix` [`GpuLinear`] layers in a
/// single NPU round-trip (one activation read, one output upload).
#[allow(clippy::too_many_arguments)]
pub fn try_diffusion_gpu_ffn_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    gate: &crate::models::diffusion::gpu_ops::GpuLinear,
    up: &crate::models::diffusion::gpu_ops::GpuLinear,
    down: &crate::models::diffusion::gpu_ops::GpuLinear,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    use_geglu: bool,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if batch <= 1
        || gate.bias.is_some()
        || up.bias.is_some()
        || down.bias.is_some()
        || gate.convrot_group_size.is_some()
        || up.convrot_group_size.is_some()
        || down.convrot_group_size.is_some()
    {
        return false;
    }
    let (
        crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(wg),
        crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(wu),
        crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(wd),
    ) = (&gate.backing, &up.backing, &down.backing)
    else {
        return false;
    };
    super::ffn::try_ffn_npu_fused_with_act(
        dev, session, wg, wu, wd, x, out, batch, false, use_geglu,
    )
}

/// Dispatch a diffusion sibling [`GpuLinear`] pair `(lin_a, lin_b)` sharing input `x` across
/// GPU||NPU when both are bias-free `WeightMatrix`-backed projections.
#[allow(clippy::too_many_arguments)]
pub fn try_diffusion_gpu_linear_pair_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    lin_a: &crate::models::diffusion::gpu_ops::GpuLinear,
    lin_b: &crate::models::diffusion::gpu_ops::GpuLinear,
    x: &GpuBuffer,
    out_a: &GpuBuffer,
    out_b: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if batch <= 1
        || lin_a.bias.is_some()
        || lin_b.bias.is_some()
        || lin_a.convrot_group_size.is_some()
        || lin_b.convrot_group_size.is_some()
    {
        return false;
    }
    let (
        crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(wa),
        crate::models::diffusion::gpu_ops::GpuLinearBacking::Matrix(wb),
    ) = (&lin_a.backing, &lin_b.backing)
    else {
        return false;
    };
    if !session.supports_f16_gemm()
        || (!session.should_parallel_split_gemm(DType::F16, batch, wb.rows(), wb.cols())
            && !session.should_offload_prefill_gemm(DType::F16, batch, wb.rows(), wb.cols()))
    {
        return false;
    }
    super::dispatch::linear_pair_gpu_npu(
        dev,
        Some(session),
        wa,
        wb,
        x,
        out_a,
        out_b,
        partial_scratch,
        batch,
        false,
    );
    true
}
