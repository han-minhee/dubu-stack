use super::*;

use dubu_kernels::kernels::{Device, GpuBuffer};

use crate::models::arch::dist_tp_allreduce_gpu_inplace;
use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::scratch::ExecutionScratch;

pub(super) fn tp_allreduce_x(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if let Some(d) = tp_dist
        && len > 0
    {
        let x_buf = scratch.x.clone();
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &x_buf, scratch, len)?;
    }
    Ok(())
}

/// Pure-FP16 HIPRTC Wave32 `64x128_bk64` WMMA dispatch for Muse-Glimmer prefill (`batch >= 32`).
/// Bypasses slower CubeCL `K=32` WMMA while preserving exact FP16 precision (no Q8_1 drift basin).
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub(super) fn try_muse_hiprtc_fp16_linear_pre_fwht(
    dev: &Device,
    mat: &WeightMatrix,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if batch < 32 {
            return false;
        }
        match mat {
            WeightMatrix::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_uprog24_128x128(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_uprog24_64x128(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    )
            }
            WeightMatrix::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 3,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 3,
                    )
            }
            WeightMatrix::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, *rows, *cols, 4,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, *rows, *cols, 4,
                    )
            }
            WeightMatrix::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 1,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 1,
                    )
            }
            WeightMatrix::U8H {
                qs,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, qs, qs, scales, scales, x_rot, out, batch, *rows, *cols, 5,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, qs, qs, scales, scales, x_rot, out, batch, *rows, *cols, 5,
                    )
            }
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

/// Fused B=1 HIPRTC `gate + up + SwiGLU + FWHT-32 + Q8_1_BlockSum` GEMV directly into `out_q8_*`.
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_muse_hiprtc_b1_gate_up_swiglu_fwht_q8_1(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if !dev.recipe_fused_gate_up_b1() {
            return false;
        }
        match (gate, up) {
            (
                WeightMatrix::UProg24 {
                    plane_hi: g_hi,
                    plane_lo: g_lo,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg24 {
                    plane_hi: u_hi,
                    plane_lo: u_lo,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_hi, g_lo, g_sc, u_hi, u_lo, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
            (
                WeightMatrix::UProg45 {
                    plane_b4: g_b4,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg45 {
                    plane_b4: u_b4,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_b4, g_b1, g_sc, u_b4, u_b1, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
            (
                WeightMatrix::UProg46 {
                    plane_b4: g_b4,
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg46 {
                    plane_b4: u_b4,
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_b4, g_b2, g_sc, u_b4, u_b2, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

/// Fused B=1 HIPRTC Row-Pair `gate + up + SwiGLU` SDOT4 GEMV for Muse-Glimmer FWHT FFN.
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub(super) fn try_muse_hiprtc_b1_gate_up_swiglu(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if !dev.recipe_fused_gate_up_b1()
            || matches!(
                dev.recipe_hiprtc_gemv_policy(),
                dubu_core::core::HiprtcGemvPolicy::Off
            )
            || std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_some()
        {
            return false;
        }
        match (gate, up) {
            (
                WeightMatrix::UProg24 {
                    plane_hi: g_hi,
                    plane_lo: g_lo,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg24 {
                    plane_hi: u_hi,
                    plane_lo: u_lo,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_swiglu_sdot4(
                dev, g_hi, g_lo, g_sc, u_hi, u_lo, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
            (
                WeightMatrix::UProg45 {
                    plane_b4: g_b4,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg45 {
                    plane_b4: u_b4,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_sdot4(
                dev, g_b4, g_b1, g_sc, u_b4, u_b1, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
            (
                WeightMatrix::UProg46 {
                    plane_b4: g_b4,
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                WeightMatrix::UProg46 {
                    plane_b4: u_b4,
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog46_gate_up_swiglu_sdot4(
                dev, g_b4, g_b2, g_sc, u_b4, u_b2, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}
