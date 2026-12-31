use super::*;

use crate::dist::CommBackend;
use crate::kernels::{Device, GpuBuffer, norm};
use crate::models::arch::{dist_exchange_gpu_bf16_peer, dist_tp_allreduce_gpu_inplace};
use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};

pub(super) fn can_gemv_dp4a_b1(dev: &Device, w: &WeightMatrix) -> bool {
    w.can_gemv_q8_0_b1() || (dev.supports_native_dp4a && w.can_gemv_q4k_q8_1_b1())
}

/// Whether the Gemma4 forward should use the bit-exact batched verify projections.
/// Restricted to speculative verify passes (`verify_k > 1`, `batch == cur_batch == verify_k`,
/// `<= MAX_SPEC_VERIFY_K`) when every affected weight supports the exact path, so prefill and
/// batched plain decode keep their existing kernels.
pub(super) fn gemma4_exact_verify_path(
    verify_k: usize,
    cur_batch: usize,
    batch: usize,
    weights_supported: bool,
) -> bool {
    weights_supported
        && verify_k > 1
        && cur_batch == verify_k
        && batch == verify_k
        && (2..=crate::models::MAX_SPEC_VERIFY_K).contains(&batch)
}

pub(super) fn is_geglu_dp4a_eligible(layer: &Gemma4LayerWeights, h: usize) -> bool {
    if layer.ffn_moe.is_some() {
        return false;
    }
    match layer.ffn_dense_mlp.as_ref() {
        Some((
            WeightMatrix::Q8_0SoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                qs_row_stride_u32: g_qs_stride,
                scales_per_row_u32: g_spr,
                ..
            },
            WeightMatrix::Q8_0SoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                qs_row_stride_u32: u_qs_stride,
                scales_per_row_u32: u_spr,
                ..
            },
            _,
        )) => {
            h.is_multiple_of(32)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && g_qs_stride.is_multiple_of(4)
        }
        Some((
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                ..
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                ..
            },
            _,
        )) => {
            h >= 256
                && h.is_multiple_of(256)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_attn_post_norm_and_chain_ffn(
    dev: &Device,
    layer: &Gemma4LayerWeights,
    scratch: &crate::models::scratch::ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> bool {
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    if dense_only {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            true
        } else {
            norm::fused_post_add_pre_rms_norm(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
            false
        }
    } else {
        norm::rms_norm_add_residual(
            dev,
            &scratch.x,
            &layer.attn_post_norm,
            &scratch.residual,
            cur_batch,
            h,
            eps,
        );
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_post_norm_and_chain_next(
    dev: &Device,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    normed: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> (bool, bool) {
    if let Some(pre_w) = next_pre_w {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1 && rows == 1 && cols.is_multiple_of(32) && x_q8_qs.len.is_multiple_of(4) {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                delta,
                post_w,
                residual,
                pre_w,
                x_q8_qs,
                x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            (false, true)
        } else {
            norm::fused_post_add_scale_pre_rms_norm(
                dev, delta, post_w, residual, pre_w, normed, rows, cols, eps, sc,
            );
            (true, false)
        }
    } else if let Some(sc) = out_scale {
        norm::rms_norm_add_residual_and_scale(dev, delta, post_w, residual, rows, cols, eps, sc);
        (false, false)
    } else {
        norm::rms_norm_add_residual(dev, delta, post_w, residual, rows, cols, eps);
        (false, false)
    }
}

pub(super) fn rms_norm_or_fwht_q8_1_blocksum(
    dev: &Device,
    scratch: &ExecutionScratch,
    input: &GpuBuffer,
    weight: &GpuBuffer,
    cur_batch: usize,
    h: usize,
    eps: f32,
    wants_fwht_q8_1: bool,
) -> bool {
    if wants_fwht_q8_1
        && cur_batch == 1
        && h.is_multiple_of(32)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        norm::rms_norm_fwht_q8_1_blocksum(
            dev,
            input,
            weight,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            h,
            eps,
        );
        true
    } else {
        norm::rms_norm(dev, input, weight, &scratch.normed, cur_batch, h, eps);
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[inline]
fn gemma4_fp16_128_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DUBU_DEV_NO_GEMMA4_FP16_128").is_none())
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[inline]
fn gemma4_hiprtc_gemv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none())
}

/// Whether `try_linear_pre_fwht_fp16_128` is expected to succeed for `(dev, w, batch)`
/// before any destructive in-place `GeGLU + FWHT` overwrite of `scratch.gate`.
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn can_linear_pre_fwht_fp16_128(dev: &Device, w: &WeightMatrix, batch: usize) -> bool {
    if batch < 128
        || dev.profile.backend_name != "rocm-hip"
        || !gemma4_fp16_128_enabled()
        || !crate::kernels::hiprtc::can_use_hiprtc(dev)
    {
        return false;
    }
    match w {
        WeightMatrix::UProg24 { rows, cols, .. }
        | WeightMatrix::U3Sliced { rows, cols, .. }
        | WeightMatrix::UProg45 { rows, cols, .. }
        | WeightMatrix::UProg46 { rows, cols, .. }
        | WeightMatrix::U8H { rows, cols, .. } => {
            *rows >= 64 && *cols >= 64 && rows.is_multiple_of(4) && cols.is_multiple_of(64)
        }
        WeightMatrix::USpq3Ldlq {
            outliers,
            rows,
            cols,
            ..
        } => {
            dev.recipe_coalesced_dq3x_outlier()
                && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
                && gemma4_hiprtc_gemv_enabled()
                && outliers.len >= *rows * 16
                && *rows >= 64
                && *cols >= 64
                && rows.is_multiple_of(4)
                && cols.is_multiple_of(64)
        }
        _ => false,
    }
}

/// Dispatch a pure-FP16 `128x128x64` WMMA projection from pre-packed FWHT `x_f16`
/// (with optional `x_rot` `f32` buffer for `USpq3Ldlq` outlier rescue).
#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_linear_pre_fwht_fp16_128(
    dev: &Device,
    w: &WeightMatrix,
    x_rot: Option<&GpuBuffer>,
    x_f16: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
) -> bool {
    if batch < 128 || !gemma4_fp16_128_enabled() {
        return false;
    }
    match w {
        WeightMatrix::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_uprog24_128x128_f16(
            dev, plane_hi, plane_lo, scales, x_f16, out, batch, *rows, *cols,
        ),
        WeightMatrix::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_128x128_f16(
            dev, plane_b2, plane_b1, scales, scales, x_f16, out, batch, *rows, *cols, 1,
        ),
        WeightMatrix::USpq3Ldlq {
            plane_b2,
            plane_b1,
            scales,
            outliers,
            rows,
            cols,
            ..
        } => {
            if outliers.len >= *rows * 16
                && crate::kernels::hiprtc::try_gemm_rq_fmt1_ol_128x128_f16(
                    dev, plane_b2, plane_b1, scales, outliers, x_f16, out, batch, *rows, *cols,
                )
            {
                true
            } else if let Some(xr) = x_rot
                && dev.recipe_coalesced_dq3x_outlier()
                && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
                && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                && outliers.len >= *rows * 16
                && crate::kernels::hiprtc::try_gemm_rq_128x128_f16(
                    dev, plane_b2, plane_b1, scales, scales, x_f16, out, batch, *rows, *cols, 1,
                )
            {
                let added = crate::kernels::hiprtc::try_uspq3_outlier_add_f32(
                    dev, outliers, xr, out, *rows, *cols, batch,
                );
                debug_assert!(added);
                added
            } else {
                false
            }
        }
        WeightMatrix::UProg45 {
            plane_b4,
            plane_b1,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_128x128_f16(
            dev, plane_b4, plane_b1, scales, scales, x_f16, out, batch, *rows, *cols, 3,
        ),
        WeightMatrix::UProg46 {
            plane_b4,
            plane_b2,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_128x128_f16(
            dev, plane_b4, plane_b2, scales, scales, x_f16, out, batch, *rows, *cols, 4,
        ),
        WeightMatrix::U8H {
            qs,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_128x128_f16(
            dev, qs, qs, scales, scales, x_f16, out, batch, *rows, *cols, 5,
        ),
        _ => false,
    }
}

/// Fused `FWHT32 -> f16` + pure-FP16 `128x128x64` WMMA dispatch for a single un-rotated
/// activation matrix `x` (leaves `x` intact so LoRA / capture hooks stay valid).
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn try_linear_fwht_fp16_128(
    dev: &Device,
    w: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    batch: usize,
) -> bool {
    if !can_linear_pre_fwht_fp16_128(dev, w, batch) {
        return false;
    }
    let cols = w.cols();
    if !crate::kernels::hiprtc::try_fwht32_f32_to_f16(
        dev,
        x,
        &scratch.partial_scratch,
        None,
        batch,
        cols,
    ) {
        return false;
    }
    try_linear_pre_fwht_fp16_128(dev, w, None, &scratch.partial_scratch, out, batch)
}

/// Whether `try_linear_pre_fwht_preq_i8` is expected to succeed for `(dev, w, batch)`
/// before any destructive in-place `GeGLU + FWHT` overwrite of `scratch.gate`.
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn can_linear_pre_fwht_preq_i8(dev: &Device, w: &WeightMatrix, batch: usize) -> bool {
    if batch < 128
        || dev.profile.backend_name != "rocm-hip"
        || dev.recipe_rq_wmma_policy() == crate::core::RqWmmaPolicy::Fp16Only
        || !crate::kernels::hiprtc::can_use_hiprtc(dev)
    {
        return false;
    }
    match w {
        WeightMatrix::UProg24 { rows, cols, .. } => {
            *rows >= 128 && *cols >= 64 && rows.is_multiple_of(64) && cols.is_multiple_of(64)
        }
        WeightMatrix::U3Sliced { rows, cols, .. } | WeightMatrix::UProg46 { rows, cols, .. } => {
            *rows >= 128 && *cols >= 64 && rows.is_multiple_of(64) && cols.is_multiple_of(64)
        }
        WeightMatrix::UProg45 { rows, cols, .. } => {
            batch >= 192
                && std::env::var_os("DUBU_DEV_NO_I8_DQ5_128").is_none()
                && *rows >= 128
                && *cols >= 64
                && rows.is_multiple_of(64)
                && cols.is_multiple_of(64)
        }
        WeightMatrix::USpq3Ldlq {
            outliers,
            rows,
            cols,
            ..
        } => {
            dev.recipe_coalesced_dq3x_outlier()
                && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
                && gemma4_hiprtc_gemv_enabled()
                && outliers.len >= *rows * 16
                && *rows >= 128
                && *cols >= 64
                && rows.is_multiple_of(64)
                && cols.is_multiple_of(64)
        }
        _ => false,
    }
}

/// Dispatch a pre-quantized `Q8_1` (`x_q8_qs`, `x_q8_scales`) INT8 WMMA projection for
/// FWHT-rotated Row-Quad / `UProg24` matrices (`batch >= 128`), avoiding redundant
/// `quantize_f32_to_q8_1_w32` passes across shared-input projections (`Q/K/V`, `gate/up`).
#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_linear_pre_fwht_preq_i8(
    dev: &Device,
    w: &WeightMatrix,
    x_rot: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
) -> bool {
    if batch < 128 {
        return false;
    }
    match w {
        WeightMatrix::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_uprog24_preq_i8(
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
        ),
        WeightMatrix::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_preq_i8(
            dev,
            plane_b2,
            plane_b1,
            scales,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            batch,
            *rows,
            *cols,
            1,
        ),
        WeightMatrix::USpq3Ldlq {
            plane_b2,
            plane_b1,
            scales,
            outliers,
            rows,
            cols,
            ..
        } => {
            if dev.recipe_coalesced_dq3x_outlier()
                && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
                && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                && outliers.len >= *rows * 16
                && crate::kernels::hiprtc::try_gemm_rq_preq_i8(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    batch,
                    *rows,
                    *cols,
                    1,
                )
            {
                let added = crate::kernels::hiprtc::try_uspq3_outlier_add_f32(
                    dev, outliers, x_rot, out, *rows, *cols, batch,
                );
                debug_assert!(added);
                added
            } else {
                false
            }
        }
        WeightMatrix::UProg45 {
            plane_b4,
            plane_b1,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_preq_i8(
            dev,
            plane_b4,
            plane_b1,
            scales,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            batch,
            *rows,
            *cols,
            3,
        ),
        WeightMatrix::UProg46 {
            plane_b4,
            plane_b2,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_preq_i8(
            dev,
            plane_b4,
            plane_b2,
            scales,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            batch,
            *rows,
            *cols,
            4,
        ),
        WeightMatrix::U8H {
            qs,
            scales,
            rows,
            cols,
            ..
        } => crate::kernels::hiprtc::try_gemm_rq_preq_i8(
            dev,
            qs,
            qs,
            scales,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            batch,
            *rows,
            *cols,
            5,
        ),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_qkv_sep_blocksum(
    dev: &Device,
    layer: &Gemma4LayerWeights,
    scratch: &ExecutionScratch,
    fused_qk: bool,
    qkv_fwht: bool,
    qkv_rot: &GpuBuffer,
    #[cfg_attr(
        not(all(feature = "hip", target_os = "linux")),
        allow(unused_variables)
    )]
    qkv_f16: Option<&GpuBuffer>,
    pre_fwht_q8_1_ready: bool,
    cur_batch: usize,
    exact_verify: bool,
) {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let qkv_preq_i8_ready = if qkv_fwht
        && qkv_f16.is_none()
        && !exact_verify
        && cur_batch >= 128
        && dev.profile.backend_name == "rocm-hip"
        && dev.recipe_rq_wmma_policy() != crate::core::RqWmmaPolicy::Fp16Only
        && let Some(wq) = &layer.wq
        && wq.cols().is_multiple_of(64)
        && scratch.x_q8_qs.len >= cur_batch * (wq.cols() / 4)
        && scratch.x_q8_scales.len >= cur_batch * (wq.cols() / 32)
    {
        crate::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
            dev,
            qkv_rot,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            cur_batch * (wq.cols() / 32),
        )
    } else {
        false
    };

    if !fused_qk && let Some(wq) = &layer.wq {
        if cur_batch == 1
            && pre_fwht_q8_1_ready
            && wq.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.q,
            )
        {
        } else if exact_verify
            && cur_batch > 1
            && wq.expects_fwht_input()
            && wq.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
        {
            wq.linear_with_q8_1_blocksum_verify(
                dev,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        } else if qkv_fwht && wq.expects_fwht_input() {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let did_fp16 = qkv_f16.is_some_and(|f16| {
                try_linear_pre_fwht_fp16_128(dev, wq, Some(qkv_rot), f16, &scratch.q, cur_batch)
            });
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let did_fp16 = false;
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let did_preq = !did_fp16
                && qkv_preq_i8_ready
                && try_linear_pre_fwht_preq_i8(
                    dev,
                    wq,
                    qkv_rot,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q,
                    cur_batch,
                );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let did_preq = false;
            if !did_fp16 && !did_preq {
                wq.linear_pre_fwht(
                    dev,
                    qkv_rot,
                    &scratch.q,
                    &scratch.partial_scratch,
                    cur_batch,
                );
            }
        } else {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        }
    }
    if layer.has_kv_write {
        let wq_fwht = layer.wq.as_ref().map(|w| w.expects_fwht_input());
        if !fused_qk && let Some(wk) = &layer.wk {
            if exact_verify
                && cur_batch > 1
                && wk.expects_fwht_input()
                && wk.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
            {
                wk.linear_with_q8_1_blocksum_verify(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else if qkv_fwht && wk.expects_fwht_input() {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let did_fp16 = qkv_f16.is_some_and(|f16| {
                    try_linear_pre_fwht_fp16_128(dev, wk, Some(qkv_rot), f16, &scratch.k, cur_batch)
                });
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let did_fp16 = false;
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let did_preq = !did_fp16
                    && qkv_preq_i8_ready
                    && try_linear_pre_fwht_preq_i8(
                        dev,
                        wk,
                        qkv_rot,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.k,
                        cur_batch,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let did_preq = false;
                if !did_fp16 && !did_preq {
                    wk.linear_pre_fwht(
                        dev,
                        qkv_rot,
                        &scratch.k,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                }
            } else if !fused_qk && wq_fwht == Some(wk.expects_fwht_input()) {
                wk.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wk.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
        if let Some(wv) = &layer.wv {
            let can_reuse = (!fused_qk && wq_fwht == Some(wv.expects_fwht_input()))
                || (layer.has_kv_write
                    && !fused_qk
                    && layer
                        .wk
                        .as_ref()
                        .is_some_and(|w| w.expects_fwht_input() == wv.expects_fwht_input()));
            if exact_verify
                && cur_batch > 1
                && wv.expects_fwht_input()
                && wv.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
            {
                wv.linear_with_q8_1_blocksum_verify(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else if qkv_fwht && wv.expects_fwht_input() {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let did_fp16 = qkv_f16.is_some_and(|f16| {
                    try_linear_pre_fwht_fp16_128(dev, wv, Some(qkv_rot), f16, &scratch.v, cur_batch)
                });
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let did_fp16 = false;
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let did_preq = !did_fp16
                    && qkv_preq_i8_ready
                    && try_linear_pre_fwht_preq_i8(
                        dev,
                        wv,
                        qkv_rot,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.v,
                        cur_batch,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let did_preq = false;
                if !did_fp16 && !did_preq {
                    wv.linear_pre_fwht(
                        dev,
                        qkv_rot,
                        &scratch.v,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                }
            } else if can_reuse {
                wv.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
    }
}

pub(super) fn tp_all_reduce_gpu_x_inplace(
    dev: &Device,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    let x_buf = scratch.x.clone();
    dist_tp_allreduce_gpu_inplace(dev, comm, &x_buf, scratch, len)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tp_all_reduce_and_attn_post_norm_chain_ffn(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    layer: &Gemma4LayerWeights,
    scratch: &mut ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> Result<bool> {
    let Some(d) = tp_dist else {
        return Ok(apply_attn_post_norm_and_chain_ffn(
            dev, layer, scratch, cur_batch, h, eps, use_dp4a,
        ));
    };
    let len = cur_batch * h;
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    let x_buf = scratch.x.clone();
    if dense_only
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            return Ok(true);
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            &layer.attn_post_norm,
            &scratch.residual,
            &layer.ffn_norm,
            &scratch.normed,
            cur_batch,
            h,
            eps,
            1.0f32,
        );
        return Ok(false);
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_attn_post_norm_and_chain_ffn(
        dev, layer, scratch, cur_batch, h, eps, use_dp4a,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tp_all_reduce_and_post_norm_chain_next(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    post_w: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> Result<(bool, bool)> {
    let Some(d) = tp_dist else {
        return Ok(apply_post_norm_and_chain_next(
            dev,
            &scratch.x,
            post_w,
            &scratch.residual,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            next_pre_w,
            chain_q8_1,
            rows,
            cols,
            eps,
            out_scale,
        ));
    };
    let len = rows * cols;
    let x_buf = scratch.x.clone();
    if let Some(pre_w) = next_pre_w
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1
            && rows == 1
            && cols.is_multiple_of(32)
            && scratch.x_q8_qs.len.is_multiple_of(4)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                post_w,
                &scratch.residual,
                pre_w,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            return Ok((false, true));
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            post_w,
            &scratch.residual,
            pre_w,
            &scratch.normed,
            rows,
            cols,
            eps,
            sc,
        );
        return Ok((true, false));
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_post_norm_and_chain_next(
        dev,
        &scratch.x,
        post_w,
        &scratch.residual,
        &scratch.normed,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        next_pre_w,
        chain_q8_1,
        rows,
        cols,
        eps,
        out_scale,
    ))
}

pub(crate) fn gemma4_layer_active_bytes(l: &Gemma4LayerWeights, n_experts_used: usize) -> u64 {
    let mut total = l.wo.gpu_bytes();
    if let Some(wqkv) = &l.wqkv {
        total += wqkv.gpu_bytes();
    }
    if let Some(wq) = &l.wq {
        total += wq.gpu_bytes();
    }
    if let Some(wk) = &l.wk {
        total += wk.gpu_bytes();
    }
    if let Some(wv) = &l.wv {
        total += wv.gpu_bytes();
    }
    if let Some((g, u, d)) = &l.ffn_dense_mlp {
        total += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
    }
    if let Some(moe) = &l.ffn_moe {
        total += moe.gpu_bytes(n_experts_used);
    }
    if let Some(m) = &l.ple_inp_gate {
        total += m.gpu_bytes();
    }
    if let Some(m) = &l.ple_proj {
        total += m.gpu_bytes();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_verify_path_gate() {
        // Speculative verify batches with supported weights opt into the exact path.
        assert!(gemma4_exact_verify_path(2, 2, 2, true));
        assert!(gemma4_exact_verify_path(6, 6, 6, true));
        assert!(gemma4_exact_verify_path(16, 16, 16, true));
        // Prefill (verify_k == 1), batched plain decode, single-token decode, and
        // unsupported/overflowing shapes keep the existing kernels.
        assert!(!gemma4_exact_verify_path(1, 11, 11, true));
        assert!(!gemma4_exact_verify_path(1, 4, 4, true));
        assert!(!gemma4_exact_verify_path(1, 1, 1, true));
        assert!(!gemma4_exact_verify_path(4, 4, 4, false));
        assert!(!gemma4_exact_verify_path(4, 3, 4, true));
        assert!(!gemma4_exact_verify_path(17, 17, 17, true));
    }
}
