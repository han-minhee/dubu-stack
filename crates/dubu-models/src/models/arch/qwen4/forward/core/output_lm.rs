use super::super::super::*;
use crate::models::arch::copy_slice;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, hyperconn};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_output_hc_and_lm_head_b1(
    dev: &Device,
    weights: &Qwen4Weights,
    lm_head: &WeightMatrix,
    batch: usize,
    hc: usize,
    h: usize,
    hc_dim: usize,
    eps: f32,
    scratch: &mut ExecutionScratch,
    xn_is_ready: bool,
) {
    if !xn_is_ready {
        if batch > 1 {
            copy_slice(
                dev,
                &scratch.residual,
                &scratch.x,
                (batch - 1) * hc_dim,
                0,
                hc_dim,
            );
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, hc_dim);
        }
        let head_quant = dev.supports_f16 && h.is_multiple_of(32);
        hyperconn::grouped_rms_norm_q8_1(
            dev,
            &scratch.residual,
            &weights.hc_head_norm,
            Some(&scratch.q4_xn),
            if head_quant {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if head_quant {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            1,
            hc,
            h,
            eps,
        );
    }

    let head_lr = weights.hc_head_down.rows();
    if dev.supports_f16 && weights.hc_head_down.can_gemv_q8_0_b1() {
        weights.hc_head_down.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.q4_hc_lo,
        );
    } else {
        weights.hc_head_down.linear_with_q8_1(
            dev,
            &scratch.q4_xn,
            &scratch.q4_hc_lo,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
        );
    }
    let need_up_q8 = dev.supports_f16 && weights.hc_head_up.can_gemv_q8_0_b1();
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let head_silu_hip = dubu_kernels::kernels::hiprtc::try_qwen4_hc_silu_scale_q8_1_b1_w32(
        dev,
        &scratch.q4_hc_lo,
        if need_up_q8 {
            None
        } else {
            Some(&scratch.q4_hc_lo_inj)
        },
        &scratch.q4_hc_inj,
        if need_up_q8 {
            Some(&scratch.x_q8_qs_alt)
        } else {
            None
        },
        if need_up_q8 {
            Some(&scratch.x_q8_scales_alt)
        } else {
            None
        },
        None,
        head_lr,
        0,
        hc,
        false,
    );
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let head_silu_hip = false;
    if !head_silu_hip {
        hyperconn::qwen4_hc_silu_scale_q8_1(
            dev,
            &scratch.q4_hc_lo,
            if need_up_q8 {
                None
            } else {
                Some(&scratch.q4_hc_lo_inj)
            },
            &scratch.q4_hc_inj,
            if need_up_q8 {
                Some(&scratch.x_q8_qs_alt)
            } else {
                None
            },
            if need_up_q8 {
                Some(&scratch.x_q8_scales_alt)
            } else {
                None
            },
            1,
            head_lr,
            0,
            hc,
        );
    }
    if need_up_q8 {
        weights.hc_head_up.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_hc_gate,
        );
    } else {
        weights.hc_head_up.linear_with_q8_1(
            dev,
            &scratch.q4_hc_lo_inj,
            &scratch.q4_hc_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            1,
        );
    }

    let can_q8_lm = dev.supports_f16 && lm_head.can_gemv_q8_0_b1() && h.is_multiple_of(32);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let head_col_hip = dubu_kernels::kernels::hiprtc::try_qwen4_hc_collapse_gated_q8_1_b1_w32(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        Some(&scratch.q4_cur),
        if can_q8_lm {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if can_q8_lm {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        hc,
        h,
        weights.hc_head_up.rows() == hc_dim,
    );
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let head_col_hip = false;
    if !head_col_hip {
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            dev,
            &scratch.q4_xn,
            &scratch.q4_hc_gate,
            Some(&scratch.q4_cur),
            if can_q8_lm {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if can_q8_lm {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            1,
            hc,
            h,
            weights.hc_head_up.rows() == hc_dim,
        );
    }

    if can_q8_lm {
        lm_head.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.logits,
        );
    } else {
        qwen4_linear_with_q8_1_blocksum_b1(
            lm_head,
            dev,
            &scratch.q4_cur,
            &scratch.logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
        );
    }
}
