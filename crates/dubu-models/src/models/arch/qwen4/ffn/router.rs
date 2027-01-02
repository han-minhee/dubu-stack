use super::super::*;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, moe};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_router_and_topk(
    dev: &Device,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    h: usize,
    n_exp: usize,
    k_used: usize,
    scale: f32,
    renorm: bool,
    cur_already_q8_1: bool,
    profile: &mut Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
) -> bool {
    // 1. Router logits -> 100% GPU top-k softmax
    let _t_rt = profile.as_ref().map(|_| Instant::now());
    #[allow(unused_mut)]
    let mut sh_gate_fused_in_router = false;
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let router_hip_done = if batch == 1
        && let WeightMatrix::F32 {
            buf: rw_buf,
            rows: rw_rows,
            cols: rw_cols,
        } = &ffn.router
        && *rw_cols == h
    {
        let extra_sh_gate = if !ffn.router_has_shared_gate
            && let Some(sh) = &ffn.shared
            && let Some(WeightMatrix::F32 {
                buf: gi_buf,
                rows: 1,
                cols: gi_cols,
            }) = &sh.gate_inp
            && *gi_cols == h
        {
            Some((gi_buf, &scratch.q4_moe_sh_gate))
        } else {
            None
        };
        let gemv_ok = (*rw_rows <= 512
            && h >= 1024
            && h.is_multiple_of(16)
            && dubu_kernels::kernels::hiprtc::try_gemv_f32_mw_b1_w32(
                dev,
                rw_buf,
                &scratch.q4_cur,
                &scratch.moe_router_logits,
                extra_sh_gate,
                *rw_rows,
                h,
            ))
            || dubu_kernels::kernels::hiprtc::try_gemv_f32_b1_w32(
                dev,
                rw_buf,
                &scratch.q4_cur,
                &scratch.moe_router_logits,
                extra_sh_gate,
                *rw_rows,
                h,
            );
        if gemv_ok {
            if extra_sh_gate.is_some() {
                sh_gate_fused_in_router = true;
            }
            let topk_ok = dubu_kernels::kernels::hiprtc::try_moe_topk_softmax_b1_w32(
                dev,
                &scratch.moe_router_logits,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                if ffn.router_has_shared_gate {
                    Some(&scratch.q4_moe_sh_gate)
                } else {
                    None
                },
                n_exp,
                k_used,
                renorm,
                scale,
                0.0,
            );
            if !topk_ok {
                if ffn.router_has_shared_gate {
                    moe::moe_topk_softmax_with_skip_and_shared_gate(
                        dev,
                        &scratch.moe_router_logits,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_sh_gate,
                        batch,
                        n_exp,
                        k_used,
                        renorm,
                        scale,
                        0.0,
                    );
                } else {
                    moe::moe_topk_softmax_with_skip(
                        dev,
                        &scratch.moe_router_logits,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        batch,
                        n_exp,
                        k_used,
                        renorm,
                        scale,
                        0.0,
                    );
                }
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let router_hip_done = false;
    if router_hip_done {
        // Done via fused HIPRTC Wave32 F32 router GEMV (+ shared gate) + top-k softmax.
    } else if batch == 1
        && !ffn.router_has_shared_gate
        && n_exp <= 512
        && n_exp * h <= 65_536
        && let WeightMatrix::F32 { buf: rw_buf, .. } = &ffn.router
    {
        moe::moe_router_gemv_topk_softmax_b1(
            dev,
            rw_buf,
            &scratch.q4_cur,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            n_exp,
            h,
            k_used,
            renorm,
            scale,
            0.0,
        );
    } else {
        if cur_already_q8_1 && batch == 1 && dev.supports_f16 && ffn.router.can_gemv_q8_0_b1() {
            ffn.router.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.moe_router_logits,
            );
        } else {
            ffn.router.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.moe_router_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
        if ffn.router_has_shared_gate {
            moe::moe_topk_softmax_with_skip_and_shared_gate(
                dev,
                &scratch.moe_router_logits,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_sh_gate,
                batch,
                n_exp,
                k_used,
                renorm,
                scale,
                0.0,
            );
        } else {
            moe::moe_topk_softmax_with_skip(
                dev,
                &scratch.moe_router_logits,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                batch,
                n_exp,
                k_used,
                renorm,
                scale,
                0.0,
            );
        }
    }
    sh_gate_fused_in_router
}
