use super::*;

use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, activation, gemm, gemv, hyperconn, quant};

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_from_xn(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    want_inject: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
) {
    let _ = gpu_q4_hc_mix_from_xn_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        want_inject,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        false,
        false,
        false,
        false,
        false,
    );
}

fn hc_parse_env_on(name: &str) -> Option<bool> {
    std::env::var(name).ok().and_then(|v| {
        let t = v.trim();
        if t.is_empty() {
            None
        } else {
            let l = t.to_ascii_lowercase();
            Some(!(l == "0" || l == "off" || l == "false" || l == "no"))
        }
    })
}

fn hc_upv2_flag() -> bool {
    hc_parse_env_on("DUBU_QWEN4_HC_UPV2")
        .or_else(|| hc_parse_env_on("DUBU_QWEN4_HC_FAST"))
        .unwrap_or(false)
}

fn hc_slim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        hc_parse_env_on("DUBU_QWEN4_HC_SLIM")
            .or_else(|| hc_parse_env_on("DUBU_QWEN4_HC_FAST"))
            .unwrap_or(false)
            && hc_upv2_flag()
    })
}

pub(super) fn can_slim_hc_prefill(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    scratch: &ExecutionScratch,
) -> bool {
    hc_slim_enabled()
        && can_rq_prefill_hc(dev, mix, batch, hc, h)
        && h.is_multiple_of(32)
        && batch
            .checked_mul(hc)
            .is_some_and(|v| scratch.q4_xn.len >= v)
        && batch
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(h))
            .is_some_and(|v| scratch.q4_hc_gate.len >= v)
        && hc.checked_mul(h).is_some_and(|v| mix.norm.len >= v)
}

#[inline]
pub(super) fn want_hc_xn_fwht_q8(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    scratch: &ExecutionScratch,
) -> bool {
    let hc_dim = hc * h;
    batch == 1
        && h.is_multiple_of(32)
        && hc_dim.is_multiple_of(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 32
        && scratch.x_q8_qs.len >= (hc_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= hc_dim / 32
        && scratch.x_q8_sums.len >= hc_dim / 32
        && mix
            .down_inject
            .as_ref()
            .is_some_and(|di| di.expects_fwht_input() && di.supports_fwht_q8_1_dp4a(dev))
}

#[inline]
pub(super) fn can_rq_prefill_hc(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
) -> bool {
    batch > dev.profile.dense_gemv_max_batch.min(8)
        && hc == 4
        && mix.full_channel_gate
        && h.is_multiple_of(32)
        && mix.hc_lr.is_multiple_of(64)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && matches!(mix.up, WeightMatrix::UProg24 { .. })
        && mix
            .down_inject
            .as_ref()
            .is_some_and(WeightMatrix::expects_fwht_input)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_from_xn_inner(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    want_inject: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
    emit_fwht_q8: bool,
    xn_fwht_q8_ready: bool,
    emit_cur_f32_fwht: bool,
    xn_f32_fwht_ready: bool,
    slim_norm: bool,
) -> (bool, bool) {
    let hc_dim = hc * h;
    let hc_lr = mix.hc_lr;

    if want_inject
        && can_rq_prefill_hc(dev, mix, batch, hc, h)
        && batch
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(h))
            .is_some_and(|need| scratch.q4_hc_gate.len >= need)
        && let Some(di) = &mix.down_inject
        && let WeightMatrix::UProg24 {
            plane_hi: up_hi,
            plane_lo: up_lo,
            scales: up_sc,
            ..
        } = &mix.up
    {
        if xn_f32_fwht_ready {
            di.linear_pre_fwht(
                dev,
                &scratch.q4_hc_gate,
                &scratch.q4_hc_lo_inj,
                &scratch.partial_scratch,
                batch,
            );
        } else {
            di.linear(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo_inj,
                &scratch.partial_scratch,
                batch,
            );
        }
        hyperconn::qwen4_hc_silu_scale_fwht_f32(
            dev,
            &scratch.q4_hc_lo_inj,
            &scratch.q4_hc_lo,
            &scratch.q4_hc_inj,
            batch,
            hc_lr,
            hc,
            hc,
        );
        let cur_fwht_opt = if emit_cur_f32_fwht {
            Some(&scratch.q4_hc_gate)
        } else {
            None
        };
        let cur_opt = if write_f32_cur || !emit_cur_f32_fwht {
            Some(&scratch.q4_cur)
        } else {
            None
        };
        let ok = if slim_norm {
            quant::gemm_uprog24_wmma_hc_up_collapse_w32_slim(
                dev,
                up_hi,
                up_lo,
                up_sc,
                &scratch.q4_hc_lo,
                &scratch.residual,
                &scratch.q4_xn,
                &mix.norm,
                cur_opt,
                cur_fwht_opt,
                batch,
                hc,
                h,
                hc_lr,
            )
        } else {
            quant::gemm_uprog24_wmma_hc_up_collapse_w32(
                dev,
                up_hi,
                up_lo,
                up_sc,
                &scratch.q4_hc_lo,
                &scratch.q4_xn,
                cur_opt,
                cur_fwht_opt,
                batch,
                hc,
                h,
                hc_lr,
            )
        };
        if ok {
            let _ = hc_dim;
            return (false, emit_cur_f32_fwht);
        }
    }

    if let Some(di) = &mix.down_inject {
        let use_b1_q8 = batch == 1 && dev.supports_f16 && mix.up.can_gemv_q8_0_b1();
        let use_prefill_i8 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.auto_prefers_cmma_i8()
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_wmma_w32 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.profile.plane_dim == 32
            && dev.supports_cmma_f16_f32
            && hc == 4
            && mix.full_channel_gate
            && h.is_multiple_of(32)
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_dp4a = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && hc_lr.is_multiple_of(32)
            && matches!(mix.up, WeightMatrix::Q8_0SoA { .. });
        let use_prefill_q8 = use_prefill_i8 || use_prefill_wmma_w32 || use_prefill_dp4a;
        let need_up_q8 = use_b1_q8 || use_prefill_q8;

        if use_b1_q8
            && want_inject
            && di.can_gemv_q8_0_b1()
            && hc_lr.is_multiple_of(32)
            && hc <= 32
            && let WeightMatrix::Q8_0SoA {
                qs: di_qs,
                scales: di_sc,
                rows: di_rows,
                cols: di_cols,
                qs_row_stride_u32: di_qstride,
                scales_per_row_u32: di_sstride,
            } = di
            && *di_rows == hc_lr + hc
            && di_cols.is_multiple_of(32)
        {
            gemv::gemv_q8_0_q8_1_hc_down_inject_q8_1_b1(
                dev,
                di_qs,
                di_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                None,
                &scratch.q4_hc_inj,
                Some(&scratch.x_q8_qs_alt),
                Some(&scratch.x_q8_scales_alt),
                hc_lr,
                hc,
                hc,
                *di_cols,
                *di_qstride,
                *di_sstride,
            );
        } else if batch == 1 && di.expects_fwht_input() && di.supports_fwht_q8_1_dp4a(dev) {
            let up_wants_fwht_q8 = mix.up.expects_fwht_input()
                && hc_lr.is_multiple_of(32)
                && dev.plane_size_min >= 32
                && mix.up.supports_fwht_q8_1_dp4a(dev)
                && scratch.x_q8_qs_alt.len >= (hc_lr / 4).next_multiple_of(4)
                && scratch.x_q8_scales_alt.len >= hc_lr / 32
                && scratch.x_q8_sums_alt.len >= hc_lr / 32;
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let di_silu_fused = if up_wants_fwht_q8 && xn_fwht_q8_ready {
                match di {
                    WeightMatrix::UProg45 {
                        plane_b4,
                        plane_b1,
                        scales,
                        rows: di_rows,
                        cols: di_cols,
                        ..
                    } if *di_rows == hc_lr + hc && !(*di_rows <= 512 && *di_cols >= 2048) => {
                        dubu_kernels::kernels::hiprtc::try_gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32(
                            dev,
                            plane_b4,
                            plane_b1,
                            scales,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.q4_hc_inj,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            hc_lr,
                            hc,
                            *di_cols,
                        )
                    }
                    WeightMatrix::UProg24 {
                        plane_hi,
                        plane_lo,
                        scales,
                        rows: di_rows,
                        cols: di_cols,
                        ..
                    } if *di_rows == hc_lr + hc && !(*di_rows <= 512 && *di_cols >= 2048) => {
                        dubu_kernels::kernels::hiprtc::try_gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32(
                            dev,
                            plane_hi,
                            plane_lo,
                            scales,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.q4_hc_inj,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            hc_lr,
                            hc,
                            *di_cols,
                        )
                    }
                    _ => false,
                }
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let di_silu_fused = false;

            if !di_silu_fused {
                if xn_fwht_q8_ready
                    && qwen4_linear_prequantized_fwht_q8_1_blocksum(
                        di,
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.q4_hc_lo_inj,
                    )
                {
                } else {
                    di.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.q4_xn,
                        &scratch.q4_hc_lo_inj,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                }
            }
            if up_wants_fwht_q8 {
                if !di_silu_fused {
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let silu_hip = batch == 1
                        && dubu_kernels::kernels::hiprtc::try_qwen4_hc_silu_scale_q8_1_b1_w32(
                            dev,
                            &scratch.q4_hc_lo_inj,
                            None,
                            &scratch.q4_hc_inj,
                            Some(&scratch.x_q8_qs_alt),
                            Some(&scratch.x_q8_scales_alt),
                            Some(&scratch.x_q8_sums_alt),
                            hc_lr,
                            hc,
                            hc,
                            true,
                        );
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let silu_hip = false;
                    if !silu_hip {
                        hyperconn::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
                            dev,
                            &scratch.q4_hc_lo_inj,
                            &scratch.q4_hc_inj,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                            hc_lr,
                            hc,
                            hc,
                        );
                    }
                }
                let can_q8_cur = emit_q8_1_cur
                    && h.is_multiple_of(32)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32);
                if mix.full_channel_gate
                    && h.is_multiple_of(32)
                    && matches!(
                        &mix.up,
                        WeightMatrix::UProg24 { .. }
                            | WeightMatrix::UProg45 { .. }
                            | WeightMatrix::UProg46 { .. }
                    )
                {
                    let did_fwht_q8 = emit_fwht_q8
                        && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                        && scratch.q4_moe_grouped_out.len >= h / 32
                        && scratch.x_q8_sums.len >= h / 32;
                    let out_f32 = if write_f32_cur || (!can_q8_cur && !did_fwht_q8) {
                        Some(&scratch.q4_cur)
                    } else {
                        None
                    };
                    let out_q8_1 = if can_q8_cur {
                        Some((&scratch.x_q8_qs, &scratch.x_q8_scales))
                    } else {
                        None
                    };
                    let out_fwht_q8 = if did_fwht_q8 {
                        Some((
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            Some(&scratch.x_q8_sums),
                        ))
                    } else {
                        None
                    };
                    match &mix.up {
                        WeightMatrix::UProg24 {
                            plane_hi,
                            plane_lo,
                            scales,
                            ..
                        } => {
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let hip_hc_ok = {
                                static ENABLED: std::sync::OnceLock<bool> =
                                    std::sync::OnceLock::new();
                                *ENABLED.get_or_init(|| {
                                    std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                                })
                            }
                                && dubu_kernels::kernels::hiprtc::try_gemv_uprog24_hc_up_collapse_b1_w32(
                                    dev,
                                    plane_hi,
                                    plane_lo,
                                    scales,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    &scratch.q4_xn,
                                    out_f32,
                                    out_q8_1,
                                    out_fwht_q8,
                                    hc,
                                    h,
                                    hc_lr,
                                );
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let hip_hc_ok = false;
                            if !hip_hc_ok {
                                quant::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                    dev,
                                    plane_hi,
                                    plane_lo,
                                    scales,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    &scratch.q4_xn,
                                    out_f32,
                                    out_q8_1,
                                    out_fwht_q8,
                                    hc,
                                    h,
                                    hc_lr,
                                );
                            }
                        }
                        WeightMatrix::UProg45 {
                            plane_b4,
                            plane_b1,
                            scales,
                            ..
                        } => {
                            quant::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                dev,
                                plane_b4,
                                plane_b1,
                                scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_xn,
                                out_f32,
                                out_q8_1,
                                out_fwht_q8,
                                hc,
                                h,
                                hc_lr,
                                5,
                            );
                        }
                        WeightMatrix::UProg46 {
                            plane_b4,
                            plane_b2,
                            scales,
                            ..
                        } => {
                            quant::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                                dev,
                                plane_b4,
                                plane_b2,
                                scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.q4_xn,
                                out_f32,
                                out_q8_1,
                                out_fwht_q8,
                                hc,
                                h,
                                hc_lr,
                                6,
                            );
                        }
                        _ => unreachable!(),
                    }
                    let _ = hc_dim;
                    return (did_fwht_q8, false);
                }
                if !mix.up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.q4_hc_gate,
                ) {
                    mix.up.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.q4_hc_lo,
                        &scratch.q4_hc_gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                }
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let col_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_collapse_gated_q8_1_b1_w32(
                        dev,
                        &scratch.q4_xn,
                        &scratch.q4_hc_gate,
                        if write_f32_cur || !can_q8_cur {
                            Some(&scratch.q4_cur)
                        } else {
                            None
                        },
                        if can_q8_cur {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if can_q8_cur {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        hc,
                        h,
                        mix.full_channel_gate,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let col_hip = false;
                if !col_hip {
                    hyperconn::qwen4_hc_collapse_gated_q8_1(
                        dev,
                        &scratch.q4_xn,
                        &scratch.q4_hc_gate,
                        if write_f32_cur || !can_q8_cur {
                            Some(&scratch.q4_cur)
                        } else {
                            None
                        },
                        if can_q8_cur {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if can_q8_cur {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        batch,
                        hc,
                        h,
                        mix.full_channel_gate,
                    );
                }
                let _ = hc_dim;
                return (false, false);
            }
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                if use_b1_q8 || use_prefill_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo)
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
                batch,
                hc_lr,
                hc,
                hc,
            );
        } else {
            if batch == 1 && dev.supports_f16 && di.can_gemv_q8_0_b1() {
                di.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_hc_lo_inj,
                );
            } else {
                di.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_lo_inj,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                if use_b1_q8 || use_prefill_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo)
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
                batch,
                hc_lr,
                hc,
                hc,
            );
        }
        let can_q8_cur =
            emit_q8_1_cur && h.is_multiple_of(32) && (dev.supports_f16 || dev.supports_cmma_i8_i32);
        if ((use_prefill_i8
            && mix.full_channel_gate
            && h.is_multiple_of(128)
            && hc_lr.is_multiple_of(64)
            && dev.profile.plane_dim == 64)
            || use_prefill_wmma_w32)
            && let WeightMatrix::Q8_0SoA {
                qs: up_qs,
                scales: up_scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } = &mix.up
            && up_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
                dev,
                up_qs,
                up_scales,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_xn,
                if write_f32_cur || !can_q8_cur {
                    Some(&scratch.q4_cur)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                batch,
                hc,
                h,
                hc_lr,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            let _ = hc_dim;
            return (false, false);
        }
        if use_b1_q8
            && mix.full_channel_gate
            && h.is_multiple_of(32)
            && hc_lr.is_multiple_of(32)
            && dev.profile.plane_dim >= 32
            && let WeightMatrix::Q8_0SoA {
                qs: up_qs,
                scales: up_scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } = &mix.up
            && up_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let did_fwht_q8 = emit_fwht_q8
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                && scratch.q4_moe_grouped_out.len >= h / 32
                && scratch.x_q8_sums.len >= h / 32;
            gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
                dev,
                up_qs,
                up_scales,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_xn,
                if write_f32_cur || (!can_q8_cur && !did_fwht_q8) {
                    Some(&scratch.q4_cur)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_cur {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                if did_fwht_q8 {
                    Some((
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        Some(&scratch.x_q8_sums),
                    ))
                } else {
                    None
                },
                hc,
                h,
                hc_lr,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            let _ = hc_dim;
            return (did_fwht_q8, false);
        }
        if use_b1_q8 {
            mix.up.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_hc_gate,
            );
        } else if use_prefill_q8 {
            mix.up.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_hc_lo,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        } else {
            mix.up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
    } else {
        let down = mix.down.as_ref().expect("hc down required");
        if batch == 1 && dev.supports_f16 && down.can_gemv_q8_0_b1() {
            down.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.q4_hc_lo,
            );
        } else {
            down.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        }
        let inv_hc = 1.0 / (hc as f32);
        activation::scale_inplace(dev, &scratch.q4_hc_lo, batch * hc_lr, inv_hc);
        activation::silu_inplace(dev, &scratch.q4_hc_lo, batch * hc_lr);
        if want_inject && let Some(inj_w) = &mix.inject {
            if batch == 1 && dev.supports_f16 && inj_w.can_gemv_q8_0_b1() {
                inj_w.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_hc_inj,
                );
            } else {
                inj_w.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_xn,
                    &scratch.q4_hc_inj,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            activation::scale_inplace(dev, &scratch.q4_hc_inj, batch * hc, inv_hc);
        }
        mix.up.linear_with_q8_1(
            dev,
            &scratch.q4_hc_lo,
            &scratch.q4_hc_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            batch,
        );
    }

    let can_q8_cur =
        emit_q8_1_cur && h.is_multiple_of(32) && (dev.supports_f16 || dev.supports_cmma_i8_i32);
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        if write_f32_cur || !can_q8_cur {
            Some(&scratch.q4_cur)
        } else {
            None
        },
        if can_q8_cur {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if can_q8_cur {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        batch,
        hc,
        h,
        mix.full_channel_gate,
    );
    let _ = hc_dim;
    (false, false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_into(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    want_inject: bool,
    xn_ready: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
) {
    let _ = gpu_q4_hc_mix_into_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        eps,
        want_inject,
        xn_ready,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        false,
        false,
        false,
        false,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_into_inner(
    dev: &Device,
    mix: &Qwen4HcMixWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    want_inject: bool,
    xn_ready: bool,
    scratch: &ExecutionScratch,
    emit_q8_1_cur: bool,
    write_f32_cur: bool,
    emit_fwht_q8: bool,
    mut xn_fwht_q8_ready: bool,
    emit_cur_f32_fwht: bool,
    mut xn_f32_fwht_ready: bool,
    slim_in: bool,
) -> (bool, bool) {
    let mut slim_ready = if xn_ready { slim_in } else { false };
    if !xn_ready {
        let di_is_uma = mix
            .down_inject
            .as_ref()
            .is_some_and(WeightMatrix::expects_fwht_input);
        let skip_prefill_q8 = batch > dev.profile.dense_gemv_max_batch.min(8) && di_is_uma;
        let quant_xn = !skip_prefill_q8
            && h.is_multiple_of(32)
            && (((1..=4).contains(&batch) && dev.supports_f16)
                || (batch > dev.profile.dense_gemv_max_batch.min(8)
                    && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
        if want_inject
            && can_rq_prefill_hc(dev, mix, batch, hc, h)
            && batch
                .checked_mul(hc)
                .and_then(|v| v.checked_mul(h))
                .is_some_and(|need| scratch.q4_hc_gate.len >= need)
        {
            if can_slim_hc_prefill(dev, mix, batch, hc, h, scratch) {
                hyperconn::grouped_rms_norm_f32_fwht_slim(
                    dev,
                    &scratch.residual,
                    &mix.norm,
                    &scratch.q4_hc_gate,
                    &scratch.q4_xn,
                    batch,
                    hc,
                    h,
                    eps,
                );
                slim_ready = true;
            } else {
                hyperconn::grouped_rms_norm_f32_fwht(
                    dev,
                    &scratch.residual,
                    &mix.norm,
                    Some(&scratch.q4_xn),
                    &scratch.q4_hc_gate,
                    batch,
                    hc,
                    h,
                    eps,
                );
            }
            xn_fwht_q8_ready = false;
            xn_f32_fwht_ready = true;
        } else if quant_xn && want_hc_xn_fwht_q8(dev, mix, batch, hc, h, scratch) {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let norm_hip = batch == 1
                && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                    dev,
                    &scratch.residual,
                    None,
                    None,
                    &mix.norm,
                    Some(&scratch.q4_xn),
                    Some(&scratch.x_q8_qs),
                    Some(&scratch.x_q8_scales),
                    Some(&scratch.x_q8_sums),
                    hc,
                    h,
                    eps,
                    true,
                );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let norm_hip = false;
            if !norm_hip {
                hyperconn::grouped_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &mix.norm,
                    Some(&scratch.q4_xn),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    hc,
                    h,
                    eps,
                );
            }
            xn_fwht_q8_ready = true;
            xn_f32_fwht_ready = false;
        } else {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let norm_hip = batch == 1
                && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                    dev,
                    &scratch.residual,
                    None,
                    None,
                    &mix.norm,
                    Some(&scratch.q4_xn),
                    if quant_xn {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if quant_xn {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    None,
                    hc,
                    h,
                    eps,
                    false,
                );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let norm_hip = false;
            if !norm_hip {
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &mix.norm,
                    Some(&scratch.q4_xn),
                    if quant_xn {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    },
                    if quant_xn {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    },
                    batch,
                    hc,
                    h,
                    eps,
                );
            }
            xn_fwht_q8_ready = false;
            xn_f32_fwht_ready = false;
        }
    }
    gpu_q4_hc_mix_from_xn_inner(
        dev,
        mix,
        batch,
        hc,
        h,
        want_inject,
        scratch,
        emit_q8_1_cur,
        write_f32_cur,
        emit_fwht_q8,
        xn_fwht_q8_ready,
        emit_cur_f32_fwht,
        xn_f32_fwht_ready,
        slim_ready,
    )
}

#[cfg(test)]
mod hc_fusion_tests {
    #![allow(clippy::needless_range_loop)]
    //! Pure-host tests for the Qwen4 HC up/collapse epilogue fusion.
    //!
    //! Qwen4 HC is a low-rank sigmoid-gated stream mix (`hc_lr = 256`, `hc = 4`):
    //! there is no per-token 4x4 Sinkhorn/comb matrix (that pattern is DeepSeek
    //! dsv4-hc). These tests cover the actual fused epilogue: LDS matrix-slot
    //! indexing, collapse+FWHT parity against the current 32-token kernel, and
    //! bit-exact norm reconstruction without the `xn` f32 buffer.

    fn fwht32_host(vals: &[f32; 32]) -> [f32; 32] {
        let mut v = *vals;
        let mut tmp = [0.0f32; 32];
        for &m in &[1usize, 2, 4, 8, 16] {
            for i in 0..32usize {
                let p = v[i ^ m];
                tmp[i] = if (i & m) != 0 { p - v[i] } else { v[i] + p };
            }
            v = tmp;
        }
        let scale = 0.176_776_7_f32;
        for x in v.iter_mut() {
            *x *= scale;
        }
        v
    }

    fn sigmoid_host(g: f32) -> f32 {
        1.0f32 / (1.0f32 + f32::exp(-g))
    }

    /// v2 slot/element mapping: warp `p = hb*4 + s`, fragment `(m_sub, d_sub)`.
    fn v2_slot(t_loc: usize, s: usize, d_local: usize) -> usize {
        let hb = t_loc / 32;
        let within = t_loc % 32;
        let m_sub = within / 16;
        let row = within % 16;
        let d_sub = d_local / 16;
        let d16 = d_local % 16;
        let frag_off = (m_sub * 2 + d_sub) * 256;
        let elem = row * 16 + d16;
        (hb * 4 + s) * 1024 + frag_off + elem
    }

    #[test]
    fn up_collapse_v2_slot_mapping_is_a_bijection_on_gates() {
        let mut slots = vec![false; 32 * 256];
        for t in 0..64usize {
            for s in 0..4usize {
                for d in 0..32usize {
                    let slot = v2_slot(t, s, d);
                    assert!(slot < slots.len(), "slot {slot} oob");
                    assert!(!slots[slot], "duplicate slot {slot} at t={t} s={s} d={d}");
                    slots[slot] = true;
                }
            }
        }
        assert!(slots.into_iter().all(|v| v));

        // Round-trip: populate LDS from the 8-warp fragment layout, then read
        // back through the v2 collapse index formula.
        let mut gates = vec![0.0f32; 64 * 4 * 32];
        for (i, g) in gates.iter_mut().enumerate() {
            *g = (i as f32) * 0.0137 - 3.0;
        }
        let mut sh_out = vec![0.0f32; 32 * 256];
        for p in 0..8usize {
            let warp_s = p % 4;
            let warp_t = p / 4;
            for m_sub in 0..2usize {
                for d_sub in 0..2usize {
                    for row in 0..16usize {
                        for col in 0..16usize {
                            let t_loc = warp_t * 32 + m_sub * 16 + row;
                            let d_local = d_sub * 16 + col;
                            let slot = p * 1024 + (m_sub * 2 + d_sub) * 256 + row * 16 + col;
                            sh_out[slot] = gates[(t_loc * 4 + warp_s) * 32 + d_local];
                        }
                    }
                }
            }
        }
        for t in 0..64usize {
            for s in 0..4usize {
                for d in 0..32usize {
                    let v = sh_out[v2_slot(t, s, d)];
                    let expect = gates[(t * 4 + s) * 32 + d];
                    assert_eq!(v.to_bits(), expect.to_bits(), "t={t} s={s} d={d}");
                }
            }
        }
    }

    #[test]
    fn up_collapse_v2_collapse_fwht_is_bit_exact_vs_v1_epilogue() {
        // Deterministic pseudo-random gates/xn.
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        };
        let batch = 64usize;
        let mut gates = vec![0.0f32; batch * 4 * 32];
        let mut xn = vec![0.0f32; batch * 4 * 32];
        for v in gates.iter_mut() {
            *v = next() * 3.0;
        }
        for v in xn.iter_mut() {
            *v = next();
        }
        for t in 0..batch {
            // v1 reference: per-token collapse over streams then FWHT over 32 d.
            let mut v1_collapsed = [0.0f32; 32];
            for d in 0..32usize {
                let mut acc = 0.0f32;
                for s in 0..4usize {
                    let g = gates[(t * 4 + s) * 32 + d];
                    acc = xn[(t * 4 + s) * 32 + d].mul_add(sigmoid_host(g), acc);
                }
                v1_collapsed[d] = acc * 0.25f32;
            }
            let v1_fwht = fwht32_host(&v1_collapsed);

            // v2: lane = d, fma order s = 0..4, then shuffle FWHT. Gates are read
            // from the 8-warp LDS fragment layout using the v2 slot mapping.
            let mut sh_out = vec![0.0f32; 32 * 256];
            for p in 0..8usize {
                let warp_s = p % 4;
                let warp_t = p / 4;
                for m_sub in 0..2usize {
                    for d_sub in 0..2usize {
                        for row in 0..16usize {
                            for col in 0..16usize {
                                let tl = warp_t * 32 + m_sub * 16 + row;
                                let dl = d_sub * 16 + col;
                                let slot = p * 1024 + (m_sub * 2 + d_sub) * 256 + row * 16 + col;
                                sh_out[slot] = gates[(tl * 4 + warp_s) * 32 + dl];
                            }
                        }
                    }
                }
            }
            let mut v2_fwht = [0.0f32; 32];
            let hb = t / 32;
            let within = t % 32;
            let m_sub = within / 16;
            let row = within % 16;
            for lane in 0..32usize {
                let d_sub = lane / 16;
                let d16 = lane % 16;
                let elem = row * 16 + d16;
                let frag_off = (m_sub * 2 + d_sub) * 256;
                let mut acc = 0.0f32;
                for s in 0..4usize {
                    let g_v = sh_out[(hb * 4 + s) * 1024 + frag_off + elem];
                    acc = xn[(t * 4 + s) * 32 + lane].mul_add(sigmoid_host(g_v), acc);
                }
                v2_fwht[lane] = acc * 0.25f32;
            }
            let v2_fwht = fwht32_host(&v2_fwht);
            for d in 0..32usize {
                assert_eq!(
                    v1_fwht[d].to_bits(),
                    v2_fwht[d].to_bits(),
                    "token {t} d {d}"
                );
            }
        }
    }

    /// Qwen4 HC itself uses no Sinkhorn (its stream mixing is the low-rank
    /// sigmoid-gated mix). This host check records the only Sinkhorn in the
    /// tree (DeepSeek V4.1 mHC): the GPU kernel order (row softmax + eps,
    /// col-normalize once, then (iters-1) x [row-normalize, col-normalize])
    /// must be bit-identical to the CPU reference order.
    #[test]
    fn dsv41_sinkhorn_row_col_order_matches_cpu_reference() {
        let hc = 4usize;
        let mut state: u64 = 0x0ddc_0ffe_e0dd_f00d;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        };
        let eps = 1.0e-3f32;
        for iters in 1..=5usize {
            for _trial in 0..64 {
                let raw: Vec<f32> = (0..hc * hc).map(|_| next() * 4.0).collect();
                let s_comb = 0.35f32;
                let base: Vec<f32> = (0..hc * hc).map(|_| next() * 0.5).collect();
                // Kernel order (dsv41_mhc_split_sinkhorn_kernel).
                let mut k = vec![0.0f32; hc * hc];
                for i in 0..hc * hc {
                    k[i] = raw[i] * s_comb + base[i];
                }
                for src in 0..hc {
                    let row = src * hc;
                    let mut mx = -1.0e30f32;
                    for dst in 0..hc {
                        mx = f32::max(mx, k[row + dst]);
                    }
                    let mut sum = 0.0f32;
                    for dst in 0..hc {
                        let e = (k[row + dst] - mx).exp();
                        k[row + dst] = e;
                        sum += e;
                    }
                    for dst in 0..hc {
                        k[row + dst] = k[row + dst] / sum + eps;
                    }
                }
                let norm_cols = |m: &mut [f32]| {
                    for dst in 0..hc {
                        let mut cs = 0.0f32;
                        for src in 0..hc {
                            cs += m[src * hc + dst];
                        }
                        cs += eps;
                        for src in 0..hc {
                            m[src * hc + dst] = m[src * hc + dst] / cs;
                        }
                    }
                };
                let norm_rows = |m: &mut [f32]| {
                    for src in 0..hc {
                        let row = src * hc;
                        let mut rs = 0.0f32;
                        for dst in 0..hc {
                            rs += m[row + dst];
                        }
                        rs += eps;
                        for dst in 0..hc {
                            m[row + dst] = m[row + dst] / rs;
                        }
                    }
                };
                norm_cols(&mut k);
                for _ in 1..iters {
                    norm_rows(&mut k);
                    norm_cols(&mut k);
                }
                // CPU reference order (deepseek41/cpu.rs cpu_mhc_mixes).
                let mut c = vec![0.0f32; hc * hc];
                for i in 0..hc * hc {
                    c[i] = raw[i] * s_comb + base[i];
                }
                for src in 0..hc {
                    let row = src * hc;
                    let mx = c[row..row + hc]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = c[row..row + hc].iter().map(|v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for dst in 0..hc {
                        c[row + dst] = ex[dst] / sm + eps;
                    }
                }
                let c_cols = |m: &mut [f32]| {
                    for dst in 0..hc {
                        let cs: f32 = (0..hc).map(|src| m[src * hc + dst]).sum::<f32>() + eps;
                        for src in 0..hc {
                            m[src * hc + dst] /= cs;
                        }
                    }
                };
                let c_rows = |m: &mut [f32]| {
                    for src in 0..hc {
                        let rs: f32 = m[src * hc..(src + 1) * hc].iter().sum::<f32>() + eps;
                        for dst in 0..hc {
                            m[src * hc + dst] /= rs;
                        }
                    }
                };
                c_cols(&mut c);
                for _ in 1..iters {
                    c_rows(&mut c);
                    c_cols(&mut c);
                }
                for i in 0..hc * hc {
                    assert_eq!(k[i].to_bits(), c[i].to_bits(), "iters={iters} i={i}");
                }
            }
        }
    }

    #[test]
    fn norm_reconstruct_multiply_order_matches_current_norm() {
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 4.0 - 2.0
        };
        for _ in 0..1024 {
            let src = next();
            let inv_rms = 1.0f32 / f32::sqrt(next().abs() + 1.0e-5);
            let w = next();
            // current norm kernel: `let v = src_v * inv_rms * weight[...];`
            let v_norm = src * inv_rms * w;
            // fused up/collapse reconstruction: `(src * inv_rms) * w`
            let v_rc = (src * inv_rms) * w;
            assert_eq!(v_norm.to_bits(), v_rc.to_bits());
        }
    }
}
