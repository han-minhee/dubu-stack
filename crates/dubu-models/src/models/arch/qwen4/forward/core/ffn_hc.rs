use super::super::super::*;
use crate::models::config::ModelConfig;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, hyperconn};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ffn_and_hc_body(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    layer: &Qwen4LayerWeights,
    local_il: usize,
    il: usize,
    hc: usize,
    h: usize,
    batch: usize,
    eps: f32,
    draft_mode: bool,
    run_lm_head: bool,
    pp_dist: Option<&crate::models::dist::DistContext>,
    pp_rank: usize,
    pp_ws: usize,
    layer_has_ple: &dyn Fn(usize) -> bool,
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    npu: Option<&dubu_npu::npu::NpuSession>,
    profile: &mut Option<&mut Qwen4DecodeProfile>,
    scoped: &mut Option<&mut ScopedRunControl<'_>>,
    xn_r: &mut bool,
    xn_f: &mut bool,
    xn_ff: &mut bool,
    xn_s: &mut bool,
) {
    let xn_ready: bool;
    let xn_fwht_q8_ready: bool;
    let xn_f32_fwht_ready: bool;
    let mut xn_slim_ready: bool;
    let t_hc2 = profile.as_ref().map(|_| Instant::now());
    let ffn_uma_prefill_hc = can_rq_prefill_hc(dev, &layer.ffn_hc, batch, hc, h)
        && scratch.q4_hc_gate.len >= batch * hc * h;
    let ffn_di_is_uma = layer
        .ffn_hc
        .down_inject
        .as_ref()
        .is_some_and(WeightMatrix::expects_fwht_input);
    let ffn_skip_prefill_q8 = batch > dev.profile.dense_gemv_max_batch.min(8) && ffn_di_is_uma;
    let ffn_quant_xn = !ffn_skip_prefill_q8
        && h.is_multiple_of(32)
        && (((1..=4).contains(&batch) && dev.supports_f16)
            || (batch > dev.profile.dense_gemv_max_batch.min(8)
                && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
    let ffn_xn_fwht = ffn_quant_xn && want_hc_xn_fwht_q8(dev, &layer.ffn_hc, batch, hc, h, scratch);
    let ffn_slim_prefill =
        ffn_uma_prefill_hc && can_slim_hc_prefill(dev, &layer.ffn_hc, batch, hc, h, scratch);
    let ffn_xn_f32_fwht = if ffn_uma_prefill_hc {
        if ffn_slim_prefill {
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
                &layer.ffn_hc.norm,
                &scratch.q4_hc_gate,
                &scratch.q4_xn,
                batch,
                hc,
                h,
                eps,
            );
            xn_slim_ready = true;
        } else {
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
                &layer.ffn_hc.norm,
                Some(&scratch.q4_xn),
                &scratch.q4_hc_gate,
                batch,
                hc,
                h,
                eps,
            );
            xn_slim_ready = false;
        }
        true
    } else if ffn_xn_fwht {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let inj_hip = batch == 1
            && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                dev,
                &scratch.residual,
                Some(&scratch.q4_block_out),
                Some(&scratch.q4_hc_inj),
                &layer.ffn_hc.norm,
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
        let inj_hip = false;
        if !inj_hip {
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
                &layer.ffn_hc.norm,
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
        xn_slim_ready = false;
        false
    } else {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let inj_hip = batch == 1
            && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                dev,
                &scratch.residual,
                Some(&scratch.q4_block_out),
                Some(&scratch.q4_hc_inj),
                &layer.ffn_hc.norm,
                Some(&scratch.q4_xn),
                if ffn_quant_xn {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if ffn_quant_xn {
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
        let inj_hip = false;
        if !inj_hip {
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
                &layer.ffn_hc.norm,
                Some(&scratch.q4_xn),
                if ffn_quant_xn {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if ffn_quant_xn {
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
        xn_slim_ready = false;
        false
    };
    let ffn_consumers_uma = layer.ffn.gate_exps.expects_fwht_input()
        || layer.ffn.up_exps.expects_fwht_input()
        || layer
            .ffn
            .shared
            .as_ref()
            .is_some_and(|sh| sh.gate.expects_fwht_input() && sh.up.expects_fwht_input());
    let ffn_want_fwht = batch == 1
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && matches!(
            (
                &layer.ffn.gate_exps,
                &layer.ffn.up_exps,
                &layer.ffn.down_exps
            ),
            (
                PackedMoeProj::UProg24 { .. },
                PackedMoeProj::UProg24 { .. },
                PackedMoeProj::UProg24 { .. }
            ) | (
                PackedMoeProj::UProg24 { .. },
                PackedMoeProj::UProg24 { .. },
                PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
            ) | (
                PackedMoeProj::U3Sliced { .. },
                PackedMoeProj::U3Sliced { .. },
                PackedMoeProj::U3Sliced { .. }
            ) | (
                PackedMoeProj::U2I8 { .. },
                PackedMoeProj::U2I8 { .. },
                PackedMoeProj::U2I8 { .. }
            )
        );
    let ffn_emit_plain_q8 = !(batch > dev.profile.dense_gemv_max_batch.min(8)
        && ffn_consumers_uma
        && !layer.ffn.router.can_gemv_q8_0_b1())
        && !(batch == 1
            && ffn_want_fwht
            && !layer.ffn.router.can_gemv_q8_0_b1()
            && layer
                .ffn
                .shared
                .as_ref()
                .is_none_or(|sh| !sh.gate.can_gemv_q8_0_b1() && !sh.up.can_gemv_q8_0_b1()));
    let ffn_emit_cur_f32_fwht = ffn_uma_prefill_hc && ffn_consumers_uma;
    let (ffn_cur_fwht_q8, ffn_cur_f32_fwht) = gpu_q4_hc_mix_from_xn_inner(
        dev,
        &layer.ffn_hc,
        batch,
        hc,
        h,
        true,
        scratch,
        ffn_emit_plain_q8,
        true,
        ffn_want_fwht,
        ffn_xn_fwht,
        ffn_emit_cur_f32_fwht,
        ffn_xn_f32_fwht,
        xn_slim_ready,
    );
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc2) {
        let _ = dev.sync();
        prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // MoE FFN
    gpu_run_qwen4_ffn_into_scratch_with_scope(
        dev,
        cfg,
        &layer.ffn,
        batch,
        ffn_emit_plain_q8 && h.is_multiple_of(32),
        ffn_cur_fwht_q8,
        ffn_cur_f32_fwht,
        profile.as_deref_mut(),
        scratch,
        il,
        lora,
        draft_mode,
        npu,
        scoped.as_deref_mut(),
    );

    // Fuse FFN HC inject + next HC norm (or head HC norm after final trunk layer) unless next layer has PLE
    let next_runs = local_il + 1 < weights.layers.len()
        && scoped.as_ref().is_none_or(|s| s.should_run_layer(il + 1));
    let t_hc3 = profile.as_ref().map(|_| Instant::now());
    if local_il + 1 < weights.layers.len() {
        if !next_runs || layer_has_ple(il + 1) {
            hyperconn::qwen4_hc_inject(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
                batch,
                hc,
                h,
            );
            xn_ready = false;
            xn_fwht_q8_ready = false;
            xn_f32_fwht_ready = false;
            xn_slim_ready = false;
        } else {
            let next_uma_prefill_hc =
                can_rq_prefill_hc(dev, &weights.layers[local_il + 1].attn_hc, batch, hc, h)
                    && scratch.q4_hc_gate.len >= batch * hc * h;
            let next_di_is_uma = weights.layers[local_il + 1]
                .attn_hc
                .down_inject
                .as_ref()
                .is_some_and(WeightMatrix::expects_fwht_input);
            let next_skip_prefill_q8 =
                batch > dev.profile.dense_gemv_max_batch.min(8) && next_di_is_uma;
            let next_quant = !next_skip_prefill_q8
                && h.is_multiple_of(32)
                && (((1..=4).contains(&batch) && dev.supports_f16)
                    || (batch > dev.profile.dense_gemv_max_batch.min(8)
                        && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
            let next_xn_fwht = next_quant
                && want_hc_xn_fwht_q8(
                    dev,
                    &weights.layers[local_il + 1].attn_hc,
                    batch,
                    hc,
                    h,
                    scratch,
                );
            if next_uma_prefill_hc {
                let next_slim = can_slim_hc_prefill(
                    dev,
                    &weights.layers[local_il + 1].attn_hc,
                    batch,
                    hc,
                    h,
                    scratch,
                );
                if next_slim {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &weights.layers[local_il + 1].attn_hc.norm,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                    xn_slim_ready = true;
                } else {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &weights.layers[local_il + 1].attn_hc.norm,
                        Some(&scratch.q4_xn),
                        &scratch.q4_hc_gate,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                    xn_slim_ready = false;
                }
                xn_fwht_q8_ready = false;
                xn_f32_fwht_ready = true;
            } else if next_xn_fwht {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let inj_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        Some(&scratch.q4_block_out),
                        Some(&scratch.q4_hc_inj),
                        &weights.layers[local_il + 1].attn_hc.norm,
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
                let inj_hip = false;
                if !inj_hip {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &weights.layers[local_il + 1].attn_hc.norm,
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
                xn_slim_ready = false;
            } else {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let inj_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        Some(&scratch.q4_block_out),
                        Some(&scratch.q4_hc_inj),
                        &weights.layers[local_il + 1].attn_hc.norm,
                        Some(&scratch.q4_xn),
                        if next_quant {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if next_quant {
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
                let inj_hip = false;
                if !inj_hip {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &weights.layers[local_il + 1].attn_hc.norm,
                        Some(&scratch.q4_xn),
                        if next_quant {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if next_quant {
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
                xn_slim_ready = false;
            }
            xn_ready = true;
        }
    } else if !run_lm_head || batch > 1 || (pp_dist.is_some() && pp_rank + 1 < pp_ws) {
        hyperconn::qwen4_hc_inject(
            dev,
            &scratch.residual,
            &scratch.q4_block_out,
            &scratch.q4_hc_inj,
            batch,
            hc,
            h,
        );
        xn_ready = false;
        xn_fwht_q8_ready = false;
        xn_f32_fwht_ready = false;
        xn_slim_ready = false;
    } else {
        let head_quant = dev.supports_f16 && h.is_multiple_of(32);
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let head_hip = dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
            dev,
            &scratch.residual,
            Some(&scratch.q4_block_out),
            Some(&scratch.q4_hc_inj),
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
            None,
            hc,
            h,
            eps,
            false,
        );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let head_hip = false;
        if !head_hip {
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                dev,
                &scratch.residual,
                &scratch.q4_block_out,
                &scratch.q4_hc_inj,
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
        xn_ready = true;
        xn_fwht_q8_ready = false;
        xn_f32_fwht_ready = false;
        xn_slim_ready = false;
    }
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc3) {
        let _ = dev.sync();
        prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    *xn_r = xn_ready;
    *xn_f = xn_fwht_q8_ready;
    *xn_ff = xn_f32_fwht_ready;
    *xn_s = xn_slim_ready;
}
