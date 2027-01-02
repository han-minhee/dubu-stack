use super::*;

use crate::models::arch::{PackedMoeProj, add_inplace};
use crate::models::config::ModelConfig;
use crate::models::lora::{LoraExecMode, LoraRuntimeContext};
pub(super) use crate::models::lora::{apply_lora_2d, has_lora_target, lora_pair_single};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, gemv, lora, moe, quant};
use std::time::Instant;

pub(super) fn qwen4_self_draft_topk(k_used: usize) -> usize {
    static TOPK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *TOPK.get_or_init(|| {
        std::env::var("DUBU_SELF_DRAFT_TOP_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    match ov {
        Some(v) => v.clamp(1, k_used),
        None => k_used.div_ceil(2).max(2).min(k_used),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_run_qwen4_ffn_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
) {
    gpu_run_qwen4_ffn_into_scratch_ex(
        dev,
        cfg,
        ffn,
        batch,
        cur_already_q8_1,
        cur_fwht_q8_1_ready,
        false,
        profile,
        scratch,
        layer_idx,
        lora,
        false,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_run_qwen4_ffn_into_scratch_ex(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
) {
    gpu_run_qwen4_ffn_into_scratch_with_scope(
        dev,
        cfg,
        ffn,
        batch,
        cur_already_q8_1,
        cur_fwht_q8_1_ready,
        cur_f32_fwht_ready,
        profile,
        scratch,
        layer_idx,
        lora,
        draft_mode,
        npu,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_run_qwen4_ffn_into_scratch_with_scope(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
    mut scoped: Option<&mut crate::models::scope::ScopedRunControl<'_>>,
) {
    let h = cfg.hidden_size;
    let n_exp = ffn.gate_exps.n_experts();
    let d_ff = ffn.gate_exps.rows_per_expert();
    let base_k_used = cfg.n_experts_used.min(n_exp).max(1);
    let k_used = if draft_mode && batch == 1 {
        qwen4_self_draft_topk(base_k_used)
    } else if let Some(b_exp) = scratch.moe_spec_expert_budget {
        b_exp.clamp(1, base_k_used)
    } else {
        base_k_used
    };
    let scale = cfg.frontier.expert_weights_scale;
    let renorm = cfg.frontier.expert_weights_norm;

    // 1. Router logits -> 100% GPU top-k softmax
    let t_rt = profile.as_ref().map(|_| Instant::now());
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
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_rt) {
        let _ = dev.sync();
        prof.moe_router_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Shared expert (SwiGLU + scalar gate logit)
    let t_sh = profile.as_ref().map(|_| Instant::now());
    let sh_g_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let sh_u_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let sh_d_name = format!("blk.{layer_idx}.ffn_down_shexp.weight");
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
    let sh_has_lora = has_lora_target(lora, &sh_g_name)
        || has_lora_target(lora, &sh_u_name)
        || has_lora_target(lora, &sh_d_name)
        || capture_io;
    let npu_sh = npu.filter(|n| {
        batch > 1
            && batch >= n.config.effective_prefill_min_batch()
            && !sh_has_lora
            && !cur_fwht_q8_1_ready
    });
    let concurrent_sh = ffn.shared.as_ref().and_then(|sh| {
        let n = npu_sh?;
        if !n.config.parallel_split
            || !(n.should_parallel_split_gemm(
                dubu_core::core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ) || n.should_offload_prefill_gemm(
                dubu_core::core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ))
        {
            return None;
        }
        let sh_w = crate::models::npu_bridge::prepare_shared_expert_weights(
            dev, n, &sh.gate, &sh.up, &sh.down,
        )?;
        let x_host = dev.read_f32(&scratch.q4_cur).ok()?;
        Some((n, sh, sh_w, x_host))
    });

    let mut run_sync_shared_expert = |shared_npu: Option<&dubu_npu::npu::NpuSession>| {
        if let Some(sh) = &ffn.shared {
            let use_fused_b1 = batch == 1
                && !sh_has_lora
                && dev.supports_f16
                && sh.down.can_gemv_q8_0_b1()
                && sh.down.cols().is_multiple_of(32)
                && matches!(
                    (&sh.gate, &sh.up),
                    (
                        WeightMatrix::Q8_0SoA {
                            rows: gr,
                            cols: gc,
                            qs_row_stride_u32: gqs,
                            scales_per_row_u32: gss,
                            ..
                        },
                        WeightMatrix::Q8_0SoA {
                            rows: ur,
                            cols: uc,
                            qs_row_stride_u32: uqs,
                            scales_per_row_u32: uss,
                            ..
                        }
                    ) if gr == ur
                        && gc == uc
                        && gqs == uqs
                        && gss == uss
                        && gr.is_multiple_of(32)
                        && gc.is_multiple_of(32)
                        && cur_already_q8_1
                );
            if use_fused_b1 {
                if let (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: s_rows,
                        cols: s_cols,
                        qs_row_stride_u32: qstride,
                        scales_per_row_u32: sstride,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        ..
                    },
                ) = (&sh.gate, &sh.up)
                {
                    gemv::gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        *s_rows,
                        *s_cols,
                        *qstride,
                        *sstride,
                    );
                    sh.down.linear_prequantized_q8_1(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.q4_moe_sh_out,
                    );
                }
            } else if let Some(n) = shared_npu
                && crate::models::npu_bridge::will_dispatch_pair_npu(Some(n), &sh.up, batch)
            {
                n.record_shared_expert_op();
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    Some(n),
                    &sh.gate,
                    &sh.up,
                    &scratch.q4_cur,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh.gate.rows(),
                );
                sh.down.linear_maybe_npu(
                    dev,
                    Some(n),
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if batch == 1
                && sh.gate.supports_fwht_q8_1_dp4a(dev)
                && sh.up.supports_fwht_q8_1_dp4a(dev)
                && h.is_multiple_of(32)
                && !sh_has_lora
                && scratch.x_q8_sums.len >= h / 32
                && scratch.x_q8_sums_alt.len >= h / 32
            {
                let sh_rows = sh.gate.rows();
                let fused_sh_ok = cur_fwht_q8_1_ready
                    && dev.has_fixed_plane_dim(32)
                    && sh.down.supports_fwht_q8_1_dp4a(dev)
                    && sh_rows.is_multiple_of(32)
                    && scratch.x_q8_qs_alt.len >= (sh_rows / 4).next_multiple_of(4)
                    && scratch.x_q8_scales_alt.len >= sh_rows / 32
                    && scratch.x_q8_sums_alt.len >= sh_rows / 32
                    && matches!(
                        (&sh.gate, &sh.up),
                        (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                            | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                            | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
                    );
                if fused_sh_ok {
                    match (&sh.gate, &sh.up) {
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
                        ) => {
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let sh_hip =
                                dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                );
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let sh_hip = false;
                            if !sh_hip {
                                quant::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                );
                            }
                        }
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
                        ) => {
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let sh_hip = if sh_rows <= 512
                                && h >= 2048
                                && scratch.gate.len >= sh_rows
                                && dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_sdot4(
                                    dev,
                                    g_b4,
                                    g_b1,
                                    g_sc,
                                    u_b4,
                                    u_b1,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    sh_rows,
                                    h,
                                ) {
                                if !dubu_kernels::kernels::hiprtc::try_fwht32_q8_1_blocksum_w32(
                                    dev,
                                    &scratch.gate,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                ) {
                                    quant::fwht_rows_block32_q8_1_blocksum(
                                        dev,
                                        &scratch.gate,
                                        &scratch.x_q8_qs_alt,
                                        &scratch.x_q8_scales_alt,
                                        &scratch.x_q8_sums_alt,
                                        sh_rows,
                                    );
                                }
                                true
                            } else {
                                dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
                                    dev,
                                    g_b4,
                                    g_b1,
                                    g_sc,
                                    u_b4,
                                    u_b1,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                )
                            };
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let sh_hip = false;
                            if !sh_hip {
                                quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                    dev,
                                    g_b4,
                                    g_b1,
                                    g_sc,
                                    u_b4,
                                    u_b1,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                    5,
                                );
                            }
                        }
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
                        ) => {
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let sh_hip =
                                dubu_kernels::kernels::hiprtc::try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32(
                                    dev,
                                    g_b4,
                                    g_b2,
                                    g_sc,
                                    u_b4,
                                    u_b2,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                );
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let sh_hip = false;
                            if !sh_hip {
                                quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                                    dev,
                                    g_b4,
                                    g_b2,
                                    g_sc,
                                    u_b4,
                                    u_b2,
                                    u_sc,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    sh_rows,
                                    h,
                                    6,
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                    qwen4_linear_prequantized_fwht_q8_1_blocksum(
                        &sh.down,
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        &scratch.q4_moe_sh_out,
                    );
                } else {
                    if cur_fwht_q8_1_ready
                        && qwen4_linear_prequantized_fwht_q8_1_blocksum(
                            &sh.gate,
                            dev,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            &scratch.gate,
                        )
                        && qwen4_linear_prequantized_fwht_q8_1_blocksum(
                            &sh.up,
                            dev,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            &scratch.up,
                        )
                    {
                    } else {
                        sh.gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            1,
                        );
                        sh.up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            1,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        sh_rows,
                    );
                    sh.down.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                    );
                }
            } else if sh.gate.expects_fwht_input()
                && sh.up.expects_fwht_input()
                && h.is_multiple_of(32)
                && (cur_f32_fwht_ready || scratch.partial_scratch.len >= batch * h)
            {
                let x_rot = if cur_f32_fwht_ready && scratch.q4_hc_gate.len >= batch * h {
                    &scratch.q4_hc_gate
                } else {
                    quant::fwht_rows_block32(
                        dev,
                        &scratch.q4_cur,
                        &scratch.partial_scratch,
                        batch * h,
                    );
                    &scratch.partial_scratch
                };
                sh.gate
                    .linear_pre_fwht(dev, x_rot, &scratch.gate, &scratch.partial_scratch, batch);
                sh.up
                    .linear_pre_fwht(dev, x_rot, &scratch.up, &scratch.partial_scratch, batch);
                if let Some(LoraRuntimeContext::Single(adapter)) = lora
                    && !adapter.exec_mode.is_merged()
                    && matches!(
                        adapter.exec_mode,
                        LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
                    )
                    && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
                    && let Some(grp) = adapter.packed_sh_gu.get(&layer_idx)
                {
                    grp.apply_2(
                        dev,
                        &scratch.q4_cur,
                        &scratch.lora_h,
                        &scratch.gate,
                        &scratch.up,
                        batch,
                        adapter.user_scale,
                    );
                } else if sh_has_lora {
                    let sh_dim = sh.gate.rows();
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_g_name,
                        &scratch.q4_cur,
                        &scratch.gate,
                        &scratch.lora_h,
                        batch,
                        sh_dim,
                    );
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_u_name,
                        &scratch.q4_cur,
                        &scratch.up,
                        &scratch.lora_h,
                        batch,
                        sh_dim,
                    );
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh.gate.rows(),
                );
                sh.down.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                if sh_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_d_name,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut()
                    && capture_io
                {
                    let _ = sc.record_last_row_io(
                        dev,
                        sh_d_name.clone(),
                        &scratch.gate,
                        sh.down.cols(),
                        &scratch.q4_moe_sh_out,
                        h,
                        batch,
                    );
                }
            } else {
                if batch == 1
                    && !sh_has_lora
                    && let (
                        WeightMatrix::Q4KSoA {
                            qs: g_qs,
                            scales_mins: g_sm,
                            rows: g_rows,
                            cols: g_cols,
                        },
                        WeightMatrix::Q4KSoA {
                            qs: u_qs,
                            scales_mins: u_sm,
                            rows: u_rows,
                            cols: u_cols,
                        },
                    ) = (&sh.gate, &sh.up)
                    && *g_rows == *u_rows
                    && *g_cols == h
                    && *u_cols == h
                    && h >= 256
                    && h.is_multiple_of(256)
                    && g_qs.len.is_multiple_of(4)
                    && u_qs.len.is_multiple_of(4)
                    && scratch.q4_cur.len.is_multiple_of(4)
                {
                    gemv::gemv_q4k_soa_gate_up_swiglu_b1(
                        dev,
                        g_qs,
                        g_sm,
                        u_qs,
                        u_sm,
                        &scratch.q4_cur,
                        &scratch.gate,
                        *g_rows,
                        h,
                    );
                } else {
                    let cur_same_x = cur_already_q8_1
                        && !sh.gate.expects_fwht_input()
                        && !sh.up.expects_fwht_input();
                    if cur_same_x {
                        sh.gate.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                        sh.up.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                    } else {
                        sh.gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                        sh.up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                    }
                    if let Some(LoraRuntimeContext::Single(adapter)) = lora
                        && !adapter.exec_mode.is_merged()
                        && matches!(
                            adapter.exec_mode,
                            LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
                        )
                        && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
                        && let Some(grp) = adapter.packed_sh_gu.get(&layer_idx)
                    {
                        grp.apply_2(
                            dev,
                            &scratch.q4_cur,
                            &scratch.lora_h,
                            &scratch.gate,
                            &scratch.up,
                            batch,
                            adapter.user_scale,
                        );
                    } else if sh_has_lora {
                        let sh_dim = sh.gate.rows();
                        apply_lora_2d(
                            dev,
                            lora,
                            &sh_g_name,
                            &scratch.q4_cur,
                            &scratch.gate,
                            &scratch.lora_h,
                            batch,
                            sh_dim,
                        );
                        apply_lora_2d(
                            dev,
                            lora,
                            &sh_u_name,
                            &scratch.q4_cur,
                            &scratch.up,
                            &scratch.lora_h,
                            batch,
                            sh_dim,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * sh.gate.rows(),
                    );
                }
                sh.down.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.q4_moe_sh_out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                if sh_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_d_name,
                        &scratch.gate,
                        &scratch.q4_moe_sh_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut()
                    && capture_io
                {
                    let _ = sc.record_last_row_io(
                        dev,
                        sh_d_name.clone(),
                        &scratch.gate,
                        sh.down.cols(),
                        &scratch.q4_moe_sh_out,
                        h,
                        batch,
                    );
                }
            }

            if ffn.router_has_shared_gate || sh_gate_fused_in_router {
                Some((&scratch.q4_moe_sh_out, &scratch.q4_moe_sh_gate))
            } else if let Some(gi) = &sh.gate_inp {
                gi.linear(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_moe_sh_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                Some((&scratch.q4_moe_sh_out, &scratch.q4_moe_sh_gate))
            } else {
                None
            }
        } else {
            None
        }
    };

    let shared_opt = if concurrent_sh.is_none() {
        let out = run_sync_shared_expert(npu_sh);
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_sh) {
            let _ = dev.sync();
            prof.moe_shared_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        out
    } else {
        None
    };

    // 3. Routed MoE experts (100% GPU: Q8_0xQ8_1 direct for batch<=16, bucket-sorted grouped for batch>16)
    let t_ex = profile.as_ref().map(|_| Instant::now());
    let run_routed_moe = |shared_opt: Option<(&GpuBuffer, &GpuBuffer)>| {
        let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
            crate::models::arch::materialize_active_moe_trio(
                dev,
                &ffn.gate_exps,
                &ffn.up_exps,
                &ffn.down_exps,
                &scratch.q4_moe_top_idx,
                batch * k_used,
            )
            .expect("materialize active MoE trio");
        let gate_exps = &*gate_staged;
        let up_exps = &*up_staged;
        let down_exps = &*down_staged;
        let s1_top_idx = &*s1_top_idx;
        let s2_top_idx = &*s2_top_idx;
        let eff_n_exp = gate_exps.n_experts();
        match (gate_exps, up_exps, down_exps) {
            (
                PackedMoeProj::Q8_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    qs_row_stride_u32: gu_qstride,
                    scales_per_row_u32: gu_sstride,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: dn_qstride,
                    scales_per_row_u32: dn_sstride,
                    ..
                },
            ) if dev.supports_f16 && h.is_multiple_of(32) && d_ff.is_multiple_of(32) => {
                let moe_g_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
                let moe_u_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
                let moe_d_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
                let moe_g_lora = lora_pair_single(lora, &moe_g_name);
                let moe_u_lora = lora_pair_single(lora, &moe_u_name);
                let moe_d_lora = lora_pair_single(lora, &moe_d_name);

                if !same_idx || moe_g_lora.is_some() || moe_u_lora.is_some() {
                    moe::moe_stage1_split_q8_0_soa_f32(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.q4_cur,
                        s1_top_idx,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *gu_qstride,
                        *gu_sstride,
                    );
                    if let Some((ad, gp)) = moe_g_lora {
                        gp.apply_moe_topk(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            batch,
                            k_used,
                            ad.user_scale,
                            false,
                            false,
                        );
                    }
                    if let Some((ad, up)) = moe_u_lora {
                        up.apply_moe_topk(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            batch,
                            k_used,
                            ad.user_scale,
                            false,
                            false,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        &scratch.q4_moe_act,
                        batch * k_used * d_ff,
                    );
                    moe::moe_stage2_q8_0_soa_f32(
                        dev,
                        d_qs,
                        d_sc,
                        &scratch.q4_moe_act,
                        s2_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *dn_qstride,
                        *dn_sstride,
                    );
                    if let Some((ad, dp)) = moe_d_lora {
                        dp.apply_moe_topk(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_block_out,
                            batch,
                            k_used,
                            ad.user_scale,
                            true,
                            true,
                        );
                    }
                    if let Some((sh_out, sh_gate)) = shared_opt {
                        moe::add_sigmoid_gated_inplace(
                            dev,
                            &scratch.q4_block_out,
                            sh_out,
                            sh_gate,
                            batch,
                            h,
                        );
                    }
                } else {
                    if !cur_already_q8_1
                        || (batch > 1 && batch <= dev.profile.dense_gemv_max_batch.min(8))
                    {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.q4_cur,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                            h,
                        );
                    }
                    if batch == 1 || (batch <= 16 && (eff_n_exp > 512 || moe_d_lora.is_some())) {
                        moe::moe_forward_q8_0_direct(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                        if let Some((ad, dp)) = moe_d_lora {
                            lora::dequantize_q8_1_slots_to_f32(
                                dev,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.q4_moe_act,
                                None,
                                batch * k_used,
                                d_ff,
                            );
                            dp.apply_moe_topk(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_block_out,
                                batch,
                                k_used,
                                ad.user_scale,
                                true,
                                true,
                            );
                        }
                    } else if batch <= 16 {
                        moe::moe_forward_q8_0_grouped_no_wmma(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_expert_offsets,
                            &scratch.q4_moe_sorted_tok,
                            &scratch.q4_moe_sorted_w,
                            &scratch.q4_moe_slot_to_sorted,
                            &scratch.q4_moe_grouped_x_qs,
                            &scratch.q4_moe_grouped_x_sc,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_grouped_out,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                    } else {
                        moe::moe_forward_q8_0_grouped(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_expert_offsets,
                            &scratch.q4_moe_sorted_tok,
                            &scratch.q4_moe_sorted_w,
                            &scratch.q4_moe_slot_to_sorted,
                            &scratch.q4_moe_grouped_x_qs,
                            &scratch.q4_moe_grouped_x_sc,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_grouped_out,
                            shared_opt,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                            *gu_qstride,
                            *gu_sstride,
                            *dn_qstride,
                            *dn_sstride,
                        );
                        if let Some((ad, dp)) = moe_d_lora {
                            lora::dequantize_q8_1_slots_to_f32(
                                dev,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.q4_moe_act,
                                Some(&scratch.q4_moe_slot_to_sorted),
                                batch * k_used,
                                d_ff,
                            );
                            dp.apply_moe_topk(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_block_out,
                                batch,
                                k_used,
                                ad.user_scale,
                                true,
                                true,
                            );
                        }
                    }
                }
            }
            (
                PackedMoeProj::F32 { buf: g_buf, .. },
                PackedMoeProj::F32 { buf: u_buf, .. },
                PackedMoeProj::F32 { buf: d_buf, .. },
            ) => {
                moe::moe_forward_f32_packed(
                    dev,
                    g_buf,
                    u_buf,
                    d_buf,
                    &scratch.q4_cur,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.gate,
                    shared_opt,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            }
            _ => {
                let mut fused_shared_add = false;
                let b1_dp4a_ok = batch == 1
                    && same_idx
                    && dev.supports_native_dp4a
                    && dev.supports_f16
                    && dev.plane_size_min >= 16
                    && h.is_multiple_of(32)
                    && d_ff.is_multiple_of(32)
                    && scratch.q4_cur.len.is_multiple_of(4)
                    && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                    && scratch.q4_moe_grouped_out.len >= h / 32
                    && scratch.x_q8_sums.len >= h / 32
                    && scratch.q4_moe_act_qs.len >= (k_used * d_ff / 4).next_multiple_of(4)
                    && scratch.q4_moe_act_sc.len >= k_used * d_ff / 32
                    && scratch.moe_act_q8_sums.len >= k_used * d_ff / 32;
                let ensure_b1_fwht = |ready: bool| {
                    if !ready {
                        quant::fwht_rows_block32_q8_1_blocksum(
                            dev,
                            &scratch.q4_cur,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            h,
                        );
                    }
                };
                if b1_dp4a_ok
                    && let (
                        PackedMoeProj::UProg24 {
                            plane_hi: g_hi,
                            plane_lo: g_lo,
                            scales: g_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: u_hi,
                            plane_lo: u_lo,
                            scales: u_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: d_hi,
                            plane_lo: d_lo,
                            scales: d_sc,
                            ..
                        },
                    ) = (&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps)
                    && g_hi.len.is_multiple_of(2)
                    && g_lo.len.is_multiple_of(2)
                    && u_hi.len.is_multiple_of(2)
                    && u_lo.len.is_multiple_of(2)
                    && d_hi.len.is_multiple_of(2)
                    && d_lo.len.is_multiple_of(2)
                {
                    ensure_b1_fwht(cur_fwht_q8_1_ready);
                    if draft_mode
                        && scratch.q4_moe_act.len >= (k_used * d_ff / 4).next_multiple_of(4)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff / 32
                    {
                        moe::moe_forward_uprog24_draft_q8_1(
                            dev,
                            g_hi,
                            g_sc,
                            u_hi,
                            u_sc,
                            d_hi,
                            d_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_act_rot,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.q4_block_out,
                            h,
                            d_ff,
                            k_used,
                            false,
                            1.0,
                            0.0,
                        );
                    } else {
                        moe::moe_forward_uprog24_q8_1_blocksum(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            d_hi,
                            d_lo,
                            d_sc,
                            &scratch.mm_moe_tile_meta,
                            &scratch.q4_moe_grouped_out,
                            &scratch.x_q8_sums,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.moe_act_q8_sums,
                            shared_opt.map(|(s, _)| s),
                            shared_opt.map(|(_, g)| g),
                            &scratch.q4_block_out,
                            1,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        );
                    }
                    fused_shared_add = true;
                } else {
                    let b1_dp4a_mixed_will_handle = b1_dp4a_ok
                        && dev.has_fixed_plane_dim(32)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff
                        && matches!(
                            (gate_exps, up_exps, down_exps),
                            (
                                PackedMoeProj::UProg24 { .. },
                                PackedMoeProj::UProg24 { .. },
                                PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
                            )
                        );
                    let needs_x_rot = !b1_dp4a_mixed_will_handle
                        && (gate_exps.expects_fwht_input() || up_exps.expects_fwht_input());
                    let x_rot_tmp;
                    let x_rot = if needs_x_rot {
                        if cur_f32_fwht_ready && scratch.q4_hc_gate.len >= batch * h {
                            Some(&scratch.q4_hc_gate)
                        } else {
                            let buf = if scratch.partial_scratch.len >= batch * h {
                                &scratch.partial_scratch
                            } else {
                                x_rot_tmp = dev.empty_f32(batch * h);
                                &x_rot_tmp
                            };
                            quant::fwht_rows_block32(dev, &scratch.q4_cur, buf, batch * h);
                            Some(buf)
                        }
                    } else {
                        None
                    };
                    if same_idx
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                    {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let handled_i8_st = {
                            let use_i8_st = std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
                                .ok()
                                .and_then(|s| s.trim().parse::<u8>().ok())
                                .is_some_and(|v| v >= 4);
                            let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
                            let n_experts = g_sc.len / gu_sc_stride.max(1);
                            let n_slots = batch * k_used;
                            let max_super = (n_experts + n_slots / 32).min(n_slots).max(1);
                            let max_legacy =
                                (n_slots / 16 + n_experts.min(512)).min(n_slots).max(1);
                            let x_blocks = batch * (h / 32);
                            let act_blocks = n_slots * (d_ff / 32);
                            use_i8_st
                                && batch >= 128
                                && dev.supports_cmma_f16_f32
                                && dev.profile.plane_dim == 32
                                && (1..=512).contains(&n_experts)
                                && h.is_multiple_of(128)
                                && d_ff.is_multiple_of(128)
                                && scratch.mm_moe_super_meta.len >= max_super * 68
                                && scratch.mm_moe_super_count.len >= 1
                                && scratch.mm_moe_tile_meta.len >= max_legacy * 34
                                && scratch.mm_moe_tile_count.len >= 1
                                && scratch.q4_block_out.len >= batch * h
                                && scratch.q4_moe_grouped_x_qs.len >= x_blocks * 8
                                && scratch.q4_moe_grouped_x_sc.len >= x_blocks
                                && scratch.q4_moe_act_qs.len >= act_blocks * 8
                                && scratch.q4_moe_act_sc.len >= act_blocks
                                && dubu_kernels::kernels::hiprtc::try_moe_supertile_build(
                                    dev,
                                    s1_top_idx,
                                    &scratch.mm_moe_super_meta,
                                    &scratch.mm_moe_super_count,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.mm_moe_tile_count,
                                    n_slots,
                                    k_used,
                                    n_experts,
                                )
                                && dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                                    dev,
                                    x_rot.expect("uprog24 requires FWHT input"),
                                    &scratch.q4_moe_grouped_x_qs,
                                    &scratch.q4_moe_grouped_x_sc,
                                    x_blocks,
                                )
                                && dubu_kernels::kernels::hiprtc::try_moe_supertile_stage1_uprog24_i8(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    &scratch.q4_moe_grouped_x_qs,
                                    &scratch.q4_moe_grouped_x_sc,
                                    &scratch.mm_moe_super_meta,
                                    &scratch.mm_moe_super_count,
                                    &scratch.q4_moe_act_qs,
                                    &scratch.q4_moe_act_sc,
                                    d_ff,
                                    h,
                                    k_used,
                                    d_ff / 64,
                                    d_ff.div_ceil(4) * 4 * (h / 32) * 2,
                                    gu_sc_stride,
                                    max_super,
                                )
                                && {
                                    dubu_kernels::kernels::sampling::zero_f32(
                                        dev,
                                        &scratch.q4_block_out,
                                        batch * h,
                                    );
                                    dubu_kernels::kernels::hiprtc::try_moe_supertile_stage2_uprog24_i8(
                                        dev,
                                        d_hi,
                                        d_lo,
                                        d_sc,
                                        &scratch.q4_moe_act_qs,
                                        &scratch.q4_moe_act_sc,
                                        &scratch.mm_moe_super_meta,
                                        &scratch.mm_moe_super_count,
                                        &scratch.q4_moe_top_w,
                                        &scratch.q4_block_out,
                                        h,
                                        d_ff,
                                        k_used,
                                        h / 128,
                                        h.div_ceil(4) * 4 * (d_ff / 32) * 2,
                                        h.div_ceil(4) * (d_ff / 32),
                                        max_super,
                                        true,
                                    )
                                }
                        };
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let handled_i8_st = false;
                        let handled = handled_i8_st
                            || if crate::models::arch::select_packed_moe_supertile_route(
                                moe::qwen4_supertile_level(),
                                false,
                                batch,
                                h,
                                d_ff,
                                k_used,
                                eff_n_exp,
                                2,
                                crate::models::arch::SupertileMoeProjFormat::UProg24,
                                crate::models::arch::SupertileMoeProjFormat::UProg24,
                                crate::models::arch::SupertileMoeProjFormat::UProg24,
                                false,
                            )
                            .use_supertile
                            {
                                moe::qwen4_dq4_moe_forward_supertile(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    d_hi,
                                    d_lo,
                                    d_sc,
                                    x_rot.expect("uprog24 requires FWHT input"),
                                    s1_top_idx,
                                    &scratch.q4_moe_top_w,
                                    &scratch.q4_moe_act_rot,
                                    Some(&scratch.q4_moe_grouped_out),
                                    Some((
                                        &scratch.q4_moe_grouped_x_qs,
                                        &scratch.q4_moe_grouped_x_sc,
                                    )),
                                    Some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc)),
                                    &scratch.mm_moe_super_meta,
                                    &scratch.mm_moe_super_count,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.mm_moe_tile_count,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                )
                            } else {
                                false
                            };
                        if !handled {
                            moe::moe_forward_uprog24_ex(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                d_hi,
                                d_lo,
                                d_sc,
                                x_rot.expect("uprog24 requires FWHT input"),
                                s1_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_act_rot,
                                None,
                                Some(&scratch.q4_moe_grouped_out),
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                                &scratch.q4_block_out,
                                batch,
                                h,
                                d_ff,
                                k_used,
                                false,
                                1.0,
                                0.0,
                                false,
                            );
                        }
                    } else if same_idx
                        && batch > 1
                        && crate::models::arch::select_packed_moe_supertile_route(
                            moe::qwen4_supertile_level(),
                            false,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            eff_n_exp,
                            2,
                            crate::models::arch::SupertileMoeProjFormat::UProg24,
                            crate::models::arch::SupertileMoeProjFormat::UProg24,
                            crate::models::arch::SupertileMoeProjFormat::U3Sliced,
                            false,
                        )
                        .use_supertile
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && ({
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let handled_dq3_i8 = {
                                let use_i8_st = std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
                                    .ok()
                                    .and_then(|s| s.trim().parse::<u8>().ok())
                                    .is_some_and(|v| v >= 4);
                                let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
                                let n_experts = g_sc.len / gu_sc_stride.max(1);
                                let n_slots = batch * k_used;
                                let max_super = (n_experts + n_slots / 32).min(n_slots).max(1);
                                let max_legacy =
                                    (n_slots / 16 + n_experts.min(512)).min(n_slots).max(1);
                                let x_blocks = batch * (h / 32);
                                let act_blocks = n_slots * (d_ff / 32);
                                let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
                                use_i8_st
                                    && batch >= 128
                                    && dev.supports_cmma_f16_f32
                                    && dev.profile.plane_dim == 32
                                    && (1..=512).contains(&n_experts)
                                    && h.is_multiple_of(128)
                                    && d_ff.is_multiple_of(128)
                                    && scratch.mm_moe_super_meta.len >= max_super * 68
                                    && scratch.mm_moe_super_count.len >= 1
                                    && scratch.mm_moe_tile_meta.len >= max_legacy * 34
                                    && scratch.mm_moe_tile_count.len >= 1
                                    && scratch.q4_block_out.len >= batch * h
                                    && scratch.q4_moe_grouped_x_qs.len >= x_blocks * 8
                                    && scratch.q4_moe_grouped_x_sc.len >= x_blocks
                                    && scratch.q4_moe_act_qs.len >= act_blocks * 8
                                    && scratch.q4_moe_act_sc.len >= act_blocks
                                    && dubu_kernels::kernels::hiprtc::try_moe_supertile_build(
                                        dev,
                                        s1_top_idx,
                                        &scratch.mm_moe_super_meta,
                                        &scratch.mm_moe_super_count,
                                        &scratch.mm_moe_tile_meta,
                                        &scratch.mm_moe_tile_count,
                                        n_slots,
                                        k_used,
                                        n_experts,
                                    )
                                    && dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                                        dev,
                                        x_rot.expect("uprog24 requires FWHT input"),
                                        &scratch.q4_moe_grouped_x_qs,
                                        &scratch.q4_moe_grouped_x_sc,
                                        x_blocks,
                                    )
                                    && dubu_kernels::kernels::hiprtc::try_moe_supertile_stage1_uprog24_i8(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        &scratch.q4_moe_grouped_x_qs,
                                        &scratch.q4_moe_grouped_x_sc,
                                        &scratch.mm_moe_super_meta,
                                        &scratch.mm_moe_super_count,
                                        &scratch.q4_moe_act_qs,
                                        &scratch.q4_moe_act_sc,
                                        d_ff,
                                        h,
                                        k_used,
                                        d_ff / 64,
                                        d_ff.div_ceil(4) * 4 * (h / 32) * 2,
                                        gu_sc_stride,
                                        max_super,
                                    )
                                    && {
                                        dubu_kernels::kernels::sampling::zero_f32(
                                            dev,
                                            &scratch.q4_block_out,
                                            batch * h,
                                        );
                                        dubu_kernels::kernels::hiprtc::try_moe_supertile_stage2_u3_i8(
                                            dev,
                                            d_b2,
                                            d_b1,
                                            d_sc,
                                            &scratch.q4_moe_act_qs,
                                            &scratch.q4_moe_act_sc,
                                            &scratch.mm_moe_super_meta,
                                            &scratch.mm_moe_super_count,
                                            &scratch.q4_moe_top_w,
                                            &scratch.q4_block_out,
                                            h,
                                            d_ff,
                                            k_used,
                                            h / 128,
                                            dn_sc_stride * 8,
                                            dn_sc_stride * 4,
                                            dn_sc_stride,
                                            max_super,
                                            true,
                                        )
                                    }
                            };
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let handled_dq3_i8 = false;
                            handled_dq3_i8
                                || moe::qwen4_dq3_moe_forward_supertile(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    d_b2,
                                    d_b1,
                                    d_sc,
                                    x_rot.expect("uprog24 requires FWHT input"),
                                    s1_top_idx,
                                    &scratch.q4_moe_top_w,
                                    &scratch.q4_moe_act_rot,
                                    Some(&scratch.q4_moe_grouped_out),
                                    Some((
                                        &scratch.q4_moe_grouped_x_qs,
                                        &scratch.q4_moe_grouped_x_sc,
                                    )),
                                    Some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc)),
                                    &scratch.mm_moe_super_meta,
                                    &scratch.mm_moe_super_count,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.mm_moe_tile_count,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                )
                        })
                    {
                    } else if b1_dp4a_ok
                        && dev.has_fixed_plane_dim(32)
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && g_hi.len.is_multiple_of(2)
                        && g_lo.len.is_multiple_of(2)
                        && u_hi.len.is_multiple_of(2)
                        && u_lo.len.is_multiple_of(2)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff
                    {
                        ensure_b1_fwht(cur_fwht_q8_1_ready);
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_hiprtc_mix = std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
                            && d_b2.len.is_multiple_of(4)
                            && d_b1.len.is_multiple_of(4)
                            && dubu_kernels::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                s1_top_idx,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.moe_act_q8_sums,
                                1,
                                h,
                                d_ff,
                                k_used,
                                d_ff.div_ceil(4) * 4 * (h / 32),
                                d_ff.div_ceil(4) * (h / 32),
                                1.0,
                                0.0,
                                0,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_hiprtc_mix = false;
                        if did_hiprtc_mix {
                            moe::moe_stage2_u3_sliced_q8_1_blocksum(
                                dev,
                                d_b2,
                                d_b1,
                                d_sc,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.moe_act_q8_sums,
                                s2_top_idx,
                                &scratch.q4_moe_top_w,
                                shared_opt.map(|(s, _)| s),
                                shared_opt.map(|(_, g)| g),
                                &scratch.q4_block_out,
                                1,
                                h,
                                d_ff,
                                k_used,
                            );
                        } else {
                            moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                s1_top_idx,
                                &scratch.q4_moe_act_rot,
                                1,
                                h,
                                d_ff,
                                k_used,
                                1.0,
                                0.0,
                                0,
                            );
                            moe::moe_stage2_u3_sliced_splitk(
                                dev,
                                d_b2,
                                d_b1,
                                d_sc,
                                &scratch.q4_moe_act_rot,
                                s2_top_idx,
                                &scratch.q4_moe_top_w,
                                shared_opt.map(|(s, _)| s),
                                shared_opt.map(|(_, g)| g),
                                &scratch.partial_scratch,
                                &scratch.q4_block_out,
                                1,
                                h,
                                d_ff,
                                k_used,
                                0,
                            );
                        }
                        fused_shared_add = true;
                    } else if b1_dp4a_ok
                        && dev.has_fixed_plane_dim(32)
                        && let (
                            PackedMoeProj::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && g_hi.len.is_multiple_of(2)
                        && g_lo.len.is_multiple_of(2)
                        && u_hi.len.is_multiple_of(2)
                        && u_lo.len.is_multiple_of(2)
                        && scratch.q4_moe_act_rot.len >= k_used * d_ff
                    {
                        ensure_b1_fwht(cur_fwht_q8_1_ready);
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_hiprtc_mix = std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
                            && d_b2.len.is_multiple_of(4)
                            && dubu_kernels::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                s1_top_idx,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.moe_act_q8_sums,
                                1,
                                h,
                                d_ff,
                                k_used,
                                d_ff.div_ceil(4) * 4 * (h / 32),
                                d_ff.div_ceil(4) * (h / 32),
                                1.0,
                                0.0,
                                0,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_hiprtc_mix = false;
                        if did_hiprtc_mix {
                            moe::moe_stage2_u2_i8_q8_1_blocksum(
                                dev,
                                d_b2,
                                d_sc,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                &scratch.moe_act_q8_sums,
                                s2_top_idx,
                                &scratch.q4_moe_top_w,
                                shared_opt.map(|(s, _)| s),
                                shared_opt.map(|(_, g)| g),
                                &scratch.q4_block_out,
                                1,
                                h,
                                d_ff,
                                k_used,
                            );
                        } else {
                            moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                s1_top_idx,
                                &scratch.q4_moe_act_rot,
                                1,
                                h,
                                d_ff,
                                k_used,
                                1.0,
                                0.0,
                                0,
                            );
                            moe::moe_stage2_u2_i8_splitk(
                                dev,
                                d_b2,
                                d_sc,
                                &scratch.q4_moe_act_rot,
                                s2_top_idx,
                                &scratch.q4_moe_top_w,
                                shared_opt.map(|(s, _)| s),
                                shared_opt.map(|(_, g)| g),
                                &scratch.partial_scratch,
                                &scratch.q4_block_out,
                                1,
                                h,
                                d_ff,
                                k_used,
                                0,
                            );
                        }
                        fused_shared_add = true;
                    } else if same_idx
                        && let (
                            PackedMoeProj::U3Sliced {
                                plane_b2: g_b2,
                                plane_b1: g_b1,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: u_b2,
                                plane_b1: u_b1,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_u3_sliced_grouped_wmma(
                            dev,
                            g_b2,
                            g_b1,
                            g_sc,
                            u_b2,
                            u_b1,
                            u_sc,
                            d_b2,
                            d_b1,
                            d_sc,
                            x_rot.expect("u3_sliced requires FWHT input"),
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && let (
                            PackedMoeProj::U2I8 {
                                plane_b2: g_b2,
                                scales: g_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: u_b2,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_u2_i8_grouped_wmma(
                            dev,
                            g_b2,
                            g_sc,
                            u_b2,
                            u_sc,
                            d_b2,
                            d_sc,
                            x_rot.expect("u2_i8 requires FWHT input"),
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_rot,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && let (
                            PackedMoeProj::Q8_0SoA {
                                qs: g_qs,
                                scales: g_sc,
                                qs_row_stride_u32: gu_qs_str,
                                scales_per_row_u32: gu_sc_str,
                                ..
                            },
                            PackedMoeProj::Q8_0SoA {
                                qs: u_qs,
                                scales: u_sc,
                                ..
                            },
                            PackedMoeProj::Q8_0SoA {
                                qs: d_qs,
                                scales: d_sc,
                                qs_row_stride_u32: dn_qs_str,
                                scales_per_row_u32: dn_sc_str,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && moe::moe_forward_q8_0_soa_grouped_wmma(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.q4_cur,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            None,
                            Some(&scratch.q4_moe_grouped_out),
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            &scratch.q4_block_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            *gu_qs_str,
                            *gu_sc_str,
                            *dn_qs_str,
                            *dn_sc_str,
                            1.0,
                            0.0,
                            0,
                        )
                    {
                    } else if same_idx
                        && batch >= 8
                        && eff_n_exp <= 512
                        && let (
                            PackedMoeProj::GgmlRaw {
                                raw_u32: g_raw,
                                dtype: g_dt,
                                ..
                            },
                            PackedMoeProj::GgmlRaw {
                                raw_u32: u_raw,
                                dtype: u_dt,
                                ..
                            },
                            PackedMoeProj::GgmlRaw {
                                raw_u32: d_raw,
                                dtype: d_dt,
                                ..
                            },
                        ) = (gate_exps, up_exps, down_exps)
                        && h.is_multiple_of(g_dt.block_size())
                        && h.is_multiple_of(u_dt.block_size())
                        && d_ff.is_multiple_of(d_dt.block_size())
                        && scratch.q4_moe_expert_offsets.len > eff_n_exp
                        && scratch.q4_moe_sorted_tok.len >= batch * k_used
                        && scratch.q4_moe_sorted_w.len >= batch * k_used
                        && scratch.q4_moe_slot_to_sorted.len >= batch * k_used
                        && scratch.q4_moe_act.len >= batch * k_used * d_ff
                        && scratch.q4_moe_grouped_out.len >= batch * k_used * h
                    {
                        let n_slots_cur = batch * k_used;
                        let max_tiles_cur = (n_slots_cur / 16 + eff_n_exp.max(1))
                            .min(n_slots_cur)
                            .max(1);
                        let tiles_opt_cur = if scratch.mm_moe_tile_meta.len >= max_tiles_cur * 34 {
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
                        } else {
                            None
                        };
                        let slot_opt_cur = if scratch.q4_moe_grouped_out.len >= n_slots_cur * h {
                            Some(&scratch.q4_moe_grouped_out)
                        } else {
                            None
                        };
                        if moe::moe_forward_ggml_raw_grouped_wmma(
                            dev,
                            g_raw,
                            *g_dt,
                            u_raw,
                            *u_dt,
                            d_raw,
                            *d_dt,
                            &scratch.q4_cur,
                            s1_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act,
                            slot_opt_cur,
                            tiles_opt_cur,
                            &scratch.q4_block_out,
                            batch,
                            eff_n_exp,
                            h,
                            d_ff,
                            k_used,
                            0.0,
                            0.0,
                            0,
                        ) {
                            fused_shared_add = false;
                        } else {
                            moe::moe_forward_ggml_raw_grouped(
                                dev,
                                g_raw,
                                *g_dt,
                                u_raw,
                                *u_dt,
                                d_raw,
                                *d_dt,
                                &scratch.q4_cur,
                                s1_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_moe_expert_offsets,
                                &scratch.q4_moe_sorted_tok,
                                &scratch.q4_moe_sorted_w,
                                &scratch.q4_moe_slot_to_sorted,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_grouped_out,
                                shared_opt,
                                &scratch.q4_block_out,
                                batch,
                                eff_n_exp,
                                h,
                                d_ff,
                                k_used,
                            );
                            fused_shared_add = shared_opt.is_some();
                        }
                    } else {
                        let down_needs_fwht = down_exps.expects_fwht_input();
                        let n_slots_cur = batch * k_used;
                        let max_tiles_cur = (n_slots_cur / 16 + 512).min(n_slots_cur).max(1);
                        let tiles_opt_cur =
                            if same_idx && scratch.mm_moe_tile_meta.len >= max_tiles_cur * 34 {
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
                            } else {
                                None
                            };
                        let can_share_tiles = same_idx
                            && batch >= moe::moe_wmma_min_batch()
                            && dev.supports_cmma_f16_f32
                            && dev.profile.plane_dim == 32
                            && tiles_opt_cur.is_some();
                        if can_share_tiles && let Some((tm, tc)) = tiles_opt_cur {
                            moe::moe_build_tiles16_gpu(
                                dev,
                                s1_top_idx,
                                tm,
                                tc,
                                n_slots_cur,
                                k_used,
                            );
                        }
                        let mut s1_fused_fwht = false;
                        match (gate_exps, up_exps) {
                            (
                                PackedMoeProj::UProg24 {
                                    plane_hi: g_hi,
                                    plane_lo: g_lo,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::UProg24 {
                                    plane_hi: u_hi,
                                    plane_lo: u_lo,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                if can_share_tiles {
                                    moe::moe_stage1_uprog24_with_tiles(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        x_rot.expect("uprog24 requires FWHT input"),
                                        s1_top_idx,
                                        tiles_opt_cur,
                                        true,
                                        if down_needs_fwht {
                                            &scratch.q4_moe_act_rot
                                        } else {
                                            &scratch.q4_moe_act
                                        },
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        0,
                                        1.0,
                                        0.0,
                                        false,
                                        down_needs_fwht,
                                    );
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    moe::moe_stage1_uprog24(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        x_rot.expect("uprog24 requires FWHT input"),
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        false,
                                        1.0,
                                        0.0,
                                    );
                                }
                            }
                            (
                                PackedMoeProj::U3Sliced {
                                    plane_b2: g_b2,
                                    plane_b1: g_b1,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U3Sliced {
                                    plane_b2: u_b2,
                                    plane_b1: u_b1,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let did_wmma = moe::moe_stage1_u3_sliced_grouped_wmma(
                                    dev,
                                    g_b2,
                                    g_b1,
                                    g_sc,
                                    u_b2,
                                    u_b1,
                                    u_sc,
                                    x_rot.expect("u3_sliced requires FWHT input"),
                                    s1_top_idx,
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    if down_needs_fwht {
                                        &scratch.q4_moe_act_rot
                                    } else {
                                        &scratch.q4_moe_act
                                    },
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    1.0,
                                    0.0,
                                    0,
                                    down_needs_fwht,
                                );
                                if did_wmma {
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    let fuse_rot = (batch == 1 && down_needs_fwht)
                                        .then_some(&scratch.q4_moe_act_rot);
                                    moe::moe_stage1_u3_sliced_act(
                                        dev,
                                        g_b2,
                                        g_b1,
                                        g_sc,
                                        u_b2,
                                        u_b1,
                                        u_sc,
                                        x_rot.expect("u3_sliced requires FWHT input"),
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        fuse_rot,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        1.0,
                                        0.0,
                                        0,
                                    );
                                    s1_fused_fwht = fuse_rot.is_some();
                                }
                            }
                            (
                                PackedMoeProj::U2I8 {
                                    plane_b2: g_b2,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U2I8 {
                                    plane_b2: u_b2,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let did_wmma = moe::moe_stage1_u2_i8_grouped_wmma(
                                    dev,
                                    g_b2,
                                    g_sc,
                                    u_b2,
                                    u_sc,
                                    x_rot.expect("u2_i8 requires FWHT input"),
                                    s1_top_idx,
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    if down_needs_fwht {
                                        &scratch.q4_moe_act_rot
                                    } else {
                                        &scratch.q4_moe_act
                                    },
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    1.0,
                                    0.0,
                                    0,
                                    down_needs_fwht,
                                );
                                if did_wmma {
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    let fuse_rot = (batch == 1 && down_needs_fwht)
                                        .then_some(&scratch.q4_moe_act_rot);
                                    moe::moe_stage1_u2_i8_act(
                                        dev,
                                        g_b2,
                                        g_sc,
                                        u_b2,
                                        u_sc,
                                        x_rot.expect("u2_i8 requires FWHT input"),
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        fuse_rot,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        1.0,
                                        0.0,
                                        0,
                                    );
                                    s1_fused_fwht = fuse_rot.is_some();
                                }
                            }
                            (
                                PackedMoeProj::Q8_0SoA {
                                    qs: g_qs,
                                    scales: g_sc,
                                    qs_row_stride_u32,
                                    scales_per_row_u32,
                                    ..
                                },
                                PackedMoeProj::Q8_0SoA {
                                    qs: u_qs,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                let did_wmma = moe::moe_stage1_q8_0_soa_grouped_wmma(
                                    dev,
                                    g_qs,
                                    g_sc,
                                    u_qs,
                                    u_sc,
                                    &scratch.q4_cur,
                                    s1_top_idx,
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    if down_needs_fwht {
                                        &scratch.q4_moe_act_rot
                                    } else {
                                        &scratch.q4_moe_act
                                    },
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    *qs_row_stride_u32,
                                    *scales_per_row_u32,
                                    1.0,
                                    0.0,
                                    0,
                                    down_needs_fwht,
                                );
                                if did_wmma {
                                    s1_fused_fwht = down_needs_fwht;
                                } else {
                                    moe::moe_stage1_q8_0_soa_f32(
                                        dev,
                                        g_qs,
                                        g_sc,
                                        u_qs,
                                        u_sc,
                                        &scratch.q4_cur,
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        *qs_row_stride_u32,
                                        *scales_per_row_u32,
                                    );
                                }
                            }
                            (
                                PackedMoeProj::GgmlRaw {
                                    raw_u32: g_raw,
                                    dtype: g_dt,
                                    ..
                                },
                                PackedMoeProj::GgmlRaw {
                                    raw_u32: u_raw,
                                    dtype: u_dt,
                                    ..
                                },
                            ) => {
                                if let PackedMoeProj::GgmlRaw { dtype: d_dt, .. } = down_exps
                                    && moe::moe_ggml_raw_dp4a_eligible(
                                        dev, batch, h, d_ff, *g_dt, *u_dt, *d_dt,
                                    )
                                    && scratch.q4_cur.len.is_multiple_of(4)
                                    && scratch.x_q8_qs.len >= (batch * h / 4)
                                    && scratch.x_q8_scales.len >= (batch * h / 32)
                                    && scratch.x_q8_sums.len >= (batch * h / 32)
                                {
                                    moe::quantize_f32_to_q8_1_sums(
                                        dev,
                                        &scratch.q4_cur,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        &scratch.x_q8_sums,
                                        batch * h,
                                    );
                                    moe::moe_stage1_ggml_raw_dp4a(
                                        dev,
                                        g_raw,
                                        *g_dt,
                                        u_raw,
                                        *u_dt,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        &scratch.x_q8_sums,
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        0.0,
                                        0,
                                    );
                                } else {
                                    moe::moe_stage1_ggml_raw(
                                        dev,
                                        g_raw,
                                        *g_dt,
                                        u_raw,
                                        *u_dt,
                                        &scratch.q4_cur,
                                        s1_top_idx,
                                        &scratch.q4_moe_act,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                    );
                                }
                            }
                            _ => panic!("mismatched or unsupported gate/up PackedMoeProj in Qwen4"),
                        }

                        if down_needs_fwht && !s1_fused_fwht {
                            quant::fwht_rows_block32(
                                dev,
                                &scratch.q4_moe_act,
                                &scratch.q4_moe_act_rot,
                                batch * k_used * d_ff,
                            );
                        }
                        let s2_act = if down_needs_fwht {
                            &scratch.q4_moe_act_rot
                        } else {
                            &scratch.q4_moe_act
                        };
                        match down_exps {
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            } => {
                                if can_share_tiles {
                                    moe::moe_stage2_uprog24_with_tiles(
                                        dev,
                                        d_hi,
                                        d_lo,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        None,
                                        Some(&scratch.q4_moe_grouped_out),
                                        tiles_opt_cur,
                                        true,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        false,
                                    );
                                } else {
                                    moe::moe_stage2_uprog24(
                                        dev,
                                        d_hi,
                                        d_lo,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        None,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                    );
                                }
                            }
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            } => {
                                if !moe::moe_stage2_u3_sliced_grouped_wmma(
                                    dev,
                                    d_b2,
                                    d_b1,
                                    d_sc,
                                    s2_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    None,
                                    Some(&scratch.q4_moe_grouped_out),
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                ) {
                                    moe::moe_stage2_u3_sliced_splitk(
                                        dev,
                                        d_b2,
                                        d_b1,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        if batch == 1 {
                                            shared_opt.map(|(s, _)| s)
                                        } else {
                                            None
                                        },
                                        if batch == 1 {
                                            shared_opt.map(|(_, g)| g)
                                        } else {
                                            None
                                        },
                                        &scratch.partial_scratch,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        0,
                                    );
                                    if batch == 1 && shared_opt.is_some() {
                                        fused_shared_add = true;
                                    }
                                }
                            }
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            } => {
                                if !moe::moe_stage2_u2_i8_grouped_wmma(
                                    dev,
                                    d_b2,
                                    d_sc,
                                    s2_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    None,
                                    Some(&scratch.q4_moe_grouped_out),
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                ) {
                                    moe::moe_stage2_u2_i8_splitk(
                                        dev,
                                        d_b2,
                                        d_sc,
                                        s2_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        if batch == 1 {
                                            shared_opt.map(|(s, _)| s)
                                        } else {
                                            None
                                        },
                                        if batch == 1 {
                                            shared_opt.map(|(_, g)| g)
                                        } else {
                                            None
                                        },
                                        &scratch.partial_scratch,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        0,
                                    );
                                    if batch == 1 && shared_opt.is_some() {
                                        fused_shared_add = true;
                                    }
                                }
                            }
                            PackedMoeProj::Q8_0SoA {
                                qs: d_qs,
                                scales: d_sc,
                                qs_row_stride_u32,
                                scales_per_row_u32,
                                ..
                            } => {
                                if !moe::moe_stage2_q8_0_soa_grouped_wmma(
                                    dev,
                                    d_qs,
                                    d_sc,
                                    &scratch.q4_moe_act,
                                    s2_top_idx,
                                    &scratch.q4_moe_top_w,
                                    None,
                                    Some(&scratch.q4_moe_grouped_out),
                                    tiles_opt_cur,
                                    can_share_tiles,
                                    &scratch.q4_block_out,
                                    batch,
                                    h,
                                    d_ff,
                                    k_used,
                                    *qs_row_stride_u32,
                                    *scales_per_row_u32,
                                ) {
                                    moe::moe_stage2_q8_0_soa_f32(
                                        dev,
                                        d_qs,
                                        d_sc,
                                        &scratch.q4_moe_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                        *qs_row_stride_u32,
                                        *scales_per_row_u32,
                                    );
                                }
                            }
                            PackedMoeProj::GgmlRaw {
                                raw_u32: d_raw,
                                dtype: d_dt,
                                ..
                            } => {
                                let dp4a_s2_ok = if let (
                                    PackedMoeProj::GgmlRaw { dtype: g_dt, .. },
                                    PackedMoeProj::GgmlRaw { dtype: u_dt, .. },
                                ) = (gate_exps, up_exps)
                                {
                                    moe::moe_ggml_raw_dp4a_eligible(
                                        dev, batch, h, d_ff, *g_dt, *u_dt, *d_dt,
                                    ) && scratch.q4_moe_act.len.is_multiple_of(4)
                                        && scratch.q4_moe_act_qs.len >= (batch * k_used * d_ff / 4)
                                        && scratch.q4_moe_act_sc.len >= (batch * k_used * d_ff / 32)
                                        && scratch.moe_act_q8_sums.len
                                            >= (batch * k_used * d_ff / 32)
                                        && scratch.mm_moe_slot_out.len >= batch * k_used * h
                                } else {
                                    false
                                };
                                if dp4a_s2_ok {
                                    moe::quantize_f32_to_q8_1_sums(
                                        dev,
                                        &scratch.q4_moe_act,
                                        &scratch.q4_moe_act_qs,
                                        &scratch.q4_moe_act_sc,
                                        &scratch.moe_act_q8_sums,
                                        batch * k_used * d_ff,
                                    );
                                    moe::moe_stage2_ggml_raw_dp4a(
                                        dev,
                                        d_raw,
                                        *d_dt,
                                        &scratch.q4_moe_act_qs,
                                        &scratch.q4_moe_act_sc,
                                        &scratch.moe_act_q8_sums,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        &scratch.mm_moe_slot_out,
                                        &scratch.q4_block_out,
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                    );
                                } else {
                                    let use_split = batch <= 4
                                        && k_used >= 8
                                        && scratch.mm_moe_slot_out.len >= batch * k_used * h;
                                    moe::moe_stage2_ggml_raw_with_scratch(
                                        dev,
                                        d_raw,
                                        *d_dt,
                                        &scratch.q4_moe_act,
                                        s2_top_idx,
                                        &scratch.q4_moe_top_w,
                                        &scratch.q4_block_out,
                                        use_split.then_some(&scratch.mm_moe_slot_out),
                                        batch,
                                        h,
                                        d_ff,
                                        k_used,
                                    );
                                }
                            }
                            _ => panic!("unsupported down_exps PackedMoeProj in Qwen4"),
                        }
                    }
                }
                if !fused_shared_add && let Some((sh_out, sh_gate)) = shared_opt {
                    moe::add_sigmoid_gated_inplace(
                        dev,
                        &scratch.q4_block_out,
                        sh_out,
                        sh_gate,
                        batch,
                        h,
                    );
                }
            }
        }
    };

    if let Some((n, sh, sh_w, x_host)) = concurrent_sh {
        let sh_res = std::thread::scope(|s| {
            let handle = s.spawn(|| {
                crate::models::npu_bridge::run_shared_expert_host(
                    n, &x_host, &sh.gate, &sh.up, &sh.down, &sh_w, batch, false,
                )
            });
            run_routed_moe(None);
            let _ = dev.sync();
            handle.join().ok().flatten()
        });
        if let Some(sh_host) = sh_res {
            if !ffn.router_has_shared_gate
                && !sh_gate_fused_in_router
                && let Some(gi) = &sh.gate_inp
            {
                gi.linear(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_moe_sh_gate,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            let n_write = sh_host.len().min(scratch.q4_moe_sh_out.len);
            dev.write_f32_inplace(&scratch.q4_moe_sh_out, &sh_host[..n_write]);
            if ffn.router_has_shared_gate || sh.gate_inp.is_some() {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    &scratch.q4_moe_sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        } else {
            if let Some((sh_out, sh_gate)) = run_sync_shared_expert(None) {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    sh_out,
                    sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        }
    } else {
        run_routed_moe(shared_opt);
        // If shared expert had no gate_inp (rare legacy test), add un-gated shared_out.
        if let Some(sh) = &ffn.shared
            && !ffn.router_has_shared_gate
            && sh.gate_inp.is_none()
        {
            add_inplace(
                dev,
                &scratch.q4_block_out,
                &scratch.q4_moe_sh_out,
                batch * h,
            );
        }
    }

    if let (Some(prof), Some(t0)) = (profile, t_ex) {
        let _ = dev.sync();
        prof.moe_experts_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
}
