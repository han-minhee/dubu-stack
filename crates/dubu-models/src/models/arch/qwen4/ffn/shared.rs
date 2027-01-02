use super::super::*;
use super::apply_lora_2d;
use crate::models::lora::{LoraExecMode, LoraRuntimeContext};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, gemv, quant};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_sync_shared_expert<'a>(
    dev: &Device,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    h: usize,
    layer_idx: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    sh_gate_fused_in_router: bool,
    sh_g_name: &str,
    sh_u_name: &str,
    sh_d_name: &str,
    capture_io: bool,
    sh_has_lora: bool,
    lora: Option<LoraRuntimeContext<'_>>,
    scratch: &'a ExecutionScratch,
    scoped: &mut Option<&mut crate::models::scope::ScopedRunControl<'_>>,
    shared_npu: Option<&dubu_npu::npu::NpuSession>,
) -> Option<(&'a GpuBuffer, &'a GpuBuffer)> {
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
                activation::fused_swiglu(dev, &scratch.gate, &scratch.up, &scratch.gate, sh_rows);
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
                quant::fwht_rows_block32(dev, &scratch.q4_cur, &scratch.partial_scratch, batch * h);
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
                    sh_g_name,
                    &scratch.q4_cur,
                    &scratch.gate,
                    &scratch.lora_h,
                    batch,
                    sh_dim,
                );
                apply_lora_2d(
                    dev,
                    lora,
                    sh_u_name,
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
                    sh_d_name,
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
                    sh_d_name.to_string(),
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
                        sh_g_name,
                        &scratch.q4_cur,
                        &scratch.gate,
                        &scratch.lora_h,
                        batch,
                        sh_dim,
                    );
                    apply_lora_2d(
                        dev,
                        lora,
                        sh_u_name,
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
                    sh_d_name,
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
                    sh_d_name.to_string(),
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
}
