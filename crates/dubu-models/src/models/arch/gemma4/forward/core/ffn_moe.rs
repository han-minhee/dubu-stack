use super::super::super::*;
use crate::models::arch::ops::fwht_rows_partial_or_owned;
use crate::models::arch::{FrontierFfnWeights, add_into, copy_slice, mul_broadcast_row};
use crate::models::config::Result;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::{Device, activation, norm};
use dubu_kv::kv::SequenceKv;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemma4_ffn_moe(
    dev: &Device,
    cfg: &crate::models::config::ModelConfig,
    layer: &Gemma4LayerWeights,
    moe: &FrontierFfnWeights,
    l_idx: usize,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    batched_decode: Option<&super::super::BatchedDecodeInfo<'_>>,
    scoped: &mut Option<&mut ScopedRunControl<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    tp_dist: Option<&crate::models::dist::DistContext>,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
    cur_batch: usize,
    h: usize,
    eps: f32,
    #[cfg_attr(
        not(all(feature = "hip", target_os = "linux")),
        allow(unused_variables)
    )]
    verify_exact: bool,
    _use_dp4a: bool,
    capture_io: bool,
    down_key: Option<&str>,
    down_has_lora: bool,
    _ffn_q8_1_ready: bool,
) -> Result<()> {
    let can_graph_gemma4_moe = cur_batch == 1
        && batched_decode.is_none()
        && scoped.is_none()
        && lora.is_none()
        && npu_prefill.is_none()
        && tp_dist.is_none()
        && !seq.gpu_graph_disabled
        && dubu_kernels::kernels::cuda::should_enable_gemma4_moe_cuda_graph(dev);
    if can_graph_gemma4_moe {
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_xn, h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_cur, h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_block_out, h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_q, h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_k, h);
        if h.is_multiple_of(32) {
            scratch.ensure_x_q8_1(dev, 1, h);
        }
        seq.sync_gpu_graph_gen(scratch.byte_len());
    }
    let run_gemma4_moe_ffn = |scratch: &mut ExecutionScratch,
                              mut scoped: Option<&mut ScopedRunControl<'_>>|
     -> Result<()> {
        let mlp_norm = if can_graph_gemma4_moe {
            scratch.q4_xn.clone()
        } else {
            dev.empty_f32(cur_batch * h)
        };
        if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            norm::rms_norm(
                dev,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
            let inter = dg.rows();
            let moe_dense_fused = !capture_io
                && !down_has_lora
                && dg.expects_fwht_input() == du.expects_fwht_input()
                && npu_prefill.is_some_and(|n| {
                    let force_fused =
                        std::env::var_os("DUBU_NPU_FUSED_FFN").is_some_and(|v| v == "1");
                    let want_fused = force_fused
                        || (!n.should_parallel_split_gemm(
                            dubu_core::core::DType::F16,
                            cur_batch,
                            dg.rows(),
                            dg.cols(),
                        ) && n.should_offload_prefill_gemm(
                            dubu_core::core::DType::F16,
                            cur_batch,
                            dg.rows(),
                            dg.cols(),
                        ));
                    if want_fused
                        && crate::models::npu_bridge::try_ffn_npu_fused(
                            dev,
                            n,
                            cfg,
                            dg,
                            du,
                            dd,
                            &scratch.normed,
                            &scratch.x,
                            cur_batch,
                            false,
                        )
                    {
                        n.record_shared_expert_op();
                        true
                    } else {
                        false
                    }
                });
            if moe_dense_fused {
                // Gate + Up + GeGLU + Down already executed in one NPU round-trip into `scratch.x`.
            } else {
                if let Some(n) = npu_prefill
                    && crate::models::npu_bridge::will_dispatch_pair_npu(Some(n), du, cur_batch)
                {
                    n.record_shared_expert_op();
                    crate::models::npu_bridge::linear_pair_gpu_npu(
                        dev,
                        Some(n),
                        dg,
                        du,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                        false,
                    );
                } else if dg.expects_fwht_input() && du.expects_fwht_input() {
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let ffn_fp16_ready = cur_batch >= 128
                        && !verify_exact
                        && h.is_multiple_of(64)
                        && scratch.partial_scratch.len >= cur_batch * (h / 2)
                        && (super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                            dev, dg, cur_batch,
                        ) || super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                            dev, du, cur_batch,
                        ))
                        && {
                            let needs_rot =
                                !super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, dg, cur_batch,
                                ) || !super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, du, cur_batch,
                                );
                            if needs_rot {
                                scratch.ensure_mm_normed_fwht(dev, cur_batch * h);
                            }
                            dubu_kernels::kernels::hiprtc::try_fwht32_f32_to_f16(
                                dev,
                                &scratch.normed,
                                &scratch.partial_scratch,
                                needs_rot.then_some(&scratch.mm_normed_fwht),
                                cur_batch,
                                h,
                            )
                        };
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let ffn_fp16_ready = false;
                    let needed = cur_batch * h;
                    let owned = if !ffn_fp16_ready {
                        fwht_rows_partial_or_owned(dev, scratch, &scratch.normed, needed)
                    } else {
                        None
                    };
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let mut did_batched_uprog24 = false;
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if !ffn_fp16_ready
                        && (2..=8).contains(&cur_batch)
                        && dev.profile.backend_name == "rocm-hip"
                        && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                        && let (
                            WeightMatrix::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                rows: g_rows,
                                cols: g_cols,
                                ..
                            },
                            WeightMatrix::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                rows: u_rows,
                                cols: u_cols,
                                ..
                            },
                        ) = (dg, du)
                    {
                        let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                        did_batched_uprog24 =
                            dubu_kernels::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                rot,
                                &scratch.gate,
                                *g_rows,
                                *g_cols,
                                cur_batch,
                            ) && dubu_kernels::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                dev,
                                u_hi,
                                u_lo,
                                u_sc,
                                rot,
                                &scratch.up,
                                *u_rows,
                                *u_cols,
                                cur_batch,
                            );
                    }
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let did_batched_uprog24 = false;
                    if !did_batched_uprog24 {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let ffn_preq_ready = if !ffn_fp16_ready
                            && cur_batch >= 128
                            && dev.profile.backend_name == "rocm-hip"
                            && dev.recipe_rq_wmma_policy()
                                != dubu_core::core::RqWmmaPolicy::Fp16Only
                            && h.is_multiple_of(64)
                        {
                            scratch.ensure_x_q8_1(dev, cur_batch, h);
                            let rot_ref = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                            dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                                dev,
                                rot_ref,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                cur_batch * (h / 32),
                            )
                        } else {
                            false
                        };
                        let rot = if ffn_fp16_ready {
                            &scratch.mm_normed_fwht
                        } else {
                            owned.as_ref().unwrap_or(&scratch.partial_scratch)
                        };
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_dg = (ffn_fp16_ready
                            && super::super::super::helpers::try_linear_pre_fwht_fp16_128(
                                dev,
                                dg,
                                Some(rot),
                                &scratch.partial_scratch,
                                &scratch.gate,
                                cur_batch,
                            ))
                            || (ffn_preq_ready
                                && super::super::super::helpers::try_linear_pre_fwht_preq_i8(
                                    dev,
                                    dg,
                                    rot,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.gate,
                                    cur_batch,
                                ));
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_dg = false;
                        if !did_dg {
                            dg.linear_pre_fwht(
                                dev,
                                rot,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_du = (ffn_fp16_ready
                            && super::super::super::helpers::try_linear_pre_fwht_fp16_128(
                                dev,
                                du,
                                Some(rot),
                                &scratch.partial_scratch,
                                &scratch.up,
                                cur_batch,
                            ))
                            || (ffn_preq_ready
                                && super::super::super::helpers::try_linear_pre_fwht_preq_i8(
                                    dev,
                                    du,
                                    rot,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.up,
                                    cur_batch,
                                ));
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_du = false;
                        if !did_du {
                            du.linear_pre_fwht(
                                dev,
                                rot,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                    }
                } else {
                    dg.linear(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                    du.linear(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                }
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let moe_dd_done_fused = if !capture_io
                    && !down_has_lora
                    && cur_batch >= 128
                    && !crate::models::npu_bridge::will_dispatch_weight_npu(
                        npu_prefill,
                        dd,
                        cur_batch,
                    )
                    && !verify_exact
                    && inter.is_multiple_of(64)
                    && scratch.partial_scratch.len >= cur_batch * (inter / 2)
                    && super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                        dev, dd, cur_batch,
                    ) {
                    dubu_kernels::kernels::hiprtc::try_geglu_fwht32_f32_to_f16(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                        inter,
                        false,
                    ) && super::super::super::helpers::try_linear_pre_fwht_fp16_128(
                        dev,
                        dd,
                        None,
                        &scratch.partial_scratch,
                        &scratch.x,
                        cur_batch,
                    )
                } else {
                    false
                };
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let moe_dd_done_fused = false;
                if !moe_dd_done_fused {
                    activation::fused_geglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        cur_batch * inter,
                    );
                    dd.linear_maybe_npu(
                        dev,
                        npu_prefill,
                        &scratch.gate,
                        &scratch.x,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                }
            }
            if let Some(key) = down_key {
                if down_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        key,
                        &scratch.gate,
                        &scratch.x,
                        &scratch.lora_h,
                        cur_batch,
                        dd.rows(),
                    );
                }
                if capture_io && let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        key.to_owned(),
                        &scratch.gate,
                        dd.cols(),
                        &scratch.x,
                        dd.rows(),
                        cur_batch,
                    )?;
                }
            }
            if let Some(pn1) = &layer.ffn_post_norm_1 {
                norm::rms_norm(dev, &scratch.x, pn1, &mlp_norm, cur_batch, h, eps);
            } else {
                copy_slice(dev, &scratch.x, &mlp_norm, 0, 0, cur_batch * h);
            }
        }

        // Router input on attn_out: rms_norm_no_weight(residual) / sqrt(h) * ffn_gate_inp_s (100% GPU)
        let router_in = if can_graph_gemma4_moe {
            scratch.q4_cur.clone()
        } else {
            dev.empty_f32(cur_batch * h)
        };
        norm::rms_norm_no_weight(dev, &scratch.residual, &router_in, cur_batch, h, eps);
        activation::scale_inplace(dev, &router_in, cur_batch * h, 1.0 / (h as f32).sqrt());
        if let Some(gs) = &layer.ffn_gate_inp_s {
            mul_broadcast_row(dev, &router_in, gs, cur_batch, h);
        }

        let moe_in = if can_graph_gemma4_moe {
            scratch.q4_block_out.clone()
        } else {
            dev.empty_f32(cur_batch * h)
        };
        let pn_in = layer.ffn_pre_norm_2.as_ref().unwrap_or(&layer.ffn_norm);
        norm::rms_norm(dev, &scratch.residual, pn_in, &moe_in, cur_batch, h, eps);
        let moe_out = if can_graph_gemma4_moe {
            scratch.q4_dn_q.clone()
        } else {
            dev.empty_f32(cur_batch * h)
        };
        crate::models::arch::gpu_forward_ffn_with_npu(
            dev,
            cfg,
            moe,
            &moe_in,
            Some(&router_in),
            &moe_out,
            cur_batch,
            scratch,
            false,
            None,
            npu_prefill,
        )?;
        let moe_norm = if can_graph_gemma4_moe {
            scratch.q4_dn_k.clone()
        } else {
            dev.empty_f32(cur_batch * h)
        };
        if let Some(pn2) = &layer.ffn_post_norm_2 {
            norm::rms_norm(dev, &moe_out, pn2, &moe_norm, cur_batch, h, eps);
        } else {
            copy_slice(dev, &moe_out, &moe_norm, 0, 0, cur_batch * h);
        }

        if layer.ffn_dense_mlp.is_some() {
            add_into(dev, &mlp_norm, &moe_norm, &scratch.x, cur_batch * h);
        } else {
            copy_slice(dev, &moe_norm, &scratch.x, 0, 0, cur_batch * h);
        }
        Ok(())
    };
    if can_graph_gemma4_moe {
        let gkey = 0x4140_0000usize | l_idx;
        let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
            dev,
            seq,
            scratch,
            &format!("gemma4-moe-ffn L{l_idx}"),
            gkey,
            |scratch| run_gemma4_moe_ffn(scratch, None),
        )?;
    } else {
        run_gemma4_moe_ffn(scratch, scoped.as_deref_mut())?;
    }
    Ok(())
}
