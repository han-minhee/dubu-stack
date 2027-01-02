use super::super::super::*;
use super::super::BatchedDecodeInfo;
use crate::models::arch::ops::fwht_rows_partial_or_owned;
use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, gemv, norm, quant};
use dubu_kv::kv::SequenceKv;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemma4_ffn_dense(
    dev: &Device,
    cfg: &crate::models::config::ModelConfig,
    layer: &Gemma4LayerWeights,
    dg: &WeightMatrix,
    du: &WeightMatrix,
    dd: &WeightMatrix,
    l_idx: usize,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    batched_decode: Option<&BatchedDecodeInfo<'_>>,
    scoped: &mut Option<&mut ScopedRunControl<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    tp_dist: Option<&DistContext>,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
    cur_batch: usize,
    h: usize,
    eps: f32,
    verify_exact: bool,
    use_dp4a: bool,
    capture_io: bool,
    has_ple: bool,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    down_key: Option<&str>,
    down_has_lora: bool,
    ffn_q8_1_ready: bool,
) -> Result<(bool, bool)> {
    let mut pre_normed_ready = false;
    let mut pre_q8_1_ready = false;
    let inter = dg.rows();
    let ffn_exact_batched = verify_exact
        && cur_batch > 1
        && dg.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
        && du.supports_batched_fwht_q8_1_blocksum(dev, cur_batch);
    let gemma4_graph_enabled = dev.recipe_gpu_graph()
        && std::env::var("DUBU_GEMMA4_GPU_GRAPH").ok().as_deref() != Some("0");
    let can_graph_gemma4_ffn = cur_batch == 1
        && batched_decode.is_none()
        && scoped.is_none()
        && lora.is_none()
        && npu_prefill.is_none()
        && tp_dist.is_none()
        && gemma4_graph_enabled
        && dev.supports_graph_capture()
        && !seq.gpu_graph_disabled
        && use_dp4a
        && h.is_multiple_of(32)
        && inter.is_multiple_of(32);
    if can_graph_gemma4_ffn {
        scratch.ensure_x_q8_1(dev, 1, h.max(inter));
    }
    let run_dense_ffn_and_post = |scratch: &mut ExecutionScratch,
                                  mut scoped: Option<&mut ScopedRunControl<'_>>|
     -> Result<(bool, bool)> {
        #[allow(unused_mut)]
        let mut dd_done_fused = false;
        #[allow(clippy::if_same_then_else)]
        if npu_prefill.is_some_and(|n| {
            let force_fused = std::env::var_os("DUBU_NPU_FUSED_FFN").is_some_and(|v| v == "1");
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
            want_fused
                && dg.expects_fwht_input() == du.expects_fwht_input()
                && !down_has_lora
                && lora.is_none()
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
        }) {
            dd_done_fused = true;
        } else if crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, du, cur_batch) {
            crate::models::npu_bridge::linear_pair_gpu_npu(
                dev,
                npu_prefill,
                dg,
                du,
                &scratch.normed,
                &scratch.gate,
                &scratch.up,
                &scratch.partial_scratch,
                cur_batch,
                false,
            );
            activation::fused_geglu(
                dev,
                &scratch.gate,
                &scratch.up,
                &scratch.gate,
                cur_batch * inter,
            );
        } else if cur_batch == 1
            && let (
                WeightMatrix::Q4_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    rows: g_rows,
                    cols: g_cols,
                    scales_per_row_u32: g_spr,
                },
                WeightMatrix::Q4_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    rows: u_rows,
                    cols: u_cols,
                    scales_per_row_u32: u_spr,
                },
            ) = (dg, du)
            && *g_rows == inter
            && *u_rows == inter
            && *g_cols == h
            && *u_cols == h
            && *g_spr == *u_spr
        {
            gemv::gemv_q4_0_soa_gate_up_geglu_b1(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                &scratch.normed,
                &scratch.gate,
                inter,
                h,
                *g_spr,
            );
        } else if (1..=dev.profile.dense_gemv_max_batch.min(8)).contains(&cur_batch)
            && scratch.normed.len.is_multiple_of(4)
            && h.is_multiple_of(32)
            && let (
                WeightMatrix::Q8_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    rows: g_rows,
                    cols: g_cols,
                    qs_row_stride_u32: g_qs_stride,
                    scales_per_row_u32: g_spr,
                },
                WeightMatrix::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    rows: u_rows,
                    cols: u_cols,
                    qs_row_stride_u32: u_qs_stride,
                    scales_per_row_u32: u_spr,
                },
            ) = (dg, du)
            && *g_rows == inter
            && *u_rows == inter
            && *g_cols == h
            && *u_cols == h
            && *g_qs_stride == *u_qs_stride
            && *g_spr == *u_spr
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && cur_batch == 1
        {
            if use_dp4a && inter >= 64 {
                if !ffn_q8_1_ready {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch,
                        h,
                    );
                }
                gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.gate,
                    inter,
                    h,
                    *g_qs_stride,
                    *g_spr,
                );
            } else {
                gemv::gemv_q8_0_soa_gate_up_geglu_b1_strided(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.normed,
                    &scratch.gate,
                    inter,
                    h,
                    *g_qs_stride,
                    *g_spr,
                );
            }
        } else if dev.supports_f16
            && cur_batch == 1
            && use_dp4a
            && dev.supports_native_dp4a
            && h.is_multiple_of(32)
            && dev.profile.backend_name == "rocm-hip"
            && {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                {
                    let did_q4k = if h >= 256
                        && h.is_multiple_of(256)
                        && scratch.normed.len.is_multiple_of(4)
                        && scratch.x_q8_sums.len >= h / 32
                        && let (
                            WeightMatrix::Q4KDirect {
                                raw_u32: g_raw,
                                rows: g_rows,
                                cols: g_cols,
                            },
                            WeightMatrix::Q4KDirect {
                                raw_u32: u_raw,
                                rows: u_rows,
                                cols: u_cols,
                            },
                        ) = (dg, du)
                        && *g_rows == inter
                        && *u_rows == inter
                        && *g_cols == h
                        && *u_cols == h
                    {
                        dubu_kernels::kernels::moe::quantize_f32_to_q8_1_sums(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        dubu_kernels::kernels::hiprtc::try_gemv_q4k_direct_q8_1_gate_up_geglu_sums_sdot4(
                                    dev,
                                    g_raw,
                                    u_raw,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    inter,
                                    h,
                                )
                    } else {
                        false
                    };
                    did_q4k
                        || (dev.recipe_fused_gate_up_b1()
                            && dev.recipe_hiprtc_gemv_policy()
                                != dubu_core::core::HiprtcGemvPolicy::Off
                            && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                            && match (dg, du) {
                                (
                                    WeightMatrix::USpq3Ldlq {
                                        plane_b2: g_b2,
                                        plane_b1: g_b1,
                                        scales: g_sc,
                                        outliers: g_ol,
                                        rows: g_rows,
                                        cols: g_cols,
                                        ..
                                    },
                                    WeightMatrix::USpq3Ldlq {
                                        plane_b2: u_b2,
                                        plane_b1: u_b1,
                                        scales: u_sc,
                                        outliers: u_ol,
                                        rows: u_rows,
                                        cols: u_cols,
                                        ..
                                    },
                                ) if *g_rows == inter
                                    && *u_rows == inter
                                    && *g_cols == h
                                    && *u_cols == h =>
                                {
                                    scratch.ensure_x_q8_1(dev, 1, h);
                                    quant::fwht_rows_block32_q8_1_blocksum(
                                        dev,
                                        &scratch.normed,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        &scratch.x_q8_sums,
                                        h,
                                    );
                                    dubu_kernels::kernels::hiprtc::try_gemv_uspq3_gate_up_geglu_sdot4(
                                                dev,
                                                g_b2,
                                                g_b1,
                                                g_sc,
                                                g_ol,
                                                u_b2,
                                                u_b1,
                                                u_sc,
                                                u_ol,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                &scratch.gate,
                                                inter,
                                                h,
                                            )
                                }
                                (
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
                                ) if *g_rows == inter
                                    && *u_rows == inter
                                    && *g_cols == h
                                    && *u_cols == h =>
                                {
                                    scratch.ensure_x_q8_1(dev, 1, h);
                                    quant::fwht_rows_block32_q8_1_blocksum(
                                        dev,
                                        &scratch.normed,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        &scratch.x_q8_sums,
                                        h,
                                    );
                                    dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_geglu_sdot4(
                                                dev,
                                                g_hi,
                                                g_lo,
                                                g_sc,
                                                u_hi,
                                                u_lo,
                                                u_sc,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                &scratch.gate,
                                                inter,
                                                h,
                                            )
                                }
                                _ => false,
                            })
                }
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                {
                    false
                }
            }
        {
        } else if dev.profile.backend_name == "cuda"
            && dev.supports_f16
            && cur_batch == 1
            && use_dp4a
            && dev.supports_native_dp4a
            && h.is_multiple_of(32)
            && {
                match (dg, du) {
                    (
                        WeightMatrix::Q4KDirect {
                            raw_u32: g_raw,
                            rows: g_rows,
                            cols: g_cols,
                        },
                        WeightMatrix::Q4KDirect {
                            raw_u32: u_raw,
                            rows: u_rows,
                            cols: u_cols,
                        },
                    ) if *g_rows == inter
                        && *u_rows == inter
                        && *g_cols == h
                        && *u_cols == h
                        && h >= 256
                        && h.is_multiple_of(256)
                        && scratch.normed.len.is_multiple_of(4) =>
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        dubu_kernels::kernels::moe::quantize_f32_to_q8_1_sums(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        dubu_kernels::kernels::cuda::try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
                            dev,
                            g_raw,
                            u_raw,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.gate,
                            inter,
                            h,
                            dubu_kernels::kernels::cuda::CudaFusedAct::GeGlu,
                        )
                    }
                    (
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
                    ) if *g_rows == inter
                        && *u_rows == inter
                        && *g_cols == h
                        && *u_cols == h
                        && h >= 256
                        && h.is_multiple_of(256) =>
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        if !ffn_q8_1_ready {
                            gemv::quantize_f32_to_q8_1(
                                dev,
                                &scratch.normed,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                1,
                                h,
                            );
                        }
                        dubu_kernels::kernels::cuda::try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                            dubu_kernels::kernels::cuda::CudaFusedAct::GeGlu,
                        )
                    }
                    (
                        WeightMatrix::Q6KSoA {
                            ql: g_ql,
                            qh: g_qh,
                            scales: g_sc,
                            rows: g_rows,
                            cols: g_cols,
                        },
                        WeightMatrix::Q6KSoA {
                            ql: u_ql,
                            qh: u_qh,
                            scales: u_sc,
                            rows: u_rows,
                            cols: u_cols,
                        },
                    ) if *g_rows == inter
                        && *u_rows == inter
                        && *g_cols == h
                        && *u_cols == h
                        && h >= 256
                        && h.is_multiple_of(256) =>
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        if !ffn_q8_1_ready {
                            gemv::quantize_f32_to_q8_1(
                                dev,
                                &scratch.normed,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                1,
                                h,
                            );
                        }
                        dubu_kernels::kernels::cuda::try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
                            dev,
                            g_ql,
                            g_qh,
                            g_sc,
                            u_ql,
                            u_qh,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                            dubu_kernels::kernels::cuda::CudaFusedAct::GeGlu,
                        )
                    }
                    (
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
                    ) if *g_rows == inter && *u_rows == inter && *g_cols == h && *u_cols == h => {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        quant::fwht_rows_block32_q8_1_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        dubu_kernels::kernels::cuda::try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.gate,
                            inter,
                            h,
                            dubu_kernels::kernels::cuda::CudaFusedAct::GeGlu,
                        )
                    }
                    _ => false,
                }
            }
        {
        } else if dev.supports_f16
            && cur_batch == 1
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
            ) = (dg, du)
            && *g_rows == inter
            && *u_rows == inter
            && *g_cols == h
            && *u_cols == h
            && h >= 256
            && h.is_multiple_of(256)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && scratch.normed.len.is_multiple_of(4)
        {
            if use_dp4a
                && dev.supports_native_dp4a
                && inter >= 64
                && scratch.x_q8_qs.len.is_multiple_of(4)
            {
                if !ffn_q8_1_ready {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        1,
                        h,
                    );
                }
                gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                    dev,
                    g_qs,
                    g_sm,
                    u_qs,
                    u_sm,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.gate,
                    inter,
                    h,
                );
            } else {
                gemv::gemv_q4k_soa_gate_up_geglu(
                    dev,
                    g_qs,
                    g_sm,
                    u_qs,
                    u_sm,
                    &scratch.normed,
                    &scratch.gate,
                    inter,
                    h,
                    cur_batch,
                );
            }
        } else if (cur_batch > 1 || !use_dp4a)
            && !ffn_exact_batched
            && dg.expects_fwht_input()
            && du.expects_fwht_input()
        {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let ffn_fp16_ready = cur_batch >= 128
                && h.is_multiple_of(64)
                && scratch.partial_scratch.len >= cur_batch * (h / 2)
                && (super::super::super::helpers::can_linear_pre_fwht_fp16_128(dev, dg, cur_batch)
                    || super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                        dev, du, cur_batch,
                    ))
                && {
                    let needs_rot = !super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                        dev, dg, cur_batch,
                    )
                        || !super::super::super::helpers::can_linear_pre_fwht_fp16_128(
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
                    && dev.recipe_rq_wmma_policy() != dubu_core::core::RqWmmaPolicy::Fp16Only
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
                    du.linear_pre_fwht(dev, rot, &scratch.up, &scratch.partial_scratch, cur_batch);
                }
            }
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if !capture_io
                && !down_has_lora
                && cur_batch >= 128
                && !crate::models::npu_bridge::will_dispatch_weight_npu(npu_prefill, dd, cur_batch)
                && !verify_exact
                && inter.is_multiple_of(64)
            {
                if scratch.partial_scratch.len >= cur_batch * (inter / 2)
                    && super::super::super::helpers::can_linear_pre_fwht_fp16_128(
                        dev, dd, cur_batch,
                    )
                {
                    if dubu_kernels::kernels::hiprtc::try_geglu_fwht32_f32_to_f16(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                        inter,
                        false,
                    ) {
                        dd_done_fused = super::super::super::helpers::try_linear_pre_fwht_fp16_128(
                            dev,
                            dd,
                            None,
                            &scratch.partial_scratch,
                            &scratch.x,
                            cur_batch,
                        );
                    }
                } else if super::super::super::helpers::can_linear_pre_fwht_preq_i8(
                    dev, dd, cur_batch,
                ) {
                    scratch.ensure_x_q8_1(dev, cur_batch, inter);
                    let needs_rot = matches!(dd, WeightMatrix::USpq3Ldlq { .. });
                    if dubu_kernels::kernels::hiprtc::try_geglu_fwht32_q8_1(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch * (inter / 32),
                        needs_rot,
                    ) {
                        dd_done_fused = super::super::super::helpers::try_linear_pre_fwht_preq_i8(
                            dev,
                            dd,
                            &scratch.gate,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x,
                            cur_batch,
                        );
                    }
                }
            }
            if !dd_done_fused {
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
        } else if ffn_exact_batched {
            dg.linear_with_q8_1_blocksum_verify(
                dev,
                &scratch.normed,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
            du.linear_with_q8_1_reuse_x_blocksum_verify(
                dev,
                &scratch.normed,
                &scratch.up,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
            activation::fused_geglu(
                dev,
                &scratch.gate,
                &scratch.up,
                &scratch.gate,
                cur_batch * inter,
            );
        } else {
            // Env-gated Variant C fused gate/up + GeGLU prefill path
            // (`DUBU_DEV_Q8_T1_GATE_UP=1`): one launch replaces the gate
            // GEMM, up GEMM, and fused_geglu. Falls back to the exact
            // separate path whenever any guard fails.
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let fused_q8_t1 = match (dg, du) {
                (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        qs_row_stride_u32: g_qs_stride,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        qs_row_stride_u32: u_qs_stride,
                        scales_per_row_u32: u_spr,
                    },
                ) => dubu_kernels::kernels::hiprtc::try_gemm_q8_0_t1_gate_up_c(
                    dev,
                    g_qs,
                    g_sc,
                    *g_rows,
                    *g_cols,
                    *g_qs_stride,
                    *g_spr,
                    u_qs,
                    u_sc,
                    *u_rows,
                    *u_cols,
                    *u_qs_stride,
                    *u_spr,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                    dubu_kernels::kernels::t1_gate_up::GateUpAct::GeGlu,
                ),
                _ => false,
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let fused_q8_t1 = false;
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let hiprtc_fused = if !fused_q8_t1
                && cur_batch >= 32
                && let (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        qs_row_stride_u32: g_qs_stride,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        qs_row_stride_u32: u_qs_stride,
                        scales_per_row_u32: u_spr,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
            {
                dubu_kernels::kernels::hiprtc::try_gemm_q8_0_soa_gate_up_act_i8_from_f32(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.normed,
                    &scratch.gate,
                    cur_batch,
                    inter,
                    h,
                    *g_qs_stride,
                    *g_spr,
                    1,
                )
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let hiprtc_fused = false;
            if !fused_q8_t1 && !hiprtc_fused {
                dg.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
                if cur_batch == 1
                    && !dg.supports_fwht_q8_1_dp4a(dev)
                    && du.supports_fwht_q8_1_dp4a(dev)
                {
                    du.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                } else {
                    du.linear_with_q8_1_reuse_x_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                }
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
        }
        if !dd_done_fused
            && !npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    dd,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.partial_scratch,
                    cur_batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    dd,
                    &scratch.gate,
                    &scratch.x,
                    cur_batch,
                    false,
                )
            })
        {
            if verify_exact
                && cur_batch > 1
                && dd.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
            {
                dd.linear_with_q8_1_blocksum_verify(
                    dev,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let dd_did_fp16 = !verify_exact && cur_batch >= 128 && dd.expects_fwht_input() && {
                    let gate_buf = scratch.gate.clone();
                    let x_buf = scratch.x.clone();
                    super::super::super::helpers::try_linear_fwht_fp16_128(
                        dev, dd, &gate_buf, &x_buf, scratch, cur_batch,
                    )
                };
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let dd_did_fp16 = false;
                if !dd_did_fp16 {
                    dd.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.gate,
                        &scratch.x,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                }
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
        if !has_ple {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if let (Some(d), Some(pre_w)) = (tp_dist, next_pre_w) {
                let x_buf = scratch.x.clone();
                let want_q8 = chain_q8_1
                    && cur_batch == 1
                    && h.is_multiple_of(32)
                    && scratch.x_q8_qs.len.is_multiple_of(4);
                let q8_mode = if want_q8 { 1 } else { 0 };
                match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_post_add_pre_rms_norm_hip(
                    dev,
                    &d.comm,
                    &x_buf,
                    &layer.ffn_post_norm,
                    &scratch.residual,
                    pre_w,
                    (!want_q8).then_some(&scratch.normed),
                    want_q8.then_some(&scratch.x_q8_qs),
                    want_q8.then_some(&scratch.x_q8_scales),
                    None,
                    cur_batch,
                    h,
                    eps,
                    eps,
                    layer.out_scale.unwrap_or(1.0f32),
                    false,
                    q8_mode,
                ) {
                    Ok(Some(true)) => return Ok((!want_q8, want_q8)),
                    Ok(Some(false)) | Ok(None) => {}
                    Err(e) => {
                        return Err(crate::models::config::ModelError::Unsupported(e));
                    }
                }
            }
            tp_all_reduce_and_post_norm_chain_next(
                dev,
                tp_dist,
                &layer.ffn_post_norm,
                scratch,
                next_pre_w,
                chain_q8_1,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            )
        } else {
            if let Some(d) = tp_dist {
                tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
            }
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                cur_batch,
                h,
                eps,
            );
            Ok((false, false))
        }
    };
    if can_graph_gemma4_ffn {
        let gkey = 0x4100_0000usize
            | (l_idx << 3)
            | ((ffn_q8_1_ready as usize) << 2)
            | ((has_ple as usize) << 1)
            | (chain_q8_1 as usize);
        if let Some((pn, pq)) = crate::models::arch::graph::run_or_capture_gpu_graph(
            dev,
            seq,
            scratch,
            &format!("gemma4-ffn L{l_idx}"),
            gkey,
            |&(pn, pq)| (pn as u8) | ((pq as u8) << 1),
            |meta| {
                pre_normed_ready = (meta & 1) != 0;
                pre_q8_1_ready = (meta & 2) != 0;
            },
            |_seq, scratch| run_dense_ffn_and_post(scratch, None),
        )? {
            pre_normed_ready = pn;
            pre_q8_1_ready = pq;
        }
    } else {
        (pre_normed_ready, pre_q8_1_ready) =
            run_dense_ffn_and_post(scratch, scoped.as_deref_mut())?;
    }
    Ok((pre_normed_ready, pre_q8_1_ready))
}
