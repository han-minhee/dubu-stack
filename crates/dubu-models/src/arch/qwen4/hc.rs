#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    HostEmbeddingTable, PackedMoeProj, add_inplace, compute_ngram_hash_indices, copy_slice,
    cpu_l2_norm, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm, cpu_rope_ex,
    cpu_sigmoid, load_matrix, load_matrix_any, load_opt_matrix, load_opt_matrix_any,
    load_opt_vec_any, load_packed_moe_proj, load_vec_any, split_deltanet_qkv,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::lora::{
    LoraAdapter, LoraExecMode, LoraPair, LoraRuntimeContext, merge_moe_proj_q8_0,
    merge_weight_matrix_bf16, merge_weight_matrix_q8_0,
};
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
#[allow(unused_imports)]
use dubu_core::DubuShardFile;
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, lora,
    moe, norm, rope, sampling, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_from_xn(
    dev: &UmaDevice,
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
    );
}

#[inline]
pub(super) fn want_hc_xn_fwht_q8(
    dev: &UmaDevice,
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
pub(super) fn can_uma_prefill_hc(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
) -> (bool, bool) {
    let hc_dim = hc * h;
    let hc_lr = mix.hc_lr;

    if want_inject
        && can_uma_prefill_hc(dev, mix, batch, hc, h)
        && scratch.q4_hc_gate.len >= batch * hc * h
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
        let ok = uma_quant_kernels::gemm_uprog24_wmma_hc_up_collapse_w32(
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
        );
        if ok {
            let _ = hc_dim;
            return (false, emit_cur_f32_fwht);
        }
    }

    if let Some(di) = &mix.down_inject {
        let use_b1_q8 = batch == 1 && dev.supports_f16 && mix.up.can_gemv_q8_0_b1();
        let use_prefill_i8 = batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.supports_cmma_i8_i32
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
            if xn_fwht_q8_ready
                && di.linear_prequantized_fwht_q8_1_blocksum(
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
            if mix.up.expects_fwht_input()
                && hc_lr.is_multiple_of(32)
                && dev.plane_size_min >= 32
                && mix.up.supports_fwht_q8_1_dp4a(dev)
                && scratch.x_q8_qs_alt.len >= (hc_lr / 4).next_multiple_of(4)
                && scratch.x_q8_scales_alt.len >= hc_lr / 32
                && scratch.x_q8_sums_alt.len >= hc_lr / 32
            {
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
                            uma_quant_kernels::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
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
                        WeightMatrix::UProg45 {
                            plane_b4,
                            plane_b1,
                            scales,
                            ..
                        } => {
                            uma_quant_kernels::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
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
                            uma_quant_kernels::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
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
    dev: &UmaDevice,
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
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_q4_hc_mix_into_inner(
    dev: &UmaDevice,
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
) -> (bool, bool) {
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
            && can_uma_prefill_hc(dev, mix, batch, hc, h)
            && scratch.q4_hc_gate.len >= batch * hc * h
        {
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
            xn_fwht_q8_ready = false;
            xn_f32_fwht_ready = true;
        } else if quant_xn && want_hc_xn_fwht_q8(dev, mix, batch, hc, h, scratch) {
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
            xn_fwht_q8_ready = true;
            xn_f32_fwht_ready = false;
        } else {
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
    )
}
