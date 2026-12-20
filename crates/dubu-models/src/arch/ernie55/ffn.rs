#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_3d_slices, cpu_load_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
    extract_strided_cols, load_3d_matrix_slices, load_matrix, load_packed_moe_proj, load_vec,
    scatter_strided_cols, upload_q8_0_soa_moe,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_packed_moe, load_shard_vec, prepare_raw_slice,
    read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::f32::consts::PI;
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn ernie55_allreduce_f32_inplace(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    let Some(d) = tp_dist else {
        return Ok(());
    };
    if len == 0 {
        return Ok(());
    }
    if d.world_size() >= 2
        && d.comm.wire_dtype() == dubu_dist::WireDType::Bf16
        && len.is_multiple_of(2)
    {
        let needed_u32 = len.div_ceil(2);
        if tx_buf.len < needed_u32 {
            *tx_buf = dev.empty_u32(needed_u32.next_power_of_two());
            *rx_buf = dev.empty_u32(needed_u32.next_power_of_two());
        }
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, tx_buf, len);
        let n_bytes = len * 2;
        dev.read_bytes_into(tx_buf, n_bytes, tx_host)?;
        let mut received = false;
        match d
            .comm
            .exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
                dev.write_bytes(rx_buf, rmr);
                received = true;
            }) {
            Ok(()) if received => {
                uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, rx_buf, buf, len);
                return Ok(());
            }
            Ok(()) => {}
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    let mut host = dev.read_f32(buf)?;
    d.comm
        .all_reduce_sum_f32(&mut host[..len])
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    dev.write_bytes(buf, f32_as_bytes(&host[..len]));
    Ok(())
}

pub(super) fn f32_as_bytes(xs: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) }
}

pub(super) fn ernie55_apply_vha_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    x_local: &GpuBuffer,
    attn_vha_col_slice: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    out_local: &GpuBuffer,
    batch: usize,
    local_heads: usize,
    head_dim: usize,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let nh = cfg.n_heads;
    if let Some(d) = tp_dist {
        let full_needed = batch * nh * head_dim;
        let full_fallback;
        let full_buf = if scratch.q.len >= full_needed {
            &scratch.q
        } else {
            full_fallback = dev.empty_f32(full_needed);
            &full_fallback
        };
        attention::vha_head_mix(
            dev,
            x_local,
            attn_vha_col_slice,
            full_buf,
            batch,
            nh,
            local_heads,
            head_dim,
        );
        ernie55_allreduce_f32_inplace(
            dev,
            Some(d),
            full_buf,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            full_needed,
        )?;
        let h_off = d.rank() * local_heads;
        extract_strided_cols(
            dev,
            full_buf,
            out_local,
            batch,
            nh * head_dim,
            h_off * head_dim,
            local_heads * head_dim,
        );
    } else {
        attention::vha_head_mix(
            dev,
            x_local,
            attn_vha_col_slice,
            out_local,
            batch,
            nh,
            local_heads,
            head_dim,
        );
    }
    Ok(())
}

pub(super) fn ernie55_packed_moe_situ(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let e55 = &cfg.frontier.ernie55;
    let k = cfg.n_experts_used;
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * in_dim);
    }
    if scratch.mm_normed_fwht.len < batch * in_dim {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    let ffn_in = &scratch.hy4_latent_in;
    let out_buf = &scratch.hy4_latent_out;
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        crate::arch::materialize_active_moe_trio(
            dev,
            gate,
            up,
            down,
            &scratch.q4_moe_top_idx,
            batch * k,
        )?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if same_idx
        && let (
            PackedMoeProj::F32 { buf: g_f32, .. },
            PackedMoeProj::F32 { buf: u_f32, .. },
            PackedMoeProj::F32 { buf: d_f32, .. },
        ) = (gate, up, down)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            g_f32,
            u_f32,
            d_f32,
            ffn_in,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff_local,
            k,
            e55.situ_beta,
            e55.situ_linear_beta,
            2,
        );
        return Ok(());
    }
    if batch == 1
        && crate::arch::packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (in_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= in_dim / 32
        && scratch.x_q8_sums.len >= in_dim / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if crate::arch::try_moe_forward_uma_b1_blocksum(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            None,
            None,
            out_buf,
            scratch,
            in_dim,
            d_ff_local,
            k,
            e55.situ_beta,
            e55.situ_linear_beta,
            2,
        ) {
            return Ok(());
        }
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * in_dim);
    }
    let down_needs_fwht = down.expects_fwht_input();
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let _ = &scratch.mm_moe_tile_meta;

    match (gate, up) {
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
            moe::moe_stage1_uprog24_act(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
                false,
            );
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_q8_0_soa_f32_situ(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                *g_qrs,
                *g_spr,
                e55.situ_beta,
                e55.situ_linear_beta,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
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
            moe::moe_stage1_u3_sliced(
                dev,
                g_b2,
                g_b1,
                g_sc,
                u_b2,
                u_b1,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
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
            moe::moe_stage1_u2_i8(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Ernie55 PackedMoeProj gate/up combination".to_owned(),
            ));
        }
    }

    let slot_opt = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                false,
            );
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32: d_qrs,
            scales_per_row_u32: d_spr,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                d_qs,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *d_qrs,
                *d_spr,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_sliced(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_i8(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Ernie55 PackedMoeProj down projection".to_owned(),
            ));
        }
    }
    Ok(())
}
