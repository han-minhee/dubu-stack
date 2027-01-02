use super::super::packed_moe::{PackedMoeSupertileRoute, select_packed_moe_supertile_route};
use super::super::*;
use super::moe_cpu_simd;
use super::{PackedMoeProf, packed_moe_supports_b1_blocksum, try_moe_forward_b1_blocksum_prof};
use crate::models::config::{ModelError, Result};
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, gemv, moe, quant};

pub struct PackedMoeStageOpts<'a> {
    pub act_kind: u32,
    pub p0: f32,
    pub p1: f32,
    pub shared_out: Option<&'a GpuBuffer>,
    pub shared_gate: Option<&'a GpuBuffer>,
    pub down_needs_fwht: bool,
    pub n_slots: usize,
    pub max_tiles: usize,
    pub same_idx: bool,
    pub allow_wmma: bool,
    pub q8_direct_act: bool,
    pub prequantized_q8: bool,
    pub n_experts: usize,
}

fn ensure_supertile_scratch(
    dev: &Device,
    scratch: &mut ExecutionScratch,
    n_slots: usize,
    max_tiles: usize,
    d_ff_local: usize,
) {
    let max_super = (512 + n_slots / 32).min(n_slots).max(1);
    let need_super = max_super * 68;
    if scratch.mm_moe_super_meta.len < need_super {
        scratch.mm_moe_super_meta = dev.empty_u32(need_super);
    }
    if scratch.mm_moe_super_count.len < 1 {
        scratch.mm_moe_super_count = dev.empty_u32(1);
    }
    let need_tiles = max_tiles * 34;
    if scratch.mm_moe_tile_meta.len < need_tiles {
        scratch.mm_moe_tile_meta = dev.empty_u32(need_tiles);
    }
    if scratch.mm_moe_tile_count.len < 1 {
        scratch.mm_moe_tile_count = dev.empty_u32(1);
    }
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_rot, n_slots * d_ff_local);
}

fn ensure_supertile_q8_scratch(
    dev: &Device,
    scratch: &mut ExecutionScratch,
    batch: usize,
    n_slots: usize,
    in_dim: usize,
    d_ff_local: usize,
) {
    scratch.ensure_x_q8_1(dev, batch, in_dim);
    let act_blocks = (n_slots * (d_ff_local / 32)).max(1);
    let act_qs_words = (act_blocks * 8).next_multiple_of(4).max(4);
    ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_act_qs, act_qs_words);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_sc, act_blocks);
}

/// Shared Stage-1 + Stage-2 packed-MoE dispatch tail for Inkling2 and the generic
/// packed-MoE executor. Preserves the WMMA/tile16 and direct fallback ladders.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_packed_moe_stage1_stage2(
    dev: &Device,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    k: usize,
    s1_top_idx: &GpuBuffer,
    s2_top_idx: &GpuBuffer,
    opts: PackedMoeStageOpts<'_>,
    mut moe_prof: Option<&mut PackedMoeProf>,
    scratch: &mut ExecutionScratch,
) -> Result<bool> {
    let down_needs_fwht = opts.down_needs_fwht;
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= opts.max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let can_share_tile16 = opts.allow_wmma
        && opts.same_idx
        && batch >= moe::moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && tiles_opt.is_some();
    if can_share_tile16 && let Some((tm, tc)) = tiles_opt {
        moe::moe_build_tiles16_gpu(dev, s1_top_idx, tm, tc, opts.n_slots, k);
    }

    let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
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
                opts.p0,
                opts.p1,
                opts.act_kind,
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
                qs_row_stride_u32: u_qrs,
                scales_per_row_u32: u_spr,
                ..
            },
        ) => {
            if opts.q8_direct_act {
                if let PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: d_qrs,
                    scales_per_row_u32: d_spr,
                    ..
                } = down
                    && dev.supports_f16
                    && in_dim.is_multiple_of(32)
                    && d_ff_local.is_multiple_of(32)
                    && *g_qrs == *u_qrs
                    && *g_spr == *u_spr
                    && g_qs.len.is_multiple_of(4)
                    && u_qs.len.is_multiple_of(4)
                    && d_qs.len.is_multiple_of(4)
                    && g_qrs.is_multiple_of(4)
                    && d_qrs.is_multiple_of(4)
                    && (batch * in_dim).div_ceil(32) <= scratch.x_q8_scales.len
                    && scratch.x_q8_qs.len.is_multiple_of(4)
                {
                    if !opts.prequantized_q8 {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            ffn_in,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                            in_dim,
                        );
                    }
                    if batch <= 16 {
                        let act_sc_len = batch * k * (d_ff_local / 32);
                        let act_qs_len = (act_sc_len * 8).next_multiple_of(4);
                        if scratch.q4_moe_act_sc.len >= act_sc_len
                            && scratch.q4_moe_act_qs.len >= act_qs_len
                        {
                            moe::moe_forward_q8_0_direct_act(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                d_qs,
                                d_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.q4_moe_top_idx,
                                &scratch.q4_moe_top_w,
                                &scratch.q4_moe_act_qs,
                                &scratch.q4_moe_act_sc,
                                None,
                                out_buf,
                                batch,
                                in_dim,
                                d_ff_local,
                                k,
                                *g_qrs,
                                *g_spr,
                                *d_qrs,
                                *d_spr,
                                opts.act_kind,
                                opts.p0,
                                opts.p1,
                            );
                            return Ok(false);
                        }
                    } else {
                        scratch.ensure_q8_moe_grouped(
                            dev,
                            batch,
                            opts.n_experts,
                            k,
                            d_ff_local,
                            in_dim,
                        );
                        moe::moe_forward_q8_0_grouped_act(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q4_moe_top_idx,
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
                            None,
                            out_buf,
                            batch,
                            opts.n_experts,
                            in_dim,
                            d_ff_local,
                            k,
                            *g_qrs,
                            *g_spr,
                            *d_qrs,
                            *d_spr,
                            opts.act_kind,
                            opts.p0,
                            opts.p1,
                        );
                        return Ok(false);
                    }
                }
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
                    opts.p0,
                    opts.p1,
                );
            } else {
                match opts.act_kind {
                    2 => moe::moe_stage1_q8_0_soa_f32_situ(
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
                        opts.p0,
                        opts.p1,
                    ),
                    3 => moe::moe_stage1_q8_0_soa_f32_clamped(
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
                        opts.p1,
                    ),
                    4 | 5 => moe::moe_stage1_q8_0_soa_f32_act(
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
                        opts.p0,
                        opts.p1,
                        opts.act_kind,
                    ),
                    _ => moe::moe_stage1_q8_0_soa_f32(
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
                    ),
                }
            }
            if down_needs_fwht {
                quant::fwht_rows_block32(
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
            if opts.allow_wmma {
                let did_wmma = moe::moe_stage1_u3_sliced_grouped_wmma(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    tiles_opt,
                    can_share_tile16,
                    if down_needs_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.q4_moe_act
                    },
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    opts.p0,
                    opts.p1,
                    opts.act_kind,
                    down_needs_fwht,
                );
                if !did_wmma {
                    let fuse_rot =
                        (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                    moe::moe_stage1_u3_sliced_act(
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
                        fuse_rot,
                        batch,
                        in_dim,
                        d_ff_local,
                        k,
                        opts.p0,
                        opts.p1,
                        opts.act_kind,
                    );
                    if down_needs_fwht && fuse_rot.is_none() {
                        quant::fwht_rows_block32(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_act_rot,
                            batch * k * d_ff_local,
                        );
                    }
                }
            } else {
                moe::moe_stage1_u3_sliced_act(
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
                    if down_needs_fwht {
                        Some(&scratch.q4_moe_act_rot)
                    } else {
                        None
                    },
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    opts.p0,
                    opts.p1,
                    opts.act_kind,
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
            if opts.allow_wmma {
                let did_wmma = moe::moe_stage1_u2_i8_grouped_wmma(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    tiles_opt,
                    can_share_tile16,
                    if down_needs_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.q4_moe_act
                    },
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    opts.p0,
                    opts.p1,
                    opts.act_kind,
                    down_needs_fwht,
                );
                if !did_wmma {
                    let fuse_rot =
                        (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                    moe::moe_stage1_u2_i8_act(
                        dev,
                        g_b2,
                        g_sc,
                        u_b2,
                        u_sc,
                        &scratch.mm_normed_fwht,
                        s1_top_idx,
                        &scratch.q4_moe_act,
                        fuse_rot,
                        batch,
                        in_dim,
                        d_ff_local,
                        k,
                        opts.p0,
                        opts.p1,
                        opts.act_kind,
                    );
                    if down_needs_fwht && fuse_rot.is_none() {
                        quant::fwht_rows_block32(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_act_rot,
                            batch * k * d_ff_local,
                        );
                    }
                }
            } else {
                moe::moe_stage1_u2_i8_act(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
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
                    opts.p0,
                    opts.p1,
                    opts.act_kind,
                );
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                if opts.q8_direct_act {
                    "unsupported Inkling2 PackedMoeProj gate/up combination"
                } else {
                    "unsupported PackedMoeProj gate/up combination"
                }
                .to_owned(),
            ));
        }
    }
    if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
        let _ = dev.sync();
        prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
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
    let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
    let fused_shared = match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            let can_fuse_shared =
                batch == 1 && opts.shared_gate.is_none() && opts.shared_out.is_some();
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                if can_fuse_shared {
                    opts.shared_out
                } else {
                    None
                },
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                false,
            );
            can_fuse_shared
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
            false
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            if opts.allow_wmma {
                if moe::moe_stage2_u3_sliced_grouped_wmma(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    None,
                    slot_opt,
                    tiles_opt,
                    can_share_tile16,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                ) {
                    false
                } else {
                    let can_fuse_shared = batch == 1 && opts.shared_out.is_some();
                    moe::moe_stage2_u3_sliced_splitk(
                        dev,
                        d_b2,
                        d_b1,
                        d_sc,
                        s2_act,
                        s2_top_idx,
                        &scratch.q4_moe_top_w,
                        if can_fuse_shared {
                            opts.shared_out
                        } else {
                            None
                        },
                        if can_fuse_shared {
                            opts.shared_gate
                        } else {
                            None
                        },
                        &scratch.partial_scratch,
                        out_buf,
                        batch,
                        in_dim,
                        d_ff_local,
                        k,
                        0,
                    );
                    can_fuse_shared
                }
            } else {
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
                false
            }
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            if opts.allow_wmma {
                if moe::moe_stage2_u2_i8_grouped_wmma(
                    dev,
                    d_b2,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    None,
                    slot_opt,
                    tiles_opt,
                    can_share_tile16,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                ) {
                    false
                } else {
                    let can_fuse_shared = batch == 1 && opts.shared_out.is_some();
                    moe::moe_stage2_u2_i8_splitk(
                        dev,
                        d_b2,
                        d_sc,
                        s2_act,
                        s2_top_idx,
                        &scratch.q4_moe_top_w,
                        if can_fuse_shared {
                            opts.shared_out
                        } else {
                            None
                        },
                        if can_fuse_shared {
                            opts.shared_gate
                        } else {
                            None
                        },
                        &scratch.partial_scratch,
                        out_buf,
                        batch,
                        in_dim,
                        d_ff_local,
                        k,
                        0,
                    );
                    can_fuse_shared
                }
            } else {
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
                false
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                if opts.q8_direct_act {
                    "unsupported Inkling2 PackedMoeProj down format"
                } else {
                    "unsupported PackedMoeProj down projection"
                }
                .to_owned(),
            ));
        }
    };
    if let (Some(prof), Some(t0)) = (moe_prof, t_s2) {
        let _ = dev.sync();
        prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
    Ok(fused_shared)
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_packed_moe_exec(
    dev: &Device,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    k: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    mut moe_prof: Option<&mut PackedMoeProf>,
    scratch: &mut ExecutionScratch,
) -> Result<bool> {
    if !dev.is_capturing()
        && let (
            PackedMoeProj::HostSpilled(hg),
            PackedMoeProj::HostSpilled(hu),
            PackedMoeProj::HostSpilled(hd),
        ) = (gate, up, down)
        && moe_cpu_simd::should_use_hybrid_cpu_moe_rooflined(dev, batch, k)
        && moe_cpu_simd::supports_trio(hg, hu, hd)
        && ffn_in.len >= batch * in_dim
        && out_buf.len >= batch * in_dim
        && scratch.q4_moe_top_idx.len >= batch * k
        && scratch.q4_moe_top_w.len >= batch * k
    {
        let t_cpu = moe_prof.as_ref().map(|_| std::time::Instant::now());
        let x_host = dev
            .read_f32(&ffn_in.slice_elems(0, batch * in_dim))
            .map_err(|e| ModelError::Unsupported(format!("read MoE ffn_in for CPU eval: {e}")))?;
        let top_idx_host = dev
            .read_u32(&scratch.q4_moe_top_idx.slice_elems(0, batch * k))
            .map_err(|e| ModelError::Unsupported(format!("read MoE top_idx for CPU eval: {e}")))?;
        let top_w_host = dev
            .read_f32(&scratch.q4_moe_top_w.slice_elems(0, batch * k))
            .map_err(|e| ModelError::Unsupported(format!("read MoE top_w for CPU eval: {e}")))?;
        if let Some(cpu_out) = moe_cpu_simd::try_eval_host_spilled_moe_cpu(
            hg,
            hu,
            hd,
            &x_host,
            &top_idx_host,
            &top_w_host,
            batch,
            in_dim,
            d_ff_local,
            k,
            act_kind,
            p0,
            p1,
        ) {
            dev.write_f32_inplace(out_buf, &cpu_out);
            if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_cpu) {
                prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
            return Ok(false);
        }
    }
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * in_dim);
    }
    // Choose the same arithmetic for staged and resident experts.
    // Keep the routing indices independent of `scratch` borrows for the dispatch tail.
    let top_idx_gpu = scratch.q4_moe_top_idx.clone();
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        materialize_active_moe_trio(dev, gate, up, down, &top_idx_gpu, batch * k)?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if batch == 1
        && (same_idx || matches!(down, PackedMoeProj::UProg24 { .. }))
        && packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (in_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= in_dim / 32
        && scratch.x_q8_sums.len >= in_dim / 32
    {
        quant::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if try_moe_forward_b1_blocksum_prof(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            s1_top_idx,
            s2_top_idx,
            &scratch.q4_moe_top_w,
            shared_out,
            shared_gate,
            out_buf,
            scratch,
            in_dim,
            d_ff_local,
            k,
            p0,
            p1,
            act_kind,
            moe_prof.as_deref_mut(),
        ) {
            return Ok(true);
        }
    }
    if scratch.mm_normed_fwht.len < batch * in_dim {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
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
            p0,
            p1,
            act_kind,
        );
        return Ok(false);
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        quant::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * in_dim);
    }
    let down_needs_fwht = down.expects_fwht_input();
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    if same_idx {
        // Route Qwen4, DeepSeek-V4.1, Ling-3.3 (act_kind == 0) and NemoChonk (act_kind == 4)
        // through the shared super-tile eligibility + Stream-K planner.
        let supertile_level = moe::qwen4_supertile_level();
        let ungated_u3_stage1 = act_kind == 4 && matches!(up, PackedMoeProj::U3Sliced { .. });
        let st_route = if (act_kind == 0 || ungated_u3_stage1) && dev.recipe_moe_supertile_wmma() {
            select_packed_moe_supertile_route(
                supertile_level,
                moe::moe_streamk_enabled(),
                batch,
                in_dim,
                d_ff_local,
                k,
                gate.n_experts(),
                moe::qwen4_supertile_min_batch(),
                gate.supertile_format(),
                up.supertile_format(),
                down.supertile_format(),
                ungated_u3_stage1,
            )
        } else {
            PackedMoeSupertileRoute::default()
        };
        if st_route.use_supertile {
            ensure_supertile_scratch(dev, scratch, n_slots, max_tiles, d_ff_local);
            if supertile_level >= 4 {
                ensure_supertile_q8_scratch(dev, scratch, batch, n_slots, in_dim, d_ff_local);
            }
            let supertile_slot_opt =
                if batch >= 2 && scratch.mm_moe_slot_out.len >= n_slots * in_dim {
                    Some(&scratch.mm_moe_slot_out)
                } else {
                    None
                };
            let x_q8_opt =
                (supertile_level >= 4).then_some((&scratch.x_q8_qs, &scratch.x_q8_scales));
            let act_q8_opt =
                (supertile_level >= 4).then_some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc));
            let dispatched = match (ungated_u3_stage1, gate, up, down) {
                (
                    true,
                    _,
                    PackedMoeProj::U3Sliced {
                        plane_b2: u_b2,
                        plane_b1: u_b1,
                        scales: u_sc,
                        ..
                    },
                    PackedMoeProj::UProg24 {
                        plane_hi: dn_a,
                        plane_lo: dn_b,
                        scales: dn_sc,
                        ..
                    },
                ) => moe::nemochonk_dq3_dq4_moe_forward_supertile(
                    dev,
                    u_b2,
                    u_b1,
                    u_sc,
                    dn_a,
                    dn_b,
                    dn_sc,
                    false,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    supertile_slot_opt,
                    x_q8_opt,
                    act_q8_opt,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p1,
                ),
                (
                    true,
                    _,
                    PackedMoeProj::U3Sliced {
                        plane_b2: u_b2,
                        plane_b1: u_b1,
                        scales: u_sc,
                        ..
                    },
                    PackedMoeProj::U3Sliced {
                        plane_b2: dn_a,
                        plane_b1: dn_b,
                        scales: dn_sc,
                        ..
                    },
                ) => moe::nemochonk_dq3_dq4_moe_forward_supertile(
                    dev,
                    u_b2,
                    u_b1,
                    u_sc,
                    dn_a,
                    dn_b,
                    dn_sc,
                    true,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    supertile_slot_opt,
                    x_q8_opt,
                    act_q8_opt,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p1,
                ),
                (
                    false,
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
                ) => moe::qwen4_dq4_moe_forward_supertile(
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
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    supertile_slot_opt,
                    x_q8_opt,
                    act_q8_opt,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                ),
                (
                    false,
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
                ) => moe::qwen4_dq3_moe_forward_supertile(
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
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    supertile_slot_opt,
                    x_q8_opt,
                    act_q8_opt,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                ),
                _ => false,
            };
            if dispatched {
                return Ok(false);
            }
        }
        let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
        } else {
            None
        };
        let slot_opt_wmma = if batch >= 2 {
            Some(&scratch.mm_moe_slot_out)
        } else {
            None
        };
        match (gate, up, down) {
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
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u3_sliced_grouped_wmma(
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
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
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
                PackedMoeProj::U2I8 {
                    plane_b2: d_b2,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u2_i8_grouped_wmma(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            (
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
            ) if moe::moe_forward_q8_0_soa_grouped_wmma(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                d_qs,
                d_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_act,
                None,
                slot_opt_wmma,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *gu_qs_str,
                *gu_sc_str,
                *dn_qs_str,
                *dn_sc_str,
                p0,
                p1,
                act_kind,
            ) =>
            {
                return Ok(false);
            }
            _ => {}
        }
    }

    let use_stage2_dp4a = batch == 1
        && dev.has_fixed_plane_dim(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && matches!(
            (gate, up),
            (
                PackedMoeProj::U3Sliced { .. },
                PackedMoeProj::U3Sliced { .. }
            ) | (PackedMoeProj::U2I8 { .. }, PackedMoeProj::U2I8 { .. })
        )
        && match down {
            PackedMoeProj::U3Sliced {
                plane_b2, plane_b1, ..
            } => plane_b2.len.is_multiple_of(2) && plane_b1.len.is_multiple_of(2),
            PackedMoeProj::U2I8 { plane_b2, .. } => plane_b2.len.is_multiple_of(2),
            _ => false,
        }
        && std::env::var_os("DUBU_MOE_S2_FP32").is_none();

    if use_stage2_dp4a {
        let act_blocks = (k * (d_ff_local / 32)).max(1);
        let act_qs_words = (act_blocks * 8).next_multiple_of(4).max(4);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_act_qs, act_qs_words);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_sc, act_blocks);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.moe_act_q8_sums, act_blocks);

        let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match (gate, up) {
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
                moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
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
                moe::moe_stage1_u2_i8_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
            let _ = dev.sync();
            prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match down {
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            } => {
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
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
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
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s2) {
            let _ = dev.sync();
            prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        return Ok(true);
    }

    gpu_forward_packed_moe_stage1_stage2(
        dev,
        gate,
        up,
        down,
        ffn_in,
        out_buf,
        batch,
        in_dim,
        d_ff_local,
        k,
        s1_top_idx,
        s2_top_idx,
        PackedMoeStageOpts {
            act_kind,
            p0,
            p1,
            shared_out,
            shared_gate,
            down_needs_fwht,
            n_slots,
            max_tiles,
            same_idx,
            allow_wmma: true,
            q8_direct_act: false,
            prequantized_q8: false,
            n_experts: gate.n_experts(),
        },
        moe_prof,
        scratch,
    )
}
