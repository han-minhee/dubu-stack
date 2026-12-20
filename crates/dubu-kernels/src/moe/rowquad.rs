#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::q8_0_wmma::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::unpack_ue5m3;
use dubu_core::DType;

#[allow(unused_imports)]
use super::*;

#[cube]
pub(super) fn moe_vec4_lane(v: Vector<u32, Const<4>>, lane: usize) -> u32 {
    if lane == 0usize {
        v.extract(0usize)
    } else if lane == 1usize {
        v.extract(1usize)
    } else if lane == 2usize {
        v.extract(2usize)
    } else {
        v.extract(3usize)
    }
}

/// Stage-1 Row-Quad `vec4<u32>` MoE kernel for `U2_I8` (`is_u3 = false`) and `U3_SLICED` (`is_u3 = true`).
/// Wave32/Wave64 portable with zero SMEM LUTs and zero `v_mul_lo_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_rowquad_kernel(
    gate_b2: &[Vector<u32, Const<4>>],
    gate_b1: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_b2: &[Vector<u32, Const<4>>],
    up_b1: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    gu_b2_stride: u32,
    gu_b1_stride: u32,
    gu_sc_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] is_u3: bool,
    #[comptime] fuse_fwht: bool,
    #[comptime] emit_q8_1_blocksum: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_in_cube = PLANE_POS as usize;
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let slot = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < d_ff_u {
        let exp = top_idx[slot] as usize;
        let tok = slot / (k_used as usize);
        let gb2_off = exp * (gu_b2_stride as usize);
        let gb1_off = exp * (gu_b1_stride as usize);
        let gsc_off = exp * (gu_sc_stride as usize);
        let x_vec4_base = tok * (h_u / 4usize);

        let mut b_idx = lane;
        while b_idx < bpr {
            let mut gs0 = 0.0f32;
            let mut gs1 = 0.0f32;
            let mut gs2 = 0.0f32;
            let mut gs3 = 0.0f32;
            if comptime!(act_kind != 4u32) {
                let gsp = gate_sc[gsc_off + rq * bpr + b_idx];
                gs0 = unpack_ue5m3(gsp);
                gs1 = unpack_ue5m3(gsp >> 8u32);
                gs2 = unpack_ue5m3(gsp >> 16u32);
                gs3 = unpack_ue5m3(gsp >> 24u32);
            }
            let usp = up_sc[gsc_off + rq * bpr + b_idx];
            let us0 = unpack_ue5m3(usp);
            let us1 = unpack_ue5m3(usp >> 8u32);
            let us2 = unpack_ue5m3(usp >> 16u32);
            let us3 = unpack_ue5m3(usp >> 24u32);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut gd2 = 0.0f32;
            let mut gd3 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut ud2 = 0.0f32;
            let mut ud3 = 0.0f32;
            let mut sum_x = 0.0f32;

            let mut g_b1_v = Vector::new(0u32);
            let mut u_b1_v = Vector::new(0u32);
            if comptime!(is_u3) {
                if comptime!(act_kind != 4u32) {
                    g_b1_v = gate_b1[gb1_off + rq * bpr + b_idx];
                }
                u_b1_v = up_b1[gb1_off + rq * bpr + b_idx];
            }

            #[unroll]
            for half in 0..2usize {
                let mut gb2_v = Vector::new(0u32);
                if comptime!(act_kind != 4u32) {
                    gb2_v = gate_b2[gb2_off + (rq * bpr + b_idx) * 2usize + half];
                }
                let ub2_v = up_b2[gb2_off + (rq * bpr + b_idx) * 2usize + half];
                #[unroll]
                for q in 0..4usize {
                    let xv = x_rot[x_vec4_base + b_idx * 8usize + half * 4usize + q];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh2 = (q * 8usize) as u32;
                    let sh1 = (half * 16usize + q * 4usize) as u32;

                    #[unroll]
                    for r in 0..4usize {
                        let u2w = moe_vec4_lane(ub2_v, r) >> sh2;
                        let mut uq0 = u2w & 3u32;
                        let mut uq1 = (u2w >> 2u32) & 3u32;
                        let mut uq2 = (u2w >> 4u32) & 3u32;
                        let mut uq3 = (u2w >> 6u32) & 3u32;
                        if comptime!(is_u3) {
                            let u1w = moe_vec4_lane(u_b1_v, r) >> sh1;
                            uq0 = (uq0 << 1u32) | (u1w & 1u32);
                            uq1 = (uq1 << 1u32) | ((u1w >> 1u32) & 1u32);
                            uq2 = (uq2 << 1u32) | ((u1w >> 2u32) & 1u32);
                            uq3 = (uq3 << 1u32) | ((u1w >> 3u32) & 1u32);
                        }
                        let udot = fma(
                            crate::uma_quant_kernels::u32_to_f32_magic(uq3),
                            xf3,
                            fma(
                                crate::uma_quant_kernels::u32_to_f32_magic(uq2),
                                xf2,
                                fma(
                                    crate::uma_quant_kernels::u32_to_f32_magic(uq1),
                                    xf1,
                                    crate::uma_quant_kernels::u32_to_f32_magic(uq0) * xf0,
                                ),
                            ),
                        );
                        let mut gdot = 0.0f32;
                        if comptime!(act_kind != 4u32) {
                            let g2w = moe_vec4_lane(gb2_v, r) >> sh2;
                            let mut gq0 = g2w & 3u32;
                            let mut gq1 = (g2w >> 2u32) & 3u32;
                            let mut gq2 = (g2w >> 4u32) & 3u32;
                            let mut gq3 = (g2w >> 6u32) & 3u32;
                            if comptime!(is_u3) {
                                let g1w = moe_vec4_lane(g_b1_v, r) >> sh1;
                                gq0 = (gq0 << 1u32) | (g1w & 1u32);
                                gq1 = (gq1 << 1u32) | ((g1w >> 1u32) & 1u32);
                                gq2 = (gq2 << 1u32) | ((g1w >> 2u32) & 1u32);
                                gq3 = (gq3 << 1u32) | ((g1w >> 3u32) & 1u32);
                            }
                            gdot = fma(
                                crate::uma_quant_kernels::u32_to_f32_magic(gq3),
                                xf3,
                                fma(
                                    crate::uma_quant_kernels::u32_to_f32_magic(gq2),
                                    xf2,
                                    fma(
                                        crate::uma_quant_kernels::u32_to_f32_magic(gq1),
                                        xf1,
                                        crate::uma_quant_kernels::u32_to_f32_magic(gq0) * xf0,
                                    ),
                                ),
                            );
                        }
                        if r == 0usize {
                            gd0 += gdot;
                            ud0 += udot;
                        } else if r == 1usize {
                            gd1 += gdot;
                            ud1 += udot;
                        } else if r == 2usize {
                            gd2 += gdot;
                            ud2 += udot;
                        } else {
                            gd3 += gdot;
                            ud3 += udot;
                        }
                    }
                }
            }
            let mut bias = 1.5f32 * sum_x;
            if comptime!(is_u3) {
                bias = 3.5f32 * sum_x;
            }
            if comptime!(act_kind != 4u32) {
                g0 = fma(gs0, gd0 - bias, g0);
                g1 = fma(gs1, gd1 - bias, g1);
                g2 = fma(gs2, gd2 - bias, g2);
                g3 = fma(gs3, gd3 - bias, g3);
            }
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            u2 = fma(us2, ud2 - bias, u2);
            u3 = fma(us3, ud3 - bias, u3);
            b_idx += stride;
        }
    }

    let rg0 = plane_sum(g0);
    let rg1 = plane_sum(g1);
    let rg2 = plane_sum(g2);
    let rg3 = plane_sum(g3);
    let ru0 = plane_sum(u0);
    let ru1 = plane_sum(u1);
    let ru2 = plane_sum(u2);
    let ru3 = plane_sum(u3);
    if comptime!(fuse_fwht) {
        if UNIT_POS_PLANE == 0u32 {
            let p4 = plane_in_cube * 4usize;
            if row0 < d_ff_u {
                sh_fwht[p4] = moe_act_val(rg0, ru0, alpha, limit, act_kind);
                sh_fwht[p4 + 1usize] = select(
                    row0 + 1usize < d_ff_u,
                    moe_act_val(rg1, ru1, alpha, limit, act_kind),
                    0.0f32,
                );
                sh_fwht[p4 + 2usize] = select(
                    row0 + 2usize < d_ff_u,
                    moe_act_val(rg2, ru2, alpha, limit, act_kind),
                    0.0f32,
                );
                sh_fwht[p4 + 3usize] = select(
                    row0 + 3usize < d_ff_u,
                    moe_act_val(rg3, ru3, alpha, limit, act_kind),
                    0.0f32,
                );
            } else {
                sh_fwht[p4] = 0.0f32;
                sh_fwht[p4 + 1usize] = 0.0f32;
                sh_fwht[p4 + 2usize] = 0.0f32;
                sh_fwht[p4 + 3usize] = 0.0f32;
            }
        }
        sync_cube();
        if PLANE_POS == 0u32 {
            let tid = UNIT_POS_PLANE as usize;
            let out_row = (CUBE_POS_X as usize) * 32usize + tid;
            let in_bounds = tid < 32usize && out_row < d_ff_u;
            let lane32 = UNIT_POS_PLANE;
            let mut v = select(
                tid < 32usize,
                sh_fwht[select(tid < 32usize, tid, 0usize)],
                0.0f32,
            );
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
            let p16 = plane_shuffle_xor(v, 16u32);
            v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
            let rot = v * 0.176_776_7_f32;
            if comptime!(emit_q8_1_blocksum) {
                crate::hyperconn::quantize_subblock32_q8_1_inner(
                    rot,
                    in_bounds,
                    tid,
                    CUBE_POS_X as usize,
                    slot,
                    d_ff_u / 32usize,
                    act_q8_qs,
                    act_q8_scales,
                    act_q8_sums,
                    true,
                );
            } else if in_bounds {
                act_out[slot * d_ff_u + out_row] = rot;
            }
        }
    } else if UNIT_POS_PLANE == 0u32 && row0 < d_ff_u {
        act_out[slot * d_ff_u + row0] = moe_act_val(rg0, ru0, alpha, limit, act_kind);
        if row0 + 1usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 1usize] = moe_act_val(rg1, ru1, alpha, limit, act_kind);
        }
        if row0 + 2usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 2usize] = moe_act_val(rg2, ru2, alpha, limit, act_kind);
        }
        if row0 + 3usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 3usize] = moe_act_val(rg3, ru3, alpha, limit, act_kind);
        }
    }
}

/// Stage-2 weighted MoE down-projection for `U2_I8` (`is_u3 = false`) and `U3_SLICED` (`is_u3 = true`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_rowquad_kernel(
    down_b2: &[Vector<u32, Const<4>>],
    down_b1: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_b2_stride: u32,
    dn_b1_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
    #[comptime] is_u3: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let tok = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let d_ff_u = d_ff as usize;
    let k_u = k_used as usize;
    let bpr = d_ff_u / 32usize;
    let row0 = rq * 4usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        for s_idx in 0..k_u {
            let slot = tok * k_u + s_idx;
            let w_tok = top_w[slot];
            if w_tok != 0.0f32 {
                let exp = top_idx[slot] as usize;
                let db2_off = exp * (dn_b2_stride as usize);
                let db1_off = exp * (dn_b1_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let a_vec4_base = slot * (d_ff_u / 4usize);

                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;

                let mut b_idx = lane;
                while b_idx < bpr {
                    let sp = down_sc[dsc_off + rq * bpr + b_idx];
                    let s0 = unpack_ue5m3(sp);
                    let s1 = unpack_ue5m3(sp >> 8u32);
                    let s2 = unpack_ue5m3(sp >> 16u32);
                    let s3 = unpack_ue5m3(sp >> 24u32);

                    let mut b1_v = Vector::new(0u32);
                    if comptime!(is_u3) {
                        b1_v = down_b1[db1_off + rq * bpr + b_idx];
                    }

                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let mut sum_a = 0.0f32;

                    #[unroll]
                    for half in 0..2usize {
                        let b2_v = down_b2[db2_off + (rq * bpr + b_idx) * 2usize + half];
                        #[unroll]
                        for q in 0..4usize {
                            let av = act_rot[a_vec4_base + b_idx * 8usize + half * 4usize + q];
                            let af0 = av.extract(0usize);
                            let af1 = av.extract(1usize);
                            let af2 = av.extract(2usize);
                            let af3 = av.extract(3usize);
                            sum_a += af0 + af1 + af2 + af3;
                            let sh2 = (q * 8usize) as u32;
                            let sh1 = (half * 16usize + q * 4usize) as u32;

                            #[unroll]
                            for r in 0..4usize {
                                let w2 = moe_vec4_lane(b2_v, r) >> sh2;
                                let mut q0 = w2 & 3u32;
                                let mut q1 = (w2 >> 2u32) & 3u32;
                                let mut q2 = (w2 >> 4u32) & 3u32;
                                let mut q3 = (w2 >> 6u32) & 3u32;
                                if comptime!(is_u3) {
                                    let w1 = moe_vec4_lane(b1_v, r) >> sh1;
                                    q0 = (q0 << 1u32) | (w1 & 1u32);
                                    q1 = (q1 << 1u32) | ((w1 >> 1u32) & 1u32);
                                    q2 = (q2 << 1u32) | ((w1 >> 2u32) & 1u32);
                                    q3 = (q3 << 1u32) | ((w1 >> 3u32) & 1u32);
                                }
                                let dot = fma(
                                    crate::uma_quant_kernels::u32_to_f32_magic(q3),
                                    af3,
                                    fma(
                                        crate::uma_quant_kernels::u32_to_f32_magic(q2),
                                        af2,
                                        fma(
                                            crate::uma_quant_kernels::u32_to_f32_magic(q1),
                                            af1,
                                            crate::uma_quant_kernels::u32_to_f32_magic(q0) * af0,
                                        ),
                                    ),
                                );
                                if r == 0usize {
                                    d0 += dot;
                                } else if r == 1usize {
                                    d1 += dot;
                                } else if r == 2usize {
                                    d2 += dot;
                                } else {
                                    d3 += dot;
                                }
                            }
                        }
                    }
                    let mut bias = 1.5f32 * sum_a;
                    if comptime!(is_u3) {
                        bias = 3.5f32 * sum_a;
                    }
                    acc0 = fma(s0, d0 - bias, acc0);
                    acc1 = fma(s1, d1 - bias, acc1);
                    acc2 = fma(s2, d2 - bias, acc2);
                    acc3 = fma(s3, d3 - bias, acc3);
                    b_idx += stride;
                }

                total0 = fma(w_tok, acc0, total0);
                total1 = fma(w_tok, acc1, total1);
                total2 = fma(w_tok, acc2, total2);
                total3 = fma(w_tok, acc3, total3);
            }
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let base = tok * h_u + row0;
        let sg = if comptime!(has_shared && has_shared_gate) {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[tok]))
        } else {
            f32::new(1.0f32)
        };
        let mut v0 = r0;
        if comptime!(has_shared) {
            v0 += shared_out[base] * sg;
        }
        out[base] = v0;
        if row0 + 1usize < h_u {
            let mut v1 = r1;
            if comptime!(has_shared) {
                v1 += shared_out[base + 1usize] * sg;
            }
            out[base + 1usize] = v1;
        }
        if row0 + 2usize < h_u {
            let mut v2 = r2;
            if comptime!(has_shared) {
                v2 += shared_out[base + 2usize] * sg;
            }
            out[base + 2usize] = v2;
        }
        if row0 + 3usize < h_u {
            let mut v3 = r3;
            if comptime!(has_shared) {
                v3 += shared_out[base + 3usize] * sg;
            }
            out[base + 3usize] = v3;
        }
    }
}

/// Split-K Stage-2 weighted MoE down-projection for `batch == 1` `U2_I8`/`U3_SLICED`.
/// Splits `0..k_used` across `CUBE_POS_Y` (`0..k_chunks`) and writes `[k_chunks, h]` into `partial`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_rowquad_splitk_kernel(
    down_b2: &[Vector<u32, Const<4>>],
    down_b1: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    top_w: &[f32],
    partial: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    k_chunks: u32,
    dn_b2_stride: u32,
    dn_b1_stride: u32,
    dn_sc_stride: u32,
    #[comptime] is_u3: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let chunk = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let d_ff_u = d_ff as usize;
    let k_u = k_used as usize;
    let kc_u = k_chunks as usize;
    let bpr = d_ff_u / 32usize;
    let row0 = rq * 4usize;

    let s_start = (k_u * chunk) / kc_u;
    let s_end = (k_u * (chunk + 1usize)) / kc_u;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        let mut s_idx = s_start;
        while s_idx < s_end {
            let slot = s_idx;
            let w_tok = top_w[slot];
            if w_tok != 0.0f32 {
                let exp = top_idx[slot] as usize;
                let db2_off = exp * (dn_b2_stride as usize);
                let db1_off = exp * (dn_b1_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let a_vec4_base = slot * (d_ff_u / 4usize);

                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;

                let mut b_idx = lane;
                while b_idx < bpr {
                    let sp = down_sc[dsc_off + rq * bpr + b_idx];
                    let s0 = unpack_ue5m3(sp);
                    let s1 = unpack_ue5m3(sp >> 8u32);
                    let s2 = unpack_ue5m3(sp >> 16u32);
                    let s3 = unpack_ue5m3(sp >> 24u32);

                    let mut b1_v = Vector::new(0u32);
                    if comptime!(is_u3) {
                        b1_v = down_b1[db1_off + rq * bpr + b_idx];
                    }

                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let mut sum_a = 0.0f32;

                    #[unroll]
                    for half in 0..2usize {
                        let b2_v = down_b2[db2_off + (rq * bpr + b_idx) * 2usize + half];
                        #[unroll]
                        for q in 0..4usize {
                            let av = act_rot[a_vec4_base + b_idx * 8usize + half * 4usize + q];
                            let af0 = av.extract(0usize);
                            let af1 = av.extract(1usize);
                            let af2 = av.extract(2usize);
                            let af3 = av.extract(3usize);
                            sum_a += af0 + af1 + af2 + af3;
                            let sh2 = (q * 8usize) as u32;
                            let sh1 = (half * 16usize + q * 4usize) as u32;

                            #[unroll]
                            for r in 0..4usize {
                                let w2 = moe_vec4_lane(b2_v, r) >> sh2;
                                let mut q0 = w2 & 3u32;
                                let mut q1 = (w2 >> 2u32) & 3u32;
                                let mut q2 = (w2 >> 4u32) & 3u32;
                                let mut q3 = (w2 >> 6u32) & 3u32;
                                if comptime!(is_u3) {
                                    let w1 = moe_vec4_lane(b1_v, r) >> sh1;
                                    q0 = (q0 << 1u32) | (w1 & 1u32);
                                    q1 = (q1 << 1u32) | ((w1 >> 1u32) & 1u32);
                                    q2 = (q2 << 1u32) | ((w1 >> 2u32) & 1u32);
                                    q3 = (q3 << 1u32) | ((w1 >> 3u32) & 1u32);
                                }
                                let dot = fma(
                                    crate::uma_quant_kernels::u32_to_f32_magic(q3),
                                    af3,
                                    fma(
                                        crate::uma_quant_kernels::u32_to_f32_magic(q2),
                                        af2,
                                        fma(
                                            crate::uma_quant_kernels::u32_to_f32_magic(q1),
                                            af1,
                                            crate::uma_quant_kernels::u32_to_f32_magic(q0) * af0,
                                        ),
                                    ),
                                );
                                if r == 0usize {
                                    d0 += dot;
                                } else if r == 1usize {
                                    d1 += dot;
                                } else if r == 2usize {
                                    d2 += dot;
                                } else {
                                    d3 += dot;
                                }
                            }
                        }
                    }
                    let mut bias = 1.5f32 * sum_a;
                    if comptime!(is_u3) {
                        bias = 3.5f32 * sum_a;
                    }
                    acc0 = fma(s0, d0 - bias, acc0);
                    acc1 = fma(s1, d1 - bias, acc1);
                    acc2 = fma(s2, d2 - bias, acc2);
                    acc3 = fma(s3, d3 - bias, acc3);
                    b_idx += stride;
                }

                total0 = fma(w_tok, acc0, total0);
                total1 = fma(w_tok, acc1, total1);
                total2 = fma(w_tok, acc2, total2);
                total3 = fma(w_tok, acc3, total3);
            }
            s_idx += 1usize;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let base = chunk * h_u + row0;
        partial[base] = r0;
        if row0 + 1usize < h_u {
            partial[base + 1usize] = r1;
        }
        if row0 + 2usize < h_u {
            partial[base + 2usize] = r2;
        }
        if row0 + 3usize < h_u {
            partial[base + 3usize] = r3;
        }
    }
}

/// Reduce `[k_chunks, h]` partial sums into `out[0..h]` with optional gated `shared_out`.
#[cube(launch_unchecked)]
pub(super) fn moe_stage2_splitk_reduce_kernel(
    partial: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    k_chunks: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let idx = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let h_u = h as usize;
    if idx < h_u {
        let kc_u = k_chunks as usize;
        let mut acc = 0.0f32;
        let mut c = 0usize;
        while c < kc_u {
            acc += partial[c * h_u + idx];
            c += 1usize;
        }
        if comptime!(has_shared) {
            let sg = if comptime!(has_shared_gate) {
                1.0f32 / (1.0f32 + f32::exp(-shared_gate[0usize]))
            } else {
                f32::new(1.0f32)
            };
            acc += shared_out[idx] * sg;
        }
        out[idx] = acc;
    }
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_act(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && gate_b1.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && up_b1.len.is_multiple_of(4),
        "moe_stage1_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let can_fuse = act_rot_scratch.is_some()
        && dev.has_fixed_plane_dim(32)
        && pdim == 32
        && dev.cube_dim_1d(256) >= 256
        && d_ff.is_multiple_of(32);
    let cube_dim = if can_fuse {
        256
    } else {
        dev.cube_dim_1d(256).max(pdim)
    };
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = if can_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
    };
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    let out_buf = if can_fuse {
        act_rot_scratch.expect("checked is_some")
    } else {
        act_scratch
    };
    unsafe {
        moe_stage1_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(cube_dim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            true,
            can_fuse,
            false,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !can_fuse
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) with fused `FWHT_32 + Q8_1_BlockSum` output.
/// Requires fixed Wave32 (`dev.has_fixed_plane_dim(32)`), `h % 32 == 0`, `d_ff % 32 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_act_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        true,
    );
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) with fused `FWHT_32 + Q8_1_BlockSum` output.
/// Requires fixed Wave32 (`dev.has_fixed_plane_dim(32)`), `h % 32 == 0`, `d_ff % 32 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_act_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_rq_q8_1_blocksum_inner(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    is_u3: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        dev.has_fixed_plane_dim(32)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && (!is_u3 || (gate_b1.len.is_multiple_of(4) && up_b1.len.is_multiple_of(4))),
        "moe_stage1_rq_q8_1_blocksum requires fixed Wave32, h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = if is_u3 { gu_sc_stride } else { 0 };
    let gu_b2_stride = gu_sc_stride * 2;
    let cubes_x = d_ff.div_ceil(32) as u32;
    unsafe {
        moe_stage1_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(256),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            is_u3,
            true,
            true,
        );
    }
    dev.record_launch();
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_u3_sliced_act(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
    );
}

/// Stage-2 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && down_b1.len.is_multiple_of(4),
        "moe_stage2_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_stride = dn_sc_stride;
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_stage2_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b1.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            dn_b1_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            false,
            true,
        );
    }
    dev.record_launch();
}

/// Auto-select Split-K chunks for `batch == 1` Row-Quad FP32 Stage-2 MoE on 40-CU Strix Halo.
#[inline]
pub fn moe_stage2_auto_splitk_chunks(batch: usize, h: usize, k_used: usize) -> usize {
    if batch != 1 || k_used < 8 {
        1
    } else if h <= 1024 {
        4
    } else if h <= 2048 {
        2
    } else {
        1
    }
}

/// Split-K Stage-2 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE weighted down-projection with
/// optional gated `shared_out`. Pass `k_chunks = 0` to auto-select from `(batch, h, k_used)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced_splitk(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
) {
    moe_stage2_rq_splitk_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        partial,
        out,
        batch,
        h,
        d_ff,
        k_used,
        k_chunks,
        true,
    );
}

/// Split-K Stage-2 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE weighted down-projection with
/// optional gated `shared_out`. Pass `k_chunks = 0` to auto-select from `(batch, h, k_used)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8_splitk(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
) {
    moe_stage2_rq_splitk_inner(
        dev,
        down_b2,
        down_b2,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        partial,
        out,
        batch,
        h,
        d_ff,
        k_used,
        k_chunks,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_rq_splitk_inner(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
    is_u3: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && (!is_u3 || down_b1.len.is_multiple_of(4)),
        "moe_stage2_rq_splitk requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_stride = if is_u3 { dn_sc_stride } else { 0 };
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let req_kc = if k_chunks == 0 {
        moe_stage2_auto_splitk_chunks(batch, h, k_used)
    } else {
        k_chunks.min(k_used).max(1)
    };
    if batch == 1 && req_kc > 1 && partial.len >= req_kc * h {
        unsafe {
            moe_stage2_rowquad_splitk_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, req_kc as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_b2.as_vec4_arg(),
                down_b1.as_vec4_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                partial.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                req_kc as u32,
                dn_b2_stride as u32,
                dn_b1_stride as u32,
                dn_sc_stride as u32,
                is_u3,
            );
            moe_stage2_splitk_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                partial.as_arg(),
                sh_buf.as_arg(),
                sh_gate_buf.as_arg(),
                out.as_arg(),
                h as u32,
                req_kc as u32,
                has_shared,
                has_shared_gate,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        moe_stage2_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b1.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            dn_b1_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            is_u3,
        );
    }
    dev.record_launch();
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_act(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4),
        "moe_stage1_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let can_fuse = act_rot_scratch.is_some()
        && dev.has_fixed_plane_dim(32)
        && pdim == 32
        && dev.cube_dim_1d(256) >= 256
        && d_ff.is_multiple_of(32);
    let cube_dim = if can_fuse {
        256
    } else {
        dev.cube_dim_1d(256).max(pdim)
    };
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = if can_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
    };
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b2_stride = gu_sc_stride * 2;
    let out_buf = if can_fuse {
        act_rot_scratch.expect("checked is_some")
    } else {
        act_scratch
    };
    unsafe {
        moe_stage1_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(cube_dim),
            gate_b2.as_vec4_arg(),
            gate_b2.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b2.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            0u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            false,
            can_fuse,
            false,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !can_fuse
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
    );
}

/// Stage-2 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4),
        "moe_stage2_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_stage2_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b2.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            0u32,
            dn_sc_stride as u32,
            has_shared,
            false,
            false,
        );
    }
    dev.record_launch();
}

/// Zero-drain GPU MoE forward for `U3_SLICED` (`3.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_u3_sliced_act(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u3_sliced(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Zero-drain GPU MoE forward for `U2_I8` (`2.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u2_i8(
        dev,
        down_b2,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Unclamped bucket-sorted GGML raw MoE prefill forward with optional fused shared-expert residual add.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        gate_raw,
        gate_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        0.0,
        0,
    );
}
