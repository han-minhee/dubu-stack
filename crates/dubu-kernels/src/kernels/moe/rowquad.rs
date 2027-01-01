use super::ggml_raw::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::unpack_ue5m3;
use dubu_core::core::DType;

use super::*;

mod dispatch_u2;
mod dispatch_u3;
pub use dispatch_u2::moe_forward_ggml_raw_grouped;
pub use dispatch_u2::moe_forward_u2_i8;
pub use dispatch_u2::moe_forward_u3_sliced;
pub use dispatch_u2::moe_stage1_u2_i8;
pub use dispatch_u2::moe_stage1_u2_i8_act;
pub use dispatch_u2::moe_stage2_u2_i8;
pub use dispatch_u3::moe_stage1_u2_i8_act_q8_1_blocksum;
pub use dispatch_u3::moe_stage1_u3_sliced;
pub use dispatch_u3::moe_stage1_u3_sliced_act;
pub use dispatch_u3::moe_stage1_u3_sliced_act_q8_1_blocksum;
pub use dispatch_u3::moe_stage2_auto_splitk_chunks;
pub use dispatch_u3::moe_stage2_u2_i8_splitk;
pub use dispatch_u3::moe_stage2_u3_sliced;
pub use dispatch_u3::moe_stage2_u3_sliced_splitk;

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
                            crate::kernels::quant::u32_to_f32_magic(uq3),
                            xf3,
                            fma(
                                crate::kernels::quant::u32_to_f32_magic(uq2),
                                xf2,
                                fma(
                                    crate::kernels::quant::u32_to_f32_magic(uq1),
                                    xf1,
                                    crate::kernels::quant::u32_to_f32_magic(uq0) * xf0,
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
                                crate::kernels::quant::u32_to_f32_magic(gq3),
                                xf3,
                                fma(
                                    crate::kernels::quant::u32_to_f32_magic(gq2),
                                    xf2,
                                    fma(
                                        crate::kernels::quant::u32_to_f32_magic(gq1),
                                        xf1,
                                        crate::kernels::quant::u32_to_f32_magic(gq0) * xf0,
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
                crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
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
                                    crate::kernels::quant::u32_to_f32_magic(q3),
                                    af3,
                                    fma(
                                        crate::kernels::quant::u32_to_f32_magic(q2),
                                        af2,
                                        fma(
                                            crate::kernels::quant::u32_to_f32_magic(q1),
                                            af1,
                                            crate::kernels::quant::u32_to_f32_magic(q0) * af0,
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
            f32::new(1.0)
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
                                    crate::kernels::quant::u32_to_f32_magic(q3),
                                    af3,
                                    fma(
                                        crate::kernels::quant::u32_to_f32_magic(q2),
                                        af2,
                                        fma(
                                            crate::kernels::quant::u32_to_f32_magic(q1),
                                            af1,
                                            crate::kernels::quant::u32_to_f32_magic(q0) * af0,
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
                f32::new(1.0)
            };
            acc += shared_out[idx] * sg;
        }
        out[idx] = acc;
    }
}
