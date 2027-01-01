use super::uprog24_wmma::*;

use super::*;
use crate::kernels::deltanet::shuffle_sum_16;
use crate::kernels::quant::{unpack_ue5m3, uprog24_dot4};

/// Fused Stage 1 for `U_PROG24` (4.25 bpw) MoE: 4 rows per subgroup with factored `7.5 * sum_x`.
mod tiled_vec2;
mod vec4;
mod w16_vec2;
pub(super) use tiled_vec2::moe_down_uprog24_tiled_vec2_kernel;
pub(super) use tiled_vec2::moe_gate_up_swiglu_uprog24_tiled_vec2_kernel;
pub(super) use vec4::moe_down_weighted_uprog24_vec4_kernel;
pub(super) use vec4::moe_gate_up_swiglu_uprog24_vec4_kernel;
pub(super) use w16_vec2::moe_gate_up_swiglu_uprog24_w16_vec2_kernel;

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let rq = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;
    if row0 >= dff_u {
        terminate!();
    }

    let exp_id = top_idx[t * ku + slot] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);
    let x_base = t * h_u;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    let mut b_idx = lane;
    while b_idx < bpr {
        let mut g_sp = 0u32;
        if comptime!(act_kind != 4u32) {
            g_sp = gate_sc[sc_base + rq * bpr + b_idx];
        }
        let u_sp = up_sc[sc_base + rq * bpr + b_idx];
        let gs0 = unpack_ue5m3(g_sp);
        let gs1 = unpack_ue5m3(g_sp >> 8u32);
        let gs2 = unpack_ue5m3(g_sp >> 16u32);
        let gs3 = unpack_ue5m3(g_sp >> 24u32);
        let us0 = unpack_ue5m3(u_sp);
        let us1 = unpack_ue5m3(u_sp >> 8u32);
        let us2 = unpack_ue5m3(u_sp >> 16u32);
        let us3 = unpack_ue5m3(u_sp >> 24u32);

        let mut dg0 = 0.0f32;
        let mut dg1 = 0.0f32;
        let mut dg2 = 0.0f32;
        let mut dg3 = 0.0f32;
        let mut du0 = 0.0f32;
        let mut du1 = 0.0f32;
        let mut du2 = 0.0f32;
        let mut du3 = 0.0f32;
        let mut sum_x = 0.0f32;

        #[unroll]
        for half in 0..2usize {
            let bp_off = b_idx * 2usize + half;
            let uh0 = up_hi[bp_base + r0_off + bp_off];
            let ul0 = up_lo[bp_base + r0_off + bp_off];
            let uh1 = up_hi[bp_base + r1_off + bp_off];
            let ul1 = up_lo[bp_base + r1_off + bp_off];
            let uh2 = up_hi[bp_base + r2_off + bp_off];
            let ul2 = up_lo[bp_base + r2_off + bp_off];
            let uh3 = up_hi[bp_base + r3_off + bp_off];
            let ul3 = up_lo[bp_base + r3_off + bp_off];

            let k_base = x_base + b_idx * 32usize + half * 16usize;
            if comptime!(act_kind != 4u32) {
                let gh0 = gate_hi[bp_base + r0_off + bp_off];
                let gl0 = gate_lo[bp_base + r0_off + bp_off];
                let gh1 = gate_hi[bp_base + r1_off + bp_off];
                let gl1 = gate_lo[bp_base + r1_off + bp_off];
                let gh2 = gate_hi[bp_base + r2_off + bp_off];
                let gl2 = gate_lo[bp_base + r2_off + bp_off];
                let gh3 = gate_hi[bp_base + r3_off + bp_off];
                let gl3 = gate_lo[bp_base + r3_off + bp_off];
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let xv = x_rot[k_base + i];
                    sum_x += xv;

                    dg0 +=
                        f32::cast_from((((gh0 >> sh) & 3u32) << 2u32) | ((gl0 >> sh) & 3u32)) * xv;
                    dg1 +=
                        f32::cast_from((((gh1 >> sh) & 3u32) << 2u32) | ((gl1 >> sh) & 3u32)) * xv;
                    dg2 +=
                        f32::cast_from((((gh2 >> sh) & 3u32) << 2u32) | ((gl2 >> sh) & 3u32)) * xv;
                    dg3 +=
                        f32::cast_from((((gh3 >> sh) & 3u32) << 2u32) | ((gl3 >> sh) & 3u32)) * xv;

                    du0 +=
                        f32::cast_from((((uh0 >> sh) & 3u32) << 2u32) | ((ul0 >> sh) & 3u32)) * xv;
                    du1 +=
                        f32::cast_from((((uh1 >> sh) & 3u32) << 2u32) | ((ul1 >> sh) & 3u32)) * xv;
                    du2 +=
                        f32::cast_from((((uh2 >> sh) & 3u32) << 2u32) | ((ul2 >> sh) & 3u32)) * xv;
                    du3 +=
                        f32::cast_from((((uh3 >> sh) & 3u32) << 2u32) | ((ul3 >> sh) & 3u32)) * xv;
                }
            } else {
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let xv = x_rot[k_base + i];
                    sum_x += xv;

                    du0 +=
                        f32::cast_from((((uh0 >> sh) & 3u32) << 2u32) | ((ul0 >> sh) & 3u32)) * xv;
                    du1 +=
                        f32::cast_from((((uh1 >> sh) & 3u32) << 2u32) | ((ul1 >> sh) & 3u32)) * xv;
                    du2 +=
                        f32::cast_from((((uh2 >> sh) & 3u32) << 2u32) | ((ul2 >> sh) & 3u32)) * xv;
                    du3 +=
                        f32::cast_from((((uh3 >> sh) & 3u32) << 2u32) | ((ul3 >> sh) & 3u32)) * xv;
                }
            }
        }
        let x_bias = 7.5f32 * sum_x;
        if comptime!(act_kind != 4u32) {
            g0 += gs0 * (dg0 - x_bias);
            g1 += gs1 * (dg1 - x_bias);
            g2 += gs2 * (dg2 - x_bias);
            g3 += gs3 * (dg3 - x_bias);
        }
        u0 += us0 * (du0 - x_bias);
        u1 += us1 * (du1 - x_bias);
        u2 += us2 * (du2 - x_bias);
        u3 += us3 * (du3 - x_bias);
        b_idx += stride;
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);
    if UNIT_POS_PLANE == 0u32 {
        let out_base = (t * ku + slot) * dff_u + row0;
        if row0 < dff_u {
            act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        }
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

/// Fused Stage 2 for `U_PROG24` (4.25 bpw) MoE: weighted `down` sum across active `k_used` experts.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_weighted_uprog24_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
) {
    let rq = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let row0 = rq * 4usize;
    if row0 >= h_u {
        terminate!();
    }

    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    let total_blocks = ku * bpr;
    let mut idx = lane;
    while idx < total_blocks {
        let slot = idx / bpr;
        let w_exp = top_w[t * ku + slot];
        if w_exp > 0.0f32 {
            let b_idx = idx - slot * bpr;
            let exp_id = top_idx[t * ku + slot] as usize;
            let bp_base = exp_id * (bp_exp_stride as usize);
            let sc_base = exp_id * (sc_exp_stride as usize);
            let a_base = (t * ku + slot) * dff_u;

            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let ws0 = w_exp * unpack_ue5m3(sp);
            let ws1 = w_exp * unpack_ue5m3(sp >> 8u32);
            let ws2 = w_exp * unpack_ue5m3(sp >> 16u32);
            let ws3 = w_exp * unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let bp_off = b_idx * 2usize + half;
                let h0 = down_hi[bp_base + r0_off + bp_off];
                let l0 = down_lo[bp_base + r0_off + bp_off];
                let h1 = down_hi[bp_base + r1_off + bp_off];
                let l1 = down_lo[bp_base + r1_off + bp_off];
                let h2 = down_hi[bp_base + r2_off + bp_off];
                let l2 = down_lo[bp_base + r2_off + bp_off];
                let h3 = down_hi[bp_base + r3_off + bp_off];
                let l3 = down_lo[bp_base + r3_off + bp_off];

                let k_base = a_base + b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let xv = act_rot[k_base + i];
                    sum_x += xv;
                    d0 += f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32)) * xv;
                    d1 += f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32)) * xv;
                    d2 += f32::cast_from((((h2 >> sh) & 3u32) << 2u32) | ((l2 >> sh) & 3u32)) * xv;
                    d3 += f32::cast_from((((h3 >> sh) & 3u32) << 2u32) | ((l3 >> sh) & 3u32)) * xv;
                }
            }
            let x_bias = 7.5f32 * sum_x;
            total0 += ws0 * (d0 - x_bias);
            total1 += ws1 * (d1 - x_bias);
            total2 += ws2 * (d2 - x_bias);
            total3 += ws3 * (d3 - x_bias);
        }
        idx += stride;
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 {
        let out_off = t * h_u + row0;
        if row0 < h_u {
            out[out_off] = if has_shared {
                r0 + shared_out[out_off]
            } else {
                r0
            };
        }
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize]
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize]
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize]
            } else {
                r3
            };
        }
    }
}

#[cube]
pub(super) fn uprog24_draft_dot4(hh: u32, xf0: f32, xf1: f32, xf2: f32, xf3: f32, acc: f32) -> f32 {
    fma(
        f32::cast_from((hh >> 6u32) & 3u32),
        xf3,
        fma(
            f32::cast_from((hh >> 4u32) & 3u32),
            xf2,
            fma(
                f32::cast_from((hh >> 2u32) & 3u32),
                xf1,
                fma(f32::cast_from(hh & 3u32), xf0, acc),
            ),
        ),
    )
}
