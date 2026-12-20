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
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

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
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use super::*;
use crate::deltanet::shuffle_sum_16;
use crate::uma_quant_kernels::{unpack_ue5m3, uprog24_dot4};

/// Fused Stage 1 for `U_PROG24` (4.25 bpw) MoE: 4 rows per subgroup with factored `7.5 * sum_x`.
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

/// Token-grouped (`M <= 16` per expert tile) non-WMMA Stage 1 for `U_PROG24` MoE (`CubeDim = 128`, 8 Wave16s x 2 rows).
/// Reuses `gate_hi/lo/sc` and `up_hi/lo/sc` `vec2` loads across up to 4 active tokens per inner pass.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_tiled_vec2_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_h = h_u / 4usize;

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
    if row0 >= dff_u {
        terminate!();
    }
    let row1 = row0 + 1usize;
    let has_r1 = row1 < dff_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let sl0 = tile_meta[tm + 3usize + t_off * 2usize] as usize;
        let has1 = t_off + 1usize < cnt;
        let has2 = t_off + 2usize < cnt;
        let has3 = t_off + 3usize < cnt;
        let tok1 = if has1 {
            tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl1 = if has1 {
            tile_meta[tm + 3usize + (t_off + 1usize) * 2usize] as usize
        } else {
            sl0
        };
        let tok2 = if has2 {
            tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl2 = if has2 {
            tile_meta[tm + 3usize + (t_off + 2usize) * 2usize] as usize
        } else {
            sl0
        };
        let tok3 = if has3 {
            tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl3 = if has3 {
            tile_meta[tm + 3usize + (t_off + 3usize) * 2usize] as usize
        } else {
            sl0
        };

        let xb0_base = tok0 * vec4_h;
        let xb1_base = tok1 * vec4_h;
        let xb2_base = tok2 * vec4_h;
        let xb3_base = tok3 * vec4_h;

        let mut g0_0 = 0.0f32;
        let mut g0_1 = 0.0f32;
        let mut g0_2 = 0.0f32;
        let mut g0_3 = 0.0f32;
        let mut g1_0 = 0.0f32;
        let mut g1_1 = 0.0f32;
        let mut g1_2 = 0.0f32;
        let mut g1_3 = 0.0f32;

        let mut u0_0 = 0.0f32;
        let mut u0_1 = 0.0f32;
        let mut u0_2 = 0.0f32;
        let mut u0_3 = 0.0f32;
        let mut u1_0 = 0.0f32;
        let mut u1_1 = 0.0f32;
        let mut u1_2 = 0.0f32;
        let mut u1_3 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp >> sc_sh0);
            let gs1 = unpack_ue5m3(g_sp >> sc_sh1);
            let us0 = unpack_ue5m3(u_sp >> sc_sh0);
            let us1 = unpack_ue5m3(u_sp >> sc_sh1);

            let ghv0 = gate_hi[bp_base + r0_off + b_idx];
            let glv0 = gate_lo[bp_base + r0_off + b_idx];
            let ghv1 = gate_hi[bp_base + r1_off + b_idx];
            let glv1 = gate_lo[bp_base + r1_off + b_idx];
            let uhv0 = up_hi[bp_base + r0_off + b_idx];
            let ulv0 = up_lo[bp_base + r0_off + b_idx];
            let uhv1 = up_hi[bp_base + r1_off + b_idx];
            let ulv1 = up_lo[bp_base + r1_off + b_idx];

            let mut dg0_0 = 0.0f32;
            let mut dg0_1 = 0.0f32;
            let mut dg0_2 = 0.0f32;
            let mut dg0_3 = 0.0f32;
            let mut dg1_0 = 0.0f32;
            let mut dg1_1 = 0.0f32;
            let mut dg1_2 = 0.0f32;
            let mut dg1_3 = 0.0f32;

            let mut du0_0 = 0.0f32;
            let mut du0_1 = 0.0f32;
            let mut du0_2 = 0.0f32;
            let mut du0_3 = 0.0f32;
            let mut du1_0 = 0.0f32;
            let mut du1_1 = 0.0f32;
            let mut du1_2 = 0.0f32;
            let mut du1_3 = 0.0f32;

            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh0 = ghv0.extract(half);
                let gl0 = glv0.extract(half);
                let gh1 = ghv1.extract(half);
                let gl1 = glv1.extract(half);
                let uh0 = uhv0.extract(half);
                let ul0 = ulv0.extract(half);
                let uh1 = uhv1.extract(half);
                let ul1 = ulv1.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    let ghh0 = gh0 >> sh8;
                    let gll0 = gl0 >> sh8;
                    let ghh1 = gh1 >> sh8;
                    let gll1 = gl1 >> sh8;
                    let uhh0 = uh0 >> sh8;
                    let ull0 = ul0 >> sh8;
                    let uhh1 = uh1 >> sh8;
                    let ull1 = ul1 >> sh8;

                    let xv0 = x_rot[xb0_base + xb + k4];
                    let x00 = xv0.extract(0usize);
                    let x01 = xv0.extract(1usize);
                    let x02 = xv0.extract(2usize);
                    let x03 = xv0.extract(3usize);
                    sx0 += x00 + x01 + x02 + x03;
                    dg0_0 = uprog24_dot4(ghh0, gll0, x00, x01, x02, x03, dg0_0);
                    dg1_0 = uprog24_dot4(ghh1, gll1, x00, x01, x02, x03, dg1_0);
                    du0_0 = uprog24_dot4(uhh0, ull0, x00, x01, x02, x03, du0_0);
                    du1_0 = uprog24_dot4(uhh1, ull1, x00, x01, x02, x03, du1_0);

                    if has1 {
                        let xv1 = x_rot[xb1_base + xb + k4];
                        let x10 = xv1.extract(0usize);
                        let x11 = xv1.extract(1usize);
                        let x12 = xv1.extract(2usize);
                        let x13 = xv1.extract(3usize);
                        sx1 += x10 + x11 + x12 + x13;
                        dg0_1 = uprog24_dot4(ghh0, gll0, x10, x11, x12, x13, dg0_1);
                        dg1_1 = uprog24_dot4(ghh1, gll1, x10, x11, x12, x13, dg1_1);
                        du0_1 = uprog24_dot4(uhh0, ull0, x10, x11, x12, x13, du0_1);
                        du1_1 = uprog24_dot4(uhh1, ull1, x10, x11, x12, x13, du1_1);
                    }
                    if has2 {
                        let xv2 = x_rot[xb2_base + xb + k4];
                        let x20 = xv2.extract(0usize);
                        let x21 = xv2.extract(1usize);
                        let x22 = xv2.extract(2usize);
                        let x23 = xv2.extract(3usize);
                        sx2 += x20 + x21 + x22 + x23;
                        dg0_2 = uprog24_dot4(ghh0, gll0, x20, x21, x22, x23, dg0_2);
                        dg1_2 = uprog24_dot4(ghh1, gll1, x20, x21, x22, x23, dg1_2);
                        du0_2 = uprog24_dot4(uhh0, ull0, x20, x21, x22, x23, du0_2);
                        du1_2 = uprog24_dot4(uhh1, ull1, x20, x21, x22, x23, du1_2);
                    }
                    if has3 {
                        let xv3 = x_rot[xb3_base + xb + k4];
                        let x30 = xv3.extract(0usize);
                        let x31 = xv3.extract(1usize);
                        let x32 = xv3.extract(2usize);
                        let x33 = xv3.extract(3usize);
                        sx3 += x30 + x31 + x32 + x33;
                        dg0_3 = uprog24_dot4(ghh0, gll0, x30, x31, x32, x33, dg0_3);
                        dg1_3 = uprog24_dot4(ghh1, gll1, x30, x31, x32, x33, dg1_3);
                        du0_3 = uprog24_dot4(uhh0, ull0, x30, x31, x32, x33, du0_3);
                        du1_3 = uprog24_dot4(uhh1, ull1, x30, x31, x32, x33, du1_3);
                    }
                }
            }

            let bx0 = 7.5f32 * sx0;
            g0_0 = fma(gs0, dg0_0 - bx0, g0_0);
            g1_0 = fma(gs1, dg1_0 - bx0, g1_0);
            u0_0 = fma(us0, du0_0 - bx0, u0_0);
            u1_0 = fma(us1, du1_0 - bx0, u1_0);
            if has1 {
                let bx1 = 7.5f32 * sx1;
                g0_1 = fma(gs0, dg0_1 - bx1, g0_1);
                g1_1 = fma(gs1, dg1_1 - bx1, g1_1);
                u0_1 = fma(us0, du0_1 - bx1, u0_1);
                u1_1 = fma(us1, du1_1 - bx1, u1_1);
            }
            if has2 {
                let bx2 = 7.5f32 * sx2;
                g0_2 = fma(gs0, dg0_2 - bx2, g0_2);
                g1_2 = fma(gs1, dg1_2 - bx2, g1_2);
                u0_2 = fma(us0, du0_2 - bx2, u0_2);
                u1_2 = fma(us1, du1_2 - bx2, u1_2);
            }
            if has3 {
                let bx3 = 7.5f32 * sx3;
                g0_3 = fma(gs0, dg0_3 - bx3, g0_3);
                g1_3 = fma(gs1, dg1_3 - bx3, g1_3);
                u0_3 = fma(us0, du0_3 - bx3, u0_3);
                u1_3 = fma(us1, du1_3 - bx3, u1_3);
            }

            b_idx += 16usize;
        }

        let sg0_0 = shuffle_sum_16(g0_0);
        let su0_0 = shuffle_sum_16(u0_0);
        let sg1_0 = shuffle_sum_16(g1_0);
        let su1_0 = shuffle_sum_16(u1_0);
        if lane == 0usize {
            let b = (tok0 * ku + sl0) * dff_u + row0;
            act_out[b] = moe_act_val(sg0_0, su0_0, alpha, limit, act_kind);
            if has_r1 {
                act_out[b + 1usize] = moe_act_val(sg1_0, su1_0, alpha, limit, act_kind);
            }
        }
        if has1 {
            let sg0_1 = shuffle_sum_16(g0_1);
            let su0_1 = shuffle_sum_16(u0_1);
            let sg1_1 = shuffle_sum_16(g1_1);
            let su1_1 = shuffle_sum_16(u1_1);
            if lane == 0usize {
                let b = (tok1 * ku + sl1) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_1, su0_1, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_1, su1_1, alpha, limit, act_kind);
                }
            }
        }
        if has2 {
            let sg0_2 = shuffle_sum_16(g0_2);
            let su0_2 = shuffle_sum_16(u0_2);
            let sg1_2 = shuffle_sum_16(g1_2);
            let su1_2 = shuffle_sum_16(u1_2);
            if lane == 0usize {
                let b = (tok2 * ku + sl2) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_2, su0_2, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_2, su1_2, alpha, limit, act_kind);
                }
            }
        }
        if has3 {
            let sg0_3 = shuffle_sum_16(g0_3);
            let su0_3 = shuffle_sum_16(u0_3);
            let sg1_3 = shuffle_sum_16(g1_3);
            let su1_3 = shuffle_sum_16(u1_3);
            if lane == 0usize {
                let b = (tok3 * ku + sl3) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_3, su0_3, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_3, su1_3, alpha, limit, act_kind);
                }
            }
        }
        t_off += 4usize;
    }
}

/// Token-grouped (`M <= 16` per expert tile) non-WMMA Stage 2 for `U_PROG24` MoE (`CubeDim = 128`, 8 Wave16s x 2 rows).
/// Reuses `down_hi/lo/sc` `vec2` loads across up to 4 active tokens per inner pass, writing unweighted `slot_out`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_uprog24_tiled_vec2_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_dff = dff_u / 4usize;

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
    if row0 >= h_u {
        terminate!();
    }
    let row1 = row0 + 1usize;
    let has_r1 = row1 < h_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let sl0 = tile_meta[tm + 3usize + t_off * 2usize] as usize;
        let has1 = t_off + 1usize < cnt;
        let has2 = t_off + 2usize < cnt;
        let has3 = t_off + 3usize < cnt;
        let slot0_idx = tok0 * ku + sl0;
        let slot1_idx = if has1 {
            (tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 1usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot2_idx = if has2 {
            (tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 2usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot3_idx = if has3 {
            (tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 3usize) * 2usize] as usize)
        } else {
            slot0_idx
        };

        let ab0_base = slot0_idx * vec4_dff;
        let ab1_base = slot1_idx * vec4_dff;
        let ab2_base = slot2_idx * vec4_dff;
        let ab3_base = slot3_idx * vec4_dff;

        let mut a0_0 = 0.0f32;
        let mut a0_1 = 0.0f32;
        let mut a0_2 = 0.0f32;
        let mut a0_3 = 0.0f32;
        let mut a1_0 = 0.0f32;
        let mut a1_1 = 0.0f32;
        let mut a1_2 = 0.0f32;
        let mut a1_3 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sc_sh0);
            let s1 = unpack_ue5m3(sp >> sc_sh1);

            let hv0 = down_hi[bp_base + r0_off + b_idx];
            let lv0 = down_lo[bp_base + r0_off + b_idx];
            let hv1 = down_hi[bp_base + r1_off + b_idx];
            let lv1 = down_lo[bp_base + r1_off + b_idx];

            let mut d0_0 = 0.0f32;
            let mut d0_1 = 0.0f32;
            let mut d0_2 = 0.0f32;
            let mut d0_3 = 0.0f32;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;
            let mut d1_2 = 0.0f32;
            let mut d1_3 = 0.0f32;

            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let ab = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    let hh0 = h0 >> sh8;
                    let ll0 = l0 >> sh8;
                    let hh1 = h1 >> sh8;
                    let ll1 = l1 >> sh8;

                    let av0 = act_rot[ab0_base + ab + k4];
                    let a00 = av0.extract(0usize);
                    let a01 = av0.extract(1usize);
                    let a02 = av0.extract(2usize);
                    let a03 = av0.extract(3usize);
                    sx0 += a00 + a01 + a02 + a03;
                    d0_0 = uprog24_dot4(hh0, ll0, a00, a01, a02, a03, d0_0);
                    d1_0 = uprog24_dot4(hh1, ll1, a00, a01, a02, a03, d1_0);

                    if has1 {
                        let av1 = act_rot[ab1_base + ab + k4];
                        let a10 = av1.extract(0usize);
                        let a11 = av1.extract(1usize);
                        let a12 = av1.extract(2usize);
                        let a13 = av1.extract(3usize);
                        sx1 += a10 + a11 + a12 + a13;
                        d0_1 = uprog24_dot4(hh0, ll0, a10, a11, a12, a13, d0_1);
                        d1_1 = uprog24_dot4(hh1, ll1, a10, a11, a12, a13, d1_1);
                    }
                    if has2 {
                        let av2 = act_rot[ab2_base + ab + k4];
                        let a20 = av2.extract(0usize);
                        let a21 = av2.extract(1usize);
                        let a22 = av2.extract(2usize);
                        let a23 = av2.extract(3usize);
                        sx2 += a20 + a21 + a22 + a23;
                        d0_2 = uprog24_dot4(hh0, ll0, a20, a21, a22, a23, d0_2);
                        d1_2 = uprog24_dot4(hh1, ll1, a20, a21, a22, a23, d1_2);
                    }
                    if has3 {
                        let av3 = act_rot[ab3_base + ab + k4];
                        let a30 = av3.extract(0usize);
                        let a31 = av3.extract(1usize);
                        let a32 = av3.extract(2usize);
                        let a33 = av3.extract(3usize);
                        sx3 += a30 + a31 + a32 + a33;
                        d0_3 = uprog24_dot4(hh0, ll0, a30, a31, a32, a33, d0_3);
                        d1_3 = uprog24_dot4(hh1, ll1, a30, a31, a32, a33, d1_3);
                    }
                }
            }

            a0_0 = fma(s0, d0_0 - 7.5f32 * sx0, a0_0);
            a1_0 = fma(s1, d1_0 - 7.5f32 * sx0, a1_0);
            if has1 {
                let bx1 = 7.5f32 * sx1;
                a0_1 = fma(s0, d0_1 - bx1, a0_1);
                a1_1 = fma(s1, d1_1 - bx1, a1_1);
            }
            if has2 {
                let bx2 = 7.5f32 * sx2;
                a0_2 = fma(s0, d0_2 - bx2, a0_2);
                a1_2 = fma(s1, d1_2 - bx2, a1_2);
            }
            if has3 {
                let bx3 = 7.5f32 * sx3;
                a0_3 = fma(s0, d0_3 - bx3, a0_3);
                a1_3 = fma(s1, d1_3 - bx3, a1_3);
            }

            b_idx += 16usize;
        }

        let r0_0 = shuffle_sum_16(a0_0);
        let r1_0 = shuffle_sum_16(a1_0);
        if lane == 0usize {
            slot_out[slot0_idx * h_u + row0] = r0_0;
            if has_r1 {
                slot_out[slot0_idx * h_u + row1] = r1_0;
            }
        }
        if has1 {
            let r0_1 = shuffle_sum_16(a0_1);
            let r1_1 = shuffle_sum_16(a1_1);
            if lane == 0usize {
                slot_out[slot1_idx * h_u + row0] = r0_1;
                if has_r1 {
                    slot_out[slot1_idx * h_u + row1] = r1_1;
                }
            }
        }
        if has2 {
            let r0_2 = shuffle_sum_16(a0_2);
            let r1_2 = shuffle_sum_16(a1_2);
            if lane == 0usize {
                slot_out[slot2_idx * h_u + row0] = r0_2;
                if has_r1 {
                    slot_out[slot2_idx * h_u + row1] = r1_2;
                }
            }
        }
        if has3 {
            let r0_3 = shuffle_sum_16(a0_3);
            let r1_3 = shuffle_sum_16(a1_3);
            if lane == 0usize {
                slot_out[slot3_idx * h_u + row0] = r0_3;
                if has_r1 {
                    slot_out[slot3_idx * h_u + row1] = r1_3;
                }
            }
        }
        t_off += 4usize;
    }
}

/// Subgroup-invariant Wave16 (`CubeDim::new_1d(128)`, 8 Wave16s = 32 rows/WG) Stage 1 for `U_PROG24` MoE
/// with coalesced `vec2` loads, branchless `u4_to_f32_magic` FMA, and 1-barrier fused block-32 FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_w16_vec2_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] draft_hi_only: bool,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let rq = (CUBE_POS_X as usize) * 8usize + wave;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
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

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_vec_base = t * (h_u / 4usize);

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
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
                let xb = x_vec_base + b_idx * 8usize + half * 4usize;
                let xv0 = x_rot[xb];
                let xv1 = x_rot[xb + 1usize];
                let xv2 = x_rot[xb + 2usize];
                let xv3 = x_rot[xb + 3usize];
                sum_x += xv0.extract(0usize)
                    + xv0.extract(1usize)
                    + xv0.extract(2usize)
                    + xv0.extract(3usize)
                    + xv1.extract(0usize)
                    + xv1.extract(1usize)
                    + xv1.extract(2usize)
                    + xv1.extract(3usize)
                    + xv2.extract(0usize)
                    + xv2.extract(1usize)
                    + xv2.extract(2usize)
                    + xv2.extract(3usize)
                    + xv3.extract(0usize)
                    + xv3.extract(1usize)
                    + xv3.extract(2usize)
                    + xv3.extract(3usize);

                let gh0 = gate_hi[bp_base + r0_off + b_idx].extract(half);
                let gl0 = gate_lo[bp_base + r0_off + b_idx].extract(half);
                let gh1 = gate_hi[bp_base + r1_off + b_idx].extract(half);
                let gl1 = gate_lo[bp_base + r1_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        dg0 = uprog24_draft_dot4(gh0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_draft_dot4(gh1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                    } else {
                        dg0 = uprog24_dot4(gh0 >> sh8, gl0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_dot4(gh1 >> sh8, gl1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                    }
                }

                let gh2 = gate_hi[bp_base + r2_off + b_idx].extract(half);
                let gl2 = gate_lo[bp_base + r2_off + b_idx].extract(half);
                let gh3 = gate_hi[bp_base + r3_off + b_idx].extract(half);
                let gl3 = gate_lo[bp_base + r3_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        dg2 = uprog24_draft_dot4(gh2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_draft_dot4(gh3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                    } else {
                        dg2 = uprog24_dot4(gh2 >> sh8, gl2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_dot4(gh3 >> sh8, gl3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                    }
                }

                let uh0 = up_hi[bp_base + r0_off + b_idx].extract(half);
                let ul0 = up_lo[bp_base + r0_off + b_idx].extract(half);
                let uh1 = up_hi[bp_base + r1_off + b_idx].extract(half);
                let ul1 = up_lo[bp_base + r1_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        du0 = uprog24_draft_dot4(uh0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_draft_dot4(uh1 >> sh8, xf0, xf1, xf2, xf3, du1);
                    } else {
                        du0 = uprog24_dot4(uh0 >> sh8, ul0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_dot4(uh1 >> sh8, ul1 >> sh8, xf0, xf1, xf2, xf3, du1);
                    }
                }

                let uh2 = up_hi[bp_base + r2_off + b_idx].extract(half);
                let ul2 = up_lo[bp_base + r2_off + b_idx].extract(half);
                let uh3 = up_hi[bp_base + r3_off + b_idx].extract(half);
                let ul3 = up_lo[bp_base + r3_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        du2 = uprog24_draft_dot4(uh2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_draft_dot4(uh3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    } else {
                        du2 = uprog24_dot4(uh2 >> sh8, ul2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_dot4(uh3 >> sh8, ul3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    }
                }
            }
            if comptime!(draft_hi_only) {
                let x_bias = 6.0f32 * sum_x;
                g0 = fma(gs0, 4.0f32 * dg0 - x_bias, g0);
                g1 = fma(gs1, 4.0f32 * dg1 - x_bias, g1);
                g2 = fma(gs2, 4.0f32 * dg2 - x_bias, g2);
                g3 = fma(gs3, 4.0f32 * dg3 - x_bias, g3);
                u0 = fma(us0, 4.0f32 * du0 - x_bias, u0);
                u1 = fma(us1, 4.0f32 * du1 - x_bias, u1);
                u2 = fma(us2, 4.0f32 * du2 - x_bias, u2);
                u3 = fma(us3, 4.0f32 * du3 - x_bias, u3);
            } else {
                let x_bias = 7.5f32 * sum_x;
                g0 = fma(gs0, dg0 - x_bias, g0);
                g1 = fma(gs1, dg1 - x_bias, g1);
                g2 = fma(gs2, dg2 - x_bias, g2);
                g3 = fma(gs3, dg3 - x_bias, g3);
                u0 = fma(us0, du0 - x_bias, u0);
                u1 = fma(us1, du1 - x_bias, u1);
                u2 = fma(us2, du2 - x_bias, u2);
                u3 = fma(us3, du3 - x_bias, u3);
            }
            b_idx += 16usize;
        }
    }

    let sg0 = shuffle_sum_16(g0);
    let sg1 = shuffle_sum_16(g1);
    let sg2 = shuffle_sum_16(g2);
    let sg3 = shuffle_sum_16(g3);
    let su0 = shuffle_sum_16(u0);
    let su1 = shuffle_sum_16(u1);
    let su2 = shuffle_sum_16(u2);
    let su3 = shuffle_sum_16(u3);
    if comptime!(fuse_fwht) {
        if lane == 0usize {
            let f_base = wave * 4usize;
            sh_fwht[f_base] = if row0 < dff_u {
                moe_act_val(sg0, su0, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
                moe_act_val(sg1, su1, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
                moe_act_val(sg2, su2, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
                moe_act_val(sg3, su3, alpha, limit, act_kind)
            } else {
                0.0f32
            };
        }
        sync_cube();
        if tid < 32usize {
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((tid & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((tid & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((tid & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((tid & 8usize) != 0usize, p8 - v, v + p8);
            sh_fwht[tid] = v;
        }
        sync_cube();
        if tid < 32usize {
            let v_self = sh_fwht[tid];
            let v_peer = sh_fwht[tid ^ 16usize];
            let res = select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer)
                * 0.176_776_7_f32;
            let out_c = (CUBE_POS_X as usize) * 32usize + tid;
            if out_c < dff_u {
                act_out[(t * ku + slot) * dff_u + out_c] = res;
            }
        }
    } else if lane == 0usize && row0 < dff_u {
        let out_base = (t * ku + slot) * dff_u + row0;
        act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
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

/// Multi-plane vectorized Stage 1 for `U_PROG24` MoE with coalesced 64-bit `vec2` weight loads,
/// 128-bit `vec4` `x_rot` loads, and branchless `u4_to_f32_magic` + `fma`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_vec4_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] draft_hi_only: bool,
    #[comptime] fuse_fwht: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_in_cube = PLANE_POS as usize;
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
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

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_vec_base = t * (h_u / 4usize);

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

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

            let uhv0 = up_hi[bp_base + r0_off + b_idx];
            let uhv1 = up_hi[bp_base + r1_off + b_idx];
            let uhv2 = up_hi[bp_base + r2_off + b_idx];
            let uhv3 = up_hi[bp_base + r3_off + b_idx];
            let ulv0 = up_lo[bp_base + r0_off + b_idx];
            let ulv1 = up_lo[bp_base + r1_off + b_idx];
            let ulv2 = up_lo[bp_base + r2_off + b_idx];
            let ulv3 = up_lo[bp_base + r3_off + b_idx];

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
                let uh0 = uhv0.extract(half);
                let uh1 = uhv1.extract(half);
                let uh2 = uhv2.extract(half);
                let uh3 = uhv3.extract(half);
                let ul0 = ulv0.extract(half);
                let ul1 = ulv1.extract(half);
                let ul2 = ulv2.extract(half);
                let ul3 = ulv3.extract(half);

                let xb = x_vec_base + b_idx * 8usize + half * 4usize;

                if comptime!(act_kind != 4u32) {
                    let gh0 = gate_hi[bp_base + r0_off + b_idx].extract(half);
                    let gh1 = gate_hi[bp_base + r1_off + b_idx].extract(half);
                    let gh2 = gate_hi[bp_base + r2_off + b_idx].extract(half);
                    let gh3 = gate_hi[bp_base + r3_off + b_idx].extract(half);
                    let gl0 = gate_lo[bp_base + r0_off + b_idx].extract(half);
                    let gl1 = gate_lo[bp_base + r1_off + b_idx].extract(half);
                    let gl2 = gate_lo[bp_base + r2_off + b_idx].extract(half);
                    let gl3 = gate_lo[bp_base + r3_off + b_idx].extract(half);

                    #[unroll]
                    for k4 in 0..4usize {
                        let xv = x_rot[xb + k4];
                        let xf0 = xv.extract(0usize);
                        let xf1 = xv.extract(1usize);
                        let xf2 = xv.extract(2usize);
                        let xf3 = xv.extract(3usize);
                        sum_x += xf0 + xf1 + xf2 + xf3;
                        let sh8 = (k4 * 8usize) as u32;

                        if comptime!(draft_hi_only) {
                            dg0 = uprog24_draft_dot4(gh0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                            dg1 = uprog24_draft_dot4(gh1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                            dg2 = uprog24_draft_dot4(gh2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                            dg3 = uprog24_draft_dot4(gh3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                            du0 = uprog24_draft_dot4(uh0 >> sh8, xf0, xf1, xf2, xf3, du0);
                            du1 = uprog24_draft_dot4(uh1 >> sh8, xf0, xf1, xf2, xf3, du1);
                            du2 = uprog24_draft_dot4(uh2 >> sh8, xf0, xf1, xf2, xf3, du2);
                            du3 = uprog24_draft_dot4(uh3 >> sh8, xf0, xf1, xf2, xf3, du3);
                        } else {
                            dg0 = uprog24_dot4(gh0 >> sh8, gl0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                            dg1 = uprog24_dot4(gh1 >> sh8, gl1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                            dg2 = uprog24_dot4(gh2 >> sh8, gl2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                            dg3 = uprog24_dot4(gh3 >> sh8, gl3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                            du0 = uprog24_dot4(uh0 >> sh8, ul0 >> sh8, xf0, xf1, xf2, xf3, du0);
                            du1 = uprog24_dot4(uh1 >> sh8, ul1 >> sh8, xf0, xf1, xf2, xf3, du1);
                            du2 = uprog24_dot4(uh2 >> sh8, ul2 >> sh8, xf0, xf1, xf2, xf3, du2);
                            du3 = uprog24_dot4(uh3 >> sh8, ul3 >> sh8, xf0, xf1, xf2, xf3, du3);
                        }
                    }
                } else {
                    #[unroll]
                    for k4 in 0..4usize {
                        let xv = x_rot[xb + k4];
                        let xf0 = xv.extract(0usize);
                        let xf1 = xv.extract(1usize);
                        let xf2 = xv.extract(2usize);
                        let xf3 = xv.extract(3usize);
                        sum_x += xf0 + xf1 + xf2 + xf3;
                        let sh8 = (k4 * 8usize) as u32;

                        if comptime!(draft_hi_only) {
                            du0 = uprog24_draft_dot4(uh0 >> sh8, xf0, xf1, xf2, xf3, du0);
                            du1 = uprog24_draft_dot4(uh1 >> sh8, xf0, xf1, xf2, xf3, du1);
                            du2 = uprog24_draft_dot4(uh2 >> sh8, xf0, xf1, xf2, xf3, du2);
                            du3 = uprog24_draft_dot4(uh3 >> sh8, xf0, xf1, xf2, xf3, du3);
                        } else {
                            du0 = uprog24_dot4(uh0 >> sh8, ul0 >> sh8, xf0, xf1, xf2, xf3, du0);
                            du1 = uprog24_dot4(uh1 >> sh8, ul1 >> sh8, xf0, xf1, xf2, xf3, du1);
                            du2 = uprog24_dot4(uh2 >> sh8, ul2 >> sh8, xf0, xf1, xf2, xf3, du2);
                            du3 = uprog24_dot4(uh3 >> sh8, ul3 >> sh8, xf0, xf1, xf2, xf3, du3);
                        }
                    }
                }
            }
            if comptime!(draft_hi_only) {
                let x_bias = 6.0f32 * sum_x;
                if comptime!(act_kind != 4u32) {
                    g0 = fma(gs0, 4.0f32 * dg0 - x_bias, g0);
                    g1 = fma(gs1, 4.0f32 * dg1 - x_bias, g1);
                    g2 = fma(gs2, 4.0f32 * dg2 - x_bias, g2);
                    g3 = fma(gs3, 4.0f32 * dg3 - x_bias, g3);
                }
                u0 = fma(us0, 4.0f32 * du0 - x_bias, u0);
                u1 = fma(us1, 4.0f32 * du1 - x_bias, u1);
                u2 = fma(us2, 4.0f32 * du2 - x_bias, u2);
                u3 = fma(us3, 4.0f32 * du3 - x_bias, u3);
            } else {
                let x_bias = 7.5f32 * sum_x;
                if comptime!(act_kind != 4u32) {
                    g0 = fma(gs0, dg0 - x_bias, g0);
                    g1 = fma(gs1, dg1 - x_bias, g1);
                    g2 = fma(gs2, dg2 - x_bias, g2);
                    g3 = fma(gs3, dg3 - x_bias, g3);
                }
                u0 = fma(us0, du0 - x_bias, u0);
                u1 = fma(us1, du1 - x_bias, u1);
                u2 = fma(us2, du2 - x_bias, u2);
                u3 = fma(us3, du3 - x_bias, u3);
            }
            b_idx += stride;
        }
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);
    if comptime!(fuse_fwht) {
        if UNIT_POS_PLANE == 0u32 {
            let f_base = plane_in_cube * 4usize;
            sh_fwht[f_base] = if row0 < dff_u {
                moe_act_val(sg0, su0, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
                moe_act_val(sg1, su1, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
                moe_act_val(sg2, su2, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
                moe_act_val(sg3, su3, alpha, limit, act_kind)
            } else {
                0.0f32
            };
        }
        sync_cube();
        if UNIT_POS_X < 32u32 {
            let tid = UNIT_POS_X as usize;
            let out_c = (CUBE_POS_X as usize) * 32usize + tid;
            if out_c < dff_u {
                act_out[(t * ku + slot) * dff_u + out_c] =
                    moe_shuffle_fwht32_lane(sh_fwht[tid], UNIT_POS_X);
            }
        }
    } else if UNIT_POS_PLANE == 0u32 && row0 < dff_u {
        let out_base = (t * ku + slot) * dff_u + row0;
        act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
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

/// Multi-plane vectorized Stage 2 for `U_PROG24` MoE with coalesced 64-bit `vec2` weight loads
/// and 128-bit `vec4` `act_rot` loads.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_weighted_uprog24_vec4_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] draft_hi_only: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let row0 = rq * 4usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < h_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < h_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < h_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let w_exp = top_w[t * ku + slot];
            if w_exp > 0.0f32 {
                let b_idx = idx - slot * bpr;
                let exp_id = top_idx[t * ku + slot] as usize;
                let bp_base = exp_id * (bp_exp_stride_v2 as usize);
                let sc_base = exp_id * (sc_exp_stride as usize);
                let a_vec_base = (t * ku + slot) * (dff_u / 4usize);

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
                    let ab = a_vec_base + b_idx * 8usize + half * 4usize;
                    let av0 = act_rot[ab];
                    let av1 = act_rot[ab + 1usize];
                    let av2 = act_rot[ab + 2usize];
                    let av3 = act_rot[ab + 3usize];
                    sum_x += av0.extract(0usize)
                        + av0.extract(1usize)
                        + av0.extract(2usize)
                        + av0.extract(3usize)
                        + av1.extract(0usize)
                        + av1.extract(1usize)
                        + av1.extract(2usize)
                        + av1.extract(3usize)
                        + av2.extract(0usize)
                        + av2.extract(1usize)
                        + av2.extract(2usize)
                        + av2.extract(3usize)
                        + av3.extract(0usize)
                        + av3.extract(1usize)
                        + av3.extract(2usize)
                        + av3.extract(3usize);

                    let h0 = down_hi[bp_base + r0_off + b_idx].extract(half);
                    let l0 = down_lo[bp_base + r0_off + b_idx].extract(half);
                    let h1 = down_hi[bp_base + r1_off + b_idx].extract(half);
                    let l1 = down_lo[bp_base + r1_off + b_idx].extract(half);
                    #[unroll]
                    for k4 in 0..4usize {
                        let av = if k4 == 0usize {
                            av0
                        } else if k4 == 1usize {
                            av1
                        } else if k4 == 2usize {
                            av2
                        } else {
                            av3
                        };
                        let af0 = av.extract(0usize);
                        let af1 = av.extract(1usize);
                        let af2 = av.extract(2usize);
                        let af3 = av.extract(3usize);
                        let sh8 = (k4 * 8usize) as u32;
                        if comptime!(draft_hi_only) {
                            d0 = uprog24_draft_dot4(h0 >> sh8, af0, af1, af2, af3, d0);
                            d1 = uprog24_draft_dot4(h1 >> sh8, af0, af1, af2, af3, d1);
                        } else {
                            d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, af0, af1, af2, af3, d0);
                            d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, af0, af1, af2, af3, d1);
                        }
                    }

                    let h2 = down_hi[bp_base + r2_off + b_idx].extract(half);
                    let l2 = down_lo[bp_base + r2_off + b_idx].extract(half);
                    let h3 = down_hi[bp_base + r3_off + b_idx].extract(half);
                    let l3 = down_lo[bp_base + r3_off + b_idx].extract(half);
                    #[unroll]
                    for k4 in 0..4usize {
                        let av = if k4 == 0usize {
                            av0
                        } else if k4 == 1usize {
                            av1
                        } else if k4 == 2usize {
                            av2
                        } else {
                            av3
                        };
                        let af0 = av.extract(0usize);
                        let af1 = av.extract(1usize);
                        let af2 = av.extract(2usize);
                        let af3 = av.extract(3usize);
                        let sh8 = (k4 * 8usize) as u32;
                        if comptime!(draft_hi_only) {
                            d2 = uprog24_draft_dot4(h2 >> sh8, af0, af1, af2, af3, d2);
                            d3 = uprog24_draft_dot4(h3 >> sh8, af0, af1, af2, af3, d3);
                        } else {
                            d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, af0, af1, af2, af3, d2);
                            d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, af0, af1, af2, af3, d3);
                        }
                    }
                }
                if comptime!(draft_hi_only) {
                    let x_bias = 6.0f32 * sum_x;
                    total0 = fma(ws0, 4.0f32 * d0 - x_bias, total0);
                    total1 = fma(ws1, 4.0f32 * d1 - x_bias, total1);
                    total2 = fma(ws2, 4.0f32 * d2 - x_bias, total2);
                    total3 = fma(ws3, 4.0f32 * d3 - x_bias, total3);
                } else {
                    let x_bias = 7.5f32 * sum_x;
                    total0 = fma(ws0, d0 - x_bias, total0);
                    total1 = fma(ws1, d1 - x_bias, total1);
                    total2 = fma(ws2, d2 - x_bias, total2);
                    total3 = fma(ws3, d3 - x_bias, total3);
                }
            }
            idx += stride;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        out[out_off] = if has_shared {
            r0 + shared_out[out_off]
        } else {
            r0
        };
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
