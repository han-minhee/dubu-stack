use super::*;

/// Multi-plane vectorized Stage 1 for `U_PROG24` MoE with coalesced 64-bit `vec2` weight loads,
/// 128-bit `vec4` `x_rot` loads, and branchless `u4_to_f32_magic` + `fma`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in super::super) fn moe_gate_up_swiglu_uprog24_vec4_kernel(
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
pub(in super::super) fn moe_down_weighted_uprog24_vec4_kernel(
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
