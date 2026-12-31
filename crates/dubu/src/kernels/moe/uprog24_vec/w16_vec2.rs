use super::*;

/// Subgroup-invariant Wave16 (`CubeDim::new_1d(128)`, 8 Wave16s = 32 rows/WG) Stage 1 for `U_PROG24` MoE
/// with coalesced `vec2` loads, branchless `u4_to_f32_magic` FMA, and 1-barrier fused block-32 FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in super::super) fn moe_gate_up_swiglu_uprog24_w16_vec2_kernel(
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
