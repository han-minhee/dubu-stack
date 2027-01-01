use super::*;

/// Token-grouped (`M <= 16` per expert tile) non-WMMA Stage 1 for `U_PROG24` MoE (`CubeDim = 128`, 8 Wave16s x 2 rows).
/// Reuses `gate_hi/lo/sc` and `up_hi/lo/sc` `vec2` loads across up to 4 active tokens per inner pass.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in super::super) fn moe_gate_up_swiglu_uprog24_tiled_vec2_kernel(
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
pub(in super::super) fn moe_down_uprog24_tiled_vec2_kernel(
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
