use super::super::*;
use super::exact::{
    mask_q8_block, outlier_mask_q8_block, q8_block_sum_sq, q8_clamped, uprog24_block_term_draft,
    uprog24_block_term_full, uprog24_draft_s8x4, uprog24_outlier_draft_sideband,
    uprog24_outlier_full_sideband, uprog24_s8x4,
};
use crate::kernels::deltanet::shuffle_sum_16;
use crate::kernels::quant::unpack_ue5m3;

/// Wave16-invariant native `dp4a` Stage 1 (`gate` + `up` + `SwiGLU` + fused block-32 FWHT + `Q8_1`) for `U_PROG24` MoE.
/// `CubeCount = (d_ff/32, k_used, batch)`, `CubeDim = 128` (8 logical Wave16s × 4 rows = 32 rows/WG).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_gate_up_swiglu_uprog24_w16_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] use_oai: bool,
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
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    // Row RMS of the token activation vector for strict outlier classification.
    let mut act_sum_sq = 0.0f32;
    let mut rms_b = lane;
    while rms_b < bpr {
        let rms_xb = t * bpr + rms_b;
        let rq0 = x_q8_qs[rms_xb * 2usize];
        let rq1 = x_q8_qs[rms_xb * 2usize + 1usize];
        act_sum_sq = act_sum_sq + q8_block_sum_sq(rq0, rq1, x_q8_scales[rms_xb]);
        rms_b += 16usize;
    }
    let act_rms = f32::sqrt(shuffle_sum_16(act_sum_sq) / f32::cast_from(h_u));

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_blk_base = t * bpr;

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
        let ones = 0x0101_0101i32;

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

            let xb = x_blk_base + b_idx;
            let xq0_raw = x_q8_qs[xb * 2usize];
            let xq1_raw = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];
            let out_mask = outlier_mask_q8_block(xq0_raw, xq1_raw, xd, act_rms);
            let (xq0, xq1) = mask_q8_block(xq0_raw, xq1_raw, out_mask);

            let mut sx_i = 0i32;
            #[unroll]
            for k4 in 0..4usize {
                sx_i = dp4a(ones, i32::reinterpret(xq0.extract(k4)), sx_i);
                sx_i = dp4a(ones, i32::reinterpret(xq1.extract(k4)), sx_i);
            }

            // Gate rows 0, 1
            {
                let gh0 = gate_hi[bp_base + r0_off + b_idx];
                let gl0 = gate_lo[bp_base + r0_off + b_idx];
                let gh1 = gate_hi[bp_base + r1_off + b_idx];
                let gl1 = gate_lo[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = gh0.extract(half);
                    let l0 = gl0.extract(half);
                    let h1 = gh1.extract(half);
                    let l1 = gl1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_s8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_s8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                g0 = g0 + uprog24_block_term_full(gs0, xd, d0, sx_i);
                g1 = g1 + uprog24_block_term_full(gs1, xd, d1, sx_i);
                if out_mask != 0u32 {
                    g0 = g0
                        + uprog24_outlier_full_sideband(
                            0.0f32, gh0, gl0, gs0, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    g1 = g1
                        + uprog24_outlier_full_sideband(
                            0.0f32, gh1, gl1, gs1, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }

            // Gate rows 2, 3
            {
                let gh2 = gate_hi[bp_base + r2_off + b_idx];
                let gl2 = gate_lo[bp_base + r2_off + b_idx];
                let gh3 = gate_hi[bp_base + r3_off + b_idx];
                let gl3 = gate_lo[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = gh2.extract(half);
                    let l2 = gl2.extract(half);
                    let h3 = gh3.extract(half);
                    let l3 = gl3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_s8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_s8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                g2 = g2 + uprog24_block_term_full(gs2, xd, d2, sx_i);
                g3 = g3 + uprog24_block_term_full(gs3, xd, d3, sx_i);
                if out_mask != 0u32 {
                    g2 = g2
                        + uprog24_outlier_full_sideband(
                            0.0f32, gh2, gl2, gs2, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    g3 = g3
                        + uprog24_outlier_full_sideband(
                            0.0f32, gh3, gl3, gs3, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }

            // Up rows 0, 1
            {
                let uh0 = up_hi[bp_base + r0_off + b_idx];
                let ul0 = up_lo[bp_base + r0_off + b_idx];
                let uh1 = up_hi[bp_base + r1_off + b_idx];
                let ul1 = up_lo[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = uh0.extract(half);
                    let l0 = ul0.extract(half);
                    let h1 = uh1.extract(half);
                    let l1 = ul1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_s8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_s8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                u0 = u0 + uprog24_block_term_full(us0, xd, d0, sx_i);
                u1 = u1 + uprog24_block_term_full(us1, xd, d1, sx_i);
                if out_mask != 0u32 {
                    u0 = u0
                        + uprog24_outlier_full_sideband(
                            0.0f32, uh0, ul0, us0, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    u1 = u1
                        + uprog24_outlier_full_sideband(
                            0.0f32, uh1, ul1, us1, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }

            // Up rows 2, 3
            {
                let uh2 = up_hi[bp_base + r2_off + b_idx];
                let ul2 = up_lo[bp_base + r2_off + b_idx];
                let uh3 = up_hi[bp_base + r3_off + b_idx];
                let ul3 = up_lo[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = uh2.extract(half);
                    let l2 = ul2.extract(half);
                    let h3 = uh3.extract(half);
                    let l3 = ul3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_s8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_s8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                u2 = u2 + uprog24_block_term_full(us2, xd, d2, sx_i);
                u3 = u3 + uprog24_block_term_full(us3, xd, d3, sx_i);
                if out_mask != 0u32 {
                    u2 = u2
                        + uprog24_outlier_full_sideband(
                            0.0f32, uh2, ul2, us2, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    u3 = u3
                        + uprog24_outlier_full_sideband(
                            0.0f32, uh3, ul3, us3, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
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
    if lane == 0usize {
        let f_base = wave * 4usize;
        sh_fwht[f_base] = if row0 < dff_u {
            swiglu_act_val(sg0, su0, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
            swiglu_act_val(sg1, su1, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
            swiglu_act_val(sg2, su2, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
            swiglu_act_val(sg3, su3, alpha, limit, use_oai)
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
    let res = if tid < 32usize {
        let v_self = sh_fwht[tid];
        let v_peer = sh_fwht[tid ^ 16usize];
        select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer) * 0.176_776_7_f32
    } else {
        0.0f32
    };
    let mut amax = f32::abs(res);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if lane == 0usize && wave < 2usize {
        sh_amax[wave] = amax;
    }
    sync_cube();
    if tid < 32usize {
        let bmax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        let d = bmax / 127.0f32;
        let safe_bmax = select(bmax > 0.0f32, bmax, 1.0f32);
        let inv_d = select(bmax > 0.0f32, 127.0f32 / safe_bmax, 0.0f32);
        let q = q8_clamped(res * inv_d);
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);
        let out_blk = (t * ku + slot) * (dff_u / 32usize) + (CUBE_POS_X as usize);
        if tid == 0usize {
            act_q8_scales[out_blk] = d;
        }
        if (tid % 4usize) == 0usize {
            act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}
/// High-occupancy `dp4a` Stage 2 (`down` weighted across `k_used` slots) for `U_PROG24` MoE.
/// `CubeDim = 64` (4 logical Wave16s × 2 rows = 8 rows/WG), invariant to subgroup width `16..32`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_down_weighted_uprog24_w16_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = ((CUBE_POS_X as usize) * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;
    let t = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row1 < h_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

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
                let a_blk = (t * ku + slot) * bpr + b_idx;

                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let ws0 = w_exp * unpack_ue5m3(sp >> sh_lo);
                let ws1 = w_exp * unpack_ue5m3(sp >> (sh_lo + 8u32));

                let xq0 = act_q8_qs[a_blk * 2usize];
                let xq1 = act_q8_qs[a_blk * 2usize + 1usize];
                let xd = act_q8_scales[a_blk];

                let hv0 = down_hi[bp_base + o0 + b_idx];
                let lv0 = down_lo[bp_base + o0 + b_idx];
                let hv1 = down_hi[bp_base + o1 + b_idx];
                let lv1 = down_lo[bp_base + o1 + b_idx];

                let mut d0 = 0i32;
                let mut d1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let l0 = lv0.extract(half);
                    let h1 = hv1.extract(half);
                    let l1 = lv1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        sx_i = dp4a(ones, xw, sx_i);
                        d0 = dp4a(uprog24_s8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_s8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                total0 = total0 + uprog24_block_term_full(ws0, xd, d0, sx_i);
                total1 = total1 + uprog24_block_term_full(ws1, xd, d1, sx_i);
            }
            idx += 16usize;
        }
    }

    let r0 = shuffle_sum_16(total0);
    let r1 = shuffle_sum_16(total1);
    if lane == 0usize && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row1 < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}
/// Self-draft `2.25 bpw` (`plane_hi` only) `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] use_oai: bool,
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
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    // Row RMS of the token activation vector for strict outlier classification.
    let mut act_sum_sq = 0.0f32;
    let mut rms_b = lane;
    while rms_b < bpr {
        let rms_xb = t * bpr + rms_b;
        let rq0 = x_q8_qs[rms_xb * 2usize];
        let rq1 = x_q8_qs[rms_xb * 2usize + 1usize];
        act_sum_sq = act_sum_sq + q8_block_sum_sq(rq0, rq1, x_q8_scales[rms_xb]);
        rms_b += 16usize;
    }
    let act_rms = f32::sqrt(shuffle_sum_16(act_sum_sq) / f32::cast_from(h_u));

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_blk_base = t * bpr;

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

            let xb = x_blk_base + b_idx;
            let xq0_raw = x_q8_qs[xb * 2usize];
            let xq1_raw = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];
            let out_mask = outlier_mask_q8_block(xq0_raw, xq1_raw, xd, act_rms);
            let (xq0, xq1) = mask_q8_block(xq0_raw, xq1_raw, out_mask);

            // Gate rows 0, 1
            {
                let gh0 = gate_hi[bp_base + r0_off + b_idx];
                let gh1 = gate_hi[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = gh0.extract(half);
                    let h1 = gh1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_draft_s8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_s8x4(h1 >> sh8), xw, d1);
                    }
                }
                g0 = g0 + uprog24_block_term_draft(gs0, xd, d0);
                g1 = g1 + uprog24_block_term_draft(gs1, xd, d1);
                if out_mask != 0u32 {
                    g0 = g0
                        + uprog24_outlier_draft_sideband(
                            0.0f32, gh0, gs0, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    g1 = g1
                        + uprog24_outlier_draft_sideband(
                            0.0f32, gh1, gs1, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }
            // Gate rows 2, 3
            {
                let gh2 = gate_hi[bp_base + r2_off + b_idx];
                let gh3 = gate_hi[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = gh2.extract(half);
                    let h3 = gh3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_draft_s8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_s8x4(h3 >> sh8), xw, d3);
                    }
                }
                g2 = g2 + uprog24_block_term_draft(gs2, xd, d2);
                g3 = g3 + uprog24_block_term_draft(gs3, xd, d3);
                if out_mask != 0u32 {
                    g2 = g2
                        + uprog24_outlier_draft_sideband(
                            0.0f32, gh2, gs2, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    g3 = g3
                        + uprog24_outlier_draft_sideband(
                            0.0f32, gh3, gs3, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }
            // Up rows 0, 1
            {
                let uh0 = up_hi[bp_base + r0_off + b_idx];
                let uh1 = up_hi[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = uh0.extract(half);
                    let h1 = uh1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_draft_s8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_s8x4(h1 >> sh8), xw, d1);
                    }
                }
                u0 = u0 + uprog24_block_term_draft(us0, xd, d0);
                u1 = u1 + uprog24_block_term_draft(us1, xd, d1);
                if out_mask != 0u32 {
                    u0 = u0
                        + uprog24_outlier_draft_sideband(
                            0.0f32, uh0, us0, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    u1 = u1
                        + uprog24_outlier_draft_sideband(
                            0.0f32, uh1, us1, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
            }
            // Up rows 2, 3
            {
                let uh2 = up_hi[bp_base + r2_off + b_idx];
                let uh3 = up_hi[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = uh2.extract(half);
                    let h3 = uh3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_draft_s8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_s8x4(h3 >> sh8), xw, d3);
                    }
                }
                u2 = u2 + uprog24_block_term_draft(us2, xd, d2);
                u3 = u3 + uprog24_block_term_draft(us3, xd, d3);
                if out_mask != 0u32 {
                    u2 = u2
                        + uprog24_outlier_draft_sideband(
                            0.0f32, uh2, us2, xq0_raw, xq1_raw, xd, out_mask,
                        );
                    u3 = u3
                        + uprog24_outlier_draft_sideband(
                            0.0f32, uh3, us3, xq0_raw, xq1_raw, xd, out_mask,
                        );
                }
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
    if lane == 0usize {
        let f_base = wave * 4usize;
        sh_fwht[f_base] = if row0 < dff_u {
            swiglu_act_val(sg0, su0, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
            swiglu_act_val(sg1, su1, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
            swiglu_act_val(sg2, su2, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
            swiglu_act_val(sg3, su3, alpha, limit, use_oai)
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
    let res = if tid < 32usize {
        let v_self = sh_fwht[tid];
        let v_peer = sh_fwht[tid ^ 16usize];
        select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer) * 0.176_776_7_f32
    } else {
        0.0f32
    };
    let mut amax = f32::abs(res);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if lane == 0usize && wave < 2usize {
        sh_amax[wave] = amax;
    }
    sync_cube();
    if tid < 32usize {
        let bmax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        let d = bmax / 127.0f32;
        let safe_bmax = select(bmax > 0.0f32, bmax, 1.0f32);
        let inv_d = select(bmax > 0.0f32, 127.0f32 / safe_bmax, 0.0f32);
        let q = q8_clamped(res * inv_d);
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);
        let out_blk = (t * ku + slot) * (dff_u / 32usize) + (CUBE_POS_X as usize);
        if tid == 0usize {
            act_q8_scales[out_blk] = d;
        }
        if (tid % 4usize) == 0usize {
            act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}
/// Self-draft `2.25 bpw` (`plane_hi` only) `dp4a` Stage 2 (`down` weighted across `k_used` slots).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_down_weighted_uprog24_draft_w16_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = ((CUBE_POS_X as usize) * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;
    let t = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row1 < h_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;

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
                let a_blk = (t * ku + slot) * bpr + b_idx;

                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let ws0 = w_exp * unpack_ue5m3(sp >> sh_lo);
                let ws1 = w_exp * unpack_ue5m3(sp >> (sh_lo + 8u32));

                let xq0 = act_q8_qs[a_blk * 2usize];
                let xq1 = act_q8_qs[a_blk * 2usize + 1usize];
                let xd = act_q8_scales[a_blk];

                let hv0 = down_hi[bp_base + o0 + b_idx];
                let hv1 = down_hi[bp_base + o1 + b_idx];

                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let h1 = hv1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_draft_s8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_s8x4(h1 >> sh8), xw, d1);
                    }
                }
                total0 = total0 + uprog24_block_term_draft(ws0, xd, d0);
                total1 = total1 + uprog24_block_term_draft(ws1, xd, d1);
            }
            idx += 16usize;
        }
    }

    let r0 = shuffle_sum_16(total0);
    let r1 = shuffle_sum_16(total1);
    if lane == 0usize && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row1 < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}
