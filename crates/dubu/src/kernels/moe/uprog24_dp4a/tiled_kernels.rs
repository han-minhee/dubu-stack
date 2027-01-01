use super::super::*;
use super::exact::{
    mask_q8_block, outlier_mask_q8_block, q8_block_sum_sq, q8_clamped, uprog24_block_term_full,
    uprog24_outlier_full_sideband, uprog24_s8x4,
};
use crate::kernels::deltanet::shuffle_sum_16;
use crate::kernels::quant::unpack_ue5m3;

/// Expert-tiled `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`) for `U_PROG24` MoE prefill/verify (`batch >= 2`).
/// Processes 32 rows (`8` Wave16s × 4 rows) per cube across up to 4 active tokens per tile pass, reusing every weight load
/// across tokens and emitting `(act_q8_qs, act_q8_scales)` directly with zero intermediate FP32 round-trip.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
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
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let dff_u = d_ff as usize;
    let row0 = (CUBE_POS_X as usize) * 32usize + wave * 2usize;
    let row1 = row0 + 1usize;
    let has_r1 = row1 < dff_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let dff_blocks = dff_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };
    let ones = 0x0101_0101i32;

    let mut sh_fwht = Shared::<[f32]>::new_slice(128usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(8usize);

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let tok1 = if t_off + 1usize < cnt {
            tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize
        } else {
            tok0
        };
        let tok2 = if t_off + 2usize < cnt {
            tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize
        } else {
            tok0
        };
        let tok3 = if t_off + 3usize < cnt {
            tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize
        } else {
            tok0
        };

        let xb0_base = tok0 * bpr;
        let xb1_base = tok1 * bpr;
        let xb2_base = tok2 * bpr;
        let xb3_base = tok3 * bpr;

        // Row RMS of each token's activation vector for strict outlier classification.
        let mut ssq0 = 0.0f32;
        let mut ssq1 = 0.0f32;
        let mut ssq2 = 0.0f32;
        let mut ssq3 = 0.0f32;
        let mut rms_b = lane;
        while rms_b < bpr {
            let r0 = xb0_base + rms_b;
            ssq0 = ssq0
                + q8_block_sum_sq(
                    x_q8_qs[r0 * 2usize],
                    x_q8_qs[r0 * 2usize + 1usize],
                    x_q8_scales[r0],
                );
            let r1 = xb1_base + rms_b;
            ssq1 = ssq1
                + q8_block_sum_sq(
                    x_q8_qs[r1 * 2usize],
                    x_q8_qs[r1 * 2usize + 1usize],
                    x_q8_scales[r1],
                );
            let r2 = xb2_base + rms_b;
            ssq2 = ssq2
                + q8_block_sum_sq(
                    x_q8_qs[r2 * 2usize],
                    x_q8_qs[r2 * 2usize + 1usize],
                    x_q8_scales[r2],
                );
            let r3 = xb3_base + rms_b;
            ssq3 = ssq3
                + q8_block_sum_sq(
                    x_q8_qs[r3 * 2usize],
                    x_q8_qs[r3 * 2usize + 1usize],
                    x_q8_scales[r3],
                );
            rms_b += 16usize;
        }
        let inv_h = 1.0f32 / f32::cast_from(h_u);
        let act_rms0 = f32::sqrt(shuffle_sum_16(ssq0) * inv_h);
        let act_rms1 = f32::sqrt(shuffle_sum_16(ssq1) * inv_h);
        let act_rms2 = f32::sqrt(shuffle_sum_16(ssq2) * inv_h);
        let act_rms3 = f32::sqrt(shuffle_sum_16(ssq3) * inv_h);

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

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp >> sc_sh0);
                let gs1 = unpack_ue5m3(g_sp >> sc_sh1);
                let us0 = unpack_ue5m3(u_sp >> sc_sh0);
                let us1 = unpack_ue5m3(u_sp >> sc_sh1);

                let xq0a_raw = x_q8_qs[(xb0_base + b_idx) * 2usize];
                let xq0b_raw = x_q8_qs[(xb0_base + b_idx) * 2usize + 1usize];
                let xd0 = x_q8_scales[xb0_base + b_idx];
                let xq1a_raw = x_q8_qs[(xb1_base + b_idx) * 2usize];
                let xq1b_raw = x_q8_qs[(xb1_base + b_idx) * 2usize + 1usize];
                let xd1 = x_q8_scales[xb1_base + b_idx];
                let xq2a_raw = x_q8_qs[(xb2_base + b_idx) * 2usize];
                let xq2b_raw = x_q8_qs[(xb2_base + b_idx) * 2usize + 1usize];
                let xd2 = x_q8_scales[xb2_base + b_idx];
                let xq3a_raw = x_q8_qs[(xb3_base + b_idx) * 2usize];
                let xq3b_raw = x_q8_qs[(xb3_base + b_idx) * 2usize + 1usize];
                let xd3 = x_q8_scales[xb3_base + b_idx];
                let m0 = outlier_mask_q8_block(xq0a_raw, xq0b_raw, xd0, act_rms0);
                let m1 = outlier_mask_q8_block(xq1a_raw, xq1b_raw, xd1, act_rms1);
                let m2 = outlier_mask_q8_block(xq2a_raw, xq2b_raw, xd2, act_rms2);
                let m3 = outlier_mask_q8_block(xq3a_raw, xq3b_raw, xd3, act_rms3);
                let (xq0a, xq0b) = mask_q8_block(xq0a_raw, xq0b_raw, m0);
                let (xq1a, xq1b) = mask_q8_block(xq1a_raw, xq1b_raw, m1);
                let (xq2a, xq2b) = mask_q8_block(xq2a_raw, xq2b_raw, m2);
                let (xq3a, xq3b) = mask_q8_block(xq3a_raw, xq3b_raw, m3);

                let mut sx0 = 0i32;
                let mut sx1 = 0i32;
                let mut sx2 = 0i32;
                let mut sx3 = 0i32;
                #[unroll]
                for k4 in 0..4usize {
                    sx0 = dp4a(ones, i32::reinterpret(xq0a.extract(k4)), sx0);
                    sx0 = dp4a(ones, i32::reinterpret(xq0b.extract(k4)), sx0);
                    sx1 = dp4a(ones, i32::reinterpret(xq1a.extract(k4)), sx1);
                    sx1 = dp4a(ones, i32::reinterpret(xq1b.extract(k4)), sx1);
                    sx2 = dp4a(ones, i32::reinterpret(xq2a.extract(k4)), sx2);
                    sx2 = dp4a(ones, i32::reinterpret(xq2b.extract(k4)), sx2);
                    sx3 = dp4a(ones, i32::reinterpret(xq3a.extract(k4)), sx3);
                    sx3 = dp4a(ones, i32::reinterpret(xq3b.extract(k4)), sx3);
                }

                // Gate rows 0, 1
                {
                    let gh0 = gate_hi[bp_base + r0_off + b_idx];
                    let gl0 = gate_lo[bp_base + r0_off + b_idx];
                    let gh1 = gate_hi[bp_base + r1_off + b_idx];
                    let gl1 = gate_lo[bp_base + r1_off + b_idx];
                    let mut dg0 = 0i32;
                    let mut dg1 = 0i32;
                    let mut dg2 = 0i32;
                    let mut dg3 = 0i32;
                    let mut dh0 = 0i32;
                    let mut dh1 = 0i32;
                    let mut dh2 = 0i32;
                    let mut dh3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h0 = gh0.extract(half);
                        let l0 = gl0.extract(half);
                        let h1 = gh1.extract(half);
                        let l1 = gl1.extract(half);
                        let xv0 = if half == 0usize { xq0a } else { xq0b };
                        let xv1 = if half == 0usize { xq1a } else { xq1b };
                        let xv2 = if half == 0usize { xq2a } else { xq2b };
                        let xv3 = if half == 0usize { xq3a } else { xq3b };
                        #[unroll]
                        for k4 in 0..4usize {
                            let sh8 = (k4 * 8usize) as u32;
                            let w0 = uprog24_s8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_s8x4(h1 >> sh8, l1 >> sh8);
                            let xw0 = i32::reinterpret(xv0.extract(k4));
                            let xw1 = i32::reinterpret(xv1.extract(k4));
                            let xw2 = i32::reinterpret(xv2.extract(k4));
                            let xw3 = i32::reinterpret(xv3.extract(k4));
                            dg0 = dp4a(w0, xw0, dg0);
                            dg1 = dp4a(w0, xw1, dg1);
                            dg2 = dp4a(w0, xw2, dg2);
                            dg3 = dp4a(w0, xw3, dg3);
                            dh0 = dp4a(w1, xw0, dh0);
                            dh1 = dp4a(w1, xw1, dh1);
                            dh2 = dp4a(w1, xw2, dh2);
                            dh3 = dp4a(w1, xw3, dh3);
                        }
                    }
                    g0_0 = g0_0 + uprog24_block_term_full(gs0, xd0, dg0, sx0);
                    g0_1 = g0_1 + uprog24_block_term_full(gs0, xd1, dg1, sx1);
                    g0_2 = g0_2 + uprog24_block_term_full(gs0, xd2, dg2, sx2);
                    g0_3 = g0_3 + uprog24_block_term_full(gs0, xd3, dg3, sx3);
                    g1_0 = g1_0 + uprog24_block_term_full(gs1, xd0, dh0, sx0);
                    g1_1 = g1_1 + uprog24_block_term_full(gs1, xd1, dh1, sx1);
                    g1_2 = g1_2 + uprog24_block_term_full(gs1, xd2, dh2, sx2);
                    g1_3 = g1_3 + uprog24_block_term_full(gs1, xd3, dh3, sx3);
                    if m0 != 0u32 {
                        g0_0 = g0_0
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh0, gl0, gs0, xq0a_raw, xq0b_raw, xd0, m0,
                            );
                        g1_0 = g1_0
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh1, gl1, gs1, xq0a_raw, xq0b_raw, xd0, m0,
                            );
                    }
                    if m1 != 0u32 {
                        g0_1 = g0_1
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh0, gl0, gs0, xq1a_raw, xq1b_raw, xd1, m1,
                            );
                        g1_1 = g1_1
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh1, gl1, gs1, xq1a_raw, xq1b_raw, xd1, m1,
                            );
                    }
                    if m2 != 0u32 {
                        g0_2 = g0_2
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh0, gl0, gs0, xq2a_raw, xq2b_raw, xd2, m2,
                            );
                        g1_2 = g1_2
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh1, gl1, gs1, xq2a_raw, xq2b_raw, xd2, m2,
                            );
                    }
                    if m3 != 0u32 {
                        g0_3 = g0_3
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh0, gl0, gs0, xq3a_raw, xq3b_raw, xd3, m3,
                            );
                        g1_3 = g1_3
                            + uprog24_outlier_full_sideband(
                                0.0f32, gh1, gl1, gs1, xq3a_raw, xq3b_raw, xd3, m3,
                            );
                    }
                }

                // Up rows 0, 1
                {
                    let uh0 = up_hi[bp_base + r0_off + b_idx];
                    let ul0 = up_lo[bp_base + r0_off + b_idx];
                    let uh1 = up_hi[bp_base + r1_off + b_idx];
                    let ul1 = up_lo[bp_base + r1_off + b_idx];
                    let mut du0 = 0i32;
                    let mut du1 = 0i32;
                    let mut du2 = 0i32;
                    let mut du3 = 0i32;
                    let mut dv0 = 0i32;
                    let mut dv1 = 0i32;
                    let mut dv2 = 0i32;
                    let mut dv3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h0 = uh0.extract(half);
                        let l0 = ul0.extract(half);
                        let h1 = uh1.extract(half);
                        let l1 = ul1.extract(half);
                        let xv0 = if half == 0usize { xq0a } else { xq0b };
                        let xv1 = if half == 0usize { xq1a } else { xq1b };
                        let xv2 = if half == 0usize { xq2a } else { xq2b };
                        let xv3 = if half == 0usize { xq3a } else { xq3b };
                        #[unroll]
                        for k4 in 0..4usize {
                            let sh8 = (k4 * 8usize) as u32;
                            let w0 = uprog24_s8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_s8x4(h1 >> sh8, l1 >> sh8);
                            let xw0 = i32::reinterpret(xv0.extract(k4));
                            let xw1 = i32::reinterpret(xv1.extract(k4));
                            let xw2 = i32::reinterpret(xv2.extract(k4));
                            let xw3 = i32::reinterpret(xv3.extract(k4));
                            du0 = dp4a(w0, xw0, du0);
                            du1 = dp4a(w0, xw1, du1);
                            du2 = dp4a(w0, xw2, du2);
                            du3 = dp4a(w0, xw3, du3);
                            dv0 = dp4a(w1, xw0, dv0);
                            dv1 = dp4a(w1, xw1, dv1);
                            dv2 = dp4a(w1, xw2, dv2);
                            dv3 = dp4a(w1, xw3, dv3);
                        }
                    }
                    u0_0 = u0_0 + uprog24_block_term_full(us0, xd0, du0, sx0);
                    u0_1 = u0_1 + uprog24_block_term_full(us0, xd1, du1, sx1);
                    u0_2 = u0_2 + uprog24_block_term_full(us0, xd2, du2, sx2);
                    u0_3 = u0_3 + uprog24_block_term_full(us0, xd3, du3, sx3);
                    u1_0 = u1_0 + uprog24_block_term_full(us1, xd0, dv0, sx0);
                    u1_1 = u1_1 + uprog24_block_term_full(us1, xd1, dv1, sx1);
                    u1_2 = u1_2 + uprog24_block_term_full(us1, xd2, dv2, sx2);
                    u1_3 = u1_3 + uprog24_block_term_full(us1, xd3, dv3, sx3);
                    if m0 != 0u32 {
                        u0_0 = u0_0
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh0, ul0, us0, xq0a_raw, xq0b_raw, xd0, m0,
                            );
                        u1_0 = u1_0
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh1, ul1, us1, xq0a_raw, xq0b_raw, xd0, m0,
                            );
                    }
                    if m1 != 0u32 {
                        u0_1 = u0_1
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh0, ul0, us0, xq1a_raw, xq1b_raw, xd1, m1,
                            );
                        u1_1 = u1_1
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh1, ul1, us1, xq1a_raw, xq1b_raw, xd1, m1,
                            );
                    }
                    if m2 != 0u32 {
                        u0_2 = u0_2
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh0, ul0, us0, xq2a_raw, xq2b_raw, xd2, m2,
                            );
                        u1_2 = u1_2
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh1, ul1, us1, xq2a_raw, xq2b_raw, xd2, m2,
                            );
                    }
                    if m3 != 0u32 {
                        u0_3 = u0_3
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh0, ul0, us0, xq3a_raw, xq3b_raw, xd3, m3,
                            );
                        u1_3 = u1_3
                            + uprog24_outlier_full_sideband(
                                0.0f32, uh1, ul1, us1, xq3a_raw, xq3b_raw, xd3, m3,
                            );
                    }
                }

                b_idx += 16usize;
            }
        }

        let sg0_0 = shuffle_sum_16(g0_0);
        let sg0_1 = shuffle_sum_16(g0_1);
        let sg0_2 = shuffle_sum_16(g0_2);
        let sg0_3 = shuffle_sum_16(g0_3);
        let sg1_0 = shuffle_sum_16(g1_0);
        let sg1_1 = shuffle_sum_16(g1_1);
        let sg1_2 = shuffle_sum_16(g1_2);
        let sg1_3 = shuffle_sum_16(g1_3);
        let su0_0 = shuffle_sum_16(u0_0);
        let su0_1 = shuffle_sum_16(u0_1);
        let su0_2 = shuffle_sum_16(u0_2);
        let su0_3 = shuffle_sum_16(u0_3);
        let su1_0 = shuffle_sum_16(u1_0);
        let su1_1 = shuffle_sum_16(u1_1);
        let su1_2 = shuffle_sum_16(u1_2);
        let su1_3 = shuffle_sum_16(u1_3);

        if lane == 0usize {
            let valid0 = row0 < dff_u;
            let dst0 = wave * 2usize;
            sh_fwht[dst0] = if valid0 {
                swiglu_act_val(sg0_0, su0_0, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[32usize + dst0] = if valid0 {
                swiglu_act_val(sg0_1, su0_1, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[64usize + dst0] = if valid0 {
                swiglu_act_val(sg0_2, su0_2, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[96usize + dst0] = if valid0 {
                swiglu_act_val(sg0_3, su0_3, alpha, limit, use_oai)
            } else {
                0.0f32
            };

            let dst1 = dst0 + 1usize;
            sh_fwht[dst1] = if has_r1 {
                swiglu_act_val(sg1_0, su1_0, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[32usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_1, su1_1, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[64usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_2, su1_2, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[96usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_3, su1_3, alpha, limit, use_oai)
            } else {
                0.0f32
            };
        }
        sync_cube();

        // First 128 threads (8 uniform 16-lane waves) compute 4 parallel 32-point FWHT + Q8_1 blocks.
        let mut fw = 0.0f32;
        if tid < 128usize {
            let l32 = (tid % 32usize) as u32;
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((l32 & 1u32) != 0u32, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((l32 & 2u32) != 0u32, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((l32 & 4u32) != 0u32, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((l32 & 8u32) != 0u32, p8 - v, v + p8);
            sh_fwht[tid] = v;
            fw = v;
        }
        sync_cube();

        let mut v16 = 0.0f32;
        if tid < 128usize {
            let j = tid / 32usize;
            let l32 = (tid % 32usize) as u32;
            let v_peer = sh_fwht[j * 32usize + ((l32 as usize) ^ 16usize)];
            v16 = select((l32 & 16u32) != 0u32, v_peer - fw, fw + v_peer) * 0.176_776_7_f32;
            let mut amax = f32::abs(v16);
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
            if lane == 0usize {
                sh_amax[wave] = amax;
            }
        }
        sync_cube();

        if tid < 128usize {
            let j = tid / 32usize;
            let l32 = (tid % 32usize) as u32;
            let bmax = f32::max(sh_amax[j * 2usize], sh_amax[j * 2usize + 1usize]);
            let d = bmax / 127.0f32;
            let safe_bmax = select(bmax > 0.0f32, bmax, 1.0f32);
            let inv_d = select(bmax > 0.0f32, 127.0f32 / safe_bmax, 0.0f32);
            let q = q8_clamped(v16 * inv_d);
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);

            if t_off + j < cnt {
                let tok_j = tile_meta[tm + 2usize + (t_off + j) * 2usize] as usize;
                let sl_j = tile_meta[tm + 3usize + (t_off + j) * 2usize] as usize;
                let out_blk = (tok_j * ku + sl_j) * dff_blocks + (CUBE_POS_X as usize);
                if l32 == 0u32 {
                    act_q8_scales[out_blk] = d;
                }
                if (l32 % 4u32) == 0u32 {
                    act_q8_qs[out_blk * 8usize + (l32 as usize) / 4usize] =
                        pair | (pair_hi << 16u32);
                }
            }
        }
        sync_cube();

        t_off += 4usize;
    }
}
/// Expert-tiled `dp4a` Stage 2 (`down` unweighted into `slot_out`) for `U_PROG24` MoE prefill/verify (`batch >= 2`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked, no_contraction)]
pub(crate) fn moe_down_uprog24_tiled_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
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

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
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
    let ones = 0x0101_0101i32;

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

        let ab0_base = slot0_idx * bpr;
        let ab1_base = slot1_idx * bpr;
        let ab2_base = slot2_idx * bpr;
        let ab3_base = slot3_idx * bpr;

        let mut a0_0 = 0.0f32;
        let mut a0_1 = 0.0f32;
        let mut a0_2 = 0.0f32;
        let mut a0_3 = 0.0f32;
        let mut a1_0 = 0.0f32;
        let mut a1_1 = 0.0f32;
        let mut a1_2 = 0.0f32;
        let mut a1_3 = 0.0f32;

        if row0 < h_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let s0 = unpack_ue5m3(sp >> sc_sh0);
                let s1 = unpack_ue5m3(sp >> sc_sh1);

                let hv0 = down_hi[bp_base + r0_off + b_idx];
                let lv0 = down_lo[bp_base + r0_off + b_idx];
                let hv1 = down_hi[bp_base + r1_off + b_idx];
                let lv1 = down_lo[bp_base + r1_off + b_idx];

                let xq0a = act_q8_qs[(ab0_base + b_idx) * 2usize];
                let xq0b = act_q8_qs[(ab0_base + b_idx) * 2usize + 1usize];
                let xd0 = act_q8_scales[ab0_base + b_idx];
                let xq1a = act_q8_qs[(ab1_base + b_idx) * 2usize];
                let xq1b = act_q8_qs[(ab1_base + b_idx) * 2usize + 1usize];
                let xd1 = act_q8_scales[ab1_base + b_idx];
                let xq2a = act_q8_qs[(ab2_base + b_idx) * 2usize];
                let xq2b = act_q8_qs[(ab2_base + b_idx) * 2usize + 1usize];
                let xd2 = act_q8_scales[ab2_base + b_idx];
                let xq3a = act_q8_qs[(ab3_base + b_idx) * 2usize];
                let xq3b = act_q8_qs[(ab3_base + b_idx) * 2usize + 1usize];
                let xd3 = act_q8_scales[ab3_base + b_idx];

                let mut sx0 = 0i32;
                let mut sx1 = 0i32;
                let mut sx2 = 0i32;
                let mut sx3 = 0i32;
                let mut d0_0 = 0i32;
                let mut d0_1 = 0i32;
                let mut d0_2 = 0i32;
                let mut d0_3 = 0i32;
                let mut d1_0 = 0i32;
                let mut d1_1 = 0i32;
                let mut d1_2 = 0i32;
                let mut d1_3 = 0i32;

                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let l0 = lv0.extract(half);
                    let h1 = hv1.extract(half);
                    let l1 = lv1.extract(half);
                    let xv0 = if half == 0usize { xq0a } else { xq0b };
                    let xv1 = if half == 0usize { xq1a } else { xq1b };
                    let xv2 = if half == 0usize { xq2a } else { xq2b };
                    let xv3 = if half == 0usize { xq3a } else { xq3b };
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh8 = (k4 * 8usize) as u32;
                        let w0 = uprog24_s8x4(h0 >> sh8, l0 >> sh8);
                        let w1 = uprog24_s8x4(h1 >> sh8, l1 >> sh8);
                        let xw0 = i32::reinterpret(xv0.extract(k4));
                        let xw1 = i32::reinterpret(xv1.extract(k4));
                        let xw2 = i32::reinterpret(xv2.extract(k4));
                        let xw3 = i32::reinterpret(xv3.extract(k4));
                        sx0 = dp4a(ones, xw0, sx0);
                        sx1 = dp4a(ones, xw1, sx1);
                        sx2 = dp4a(ones, xw2, sx2);
                        sx3 = dp4a(ones, xw3, sx3);
                        d0_0 = dp4a(w0, xw0, d0_0);
                        d0_1 = dp4a(w0, xw1, d0_1);
                        d0_2 = dp4a(w0, xw2, d0_2);
                        d0_3 = dp4a(w0, xw3, d0_3);
                        d1_0 = dp4a(w1, xw0, d1_0);
                        d1_1 = dp4a(w1, xw1, d1_1);
                        d1_2 = dp4a(w1, xw2, d1_2);
                        d1_3 = dp4a(w1, xw3, d1_3);
                    }
                }
                a0_0 = a0_0 + uprog24_block_term_full(s0, xd0, d0_0, sx0);
                a0_1 = a0_1 + uprog24_block_term_full(s0, xd1, d0_1, sx1);
                a0_2 = a0_2 + uprog24_block_term_full(s0, xd2, d0_2, sx2);
                a0_3 = a0_3 + uprog24_block_term_full(s0, xd3, d0_3, sx3);
                a1_0 = a1_0 + uprog24_block_term_full(s1, xd0, d1_0, sx0);
                a1_1 = a1_1 + uprog24_block_term_full(s1, xd1, d1_1, sx1);
                a1_2 = a1_2 + uprog24_block_term_full(s1, xd2, d1_2, sx2);
                a1_3 = a1_3 + uprog24_block_term_full(s1, xd3, d1_3, sx3);
                b_idx += 16usize;
            }
        }

        let r0_0 = shuffle_sum_16(a0_0);
        let r0_1 = shuffle_sum_16(a0_1);
        let r0_2 = shuffle_sum_16(a0_2);
        let r0_3 = shuffle_sum_16(a0_3);
        let r1_0 = shuffle_sum_16(a1_0);
        let r1_1 = shuffle_sum_16(a1_1);
        let r1_2 = shuffle_sum_16(a1_2);
        let r1_3 = shuffle_sum_16(a1_3);
        if lane == 0usize && row0 < h_u {
            let b0 = slot0_idx * h_u + row0;
            slot_out[b0] = r0_0;
            if has_r1 {
                slot_out[b0 + 1usize] = r1_0;
            }
            if has1 {
                let b1 = slot1_idx * h_u + row0;
                slot_out[b1] = r0_1;
                if has_r1 {
                    slot_out[b1 + 1usize] = r1_1;
                }
            }
            if has2 {
                let b2 = slot2_idx * h_u + row0;
                slot_out[b2] = r0_2;
                if has_r1 {
                    slot_out[b2 + 1usize] = r1_2;
                }
            }
            if has3 {
                let b3 = slot3_idx * h_u + row0;
                slot_out[b3] = r0_3;
                if has_r1 {
                    slot_out[b3 + 1usize] = r1_3;
                }
            }
        }
        t_off += 4usize;
    }
}
