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
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::{rp_dp4a_grid, spread_1bit_x4, spread_2bit_x4, unpack_ue5m3};

#[allow(unused_imports)]
use super::*;

// ============================================================================
// High-Occupancy Wave32/64 DP4A + Q8_1_BlockSum MoE Kernels (U_PROG24 / U3_SLICED / U2_I8)
// ============================================================================

/// Shared epilogue for `CubeDim = 128..=256` Stage-1 MoE kernels: transforms `sh_fwht[0..32]`
/// via in-register FWHT-32 + `Q8_1_BlockSum` into `(act_q8_qs, act_q8_scales, act_q8_sums)`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_sh_fwht32_to_q8_1_blocksum(
    sh_fwht: &mut Shared<[f32]>,
    sh_aux: &mut Shared<[f32]>,
    tid: usize,
    out_blk: usize,
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
) {
    sync_cube();
    if PLANE_DIM >= 32u32 {
        if PLANE_POS == 0u32 {
            let lane = UNIT_POS_PLANE as usize;
            let active = lane < 32usize;
            let mut v = select(active, sh_fwht[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((lane & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((lane & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((lane & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((lane & 8usize) != 0usize, p8 - v, v + p8);
            let p16 = plane_shuffle_xor(v, 16u32);
            v = select((lane & 16usize) != 0usize, p16 - v, v + p16);
            v *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                v,
                active,
                lane,
                out_blk,
                0usize,
                1usize,
                act_q8_qs,
                act_q8_scales,
                act_q8_sums,
                true,
            );
        }
    } else {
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
        let wave = tid / 16usize;
        let lane = tid % 16usize;
        if lane == 0usize && wave < 2usize {
            sh_aux[wave] = amax;
        }
        sync_cube();
        let bmax = f32::max(sh_aux[0usize], sh_aux[1usize]);
        let d = bmax / 127.0f32;
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
        let mut q_sum = select(tid < 32usize, q, 0i32);
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        if lane == 0usize && wave < 2usize {
            sh_fwht[wave] = f32::cast_from(q_sum);
        }
        sync_cube();
        if tid < 32usize {
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if tid == 0usize {
                act_q8_scales[out_blk] = d;
                act_q8_sums[out_blk] =
                    u32::reinterpret(i32::cast_from(sh_fwht[0usize] + sh_fwht[1usize]));
            }
            if (tid % 4usize) == 0usize {
                act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Low-VGPR Row-Quad `dp4a + Q8_1_BlockSum` Stage-1 kernel for `U3_SLICED` (`has_b1=true`) and `U2_I8` (`has_b1=false`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_rq_dp4a_blocksum_kernel(
    gate_b2: &[Vector<u32, Const<4>>],
    gate_b1: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_b2: &[Vector<u32, Const<4>>],
    up_b1: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[i32],
    top_idx: &[u32],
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
    #[comptime] has_b1: bool,
    #[comptime] act_type: u32,
) {
    let blk_x = CUBE_POS_X as usize;
    let tk = CUBE_POS_Y as usize;
    let ku = k_used as usize;
    let t = tk / ku;
    let exp = top_idx[tk] as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let bpr = (h as usize) / 32usize;
    let gb2_off = exp * (gu_b2_stride as usize);
    let gb1_off = exp * (gu_b1_stride as usize);
    let gsc_off = exp * (gu_sc_stride as usize);
    let x_qs_off = t * bpr * 2usize;
    let x_sc_off = t * bpr;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_aux = Shared::<[f32]>::new_slice(4usize);

    let mut rq_rel = wave;
    while rq_rel < 8usize {
        let row0 = blk_x * 32usize + rq_rel * 4usize;
        let rq = blk_x * 8usize + rq_rel;
        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let blk_off = rq * bpr + b_idx;
                let xd = x_q8_scales[x_sc_off + b_idx];
                let x_sum_f = f32::cast_from(x_q8_sums[x_sc_off + b_idx]);

                // Gate pass (skipped for ungated `act_type == 4`)
                if comptime!(act_type != 4u32) {
                    let mut d0 = 0i32;
                    let mut d1 = 0i32;
                    let mut d2 = 0i32;
                    let mut d3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        let v2 = gate_b2[gb2_off + blk_off * 2usize + half];
                        let w0 = v2.extract(0usize);
                        let w1 = v2.extract(1usize);
                        let w2 = v2.extract(2usize);
                        let w3 = v2.extract(3usize);
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh2 = (k4 * 8usize) as u32;
                            d0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, d0);
                            d1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, d1);
                            d2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh2)), xw, d2);
                            d3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh2)), xw, d3);
                        }
                    }
                    if comptime!(has_b1) {
                        d0 = d0 << 1i32;
                        d1 = d1 << 1i32;
                        d2 = d2 << 1i32;
                        d3 = d3 << 1i32;
                        let v1 = gate_b1[gb1_off + blk_off];
                        let m0 = v1.extract(0usize);
                        let m1 = v1.extract(1usize);
                        let m2 = v1.extract(2usize);
                        let m3 = v1.extract(3usize);
                        #[unroll]
                        for half in 0..2usize {
                            let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                            let hb = half * 16usize;
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh1 = (hb + k4 * 4usize) as u32;
                                d0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, d0);
                                d1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, d1);
                                d2 = dp4a(i32::reinterpret(spread_1bit_x4(m2 >> sh1)), xw, d2);
                                d3 = dp4a(i32::reinterpret(spread_1bit_x4(m3 >> sh1)), xw, d3);
                            }
                        }
                    }
                    let sp = gate_sc[gsc_off + blk_off];
                    let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 } * x_sum_f;
                    g0 = fma(unpack_ue5m3(sp) * xd, f32::cast_from(d0) - x_bias, g0);
                    g1 = fma(
                        unpack_ue5m3(sp >> 8u32) * xd,
                        f32::cast_from(d1) - x_bias,
                        g1,
                    );
                    g2 = fma(
                        unpack_ue5m3(sp >> 16u32) * xd,
                        f32::cast_from(d2) - x_bias,
                        g2,
                    );
                    g3 = fma(
                        unpack_ue5m3(sp >> 24u32) * xd,
                        f32::cast_from(d3) - x_bias,
                        g3,
                    );
                }

                // Up pass
                {
                    let mut d0 = 0i32;
                    let mut d1 = 0i32;
                    let mut d2 = 0i32;
                    let mut d3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        let v2 = up_b2[gb2_off + blk_off * 2usize + half];
                        let w0 = v2.extract(0usize);
                        let w1 = v2.extract(1usize);
                        let w2 = v2.extract(2usize);
                        let w3 = v2.extract(3usize);
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh2 = (k4 * 8usize) as u32;
                            d0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, d0);
                            d1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, d1);
                            d2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh2)), xw, d2);
                            d3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh2)), xw, d3);
                        }
                    }
                    if comptime!(has_b1) {
                        d0 = d0 << 1i32;
                        d1 = d1 << 1i32;
                        d2 = d2 << 1i32;
                        d3 = d3 << 1i32;
                        let v1 = up_b1[gb1_off + blk_off];
                        let m0 = v1.extract(0usize);
                        let m1 = v1.extract(1usize);
                        let m2 = v1.extract(2usize);
                        let m3 = v1.extract(3usize);
                        #[unroll]
                        for half in 0..2usize {
                            let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                            let hb = half * 16usize;
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh1 = (hb + k4 * 4usize) as u32;
                                d0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, d0);
                                d1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, d1);
                                d2 = dp4a(i32::reinterpret(spread_1bit_x4(m2 >> sh1)), xw, d2);
                                d3 = dp4a(i32::reinterpret(spread_1bit_x4(m3 >> sh1)), xw, d3);
                            }
                        }
                    }
                    let sp = up_sc[gsc_off + blk_off];
                    let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 } * x_sum_f;
                    u0 = fma(unpack_ue5m3(sp) * xd, f32::cast_from(d0) - x_bias, u0);
                    u1 = fma(
                        unpack_ue5m3(sp >> 8u32) * xd,
                        f32::cast_from(d1) - x_bias,
                        u1,
                    );
                    u2 = fma(
                        unpack_ue5m3(sp >> 16u32) * xd,
                        f32::cast_from(d2) - x_bias,
                        u2,
                    );
                    u3 = fma(
                        unpack_ue5m3(sp >> 24u32) * xd,
                        f32::cast_from(d3) - x_bias,
                        u3,
                    );
                }

                b_idx += stride;
            }
        }

        let sg0 = if comptime!(act_type != 4u32) {
            plane_sum(g0)
        } else {
            f32::new(0.0f32)
        };
        let sg1 = if comptime!(act_type != 4u32) {
            plane_sum(g1)
        } else {
            f32::new(0.0f32)
        };
        let sg2 = if comptime!(act_type != 4u32) {
            plane_sum(g2)
        } else {
            f32::new(0.0f32)
        };
        let sg3 = if comptime!(act_type != 4u32) {
            plane_sum(g3)
        } else {
            f32::new(0.0f32)
        };
        let su0 = plane_sum(u0);
        let su1 = plane_sum(u1);
        let su2 = plane_sum(u2);
        let su3 = plane_sum(u3);
        if lane == 0usize {
            let f_base = rq_rel * 4usize;
            sh_fwht[f_base] = select(
                row0 < dff_u,
                moe_act_val(sg0, su0, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 1usize] = select(
                row0 + 1usize < dff_u,
                moe_act_val(sg1, su1, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 2usize] = select(
                row0 + 2usize < dff_u,
                moe_act_val(sg2, su2, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 3usize] = select(
                row0 + 3usize < dff_u,
                moe_act_val(sg3, su3, alpha, limit, act_type),
                0.0f32,
            );
        }
        rq_rel += n_planes;
    }

    let out_blk = tk * (dff_u / 32usize) + blk_x;
    moe_sh_fwht32_to_q8_1_blocksum(
        &mut sh_fwht,
        &mut sh_aux,
        tid,
        out_blk,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
    );
}

/// Low-VGPR Row-Pair `dp4a + Q8_1_BlockSum` Stage-2 kernel for `U3_SLICED` (`has_b1=true`) and `U2_I8` (`has_b1=false`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_rp_dp4a_blocksum_kernel(
    down_b2: &[Vector<u32, Const<2>>],
    down_b1: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_b2_v2_stride: u32,
    dn_b1_v2_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_b1: bool,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let rp = (CUBE_POS_X * (CUBE_DIM_X / PLANE_DIM) + PLANE_POS) as usize;
    let t = CUBE_POS_Z as usize;
    let ku = k_used as usize;
    let h_u = h as usize;
    let bpr = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let s_sh = (sub * 16usize) as u32;
        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let b_idx = idx - slot * bpr;
            let tk = t * ku + slot;
            let tw = top_w[tk];
            if tw != 0.0f32 {
                let exp = top_idx[tk] as usize;
                let db2_off = exp * (dn_b2_v2_stride as usize);
                let db1_off = exp * (dn_b1_v2_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let act_qs_off = tk * bpr * 2usize;
                let act_sc_off = tk * bpr;

                let blk_off = rq * bpr + b_idx;
                let xv0 = act_q8_qs[act_qs_off + b_idx * 2usize];
                let xv1 = act_q8_qs[act_qs_off + b_idx * 2usize + 1usize];
                let mut dot_hi0 = 0i32;
                let mut dot_hi1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let v2 = down_b2[db2_off + (blk_off * 2usize + half) * 2usize + sub];
                    let w0 = v2.extract(0usize);
                    let w1 = v2.extract(1usize);
                    let xv = if half == 0usize { xv0 } else { xv1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh2 = (k4 * 8usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, dot_hi1);
                    }
                }
                let (dot0, dot1) = if comptime!(has_b1) {
                    let mut dot_lo0 = 0i32;
                    let mut dot_lo1 = 0i32;
                    let v1 = down_b1[db1_off + blk_off * 2usize + sub];
                    let m0 = v1.extract(0usize);
                    let m1 = v1.extract(1usize);
                    #[unroll]
                    for half in 0..2usize {
                        let xv = if half == 0usize { xv0 } else { xv1 };
                        let hb = half * 16usize;
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh1 = (hb + k4 * 4usize) as u32;
                            dot_lo0 =
                                dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, dot_lo0);
                            dot_lo1 =
                                dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, dot_lo1);
                        }
                    }
                    ((dot_hi0 << 1i32) + dot_lo0, (dot_hi1 << 1i32) + dot_lo1)
                } else {
                    (dot_hi0, dot_hi1)
                };
                let sp = down_sc[dsc_off + blk_off];
                let ws0 = tw * unpack_ue5m3(sp >> s_sh);
                let ws1 = tw * unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = act_q8_scales[act_sc_off + b_idx];
                let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 }
                    * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                total0 = fma(ws0 * xd, f32::cast_from(dot0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(dot1) - x_bias, total1);
            }
            idx += stride;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Coalesced Row-Quad `dp4a + Q8_1_BlockSum` Stage-2 kernel for `U3_SLICED` (`has_b1=true`) and `U2_I8` (`has_b1=false`).
///
/// Reads native 4-row `Vector<u32, 4>` weight blocks with zero stride waste and eliminates `idx / bpr`
/// integer division via a uniform outer `slot` loop (with 2-slot half-wave splitting when `bpr <= 16`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_rq_dp4a_blocksum_kernel(
    down_b2: &[Vector<u32, Const<4>>],
    down_b1: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_b2_v4_stride: u32,
    dn_b1_v4_stride: u32,
    dn_sc_stride: u32,
    cubes_x: u32,
    #[comptime] has_b1: bool,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Z as usize;
    let ku = k_used as usize;
    let h_u = h as usize;
    let bpr = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let row0 = rq * 4usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        let two_per_wave = bpr <= 16usize && stride == 32usize;
        let slot_step = if two_per_wave { 2usize } else { 1usize };
        let lane_b = if two_per_wave { lane & 15usize } else { lane };
        let b_step = if two_per_wave { 16usize } else { stride };
        let rq_bpr = rq * bpr;

        let mut slot_base = 0usize;
        while slot_base < ku {
            let slot = if two_per_wave {
                slot_base + (lane >> 4usize)
            } else {
                slot_base
            };
            if slot < ku {
                let tk = t * ku + slot;
                let tw = top_w[tk];
                if tw != 0.0f32 {
                    let exp = top_idx[tk] as usize;
                    let db2_off = exp * (dn_b2_v4_stride as usize);
                    let db1_off = exp * (dn_b1_v4_stride as usize);
                    let dsc_off = exp * (dn_sc_stride as usize);
                    let act_qs_off = tk * bpr * 2usize;
                    let act_sc_off = tk * bpr;
                    let x_bias_mul = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 };

                    let mut b_idx = lane_b;
                    while b_idx < bpr {
                        let blk_off = rq_bpr + b_idx;
                        let mut d0 = 0i32;
                        let mut d1 = 0i32;
                        let mut d2 = 0i32;
                        let mut d3 = 0i32;
                        #[unroll]
                        for half in 0..2usize {
                            let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                            let v2 = down_b2[db2_off + blk_off * 2usize + half];
                            let w0 = v2.extract(0usize);
                            let w1 = v2.extract(1usize);
                            let w2 = v2.extract(2usize);
                            let w3 = v2.extract(3usize);
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh2 = (k4 * 8usize) as u32;
                                d0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, d0);
                                d1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, d1);
                                d2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh2)), xw, d2);
                                d3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh2)), xw, d3);
                            }
                        }
                        if comptime!(has_b1) {
                            d0 = d0 << 1i32;
                            d1 = d1 << 1i32;
                            d2 = d2 << 1i32;
                            d3 = d3 << 1i32;
                            let v1 = down_b1[db1_off + blk_off];
                            let m0 = v1.extract(0usize);
                            let m1 = v1.extract(1usize);
                            let m2 = v1.extract(2usize);
                            let m3 = v1.extract(3usize);
                            #[unroll]
                            for half in 0..2usize {
                                let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                                let hb = half * 16usize;
                                #[unroll]
                                for k4 in 0..4usize {
                                    let xw = i32::reinterpret(xv.extract(k4));
                                    let sh1 = (hb + k4 * 4usize) as u32;
                                    d0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, d0);
                                    d1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, d1);
                                    d2 = dp4a(i32::reinterpret(spread_1bit_x4(m2 >> sh1)), xw, d2);
                                    d3 = dp4a(i32::reinterpret(spread_1bit_x4(m3 >> sh1)), xw, d3);
                                }
                            }
                        }
                        let sp = down_sc[dsc_off + blk_off];
                        let tw_xd = tw * act_q8_scales[act_sc_off + b_idx];
                        let x_bias = x_bias_mul * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                        total0 = fma(
                            tw_xd * unpack_ue5m3(sp),
                            f32::cast_from(d0) - x_bias,
                            total0,
                        );
                        total1 = fma(
                            tw_xd * unpack_ue5m3(sp >> 8u32),
                            f32::cast_from(d1) - x_bias,
                            total1,
                        );
                        total2 = fma(
                            tw_xd * unpack_ue5m3(sp >> 16u32),
                            f32::cast_from(d2) - x_bias,
                            total2,
                        );
                        total3 = fma(
                            tw_xd * unpack_ue5m3(sp >> 24u32),
                            f32::cast_from(d3) - x_bias,
                            total3,
                        );
                        b_idx += b_step;
                    }
                }
            }
            slot_base += slot_step;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize] * sg
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize] * sg
            } else {
                r3
            };
        }
    }
}

/// Wave32 Row-Pair `dp4a + Q8_1_BlockSum` Stage-1 kernel for `U_PROG24` MoE (zero `dp4a(ones, xw)`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[i32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
    act_rot_f32: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    gu_bp_v2_stride: u32,
    gu_sc_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_type: u32,
    #[comptime] write_f32_rot: bool,
) {
    let blk_x = CUBE_POS_X as usize;
    let tk = CUBE_POS_Y as usize;
    let ku = k_used as usize;
    let t = tk / ku;
    let exp = top_idx[tk] as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let bpr = (h as usize) / 32usize;
    let gbp_off = exp * (gu_bp_v2_stride as usize);
    let gsc_off = exp * (gu_sc_stride as usize);
    let x_qs_off = t * bpr * 2usize;
    let x_sc_off = t * bpr;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_aux = Shared::<[f32]>::new_slice(4usize);

    let mut rq_rel = wave;
    while rq_rel < 8usize {
        let rq = blk_x * 8usize + rq_rel;
        let row0 = rq * 4usize;
        let r0 = if row0 < dff_u { row0 } else { 0usize };
        let r1 = if row0 + 1usize < dff_u {
            row0 + 1usize
        } else {
            r0
        };
        let r2 = if row0 + 2usize < dff_u {
            row0 + 2usize
        } else {
            r0
        };
        let r3 = if row0 + 3usize < dff_u {
            row0 + 3usize
        } else {
            r0
        };
        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let xd = x_q8_scales[x_sc_off + b_idx];
                let x_bias = 7.5f32 * f32::cast_from(x_q8_sums[x_sc_off + b_idx]);
                let xv0 = x_q8_qs[x_qs_off + b_idx * 2usize];
                let xv1 = x_q8_qs[x_qs_off + b_idx * 2usize + 1usize];
                let usp = up_sc[gsc_off + rq * bpr + b_idx];

                // Gate pair (r0, r1) & (r2, r3) with linearity-split hi/lo (skipped for ungated `act_type == 4`)
                if comptime!(act_type != 4u32) {
                    let gsp = gate_sc[gsc_off + rq * bpr + b_idx];
                    #[unroll]
                    for sub_pair in 0..2usize {
                        let ra = if sub_pair == 0usize { r0 } else { r2 };
                        let rb = if sub_pair == 0usize { r1 } else { r3 };
                        let oa = gbp_off + ra * bpr + b_idx;
                        let ob = gbp_off + rb * bpr + b_idx;
                        let mut d_hi0 = 0i32;
                        let mut d_hi1 = 0i32;
                        let hwa = gate_hi[oa];
                        let hwb = gate_hi[ob];
                        #[unroll]
                        for half in 0..2usize {
                            let ha = hwa.extract(half);
                            let hb = hwb.extract(half);
                            let xv = if half == 0usize { xv0 } else { xv1 };
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh = (k4 * 8usize) as u32;
                                d_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(ha >> sh)), xw, d_hi0);
                                d_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(hb >> sh)), xw, d_hi1);
                            }
                        }
                        let mut d_lo0 = 0i32;
                        let mut d_lo1 = 0i32;
                        let lwa = gate_lo[oa];
                        let lwb = gate_lo[ob];
                        #[unroll]
                        for half in 0..2usize {
                            let la = lwa.extract(half);
                            let lb = lwb.extract(half);
                            let xv = if half == 0usize { xv0 } else { xv1 };
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh = (k4 * 8usize) as u32;
                                d_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(la >> sh)), xw, d_lo0);
                                d_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(lb >> sh)), xw, d_lo1);
                            }
                        }
                        let da = (d_hi0 << 2i32) + d_lo0;
                        let db = (d_hi1 << 2i32) + d_lo1;
                        let sh_s = (sub_pair * 16usize) as u32;
                        let sa = unpack_ue5m3(gsp >> sh_s);
                        let sb = unpack_ue5m3(gsp >> (sh_s + 8u32));
                        if sub_pair == 0usize {
                            g0 = fma(sa * xd, f32::cast_from(da) - x_bias, g0);
                            g1 = fma(sb * xd, f32::cast_from(db) - x_bias, g1);
                        } else {
                            g2 = fma(sa * xd, f32::cast_from(da) - x_bias, g2);
                            g3 = fma(sb * xd, f32::cast_from(db) - x_bias, g3);
                        }
                    }
                }

                // Up pair (r0, r1) & (r2, r3) with linearity-split hi/lo
                #[unroll]
                for sub_pair in 0..2usize {
                    let ra = if sub_pair == 0usize { r0 } else { r2 };
                    let rb = if sub_pair == 0usize { r1 } else { r3 };
                    let oa = gbp_off + ra * bpr + b_idx;
                    let ob = gbp_off + rb * bpr + b_idx;
                    let mut d_hi0 = 0i32;
                    let mut d_hi1 = 0i32;
                    let hwa = up_hi[oa];
                    let hwb = up_hi[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let ha = hwa.extract(half);
                        let hb = hwb.extract(half);
                        let xv = if half == 0usize { xv0 } else { xv1 };
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(ha >> sh)), xw, d_hi0);
                            d_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(hb >> sh)), xw, d_hi1);
                        }
                    }
                    let mut d_lo0 = 0i32;
                    let mut d_lo1 = 0i32;
                    let lwa = up_lo[oa];
                    let lwb = up_lo[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let la = lwa.extract(half);
                        let lb = lwb.extract(half);
                        let xv = if half == 0usize { xv0 } else { xv1 };
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(la >> sh)), xw, d_lo0);
                            d_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(lb >> sh)), xw, d_lo1);
                        }
                    }
                    let da = (d_hi0 << 2i32) + d_lo0;
                    let db = (d_hi1 << 2i32) + d_lo1;
                    let sh_s = (sub_pair * 16usize) as u32;
                    let sa = unpack_ue5m3(usp >> sh_s);
                    let sb = unpack_ue5m3(usp >> (sh_s + 8u32));
                    if sub_pair == 0usize {
                        u0 = fma(sa * xd, f32::cast_from(da) - x_bias, u0);
                        u1 = fma(sb * xd, f32::cast_from(db) - x_bias, u1);
                    } else {
                        u2 = fma(sa * xd, f32::cast_from(da) - x_bias, u2);
                        u3 = fma(sb * xd, f32::cast_from(db) - x_bias, u3);
                    }
                }
                b_idx += stride;
            }
        }

        let sg0 = if comptime!(act_type != 4u32) {
            plane_sum(g0)
        } else {
            f32::new(0.0f32)
        };
        let sg1 = if comptime!(act_type != 4u32) {
            plane_sum(g1)
        } else {
            f32::new(0.0f32)
        };
        let sg2 = if comptime!(act_type != 4u32) {
            plane_sum(g2)
        } else {
            f32::new(0.0f32)
        };
        let sg3 = if comptime!(act_type != 4u32) {
            plane_sum(g3)
        } else {
            f32::new(0.0f32)
        };
        let su0 = plane_sum(u0);
        let su1 = plane_sum(u1);
        let su2 = plane_sum(u2);
        let su3 = plane_sum(u3);
        if lane == 0usize {
            let f_base = rq_rel * 4usize;
            sh_fwht[f_base] = select(
                row0 < dff_u,
                moe_act_val(sg0, su0, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 1usize] = select(
                row0 + 1usize < dff_u,
                moe_act_val(sg1, su1, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 2usize] = select(
                row0 + 2usize < dff_u,
                moe_act_val(sg2, su2, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 3usize] = select(
                row0 + 3usize < dff_u,
                moe_act_val(sg3, su3, alpha, limit, act_type),
                0.0f32,
            );
        }
        rq_rel += n_planes;
    }

    let out_blk = tk * (dff_u / 32usize) + blk_x;
    if comptime!(write_f32_rot) {
        sync_cube();
        if PLANE_POS == 0u32 {
            let lane_out = UNIT_POS_PLANE as usize;
            let active = lane_out < 32usize;
            let mut v = select(active, sh_fwht[select(active, lane_out, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((lane_out & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((lane_out & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((lane_out & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((lane_out & 8usize) != 0usize, p8 - v, v + p8);
            let p16 = plane_shuffle_xor(v, 16u32);
            v = select((lane_out & 16usize) != 0usize, p16 - v, v + p16);
            if active {
                act_rot_f32[out_blk * 32usize + lane_out] = v * 0.176_776_7_f32;
            }
        }
    } else {
        moe_sh_fwht32_to_q8_1_blocksum(
            &mut sh_fwht,
            &mut sh_aux,
            tid,
            out_blk,
            act_q8_qs,
            act_q8_scales,
            act_q8_sums,
        );
    }
}

/// Wave32 Row-Pair `dp4a + Q8_1_BlockSum` Stage-2 kernel for `U_PROG24` MoE (zero `dp4a(ones, xw)`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_bp_v2_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
    #[comptime] pair_two: bool,
) {
    let rp = (CUBE_POS_X * (CUBE_DIM_X / PLANE_DIM) + PLANE_POS) as usize;
    let t = CUBE_POS_Z as usize;
    let ku = k_used as usize;
    let h_u = h as usize;
    let bpr = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row0 + 1usize < h_u {
            row0 + 1usize
        } else {
            row0
        };
        let s_sh = (sub * 16usize) as u32;
        if comptime!(pair_two) {
            let half_w = lane / 16usize;
            let b_idx = lane % 16usize;
            let mut slot_p = 0usize;
            while slot_p < ku {
                let slot = slot_p + half_w;
                let tk = t * ku + slot;
                let tw = top_w[tk];
                if tw != 0.0f32 {
                    let exp = top_idx[tk] as usize;
                    let dbp_off = exp * (dn_bp_v2_stride as usize);
                    let dsc_off = exp * (dn_sc_stride as usize);
                    let o0 = dbp_off + row0 * bpr;
                    let o1 = dbp_off + r1 * bpr;
                    let act_qs_off = tk * bpr * 2usize;
                    let act_sc_off = tk * bpr;
                    let xv0 = act_q8_qs[act_qs_off + b_idx * 2usize];
                    let xv1 = act_q8_qs[act_qs_off + b_idx * 2usize + 1usize];

                    let mut dot_hi0 = 0i32;
                    let mut dot_hi1 = 0i32;
                    let hv0 = down_hi[o0 + b_idx];
                    let hv1 = down_hi[o1 + b_idx];
                    #[unroll]
                    for half in 0..2usize {
                        let h0 = hv0.extract(half);
                        let h1 = hv1.extract(half);
                        let xv = if half == 0usize { xv0 } else { xv1 };
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                            dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                        }
                    }
                    let mut dot_lo0 = 0i32;
                    let mut dot_lo1 = 0i32;
                    let lv0 = down_lo[o0 + b_idx];
                    let lv1 = down_lo[o1 + b_idx];
                    #[unroll]
                    for half in 0..2usize {
                        let l0 = lv0.extract(half);
                        let l1 = lv1.extract(half);
                        let xv = if half == 0usize { xv0 } else { xv1 };
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                            dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                        }
                    }
                    let dot0 = (dot_hi0 << 2i32) + dot_lo0;
                    let dot1 = (dot_hi1 << 2i32) + dot_lo1;
                    let sp = down_sc[dsc_off + rq * bpr + b_idx];
                    let ws0 = tw * unpack_ue5m3(sp >> s_sh);
                    let ws1 = tw * unpack_ue5m3(sp >> (s_sh + 8u32));
                    let xd = act_q8_scales[act_sc_off + b_idx];
                    let x_bias = 7.5f32 * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                    total0 = fma(ws0 * xd, f32::cast_from(dot0) - x_bias, total0);
                    total1 = fma(ws1 * xd, f32::cast_from(dot1) - x_bias, total1);
                }
                slot_p += 2usize;
            }
        } else {
            let mut slot = 0usize;
            while slot < ku {
                let tk = t * ku + slot;
                let tw = top_w[tk];
                if tw != 0.0f32 {
                    let exp = top_idx[tk] as usize;
                    let dbp_off = exp * (dn_bp_v2_stride as usize);
                    let dsc_off = exp * (dn_sc_stride as usize);
                    let o0 = dbp_off + row0 * bpr;
                    let o1 = dbp_off + r1 * bpr;
                    let act_qs_off = tk * bpr * 2usize;
                    let act_sc_off = tk * bpr;
                    let mut b_idx = lane;
                    while b_idx < bpr {
                        let xv0 = act_q8_qs[act_qs_off + b_idx * 2usize];
                        let xv1 = act_q8_qs[act_qs_off + b_idx * 2usize + 1usize];

                        let mut dot_hi0 = 0i32;
                        let mut dot_hi1 = 0i32;
                        let hv0 = down_hi[o0 + b_idx];
                        let hv1 = down_hi[o1 + b_idx];
                        #[unroll]
                        for half in 0..2usize {
                            let h0 = hv0.extract(half);
                            let h1 = hv1.extract(half);
                            let xv = if half == 0usize { xv0 } else { xv1 };
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh = (k4 * 8usize) as u32;
                                dot_hi0 =
                                    dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                                dot_hi1 =
                                    dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                            }
                        }
                        let mut dot_lo0 = 0i32;
                        let mut dot_lo1 = 0i32;
                        let lv0 = down_lo[o0 + b_idx];
                        let lv1 = down_lo[o1 + b_idx];
                        #[unroll]
                        for half in 0..2usize {
                            let l0 = lv0.extract(half);
                            let l1 = lv1.extract(half);
                            let xv = if half == 0usize { xv0 } else { xv1 };
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh = (k4 * 8usize) as u32;
                                dot_lo0 =
                                    dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                                dot_lo1 =
                                    dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                            }
                        }
                        let dot0 = (dot_hi0 << 2i32) + dot_lo0;
                        let dot1 = (dot_hi1 << 2i32) + dot_lo1;
                        let sp = down_sc[dsc_off + rq * bpr + b_idx];
                        let ws0 = tw * unpack_ue5m3(sp >> s_sh);
                        let ws1 = tw * unpack_ue5m3(sp >> (s_sh + 8u32));
                        let xd = act_q8_scales[act_sc_off + b_idx];
                        let x_bias = 7.5f32 * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                        total0 = fma(ws0 * xd, f32::cast_from(dot0) - x_bias, total0);
                        total1 = fma(ws1 * xd, f32::cast_from(dot1) - x_bias, total1);
                        b_idx += stride;
                    }
                }
                slot += 1usize;
            }
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U_PROG24` MoE (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_blocksum(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_v2_stride = d_ff.div_ceil(4) * 4 * (h / 32);
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_v2_stride = h.div_ceil(4) * 4 * (d_ff / 32);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    let pair_two = dev.has_fixed_plane_dim(32) && (d_ff / 32) == 16 && k_used.is_multiple_of(2);
    unsafe {
        moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_v2_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_type,
            false,
        );
        moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_v2_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            pair_two,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Standalone Stage-1 `U_PROG24` `dp4a + Q8_1_BlockSum` emitting rotated FP32 activations
/// (`FWHT_32`) into `act_rot_f32` for mixed `DQ4 gate/up + DQ3/DQ2 down` MoE layers.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_q8_1_blocksum_f32_rot(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_rot_f32: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        dev.has_fixed_plane_dim(32)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4),
        "moe_stage1_uprog24_q8_1_blocksum_f32_rot requires fixed Wave32, h%32==0, d_ff%32==0, vec2 weights, vec4 q8_1"
    );
    let gu_bp_v2_stride = d_ff.div_ceil(4) * 4 * (h / 32);
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let s1_cdim = dev.cube_dim_1d(256).max(32);
    unsafe {
        moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_idx.as_arg(),
            act_rot_f32.as_arg(),
            top_idx.as_arg(),
            act_rot_f32.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_v2_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_type,
            true,
        );
    }
    dev.record_launch();
}

/// Standalone Stage-2 `U_PROG24` `dp4a + Q8_1_BlockSum` weighted MoE down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_q8_1_blocksum(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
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
            && dev.plane_size_min >= 16
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage2_uprog24_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let dn_bp_v2_stride = h.div_ceil(4) * 4 * (d_ff / 32);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    let pair_two = dev.has_fixed_plane_dim(32) && (d_ff / 32) == 16 && k_used.is_multiple_of(2);
    unsafe {
        moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_v2_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            pair_two,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_rp_q8_1_blocksum_inner(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && down_b2.len.is_multiple_of(2)
            && (!has_b1 || down_b1.len.is_multiple_of(2))
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage2_rp_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2/vec4 alignment"
    );
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    if down_b2.len.is_multiple_of(4)
        && (!has_b1 || down_b1.len.is_multiple_of(4))
        && std::env::var_os("DUBU_MOE_S2_RQ").is_some()
    {
        let dn_b1_v4_stride = if has_b1 { dn_sc_stride } else { 0 };
        let dn_b2_v4_stride = dn_sc_stride * 2;
        let row_quads = h.div_ceil(4);
        let plane_dim = dev.profile.plane_dim.max(1);
        let cdim = dev.cube_dim_1d(128).max(plane_dim);
        let planes_per_cube = (cdim / plane_dim).max(1);
        let total_cubes = (row_quads as u32).div_ceil(planes_per_cube).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            moe_down_rq_dp4a_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, batch as u32),
                CubeDim::new_1d(cdim),
                down_b2.as_vec4_arg(),
                down_b1.as_vec4_arg(),
                down_sc.as_arg(),
                act_q8_qs.as_vec4_arg(),
                act_q8_scales.as_arg(),
                act_q8_sums.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                sh_gate_buf.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_b2_v4_stride as u32,
                dn_b1_v4_stride as u32,
                dn_sc_stride as u32,
                cubes_x,
                has_b1,
                has_shared,
                has_shared_gate,
            );
        }
        dev.record_launch();
        return;
    }
    let dn_b1_v2_stride = if has_b1 { dn_sc_stride * 2 } else { 0 };
    let dn_b2_v2_stride = dn_sc_stride * 4;
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, s2_cy) = rp_dp4a_grid(dev, row_pairs);
    assert_eq!(s2_cy, 1, "moe_stage2_rp_q8_1_blocksum expects s2_cy == 1");
    unsafe {
        moe_down_rp_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_b2.as_vec2_arg(),
            down_b1.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_v2_stride as u32,
            dn_b1_v2_stride as u32,
            dn_sc_stride as u32,
            has_b1,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
}

/// Standalone Stage-2 Row-Pair `dp4a + Q8_1_BlockSum` down-projection for `U3_SLICED` (`3.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced_q8_1_blocksum(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        true,
    );
}

/// Standalone Stage-2 Row-Pair `dp4a + Q8_1_BlockSum` down-projection for `U2_I8` (`2.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8_q8_1_blocksum(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b2,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_rq_dp4a_q8_1_blocksum_inner(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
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
    act_type: u32,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && (!has_b1 || (gate_b1.len.is_multiple_of(4) && up_b1.len.is_multiple_of(4)))
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage1_rq_dp4a_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec4 alignment"
    );
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    unsafe {
        moe_gate_up_swiglu_rq_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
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
            has_b1,
            act_type,
        );
    }
    dev.record_launch();
}

/// Standalone Stage-1 Row-Quad `dp4a + Q8_1_BlockSum` gate+up+act kernel for `U3_SLICED` (`3.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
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
    act_type: u32,
) {
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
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
        act_type,
        true,
    );
}

/// Standalone Stage-1 Row-Quad `dp4a + Q8_1_BlockSum` gate+up+act kernel for `U2_I8` (`2.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_dp4a_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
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
    act_type: u32,
) {
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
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
        act_type,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_forward_rq_q8_1_blocksum_inner(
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
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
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
        act_type,
        has_b1,
    );
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        has_b1,
    );
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U3_SLICED` (`3.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced_q8_1_blocksum(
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
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        down_b2,
        down_b1,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        true,
    );
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U2_I8` (`2.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        down_b2,
        down_b2,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        false,
    );
}
