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
use super::uprog24_vec::*;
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
use crate::backend::{GpuBuffer, UmaDevice};
use crate::deltanet::shuffle_sum_16;
use crate::uma_quant_kernels::{unpack_ue5m3, uprog24_draft_u8x4, uprog24_u8x4};

/// Wave16-invariant native `dp4a` Stage 1 (`gate` + `up` + `SwiGLU` + fused block-32 FWHT + `Q8_1`) for `U_PROG24` MoE.
/// `CubeCount = (d_ff/32, k_used, batch)`, `CubeDim = 128` (8 logical Wave16s × 4 rows = 32 rows/WG).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_w16_dp4a_kernel(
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
            let xq0 = x_q8_qs[xb * 2usize];
            let xq1 = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];

            let mut sx_i = 0i32;
            #[unroll]
            for k4 in 0..4usize {
                sx_i = dp4a(ones, i32::reinterpret(xq0.extract(k4)), sx_i);
                sx_i = dp4a(ones, i32::reinterpret(xq1.extract(k4)), sx_i);
            }
            let x_bias = 7.5f32 * f32::cast_from(sx_i);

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
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                g0 = fma(gs0 * xd, f32::cast_from(d0) - x_bias, g0);
                g1 = fma(gs1 * xd, f32::cast_from(d1) - x_bias, g1);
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
                        d2 = dp4a(uprog24_u8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_u8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                g2 = fma(gs2 * xd, f32::cast_from(d2) - x_bias, g2);
                g3 = fma(gs3 * xd, f32::cast_from(d3) - x_bias, g3);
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
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                u0 = fma(us0 * xd, f32::cast_from(d0) - x_bias, u0);
                u1 = fma(us1 * xd, f32::cast_from(d1) - x_bias, u1);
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
                        d2 = dp4a(uprog24_u8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_u8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                u2 = fma(us2 * xd, f32::cast_from(d2) - x_bias, u2);
                u3 = fma(us3 * xd, f32::cast_from(d3) - x_bias, u3);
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
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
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
#[cube(launch_unchecked)]
pub(super) fn moe_down_weighted_uprog24_w16_dp4a_kernel(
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
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                let x_bias = 7.5f32 * f32::cast_from(sx_i);
                total0 = fma(ws0 * xd, f32::cast_from(d0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(d1) - x_bias, total1);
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
            f32::new(1.0f32)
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

/// Expert-tiled `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`) for `U_PROG24` MoE prefill/verify (`batch >= 2`).
/// Processes 32 rows (`8` Wave16s × 4 rows) per cube across up to 4 active tokens per tile pass, reusing every weight load
/// across tokens and emitting `(act_q8_qs, act_q8_scales)` directly with zero intermediate FP32 round-trip.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel(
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

                let xq0a = x_q8_qs[(xb0_base + b_idx) * 2usize];
                let xq0b = x_q8_qs[(xb0_base + b_idx) * 2usize + 1usize];
                let xd0 = x_q8_scales[xb0_base + b_idx];
                let xq1a = x_q8_qs[(xb1_base + b_idx) * 2usize];
                let xq1b = x_q8_qs[(xb1_base + b_idx) * 2usize + 1usize];
                let xd1 = x_q8_scales[xb1_base + b_idx];
                let xq2a = x_q8_qs[(xb2_base + b_idx) * 2usize];
                let xq2b = x_q8_qs[(xb2_base + b_idx) * 2usize + 1usize];
                let xd2 = x_q8_scales[xb2_base + b_idx];
                let xq3a = x_q8_qs[(xb3_base + b_idx) * 2usize];
                let xq3b = x_q8_qs[(xb3_base + b_idx) * 2usize + 1usize];
                let xd3 = x_q8_scales[xb3_base + b_idx];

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
                let xb0 = 7.5f32 * f32::cast_from(sx0);
                let xb1 = 7.5f32 * f32::cast_from(sx1);
                let xb2 = 7.5f32 * f32::cast_from(sx2);
                let xb3 = 7.5f32 * f32::cast_from(sx3);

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
                            let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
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
                    g0_0 = fma(gs0 * xd0, f32::cast_from(dg0) - xb0, g0_0);
                    g0_1 = fma(gs0 * xd1, f32::cast_from(dg1) - xb1, g0_1);
                    g0_2 = fma(gs0 * xd2, f32::cast_from(dg2) - xb2, g0_2);
                    g0_3 = fma(gs0 * xd3, f32::cast_from(dg3) - xb3, g0_3);
                    g1_0 = fma(gs1 * xd0, f32::cast_from(dh0) - xb0, g1_0);
                    g1_1 = fma(gs1 * xd1, f32::cast_from(dh1) - xb1, g1_1);
                    g1_2 = fma(gs1 * xd2, f32::cast_from(dh2) - xb2, g1_2);
                    g1_3 = fma(gs1 * xd3, f32::cast_from(dh3) - xb3, g1_3);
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
                            let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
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
                    u0_0 = fma(us0 * xd0, f32::cast_from(du0) - xb0, u0_0);
                    u0_1 = fma(us0 * xd1, f32::cast_from(du1) - xb1, u0_1);
                    u0_2 = fma(us0 * xd2, f32::cast_from(du2) - xb2, u0_2);
                    u0_3 = fma(us0 * xd3, f32::cast_from(du3) - xb3, u0_3);
                    u1_0 = fma(us1 * xd0, f32::cast_from(dv0) - xb0, u1_0);
                    u1_1 = fma(us1 * xd1, f32::cast_from(dv1) - xb1, u1_1);
                    u1_2 = fma(us1 * xd2, f32::cast_from(dv2) - xb2, u1_2);
                    u1_3 = fma(us1 * xd3, f32::cast_from(dv3) - xb3, u1_3);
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
            let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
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
#[cube(launch_unchecked)]
pub(super) fn moe_down_uprog24_tiled_dp4a_kernel(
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
                        let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                        let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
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
                let xb0 = 7.5f32 * f32::cast_from(sx0);
                let xb1 = 7.5f32 * f32::cast_from(sx1);
                let xb2 = 7.5f32 * f32::cast_from(sx2);
                let xb3 = 7.5f32 * f32::cast_from(sx3);
                a0_0 = fma(s0 * xd0, f32::cast_from(d0_0) - xb0, a0_0);
                a0_1 = fma(s0 * xd1, f32::cast_from(d0_1) - xb1, a0_1);
                a0_2 = fma(s0 * xd2, f32::cast_from(d0_2) - xb2, a0_2);
                a0_3 = fma(s0 * xd3, f32::cast_from(d0_3) - xb3, a0_3);
                a1_0 = fma(s1 * xd0, f32::cast_from(d1_0) - xb0, a1_0);
                a1_1 = fma(s1 * xd1, f32::cast_from(d1_1) - xb1, a1_1);
                a1_2 = fma(s1 * xd2, f32::cast_from(d1_2) - xb2, a1_2);
                a1_3 = fma(s1 * xd3, f32::cast_from(d1_3) - xb3, a1_3);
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

/// Self-draft `2.25 bpw` (`plane_hi` only) `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel(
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
            let xq0 = x_q8_qs[xb * 2usize];
            let xq1 = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];

            let mut sx_i = 0i32;
            #[unroll]
            for k4 in 0..4usize {
                sx_i = dp4a(ones, i32::reinterpret(xq0.extract(k4)), sx_i);
                sx_i = dp4a(ones, i32::reinterpret(xq1.extract(k4)), sx_i);
            }
            let x_bias = 6.0f32 * f32::cast_from(sx_i);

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
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                g0 = fma(gs0 * xd, f32::cast_from(d0) - x_bias, g0);
                g1 = fma(gs1 * xd, f32::cast_from(d1) - x_bias, g1);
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
                        d2 = dp4a(uprog24_draft_u8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_u8x4(h3 >> sh8), xw, d3);
                    }
                }
                g2 = fma(gs2 * xd, f32::cast_from(d2) - x_bias, g2);
                g3 = fma(gs3 * xd, f32::cast_from(d3) - x_bias, g3);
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
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                u0 = fma(us0 * xd, f32::cast_from(d0) - x_bias, u0);
                u1 = fma(us1 * xd, f32::cast_from(d1) - x_bias, u1);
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
                        d2 = dp4a(uprog24_draft_u8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_u8x4(h3 >> sh8), xw, d3);
                    }
                }
                u2 = fma(us2 * xd, f32::cast_from(d2) - x_bias, u2);
                u3 = fma(us3 * xd, f32::cast_from(d3) - x_bias, u3);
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
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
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
#[cube(launch_unchecked)]
pub(super) fn moe_down_weighted_uprog24_draft_w16_dp4a_kernel(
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
                let hv1 = down_hi[bp_base + o1 + b_idx];

                let mut d0 = 0i32;
                let mut d1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let h1 = hv1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        sx_i = dp4a(ones, xw, sx_i);
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                let x_bias = 6.0f32 * f32::cast_from(sx_i);
                total0 = fma(ws0 * xd, f32::cast_from(d0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(d1) - x_bias, total1);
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
            f32::new(1.0f32)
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

/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`), supporting fused FWHT,
/// draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_ex(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        fuse_fwht,
    );
}

/// Stage 1 for `U_PROG24` MoE with selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU),
/// supporting fused FWHT, draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_act(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
    draft_hi_only: bool,
) {
    let want_fwht = act_rot_scratch.is_some();
    let fused = if let Some(rot) = act_rot_scratch {
        let can_wmma = !draft_hi_only
            && batch >= moe_wmma_min_batch()
            && dev.supports_cmma_f16_f32
            && dev.profile.plane_dim == 32
            && h.is_multiple_of(128)
            && d_ff.is_multiple_of(64)
            && x_rot.len.is_multiple_of(4);
        let can_sparse = act_kind != 4u32
            && !draft_hi_only
            && batch >= 2
            && batch < moe_wmma_min_batch()
            && dev.profile.plane_dim == 32
            && dev.cube_dim_1d(256) >= 32
            && d_ff.is_multiple_of(32);
        let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
        let n_experts = gate_sc.len / gu_sc_stride.max(1);
        let can_tiled_vec2 = act_kind != 4u32
            && !draft_hi_only
            && !can_sparse
            && !can_wmma
            && !dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let can_w16 = act_kind != 4u32
            && !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && !dev.has_fixed_plane_dim(32)
            && dev.plane_size_min >= 16
            && dev.profile.plane_dim != 64
            && d_ff.is_multiple_of(32);
        let can_vec4 = !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && !can_w16
            && dev.has_fixed_plane_dim(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let will_fuse = want_fwht && (can_wmma || can_sparse || can_w16 || can_vec4);
        moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            tile_scratch,
            false,
            if will_fuse { rot } else { act_scratch },
            batch,
            h,
            d_ff,
            k_used,
            act_kind,
            p0,
            p1,
            draft_hi_only,
            will_fuse,
        );
        if !will_fuse {
            crate::uma_quant_kernels::fwht_rows_block32(
                dev,
                act_scratch,
                rot,
                batch * k_used * d_ff,
            );
        }
        return;
    } else {
        false
    };
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        act_kind,
        p0,
        p1,
        draft_hi_only,
        fused,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_with_tiles(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    act_kind: u32,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage1_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let n_experts = (gate_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        let do_fuse = fuse_fwht && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        let n_experts = (gate_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        unsafe {
            moe_gate_up_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return;
    }
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if act_kind != 4u32
        && !draft_hi_only
        && !fuse_fwht
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
    {
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc)
            }
        };
        unsafe {
            moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                top_idx.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                n_slots as u32,
                k_used as u32,
                n_experts as u32,
            );
            moe_gate_up_swiglu_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    if act_kind != 4u32
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && !dev.has_fixed_plane_dim(32)
        && dev.plane_size_min >= 16
        && dev.profile.plane_dim != 64
        && (!fuse_fwht || d_ff.is_multiple_of(32))
    {
        let cubes_x = d_ff.div_ceil(32) as u32;
        unsafe {
            moe_gate_up_swiglu_uprog24_w16_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return;
    }
    if x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let do_fuse = fuse_fwht && dev.has_fixed_plane_dim(32) && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = d_ff.div_ceil(4) as u32;
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            rq_count.div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_swiglu_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_gate_up_swiglu_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(4) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_hi.as_arg(),
            gate_lo.as_arg(),
            gate_sc.as_arg(),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            act_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
        );
    }
    dev.record_launch();
}

/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_stage1_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        None,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
        false,
    );
}

/// Stage 2 for `U_PROG24` MoE supporting draft `plane_hi`-only mode and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_ex(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    draft_hi_only: bool,
) {
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        false,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_with_tiles(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    draft_hi_only: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage2_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let n_experts = (down_sc.len / dn_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && d_ff.is_multiple_of(128)
        && h.is_multiple_of(64)
        && act_rot_scratch.len.is_multiple_of(4)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let n_experts = (down_sc.len / dn_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        unsafe {
            moe_down_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    let n_experts = down_sc.len / dn_sc_stride.max(1);
    if !draft_hi_only
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc)
            }
        };
        let has_pre_tiles =
            tile_scratch.is_some_and(|(tm, tc)| tm.len >= needed_meta && tc.len >= 1);
        unsafe {
            if !tiles_prebuilt || !has_pre_tiles {
                moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    top_idx.as_arg(),
                    tm_buf.as_arg(),
                    tc_buf.as_arg(),
                    n_slots as u32,
                    k_used as u32,
                    n_experts as u32,
                );
            }
            moe_down_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
            );
        }
        if !tiles_prebuilt || !has_pre_tiles {
            dev.record_launch();
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = h.div_ceil(4) as u32;
        let cubes_x = rq_count.div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_weighted_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, batch as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
                has_shared,
                draft_hi_only,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_down_weighted_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_hi.as_arg(),
            down_lo.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

/// Stage 2 for `U_PROG24` MoE: weighted `down` accumulation from FWHT-rotated `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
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
    moe_stage2_uprog24_ex(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    );
}

/// Zero-drain `B=1` `U_PROG24` `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
/// `act_q8_qs` (`>= k_used * d_ff / 4` u32s) and `act_q8_scales` (`>= k_used * d_ff / 32` f32s) must be distinct buffers.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1(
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
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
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
        "moe_forward_uprog24_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Self-draft `B=1` `2.25 bpw` (`plane_hi` only) `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft_q8_1(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_draft_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Expert-tiled `dp4a` `U_PROG24` MoE forward for prefill/verify (`batch >= 2`) consuming pre-FWHT `Q8_1` input.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_batch(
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
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    let n_slots = batch * k_used;
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    assert!(
        batch >= 2
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1_batch requirements not met"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    unsafe {
        moe_build_tiles16_any_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            n_slots as u32,
            k_used as u32,
            n_experts as u32,
        );
        moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((d_ff / 32) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(128),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
}

/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) with fused FWHT, WMMA prefill, and optional `draft_hi_only`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_ex(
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
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
) {
    if !draft_hi_only
        && batch == 1
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && act_scratch.len >= (k_used * d_ff / 4).next_multiple_of(4)
        && act_rot_scratch.len >= k_used * d_ff / 32
        && let (Some(s_slot), Some((tm, _))) = (slot_scratch, tile_scratch)
        && tm.len >= (h / 4).next_multiple_of(4)
        && s_slot.len >= h / 32
    {
        crate::gemv::quantize_f32_to_q8_1(dev, x_rot, tm, s_slot, 1, h);
        moe_forward_uprog24_q8_1(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            tm,
            s_slot,
            top_idx,
            top_w,
            act_scratch,
            act_rot_scratch,
            shared_out,
            None,
            out,
            h,
            d_ff,
            k_used,
            use_oai,
            alpha,
            limit,
        );
        return;
    }
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    let will_tile_stage1 = !draft_hi_only
        && ((!dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32))
            || (dev.supports_cmma_f16_f32
                && dev.profile.plane_dim == 32
                && batch >= moe_wmma_min_batch()
                && h.is_multiple_of(128)
                && d_ff.is_multiple_of(64)));
    let will_wmma_stage1 = !draft_hi_only
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= moe_wmma_min_batch()
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64);
    let can_fuse = (!will_tile_stage1 || will_wmma_stage1)
        && (dev.has_fixed_plane_dim(32)
            || (dev.plane_size_min >= 16 && dev.profile.plane_dim != 64))
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && dev.cube_dim_1d(256) >= 32;
    let s1_dst = if can_fuse {
        act_rot_scratch
    } else {
        act_scratch
    };
    let n_slots = batch * k_used;
    let mut owned_tm_opt: Option<GpuBuffer> = None;
    let mut owned_tc_opt: Option<GpuBuffer> = None;
    let prebuilt = if !draft_hi_only && batch >= 2 && dev.profile.plane_dim == 32 {
        let n_exp_clamped = n_experts.clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_exp_clamped).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let use_scratch =
            matches!(tile_scratch, Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1);
        if !use_scratch {
            owned_tm_opt = Some(dev.empty_u32(needed_meta));
            owned_tc_opt = Some(dev.empty_u32(1));
        }
        let (tm_buf, tc_buf) = match (&owned_tm_opt, &owned_tc_opt) {
            (Some(tm), Some(tc)) => (tm, tc),
            _ => tile_scratch.unwrap(),
        };
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        true
    } else {
        false
    };
    let shared_tiles = match (&owned_tm_opt, &owned_tc_opt) {
        (Some(tm), Some(tc)) => Some((tm, tc)),
        _ => tile_scratch,
    };
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        shared_tiles,
        prebuilt,
        s1_dst,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        can_fuse,
    );
    if !can_fuse {
        crate::uma_quant_kernels::fwht_rows_block32(
            dev,
            act_scratch,
            act_rot_scratch,
            batch * k_used * d_ff,
        );
    }
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        shared_tiles,
        prebuilt,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
}

/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) 3D packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24(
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
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        down_hi,
        down_lo,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
    );
}

/// Self-speculative `2.25 bpw` `plane_hi`-only MoE forward for `U_PROG24` (`2x` lower MoE bandwidth).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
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
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_hi,
        gate_sc,
        up_hi,
        up_hi,
        up_sc,
        down_hi,
        down_hi,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        true,
    );
}
