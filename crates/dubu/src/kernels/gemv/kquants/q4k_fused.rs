use super::super::q8_0_q8_1_base::*;
use super::super::*;
use super::q4k_two_row_one_tok_vec4;
use crate::kernels::activation::gelu_tanh_scalar;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{
    decode_q4k_compact_words, q4k_soa_is_compact, unpack_q4k_compact_chunk,
};

/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU/SwiGLU (`batch == 1`, `rpp = 1` output row/plane).
/// Halves register pressure vs `rpp = 2` (2 weight rows per simdgroup instead of 4).
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_soa_gate_up_act_b1_rpp1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    let has_r = row < rows_u;

    if has_r {
        let rq = row * v_end;
        let rsm = row * sm_row;

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let xv_base = (b_idx << 6usize) + (chunk << 4usize) + (half << 2usize);

            let sm_a = if compact {
                rsm + b_idx * 5usize
            } else {
                rsm + b_idx * 8usize + chunk * 2usize
            };
            let sm_b = if compact {
                rsm + b_idx * 5usize + 1usize + chunk
            } else {
                rsm + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let gsm0 = g_scales_mins[sm_a];
            let gsm1 = g_scales_mins[sm_b];
            let usm0 = u_scales_mins[sm_a];
            let usm1 = u_scales_mins[sm_b];
            let gqv = g_qs[rq + v_idx];
            let uqv = u_qs[rq + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut qd_g_lo = 0.0f32;
            let mut qd_g_hi = 0.0f32;
            let mut qd_u_lo = 0.0f32;
            let mut qd_u_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + wi + 8usize];
                let gq = gqv.extract(wi);
                let uq = uqv.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let bg = (gq >> sh) & 0xFFu32;
                    qd_g_lo = fma(u4_to_f32_magic(bg & 0x0Fu32), xl, qd_g_lo);
                    qd_g_hi = fma(u4_to_f32_magic(bg >> 4u32), xh, qd_g_hi);

                    let bu = (uq >> sh) & 0xFFu32;
                    qd_u_lo = fma(u4_to_f32_magic(bu & 0x0Fu32), xl, qd_u_lo);
                    qd_u_hi = fma(u4_to_f32_magic(bu >> 4u32), xh, qd_u_hi);
                }
            }

            let (d1_g, m1_g, d2_g, m2_g) = if compact {
                decode_q4k_compact_words(gsm0, gsm1)
            } else {
                (
                    unpack_f16_lo(gsm0),
                    unpack_f16_hi(gsm0),
                    unpack_f16_lo(gsm1),
                    unpack_f16_hi(gsm1),
                )
            };
            let (d1_u, m1_u, d2_u, m2_u) = if compact {
                decode_q4k_compact_words(usm0, usm1)
            } else {
                (
                    unpack_f16_lo(usm0),
                    unpack_f16_hi(usm0),
                    unpack_f16_lo(usm1),
                    unpack_f16_hi(usm1),
                )
            };
            acc_g += (d1_g * qd_g_lo - m1_g * x_lo_sum) + (d2_g * qd_g_hi - m2_g * x_hi_sum);
            acc_u += (d1_u * qd_u_lo - m1_u * x_lo_sum) + (d2_u * qd_u_hi - m2_u * x_hi_sum);
            v_idx += stride;
        }
    }

    let g = plane_sum(acc_g);
    let u = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && has_r {
        let act = if use_swiglu {
            g / (1.0f32 + f32::exp(-g))
        } else {
            gelu_tanh_scalar(g)
        };
        out[row] = act * u;
    }
}

/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU/SwiGLU (`batch == 1`), reading `x` once per output row with factored accumulation.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_soa_gate_up_act_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 2u32) as usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc_g0 = 0.0f32;
    let mut acc_u0 = 0.0f32;
    let mut acc_g1 = 0.0f32;
    let mut acc_u1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let g0a = if compact {
                rsm0 + b_idx * 5usize
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize
            };
            let g0b = if compact {
                rsm0 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let u0a = if compact {
                rsm0 + b_idx * 5usize
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize
            };
            let u0b = if compact {
                rsm0 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let g1a = if compact {
                rsm1 + b_idx * 5usize
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize
            };
            let g1b = if compact {
                rsm1 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let u1a = if compact {
                rsm1 + b_idx * 5usize
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize
            };
            let u1b = if compact {
                rsm1 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let gsm0_a = g_scales_mins[g0a];
            let gsm1_a = g_scales_mins[g0b];
            let usm0_a = u_scales_mins[u0a];
            let usm1_a = u_scales_mins[u0b];
            let gsm0_b = g_scales_mins[g1a];
            let gsm1_b = g_scales_mins[g1b];
            let usm0_b = u_scales_mins[u1a];
            let usm1_b = u_scales_mins[u1b];
            let gqv_a = g_qs[rq0 + v_idx];
            let uqv_a = u_qs[rq0 + v_idx];
            let gqv_b = g_qs[rq1 + v_idx];
            let uqv_b = u_qs[rq1 + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut qd_g0_lo = 0.0f32;
            let mut qd_g0_hi = 0.0f32;
            let mut qd_u0_lo = 0.0f32;
            let mut qd_u0_hi = 0.0f32;
            let mut qd_g1_lo = 0.0f32;
            let mut qd_g1_hi = 0.0f32;
            let mut qd_u1_lo = 0.0f32;
            let mut qd_u1_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + wi + 8usize];
                let gqa = gqv_a.extract(wi);
                let uqa = uqv_a.extract(wi);
                let gqb = gqv_b.extract(wi);
                let uqb = uqv_b.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let bga = (gqa >> sh) & 0xFFu32;
                    qd_g0_lo = fma(u4_to_f32_magic(bga & 0x0Fu32), xl, qd_g0_lo);
                    qd_g0_hi = fma(u4_to_f32_magic(bga >> 4u32), xh, qd_g0_hi);

                    let bua = (uqa >> sh) & 0xFFu32;
                    qd_u0_lo = fma(u4_to_f32_magic(bua & 0x0Fu32), xl, qd_u0_lo);
                    qd_u0_hi = fma(u4_to_f32_magic(bua >> 4u32), xh, qd_u0_hi);

                    let bgb = (gqb >> sh) & 0xFFu32;
                    qd_g1_lo = fma(u4_to_f32_magic(bgb & 0x0Fu32), xl, qd_g1_lo);
                    qd_g1_hi = fma(u4_to_f32_magic(bgb >> 4u32), xh, qd_g1_hi);

                    let bub = (uqb >> sh) & 0xFFu32;
                    qd_u1_lo = fma(u4_to_f32_magic(bub & 0x0Fu32), xl, qd_u1_lo);
                    qd_u1_hi = fma(u4_to_f32_magic(bub >> 4u32), xh, qd_u1_hi);
                }
            }

            let (d1_g0, m1_g0, d2_g0, m2_g0) = if compact {
                decode_q4k_compact_words(gsm0_a, gsm1_a)
            } else {
                (
                    unpack_f16_lo(gsm0_a),
                    unpack_f16_hi(gsm0_a),
                    unpack_f16_lo(gsm1_a),
                    unpack_f16_hi(gsm1_a),
                )
            };
            let (d1_u0, m1_u0, d2_u0, m2_u0) = if compact {
                decode_q4k_compact_words(usm0_a, usm1_a)
            } else {
                (
                    unpack_f16_lo(usm0_a),
                    unpack_f16_hi(usm0_a),
                    unpack_f16_lo(usm1_a),
                    unpack_f16_hi(usm1_a),
                )
            };
            let (d1_g1, m1_g1, d2_g1, m2_g1) = if compact {
                decode_q4k_compact_words(gsm0_b, gsm1_b)
            } else {
                (
                    unpack_f16_lo(gsm0_b),
                    unpack_f16_hi(gsm0_b),
                    unpack_f16_lo(gsm1_b),
                    unpack_f16_hi(gsm1_b),
                )
            };
            let (d1_u1, m1_u1, d2_u1, m2_u1) = if compact {
                decode_q4k_compact_words(usm0_b, usm1_b)
            } else {
                (
                    unpack_f16_lo(usm0_b),
                    unpack_f16_hi(usm0_b),
                    unpack_f16_lo(usm1_b),
                    unpack_f16_hi(usm1_b),
                )
            };
            acc_g0 += (d1_g0 * qd_g0_lo - m1_g0 * x_lo_sum) + (d2_g0 * qd_g0_hi - m2_g0 * x_hi_sum);
            acc_u0 += (d1_u0 * qd_u0_lo - m1_u0 * x_lo_sum) + (d2_u0 * qd_u0_hi - m2_u0 * x_hi_sum);
            acc_g1 += (d1_g1 * qd_g1_lo - m1_g1 * x_lo_sum) + (d2_g1 * qd_g1_hi - m2_g1 * x_hi_sum);
            acc_u1 += (d1_u1 * qd_u1_lo - m1_u1 * x_lo_sum) + (d2_u1 * qd_u1_hi - m2_u1 * x_hi_sum);
            v_idx += stride;
        }
    }

    let g0 = plane_sum(acc_g0);
    let u0 = plane_sum(acc_u0);
    let g1 = plane_sum(acc_g1);
    let u1 = plane_sum(acc_u1);
    if UNIT_POS_PLANE == 0u32 && has_r0 {
        let act0 = if use_swiglu {
            g0 / (1.0f32 + f32::exp(-g0))
        } else {
            gelu_tanh_scalar(g0)
        };
        out[row0] = act0 * u0;
        if has_r1 {
            let act1 = if use_swiglu {
                g1 / (1.0f32 + f32::exp(-g1))
            } else {
                gelu_tanh_scalar(g1)
            };
            out[row1] = act1 * u1;
        }
    }
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_q8_1_step(
    qv: Vector<u32, Const<4>>,
    d1: f32,
    m1: f32,
    d2: f32,
    m2: f32,
    xq_lo: Vector<u32, Const<4>>,
    xq_hi: Vector<u32, Const<4>>,
    x_s_lo: f32,
    x_s_hi: f32,
    x_sum_lo: f32,
    x_sum_hi: f32,
) -> f32 {
    let mut s_lo = 0i32;
    let mut s_hi = 0i32;
    #[unroll]
    for wi in 0..4usize {
        let q = qv.extract(wi);
        let lo = q & 0x0F0F_0F0Fu32;
        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
        s_lo = dp4a(
            i32::reinterpret(lo),
            i32::reinterpret(xq_lo.extract(wi)),
            s_lo,
        );
        s_hi = dp4a(
            i32::reinterpret(hi),
            i32::reinterpret(xq_hi.extract(wi)),
            s_hi,
        );
    }
    let lo_val = d1 * f32::cast_from(s_lo) - m1 * x_sum_lo;
    let hi_val = d2 * f32::cast_from(s_hi) - m2 * x_sum_hi;
    x_s_lo * lo_val + x_s_hi * hi_val
}
/// UMA-SoA `Q4_K x Q8_1` `dp4a` GEMV (`batch == 1`, `2 rows/plane`).
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_soa_q8_1_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 2u32) as usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);
        let ones = Vector::<u32, Const<4>>::new(0x0101_0101u32);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo = x_qs[q8_blk_lo * 2usize + half];
            let xq_hi = x_qs[q8_blk_hi * 2usize + half];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let x_sum_lo = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_lo, 0i32));
            let x_sum_hi = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_hi, 0i32));

            let (d1_0, m1_0, d2_0, m2_0) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0 = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1 = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_1, m1_1, d2_1, m2_1) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0 = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1 = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            acc0 += q4k_q8_1_step(
                qs[rq0 + v_idx],
                d1_0,
                m1_0,
                d2_0,
                m2_0,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc1 += q4k_q8_1_step(
                qs[rq1 + v_idx],
                d1_1,
                m1_1,
                d2_1,
                m2_1,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && has_r0 {
        out[row0] = s0;
        if has_r1 {
            out[row1] = s1;
        }
    }
}
/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`, `2 rows/plane`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_q8_1_gate_up_geglu_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 2u32) as usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc_g0 = 0.0f32;
    let mut acc_u0 = 0.0f32;
    let mut acc_g1 = 0.0f32;
    let mut acc_u1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);
        let ones = Vector::<u32, Const<4>>::new(0x0101_0101u32);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo = x_qs[q8_blk_lo * 2usize + half];
            let xq_hi = x_qs[q8_blk_hi * 2usize + half];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let x_sum_lo = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_lo, 0i32));
            let x_sum_hi = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_hi, 0i32));

            let (d1_g0, m1_g0, d2_g0, m2_g0) = if compact {
                unpack_q4k_compact_chunk(g_scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0 = g_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1 = g_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_u0, m1_u0, d2_u0, m2_u0) = if compact {
                unpack_q4k_compact_chunk(u_scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0 = u_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1 = u_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_g1, m1_g1, d2_g1, m2_g1) = if compact {
                unpack_q4k_compact_chunk(g_scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0 = g_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1 = g_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_u1, m1_u1, d2_u1, m2_u1) = if compact {
                unpack_q4k_compact_chunk(u_scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0 = u_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1 = u_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            acc_g0 += q4k_q8_1_step(
                g_qs[rq0 + v_idx],
                d1_g0,
                m1_g0,
                d2_g0,
                m2_g0,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u0 += q4k_q8_1_step(
                u_qs[rq0 + v_idx],
                d1_u0,
                m1_u0,
                d2_u0,
                m2_u0,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_g1 += q4k_q8_1_step(
                g_qs[rq1 + v_idx],
                d1_g1,
                m1_g1,
                d2_g1,
                m2_g1,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u1 += q4k_q8_1_step(
                u_qs[rq1 + v_idx],
                d1_u1,
                m1_u1,
                d2_u1,
                m2_u1,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            v_idx += stride;
        }
    }

    let g0 = plane_sum(acc_g0);
    let u0 = plane_sum(acc_u0);
    let g1 = plane_sum(acc_g1);
    let u1 = plane_sum(acc_u1);
    if UNIT_POS_PLANE == 0u32 && has_r0 {
        out[row0] = gelu_tanh_scalar(g0) * u0;
        if has_r1 {
            out[row1] = gelu_tanh_scalar(g1) * u1;
        }
    }
}
/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`), emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per 32-row block (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let ones = Vector::<u32, Const<4>>::new(0x0101_0101u32);
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let r1 = r0 + 1usize;
            let rq0 = r0 * v_end;
            let rq1 = r1 * v_end;
            let rsm0 = r0 * sm_row;
            let rsm1 = r1 * sm_row;
            let mut acc_g0 = 0.0f32;
            let mut acc_u0 = 0.0f32;
            let mut acc_g1 = 0.0f32;
            let mut acc_u1 = 0.0f32;
            let mut v_idx = lane;
            while v_idx < v_end {
                let b_idx = v_idx / 8usize;
                let local_v = v_idx % 8usize;
                let chunk = local_v / 2usize;
                let half = local_v % 2usize;
                let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
                let q8_blk_hi = q8_blk_lo + 1usize;
                let xq_lo = x_qs[q8_blk_lo * 2usize + half];
                let xq_hi = x_qs[q8_blk_hi * 2usize + half];
                let x_s_lo = x_scales[q8_blk_lo];
                let x_s_hi = x_scales[q8_blk_hi];
                let x_sum_lo = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_lo, 0i32));
                let x_sum_hi = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_hi, 0i32));
                let (d1_g0, m1_g0, d2_g0, m2_g0) = if compact {
                    unpack_q4k_compact_chunk(g_scales_mins, rsm0 + b_idx * 5usize, chunk)
                } else {
                    let sm0 = g_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                    let sm1 = g_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                    (
                        unpack_f16_lo(sm0),
                        unpack_f16_hi(sm0),
                        unpack_f16_lo(sm1),
                        unpack_f16_hi(sm1),
                    )
                };
                let (d1_u0, m1_u0, d2_u0, m2_u0) = if compact {
                    unpack_q4k_compact_chunk(u_scales_mins, rsm0 + b_idx * 5usize, chunk)
                } else {
                    let sm0 = u_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                    let sm1 = u_scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                    (
                        unpack_f16_lo(sm0),
                        unpack_f16_hi(sm0),
                        unpack_f16_lo(sm1),
                        unpack_f16_hi(sm1),
                    )
                };
                let (d1_g1, m1_g1, d2_g1, m2_g1) = if compact {
                    unpack_q4k_compact_chunk(g_scales_mins, rsm1 + b_idx * 5usize, chunk)
                } else {
                    let sm0 = g_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                    let sm1 = g_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                    (
                        unpack_f16_lo(sm0),
                        unpack_f16_hi(sm0),
                        unpack_f16_lo(sm1),
                        unpack_f16_hi(sm1),
                    )
                };
                let (d1_u1, m1_u1, d2_u1, m2_u1) = if compact {
                    unpack_q4k_compact_chunk(u_scales_mins, rsm1 + b_idx * 5usize, chunk)
                } else {
                    let sm0 = u_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                    let sm1 = u_scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                    (
                        unpack_f16_lo(sm0),
                        unpack_f16_hi(sm0),
                        unpack_f16_lo(sm1),
                        unpack_f16_hi(sm1),
                    )
                };
                acc_g0 += q4k_q8_1_step(
                    g_qs[rq0 + v_idx],
                    d1_g0,
                    m1_g0,
                    d2_g0,
                    m2_g0,
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_u0 += q4k_q8_1_step(
                    u_qs[rq0 + v_idx],
                    d1_u0,
                    m1_u0,
                    d2_u0,
                    m2_u0,
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_g1 += q4k_q8_1_step(
                    g_qs[rq1 + v_idx],
                    d1_g1,
                    m1_g1,
                    d2_g1,
                    m2_g1,
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_u1 += q4k_q8_1_step(
                    u_qs[rq1 + v_idx],
                    d1_u1,
                    m1_u1,
                    d2_u1,
                    m2_u1,
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                v_idx += stride;
            }
            let sg0 = plane_sum(acc_g0);
            let su0 = plane_sum(acc_u0);
            let sg1 = plane_sum(acc_g1);
            let su1 = plane_sum(acc_u1);
            if UNIT_POS_PLANE == 0u32 {
                sh_act[off] = gelu_tanh_scalar(sg0) * su0;
                sh_act[off + 1usize] = gelu_tanh_scalar(sg1) * su1;
            }
            off += n_planes * 2usize;
        }
    }
    sync_cube();

    if plane_pos == 0usize {
        let idx = select(lane < 8usize, lane, 0usize);
        let base4 = idx * 4usize;
        let v0 = sh_act[base4];
        let v1 = sh_act[base4 + 1usize];
        let v2 = sh_act[base4 + 2usize];
        let v3 = sh_act[base4 + 3usize];

        let mut amax = f32::max(
            f32::max(f32::abs(v0), f32::abs(v1)),
            f32::max(f32::abs(v2), f32::abs(v3)),
        );
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

        if base_row < rows_u && lane < 8usize {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if lane == 0usize {
                out_scales[blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_qs[blk * 8usize + lane] = packed;
        }
    }
}
/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU/SwiGLU (`batch in 2..=4`), loading weights once across tokens.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_gate_up_act_b2_4_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
    #[comptime] use_swiglu: bool,
    #[comptime] compact: bool,
) {
    let bc = comptime!(batch_c as usize);
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let x_vec4_stride = cols_u / 4usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc_g0 = 0.0f32;
    let mut acc_g1 = 0.0f32;
    let mut acc_g2 = 0.0f32;
    let mut acc_g3 = 0.0f32;
    let mut acc_u0 = 0.0f32;
    let mut acc_u1 = 0.0f32;
    let mut acc_u2 = 0.0f32;
    let mut acc_u3 = 0.0f32;
    let has_r = row < rows_u;

    if has_r {
        let rq = row * v_end;
        let rsm = row * sm_row;
        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let (d1_g, m1_g, d2_g, m2_g) = if compact {
                unpack_q4k_compact_chunk(g_scales_mins, rsm + b_idx * 5usize, chunk)
            } else {
                let gsm0 = g_scales_mins[rsm + b_idx * 8usize + chunk * 2usize];
                let gsm1 = g_scales_mins[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(gsm0),
                    unpack_f16_hi(gsm0),
                    unpack_f16_lo(gsm1),
                    unpack_f16_hi(gsm1),
                )
            };
            let (d1_u, m1_u, d2_u, m2_u) = if compact {
                unpack_q4k_compact_chunk(u_scales_mins, rsm + b_idx * 5usize, chunk)
            } else {
                let usm0 = u_scales_mins[rsm + b_idx * 8usize + chunk * 2usize];
                let usm1 = u_scales_mins[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(usm0),
                    unpack_f16_hi(usm0),
                    unpack_f16_lo(usm1),
                    unpack_f16_hi(usm1),
                )
            };
            let gqv = g_qs[rq + v_idx];
            let uqv = u_qs[rq + v_idx];

            let (dg0, du0) = q4k_two_row_one_tok_vec4(
                gqv, d1_g, m1_g, d2_g, m2_g, uqv, d1_u, m1_u, d2_u, m2_u, x, xv_base,
            );
            acc_g0 += dg0;
            acc_u0 += du0;

            let (dg1, du1) = q4k_two_row_one_tok_vec4(
                gqv,
                d1_g,
                m1_g,
                d2_g,
                m2_g,
                uqv,
                d1_u,
                m1_u,
                d2_u,
                m2_u,
                x,
                x_vec4_stride + xv_base,
            );
            acc_g1 += dg1;
            acc_u1 += du1;

            if bc >= 3usize {
                let (dg2, du2) = q4k_two_row_one_tok_vec4(
                    gqv,
                    d1_g,
                    m1_g,
                    d2_g,
                    m2_g,
                    uqv,
                    d1_u,
                    m1_u,
                    d2_u,
                    m2_u,
                    x,
                    2usize * x_vec4_stride + xv_base,
                );
                acc_g2 += dg2;
                acc_u2 += du2;
            }
            if bc == 4usize {
                let (dg3, du3) = q4k_two_row_one_tok_vec4(
                    gqv,
                    d1_g,
                    m1_g,
                    d2_g,
                    m2_g,
                    uqv,
                    d1_u,
                    m1_u,
                    d2_u,
                    m2_u,
                    x,
                    3usize * x_vec4_stride + xv_base,
                );
                acc_g3 += dg3;
                acc_u3 += du3;
            }
            v_idx += stride;
        }
    }

    let g0 = plane_sum(acc_g0);
    let u0 = plane_sum(acc_u0);
    let g1 = plane_sum(acc_g1);
    let u1 = plane_sum(acc_u1);
    let g2 = if bc >= 3usize {
        plane_sum(acc_g2)
    } else {
        f32::new(0.0)
    };
    let u2 = if bc >= 3usize {
        plane_sum(acc_u2)
    } else {
        f32::new(0.0)
    };
    let g3 = if bc == 4usize {
        plane_sum(acc_g3)
    } else {
        f32::new(0.0)
    };
    let u3 = if bc == 4usize {
        plane_sum(acc_u3)
    } else {
        f32::new(0.0)
    };

    if UNIT_POS_PLANE == 0u32 && has_r {
        let a0 = if use_swiglu {
            g0 / (1.0f32 + f32::exp(-g0))
        } else {
            gelu_tanh_scalar(g0)
        };
        out[row] = a0 * u0;
        let a1 = if use_swiglu {
            g1 / (1.0f32 + f32::exp(-g1))
        } else {
            gelu_tanh_scalar(g1)
        };
        out[rows_u + row] = a1 * u1;
        if bc >= 3usize {
            let a2 = if use_swiglu {
                g2 / (1.0f32 + f32::exp(-g2))
            } else {
                gelu_tanh_scalar(g2)
            };
            out[2usize * rows_u + row] = a2 * u2;
        }
        if bc == 4usize {
            let a3 = if use_swiglu {
                g3 / (1.0f32 + f32::exp(-g3))
            } else {
                gelu_tanh_scalar(g3)
            };
            out[3usize * rows_u + row] = a3 * u3;
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_gate_up_act(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
    use_swiglu: bool,
) {
    assert!((1..=4).contains(&batch));
    debug_assert!(
        g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
    );
    let compact = q4k_soa_is_compact(g_scales_mins.len, rows, cols);
    let compact_u = q4k_soa_is_compact(u_scales_mins.len, rows, cols);
    debug_assert_eq!(
        compact, compact_u,
        "fused Q4_K gate/up requires matching scale layouts"
    );
    let mut desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let mut rpp = if batch == 1 { 2 } else { 1 };
    if batch == 1 && dev.profile.backend_name == "metal-native" {
        static FUSED_CFG: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (rpp_def, cdim_def) = *FUSED_CFG.get_or_init(|| {
            let r = std::env::var("DUBU_METAL_FUSED_RPP")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v == 1 || v == 2)
                .unwrap_or(1);
            let c = std::env::var("DUBU_METAL_FUSED_CDIM")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| matches!(v, 32 | 64 | 128 | 256 | 512))
                .unwrap_or(256);
            (r, c)
        });
        rpp = rpp_def;
        desired_cdim = cdim_def;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, rpp);
    if batch == 1 {
        if rpp == 1 {
            unsafe {
                gemv_q4k_soa_gate_up_act_b1_rpp1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    g_qs.as_vec4_arg(),
                    g_scales_mins.as_arg(),
                    u_qs.as_vec4_arg(),
                    u_scales_mins.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                    use_swiglu,
                    compact,
                );
            }
        } else {
            unsafe {
                gemv_q4k_soa_gate_up_act_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    g_qs.as_vec4_arg(),
                    g_scales_mins.as_arg(),
                    u_qs.as_vec4_arg(),
                    u_scales_mins.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                    use_swiglu,
                    compact,
                );
            }
        }
    } else {
        unsafe {
            gemv_q4k_soa_gate_up_act_b2_4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales_mins.as_arg(),
                u_qs.as_vec4_arg(),
                u_scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
                use_swiglu,
                compact,
            );
        }
    }
    dev.record_launch();
}
/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU (`batch in 1..=4`), computing `gelu_tanh(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_gate_up_geglu(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    gemv_q4k_soa_gate_up_act(
        dev,
        g_qs,
        g_scales_mins,
        u_qs,
        u_scales_mins,
        x,
        out,
        rows,
        cols,
        batch,
        false,
    );
}
/// Fused UMA-SoA `Q4_K` Gate + Up + SwiGLU (`batch in 1..=4`), computing `silu(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_gate_up_swiglu(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    gemv_q4k_soa_gate_up_act(
        dev,
        g_qs,
        g_scales_mins,
        u_qs,
        u_scales_mins,
        x,
        out,
        rows,
        cols,
        batch,
        true,
    );
}
/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU (`batch == 1`), computing `gelu_tanh(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_gate_up_geglu_b1(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_q4k_soa_gate_up_geglu(
        dev,
        g_qs,
        g_scales_mins,
        u_qs,
        u_scales_mins,
        x,
        out,
        rows,
        cols,
        1,
    );
}
/// Fused UMA-SoA `Q4_K` Gate + Up + SwiGLU (`batch == 1`), computing `silu(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_gate_up_swiglu_b1(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_q4k_soa_gate_up_swiglu(
        dev,
        g_qs,
        g_scales_mins,
        u_qs,
        u_scales_mins,
        x,
        out,
        rows,
        cols,
        1,
    );
}
/// UMA-SoA `Q4_K x Q8_1` `dp4a` GEMV (`batch == 1`, `2 rows/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_b1(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
    );
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q4k_soa_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
}
/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`, `2 rows/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_gate_up_geglu_b1(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
    );
    let compact = q4k_soa_is_compact(g_scales_mins.len, rows, cols);
    let compact_u = q4k_soa_is_compact(u_scales_mins.len, rows, cols);
    debug_assert_eq!(compact, compact_u);
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q4k_soa_q8_1_gate_up_geglu_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales_mins.as_arg(),
            u_qs.as_vec4_arg(),
            u_scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
}
/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`),
/// writing quantized `Q8_1` intermediates directly into `(out_qs, out_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && rows.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
    );
    let compact = q4k_soa_is_compact(g_scales_mins.len, rows, cols);
    let compact_u = q4k_soa_is_compact(u_scales_mins.len, rows, cols);
    debug_assert_eq!(compact, compact_u);
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let total_blocks = (rows / 32).max(1) as u32;
    let cubes_y = total_blocks.div_ceil(65535).max(1);
    let cubes_x = total_blocks.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales_mins.as_arg(),
            u_qs.as_vec4_arg(),
            u_scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
}
