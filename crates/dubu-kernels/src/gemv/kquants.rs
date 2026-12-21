#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::q4_0::*;
#[allow(unused_imports)]
use super::q8_0_f16s::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_base::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_fused::*;

use crate::activation::gelu_tanh_scalar;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{unpack_f16_hi, unpack_f16_lo};

#[allow(unused_imports)]
use super::*;

/// UMA-SoA `Q4_K` GEMV with K-splitting (`ksplit = 1, 2, 4`):
/// Each plane reads 32 coalesced `u32` words per super-block + 8 pre-multiplied `(d*sc, dmin*m)` F16 pairs.
/// Zero 6-bit scale unpacking bit-twiddling and zero unaligned 144-byte struct striding!
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
    #[comptime] ksplit: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let k_part = CUBE_POS_Z;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let blocks_per_split = blocks_per_row.div_ceil(ksplit as usize);
        let b_start = (k_part as usize) * blocks_per_split;
        let b_end_raw = b_start + blocks_per_split;
        let b_end = select(b_end_raw < blocks_per_row, b_end_raw, blocks_per_row);

        let w_start = b_start * 32usize;
        let w_end = b_end * 32usize;
        let row_q_off = (row as usize) * blocks_per_row * 32usize;
        let row_sm_off = (row as usize) * blocks_per_row * 8usize;

        let mut w_idx = w_start + lane;
        while w_idx < w_end {
            let b_idx = w_idx / 32usize;
            let local_w = w_idx % 32usize;
            let chunk = local_w / 8usize; // 0..4
            let in_chunk_w = local_w % 8usize; // 0..8

            let sm0 = scales_mins[row_sm_off + b_idx * 8usize + chunk * 2usize];
            let sm1 = scales_mins[row_sm_off + b_idx * 8usize + chunk * 2usize + 1usize];
            let d1 = unpack_f16_lo(sm0);
            let m1 = unpack_f16_hi(sm0);
            let d2 = unpack_f16_lo(sm1);
            let m2 = unpack_f16_hi(sm1);

            let q_word = qs[row_q_off + w_idx];
            let k_base = b_idx * 256usize + chunk * 64usize + in_chunk_w * 4usize;

            #[unroll]
            for byte_i in 0..4usize {
                let byte = (q_word >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let w0 = d1 * f32::cast_from(byte & 0x0Fu32) - m1;
                let w1 = d2 * f32::cast_from(byte >> 4u32) - m2;
                let k0 = k_base + byte_i;
                #[unroll]
                for b in 0..batch_u {
                    let xb = b * cols_u;
                    acc[b] = acc[b] + w0 * x[xb + k0] + w1 * x[xb + k0 + 32usize];
                }
            }
            w_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if (row as usize) < rows_u && UNIT_POS_PLANE == 0u32 {
            let out_idx = (b * (ksplit as usize) + (k_part as usize)) * rows_u + (row as usize);
            out[out_idx] = sum;
        }
    }
}

/// Factored Row-Quad UMA-SoA `Q4_K` GEMV (`batch == 1`, 4 rows/plane, 128-bit `vec4` loads).
/// Computes shared `x` sums once for all 4 rows, uses branchless `u4_to_f32_magic` + integer-like
/// nibble-dot sums in the inner loop, and applies `d * q_dot - m * x_sum` once per 16-element half-chunk.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_row4_b1_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 4u32) as usize;
    let row1 = row0 + 1usize;
    let row2 = row0 + 2usize;
    let row3 = row0 + 3usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let has_r2 = row2 < rows_u;
    let has_r3 = row3 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
        let rq2 = select(has_r2, row2 * v_end, rq0);
        let rq3 = select(has_r3, row3 * v_end, rq0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let sm_off_base = b_idx * 8usize + chunk * 2usize;
            let sm0_0 = scales_mins[rq0 + sm_off_base];
            let sm1_0 = scales_mins[rq0 + sm_off_base + 1usize];
            let qv_0 = qs[rq0 + v_idx];

            let sm0_1 = scales_mins[rq1 + sm_off_base];
            let sm1_1 = scales_mins[rq1 + sm_off_base + 1usize];
            let qv_1 = qs[rq1 + v_idx];

            let sm0_2 = scales_mins[rq2 + sm_off_base];
            let sm1_2 = scales_mins[rq2 + sm_off_base + 1usize];
            let qv_2 = qs[rq2 + v_idx];

            let sm0_3 = scales_mins[rq3 + sm_off_base];
            let sm1_3 = scales_mins[rq3 + sm_off_base + 1usize];
            let qv_3 = qs[rq3 + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut qd0_lo = 0.0f32;
            let mut qd0_hi = 0.0f32;
            let mut qd1_lo = 0.0f32;
            let mut qd1_hi = 0.0f32;
            let mut qd2_lo = 0.0f32;
            let mut qd2_hi = 0.0f32;
            let mut qd3_lo = 0.0f32;
            let mut qd3_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + wi + 8usize];
                let q0 = qv_0.extract(wi);
                let q1 = qv_1.extract(wi);
                let q2 = qv_2.extract(wi);
                let q3 = qv_3.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let b0 = (q0 >> sh) & 0xFFu32;
                    qd0_lo = fma(u4_to_f32_magic(b0 & 0x0Fu32), xl, qd0_lo);
                    qd0_hi = fma(u4_to_f32_magic(b0 >> 4u32), xh, qd0_hi);

                    let b1 = (q1 >> sh) & 0xFFu32;
                    qd1_lo = fma(u4_to_f32_magic(b1 & 0x0Fu32), xl, qd1_lo);
                    qd1_hi = fma(u4_to_f32_magic(b1 >> 4u32), xh, qd1_hi);

                    let b2 = (q2 >> sh) & 0xFFu32;
                    qd2_lo = fma(u4_to_f32_magic(b2 & 0x0Fu32), xl, qd2_lo);
                    qd2_hi = fma(u4_to_f32_magic(b2 >> 4u32), xh, qd2_hi);

                    let b3 = (q3 >> sh) & 0xFFu32;
                    qd3_lo = fma(u4_to_f32_magic(b3 & 0x0Fu32), xl, qd3_lo);
                    qd3_hi = fma(u4_to_f32_magic(b3 >> 4u32), xh, qd3_hi);
                }
            }

            acc0 += (unpack_f16_lo(sm0_0) * qd0_lo - unpack_f16_hi(sm0_0) * x_lo_sum)
                + (unpack_f16_lo(sm1_0) * qd0_hi - unpack_f16_hi(sm1_0) * x_hi_sum);
            acc1 += (unpack_f16_lo(sm0_1) * qd1_lo - unpack_f16_hi(sm0_1) * x_lo_sum)
                + (unpack_f16_lo(sm1_1) * qd1_hi - unpack_f16_hi(sm1_1) * x_hi_sum);
            acc2 += (unpack_f16_lo(sm0_2) * qd2_lo - unpack_f16_hi(sm0_2) * x_lo_sum)
                + (unpack_f16_lo(sm1_2) * qd2_hi - unpack_f16_hi(sm1_2) * x_hi_sum);
            acc3 += (unpack_f16_lo(sm0_3) * qd3_lo - unpack_f16_hi(sm0_3) * x_lo_sum)
                + (unpack_f16_lo(sm1_3) * qd3_hi - unpack_f16_hi(sm1_3) * x_hi_sum);
            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = s0;
        }
        if has_r1 {
            out[row1] = s1;
        }
        if has_r2 {
            out[row2] = s2;
        }
        if has_r3 {
            out[row3] = s3;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q4k_row_pair_b1_vec4_accum(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    row0: usize,
    row1: usize,
    has_r0: bool,
    has_r1: bool,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (f32, f32) {
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let sm_off_base = b_idx * 8usize + chunk * 2usize;
            let sm0_a = scales_mins[rq0 + sm_off_base];
            let sm1_a = scales_mins[rq0 + sm_off_base + 1usize];
            let qv_a = qs[rq0 + v_idx];

            let sm0_b = scales_mins[rq1 + sm_off_base];
            let sm1_b = scales_mins[rq1 + sm_off_base + 1usize];
            let qv_b = qs[rq1 + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut qd0_lo = 0.0f32;
            let mut qd0_hi = 0.0f32;
            let mut qd1_lo = 0.0f32;
            let mut qd1_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + wi + 8usize];
                let q_a = qv_a.extract(wi);
                let q_b = qv_b.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let ba = (q_a >> sh) & 0xFFu32;
                    qd0_lo = fma(u4_to_f32_magic(ba & 0x0Fu32), xl, qd0_lo);
                    qd0_hi = fma(u4_to_f32_magic(ba >> 4u32), xh, qd0_hi);

                    let bb = (q_b >> sh) & 0xFFu32;
                    qd1_lo = fma(u4_to_f32_magic(bb & 0x0Fu32), xl, qd1_lo);
                    qd1_hi = fma(u4_to_f32_magic(bb >> 4u32), xh, qd1_hi);
                }
            }

            acc0 += (unpack_f16_lo(sm0_a) * qd0_lo - unpack_f16_hi(sm0_a) * x_lo_sum)
                + (unpack_f16_lo(sm1_a) * qd0_hi - unpack_f16_hi(sm1_a) * x_hi_sum);
            acc1 += (unpack_f16_lo(sm0_b) * qd1_lo - unpack_f16_hi(sm0_b) * x_lo_sum)
                + (unpack_f16_lo(sm1_b) * qd1_hi - unpack_f16_hi(sm1_b) * x_hi_sum);
            v_idx += stride;
        }
    }
    (acc0, acc1)
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q4k_two_row_one_tok_vec4(
    qv_a: Vector<u32, Const<4>>,
    d1_a: f32,
    m1_a: f32,
    d2_a: f32,
    m2_a: f32,
    qv_b: Vector<u32, Const<4>>,
    d1_b: f32,
    m1_b: f32,
    d2_b: f32,
    m2_b: f32,
    x: &[Vector<f32, Const<4>>],
    x_off: usize,
) -> (f32, f32) {
    let mut x_lo_sum = 0.0f32;
    let mut x_hi_sum = 0.0f32;
    let mut qd0_lo = 0.0f32;
    let mut qd0_hi = 0.0f32;
    let mut qd1_lo = 0.0f32;
    let mut qd1_hi = 0.0f32;

    #[unroll]
    for wi in 0..4usize {
        let xlo = x[x_off + wi];
        let xhi = x[x_off + wi + 8usize];
        let q_a = qv_a.extract(wi);
        let q_b = qv_b.extract(wi);

        #[unroll]
        for bi in 0..4usize {
            let sh = (bi * 8usize) as u32;
            let xl = xlo.extract(bi);
            let xh = xhi.extract(bi);
            x_lo_sum += xl;
            x_hi_sum += xh;

            let ba = (q_a >> sh) & 0xFFu32;
            qd0_lo = fma(u4_to_f32_magic(ba & 0x0Fu32), xl, qd0_lo);
            qd0_hi = fma(u4_to_f32_magic(ba >> 4u32), xh, qd0_hi);

            let bb = (q_b >> sh) & 0xFFu32;
            qd1_lo = fma(u4_to_f32_magic(bb & 0x0Fu32), xl, qd1_lo);
            qd1_hi = fma(u4_to_f32_magic(bb >> 4u32), xh, qd1_hi);
        }
    }

    (
        (d1_a * qd0_lo - m1_a * x_lo_sum) + (d2_a * qd0_hi - m2_a * x_hi_sum),
        (d1_b * qd1_lo - m1_b * x_lo_sum) + (d2_b * qd1_hi - m2_b * x_hi_sum),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q4k_row_pair_b2_4_vec4_accum(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    row0: usize,
    row1: usize,
    has_r0: bool,
    has_r1: bool,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] bc: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let x_vec4_stride = cols_u / 4usize;

    let mut acc0_0 = 0.0f32;
    let mut acc0_1 = 0.0f32;
    let mut acc0_2 = 0.0f32;
    let mut acc0_3 = 0.0f32;
    let mut acc1_0 = 0.0f32;
    let mut acc1_1 = 0.0f32;
    let mut acc1_2 = 0.0f32;
    let mut acc1_3 = 0.0f32;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let sm_off_base = b_idx * 8usize + chunk * 2usize;
            let sm0_a = scales_mins[rq0 + sm_off_base];
            let sm1_a = scales_mins[rq0 + sm_off_base + 1usize];
            let qv_a = qs[rq0 + v_idx];

            let sm0_b = scales_mins[rq1 + sm_off_base];
            let sm1_b = scales_mins[rq1 + sm_off_base + 1usize];
            let qv_b = qs[rq1 + v_idx];

            let d1_a = unpack_f16_lo(sm0_a);
            let m1_a = unpack_f16_hi(sm0_a);
            let d2_a = unpack_f16_lo(sm1_a);
            let m2_a = unpack_f16_hi(sm1_a);
            let d1_b = unpack_f16_lo(sm0_b);
            let m1_b = unpack_f16_hi(sm0_b);
            let d2_b = unpack_f16_lo(sm1_b);
            let m2_b = unpack_f16_hi(sm1_b);

            let (t0_0, t0_1) = q4k_two_row_one_tok_vec4(
                qv_a, d1_a, m1_a, d2_a, m2_a, qv_b, d1_b, m1_b, d2_b, m2_b, x, xv_base,
            );
            acc0_0 += t0_0;
            acc1_0 += t0_1;

            let (t1_0, t1_1) = q4k_two_row_one_tok_vec4(
                qv_a,
                d1_a,
                m1_a,
                d2_a,
                m2_a,
                qv_b,
                d1_b,
                m1_b,
                d2_b,
                m2_b,
                x,
                x_vec4_stride + xv_base,
            );
            acc0_1 += t1_0;
            acc1_1 += t1_1;

            if bc >= 3usize {
                let (t2_0, t2_1) = q4k_two_row_one_tok_vec4(
                    qv_a,
                    d1_a,
                    m1_a,
                    d2_a,
                    m2_a,
                    qv_b,
                    d1_b,
                    m1_b,
                    d2_b,
                    m2_b,
                    x,
                    2usize * x_vec4_stride + xv_base,
                );
                acc0_2 += t2_0;
                acc1_2 += t2_1;
            }
            if bc == 4usize {
                let (t3_0, t3_1) = q4k_two_row_one_tok_vec4(
                    qv_a,
                    d1_a,
                    m1_a,
                    d2_a,
                    m2_a,
                    qv_b,
                    d1_b,
                    m1_b,
                    d2_b,
                    m2_b,
                    x,
                    3usize * x_vec4_stride + xv_base,
                );
                acc0_3 += t3_0;
                acc1_3 += t3_1;
            }
            v_idx += stride;
        }
    }

    let mut v0 = Vector::<f32, Const<4>>::new(0.0f32);
    v0.insert(0usize, acc0_0);
    v0.insert(1usize, acc0_1);
    v0.insert(2usize, acc0_2);
    v0.insert(3usize, acc0_3);
    let mut v1 = Vector::<f32, Const<4>>::new(0.0f32);
    v1.insert(0usize, acc1_0);
    v1.insert(1usize, acc1_1);
    v1.insert(2usize, acc1_2);
    v1.insert(3usize, acc1_3);
    (v0, v1)
}

/// Row-Pair UMA-SoA `Q4_K` GEMV (`batch == 1`) using 128-bit `vec4` loads & factored accumulation.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_row_pair_b1_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 2u32) as usize;
    let row1 = row0 + 1usize;
    let rows_u = rows as usize;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    let (acc0, acc1) = q4k_row_pair_b1_vec4_accum(
        qs,
        scales_mins,
        x,
        row0,
        row1,
        has_r0,
        has_r1,
        cols as usize,
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = s0;
        }
        if has_r1 {
            out[row1] = s1;
        }
    }
}

/// Fused Dual-Matrix (`Q+K`) Row-Pair UMA-SoA `Q4_K` GEMV (`batch == 1`), reading `x` once per cube grid.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4k_soa_dual_b1_vec4_kernel(
    a_qs: &[Vector<u32, Const<4>>],
    a_sm: &[u32],
    b_qs: &[Vector<u32, Const<4>>],
    b_sm: &[u32],
    x: &[Vector<f32, Const<4>>],
    a_out: &mut [f32],
    b_out: &mut [f32],
    a_rows: u32,
    b_rows: u32,
    a_planes: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let a_planes_u = a_planes as usize;
    let is_a = plane_id < a_planes_u;
    let local_plane = select(is_a, plane_id, plane_id - a_planes_u);
    let row0 = local_plane * 2usize;
    let row1 = row0 + 1usize;
    let rows_u = select(is_a, a_rows as usize, b_rows as usize);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let cols_u = cols as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let (acc0, acc1) = if is_a {
        q4k_row_pair_b1_vec4_accum(
            a_qs, a_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride,
        )
    } else {
        q4k_row_pair_b1_vec4_accum(
            b_qs, b_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride,
        )
    };

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if is_a {
            if has_r0 {
                a_out[row0] = s0;
            }
            if has_r1 {
                a_out[row1] = s1;
            }
        } else {
            if has_r0 {
                b_out[row0] = s0;
            }
            if has_r1 {
                b_out[row1] = s1;
            }
        }
    }
}

/// Fused Dual-Matrix (`Q+K`) Row-Pair UMA-SoA `Q4_K` GEMV (`batch in 2..=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4k_soa_dual_b2_4_vec4_kernel(
    a_qs: &[Vector<u32, Const<4>>],
    a_sm: &[u32],
    b_qs: &[Vector<u32, Const<4>>],
    b_sm: &[u32],
    x: &[Vector<f32, Const<4>>],
    a_out: &mut [f32],
    b_out: &mut [f32],
    a_rows: u32,
    b_rows: u32,
    a_planes: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let bc = comptime!(batch_c as usize);
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let a_planes_u = a_planes as usize;
    let is_a = plane_id < a_planes_u;
    let local_plane = select(is_a, plane_id, plane_id - a_planes_u);
    let row0 = local_plane * 2usize;
    let row1 = row0 + 1usize;
    let rows_u = select(is_a, a_rows as usize, b_rows as usize);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let cols_u = cols as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let (a0, a1) = if is_a {
        q4k_row_pair_b2_4_vec4_accum(
            a_qs, a_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, bc,
        )
    } else {
        q4k_row_pair_b2_4_vec4_accum(
            b_qs, b_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, bc,
        )
    };

    let s00 = plane_sum(a0.extract(0usize));
    let s01 = plane_sum(a0.extract(1usize));
    let s02 = if bc >= 3usize {
        plane_sum(a0.extract(2usize))
    } else {
        f32::new(0.0f32)
    };
    let s03 = if bc == 4usize {
        plane_sum(a0.extract(3usize))
    } else {
        f32::new(0.0f32)
    };
    let s10 = plane_sum(a1.extract(0usize));
    let s11 = plane_sum(a1.extract(1usize));
    let s12 = if bc >= 3usize {
        plane_sum(a1.extract(2usize))
    } else {
        f32::new(0.0f32)
    };
    let s13 = if bc == 4usize {
        plane_sum(a1.extract(3usize))
    } else {
        f32::new(0.0f32)
    };

    if UNIT_POS_PLANE == 0u32 {
        if is_a {
            if has_r0 {
                a_out[row0] = s00;
                a_out[rows_u + row0] = s01;
                if bc >= 3usize {
                    a_out[2usize * rows_u + row0] = s02;
                }
                if bc == 4usize {
                    a_out[3usize * rows_u + row0] = s03;
                }
            }
            if has_r1 {
                a_out[row1] = s10;
                a_out[rows_u + row1] = s11;
                if bc >= 3usize {
                    a_out[2usize * rows_u + row1] = s12;
                }
                if bc == 4usize {
                    a_out[3usize * rows_u + row1] = s13;
                }
            }
        } else {
            if has_r0 {
                b_out[row0] = s00;
                b_out[rows_u + row0] = s01;
                if bc >= 3usize {
                    b_out[2usize * rows_u + row0] = s02;
                }
                if bc == 4usize {
                    b_out[3usize * rows_u + row0] = s03;
                }
            }
            if has_r1 {
                b_out[row1] = s10;
                b_out[rows_u + row1] = s11;
                if bc >= 3usize {
                    b_out[2usize * rows_u + row1] = s12;
                }
                if bc == 4usize {
                    b_out[3usize * rows_u + row1] = s13;
                }
            }
        }
    }
}

/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU/SwiGLU (`batch == 1`), reading `x` once per output row with factored accumulation.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_gate_up_act_b1_kernel(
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

    let mut acc_g0 = 0.0f32;
    let mut acc_u0 = 0.0f32;
    let mut acc_g1 = 0.0f32;
    let mut acc_u1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let sm_off_base = b_idx * 8usize + chunk * 2usize;
            let gsm0_a = g_scales_mins[rq0 + sm_off_base];
            let gsm1_a = g_scales_mins[rq0 + sm_off_base + 1usize];
            let gqv_a = g_qs[rq0 + v_idx];
            let usm0_a = u_scales_mins[rq0 + sm_off_base];
            let usm1_a = u_scales_mins[rq0 + sm_off_base + 1usize];
            let uqv_a = u_qs[rq0 + v_idx];

            let gsm0_b = g_scales_mins[rq1 + sm_off_base];
            let gsm1_b = g_scales_mins[rq1 + sm_off_base + 1usize];
            let gqv_b = g_qs[rq1 + v_idx];
            let usm0_b = u_scales_mins[rq1 + sm_off_base];
            let usm1_b = u_scales_mins[rq1 + sm_off_base + 1usize];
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

            acc_g0 += (unpack_f16_lo(gsm0_a) * qd_g0_lo - unpack_f16_hi(gsm0_a) * x_lo_sum)
                + (unpack_f16_lo(gsm1_a) * qd_g0_hi - unpack_f16_hi(gsm1_a) * x_hi_sum);
            acc_u0 += (unpack_f16_lo(usm0_a) * qd_u0_lo - unpack_f16_hi(usm0_a) * x_lo_sum)
                + (unpack_f16_lo(usm1_a) * qd_u0_hi - unpack_f16_hi(usm1_a) * x_hi_sum);
            acc_g1 += (unpack_f16_lo(gsm0_b) * qd_g1_lo - unpack_f16_hi(gsm0_b) * x_lo_sum)
                + (unpack_f16_lo(gsm1_b) * qd_g1_hi - unpack_f16_hi(gsm1_b) * x_hi_sum);
            acc_u1 += (unpack_f16_lo(usm0_b) * qd_u1_lo - unpack_f16_hi(usm0_b) * x_lo_sum)
                + (unpack_f16_lo(usm1_b) * qd_u1_hi - unpack_f16_hi(usm1_b) * x_hi_sum);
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
pub(super) fn q4k_q8_1_step(
    qv: Vector<u32, Const<4>>,
    sm0: u32,
    sm1: u32,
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
    let lo_val = unpack_f16_lo(sm0) * f32::cast_from(s_lo) - unpack_f16_hi(sm0) * x_sum_lo;
    let hi_val = unpack_f16_lo(sm1) * f32::cast_from(s_hi) - unpack_f16_hi(sm1) * x_sum_hi;
    x_s_lo * lo_val + x_s_hi * hi_val
}

/// UMA-SoA `Q4_K x Q8_1` `dp4a` GEMV (`batch == 1`, `2 rows/plane`).
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_q8_1_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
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

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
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

            let sm_off = b_idx * 8usize + chunk * 2usize;
            acc0 += q4k_q8_1_step(
                qs[rq0 + v_idx],
                scales_mins[rq0 + sm_off],
                scales_mins[rq0 + sm_off + 1usize],
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc1 += q4k_q8_1_step(
                qs[rq1 + v_idx],
                scales_mins[rq1 + sm_off],
                scales_mins[rq1 + sm_off + 1usize],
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
pub(super) fn gemv_q4k_soa_q8_1_gate_up_geglu_b1_kernel(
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

    let mut acc_g0 = 0.0f32;
    let mut acc_u0 = 0.0f32;
    let mut acc_g1 = 0.0f32;
    let mut acc_u1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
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

            let sm_off = b_idx * 8usize + chunk * 2usize;
            acc_g0 += q4k_q8_1_step(
                g_qs[rq0 + v_idx],
                g_scales_mins[rq0 + sm_off],
                g_scales_mins[rq0 + sm_off + 1usize],
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u0 += q4k_q8_1_step(
                u_qs[rq0 + v_idx],
                u_scales_mins[rq0 + sm_off],
                u_scales_mins[rq0 + sm_off + 1usize],
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_g1 += q4k_q8_1_step(
                g_qs[rq1 + v_idx],
                g_scales_mins[rq1 + sm_off],
                g_scales_mins[rq1 + sm_off + 1usize],
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u1 += q4k_q8_1_step(
                u_qs[rq1 + v_idx],
                u_scales_mins[rq1 + sm_off],
                u_scales_mins[rq1 + sm_off + 1usize],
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
pub(super) fn gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1_kernel(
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

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let ones = Vector::<u32, Const<4>>::new(0x0101_0101u32);
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let r1 = r0 + 1usize;
            let rq0 = r0 * v_end;
            let rq1 = r1 * v_end;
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
                let sm_off = b_idx * 8usize + chunk * 2usize;
                acc_g0 += q4k_q8_1_step(
                    g_qs[rq0 + v_idx],
                    g_scales_mins[rq0 + sm_off],
                    g_scales_mins[rq0 + sm_off + 1usize],
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_u0 += q4k_q8_1_step(
                    u_qs[rq0 + v_idx],
                    u_scales_mins[rq0 + sm_off],
                    u_scales_mins[rq0 + sm_off + 1usize],
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_g1 += q4k_q8_1_step(
                    g_qs[rq1 + v_idx],
                    g_scales_mins[rq1 + sm_off],
                    g_scales_mins[rq1 + sm_off + 1usize],
                    xq_lo,
                    xq_hi,
                    x_s_lo,
                    x_s_hi,
                    x_sum_lo,
                    x_sum_hi,
                );
                acc_u1 += q4k_q8_1_step(
                    u_qs[rq1 + v_idx],
                    u_scales_mins[rq1 + sm_off],
                    u_scales_mins[rq1 + sm_off + 1usize],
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
pub(super) fn gemv_q4k_soa_gate_up_act_b2_4_kernel(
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
        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let sm_off_base = b_idx * 8usize + chunk * 2usize;
            let gsm0 = g_scales_mins[rq + sm_off_base];
            let gsm1 = g_scales_mins[rq + sm_off_base + 1usize];
            let gqv = g_qs[rq + v_idx];
            let usm0 = u_scales_mins[rq + sm_off_base];
            let usm1 = u_scales_mins[rq + sm_off_base + 1usize];
            let uqv = u_qs[rq + v_idx];

            let d1_g = unpack_f16_lo(gsm0);
            let m1_g = unpack_f16_hi(gsm0);
            let d2_g = unpack_f16_lo(gsm1);
            let m2_g = unpack_f16_hi(gsm1);
            let d1_u = unpack_f16_lo(usm0);
            let m1_u = unpack_f16_hi(usm0);
            let d2_u = unpack_f16_lo(usm1);
            let m2_u = unpack_f16_hi(usm1);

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
        f32::new(0.0f32)
    };
    let u2 = if bc >= 3usize {
        plane_sum(acc_u2)
    } else {
        f32::new(0.0f32)
    };
    let g3 = if bc == 4usize {
        plane_sum(acc_g3)
    } else {
        f32::new(0.0f32)
    };
    let u3 = if bc == 4usize {
        plane_sum(acc_u3)
    } else {
        f32::new(0.0f32)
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

/// Row-Pair UMA-SoA `Q4_K` GEMV (`llama.cpp-uma` Strix Halo row-pair design):
/// Each plane processes 2 output rows (`row0`, `row0 + 1`) simultaneously, reading `x` once into
/// registers and pipelining independent DRAM loads for both rows' weights & SoA scales.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_row_pair_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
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
    let w_end = blocks_per_row * 32usize;
    let batch_u = batch as usize;

    let mut acc0 = Array::<f32>::new(MAX_GEMV_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_GEMV_BATCH);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * blocks_per_row * 32usize;
        let rsm0 = row0 * blocks_per_row * 8usize;
        let rq1 = select(has_r1, row1 * blocks_per_row * 32usize, rq0);
        let rsm1 = select(has_r1, row1 * blocks_per_row * 8usize, rsm0);

        let mut x_lo = Array::<f32>::new(16usize);
        let mut x_hi = Array::<f32>::new(16usize);

        let mut w_idx = lane;
        while w_idx < w_end {
            let b_idx = w_idx / 32usize;
            let local_w = w_idx % 32usize;
            let chunk = local_w / 8usize;
            let in_chunk_w = local_w % 8usize;
            let k_base = b_idx * 256usize + chunk * 64usize + in_chunk_w * 4usize;

            #[unroll]
            for b in 0..batch_u {
                let xb = b * cols_u + k_base;
                #[unroll]
                for bi in 0..4usize {
                    x_lo[b * 4usize + bi] = x[xb + bi];
                    x_hi[b * 4usize + bi] = x[xb + bi + 32usize];
                }
            }

            let sm_off0 = rsm0 + b_idx * 8usize + chunk * 2usize;
            let sm0_a = scales_mins[sm_off0];
            let sm1_a = scales_mins[sm_off0 + 1usize];
            let q_a = qs[rq0 + w_idx];

            let sm_off1 = rsm1 + b_idx * 8usize + chunk * 2usize;
            let sm0_b = scales_mins[sm_off1];
            let sm1_b = scales_mins[sm_off1 + 1usize];
            let q_b = qs[rq1 + w_idx];

            let d1_a = unpack_f16_lo(sm0_a);
            let m1_a = unpack_f16_hi(sm0_a);
            let d2_a = unpack_f16_lo(sm1_a);
            let m2_a = unpack_f16_hi(sm1_a);

            let d1_b = unpack_f16_lo(sm0_b);
            let m1_b = unpack_f16_hi(sm0_b);
            let d2_b = unpack_f16_lo(sm1_b);
            let m2_b = unpack_f16_hi(sm1_b);

            #[unroll]
            for bi in 0..4usize {
                let ba = (q_a >> ((bi * 8usize) as u32)) & 0xFFu32;
                let w0_a = d1_a * f32::cast_from(ba & 0x0Fu32) - m1_a;
                let w1_a = d2_a * f32::cast_from(ba >> 4u32) - m2_a;

                let bb = (q_b >> ((bi * 8usize) as u32)) & 0xFFu32;
                let w0_b = d1_b * f32::cast_from(bb & 0x0Fu32) - m1_b;
                let w1_b = d2_b * f32::cast_from(bb >> 4u32) - m2_b;

                #[unroll]
                for b in 0..batch_u {
                    let xl = x_lo[b * 4usize + bi];
                    let xh = x_hi[b * 4usize + bi];
                    acc0[b] = acc0[b] + w0_a * xl + w1_a * xh;
                    acc1[b] = acc1[b] + w0_b * xl + w1_b * xh;
                }
            }
            w_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let s0 = plane_sum(acc0[b]);
        let s1 = plane_sum(acc1[b]);
        if UNIT_POS_PLANE == 0u32 {
            if has_r0 {
                out[b * rows_u + row0] = s0;
            }
            if has_r1 {
                out[b * rows_u + row1] = s1;
            }
        }
    }
}

/// Multi-token (`batch in 2..=4`) Row-Pair UMA-SoA `Q4_K` GEMV using `w_end = blocks_per_row * 32`
/// (100% SIMD/wave utilization, unpack-once weights) and 128-bit `vec4` loads for `x`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_soa_row_pair_b2_4_xvec4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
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
    let w_end = blocks_per_row * 32usize;
    let x_vec4_stride = cols_u / 4usize;
    let batch_u = batch as usize;

    let mut acc0 = Array::<f32>::new(MAX_GEMV_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_GEMV_BATCH);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * blocks_per_row * 32usize;
        let rsm0 = row0 * blocks_per_row * 8usize;
        let rq1 = select(has_r1, row1 * blocks_per_row * 32usize, rq0);
        let rsm1 = select(has_r1, row1 * blocks_per_row * 8usize, rsm0);

        let mut x_lo = Array::<f32>::new(16usize);
        let mut x_hi = Array::<f32>::new(16usize);

        let mut w_idx = lane;
        while w_idx < w_end {
            let b_idx = w_idx / 32usize;
            let local_w = w_idx % 32usize;
            let chunk = local_w / 8usize;
            let in_chunk_w = local_w % 8usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + in_chunk_w;

            #[unroll]
            for b in 0..batch_u {
                let x_base = b * x_vec4_stride + xv_base;
                let v_lo = x[x_base];
                let v_hi = x[x_base + 8usize];
                #[unroll]
                for bi in 0..4usize {
                    x_lo[b * 4usize + bi] = v_lo.extract(bi);
                    x_hi[b * 4usize + bi] = v_hi.extract(bi);
                }
            }

            let sm_off0 = rsm0 + b_idx * 8usize + chunk * 2usize;
            let sm0_a = scales_mins[sm_off0];
            let sm1_a = scales_mins[sm_off0 + 1usize];
            let q_a = qs[rq0 + w_idx];

            let sm_off1 = rsm1 + b_idx * 8usize + chunk * 2usize;
            let sm0_b = scales_mins[sm_off1];
            let sm1_b = scales_mins[sm_off1 + 1usize];
            let q_b = qs[rq1 + w_idx];

            let d1_a = unpack_f16_lo(sm0_a);
            let neg_m1_a = 0.0f32 - unpack_f16_hi(sm0_a);
            let d2_a = unpack_f16_lo(sm1_a);
            let neg_m2_a = 0.0f32 - unpack_f16_hi(sm1_a);

            let d1_b = unpack_f16_lo(sm0_b);
            let neg_m1_b = 0.0f32 - unpack_f16_hi(sm0_b);
            let d2_b = unpack_f16_lo(sm1_b);
            let neg_m2_b = 0.0f32 - unpack_f16_hi(sm1_b);

            #[unroll]
            for bi in 0..4usize {
                let ba = (q_a >> ((bi * 8usize) as u32)) & 0xFFu32;
                let w0_a = fma(f32::cast_from(ba & 0x0Fu32), d1_a, neg_m1_a);
                let w1_a = fma(f32::cast_from(ba >> 4u32), d2_a, neg_m2_a);

                let bb = (q_b >> ((bi * 8usize) as u32)) & 0xFFu32;
                let w0_b = fma(f32::cast_from(bb & 0x0Fu32), d1_b, neg_m1_b);
                let w1_b = fma(f32::cast_from(bb >> 4u32), d2_b, neg_m2_b);

                #[unroll]
                for b in 0..batch_u {
                    let xl = x_lo[b * 4usize + bi];
                    let xh = x_hi[b * 4usize + bi];
                    acc0[b] = fma(w1_a, xh, fma(w0_a, xl, acc0[b]));
                    acc1[b] = fma(w1_b, xh, fma(w0_b, xl, acc1[b]));
                }
            }
            w_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let s0 = plane_sum(acc0[b]);
        let s1 = plane_sum(acc1[b]);
        if UNIT_POS_PLANE == 0u32 {
            if has_r0 {
                out[b * rows_u + row0] = s0;
            }
            if has_r1 {
                out[b * rows_u + row1] = s1;
            }
        }
    }
}

/// Direct GGML `Q4_K` GEMV without SoA repacking (144-byte unaligned super-blocks,
/// on-the-fly 6-bit scale decoding). Used for apples-to-apples benchmarking vs `gemv_q4k_soa`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4k_direct_kernel(
    raw_u32: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let row_bytes = blocks_per_row * 144usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_byte_base = (row as usize) * row_bytes;
        let total_sub_items = blocks_per_row * 128usize; // 128 q-bytes per super-block
        let mut q_idx = lane;
        while q_idx < total_sub_items {
            let b_idx = q_idx / 128usize;
            let local_q = q_idx % 128usize;
            let sb_off = row_byte_base + b_idx * 144usize;

            let d = unpack_f16_lo(read_u16_byte_offset(raw_u32, sb_off));
            let dmin = unpack_f16_lo(read_u16_byte_offset(raw_u32, sb_off + 2usize));

            let chunk = local_q / 32usize;
            let l = local_q % 32usize;
            let j0 = chunk * 2usize;
            let j1 = j0 + 1usize;

            let sc0 = if j0 < 4usize {
                read_u8_byte_offset(raw_u32, sb_off + 4usize + j0) & 63u32
            } else {
                let lo = read_u8_byte_offset(raw_u32, sb_off + 4usize + j0 + 4usize) & 0xFu32;
                let hi =
                    (read_u8_byte_offset(raw_u32, sb_off + 4usize + j0 - 4usize) >> 6u32) << 4u32;
                lo | hi
            };
            let m0 = if j0 < 4usize {
                read_u8_byte_offset(raw_u32, sb_off + 4usize + j0 + 4usize) & 63u32
            } else {
                let lo = read_u8_byte_offset(raw_u32, sb_off + 4usize + j0 + 4usize) >> 4u32;
                let hi = (read_u8_byte_offset(raw_u32, sb_off + 4usize + j0) >> 6u32) << 4u32;
                lo | hi
            };
            let sc1 = if j1 < 4usize {
                read_u8_byte_offset(raw_u32, sb_off + 4usize + j1) & 63u32
            } else {
                let lo = read_u8_byte_offset(raw_u32, sb_off + 4usize + j1 + 4usize) & 0xFu32;
                let hi =
                    (read_u8_byte_offset(raw_u32, sb_off + 4usize + j1 - 4usize) >> 6u32) << 4u32;
                lo | hi
            };
            let m1 = if j1 < 4usize {
                read_u8_byte_offset(raw_u32, sb_off + 4usize + j1 + 4usize) & 63u32
            } else {
                let lo = read_u8_byte_offset(raw_u32, sb_off + 4usize + j1 + 4usize) >> 4u32;
                let hi = (read_u8_byte_offset(raw_u32, sb_off + 4usize + j1) >> 6u32) << 4u32;
                lo | hi
            };

            let d1 = d * f32::cast_from(sc0);
            let min1 = dmin * f32::cast_from(m0);
            let d2 = d * f32::cast_from(sc1);
            let min2 = dmin * f32::cast_from(m1);

            let byte = read_u8_byte_offset(raw_u32, sb_off + 16usize + local_q);
            let w0 = d1 * f32::cast_from(byte & 0x0Fu32) - min1;
            let w1 = d2 * f32::cast_from(byte >> 4u32) - min2;

            let k0 = b_idx * 256usize + chunk * 64usize + l;
            #[unroll]
            for b in 0..batch_u {
                let xb = b * cols_u;
                acc[b] = acc[b] + w0 * x[xb + k0] + w1 * x[xb + k0 + 32usize];
            }
            q_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if (row as usize) < rows_u && UNIT_POS_PLANE == 0u32 {
            out[b * rows_u + (row as usize)] = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    batch: usize,
    ksplit: u32,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let blocks_per_row = cols / 256;
    let eff_ksplit = ksplit.max(1).min(blocks_per_row as u32).max(1);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);

    let min_row4_rows = if dev.profile.plane_dim >= 64 {
        2048
    } else {
        64
    };
    if eff_ksplit > 1
        && let Some(scratch) = partial_scratch
    {
        unsafe {
            gemv_q4k_soa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, eff_ksplit),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_arg(),
                scratch.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
                eff_ksplit,
            );
            let total = batch * rows;
            let red_cubes = (total as u32).div_ceil(256).max(1);
            reduce_ksplit_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(red_cubes, 1, 1),
                CubeDim::new_1d(256),
                scratch.as_arg(),
                out.as_arg(),
                rows as u32,
                batch as u32,
                eff_ksplit,
            );
        }
        dev.record_launch();
        dev.record_launch();
    } else if batch == 1
        && rows >= min_row4_rows
        && !dev.supports_f16
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && cols >= 256
    {
        let desired_cdim = dev.profile.preferred_row4_cube_dim();
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
        unsafe {
            gemv_q4k_soa_row4_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
    } else if batch <= 4 && rows >= 64 {
        gemv_q4k_soa_row_pair(dev, qs, scales_mins, x, out, rows, cols, batch);
    } else {
        unsafe {
            gemv_q4k_soa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
                1,
            );
        }
        dev.record_launch();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_row_pair(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=4).contains(&batch));
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    if batch == 1 && qs.len.is_multiple_of(4) && x.len.is_multiple_of(4) && cols >= 256 {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q4k_soa_row_pair_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if (2..=4).contains(&batch) && x.len.is_multiple_of(4) && cols >= 256 {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q4k_soa_row_pair_b2_4_xvec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q4k_soa_row_pair_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4k_soa_gate_up_act(
    dev: &UmaDevice,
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
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let rpp = if batch == 1 { 2 } else { 1 };
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, rpp);
    if batch == 1 {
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
            );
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
            );
        }
    }
    dev.record_launch();
}

/// Fused UMA-SoA `Q4_K` Gate + Up + GeGLU (`batch in 1..=4`), computing `gelu_tanh(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_gate_up_geglu(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
        );
    }
    dev.record_launch();
}

/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`, `2 rows/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_gate_up_geglu_b1(
    dev: &UmaDevice,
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
        );
    }
    dev.record_launch();
}

/// Fused UMA-SoA `Q4_K x Q8_1` `dp4a` Gate + Up + GeGLU (`batch == 1`),
/// writing quantized `Q8_1` intermediates directly into `(out_qs, out_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
    dev: &UmaDevice,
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
        );
    }
    dev.record_launch();
}

/// Fused Dual-Matrix (`Q+K`) UMA-SoA `Q4_K` projection (`batch in 1..=4`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_dual(
    dev: &UmaDevice,
    a_qs: &GpuBuffer,
    a_sm: &GpuBuffer,
    a_rows: usize,
    b_qs: &GpuBuffer,
    b_sm: &GpuBuffer,
    b_rows: usize,
    x: &GpuBuffer,
    a_out: &GpuBuffer,
    b_out: &GpuBuffer,
    cols: usize,
    batch: usize,
) {
    assert!((1..=4).contains(&batch));
    debug_assert!(
        a_qs.len.is_multiple_of(4)
            && b_qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
    );
    let a_planes = a_rows.div_ceil(2);
    let b_planes = b_rows.div_ceil(2);
    let total_planes = (a_planes + b_planes).max(1) as u32;
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(a_rows + b_rows);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let plane_dim = dev.profile.plane_dim.max(1);
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = total_planes.div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);

    if batch == 1 {
        unsafe {
            gemv_q4k_soa_dual_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                a_qs.as_vec4_arg(),
                a_sm.as_arg(),
                b_qs.as_vec4_arg(),
                b_sm.as_arg(),
                x.as_vec4_arg(),
                a_out.as_arg(),
                b_out.as_arg(),
                a_rows as u32,
                b_rows as u32,
                a_planes as u32,
                cols as u32,
                cubes_x,
            );
        }
    } else {
        unsafe {
            gemv_q4k_soa_dual_b2_4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                a_qs.as_vec4_arg(),
                a_sm.as_arg(),
                b_qs.as_vec4_arg(),
                b_sm.as_arg(),
                x.as_vec4_arg(),
                a_out.as_arg(),
                b_out.as_arg(),
                a_rows as u32,
                b_rows as u32,
                a_planes as u32,
                cols as u32,
                cubes_x,
                batch as u32,
            );
        }
    }
    dev.record_launch();
}

pub fn gemv_q4k_direct(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q4k_direct_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Row-Pair UMA-SoA `Q5_K` GEMV (`batch == 1`) using 128-bit `vec4` loads for weights & `x`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q5k_soa_row_pair_b1_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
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

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let r0_base = row0 * v_end;
        let r1_base = select(has_r1, row1 * v_end, r0_base);

        let mut v_idx = lane;
        while v_idx < v_end {
            let sm0 = scales_mins[r0_base + v_idx];
            let qh0 = qh[r0_base + v_idx];
            let qs0 = qs[r0_base + v_idx];

            let sm1 = scales_mins[r1_base + v_idx];
            let qh1 = qh[r1_base + v_idx];
            let qs1 = qs[r1_base + v_idx];

            let d0 = unpack_f16_lo(sm0);
            let m0 = unpack_f16_hi(sm0);
            let d1 = unpack_f16_lo(sm1);
            let m1 = unpack_f16_hi(sm1);

            let xv_base = v_idx * 8usize;
            #[unroll]
            for wi in 0..4usize {
                let qw0 = qs0.extract(wi);
                let qw1 = qs1.extract(wi);
                let xv0 = x[xv_base + wi * 2usize];
                let xv1 = x[xv_base + wi * 2usize + 1usize];

                #[unroll]
                for ni in 0..4usize {
                    let xf = xv0.extract(ni);
                    let sh4 = (ni * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni) as u32;

                    let q0_val = ((qw0 >> sh4) & 0x0Fu32) | (((qh0 >> hb_sh) & 1u32) << 4u32);
                    acc0 = fma(d0 * f32::cast_from(q0_val) - m0, xf, acc0);

                    let q1_val = ((qw1 >> sh4) & 0x0Fu32) | (((qh1 >> hb_sh) & 1u32) << 4u32);
                    acc1 = fma(d1 * f32::cast_from(q1_val) - m1, xf, acc1);
                }
                #[unroll]
                for ni in 0..4usize {
                    let xf = xv1.extract(ni);
                    let sh4 = ((ni + 4usize) * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni + 4usize) as u32;

                    let q0_val = ((qw0 >> sh4) & 0x0Fu32) | (((qh0 >> hb_sh) & 1u32) << 4u32);
                    acc0 = fma(d0 * f32::cast_from(q0_val) - m0, xf, acc0);

                    let q1_val = ((qw1 >> sh4) & 0x0Fu32) | (((qh1 >> hb_sh) & 1u32) << 4u32);
                    acc1 = fma(d1 * f32::cast_from(q1_val) - m1, xf, acc1);
                }
            }
            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = s0;
        }
        if has_r1 {
            out[row1] = s1;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn gemv_q5k_soa_kernel(
    qs: &[u32],
    qh: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = (cols_u / 256usize) * 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    if row < rows_u {
        let sub_base = row * n_sub;
        let q_base = row * n_sub * 4usize;
        let mut s_idx = lane;
        while s_idx < n_sub {
            let sm = scales_mins[sub_base + s_idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let qh_w = qh[sub_base + s_idx];
            #[unroll]
            for wi in 0..4usize {
                let qw = qs[q_base + s_idx * 4usize + wi];
                #[unroll]
                for ni in 0..8usize {
                    let e = wi * 8usize + ni;
                    let k = s_idx * 32usize + e;
                    let qv = ((qw >> ((ni * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> (e as u32)) & 1u32) << 4u32);
                    let w = d * f32::cast_from(qv) - m;
                    if batch > 0u32 {
                        acc0 = fma(w, x[k], acc0);
                    }
                    if batch > 1u32 {
                        acc1 = fma(w, x[cols_u + k], acc1);
                    }
                    if batch > 2u32 {
                        acc2 = fma(w, x[2usize * cols_u + k], acc2);
                    }
                    if batch > 3u32 {
                        acc3 = fma(w, x[3usize * cols_u + k], acc3);
                    }
                    if batch > 4u32 {
                        acc4 = fma(w, x[4usize * cols_u + k], acc4);
                    }
                    if batch > 5u32 {
                        acc5 = fma(w, x[5usize * cols_u + k], acc5);
                    }
                    if batch > 6u32 {
                        acc6 = fma(w, x[6usize * cols_u + k], acc6);
                    }
                    if batch > 7u32 {
                        acc7 = fma(w, x[7usize * cols_u + k], acc7);
                    }
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    let s4 = plane_sum(acc4);
    let s5 = plane_sum(acc5);
    let s6 = plane_sum(acc6);
    let s7 = plane_sum(acc7);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        if batch > 0u32 {
            out[row] = s0;
        }
        if batch > 1u32 {
            out[rows_u + row] = s1;
        }
        if batch > 2u32 {
            out[2usize * rows_u + row] = s2;
        }
        if batch > 3u32 {
            out[3usize * rows_u + row] = s3;
        }
        if batch > 4u32 {
            out[4usize * rows_u + row] = s4;
        }
        if batch > 5u32 {
            out[5usize * rows_u + row] = s5;
        }
        if batch > 6u32 {
            out[6usize * rows_u + row] = s6;
        }
        if batch > 7u32 {
            out[7usize * rows_u + row] = s7;
        }
    }
}

/// Row-Quad UMA-SoA `Q6_K` GEMV (`batch == 1`) using 128-bit `vec4` loads and factored `d`/`32*x_sum`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q6k_soa_row4_b1_vec4_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row0 = (plane_id * 4u32) as usize;
    let row1 = row0 + 1usize;
    let row2 = row0 + 2usize;
    let row3 = row0 + 3usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let has_r2 = row2 < rows_u;
    let has_r3 = row3 < rows_u;

    if has_r0 {
        let r0_v = row0 * v_end;
        let r1_v = select(has_r1, row1 * v_end, r0_v);
        let r2_v = select(has_r2, row2 * v_end, r0_v);
        let r3_v = select(has_r3, row3 * v_end, r0_v);
        let r0_qh = r0_v * 2usize;
        let r1_qh = r1_v * 2usize;
        let r2_qh = r2_v * 2usize;
        let r3_qh = r3_v * 2usize;

        let mut v_idx = lane;
        while v_idx < v_end {
            let sc0 = scales[r0_v + v_idx];
            let sc1 = scales[r1_v + v_idx];
            let sc2 = scales[r2_v + v_idx];
            let sc3 = scales[r3_v + v_idx];
            let qh_off = v_idx * 2usize;
            let qh0_a = qh[r0_qh + qh_off];
            let qh0_b = qh[r0_qh + qh_off + 1usize];
            let qh1_a = qh[r1_qh + qh_off];
            let qh1_b = qh[r1_qh + qh_off + 1usize];
            let qh2_a = qh[r2_qh + qh_off];
            let qh2_b = qh[r2_qh + qh_off + 1usize];
            let qh3_a = qh[r3_qh + qh_off];
            let qh3_b = qh[r3_qh + qh_off + 1usize];

            let ql0 = ql[r0_v + v_idx];
            let ql1 = ql[r1_v + v_idx];
            let ql2 = ql[r2_v + v_idx];
            let ql3 = ql[r3_v + v_idx];
            let xv_base = v_idx * 8usize;

            #[unroll]
            for half in 0..2usize {
                let d0 = select(half == 0usize, unpack_f16_lo(sc0), unpack_f16_hi(sc0));
                let d1 = select(half == 0usize, unpack_f16_lo(sc1), unpack_f16_hi(sc1));
                let d2 = select(half == 0usize, unpack_f16_lo(sc2), unpack_f16_hi(sc2));
                let d3 = select(half == 0usize, unpack_f16_lo(sc3), unpack_f16_hi(sc3));
                let hw0 = select(half == 0usize, qh0_a, qh0_b);
                let hw1 = select(half == 0usize, qh1_a, qh1_b);
                let hw2 = select(half == 0usize, qh2_a, qh2_b);
                let hw3 = select(half == 0usize, qh3_a, qh3_b);

                let mut x_sum = 0.0f32;
                let mut qd0 = 0.0f32;
                let mut qd1 = 0.0f32;
                let mut qd2 = 0.0f32;
                let mut qd3 = 0.0f32;

                #[unroll]
                for sub in 0..2usize {
                    let wi = half * 2usize + sub;
                    let lw0 = ql0.extract(wi);
                    let lw1 = ql1.extract(wi);
                    let lw2 = ql2.extract(wi);
                    let lw3 = ql3.extract(wi);
                    let xv0 = x[xv_base + wi * 2usize];
                    let xv1 = x[xv_base + wi * 2usize + 1usize];

                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv0.extract(ni);
                        x_sum += xf;
                        let sh4 = (ni * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni) * 2usize) as u32;
                        let q0_u6 = ((lw0 >> sh4) & 0x0Fu32) | (((hw0 >> sh2) & 3u32) << 4u32);
                        let q1_u6 = ((lw1 >> sh4) & 0x0Fu32) | (((hw1 >> sh2) & 3u32) << 4u32);
                        let q2_u6 = ((lw2 >> sh4) & 0x0Fu32) | (((hw2 >> sh2) & 3u32) << 4u32);
                        let q3_u6 = ((lw3 >> sh4) & 0x0Fu32) | (((hw3 >> sh2) & 3u32) << 4u32);
                        qd0 = fma(f32::cast_from(q0_u6), xf, qd0);
                        qd1 = fma(f32::cast_from(q1_u6), xf, qd1);
                        qd2 = fma(f32::cast_from(q2_u6), xf, qd2);
                        qd3 = fma(f32::cast_from(q3_u6), xf, qd3);
                    }
                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv1.extract(ni);
                        x_sum += xf;
                        let sh4 = ((ni + 4usize) * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni + 4usize) * 2usize) as u32;
                        let q0_u6 = ((lw0 >> sh4) & 0x0Fu32) | (((hw0 >> sh2) & 3u32) << 4u32);
                        let q1_u6 = ((lw1 >> sh4) & 0x0Fu32) | (((hw1 >> sh2) & 3u32) << 4u32);
                        let q2_u6 = ((lw2 >> sh4) & 0x0Fu32) | (((hw2 >> sh2) & 3u32) << 4u32);
                        let q3_u6 = ((lw3 >> sh4) & 0x0Fu32) | (((hw3 >> sh2) & 3u32) << 4u32);
                        qd0 = fma(f32::cast_from(q0_u6), xf, qd0);
                        qd1 = fma(f32::cast_from(q1_u6), xf, qd1);
                        qd2 = fma(f32::cast_from(q2_u6), xf, qd2);
                        qd3 = fma(f32::cast_from(q3_u6), xf, qd3);
                    }
                }
                let x32 = 32.0f32 * x_sum;
                acc0 += d0 * (qd0 - x32);
                acc1 += d1 * (qd1 - x32);
                acc2 += d2 * (qd2 - x32);
                acc3 += d3 * (qd3 - x32);
            }
            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = s0;
        }
        if has_r1 {
            out[row1] = s1;
        }
        if has_r2 {
            out[row2] = s2;
        }
        if has_r3 {
            out[row3] = s3;
        }
    }
}

/// Row-Pair UMA-SoA `Q6_K` GEMV (`batch == 1`) using 128-bit `vec4` loads for `ql` & `x`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q6k_soa_row_pair_b1_vec4_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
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

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let r0_v = row0 * v_end;
        let r1_v = select(has_r1, row1 * v_end, r0_v);
        let r0_qh = row0 * v_end * 2usize;
        let r1_qh = select(has_r1, row1 * v_end * 2usize, r0_qh);

        let mut v_idx = lane;
        while v_idx < v_end {
            let sc0 = scales[r0_v + v_idx];
            let sc1 = scales[r1_v + v_idx];
            let s00 = unpack_f16_lo(sc0);
            let s01 = unpack_f16_hi(sc0);
            let s10 = unpack_f16_lo(sc1);
            let s11 = unpack_f16_hi(sc1);

            let qh0_a = qh[r0_qh + v_idx * 2usize];
            let qh0_b = qh[r0_qh + v_idx * 2usize + 1usize];
            let qh1_a = qh[r1_qh + v_idx * 2usize];
            let qh1_b = qh[r1_qh + v_idx * 2usize + 1usize];

            let ql0 = ql[r0_v + v_idx];
            let ql1 = ql[r1_v + v_idx];
            let xv_base = v_idx * 8usize;

            #[unroll]
            for half in 0..2usize {
                let d0 = select(half == 0usize, s00, s01);
                let d1 = select(half == 0usize, s10, s11);
                let hw0 = select(half == 0usize, qh0_a, qh0_b);
                let hw1 = select(half == 0usize, qh1_a, qh1_b);
                let mut x_sum = 0.0f32;
                let mut qd0 = 0.0f32;
                let mut qd1 = 0.0f32;

                #[unroll]
                for sub in 0..2usize {
                    let wi = half * 2usize + sub;
                    let lw0 = ql0.extract(wi);
                    let lw1 = ql1.extract(wi);
                    let xv0 = x[xv_base + wi * 2usize];
                    let xv1 = x[xv_base + wi * 2usize + 1usize];

                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv0.extract(ni);
                        x_sum += xf;
                        let sh4 = (ni * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni) * 2usize) as u32;
                        let q0_u6 = ((lw0 >> sh4) & 0x0Fu32) | (((hw0 >> sh2) & 3u32) << 4u32);
                        qd0 = fma(f32::cast_from(q0_u6), xf, qd0);
                        let q1_u6 = ((lw1 >> sh4) & 0x0Fu32) | (((hw1 >> sh2) & 3u32) << 4u32);
                        qd1 = fma(f32::cast_from(q1_u6), xf, qd1);
                    }
                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv1.extract(ni);
                        x_sum += xf;
                        let sh4 = ((ni + 4usize) * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni + 4usize) * 2usize) as u32;
                        let q0_u6 = ((lw0 >> sh4) & 0x0Fu32) | (((hw0 >> sh2) & 3u32) << 4u32);
                        qd0 = fma(f32::cast_from(q0_u6), xf, qd0);
                        let q1_u6 = ((lw1 >> sh4) & 0x0Fu32) | (((hw1 >> sh2) & 3u32) << 4u32);
                        qd1 = fma(f32::cast_from(q1_u6), xf, qd1);
                    }
                }
                let x32 = 32.0f32 * x_sum;
                acc0 += d0 * (qd0 - x32);
                acc1 += d1 * (qd1 - x32);
            }
            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = s0;
        }
        if has_r1 {
            out[row1] = s1;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn gemv_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = (cols_u / 256usize) * 16usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    if row < rows_u {
        let qh_base = row * n_sub;
        let sc_base = row * (n_sub / 2usize);
        let ql_base = row * (n_sub * 2usize);
        let mut s_idx = lane;
        while s_idx < n_sub {
            let sc_w = scales[sc_base + s_idx / 2usize];
            let d = select(
                (s_idx % 2usize) == 0usize,
                unpack_f16_lo(sc_w),
                unpack_f16_hi(sc_w),
            );
            let qh_w = qh[qh_base + s_idx];
            let neg_32d = -32.0f32 * d;
            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s_idx * 2usize + wi];
                #[unroll]
                for ni in 0..8usize {
                    let e = wi * 8usize + ni;
                    let k = s_idx * 16usize + e;
                    let q_u6 = ((qw >> ((ni * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = fma(f32::cast_from(q_u6), d, neg_32d);
                    if batch > 0u32 {
                        acc0 = fma(w, x[k], acc0);
                    }
                    if batch > 1u32 {
                        acc1 = fma(w, x[cols_u + k], acc1);
                    }
                    if batch > 2u32 {
                        acc2 = fma(w, x[2usize * cols_u + k], acc2);
                    }
                    if batch > 3u32 {
                        acc3 = fma(w, x[3usize * cols_u + k], acc3);
                    }
                    if batch > 4u32 {
                        acc4 = fma(w, x[4usize * cols_u + k], acc4);
                    }
                    if batch > 5u32 {
                        acc5 = fma(w, x[5usize * cols_u + k], acc5);
                    }
                    if batch > 6u32 {
                        acc6 = fma(w, x[6usize * cols_u + k], acc6);
                    }
                    if batch > 7u32 {
                        acc7 = fma(w, x[7usize * cols_u + k], acc7);
                    }
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    let s4 = plane_sum(acc4);
    let s5 = plane_sum(acc5);
    let s6 = plane_sum(acc6);
    let s7 = plane_sum(acc7);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        if batch > 0u32 {
            out[row] = s0;
        }
        if batch > 1u32 {
            out[rows_u + row] = s1;
        }
        if batch > 2u32 {
            out[2usize * rows_u + row] = s2;
        }
        if batch > 3u32 {
            out[3usize * rows_u + row] = s3;
        }
        if batch > 4u32 {
            out[4usize * rows_u + row] = s4;
        }
        if batch > 5u32 {
            out[5usize * rows_u + row] = s5;
        }
        if batch > 6u32 {
            out[6usize * rows_u + row] = s6;
        }
        if batch > 7u32 {
            out[7usize * rows_u + row] = s7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1
        && rows >= 32
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && cols >= 256
    {
        let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q5k_soa_row_pair_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                qh.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 2
        && !dev.supports_f16
        && cols >= 256
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        crate::gemm::gemm_q5k_soa(dev, qs, qh, scales_mins, x, out, batch, rows, cols);
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q5k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_soa(
    dev: &UmaDevice,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let min_row4_rows = if dev.profile.plane_dim >= 64 {
        2048
    } else {
        64
    };
    if batch == 1
        && rows >= min_row4_rows
        && !dev.supports_f16
        && ql.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && cols >= 256
    {
        let desired_cdim = dev.profile.preferred_row4_cube_dim();
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
        unsafe {
            gemv_q6k_soa_row4_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                ql.as_vec4_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch == 1
        && rows >= 32
        && ql.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && cols >= 256
    {
        let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q6k_soa_row_pair_b1_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                ql.as_vec4_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 2 && !dev.supports_f16 && cols >= 256 && x.len.is_multiple_of(4) {
        crate::gemm::gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, rows, cols);
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q5_K` x `Q8_1` (`1` row per plane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q5k_soa_q8_1_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = cols_u / 32usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let sub_base = row * n_sub;
        let mut s_idx = lane;
        while s_idx < n_sub {
            let idx = sub_base + s_idx;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xq_lo = x_qs[s_idx * 2usize];
            let xq_hi = x_qs[s_idx * 2usize + 1usize];
            let xd = x_scales[s_idx];

            let mut isum = 0i32;
            let mut xsum = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let hb = qh_w >> ((wi * 8usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 1u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 1u32) & 1u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 2u32) & 1u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 3u32) & 1u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 4u32) & 1u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 5u32) & 1u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 6u32) & 1u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 7u32) & 1u32) << 28u32);
                let xw0 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize)
                });
                let xw1 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize + 1usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize + 1usize)
                });
                isum = dp4a(i32::reinterpret(p0), xw0, isum);
                isum = dp4a(i32::reinterpret(p1), xw1, isum);
                xsum = dp4a(ones, xw0, xsum);
                xsum = dp4a(ones, xw1, xsum);
            }
            acc = fma(xd, d * f32::cast_from(isum) - m * f32::cast_from(xsum), acc);
            s_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

/// Decode `(sc0, m0, sc1, m1)` 6-bit scale/min pairs for chunk `0..4` of a raw GGML `Q4_K` block (branchless).
#[cube]
fn decode_q4k_direct_scales(sw0: u32, sw1: u32, sw2: u32, chunk: usize) -> (u32, u32, u32, u32) {
    let is_hi = chunk >= 2usize;
    let sh = ((chunk & 1usize) * 16usize) as u32;
    let s0_lo = (sw0 >> sh) & 63u32;
    let m0_lo = (sw1 >> sh) & 63u32;
    let s1_lo = (sw0 >> (sh + 8u32)) & 63u32;
    let m1_lo = (sw1 >> (sh + 8u32)) & 63u32;
    let sw2_h = sw2 >> sh;
    let s0_hi = (sw2_h & 0x0Fu32) | (((sw0 >> (sh + 6u32)) & 3u32) << 4u32);
    let m0_hi = ((sw2_h >> 4u32) & 0x0Fu32) | (((sw1 >> (sh + 6u32)) & 3u32) << 4u32);
    let s1_hi = ((sw2_h >> 8u32) & 0x0Fu32) | (((sw0 >> (sh + 14u32)) & 3u32) << 4u32);
    let m1_hi = ((sw2_h >> 12u32) & 0x0Fu32) | (((sw1 >> (sh + 14u32)) & 3u32) << 4u32);
    (
        select(is_hi, s0_hi, s0_lo),
        select(is_hi, m0_hi, m0_lo),
        select(is_hi, s1_hi, s1_lo),
        select(is_hi, m1_hi, m1_lo),
    )
}

/// Hardware `dp4a` `B=1` GEMV for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>` per 256-weight super-block,
/// `1` row per plane, 1 full 64-weight chunk per lane). Cuts `hdr`/scale loads and float conversions in half.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4k_direct_q8_1_b1_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_v_base = row * sb_row_v4;
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_base = row_v_base + b_idx * 9usize;
            let hdr = raw_v4[sb_base];
            let qv0 = raw_v4[sb_base + 1usize + chunk * 2usize];
            let qv1 = raw_v4[sb_base + 2usize + chunk * 2usize];
            let d = unpack_f16_lo(hdr.extract(0usize));
            let dmin = unpack_f16_hi(hdr.extract(0usize));
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales(
                hdr.extract(1usize),
                hdr.extract(2usize),
                hdr.extract(3usize),
                chunk,
            );
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);

            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];

            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            let mut sum_lo = 0i32;
            let mut sum_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw0 = qv0.extract(wi);
                let xl0 = i32::reinterpret(xq_lo0.extract(wi));
                let xh0 = i32::reinterpret(xq_hi0.extract(wi));
                dot_lo = dp4a(i32::reinterpret(qw0 & 0x0F0F_0F0Fu32), xl0, dot_lo);
                dot_hi = dp4a(
                    i32::reinterpret((qw0 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh0,
                    dot_hi,
                );
                sum_lo = dp4a(ones, xl0, sum_lo);
                sum_hi = dp4a(ones, xh0, sum_hi);
            }
            #[unroll]
            for wi in 0..4usize {
                let qw1 = qv1.extract(wi);
                let xl1 = i32::reinterpret(xq_lo1.extract(wi));
                let xh1 = i32::reinterpret(xq_hi1.extract(wi));
                dot_lo = dp4a(i32::reinterpret(qw1 & 0x0F0F_0F0Fu32), xl1, dot_lo);
                dot_hi = dp4a(
                    i32::reinterpret((qw1 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh1,
                    dot_hi,
                );
                sum_lo = dp4a(ones, xl1, sum_lo);
                sum_hi = dp4a(ones, xh1, sum_hi);
            }
            acc = fma(
                x_s_lo,
                d0 * f32::cast_from(dot_lo) - min0 * f32::cast_from(sum_lo),
                acc,
            );
            acc = fma(
                x_s_hi,
                d1 * f32::cast_from(dot_hi) - min1 * f32::cast_from(sum_hi),
                acc,
            );
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

/// Hardware `dp4a` `B=1` GEMV for raw GGML `Q4_K` x pre-summed `Q8_1` (`x_sums: &[i32]`).
/// Eliminates all `dp4a(ones, x, sum)` instructions inside the row loop.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4k_direct_q8_1_sums_b1_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_v_base = row * sb_row_v4;
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_base = row_v_base + b_idx * 9usize;
            let hdr = raw_v4[sb_base];
            let qv0 = raw_v4[sb_base + 1usize + chunk * 2usize];
            let qv1 = raw_v4[sb_base + 2usize + chunk * 2usize];
            let d = unpack_f16_lo(hdr.extract(0usize));
            let dmin = unpack_f16_hi(hdr.extract(0usize));
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales(
                hdr.extract(1usize),
                hdr.extract(2usize),
                hdr.extract(3usize),
                chunk,
            );
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);

            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let sum_lo = x_sums[q8_blk_lo];
            let sum_hi = x_sums[q8_blk_hi];

            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw0 = qv0.extract(wi);
                dot_lo = dp4a(
                    i32::reinterpret(qw0 & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_lo0.extract(wi)),
                    dot_lo,
                );
                dot_hi = dp4a(
                    i32::reinterpret((qw0 >> 4u32) & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_hi0.extract(wi)),
                    dot_hi,
                );
            }
            #[unroll]
            for wi in 0..4usize {
                let qw1 = qv1.extract(wi);
                dot_lo = dp4a(
                    i32::reinterpret(qw1 & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_lo1.extract(wi)),
                    dot_lo,
                );
                dot_hi = dp4a(
                    i32::reinterpret((qw1 >> 4u32) & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_hi1.extract(wi)),
                    dot_hi,
                );
            }
            acc = fma(
                x_s_lo,
                d0 * f32::cast_from(dot_lo) - min0 * f32::cast_from(sum_lo),
                acc,
            );
            acc = fma(
                x_s_hi,
                d1 * f32::cast_from(dot_hi) - min1 * f32::cast_from(sum_hi),
                acc,
            );
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

/// Launch raw GGML `Q4_K x Q8_1` (pre-summed) `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_direct_q8_1_sums_b1(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q4k_direct_q8_1_sums_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_vec4_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q5_K` x pre-summed `Q8_1` (`x_sums: &[i32]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q5k_soa_q8_1_sums_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = cols_u / 32usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let sub_base = row * n_sub;
        let mut s_idx = lane;
        while s_idx < n_sub {
            let idx = sub_base + s_idx;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xq_lo = x_qs[s_idx * 2usize];
            let xq_hi = x_qs[s_idx * 2usize + 1usize];
            let xd = x_scales[s_idx];
            let xsum = x_sums[s_idx];

            let mut isum = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let hb = qh_w >> ((wi * 8usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 1u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 1u32) & 1u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 2u32) & 1u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 3u32) & 1u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 4u32) & 1u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 5u32) & 1u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 6u32) & 1u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 7u32) & 1u32) << 28u32);
                let xw0 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize)
                });
                let xw1 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize + 1usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize + 1usize)
                });
                isum = dp4a(i32::reinterpret(p0), xw0, isum);
                isum = dp4a(i32::reinterpret(p1), xw1, isum);
            }
            acc = fma(xd, d * f32::cast_from(isum) - m * f32::cast_from(xsum), acc);
            s_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa_q8_1_sums_b1(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q5k_soa_q8_1_sums_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Read a 2-byte-aligned `u32` from `raw` at `byte_off` (safe for `byte_off + 4 <= raw.len()*4`).
#[cube]
fn read_u32_haligned(raw: &[u32], byte_off: usize) -> u32 {
    let wi = byte_off / 4usize;
    let w0 = raw[wi];
    if (byte_off & 2usize) != 0usize {
        (w0 >> 16u32) | (raw[wi + 1usize] << 16u32)
    } else {
        w0
    }
}

/// Read a 2-byte-aligned `f16` at `byte_off` from `raw` and convert to `f32`.
#[cube]
fn read_f16_haligned(raw: &[u32], byte_off: usize) -> f32 {
    let w = raw[byte_off / 4usize];
    if (byte_off & 2usize) != 0usize {
        unpack_f16_hi(w)
    } else {
        unpack_f16_lo(w)
    }
}

/// Sign-extend byte `byte_idx` (`0..4`) of a `u32` word as `f32`.
#[cube]
fn sign_ext_i8_f32(word: u32, byte_idx: u32) -> f32 {
    let b = (word >> (byte_idx * 8u32)) & 0xFFu32;
    select(b >= 128u32, f32::cast_from(b) - 256.0f32, f32::cast_from(b))
}

/// Hardware `dp4a` `B=1` GEMV for compact raw GGML `Q6_K` (`210 B/sb`, `cols % 512 == 0`).
/// Saves 6.3% DRAM bytes vs `Q6KSoA` (`224 B/sb`) and packs 4 6-bit weights in 3 bitwise ops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q6k_direct_q8_1_b1_kernel(
    raw_u32: &[u32],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let row_bytes = blocks_per_row * 210usize;
    let n_chunks = blocks_per_row * 16usize; // 2 halves x 8 u32-groups (l = 4*g)
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_byte_base = row * row_bytes;
        let mut c_idx = lane;
        while c_idx < n_chunks {
            let sb = c_idx / 16usize;
            let rem = c_idx % 16usize;
            let half = rem / 8usize;
            let g = rem % 8usize;
            let sb_off = row_byte_base + sb * 210usize;
            let d = read_f16_haligned(raw_u32, sb_off + 208usize);
            let sc_word0 = read_u32_haligned(raw_u32, sb_off + 192usize + half * 8usize);
            let sc_word1 = read_u32_haligned(raw_u32, sb_off + 192usize + half * 8usize + 4usize);
            let sc_bi = (g / 4usize) as u32;
            let sc0 = sign_ext_i8_f32(sc_word0, sc_bi);
            let sc1 = sign_ext_i8_f32(sc_word0, sc_bi + 2u32);
            let sc2 = sign_ext_i8_f32(sc_word1, sc_bi);
            let sc3 = sign_ext_i8_f32(sc_word1, sc_bi + 2u32);

            let ql_off0 = sb_off + half * 64usize + g * 4usize;
            let ql_w0 = read_u32_haligned(raw_u32, ql_off0);
            let ql_w1 = read_u32_haligned(raw_u32, ql_off0 + 32usize);
            let qh_w = read_u32_haligned(raw_u32, sb_off + 128usize + half * 32usize + g * 4usize);

            let q0 = (ql_w0 & 0x0F0F_0F0Fu32) | ((qh_w & 0x0303_0303u32) << 4u32);
            let q1 = (ql_w1 & 0x0F0F_0F0Fu32) | (((qh_w >> 2u32) & 0x0303_0303u32) << 4u32);
            let q2 =
                ((ql_w0 >> 4u32) & 0x0F0F_0F0Fu32) | (((qh_w >> 4u32) & 0x0303_0303u32) << 4u32);
            let q3 =
                ((ql_w1 >> 4u32) & 0x0F0F_0F0Fu32) | (((qh_w >> 6u32) & 0x0303_0303u32) << 4u32);

            let b32_base = sb * 8usize + half * 4usize;
            let xq0 = i32::reinterpret(x_qs[b32_base * 8usize + g]);
            let xq1 = i32::reinterpret(x_qs[(b32_base + 1usize) * 8usize + g]);
            let xq2 = i32::reinterpret(x_qs[(b32_base + 2usize) * 8usize + g]);
            let xq3 = i32::reinterpret(x_qs[(b32_base + 3usize) * 8usize + g]);

            let t0 = x_scales[b32_base]
                * sc0
                * f32::cast_from(
                    dp4a(i32::reinterpret(q0), xq0, 0i32) - 32i32 * dp4a(ones, xq0, 0i32),
                );
            let t1 = x_scales[b32_base + 1usize]
                * sc1
                * f32::cast_from(
                    dp4a(i32::reinterpret(q1), xq1, 0i32) - 32i32 * dp4a(ones, xq1, 0i32),
                );
            let t2 = x_scales[b32_base + 2usize]
                * sc2
                * f32::cast_from(
                    dp4a(i32::reinterpret(q2), xq2, 0i32) - 32i32 * dp4a(ones, xq2, 0i32),
                );
            let t3 = x_scales[b32_base + 3usize]
                * sc3
                * f32::cast_from(
                    dp4a(i32::reinterpret(q3), xq3, 0i32) - 32i32 * dp4a(ones, xq3, 0i32),
                );
            acc = fma(d, t0 + t1 + t2 + t3, acc);
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

/// Launch compact raw GGML `Q6_K` (`210 B/sb`) `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_direct_q8_1_b1(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols >= 512
            && cols.is_multiple_of(512)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q6k_direct_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_arg(),
            x_qs.as_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Scalar `f32` fallback GEMV for compact raw GGML `Q6_K` (`210 B/sb`, `batch in 1..=8`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q6k_direct_kernel(
    raw_u32: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let row_bytes = blocks_per_row * 210usize;
    let n_quads = blocks_per_row * 64usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;
    if row < rows_u {
        let row_byte_base = row * row_bytes;
        let mut idx = lane;
        while idx < n_quads {
            let sb = idx / 64usize;
            let rem = idx % 64usize;
            let half = rem / 32usize;
            let l = rem % 32usize;
            let sb_off = row_byte_base + sb * 210usize;
            let d = read_f16_haligned(raw_u32, sb_off + 208usize);
            let is = half * 8usize + l / 16usize;
            let ql_b0 = read_u8_byte_offset(raw_u32, sb_off + half * 64usize + l);
            let ql_b1 = read_u8_byte_offset(raw_u32, sb_off + half * 64usize + l + 32usize);
            let qh_b = read_u8_byte_offset(raw_u32, sb_off + 128usize + half * 32usize + l);

            let sc0 = sign_ext_i8_f32(read_u8_byte_offset(raw_u32, sb_off + 192usize + is), 0u32);
            let sc1 = sign_ext_i8_f32(
                read_u8_byte_offset(raw_u32, sb_off + 192usize + is + 2usize),
                0u32,
            );
            let sc2 = sign_ext_i8_f32(
                read_u8_byte_offset(raw_u32, sb_off + 192usize + is + 4usize),
                0u32,
            );
            let sc3 = sign_ext_i8_f32(
                read_u8_byte_offset(raw_u32, sb_off + 192usize + is + 6usize),
                0u32,
            );

            let w0 =
                d * sc0 * (f32::cast_from((ql_b0 & 0x0Fu32) | ((qh_b & 3u32) << 4u32)) - 32.0f32);
            let w1 = d
                * sc1
                * (f32::cast_from((ql_b1 & 0x0Fu32) | (((qh_b >> 2u32) & 3u32) << 4u32)) - 32.0f32);
            let w2 = d
                * sc2
                * (f32::cast_from((ql_b0 >> 4u32) | (((qh_b >> 4u32) & 3u32) << 4u32)) - 32.0f32);
            let w3 = d
                * sc3
                * (f32::cast_from((ql_b1 >> 4u32) | (((qh_b >> 6u32) & 3u32) << 4u32)) - 32.0f32);

            let k0 = sb * 256usize + half * 128usize + l;
            if batch > 0u32 {
                acc0 = fma(
                    w3,
                    x[k0 + 96usize],
                    fma(
                        w2,
                        x[k0 + 64usize],
                        fma(w1, x[k0 + 32usize], fma(w0, x[k0], acc0)),
                    ),
                );
            }
            if batch > 1u32 {
                let xb = cols_u + k0;
                acc1 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc1)),
                    ),
                );
            }
            if batch > 2u32 {
                let xb = 2usize * cols_u + k0;
                acc2 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc2)),
                    ),
                );
            }
            if batch > 3u32 {
                let xb = 3usize * cols_u + k0;
                acc3 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc3)),
                    ),
                );
            }
            if batch > 4u32 {
                let xb = 4usize * cols_u + k0;
                acc4 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc4)),
                    ),
                );
            }
            if batch > 5u32 {
                let xb = 5usize * cols_u + k0;
                acc5 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc5)),
                    ),
                );
            }
            if batch > 6u32 {
                let xb = 6usize * cols_u + k0;
                acc6 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc6)),
                    ),
                );
            }
            if batch > 7u32 {
                let xb = 7usize * cols_u + k0;
                acc7 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc7)),
                    ),
                );
            }
            idx += stride;
        }
    }
    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    let s4 = plane_sum(acc4);
    let s5 = plane_sum(acc5);
    let s6 = plane_sum(acc6);
    let s7 = plane_sum(acc7);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        if batch > 0u32 {
            out[row] = s0;
        }
        if batch > 1u32 {
            out[rows_u + row] = s1;
        }
        if batch > 2u32 {
            out[2usize * rows_u + row] = s2;
        }
        if batch > 3u32 {
            out[3usize * rows_u + row] = s3;
        }
        if batch > 4u32 {
            out[4usize * rows_u + row] = s4;
        }
        if batch > 5u32 {
            out[5usize * rows_u + row] = s5;
        }
        if batch > 6u32 {
            out[6usize * rows_u + row] = s6;
        }
        if batch > 7u32 {
            out[7usize * rows_u + row] = s7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_direct(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch) && cols.is_multiple_of(512));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q6k_direct_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Launch raw GGML `Q4_K x Q8_1` `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_direct_q8_1_b1(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q4k_direct_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_vec4_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa_q8_1_b1(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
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
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q5k_soa_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q6_K` x `Q8_1` (`1` row per plane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q6k_soa_q8_1_b1_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blk32 = cols_u / 32usize;
    let n_sub = n_blk32 * 2usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let qh_base = row * n_sub;
        let sc_base = row * n_blk32;
        let ql_base = row * (n_sub * 2usize);
        let mut b = lane;
        while b < n_blk32 {
            let sc_w = scales[sc_base + b];
            let d0 = unpack_f16_lo(sc_w);
            let d1 = unpack_f16_hi(sc_w);
            let xd = x_scales[b];
            let xq0 = x_qs[b * 2usize];
            let xq1 = x_qs[b * 2usize + 1usize];

            // First 16-element sub-block (s0 = 2*b)
            let s0 = b * 2usize;
            let qh0 = qh[qh_base + s0];
            let mut isum0 = 0i32;
            let mut xsum0 = 0i32;
            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s0 * 2usize + wi];
                let hb = qh0 >> ((wi * 16usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 3u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 2u32) & 3u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 4u32) & 3u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 6u32) & 3u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 8u32) & 3u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 10u32) & 3u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 12u32) & 3u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 14u32) & 3u32) << 28u32);
                let xw0 = i32::reinterpret(xq0.extract(wi * 2usize));
                let xw1 = i32::reinterpret(xq0.extract(wi * 2usize + 1usize));
                isum0 = dp4a(i32::reinterpret(p0), xw0, isum0);
                isum0 = dp4a(i32::reinterpret(p1), xw1, isum0);
                xsum0 = dp4a(ones, xw0, xsum0);
                xsum0 = dp4a(ones, xw1, xsum0);
            }

            // Second 16-element sub-block (s1 = 2*b + 1)
            let s1 = s0 + 1usize;
            let qh1 = qh[qh_base + s1];
            let mut isum1 = 0i32;
            let mut xsum1 = 0i32;
            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s1 * 2usize + wi];
                let hb = qh1 >> ((wi * 16usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 3u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 2u32) & 3u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 4u32) & 3u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 6u32) & 3u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 8u32) & 3u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 10u32) & 3u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 12u32) & 3u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 14u32) & 3u32) << 28u32);
                let xw0 = i32::reinterpret(xq1.extract(wi * 2usize));
                let xw1 = i32::reinterpret(xq1.extract(wi * 2usize + 1usize));
                isum1 = dp4a(i32::reinterpret(p0), xw0, isum1);
                isum1 = dp4a(i32::reinterpret(p1), xw1, isum1);
                xsum1 = dp4a(ones, xw0, xsum1);
                xsum1 = dp4a(ones, xw1, xsum1);
            }

            let v0 = d0 * f32::cast_from(isum0 - 32i32 * xsum0);
            let v1 = d1 * f32::cast_from(isum1 - 32i32 * xsum1);
            acc = fma(xd, v0 + v1, acc);
            b += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_soa_q8_1_b1(
    dev: &UmaDevice,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols.is_multiple_of(256)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q6k_soa_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
