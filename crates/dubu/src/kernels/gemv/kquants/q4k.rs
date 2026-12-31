use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{
    decode_q4k_compact_words, q4k_soa_is_compact, unpack_q4k_compact_chunk,
};

/// UMA-SoA `Q4_K` GEMV with K-splitting (`ksplit = 1, 2, 4`):
/// Each plane reads 32 coalesced `u32` words per super-block + 8 pre-multiplied `(d*sc, dmin*m)` F16 pairs.
/// Zero 6-bit scale unpacking bit-twiddling and zero unaligned 144-byte struct striding!
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
    #[comptime] ksplit: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let k_part = CUBE_POS_Z;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let sm_stride = if compact { 5usize } else { 8usize };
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
        let row_sm_off = (row as usize) * blocks_per_row * sm_stride;

        let mut w_idx = w_start + lane;
        while w_idx < w_end {
            let b_idx = w_idx / 32usize;
            let local_w = w_idx % 32usize;
            let chunk = local_w / 8usize; // 0..4
            let in_chunk_w = local_w % 8usize; // 0..8

            let (d1, m1, d2, m2) = if compact {
                unpack_q4k_compact_chunk(scales_mins, row_sm_off + b_idx * 5usize, chunk)
            } else {
                let sm_off = row_sm_off + b_idx * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };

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
pub(crate) fn gemv_q4k_soa_row4_b1_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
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
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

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
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);
        let rsm2 = select(has_r2, row2 * sm_row, rsm0);
        let rsm3 = select(has_r3, row3 * sm_row, rsm0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let xv_base = (b_idx << 6usize) + (chunk << 4usize) + (half << 2usize);

            let qv_0 = qs[rq0 + v_idx];
            let qv_1 = qs[rq1 + v_idx];
            let qv_2 = qs[rq2 + v_idx];
            let qv_3 = qs[rq3 + v_idx];

            let mut x_lo_sum_v = Vector::<f32, Const<4>>::new(0.0f32);
            let mut x_hi_sum_v = Vector::<f32, Const<4>>::new(0.0f32);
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
                x_lo_sum_v = x_lo_sum_v + xlo;
                x_hi_sum_v = x_hi_sum_v + xhi;
                let q0 = qv_0.extract(wi);
                let q1 = qv_1.extract(wi);
                let q2 = qv_2.extract(wi);
                let q3 = qv_3.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);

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
            let x_lo_sum = (x_lo_sum_v.extract(0usize) + x_lo_sum_v.extract(1usize))
                + (x_lo_sum_v.extract(2usize) + x_lo_sum_v.extract(3usize));
            let x_hi_sum = (x_hi_sum_v.extract(0usize) + x_hi_sum_v.extract(1usize))
                + (x_hi_sum_v.extract(2usize) + x_hi_sum_v.extract(3usize));

            // Defer scale loads until after the inner dot loop to cut live u32 registers by 8.
            let sm_off_local = if compact {
                b_idx * 5usize
            } else {
                (b_idx << 3usize) + (chunk << 1usize)
            };
            let sm_off_local2 = if compact {
                sm_off_local + 1usize + chunk
            } else {
                sm_off_local + 1usize
            };
            let sm0_0 = scales_mins[rsm0 + sm_off_local];
            let sm1_0 = scales_mins[rsm0 + sm_off_local2];
            let sm0_1 = scales_mins[rsm1 + sm_off_local];
            let sm1_1 = scales_mins[rsm1 + sm_off_local2];
            let sm0_2 = scales_mins[rsm2 + sm_off_local];
            let sm1_2 = scales_mins[rsm2 + sm_off_local2];
            let sm0_3 = scales_mins[rsm3 + sm_off_local];
            let sm1_3 = scales_mins[rsm3 + sm_off_local2];

            let (d1_0, m1_0, d2_0, m2_0) = if compact {
                decode_q4k_compact_words(sm0_0, sm1_0)
            } else {
                (
                    unpack_f16_lo(sm0_0),
                    unpack_f16_hi(sm0_0),
                    unpack_f16_lo(sm1_0),
                    unpack_f16_hi(sm1_0),
                )
            };
            let (d1_1, m1_1, d2_1, m2_1) = if compact {
                decode_q4k_compact_words(sm0_1, sm1_1)
            } else {
                (
                    unpack_f16_lo(sm0_1),
                    unpack_f16_hi(sm0_1),
                    unpack_f16_lo(sm1_1),
                    unpack_f16_hi(sm1_1),
                )
            };
            let (d1_2, m1_2, d2_2, m2_2) = if compact {
                decode_q4k_compact_words(sm0_2, sm1_2)
            } else {
                (
                    unpack_f16_lo(sm0_2),
                    unpack_f16_hi(sm0_2),
                    unpack_f16_lo(sm1_2),
                    unpack_f16_hi(sm1_2),
                )
            };
            let (d1_3, m1_3, d2_3, m2_3) = if compact {
                decode_q4k_compact_words(sm0_3, sm1_3)
            } else {
                (
                    unpack_f16_lo(sm0_3),
                    unpack_f16_hi(sm0_3),
                    unpack_f16_lo(sm1_3),
                    unpack_f16_hi(sm1_3),
                )
            };
            acc0 += (d1_0 * qd0_lo - m1_0 * x_lo_sum) + (d2_0 * qd0_hi - m2_0 * x_hi_sum);
            acc1 += (d1_1 * qd1_lo - m1_1 * x_lo_sum) + (d2_1 * qd1_hi - m2_1 * x_hi_sum);
            acc2 += (d1_2 * qd2_lo - m1_2 * x_lo_sum) + (d2_2 * qd2_hi - m2_2 * x_hi_sum);
            acc3 += (d1_3 * qd3_lo - m1_3 * x_lo_sum) + (d2_3 * qd3_hi - m2_3 * x_hi_sum);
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
pub(crate) fn q4k_row_pair_b1_vec4_accum(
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
    #[comptime] compact: bool,
) -> (f32, f32) {
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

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

            let sm_idx_a0 = if compact {
                rsm0 + b_idx * 5usize
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize
            };
            let sm_idx_a1 = if compact {
                rsm0 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm0 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let sm_idx_b0 = if compact {
                rsm1 + b_idx * 5usize
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize
            };
            let sm_idx_b1 = if compact {
                rsm1 + b_idx * 5usize + 1usize + chunk
            } else {
                rsm1 + b_idx * 8usize + chunk * 2usize + 1usize
            };
            let sm0_a = scales_mins[sm_idx_a0];
            let sm1_a = scales_mins[sm_idx_a1];
            let sm0_b = scales_mins[sm_idx_b0];
            let sm1_b = scales_mins[sm_idx_b1];
            let qv_a = qs[rq0 + v_idx];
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

            let (d1_a, m1_a, d2_a, m2_a) = if compact {
                decode_q4k_compact_words(sm0_a, sm1_a)
            } else {
                (
                    unpack_f16_lo(sm0_a),
                    unpack_f16_hi(sm0_a),
                    unpack_f16_lo(sm1_a),
                    unpack_f16_hi(sm1_a),
                )
            };
            let (d1_b, m1_b, d2_b, m2_b) = if compact {
                decode_q4k_compact_words(sm0_b, sm1_b)
            } else {
                (
                    unpack_f16_lo(sm0_b),
                    unpack_f16_hi(sm0_b),
                    unpack_f16_lo(sm1_b),
                    unpack_f16_hi(sm1_b),
                )
            };
            acc0 += (d1_a * qd0_lo - m1_a * x_lo_sum) + (d2_a * qd0_hi - m2_a * x_hi_sum);
            acc1 += (d1_b * qd1_lo - m1_b * x_lo_sum) + (d2_b * qd1_hi - m2_b * x_hi_sum);
            v_idx += stride;
        }
    }
    (acc0, acc1)
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_two_row_one_tok_vec4(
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
pub(crate) fn q4k_row_pair_b2_4_vec4_accum(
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
    #[comptime] compact: bool,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let x_vec4_stride = cols_u / 4usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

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
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx / 8usize;
            let local_v = v_idx % 8usize;
            let chunk = local_v / 2usize;
            let half = local_v % 2usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let (d1_a, m1_a, d2_a, m2_a) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_a),
                    unpack_f16_hi(sm0_a),
                    unpack_f16_lo(sm1_a),
                    unpack_f16_hi(sm1_a),
                )
            };
            let (d1_b, m1_b, d2_b, m2_b) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_b),
                    unpack_f16_hi(sm0_b),
                    unpack_f16_lo(sm1_b),
                    unpack_f16_hi(sm1_b),
                )
            };
            let qv_a = qs[rq0 + v_idx];
            let qv_b = qs[rq1 + v_idx];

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
pub(crate) fn gemv_q4k_soa_row_pair_b1_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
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
        compact,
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
pub(crate) fn gemv_q4k_soa_dual_b1_vec4_kernel(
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
    #[comptime] compact: bool,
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
            a_qs, a_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, compact,
        )
    } else {
        q4k_row_pair_b1_vec4_accum(
            b_qs, b_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, compact,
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
pub(crate) fn gemv_q4k_soa_dual_b2_4_vec4_kernel(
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
    #[comptime] compact: bool,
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
            a_qs, a_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, bc, compact,
        )
    } else {
        q4k_row_pair_b2_4_vec4_accum(
            b_qs, b_sm, x, row0, row1, has_r0, has_r1, cols_u, lane, stride, bc, compact,
        )
    };

    let s00 = plane_sum(a0.extract(0usize));
    let s01 = plane_sum(a0.extract(1usize));
    let s02 = if bc >= 3usize {
        plane_sum(a0.extract(2usize))
    } else {
        f32::new(0.0)
    };
    let s03 = if bc == 4usize {
        plane_sum(a0.extract(3usize))
    } else {
        f32::new(0.0)
    };
    let s10 = plane_sum(a1.extract(0usize));
    let s11 = plane_sum(a1.extract(1usize));
    let s12 = if bc >= 3usize {
        plane_sum(a1.extract(2usize))
    } else {
        f32::new(0.0)
    };
    let s13 = if bc == 4usize {
        plane_sum(a1.extract(3usize))
    } else {
        f32::new(0.0)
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
/// Row-Pair UMA-SoA `Q4_K` GEMV (`llama.cpp-uma` Strix Halo row-pair design):
/// Each plane processes 2 output rows (`row0`, `row0 + 1`) simultaneously, reading `x` once into
/// registers and pipelining independent DRAM loads for both rows' weights & SoA scales.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_soa_row_pair_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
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
    let w_end = blocks_per_row * 32usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;
    let batch_u = batch as usize;

    let mut acc0 = Array::<f32>::new(MAX_GEMV_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_GEMV_BATCH);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * blocks_per_row * 32usize;
        let rsm0 = row0 * sm_row;
        let rq1 = select(has_r1, row1 * blocks_per_row * 32usize, rq0);
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);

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

            let (d1_a, m1_a, d2_a, m2_a) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_a),
                    unpack_f16_hi(sm0_a),
                    unpack_f16_lo(sm1_a),
                    unpack_f16_hi(sm1_a),
                )
            };
            let (d1_b, m1_b, d2_b, m2_b) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_b),
                    unpack_f16_hi(sm0_b),
                    unpack_f16_lo(sm1_b),
                    unpack_f16_hi(sm1_b),
                )
            };
            let q_a = qs[rq0 + w_idx];
            let q_b = qs[rq1 + w_idx];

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
pub(crate) fn gemv_q4k_soa_row_pair_b2_4_xvec4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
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
    let w_end = blocks_per_row * 32usize;
    let x_vec4_stride = cols_u / 4usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;
    let batch_u = batch as usize;

    let mut acc0 = Array::<f32>::new(MAX_GEMV_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_GEMV_BATCH);
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * blocks_per_row * 32usize;
        let rsm0 = row0 * sm_row;
        let rq1 = select(has_r1, row1 * blocks_per_row * 32usize, rq0);
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);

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

            let (d1_a, m1_a, d2_a, m2_a) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1_a = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_a),
                    unpack_f16_hi(sm0_a),
                    unpack_f16_lo(sm1_a),
                    unpack_f16_hi(sm1_a),
                )
            };
            let (d1_b, m1_b, d2_b, m2_b) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1_b = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0_b),
                    unpack_f16_hi(sm0_b),
                    unpack_f16_lo(sm1_b),
                    unpack_f16_hi(sm1_b),
                )
            };
            let neg_m1_a = 0.0f32 - m1_a;
            let neg_m2_a = 0.0f32 - m2_a;
            let neg_m1_b = 0.0f32 - m1_b;
            let neg_m2_b = 0.0f32 - m2_b;
            let q_a = qs[rq0 + w_idx];
            let q_b = qs[rq1 + w_idx];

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
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa(
    dev: &Device,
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
    if (2..=crate::kernels::cuda::CUDA_DP4A_MAX_BATCH).contains(&batch)
        && crate::kernels::cuda::try_gemv_q4k_soa_batch_dp4a_cuda(
            dev,
            qs,
            scales_mins,
            x,
            out,
            rows,
            cols,
            batch,
        )
    {
        return;
    }
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let blocks_per_row = cols / 256;
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let eff_ksplit = ksplit.max(1).min(blocks_per_row as u32).max(1);
    if batch == 1
        && eff_ksplit == 1
        && crate::kernels::metal::try_gemv_q4k_metal_rowpair(
            dev,
            qs,
            scales_mins,
            x,
            out,
            rows,
            cols,
            compact,
        )
    {
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);

    let is_adreno_w64 = dev.profile.family == crate::core::TargetFamily::QualcommAdreno
        && dev.profile.plane_dim >= 64;
    let min_row4_rows = if is_adreno_w64 {
        1024
    } else if dev.profile.plane_dim >= 64 {
        8192
    } else {
        64
    };
    let allow_row4_f16 = !dev.supports_f16 || is_adreno_w64;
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
                compact,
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
        && allow_row4_f16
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
                compact,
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
                compact,
            );
        }
        dev.record_launch();
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_row_pair(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=4).contains(&batch));
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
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
                compact,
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
                compact,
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
            compact,
        );
    }
    dev.record_launch();
}
/// Fused Dual-Matrix (`Q+K`) UMA-SoA `Q4_K` projection (`batch in 1..=4`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_dual(
    dev: &Device,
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
    let compact_a = q4k_soa_is_compact(a_sm.len, a_rows, cols);
    let compact_b = q4k_soa_is_compact(b_sm.len, b_rows, cols);
    debug_assert_eq!(
        compact_a, compact_b,
        "dual Q4_K GEMV requires matching scale layouts"
    );
    let compact = compact_a;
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
    let desired_cdim = super::kquant_gemv_cube_dim(dev, a_rows + b_rows);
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
                compact,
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
                compact,
            );
        }
    }
    dev.record_launch();
}
