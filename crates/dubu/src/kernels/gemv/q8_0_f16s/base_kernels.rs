use super::super::*;
use super::q8_0_fullblk_dot;
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};

/// UMA-SoA `Q8_0` GEMV: reads 8 coalesced `u32` words (32B) per 32-element block + packed `f16` scales.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let words_per_row = blocks_per_row * 8usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    #[unroll]
    for b in 0..batch_u {
        acc[b] = 0.0;
    }
    if (row as usize) < rows_u {
        let row_q_off = (row as usize) * qs_stride;
        let row_s_off = (row as usize) * (scales_per_row_u32 as usize);

        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 8usize;
            let local_w = w_idx % 8usize;
            let s_word = scales[row_s_off + b_idx / 2usize];
            let d = select(
                (b_idx % 2usize) == 0usize,
                unpack_f16_lo(s_word),
                unpack_f16_hi(s_word),
            );
            let q_word = qs[row_q_off + w_idx];
            let k_base = b_idx * 32usize + local_w * 4usize;

            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8(q_word >> ((byte_i * 8usize) as u32));
                let w_val = d * q;
                let k = k_base + byte_i;
                #[unroll]
                for b in 0..batch_u {
                    acc[b] = acc[b] + w_val * x[b * cols_u + k];
                }
            }
            w_idx += stride;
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
/// Row-Quad UMA-SoA `Q8_0` GEMV specialized for `batch == 1` with `vec4` `x` loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_row_quad_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 4u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;
    let words_per_row = blocks_per_row * 8usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let v2 = r2 < rows_u;
    let v3 = r3 < rows_u;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if v0 {
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 8usize;
            let xv = x[w_idx];
            let x0 = xv.extract(0usize);
            let x1 = xv.extract(1usize);
            let x2 = xv.extract(2usize);
            let x3 = xv.extract(3usize);

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            let sw0 = scales[r0 * spr_u + s_off];
            let d0 = select(hi_scale, unpack_f16_hi(sw0), unpack_f16_lo(sw0));
            let qw0 = qs[r0 * qs_stride + w_idx];
            acc0 += d0
                * (sign_extend_i8(qw0) * x0
                    + sign_extend_i8(qw0 >> 8u32) * x1
                    + sign_extend_i8(qw0 >> 16u32) * x2
                    + sign_extend_i8(qw0 >> 24u32) * x3);

            if v1 {
                let sw1 = scales[r1 * spr_u + s_off];
                let d1 = select(hi_scale, unpack_f16_hi(sw1), unpack_f16_lo(sw1));
                let qw1 = qs[r1 * qs_stride + w_idx];
                acc1 += d1
                    * (sign_extend_i8(qw1) * x0
                        + sign_extend_i8(qw1 >> 8u32) * x1
                        + sign_extend_i8(qw1 >> 16u32) * x2
                        + sign_extend_i8(qw1 >> 24u32) * x3);
            }
            if v2 {
                let sw2 = scales[r2 * spr_u + s_off];
                let d2 = select(hi_scale, unpack_f16_hi(sw2), unpack_f16_lo(sw2));
                let qw2 = qs[r2 * qs_stride + w_idx];
                acc2 += d2
                    * (sign_extend_i8(qw2) * x0
                        + sign_extend_i8(qw2 >> 8u32) * x1
                        + sign_extend_i8(qw2 >> 16u32) * x2
                        + sign_extend_i8(qw2 >> 24u32) * x3);
            }
            if v3 {
                let sw3 = scales[r3 * spr_u + s_off];
                let d3 = select(hi_scale, unpack_f16_hi(sw3), unpack_f16_lo(sw3));
                let qw3 = qs[r3 * qs_stride + w_idx];
                acc3 += d3
                    * (sign_extend_i8(qw3) * x0
                        + sign_extend_i8(qw3 >> 8u32) * x1
                        + sign_extend_i8(qw3 >> 16u32) * x2
                        + sign_extend_i8(qw3 >> 24u32) * x3);
            }

            w_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = s0;
        }
        if v1 {
            out[r1] = s1;
        }
        if v2 {
            out[r2] = s2;
        }
        if v3 {
            out[r3] = s3;
        }
    }
}
/// 128-bit `Vector<u32, Const<4>>` Row-Quad `Q8_0` SoA GEMV (`batch == 1`, `cols >= 1024`):
/// Each lane loads 16 `i8` weights (`half` block) + 4 `x` `vec4`s + 1 `f16` scale per iteration.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_row_quad_vec4_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 4u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_u = scales_per_row_u32 as usize;
    let vec4s_per_row = (cols_u / 32usize) * 2usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let v2 = r2 < rows_u;
    let v3 = r3 < rows_u;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if v0 {
        let mut v_idx = lane;
        while v_idx < vec4s_per_row {
            let b_idx = v_idx / 2usize;
            let half_blk = v_idx % 2usize;
            let xb = b_idx * 8usize + half_blk * 4usize;
            let xv0 = x[xb];
            let xv1 = x[xb + 1usize];
            let xv2 = x[xb + 2usize];
            let xv3 = x[xb + 3usize];

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            let q0 = qs[r0 * vec4s_stride + v_idx];
            let sw0 = scales[r0 * spr_u + s_off];
            let d0 = select(hi_scale, unpack_f16_hi(sw0), unpack_f16_lo(sw0));
            let mut dot0 = 0.0f32;
            #[unroll]
            for wi in 0..4usize {
                let qw = q0.extract(wi);
                let xv = select(
                    wi == 0usize,
                    xv0,
                    select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
                );
                dot0 += sign_extend_i8(qw) * xv.extract(0usize)
                    + sign_extend_i8(qw >> 8u32) * xv.extract(1usize)
                    + sign_extend_i8(qw >> 16u32) * xv.extract(2usize)
                    + sign_extend_i8(qw >> 24u32) * xv.extract(3usize);
            }
            acc0 += d0 * dot0;

            if v1 {
                let q1 = qs[r1 * vec4s_stride + v_idx];
                let sw1 = scales[r1 * spr_u + s_off];
                let d1 = select(hi_scale, unpack_f16_hi(sw1), unpack_f16_lo(sw1));
                let mut dot1 = 0.0f32;
                #[unroll]
                for wi in 0..4usize {
                    let qw = q1.extract(wi);
                    let xv = select(
                        wi == 0usize,
                        xv0,
                        select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
                    );
                    dot1 += sign_extend_i8(qw) * xv.extract(0usize)
                        + sign_extend_i8(qw >> 8u32) * xv.extract(1usize)
                        + sign_extend_i8(qw >> 16u32) * xv.extract(2usize)
                        + sign_extend_i8(qw >> 24u32) * xv.extract(3usize);
                }
                acc1 += d1 * dot1;
            }
            if v2 {
                let q2 = qs[r2 * vec4s_stride + v_idx];
                let sw2 = scales[r2 * spr_u + s_off];
                let d2 = select(hi_scale, unpack_f16_hi(sw2), unpack_f16_lo(sw2));
                let mut dot2 = 0.0f32;
                #[unroll]
                for wi in 0..4usize {
                    let qw = q2.extract(wi);
                    let xv = select(
                        wi == 0usize,
                        xv0,
                        select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
                    );
                    dot2 += sign_extend_i8(qw) * xv.extract(0usize)
                        + sign_extend_i8(qw >> 8u32) * xv.extract(1usize)
                        + sign_extend_i8(qw >> 16u32) * xv.extract(2usize)
                        + sign_extend_i8(qw >> 24u32) * xv.extract(3usize);
                }
                acc2 += d2 * dot2;
            }
            if v3 {
                let q3 = qs[r3 * vec4s_stride + v_idx];
                let sw3 = scales[r3 * spr_u + s_off];
                let d3 = select(hi_scale, unpack_f16_hi(sw3), unpack_f16_lo(sw3));
                let mut dot3 = 0.0f32;
                #[unroll]
                for wi in 0..4usize {
                    let qw = q3.extract(wi);
                    let xv = select(
                        wi == 0usize,
                        xv0,
                        select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
                    );
                    dot3 += sign_extend_i8(qw) * xv.extract(0usize)
                        + sign_extend_i8(qw >> 8u32) * xv.extract(1usize)
                        + sign_extend_i8(qw >> 16u32) * xv.extract(2usize)
                        + sign_extend_i8(qw >> 24u32) * xv.extract(3usize);
                }
                acc3 += d3 * dot3;
            }

            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = s0;
        }
        if v1 {
            out[r1] = s1;
        }
        if v2 {
            out[r2] = s2;
        }
        if v3 {
            out[r3] = s3;
        }
    }
}
/// Full-block (`32` weights = `2 x vec4<u32>`, `1` scale/block) Row-Quad `Q8_0` SoA GEMV (`batch == 1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_fullblk_quad_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 4u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let v2 = r2 < rows_u;
    let v3 = r3 < rows_u;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if v0 {
        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let xb = b_idx * 8usize;
            let xv0 = x[xb];
            let xv1 = x[xb + 1usize];
            let xv2 = x[xb + 2usize];
            let xv3 = x[xb + 3usize];
            let xv4 = x[xb + 4usize];
            let xv5 = x[xb + 5usize];
            let xv6 = x[xb + 6usize];
            let xv7 = x[xb + 7usize];

            acc0 += q8_0_fullblk_dot(
                qs,
                scales,
                r0,
                b_idx,
                vec4s_stride,
                spr_u,
                xv0,
                xv1,
                xv2,
                xv3,
                xv4,
                xv5,
                xv6,
                xv7,
            );
            if v1 {
                acc1 += q8_0_fullblk_dot(
                    qs,
                    scales,
                    r1,
                    b_idx,
                    vec4s_stride,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                );
            }
            if v2 {
                acc2 += q8_0_fullblk_dot(
                    qs,
                    scales,
                    r2,
                    b_idx,
                    vec4s_stride,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                );
            }
            if v3 {
                acc3 += q8_0_fullblk_dot(
                    qs,
                    scales,
                    r3,
                    b_idx,
                    vec4s_stride,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                );
            }
            b_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = s0;
        }
        if v1 {
            out[r1] = s1;
        }
        if v2 {
            out[r2] = s2;
        }
        if v3 {
            out[r3] = s3;
        }
    }
}
