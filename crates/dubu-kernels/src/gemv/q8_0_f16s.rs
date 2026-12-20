#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::q4_0::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_base::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_fused::*;

use crate::activation::gelu_tanh_scalar;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use half::f16;

#[allow(unused_imports)]
use super::*;

/// UMA-SoA `Q8_0` GEMV: reads 8 coalesced `u32` words (32B) per 32-element block + packed `f16` scales.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_kernel(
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
pub(super) fn gemv_q8_0_soa_row_quad_b1_kernel(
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
pub(super) fn gemv_q8_0_soa_row_quad_vec4_b1_kernel(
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_0_vec4_dot_4(
    q: Vector<u32, Const<4>>,
    xv0: Vector<f32, Const<4>>,
    xv1: Vector<f32, Const<4>>,
    xv2: Vector<f32, Const<4>>,
    xv3: Vector<f32, Const<4>>,
) -> f32 {
    let mut dot = 0.0f32;
    #[unroll]
    for wi in 0..4usize {
        let qw = q.extract(wi);
        let xv = select(
            wi == 0usize,
            xv0,
            select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
        );
        dot = fma(sign_extend_i8(qw), xv.extract(0usize), dot);
        dot = fma(sign_extend_i8(qw >> 8u32), xv.extract(1usize), dot);
        dot = fma(sign_extend_i8(qw >> 16u32), xv.extract(2usize), dot);
        dot = fma(sign_extend_i8(qw >> 24u32), xv.extract(3usize), dot);
    }
    dot
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_0_fullblk_dot(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    row: usize,
    b_idx: usize,
    vec4s_per_row: usize,
    spr_u: usize,
    xv0: Vector<f32, Const<4>>,
    xv1: Vector<f32, Const<4>>,
    xv2: Vector<f32, Const<4>>,
    xv3: Vector<f32, Const<4>>,
    xv4: Vector<f32, Const<4>>,
    xv5: Vector<f32, Const<4>>,
    xv6: Vector<f32, Const<4>>,
    xv7: Vector<f32, Const<4>>,
) -> f32 {
    let sw = scales[row * spr_u + b_idx / 2usize];
    let d = select(
        (b_idx % 2usize) != 0usize,
        unpack_f16_hi(sw),
        unpack_f16_lo(sw),
    );
    let q_base = row * vec4s_per_row + b_idx * 2usize;
    let d_lo = q8_0_vec4_dot_4(qs[q_base], xv0, xv1, xv2, xv3);
    let d_hi = q8_0_vec4_dot_4(qs[q_base + 1usize], xv4, xv5, xv6, xv7);
    d * (d_lo + d_hi)
}

/// Full-block (`32` weights = `2 x vec4<u32>`, `1` scale/block) Row-Quad `Q8_0` SoA GEMV (`batch == 1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_fullblk_quad_b1_kernel(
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_pair_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let q1_lo = if v1 { qs[p1] } else { Vector::new(0u32) };
    let q1_hi = if v1 {
        qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d1 = if v1 {
        f32::cast_from(scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(0usize, fma(d0, dot0, acc.extract(0usize)));
    out.insert(1usize, fma(d1, dot1, acc.extract(1usize)));
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_pair_f16s_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);
    let q1_lo = qs[p1];
    let q1_hi = qs[p1 + 1usize];
    let d1 = f32::cast_from(scales[r1 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(0usize, fma(d0, dot0, acc.extract(0usize)));
    out.insert(1usize, fma(d1, dot1, acc.extract(1usize)));
    out
}

/// 32B/lane Row-Pair `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 2u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;

    let mut acc = Vector::<f32, Const<2>>::new(0.0f32);

    if v1 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_pair_f16s_step_full(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
            acc = coalesced_pair_f16s_step_full(
                qs,
                scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_pair_f16s_step_full(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
        }
    } else if v0 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_pair_f16s_step(qs, scales, x, r0, b, vec4s_stride, spr_f16, v1, acc);
            acc = coalesced_pair_f16s_step(
                qs,
                scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_pair_f16s_step(qs, scales, x, r0, b, vec4s_stride, spr_f16, v1, acc);
        }
    }

    let s0 = plane_sum(acc.extract(0usize));
    let s1 = plane_sum(acc.extract(1usize));
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = s0;
        }
        if v1 {
            out[r1] = s1;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_single_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: f32,
) -> f32 {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    fma(d0, dot0, acc)
}

/// 32B/lane 1-Row `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_coalesced_single_b1_f16s_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let v0 = r0 < rows_u;
    let mut acc = 0.0f32;
    if v0 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_single_f16s_step(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
            acc = coalesced_single_f16s_step(
                qs,
                scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_single_f16s_step(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
        }
    }

    let s0 = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[r0] = s0;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_quad_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    v2: bool,
    v3: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let q1_lo = if v1 { qs[p1] } else { Vector::new(0u32) };
    let q1_hi = if v1 {
        qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d1 = if v1 {
        f32::cast_from(scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let p2 = r2 * vec4s_stride + qb;
    let q2_lo = if v2 { qs[p2] } else { Vector::new(0u32) };
    let q2_hi = if v2 {
        qs[p2 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d2 = if v2 {
        f32::cast_from(scales[r2 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let p3 = r3 * vec4s_stride + qb;
    let q3_lo = if v3 { qs[p3] } else { Vector::new(0u32) };
    let q3_hi = if v3 {
        qs[p3 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d3 = if v3 {
        f32::cast_from(scales[r3 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);
    let dot2 =
        q8_0_vec4_dot_4(q2_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q2_hi, xv4, xv5, xv6, xv7);
    let dot3 =
        q8_0_vec4_dot_4(q3_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q3_hi, xv4, xv5, xv6, xv7);

    let a0 = fma(d0, dot0, acc.extract(0usize));
    let a1 = fma(d1, dot1, acc.extract(1usize));
    let a2 = fma(d2, dot2, acc.extract(2usize));
    let a3 = fma(d3, dot3, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_quad_f16s_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;
    let p2 = r2 * vec4s_stride + qb;
    let p3 = r3 * vec4s_stride + qb;

    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);
    let q1_lo = qs[p1];
    let q1_hi = qs[p1 + 1usize];
    let d1 = f32::cast_from(scales[r1 * spr_f16 + b_idx]);
    let q2_lo = qs[p2];
    let q2_hi = qs[p2 + 1usize];
    let d2 = f32::cast_from(scales[r2 * spr_f16 + b_idx]);
    let q3_lo = qs[p3];
    let q3_hi = qs[p3 + 1usize];
    let d3 = f32::cast_from(scales[r3 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);
    let dot2 =
        q8_0_vec4_dot_4(q2_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q2_hi, xv4, xv5, xv6, xv7);
    let dot3 =
        q8_0_vec4_dot_4(q3_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q3_hi, xv4, xv5, xv6, xv7);

    let a0 = fma(d0, dot0, acc.extract(0usize));
    let a1 = fma(d1, dot1, acc.extract(1usize));
    let a2 = fma(d2, dot2, acc.extract(2usize));
    let a3 = fma(d3, dot3, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}

/// 32B/lane Row-Quad `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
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
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let v2 = r2 < rows_u;
    let v3 = r3 < rows_u;

    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);

    if v3 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_quad_f16s_step_full(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
            acc = coalesced_quad_f16s_step_full(
                qs,
                scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_quad_f16s_step_full(qs, scales, x, r0, b, vec4s_stride, spr_f16, acc);
        }
    } else if v0 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_quad_f16s_step(
                qs,
                scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                v2,
                v3,
                acc,
            );
            acc = coalesced_quad_f16s_step(
                qs,
                scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                v1,
                v2,
                v3,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_quad_f16s_step(
                qs,
                scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                v2,
                v3,
                acc,
            );
        }
    }

    let s0 = plane_sum(acc.extract(0usize));
    let s1 = plane_sum(acc.extract(1usize));
    let s2 = plane_sum(acc.extract(2usize));
    let s3 = plane_sum(acc.extract(3usize));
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_geglu_f16s_step(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let qg0_lo = g_qs[p0];
    let qg0_hi = g_qs[p0 + 1usize];
    let dg0 = f32::cast_from(g_scales[r0 * spr_f16 + b_idx]);
    let qu0_lo = u_qs[p0];
    let qu0_hi = u_qs[p0 + 1usize];
    let du0 = f32::cast_from(u_scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let qg1_lo = if v1 { g_qs[p1] } else { Vector::new(0u32) };
    let qg1_hi = if v1 {
        g_qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let dg1 = if v1 {
        f32::cast_from(g_scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };
    let qu1_lo = if v1 { u_qs[p1] } else { Vector::new(0u32) };
    let qu1_hi = if v1 {
        u_qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let du1 = if v1 {
        f32::cast_from(u_scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot_g0 =
        q8_0_vec4_dot_4(qg0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg0_hi, xv4, xv5, xv6, xv7);
    let dot_u0 =
        q8_0_vec4_dot_4(qu0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu0_hi, xv4, xv5, xv6, xv7);
    let dot_g1 =
        q8_0_vec4_dot_4(qg1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg1_hi, xv4, xv5, xv6, xv7);
    let dot_u1 =
        q8_0_vec4_dot_4(qu1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu1_hi, xv4, xv5, xv6, xv7);

    let ag0 = fma(dg0, dot_g0, acc.extract(0usize));
    let au0 = fma(du0, dot_u0, acc.extract(1usize));
    let ag1 = fma(dg1, dot_g1, acc.extract(2usize));
    let au1 = fma(du1, dot_u1, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn coalesced_geglu_f16s_step_full(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xb = b_idx * 8usize;
    let xv0 = x[xb];
    let xv1 = x[xb + 1usize];
    let xv2 = x[xb + 2usize];
    let xv3 = x[xb + 3usize];
    let xv4 = x[xb + 4usize];
    let xv5 = x[xb + 5usize];
    let xv6 = x[xb + 6usize];
    let xv7 = x[xb + 7usize];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;

    let qg0_lo = g_qs[p0];
    let qg0_hi = g_qs[p0 + 1usize];
    let dg0 = f32::cast_from(g_scales[r0 * spr_f16 + b_idx]);
    let qu0_lo = u_qs[p0];
    let qu0_hi = u_qs[p0 + 1usize];
    let du0 = f32::cast_from(u_scales[r0 * spr_f16 + b_idx]);

    let qg1_lo = g_qs[p1];
    let qg1_hi = g_qs[p1 + 1usize];
    let dg1 = f32::cast_from(g_scales[r1 * spr_f16 + b_idx]);
    let qu1_lo = u_qs[p1];
    let qu1_hi = u_qs[p1 + 1usize];
    let du1 = f32::cast_from(u_scales[r1 * spr_f16 + b_idx]);

    let dot_g0 =
        q8_0_vec4_dot_4(qg0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg0_hi, xv4, xv5, xv6, xv7);
    let dot_u0 =
        q8_0_vec4_dot_4(qu0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu0_hi, xv4, xv5, xv6, xv7);
    let dot_g1 =
        q8_0_vec4_dot_4(qg1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg1_hi, xv4, xv5, xv6, xv7);
    let dot_u1 =
        q8_0_vec4_dot_4(qu1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu1_hi, xv4, xv5, xv6, xv7);

    let ag0 = fma(dg0, dot_g0, acc.extract(0usize));
    let au0 = fma(du0, dot_u0, acc.extract(1usize));
    let ag1 = fma(dg1, dot_g1, acc.extract(2usize));
    let au1 = fma(du1, dot_u1, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

/// 32B/lane Fused Gate + Up + GeGLU `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 2u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;

    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);

    if v1 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_geglu_f16s_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
            acc = coalesced_geglu_f16s_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_geglu_f16s_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
        }
    } else if v0 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = coalesced_geglu_f16s_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            acc = coalesced_geglu_f16s_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = coalesced_geglu_f16s_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
        }
    }

    let sg0 = plane_sum(acc.extract(0usize));
    let su0 = plane_sum(acc.extract(1usize));
    let sg1 = plane_sum(acc.extract(2usize));
    let su1 = plane_sum(acc.extract(3usize));
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = gelu_tanh_scalar(sg0) * su0;
        }
        if v1 {
            out[r1] = gelu_tanh_scalar(sg1) * su1;
        }
    }
}

/// Fused Gate + Up + GeGLU `Q8_0` SoA GEMV (`batch == 1`, `2` output rows per plane).
/// Reads `x` once per 32-element block and avoids intermediate global `gate` + `up` round-trips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_gate_up_geglu_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 2u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;

    let mut ag0 = 0.0f32;
    let mut au0 = 0.0f32;
    let mut ag1 = 0.0f32;
    let mut au1 = 0.0f32;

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

            ag0 += q8_0_fullblk_dot(
                g_qs,
                g_scales,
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
            au0 += q8_0_fullblk_dot(
                u_qs,
                u_scales,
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
                ag1 += q8_0_fullblk_dot(
                    g_qs,
                    g_scales,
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
                au1 += q8_0_fullblk_dot(
                    u_qs,
                    u_scales,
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
            b_idx += stride;
        }
    }

    let sg0 = plane_sum(ag0);
    let su0 = plane_sum(au0);
    let sg1 = plane_sum(ag1);
    let su1 = plane_sum(au1);
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = gelu_tanh_scalar(sg0) * su0;
        }
        if v1 {
            out[r1] = gelu_tanh_scalar(sg1) * su1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_geglu_b1_strided(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    if dev.supports_f16 && qs_row_stride_u32.is_multiple_of(4) {
        unsafe {
            gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
    } else {
        unsafe {
            gemv_q8_0_soa_gate_up_geglu_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_geglu_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_soa_gate_up_geglu_b1_strided(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x,
        out,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_f16s_b1_with_rpp(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    rpp: u32,
    desired_cdim: u32,
) {
    debug_assert!(
        dev.supports_f16
            && qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let eff_rpp = if matches!(rpp, 1 | 2 | 4) { rpp } else { 4 };
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, eff_rpp);
    unsafe {
        match eff_rpp {
            1 => gemv_q8_0_soa_coalesced_single_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            2 => gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            _ => gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
        }
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_strided(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1 && rows >= 64 && x.len.is_multiple_of(4) {
        if dev.supports_f16
            && cols >= 1024
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let (rpp, desired_cdim) = gemv_q8_b1_tuning(dev, rows, cols);
            gemv_q8_0_soa_f16s_b1_with_rpp(
                dev,
                qs,
                scales,
                x,
                out,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                rpp,
                desired_cdim,
            );
            return;
        }
        if (cols >= 2048 || (dev.profile.plane_dim == 32 && cols >= 1024))
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
            unsafe {
                gemv_q8_0_soa_fullblk_quad_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        if cols >= 1024 && qs.len.is_multiple_of(4) && qs_row_stride_u32.is_multiple_of(4) {
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, 256, 4);
            unsafe {
                gemv_q8_0_soa_row_quad_vec4_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        let desired_cdim = if rows <= 512 { 128 } else { 256 };
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
        unsafe {
            gemv_q8_0_soa_row_quad_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    gemv_q8_0_soa_strided(
        dev,
        qs,
        scales,
        x,
        out,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
        batch,
    );
}

#[cube]
pub(super) fn q8_0_word_dot_f32(w: u32, xv: Vector<f32, Const<4>>) -> f32 {
    let b0 = sign_extend_i8(w & 0xFFu32);
    let b1 = sign_extend_i8((w >> 8u32) & 0xFFu32);
    let b2 = sign_extend_i8((w >> 16u32) & 0xFFu32);
    let b3 = sign_extend_i8(w >> 24u32);
    let d0 = fma(b0, xv.extract(0usize), b1 * xv.extract(1usize));
    let d1 = fma(b2, xv.extract(2usize), d0);
    fma(b3, xv.extract(3usize), d1)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_head_gemv_q8_0_f32_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_X * n_planes + PLANE_POS) * 2u32) as usize;
    let r1 = r0 + 1usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rph = rows_per_head as usize;
    let words_per_row = (cols_per_head as usize) / 4usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_u = scales_per_row_u32 as usize;
    let out_stride = out_head_stride as usize;

    let v0 = r0 < rph;
    let v1 = r1 < rph;
    let w_row0 = h * rph + r0;
    let w_row1 = h * rph + r1;
    let x_base = h * words_per_row;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if v0 {
        let mut w = lane;
        while w < words_per_row {
            let b = w / 8usize;
            let s_off = b / 2usize;
            let hi = (b % 2usize) != 0usize;
            let xv = x[x_base + w];

            let sw0 = scales[w_row0 * spr_u + s_off];
            let d0 = select(hi, unpack_f16_hi(sw0), unpack_f16_lo(sw0));
            let qw0 = qs[w_row0 * qs_stride + w];
            acc0 = fma(d0, q8_0_word_dot_f32(qw0, xv), acc0);

            if v1 {
                let sw1 = scales[w_row1 * spr_u + s_off];
                let d1 = select(hi, unpack_f16_hi(sw1), unpack_f16_lo(sw1));
                let qw1 = qs[w_row1 * qs_stride + w];
                acc1 = fma(d1, q8_0_word_dot_f32(qw1, xv), acc1);
            }
            w += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[h * out_stride + r0] = s0;
        if v1 {
            out[h * out_stride + r1] = s1;
        }
    }
}

/// Batched per-head `Q8_0 x Q8_1` `dp4a` GEMV/GEMM (`[batch, n_heads, cols] * [n_heads, rows, cols]^T`),
/// tiling 4 or 8 tokens per plane so prefill reuses weight loads and writing with configurable `out_head_stride`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_head_gemv_q8_0_q8_1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] tile8: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r = (CUBE_POS_X * n_planes + PLANE_POS) as usize;
    let h = CUBE_POS_Y as usize;
    let tile_w = select(tile8, 8usize, 4usize);
    let t_base = (CUBE_POS_Z as usize) * tile_w;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let b_u = batch as usize;
    let nh = n_heads as usize;
    let rph = rows_per_head as usize;
    let blocks_per_row = (cols_per_head as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_u = scales_per_row_u32 as usize;
    let out_stride = out_head_stride as usize;

    let valid_r = r < rph;
    let w_row = h * rph + r;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    if valid_r {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = w_row * vec4s_stride + qb;
            let q_lo = qs[p0];
            let q_hi = qs[p0 + 1usize];
            let sw = scales[w_row * spr_u + b / 2usize];
            let d0 = select((b % 2usize) != 0usize, unpack_f16_hi(sw), unpack_f16_lo(sw));

            let tb0 = (t_base * nh + h) * blocks_per_row + b;
            let xq0_lo = x_qs[tb0 * 2usize];
            let xq0_hi = x_qs[tb0 * 2usize + 1usize];
            acc0 = fma(
                d0 * x_scales[tb0],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q_lo, xq0_lo, 0i32),
                )),
                acc0,
            );
            if t_base + 1usize < b_u {
                let tb1 = ((t_base + 1usize) * nh + h) * blocks_per_row + b;
                let xq1_lo = x_qs[tb1 * 2usize];
                let xq1_hi = x_qs[tb1 * 2usize + 1usize];
                acc1 = fma(
                    d0 * x_scales[tb1],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq1_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq1_lo, 0i32),
                    )),
                    acc1,
                );
            }
            if t_base + 2usize < b_u {
                let tb2 = ((t_base + 2usize) * nh + h) * blocks_per_row + b;
                let xq2_lo = x_qs[tb2 * 2usize];
                let xq2_hi = x_qs[tb2 * 2usize + 1usize];
                acc2 = fma(
                    d0 * x_scales[tb2],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq2_lo, 0i32),
                    )),
                    acc2,
                );
            }
            if t_base + 3usize < b_u {
                let tb3 = ((t_base + 3usize) * nh + h) * blocks_per_row + b;
                let xq3_lo = x_qs[tb3 * 2usize];
                let xq3_hi = x_qs[tb3 * 2usize + 1usize];
                acc3 = fma(
                    d0 * x_scales[tb3],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq3_lo, 0i32),
                    )),
                    acc3,
                );
            }
            if tile8 {
                if t_base + 4usize < b_u {
                    let tb4 = ((t_base + 4usize) * nh + h) * blocks_per_row + b;
                    let xq4_lo = x_qs[tb4 * 2usize];
                    let xq4_hi = x_qs[tb4 * 2usize + 1usize];
                    acc4 = fma(
                        d0 * x_scales[tb4],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq4_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq4_lo, 0i32),
                        )),
                        acc4,
                    );
                }
                if t_base + 5usize < b_u {
                    let tb5 = ((t_base + 5usize) * nh + h) * blocks_per_row + b;
                    let xq5_lo = x_qs[tb5 * 2usize];
                    let xq5_hi = x_qs[tb5 * 2usize + 1usize];
                    acc5 = fma(
                        d0 * x_scales[tb5],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq5_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq5_lo, 0i32),
                        )),
                        acc5,
                    );
                }
                if t_base + 6usize < b_u {
                    let tb6 = ((t_base + 6usize) * nh + h) * blocks_per_row + b;
                    let xq6_lo = x_qs[tb6 * 2usize];
                    let xq6_hi = x_qs[tb6 * 2usize + 1usize];
                    acc6 = fma(
                        d0 * x_scales[tb6],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq6_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq6_lo, 0i32),
                        )),
                        acc6,
                    );
                }
                if t_base + 7usize < b_u {
                    let tb7 = ((t_base + 7usize) * nh + h) * blocks_per_row + b;
                    let xq7_lo = x_qs[tb7 * 2usize];
                    let xq7_hi = x_qs[tb7 * 2usize + 1usize];
                    acc7 = fma(
                        d0 * x_scales[tb7],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq7_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq7_lo, 0i32),
                        )),
                        acc7,
                    );
                }
            }
            b += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    let s4 = if tile8 {
        plane_sum(acc4)
    } else {
        f32::new(0.0f32)
    };
    let s5 = if tile8 {
        plane_sum(acc5)
    } else {
        f32::new(0.0f32)
    };
    let s6 = if tile8 {
        plane_sum(acc6)
    } else {
        f32::new(0.0f32)
    };
    let s7 = if tile8 {
        plane_sum(acc7)
    } else {
        f32::new(0.0f32)
    };
    if UNIT_POS_PLANE == 0u32 && valid_r {
        out[(t_base * nh + h) * out_stride + r] = s0;
        if t_base + 1usize < b_u {
            out[((t_base + 1usize) * nh + h) * out_stride + r] = s1;
        }
        if t_base + 2usize < b_u {
            out[((t_base + 2usize) * nh + h) * out_stride + r] = s2;
        }
        if t_base + 3usize < b_u {
            out[((t_base + 3usize) * nh + h) * out_stride + r] = s3;
        }
        if tile8 {
            if t_base + 4usize < b_u {
                out[((t_base + 4usize) * nh + h) * out_stride + r] = s4;
            }
            if t_base + 5usize < b_u {
                out[((t_base + 5usize) * nh + h) * out_stride + r] = s5;
            }
            if t_base + 6usize < b_u {
                out[((t_base + 6usize) * nh + h) * out_stride + r] = s6;
            }
            if t_base + 7usize < b_u {
                out[((t_base + 7usize) * nh + h) * out_stride + r] = s7;
            }
        }
    }
}

/// Launch batched per-head `Q8_0` projection (`[batch, n_heads, cols] -> [batch, n_heads, out_head_stride]`).
#[allow(clippy::too_many_arguments)]
pub fn batched_head_gemv_q8_0(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    if batch == 0 || n_heads == 0 || rows_per_head == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim.max(32);
    let cube_dim = (pdim * 4).clamp(128, 256);
    let n_planes = cube_dim / pdim;
    if batch == 1 && cols_per_head.is_multiple_of(32) {
        let cubes_x = (rows_per_head as u32).div_ceil(n_planes * 2).max(1);
        unsafe {
            batched_head_gemv_q8_0_f32_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows_per_head as u32,
                cols_per_head as u32,
                out_head_stride as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, batch * n_heads, cols_per_head);
    let cubes_x = (rows_per_head as u32).div_ceil(n_planes).max(1);
    let tile8 = batch > 4;
    let tile_w = if tile8 { 8 } else { 4 };
    let cubes_z = batch.div_ceil(tile_w).max(1) as u32;
    unsafe {
        batched_head_gemv_q8_0_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, n_heads as u32, cubes_z),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            rows_per_head as u32,
            cols_per_head as u32,
            out_head_stride as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            tile8,
        );
    }
    dev.record_launch();
}

/// Fused `Q8_1(gate)` + dual `Q8_0SoA` `gain`/`forget` `dp4a` GEMV + `loop_gate_blend` (`batch == 1`, `cols <= 1024`, Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_loop_blend_b1_kernel(
    gain_qs: &[Vector<u32, Const<4>>],
    gain_scales: &[f16],
    forget_qs: &[Vector<u32, Const<4>>],
    forget_scales: &[f16],
    gate_f32: &[f32],
    cur: &[f32],
    msg: &[f32],
    out: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    out_off: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let p_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let row = (CUBE_POS_X as usize) * 4usize + p_pos;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x_qs = Shared::<[u32]>::new_slice(256usize);
    let mut sh_x_sc = Shared::<[f32]>::new_slice(32usize);
    let mut sh_q_i8 = Shared::<[i32]>::new_slice(128usize);

    let mut blk = p_pos;
    while blk < blocks_per_row {
        let v = gate_f32[blk * 32usize + lane];
        let amax = plane_max(f32::abs(v));
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        sh_q_i8[p_pos * 32usize + lane] =
            i32::cast_from(f32::clamp(f32::round(v * inv_d), -127.0f32, 127.0f32));
        sync_plane();
        if lane == 0usize {
            sh_x_sc[blk] = d;
        }
        if lane < 8usize {
            let base = p_pos * 32usize + lane * 4usize;
            let q0 = sh_q_i8[base];
            let q1 = sh_q_i8[base + 1usize];
            let q2 = sh_q_i8[base + 2usize];
            let q3 = sh_q_i8[base + 3usize];
            sh_x_qs[blk * 8usize + lane] = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
        }
        sync_plane();
        blk += 4usize;
    }
    sync_cube();

    let mut g_acc = 0.0f32;
    let mut f_acc = 0.0f32;
    if row < rows_u {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 8usize;
            let mut xq0 = Vector::<u32, Const<4>>::empty();
            xq0.insert(0usize, sh_x_qs[qb]);
            xq0.insert(1usize, sh_x_qs[qb + 1usize]);
            xq0.insert(2usize, sh_x_qs[qb + 2usize]);
            xq0.insert(3usize, sh_x_qs[qb + 3usize]);
            let mut xq1 = Vector::<u32, Const<4>>::empty();
            xq1.insert(0usize, sh_x_qs[qb + 4usize]);
            xq1.insert(1usize, sh_x_qs[qb + 5usize]);
            xq1.insert(2usize, sh_x_qs[qb + 6usize]);
            xq1.insert(3usize, sh_x_qs[qb + 7usize]);

            let q_idx = row * vec4s_stride + b * 2usize;
            let dg = q8_0_q8_1_vec4_dot_acc(
                gain_qs[q_idx + 1usize],
                xq1,
                q8_0_q8_1_vec4_dot(gain_qs[q_idx], xq0),
            );
            let df = q8_0_q8_1_vec4_dot_acc(
                forget_qs[q_idx + 1usize],
                xq1,
                q8_0_q8_1_vec4_dot(forget_qs[q_idx], xq0),
            );
            let xs = sh_x_sc[b];
            let s_idx = row * spr_f16 + b;
            let gs = f32::cast_from(gain_scales[s_idx]) * xs;
            let fs = f32::cast_from(forget_scales[s_idx]) * xs;
            g_acc += f32::cast_from(dg) * gs;
            f_acc += f32::cast_from(df) * fs;
            b += 32usize;
        }
    }
    let g_sum = plane_sum(g_acc);
    let f_sum = plane_sum(f_acc);
    if lane == 0usize && row < rows_u {
        let f_w = crate::activation::tanh_safe(f_sum);
        let g_w = crate::activation::tanh_safe(g_sum);
        out[(out_off as usize) + row] =
            (1.0f32 - f_w) * cur[(cur_off as usize) + row] + g_w * msg[(msg_off as usize) + row];
    }
}

/// Fused `Q8_1(gate)` + dual `Q8_0SoA` `gain`/`forget` `dp4a` GEMV + `loop_gate_blend` (`batch == 1`, `cols <= 1024`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_loop_blend_b1(
    dev: &UmaDevice,
    gain_qs: &GpuBuffer,
    gain_scales: &GpuBuffer,
    forget_qs: &GpuBuffer,
    forget_scales: &GpuBuffer,
    gate_f32: &GpuBuffer,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out: &GpuBuffer,
    out_off: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        cols <= 1024 && cols.is_multiple_of(32),
        "gemv_q8_0_loop_blend_b1 requires cols <= 1024 and cols % 32 == 0"
    );
    let cubes_x = rows.div_ceil(4).max(1) as u32;
    unsafe {
        gemv_q8_0_loop_blend_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(128),
            gain_qs.as_arg(),
            gain_scales.as_arg(),
            forget_qs.as_arg(),
            forget_scales.as_arg(),
            gate_f32.as_arg(),
            cur.as_arg(),
            msg.as_arg(),
            out.as_arg(),
            cur_off as u32,
            msg_off as u32,
            out_off as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}
