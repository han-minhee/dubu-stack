use super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use half::f16;

mod dispatch;
mod quad_shortk;
pub use dispatch::gemv_q8_0_q8_1_b1;
pub use dispatch::gemv_q8_0_q8_1_b1_with_rpp;
pub use dispatch::gemv_q8_0_q8_1_small_batch;
pub(super) use dispatch::gemv_q8_b1_tuning;
pub use dispatch::quantize_f32_to_q8_1;
pub(super) use quad_shortk::gemv_q8_0_q8_1_quad_b1_kernel;
pub(super) use quad_shortk::gemv_q8_0_q8_1_shortk_b1_kernel;

/// Quantize `[batch, cols]` `f32` activations into `Q8_1` (`x_qs` `32` `i8`/block + `x_scales` `1` `f32`/block).
#[cube(launch_unchecked)]
pub(super) fn quantize_f32_to_q8_1_kernel(
    x: &[Vector<f32, Const<4>>],
    x_qs: &mut [u32],
    x_scales: &mut [f32],
    total_blocks: u32,
) {
    let blk = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if blk < (total_blocks as usize) {
        let mut xv = Array::<Vector<f32, Const<4>>>::new(8usize);
        let mut amax = 0.0f32;
        #[unroll]
        for i in 0..8usize {
            let v = x[blk * 8usize + i];
            xv[i] = v;
            #[unroll]
            for c in 0..4usize {
                amax = f32::max(amax, f32::abs(v.extract(c)));
            }
        }
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        x_scales[blk] = d;
        #[unroll]
        for i in 0..8usize {
            let v = xv[i];
            let q0 = i32::cast_from(f32::clamp(
                f32::round(v.extract(0usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(v.extract(1usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(v.extract(2usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(v.extract(3usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            x_qs[blk * 8usize + i] = packed;
        }
    }
}

#[cube]
pub(crate) fn q8_0_q8_1_vec4_dot_acc(
    q: Vector<u32, Const<4>>,
    xq: Vector<u32, Const<4>>,
    init: i32,
) -> i32 {
    let mut s = dp4a(
        i32::reinterpret(q.extract(0usize)),
        i32::reinterpret(xq.extract(0usize)),
        init,
    );
    s = dp4a(
        i32::reinterpret(q.extract(1usize)),
        i32::reinterpret(xq.extract(1usize)),
        s,
    );
    s = dp4a(
        i32::reinterpret(q.extract(2usize)),
        i32::reinterpret(xq.extract(2usize)),
        s,
    );
    dp4a(
        i32::reinterpret(q.extract(3usize)),
        i32::reinterpret(xq.extract(3usize)),
        s,
    )
}

#[cube]
pub(super) fn q8_0_q8_1_vec4_dot(q: Vector<u32, Const<4>>, xq: Vector<u32, Const<4>>) -> i32 {
    q8_0_q8_1_vec4_dot_acc(q, xq, 0i32)
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_1_pair_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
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

    let dot0 = q8_0_q8_1_vec4_dot_acc(q0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32));
    let dot1 = q8_0_q8_1_vec4_dot_acc(q1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32));

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(
        0usize,
        fma(d0 * xd, f32::cast_from(dot0), acc.extract(0usize)),
    );
    out.insert(
        1usize,
        fma(d1 * xd, f32::cast_from(dot1), acc.extract(1usize)),
    );
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_1_pair_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);
    let q1_lo = qs[p1];
    let q1_hi = qs[p1 + 1usize];
    let d1 = f32::cast_from(scales[r1 * spr_f16 + b_idx]);

    let dot0 = q8_0_q8_1_vec4_dot_acc(q0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32));
    let dot1 = q8_0_q8_1_vec4_dot_acc(q1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32));

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(
        0usize,
        fma(d0 * xd, f32::cast_from(dot0), acc.extract(0usize)),
    );
    out.insert(
        1usize,
        fma(d1 * xd, f32::cast_from(dot1), acc.extract(1usize)),
    );
    out
}

/// 32B/lane 2-row `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_pair_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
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
            acc = q8_1_pair_step_full(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
            acc = q8_1_pair_step_full(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = q8_1_pair_step_full(
                qs,
                scales,
                x_qs,
                x_scales,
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
            acc = q8_1_pair_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            acc = q8_1_pair_step(
                qs,
                scales,
                x_qs,
                x_scales,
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
            acc = q8_1_pair_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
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
pub(super) fn q8_1_single_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: f32,
) -> f32 {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let dot0 = q8_0_q8_1_vec4_dot_acc(q0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32));
    fma(d0 * xd, f32::cast_from(dot0), acc)
}

/// Multi-token (`batch in 2..=4`) 2-row-per-plane `Q8_0 x Q8_1` `dp4a` GEMV:
/// amortizes `x_qs` and `x_scales` loads across two adjacent weight rows.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_pair_b2_4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = (((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 2u32) as usize;
    let r1 = r0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let bc = comptime!(batch_c as usize);

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;

    if v1 {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = r0 * vec4s_stride + qb;
            let p1 = r1 * vec4s_stride + qb;
            let q0_lo = qs[p0];
            let q0_hi = qs[p0 + 1usize];
            let d0 = f32::cast_from(scales[r0 * spr_f16 + b]);
            let q1_lo = qs[p1];
            let q1_hi = qs[p1 + 1usize];
            let d1 = f32::cast_from(scales[r1 * spr_f16 + b]);

            let xq0_lo = x_qs[qb];
            let xq0_hi = x_qs[qb + 1usize];
            let xd0 = x_scales[b];
            a00 = fma(
                d0 * xd0,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq0_lo, 0i32),
                )),
                a00,
            );
            a10 = fma(
                d1 * xd0,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q1_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q1_lo, xq0_lo, 0i32),
                )),
                a10,
            );

            let tb1 = blocks_per_row + b;
            let xq1_lo = x_qs[tb1 * 2usize];
            let xq1_hi = x_qs[tb1 * 2usize + 1usize];
            let xd1 = x_scales[tb1];
            a01 = fma(
                d0 * xd1,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq1_lo, 0i32),
                )),
                a01,
            );
            a11 = fma(
                d1 * xd1,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(q1_lo, xq1_lo, 0i32),
                )),
                a11,
            );

            if bc >= 3usize {
                let tb2 = 2usize * blocks_per_row + b;
                let xq2_lo = x_qs[tb2 * 2usize];
                let xq2_hi = x_qs[tb2 * 2usize + 1usize];
                let xd2 = x_scales[tb2];
                a02 = fma(
                    d0 * xd2,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq2_lo, 0i32),
                    )),
                    a02,
                );
                a12 = fma(
                    d1 * xd2,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q1_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q1_lo, xq2_lo, 0i32),
                    )),
                    a12,
                );
            }
            if bc == 4usize {
                let tb3 = 3usize * blocks_per_row + b;
                let xq3_lo = x_qs[tb3 * 2usize];
                let xq3_hi = x_qs[tb3 * 2usize + 1usize];
                let xd3 = x_scales[tb3];
                a03 = fma(
                    d0 * xd3,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq3_lo, 0i32),
                    )),
                    a03,
                );
                a13 = fma(
                    d1 * xd3,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q1_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q1_lo, xq3_lo, 0i32),
                    )),
                    a13,
                );
            }
            b += stride;
        }
    } else if v0 {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = r0 * vec4s_stride + qb;
            let q0_lo = qs[p0];
            let q0_hi = qs[p0 + 1usize];
            let d0 = f32::cast_from(scales[r0 * spr_f16 + b]);

            let xq0_lo = x_qs[qb];
            let xq0_hi = x_qs[qb + 1usize];
            let xd0 = x_scales[b];
            a00 = fma(
                d0 * xd0,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq0_lo, 0i32),
                )),
                a00,
            );
            let tb1 = blocks_per_row + b;
            let xq1_lo = x_qs[tb1 * 2usize];
            let xq1_hi = x_qs[tb1 * 2usize + 1usize];
            let xd1 = x_scales[tb1];
            a01 = fma(
                d0 * xd1,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq1_lo, 0i32),
                )),
                a01,
            );
            if bc >= 3usize {
                let tb2 = 2usize * blocks_per_row + b;
                let xq2_lo = x_qs[tb2 * 2usize];
                let xq2_hi = x_qs[tb2 * 2usize + 1usize];
                let xd2 = x_scales[tb2];
                a02 = fma(
                    d0 * xd2,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq2_lo, 0i32),
                    )),
                    a02,
                );
            }
            if bc == 4usize {
                let tb3 = 3usize * blocks_per_row + b;
                let xq3_lo = x_qs[tb3 * 2usize];
                let xq3_hi = x_qs[tb3 * 2usize + 1usize];
                let xd3 = x_scales[tb3];
                a03 = fma(
                    d0 * xd3,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq3_lo, 0i32),
                    )),
                    a03,
                );
            }
            b += stride;
        }
    }

    let s00 = plane_sum(a00);
    let s01 = plane_sum(a01);
    let s02 = plane_sum(a02);
    let s03 = plane_sum(a03);
    let s10 = plane_sum(a10);
    let s11 = plane_sum(a11);
    let s12 = plane_sum(a12);
    let s13 = plane_sum(a13);
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = s00;
            out[rows_u + r0] = s01;
            if bc >= 3usize {
                out[2usize * rows_u + r0] = s02;
            }
            if bc == 4usize {
                out[3usize * rows_u + r0] = s03;
            }
        }
        if v1 {
            out[r1] = s10;
            out[rows_u + r1] = s11;
            if bc >= 3usize {
                out[2usize * rows_u + r1] = s12;
            }
            if bc == 4usize {
                out[3usize * rows_u + r1] = s13;
            }
        }
    }
}

/// Multi-token (`batch in 5..=8`) `Q8_0 x Q8_1` `dp4a` GEMV: loads each `Q8_0` weight block once
/// across all `batch_c` tokens in registers (`8` accumulators/thread) to stay DRAM-bandwidth bound.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_b5_8_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let bc = comptime!(batch_c as usize);

    let v0 = r0 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    if v0 {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = r0 * vec4s_stride + qb;
            let q0_lo = qs[p0];
            let q0_hi = qs[p0 + 1usize];
            let d0 = f32::cast_from(scales[r0 * spr_f16 + b]);

            let xq0_lo = x_qs[qb];
            let xq0_hi = x_qs[qb + 1usize];
            acc0 = fma(
                d0 * x_scales[b],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq0_lo, 0i32),
                )),
                acc0,
            );

            let tb1 = blocks_per_row + b;
            acc1 = fma(
                d0 * x_scales[tb1],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    x_qs[tb1 * 2usize + 1usize],
                    q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb1 * 2usize], 0i32),
                )),
                acc1,
            );

            let tb2 = 2usize * blocks_per_row + b;
            acc2 = fma(
                d0 * x_scales[tb2],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    x_qs[tb2 * 2usize + 1usize],
                    q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb2 * 2usize], 0i32),
                )),
                acc2,
            );

            let tb3 = 3usize * blocks_per_row + b;
            acc3 = fma(
                d0 * x_scales[tb3],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    x_qs[tb3 * 2usize + 1usize],
                    q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb3 * 2usize], 0i32),
                )),
                acc3,
            );

            let tb4 = 4usize * blocks_per_row + b;
            acc4 = fma(
                d0 * x_scales[tb4],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    x_qs[tb4 * 2usize + 1usize],
                    q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb4 * 2usize], 0i32),
                )),
                acc4,
            );

            if bc >= 6usize {
                let tb5 = 5usize * blocks_per_row + b;
                acc5 = fma(
                    d0 * x_scales[tb5],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        x_qs[tb5 * 2usize + 1usize],
                        q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb5 * 2usize], 0i32),
                    )),
                    acc5,
                );
            }
            if bc >= 7usize {
                let tb6 = 6usize * blocks_per_row + b;
                acc6 = fma(
                    d0 * x_scales[tb6],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        x_qs[tb6 * 2usize + 1usize],
                        q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb6 * 2usize], 0i32),
                    )),
                    acc6,
                );
            }
            if bc == 8usize {
                let tb7 = 7usize * blocks_per_row + b;
                acc7 = fma(
                    d0 * x_scales[tb7],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        x_qs[tb7 * 2usize + 1usize],
                        q8_0_q8_1_vec4_dot_acc(q0_lo, x_qs[tb7 * 2usize], 0i32),
                    )),
                    acc7,
                );
            }
            b += stride;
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
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[r0] = s0;
        out[rows_u + r0] = s1;
        out[2usize * rows_u + r0] = s2;
        out[3usize * rows_u + r0] = s3;
        out[4usize * rows_u + r0] = s4;
        if bc >= 6usize {
            out[5usize * rows_u + r0] = s5;
        }
        if bc >= 7usize {
            out[6usize * rows_u + r0] = s6;
        }
        if bc == 8usize {
            out[7usize * rows_u + r0] = s7;
        }
    }
}

/// Multi-token (`batch in 2..=4`) `Q8_0 x Q8_1` `dp4a` GEMV: loads each `Q8_0` weight block once
/// and accumulates dot products for `batch_c` tokens simultaneously across each plane.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_small_batch_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let bc = comptime!(batch_c as usize);

    let v0 = r0 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    if v0 {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = r0 * vec4s_stride + qb;
            let q0_lo = qs[p0];
            let q0_hi = qs[p0 + 1usize];
            let d0 = f32::cast_from(scales[r0 * spr_f16 + b]);

            let xq0_lo = x_qs[qb];
            let xq0_hi = x_qs[qb + 1usize];
            let xd0 = x_scales[b];
            acc0 = fma(
                d0 * xd0,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq0_lo, 0i32),
                )),
                acc0,
            );

            let tb1 = blocks_per_row + b;
            let xq1_lo = x_qs[tb1 * 2usize];
            let xq1_hi = x_qs[tb1 * 2usize + 1usize];
            let xd1 = x_scales[tb1];
            acc1 = fma(
                d0 * xd1,
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q0_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(q0_lo, xq1_lo, 0i32),
                )),
                acc1,
            );

            if bc >= 3usize {
                let tb2 = 2usize * blocks_per_row + b;
                let xq2_lo = x_qs[tb2 * 2usize];
                let xq2_hi = x_qs[tb2 * 2usize + 1usize];
                let xd2 = x_scales[tb2];
                acc2 = fma(
                    d0 * xd2,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq2_lo, 0i32),
                    )),
                    acc2,
                );
            }
            if bc == 4usize {
                let tb3 = 3usize * blocks_per_row + b;
                let xq3_lo = x_qs[tb3 * 2usize];
                let xq3_hi = x_qs[tb3 * 2usize + 1usize];
                let xd3 = x_scales[tb3];
                acc3 = fma(
                    d0 * xd3,
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q0_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q0_lo, xq3_lo, 0i32),
                    )),
                    acc3,
                );
            }
            b += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[r0] = s0;
        out[rows_u + r0] = s1;
        if bc >= 3usize {
            out[2usize * rows_u + r0] = s2;
        }
        if bc == 4usize {
            out[3usize * rows_u + r0] = s3;
        }
    }
}

/// 32B/lane 1-row `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_single_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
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
            acc = q8_1_single_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
            acc = q8_1_single_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = q8_1_single_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
        }
    }

    let s0 = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[r0] = s0;
    }
}
