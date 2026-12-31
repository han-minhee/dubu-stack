use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn q8_1_quad_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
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
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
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

    let dot0 = q8_0_q8_1_vec4_dot_acc(q0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32));
    let dot1 = q8_0_q8_1_vec4_dot_acc(q1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32));
    let dot2 = q8_0_q8_1_vec4_dot_acc(q2_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q2_lo, xq_lo, 0i32));
    let dot3 = q8_0_q8_1_vec4_dot_acc(q3_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q3_lo, xq_lo, 0i32));

    let a0 = fma(d0 * xd, f32::cast_from(dot0), acc.extract(0usize));
    let a1 = fma(d1 * xd, f32::cast_from(dot1), acc.extract(1usize));
    let a2 = fma(d2 * xd, f32::cast_from(dot2), acc.extract(2usize));
    let a3 = fma(d3 * xd, f32::cast_from(dot3), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn q8_1_quad_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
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

    let dot0 = q8_0_q8_1_vec4_dot_acc(q0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32));
    let dot1 = q8_0_q8_1_vec4_dot_acc(q1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32));
    let dot2 = q8_0_q8_1_vec4_dot_acc(q2_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q2_lo, xq_lo, 0i32));
    let dot3 = q8_0_q8_1_vec4_dot_acc(q3_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q3_lo, xq_lo, 0i32));

    let a0 = fma(d0 * xd, f32::cast_from(dot0), acc.extract(0usize));
    let a1 = fma(d1 * xd, f32::cast_from(dot1), acc.extract(1usize));
    let a2 = fma(d2 * xd, f32::cast_from(dot2), acc.extract(2usize));
    let a3 = fma(d3 * xd, f32::cast_from(dot3), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}

/// 32B/lane 4-row `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemv_q8_0_q8_1_quad_b1_kernel(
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
            acc = q8_1_quad_step_full(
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
            acc = q8_1_quad_step_full(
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
            acc = q8_1_quad_step_full(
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
            acc = q8_1_quad_step(
                qs,
                scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                v2,
                v3,
                acc,
            );
            acc = q8_1_quad_step(
                qs,
                scales,
                x_qs,
                x_scales,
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
            acc = q8_1_quad_step(
                qs,
                scales,
                x_qs,
                x_scales,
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

/// Wave64 sub-wave `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) for short K (`cols = 256` -> 8 lanes/row,
/// 8 rows/wave; `cols = 512` -> 16 lanes/row, 4 rows/wave). Keeps 100% of Wave64 lanes active.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemv_q8_0_q8_1_shortk_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] blk_per_row: usize,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_per_wave = (PLANE_DIM as usize) / blk_per_row;
    let sub_row = lane / blk_per_row;
    let b_idx = lane % blk_per_row;
    let wave_global =
        (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize * n_planes + (PLANE_POS as usize);
    let row = wave_global * rows_per_wave + sub_row;
    let rows_u = rows as usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sum = if row < rows_u {
        let qb = b_idx * 2usize;
        let p = row * vec4s_stride + qb;
        let q_lo = qs[p];
        let q_hi = qs[p + 1usize];
        let d = f32::cast_from(scales[row * spr_f16 + b_idx]);
        let xq_lo = x_qs[qb];
        let xq_hi = x_qs[qb + 1usize];
        let xd = x_scales[b_idx];
        let dot = q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
        (d * xd) * f32::cast_from(dot)
    } else {
        0.0f32
    };

    if blk_per_row >= 16usize {
        sum += plane_shuffle_xor(sum, 8u32);
    }
    sum += plane_shuffle_xor(sum, 4u32);
    sum += plane_shuffle_xor(sum, 2u32);
    sum += plane_shuffle_xor(sum, 1u32);
    if row < rows_u && b_idx == 0usize {
        out[row] = sum;
    }
}
