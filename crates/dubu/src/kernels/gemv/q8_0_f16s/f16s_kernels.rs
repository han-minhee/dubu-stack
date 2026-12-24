use super::super::*;
use super::{
    coalesced_geglu_f16s_step, coalesced_geglu_f16s_step_full, coalesced_pair_f16s_step,
    coalesced_pair_f16s_step_full, coalesced_quad_f16s_step, coalesced_quad_f16s_step_full,
    coalesced_single_f16s_step, q8_0_fullblk_dot,
};
use crate::kernels::activation::gelu_tanh_scalar;
use half::f16;

/// 32B/lane Row-Pair `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel(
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
/// 32B/lane 1-Row `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_coalesced_single_b1_f16s_kernel(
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
/// 32B/lane Row-Quad `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel(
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
/// 32B/lane Fused Gate + Up + GeGLU `Q8_0` SoA GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel(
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
pub(crate) fn gemv_q8_0_soa_gate_up_geglu_b1_kernel(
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
