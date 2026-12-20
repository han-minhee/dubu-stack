#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::q8_0_f16s::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_base::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_fused::*;

use crate::activation::gelu_tanh_scalar;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use dubu_core::profile::TargetFamily;

#[allow(unused_imports)]
use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q4_0_word_dot(
    qs: &[u32],
    scales: &[u32],
    row: usize,
    w_idx: usize,
    words_per_row: usize,
    spr_u: usize,
    s_off: usize,
    hi_scale: bool,
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    x4: f32,
    x5: f32,
    x6: f32,
    x7: f32,
    sx: f32,
) -> f32 {
    let sw = scales[row * spr_u + s_off];
    let d = select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw));
    let qw = qs[row * words_per_row + w_idx];
    let b0 = qw & 0xFFu32;
    let b1 = (qw >> 8u32) & 0xFFu32;
    let b2 = (qw >> 16u32) & 0xFFu32;
    let b3 = qw >> 24u32;
    let mut dot = fma(u4_to_f32_magic(b0 & 0x0Fu32), x0, 0.0f32);
    dot = fma(u4_to_f32_magic(b0 >> 4u32), x4, dot);
    dot = fma(u4_to_f32_magic(b1 & 0x0Fu32), x1, dot);
    dot = fma(u4_to_f32_magic(b1 >> 4u32), x5, dot);
    dot = fma(u4_to_f32_magic(b2 & 0x0Fu32), x2, dot);
    dot = fma(u4_to_f32_magic(b2 >> 4u32), x6, dot);
    dot = fma(u4_to_f32_magic(b3 & 0x0Fu32), x3, dot);
    dot = fma(u4_to_f32_magic(b3 >> 4u32), x7, dot);
    d * (dot - sx)
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q4_0_block_vec4_dot(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    row: usize,
    b_idx: usize,
    blocks_per_row: usize,
    spr_u: usize,
    xv0: Vector<f32, Const<4>>,
    xv1: Vector<f32, Const<4>>,
    xv2: Vector<f32, Const<4>>,
    xv3: Vector<f32, Const<4>>,
    xv4: Vector<f32, Const<4>>,
    xv5: Vector<f32, Const<4>>,
    xv6: Vector<f32, Const<4>>,
    xv7: Vector<f32, Const<4>>,
    sx: f32,
) -> f32 {
    let sw = scales[row * spr_u + b_idx / 2usize];
    let d = select(
        (b_idx % 2usize) != 0usize,
        unpack_f16_hi(sw),
        unpack_f16_lo(sw),
    );
    let qv = qs[row * blocks_per_row + b_idx];
    let mut dot = 0.0f32;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        let xlo = select(
            wi == 0usize,
            xv0,
            select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
        );
        let xhi = select(
            wi == 0usize,
            xv4,
            select(wi == 1usize, xv5, select(wi == 2usize, xv6, xv7)),
        );
        let b0 = qw & 0xFFu32;
        let b1 = (qw >> 8u32) & 0xFFu32;
        let b2 = (qw >> 16u32) & 0xFFu32;
        let b3 = qw >> 24u32;
        dot = fma(u4_to_f32_magic(b0 & 0x0Fu32), xlo.extract(0usize), dot);
        dot = fma(u4_to_f32_magic(b0 >> 4u32), xhi.extract(0usize), dot);
        dot = fma(u4_to_f32_magic(b1 & 0x0Fu32), xlo.extract(1usize), dot);
        dot = fma(u4_to_f32_magic(b1 >> 4u32), xhi.extract(1usize), dot);
        dot = fma(u4_to_f32_magic(b2 & 0x0Fu32), xlo.extract(2usize), dot);
        dot = fma(u4_to_f32_magic(b2 >> 4u32), xhi.extract(2usize), dot);
        dot = fma(u4_to_f32_magic(b3 & 0x0Fu32), xlo.extract(3usize), dot);
        dot = fma(u4_to_f32_magic(b3 >> 4u32), xhi.extract(3usize), dot);
    }
    d * (dot - sx)
}

/// UMA-SoA `Q4_0` GEMV: reads 4 coalesced `u32` words (16B) per 32-element block + packed `f16` scales.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
    let words_per_row = blocks_per_row * 4usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_q_off = (row as usize) * words_per_row;
        let row_s_off = (row as usize) * (scales_per_row_u32 as usize);

        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 4usize;
            let local_w = w_idx % 4usize;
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
                let byte = (q_word >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let q0 = f32::cast_from(byte & 0x0Fu32) - 8.0f32;
                let q1 = f32::cast_from(byte >> 4u32) - 8.0f32;
                let w0 = d * q0;
                let w1 = d * q1;
                let k0 = k_base + byte_i;
                #[unroll]
                for b in 0..batch_u {
                    let xb = b * cols_u;
                    acc[b] = acc[b] + w0 * x[xb + k0] + w1 * x[xb + k0 + 16usize];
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

/// Row-Quad UMA-SoA `Q4_0` GEMV specialized for `batch == 1` with `vec4` activation loads:
/// Each plane processes 4 output rows simultaneously (`row0..row0+4`), loading `x` via 128-bit
/// `Vector<f32, Const<4>>` reads once across 4 rows.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_row_quad_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
    let words_per_row = blocks_per_row * 4usize;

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
            let b_idx = w_idx / 4usize;
            let local_w = w_idx % 4usize;
            let v4_lo = b_idx * 8usize + local_w;
            let xlo = x[v4_lo];
            let xhi = x[v4_lo + 4usize];
            let x0 = xlo.extract(0usize);
            let x1 = xlo.extract(1usize);
            let x2 = xlo.extract(2usize);
            let x3 = xlo.extract(3usize);
            let x4 = xhi.extract(0usize);
            let x5 = xhi.extract(1usize);
            let x6 = xhi.extract(2usize);
            let x7 = xhi.extract(3usize);
            let sum_v = xlo + xhi;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            acc0 += q4_0_word_dot(
                qs,
                scales,
                r0,
                w_idx,
                words_per_row,
                spr_u,
                s_off,
                hi_scale,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                sx,
            );
            if v1 {
                acc1 += q4_0_word_dot(
                    qs,
                    scales,
                    r1,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v2 {
                acc2 += q4_0_word_dot(
                    qs,
                    scales,
                    r2,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v3 {
                acc3 += q4_0_word_dot(
                    qs,
                    scales,
                    r3,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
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

/// 128-bit `Vector<u32, Const<4>>` Row-Quad `Q4_0` SoA GEMV (`batch == 1`, `cols >= 2048`):
/// Each lane loads one full 32-weight block (`16B`) + 8 `x` `vec4`s once per iteration.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_row_quad_vec4_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
            let sum_v = xv0 + xv1 + xv2 + xv3 + xv4 + xv5 + xv6 + xv7;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            acc0 += q4_0_block_vec4_dot(
                qs,
                scales,
                r0,
                b_idx,
                blocks_per_row,
                spr_u,
                xv0,
                xv1,
                xv2,
                xv3,
                xv4,
                xv5,
                xv6,
                xv7,
                sx,
            );
            if v1 {
                acc1 += q4_0_block_vec4_dot(
                    qs,
                    scales,
                    r1,
                    b_idx,
                    blocks_per_row,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                    sx,
                );
            }
            if v2 {
                acc2 += q4_0_block_vec4_dot(
                    qs,
                    scales,
                    r2,
                    b_idx,
                    blocks_per_row,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                    sx,
                );
            }
            if v3 {
                acc3 += q4_0_block_vec4_dot(
                    qs,
                    scales,
                    r3,
                    b_idx,
                    blocks_per_row,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                    sx,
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

/// Half-plane (`32` lanes/row-quad = `8` rows per `64`-lane subgroup) `Q4_0` SoA GEMV for `cols == 256`:
/// achieves 100% lane utilization on Gemma 4's `pproj [1536 x 256]` projections using 5-step `plane_shuffle_xor`.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_halfplane_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let lane = UNIT_POS_PLANE as usize;
    let half = lane / 32usize;
    let lane32 = lane % 32usize;
    let plane_global = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let r0 = (plane_global * 2usize + half) * 4usize;
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;
    let words_per_row = blocks_per_row * 4usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;
    let v2 = r2 < rows_u;
    let v3 = r3 < rows_u;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if v0 {
        let mut w_idx = lane32;
        while w_idx < words_per_row {
            let b_idx = w_idx / 4usize;
            let local_w = w_idx % 4usize;
            let v4_lo = b_idx * 8usize + local_w;
            let xlo = x[v4_lo];
            let xhi = x[v4_lo + 4usize];
            let x0 = xlo.extract(0usize);
            let x1 = xlo.extract(1usize);
            let x2 = xlo.extract(2usize);
            let x3 = xlo.extract(3usize);
            let x4 = xhi.extract(0usize);
            let x5 = xhi.extract(1usize);
            let x6 = xhi.extract(2usize);
            let x7 = xhi.extract(3usize);
            let sum_v = xlo + xhi;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            acc0 += q4_0_word_dot(
                qs,
                scales,
                r0,
                w_idx,
                words_per_row,
                spr_u,
                s_off,
                hi_scale,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                sx,
            );
            if v1 {
                acc1 += q4_0_word_dot(
                    qs,
                    scales,
                    r1,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v2 {
                acc2 += q4_0_word_dot(
                    qs,
                    scales,
                    r2,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v3 {
                acc3 += q4_0_word_dot(
                    qs,
                    scales,
                    r3,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }

            w_idx += 32usize;
        }
    }

    // Reduce strictly within each 32-lane half-plane via bits 0..4 (never crosses bit 5).
    acc0 += plane_shuffle_xor(acc0, 1u32);
    acc0 += plane_shuffle_xor(acc0, 2u32);
    acc0 += plane_shuffle_xor(acc0, 4u32);
    acc0 += plane_shuffle_xor(acc0, 8u32);
    acc0 += plane_shuffle_xor(acc0, 16u32);

    acc1 += plane_shuffle_xor(acc1, 1u32);
    acc1 += plane_shuffle_xor(acc1, 2u32);
    acc1 += plane_shuffle_xor(acc1, 4u32);
    acc1 += plane_shuffle_xor(acc1, 8u32);
    acc1 += plane_shuffle_xor(acc1, 16u32);

    acc2 += plane_shuffle_xor(acc2, 1u32);
    acc2 += plane_shuffle_xor(acc2, 2u32);
    acc2 += plane_shuffle_xor(acc2, 4u32);
    acc2 += plane_shuffle_xor(acc2, 8u32);
    acc2 += plane_shuffle_xor(acc2, 16u32);

    acc3 += plane_shuffle_xor(acc3, 1u32);
    acc3 += plane_shuffle_xor(acc3, 2u32);
    acc3 += plane_shuffle_xor(acc3, 4u32);
    acc3 += plane_shuffle_xor(acc3, 8u32);
    acc3 += plane_shuffle_xor(acc3, 16u32);

    if lane32 == 0usize {
        if v0 {
            out[r0] = acc0;
        }
        if v1 {
            out[r1] = acc1;
        }
        if v2 {
            out[r2] = acc2;
        }
        if v3 {
            out[r3] = acc3;
        }
    }
}

/// Fused FFN `gate + up + GeGLU` `Q4_0` SoA GEMV (`batch == 1`) with 128-bit weight loads:
/// Each plane processes 2 output rows (`r0, r1`), reading one full 32-weight block (`16B` vec4)
/// for both `gate` and `up` per lane while sharing `x` register loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q4_0_soa_gate_up_geglu_vec4_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
            let sum_v = xv0 + xv1 + xv2 + xv3 + xv4 + xv5 + xv6 + xv7;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            ag0 += q4_0_block_vec4_dot(
                g_qs,
                g_scales,
                r0,
                b_idx,
                blocks_per_row,
                spr_u,
                xv0,
                xv1,
                xv2,
                xv3,
                xv4,
                xv5,
                xv6,
                xv7,
                sx,
            );
            au0 += q4_0_block_vec4_dot(
                u_qs,
                u_scales,
                r0,
                b_idx,
                blocks_per_row,
                spr_u,
                xv0,
                xv1,
                xv2,
                xv3,
                xv4,
                xv5,
                xv6,
                xv7,
                sx,
            );
            if v1 {
                ag1 += q4_0_block_vec4_dot(
                    g_qs,
                    g_scales,
                    r1,
                    b_idx,
                    blocks_per_row,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                    sx,
                );
                au1 += q4_0_block_vec4_dot(
                    u_qs,
                    u_scales,
                    r1,
                    b_idx,
                    blocks_per_row,
                    spr_u,
                    xv0,
                    xv1,
                    xv2,
                    xv3,
                    xv4,
                    xv5,
                    xv6,
                    xv7,
                    sx,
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

/// Fused FFN `gate + up + GeGLU` `Q4_0` SoA GEMV (`batch == 1`):
/// Each plane processes 2 output rows (`r0, r1`), computing both `gate` and `up` dot products
/// while sharing `x` register loads, then writes `gelu_tanh(gate) * up` directly.
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_gate_up_geglu_b1_kernel(
    g_qs: &[u32],
    g_scales: &[u32],
    u_qs: &[u32],
    u_scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
    let words_per_row = (cols_u / 32usize) * 4usize;

    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;

    let mut ag0 = 0.0f32;
    let mut au0 = 0.0f32;
    let mut ag1 = 0.0f32;
    let mut au1 = 0.0f32;

    if v0 {
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 4usize;
            let local_w = w_idx % 4usize;
            let v4_lo = b_idx * 8usize + local_w;
            let xlo = x[v4_lo];
            let xhi = x[v4_lo + 4usize];
            let x0 = xlo.extract(0usize);
            let x1 = xlo.extract(1usize);
            let x2 = xlo.extract(2usize);
            let x3 = xlo.extract(3usize);
            let x4 = xhi.extract(0usize);
            let x5 = xhi.extract(1usize);
            let x6 = xhi.extract(2usize);
            let x7 = xhi.extract(3usize);
            let sum_v = xlo + xhi;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            ag0 += q4_0_word_dot(
                g_qs,
                g_scales,
                r0,
                w_idx,
                words_per_row,
                spr_u,
                s_off,
                hi_scale,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                sx,
            );
            au0 += q4_0_word_dot(
                u_qs,
                u_scales,
                r0,
                w_idx,
                words_per_row,
                spr_u,
                s_off,
                hi_scale,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                sx,
            );
            if v1 {
                ag1 += q4_0_word_dot(
                    g_qs,
                    g_scales,
                    r1,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
                au1 += q4_0_word_dot(
                    u_qs,
                    u_scales,
                    r1,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }

            w_idx += stride;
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

/// Fused PLE `inp_gate` projection + GeLU-tanh multiply with `ple_all` (`batch == 1`).
#[cube(launch_unchecked)]
pub(super) fn gemv_q4_0_soa_ple_gate_mul_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    ple_all: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
    ple_offset: u32,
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
    let words_per_row = (cols_u / 32usize) * 4usize;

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
            let b_idx = w_idx / 4usize;
            let local_w = w_idx % 4usize;
            let v4_lo = b_idx * 8usize + local_w;
            let xlo = x[v4_lo];
            let xhi = x[v4_lo + 4usize];
            let x0 = xlo.extract(0usize);
            let x1 = xlo.extract(1usize);
            let x2 = xlo.extract(2usize);
            let x3 = xlo.extract(3usize);
            let x4 = xhi.extract(0usize);
            let x5 = xhi.extract(1usize);
            let x6 = xhi.extract(2usize);
            let x7 = xhi.extract(3usize);
            let sum_v = xlo + xhi;
            let sx = (sum_v.extract(0usize)
                + sum_v.extract(1usize)
                + sum_v.extract(2usize)
                + sum_v.extract(3usize))
                * 8.0f32;

            let s_off = b_idx / 2usize;
            let hi_scale = (b_idx % 2usize) != 0usize;

            acc0 += q4_0_word_dot(
                qs,
                scales,
                r0,
                w_idx,
                words_per_row,
                spr_u,
                s_off,
                hi_scale,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                sx,
            );
            if v1 {
                acc1 += q4_0_word_dot(
                    qs,
                    scales,
                    r1,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v2 {
                acc2 += q4_0_word_dot(
                    qs,
                    scales,
                    r2,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }
            if v3 {
                acc3 += q4_0_word_dot(
                    qs,
                    scales,
                    r3,
                    w_idx,
                    words_per_row,
                    spr_u,
                    s_off,
                    hi_scale,
                    x0,
                    x1,
                    x2,
                    x3,
                    x4,
                    x5,
                    x6,
                    x7,
                    sx,
                );
            }

            w_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        let p_off = ple_offset as usize;
        if v0 {
            out[r0] = gelu_tanh_scalar(s0) * ple_all[p_off + r0];
        }
        if v1 {
            out[r1] = gelu_tanh_scalar(s1) * ple_all[p_off + r1];
        }
        if v2 {
            out[r2] = gelu_tanh_scalar(s2) * ple_all[p_off + r2];
        }
        if v3 {
            out[r3] = gelu_tanh_scalar(s3) * ple_all[p_off + r3];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_soa(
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
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1 && rows >= 64 && x.len.is_multiple_of(4) {
        if cols == 256 && dev.profile.plane_dim == 64 {
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, 256, 8);
            unsafe {
                gemv_q4_0_soa_halfplane_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        let short_vec4 = !matches!(
            dev.profile.family,
            TargetFamily::AmdRdnaUma | TargetFamily::AmdDiscrete
        );
        let vec4_ok = if short_vec4 {
            cols >= 1024 && cols.is_multiple_of(32) && qs.len.is_multiple_of(4)
        } else {
            cols >= 2048 && (cols / 32).is_multiple_of(64) && qs.len.is_multiple_of(4)
        };
        let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
        if vec4_ok {
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
            unsafe {
                gemv_q4_0_soa_row_quad_vec4_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
        unsafe {
            gemv_q4_0_soa_row_quad_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q4_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            scales_per_row_u32 as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_soa_gate_up_geglu_b1(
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
    let x_arg = if x.len.is_multiple_of(4) {
        x.as_vec4_arg()
    } else {
        panic!("gemv_q4_0_soa_gate_up_geglu_b1 requires x.len multiple of 4");
    };
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    if g_qs.len.is_multiple_of(4) && u_qs.len.is_multiple_of(4) && cols >= 1024 {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q4_0_soa_gate_up_geglu_vec4_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_arg(),
                x_arg,
                out.as_arg(),
                rows as u32,
                cols as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q4_0_soa_gate_up_geglu_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_arg(),
            g_scales.as_arg(),
            u_qs.as_arg(),
            u_scales.as_arg(),
            x_arg,
            out.as_arg(),
            rows as u32,
            cols as u32,
            scales_per_row_u32 as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_soa_ple_gate_mul_b1(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    ple_all: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
    ple_offset: usize,
) {
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
    unsafe {
        gemv_q4_0_soa_ple_gate_mul_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            x.as_vec4_arg(),
            ple_all.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            scales_per_row_u32 as u32,
            ple_offset as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
