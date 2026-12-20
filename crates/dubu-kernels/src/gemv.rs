use cubecl::prelude::*;
use dubu_core::profile::TargetFamily;
use half::f16;

use crate::activation::gelu_tanh_scalar;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{
    sign_extend_i8, unpack_bf16_hi, unpack_bf16_lo, unpack_f16_hi, unpack_f16_lo,
};

const MAX_GEMV_BATCH: usize = 8;

/// Branchless IEEE-754 magic-constant `u4 -> f32` conversion (`8388608.0 + nib - 8388608.0`).
#[cube]
fn u4_to_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn q4_0_word_dot(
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
fn q4_0_block_vec4_dot(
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

/// Coalesced F32 GEMV supporting `1 <= batch <= 8` tokens simultaneously (weight reuse across batch).
#[cube(launch_unchecked)]
fn gemv_f32_kernel(
    w: &[f32],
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
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * cols_u;
        let mut k = lane;
        while k < cols_u {
            let wv = w[row_off + k];
            #[unroll]
            for b in 0..batch_u {
                acc[b] = acc[b] + wv * x[b * cols_u + k];
            }
            k += stride;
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

/// Vectorized `batch == 1` F32 GEMV (`Vector<f32, Const<4>>` weights & activations).
#[cube(launch_unchecked)]
fn gemv_f32_vec4_b1_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols_vec4: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cv4 = cols_vec4 as usize;
    let rows_u = rows as usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_off = row * cv4;
        let mut k = lane;
        while k < cv4 {
            let wv = w[row_off + k];
            let xv = x[k];
            acc = fma(wv.extract(0usize), xv.extract(0usize), acc);
            acc = fma(wv.extract(1usize), xv.extract(1usize), acc);
            acc = fma(wv.extract(2usize), xv.extract(2usize), acc);
            acc = fma(wv.extract(3usize), xv.extract(3usize), acc);
            k += stride;
        }
    }
    let sum = plane_sum(acc);
    if row < rows_u && UNIT_POS_PLANE == 0u32 {
        out[row] = sum;
    }
}

/// Vectorized Split-K `batch == 1` F32 GEMV (`CubeDim = 128`, 4 Wave32s cooperating on 1 row).
///
/// Increases CU occupancy on tall-skinny router matrices (e.g. `384 x 5120` DeepSeek-V4.1)
/// where 1 wave per row leaves most Strix Halo CUs idle.
#[cube(launch_unchecked)]
fn gemv_f32_vec4_b1_splitk_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols_vec4: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let cv4 = cols_vec4 as usize;
    let rows_u = rows as usize;

    let mut sh = Shared::<[f32]>::new_slice(4usize);
    let mut acc = 0.0f32;
    if row < rows_u {
        let row_off = row * cv4;
        let mut k = tid;
        while k < cv4 {
            let wv = w[row_off + k];
            let xv = x[k];
            acc = fma(wv.extract(0usize), xv.extract(0usize), acc);
            acc = fma(wv.extract(1usize), xv.extract(1usize), acc);
            acc = fma(wv.extract(2usize), xv.extract(2usize), acc);
            acc = fma(wv.extract(3usize), xv.extract(3usize), acc);
            k += 128usize;
        }
    }
    let psum = plane_sum(acc);
    if lane == 0usize {
        sh[wave] = psum;
    }
    sync_cube();
    if tid == 0usize && row < rows_u {
        out[row] = sh[0usize] + sh[1usize] + sh[2usize] + sh[3usize];
    }
}

/// Fused `B=1` `Q8_0SoA` Gate+Up+SwiGLU-OAI (`out = swiglu_oai(gate*x, up*x)` reading `x` once).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_soa_gate_up_swiglu_oai_b1_kernel(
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
    alpha: f32,
    limit: f32,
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

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if r0 < rows_u {
        let mut b_idx = lane;
        while b_idx < blocks_per_row {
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
            let s_idx = r0 * spr_f16 + b_idx;

            let dg = f32::cast_from(g_scales[s_idx]);
            let dot_g = q8_0_vec4_dot_4(g_qs[p0], xv0, xv1, xv2, xv3)
                + q8_0_vec4_dot_4(g_qs[p0 + 1usize], xv4, xv5, xv6, xv7);
            acc_g = fma(dg, dot_g, acc_g);

            let du = f32::cast_from(u_scales[s_idx]);
            let dot_u = q8_0_vec4_dot_4(u_qs[p0], xv0, xv1, xv2, xv3)
                + q8_0_vec4_dot_4(u_qs[p0 + 1usize], xv4, xv5, xv6, xv7);
            acc_u = fma(du, dot_u, acc_u);

            b_idx += stride;
        }
    }

    let sg = plane_sum(acc_g);
    let su = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        let g = f32::min(sg, limit);
        let u = f32::min(f32::max(su, -limit), limit);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-alpha * g));
        out[r0] = g * sig * (u + 1.0f32);
    }
}

/// Coalesced packed-BF16 GEMV (`w` packs 2 bf16 weights per `u32`).
#[cube(launch_unchecked)]
fn gemv_bf16_packed_kernel(
    w_packed: &[u32],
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
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * words_per_row;
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let word = w_packed[row_off + w_idx];
            let w0 = unpack_bf16_lo(word);
            let w1 = unpack_bf16_hi(word);
            let k0 = w_idx * 2usize;
            #[unroll]
            for b in 0..batch_u {
                let x_base = b * cols_u + k0;
                acc[b] = fma(w1, x[x_base + 1usize], fma(w0, x[x_base], acc[b]));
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

/// Coalesced packed-F16 GEMV (`w` packs 2 f16 weights per `u32`).
#[cube(launch_unchecked)]
fn gemv_f16_packed_kernel(
    w_packed: &[u32],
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
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * words_per_row;
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let word = w_packed[row_off + w_idx];
            let w0 = unpack_f16_lo(word);
            let w1 = unpack_f16_hi(word);
            let k0 = w_idx * 2usize;
            #[unroll]
            for b in 0..batch_u {
                let x_base = b * cols_u + k0;
                acc[b] = acc[b] + w0 * x[x_base] + w1 * x[x_base + 1usize];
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

/// UMA-SoA `Q4_0` GEMV: reads 4 coalesced `u32` words (16B) per 32-element block + packed `f16` scales.
#[cube(launch_unchecked)]
fn gemv_q4_0_soa_kernel(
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
fn gemv_q4_0_soa_row_quad_b1_kernel(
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
fn gemv_q4_0_soa_row_quad_vec4_b1_kernel(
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
fn gemv_q4_0_soa_halfplane_b1_kernel(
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
fn gemv_q4_0_soa_gate_up_geglu_vec4_b1_kernel(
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
fn gemv_q4_0_soa_gate_up_geglu_b1_kernel(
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
fn gemv_q4_0_soa_ple_gate_mul_b1_kernel(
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

/// UMA-SoA `Q8_0` GEMV: reads 8 coalesced `u32` words (32B) per 32-element block + packed `f16` scales.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_soa_kernel(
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
fn gemv_q8_0_soa_row_quad_b1_kernel(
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
fn gemv_q8_0_soa_row_quad_vec4_b1_kernel(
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
fn q8_0_vec4_dot_4(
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
fn q8_0_fullblk_dot(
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
fn gemv_q8_0_soa_fullblk_quad_b1_kernel(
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
fn coalesced_pair_f16s_step(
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
fn coalesced_pair_f16s_step_full(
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
fn gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel(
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
fn coalesced_single_f16s_step(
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
fn gemv_q8_0_soa_coalesced_single_b1_f16s_kernel(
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
fn coalesced_quad_f16s_step(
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
fn coalesced_quad_f16s_step_full(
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
fn gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel(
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
fn coalesced_geglu_f16s_step(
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
fn coalesced_geglu_f16s_step_full(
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
fn gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel(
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

/// Quantize `[batch, cols]` `f32` activations into `Q8_1` (`x_qs` `32` `i8`/block + `x_scales` `1` `f32`/block).
#[cube(launch_unchecked)]
fn quantize_f32_to_q8_1_kernel(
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
fn q8_0_q8_1_vec4_dot(q: Vector<u32, Const<4>>, xq: Vector<u32, Const<4>>) -> i32 {
    q8_0_q8_1_vec4_dot_acc(q, xq, 0i32)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_1_pair_step(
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
fn q8_1_pair_step_full(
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
fn gemv_q8_0_q8_1_pair_b1_kernel(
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
fn q8_1_single_step(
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
fn gemv_q8_0_q8_1_pair_b2_4_kernel(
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
fn gemv_q8_0_q8_1_b5_8_kernel(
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
fn gemv_q8_0_q8_1_small_batch_kernel(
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
fn gemv_q8_0_q8_1_single_b1_kernel(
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_1_quad_step(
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
fn q8_1_quad_step_full(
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_1_geglu_step(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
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

    let dot_g0 = q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
    let dot_u0 = q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
    let dot_g1 = q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
    let dot_u1 = q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

    let ag0 = fma(dg0 * xd, f32::cast_from(dot_g0), acc.extract(0usize));
    let au0 = fma(du0 * xd, f32::cast_from(dot_u0), acc.extract(1usize));
    let ag1 = fma(dg1 * xd, f32::cast_from(dot_g1), acc.extract(2usize));
    let au1 = fma(du1 * xd, f32::cast_from(dot_u1), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_1_geglu_step_full(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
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

    let dot_g0 = q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
    let dot_u0 = q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
    let dot_g1 = q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
    let dot_u1 = q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

    let ag0 = fma(dg0 * xd, f32::cast_from(dot_g0), acc.extract(0usize));
    let au0 = fma(du0 * xd, f32::cast_from(dot_u0), acc.extract(1usize));
    let ag1 = fma(dg1 * xd, f32::cast_from(dot_g1), acc.extract(2usize));
    let au1 = fma(du1 * xd, f32::cast_from(dot_u1), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

/// 32B/lane 4-row `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`, `f16` scales) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_quad_b1_kernel(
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

/// 32B/lane Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_geglu_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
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

    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);

    if v1 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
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
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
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
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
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
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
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

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per 32-row block (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    out_sums: &mut [u32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
            let mut b = lane;
            while b + stride < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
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
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
            }
            let sg0 = plane_sum(acc.extract(0usize));
            let su0 = plane_sum(acc.extract(1usize));
            let sg1 = plane_sum(acc.extract(2usize));
            let su1 = plane_sum(acc.extract(3usize));
            if UNIT_POS_PLANE == 0u32 {
                sh_act[off] = gelu_tanh_scalar(sg0) * su0;
                sh_act[off + 1usize] = gelu_tanh_scalar(sg1) * su1;
            }
            off += n_planes * 2usize;
        }
    }
    sync_cube();

    if comptime!(apply_fwht) {
        if plane_pos == 0usize {
            let active = lane < 32usize;
            let mut fw = select(active, sh_act[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(fw, 1u32);
            fw = select((lane & 1usize) != 0usize, p1 - fw, fw + p1);
            let p2 = plane_shuffle_xor(fw, 2u32);
            fw = select((lane & 2usize) != 0usize, p2 - fw, fw + p2);
            let p4 = plane_shuffle_xor(fw, 4u32);
            fw = select((lane & 4usize) != 0usize, p4 - fw, fw + p4);
            let p8 = plane_shuffle_xor(fw, 8u32);
            fw = select((lane & 8usize) != 0usize, p8 - fw, fw + p8);
            let p16 = plane_shuffle_xor(fw, 16u32);
            fw = select((lane & 16usize) != 0usize, p16 - fw, fw + p16);
            fw *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                fw,
                base_row < rows_u && active,
                lane,
                blk,
                0usize,
                1usize,
                out_qs,
                out_scales,
                out_sums,
                write_sums,
            );
        }
    } else if plane_pos == 0usize {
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

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch in 2..=8`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per `(token, 32-row block)` (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blks = rows_u / 32usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let bc = comptime!(batch_c as usize);

    let mut sh_act = Shared::<[f32]>::new_slice(8usize * 32usize);

    if base_row < rows_u {
        let mut off = plane_pos;
        while off < 32usize {
            let r0 = base_row + off;
            let mut ag = Array::<f32>::new(8usize);
            let mut au = Array::<f32>::new(8usize);
            #[unroll]
            for t in 0..bc {
                ag[t] = 0.0f32;
                au[t] = 0.0f32;
            }
            let mut b = lane;
            while b < blocks_per_row {
                let qb = b * 2usize;
                let p0 = r0 * vec4s_stride + qb;
                let qg_lo = g_qs[p0];
                let qg_hi = g_qs[p0 + 1usize];
                let dg = f32::cast_from(g_scales[r0 * spr_f16 + b]);
                let qu_lo = u_qs[p0];
                let qu_hi = u_qs[p0 + 1usize];
                let du = f32::cast_from(u_scales[r0 * spr_f16 + b]);

                #[unroll]
                for t in 0..bc {
                    let tb = t * blocks_per_row + b;
                    let xq_lo = x_qs[tb * 2usize];
                    let xq_hi = x_qs[tb * 2usize + 1usize];
                    let xd = x_scales[tb];
                    let dot_g = q8_0_q8_1_vec4_dot_acc(
                        qg_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(qg_lo, xq_lo, 0i32),
                    );
                    let dot_u = q8_0_q8_1_vec4_dot_acc(
                        qu_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(qu_lo, xq_lo, 0i32),
                    );
                    ag[t] = fma(dg * xd, f32::cast_from(dot_g), ag[t]);
                    au[t] = fma(du * xd, f32::cast_from(dot_u), au[t]);
                }
                b += stride;
            }
            #[unroll]
            for t in 0..bc {
                let sg = plane_sum(ag[t]);
                let su = plane_sum(au[t]);
                if UNIT_POS_PLANE == 0u32 {
                    sh_act[t * 32usize + off] = gelu_tanh_scalar(sg) * su;
                }
            }
            off += n_planes;
        }
    }
    sync_cube();

    let mut t = plane_pos;
    while t < bc {
        let idx = select(lane < 8usize, lane, 0usize);
        let base4 = t * 32usize + idx * 4usize;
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
            let out_blk = t * n_blks + blk;
            if lane == 0usize {
                out_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_qs[out_blk * 8usize + lane] = packed;
        }
        t += n_planes;
    }
}

/// Wave64 sub-wave `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) for short K (`cols = 256` -> 8 lanes/row,
/// 8 rows/wave; `cols = 512` -> 16 lanes/row, 4 rows/wave). Keeps 100% of Wave64 lanes active.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_shortk_b1_kernel(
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

/// Single-pass `cols == 256` specialization of `hc_up` + sigmoid collapse + `Q8_1` (`B=1`).
/// Assigns `8` lanes per row (`32` rows/WG in 1 pass, 100% lane utilization, 3-step xor reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_hc_up_collapse_256_q8_1_b1_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    xn: &[f32],
    out: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8_1: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let c = tid / 8usize;
    let b_blk = tid % 8usize;
    let d = blk * 32usize + c;
    let qb = b_blk * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_blk];

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);
    let mut acc = 0.0f32;
    for s in 0..hc_u {
        let row = s * h_u + d;
        let p = row * vec4s_stride + qb;
        let q_lo = up_qs[p];
        let q_hi = up_qs[p + 1usize];
        let d_w = f32::cast_from(up_scales[row * spr_f16 + b_blk]);
        let dot = q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
        let mut sum_g = d_w * xd * f32::cast_from(dot);
        sum_g += plane_shuffle_xor(sum_g, 4u32);
        sum_g += plane_shuffle_xor(sum_g, 2u32);
        sum_g += plane_shuffle_xor(sum_g, 1u32);
        if b_blk == 0usize {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-sum_g));
            acc += xn[row] * sig;
        }
    }
    if b_blk == 0usize {
        sh_cur[c] = acc * inv_hc;
    }
    sync_cube();

    if write_f32 && !write_q8_1 && tid < 32usize {
        out[blk * 32usize + tid] = sh_cur[tid];
    }
    if write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_q8_scales[blk] = d;
                }
                out_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
    if write_fwht_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let mut fw = select(active, sh_cur[idx], 0.0f32);
        let p1 = plane_shuffle_xor(fw, 1u32);
        fw = select((tid & 1usize) != 0usize, p1 - fw, fw + p1);
        let p2 = plane_shuffle_xor(fw, 2u32);
        fw = select((tid & 2usize) != 0usize, p2 - fw, fw + p2);
        let p4 = plane_shuffle_xor(fw, 4u32);
        fw = select((tid & 4usize) != 0usize, p4 - fw, fw + p4);
        let p8 = plane_shuffle_xor(fw, 8u32);
        fw = select((tid & 8usize) != 0usize, p8 - fw, fw + p8);
        if active {
            sh_cur[idx] = fw;
        }
        sync_cube();
        let v16 = if active {
            let peer = sh_cur[idx ^ 16usize];
            select((tid & 16usize) != 0usize, peer - fw, fw + peer) * 0.176_776_7_f32
        } else {
            0.0f32
        };
        let mut amax = f32::abs(v16);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
            if comptime!(write_fwht_sums) {
                let mut q_sum = q;
                q_sum += plane_shuffle_xor(q_sum, 1u32);
                q_sum += plane_shuffle_xor(q_sum, 2u32);
                q_sum += plane_shuffle_xor(q_sum, 4u32);
                q_sum += plane_shuffle_xor(q_sum, 8u32);
                q_sum += plane_shuffle_xor(q_sum, 16u32);
                if tid == 0usize {
                    out_fwht_sums[blk] = u32::reinterpret(q_sum);
                }
            }
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_fwht_scales[blk] = d;
                }
                out_fwht_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Fused `B=1` `hc_up` Q8_0 x Q8_1 GEMV + sigmoid gate + `xn` HC collapse + optional `Q8_1` output.
/// Eliminates the `q4_hc_gate` global memory round-trip and saves one kernel launch per HC mix.
/// Grid: `(h / 32, 1, 1)`, `CubeDim: (256, 1, 1)` (`16` sub-groups of `16` lanes each).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    xn: &[f32],
    out: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8_1: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let blocks_per_row = (cols as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let sub_id = tid / 16usize;
    let b_lane = tid % 16usize;

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    for pass in 0..2usize {
        let c = pass * 16usize + sub_id;
        let d = blk * 32usize + c;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            let row = s * h_u + d;
            let row_base = row * vec4s_stride;
            let sc_base = row * spr_f16;
            let mut sum_g = 0.0f32;
            let mut b_blk = b_lane;
            while b_blk < blocks_per_row {
                let qb = b_blk * 2usize;
                let p = row_base + qb;
                let q_lo = up_qs[p];
                let q_hi = up_qs[p + 1usize];
                let d_w = f32::cast_from(up_scales[sc_base + b_blk]);
                let xq_lo = x_qs[qb];
                let xq_hi = x_qs[qb + 1usize];
                let xd = x_scales[b_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                sum_g = fma(d_w * xd, f32::cast_from(dot), sum_g);
                b_blk += 16usize;
            }
            sum_g += plane_shuffle_xor(sum_g, 8u32);
            sum_g += plane_shuffle_xor(sum_g, 4u32);
            sum_g += plane_shuffle_xor(sum_g, 2u32);
            sum_g += plane_shuffle_xor(sum_g, 1u32);
            if b_lane == 0usize {
                let sig = 1.0f32 / (1.0f32 + f32::exp(-sum_g));
                acc += xn[row] * sig;
            }
        }
        if b_lane == 0usize {
            sh_cur[c] = acc * inv_hc;
        }
    }
    sync_cube();

    if write_f32 && !write_q8_1 && tid < 32usize {
        out[blk * 32usize + tid] = sh_cur[tid];
    }
    if write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_q8_scales[blk] = d;
                }
                out_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
    if write_fwht_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let mut fw = select(active, sh_cur[idx], 0.0f32);
        let p1 = plane_shuffle_xor(fw, 1u32);
        fw = select((tid & 1usize) != 0usize, p1 - fw, fw + p1);
        let p2 = plane_shuffle_xor(fw, 2u32);
        fw = select((tid & 2usize) != 0usize, p2 - fw, fw + p2);
        let p4 = plane_shuffle_xor(fw, 4u32);
        fw = select((tid & 4usize) != 0usize, p4 - fw, fw + p4);
        let p8 = plane_shuffle_xor(fw, 8u32);
        fw = select((tid & 8usize) != 0usize, p8 - fw, fw + p8);
        if active {
            sh_cur[idx] = fw;
        }
        sync_cube();
        let v16 = if active {
            let peer = sh_cur[idx ^ 16usize];
            select((tid & 16usize) != 0usize, peer - fw, fw + peer) * 0.176_776_7_f32
        } else {
            0.0f32
        };
        let mut amax = f32::abs(v16);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
            if comptime!(write_fwht_sums) {
                let mut q_sum = q;
                q_sum += plane_shuffle_xor(q_sum, 1u32);
                q_sum += plane_shuffle_xor(q_sum, 2u32);
                q_sum += plane_shuffle_xor(q_sum, 4u32);
                q_sum += plane_shuffle_xor(q_sum, 8u32);
                q_sum += plane_shuffle_xor(q_sum, 16u32);
                if tid == 0usize {
                    out_fwht_sums[blk] = u32::reinterpret(q_sum);
                }
            }
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_fwht_scales[blk] = d;
                }
                out_fwht_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Fused Gate + Up + SwiGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per 32-row block (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    out_sums: &mut [u32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
            let mut b = lane;
            while b + stride < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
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
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
            }
            let sg0 = plane_sum(acc.extract(0usize));
            let su0 = plane_sum(acc.extract(1usize));
            let sg1 = plane_sum(acc.extract(2usize));
            let su1 = plane_sum(acc.extract(3usize));
            if UNIT_POS_PLANE == 0u32 {
                let s0 = sg0 / (1.0f32 + f32::exp(-sg0));
                let s1 = sg1 / (1.0f32 + f32::exp(-sg1));
                sh_act[off] = s0 * su0;
                sh_act[off + 1usize] = s1 * su1;
            }
            off += n_planes * 2usize;
        }
    }
    sync_cube();

    if comptime!(apply_fwht) {
        if plane_pos == 0usize {
            let active = lane < 32usize;
            let mut fw = select(active, sh_act[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(fw, 1u32);
            fw = select((lane & 1usize) != 0usize, p1 - fw, fw + p1);
            let p2 = plane_shuffle_xor(fw, 2u32);
            fw = select((lane & 2usize) != 0usize, p2 - fw, fw + p2);
            let p4 = plane_shuffle_xor(fw, 4u32);
            fw = select((lane & 4usize) != 0usize, p4 - fw, fw + p4);
            let p8 = plane_shuffle_xor(fw, 8u32);
            fw = select((lane & 8usize) != 0usize, p8 - fw, fw + p8);
            let p16 = plane_shuffle_xor(fw, 16u32);
            fw = select((lane & 16usize) != 0usize, p16 - fw, fw + p16);
            fw *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                fw,
                base_row < rows_u && active,
                lane,
                blk,
                0usize,
                1usize,
                out_qs,
                out_scales,
                out_sums,
                write_sums,
            );
        }
    } else if plane_pos == 0usize {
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

/// Fused Gate + Up + GeGLU `Q8_0` SoA GEMV (`batch == 1`, `2` output rows per plane).
/// Reads `x` once per 32-element block and avoids intermediate global `gate` + `up` round-trips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_soa_gate_up_geglu_b1_kernel(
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

/// UMA-SoA `Q4_K` GEMV with K-splitting (`ksplit = 1, 2, 4`):
/// Each plane reads 32 coalesced `u32` words per super-block + 8 pre-multiplied `(d*sc, dmin*m)` F16 pairs.
/// Zero 6-bit scale unpacking bit-twiddling and zero unaligned 144-byte struct striding!
#[cube(launch_unchecked)]
fn gemv_q4k_soa_kernel(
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
fn gemv_q4k_soa_row4_b1_vec4_kernel(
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
fn q4k_row_pair_b1_vec4_accum(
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
fn q4k_two_row_one_tok_vec4(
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
fn q4k_row_pair_b2_4_vec4_accum(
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
fn gemv_q4k_soa_row_pair_b1_vec4_kernel(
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
fn gemv_q4k_soa_dual_b1_vec4_kernel(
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
fn gemv_q4k_soa_dual_b2_4_vec4_kernel(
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
fn gemv_q4k_soa_gate_up_act_b1_kernel(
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
fn q4k_q8_1_step(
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
fn gemv_q4k_soa_q8_1_b1_kernel(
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
fn gemv_q4k_soa_q8_1_gate_up_geglu_b1_kernel(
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
fn gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1_kernel(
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
fn gemv_q4k_soa_gate_up_act_b2_4_kernel(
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
fn gemv_q4k_soa_row_pair_kernel(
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
fn gemv_q4k_soa_row_pair_b2_4_xvec4_kernel(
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

#[cube(launch_unchecked)]
fn reduce_ksplit_kernel(
    partial: &[f32],
    out: &mut [f32],
    rows: u32,
    #[comptime] batch: u32,
    #[comptime] ksplit: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let rows_u = rows as usize;
    let total = (batch as usize) * rows_u;
    if idx < total {
        let b = idx / rows_u;
        let r = idx % rows_u;
        let mut sum = 0.0f32;
        #[unroll]
        for k in 0..(ksplit as usize) {
            sum += partial[(b * (ksplit as usize) + k) * rows_u + r];
        }
        out[idx] = sum;
    }
}

/// Helper to read an unaligned `u16` at byte offset `byte_off` from a `u32` buffer.
#[cube]
fn read_u16_byte_offset(buf: &[u32], byte_off: usize) -> u32 {
    let word_idx = byte_off / 4usize;
    let shift = ((byte_off % 4usize) * 8usize) as u32;
    let w0 = buf[word_idx];
    if (byte_off % 4usize) <= 2usize {
        (w0 >> shift) & 0xFFFFu32
    } else {
        let w1 = buf[word_idx + 1usize];
        ((w0 >> 24u32) | (w1 << 8u32)) & 0xFFFFu32
    }
}

/// Helper to read a single `u8` at byte offset `byte_off` from a `u32` buffer.
#[cube]
fn read_u8_byte_offset(buf: &[u32], byte_off: usize) -> u32 {
    let word_idx = byte_off / 4usize;
    let shift = ((byte_off % 4usize) * 8usize) as u32;
    (buf[word_idx] >> shift) & 0xFFu32
}

/// Direct GGML `Q4_K` GEMV without SoA repacking (144-byte unaligned super-blocks,
/// on-the-fly 6-bit scale decoding). Used for apples-to-apples benchmarking vs `gemv_q4k_soa`.
#[cube(launch_unchecked)]
fn gemv_q4k_direct_kernel(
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

fn gemv_grid_rows_per_plane(
    dev: &UmaDevice,
    rows: usize,
    desired_cube_dim: u32,
    rows_per_plane: u32,
) -> (u32, u32, u32) {
    let cube_dim = dev.cube_dim_1d(desired_cube_dim);
    let plane_dim = dev.profile.plane_dim.max(1);
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let rows_per_cube = planes_per_cube * rows_per_plane;
    let total_cubes = (rows as u32).div_ceil(rows_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

fn gemv_grid(dev: &UmaDevice, rows: usize) -> (u32, u32, u32) {
    gemv_grid_rows_per_plane(dev, rows, 256, 1)
}

/// Vectorized Split-K `batch == 1` F32 GEMV (`CubeDim = 128`, 4 Wave32s cooperating on 1 row).
/// Opt-in from [`gemv_f32`] via `DUBU_F32_SPLITK=1`.
pub fn gemv_f32_splitk(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        dev.has_fixed_plane_dim(32)
            && cols.is_multiple_of(16)
            && w.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
    );
    unsafe {
        gemv_f32_vec4_b1_splitk_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(128),
            w.as_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            (cols / 4) as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1
        && dev.has_fixed_plane_dim(32)
        && rows <= 1024
        && cols >= 2048
        && cols.is_multiple_of(16)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && std::env::var_os("DUBU_F32_SPLITK").is_some()
    {
        gemv_f32_splitk(dev, w, x, out, rows, cols);
        return;
    }
    if batch == 1 && cols.is_multiple_of(16) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let desired_cdim = (dev.profile.plane_dim.max(1) * 2).min(dev.max_units_per_cube);
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
        unsafe {
            gemv_f32_vec4_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                (cols / 4) as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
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

pub fn gemv_f16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_f16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w_packed.as_arg(),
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

pub fn gemv_bf16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_bf16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w_packed.as_arg(),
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

pub fn quantize_f32_to_q8_1(
    dev: &UmaDevice,
    x: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    batch: usize,
    cols: usize,
) {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert!(x.len >= batch * cols && x.len.is_multiple_of(4));
    let total_blocks = batch * (cols / 32);
    debug_assert!(x_qs.len >= total_blocks * 8 && x_scales.len >= total_blocks);
    let cubes = (total_blocks as u32).div_ceil(128).max(1);
    unsafe {
        quantize_f32_to_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(128),
            x.as_vec4_arg(),
            x_qs.as_arg(),
            x_scales.as_arg(),
            total_blocks as u32,
        );
    }
    dev.record_launch();
}

fn gemv_q8_b1_tuning(dev: &UmaDevice, _rows: usize, _cols: usize) -> (u32, u32) {
    static RPP_OV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    static WPG_OV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let rpp_ov = *RPP_OV.get_or_init(|| {
        std::env::var("DUBU_GEMV_RPP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
    });
    let wpg_ov = *WPG_OV.get_or_init(|| {
        std::env::var("DUBU_GEMV_WPG")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
    });
    let plane_dim = dev.profile.plane_dim.max(1);
    let (default_rpp, default_wpg) = if dev.profile.family == dubu_core::TargetFamily::IntelGpu {
        (2, 2)
    } else {
        (1, 1)
    };
    let rpp = rpp_ov.unwrap_or(default_rpp);
    let wpg = wpg_ov.unwrap_or(default_wpg);
    let desired_cdim = (plane_dim * wpg).clamp(plane_dim, 256);
    (rpp, desired_cdim)
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_b1_with_rpp(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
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
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let eff_rpp = if matches!(rpp, 1 | 2 | 4) { rpp } else { 4 };
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, eff_rpp);
    unsafe {
        match eff_rpp {
            1 => gemv_q8_0_q8_1_single_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            2 => gemv_q8_0_q8_1_pair_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            _ => gemv_q8_0_q8_1_quad_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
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

/// Launch multi-token (`batch in 2..=8`) `Q8_0 x Q8_1` `dp4a` GEMV consuming pre-quantized `(x_qs, x_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_small_batch(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    debug_assert!(
        dev.supports_f16
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim.max(32) * 4).clamp(128, 256);
    if batch <= 4 {
        let use_pair = rows >= 64 && rows.is_multiple_of(2);
        let (cube_dim, cubes_x, cubes_y) =
            gemv_grid_rows_per_plane(dev, rows, desired_cdim, if use_pair { 2 } else { 1 });
        unsafe {
            if use_pair {
                gemv_q8_0_q8_1_pair_b2_4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                    batch as u32,
                );
            } else {
                gemv_q8_0_q8_1_small_batch_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                    batch as u32,
                );
            }
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
        unsafe {
            gemv_q8_0_q8_1_b5_8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                batch as u32,
            );
        }
    }
    dev.record_launch();
}

/// Fused `B=1` `hc_down_inject` (`[hc_lr + hc, cols]`) `Q8_0 x Q8_1` GEMV + `SiLU(x/hc)` + `Q8_1` quantize.
/// Blocks `0..hc_lr/32` compute 32 rows of `hc_lo`, apply `silu(v / hc)`, and quantize to `Q8_1`.
/// Block `hc_lr/32` computes the remaining `hc` inject logit rows scaled by `1 / hc`.
/// Grid: `(hc_lr / 32 + 1, 1, 1)`, `CubeDim: 256`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_hc_down_inject_q8_1_b1_kernel(
    w_qs: &[Vector<u32, Const<4>>],
    w_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    lo_out: &mut [f32],
    inj_out: &mut [f32],
    lo_q8_qs: &mut [u32],
    lo_q8_scales: &mut [f32],
    hc_lr: u32,
    inj_dim: u32,
    hc: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lr = hc_lr as usize;
    let inj = inj_dim as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let blocks_per_row = (cols as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let total_rows = lr + inj;
    let is_inj_blk = blk * 32usize >= lr;

    let sub_id = tid / 16usize;
    let b_lane = tid % 16usize;
    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    for pass in 0..2usize {
        let c = pass * 16usize + sub_id;
        let row = blk * 32usize + c;
        if row < total_rows {
            let row_base = row * vec4s_stride;
            let sc_base = row * spr_f16;
            let mut sum_g = 0.0f32;
            let mut b_blk = b_lane;
            while b_blk < blocks_per_row {
                let qb = b_blk * 2usize;
                let p = row_base + qb;
                let q_lo = w_qs[p];
                let q_hi = w_qs[p + 1usize];
                let d_w = f32::cast_from(w_scales[sc_base + b_blk]);
                let xq_lo = x_qs[qb];
                let xq_hi = x_qs[qb + 1usize];
                let xd = x_scales[b_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                sum_g = fma(d_w * xd, f32::cast_from(dot), sum_g);
                b_blk += 16usize;
            }
            sum_g += plane_shuffle_xor(sum_g, 8u32);
            sum_g += plane_shuffle_xor(sum_g, 4u32);
            sum_g += plane_shuffle_xor(sum_g, 2u32);
            sum_g += plane_shuffle_xor(sum_g, 1u32);
            if b_lane == 0usize {
                let v = sum_g * inv_hc;
                if is_inj_blk {
                    inj_out[row - lr] = v;
                } else {
                    sh_cur[c] = v / (1.0f32 + f32::exp(-v));
                }
            }
        }
    }
    sync_cube();

    if !is_inj_blk && write_f32 && !write_q8_1 && tid < 32usize {
        lo_out[blk * 32usize + tid] = sh_cur[tid];
    }
    if !is_inj_blk && write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            lo_out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    lo_q8_scales[blk] = d;
                }
                lo_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Host wrapper for fused `B=1` `hc_up` + sigmoid collapse + optional `Q8_1` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
        dev,
        up_qs,
        up_scales,
        x_qs,
        x_scales,
        xn,
        out_opt,
        out_q8_qs,
        out_q8_scales,
        None,
        hc,
        h,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

/// Host wrapper for fused `B=1` `hc_up` + sigmoid collapse + optional `Q8_1` + pre-FWHT `Q8_1` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
        dev,
        up_qs,
        up_scales,
        x_qs,
        x_scales,
        xn,
        out_opt,
        out_q8_qs,
        out_q8_scales,
        out_fwht_q8.map(|(q, s)| (q, s, None)),
        hc,
        h,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

/// Fused `B=1` `hc_up_collapse` emitting optional `f32`, `Q8_1`, and FWHT + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        h.is_multiple_of(32) && cols.is_multiple_of(32) && dev.profile.plane_dim >= 32,
        "gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1 requires h%32==0, cols%32==0, plane_dim>=32"
    );
    let write_f32 = out_opt.is_some();
    let write_q8_1 = out_q8_qs.is_some() && out_q8_scales.is_some();
    let write_fwht_q8_1 = out_fwht_q8.is_some();
    assert!(
        write_f32 || write_q8_1 || write_fwht_q8_1,
        "gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1 needs at least one output"
    );
    let out = out_opt.unwrap_or(xn);
    let q8_qs = out_q8_qs.unwrap_or(x_qs);
    let q8_sc = out_q8_scales.unwrap_or(x_scales);
    let (fw_qs, fw_sc, fw_sm_opt) = out_fwht_q8.unwrap_or((q8_qs, q8_sc, None));
    let write_fwht_sums = fw_sm_opt.is_some();
    let fw_sm = fw_sm_opt.unwrap_or(fw_qs);
    if cols == 256 {
        unsafe {
            gemv_q8_0_q8_1_hc_up_collapse_256_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((h / 32) as u32, 1, 1),
                CubeDim::new_1d(256),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                xn.as_arg(),
                out.as_arg(),
                q8_qs.as_arg(),
                q8_sc.as_arg(),
                fw_qs.as_arg(),
                fw_sc.as_arg(),
                fw_sm.as_arg(),
                hc as u32,
                h as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                write_f32,
                write_q8_1,
                write_fwht_q8_1,
                write_fwht_sums,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((h / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            xn.as_arg(),
            out.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            fw_qs.as_arg(),
            fw_sc.as_arg(),
            fw_sm.as_arg(),
            hc as u32,
            h as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
            write_fwht_q8_1,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

/// Fused `B=1` `hc_down_inject` (`[hc_lr + hc, cols]`) `Q8_0 x Q8_1` GEMV + `SiLU(x/hc)` + `Q8_1` quantize.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_down_inject_q8_1_b1(
    dev: &UmaDevice,
    w_qs: &GpuBuffer,
    w_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        hc_lr.is_multiple_of(32)
            && inj_dim <= 32
            && cols.is_multiple_of(32)
            && dev.profile.plane_dim >= 32,
        "gemv_q8_0_q8_1_hc_down_inject_q8_1_b1 requires hc_lr%32==0, inj_dim<=32, cols%32==0, plane_dim>=32"
    );
    let write_f32 = lo_out.is_some();
    let write_q8_1 = lo_q8_qs.is_some() && lo_q8_scales.is_some();
    assert!(
        write_f32 || write_q8_1,
        "gemv_q8_0_q8_1_hc_down_inject_q8_1_b1 needs at least one lo output"
    );
    let lo_f32 = lo_out.unwrap_or(inj_out);
    let q8_qs = lo_q8_qs.unwrap_or(x_qs);
    let q8_sc = lo_q8_scales.unwrap_or(x_scales);
    let blocks_lr = hc_lr / 32;
    let grid_x = (blocks_lr + usize::from(inj_dim > 0)) as u32;
    unsafe {
        gemv_q8_0_q8_1_hc_down_inject_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, 1, 1),
            CubeDim::new_1d(256),
            w_qs.as_vec4_arg(),
            w_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            lo_f32.as_arg(),
            inj_out.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            hc as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_b1(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    if (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && dev.supports_f16
        && (cols == 256 || cols == 512)
        && qs.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4)
    {
        let blk_per_row = cols / 32;
        let n_planes = (256u32 / dev.profile.plane_dim) as usize;
        let rows_per_wave = (dev.profile.plane_dim as usize) / blk_per_row;
        let rows_per_wg = n_planes * rows_per_wave;
        let total_wgs = rows.div_ceil(rows_per_wg) as u32;
        let cubes_y = total_wgs.div_ceil(65535).max(1);
        let cubes_x = total_wgs.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_q8_0_q8_1_shortk_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(256),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                blk_per_row,
            );
        }
        dev.record_launch();
        return;
    }

    let (rpp, desired_cdim) = gemv_q8_b1_tuning(dev, rows, cols);
    gemv_q8_0_q8_1_b1_with_rpp(
        dev,
        qs,
        scales,
        x_qs,
        x_scales,
        out,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        rpp,
        desired_cdim,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    debug_assert!(
        dev.supports_f16
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q8_0_q8_1_gate_up_geglu_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_swiglu_oai_b1(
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
    alpha: f32,
    limit: f32,
) {
    debug_assert!(
        dev.supports_f16
            && cols.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim.max(1) * 2).min(dev.max_units_per_cube);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q8_0_soa_gate_up_swiglu_oai_b1_kernel::launch_unchecked(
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
            alpha,
            limit,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        None,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
    );
}

/// Fused Gate + Up + GeGLU + FWHT_32 + `Q8_1_BlockSum` for `Q8_0` Gate/Up feeding v3 `down_proj`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        dev.profile.plane_dim >= 32,
        "fwht geglu blocksum requires plane_dim >= 32"
    );
    gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        Some(out_sums),
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums_opt: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    apply_fwht: bool,
) {
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        out_sums_opt,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        apply_fwht,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums_opt: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    apply_fwht: bool,
    use_swiglu: bool,
) {
    debug_assert!(
        dev.supports_f16
            && rows.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let total_blocks = (rows / 32).max(1) as u32;
    let cubes_y = total_blocks.div_ceil(65535).max(1);
    let cubes_x = total_blocks.div_ceil(cubes_y).min(65535).max(1);
    let write_sums = out_sums_opt.is_some();
    let out_sums = out_sums_opt.unwrap_or(out_qs);
    unsafe {
        if use_swiglu {
            gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                out_sums.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                apply_fwht,
                write_sums,
            );
        } else {
            gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                out_sums.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                apply_fwht,
                write_sums,
            );
        }
    }
    dev.record_launch();
}

/// Fused Gate + Up + SwiGLU `Q8_0 x Q8_1` `dp4a` GEMV for `batch == 1`, writing quantized `Q8_1`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        None,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
        true,
    );
}

/// Fused Gate + Up + SwiGLU + FWHT_32 + `Q8_1_BlockSum` for `Q8_0` Gate/Up feeding v3 `down_proj`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        dev.profile.plane_dim >= 32,
        "fwht swiglu blocksum requires plane_dim >= 32"
    );
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        Some(out_sums),
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
        true,
    );
}

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV for `batch in 2..=8`,
/// writing quantized `Q8_1` intermediates directly into `(out_qs, out_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    debug_assert!(
        dev.supports_f16
            && rows.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let total_blocks = (rows / 32).max(1) as u32;
    let cubes_y = total_blocks.div_ceil(65535).max(1);
    let cubes_x = total_blocks.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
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
fn gemv_q4k_soa_gate_up_act(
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
fn gemv_q5k_soa_row_pair_b1_vec4_kernel(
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
fn gemv_q5k_soa_kernel(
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
fn gemv_q6k_soa_row4_b1_vec4_kernel(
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
fn gemv_q6k_soa_row_pair_b1_vec4_kernel(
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
fn gemv_q6k_soa_kernel(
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

#[cube]
fn q8_0_word_dot_f32(w: u32, xv: Vector<f32, Const<4>>) -> f32 {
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
fn batched_head_gemv_q8_0_f32_b1_kernel(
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
fn batched_head_gemv_q8_0_q8_1_kernel(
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

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_head_gemv_f32_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    n_heads: u32,
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r = (CUBE_POS_X * n_planes + PLANE_POS) as usize;
    let h = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let rph = rows_per_head as usize;
    let cph = cols_per_head as usize;
    let w_off = (h * rph + r) * cph;
    let x_off = (t * nh + h) * cph;

    let mut acc = 0.0f32;
    if r < rph {
        let mut c = lane;
        while c < cph {
            acc = fma(w[w_off + c], x[x_off + c], acc);
            c += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && r < rph {
        out[(t * nh + h) * (out_head_stride as usize) + r] = s;
    }
}

/// Launch batched per-head `F32` projection (`[batch, n_heads, cols] -> [batch, n_heads, out_head_stride]`).
#[allow(clippy::too_many_arguments)]
pub fn batched_head_gemv_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
) {
    if batch == 0 || n_heads == 0 || rows_per_head == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim.max(32);
    let cube_dim = (pdim * 4).clamp(128, 256);
    let n_planes = cube_dim / pdim;
    let cubes_x = (rows_per_head as u32).div_ceil(n_planes).max(1);
    unsafe {
        batched_head_gemv_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, n_heads as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            n_heads as u32,
            rows_per_head as u32,
            cols_per_head as u32,
            out_head_stride as u32,
        );
    }
    dev.record_launch();
}

/// Fused `Q8_1(gate)` + dual `Q8_0SoA` `gain`/`forget` `dp4a` GEMV + `loop_gate_blend` (`batch == 1`, `cols <= 1024`, Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_q8_0_loop_blend_b1_kernel(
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
