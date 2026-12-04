use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_VERIFY_BATCH: usize = 4;

// ============================================================================
// Branchless Bit-Manipulation & Scale Decode Helpers
// ============================================================================

/// Decode lower 16-bit BF16 from `word[15:0]` to `f32` (1 shift + 1 bitcast).
#[cube]
pub fn unpack_bf16_lo(word: u32) -> f32 {
    f32::reinterpret((word & 0xFFFFu32) << 16u32)
}

/// Decode upper 16-bit BF16 from `word[31:16]` to `f32` (1 mask + 1 bitcast).
#[cube]
pub fn unpack_bf16_hi(word: u32) -> f32 {
    f32::reinterpret(word & 0xFFFF_0000u32)
}

/// Decode UE5M3 8-bit unsigned float scale (`bias 17, 0 -> 0.0`) branchlessly.
#[cube]
pub fn unpack_ue5m3(byte: u32) -> f32 {
    let b = byte & 0xFFu32;
    let bits = (((b >> 3u32) + 110u32) << 23u32) | ((b & 7u32) << 20u32);
    select(b == 0u32, 0.0f32, f32::reinterpret(bits))
}

/// IEEE-754 magic-constant `u4 -> f32` conversion (`8388608.0 + nib - 8388608.0`).
#[cube]
pub fn u4_to_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

/// Branchless IEEE-754 bitwise E2M1 FP4 decode (zero SMEM, zero nested selects).
/// For all non-zero `m = nib & 7` (`1..7`), IEEE-754 exponent is `(126 + (m >> 1)) << 23`
/// and mantissa bit 22 is `1` for `m in {3, 5, 7}` (`0` for `m == 1`).
#[cube]
pub fn decode_e2m1_arith(nib: u32) -> f32 {
    let m = nib & 7u32;
    let mant = select(m == 1u32, 0u32, (m & 1u32) << 22u32);
    let bits = ((nib & 8u32) << 28u32) | ((126u32 + (m >> 1u32)) << 23u32) | mant;
    select(m == 0u32, 0.0f32, f32::reinterpret(bits))
}

fn rq_grid(dev: &UmaDevice, row_quads: usize) -> (u32, u32, u32) {
    let cube_dim = dev.cube_dim_1d(256);
    let plane_dim = dev.profile.plane_dim.max(1);
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (row_quads as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

// ============================================================================
// Online GPU Block-32 FWHT (Zero-Barrier Plane-Shuffle + Portable Shared)
// ============================================================================

/// Zero-barrier register-only block-32 FWHT using `plane_shuffle_xor`.
/// Requires `PLANE_DIM >= 32` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
fn fwht_block32_shuffle_kernel(x: &[f32], out: &mut [f32], cols: u32, total_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize / 32usize) + blk_in_cube;
    let _ = cols;

    if blk < (total_blocks as usize) {
        let idx = blk * 32usize + (lane32 as usize);
        let mut v = x[idx];

        let p1 = plane_shuffle_xor(v, 1u32);
        v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
        let p2 = plane_shuffle_xor(v, 2u32);
        v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
        let p4 = plane_shuffle_xor(v, 4u32);
        v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
        let p8 = plane_shuffle_xor(v, 8u32);
        v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
        let p16 = plane_shuffle_xor(v, 16u32);
        v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);

        out[idx] = v * 0.176_776_7_f32;
    }
}

/// Shared-memory block-32 FWHT (256 threads = 8 blocks/cube).
#[cube(launch_unchecked)]
fn fwht_block32_shared_kernel(x: &[f32], out: &mut [f32], total_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = tid % 32usize;
    let blk = (CUBE_POS_X as usize) * 8usize + blk_in_cube;

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    if blk < (total_blocks as usize) {
        sh[tid] = x[blk * 32usize + lane32];
    }
    sync_cube();

    let base = blk_in_cube * 32usize;
    // Stage 1 (stride 1)
    let p1 = lane32 ^ 1usize;
    let v1 = select(
        (lane32 & 1usize) != 0usize,
        sh[base + p1] - sh[tid],
        sh[tid] + sh[base + p1],
    );
    sync_cube();
    sh[tid] = v1;
    sync_cube();

    // Stage 2 (stride 2)
    let p2 = lane32 ^ 2usize;
    let v2 = select(
        (lane32 & 2usize) != 0usize,
        sh[base + p2] - sh[tid],
        sh[tid] + sh[base + p2],
    );
    sync_cube();
    sh[tid] = v2;
    sync_cube();

    // Stage 3 (stride 4)
    let p4 = lane32 ^ 4usize;
    let v4 = select(
        (lane32 & 4usize) != 0usize,
        sh[base + p4] - sh[tid],
        sh[tid] + sh[base + p4],
    );
    sync_cube();
    sh[tid] = v4;
    sync_cube();

    // Stage 4 (stride 8)
    let p8 = lane32 ^ 8usize;
    let v8 = select(
        (lane32 & 8usize) != 0usize,
        sh[base + p8] - sh[tid],
        sh[tid] + sh[base + p8],
    );
    sync_cube();
    sh[tid] = v8;
    sync_cube();

    // Stage 5 (stride 16)
    let p16 = lane32 ^ 16usize;
    let v16 = select(
        (lane32 & 16usize) != 0usize,
        sh[base + p16] - sh[tid],
        sh[tid] + sh[base + p16],
    );
    if blk < (total_blocks as usize) {
        out[blk * 32usize + lane32] = v16 * 0.176_776_7_f32;
    }
}

pub fn fwht_block32_shuffle(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    let total_blocks = (n_elems / 32) as u32;
    let cube_dim = 256u32;
    let cubes_x = total_blocks.div_ceil(8).max(1);
    unsafe {
        fwht_block32_shuffle_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            out.as_arg(),
            n_elems as u32,
            total_blocks,
        );
    }
    dev.record_launch();
}

pub fn fwht_block32_shared(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    let total_blocks = (n_elems / 32) as u32;
    let cubes_x = total_blocks.div_ceil(8).max(1);
    unsafe {
        fwht_block32_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            out.as_arg(),
            total_blocks,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 1: UQ4_BF Row-Quad GEMV (Scalar u32 + Magic-Constant + Factored Dot)
//         AND Vec4 128-Bit Load Variant
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uq4_bf_rowquad_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let words_per_row = blocks_per_row * 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let rq_q0 = row0 * words_per_row;
        let rq_q1 = (row0 + 1usize) * words_per_row;
        let rq_q2 = (row0 + 2usize) * words_per_row;
        let rq_q3 = (row0 + 3usize) * words_per_row;

        let rs0 = row0 * blocks_per_row;
        let rs1 = (row0 + 1usize) * blocks_per_row;
        let rs2 = (row0 + 2usize) * blocks_per_row;
        let rs3 = (row0 + 3usize) * blocks_per_row;

        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 8usize;
            let local_w = w_idx % 8usize;
            let k_base = b_idx * 64usize + local_w * 4usize;

            let x0 = x[k_base];
            let x1 = x[k_base + 1usize];
            let x2 = x[k_base + 2usize];
            let x3 = x[k_base + 3usize];
            let x4 = x[k_base + 32usize];
            let x5 = x[k_base + 33usize];
            let x6 = x[k_base + 34usize];
            let x7 = x[k_base + 35usize];
            let sum_x = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

            let sm0 = scales_mins[rs0 + b_idx];
            let sm1 = scales_mins[rs1 + b_idx];
            let sm2 = scales_mins[rs2 + b_idx];
            let sm3 = scales_mins[rs3 + b_idx];

            let q0 = qs[rq_q0 + w_idx];
            let q1 = qs[rq_q1 + w_idx];
            let q2 = qs[rq_q2 + w_idx];
            let q3 = qs[rq_q3 + w_idx];

            // Factored dot product with IEEE-754 magic u4->f32 conversion:
            // acc += scale * sum(q_i * x_i) - neg_min * sum(x_i)
            let dq0 = u4_to_f32_magic(q0 & 0x0Fu32) * x0
                + u4_to_f32_magic((q0 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q0 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q0 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q0 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q0 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q0 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q0 >> 28u32) * x7;
            acc0 += unpack_bf16_lo(sm0) * dq0 - unpack_bf16_hi(sm0) * sum_x;

            let dq1 = u4_to_f32_magic(q1 & 0x0Fu32) * x0
                + u4_to_f32_magic((q1 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q1 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q1 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q1 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q1 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q1 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q1 >> 28u32) * x7;
            acc1 += unpack_bf16_lo(sm1) * dq1 - unpack_bf16_hi(sm1) * sum_x;

            let dq2 = u4_to_f32_magic(q2 & 0x0Fu32) * x0
                + u4_to_f32_magic((q2 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q2 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q2 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q2 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q2 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q2 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q2 >> 28u32) * x7;
            acc2 += unpack_bf16_lo(sm2) * dq2 - unpack_bf16_hi(sm2) * sum_x;

            let dq3 = u4_to_f32_magic(q3 & 0x0Fu32) * x0
                + u4_to_f32_magic((q3 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q3 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q3 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q3 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q3 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q3 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q3 >> 28u32) * x7;
            acc3 += unpack_bf16_lo(sm3) * dq3 - unpack_bf16_hi(sm3) * sum_x;

            w_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = s0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// 128-bit `Vector<u32, Const<4>>` load variant of `UQ4_BF` Row-Quad GEMV.
#[cube(launch_unchecked)]
fn gemv_uq4_bf_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let vecs_per_row = blocks_per_row * 2usize; // 2 vec4s per 64-weight block

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let rq_v0 = row0 * vecs_per_row;
        let rq_v1 = (row0 + 1usize) * vecs_per_row;
        let rq_v2 = (row0 + 2usize) * vecs_per_row;
        let rq_v3 = (row0 + 3usize) * vecs_per_row;

        let rs0 = row0 * blocks_per_row;
        let rs1 = (row0 + 1usize) * blocks_per_row;
        let rs2 = (row0 + 2usize) * blocks_per_row;
        let rs3 = (row0 + 3usize) * blocks_per_row;

        let mut v_idx = lane;
        while v_idx < vecs_per_row {
            let b_idx = v_idx / 2usize;
            let half_blk = v_idx % 2usize;

            let qv0 = qs[rq_v0 + v_idx];
            let qv1 = qs[rq_v1 + v_idx];
            let qv2 = qs[rq_v2 + v_idx];
            let qv3 = qs[rq_v3 + v_idx];

            let sm0 = scales_mins[rs0 + b_idx];
            let sm1 = scales_mins[rs1 + b_idx];
            let sm2 = scales_mins[rs2 + b_idx];
            let sm3 = scales_mins[rs3 + b_idx];

            let mut dq0 = 0.0f32;
            let mut dq1 = 0.0f32;
            let mut dq2 = 0.0f32;
            let mut dq3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let k_base = b_idx * 64usize + (half_blk * 4usize + wi) * 4usize;
                let x0 = x[k_base];
                let x1 = x[k_base + 1usize];
                let x2 = x[k_base + 2usize];
                let x3 = x[k_base + 3usize];
                let x4 = x[k_base + 32usize];
                let x5 = x[k_base + 33usize];
                let x6 = x[k_base + 34usize];
                let x7 = x[k_base + 35usize];
                sum_x += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

                let w0 = qv0.extract(wi);
                let w1 = qv1.extract(wi);
                let w2 = qv2.extract(wi);
                let w3 = qv3.extract(wi);

                dq0 += u4_to_f32_magic(w0 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w0 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w0 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w0 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w0 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w0 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w0 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w0 >> 28u32) * x7;

                dq1 += u4_to_f32_magic(w1 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w1 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w1 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w1 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w1 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w1 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w1 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w1 >> 28u32) * x7;

                dq2 += u4_to_f32_magic(w2 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w2 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w2 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w2 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w2 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w2 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w2 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w2 >> 28u32) * x7;

                dq3 += u4_to_f32_magic(w3 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w3 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w3 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w3 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w3 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w3 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w3 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w3 >> 28u32) * x7;
            }

            acc0 += unpack_bf16_lo(sm0) * dq0 - unpack_bf16_hi(sm0) * sum_x;
            acc1 += unpack_bf16_lo(sm1) * dq1 - unpack_bf16_hi(sm1) * sum_x;
            acc2 += unpack_bf16_lo(sm2) * dq2 - unpack_bf16_hi(sm2) * sum_x;
            acc3 += unpack_bf16_lo(sm3) * dq3 - unpack_bf16_hi(sm3) * sum_x;

            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = s0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

pub fn gemv_uq4_bf_rowquad(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uq4_bf_rowquad_kernel::launch_unchecked(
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
        );
    }
    dev.record_launch();
}

pub fn gemv_uq4_bf_vec4(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uq4_bf_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 2: UMx4H Row-Quad GEMV (128-bit Vector4 Loads + 1 Scale Load for 4 Rows)
//         Variant A: SMEM E2M1 LUT | Variant B: Branchless Register Arithmetic
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_umx4_h_rowquad_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_arith: bool,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[f32]>::new_slice(16usize);
    if !use_arith {
        if tid < 16usize {
            let v = decode_e2m1_arith(tid as u32);
            sh_lut[tid] = v;
        }
        sync_cube();
    }

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row;
        let r1_off = (row0 + 1usize) * blocks_per_row;
        let r2_off = (row0 + 2usize) * blocks_per_row;
        let r3_off = (row0 + 3usize) * blocks_per_row;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let qv0 = qs[r0_off + b_idx];
            let qv1 = qs[r1_off + b_idx];
            let qv2 = qs[r2_off + b_idx];
            let qv3 = qs[r3_off + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let w0 = qv0.extract(wi);
                let w1 = qv1.extract(wi);
                let w2 = qv2.extract(wi);
                let w3 = qv3.extract(wi);
                let k_base = b_idx * 32usize + wi * 4usize;

                #[unroll]
                for bi in 0..4usize {
                    let xl = x_rot[k_base + bi];
                    let xh = x_rot[k_base + bi + 16usize];
                    let sh = (bi * 8usize) as u32;

                    let n0l = (w0 >> sh) & 0x0Fu32;
                    let n0h = (w0 >> (sh + 4u32)) & 0x0Fu32;
                    let n1l = (w1 >> sh) & 0x0Fu32;
                    let n1h = (w1 >> (sh + 4u32)) & 0x0Fu32;
                    let n2l = (w2 >> sh) & 0x0Fu32;
                    let n2h = (w2 >> (sh + 4u32)) & 0x0Fu32;
                    let n3l = (w3 >> sh) & 0x0Fu32;
                    let n3h = (w3 >> (sh + 4u32)) & 0x0Fu32;

                    if use_arith {
                        d0 += decode_e2m1_arith(n0l) * xl + decode_e2m1_arith(n0h) * xh;
                        d1 += decode_e2m1_arith(n1l) * xl + decode_e2m1_arith(n1h) * xh;
                        d2 += decode_e2m1_arith(n2l) * xl + decode_e2m1_arith(n2h) * xh;
                        d3 += decode_e2m1_arith(n3l) * xl + decode_e2m1_arith(n3h) * xh;
                    } else {
                        d0 += sh_lut[n0l as usize] * xl + sh_lut[n0h as usize] * xh;
                        d1 += sh_lut[n1l as usize] * xl + sh_lut[n1h as usize] * xh;
                        d2 += sh_lut[n2l as usize] * xl + sh_lut[n2h as usize] * xh;
                        d3 += sh_lut[n3l as usize] * xl + sh_lut[n3h as usize] * xh;
                    }
                }
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_umx4_h_rowquad(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    use_arith: bool,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_umx4_h_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            use_arith,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 3A: U3_BP Row-Quad GEMV (3.25 bpw, Gaussian Lloyd-Max Bit-Planes)
// ============================================================================

#[cube]
fn decode_u3bp_weight(bp_s: u32, bp_lo: u32, bp_hi: u32, bit: u32) -> f32 {
    let lo = (bp_lo >> bit) & 1u32;
    let hi = (bp_hi >> bit) & 1u32;
    let mag = select(
        hi == 0u32,
        select(lo == 0u32, 0.2451f32, 0.7560f32),
        select(lo == 0u32, 1.3440f32, 2.1519f32),
    );
    select(((bp_s >> bit) & 1u32) != 0u32, -mag, mag)
}

#[cube(launch_unchecked)]
fn gemv_u3_bp_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let bs0 = bitplanes[r0_off + bp_off];
            let bl0 = bitplanes[r0_off + bp_off + 1usize];
            let bh0 = bitplanes[r0_off + bp_off + 2usize];

            let bs1 = bitplanes[r1_off + bp_off];
            let bl1 = bitplanes[r1_off + bp_off + 1usize];
            let bh1 = bitplanes[r1_off + bp_off + 2usize];

            let bs2 = bitplanes[r2_off + bp_off];
            let bl2 = bitplanes[r2_off + bp_off + 1usize];
            let bh2 = bitplanes[r2_off + bp_off + 2usize];

            let bs3 = bitplanes[r3_off + bp_off];
            let bl3 = bitplanes[r3_off + bp_off + 1usize];
            let bh3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..32usize {
                let xv = x[k_base + i];
                let bit = i as u32;
                d0 += decode_u3bp_weight(bs0, bl0, bh0, bit) * xv;
                d1 += decode_u3bp_weight(bs1, bl1, bh1, bit) * xv;
                d2 += decode_u3bp_weight(bs2, bl2, bh2, bit) * xv;
                d3 += decode_u3bp_weight(bs3, bl3, bh3, bit) * xv;
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

pub fn gemv_u3_bp_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_bp_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 3B: U3_TMAC Row-Quad GEMV (Activation-Precomputed Bit-Plane LUT!)
// ============================================================================

/// Lookup signed 4-element dot product `sum_{k=0..4} s_k * x_k` from the 8 half-sums `l[0..8]`
/// where `l[m] = x0 + s1*x1 + s2*x2 + s3*x3` (`s_j = -1` if bit `(j-1)` of `m` is 0, `+1` if 1).
#[cube]
fn tmac_lookup4(l: &Array<f32>, nib: u32) -> f32 {
    let bit0 = nib & 1u32;
    let idx = select(
        bit0 != 0u32,
        (nib >> 1u32) & 7u32,
        ((nib ^ 15u32) >> 1u32) & 7u32,
    );
    let val = l[idx as usize];
    select(bit0 != 0u32, val, -val)
}

#[cube(launch_unchecked)]
fn gemv_u3_tmac_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;
        let mut l = Array::<f32>::new(8usize);

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let b2_0 = bitplanes[r0_off + bp_off];
            let b1_0 = bitplanes[r0_off + bp_off + 1usize];
            let b0_0 = bitplanes[r0_off + bp_off + 2usize];

            let b2_1 = bitplanes[r1_off + bp_off];
            let b1_1 = bitplanes[r1_off + bp_off + 1usize];
            let b0_1 = bitplanes[r1_off + bp_off + 2usize];

            let b2_2 = bitplanes[r2_off + bp_off];
            let b1_2 = bitplanes[r2_off + bp_off + 1usize];
            let b0_2 = bitplanes[r2_off + bp_off + 2usize];

            let b2_3 = bitplanes[r3_off + bp_off];
            let b1_3 = bitplanes[r3_off + bp_off + 1usize];
            let b0_3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0_p2 = 0.0f32;
            let mut d0_p1 = 0.0f32;
            let mut d0_p0 = 0.0f32;
            let mut d1_p2 = 0.0f32;
            let mut d1_p1 = 0.0f32;
            let mut d1_p0 = 0.0f32;
            let mut d2_p2 = 0.0f32;
            let mut d2_p1 = 0.0f32;
            let mut d2_p0 = 0.0f32;
            let mut d3_p2 = 0.0f32;
            let mut d3_p1 = 0.0f32;
            let mut d3_p0 = 0.0f32;

            for g in 0..8usize {
                let k0 = b_idx * 32usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];

                // Precompute 8 half-sums ONCE for all 4 rows x 3 bit-planes = 12 lookups!
                let x0_m1 = x0 - x1;
                let x0_p1 = x0 + x1;
                let x2_m3 = -x2 - x3;
                let x2_p3 = x2 - x3;
                l[0] = x0_m1 + x2_m3;
                l[1] = x0_p1 + x2_m3;
                l[2] = x0_m1 + x2_p3;
                l[3] = x0_p1 + x2_p3;
                l[4] = x0_m1 - x2_p3;
                l[5] = x0_p1 - x2_p3;
                l[6] = x0_m1 - x2_m3;
                l[7] = x0_p1 - x2_m3;

                let sh = (g * 4usize) as u32;
                d0_p2 += tmac_lookup4(&l, (b2_0 >> sh) & 0xFu32);
                d0_p1 += tmac_lookup4(&l, (b1_0 >> sh) & 0xFu32);
                d0_p0 += tmac_lookup4(&l, (b0_0 >> sh) & 0xFu32);

                d1_p2 += tmac_lookup4(&l, (b2_1 >> sh) & 0xFu32);
                d1_p1 += tmac_lookup4(&l, (b1_1 >> sh) & 0xFu32);
                d1_p0 += tmac_lookup4(&l, (b0_1 >> sh) & 0xFu32);

                d2_p2 += tmac_lookup4(&l, (b2_2 >> sh) & 0xFu32);
                d2_p1 += tmac_lookup4(&l, (b1_2 >> sh) & 0xFu32);
                d2_p0 += tmac_lookup4(&l, (b0_2 >> sh) & 0xFu32);

                d3_p2 += tmac_lookup4(&l, (b2_3 >> sh) & 0xFu32);
                d3_p1 += tmac_lookup4(&l, (b1_3 >> sh) & 0xFu32);
                d3_p0 += tmac_lookup4(&l, (b0_3 >> sh) & 0xFu32);
            }

            acc0 += s0 * (2.0f32 * d0_p2 + d0_p1 + 0.5f32 * d0_p0);
            acc1 += s1 * (2.0f32 * d1_p2 + d1_p1 + 0.5f32 * d1_p0);
            acc2 += s2 * (2.0f32 * d2_p2 + d2_p1 + 0.5f32 * d2_p0);
            acc3 += s3 * (2.0f32 * d3_p2 + d3_p1 + 0.5f32 * d3_p0);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

pub fn gemv_u3_tmac_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_tmac_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 4: U4D_LAT Row-Quad GEMV (4D Spherical/D4 Vector Quantization, 2.25 bpw)
// ============================================================================

#[cube]
fn decode_4d_dot(sh_cb: &Shared<[f32]>, byte: u32, x0: f32, x1: f32, x2: f32, x3: f32) -> f32 {
    let c_base = ((byte & 0x0Fu32) * 4u32) as usize;
    let signs = byte >> 4u32;
    let w0 = select((signs & 1u32) != 0u32, -sh_cb[c_base], sh_cb[c_base]);
    let w1 = select(
        (signs & 2u32) != 0u32,
        -sh_cb[c_base + 1usize],
        sh_cb[c_base + 1usize],
    );
    let w2 = select(
        (signs & 4u32) != 0u32,
        -sh_cb[c_base + 2usize],
        sh_cb[c_base + 2usize],
    );
    let w3 = select(
        (signs & 8u32) != 0u32,
        -sh_cb[c_base + 3usize],
        sh_cb[c_base + 3usize],
    );
    w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
}

#[cube(launch_unchecked)]
fn gemv_u4d_lat_rowquad_kernel(
    codes: &[u32],
    scales: &[u32],
    codebook: &[f32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_cb = Shared::<[f32]>::new_slice(64usize);
    if tid < 64usize {
        sh_cb[tid] = codebook[tid];
    }
    sync_cube();

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 2usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 2usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 2usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let c_off = b_idx * 2usize;
            let c0_a = codes[r0_off + c_off];
            let c0_b = codes[r0_off + c_off + 1usize];
            let c1_a = codes[r1_off + c_off];
            let c1_b = codes[r1_off + c_off + 1usize];
            let c2_a = codes[r2_off + c_off];
            let c2_b = codes[r2_off + c_off + 1usize];
            let c3_a = codes[r3_off + c_off];
            let c3_b = codes[r3_off + c_off + 1usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for g in 0..4usize {
                let k0 = b_idx * 32usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];
                let sh = (g * 8usize) as u32;
                d0 += decode_4d_dot(&sh_cb, (c0_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d1 += decode_4d_dot(&sh_cb, (c1_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d2 += decode_4d_dot(&sh_cb, (c2_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d3 += decode_4d_dot(&sh_cb, (c3_a >> sh) & 0xFFu32, x0, x1, x2, x3);
            }
            #[unroll]
            for g in 0..4usize {
                let k0 = b_idx * 32usize + 16usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];
                let sh = (g * 8usize) as u32;
                d0 += decode_4d_dot(&sh_cb, (c0_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d1 += decode_4d_dot(&sh_cb, (c1_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d2 += decode_4d_dot(&sh_cb, (c2_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d3 += decode_4d_dot(&sh_cb, (c3_b >> sh) & 0xFFu32, x0, x1, x2, x3);
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u4d_lat_rowquad(
    dev: &UmaDevice,
    codes: &GpuBuffer,
    scales: &GpuBuffer,
    codebook: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u4d_lat_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            codes.as_arg(),
            scales.as_arg(),
            codebook.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 5: U_PROG24 Draft (2.25 bpw, B=1) & Verify (4.25 bpw, B=1..4)
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uprog24_draft_kernel(
    plane_hi: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 2usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 2usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 2usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let off = b_idx * 2usize;
            let h0a = plane_hi[r0_off + off];
            let h0b = plane_hi[r0_off + off + 1usize];
            let h1a = plane_hi[r1_off + off];
            let h1b = plane_hi[r1_off + off + 1usize];
            let h2a = plane_hi[r2_off + off];
            let h2b = plane_hi[r2_off + off + 1usize];
            let h3a = plane_hi[r3_off + off];
            let h3b = plane_hi[r3_off + off + 1usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..16usize {
                let xl = x_rot[k_base + i];
                let xh = x_rot[k_base + i + 16usize];
                sum_x += xl + xh;
                let sh = (i * 2usize) as u32;
                d0 += f32::cast_from((h0a >> sh) & 3u32) * xl
                    + f32::cast_from((h0b >> sh) & 3u32) * xh;
                d1 += f32::cast_from((h1a >> sh) & 3u32) * xl
                    + f32::cast_from((h1b >> sh) & 3u32) * xh;
                d2 += f32::cast_from((h2a >> sh) & 3u32) * xl
                    + f32::cast_from((h2b >> sh) & 3u32) * xh;
                d3 += f32::cast_from((h3a >> sh) & 3u32) * xl
                    + f32::cast_from((h3b >> sh) & 3u32) * xh;
            }

            // (4*h - 6) * x = 4*d - 6*sum_x
            acc0 += s0 * (4.0f32 * d0 - 6.0f32 * sum_x);
            acc1 += s1 * (4.0f32 * d1 - 6.0f32 * sum_x);
            acc2 += s2 * (4.0f32 * d2 - 6.0f32 * sum_x);
            acc3 += s3 * (4.0f32 * d3 - 6.0f32 * sum_x);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

/// Register-light Row-Pair `U_PROG24` Verify kernel (`batch = 1..4`):
/// Processes 2 rows per plane and decodes `lo`/`hi` 16-element halves sequentially
/// to prevent register spilling across `batch = 4` accumulators.
#[cube(launch_unchecked)]
fn gemv_uprog24_verify_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let batch_u = batch as usize;

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = row1 * blocks_per_row * 2usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let rq = row0 / 4usize;
            let r_in_q = row0 % 4usize; // 0 or 2 (since row0 is even)
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));

            let off = b_idx * 2usize;
            let mut d0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut sum_x = Array::<f32>::new(MAX_VERIFY_BATCH);

            // Half 0 (elements 0..16)
            {
                let h0 = plane_hi[r0_off + off];
                let l0 = plane_lo[r0_off + off];
                let h1 = plane_hi[r1_off + off];
                let l1 = plane_lo[r1_off + off];
                let k_base = b_idx * 32usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    #[unroll]
                    for b in 0..batch_u {
                        let xv = x_rot[b * cols_u + k_base + i];
                        sum_x[b] = sum_x[b] + xv;
                        d0[b] = d0[b] + q0 * xv;
                        d1[b] = d1[b] + q1 * xv;
                    }
                }
            }

            // Half 1 (elements 16..32)
            {
                let h0 = plane_hi[r0_off + off + 1usize];
                let l0 = plane_lo[r0_off + off + 1usize];
                let h1 = plane_hi[r1_off + off + 1usize];
                let l1 = plane_lo[r1_off + off + 1usize];
                let k_base = b_idx * 32usize + 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    #[unroll]
                    for b in 0..batch_u {
                        let xv = x_rot[b * cols_u + k_base + i];
                        sum_x[b] = sum_x[b] + xv;
                        d0[b] = d0[b] + q0 * xv;
                        d1[b] = d1[b] + q1 * xv;
                    }
                }
            }

            #[unroll]
            for b in 0..batch_u {
                acc0[b] = acc0[b] + s0 * (d0[b] - 7.5f32 * sum_x[b]);
                acc1[b] = acc1[b] + s1 * (d1[b] - 7.5f32 * sum_x[b]);
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let r0 = plane_sum(acc0[b]);
        let r1 = plane_sum(acc1[b]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = b * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r0;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r1;
            }
        }
    }
}

pub fn gemv_uprog24_draft(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uprog24_draft_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_VERIFY_BATCH).contains(&batch));
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
    unsafe {
        gemv_uprog24_verify_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 6: U_TQ16 (1.80 bpw) & U_DTQ34 (3.60 bpw) Base-3 Ternary
//         A/B: SMEM 256-entry LUT vs Reciprocal Multiply-Shift (u*171)>>9
// ============================================================================

#[cube]
fn trit_dot_5_lut(packed_trits: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
    let t0 = packed_trits & 3u32;
    let t1 = (packed_trits >> 2u32) & 3u32;
    let t2 = (packed_trits >> 4u32) & 3u32;
    let t3 = (packed_trits >> 6u32) & 3u32;
    let t4 = (packed_trits >> 8u32) & 3u32;
    let v0 = select(t0 == 1u32, 0.0f32, select(t0 == 2u32, x0, -x0));
    let v1 = select(t1 == 1u32, 0.0f32, select(t1 == 2u32, x1, -x1));
    let v2 = select(t2 == 1u32, 0.0f32, select(t2 == 2u32, x2, -x2));
    let v3 = select(t3 == 1u32, 0.0f32, select(t3 == 2u32, x3, -x3));
    let v4 = select(t4 == 1u32, 0.0f32, select(t4 == 2u32, x4, -x4));
    v0 + v1 + v2 + v3 + v4
}

#[cube]
fn trit_dot_5_mulshift(byte: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
    let u0 = select(byte < 243u32, byte, 121u32);
    let q0 = (u0 * 171u32) >> 9u32;
    let t0 = u0 - 3u32 * q0;
    let q1 = (q0 * 171u32) >> 9u32;
    let t1 = q0 - 3u32 * q1;
    let q2 = (q1 * 171u32) >> 9u32;
    let t2 = q1 - 3u32 * q2;
    let q3 = (q2 * 171u32) >> 9u32;
    let t3 = q2 - 3u32 * q3;
    let t4 = q3;

    let v0 = select(t0 == 1u32, 0.0f32, select(t0 == 2u32, x0, -x0));
    let v1 = select(t1 == 1u32, 0.0f32, select(t1 == 2u32, x1, -x1));
    let v2 = select(t2 == 1u32, 0.0f32, select(t2 == 2u32, x2, -x2));
    let v3 = select(t3 == 1u32, 0.0f32, select(t3 == 2u32, x3, -x3));
    let v4 = select(t4 == 1u32, 0.0f32, select(t4 == 2u32, x4, -x4));
    v0 + v1 + v2 + v3 + v4
}

#[cube(launch_unchecked)]
fn gemv_utq16_rowquad_kernel(
    trits: &[u32],
    scales: &[u32],
    lut256: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    cubes_x: u32,
    #[comptime] use_mulshift: bool,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[u32]>::new_slice(256usize);
    if !use_mulshift {
        if tid < 256usize {
            sh_lut[tid] = lut256[tid];
        }
        sync_cube();
    }

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = blocks_per_row as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * bpr * 2usize;
        let r1_off = (row0 + 1usize) * bpr * 2usize;
        let r2_off = (row0 + 2usize) * bpr * 2usize;
        let r3_off = (row0 + 3usize) * bpr * 2usize;
        let sc_off = rq * bpr;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let off = b_idx * 2usize;
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for w in 0..2usize {
                let w0 = trits[r0_off + off + w];
                let w1 = trits[r1_off + off + w];
                let w2 = trits[r2_off + off + w];
                let w3 = trits[r3_off + off + w];

                #[unroll]
                for bi in 0..4usize {
                    let k_base = b_idx * 40usize + (w * 4usize + bi) * 5usize;
                    let x0 = select(k_base < cols_u, x[k_base.min(cols_u - 1usize)], 0.0f32);
                    let x1 = select(
                        k_base + 1usize < cols_u,
                        x[(k_base + 1usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x2 = select(
                        k_base + 2usize < cols_u,
                        x[(k_base + 2usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x3 = select(
                        k_base + 3usize < cols_u,
                        x[(k_base + 3usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x4 = select(
                        k_base + 4usize < cols_u,
                        x[(k_base + 4usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let sh = (bi * 8usize) as u32;
                    let b0 = (w0 >> sh) & 0xFFu32;
                    let b1 = (w1 >> sh) & 0xFFu32;
                    let b2 = (w2 >> sh) & 0xFFu32;
                    let b3 = (w3 >> sh) & 0xFFu32;

                    if use_mulshift {
                        d0 += trit_dot_5_mulshift(b0, x0, x1, x2, x3, x4);
                        d1 += trit_dot_5_mulshift(b1, x0, x1, x2, x3, x4);
                        d2 += trit_dot_5_mulshift(b2, x0, x1, x2, x3, x4);
                        d3 += trit_dot_5_mulshift(b3, x0, x1, x2, x3, x4);
                    } else {
                        d0 += trit_dot_5_lut(sh_lut[b0 as usize], x0, x1, x2, x3, x4);
                        d1 += trit_dot_5_lut(sh_lut[b1 as usize], x0, x1, x2, x3, x4);
                        d2 += trit_dot_5_lut(sh_lut[b2 as usize], x0, x1, x2, x3, x4);
                        d3 += trit_dot_5_lut(sh_lut[b3 as usize], x0, x1, x2, x3, x4);
                    }
                }
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemv_udtq34_rowquad_kernel(
    trits1: &[u32],
    trits2: &[u32],
    scales1: &[u32],
    scales2: &[u32],
    lut256: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    cubes_x: u32,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[u32]>::new_slice(256usize);
    if tid < 256usize {
        sh_lut[tid] = lut256[tid];
    }
    sync_cube();

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = blocks_per_row as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * bpr * 2usize;
        let r1_off = (row0 + 1usize) * bpr * 2usize;
        let r2_off = (row0 + 2usize) * bpr * 2usize;
        let r3_off = (row0 + 3usize) * bpr * 2usize;
        let sc_off = rq * bpr;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp1 = scales1[sc_off + b_idx];
            let sp2 = scales2[sc_off + b_idx];
            let a0 = unpack_ue5m3(sp1);
            let a1 = unpack_ue5m3(sp1 >> 8u32);
            let a2 = unpack_ue5m3(sp1 >> 16u32);
            let a3 = unpack_ue5m3(sp1 >> 24u32);
            let b0_s = unpack_ue5m3(sp2);
            let b1_s = unpack_ue5m3(sp2 >> 8u32);
            let b2_s = unpack_ue5m3(sp2 >> 16u32);
            let b3_s = unpack_ue5m3(sp2 >> 24u32);

            let off = b_idx * 2usize;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;
            let mut d1_2 = 0.0f32;
            let mut d1_3 = 0.0f32;
            let mut d2_0 = 0.0f32;
            let mut d2_1 = 0.0f32;
            let mut d2_2 = 0.0f32;
            let mut d2_3 = 0.0f32;

            #[unroll]
            for w in 0..2usize {
                let w1_0 = trits1[r0_off + off + w];
                let w1_1 = trits1[r1_off + off + w];
                let w1_2 = trits1[r2_off + off + w];
                let w1_3 = trits1[r3_off + off + w];

                let w2_0 = trits2[r0_off + off + w];
                let w2_1 = trits2[r1_off + off + w];
                let w2_2 = trits2[r2_off + off + w];
                let w2_3 = trits2[r3_off + off + w];

                #[unroll]
                for bi in 0..4usize {
                    let k_base = b_idx * 40usize + (w * 4usize + bi) * 5usize;
                    let x0 = select(k_base < cols_u, x[k_base.min(cols_u - 1usize)], 0.0f32);
                    let x1 = select(
                        k_base + 1usize < cols_u,
                        x[(k_base + 1usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x2 = select(
                        k_base + 2usize < cols_u,
                        x[(k_base + 2usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x3 = select(
                        k_base + 3usize < cols_u,
                        x[(k_base + 3usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x4 = select(
                        k_base + 4usize < cols_u,
                        x[(k_base + 4usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let sh = (bi * 8usize) as u32;

                    d1_0 += trit_dot_5_lut(
                        sh_lut[((w1_0 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_1 += trit_dot_5_lut(
                        sh_lut[((w1_1 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_2 += trit_dot_5_lut(
                        sh_lut[((w1_2 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_3 += trit_dot_5_lut(
                        sh_lut[((w1_3 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );

                    d2_0 += trit_dot_5_lut(
                        sh_lut[((w2_0 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_1 += trit_dot_5_lut(
                        sh_lut[((w2_1 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_2 += trit_dot_5_lut(
                        sh_lut[((w2_2 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_3 += trit_dot_5_lut(
                        sh_lut[((w2_3 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                }
            }

            acc0 += a0 * d1_0 + b0_s * d2_0;
            acc1 += a1 * d1_1 + b1_s * d2_1;
            acc2 += a2 * d1_2 + b2_s * d2_2;
            acc3 += a3 * d1_3 + b3_s * d2_3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_utq16_rowquad(
    dev: &UmaDevice,
    trits: &GpuBuffer,
    scales: &GpuBuffer,
    lut256: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    use_mulshift: bool,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_utq16_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            trits.as_arg(),
            scales.as_arg(),
            lut256.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            blocks_per_row as u32,
            cubes_x,
            use_mulshift,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_udtq34_rowquad(
    dev: &UmaDevice,
    trits1: &GpuBuffer,
    trits2: &GpuBuffer,
    scales1: &GpuBuffer,
    scales2: &GpuBuffer,
    lut256: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_udtq34_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            trits1.as_arg(),
            trits2.as_arg(),
            scales1.as_arg(),
            scales2.as_arg(),
            lut256.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            blocks_per_row as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 7: U_SPQ3 Row-Quad GEMV (3-Bit Dense + 1-Outlier-Per-Lane BF16 Rescue)
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uspq3_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    outliers: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let bs0 = bitplanes[r0_off + bp_off];
            let bl0 = bitplanes[r0_off + bp_off + 1usize];
            let bh0 = bitplanes[r0_off + bp_off + 2usize];

            let bs1 = bitplanes[r1_off + bp_off];
            let bl1 = bitplanes[r1_off + bp_off + 1usize];
            let bh1 = bitplanes[r1_off + bp_off + 2usize];

            let bs2 = bitplanes[r2_off + bp_off];
            let bl2 = bitplanes[r2_off + bp_off + 1usize];
            let bh2 = bitplanes[r2_off + bp_off + 2usize];

            let bs3 = bitplanes[r3_off + bp_off];
            let bl3 = bitplanes[r3_off + bp_off + 1usize];
            let bh3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..32usize {
                let xv = x[k_base + i];
                let bit = i as u32;
                d0 += decode_u3bp_weight(bs0, bl0, bh0, bit) * xv;
                d1 += decode_u3bp_weight(bs1, bl1, bh1, bit) * xv;
                d2 += decode_u3bp_weight(bs2, bl2, bh2, bit) * xv;
                d3 += decode_u3bp_weight(bs3, bl3, bh3, bit) * xv;
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }

        // Zero-divergence 1-outlier-per-lane sparse BF16 rescue (64 outliers per row).
        let o0_off = row0 * 64usize;
        let o1_off = (row0 + 1usize) * 64usize;
        let o2_off = (row0 + 2usize) * 64usize;
        let o3_off = (row0 + 3usize) * 64usize;
        let mut slot = lane;
        while slot < 64usize {
            let e0 = outliers[o0_off + slot];
            let e1 = outliers[o1_off + slot];
            let e2 = outliers[o2_off + slot];
            let e3 = outliers[o3_off + slot];

            acc0 += unpack_bf16_hi(e0) * x[(e0 & 0xFFFFu32) as usize];
            acc1 += unpack_bf16_hi(e1) * x[(e1 & 0xFFFFu32) as usize];
            acc2 += unpack_bf16_hi(e2) * x[(e2 & 0xFFFFu32) as usize];
            acc3 += unpack_bf16_hi(e3) * x[(e3 & 0xFFFFu32) as usize];
            slot += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uspq3_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uspq3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            outliers.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 8: KV_Q4_H Barrier-Free Single-Plane Hadamard 4-Bit FlashAttention
// ============================================================================

#[cube]
fn read_kv_q4h_elem(cache: &[u32], row_base: usize, scale_words: usize, d: usize) -> f32 {
    let blk = d / 32usize;
    let in_blk = d % 32usize;
    let s_word = cache[row_base + blk / 4usize];
    let s = unpack_ue5m3(s_word >> (((blk % 4usize) * 8usize) as u32));
    let byte_idx = in_blk % 16usize;
    let q_word = cache[row_base + scale_words + blk * 4usize + byte_idx / 4usize];
    let byte = (q_word >> (((byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
    let nib = select(in_blk < 16usize, byte & 0x0Fu32, byte >> 4u32);
    s * (u4_to_f32_magic(nib) - 8.0f32)
}

/// Barrier-free single-plane online-softmax FlashAttention decode over `KV_Q4_H` (4-bit UE5M3 Hadamard).
///
/// Uses `CubeDim::new_1d(plane_dim)` (1 plane per `(batch, head)` -> ZERO `sync_cube()` barriers!).
/// Expects `q_rot` already Hadamard-rotated per 32 elements; writes rotated output to `out`
/// (caller runs `fwht_block32` once on `out` or absorbs inverse FWHT into `O_proj`).
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    scale: f32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;

    let q0 = if tid < hd {
        q_rot[q_base + tid]
    } else {
        0.0f32
    };
    let q1 = if d1 < hd { q_rot[q_base + d1] } else { 0.0f32 };
    let q2 = if d2 < hd { q_rot[q_base + d2] } else { 0.0f32 };
    let q3 = if d3 < hd { q_rot[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for t in 0..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_q4h_elem(k_cache, row_base, scale_words, tid);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_q4h_elem(k_cache, row_base, scale_words, d1);
        }
        if d2 < hd {
            local_dot += q2 * read_kv_q4h_elem(k_cache, row_base, scale_words, d2);
        }
        if d3 < hd {
            local_dot += q3 * read_kv_q4h_elem(k_cache, row_base, scale_words, d3);
        }

        // Single subgroup instruction — zero shared memory, zero cube barriers!
        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            acc0 = acc0 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, tid);
        }
        if d1 < hd {
            acc1 = acc1 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d1);
        }
        if d2 < hd {
            acc2 = acc2 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d2);
        }
        if d3 < hd {
            acc3 = acc3 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d3);
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = acc0 / l_i;
    }
    if d1 < hd {
        out[q_base + d1] = acc1 / l_i;
    }
    if d2 < hd {
        out[q_base + d2] = acc2 / l_i;
    }
    if d3 < hd {
        out[q_base + d3] = acc3 / l_i;
    }
}

/// Flash-Decoding Split-K partial pass over `KV_Q4_H` (`CubeCount(batch, n_heads, n_splits)`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = kv_len.div_ceil(splits_u);
    let t_start = sp * chunk;
    let t_end = (t_start + chunk).min(kv_len);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;

    let q0 = if tid < hd {
        q_rot[q_base + tid]
    } else {
        0.0f32
    };
    let q1 = if d1 < hd { q_rot[q_base + d1] } else { 0.0f32 };
    let q2 = if d2 < hd { q_rot[q_base + d2] } else { 0.0f32 };
    let q3 = if d3 < hd { q_rot[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for t in t_start..t_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_q4h_elem(k_cache, row_base, scale_words, tid);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_q4h_elem(k_cache, row_base, scale_words, d1);
        }
        if d2 < hd {
            local_dot += q2 * read_kv_q4h_elem(k_cache, row_base, scale_words, d2);
        }
        if d3 < hd {
            local_dot += q3 * read_kv_q4h_elem(k_cache, row_base, scale_words, d3);
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            acc0 = acc0 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, tid);
        }
        if d1 < hd {
            acc1 = acc1 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d1);
        }
        if d2 < hd {
            acc2 = acc2 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d2);
        }
        if d3 < hd {
            acc3 = acc3 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d3);
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    if tid < hd {
        partial_out[out_base + tid] = acc0;
    }
    if d1 < hd {
        partial_out[out_base + d1] = acc1;
    }
    if d2 < hd {
        partial_out[out_base + d2] = acc2;
    }
    if d3 < hd {
        partial_out[out_base + d3] = acc3;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}

/// Flash-Decoding reduction across `n_splits` partials.
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30_f32);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;
    let mut sum_l = 0.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            let w = f32::exp(m_sp - m_max);
            sum_l += w * l_sp;
            let p_base = (bh * splits_u + sp) * hd;
            if tid < hd {
                acc0 += w * partial_out[p_base + tid];
            }
            if d1 < hd {
                acc1 += w * partial_out[p_base + d1];
            }
            if d2 < hd {
                acc2 += w * partial_out[p_base + d2];
            }
            if d3 < hd {
                acc3 += w * partial_out[p_base + d3];
            }
        }
    }

    let o_base = bh * hd;
    if tid < hd {
        out[o_base + tid] = acc0 / sum_l;
    }
    if d1 < hd {
        out[o_base + d1] = acc1 / sum_l;
    }
    if d2 < hd {
        out[o_base + d2] = acc2 / sum_l;
    }
    if d3 < hd {
        out[o_base + d3] = acc3 / sum_l;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    unsafe {
        flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            scale,
            n_splits as u32,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    unsafe {
        flash_attention_kv_q4h_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            out_rot.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            scale,
        );
    }
    dev.record_launch();
}
