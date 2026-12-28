use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

// Hack 5: U_PROG24 Draft (2.25 bpw, B=1) & Verify (4.25 bpw, B=1..4)

#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_draft_kernel(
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

/// Vectorized Row-Quad `U_PROG24` decode GEMV (`batch = 1`):
/// Processes 4 rows per plane sharing one `scales[rq]` load, coalesced 64-bit `vec2` bit-plane loads,
/// `Vector<f32, Const<4>>` input loads, and branchless `u4_to_f32_magic` + `fma`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_rowquad_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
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

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    if row0 + 3usize < rows_u {
        let r0_off = row0 * blocks_per_row;
        let r1_off = (row0 + 1usize) * blocks_per_row;
        let r2_off = (row0 + 2usize) * blocks_per_row;
        let r3_off = (row0 + 3usize) * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let hv0 = plane_hi[r0_off + b_idx];
            let lv0 = plane_lo[r0_off + b_idx];
            let hv1 = plane_hi[r1_off + b_idx];
            let lv1 = plane_lo[r1_off + b_idx];
            let hv2 = plane_hi[r2_off + b_idx];
            let lv2 = plane_lo[r2_off + b_idx];
            let hv3 = plane_hi[r3_off + b_idx];
            let lv3 = plane_lo[r3_off + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let h2 = hv2.extract(half);
                let l2 = lv2.extract(half);
                let h3 = hv3.extract(half);
                let l3 = lv3.extract(half);

                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                    d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, xf0, xf1, xf2, xf3, d2);
                    d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, xf0, xf1, xf2, xf3, d3);
                }
            }

            let bias = 7.5f32 * sum_x;
            a0 = fma(s0, d0 - bias, a0);
            a1 = fma(s1, d1 - bias, a1);
            a2 = fma(s2, d2 - bias, a2);
            a3 = fma(s3, d3 - bias, a3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(a0);
    let r1 = plane_sum(a1);
    let r2 = plane_sum(a2);
    let r3 = plane_sum(a3);
    if UNIT_POS_PLANE == 0u32 && row0 + 3usize < rows_u {
        out[row0] = r0;
        out[row0 + 1usize] = r1;
        out[row0 + 2usize] = r2;
        out[row0 + 3usize] = r3;
    }
}

/// Vectorized Row-Pair `U_PROG24` decode GEMV (`batch = 1`, 2 rows/plane) for Wave64 GPUs
/// (e.g. Adreno X2-90 at `rows <= 4096`) to double occupancy and halve power-of-2 cache-set aliasing.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_rowpair_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 & 3usize) * 8usize) as u32;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;

    if row1 < rows_u {
        let r0_off = row0 * blocks_per_row;
        let r1_off = row1 * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx] >> sc_sh0;
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);

            let hv0 = plane_hi[r0_off + b_idx];
            let lv0 = plane_lo[r0_off + b_idx];
            let hv1 = plane_hi[r1_off + b_idx];
            let lv1 = plane_lo[r1_off + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                }
            }

            let bias = 7.5f32 * sum_x;
            a0 = fma(s0, d0 - bias, a0);
            a1 = fma(s1, d1 - bias, a1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(a0);
    let r1 = plane_sum(a1);
    if UNIT_POS_PLANE == 0u32 && row1 < rows_u {
        out[row0] = r0;
        out[row1] = r1;
    }
}

/// Register-light Row-Pair `U_PROG24` Verify kernel (`batch = 1..4`):
/// Processes 2 rows per plane and decodes `lo`/`hi` 16-element halves sequentially
/// to prevent register spilling across `batch = 4` accumulators.
#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_verify_kernel(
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
    let _batch_u = batch as usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;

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
            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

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
                    let x0 = x_rot[k_base + i];
                    sx0 += x0;
                    d00 = fma(q0, x0, d00);
                    d10 = fma(q1, x0, d10);
                    if batch >= 2u32 {
                        let x1 = x_rot[cols_u + k_base + i];
                        sx1 += x1;
                        d01 = fma(q0, x1, d01);
                        d11 = fma(q1, x1, d11);
                    }
                    if batch >= 3u32 {
                        let x2 = x_rot[2usize * cols_u + k_base + i];
                        sx2 += x2;
                        d02 = fma(q0, x2, d02);
                        d12 = fma(q1, x2, d12);
                    }
                    if batch >= 4u32 {
                        let x3 = x_rot[3usize * cols_u + k_base + i];
                        sx3 += x3;
                        d03 = fma(q0, x3, d03);
                        d13 = fma(q1, x3, d13);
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
                    let x0 = x_rot[k_base + i];
                    sx0 += x0;
                    d00 = fma(q0, x0, d00);
                    d10 = fma(q1, x0, d10);
                    if batch >= 2u32 {
                        let x1 = x_rot[cols_u + k_base + i];
                        sx1 += x1;
                        d01 = fma(q0, x1, d01);
                        d11 = fma(q1, x1, d11);
                    }
                    if batch >= 3u32 {
                        let x2 = x_rot[2usize * cols_u + k_base + i];
                        sx2 += x2;
                        d02 = fma(q0, x2, d02);
                        d12 = fma(q1, x2, d12);
                    }
                    if batch >= 4u32 {
                        let x3 = x_rot[3usize * cols_u + k_base + i];
                        sx3 += x3;
                        d03 = fma(q0, x3, d03);
                        d13 = fma(q1, x3, d13);
                    }
                }
            }

            a00 = fma(s0, d00 - 7.5f32 * sx0, a00);
            a10 = fma(s1, d10 - 7.5f32 * sx0, a10);
            if batch >= 2u32 {
                a01 = fma(s0, d01 - 7.5f32 * sx1, a01);
                a11 = fma(s1, d11 - 7.5f32 * sx1, a11);
            }
            if batch >= 3u32 {
                a02 = fma(s0, d02 - 7.5f32 * sx2, a02);
                a12 = fma(s1, d12 - 7.5f32 * sx2, a12);
            }
            if batch >= 4u32 {
                a03 = fma(s0, d03 - 7.5f32 * sx3, a03);
                a13 = fma(s1, d13 - 7.5f32 * sx3, a13);
            }
            b_idx += stride;
        }
    }

    let r00 = plane_sum(a00);
    let r10 = plane_sum(a10);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r00;
        }
        if row1 < rows_u {
            out[row1] = r10;
        }
    }
    if batch >= 2u32 {
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        if UNIT_POS_PLANE == 0u32 {
            let ob = rows_u + row0;
            if row0 < rows_u {
                out[ob] = r01;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r11;
            }
        }
    }
    if batch >= 3u32 {
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        if UNIT_POS_PLANE == 0u32 {
            let ob = 2usize * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r02;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r12;
            }
        }
    }
    if batch >= 4u32 {
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        if UNIT_POS_PLANE == 0u32 {
            let ob = 3usize * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r03;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r13;
            }
        }
    }
}

pub fn gemv_uprog24_draft(
    dev: &Device,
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

/// Single-pass `U_PROG24` batched GEMV (`batch = 5..=8`):
/// Reads each packed `plane_hi`/`plane_lo`/`scales` weight block once across all `batch_c` tokens in registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_b5_8_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
    let bc = comptime!(batch_c as usize);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    if r0 < rows_u {
        let r0_off = r0 * blocks_per_row * 2usize;
        let rq = r0 / 4usize;
        let r_in_q = r0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let off = b_idx * 2usize;

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut d4 = 0.0f32;
            let mut d5 = 0.0f32;
            let mut d6 = 0.0f32;
            let mut d7 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;
            let mut sx4 = 0.0f32;
            let mut sx5 = 0.0f32;
            let mut sx6 = 0.0f32;
            let mut sx7 = 0.0f32;

            for half in 0..2usize {
                let h0 = plane_hi[r0_off + off + half];
                let l0 = plane_lo[r0_off + off + half];
                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let kb = k_base + i;
                    let x0 = x_rot[kb];
                    let x1 = x_rot[cols_u + kb];
                    let x2 = x_rot[2usize * cols_u + kb];
                    let x3 = x_rot[3usize * cols_u + kb];
                    let x4 = x_rot[4usize * cols_u + kb];
                    sx0 += x0;
                    sx1 += x1;
                    sx2 += x2;
                    sx3 += x3;
                    sx4 += x4;
                    d0 = fma(q0, x0, d0);
                    d1 = fma(q0, x1, d1);
                    d2 = fma(q0, x2, d2);
                    d3 = fma(q0, x3, d3);
                    d4 = fma(q0, x4, d4);
                    if bc >= 6usize {
                        let x5 = x_rot[5usize * cols_u + kb];
                        sx5 += x5;
                        d5 = fma(q0, x5, d5);
                    }
                    if bc >= 7usize {
                        let x6 = x_rot[6usize * cols_u + kb];
                        sx6 += x6;
                        d6 = fma(q0, x6, d6);
                    }
                    if bc == 8usize {
                        let x7 = x_rot[7usize * cols_u + kb];
                        sx7 += x7;
                        d7 = fma(q0, x7, d7);
                    }
                }
            }

            a0 = fma(s0, d0 - 7.5f32 * sx0, a0);
            a1 = fma(s0, d1 - 7.5f32 * sx1, a1);
            a2 = fma(s0, d2 - 7.5f32 * sx2, a2);
            a3 = fma(s0, d3 - 7.5f32 * sx3, a3);
            a4 = fma(s0, d4 - 7.5f32 * sx4, a4);
            if bc >= 6usize {
                a5 = fma(s0, d5 - 7.5f32 * sx5, a5);
            }
            if bc >= 7usize {
                a6 = fma(s0, d6 - 7.5f32 * sx6, a6);
            }
            if bc == 8usize {
                a7 = fma(s0, d7 - 7.5f32 * sx7, a7);
            }
            b_idx += stride;
        }
    }

    let r_0 = plane_sum(a0);
    let r_1 = plane_sum(a1);
    let r_2 = plane_sum(a2);
    let r_3 = plane_sum(a3);
    let r_4 = plane_sum(a4);
    let r_5 = plane_sum(a5);
    let r_6 = plane_sum(a6);
    let r_7 = plane_sum(a7);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        out[r0] = r_0;
        out[rows_u + r0] = r_1;
        out[2usize * rows_u + r0] = r_2;
        out[3usize * rows_u + r0] = r_3;
        out[4usize * rows_u + r0] = r_4;
        if bc >= 6usize {
            out[5usize * rows_u + r0] = r_5;
        }
        if bc >= 7usize {
            out[6usize * rows_u + r0] = r_6;
        }
        if bc == 8usize {
            out[7usize * rows_u + r0] = r_7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify(
    dev: &Device,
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

/// Vectorized single-pass `U_PROG24` batched GEMV (`2 <= batch <= 8`):
/// Uses `vec2` bit-plane loads and `vec4` activations, unpacking each 4-column group once
/// via `u32_to_f32_magic` across all `batch` tokens (`2` rows/plane for `max_b == 4`,
/// `1` row/plane for `max_b == 8`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_batched_b2_8_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] max_b: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rows_per_plane = if comptime!(max_b <= 4u32) {
        2usize
    } else {
        1usize
    };
    let row0 = plane_id * rows_per_plane;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let vec4_cols = (cols as usize) / 4usize;
    let t_base = (CUBE_POS_Z as usize) * comptime!(max_b as usize);
    let rem_b = (batch as usize) - t_base;
    let bc = if rem_b < comptime!(max_b as usize) {
        rem_b
    } else {
        comptime!(max_b as usize)
    };

    let mut a0 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a1 = Array::<f32>::new(comptime!(max_b as usize));
    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        a0[t] = 0.0f32;
        a1[t] = 0.0f32;
    }

    if row0 < rows_u {
        let r0_off = row0 * bpr;
        let r1_safe = if row1 < rows_u { row1 } else { row0 };
        let r1_off = r1_safe * bpr;
        let two_rows = comptime!(max_b <= 4u32);
        let rq = row0 / 4usize;
        let r_in_q = row0 % 4usize;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let mut s1 = 0.0f32;
            if comptime!(two_rows) {
                s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));
            }
            let hv0 = plane_hi[r0_off + b_idx];
            let lv0 = plane_lo[r0_off + b_idx];
            let mut hv1 = Vector::new(0u32);
            let mut lv1 = Vector::new(0u32);
            if comptime!(two_rows) {
                hv1 = plane_hi[r1_off + b_idx];
                lv1 = plane_lo[r1_off + b_idx];
            }

            let mut d0 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d1 = Array::<f32>::new(comptime!(max_b as usize));
            let mut sx = Array::<f32>::new(comptime!(max_b as usize));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                d0[t] = 0.0f32;
                d1[t] = 0.0f32;
                sx[t] = 0.0f32;
            }

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xb_base = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    let hh0 = h0 >> sh8;
                    let ll0 = l0 >> sh8;
                    let q0_0 = u32_to_f32_magic(((hh0 & 3u32) << 2u32) | (ll0 & 3u32));
                    let q0_1 =
                        u32_to_f32_magic((((hh0 >> 2u32) & 3u32) << 2u32) | ((ll0 >> 2u32) & 3u32));
                    let q0_2 =
                        u32_to_f32_magic((((hh0 >> 4u32) & 3u32) << 2u32) | ((ll0 >> 4u32) & 3u32));
                    let q0_3 =
                        u32_to_f32_magic((((hh0 >> 6u32) & 3u32) << 2u32) | ((ll0 >> 6u32) & 3u32));

                    let hh1 = h1 >> sh8;
                    let ll1 = l1 >> sh8;
                    let q1_0 = u32_to_f32_magic(((hh1 & 3u32) << 2u32) | (ll1 & 3u32));
                    let q1_1 =
                        u32_to_f32_magic((((hh1 >> 2u32) & 3u32) << 2u32) | ((ll1 >> 2u32) & 3u32));
                    let q1_2 =
                        u32_to_f32_magic((((hh1 >> 4u32) & 3u32) << 2u32) | ((ll1 >> 4u32) & 3u32));
                    let q1_3 =
                        u32_to_f32_magic((((hh1 >> 6u32) & 3u32) << 2u32) | ((ll1 >> 6u32) & 3u32));

                    let xb = xb_base + k4;
                    #[unroll]
                    for t in 0..comptime!(max_b as usize) {
                        if t < bc {
                            let xv = x_rot[(t_base + t) * vec4_cols + xb];
                            let xf0 = xv.extract(0usize);
                            let xf1 = xv.extract(1usize);
                            let xf2 = xv.extract(2usize);
                            let xf3 = xv.extract(3usize);
                            sx[t] += xf0 + xf1 + xf2 + xf3;
                            d0[t] = fma(
                                q0_3,
                                xf3,
                                fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                            );
                            if comptime!(two_rows) {
                                d1[t] = fma(
                                    q1_3,
                                    xf3,
                                    fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                );
                            }
                        }
                    }
                }
            }

            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                if t < bc {
                    let bx = 7.5f32 * sx[t];
                    a0[t] = fma(s0, d0[t] - bx, a0[t]);
                    if comptime!(two_rows) {
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                    }
                }
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        let r0_val = plane_sum(a0[t]);
        let r1_val = plane_sum(a1[t]);
        if t < bc && UNIT_POS_PLANE == 0u32 && row0 < rows_u {
            out[(t_base + t) * rows_u + row0] = r0_val;
            if comptime!(max_b <= 4u32) && row1 < rows_u {
                out[(t_base + t) * rows_u + row1] = r1_val;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_batched_b2_8(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    if cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let max_b = if batch <= 4 || dev.supports_cmma8_f16_f32 {
            4u32
        } else {
            8u32
        };
        let cubes_z = (batch as u32).div_ceil(max_b);
        let logical_rows = if max_b <= 4 { rows.div_ceil(2) } else { rows };
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, logical_rows);
        unsafe {
            gemv_uprog24_batched_b2_8_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, cubes_z),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                cubes_x,
                max_b,
            );
        }
        dev.record_launch();
        return;
    }
    if batch <= MAX_VERIFY_BATCH {
        gemv_uprog24_verify(
            dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols, batch,
        );
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, rows);
    unsafe {
        gemv_uprog24_b5_8_kernel::launch_unchecked(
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

/// Arbitrary-batch **U_PROG24 (4.25 bpw)** GEMM tiling `4` tokens per Z cube over Row-Pair weights.
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_tile4_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = ((batch as usize) - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = row1 * blocks_per_row * 2usize;
        let rq = row0 / 4usize;
        let r_in_q = row0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));

            let off = b_idx * 2usize;
            let mut d0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut sum_x = Array::<f32>::new(MAX_VERIFY_BATCH);

            for half in 0..2usize {
                let h0 = plane_hi[r0_off + off + half];
                let l0 = plane_lo[r0_off + off + half];
                let h1 = plane_hi[r1_off + off + half];
                let l1 = plane_lo[r1_off + off + half];
                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    for bt in 0..active_t {
                        let xv = x_rot[(t0 + bt) * cols_u + k_base + i];
                        sum_x[bt] = sum_x[bt] + xv;
                        d0[bt] = d0[bt] + q0 * xv;
                        d1[bt] = d1[bt] + q1 * xv;
                    }
                }
            }
            for bt in 0..active_t {
                acc0[bt] = acc0[bt] + s0 * (d0[bt] - 7.5f32 * sum_x[bt]);
                acc1[bt] = acc1[bt] + s1 * (d1[bt] - 7.5f32 * sum_x[bt]);
            }
            b_idx += stride;
        }
    }

    for bt in 0..active_t {
        let r0 = plane_sum(acc0[bt]);
        let r1 = plane_sum(acc1[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r0;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r1;
            }
        }
    }
}

/// Spill-free single-token **U_PROG24 (4.25 bpw)** GEMV processing 4 output rows per wave with vec4 `x` loads.
#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_full_row4_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let o2 = r2 * bpr;
        let o3 = r3 * bpr;
        let rq = row0 / 4usize;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            let hv2 = plane_hi[o2 + b_idx];
            let lv2 = plane_lo[o2 + b_idx];
            let hv3 = plane_hi[o3 + b_idx];
            let lv3 = plane_lo[o3 + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let h2 = hv2.extract(half);
                let l2 = lv2.extract(half);
                let h3 = hv3.extract(half);
                let l3 = lv3.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                    d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, xf0, xf1, xf2, xf3, d2);
                    d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, xf0, xf1, xf2, xf3, d3);
                }
            }
            let x_bias = 7.5f32 * sum_x;
            acc0 += s0 * (d0 - x_bias);
            acc1 += s1 * (d1 - x_bias);
            acc2 += s2 * (d2 - x_bias);
            acc3 += s3 * (d3 - x_bias);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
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

/// High-occupancy `B=1` **U_PROG24 (4.25 bpw)** × `Q8_1` native `dp4a` GEMV kernel.
/// Uses `CubeDim::new_1d(64)` (`4` logical Wave16s × `2` rows = `8` rows/workgroup) so it is
/// invariant to runtime subgroup width (`16..32`) on Intel Xe3 while matching `RPP=2, WPG=2` occupancy.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_full_q8_1_dp4a_pair_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut sx_i = 0i32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    sx_i = dp4a(ones, xw, sx_i);
                    dot0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, dot1);
                }
            }
            let x_bias = 7.5f32 * f32::cast_from(sx_i);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::kernels::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::kernels::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[row0] = r0;
        if row1 < rows_u {
            out[row1] = r1;
        }
    }
}

/// Wave16-invariant (`CubeDim = 64`) `U_PROG24` (`2.25 bpw` hi-plane only) `dp4a` draft GEMV
/// consuming pre-FWHT `Q8_1` activations without reading `plane_lo`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];

            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut sx_i = 0i32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    sx_i = dp4a(ones, xw, sx_i);
                    dot0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, dot1);
                }
            }
            let x_bias = 6.0f32 * f32::cast_from(sx_i);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::kernels::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::kernels::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[row0] = r0;
        if row1 < rows_u {
            out[row1] = r1;
        }
    }
}

/// Wave16-invariant (`CubeDim = 64`) multi-token `U_PROG24` `dp4a` verify/small-batch GEMV (`batch = 2..=15`)
/// loading weights once per block and reusing across `batch` tokens of pre-FWHT `Q8_1` input.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemv_uprog24_verify_q8_1_dp4a_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = (batch as usize).min(15usize);
    let bpr = cols_u / 32usize;

    let mut acc0 = Array::<f32>::new(16usize);
    let mut acc1 = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        acc0[i] = 0.0f32;
        acc1[i] = 0.0f32;
    }

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut w0 = Array::<i32>::new(8usize);
        let mut w1 = Array::<i32>::new(8usize);

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    w0[half * 4usize + k4] = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                    w1[half * 4usize + k4] = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
                }
            }

            for t in 0..batch_u {
                let xb = t * bpr + b_idx;
                let xq0 = x_qs[xb * 2usize];
                let xq1 = x_qs[xb * 2usize + 1usize];
                let xd = x_scales[xb];

                let mut dot0 = 0i32;
                let mut dot1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let idx = half * 4usize + k4;
                        let xw = i32::reinterpret(xv.extract(k4));
                        sx_i = dp4a(ones, xw, sx_i);
                        dot0 = dp4a(w0[idx], xw, dot0);
                        dot1 = dp4a(w1[idx], xw, dot1);
                    }
                }
                let x_bias = 7.5f32 * f32::cast_from(sx_i);
                acc0[t] = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0[t]);
                acc1[t] = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1[t]);
            }
            b_idx += 16usize;
        }
    }

    for t in 0..batch_u {
        let r0 = crate::kernels::deltanet::shuffle_sum_16(acc0[t]);
        let r1 = crate::kernels::deltanet::shuffle_sum_16(acc1[t]);
        if lane == 0usize && row0 < rows_u {
            out[t * rows_u + row0] = r0;
            if row1 < rows_u {
                out[t * rows_u + row1] = r1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_dp4a requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_full_q8_1_dp4a_pair_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Low-VGPR Wave32/Wave64 Row-Pair `U_PROG24` `dp4a` GEMV consuming precomputed `x_sums`:
/// linearity-splits `plane_hi` and `plane_lo` passes and defers scale/sum loads until after loops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    x_blk_offset: u32,
    y_offset: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let x_blk_off = x_blk_offset as usize;
    let y_off = y_offset as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let xb = x_blk_off + b_idx;
            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = x_qs[xb * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                }
            }

            let mut dot_lo0 = 0i32;
            let mut dot_lo1 = 0i32;
            let lv0 = plane_lo[o0 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let l0 = lv0.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[xb * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                    dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                }
            }

            let dot0 = (dot_hi0 << 2i32) + dot_lo0;
            let dot1 = (dot_hi1 << 2i32) + dot_lo1;
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[xb];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[xb]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[y_off + row0] = r0;
        if row0 + 1usize < rows_u {
            out[y_off + row0 + 1usize] = r1;
        }
    }
}

/// Multi-wave-per-row-pair `U_PROG24` `dp4a + Q8_1_BlockSum` GEMV for small-row/wide-col matrices
/// (`rows <= 320, cols >= 2048`) where `rp_dp4a_grid` under-occupies the 40-CU GPU.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_full_q8_1_blocksum_dp4a_mw_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let wave = PLANE_POS as usize;
    let rp = CUBE_POS_X as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let step = n_planes * pdim;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = wave * pdim + lane;
        while b_idx < bpr {
            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                }
            }

            let mut dot_lo0 = 0i32;
            let mut dot_lo1 = 0i32;
            let lv0 = plane_lo[o0 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let l0 = lv0.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                    dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                }
            }

            let dot0 = (dot_hi0 << 2i32) + dot_lo0;
            let dot1 = (dot_hi1 << 2i32) + dot_lo1;
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += step;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let mut sh = Shared::<[f32]>::new_slice(16usize);
    if UNIT_POS_PLANE == 0u32 {
        sh[wave] = r0;
        sh[8usize + wave] = r1;
    }
    sync_cube();
    if UNIT_POS_X == 0u32 && row0 < rows_u {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for w in 0..n_planes {
            s0 += sh[w];
            s1 += sh[8usize + w];
        }
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
    }
}

/// Subgroup-16 (`CubeDim = 64`, 4 logical Wave16s x 2 rows = 8 rows/WG) single-pass `U_PROG24`
/// `dp4a + Q8_1_BlockSum` GEMV for Intel Xe (`plane_size_min >= 16`). Reads `x_qs` once per
/// block, avoids `dp4a(ones, ...)` by consuming precomputed `x_sums`, and stays invariant to
/// runtime SIMD16 vs SIMD32 subgroup selection.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_full_q8_1_blocksum_dp4a_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    x_blk_offset: u32,
    y_offset: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid >> 4usize;
    let lane = tid & 15usize;
    let n_sub16 = (CUBE_DIM_X as usize) >> 4usize;
    let rp = cube_idx * n_sub16 + sub16;
    let rq = rp >> 1usize;
    let sub = rp & 1usize;
    let row0 = rp * 2usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) >> 5usize;
    let x_blk_off = x_blk_offset as usize;
    let y_off = y_offset as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let xb = x_blk_off + b_idx;
            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[(xb << 1usize) + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    dot0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, dot1);
                }
            }

            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[xb];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[xb]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::kernels::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::kernels::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[y_off + row0] = r0;
        if row0 + 1usize < rows_u {
            out[y_off + row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    x_blk_offset: usize,
    y_offset: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_blocksum_dp4a_offset requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    if dev.profile.family == crate::core::TargetFamily::IntelGpu
        && dev.profile.plane_dim == 16
        && dev.plane_size_min >= 16
        && crate::kernels::tunables::gemv_wpg_override().is_none()
    {
        let total_cubes = (rows as u32).div_ceil(8).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_uprog24_full_q8_1_blocksum_dp4a_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(64),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                x_blk_offset as u32,
                y_offset as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if (dev.recipe_hiprtc_gemv_policy() == crate::core::HiprtcGemvPolicy::ForceOn
        || std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some())
        && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
        && crate::kernels::hiprtc::try_gemv_uprog24_sdot4(
            dev,
            plane_hi,
            plane_lo,
            scales,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            out,
            rows,
            cols,
            x_blk_offset,
            y_offset,
        )
    {
        return;
    }
    unsafe {
        gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            x_blk_offset as u32,
            y_offset as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
        dev,
        plane_hi,
        plane_lo,
        scales,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        rows,
        cols,
        0,
        0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_blocksum_dp4a requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    if dev.has_fixed_plane_dim(32) && rows <= 320 && cols >= 2048 && dev.cube_dim_1d(256) >= 256 {
        let row_pairs = rows.div_ceil(2);
        let cube_dim = if rows <= 128 { 256u32 } else { 128u32 };
        unsafe {
            gemv_uprog24_full_q8_1_blocksum_dp4a_mw_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(row_pairs as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
        dev,
        plane_hi,
        plane_lo,
        scales,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        rows,
        cols,
    );
}

/// Fused `U_PROG24` HC-up `[hc * h, hc_lr]` + gated stream collapse + plain `Q8_1`
/// (+ optional `FWHT_32` + `Q8_1_BlockSum` + optional F32 output) for `batch == 1`.
/// Eliminates the `q4_hc_gate` `[hc * h]` DRAM roundtrip, standalone `qwen4_hc_collapse_gated_q8_1`,
/// and standalone `fwht_rows_block32_q8_1_blocksum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    xn: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    hc_lr: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let bpr = (hc_lr as usize) / 32usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);

    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let d = blk32 * 32usize + d_sub;

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);

    if d < h_u {
        let mut cur_acc = 0.0f32;
        if bpr == 8usize {
            // Fast path for hc_lr == 256: hoist X Q8_1 loads across all `hc` streams.
            let xv0 = x_qs[b_idx * 2usize];
            let xv1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let hv = plane_hi[row * 8usize + b_idx];
                let lv = plane_lo[row * 8usize + b_idx];
                let mut dot_hi = 0i32;
                let mut dot_lo = 0i32;
                let h0 = hv.extract(0usize);
                let l0 = lv.extract(0usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv0.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo);
                }
                let h1 = hv.extract(1usize);
                let l1 = lv.extract(1usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv1.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo);
                }
                let dot = (dot_hi << 2i32) + dot_lo;
                let ws = unpack_ue5m3(scales[rq * 8usize + b_idx] >> s_sh);
                let mut gate_s = ws * xd * (f32::cast_from(dot) - x_bias);
                gate_s += plane_shuffle_xor(gate_s, 4u32);
                gate_s += plane_shuffle_xor(gate_s, 2u32);
                gate_s += plane_shuffle_xor(gate_s, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_s));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        } else {
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let mut gate_part = 0.0f32;
                let mut k_blk = b_idx;
                while k_blk < bpr {
                    let hv = plane_hi[row * bpr + k_blk];
                    let lv = plane_lo[row * bpr + k_blk];
                    let mut dot_hi = 0i32;
                    let mut dot_lo = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h_w = hv.extract(half);
                        let l_w = lv.extract(half);
                        let xv = x_qs[k_blk * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h_w >> sh)), xw, dot_hi);
                            dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l_w >> sh)), xw, dot_lo);
                        }
                    }
                    let dot = (dot_hi << 2i32) + dot_lo;
                    let ws = unpack_ue5m3(scales[rq * bpr + k_blk] >> s_sh);
                    let xd = x_scales[k_blk];
                    let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);
                    gate_part = fma(ws * xd, f32::cast_from(dot) - x_bias, gate_part);
                    k_blk += 8usize;
                }
                gate_part += plane_shuffle_xor(gate_part, 4u32);
                gate_part += plane_shuffle_xor(gate_part, 2u32);
                gate_part += plane_shuffle_xor(gate_part, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_part));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        }
        if b_idx == 0usize {
            sh_cur[d_sub] = cur_acc * inv_hc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let active = lane < 32usize;
        let idx = select(active, lane, 0usize);
        let d_out = blk32 * 32usize + idx;
        let in_bounds = active && d_out < h_u;
        let val = select(in_bounds, sh_cur[idx], 0.0f32);
        if comptime!(write_f32) && in_bounds {
            out_f32[d_out] = val;
        }
        let h_bpr = h_u / 32usize;
        if comptime!(write_q8_1) {
            crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
                val,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_q8_qs,
                out_q8_scales,
                out_fwht_sums,
                false,
            );
        }
        if comptime!(write_fwht_q8) {
            let rot = crate::kernels::norm::shuffle_fwht32_lane(val, idx as u32);
            crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
                rot,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_fwht_qs,
                out_fwht_scales,
                out_fwht_sums,
                write_fwht_sums,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    q8_1_out: Option<(&GpuBuffer, &GpuBuffer)>,
    fwht_q8_out: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
) {
    assert!(
        hc_lr.is_multiple_of(32)
            && h.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 32,
        "gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1 requires hc_lr%32==0, h%32==0, plane_size_min>=32"
    );
    let write_f32 = out_opt.is_some();
    let write_q8_1 = q8_1_out.is_some();
    let write_fwht_q8 = fwht_q8_out.is_some();
    let write_fwht_sums = fwht_q8_out.is_some_and(|(_, _, s)| s.is_some());
    assert!(write_f32 || write_q8_1 || write_fwht_q8);
    let f32_buf = out_opt.unwrap_or(xn);
    let (q8_qs, q8_sc) = q8_1_out.unwrap_or((xn, xn));
    let (f_qs, f_sc, f_sm) = fwht_q8_out.unwrap_or((xn, xn, None));
    let f_sm_buf = f_sm.unwrap_or(xn);
    let blocks = (h / 32).max(1) as u32;
    unsafe {
        gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            xn.as_arg(),
            f32_buf.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            f_qs.as_arg(),
            f_sc.as_arg(),
            f_sm_buf.as_arg(),
            hc as u32,
            h as u32,
            hc_lr as u32,
            write_f32,
            write_q8_1,
            write_fwht_q8,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_draft_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_draft_q8_1_dp4a requires cols%32==0, vec2 plane_hi, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    if batch <= 1 {
        gemv_uprog24_full_q8_1_dp4a(
            dev,
            plane_hi,
            plane_lo,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            rows,
            cols,
        );
        return;
    }
    assert!(
        (2..=15).contains(&batch)
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_verify_q8_1_dp4a requires batch in 2..=15, cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_verify_q8_1_dp4a_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
