use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

// Hack 5: U_PROG24 Draft (2.25 bpw, B=1) & Verify (4.25 bpw, B=1..4)

#[cube(launch_unchecked)]
pub(in crate::kernels::quant) fn gemv_uprog24_draft_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_rowquad_vec4_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_rowpair_vec4_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_verify_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_b5_8_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_batched_b2_8_vec4_kernel(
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
