//! Exact multi-token `U_PROG45` / `U_PROG46` `Q8_1_BlockSum` verifiers for speculative verify.
//!
//! Each token's per-block accumulation uses the same row-pair plane layout, block order, bias
//! correction and `fma` sequence as the `batch == 1` kernels in `uprog45_46.rs`, so a verify pass
//! yields bit-identical projections (and KV) to sequential `batch == 1` decode. Keeping the
//! token loop inside the block loop also reads each weight block once per `max_b` token group.

use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

/// Token-group size for the exact batched verify kernels.
pub(crate) const BATCHED_BLOCKSUM_MAX_TOKENS: usize = 8;
/// Maximum verify batch covered by the exact batched kernels.
pub(crate) const BATCHED_BLOCKSUM_MAX_BATCH: usize = 16;

/// Whether the `batch == 1` `U_PROG45` `Q8_1_BlockSum` dispatch uses the row-pair kernel.
pub(crate) fn uprog45_q8_1_blocksum_rp_eligible(
    fixed_plane_dim_32: bool,
    rows: usize,
    cols: usize,
    cube_dim_256: u32,
) -> bool {
    cols.is_multiple_of(32)
        && !(fixed_plane_dim_32 && rows <= 320 && cols >= 2048 && cube_dim_256 >= 256)
}

/// Whether the `U_PROG46` `Q8_1_BlockSum` layout is eligible for the exact batched kernel.
pub(crate) fn uprog46_q8_1_blocksum_batched_eligible(cols: usize) -> bool {
    cols.is_multiple_of(32)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_q8_1_blocksum_batched_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
    #[comptime] max_b: u32,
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
    let x_vecs = bpr * 2usize;
    let mb = comptime!(max_b as usize);
    let t_base = (CUBE_POS_Z as usize) * mb;
    let rem_b = (batch as usize) - t_base;
    let bc = if rem_b < mb { rem_b } else { mb };

    let mut acc0 = Array::<f32>::new(comptime!(max_b as usize));
    let mut acc1 = Array::<f32>::new(comptime!(max_b as usize));
    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        acc0[t] = 0.0f32;
        acc1[t] = 0.0f32;
    }

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let mut dot_hi0 = Array::<i32>::new(comptime!(max_b as usize));
            let mut dot_hi1 = Array::<i32>::new(comptime!(max_b as usize));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                dot_hi0[t] = 0i32;
                dot_hi1[t] = 0i32;
            }
            #[unroll]
            for half in 0..2usize {
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    #[unroll]
                    for half_c in 0..2usize {
                        let sh4 = (half_c * 16usize) as u32;
                        let q0 = i32::reinterpret(spread_4bit_x4(w0 >> sh4));
                        let q1 = i32::reinterpret(spread_4bit_x4(w1 >> sh4));
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_qs[(t_base + t) * x_vecs + b_idx * 2usize + half];
                                let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                                dot_hi0[t] = dp4a(q0, xw, dot_hi0[t]);
                                dot_hi1[t] = dp4a(q1, xw, dot_hi1[t]);
                            }
                        }
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let xb = (t_base + t) * bpr + b_idx;
                        let xd = x_scales[xb];
                        let x_bias = 15.0f32 * f32::cast_from(x_sums[xb]);
                        acc0[t] = fma(
                            s0 * xd,
                            2.0f32 * f32::cast_from(dot_hi0[t]) - x_bias,
                            acc0[t],
                        );
                        acc1[t] = fma(
                            s1 * xd,
                            2.0f32 * f32::cast_from(dot_hi1[t]) - x_bias,
                            acc1[t],
                        );
                    }
                }
            } else {
                let mut dot_lo0 = Array::<i32>::new(comptime!(max_b as usize));
                let mut dot_lo1 = Array::<i32>::new(comptime!(max_b as usize));
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    dot_lo0[t] = 0i32;
                    dot_lo1[t] = 0i32;
                }
                let v1 = plane_b1[base * 2usize + sub];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                #[unroll]
                for half in 0..2usize {
                    let half_bit_base = half * 16usize;
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        let q0 = i32::reinterpret(spread_1bit_x4(m0 >> sh1));
                        let q1 = i32::reinterpret(spread_1bit_x4(m1 >> sh1));
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_qs[(t_base + t) * x_vecs + b_idx * 2usize + half];
                                let xw = i32::reinterpret(xv.extract(k4));
                                dot_lo0[t] = dp4a(q0, xw, dot_lo0[t]);
                                dot_lo1[t] = dp4a(q1, xw, dot_lo1[t]);
                            }
                        }
                    }
                }
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let xb = (t_base + t) * bpr + b_idx;
                        let xd = x_scales[xb];
                        let x_bias = 15.5f32 * f32::cast_from(x_sums[xb]);
                        let dot0 = (dot_hi0[t] << 1i32) + dot_lo0[t];
                        let dot1 = (dot_hi1[t] << 1i32) + dot_lo1[t];
                        acc0[t] = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0[t]);
                        acc1[t] = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1[t]);
                    }
                }
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        if t < bc {
            let r0 = plane_sum(acc0[t]);
            let r1 = plane_sum(acc1[t]);
            if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
                let ob = (t_base + t) * rows_u;
                out[ob + row0] = r0;
                if row0 + 1usize < rows_u {
                    out[ob + row0 + 1usize] = r1;
                }
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_q8_1_blocksum_batched_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] max_b: u32,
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
    let x_vecs = bpr * 2usize;
    let mb = comptime!(max_b as usize);
    let t_base = (CUBE_POS_Z as usize) * mb;
    let rem_b = (batch as usize) - t_base;
    let bc = if rem_b < mb { rem_b } else { mb };

    let mut acc0 = Array::<f32>::new(comptime!(max_b as usize));
    let mut acc1 = Array::<f32>::new(comptime!(max_b as usize));
    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        acc0[t] = 0.0f32;
        acc1[t] = 0.0f32;
    }

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let mut dot_hi0 = Array::<i32>::new(comptime!(max_b as usize));
            let mut dot_hi1 = Array::<i32>::new(comptime!(max_b as usize));
            let mut dot_lo0 = Array::<i32>::new(comptime!(max_b as usize));
            let mut dot_lo1 = Array::<i32>::new(comptime!(max_b as usize));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                dot_hi0[t] = 0i32;
                dot_hi1[t] = 0i32;
                dot_lo0[t] = 0i32;
                dot_lo1[t] = 0i32;
            }
            #[unroll]
            for half in 0..2usize {
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    #[unroll]
                    for half_c in 0..2usize {
                        let sh4 = (half_c * 16usize) as u32;
                        let q0 = i32::reinterpret(spread_4bit_x4(w0 >> sh4));
                        let q1 = i32::reinterpret(spread_4bit_x4(w1 >> sh4));
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_qs[(t_base + t) * x_vecs + b_idx * 2usize + half];
                                let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                                dot_hi0[t] = dp4a(q0, xw, dot_hi0[t]);
                                dot_hi1[t] = dp4a(q1, xw, dot_hi1[t]);
                            }
                        }
                    }
                }
            }

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                let l0 = v2.extract(0usize);
                let l1 = v2.extract(1usize);
                #[unroll]
                for k4 in 0..4usize {
                    let sh2 = (k4 * 8usize) as u32;
                    let q0 = i32::reinterpret(spread_2bit_x4(l0 >> sh2));
                    let q1 = i32::reinterpret(spread_2bit_x4(l1 >> sh2));
                    #[unroll]
                    for t in 0..comptime!(max_b as usize) {
                        if t < bc {
                            let xv = x_qs[(t_base + t) * x_vecs + b_idx * 2usize + half];
                            let xw = i32::reinterpret(xv.extract(k4));
                            dot_lo0[t] = dp4a(q0, xw, dot_lo0[t]);
                            dot_lo1[t] = dp4a(q1, xw, dot_lo1[t]);
                        }
                    }
                }
            }

            let sp = scales[base];
            let s_sh = (sub * 16usize) as u32;
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                if t < bc {
                    let xb = (t_base + t) * bpr + b_idx;
                    let xd = x_scales[xb];
                    let x_sum_f = f32::cast_from(x_sums[xb]);
                    let dot0 = (dot_hi0[t] << 2i32) + dot_lo0[t];
                    let dot1 = (dot_hi1[t] << 2i32) + dot_lo1[t];
                    let x_bias = 31.5f32 * x_sum_f;
                    acc0[t] = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0[t]);
                    acc1[t] = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1[t]);
                }
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        if t < bc {
            let r0 = plane_sum(acc0[t]);
            let r1 = plane_sum(acc1[t]);
            if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
                let ob = (t_base + t) * rows_u;
                out[ob + row0] = r0;
                if row0 + 1usize < rows_u {
                    out[ob + row0 + 1usize] = r1;
                }
            }
        }
    }
}

/// Exact batched `U_PROG45` `Q8_1_BlockSum` GEMV (`2 <= batch <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog45_q8_1_blocksum_batched(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
    prefix_4bit: bool,
) -> bool {
    if !(2..=BATCHED_BLOCKSUM_MAX_BATCH).contains(&batch)
        || !x_qs.len.is_multiple_of(4)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b1.len.is_multiple_of(4)
        || x_scales.len < batch * (cols / 32)
        || x_sums.len < batch * (cols / 32)
        || out.len < batch * rows
        || !uprog45_q8_1_blocksum_rp_eligible(
            dev.has_fixed_plane_dim(32),
            rows,
            cols,
            dev.cube_dim_1d(256),
        )
    {
        return false;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    let max_b = BATCHED_BLOCKSUM_MAX_TOKENS as u32;
    let cubes_z = (batch as u32).div_ceil(max_b);
    unsafe {
        gemv_uprog45_q8_1_blocksum_batched_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec2_arg(),
            plane_b1.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
            prefix_4bit,
            max_b,
        );
    }
    dev.record_launch();
    true
}

/// Exact batched `U_PROG46` (6-bit) `Q8_1_BlockSum` GEMV (`2 <= batch <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_q8_1_blocksum_batched(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !(2..=BATCHED_BLOCKSUM_MAX_BATCH).contains(&batch)
        || !x_qs.len.is_multiple_of(4)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b2.len.is_multiple_of(4)
        || x_scales.len < batch * (cols / 32)
        || x_sums.len < batch * (cols / 32)
        || out.len < batch * rows
        || !uprog46_q8_1_blocksum_batched_eligible(cols)
    {
        return false;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    let max_b = BATCHED_BLOCKSUM_MAX_TOKENS as u32;
    let cubes_z = (batch as u32).div_ceil(max_b);
    unsafe {
        gemv_uprog46_q8_1_blocksum_batched_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec2_arg(),
            plane_b2.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
            max_b,
        );
    }
    dev.record_launch();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_blocksum_eligibility_matrix() {
        // U_PROG46 needs only 32-aligned columns.
        assert!(uprog46_q8_1_blocksum_batched_eligible(5376));
        assert!(uprog46_q8_1_blocksum_batched_eligible(32));
        assert!(!uprog46_q8_1_blocksum_batched_eligible(48));

        // U_PROG45 falls back to the multi-wave kernel only for small-row fixed-32 shapes.
        assert!(uprog45_q8_1_blocksum_rp_eligible(false, 8, 4096, 256));
        assert!(uprog45_q8_1_blocksum_rp_eligible(true, 1024, 4096, 256));
        assert!(uprog45_q8_1_blocksum_rp_eligible(true, 64, 1024, 256));
        assert!(!uprog45_q8_1_blocksum_rp_eligible(true, 64, 4096, 256));
        assert!(!uprog45_q8_1_blocksum_rp_eligible(false, 64, 4097, 256));
    }
}
