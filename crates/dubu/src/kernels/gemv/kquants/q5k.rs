use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};

/// Row-Pair UMA-SoA `Q5_K` GEMV (`batch == 1`) using 128-bit `vec4` loads for weights & `x`.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q5k_soa_row_pair_b1_vec4_kernel(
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
pub(crate) fn gemv_q5k_soa_kernel(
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
#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa(
    dev: &Device,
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
        crate::kernels::gemm::gemm_q5k_soa(dev, qs, qh, scales_mins, x, out, batch, rows, cols);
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
/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q5_K` x `Q8_1` (`1` row per plane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q5k_soa_q8_1_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = cols_u / 32usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let sub_base = row * n_sub;
        let mut s_idx = lane;
        while s_idx < n_sub {
            let idx = sub_base + s_idx;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xq_lo = x_qs[s_idx * 2usize];
            let xq_hi = x_qs[s_idx * 2usize + 1usize];
            let xd = x_scales[s_idx];

            let mut isum = 0i32;
            let mut xsum = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let hb = qh_w >> ((wi * 8usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 1u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 1u32) & 1u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 2u32) & 1u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 3u32) & 1u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 4u32) & 1u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 5u32) & 1u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 6u32) & 1u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 7u32) & 1u32) << 28u32);
                let xw0 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize)
                });
                let xw1 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize + 1usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize + 1usize)
                });
                isum = dp4a(i32::reinterpret(p0), xw0, isum);
                isum = dp4a(i32::reinterpret(p1), xw1, isum);
                xsum = dp4a(ones, xw0, xsum);
                xsum = dp4a(ones, xw1, xsum);
            }
            acc = fma(xd, d * f32::cast_from(isum) - m * f32::cast_from(xsum), acc);
            s_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q5_K` x pre-summed `Q8_1` (`x_sums: &[i32]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q5k_soa_q8_1_sums_b1_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_sub = cols_u / 32usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let sub_base = row * n_sub;
        let mut s_idx = lane;
        while s_idx < n_sub {
            let idx = sub_base + s_idx;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xq_lo = x_qs[s_idx * 2usize];
            let xq_hi = x_qs[s_idx * 2usize + 1usize];
            let xd = x_scales[s_idx];
            let xsum = x_sums[s_idx];

            let mut isum = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let hb = qh_w >> ((wi * 8usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 1u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 1u32) & 1u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 2u32) & 1u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 3u32) & 1u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 4u32) & 1u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 5u32) & 1u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 6u32) & 1u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 7u32) & 1u32) << 28u32);
                let xw0 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize)
                });
                let xw1 = i32::reinterpret(if wi < 2usize {
                    xq_lo.extract(wi * 2usize + 1usize)
                } else {
                    xq_hi.extract((wi - 2usize) * 2usize + 1usize)
                });
                isum = dp4a(i32::reinterpret(p0), xw0, isum);
                isum = dp4a(i32::reinterpret(p1), xw1, isum);
            }
            acc = fma(xd, d * f32::cast_from(isum) - m * f32::cast_from(xsum), acc);
            s_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa_q8_1_sums_b1(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q5k_soa_q8_1_sums_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_soa_q8_1_b1(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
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
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q5k_soa_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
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
