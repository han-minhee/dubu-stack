use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{read_f16_haligned, read_u32_haligned, sign_ext_i8_f32};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{
    q6k_soa_is_compact, unpack_q6k_compact_pair, unpack_q6k_compact_sub,
};

/// Row-Quad UMA-SoA `Q6_K` GEMV (`batch == 1`) using 128-bit `vec4` loads and factored `d`/`32*x_sum`.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q6k_soa_row4_b1_vec4_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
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
    let sc_row = blocks_per_row * if compact { 5usize } else { 8usize };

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
        let r0_sc = row0 * sc_row;
        let r1_sc = select(has_r1, row1 * sc_row, r0_sc);
        let r2_sc = select(has_r2, row2 * sc_row, r0_sc);
        let r3_sc = select(has_r3, row3 * sc_row, r0_sc);
        let r0_qh = r0_v * 2usize;
        let r1_qh = r1_v * 2usize;
        let r2_qh = r2_v * 2usize;
        let r3_qh = r3_v * 2usize;

        let mut v_idx = lane;
        while v_idx < v_end {
            let (s00, s01, s10, s11, s20, s21, s30, s31) = if compact {
                let sb = v_idx >> 3usize;
                let pair_idx = v_idx & 7usize;
                let (a0, a1) = unpack_q6k_compact_pair(scales, r0_sc + sb * 5usize, pair_idx);
                let (b0, b1) = unpack_q6k_compact_pair(scales, r1_sc + sb * 5usize, pair_idx);
                let (c0, c1) = unpack_q6k_compact_pair(scales, r2_sc + sb * 5usize, pair_idx);
                let (d0, d1) = unpack_q6k_compact_pair(scales, r3_sc + sb * 5usize, pair_idx);
                (a0, a1, b0, b1, c0, c1, d0, d1)
            } else {
                let sc0 = scales[r0_sc + v_idx];
                let sc1 = scales[r1_sc + v_idx];
                let sc2 = scales[r2_sc + v_idx];
                let sc3 = scales[r3_sc + v_idx];
                (
                    unpack_f16_lo(sc0),
                    unpack_f16_hi(sc0),
                    unpack_f16_lo(sc1),
                    unpack_f16_hi(sc1),
                    unpack_f16_lo(sc2),
                    unpack_f16_hi(sc2),
                    unpack_f16_lo(sc3),
                    unpack_f16_hi(sc3),
                )
            };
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
                let d0 = select(half == 0usize, s00, s01);
                let d1 = select(half == 0usize, s10, s11);
                let d2 = select(half == 0usize, s20, s21);
                let d3 = select(half == 0usize, s30, s31);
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
pub(crate) fn gemv_q6k_soa_row_pair_b1_vec4_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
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
    let sc_row = blocks_per_row * if compact { 5usize } else { 8usize };

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let r0_v = row0 * v_end;
        let r1_v = select(has_r1, row1 * v_end, r0_v);
        let r0_sc = row0 * sc_row;
        let r1_sc = select(has_r1, row1 * sc_row, r0_sc);
        let r0_qh = row0 * v_end * 2usize;
        let r1_qh = select(has_r1, row1 * v_end * 2usize, r0_qh);

        let mut v_idx = lane;
        while v_idx < v_end {
            let (s00, s01, s10, s11) = if compact {
                let sb = v_idx >> 3usize;
                let pair_idx = v_idx & 7usize;
                let (a0, a1) = unpack_q6k_compact_pair(scales, r0_sc + sb * 5usize, pair_idx);
                let (b0, b1) = unpack_q6k_compact_pair(scales, r1_sc + sb * 5usize, pair_idx);
                (a0, a1, b0, b1)
            } else {
                let sc0 = scales[r0_sc + v_idx];
                let sc1 = scales[r1_sc + v_idx];
                (
                    unpack_f16_lo(sc0),
                    unpack_f16_hi(sc0),
                    unpack_f16_lo(sc1),
                    unpack_f16_hi(sc1),
                )
            };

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
pub(crate) fn gemv_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let n_sub = blocks_per_row * 16usize;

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
        let sc_base = row * blocks_per_row * if compact { 5usize } else { 8usize };
        let ql_base = row * (n_sub * 2usize);
        let mut s_idx = lane;
        while s_idx < n_sub {
            let d = if compact {
                unpack_q6k_compact_sub(
                    scales,
                    sc_base + (s_idx >> 4usize) * 5usize,
                    s_idx & 15usize,
                )
            } else {
                let sc_w = scales[sc_base + s_idx / 2usize];
                select(
                    (s_idx % 2usize) == 0usize,
                    unpack_f16_lo(sc_w),
                    unpack_f16_hi(sc_w),
                )
            };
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
pub fn gemv_q6k_soa(
    dev: &Device,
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
    let compact = q6k_soa_is_compact(scales.len, rows, cols);
    if batch == 1
        && super::metal_rpp1::try_gemv_q6k_metal_rpp1(
            dev, ql, qh, scales, x, out, rows, cols, compact,
        )
    {
        return;
    }
    let min_row4_rows = if dev.profile.plane_dim >= 64 {
        2048
    } else {
        64
    };
    let allow_row4 = !dev.supports_f16
        || (dev.profile.backend_name == "metal-native" && {
            static R4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *R4.get_or_init(|| {
                std::env::var("DUBU_METAL_Q6K_ROW4")
                    .ok()
                    .as_deref()
                    .is_some_and(|v| v.trim() == "1")
            })
        });
    if batch == 1
        && rows >= min_row4_rows
        && allow_row4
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
                compact,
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
                compact,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 2 && !dev.supports_f16 && cols >= 256 && x.len.is_multiple_of(4) {
        crate::kernels::gemm::gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, rows, cols);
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
            compact,
        );
    }
    dev.record_launch();
}
/// Hardware `dp4a` `B=1` GEMV for compact raw GGML `Q6_K` (`210 B/sb`, `cols % 512 == 0`).
/// Saves 6.3% DRAM bytes vs `Q6KSoA` (`224 B/sb`) and packs 4 6-bit weights in 3 bitwise ops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_direct_q8_1_b1_kernel(
    raw_u32: &[u32],
    x_qs: &[u32],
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
    let blocks_per_row = cols_u / 256usize;
    let row_bytes = blocks_per_row * 210usize;
    let n_chunks = blocks_per_row * 16usize; // 2 halves x 8 u32-groups (l = 4*g)
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_byte_base = row * row_bytes;
        let mut c_idx = lane;
        while c_idx < n_chunks {
            let sb = c_idx / 16usize;
            let rem = c_idx % 16usize;
            let half = rem / 8usize;
            let g = rem % 8usize;
            let sb_off = row_byte_base + sb * 210usize;
            let d = read_f16_haligned(raw_u32, sb_off + 208usize);
            let sc_word0 = read_u32_haligned(raw_u32, sb_off + 192usize + half * 8usize);
            let sc_word1 = read_u32_haligned(raw_u32, sb_off + 192usize + half * 8usize + 4usize);
            let sc_bi = (g / 4usize) as u32;
            let sc0 = sign_ext_i8_f32(sc_word0, sc_bi);
            let sc1 = sign_ext_i8_f32(sc_word0, sc_bi + 2u32);
            let sc2 = sign_ext_i8_f32(sc_word1, sc_bi);
            let sc3 = sign_ext_i8_f32(sc_word1, sc_bi + 2u32);

            let ql_off0 = sb_off + half * 64usize + g * 4usize;
            let ql_w0 = read_u32_haligned(raw_u32, ql_off0);
            let ql_w1 = read_u32_haligned(raw_u32, ql_off0 + 32usize);
            let qh_w = read_u32_haligned(raw_u32, sb_off + 128usize + half * 32usize + g * 4usize);

            let q0 = (ql_w0 & 0x0F0F_0F0Fu32) | ((qh_w & 0x0303_0303u32) << 4u32);
            let q1 = (ql_w1 & 0x0F0F_0F0Fu32) | (((qh_w >> 2u32) & 0x0303_0303u32) << 4u32);
            let q2 =
                ((ql_w0 >> 4u32) & 0x0F0F_0F0Fu32) | (((qh_w >> 4u32) & 0x0303_0303u32) << 4u32);
            let q3 =
                ((ql_w1 >> 4u32) & 0x0F0F_0F0Fu32) | (((qh_w >> 6u32) & 0x0303_0303u32) << 4u32);

            let b32_base = sb * 8usize + half * 4usize;
            let xq0 = i32::reinterpret(x_qs[b32_base * 8usize + g]);
            let xq1 = i32::reinterpret(x_qs[(b32_base + 1usize) * 8usize + g]);
            let xq2 = i32::reinterpret(x_qs[(b32_base + 2usize) * 8usize + g]);
            let xq3 = i32::reinterpret(x_qs[(b32_base + 3usize) * 8usize + g]);

            let t0 = x_scales[b32_base]
                * sc0
                * f32::cast_from(
                    dp4a(i32::reinterpret(q0), xq0, 0i32) - 32i32 * dp4a(ones, xq0, 0i32),
                );
            let t1 = x_scales[b32_base + 1usize]
                * sc1
                * f32::cast_from(
                    dp4a(i32::reinterpret(q1), xq1, 0i32) - 32i32 * dp4a(ones, xq1, 0i32),
                );
            let t2 = x_scales[b32_base + 2usize]
                * sc2
                * f32::cast_from(
                    dp4a(i32::reinterpret(q2), xq2, 0i32) - 32i32 * dp4a(ones, xq2, 0i32),
                );
            let t3 = x_scales[b32_base + 3usize]
                * sc3
                * f32::cast_from(
                    dp4a(i32::reinterpret(q3), xq3, 0i32) - 32i32 * dp4a(ones, xq3, 0i32),
                );
            acc = fma(d, t0 + t1 + t2 + t3, acc);
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
/// Launch compact raw GGML `Q6_K` (`210 B/sb`) `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_direct_q8_1_b1(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    debug_assert!(
        dev.supports_native_dp4a
            && dev.supports_f16
            && cols >= 512
            && cols.is_multiple_of(512)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q6k_direct_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_arg(),
            x_qs.as_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
/// Scalar `f32` fallback GEMV for compact raw GGML `Q6_K` (`210 B/sb`, `batch in 1..=8`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_direct_kernel(
    raw_u32: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let row_bytes = blocks_per_row * 210usize;
    let n_quads = blocks_per_row * 64usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;
    if row < rows_u {
        let row_byte_base = row * row_bytes;
        let mut idx = lane;
        while idx < n_quads {
            let sb = idx / 64usize;
            let rem = idx % 64usize;
            let half = rem / 32usize;
            let l = rem % 32usize;
            let sb_off = row_byte_base + sb * 210usize;
            let d = read_f16_haligned(raw_u32, sb_off + 208usize);
            let ql_b0 = read_u8_byte_offset(raw_u32, sb_off + half * 64usize + l);
            let ql_b1 = read_u8_byte_offset(raw_u32, sb_off + half * 64usize + l + 32usize);
            let qh_b = read_u8_byte_offset(raw_u32, sb_off + 128usize + half * 32usize + l);

            let sc_off = sb_off + 192usize + half * 8usize;
            let sc_word0 = read_u32_haligned(raw_u32, sc_off);
            let sc_word1 = read_u32_haligned(raw_u32, sc_off + 4usize);
            let sc_bi = (l / 16usize) as u32;
            let sc0 = sign_ext_i8_f32(sc_word0, sc_bi);
            let sc1 = sign_ext_i8_f32(sc_word0, sc_bi + 2u32);
            let sc2 = sign_ext_i8_f32(sc_word1, sc_bi);
            let sc3 = sign_ext_i8_f32(sc_word1, sc_bi + 2u32);

            let w0 =
                d * sc0 * (f32::cast_from((ql_b0 & 0x0Fu32) | ((qh_b & 3u32) << 4u32)) - 32.0f32);
            let w1 = d
                * sc1
                * (f32::cast_from((ql_b1 & 0x0Fu32) | (((qh_b >> 2u32) & 3u32) << 4u32)) - 32.0f32);
            let w2 = d
                * sc2
                * (f32::cast_from((ql_b0 >> 4u32) | (((qh_b >> 4u32) & 3u32) << 4u32)) - 32.0f32);
            let w3 = d
                * sc3
                * (f32::cast_from((ql_b1 >> 4u32) | (((qh_b >> 6u32) & 3u32) << 4u32)) - 32.0f32);

            let k0 = sb * 256usize + half * 128usize + l;
            if batch > 0u32 {
                acc0 = fma(
                    w3,
                    x[k0 + 96usize],
                    fma(
                        w2,
                        x[k0 + 64usize],
                        fma(w1, x[k0 + 32usize], fma(w0, x[k0], acc0)),
                    ),
                );
            }
            if batch > 1u32 {
                let xb = cols_u + k0;
                acc1 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc1)),
                    ),
                );
            }
            if batch > 2u32 {
                let xb = 2usize * cols_u + k0;
                acc2 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc2)),
                    ),
                );
            }
            if batch > 3u32 {
                let xb = 3usize * cols_u + k0;
                acc3 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc3)),
                    ),
                );
            }
            if batch > 4u32 {
                let xb = 4usize * cols_u + k0;
                acc4 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc4)),
                    ),
                );
            }
            if batch > 5u32 {
                let xb = 5usize * cols_u + k0;
                acc5 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc5)),
                    ),
                );
            }
            if batch > 6u32 {
                let xb = 6usize * cols_u + k0;
                acc6 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc6)),
                    ),
                );
            }
            if batch > 7u32 {
                let xb = 7usize * cols_u + k0;
                acc7 = fma(
                    w3,
                    x[xb + 96usize],
                    fma(
                        w2,
                        x[xb + 64usize],
                        fma(w1, x[xb + 32usize], fma(w0, x[xb], acc7)),
                    ),
                );
            }
            idx += stride;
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
pub fn gemv_q6k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch) && cols.is_multiple_of(512));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q6k_direct_kernel::launch_unchecked(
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
/// Hardware `dp4a` `B=1` GEMV for UMA-SoA `Q6_K` x `Q8_1` (`1` row per plane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_q8_1_b1_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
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
    let n_blk32 = cols_u / 32usize;
    let n_sub = n_blk32 * 2usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let qh_base = row * n_sub;
        let sc_base = row * n_blk32;
        let ql_base = row * (n_sub * 2usize);
        let mut b = lane;
        while b < n_blk32 {
            let sc_w = scales[sc_base + b];
            let d0 = unpack_f16_lo(sc_w);
            let d1 = unpack_f16_hi(sc_w);
            let xd = x_scales[b];
            let xq0 = x_qs[b * 2usize];
            let xq1 = x_qs[b * 2usize + 1usize];

            // First 16-element sub-block (s0 = 2*b)
            let s0 = b * 2usize;
            let qh0 = qh[qh_base + s0];
            let mut isum0 = 0i32;
            let mut xsum0 = 0i32;
            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s0 * 2usize + wi];
                let hb = qh0 >> ((wi * 16usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 3u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 2u32) & 3u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 4u32) & 3u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 6u32) & 3u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 8u32) & 3u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 10u32) & 3u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 12u32) & 3u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 14u32) & 3u32) << 28u32);
                let xw0 = i32::reinterpret(xq0.extract(wi * 2usize));
                let xw1 = i32::reinterpret(xq0.extract(wi * 2usize + 1usize));
                isum0 = dp4a(i32::reinterpret(p0), xw0, isum0);
                isum0 = dp4a(i32::reinterpret(p1), xw1, isum0);
                xsum0 = dp4a(ones, xw0, xsum0);
                xsum0 = dp4a(ones, xw1, xsum0);
            }

            // Second 16-element sub-block (s1 = 2*b + 1)
            let s1 = s0 + 1usize;
            let qh1 = qh[qh_base + s1];
            let mut isum1 = 0i32;
            let mut xsum1 = 0i32;
            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s1 * 2usize + wi];
                let hb = qh1 >> ((wi * 16usize) as u32);
                let p0 = (qw & 0x0Fu32)
                    | ((hb & 3u32) << 4u32)
                    | (((qw >> 4u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 2u32) & 3u32) << 12u32)
                    | (((qw >> 8u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 4u32) & 3u32) << 20u32)
                    | (((qw >> 12u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 6u32) & 3u32) << 28u32);
                let p1 = ((qw >> 16u32) & 0x0Fu32)
                    | (((hb >> 8u32) & 3u32) << 4u32)
                    | (((qw >> 20u32) & 0x0Fu32) << 8u32)
                    | (((hb >> 10u32) & 3u32) << 12u32)
                    | (((qw >> 24u32) & 0x0Fu32) << 16u32)
                    | (((hb >> 12u32) & 3u32) << 20u32)
                    | (((qw >> 28u32) & 0x0Fu32) << 24u32)
                    | (((hb >> 14u32) & 3u32) << 28u32);
                let xw0 = i32::reinterpret(xq1.extract(wi * 2usize));
                let xw1 = i32::reinterpret(xq1.extract(wi * 2usize + 1usize));
                isum1 = dp4a(i32::reinterpret(p0), xw0, isum1);
                isum1 = dp4a(i32::reinterpret(p1), xw1, isum1);
                xsum1 = dp4a(ones, xw0, xsum1);
                xsum1 = dp4a(ones, xw1, xsum1);
            }

            let v0 = d0 * f32::cast_from(isum0 - 32i32 * xsum0);
            let v1 = d1 * f32::cast_from(isum1 - 32i32 * xsum1);
            acc = fma(xd, v0 + v1, acc);
            b += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_soa_q8_1_b1(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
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
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q6k_soa_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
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
