use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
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
    if (2..=8).contains(&batch)
        && crate::kernels::cuda::try_gemv_q6k_soa_batch_dp4a_cuda(
            dev, ql, qh, scales, x, out, rows, cols, batch,
        )
    {
        return;
    }
    let compact = q6k_soa_is_compact(scales.len, rows, cols);
    if batch == 1
        && super::metal_rpp1::try_gemv_q6k_metal_rpp1(
            dev, ql, qh, scales, x, out, rows, cols, compact,
        )
    {
        return;
    }
    let is_adreno_w64 = dev.profile.family == crate::core::TargetFamily::QualcommAdreno
        && dev.profile.plane_dim >= 64;
    let min_row4_rows = if is_adreno_w64 {
        1024
    } else if dev.profile.plane_dim >= 64 {
        2048
    } else {
        64
    };
    let allow_row4 = !dev.supports_f16
        || is_adreno_w64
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
        let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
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
#[cube]
fn q6k_q8_1_sub16_dot_words(qw0: u32, qw1: u32, qh_w: u32, xq: Vector<u32, Const<4>>) -> i32 {
    let mut isum = 0i32;
    let p00 = (qw0 & 0x0Fu32)
        | ((qh_w & 3u32) << 4u32)
        | (((qw0 >> 4u32) & 0x0Fu32) << 8u32)
        | (((qh_w >> 2u32) & 3u32) << 12u32)
        | (((qw0 >> 8u32) & 0x0Fu32) << 16u32)
        | (((qh_w >> 4u32) & 3u32) << 20u32)
        | (((qw0 >> 12u32) & 0x0Fu32) << 24u32)
        | (((qh_w >> 6u32) & 3u32) << 28u32);
    let p01 = ((qw0 >> 16u32) & 0x0Fu32)
        | (((qh_w >> 8u32) & 3u32) << 4u32)
        | (((qw0 >> 20u32) & 0x0Fu32) << 8u32)
        | (((qh_w >> 10u32) & 3u32) << 12u32)
        | (((qw0 >> 24u32) & 0x0Fu32) << 16u32)
        | (((qh_w >> 12u32) & 3u32) << 20u32)
        | (((qw0 >> 28u32) & 0x0Fu32) << 24u32)
        | (((qh_w >> 14u32) & 3u32) << 28u32);
    isum = dp4a(
        i32::reinterpret(p00),
        i32::reinterpret(xq.extract(0usize)),
        isum,
    );
    isum = dp4a(
        i32::reinterpret(p01),
        i32::reinterpret(xq.extract(1usize)),
        isum,
    );

    let hb = qh_w >> 16u32;
    let p10 = (qw1 & 0x0Fu32)
        | ((hb & 3u32) << 4u32)
        | (((qw1 >> 4u32) & 0x0Fu32) << 8u32)
        | (((hb >> 2u32) & 3u32) << 12u32)
        | (((qw1 >> 8u32) & 0x0Fu32) << 16u32)
        | (((hb >> 4u32) & 3u32) << 20u32)
        | (((qw1 >> 12u32) & 0x0Fu32) << 24u32)
        | (((hb >> 6u32) & 3u32) << 28u32);
    let p11 = ((qw1 >> 16u32) & 0x0Fu32)
        | (((hb >> 8u32) & 3u32) << 4u32)
        | (((qw1 >> 20u32) & 0x0Fu32) << 8u32)
        | (((hb >> 10u32) & 3u32) << 12u32)
        | (((qw1 >> 24u32) & 0x0Fu32) << 16u32)
        | (((hb >> 12u32) & 3u32) << 20u32)
        | (((qw1 >> 28u32) & 0x0Fu32) << 24u32)
        | (((hb >> 14u32) & 3u32) << 28u32);
    isum = dp4a(
        i32::reinterpret(p10),
        i32::reinterpret(xq.extract(2usize)),
        isum,
    );
    dp4a(
        i32::reinterpret(p11),
        i32::reinterpret(xq.extract(3usize)),
        isum,
    )
}

#[cube]
fn q6k_q8_1_sub16_dot(ql: &[u32], ql_off: usize, qh_w: u32, xq: Vector<u32, Const<4>>) -> i32 {
    q6k_q8_1_sub16_dot_words(ql[ql_off], ql[ql_off + 1usize], qh_w, xq)
}

#[cube]
fn q8_1_vec4_sum(xq: Vector<u32, Const<4>>) -> i32 {
    let ones = 0x0101_0101i32;
    let mut s = 0i32;
    #[unroll]
    for i in 0..4usize {
        s = dp4a(ones, i32::reinterpret(xq.extract(i)), s);
    }
    s
}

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
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blk32 = cols_u / 32usize;
    let n_sub = n_blk32 * 2usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };

    let mut acc = 0.0f32;
    if row < rows_u {
        let qh_base = row * n_sub;
        let sc_base = row * sc_row;
        let ql_base = row * (n_sub * 2usize);
        let mut b = lane;
        while b < n_blk32 {
            let (d0, d1) = if compact {
                unpack_q6k_compact_pair(scales, sc_base + (b >> 3usize) * 5usize, b & 7usize)
            } else {
                let sc_w = scales[sc_base + b];
                (unpack_f16_lo(sc_w), unpack_f16_hi(sc_w))
            };
            let xd = x_scales[b];
            let xq0 = x_qs[b * 2usize];
            let xq1 = x_qs[b * 2usize + 1usize];
            let xsum0 = q8_1_vec4_sum(xq0);
            let xsum1 = q8_1_vec4_sum(xq1);

            let s0 = b * 2usize;
            let isum0 = q6k_q8_1_sub16_dot(ql, ql_base + s0 * 2usize, qh[qh_base + s0], xq0);
            let s1 = s0 + 1usize;
            let isum1 = q6k_q8_1_sub16_dot(ql, ql_base + s1 * 2usize, qh[qh_base + s1], xq1);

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

/// Row-Pair (`2 rows/plane`) UMA-SoA `Q6_K x Q8_1` `dp4a` GEMV (`batch == 1`) with coalesced
/// 128-bit `vec4<u32>` `ql` loads and 64-bit `vec2<u32>` `qh` loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_q8_1_row_pair_b1_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blk32 = cols_u >> 5usize;
    let sc_row = (cols_u >> 8usize) * if compact { 5usize } else { 8usize };

    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let blk0_base = row0 * n_blk32;
        let blk1_base = select(has_r1, row1 * n_blk32, blk0_base);
        let sc0_base = row0 * sc_row;
        let sc1_base = select(has_r1, row1 * sc_row, sc0_base);

        let mut b = lane;
        while b < n_blk32 {
            let xd = x_scales[b];
            let xq0 = x_qs[b << 1usize];
            let xq1 = x_qs[(b << 1usize) + 1usize];
            let xsum0_32 = 32i32 * q8_1_vec4_sum(xq0);
            let xsum1_32 = 32i32 * q8_1_vec4_sum(xq1);

            let ql0 = ql[blk0_base + b];
            let qh0 = qh[blk0_base + b];
            let ql1 = ql[blk1_base + b];
            let qh1 = qh[blk1_base + b];

            let isum00 = q6k_q8_1_sub16_dot_words(
                ql0.extract(0usize),
                ql0.extract(1usize),
                qh0.extract(0usize),
                xq0,
            );
            let isum01 = q6k_q8_1_sub16_dot_words(
                ql0.extract(2usize),
                ql0.extract(3usize),
                qh0.extract(1usize),
                xq1,
            );
            let isum10 = q6k_q8_1_sub16_dot_words(
                ql1.extract(0usize),
                ql1.extract(1usize),
                qh1.extract(0usize),
                xq0,
            );
            let isum11 = q6k_q8_1_sub16_dot_words(
                ql1.extract(2usize),
                ql1.extract(3usize),
                qh1.extract(1usize),
                xq1,
            );

            let (d00, d01, d10, d11) = if compact {
                let sb_off = (b >> 3usize) * 5usize;
                let pair_idx = b & 7usize;
                let (a0, a1) = unpack_q6k_compact_pair(scales, sc0_base + sb_off, pair_idx);
                let (b0, b1) = unpack_q6k_compact_pair(scales, sc1_base + sb_off, pair_idx);
                (a0, a1, b0, b1)
            } else {
                let sc0 = scales[sc0_base + b];
                let sc1 = scales[sc1_base + b];
                (
                    unpack_f16_lo(sc0),
                    unpack_f16_hi(sc0),
                    unpack_f16_lo(sc1),
                    unpack_f16_hi(sc1),
                )
            };

            let v0 =
                d00 * f32::cast_from(isum00 - xsum0_32) + d01 * f32::cast_from(isum01 - xsum1_32);
            let v1 =
                d10 * f32::cast_from(isum10 - xsum0_32) + d11 * f32::cast_from(isum11 - xsum1_32);
            acc0 = fma(xd, v0, acc0);
            acc1 = fma(xd, v1, acc1);
            b += stride;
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

/// Subgroup-16 (`CubeDim = 64`, 4 logical Wave16s x 2 rows = 8 rows/WG) coalesced `vec4`/`vec2`
/// `Q6_K x Q8_1` `dp4a` GEMV for Intel Xe (`plane_size_min >= 16`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_q8_1_w16_row_pair_b1_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid >> 4usize;
    let lane = tid & 15usize;
    let n_sub16 = (CUBE_DIM_X as usize) >> 4usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blk32 = cols_u >> 5usize;
    let sc_row = (cols_u >> 8usize) * if compact { 5usize } else { 8usize };

    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let blk0_base = row0 * n_blk32;
        let blk1_base = select(has_r1, row1 * n_blk32, blk0_base);
        let sc0_base = row0 * sc_row;
        let sc1_base = select(has_r1, row1 * sc_row, sc0_base);

        let mut b = lane;
        while b < n_blk32 {
            let xd = x_scales[b];
            let xq0 = x_qs[b << 1usize];
            let xq1 = x_qs[(b << 1usize) + 1usize];
            let xsum0_32 = 32i32 * q8_1_vec4_sum(xq0);
            let xsum1_32 = 32i32 * q8_1_vec4_sum(xq1);

            let ql0 = ql[blk0_base + b];
            let qh0 = qh[blk0_base + b];
            let ql1 = ql[blk1_base + b];
            let qh1 = qh[blk1_base + b];

            let isum00 = q6k_q8_1_sub16_dot_words(
                ql0.extract(0usize),
                ql0.extract(1usize),
                qh0.extract(0usize),
                xq0,
            );
            let isum01 = q6k_q8_1_sub16_dot_words(
                ql0.extract(2usize),
                ql0.extract(3usize),
                qh0.extract(1usize),
                xq1,
            );
            let isum10 = q6k_q8_1_sub16_dot_words(
                ql1.extract(0usize),
                ql1.extract(1usize),
                qh1.extract(0usize),
                xq0,
            );
            let isum11 = q6k_q8_1_sub16_dot_words(
                ql1.extract(2usize),
                ql1.extract(3usize),
                qh1.extract(1usize),
                xq1,
            );

            let (d00, d01, d10, d11) = if compact {
                let sb_off = (b >> 3usize) * 5usize;
                let pair_idx = b & 7usize;
                let (a0, a1) = unpack_q6k_compact_pair(scales, sc0_base + sb_off, pair_idx);
                let (b0, b1) = unpack_q6k_compact_pair(scales, sc1_base + sb_off, pair_idx);
                (a0, a1, b0, b1)
            } else {
                let sc0 = scales[sc0_base + b];
                let sc1 = scales[sc1_base + b];
                (
                    unpack_f16_lo(sc0),
                    unpack_f16_hi(sc0),
                    unpack_f16_lo(sc1),
                    unpack_f16_hi(sc1),
                )
            };

            let v0 =
                d00 * f32::cast_from(isum00 - xsum0_32) + d01 * f32::cast_from(isum01 - xsum1_32);
            let v1 =
                d10 * f32::cast_from(isum10 - xsum0_32) + d11 * f32::cast_from(isum11 - xsum1_32);
            acc0 = fma(xd, v0, acc0);
            acc1 = fma(xd, v1, acc1);
            b += 16usize;
        }
    }
    let s0 = crate::kernels::deltanet::shuffle_sum_16(acc0);
    let s1 = crate::kernels::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && has_r0 {
        out[row0] = s0;
        if has_r1 {
            out[row1] = s1;
        }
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
    let compact = q6k_soa_is_compact(scales.len, rows, cols);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if !compact
        && std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some()
        && crate::kernels::hiprtc::try_gemv_q6k_soa_q8_1_sdot4(
            dev, ql, qh, scales, x_qs, x_scales, out, rows, cols,
        )
    {
        return;
    }
    let vec_aligned = ql.len.is_multiple_of(4) && qh.len.is_multiple_of(2);
    if vec_aligned
        && dev.profile.family == crate::core::TargetFamily::IntelGpu
        && dev.profile.plane_dim == 16
        && dev.plane_size_min >= 16
        && rows >= 128
        && crate::kernels::tunables::gemv_wpg_override().is_none()
    {
        let total_cubes = (rows as u32).div_ceil(8).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_q6k_soa_q8_1_w16_row_pair_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(64),
                ql.as_vec4_arg(),
                qh.as_vec2_arg(),
                scales.as_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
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
    let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
    let use_row_pair =
        vec_aligned && rows >= 128 && dev.profile.family != crate::core::TargetFamily::Cpu;
    if use_row_pair {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q6k_soa_q8_1_row_pair_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                ql.as_vec4_arg(),
                qh.as_vec2_arg(),
                scales.as_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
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
            compact,
        );
    }
    dev.record_launch();
}
