use super::super::*;
use crate::backend::{Device, GpuBuffer};
use crate::fp16_util::{unpack_f16_hi, unpack_f16_lo};

/// Direct GGML `Q4_K` GEMV without SoA repacking (144-byte unaligned super-blocks,
/// on-the-fly 6-bit scale decoding). Used for apples-to-apples benchmarking vs `gemv_q4k_soa`.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_direct_kernel(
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
pub fn gemv_q4k_direct(
    dev: &Device,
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
/// Decode `(sc0, m0, sc1, m1)` 6-bit scale/min pairs for chunk `0..4` of a raw GGML `Q4_K` block (branchless).
#[cube]
fn decode_q4k_direct_scales(sw0: u32, sw1: u32, sw2: u32, chunk: usize) -> (u32, u32, u32, u32) {
    let is_hi = chunk >= 2usize;
    let sh = ((chunk & 1usize) * 16usize) as u32;
    let s0_lo = (sw0 >> sh) & 63u32;
    let m0_lo = (sw1 >> sh) & 63u32;
    let s1_lo = (sw0 >> (sh + 8u32)) & 63u32;
    let m1_lo = (sw1 >> (sh + 8u32)) & 63u32;
    let sw2_h = sw2 >> sh;
    let s0_hi = (sw2_h & 0x0Fu32) | (((sw0 >> (sh + 6u32)) & 3u32) << 4u32);
    let m0_hi = ((sw2_h >> 4u32) & 0x0Fu32) | (((sw1 >> (sh + 6u32)) & 3u32) << 4u32);
    let s1_hi = ((sw2_h >> 8u32) & 0x0Fu32) | (((sw0 >> (sh + 14u32)) & 3u32) << 4u32);
    let m1_hi = ((sw2_h >> 12u32) & 0x0Fu32) | (((sw1 >> (sh + 14u32)) & 3u32) << 4u32);
    (
        select(is_hi, s0_hi, s0_lo),
        select(is_hi, m0_hi, m0_lo),
        select(is_hi, s1_hi, s1_lo),
        select(is_hi, m1_hi, m1_lo),
    )
}
/// Hardware `dp4a` `B=1` GEMV for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>` per 256-weight super-block,
/// `1` row per plane, 1 full 64-weight chunk per lane). Cuts `hdr`/scale loads and float conversions in half.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_b1_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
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
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;
    let ones = 0x0101_0101i32;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_v_base = row * sb_row_v4;
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_base = row_v_base + b_idx * 9usize;
            let hdr = raw_v4[sb_base];
            let qv0 = raw_v4[sb_base + 1usize + chunk * 2usize];
            let qv1 = raw_v4[sb_base + 2usize + chunk * 2usize];
            let d = unpack_f16_lo(hdr.extract(0usize));
            let dmin = unpack_f16_hi(hdr.extract(0usize));
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales(
                hdr.extract(1usize),
                hdr.extract(2usize),
                hdr.extract(3usize),
                chunk,
            );
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);

            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];

            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            let mut sum_lo = 0i32;
            let mut sum_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw0 = qv0.extract(wi);
                let xl0 = i32::reinterpret(xq_lo0.extract(wi));
                let xh0 = i32::reinterpret(xq_hi0.extract(wi));
                dot_lo = dp4a(i32::reinterpret(qw0 & 0x0F0F_0F0Fu32), xl0, dot_lo);
                dot_hi = dp4a(
                    i32::reinterpret((qw0 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh0,
                    dot_hi,
                );
                sum_lo = dp4a(ones, xl0, sum_lo);
                sum_hi = dp4a(ones, xh0, sum_hi);
            }
            #[unroll]
            for wi in 0..4usize {
                let qw1 = qv1.extract(wi);
                let xl1 = i32::reinterpret(xq_lo1.extract(wi));
                let xh1 = i32::reinterpret(xq_hi1.extract(wi));
                dot_lo = dp4a(i32::reinterpret(qw1 & 0x0F0F_0F0Fu32), xl1, dot_lo);
                dot_hi = dp4a(
                    i32::reinterpret((qw1 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh1,
                    dot_hi,
                );
                sum_lo = dp4a(ones, xl1, sum_lo);
                sum_hi = dp4a(ones, xh1, sum_hi);
            }
            acc = fma(
                x_s_lo,
                d0 * f32::cast_from(dot_lo) - min0 * f32::cast_from(sum_lo),
                acc,
            );
            acc = fma(
                x_s_hi,
                d1 * f32::cast_from(dot_hi) - min1 * f32::cast_from(sum_hi),
                acc,
            );
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
/// Hardware `dp4a` `B=1` GEMV for raw GGML `Q4_K` x pre-summed `Q8_1` (`x_sums: &[i32]`).
/// Eliminates all `dp4a(ones, x, sum)` instructions inside the row loop.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_sums_b1_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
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
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_v_base = row * sb_row_v4;
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_base = row_v_base + b_idx * 9usize;
            let hdr = raw_v4[sb_base];
            let qv0 = raw_v4[sb_base + 1usize + chunk * 2usize];
            let qv1 = raw_v4[sb_base + 2usize + chunk * 2usize];
            let d = unpack_f16_lo(hdr.extract(0usize));
            let dmin = unpack_f16_hi(hdr.extract(0usize));
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales(
                hdr.extract(1usize),
                hdr.extract(2usize),
                hdr.extract(3usize),
                chunk,
            );
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);

            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let sum_lo = x_sums[q8_blk_lo];
            let sum_hi = x_sums[q8_blk_hi];

            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let qw0 = qv0.extract(wi);
                dot_lo = dp4a(
                    i32::reinterpret(qw0 & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_lo0.extract(wi)),
                    dot_lo,
                );
                dot_hi = dp4a(
                    i32::reinterpret((qw0 >> 4u32) & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_hi0.extract(wi)),
                    dot_hi,
                );
            }
            #[unroll]
            for wi in 0..4usize {
                let qw1 = qv1.extract(wi);
                dot_lo = dp4a(
                    i32::reinterpret(qw1 & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_lo1.extract(wi)),
                    dot_lo,
                );
                dot_hi = dp4a(
                    i32::reinterpret((qw1 >> 4u32) & 0x0F0F_0F0Fu32),
                    i32::reinterpret(xq_hi1.extract(wi)),
                    dot_hi,
                );
            }
            acc = fma(
                x_s_lo,
                d0 * f32::cast_from(dot_lo) - min0 * f32::cast_from(sum_lo),
                acc,
            );
            acc = fma(
                x_s_hi,
                d1 * f32::cast_from(dot_hi) - min1 * f32::cast_from(sum_hi),
                acc,
            );
            c_idx += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = s;
    }
}
/// Launch raw GGML `Q4_K x Q8_1` (pre-summed) `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_direct_q8_1_sums_b1(
    dev: &Device,
    raw_u32: &GpuBuffer,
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
            && cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q4k_direct_q8_1_sums_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_vec4_arg(),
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
/// Launch raw GGML `Q4_K x Q8_1` `dp4a` GEMV (`batch == 1`, `1 row/plane`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_direct_q8_1_b1(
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
            && cols >= 256
            && cols.is_multiple_of(256)
            && raw_u32.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let desired_cdim = dev.profile.preferred_gemv_cube_dim(rows);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q4k_direct_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            raw_u32.as_vec4_arg(),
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
