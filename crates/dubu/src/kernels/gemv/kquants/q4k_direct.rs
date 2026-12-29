use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo, unpack_f16_pair};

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
#[cube]
fn q4k_direct_word_dot_f32(
    qw: u32,
    x: &[Vector<f32, Const<4>>],
    x_lo_off: usize,
    x_hi_off: usize,
) -> (f32, f32, f32, f32) {
    let xl = x[x_lo_off];
    let xh = x[x_hi_off];
    let b0 = qw & 0xFFu32;
    let b1 = (qw >> 8u32) & 0xFFu32;
    let b2 = (qw >> 16u32) & 0xFFu32;
    let b3 = (qw >> 24u32) & 0xFFu32;
    let x_lo_sum =
        xl.extract(0usize) + xl.extract(1usize) + xl.extract(2usize) + xl.extract(3usize);
    let x_hi_sum =
        xh.extract(0usize) + xh.extract(1usize) + xh.extract(2usize) + xh.extract(3usize);
    let q_dot_lo = f32::cast_from(b0 & 0x0Fu32) * xl.extract(0usize)
        + f32::cast_from(b1 & 0x0Fu32) * xl.extract(1usize)
        + f32::cast_from(b2 & 0x0Fu32) * xl.extract(2usize)
        + f32::cast_from(b3 & 0x0Fu32) * xl.extract(3usize);
    let q_dot_hi = f32::cast_from(b0 >> 4u32) * xh.extract(0usize)
        + f32::cast_from(b1 >> 4u32) * xh.extract(1usize)
        + f32::cast_from(b2 >> 4u32) * xh.extract(2usize)
        + f32::cast_from(b3 >> 4u32) * xh.extract(3usize);
    (q_dot_lo, q_dot_hi, x_lo_sum, x_hi_sum)
}

/// Vectorized `vec4` direct GGML `Q4_K` GEMV (`144 B = 9 x vec4<u32>` per super-block,
/// branchless `decode_q4k_direct_scales`, `unpack_f16_pair`, factored `d * q_dot - min * x_sum`).
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_direct_vec4_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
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
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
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
            let dm = unpack_f16_pair(hdr.extract(0usize));
            let d = dm.extract(0usize);
            let dmin = dm.extract(1usize);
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

            let xv_base = b_idx * 64usize + chunk * 16usize;
            #[unroll]
            for b in 0..batch_u {
                let xb = b * vec4_cols + xv_base;
                let mut q_lo = 0.0f32;
                let mut q_hi = 0.0f32;
                let mut s_lo = 0.0f32;
                let mut s_hi = 0.0f32;
                #[unroll]
                for wi in 0..4usize {
                    let (ql, qh, sl, sh) =
                        q4k_direct_word_dot_f32(qv0.extract(wi), x, xb + wi, xb + 8usize + wi);
                    q_lo += ql;
                    q_hi += qh;
                    s_lo += sl;
                    s_hi += sh;
                    let (ql1, qh1, sl1, sh1) = q4k_direct_word_dot_f32(
                        qv1.extract(wi),
                        x,
                        xb + 4usize + wi,
                        xb + 12usize + wi,
                    );
                    q_lo += ql1;
                    q_hi += qh1;
                    s_lo += sl1;
                    s_hi += sh1;
                }
                acc[b] = fma(
                    d0,
                    q_lo,
                    fma(-min0, s_lo, fma(d1, q_hi, fma(-min1, s_hi, acc[b]))),
                );
            }
            c_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if row < rows_u && UNIT_POS_PLANE == 0u32 {
            out[b * rows_u + row] = sum;
        }
    }
}

/// Vectorized Row-Pair `B=1` direct GGML `Q4_K` GEMV sharing `x` loads and `x_sum` across 2 rows.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q4k_direct_row_pair_b1_vec4_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;

    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let r0_base = row0 * sb_row_v4;
        let r1_base = select(has_r1, row1 * sb_row_v4, r0_base);
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_off = b_idx * 9usize;
            let q0_off = sb_off + 1usize + chunk * 2usize;
            let q1_off = q0_off + 1usize;

            let h0 = raw_v4[r0_base + sb_off];
            let a0 = raw_v4[r0_base + q0_off];
            let a1 = raw_v4[r0_base + q1_off];
            let h1 = raw_v4[r1_base + sb_off];
            let b0 = raw_v4[r1_base + q0_off];
            let b1 = raw_v4[r1_base + q1_off];

            let dm0 = unpack_f16_pair(h0.extract(0usize));
            let (s0a, m0a, s0b, m0b) = decode_q4k_direct_scales(
                h0.extract(1usize),
                h0.extract(2usize),
                h0.extract(3usize),
                chunk,
            );
            let dm1 = unpack_f16_pair(h1.extract(0usize));
            let (s1a, m1a, s1b, m1b) = decode_q4k_direct_scales(
                h1.extract(1usize),
                h1.extract(2usize),
                h1.extract(3usize),
                chunk,
            );

            let xv_base = b_idx * 64usize + chunk * 16usize;
            let mut q0_lo = 0.0f32;
            let mut q0_hi = 0.0f32;
            let mut q1_lo = 0.0f32;
            let mut q1_hi = 0.0f32;
            let mut s_lo = 0.0f32;
            let mut s_hi = 0.0f32;
            #[unroll]
            for wi in 0..4usize {
                let xl0 = x[xv_base + wi];
                let xh0 = x[xv_base + 8usize + wi];
                let wa0 = a0.extract(wi);
                let wb0 = b0.extract(wi);
                s_lo += xl0.extract(0usize)
                    + xl0.extract(1usize)
                    + xl0.extract(2usize)
                    + xl0.extract(3usize);
                s_hi += xh0.extract(0usize)
                    + xh0.extract(1usize)
                    + xh0.extract(2usize)
                    + xh0.extract(3usize);
                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xl0.extract(bi);
                    let xh = xh0.extract(bi);
                    let ba = (wa0 >> sh) & 0xFFu32;
                    let bb = (wb0 >> sh) & 0xFFu32;
                    q0_lo = fma(f32::cast_from(ba & 0x0Fu32), xl, q0_lo);
                    q0_hi = fma(f32::cast_from(ba >> 4u32), xh, q0_hi);
                    q1_lo = fma(f32::cast_from(bb & 0x0Fu32), xl, q1_lo);
                    q1_hi = fma(f32::cast_from(bb >> 4u32), xh, q1_hi);
                }

                let xl1 = x[xv_base + 4usize + wi];
                let xh1 = x[xv_base + 12usize + wi];
                let wa1 = a1.extract(wi);
                let wb1 = b1.extract(wi);
                s_lo += xl1.extract(0usize)
                    + xl1.extract(1usize)
                    + xl1.extract(2usize)
                    + xl1.extract(3usize);
                s_hi += xh1.extract(0usize)
                    + xh1.extract(1usize)
                    + xh1.extract(2usize)
                    + xh1.extract(3usize);
                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xl1.extract(bi);
                    let xh = xh1.extract(bi);
                    let ba = (wa1 >> sh) & 0xFFu32;
                    let bb = (wb1 >> sh) & 0xFFu32;
                    q0_lo = fma(f32::cast_from(ba & 0x0Fu32), xl, q0_lo);
                    q0_hi = fma(f32::cast_from(ba >> 4u32), xh, q0_hi);
                    q1_lo = fma(f32::cast_from(bb & 0x0Fu32), xl, q1_lo);
                    q1_hi = fma(f32::cast_from(bb >> 4u32), xh, q1_hi);
                }
            }
            let d0a = dm0.extract(0usize) * f32::cast_from(s0a);
            let min0a = dm0.extract(1usize) * f32::cast_from(m0a);
            let d0b = dm0.extract(0usize) * f32::cast_from(s0b);
            let min0b = dm0.extract(1usize) * f32::cast_from(m0b);
            acc0 = fma(
                d0a,
                q0_lo,
                fma(-min0a, s_lo, fma(d0b, q0_hi, fma(-min0b, s_hi, acc0))),
            );
            let d1a = dm1.extract(0usize) * f32::cast_from(s1a);
            let min1a = dm1.extract(1usize) * f32::cast_from(m1a);
            let d1b = dm1.extract(0usize) * f32::cast_from(s1b);
            let min1b = dm1.extract(1usize) * f32::cast_from(m1b);
            acc1 = fma(
                d1a,
                q1_lo,
                fma(-min1a, s_lo, fma(d1b, q1_hi, fma(-min1b, s_hi, acc1))),
            );
            c_idx += stride;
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
    if (2..=8).contains(&batch)
        && crate::kernels::cuda::try_gemv_q4k_direct_batch_dp4a_cuda(
            dev, raw_u32, x, out, rows, cols, batch,
        )
    {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if (2..=8).contains(&batch)
        && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
        && crate::kernels::hiprtc::try_gemv_q4k_direct_f32_batch_sdot4(
            dev, raw_u32, x, out, rows, cols, batch,
        )
    {
        return;
    }
    if raw_u32.len.is_multiple_of(4) && x.len.is_multiple_of(4) && cols.is_multiple_of(256) {
        if batch == 1 && rows >= 64 {
            let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
            unsafe {
                gemv_q4k_direct_row_pair_b1_vec4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    raw_u32.as_vec4_arg(),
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
        let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
        unsafe {
            gemv_q4k_direct_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                raw_u32.as_vec4_arg(),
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
/// Hardware `dp4a` `B=1` Row-Pair (`2 rows/plane`) GEMV for raw GGML `Q4_K` x pre-summed `Q8_1`.
/// Shares 64-byte `x_qs`, `x_scales`, and `x_sums` loads across 2 output rows to halve activation traffic.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_sums_row_pair_b1_kernel(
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
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;

    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let r0_base = row0 * sb_row_v4;
        let r1_base = select(has_r1, row1 * sb_row_v4, r0_base);
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_off = b_idx * 9usize;
            let q0_off = sb_off + 1usize + chunk * 2usize;
            let q1_off = q0_off + 1usize;

            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let sum_lo = f32::cast_from(x_sums[q8_blk_lo]);
            let sum_hi = f32::cast_from(x_sums[q8_blk_hi]);

            let h0 = raw_v4[r0_base + sb_off];
            let a0 = raw_v4[r0_base + q0_off];
            let a1 = raw_v4[r0_base + q1_off];
            let h1 = raw_v4[r1_base + sb_off];
            let b0 = raw_v4[r1_base + q0_off];
            let b1 = raw_v4[r1_base + q1_off];

            let mut dot0_lo = 0i32;
            let mut dot0_hi = 0i32;
            let mut dot1_lo = 0i32;
            let mut dot1_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let xl0 = i32::reinterpret(xq_lo0.extract(wi));
                let xh0 = i32::reinterpret(xq_hi0.extract(wi));
                let qa0 = a0.extract(wi);
                let qb0 = b0.extract(wi);
                dot0_lo = dp4a(i32::reinterpret(qa0 & 0x0F0F_0F0Fu32), xl0, dot0_lo);
                dot0_hi = dp4a(
                    i32::reinterpret((qa0 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh0,
                    dot0_hi,
                );
                dot1_lo = dp4a(i32::reinterpret(qb0 & 0x0F0F_0F0Fu32), xl0, dot1_lo);
                dot1_hi = dp4a(
                    i32::reinterpret((qb0 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh0,
                    dot1_hi,
                );
            }
            #[unroll]
            for wi in 0..4usize {
                let xl1 = i32::reinterpret(xq_lo1.extract(wi));
                let xh1 = i32::reinterpret(xq_hi1.extract(wi));
                let qa1 = a1.extract(wi);
                let qb1 = b1.extract(wi);
                dot0_lo = dp4a(i32::reinterpret(qa1 & 0x0F0F_0F0Fu32), xl1, dot0_lo);
                dot0_hi = dp4a(
                    i32::reinterpret((qa1 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh1,
                    dot0_hi,
                );
                dot1_lo = dp4a(i32::reinterpret(qb1 & 0x0F0F_0F0Fu32), xl1, dot1_lo);
                dot1_hi = dp4a(
                    i32::reinterpret((qb1 >> 4u32) & 0x0F0F_0F0Fu32),
                    xh1,
                    dot1_hi,
                );
            }

            let d0 = unpack_f16_lo(h0.extract(0usize));
            let dmin0 = unpack_f16_hi(h0.extract(0usize));
            let (s0a, m0a, s0b, m0b) = decode_q4k_direct_scales(
                h0.extract(1usize),
                h0.extract(2usize),
                h0.extract(3usize),
                chunk,
            );
            acc0 = fma(
                x_s_lo,
                fma(
                    d0 * f32::cast_from(s0a),
                    f32::cast_from(dot0_lo),
                    -(dmin0 * f32::cast_from(m0a)) * sum_lo,
                ),
                acc0,
            );
            acc0 = fma(
                x_s_hi,
                fma(
                    d0 * f32::cast_from(s0b),
                    f32::cast_from(dot0_hi),
                    -(dmin0 * f32::cast_from(m0b)) * sum_hi,
                ),
                acc0,
            );

            let d1 = unpack_f16_lo(h1.extract(0usize));
            let dmin1 = unpack_f16_hi(h1.extract(0usize));
            let (s1a, m1a, s1b, m1b) = decode_q4k_direct_scales(
                h1.extract(1usize),
                h1.extract(2usize),
                h1.extract(3usize),
                chunk,
            );
            acc1 = fma(
                x_s_lo,
                fma(
                    d1 * f32::cast_from(s1a),
                    f32::cast_from(dot1_lo),
                    -(dmin1 * f32::cast_from(m1a)) * sum_lo,
                ),
                acc1,
            );
            acc1 = fma(
                x_s_hi,
                fma(
                    d1 * f32::cast_from(s1b),
                    f32::cast_from(dot1_hi),
                    -(dmin1 * f32::cast_from(m1b)) * sum_hi,
                ),
                acc1,
            );
            c_idx += stride;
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

/// Subgroup-16 (`CubeDim = 64`, 4 logical Wave16s x 2 rows = 8 rows/WG) coalesced `Q4_K` direct
/// x pre-summed `Q8_1` `dp4a` GEMV for Intel Xe (`plane_size_min >= 16`).
/// Assigns 1 half-chunk (`16 B = 1 x vec4<u32>`) per lane so 8 consecutive lanes read all 128 B
/// of a super-block contiguously (zero 16B stride gaps, halved weight/activation registers),
/// applying the `min * x_sum` term once per 32-element block (`half == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_sums_w16_row_pair_b1_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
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
    let blocks_per_row = cols_u >> 8usize;
    let v_end = blocks_per_row << 3usize;
    let sb_row_v4 = blocks_per_row * 9usize;

    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if has_r0 {
        let r0_base = row0 * sb_row_v4;
        let r1_base = select(has_r1, row1 * sb_row_v4, r0_base);
        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let sb_off = b_idx * 9usize;
            let q_off = sb_off + 1usize + local_v;

            let q8_blk_lo = (b_idx << 3usize) + (chunk << 1usize);
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo = x_qs[(q8_blk_lo << 1usize) + half];
            let xq_hi = x_qs[(q8_blk_hi << 1usize) + half];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let sum_lo = if half == 0usize {
                f32::cast_from(x_sums[q8_blk_lo])
            } else {
                0.0f32
            };
            let sum_hi = if half == 0usize {
                f32::cast_from(x_sums[q8_blk_hi])
            } else {
                0.0f32
            };

            let qv0 = raw_v4[r0_base + q_off];
            let qv1 = raw_v4[r1_base + q_off];

            let mut dot0_lo = 0i32;
            let mut dot0_hi = 0i32;
            let mut dot1_lo = 0i32;
            let mut dot1_hi = 0i32;
            #[unroll]
            for wi in 0..4usize {
                let xl = i32::reinterpret(xq_lo.extract(wi));
                let xh = i32::reinterpret(xq_hi.extract(wi));
                let w0 = qv0.extract(wi);
                let w1 = qv1.extract(wi);
                dot0_lo = dp4a(i32::reinterpret(w0 & 0x0F0F_0F0Fu32), xl, dot0_lo);
                dot0_hi = dp4a(i32::reinterpret((w0 >> 4u32) & 0x0F0F_0F0Fu32), xh, dot0_hi);
                dot1_lo = dp4a(i32::reinterpret(w1 & 0x0F0F_0F0Fu32), xl, dot1_lo);
                dot1_hi = dp4a(i32::reinterpret((w1 >> 4u32) & 0x0F0F_0F0Fu32), xh, dot1_hi);
            }

            let h0 = raw_v4[r0_base + sb_off];
            let d0 = unpack_f16_lo(h0.extract(0usize));
            let dmin0 = unpack_f16_hi(h0.extract(0usize));
            let (s0a, m0a, s0b, m0b) = decode_q4k_direct_scales(
                h0.extract(1usize),
                h0.extract(2usize),
                h0.extract(3usize),
                chunk,
            );
            acc0 = fma(
                x_s_lo,
                fma(
                    d0 * f32::cast_from(s0a),
                    f32::cast_from(dot0_lo),
                    -(dmin0 * f32::cast_from(m0a)) * sum_lo,
                ),
                acc0,
            );
            acc0 = fma(
                x_s_hi,
                fma(
                    d0 * f32::cast_from(s0b),
                    f32::cast_from(dot0_hi),
                    -(dmin0 * f32::cast_from(m0b)) * sum_hi,
                ),
                acc0,
            );

            let h1 = raw_v4[r1_base + sb_off];
            let d1 = unpack_f16_lo(h1.extract(0usize));
            let dmin1 = unpack_f16_hi(h1.extract(0usize));
            let (s1a, m1a, s1b, m1b) = decode_q4k_direct_scales(
                h1.extract(1usize),
                h1.extract(2usize),
                h1.extract(3usize),
                chunk,
            );
            acc1 = fma(
                x_s_lo,
                fma(
                    d1 * f32::cast_from(s1a),
                    f32::cast_from(dot1_lo),
                    -(dmin1 * f32::cast_from(m1a)) * sum_lo,
                ),
                acc1,
            );
            acc1 = fma(
                x_s_hi,
                fma(
                    d1 * f32::cast_from(s1b),
                    f32::cast_from(dot1_hi),
                    -(dmin1 * f32::cast_from(m1b)) * sum_hi,
                ),
                acc1,
            );
            v_idx += 16usize;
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

/// Launch raw GGML `Q4_K x Q8_1` (pre-summed) `dp4a` GEMV (`batch == 1`).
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
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some()
        && crate::kernels::hiprtc::try_gemv_q4k_direct_q8_1_sums_sdot4(
            dev, raw_u32, x_qs, x_scales, x_sums, out, rows, cols,
        )
    {
        return;
    }
    let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
    static RPP_OVR: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let rpp_ovr = *RPP_OVR.get_or_init(|| {
        std::env::var("DUBU_Q4K_DIRECT_RPP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v == 1 || v == 2)
    });
    let use_row_pair = match rpp_ovr {
        Some(2) => rows >= 64,
        Some(1) => false,
        _ => {
            rows >= 256
                && matches!(
                    dev.profile.family,
                    crate::core::TargetFamily::IntelGpu | crate::core::TargetFamily::QualcommAdreno
                )
        }
    };
    if use_row_pair
        && dev.profile.family == crate::core::TargetFamily::IntelGpu
        && dev.profile.plane_dim == 16
        && dev.plane_size_min >= 16
        && crate::kernels::tunables::gemv_wpg_override().is_none()
    {
        let total_cubes = (rows as u32).div_ceil(8).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_q4k_direct_q8_1_sums_w16_row_pair_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(64),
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
        return;
    }
    if use_row_pair {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
        unsafe {
            gemv_q4k_direct_q8_1_sums_row_pair_b1_kernel::launch_unchecked(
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
        return;
    }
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
    let desired_cdim = super::kquant_gemv_cube_dim(dev, rows);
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
