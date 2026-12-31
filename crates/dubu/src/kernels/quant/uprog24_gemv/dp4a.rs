use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

/// High-occupancy `B=1` **U_PROG24 (4.25 bpw)** × `Q8_1` native `dp4a` GEMV kernel.
/// Uses `CubeDim::new_1d(64)` (`4` logical Wave16s × `2` rows = `8` rows/workgroup) so it is
/// invariant to runtime subgroup width (`16..32`) on Intel Xe3 while matching `RPP=2, WPG=2` occupancy.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in crate::kernels::quant) fn gemv_uprog24_full_q8_1_dp4a_pair_w16_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel(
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
pub(in crate::kernels::quant) fn gemv_uprog24_verify_q8_1_dp4a_w16_kernel(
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
