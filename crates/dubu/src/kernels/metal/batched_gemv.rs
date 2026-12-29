//! Apple Silicon (`metal-native`) batched decode GEMV (`2 <= batch <= 16`) for
//! `ContinuousBatcher` across `DQ4` (`U_PROG24`), `DQ3`, fused 1-launch `DQ3X`, `DQ5`, and `DQ6`.
//!
//! - **`B == 2`**: zero-shmem, zero-barrier pure-register scalar SIMT batched GEMV (`2` rows/sg,
//!   `8` live FP32 accumulators, bit-exact bias-free magic-constant dequant, fused 1-launch
//!   `DQ3X` sparse outliers).
//! - **`3 <= B <= 4`**: defers cleanly to the existing `uint4` `rpp=4` / `vec2` `rpp=2` batched
//!   GEMV paths (already optimal on Apple M4 with zero regressions).
//! - **`5 <= B <= 8`**: high-occupancy 4-simdgroup (`128t`, `6.06 KiB`, `5` concurrent TGs/core)
//!   `64x8x32` `cmma8` (`1x2` CMMA/sg, bias-free `half4` staging, barrier-free `1 KiB` epilogue).
//! - **`9 <= B <= 16`**: high-occupancy 4-simdgroup (`128t`, `6.625 KiB`, `4` concurrent TGs/core)
//!   `64x16x32` `cmma8` (`2x2` CMMA/sg).

use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::unpack_bf16_hi;
use crate::kernels::quant::unpack_ue5m3;

use super::cmma8_prefill::{
    launch_rq_cmma8_64x8_4sg_bk32, launch_rq_cmma8_64x16_4sg_bk32,
    launch_uprog24_cmma8_64x8_4sg_bk32, launch_uprog24_cmma8_64x16_4sg_bk32,
};
use super::policy::metal_gemv_cdim_for_tier;

#[cfg(test)]
pub(crate) static TEST_BYPASS_METAL_BATCHED_DECODE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test / tuning override for `2 <= batch <= 16` Metal batched decode:
/// `0` = auto (pure-reg `B==2` scalar, legacy `3..=4`, `4sg cmma8 64x8` `5..=8`, `64x16` `9..=16`),
/// `1` = force pure-reg `B==2` tiled scalar (`cubes_z = ceil(B/2)`),
/// `2` = force `4sg cmma8` (`64x8` for `B <= 8`, `64x16` for `9 <= B <= 16`).
#[cfg(test)]
pub(crate) static TEST_BATCHED_DECODE_MODE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

#[inline]
fn metal_batched_decode_mode() -> u32 {
    #[cfg(test)]
    {
        if TEST_BYPASS_METAL_BATCHED_DECODE.load(std::sync::atomic::Ordering::Relaxed) {
            return 99u32;
        }
        let ov = TEST_BATCHED_DECODE_MODE.load(std::sync::atomic::Ordering::Relaxed);
        if matches!(ov, 1..=2) {
            return ov;
        }
    }
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("DUBU_METAL_BATCHED_DECODE_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("off") | Some("0") => 99u32,
            Some("scalar") | Some("1") => 1u32,
            Some("cmma") | Some("2") => 2u32,
            _ => 0u32,
        }
    })
}

#[inline]
fn metal_batched_grid(
    dev: &Device,
    rows: usize,
    desired_cube_dim: u32,
    rows_per_plane: u32,
) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev.cube_dim_1d(desired_cube_dim.max(plane_dim));
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let rows_per_cube = (planes_per_cube * rows_per_plane.max(1)).max(1);
    let total_cubes = (rows as u32).div_ceil(rows_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

#[cube]
#[inline]
fn u2_centered_f32(u2: u32, #[comptime] magic_sub: f32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | u2) - magic_sub
}

#[cube]
#[inline]
fn dot4_f32(w0: f32, w1: f32, w2: f32, w3: f32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        w3,
        xv.extract(3usize),
        fma(
            w2,
            xv.extract(2usize),
            fma(w1, xv.extract(1usize), fma(w0, xv.extract(0usize), acc)),
        ),
    )
}

/// Pure-register zero-shmem, zero-barrier Apple Silicon `B=2` batched `U_PROG24` (`DQ4`) decode
/// GEMV (`2` rows/simdgroup, `8` FP32 regs, 64-bit `uint2` weight loads, bit-exact bias-free).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_batched_b2_metal_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;
    let t_base = (CUBE_POS_Z as usize) * 2usize;
    let batch_u = batch as usize;
    let t0 = t_base;
    let t1 = select(t_base + 1usize < batch_u, t_base + 1usize, t_base);

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * bpr;
        let r1_safe = if row1 < rows_u { row1 } else { row0 };
        let r1_off = r1_safe * bpr;
        let rq = row0 / 4usize;
        let sc_sh0 = ((row0 & 3usize) * 8usize) as u32;
        let sc_row = rq * bpr;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[sc_row + b_idx];
            let hs0 = 0.5f32 * unpack_ue5m3(sp >> sc_sh0);
            let hs1 = 0.5f32 * unpack_ue5m3(sp >> (sc_sh0 + 8u32));
            let hi0 = plane_hi[r0_off + b_idx];
            let lo0 = plane_lo[r0_off + b_idx];
            let hi1 = plane_hi[r1_off + b_idx];
            let lo1 = plane_lo[r1_off + b_idx];

            let mut d0_0 = 0.0f32;
            let mut d0_1 = 0.0f32;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hi0.extract(half);
                let l0 = lo0.extract(half);
                let h1 = hi1.extract(half);
                let l1 = lo1.extract(half);
                let xb_base = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh = (k4 * 8usize) as u32;
                    let hh0 = h0 >> sh;
                    let ll0 = l0 >> sh;
                    let w0_0 = u2_centered_f32(
                        ((hh0 << 3u32) & 24u32) | ((ll0 << 1u32) & 6u32),
                        8388623.0f32,
                    );
                    let w0_1 = u2_centered_f32(
                        ((hh0 << 1u32) & 24u32) | ((ll0 >> 1u32) & 6u32),
                        8388623.0f32,
                    );
                    let w0_2 = u2_centered_f32(
                        ((hh0 >> 1u32) & 24u32) | ((ll0 >> 3u32) & 6u32),
                        8388623.0f32,
                    );
                    let w0_3 = u2_centered_f32(
                        ((hh0 >> 3u32) & 24u32) | ((ll0 >> 5u32) & 6u32),
                        8388623.0f32,
                    );

                    let hh1 = h1 >> sh;
                    let ll1 = l1 >> sh;
                    let w1_0 = u2_centered_f32(
                        ((hh1 << 3u32) & 24u32) | ((ll1 << 1u32) & 6u32),
                        8388623.0f32,
                    );
                    let w1_1 = u2_centered_f32(
                        ((hh1 << 1u32) & 24u32) | ((ll1 >> 1u32) & 6u32),
                        8388623.0f32,
                    );
                    let w1_2 = u2_centered_f32(
                        ((hh1 >> 1u32) & 24u32) | ((ll1 >> 3u32) & 6u32),
                        8388623.0f32,
                    );
                    let w1_3 = u2_centered_f32(
                        ((hh1 >> 3u32) & 24u32) | ((ll1 >> 5u32) & 6u32),
                        8388623.0f32,
                    );

                    let xb = xb_base + k4;
                    let xv0 = x_rot[t0 * vec4_cols + xb];
                    let xv1 = x_rot[t1 * vec4_cols + xb];
                    d0_0 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv0, d0_0);
                    d0_1 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv1, d0_1);
                    d1_0 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv0, d1_0);
                    d1_1 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv1, d1_1);
                }
            }

            a0_0 = fma(hs0, d0_0, a0_0);
            a0_1 = fma(hs0, d0_1, a0_1);
            a1_0 = fma(hs1, d1_0, a1_0);
            a1_1 = fma(hs1, d1_1, a1_1);
            b_idx += stride;
        }
    }

    let r0_0 = plane_sum(a0_0);
    let r0_1 = plane_sum(a0_1);
    let r1_0 = plane_sum(a1_0);
    let r1_1 = plane_sum(a1_1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        if t_base < batch_u {
            out[t_base * rows_u + row0] = r0_0;
            if row1 < rows_u {
                out[t_base * rows_u + row1] = r1_0;
            }
        }
        if t_base + 1usize < batch_u {
            out[(t_base + 1usize) * rows_u + row0] = r0_1;
            if row1 < rows_u {
                out[(t_base + 1usize) * rows_u + row1] = r1_1;
            }
        }
    }
}

/// Pure-register zero-shmem, zero-barrier Apple Silicon `B=2` batched Row-Quad decode GEMV for
/// `DQ3` (`fmt_id=1`), fused 1-launch `DQ3X` (`fmt_id=1, has_outliers=true`), `DQ5` (`fmt_id=3`),
/// and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_rq_batched_b2_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales: &[u32],
    outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] fmt_id: u32,
    #[comptime] has_outliers: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;
    let t_base = (CUBE_POS_Z as usize) * 2usize;
    let batch_u = batch as usize;
    let t0 = t_base;
    let t1 = select(t_base + 1usize < batch_u, t_base + 1usize, t_base);

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;

    if row0 < rows_u {
        let rq = row0 / 4usize;
        let r0_in_q = row0 & 3usize;
        let r1_in_q = r0_in_q + 1usize;
        let sc_sh0 = (r0_in_q * 8usize) as u32;
        let sc_sh1 = (r1_in_q * 8usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base];
            let hs0 = 0.5f32 * unpack_ue5m3(sp >> sc_sh0);
            let hs1 = 0.5f32 * unpack_ue5m3(sp >> sc_sh1);

            let mut d0_0 = 0.0f32;
            let mut d0_1 = 0.0f32;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;

            if comptime!(fmt_id == 1u32) {
                let m0_full = plane_b[base * 4usize + r0_in_q];
                let m1_full = plane_b[base * 4usize + r1_in_q];
                #[unroll]
                for half in 0..2usize {
                    let u0_h = plane_a[(base * 2usize + half) * 4usize + r0_in_q];
                    let u1_h = plane_a[(base * 2usize + half) * 4usize + r1_in_q];
                    let m0_h = m0_full >> ((half * 16usize) as u32);
                    let m1_h = m1_full >> ((half * 16usize) as u32);
                    let xb_base = b_idx * 8usize + half * 4usize;

                    #[unroll]
                    for k4 in 0..4usize {
                        let sh2 = (k4 * 8usize) as u32;
                        let sh1 = (k4 * 4usize) as u32;
                        let u0 = u0_h >> sh2;
                        let m0 = m0_h >> sh1;
                        let w0_0 = u2_centered_f32(
                            ((u0 << 2u32) & 12u32) | ((m0 << 1u32) & 2u32),
                            8388615.0f32,
                        );
                        let w0_1 = u2_centered_f32((u0 & 12u32) | (m0 & 2u32), 8388615.0f32);
                        let w0_2 = u2_centered_f32(
                            ((u0 >> 2u32) & 12u32) | ((m0 >> 1u32) & 2u32),
                            8388615.0f32,
                        );
                        let w0_3 = u2_centered_f32(
                            ((u0 >> 4u32) & 12u32) | ((m0 >> 2u32) & 2u32),
                            8388615.0f32,
                        );

                        let u1 = u1_h >> sh2;
                        let m1 = m1_h >> sh1;
                        let w1_0 = u2_centered_f32(
                            ((u1 << 2u32) & 12u32) | ((m1 << 1u32) & 2u32),
                            8388615.0f32,
                        );
                        let w1_1 = u2_centered_f32((u1 & 12u32) | (m1 & 2u32), 8388615.0f32);
                        let w1_2 = u2_centered_f32(
                            ((u1 >> 2u32) & 12u32) | ((m1 >> 1u32) & 2u32),
                            8388615.0f32,
                        );
                        let w1_3 = u2_centered_f32(
                            ((u1 >> 4u32) & 12u32) | ((m1 >> 2u32) & 2u32),
                            8388615.0f32,
                        );

                        let xb = xb_base + k4;
                        let xv0 = x_rot[t0 * vec4_cols + xb];
                        let xv1 = x_rot[t1 * vec4_cols + xb];
                        d0_0 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv0, d0_0);
                        d0_1 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv1, d0_1);
                        d1_0 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv0, d1_0);
                        d1_1 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv1, d1_1);
                    }
                }
            } else if comptime!(fmt_id == 3u32) {
                let l0_full = plane_b[base * 4usize + r0_in_q];
                let l1_full = plane_b[base * 4usize + r1_in_q];
                #[unroll]
                for chunk in 0..4usize {
                    let n0_c = plane_a[(base * 4usize + chunk) * 4usize + r0_in_q];
                    let n1_c = plane_a[(base * 4usize + chunk) * 4usize + r1_in_q];
                    let l0_c = l0_full >> ((chunk * 8usize) as u32);
                    let l1_c = l1_full >> ((chunk * 8usize) as u32);
                    let xb_base = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for sub in 0..2usize {
                        let n0 = n0_c >> ((sub * 16usize) as u32);
                        let l0 = l0_c >> ((sub * 4usize) as u32);
                        let w0_0 = u2_centered_f32(
                            ((n0 << 2u32) & 60u32) | ((l0 << 1u32) & 2u32),
                            8388639.0f32,
                        );
                        let w0_1 =
                            u2_centered_f32(((n0 >> 2u32) & 60u32) | (l0 & 2u32), 8388639.0f32);
                        let w0_2 = u2_centered_f32(
                            ((n0 >> 6u32) & 60u32) | ((l0 >> 1u32) & 2u32),
                            8388639.0f32,
                        );
                        let w0_3 = u2_centered_f32(
                            ((n0 >> 10u32) & 60u32) | ((l0 >> 2u32) & 2u32),
                            8388639.0f32,
                        );

                        let n1 = n1_c >> ((sub * 16usize) as u32);
                        let l1 = l1_c >> ((sub * 4usize) as u32);
                        let w1_0 = u2_centered_f32(
                            ((n1 << 2u32) & 60u32) | ((l1 << 1u32) & 2u32),
                            8388639.0f32,
                        );
                        let w1_1 =
                            u2_centered_f32(((n1 >> 2u32) & 60u32) | (l1 & 2u32), 8388639.0f32);
                        let w1_2 = u2_centered_f32(
                            ((n1 >> 6u32) & 60u32) | ((l1 >> 1u32) & 2u32),
                            8388639.0f32,
                        );
                        let w1_3 = u2_centered_f32(
                            ((n1 >> 10u32) & 60u32) | ((l1 >> 2u32) & 2u32),
                            8388639.0f32,
                        );

                        let xb = xb_base + sub;
                        let xv0 = x_rot[t0 * vec4_cols + xb];
                        let xv1 = x_rot[t1 * vec4_cols + xb];
                        d0_0 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv0, d0_0);
                        d0_1 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv1, d0_1);
                        d1_0 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv0, d1_0);
                        d1_1 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv1, d1_1);
                    }
                }
            } else {
                #[unroll]
                for half in 0..2usize {
                    let m0_h = plane_b[(base * 2usize + half) * 4usize + r0_in_q];
                    let m1_h = plane_b[(base * 2usize + half) * 4usize + r1_in_q];
                    #[unroll]
                    for c_sub in 0..2usize {
                        let chunk = half * 2usize + c_sub;
                        let n0_c = plane_a[(base * 4usize + chunk) * 4usize + r0_in_q];
                        let n1_c = plane_a[(base * 4usize + chunk) * 4usize + r1_in_q];
                        let m0_c = m0_h >> ((c_sub * 16usize) as u32);
                        let m1_c = m1_h >> ((c_sub * 16usize) as u32);
                        let xb_base = b_idx * 8usize + chunk * 2usize;

                        #[unroll]
                        for sub in 0..2usize {
                            let n0 = n0_c >> ((sub * 16usize) as u32);
                            let m0 = m0_c >> ((sub * 8usize) as u32);
                            let w0_0 = u2_centered_f32(
                                ((n0 << 3u32) & 120u32) | ((m0 << 1u32) & 6u32),
                                8388671.0f32,
                            );
                            let w0_1 = u2_centered_f32(
                                ((n0 >> 1u32) & 120u32) | ((m0 >> 1u32) & 6u32),
                                8388671.0f32,
                            );
                            let w0_2 = u2_centered_f32(
                                ((n0 >> 5u32) & 120u32) | ((m0 >> 3u32) & 6u32),
                                8388671.0f32,
                            );
                            let w0_3 = u2_centered_f32(
                                ((n0 >> 9u32) & 120u32) | ((m0 >> 5u32) & 6u32),
                                8388671.0f32,
                            );

                            let n1 = n1_c >> ((sub * 16usize) as u32);
                            let m1 = m1_c >> ((sub * 8usize) as u32);
                            let w1_0 = u2_centered_f32(
                                ((n1 << 3u32) & 120u32) | ((m1 << 1u32) & 6u32),
                                8388671.0f32,
                            );
                            let w1_1 = u2_centered_f32(
                                ((n1 >> 1u32) & 120u32) | ((m1 >> 1u32) & 6u32),
                                8388671.0f32,
                            );
                            let w1_2 = u2_centered_f32(
                                ((n1 >> 5u32) & 120u32) | ((m1 >> 3u32) & 6u32),
                                8388671.0f32,
                            );
                            let w1_3 = u2_centered_f32(
                                ((n1 >> 9u32) & 120u32) | ((m1 >> 5u32) & 6u32),
                                8388671.0f32,
                            );

                            let xb = xb_base + sub;
                            let xv0 = x_rot[t0 * vec4_cols + xb];
                            let xv1 = x_rot[t1 * vec4_cols + xb];
                            d0_0 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv0, d0_0);
                            d0_1 = dot4_f32(w0_0, w0_1, w0_2, w0_3, xv1, d0_1);
                            d1_0 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv0, d1_0);
                            d1_1 = dot4_f32(w1_0, w1_1, w1_2, w1_3, xv1, d1_1);
                        }
                    }
                }
            }

            a0_0 = fma(hs0, d0_0, a0_0);
            a0_1 = fma(hs0, d0_1, a0_1);
            a1_0 = fma(hs1, d1_0, a1_0);
            a1_1 = fma(hs1, d1_1, a1_1);
            b_idx += stride;
        }

        if comptime!(has_outliers) {
            if lane < 16usize {
                let e0 = outliers[row0 * 16usize + lane];
                let raw_c0 = (e0 & 0xFFFFu32) as usize;
                let ok0 = raw_c0 < cols_u;
                let c0 = select(ok0, raw_c0, 0usize);
                let v0 = select(ok0, unpack_bf16_hi(e0), 0.0f32);
                a0_0 = fma(v0, x_rot_s[t0 * cols_u + c0], a0_0);
                a0_1 = fma(v0, x_rot_s[t1 * cols_u + c0], a0_1);
            } else if row1 < rows_u {
                let k = lane - 16usize;
                let e1 = outliers[row1 * 16usize + k];
                let raw_c1 = (e1 & 0xFFFFu32) as usize;
                let ok1 = raw_c1 < cols_u;
                let c1 = select(ok1, raw_c1, 0usize);
                let v1 = select(ok1, unpack_bf16_hi(e1), 0.0f32);
                a1_0 = fma(v1, x_rot_s[t0 * cols_u + c1], a1_0);
                a1_1 = fma(v1, x_rot_s[t1 * cols_u + c1], a1_1);
            }
        }
    }

    let r0_0 = plane_sum(a0_0);
    let r0_1 = plane_sum(a0_1);
    let r1_0 = plane_sum(a1_0);
    let r1_1 = plane_sum(a1_1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        if t_base < batch_u {
            out[t_base * rows_u + row0] = r0_0;
            if row1 < rows_u {
                out[t_base * rows_u + row1] = r1_0;
            }
        }
        if t_base + 1usize < batch_u {
            out[(t_base + 1usize) * rows_u + row0] = r0_1;
            if row1 < rows_u {
                out[(t_base + 1usize) * rows_u + row1] = r1_1;
            }
        }
    }
}

/// Apple Silicon `metal-native` batched decode dispatch (`2 <= batch <= 16`) for `U_PROG24` (`DQ4`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_metal_batched(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !(2..=16).contains(&batch)
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let mode = metal_batched_decode_mode();
    if mode == 99u32 {
        return false;
    }

    let use_cmma = dev.supports_cmma8_f16_f32 && ((mode == 0u32 && batch >= 5) || mode == 2u32);
    if use_cmma {
        if batch <= 8 {
            launch_uprog24_cmma8_64x8_4sg_bk32(
                dev, plane_hi, plane_lo, scales, x_rot, out, batch, rows, cols,
            );
        } else {
            launch_uprog24_cmma8_64x16_4sg_bk32(
                dev, plane_hi, plane_lo, scales, x_rot, out, batch, rows, cols,
            );
        }
        return true;
    }

    // Default mode leaves B = 3..=4 on the existing vec2 rpp=2 batched GEMV (zero regression).
    if mode == 0u32 && batch != 2 {
        return false;
    }
    if !plane_hi.len.is_multiple_of(2) || !plane_lo.len.is_multiple_of(2) {
        return false;
    }
    let desired_cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        None,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_batched_grid(dev, rows, desired_cdim, 2u32);
    let cubes_z = (batch as u32).div_ceil(2u32);
    unsafe {
        gemv_uprog24_batched_b2_metal_kernel::launch_unchecked(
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
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon `metal-native` batched decode dispatch (`2 <= batch <= 16`) for Row-Quad
/// `DQ3` (`fmt_id=1`), `DQ5` (`fmt_id=3`), and `DQ6` (`fmt_id=4`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_metal_batched(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !(2..=16).contains(&batch)
        || !matches!(fmt_id, 1 | 3 | 4)
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let mode = metal_batched_decode_mode();
    if mode == 99u32 {
        return false;
    }

    let use_cmma = dev.supports_cmma8_f16_f32 && ((mode == 0u32 && batch >= 5) || mode == 2u32);
    if use_cmma {
        if batch <= 8 {
            launch_rq_cmma8_64x8_4sg_bk32(
                dev, plane_a, plane_b, scales, x_rot, out, batch, rows, cols, fmt_id,
            );
        } else {
            launch_rq_cmma8_64x16_4sg_bk32(
                dev, plane_a, plane_b, scales, x_rot, out, batch, rows, cols, fmt_id,
            );
        }
        return true;
    }

    // Default mode leaves B = 3..=4 on the existing uint4 rpp=4 Row-Quad batched GEMV.
    if mode == 0u32 && batch != 2 {
        return false;
    }
    let desired_cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        None,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_batched_grid(dev, rows, desired_cdim, 2u32);
    let cubes_z = (batch as u32).div_ceil(2u32);
    unsafe {
        gemv_rq_batched_b2_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_a.as_arg(),
            plane_b.as_arg(),
            scales.as_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
            fmt_id,
            false,
        );
    }
    dev.record_launch();
    true
}

/// Fused single-launch Apple Silicon `metal-native` `B == 2` batched decode for `DQ3X`
/// (`U_SPQ3_LDLQ`), folding sparse outliers directly into the same pass without a second launch.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uspq3_ldlq_metal_batched(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !(2..=16).contains(&batch)
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let mode = metal_batched_decode_mode();
    if mode == 99u32 {
        return false;
    }
    // Under default mode, fuse B == 2 in 1 launch; B = 3..=4 uses legacy uint4 + ol;
    // B = 5..=16 uses our fast 4sg cmma8 64x8/64x16 + ol.
    if (mode == 0u32 && batch != 2) || mode == 2u32 {
        return false;
    }
    let desired_cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        None,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_batched_grid(dev, rows, desired_cdim, 2u32);
    let cubes_z = (batch as u32).div_ceil(2u32);
    unsafe {
        gemv_rq_batched_b2_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_arg(),
            plane_b1.as_arg(),
            scales.as_arg(),
            outliers.as_arg(),
            x_rot.as_vec4_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
            1u32,
            true,
        );
    }
    dev.record_launch();
    true
}
