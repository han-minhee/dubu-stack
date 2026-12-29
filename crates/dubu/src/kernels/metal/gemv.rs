//! Apple Silicon (`metal-native`) vectorized decode GEMV kernels (`uint4`/`float4`, dual-row
//! per simdgroup) for `U_PROG24`, `Q4_K` SoA, and `Q6_K` SoA weights.

use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_bf16_hi, unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{unpack_q4k_compact_chunk, unpack_q6k_compact_pair};
use crate::kernels::quant::{rq_grid_cdim, u4_to_f32_magic, unpack_ue5m3};

use super::policy::metal_gemv_cdim_for_tier;

#[cfg(test)]
pub(crate) static TEST_BYPASS_DQ_GEMV: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) static TEST_DQ_GEMV_RPP_OVERRIDE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
pub(crate) static TEST_DQ3X_FUSED_RPP: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Branchless IEEE-754 magic-constant `u32 -> f32` conversion (`0 <= q < 8388608`).
/// Executes on Apple Silicon's full-rate FP32 pipe (proven faster than scalar `I2F`
/// `f32::cast_from` in live M4 A/B benchmarks across `DQ3X`, `DQ5`, and `DQ6`).
#[cube]
#[inline]
fn u_code_to_f32_metal(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | q) - 8388608.0f32
}

#[cube]
#[inline]
fn dot4_u2_scalar(u: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal((u >> 6u32) & 3u32),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal((u >> 4u32) & 3u32),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal((u >> 2u32) & 3u32),
                xv.extract(1usize),
                fma(u_code_to_f32_metal(u & 3u32), xv.extract(0usize), acc),
            ),
        ),
    )
}

#[cube]
#[inline]
fn dot4_u3_scalar(u: u32, m: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal(((u >> 5u32) & 6u32) | ((m >> 3u32) & 1u32)),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal(((u >> 3u32) & 6u32) | ((m >> 2u32) & 1u32)),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal(((u >> 1u32) & 6u32) | ((m >> 1u32) & 1u32)),
                xv.extract(1usize),
                fma(
                    u_code_to_f32_metal(((u << 1u32) & 6u32) | (m & 1u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

#[cube]
#[inline]
fn dot4_u4_scalar(n: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal((n >> 12u32) & 15u32),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal((n >> 8u32) & 15u32),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal((n >> 4u32) & 15u32),
                xv.extract(1usize),
                fma(u_code_to_f32_metal(n & 15u32), xv.extract(0usize), acc),
            ),
        ),
    )
}

#[cube]
#[inline]
fn dot4_u5_scalar(n: u32, l: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal(((n >> 11u32) & 30u32) | ((l >> 3u32) & 1u32)),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal(((n >> 7u32) & 30u32) | ((l >> 2u32) & 1u32)),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal(((n >> 3u32) & 30u32) | ((l >> 1u32) & 1u32)),
                xv.extract(1usize),
                fma(
                    u_code_to_f32_metal(((n << 1u32) & 30u32) | (l & 1u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

#[cube]
#[inline]
fn dot4_u5_from_b2_scalar(n: u32, m: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal((((n >> 12u32) & 15u32) << 1u32) | ((m >> 7u32) & 1u32)),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal((((n >> 8u32) & 15u32) << 1u32) | ((m >> 5u32) & 1u32)),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal((((n >> 4u32) & 15u32) << 1u32) | ((m >> 3u32) & 1u32)),
                xv.extract(1usize),
                fma(
                    u_code_to_f32_metal(((n & 15u32) << 1u32) | ((m >> 1u32) & 1u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

#[cube]
#[inline]
fn dot4_u6_scalar(n: u32, m: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u_code_to_f32_metal(((n >> 10u32) & 60u32) | ((m >> 6u32) & 3u32)),
        xv.extract(3usize),
        fma(
            u_code_to_f32_metal(((n >> 6u32) & 60u32) | ((m >> 4u32) & 3u32)),
            xv.extract(2usize),
            fma(
                u_code_to_f32_metal(((n >> 2u32) & 60u32) | ((m >> 2u32) & 3u32)),
                xv.extract(1usize),
                fma(
                    u_code_to_f32_metal(((n << 2u32) & 60u32) | (m & 3u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

#[inline]
fn metal_dq_gemv_cfg() -> (bool, Option<u32>, Option<u32>) {
    #[cfg(test)]
    if TEST_BYPASS_DQ_GEMV.load(std::sync::atomic::Ordering::Relaxed) {
        return (false, None, None);
    }
    static CFG: std::sync::OnceLock<(bool, Option<u32>, Option<u32>)> = std::sync::OnceLock::new();
    let (enabled, rpp, cdim) = *CFG.get_or_init(|| {
        let mode = std::env::var("DUBU_METAL_DQ_GEMV")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let off = matches!(mode.as_deref(), Some("0") | Some("off"));
        let rpp = match mode.as_deref() {
            Some("rpp2") => Some(2u32),
            Some("rpp4") => Some(4u32),
            _ => std::env::var("DUBU_METAL_UPROG_RPP")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v == 2 || v == 4),
        };
        let cdim = std::env::var("DUBU_METAL_UPROG_CDIM")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 64 | 128 | 256 | 512));
        (!off, rpp, cdim)
    });
    #[cfg(test)]
    let rpp = {
        let ov = TEST_DQ_GEMV_RPP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if ov == 2 || ov == 4 { Some(ov) } else { rpp }
    };
    (enabled, rpp, cdim)
}

#[inline]
fn metal_gemv_grid_rpp(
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

/// Branchless 4-element `U_PROG24` dot product accumulating into `Vector<f32, Const<4>>` lanes
/// (128-bit `float4` SIMD FMA on Apple Silicon GPUs).
#[cube]
fn uprog24_dot4_vec4(
    hh: u32,
    ll: u32,
    xv: Vector<f32, Const<4>>,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let mut qv = Vector::<f32, Const<4>>::empty();
    qv.insert(0usize, u4_to_f32_magic(((hh & 3u32) << 2u32) | (ll & 3u32)));
    qv.insert(
        1usize,
        u4_to_f32_magic((((hh >> 2u32) & 3u32) << 2u32) | ((ll >> 2u32) & 3u32)),
    );
    qv.insert(
        2usize,
        u4_to_f32_magic((((hh >> 4u32) & 3u32) << 2u32) | ((ll >> 4u32) & 3u32)),
    );
    qv.insert(
        3usize,
        u4_to_f32_magic((((hh >> 6u32) & 3u32) << 2u32) | ((ll >> 6u32) & 3u32)),
    );
    fma(qv, xv, acc)
}

#[cube]
fn hsum_vec4(v: Vector<f32, Const<4>>) -> f32 {
    (v.extract(0usize) + v.extract(1usize)) + (v.extract(2usize) + v.extract(3usize))
}

/// Apple Silicon `metal-native` dual-row-per-simdgroup `U_PROG24` decode GEMV (`B=1`, `cols % 64 == 0`).
///
/// Uses 128-bit `Vector<u32, Const<4>>` (`uint4`) loads for `plane_hi`/`plane_lo` (2 consecutive
/// 32-element blocks = 64 weights per transaction), 64-bit `Vector<u32, Const<2>>` loads for
/// `scales`, and 128-bit `Vector<f32, Const<4>>` (`float4`) loads for `x_rot` shared across 2 rows.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_rowpair_u4_f4_metal_kernel(
    plane_hi: &[Vector<u32, Const<4>>],
    plane_lo: &[Vector<u32, Const<4>>],
    scales: &[Vector<u32, Const<2>>],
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
    let pairs_per_row = cols_u / 64usize;

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;

    if row1 < rows_u {
        let r0_off = row0 * pairs_per_row;
        let r1_off = row1 * pairs_per_row;
        let sc_row = rq * pairs_per_row;

        let mut p_idx = lane;
        while p_idx < pairs_per_row {
            let sc_pair = scales[sc_row + p_idx];
            let hv0 = plane_hi[r0_off + p_idx];
            let lv0 = plane_lo[r0_off + p_idx];
            let hv1 = plane_hi[r1_off + p_idx];
            let lv1 = plane_lo[r1_off + p_idx];

            #[unroll]
            for blk_in_pair in 0..2usize {
                let s_word = sc_pair.extract(blk_in_pair) >> sc_sh0;
                let s0 = unpack_ue5m3(s_word);
                let s1 = unpack_ue5m3(s_word >> 8u32);

                let mut d0_v = Vector::<f32, Const<4>>::new(0.0f32);
                let mut d1_v = Vector::<f32, Const<4>>::new(0.0f32);
                let mut sx_v = Vector::<f32, Const<4>>::new(0.0f32);

                #[unroll]
                for half in 0..2usize {
                    let w_idx = blk_in_pair * 2usize + half;
                    let h0 = hv0.extract(w_idx);
                    let l0 = lv0.extract(w_idx);
                    let h1 = hv1.extract(w_idx);
                    let l1 = lv1.extract(w_idx);
                    let xb = (p_idx * 2usize + blk_in_pair) * 8usize + half * 4usize;

                    #[unroll]
                    for k4 in 0..4usize {
                        let xv = x_rot[xb + k4];
                        sx_v = sx_v + xv;
                        let sh8 = (k4 * 8usize) as u32;
                        d0_v = uprog24_dot4_vec4(h0 >> sh8, l0 >> sh8, xv, d0_v);
                        d1_v = uprog24_dot4_vec4(h1 >> sh8, l1 >> sh8, xv, d1_v);
                    }
                }

                let bias = 7.5f32 * hsum_vec4(sx_v);
                a0 = fma(s0, hsum_vec4(d0_v) - bias, a0);
                a1 = fma(s1, hsum_vec4(d1_v) - bias, a1);
            }
            p_idx += stride;
        }
    }

    let r0 = plane_sum(a0);
    let r1 = plane_sum(a1);
    if UNIT_POS_PLANE == 0u32 && row1 < rows_u {
        out[row0] = r0;
        out[row1] = r1;
    }
}

/// Launch the 128-bit `uint4`/`float4` dual-row Metal `U_PROG24` decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_metal_u4_f4(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || !rows.is_multiple_of(2)
        || !cols.is_multiple_of(64)
        || !plane_hi.len.is_multiple_of(4)
        || !plane_lo.len.is_multiple_of(4)
        || !scales.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    static CFG: std::sync::OnceLock<(bool, Option<u32>)> = std::sync::OnceLock::new();
    let (enabled, cdim_override) = *CFG.get_or_init(|| {
        let off = matches!(
            std::env::var("DUBU_METAL_UPROG_U4")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0") | Some("off")
        );
        let rpp_is_4 = matches!(
            std::env::var("DUBU_METAL_UPROG_RPP")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("4")
        );
        let c = std::env::var("DUBU_METAL_UPROG_CDIM")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 64 | 128 | 256 | 512));
        (!off && !rpp_is_4, c)
    });
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows / 2, cdim);
    unsafe {
        gemv_uprog24_rowpair_u4_f4_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec4_arg(),
            plane_lo.as_vec4_arg(),
            scales.as_vec2_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon `metal-native` dual-row-per-simdgroup `Q6_K` SoA decode GEMV (`B=1`).
///
/// Uses 128-bit `uint4` (`ql`), 64-bit `uint2` (`qh`), and 128-bit `float4` (`x`) loads shared
/// across 2 output rows per simdgroup, halving activation bandwidth and `qh` load instructions
/// relative to scalar-`qh` `rpp=1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_rowpair_vec4_metal_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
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

        let mut v_idx = lane;
        while v_idx < v_end {
            let (s0_a, s1_a) = if compact {
                unpack_q6k_compact_pair(scales, r0_sc + (v_idx >> 3usize) * 5usize, v_idx & 7usize)
            } else {
                let sc = scales[r0_sc + v_idx];
                (unpack_f16_lo(sc), unpack_f16_hi(sc))
            };
            let (s0_b, s1_b) = if compact {
                unpack_q6k_compact_pair(scales, r1_sc + (v_idx >> 3usize) * 5usize, v_idx & 7usize)
            } else {
                let sc = scales[r1_sc + v_idx];
                (unpack_f16_lo(sc), unpack_f16_hi(sc))
            };

            let ql_a = ql[r0_v + v_idx];
            let qh_a = qh[r0_v + v_idx];
            let ql_b = ql[r1_v + v_idx];
            let qh_b = qh[r1_v + v_idx];
            let xv_base = v_idx * 8usize;

            #[unroll]
            for half in 0..2usize {
                let da = select(half == 0usize, s0_a, s1_a);
                let db = select(half == 0usize, s0_b, s1_b);
                let hwa = qh_a.extract(half);
                let hwb = qh_b.extract(half);
                let mut x_sum = 0.0f32;
                let mut qda = 0.0f32;
                let mut qdb = 0.0f32;

                #[unroll]
                for sub in 0..2usize {
                    let wi = half * 2usize + sub;
                    let lwa = ql_a.extract(wi);
                    let lwb = ql_b.extract(wi);
                    let xv0 = x[xv_base + wi * 2usize];
                    let xv1 = x[xv_base + wi * 2usize + 1usize];

                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv0.extract(ni);
                        x_sum += xf;
                        let sh4 = (ni * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni) * 2usize) as u32;
                        let qa = ((lwa >> sh4) & 0x0Fu32) | (((hwa >> sh2) & 3u32) << 4u32);
                        let qb = ((lwb >> sh4) & 0x0Fu32) | (((hwb >> sh2) & 3u32) << 4u32);
                        qda = fma(f32::cast_from(qa), xf, qda);
                        qdb = fma(f32::cast_from(qb), xf, qdb);
                    }
                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv1.extract(ni);
                        x_sum += xf;
                        let sh4 = ((ni + 4usize) * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni + 4usize) * 2usize) as u32;
                        let qa = ((lwa >> sh4) & 0x0Fu32) | (((hwa >> sh2) & 3u32) << 4u32);
                        let qb = ((lwb >> sh4) & 0x0Fu32) | (((hwb >> sh2) & 3u32) << 4u32);
                        qda = fma(f32::cast_from(qa), xf, qda);
                        qdb = fma(f32::cast_from(qb), xf, qdb);
                    }
                }
                let bias = 32.0f32 * x_sum;
                acc0 = fma(da, qda - bias, acc0);
                acc1 = fma(db, qdb - bias, acc1);
            }
            v_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = r0;
        }
        if has_r1 {
            out[row1] = r1;
        }
    }
}

/// Launch the dual-row `uint4`/`uint2`/`float4` Metal `Q6_K` SoA decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q6k_metal_rowpair(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    compact: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || rows < 32
        || cols < 256
        || !cols.is_multiple_of(256)
        || !ql.len.is_multiple_of(4)
        || !qh.len.is_multiple_of(2)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let cdim_override = std::env::var("DUBU_METAL_Q6K_CDIM")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| matches!(v, 64 | 128 | 256 | 512));
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_gemv_grid_rpp(dev, rows, cdim, 2);
    unsafe {
        gemv_q6k_soa_rowpair_vec4_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_vec4_arg(),
            qh.as_vec2_arg(),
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
    true
}

/// Apple Silicon `metal-native` dual-row-per-simdgroup `Q4_K` SoA decode GEMV (`B=1`).
///
/// Shares 128-bit `float4` activation loads across 2 rows per simdgroup with 128-bit `uint4`
/// weight loads and branchless `u4_to_f32_magic` FMA accumulation (both compact 148 B and
/// legacy 160 B scale layouts).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_rowpair_vec4_metal_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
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
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let has_r0 = row0 < rows_u;
    let has_r1 = row1 < rows_u;

    if has_r0 {
        let rq0 = row0 * v_end;
        let rq1 = select(has_r1, row1 * v_end, rq0);
        let rsm0 = row0 * sm_row;
        let rsm1 = select(has_r1, row1 * sm_row, rsm0);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let (d1_a, m1_a, d2_a, m2_a) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm0 + b_idx * 5usize, chunk)
            } else {
                let sm0 = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize];
                let sm1 = scales_mins[rsm0 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_b, m1_b, d2_b, m2_b) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm1 + b_idx * 5usize, chunk)
            } else {
                let sm0 = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize];
                let sm1 = scales_mins[rsm1 + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };

            let qv_a = qs[rq0 + v_idx];
            let qv_b = qs[rq1 + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut qd0_lo = 0.0f32;
            let mut qd0_hi = 0.0f32;
            let mut qd1_lo = 0.0f32;
            let mut qd1_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + 8usize + wi];
                let qa = qv_a.extract(wi);
                let qb = qv_b.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let ba = (qa >> sh) & 0xFFu32;
                    qd0_lo = fma(u4_to_f32_magic(ba & 0x0Fu32), xl, qd0_lo);
                    qd0_hi = fma(u4_to_f32_magic(ba >> 4u32), xh, qd0_hi);

                    let bb = (qb >> sh) & 0xFFu32;
                    qd1_lo = fma(u4_to_f32_magic(bb & 0x0Fu32), xl, qd1_lo);
                    qd1_hi = fma(u4_to_f32_magic(bb >> 4u32), xh, qd1_hi);
                }
            }

            acc0 += (d1_a * qd0_lo - m1_a * x_lo_sum) + (d2_a * qd0_hi - m2_a * x_hi_sum);
            acc1 += (d1_b * qd1_lo - m1_b * x_lo_sum) + (d2_b * qd1_hi - m2_b * x_hi_sum);
            v_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 {
        if has_r0 {
            out[row0] = r0;
        }
        if has_r1 {
            out[row1] = r1;
        }
    }
}

/// Launch the dual-row `uint4`/`float4` Metal `Q4_K` SoA decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_metal_rowpair(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    compact: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || rows < 32
        || cols < 256
        || !cols.is_multiple_of(256)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        None,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_gemv_grid_rpp(dev, rows, cdim, 2);
    unsafe {
        gemv_q4k_soa_rowpair_vec4_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon `metal-native` `U3_SLICED` / `U_SPQ3_LDLQ` (`DQ3` / `DQ3X`) row-quad (`4` rows
/// per simdgroup) decode GEMV with 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and
/// fused 16-outlier-per-row BF16 sparse residual accumulation (`with_outliers == true`,
/// eliminating the second outlier-add launch and output read-modify-write).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u3_rowquad_vec4_metal_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
    #[comptime] with_outliers: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            let mut m2 = 0u32;
            let mut m3 = 0u32;
            if comptime!(!prefix_2bit) {
                let v1 = plane_b1[base];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
                m2 = v1.extract(2usize);
                m3 = v1.extract(3usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[base * 2usize + half];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let h2 = v2.extract(2usize);
                let h3 = v2.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    if comptime!(prefix_2bit) {
                        d0 = dot4_u2_scalar(h0 >> sh2, xv, d0);
                        d1 = dot4_u2_scalar(h1 >> sh2, xv, d1);
                        d2 = dot4_u2_scalar(h2 >> sh2, xv, d2);
                        d3 = dot4_u2_scalar(h3 >> sh2, xv, d3);
                    } else {
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        d0 = dot4_u3_scalar(h0 >> sh2, m0 >> sh1, xv, d0);
                        d1 = dot4_u3_scalar(h1 >> sh2, m1 >> sh1, xv, d1);
                        d2 = dot4_u3_scalar(h2 >> sh2, m2 >> sh1, xv, d2);
                        d3 = dot4_u3_scalar(h3 >> sh2, m3 >> sh1, xv, d3);
                    }
                }
            }

            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
            } else {
                let x_bias = 3.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
            b_idx += stride;
        }

        if comptime!(with_outliers) {
            if lane < 16usize {
                let e0 = outliers[row0 * 16usize + lane];
                let c0 = (e0 & 0xFFFFu32) as usize;
                let d0 = unpack_bf16_hi(e0);
                if c0 < cols_u && d0 != 0.0f32 {
                    acc0 = fma(d0, x_rot_s[c0], acc0);
                }
                if row0 + 1usize < rows_u {
                    let e1 = outliers[(row0 + 1usize) * 16usize + lane];
                    let c1 = (e1 & 0xFFFFu32) as usize;
                    let d1 = unpack_bf16_hi(e1);
                    if c1 < cols_u && d1 != 0.0f32 {
                        acc1 = fma(d1, x_rot_s[c1], acc1);
                    }
                }
            } else {
                let k = lane - 16usize;
                if row0 + 2usize < rows_u {
                    let e2 = outliers[(row0 + 2usize) * 16usize + k];
                    let c2 = (e2 & 0xFFFFu32) as usize;
                    let d2 = unpack_bf16_hi(e2);
                    if c2 < cols_u && d2 != 0.0f32 {
                        acc2 = fma(d2, x_rot_s[c2], acc2);
                    }
                }
                if row0 + 3usize < rows_u {
                    let e3 = outliers[(row0 + 3usize) * 16usize + k];
                    let c3 = (e3 & 0xFFFFu32) as usize;
                    let d3 = unpack_bf16_hi(e3);
                    if c3 < cols_u && d3 != 0.0f32 {
                        acc3 = fma(d3, x_rot_s[c3], acc3);
                    }
                }
            }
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

/// Apple Silicon `metal-native` `U3_SLICED` / `U_SPQ3_LDLQ` row-pair (`2` rows/simdgroup) decode
/// GEMV with `float4` SIMD FMA and 100%-lane-utilized fused BF16 sparse outlier accumulation.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u3_rowpair_vec4_metal_kernel(
    plane_b2: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
    #[comptime] with_outliers: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            if comptime!(!prefix_2bit) {
                let v1 = plane_b1[base * 2usize + sub];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    if comptime!(prefix_2bit) {
                        d0 = dot4_u2_scalar(h0 >> sh2, xv, d0);
                        d1 = dot4_u2_scalar(h1 >> sh2, xv, d1);
                    } else {
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        d0 = dot4_u3_scalar(h0 >> sh2, m0 >> sh1, xv, d0);
                        d1 = dot4_u3_scalar(h1 >> sh2, m1 >> sh1, xv, d1);
                    }
                }
            }

            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 3.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
            }
            b_idx += stride;
        }

        if comptime!(with_outliers) {
            // Branchless coalesced 128-byte outlier load across all 32 lanes (row0 + row1 simultaneously).
            let is_r1 = lane >= 16usize;
            let r_ol = select(is_r1, row0 + 1usize, row0);
            let k_ol = lane & 15usize;
            if r_ol < rows_u {
                let e = outliers[r_ol * 16usize + k_ol];
                let c = (e & 0xFFFFu32) as usize;
                let d = unpack_bf16_hi(e);
                let c_safe = select(c < cols_u, c, 0usize);
                let v = select(c < cols_u && d != 0.0f32, d * x_rot_s[c_safe], 0.0f32);
                acc0 += select(is_r1, 0.0f32, v);
                acc1 += select(is_r1, v, 0.0f32);
            }
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_u3_metal_inner(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
    with_outliers: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b2.len.is_multiple_of(4)
        || !plane_b1.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    // Live Apple M4 A/B confirms rpp=2 (low register footprint, 2x simdgroup grid) beats rpp=4
    // by 1.4x-2.3x across DQ3X/DQ5/DQ6 (reaching 81.5-91.7 GB/s on M4).
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 2 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_u3_rowpair_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b2.as_vec2_arg(),
                plane_b1.as_vec2_arg(),
                scales.as_arg(),
                outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_2bit,
                with_outliers,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_u3_rowquad_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b2.as_vec4_arg(),
                plane_b1.as_vec4_arg(),
                scales.as_arg(),
                outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_2bit,
                with_outliers,
            );
        }
    }
    dev.record_launch();
    true
}

/// Launch the vectorized Apple Silicon Metal `U3_SLICED` (`DQ3`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u3_sliced_metal(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
) -> bool {
    launch_u3_metal_inner(
        dev,
        plane_b2,
        plane_b1,
        scales,
        scales,
        x_rot,
        out,
        rows,
        cols,
        prefix_2bit,
        false,
    )
}

/// Launch the fused Apple Silicon Metal `U_SPQ3_LDLQ` (`DQ3X`) decode GEMV (dense 3-bit + 16
/// BF16 sparse outliers per row in a single kernel launch) when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_ldlq_metal(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    launch_u3_metal_inner(
        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, rows, cols, false, true,
    )
}

/// Apple Silicon `metal-native` `U_PROG45` (`DQ5`) row-quad (`4` rows/simdgroup) decode GEMV
/// using 100%-coalesced 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and conditional
/// `plane_b1` skipping in 4-bit prefix mode.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowquad_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            let mut m2 = 0u32;
            let mut m3 = 0u32;
            if comptime!(!prefix_4bit) {
                let v1 = plane_b1[base];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
                m2 = v1.extract(2usize);
                m3 = v1.extract(3usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[base * 4usize + chunk];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
                let w2 = v4.extract(2usize);
                let w3 = v4.extract(3usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    if comptime!(prefix_4bit) {
                        d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                        d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                        d2 = dot4_u4_scalar(w2 >> sh4, xv, d2);
                        d3 = dot4_u4_scalar(w3 >> sh4, xv, d3);
                    } else {
                        let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                        d0 = dot4_u5_scalar(w0 >> sh4, m0 >> sh1, xv, d0);
                        d1 = dot4_u5_scalar(w1 >> sh4, m1 >> sh1, xv, d1);
                        d2 = dot4_u5_scalar(w2 >> sh4, m2 >> sh1, xv, d2);
                        d3 = dot4_u5_scalar(w3 >> sh4, m3 >> sh1, xv, d3);
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
            } else {
                let x_bias = 15.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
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

/// Apple Silicon `metal-native` `U_PROG45` (`DQ5`) row-pair (`2` rows/simdgroup) decode GEMV
/// with `float4` SIMD FMA and conditional `plane_b1` skipping.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowpair_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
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

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            if comptime!(!prefix_4bit) {
                let v1 = plane_b1[base * 2usize + sub];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    if comptime!(prefix_4bit) {
                        d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                        d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                    } else {
                        let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                        d0 = dot4_u5_scalar(w0 >> sh4, m0 >> sh1, xv, d0);
                        d1 = dot4_u5_scalar(w1 >> sh4, m1 >> sh1, xv, d1);
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 15.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

/// Launch the vectorized Apple Silicon Metal `U_PROG45` (`DQ5`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_metal(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b1.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    // Live Apple M4 A/B confirms rpp=2 (low register footprint, 2x simdgroup grid) beats rpp=4
    // by 1.4x-2.3x across DQ3X/DQ5/DQ6 (reaching 81.5-91.7 GB/s on M4).
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 2 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uprog45_rowpair_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b4.as_vec2_arg(),
                plane_b1.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_4bit,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uprog45_rowquad_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b4.as_vec4_arg(),
                plane_b1.as_vec4_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_4bit,
            );
        }
    }
    dev.record_launch();
    true
}

/// Apple Silicon `metal-native` `U_PROG46` (`DQ6`) row-quad (`4` rows/simdgroup) decode GEMV
/// using 100%-coalesced 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and conditional
/// `plane_b2` skipping when `prefix_bits == 4`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_rowquad_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b2: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_bits: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let mut l0 = 0u32;
                let mut l1 = 0u32;
                let mut l2 = 0u32;
                let mut l3 = 0u32;
                if comptime!(prefix_bits > 4u32) {
                    let v2 = plane_b2[base * 2usize + half];
                    l0 = v2.extract(0usize);
                    l1 = v2.extract(1usize);
                    l2 = v2.extract(2usize);
                    l3 = v2.extract(3usize);
                }

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[base * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        if comptime!(prefix_bits <= 4u32) {
                            d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                            d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                            d2 = dot4_u4_scalar(w2 >> sh4, xv, d2);
                            d3 = dot4_u4_scalar(w3 >> sh4, xv, d3);
                        } else if comptime!(prefix_bits == 5u32) {
                            d0 = dot4_u5_from_b2_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u5_from_b2_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                            d2 = dot4_u5_from_b2_scalar(w2 >> sh4, l2 >> sh2, xv, d2);
                            d3 = dot4_u5_from_b2_scalar(w3 >> sh4, l3 >> sh2, xv, d3);
                        } else {
                            d0 = dot4_u6_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u6_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                            d2 = dot4_u6_scalar(w2 >> sh4, l2 >> sh2, xv, d2);
                            d3 = dot4_u6_scalar(w3 >> sh4, l3 >> sh2, xv, d3);
                        }
                    }
                }
            }

            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * sum_x;
                acc0 = fma(s0, fma(4.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(4.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(4.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(4.0f32, d3, -x_bias), acc3);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
            } else {
                let x_bias = 31.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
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

/// Apple Silicon `metal-native` `U_PROG46` (`DQ6`) row-pair (`2` rows/simdgroup) decode GEMV
/// with `float4` SIMD FMA and conditional `plane_b2` skipping.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_rowpair_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_bits: u32,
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

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let mut l0 = 0u32;
                let mut l1 = 0u32;
                if comptime!(prefix_bits > 4u32) {
                    let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                    l0 = v2.extract(0usize);
                    l1 = v2.extract(1usize);
                }

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        if comptime!(prefix_bits <= 4u32) {
                            d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                            d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                        } else if comptime!(prefix_bits == 5u32) {
                            d0 = dot4_u5_from_b2_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u5_from_b2_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                        } else {
                            d0 = dot4_u6_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u6_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                        }
                    }
                }
            }

            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * sum_x;
                acc0 = fma(s0, fma(4.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(4.0f32, d1, -x_bias), acc1);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 31.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

/// Launch the vectorized Apple Silicon Metal `U_PROG46` (`DQ6`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_metal(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b2.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let pb = (prefix_bits as u32).clamp(4, 6);
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 2 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uprog46_rowpair_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b4.as_vec2_arg(),
                plane_b2.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                pb,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uprog46_rowquad_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b4.as_vec4_arg(),
                plane_b2.as_vec4_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                pb,
            );
        }
    }
    dev.record_launch();
    true
}

/// Fused gated-MLP activation kind for Apple Silicon single-launch `gate + up + act` GEMV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMlpAct {
    /// `silu(gate) * up = (gate / (1 + exp(-gate))) * up` (Qwen / Llama / MuseGlimmer / MiniMax).
    SwiGlu = 0,
    /// `gelu_tanh(gate) * up = 0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3))) * up` (Gemma 4).
    GeGlu = 1,
}

#[cube]
#[inline]
fn metal_tanh_safe(x: f32) -> f32 {
    let ax = f32::abs(x);
    let e = f32::exp(-2.0f32 * ax);
    let t = (1.0f32 - e) / (1.0f32 + e);
    select(x >= 0.0f32, t, -t)
}

#[cube]
#[inline]
fn metal_mlp_act(g: f32, u: f32, #[comptime] act_kind: u32) -> f32 {
    if comptime!(act_kind == 1u32) {
        let inner = 0.797_884_6f32 * g * fma(0.044715f32, g * g, 1.0f32);
        0.5f32 * g * (1.0f32 + metal_tanh_safe(inner)) * u
    } else {
        (g / (1.0f32 + f32::exp(-g))) * u
    }
}

#[cube]
#[inline]
fn uprog24_dot4_scalar(hh: u32, ll: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u4_to_f32_magic((((hh >> 6u32) & 3u32) << 2u32) | ((ll >> 6u32) & 3u32)),
        xv.extract(3usize),
        fma(
            u4_to_f32_magic((((hh >> 4u32) & 3u32) << 2u32) | ((ll >> 4u32) & 3u32)),
            xv.extract(2usize),
            fma(
                u4_to_f32_magic((((hh >> 2u32) & 3u32) << 2u32) | ((ll >> 2u32) & 3u32)),
                xv.extract(1usize),
                fma(
                    u4_to_f32_magic(((hh & 3u32) << 2u32) | (ll & 3u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

/// Apple Silicon single-launch fused `U_PROG24` (`DQ4`) `gate + up + SwiGLU/GeGLU` decode GEMV.
///
/// One Wave32 simdgroup computes `gate[row]` and `up[row]` simultaneously (2 weight rows/simdgroup,
/// matching `rpp=2` register pressure while reading `x_rot` ONCE via 128-bit `float4` and
/// eliminating both intermediate `gate`/`up` DRAM buffers and 2 kernel launches).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_gate_up_act_metal_kernel(
    g_hi: &[Vector<u32, Const<4>>],
    g_lo: &[Vector<u32, Const<4>>],
    g_scales: &[Vector<u32, Const<2>>],
    u_hi: &[Vector<u32, Const<4>>],
    u_lo: &[Vector<u32, Const<4>>],
    u_scales: &[Vector<u32, Const<2>>],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let pairs_per_row = (cols as usize) / 64usize;

    let mut g_acc = 0.0f32;
    let mut u_acc = 0.0f32;

    if row < rows_u {
        let rq = row / 4usize;
        let sc_sh = ((row & 3usize) * 8usize) as u32;
        let r_off = row * pairs_per_row;
        let sc_row = rq * pairs_per_row;

        let mut p_idx = lane;
        while p_idx < pairs_per_row {
            let gsp = g_scales[sc_row + p_idx];
            let usp = u_scales[sc_row + p_idx];
            let ghv = g_hi[r_off + p_idx];
            let glv = g_lo[r_off + p_idx];
            let uhv = u_hi[r_off + p_idx];
            let ulv = u_lo[r_off + p_idx];

            #[unroll]
            for blk_in_pair in 0..2usize {
                let gs = unpack_ue5m3(gsp.extract(blk_in_pair) >> sc_sh);
                let us = unpack_ue5m3(usp.extract(blk_in_pair) >> sc_sh);

                let mut gd = 0.0f32;
                let mut ud = 0.0f32;
                let mut sum_x = 0.0f32;

                #[unroll]
                for half in 0..2usize {
                    let w_idx = blk_in_pair * 2usize + half;
                    let gh = ghv.extract(w_idx);
                    let gl = glv.extract(w_idx);
                    let uh = uhv.extract(w_idx);
                    let ul = ulv.extract(w_idx);
                    let xb = (p_idx * 2usize + blk_in_pair) * 8usize + half * 4usize;

                    #[unroll]
                    for k4 in 0..4usize {
                        let xv = x_rot[xb + k4];
                        sum_x += hsum_vec4(xv);
                        let sh8 = (k4 * 8usize) as u32;
                        gd = uprog24_dot4_scalar(gh >> sh8, gl >> sh8, xv, gd);
                        ud = uprog24_dot4_scalar(uh >> sh8, ul >> sh8, xv, ud);
                    }
                }

                let bias = 7.5f32 * sum_x;
                g_acc = fma(gs, gd - bias, g_acc);
                u_acc = fma(us, ud - bias, u_acc);
            }
            p_idx += stride;
        }
    }

    let g = plane_sum(g_acc);
    let u = plane_sum(u_acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = metal_mlp_act(g, u, act_kind);
    }
}

/// Launch single-launch fused Metal `U_PROG24` (`DQ4`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_gate_up_act_metal(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(64)
        || !g_hi.len.is_multiple_of(4)
        || !g_lo.len.is_multiple_of(4)
        || !g_scales.len.is_multiple_of(2)
        || !u_hi.len.is_multiple_of(4)
        || !u_lo.len.is_multiple_of(4)
        || !u_scales.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows, cdim);
    unsafe {
        gemv_uprog24_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_hi.as_vec4_arg(),
            g_lo.as_vec4_arg(),
            g_scales.as_vec2_arg(),
            u_hi.as_vec4_arg(),
            u_lo.as_vec4_arg(),
            u_scales.as_vec2_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act as u32,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode
/// GEMV (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads, 128-bit `float4` `x_rot` shared across all 4 weight rows, and all 32 lanes active for
/// fused BF16 sparse outliers: 5 launches -> 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uspq3_gate_up_act_metal_kernel(
    g_b2: &[Vector<u32, Const<2>>],
    g_b1: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    g_outliers: &[u32],
    u_b2: &[Vector<u32, Const<2>>],
    u_b1: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    u_outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    if row0 < rows_u {
        let rq = rp / 2usize;
        let pair = rp & 1usize;
        let sc_sh = (pair * 16usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base] >> sc_sh;
            let usw = u_scales[base] >> sc_sh;
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);

            let gm = g_b1[base * 2usize + pair];
            let um = u_b1[base * 2usize + pair];
            let gm0 = gm.extract(0usize);
            let gm1 = gm.extract(1usize);
            let um0 = um.extract(0usize);
            let um1 = um.extract(1usize);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh = g_b2[(base * 2usize + half) * 2usize + pair];
                let uh = u_b2[(base * 2usize + half) * 2usize + pair];
                let gh0 = gh.extract(0usize);
                let gh1 = gh.extract(1usize);
                let uh0 = uh.extract(0usize);
                let uh1 = uh.extract(1usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;
                    gd0 = dot4_u3_scalar(gh0 >> sh2, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u3_scalar(gh1 >> sh2, gm1 >> sh1, xv, gd1);
                    ud0 = dot4_u3_scalar(uh0 >> sh2, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u3_scalar(uh1 >> sh2, um1 >> sh1, xv, ud1);
                }
            }

            let bias = 3.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }

        // Branchless coalesced 128-byte outlier loads across all 32 lanes (row0 + row1 simultaneously).
        let is_r1 = lane >= 16usize;
        let r_ol = select(is_r1, row1, row0);
        let k_ol = lane & 15usize;
        if r_ol < rows_u {
            let eg = g_outliers[r_ol * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let cg_safe = select(cg < cols_u, cg, 0usize);
            let vg = select(cg < cols_u && dg != 0.0f32, dg * x_rot_s[cg_safe], 0.0f32);
            g0 += select(is_r1, 0.0f32, vg);
            g1 += select(is_r1, vg, 0.0f32);

            let eu = u_outliers[r_ol * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let cu_safe = select(cu < cols_u, cu, 0usize);
            let vu = select(cu < cols_u && du != 0.0f32, du * x_rot_s[cu_safe], 0.0f32);
            u0 += select(is_r1, 0.0f32, vu);
            u1 += select(is_r1, vu, 0.0f32);
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row1 < rows_u {
            out[row1] = metal_mlp_act(fg1, fu1, act_kind);
        }
    }
}

/// Apple Silicon single-launch fused `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode
/// GEMV (`rpp=4` = 1 full Row-Quad / 4 output rows / 8 weight rows per Wave32 simdgroup with
/// 128-bit `uint4` coalesced Row-Quad loads and 8× `x_rot` reuse).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uspq3_rowquad_gate_up_act_metal_kernel(
    g_b2: &[Vector<u32, Const<4>>],
    g_b1: &[Vector<u32, Const<4>>],
    g_scales: &[u32],
    g_outliers: &[u32],
    u_b2: &[Vector<u32, Const<4>>],
    u_b1: &[Vector<u32, Const<4>>],
    u_scales: &[u32],
    u_outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base];
            let usw = u_scales[base];
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let gs2 = unpack_ue5m3(gsw >> 16u32);
            let gs3 = unpack_ue5m3(gsw >> 24u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);
            let us2 = unpack_ue5m3(usw >> 16u32);
            let us3 = unpack_ue5m3(usw >> 24u32);

            let gm = g_b1[base];
            let um = u_b1[base];
            let gm0 = gm.extract(0usize);
            let gm1 = gm.extract(1usize);
            let gm2 = gm.extract(2usize);
            let gm3 = gm.extract(3usize);
            let um0 = um.extract(0usize);
            let um1 = um.extract(1usize);
            let um2 = um.extract(2usize);
            let um3 = um.extract(3usize);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut gd2 = 0.0f32;
            let mut gd3 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut ud2 = 0.0f32;
            let mut ud3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh = g_b2[base * 2usize + half];
                let uh = u_b2[base * 2usize + half];
                let gh0 = gh.extract(0usize);
                let gh1 = gh.extract(1usize);
                let gh2 = gh.extract(2usize);
                let gh3 = gh.extract(3usize);
                let uh0 = uh.extract(0usize);
                let uh1 = uh.extract(1usize);
                let uh2 = uh.extract(2usize);
                let uh3 = uh.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;
                    gd0 = dot4_u3_scalar(gh0 >> sh2, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u3_scalar(gh1 >> sh2, gm1 >> sh1, xv, gd1);
                    gd2 = dot4_u3_scalar(gh2 >> sh2, gm2 >> sh1, xv, gd2);
                    gd3 = dot4_u3_scalar(gh3 >> sh2, gm3 >> sh1, xv, gd3);
                    ud0 = dot4_u3_scalar(uh0 >> sh2, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u3_scalar(uh1 >> sh2, um1 >> sh1, xv, ud1);
                    ud2 = dot4_u3_scalar(uh2 >> sh2, um2 >> sh1, xv, ud2);
                    ud3 = dot4_u3_scalar(uh3 >> sh2, um3 >> sh1, xv, ud3);
                }
            }

            let bias = 3.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            g2 = fma(gs2, gd2 - bias, g2);
            g3 = fma(gs3, gd3 - bias, g3);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            u2 = fma(us2, ud2 - bias, u2);
            u3 = fma(us3, ud3 - bias, u3);
            b_idx += stride;
        }

        // Branchless coalesced 128-byte outlier loads: pass 0 = (row0, row1), pass 1 = (row2, row3).
        let is_hi = lane >= 16usize;
        let k_ol = lane & 15usize;
        let r_a = select(is_hi, row0 + 1usize, row0);
        if r_a < rows_u {
            let eg = g_outliers[r_a * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let vg = select(
                cg < cols_u && dg != 0.0f32,
                dg * x_rot_s[select(cg < cols_u, cg, 0usize)],
                0.0f32,
            );
            g0 += select(is_hi, 0.0f32, vg);
            g1 += select(is_hi, vg, 0.0f32);

            let eu = u_outliers[r_a * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let vu = select(
                cu < cols_u && du != 0.0f32,
                du * x_rot_s[select(cu < cols_u, cu, 0usize)],
                0.0f32,
            );
            u0 += select(is_hi, 0.0f32, vu);
            u1 += select(is_hi, vu, 0.0f32);
        }
        let r_b = select(is_hi, row0 + 3usize, row0 + 2usize);
        if r_b < rows_u {
            let eg = g_outliers[r_b * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let vg = select(
                cg < cols_u && dg != 0.0f32,
                dg * x_rot_s[select(cg < cols_u, cg, 0usize)],
                0.0f32,
            );
            g2 += select(is_hi, 0.0f32, vg);
            g3 += select(is_hi, vg, 0.0f32);

            let eu = u_outliers[r_b * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let vu = select(
                cu < cols_u && du != 0.0f32,
                du * x_rot_s[select(cu < cols_u, cu, 0usize)],
                0.0f32,
            );
            u2 += select(is_hi, 0.0f32, vu);
            u3 += select(is_hi, vu, 0.0f32);
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    let fg2 = plane_sum(g2);
    let fu2 = plane_sum(u2);
    let fg3 = plane_sum(g3);
    let fu3 = plane_sum(u3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = metal_mlp_act(fg1, fu1, act_kind);
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = metal_mlp_act(fg2, fu2, act_kind);
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = metal_mlp_act(fg3, fu3, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_gate_up_act_metal(
    dev: &Device,
    g_b2: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_outliers: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b2.len.is_multiple_of(4)
        || !g_b1.len.is_multiple_of(4)
        || !u_b2.len.is_multiple_of(4)
        || !u_b1.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    #[cfg(test)]
    let rpp = {
        let ov = TEST_DQ3X_FUSED_RPP.load(std::sync::atomic::Ordering::Relaxed);
        if ov == 2 || ov == 4 {
            ov
        } else {
            rpp_override.unwrap_or(2)
        }
    };
    #[cfg(not(test))]
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 4 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uspq3_rowquad_gate_up_act_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_b2.as_vec4_arg(),
                g_b1.as_vec4_arg(),
                g_scales.as_arg(),
                g_outliers.as_arg(),
                u_b2.as_vec4_arg(),
                u_b1.as_vec4_arg(),
                u_scales.as_arg(),
                u_outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                act as u32,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uspq3_gate_up_act_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_b2.as_vec2_arg(),
                g_b1.as_vec2_arg(),
                g_scales.as_arg(),
                g_outliers.as_arg(),
                u_b2.as_vec2_arg(),
                u_b1.as_vec2_arg(),
                u_scales.as_arg(),
                u_outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                act as u32,
            );
        }
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `U_PROG45` (`DQ5`) `gate + up + SwiGLU/GeGLU` decode GEMV
/// (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads and 128-bit `float4` `x_rot` shared across all 4 weight rows).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_gate_up_act_metal_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b1: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b1: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    if row0 < rows_u {
        let rq = rp / 2usize;
        let pair = rp & 1usize;
        let sc_sh = (pair * 16usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base] >> sc_sh;
            let usw = u_scales[base] >> sc_sh;
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);

            let gm = g_b1[base * 2usize + pair];
            let um = u_b1[base * 2usize + pair];
            let gm0 = gm.extract(0usize);
            let gm1 = gm.extract(1usize);
            let um0 = um.extract(0usize);
            let um1 = um.extract(1usize);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let gw = g_b4[(base * 4usize + chunk) * 2usize + pair];
                let uw = u_b4[(base * 4usize + chunk) * 2usize + pair];
                let gw0 = gw.extract(0usize);
                let gw1 = gw.extract(1usize);
                let uw0 = uw.extract(0usize);
                let uw1 = uw.extract(1usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                    gd0 = dot4_u5_scalar(gw0 >> sh4, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u5_scalar(gw1 >> sh4, gm1 >> sh1, xv, gd1);
                    ud0 = dot4_u5_scalar(uw0 >> sh4, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u5_scalar(uw1 >> sh4, um1 >> sh1, xv, ud1);
                }
            }

            let bias = 15.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row1 < rows_u {
            out[row1] = metal_mlp_act(fg1, fu1, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_PROG45` (`DQ5`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_gate_up_act_metal(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b4.len.is_multiple_of(2)
        || !g_b1.len.is_multiple_of(2)
        || !u_b4.len.is_multiple_of(2)
        || !u_b1.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
    unsafe {
        gemv_uprog45_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_b4.as_vec2_arg(),
            g_b1.as_vec2_arg(),
            g_scales.as_arg(),
            u_b4.as_vec2_arg(),
            u_b1.as_vec2_arg(),
            u_scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act as u32,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `U_PROG46` (`DQ6`) `gate + up + SwiGLU/GeGLU` decode GEMV
/// (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads and 128-bit `float4` `x_rot` shared across all 4 weight rows).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_gate_up_act_metal_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b2: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b2: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    if row0 < rows_u {
        let rq = rp / 2usize;
        let pair = rp & 1usize;
        let sc_sh = (pair * 16usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base] >> sc_sh;
            let usw = u_scales[base] >> sc_sh;
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gl = g_b2[(base * 2usize + half) * 2usize + pair];
                let ul = u_b2[(base * 2usize + half) * 2usize + pair];
                let gl0 = gl.extract(0usize);
                let gl1 = gl.extract(1usize);
                let ul0 = ul.extract(0usize);
                let ul1 = ul.extract(1usize);

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let gw = g_b4[(base * 4usize + chunk) * 2usize + pair];
                    let uw = u_b4[(base * 4usize + chunk) * 2usize + pair];
                    let gw0 = gw.extract(0usize);
                    let gw1 = gw.extract(1usize);
                    let uw0 = uw.extract(0usize);
                    let uw1 = uw.extract(1usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        gd0 = dot4_u6_scalar(gw0 >> sh4, gl0 >> sh2, xv, gd0);
                        gd1 = dot4_u6_scalar(gw1 >> sh4, gl1 >> sh2, xv, gd1);
                        ud0 = dot4_u6_scalar(uw0 >> sh4, ul0 >> sh2, xv, ud0);
                        ud1 = dot4_u6_scalar(uw1 >> sh4, ul1 >> sh2, xv, ud1);
                    }
                }
            }

            let bias = 31.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row1 < rows_u {
            out[row1] = metal_mlp_act(fg1, fu1, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_PROG46` (`DQ6`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_gate_up_act_metal(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b2: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b4.len.is_multiple_of(2)
        || !g_b2.len.is_multiple_of(2)
        || !u_b4.len.is_multiple_of(2)
        || !u_b2.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
    unsafe {
        gemv_uprog46_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_b4.as_vec2_arg(),
            g_b2.as_vec2_arg(),
            g_scales.as_arg(),
            u_b4.as_vec2_arg(),
            u_b2.as_vec2_arg(),
            u_scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act as u32,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `Q4_K` SoA `gate + up + SwiGLU/GeGLU` decode GEMV (`B=1`).
///
/// Supports both compact 148 B (`Q4KSoACompact`, `compact == true`) and legacy 160 B (`Q4KSoA`,
/// `compact == false`) layouts. One Wave32 simdgroup computes `gate[row]` + `up[row]` (2 weight
/// rows/simdgroup, sharing 128-bit `float4` activation loads and eliminating 2 launches + both
/// intermediate DRAM buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_gate_up_act_metal_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_sm: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_sm: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let blocks_per_row = (cols as usize) / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut g_acc = 0.0f32;
    let mut u_acc = 0.0f32;

    if row < rows_u {
        let rq = row * v_end;
        let rsm = row * sm_row;

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let (gd1, gm1, gd2, gm2) = if compact {
                unpack_q4k_compact_chunk(g_sm, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = g_sm[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = g_sm[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (ud1, um1, ud2, um2) = if compact {
                unpack_q4k_compact_chunk(u_sm, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = u_sm[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = u_sm[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };

            let qv_g = g_qs[rq + v_idx];
            let qv_u = u_qs[rq + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut gd_lo = 0.0f32;
            let mut gd_hi = 0.0f32;
            let mut ud_lo = 0.0f32;
            let mut ud_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + 8usize + wi];
                let qg = qv_g.extract(wi);
                let qu = qv_u.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let bg = (qg >> sh) & 0xFFu32;
                    gd_lo = fma(u4_to_f32_magic(bg & 0x0Fu32), xl, gd_lo);
                    gd_hi = fma(u4_to_f32_magic(bg >> 4u32), xh, gd_hi);

                    let bu = (qu >> sh) & 0xFFu32;
                    ud_lo = fma(u4_to_f32_magic(bu & 0x0Fu32), xl, ud_lo);
                    ud_hi = fma(u4_to_f32_magic(bu >> 4u32), xh, ud_hi);
                }
            }

            g_acc += (gd1 * gd_lo - gm1 * x_lo_sum) + (gd2 * gd_hi - gm2 * x_hi_sum);
            u_acc += (ud1 * ud_lo - um1 * x_lo_sum) + (ud2 * ud_hi - um2 * x_hi_sum);
            v_idx += stride;
        }
    }

    let g = plane_sum(g_acc);
    let u = plane_sum(u_acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = metal_mlp_act(g, u, act_kind);
    }
}

/// Launch single-launch fused Metal `Q4_K` SoA (`compact` 148 B or legacy 160 B) `gate + up + act`
/// decode GEMV (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_gate_up_act_metal(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_sm: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_sm: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    compact: bool,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows < 32
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_qs.len.is_multiple_of(4)
        || !u_qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_gemv_grid_rpp(dev, rows, cdim, 1);
    unsafe {
        gemv_q4k_soa_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_sm.as_arg(),
            u_qs.as_vec4_arg(),
            u_sm.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
            act as u32,
        );
    }
    dev.record_launch();
    true
}
