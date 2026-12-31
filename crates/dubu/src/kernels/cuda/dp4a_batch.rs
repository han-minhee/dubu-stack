//! Warp32 DP4A batched decode (`B = 2..=16`) CUDA kernels for `Q4_K Direct`, `Q4_K SoA`,
//! `Q6_K SoA`, and `U_PROG24`.
//!
//! Eliminates the `B = 2..=8` scalar-FP32 fallback cliff and `B = 9..=16` `64x128` WMMA
//! padding/under-occupancy on NVIDIA GPUs by quantizing `x[B, cols]` to `Q8_1` once into a
//! zero-allocation steady-state thread-local scratch pool (CUDA Graph capture safe) and reading
//! each quantized weight matrix once while computing integer `dp4a` dots across all `B` tokens.

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{
    q4k_soa_is_compact, q6k_soa_is_compact, unpack_q4k_compact_chunk, unpack_q6k_compact_pair,
};
use crate::kernels::quant::{spread_2bit_x4, unpack_ue5m3};
use cubecl::prelude::*;
use std::cell::RefCell;

/// Maximum decode batch size handled by Warp32 DP4A batched CUDA kernels.
pub const CUDA_DP4A_MAX_BATCH: usize = 16;

/// Escape hatch (`DUBU_CUDA_BATCH_DP4A=0`) for clean A/B benchmarking.
#[inline]
pub fn cuda_batch_dp4a_enabled() -> bool {
    #[cfg(test)]
    match CUDA_BATCH_DP4A_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DUBU_CUDA_BATCH_DP4A")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    })
}

#[cfg(test)]
static CUDA_BATCH_DP4A_TEST_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn set_cuda_batch_dp4a_test_override(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CUDA_BATCH_DP4A_TEST_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn cuda_batch_dp4a_eligible(dev: &Device) -> bool {
    cuda_batch_dp4a_enabled()
        && dev.profile.backend_name == "cuda"
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.has_fixed_plane_dim(32)
}

#[inline]
fn cuda_batch_dp4a_grid(dev: &Device, rows: usize) -> (u32, u32, u32) {
    let cube_dim = dev.cube_dim_1d(128).max(32);
    let planes_per_cube = (cube_dim / 32).max(1);
    let total_cubes = (rows as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

/// Reusable per-thread `Q8_1` activation scratch pool so batched CUDA DP4A decode performs zero
/// device allocations in steady state and remains safe inside CUDA Graph capture/replay.
struct CudaBatchQ8Scratch {
    fingerprint: String,
    cap_elems: usize,
    x_qs: GpuBuffer,
    x_scales: GpuBuffer,
    x_sums: GpuBuffer,
}

thread_local! {
    static CUDA_BATCH_Q8_SCRATCH: RefCell<Option<CudaBatchQ8Scratch>> = const { RefCell::new(None) };
}

fn with_quantized_x_q8_1_sums<F>(dev: &Device, x: &GpuBuffer, n_elems: usize, f: F)
where
    F: FnOnce(&GpuBuffer, &GpuBuffer, &GpuBuffer),
{
    const DEFAULT_CAP_ELEMS: usize = CUDA_DP4A_MAX_BATCH * 16384;
    CUDA_BATCH_Q8_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let need_alloc = match guard.as_ref() {
            Some(s) => s.fingerprint != dev.fingerprint || s.cap_elems < n_elems,
            None => true,
        };
        if need_alloc {
            let cap_elems = n_elems.max(DEFAULT_CAP_ELEMS).next_multiple_of(256);
            let cap_blocks = cap_elems / 32;
            let x_qs = dev.empty_u32(cap_blocks * 8);
            let x_scales = dev.empty_f32(cap_blocks);
            let x_sums = dev.empty_u32(cap_blocks);
            *guard = Some(CudaBatchQ8Scratch {
                fingerprint: dev.fingerprint.clone(),
                cap_elems,
                x_qs,
                x_scales,
                x_sums,
            });
        }
        if let Some(s) = guard.as_ref() {
            crate::kernels::moe::quantize_f32_to_q8_1_sums(
                dev,
                x,
                &s.x_qs,
                &s.x_scales,
                &s.x_sums,
                n_elems,
            );
            f(&s.x_qs, &s.x_scales, &s.x_sums);
        }
    });
}

#[cube]
fn decode_q4k_direct_scales_batch(
    sw0: u32,
    sw1: u32,
    sw2: u32,
    chunk: usize,
) -> (u32, u32, u32, u32) {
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

#[cube]
fn q8_1_vec4_sum_batch(xq: Vector<u32, Const<4>>) -> i32 {
    let ones = 0x0101_0101i32;
    let mut s = 0i32;
    #[unroll]
    for i in 0..4usize {
        s = dp4a(ones, i32::reinterpret(xq.extract(i)), s);
    }
    s
}

#[cube]
fn q6k_sub16_dp4a_batch(ql0: u32, ql1: u32, qh_w: u32, xq: Vector<u32, Const<4>>) -> i32 {
    let m_lo = 0x0F0F_0F0Fu32;
    let m_hi = 0x3030_3030u32;
    let q0 = ((ql0 & 0x0Fu32)
        | ((ql0 & 0xF0u32) << 4u32)
        | ((ql0 & 0x0F00u32) << 8u32)
        | ((ql0 & 0xF000u32) << 12u32))
        & m_lo;
    let h0 = (((qh_w & 0x03u32) << 4u32)
        | ((qh_w & 0x0Cu32) << 10u32)
        | ((qh_w & 0x30u32) << 16u32)
        | ((qh_w & 0xC0u32) << 22u32))
        & m_hi;
    let w0 = i32::reinterpret(q0 | h0);

    let ql0_hi = ql0 >> 16u32;
    let qh_1 = qh_w >> 8u32;
    let q1 = ((ql0_hi & 0x0Fu32)
        | ((ql0_hi & 0xF0u32) << 4u32)
        | ((ql0_hi & 0x0F00u32) << 8u32)
        | ((ql0_hi & 0xF000u32) << 12u32))
        & m_lo;
    let h1 = (((qh_1 & 0x03u32) << 4u32)
        | ((qh_1 & 0x0Cu32) << 10u32)
        | ((qh_1 & 0x30u32) << 16u32)
        | ((qh_1 & 0xC0u32) << 22u32))
        & m_hi;
    let w1 = i32::reinterpret(q1 | h1);

    let qh_2 = qh_w >> 16u32;
    let q2 = ((ql1 & 0x0Fu32)
        | ((ql1 & 0xF0u32) << 4u32)
        | ((ql1 & 0x0F00u32) << 8u32)
        | ((ql1 & 0xF000u32) << 12u32))
        & m_lo;
    let h2 = (((qh_2 & 0x03u32) << 4u32)
        | ((qh_2 & 0x0Cu32) << 10u32)
        | ((qh_2 & 0x30u32) << 16u32)
        | ((qh_2 & 0xC0u32) << 22u32))
        & m_hi;
    let w2 = i32::reinterpret(q2 | h2);

    let ql1_hi = ql1 >> 16u32;
    let qh_3 = qh_w >> 24u32;
    let q3 = ((ql1_hi & 0x0Fu32)
        | ((ql1_hi & 0xF0u32) << 4u32)
        | ((ql1_hi & 0x0F00u32) << 8u32)
        | ((ql1_hi & 0xF000u32) << 12u32))
        & m_lo;
    let h3 = (((qh_3 & 0x03u32) << 4u32)
        | ((qh_3 & 0x0Cu32) << 10u32)
        | ((qh_3 & 0x30u32) << 16u32)
        | ((qh_3 & 0xC0u32) << 22u32))
        & m_hi;
    let w3 = i32::reinterpret(q3 | h3);

    let d0 = dp4a(w0, i32::reinterpret(xq.extract(0usize)), 0i32);
    let d1 = dp4a(w1, i32::reinterpret(xq.extract(1usize)), d0);
    let d2 = dp4a(w2, i32::reinterpret(xq.extract(2usize)), d1);
    dp4a(w3, i32::reinterpret(xq.extract(3usize)), d2)
}

/// Warp32 DP4A batched decode kernel for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>` per 256-weight
/// super-block). Loads each weight chunk once and computes `dp4a` across `tile_b` (`4`, `8`, `16`)
/// tokens in registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_batch_cuda_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
    #[comptime] tile_b: usize,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let blocks_per_row = cols_u / 256usize;
    let c_end = blocks_per_row * 4usize;
    let sb_row_v4 = blocks_per_row * 9usize;
    let q8_blocks_per_row = cols_u / 32usize;
    let q8_v4_per_row = q8_blocks_per_row * 2usize;

    let mut acc = Array::<f32>::new(comptime!(tile_b));
    #[unroll]
    for b in 0..tile_b {
        acc[b] = 0.0f32;
    }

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
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_batch(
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

            #[unroll]
            for b in 0..tile_b {
                let b_safe = select(b < batch_u, b, 0usize);
                let blk_off = b_safe * q8_blocks_per_row;
                let v4_off = b_safe * q8_v4_per_row;
                let xq_lo0 = x_qs[v4_off + q8_blk_lo * 2usize];
                let xq_lo1 = x_qs[v4_off + q8_blk_lo * 2usize + 1usize];
                let xq_hi0 = x_qs[v4_off + q8_blk_hi * 2usize];
                let xq_hi1 = x_qs[v4_off + q8_blk_hi * 2usize + 1usize];
                let x_s_lo = x_scales[blk_off + q8_blk_lo];
                let x_s_hi = x_scales[blk_off + q8_blk_hi];
                let sum_lo = f32::cast_from(x_sums[blk_off + q8_blk_lo]);
                let sum_hi = f32::cast_from(x_sums[blk_off + q8_blk_hi]);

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
                let t_lo = fma(d0, f32::cast_from(dot_lo), -(min0 * sum_lo));
                let t_hi = fma(d1, f32::cast_from(dot_hi), -(min1 * sum_hi));
                acc[b] = fma(x_s_lo, t_lo, fma(x_s_hi, t_hi, acc[b]));
            }
            c_idx += stride;
        }
    }

    #[unroll]
    for b in 0..tile_b {
        let sum = plane_sum(acc[b]);
        if UNIT_POS_PLANE == 0u32 && row < rows_u && b < batch_u {
            out[b * rows_u + row] = sum;
        }
    }
}

/// Warp32 DP4A batched decode kernel for `Q4_K SoA` (`B = 2..=16`, standard & compact layouts).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_q8_1_batch_cuda_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
    #[comptime] tile_b: usize,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;
    let q8_blocks_per_row = cols_u / 32usize;
    let q8_v4_per_row = q8_blocks_per_row * 2usize;

    let mut acc = Array::<f32>::new(comptime!(tile_b));
    #[unroll]
    for b in 0..tile_b {
        acc[b] = 0.0f32;
    }

    if row < rows_u {
        let rq = row * v_end;
        let rsm = row * sm_row;
        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;

            let qv = qs[rq + v_idx];
            let (d1, m1, d2, m2) = if compact {
                unpack_q4k_compact_chunk(scales_mins, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = scales_mins[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = scales_mins[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };

            #[unroll]
            for b in 0..tile_b {
                let b_safe = select(b < batch_u, b, 0usize);
                let blk_off = b_safe * q8_blocks_per_row;
                let v4_off = b_safe * q8_v4_per_row;
                let xq_lo = x_qs[v4_off + q8_blk_lo * 2usize + half];
                let xq_hi = x_qs[v4_off + q8_blk_hi * 2usize + half];
                let x_s_lo = x_scales[blk_off + q8_blk_lo];
                let x_s_hi = x_scales[blk_off + q8_blk_hi];
                let x_sum_lo = f32::cast_from(q8_1_vec4_sum_batch(xq_lo));
                let x_sum_hi = f32::cast_from(q8_1_vec4_sum_batch(xq_hi));

                let mut dot_lo = 0i32;
                let mut dot_hi = 0i32;
                #[unroll]
                for wi in 0..4usize {
                    let qw = qv.extract(wi);
                    dot_lo = dp4a(
                        i32::reinterpret(qw & 0x0F0F_0F0Fu32),
                        i32::reinterpret(xq_lo.extract(wi)),
                        dot_lo,
                    );
                    dot_hi = dp4a(
                        i32::reinterpret((qw >> 4u32) & 0x0F0F_0F0Fu32),
                        i32::reinterpret(xq_hi.extract(wi)),
                        dot_hi,
                    );
                }
                let t_lo = fma(d1, f32::cast_from(dot_lo), -(m1 * x_sum_lo));
                let t_hi = fma(d2, f32::cast_from(dot_hi), -(m2 * x_sum_hi));
                acc[b] = fma(x_s_lo, t_lo, fma(x_s_hi, t_hi, acc[b]));
            }
            v_idx += stride;
        }
    }

    #[unroll]
    for b in 0..tile_b {
        let sum = plane_sum(acc[b]);
        if UNIT_POS_PLANE == 0u32 && row < rows_u && b < batch_u {
            out[b * rows_u + row] = sum;
        }
    }
}

/// Warp32 DP4A batched decode kernel for `Q6_K SoA` (`B = 2..=16`, coalesced `vec4` `ql` + `vec2`
/// `qh`, standard & compact scale layouts).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_q8_1_batch_cuda_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
    #[comptime] tile_b: usize,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let n_blk32 = cols_u / 32usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };
    let q8_v4_per_row = n_blk32 * 2usize;

    let mut acc = Array::<f32>::new(comptime!(tile_b));
    #[unroll]
    for b in 0..tile_b {
        acc[b] = 0.0f32;
    }

    if row < rows_u {
        let blk_row_base = row * n_blk32;
        let sc_base = row * sc_row;
        let mut blk = lane;
        while blk < n_blk32 {
            let (d0, d1) = if compact {
                let sb_off = (blk >> 3usize) * 5usize;
                let pair_idx = blk & 7usize;
                unpack_q6k_compact_pair(scales, sc_base + sb_off, pair_idx)
            } else {
                let sc = scales[sc_base + blk];
                (unpack_f16_lo(sc), unpack_f16_hi(sc))
            };
            let idx = blk_row_base + blk;
            let qlv = ql[idx];
            let qhv = qh[idx];
            let ql0 = qlv.extract(0usize);
            let ql1 = qlv.extract(1usize);
            let ql2 = qlv.extract(2usize);
            let ql3 = qlv.extract(3usize);
            let qh0 = qhv.extract(0usize);
            let qh1 = qhv.extract(1usize);

            #[unroll]
            for b in 0..tile_b {
                let b_safe = select(b < batch_u, b, 0usize);
                let blk_off = b_safe * n_blk32;
                let v4_off = b_safe * q8_v4_per_row;
                let xd = x_scales[blk_off + blk];
                let xq0 = x_qs[v4_off + blk * 2usize];
                let xq1 = x_qs[v4_off + blk * 2usize + 1usize];
                let xsum0_32 = 32i32 * q8_1_vec4_sum_batch(xq0);
                let xsum1_32 = 32i32 * q8_1_vec4_sum_batch(xq1);
                let isum0 = q6k_sub16_dp4a_batch(ql0, ql1, qh0, xq0);
                let isum1 = q6k_sub16_dp4a_batch(ql2, ql3, qh1, xq1);
                let v =
                    d0 * f32::cast_from(isum0 - xsum0_32) + d1 * f32::cast_from(isum1 - xsum1_32);
                acc[b] = fma(xd, v, acc[b]);
            }
            blk += stride;
        }
    }

    #[unroll]
    for b in 0..tile_b {
        let sum = plane_sum(acc[b]);
        if UNIT_POS_PLANE == 0u32 && row < rows_u && b < batch_u {
            out[b * rows_u + row] = sum;
        }
    }
}

/// Warp32 DP4A batched decode kernel for `U_PROG24` (`DQ4`, `2+2` bit-planes + `UE5M3` scales,
/// `B = 2..=16`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_q8_1_batch_cuda_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
    #[comptime] tile_b: usize,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let bpr = (cols as usize) / 32usize;
    let q8_v4_per_row = bpr * 2usize;

    let mut acc = Array::<f32>::new(comptime!(tile_b));
    #[unroll]
    for b in 0..tile_b {
        acc[b] = 0.0f32;
    }

    if row < rows_u {
        let rq = row / 4usize;
        let s_sh = ((row & 3usize) * 8usize) as u32;
        let row_base = row * bpr;
        let sc_base = rq * bpr;

        let mut k_blk = lane;
        while k_blk < bpr {
            let hv = plane_hi[row_base + k_blk];
            let lv = plane_lo[row_base + k_blk];
            let h0 = hv.extract(0usize);
            let h1 = hv.extract(1usize);
            let l0 = lv.extract(0usize);
            let l1 = lv.extract(1usize);
            let ws = unpack_ue5m3(scales[sc_base + k_blk] >> s_sh);
            // Hoist 2-bit plane unpacking out of the token loop (saves up to 16x ALU ops).
            let wh0 = i32::reinterpret(spread_2bit_x4(h0));
            let wh1 = i32::reinterpret(spread_2bit_x4(h0 >> 8u32));
            let wh2 = i32::reinterpret(spread_2bit_x4(h0 >> 16u32));
            let wh3 = i32::reinterpret(spread_2bit_x4(h0 >> 24u32));
            let wl0 = i32::reinterpret(spread_2bit_x4(l0));
            let wl1 = i32::reinterpret(spread_2bit_x4(l0 >> 8u32));
            let wl2 = i32::reinterpret(spread_2bit_x4(l0 >> 16u32));
            let wl3 = i32::reinterpret(spread_2bit_x4(l0 >> 24u32));
            let wh4 = i32::reinterpret(spread_2bit_x4(h1));
            let wh5 = i32::reinterpret(spread_2bit_x4(h1 >> 8u32));
            let wh6 = i32::reinterpret(spread_2bit_x4(h1 >> 16u32));
            let wh7 = i32::reinterpret(spread_2bit_x4(h1 >> 24u32));
            let wl4 = i32::reinterpret(spread_2bit_x4(l1));
            let wl5 = i32::reinterpret(spread_2bit_x4(l1 >> 8u32));
            let wl6 = i32::reinterpret(spread_2bit_x4(l1 >> 16u32));
            let wl7 = i32::reinterpret(spread_2bit_x4(l1 >> 24u32));

            #[unroll]
            for b in 0..tile_b {
                let b_safe = select(b < batch_u, b, 0usize);
                let blk_off = b_safe * bpr;
                let v4_off = b_safe * q8_v4_per_row;
                let xv0 = x_qs[v4_off + k_blk * 2usize];
                let xv1 = x_qs[v4_off + k_blk * 2usize + 1usize];
                let xd = x_scales[blk_off + k_blk];
                let x_bias = 7.5f32 * f32::cast_from(x_sums[blk_off + k_blk]);

                let xw0 = i32::reinterpret(xv0.extract(0usize));
                let xw1 = i32::reinterpret(xv0.extract(1usize));
                let xw2 = i32::reinterpret(xv0.extract(2usize));
                let xw3 = i32::reinterpret(xv0.extract(3usize));
                let xw4 = i32::reinterpret(xv1.extract(0usize));
                let xw5 = i32::reinterpret(xv1.extract(1usize));
                let xw6 = i32::reinterpret(xv1.extract(2usize));
                let xw7 = i32::reinterpret(xv1.extract(3usize));

                let mut hi_dot = 0i32;
                let mut lo_dot = 0i32;
                hi_dot = dp4a(wh0, xw0, hi_dot);
                lo_dot = dp4a(wl0, xw0, lo_dot);
                hi_dot = dp4a(wh1, xw1, hi_dot);
                lo_dot = dp4a(wl1, xw1, lo_dot);
                hi_dot = dp4a(wh2, xw2, hi_dot);
                lo_dot = dp4a(wl2, xw2, lo_dot);
                hi_dot = dp4a(wh3, xw3, hi_dot);
                lo_dot = dp4a(wl3, xw3, lo_dot);
                hi_dot = dp4a(wh4, xw4, hi_dot);
                lo_dot = dp4a(wl4, xw4, lo_dot);
                hi_dot = dp4a(wh5, xw5, hi_dot);
                lo_dot = dp4a(wl5, xw5, lo_dot);
                hi_dot = dp4a(wh6, xw6, hi_dot);
                lo_dot = dp4a(wl6, xw6, lo_dot);
                hi_dot = dp4a(wh7, xw7, hi_dot);
                lo_dot = dp4a(wl7, xw7, lo_dot);
                acc[b] = fma(
                    ws * xd,
                    f32::cast_from((hi_dot << 2i32) + lo_dot) - x_bias,
                    acc[b],
                );
            }
            k_blk += stride;
        }
    }

    #[unroll]
    for b in 0..tile_b {
        let sum = plane_sum(acc[b]);
        if UNIT_POS_PLANE == 0u32 && row < rows_u && b < batch_u {
            out[b * rows_u + row] = sum;
        }
    }
}

#[inline]
fn select_dp4a_tile_b(batch: usize) -> usize {
    if batch <= 4 {
        4
    } else if batch <= 8 {
        8
    } else {
        16
    }
}

/// Capability-gated CUDA Warp32 DP4A batched decode (`B = 2..=16`) for raw GGML `Q4_K Direct`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_batch_dp4a_cuda(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !cuda_batch_dp4a_eligible(dev)
        || !(2..=CUDA_DP4A_MAX_BATCH).contains(&batch)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let tile_b = select_dp4a_tile_b(batch);
    let (cube_dim, cubes_x, cubes_y) = cuda_batch_dp4a_grid(dev, rows);
    with_quantized_x_q8_1_sums(dev, x, batch * cols, |x_qs, x_scales, x_sums| {
        unsafe {
            gemv_q4k_direct_q8_1_batch_cuda_kernel::launch_unchecked(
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
                batch as u32,
                tile_b,
            );
        }
        dev.record_launch();
    });
    true
}

/// Capability-gated CUDA Warp32 DP4A batched decode (`B = 2..=16`) for `Q4_K SoA`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_soa_batch_dp4a_cuda(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !cuda_batch_dp4a_eligible(dev)
        || !(2..=CUDA_DP4A_MAX_BATCH).contains(&batch)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let tile_b = select_dp4a_tile_b(batch);
    let (cube_dim, cubes_x, cubes_y) = cuda_batch_dp4a_grid(dev, rows);
    with_quantized_x_q8_1_sums(dev, x, batch * cols, |x_qs, x_scales, _x_sums| {
        unsafe {
            gemv_q4k_soa_q8_1_batch_cuda_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
                tile_b,
                compact,
            );
        }
        dev.record_launch();
    });
    true
}

/// Capability-gated CUDA Warp32 DP4A batched decode (`B = 2..=16`) for `Q6_K SoA`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q6k_soa_batch_dp4a_cuda(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !cuda_batch_dp4a_eligible(dev)
        || !(2..=CUDA_DP4A_MAX_BATCH).contains(&batch)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !ql.len.is_multiple_of(4)
        || !qh.len.is_multiple_of(2)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let compact = q6k_soa_is_compact(scales.len, rows, cols);
    let tile_b = select_dp4a_tile_b(batch);
    let (cube_dim, cubes_x, cubes_y) = cuda_batch_dp4a_grid(dev, rows);
    with_quantized_x_q8_1_sums(dev, x, batch * cols, |x_qs, x_scales, _x_sums| {
        unsafe {
            gemv_q6k_soa_q8_1_batch_cuda_kernel::launch_unchecked(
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
                batch as u32,
                tile_b,
                compact,
            );
        }
        dev.record_launch();
    });
    true
}

/// Capability-gated CUDA Warp32 DP4A batched decode (`B = 2..=16`) for `U_PROG24` (`DQ4`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_batch_dp4a_cuda(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !cuda_batch_dp4a_eligible(dev)
        || !(2..=CUDA_DP4A_MAX_BATCH).contains(&batch)
        || rows == 0
        || cols < 32
        || !cols.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let tile_b = select_dp4a_tile_b(batch);
    let (cube_dim, cubes_x, cubes_y) = cuda_batch_dp4a_grid(dev, rows);
    with_quantized_x_q8_1_sums(dev, x, batch * cols, |x_qs, x_scales, x_sums| {
        unsafe {
            gemv_uprog24_q8_1_batch_cuda_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                x_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                batch as u32,
                tile_b,
            );
        }
        dev.record_launch();
    });
    true
}
