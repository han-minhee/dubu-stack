//! High-occupancy Warp32 DP4A fused `gate_up_act` (`SwiGLU` / `GeGLU`) `B=1` decode kernels
//! for NVIDIA CUDA (`Q4KDirect`, `Q4KSoA`, `Q6KSoA`, `UProg24`).
//!
//! Each warp (`PLANE_DIM = 32`) computes one fused `(gate, up)` output row per warp with
//! `wpg = 4` (`CubeDim = 128`, 100% occupancy = 48/48 warps/SM on Ada/Blackwell/DGX Spark and
//! 64/64 warps/SM on Ampere/Hopper/B200), sharing quantized activation `x_qs`/`x_scales`/`x_sums`
//! loads across Gate and Up while eliminating intermediate FFN buffers and activation launches.

use crate::kernels::activation::gelu_tanh_scalar;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::gemv::q8_0_q8_1_vec4_dot_acc;
use crate::kernels::q4k_scales::{
    q4k_soa_is_compact, q6k_soa_is_compact, unpack_q4k_compact_chunk, unpack_q6k_compact_pair,
};
use crate::kernels::quant::{spread_2bit_x4, unpack_ue5m3};
use cubecl::prelude::*;

/// Fused gated FFN activation applied directly at the end of Warp32 DP4A `gate_up` reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaFusedAct {
    SwiGlu,
    GeGlu,
}

impl CudaFusedAct {
    #[inline]
    pub const fn is_swiglu(self) -> bool {
        matches!(self, Self::SwiGlu)
    }
}

#[inline]
fn cuda_dp4a_eligible(dev: &Device) -> bool {
    dev.profile.backend_name == "cuda"
        && super::cuda_fused_dp4a_enabled()
        && dev.has_fixed_plane_dim(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
}

#[inline]
fn cuda_dp4a_grid(dev: &Device, rows: usize) -> (u32, u32, u32) {
    // 4 warps/block (128 threads) saturates Ada/Blackwell/GB10 48 warps/SM (12 blocks/SM)
    // and Ampere/Hopper/B200 64 warps/SM (16 blocks/SM) with low register pressure.
    let wpg = if rows >= 256 { 4u32 } else { 2u32 };
    let cube_dim = dev.cube_dim_1d(32 * wpg);
    let planes_per_cube = (cube_dim / 32).max(1);
    let total_cubes = (rows as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

#[cube]
fn decode_q4k_direct_scales_cuda(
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
#[allow(clippy::too_many_arguments)]
fn q4k_direct_chunk_dp4a(
    hdr: Vector<u32, Const<4>>,
    qv0: Vector<u32, Const<4>>,
    qv1: Vector<u32, Const<4>>,
    chunk: usize,
    xq_lo0: Vector<u32, Const<4>>,
    xq_lo1: Vector<u32, Const<4>>,
    xq_hi0: Vector<u32, Const<4>>,
    xq_hi1: Vector<u32, Const<4>>,
    x_s_lo: f32,
    x_s_hi: f32,
    x_sum_lo: f32,
    x_sum_hi: f32,
) -> f32 {
    let d = unpack_f16_lo(hdr.extract(0usize));
    let dmin = unpack_f16_hi(hdr.extract(0usize));
    let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_cuda(
        hdr.extract(1usize),
        hdr.extract(2usize),
        hdr.extract(3usize),
        chunk,
    );
    let d0 = d * f32::cast_from(sc0);
    let min0 = dmin * f32::cast_from(m0);
    let d1 = d * f32::cast_from(sc1);
    let min1 = dmin * f32::cast_from(m1);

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
    x_s_lo * (d0 * f32::cast_from(dot_lo) - min0 * x_sum_lo)
        + x_s_hi * (d1 * f32::cast_from(dot_hi) - min1 * x_sum_hi)
}

/// Fused Warp32 DP4A `Q4_K Direct` (`144 B` raw super-blocks) `gate_up_act` (`B=1`).
/// Shares `x_qs`, `x_scales`, and precomputed `x_sums` across Gate and Up projections.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_direct_q8_1_gate_up_act_b1_cuda_kernel(
    g_raw_v4: &[Vector<u32, Const<4>>],
    u_raw_v4: &[Vector<u32, Const<4>>],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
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

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if row < rows_u {
        let row_v_base = row * sb_row_v4;
        let mut c_idx = lane;
        while c_idx < c_end {
            let b_idx = c_idx / 4usize;
            let chunk = c_idx % 4usize;
            let sb_base = row_v_base + b_idx * 9usize;
            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;

            let xq_lo0 = x_qs[q8_blk_lo * 2usize];
            let xq_lo1 = x_qs[q8_blk_lo * 2usize + 1usize];
            let xq_hi0 = x_qs[q8_blk_hi * 2usize];
            let xq_hi1 = x_qs[q8_blk_hi * 2usize + 1usize];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let x_sum_lo = f32::cast_from(x_sums[q8_blk_lo]);
            let x_sum_hi = f32::cast_from(x_sums[q8_blk_hi]);

            let q_off0 = sb_base + 1usize + chunk * 2usize;
            let q_off1 = q_off0 + 1usize;
            acc_g += q4k_direct_chunk_dp4a(
                g_raw_v4[sb_base],
                g_raw_v4[q_off0],
                g_raw_v4[q_off1],
                chunk,
                xq_lo0,
                xq_lo1,
                xq_hi0,
                xq_hi1,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u += q4k_direct_chunk_dp4a(
                u_raw_v4[sb_base],
                u_raw_v4[q_off0],
                u_raw_v4[q_off1],
                chunk,
                xq_lo0,
                xq_lo1,
                xq_hi0,
                xq_hi1,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            c_idx += stride;
        }
    }
    let g = plane_sum(acc_g);
    let u = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        let act = if use_swiglu {
            g / (1.0f32 + f32::exp(-g))
        } else {
            gelu_tanh_scalar(g)
        };
        out[row] = act * u;
    }
}

/// Direct launch helper for CUDA Warp32 DP4A fused `Q4_K Direct` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_raw_u32: &GpuBuffer,
    u_raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) {
    debug_assert!(
        cols >= 256
            && cols.is_multiple_of(256)
            && g_raw_u32.len.is_multiple_of(4)
            && u_raw_u32.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
    );
    let (cube_dim, cubes_x, cubes_y) = cuda_dp4a_grid(dev, rows);
    unsafe {
        gemv_q4k_direct_q8_1_gate_up_act_b1_cuda_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_raw_u32.as_vec4_arg(),
            u_raw_u32.as_vec4_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act.is_swiglu(),
        );
    }
    dev.record_launch();
}

/// Capability-gated CUDA dispatch for fused `Q4_K Direct` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_raw_u32: &GpuBuffer,
    u_raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) -> bool {
    if !cuda_dp4a_eligible(dev)
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_raw_u32.len.is_multiple_of(4)
        || !u_raw_u32.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
        dev, g_raw_u32, u_raw_u32, x_qs, x_scales, x_sums, out, rows, cols, act,
    );
    true
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn q4k_soa_dp4a_step(
    qv: Vector<u32, Const<4>>,
    d1: f32,
    m1: f32,
    d2: f32,
    m2: f32,
    xq_lo: Vector<u32, Const<4>>,
    xq_hi: Vector<u32, Const<4>>,
    x_s_lo: f32,
    x_s_hi: f32,
    x_sum_lo: f32,
    x_sum_hi: f32,
) -> f32 {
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
    x_s_lo * (d1 * f32::cast_from(dot_lo) - m1 * x_sum_lo)
        + x_s_hi * (d2 * f32::cast_from(dot_hi) - m2 * x_sum_hi)
}

/// High-occupancy Warp32 DP4A `Q4_K SoA` `gate_up_act` (`SwiGLU` / `GeGLU`, `B=1`, `rpp=1, wpg=4`).
/// Halves register footprint vs 2-row-per-plane fused SoA while sharing `x_qs`/`x_scales`/`x_sum`
/// across Gate and Up projections.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_q8_1_gate_up_act_b1_cuda_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if row < rows_u {
        let rq = row * v_end;
        let rsm = row * sm_row;
        let ones = Vector::<u32, Const<4>>::new(0x0101_0101u32);

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let q8_blk_lo = b_idx * 8usize + chunk * 2usize;
            let q8_blk_hi = q8_blk_lo + 1usize;
            let xq_lo = x_qs[q8_blk_lo * 2usize + half];
            let xq_hi = x_qs[q8_blk_hi * 2usize + half];
            let x_s_lo = x_scales[q8_blk_lo];
            let x_s_hi = x_scales[q8_blk_hi];
            let x_sum_lo = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_lo, 0i32));
            let x_sum_hi = f32::cast_from(q8_0_q8_1_vec4_dot_acc(ones, xq_hi, 0i32));

            let (d1_g, m1_g, d2_g, m2_g) = if compact {
                unpack_q4k_compact_chunk(g_scales_mins, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = g_scales_mins[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = g_scales_mins[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (d1_u, m1_u, d2_u, m2_u) = if compact {
                unpack_q4k_compact_chunk(u_scales_mins, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = u_scales_mins[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = u_scales_mins[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            acc_g += q4k_soa_dp4a_step(
                g_qs[rq + v_idx],
                d1_g,
                m1_g,
                d2_g,
                m2_g,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            acc_u += q4k_soa_dp4a_step(
                u_qs[rq + v_idx],
                d1_u,
                m1_u,
                d2_u,
                m2_u,
                xq_lo,
                xq_hi,
                x_s_lo,
                x_s_hi,
                x_sum_lo,
                x_sum_hi,
            );
            v_idx += stride;
        }
    }
    let g = plane_sum(acc_g);
    let u = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        let act = if use_swiglu {
            g / (1.0f32 + f32::exp(-g))
        } else {
            gelu_tanh_scalar(g)
        };
        out[row] = act * u;
    }
}

/// Direct launch helper for CUDA Warp32 DP4A fused `Q4_K SoA` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) {
    let compact = q4k_soa_is_compact(g_scales_mins.len, rows, cols);
    debug_assert_eq!(compact, q4k_soa_is_compact(u_scales_mins.len, rows, cols));
    let (cube_dim, cubes_x, cubes_y) = cuda_dp4a_grid(dev, rows);
    unsafe {
        gemv_q4k_soa_q8_1_gate_up_act_b1_cuda_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales_mins.as_arg(),
            u_qs.as_vec4_arg(),
            u_scales_mins.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act.is_swiglu(),
            compact,
        );
    }
    dev.record_launch();
}

/// Capability-gated CUDA dispatch for fused `Q4_K SoA` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales_mins: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales_mins: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) -> bool {
    if !cuda_dp4a_eligible(dev)
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_qs.len.is_multiple_of(4)
        || !u_qs.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
        || q4k_soa_is_compact(g_scales_mins.len, rows, cols)
            != q4k_soa_is_compact(u_scales_mins.len, rows, cols)
    {
        return false;
    }
    gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
        dev,
        g_qs,
        g_scales_mins,
        u_qs,
        u_scales_mins,
        x_qs,
        x_scales,
        out,
        rows,
        cols,
        act,
    );
    true
}

#[cube]
fn q6k_blk32_dp4a_cuda(
    ql_v4: Vector<u32, Const<4>>,
    qh0: u32,
    qh1: u32,
    xq0: Vector<u32, Const<4>>,
    xq1: Vector<u32, Const<4>>,
) -> (i32, i32) {
    let mut isum0 = 0i32;
    let mut isum1 = 0i32;
    #[unroll]
    for sub in 0..2usize {
        let qh_w = if sub == 0usize { qh0 } else { qh1 };
        let xq = if sub == 0usize { xq0 } else { xq1 };
        let mut s = 0i32;
        #[unroll]
        for wi in 0..2usize {
            let qw = ql_v4.extract(sub * 2usize + wi);
            let hb = qh_w >> ((wi * 16usize) as u32);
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
            s = dp4a(
                i32::reinterpret(p0),
                i32::reinterpret(xq.extract(wi * 2usize)),
                s,
            );
            s = dp4a(
                i32::reinterpret(p1),
                i32::reinterpret(xq.extract(wi * 2usize + 1usize)),
                s,
            );
        }
        if sub == 0usize {
            isum0 = s;
        } else {
            isum1 = s;
        }
    }
    (isum0, isum1)
}

#[cube]
fn q8_1_vec4_sum_cuda(xq: Vector<u32, Const<4>>) -> i32 {
    let ones = 0x0101_0101i32;
    let mut s = 0i32;
    #[unroll]
    for i in 0..4usize {
        s = dp4a(ones, i32::reinterpret(xq.extract(i)), s);
    }
    s
}

/// Fused Warp32 DP4A `Q6_K SoA` `gate_up_act` (`SwiGLU` / `GeGLU`, `B=1`, `rpp=1, wpg=4`).
/// Uses coalesced 128-bit (`Vector<u32, 4>`) `ql` loads and 64-bit (`Vector<u32, 2>`) `qh` loads,
/// computing `xsum0_32`/`xsum1_32` once per 32-element block and sharing `x_qs`/`x_scales` across
/// Gate and Up projections.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q6k_soa_q8_1_gate_up_act_b1_cuda_kernel(
    g_ql: &[Vector<u32, Const<4>>],
    g_qh: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    u_ql: &[Vector<u32, Const<4>>],
    u_qh: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blk32 = cols_u / 32usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if row < rows_u {
        let blk_row_base = row * n_blk32;
        let sc_base = row * sc_row;
        let mut b = lane;
        while b < n_blk32 {
            let xd = x_scales[b];
            let xq0 = x_qs[b * 2usize];
            let xq1 = x_qs[b * 2usize + 1usize];
            let xsum0_32 = 32i32 * q8_1_vec4_sum_cuda(xq0);
            let xsum1_32 = 32i32 * q8_1_vec4_sum_cuda(xq1);

            let (dg0, dg1, du0, du1) = if compact {
                let sb_off = (b >> 3usize) * 5usize;
                let pair_idx = b & 7usize;
                let (a0, a1) = unpack_q6k_compact_pair(g_scales, sc_base + sb_off, pair_idx);
                let (b0, b1) = unpack_q6k_compact_pair(u_scales, sc_base + sb_off, pair_idx);
                (a0, a1, b0, b1)
            } else {
                let scg = g_scales[sc_base + b];
                let scu = u_scales[sc_base + b];
                (
                    unpack_f16_lo(scg),
                    unpack_f16_hi(scg),
                    unpack_f16_lo(scu),
                    unpack_f16_hi(scu),
                )
            };

            let idx = blk_row_base + b;
            let g_qhv = g_qh[idx];
            let u_qhv = u_qh[idx];
            let (g_isum0, g_isum1) = q6k_blk32_dp4a_cuda(
                g_ql[idx],
                g_qhv.extract(0usize),
                g_qhv.extract(1usize),
                xq0,
                xq1,
            );
            let (u_isum0, u_isum1) = q6k_blk32_dp4a_cuda(
                u_ql[idx],
                u_qhv.extract(0usize),
                u_qhv.extract(1usize),
                xq0,
                xq1,
            );

            let vg =
                dg0 * f32::cast_from(g_isum0 - xsum0_32) + dg1 * f32::cast_from(g_isum1 - xsum1_32);
            let vu =
                du0 * f32::cast_from(u_isum0 - xsum0_32) + du1 * f32::cast_from(u_isum1 - xsum1_32);
            acc_g = fma(xd, vg, acc_g);
            acc_u = fma(xd, vu, acc_u);
            b += stride;
        }
    }
    let g = plane_sum(acc_g);
    let u = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        let act = if use_swiglu {
            g / (1.0f32 + f32::exp(-g))
        } else {
            gelu_tanh_scalar(g)
        };
        out[row] = act * u;
    }
}

/// Direct launch helper for CUDA Warp32 DP4A fused `Q6_K SoA` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) {
    let compact = q6k_soa_is_compact(g_scales.len, rows, cols);
    debug_assert_eq!(compact, q6k_soa_is_compact(u_scales.len, rows, cols));
    let (cube_dim, cubes_x, cubes_y) = cuda_dp4a_grid(dev, rows);
    unsafe {
        gemv_q6k_soa_q8_1_gate_up_act_b1_cuda_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_ql.as_vec4_arg(),
            g_qh.as_vec2_arg(),
            g_scales.as_arg(),
            u_ql.as_vec4_arg(),
            u_qh.as_vec2_arg(),
            u_scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act.is_swiglu(),
            compact,
        );
    }
    dev.record_launch();
}

/// Capability-gated CUDA dispatch for fused `Q6_K SoA` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) -> bool {
    if !cuda_dp4a_eligible(dev)
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_ql.len.is_multiple_of(4)
        || !u_ql.len.is_multiple_of(4)
        || !g_qh.len.is_multiple_of(2)
        || !u_qh.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
        || q6k_soa_is_compact(g_scales.len, rows, cols)
            != q6k_soa_is_compact(u_scales.len, rows, cols)
    {
        return false;
    }
    gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
        dev, g_ql, g_qh, g_scales, u_ql, u_qh, u_scales, x_qs, x_scales, out, rows, cols, act,
    );
    true
}

/// Fused Warp32 DP4A `U_PROG24` (`2+2` bit-planes + UE5M3 scales, `FWHT Q8_1_BlockSum`)
/// `gate_up_act` (`SwiGLU` / `GeGLU`, `B=1`, unrestricted `rows` — covers large Gemma 4 / Muse
/// / Qwen dense MLPs as well as MoE shared experts).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_q8_1_gate_up_act_b1_cuda_kernel(
    g_hi: &[Vector<u32, Const<2>>],
    g_lo: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_hi: &[Vector<u32, Const<2>>],
    u_lo: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_swiglu: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if row < rows_u {
        let rq = row / 4usize;
        let s_sh = ((row & 3usize) * 8usize) as u32;
        let row_base = row * bpr;
        let sc_base = rq * bpr;

        let mut k_blk = lane;
        while k_blk < bpr {
            let xv0 = x_qs[k_blk * 2usize];
            let xv1 = x_qs[k_blk * 2usize + 1usize];
            let xd = x_scales[k_blk];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);

            let ghv = g_hi[row_base + k_blk];
            let glv = g_lo[row_base + k_blk];
            let uhv = u_hi[row_base + k_blk];
            let ulv = u_lo[row_base + k_blk];

            let mut g_hi_dot = 0i32;
            let mut g_lo_dot = 0i32;
            let mut u_hi_dot = 0i32;
            let mut u_lo_dot = 0i32;

            let gh0 = ghv.extract(0usize);
            let gl0 = glv.extract(0usize);
            let uh0 = uhv.extract(0usize);
            let ul0 = ulv.extract(0usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv0.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh0 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl0 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh0 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul0 >> sh)), xw, u_lo_dot);
            }
            let gh1 = ghv.extract(1usize);
            let gl1 = glv.extract(1usize);
            let uh1 = uhv.extract(1usize);
            let ul1 = ulv.extract(1usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv1.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh1 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl1 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh1 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul1 >> sh)), xw, u_lo_dot);
            }

            let gs = unpack_ue5m3(g_sc[sc_base + k_blk] >> s_sh);
            let us = unpack_ue5m3(u_sc[sc_base + k_blk] >> s_sh);
            acc_g = fma(
                gs * xd,
                f32::cast_from((g_hi_dot << 2i32) + g_lo_dot) - x_bias,
                acc_g,
            );
            acc_u = fma(
                us * xd,
                f32::cast_from((u_hi_dot << 2i32) + u_lo_dot) - x_bias,
                acc_u,
            );
            k_blk += stride;
        }
    }
    let g = plane_sum(acc_g);
    let u = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        let act = if use_swiglu {
            g / (1.0f32 + f32::exp(-g))
        } else {
            gelu_tanh_scalar(g)
        };
        out[row] = act * u;
    }
}

/// Direct launch helper for CUDA Warp32 DP4A fused `U_PROG24` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) {
    debug_assert!(
        cols >= 32
            && cols.is_multiple_of(32)
            && g_hi.len.is_multiple_of(2)
            && g_lo.len.is_multiple_of(2)
            && u_hi.len.is_multiple_of(2)
            && u_lo.len.is_multiple_of(2)
            && x_qs.len.is_multiple_of(4)
    );
    let (cube_dim, cubes_x, cubes_y) = cuda_dp4a_grid(dev, rows);
    unsafe {
        gemv_uprog24_q8_1_gate_up_act_b1_cuda_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_hi.as_vec2_arg(),
            g_lo.as_vec2_arg(),
            g_sc.as_arg(),
            u_hi.as_vec2_arg(),
            u_lo.as_vec2_arg(),
            u_sc.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act.is_swiglu(),
        );
    }
    dev.record_launch();
}

/// Capability-gated CUDA dispatch for fused `U_PROG24` `gate_up_act` (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: CudaFusedAct,
) -> bool {
    if !cuda_dp4a_eligible(dev)
        || cols < 32
        || !cols.is_multiple_of(32)
        || !g_hi.len.is_multiple_of(2)
        || !g_lo.len.is_multiple_of(2)
        || !u_hi.len.is_multiple_of(2)
        || !u_lo.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    gemv_uprog24_q8_1_gate_up_act_b1_cuda(
        dev, g_hi, g_lo, g_sc, u_hi, u_lo, u_sc, x_qs, x_scales, x_sums, out, rows, cols, act,
    );
    true
}
