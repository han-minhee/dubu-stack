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

#[cube]
fn hsum_vec4(v: Vector<f32, Const<4>>) -> f32 {
    (v.extract(0usize) + v.extract(1usize)) + (v.extract(2usize) + v.extract(3usize))
}

/// Apple Silicon `metal-native` dual-row-per-simdgroup `U_PROG24` decode GEMV (`B=1`, `cols % 64 == 0`).
mod uprog24_kq;
pub use uprog24_kq::{
    try_gemv_q4k_metal_rowpair, try_gemv_q6k_metal_rowpair, try_gemv_uprog24_metal_u4_f4,
};
mod u3_uspq3;
pub use u3_uspq3::{try_gemv_u3_sliced_metal, try_gemv_uspq3_ldlq_metal};
mod uprog45_46;
pub use uprog45_46::{try_gemv_uprog45_metal, try_gemv_uprog46_metal};
mod fused_mlp;
pub use fused_mlp::{
    MetalMlpAct, try_gemv_uprog24_gate_up_act_metal, try_gemv_uspq3_gate_up_act_metal,
};
use fused_mlp::{metal_mlp_act, uprog24_dot4_scalar};
mod fused_mlp_45_46_q4k;
pub use fused_mlp_45_46_q4k::{
    try_gemv_q4k_gate_up_act_metal, try_gemv_uprog45_gate_up_act_metal,
    try_gemv_uprog46_gate_up_act_metal,
};
