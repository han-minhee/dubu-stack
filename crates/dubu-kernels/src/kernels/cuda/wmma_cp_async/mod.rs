//! Capability-gated double-buffered `cp.async` (`sm_80+`) + BF16 / FP8 (`F8_E4M3`) / `Q8_0`
//! WMMA prefill tiling kernels scalable across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`),
//! Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`), and future `sm_130+` NVIDIA architectures.
//!
//! Uses CubeCL's `Barrier::shared` + `copy_async` (`cp.async.cg.shared::cta.global` +
//! `cp.async.mbarrier.arrive.shared::cta.b64`) with 16-byte-aligned shared-memory row strides
//! (`tile_k + 8`) so global->shared weight streaming overlaps with Tensor Core WMMA compute.

use cubecl::frontend::barrier::copy_async;
use cubecl::prelude::cmma::{self, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

mod bk64;
mod dispatch;
mod half_cp_async;
mod quant_cp_async;

pub use dispatch::{
    gemm_f8_e4m3_cp_async_wmma_cuda, try_gemm_bf16_cp_async_wmma_cuda,
    try_gemm_f16_cp_async_wmma_cuda, try_gemm_q4k_direct_wmma_64x64_cuda,
    try_gemm_q8_0_cp_async_wmma_cuda, try_gemm_w8a8_per_row_cp_async_wmma_cuda,
};

/// Exact signed INT8 byte-pair (`-128..=127`) -> IEEE `f16` pair (`Vector<f16, 2>`).
/// Every signed INT8 value is represented bit-exactly in IEEE `f16` with no epilogue rescale.
#[cube]
pub(super) fn decode_i8_pair_f16_cuda(b0: u32, b1: u32) -> Vector<f16, Const<2>> {
    let mut out = Vector::<f16, Const<2>>::empty();
    out.insert(
        0usize,
        f16::cast_from(crate::kernels::fp16_util::sign_extend_i8(b0)),
    );
    out.insert(
        1usize,
        f16::cast_from(crate::kernels::fp16_util::sign_extend_i8(b1)),
    );
    out
}

/// Bit-exact branchless OCP FP8 E4M3FN byte-pair -> `2^-8 * IEEE FP16` (`Vector<f16, 2>`).
///
/// Exact for `0x00`, all 240 normals, and all 14 subnormals (with `0x7F`/`0xFF` NaN masked to `0`).
/// The GEMM epilogue multiplies by `256.0f32` once per output element, eliminating all `f32`
/// dequantization branches and conversions from the inner K-loop.
#[cube]
pub(super) fn decode_f8_e4m3_pair_f16_scaled_cuda(b0: u32, b1: u32) -> Vector<f16, Const<2>> {
    let m0 = select((b0 & 0x7Fu32) == 0x7Fu32, 0u32, b0);
    let m1 = select((b1 & 0x7Fu32) == 0x7Fu32, 0u32, b1);
    let u = m0 | (m1 << 16u32);
    let h2 = ((u & 0x0080_0080u32) << 8u32) | ((u & 0x007F_007Fu32) << 7u32);
    Vector::<f16, Const<2>>::reinterpret(h2)
}

/// 8-wide L2-swizzled CTA tile coordinates `(r_tile_idx, b_tile_idx)` to maximize L2 reuse
/// across Ada/Hopper/Blackwell's large L2 caches (e.g., 48 MiB L2 on NVIDIA L4).
#[cube]
pub(super) fn swizzled_tile_coords_cuda(n_tiles: usize, m_tiles: usize) -> (usize, usize) {
    if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        (tn, tm)
    } else {
        (CUBE_POS_X as usize, CUBE_POS_Y as usize)
    }
}

/// Decode a single OCP FP8 E4M3FN byte (`0..255`) to `f32`, matching
/// `dubu_core::core::dequantize_f8_e4m3_byte` (subnormals exact, NaN clamped to `0.0`).
#[cube]
pub(super) fn decode_f8_e4m3_byte_cuda(b: u32) -> f32 {
    let sign = (b >> 7u32) & 1u32;
    let exp = (b >> 3u32) & 0x0Fu32;
    let man = b & 0x07u32;
    let is_nan = (b & 0x7Fu32) == 0x7Fu32;
    let is_sub = exp == 0u32;
    let sign_f = select(sign == 0u32, 1.0f32, -1.0f32);
    let sub_val = sign_f * (f32::cast_from(man) * (1.0f32 / 512.0f32));
    let norm_bits = (sign << 31u32) | ((exp + 120u32) << 23u32) | (man << 20u32);
    let norm_val = f32::reinterpret(norm_bits);
    select(is_nan, 0.0f32, select(is_sub, sub_val, norm_val))
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_wmma_tile_cuda(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let gm = b_tile + (idx / 16usize);
        let gn = r_tile + (idx % 16usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
        }
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_wmma_tile_row_scaled_cuda(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    w_scales: &[f32],
    c: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] has_row_scale: bool,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let gm = b_tile + (idx / 16usize);
        let gn = r_tile + (idx % 16usize);
        if gm < batch_u && gn < rows_u {
            let mut rs = 1.0f32;
            if comptime!(has_row_scale) {
                rs = w_scales[gn];
            }
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * (inv_x_scale * rs);
        }
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_u32_bytes_cp_async(
    w_u32: &[u32],
    sh_u32: &mut Shared<[u32]>,
    tid: usize,
    r_base: usize,
    k_u32_base: usize,
    rows_u: usize,
    row_stride_u32: usize,
    stage: usize,
    #[comptime] tile_k_u32: usize,
) {
    let chunks_per_row = comptime!(tile_k_u32 / 4usize);
    let n_passes = comptime!((128usize * (tile_k_u32 / 4usize)) / 256usize);
    let stage_off = stage * comptime!(128usize * tile_k_u32);
    #[unroll]
    for pass in 0..n_passes {
        let idx = pass * 256usize + tid;
        let n_local = idx / chunks_per_row;
        let c_idx = idx % chunks_per_row;
        let gn = r_base + n_local;
        let dst = stage_off + n_local * tile_k_u32 + c_idx * 4usize;
        if gn < rows_u {
            let src = gn * row_stride_u32 + k_u32_base + c_idx * 4usize;
            copy_async(
                &w_u32[src..src + 4usize],
                &mut sh_u32[dst..dst + 4usize],
                4u32,
            );
        } else {
            #[unroll]
            for c in 0..4usize {
                sh_u32[dst + c] = 0u32;
            }
        }
    }
}
