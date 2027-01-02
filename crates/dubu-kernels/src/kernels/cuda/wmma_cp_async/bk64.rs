//! Single-stage `BK=64` 128-bit vectorized L2-swizzled WMMA prefill kernels (`sm_80`/`sm_89`).

use super::super::common::decode_q4k_direct_scales_cuda;
use super::half_cp_async::{
    stage_x_f32_to_half, stage_x_f32_to_half_128t, wmma_step_64x64, wmma_step_128x128,
};
use super::{
    decode_f8_e4m3_pair_f16_scaled_cuda, decode_i8_pair_f16_cuda, store_wmma_tile_cuda,
    store_wmma_tile_row_scaled_cuda, swizzled_tile_coords_cuda,
};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

/// High-occupancy `64x64x64` (`4` warps / `128` threads, `22.5 KiB` SMEM = 4 CTAs/SM on L4/A100,
/// 8-wide L2 swizzle) raw GGML `Q4_K Direct` FP16 WMMA kernel for medium-batch (`B = 17..=127`)
/// CUDA decode & prefill where `64x128` under-populates high-SM GPUs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_direct_wmma_64x64_bk64_cuda_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize;
    let wn = p % 2usize;
    let (tn, tm) = swizzled_tile_coords_cuda(CUBE_COUNT_X as usize, CUBE_COUNT_Y as usize);
    let r_base = tn * 64usize;
    let b_base = tm * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let chunk_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_w = Shared::<[f16]>::new_aligned_slice(4608usize, 16usize);
    let mut sh_x = Shared::<[f16]>::new_aligned_slice(4608usize, 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let rb = gr * row_stride_v4;
    let sh_row = w_r0 * 72usize + half * 16usize;

    for chunk_idx in 0..chunk_tiles {
        let sb = chunk_idx / 4usize;
        let chunk = chunk_idx % 4usize;
        let sb_off = rb + sb * 9usize;
        let k_base = chunk_idx * 64usize;

        stage_x_f32_to_half_128t::<f16>(
            x,
            &mut sh_x,
            tid,
            b_base,
            k_base,
            batch_u,
            vec4_cols,
            1.0f32 / 16.0f32,
            0usize,
            64usize,
            72usize,
        );

        if valid {
            let hdr = raw_v4[sb_off];
            let qv = raw_v4[sb_off + 1usize + chunk * 2usize + half];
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
            #[unroll]
            for wi in 0..4usize {
                let qw = qv.extract(wi);
                let base = sh_row + wi * 4usize;
                #[unroll]
                for bi in 0..4usize {
                    let b = (qw >> ((bi * 8usize) as u32)) & 0xFFu32;
                    sh_w[base + bi] = f16::cast_from(fma(f32::cast_from(b & 0x0Fu32), d0, -min0));
                    sh_w[base + 32usize + bi] =
                        f16::cast_from(fma(f32::cast_from(b >> 4u32), d1, -min1));
                }
            }
        } else {
            #[unroll]
            for i in 0..16usize {
                sh_w[sh_row + i] = f16::new(0.0);
                sh_w[sh_row + 32usize + i] = f16::new(0.0);
            }
        }
        sync_cube();
        wmma_step_64x64(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c10, &c11, wm, wn, 64usize, 72usize,
        );
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 32usize;
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        16.0f32,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        16.0f32,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        bm + 16usize,
        rn,
        batch_u,
        rows_u,
        16.0f32,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        bm + 16usize,
        rn + 16usize,
        batch_u,
        rows_u,
        16.0f32,
    );
}

/// Vectorized `BK=64` single-stage `64x64` BF16/FP16 WMMA prefill kernel (4 warps / 128 threads,
/// 22.5 KiB SMEM = 4 CTAs/SM on L4/A100, 8-wide L2 swizzle, 128-bit coalesced `Vector<u32, 4>`
/// weight loads) for `sm_80`/`sm_89` when CubeCL hardware `cp.async` `mbarrier` is unavailable.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_half_bk64_wmma_64x64_cuda_kernel<F: Float>(
    w_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize;
    let wn = p % 2usize;
    let (tn, tm) = swizzled_tile_coords_cuda(CUBE_COUNT_X as usize, CUBE_COUNT_Y as usize);
    let r_base = tn * 64usize;
    let b_base = tm * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let w_v4_cols = cols_u / 8usize;
    let num_k_tiles = cols_u / 64usize;

    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(64usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(64usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for k_tile in 0..num_k_tiles {
        let k_base = k_tile * 64usize;
        let k_wv4 = k_tile * 8usize;
        #[unroll]
        for pass in 0..4usize {
            let idx = pass * 128usize + tid;
            let n_local = idx / 8usize;
            let kc = idx % 8usize;
            let gn = r_base + n_local;
            let dst = n_local * stride + kc * 8usize;
            if gn < rows_u {
                let wv = w_v4[gn * w_v4_cols + k_wv4 + kc];
                #[unroll]
                for wi in 0..4usize {
                    let pair = Vector::<F, Const<2>>::reinterpret(wv.extract(wi));
                    sh_w[dst + wi * 2usize] = pair.extract(0usize);
                    sh_w[dst + wi * 2usize + 1usize] = pair.extract(1usize);
                }
            } else {
                #[unroll]
                for c in 0..8usize {
                    sh_w[dst + c] = F::new(0.0);
                }
            }
        }
        stage_x_f32_to_half_128t(
            x, &mut sh_x, tid, b_base, k_base, batch_u, vec4_cols, x_scale, 0usize, 64usize, stride,
        );
        sync_cube();
        wmma_step_64x64(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c10, &c11, wm, wn, 64usize, stride,
        );
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 32usize;
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        bm + 16usize,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        bm + 16usize,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Vectorized `BK=64` single-stage `128x128` BF16/FP16 WMMA prefill kernel (8 warps / 256 threads,
/// 45 KiB SMEM = 2 CTAs/SM on L4/A100, 8-wide L2 swizzle, 128-bit coalesced `Vector<u32, 4>`
/// weight loads) for `sm_80`/`sm_89` when CubeCL hardware `cp.async` `mbarrier` is unavailable.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_half_bk64_wmma_128x128_cuda_kernel<F: Float>(
    w_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize;
    let wn = p % 2usize;
    let (tn, tm) = swizzled_tile_coords_cuda(CUBE_COUNT_X as usize, CUBE_COUNT_Y as usize);
    let r_base = tn * 128usize;
    let b_base = tm * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let w_v4_cols = cols_u / 8usize;
    let num_k_tiles = cols_u / 64usize;

    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for k_tile in 0..num_k_tiles {
        let k_base = k_tile * 64usize;
        let k_wv4 = k_tile * 8usize;
        #[unroll]
        for pass in 0..4usize {
            let idx = pass * 256usize + tid;
            let n_local = idx / 8usize;
            let kc = idx % 8usize;
            let gn = r_base + n_local;
            let dst = n_local * stride + kc * 8usize;
            if gn < rows_u {
                let wv = w_v4[gn * w_v4_cols + k_wv4 + kc];
                #[unroll]
                for wi in 0..4usize {
                    let pair = Vector::<F, Const<2>>::reinterpret(wv.extract(wi));
                    sh_w[dst + wi * 2usize] = pair.extract(0usize);
                    sh_w[dst + wi * 2usize + 1usize] = pair.extract(1usize);
                }
            } else {
                #[unroll]
                for c in 0..8usize {
                    sh_w[dst + c] = F::new(0.0);
                }
            }
        }
        stage_x_f32_to_half(
            x, &mut sh_x, tid, b_base, k_base, batch_u, vec4_cols, x_scale, 0usize, 128usize,
            64usize, stride,
        );
        sync_cube();
        wmma_step_128x128(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm, wn,
            64usize, stride,
        );
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 64usize;
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c02,
        p,
        lane,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    let bm1 = bm + 16usize;
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        bm1,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_wmma_tile_cuda(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Vectorized `BK=64` single-stage `64x64` OCP FP8 (`F8_E4M3`) FP16 WMMA prefill kernel
/// (4 warps / 128 threads, 22.5 KiB SMEM = 4 CTAs/SM, 8-wide L2 swizzle, bit-exact 2-op
/// `decode_f8_e4m3_pair_f16_scaled_cuda` + `256.0` epilogue) for `sm_80`/`sm_89`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_bk64_wmma_64x64_f16_cuda_kernel(
    w_fp8_v4: &[Vector<u32, Const<4>>],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] has_row_scale: bool,
    #[comptime] is_fp8: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize;
    let wn = p % 2usize;
    let (tn, tm) = swizzled_tile_coords_cuda(CUBE_COUNT_X as usize, CUBE_COUNT_Y as usize);
    let r_base = tn * 64usize;
    let b_base = tm * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let fp8_v4_cols = cols_u / 16usize;
    let num_k_tiles = cols_u / 64usize;

    let mut sh_w = Shared::<[f16]>::new_aligned_slice(comptime!(64usize * stride), 16usize);
    let mut sh_x = Shared::<[f16]>::new_aligned_slice(comptime!(64usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for k_tile in 0..num_k_tiles {
        let k_base = k_tile * 64usize;
        let k_fv4 = k_tile * 4usize;
        #[unroll]
        for pass in 0..2usize {
            let idx = pass * 128usize + tid;
            let n_local = idx / 4usize;
            let kc = idx % 4usize;
            let gn = r_base + n_local;
            let dst = n_local * stride + kc * 16usize;
            if gn < rows_u {
                let wv = w_fp8_v4[gn * fp8_v4_cols + k_fv4 + kc];
                #[unroll]
                for wi in 0..4usize {
                    let packed = wv.extract(wi);
                    let d = dst + wi * 4usize;
                    let b0 = packed & 0xFFu32;
                    let b1 = (packed >> 8u32) & 0xFFu32;
                    let b2 = (packed >> 16u32) & 0xFFu32;
                    let b3 = (packed >> 24u32) & 0xFFu32;
                    let p0 = if comptime!(is_fp8) {
                        decode_f8_e4m3_pair_f16_scaled_cuda(b0, b1)
                    } else {
                        decode_i8_pair_f16_cuda(b0, b1)
                    };
                    let p1 = if comptime!(is_fp8) {
                        decode_f8_e4m3_pair_f16_scaled_cuda(b2, b3)
                    } else {
                        decode_i8_pair_f16_cuda(b2, b3)
                    };
                    sh_w[d] = p0.extract(0usize);
                    sh_w[d + 1usize] = p0.extract(1usize);
                    sh_w[d + 2usize] = p1.extract(0usize);
                    sh_w[d + 3usize] = p1.extract(1usize);
                }
            } else {
                #[unroll]
                for c in 0..16usize {
                    sh_w[dst + c] = f16::new(0.0);
                }
            }
        }
        stage_x_f32_to_half_128t(
            x, &mut sh_x, tid, b_base, k_base, batch_u, vec4_cols, 1.0f32, 0usize, 64usize, stride,
        );
        sync_cube();
        wmma_step_64x64(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c10, &c11, wm, wn, 64usize, stride,
        );
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 32usize;
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c10,
        p,
        lane,
        bm + 16usize,
        rn,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c11,
        p,
        lane,
        bm + 16usize,
        rn + 16usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
}

/// Vectorized `BK=64` single-stage `128x128` OCP FP8 (`F8_E4M3`) FP16 WMMA prefill kernel
/// (bit-exact 2-op `decode_f8_e4m3_pair_f16_scaled_cuda` + `256.0` epilogue + 8-wide L2 swizzle)
/// for `sm_80`/`sm_89` when hardware `cp.async` `mbarrier` is unavailable.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_bk64_wmma_128x128_cuda_kernel(
    w_fp8_v4: &[Vector<u32, Const<4>>],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] has_row_scale: bool,
    #[comptime] is_fp8: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize;
    let wn = p % 2usize;
    let (tn, tm) = swizzled_tile_coords_cuda(CUBE_COUNT_X as usize, CUBE_COUNT_Y as usize);
    let r_base = tn * 128usize;
    let b_base = tm * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let fp8_v4_cols = cols_u / 16usize;
    let num_k_tiles = cols_u / 64usize;

    let mut sh_w = Shared::<[f16]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_x = Shared::<[f16]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for k_tile in 0..num_k_tiles {
        let k_base = k_tile * 64usize;
        let k_fv4 = k_tile * 4usize;
        #[unroll]
        for pass in 0..2usize {
            let idx = pass * 256usize + tid;
            let n_local = idx / 4usize;
            let kc = idx % 4usize;
            let gn = r_base + n_local;
            let dst = n_local * stride + kc * 16usize;
            if gn < rows_u {
                let wv = w_fp8_v4[gn * fp8_v4_cols + k_fv4 + kc];
                #[unroll]
                for wi in 0..4usize {
                    let packed = wv.extract(wi);
                    let d = dst + wi * 4usize;
                    let b0 = packed & 0xFFu32;
                    let b1 = (packed >> 8u32) & 0xFFu32;
                    let b2 = (packed >> 16u32) & 0xFFu32;
                    let b3 = (packed >> 24u32) & 0xFFu32;
                    let p0 = if comptime!(is_fp8) {
                        decode_f8_e4m3_pair_f16_scaled_cuda(b0, b1)
                    } else {
                        decode_i8_pair_f16_cuda(b0, b1)
                    };
                    let p1 = if comptime!(is_fp8) {
                        decode_f8_e4m3_pair_f16_scaled_cuda(b2, b3)
                    } else {
                        decode_i8_pair_f16_cuda(b2, b3)
                    };
                    sh_w[d] = p0.extract(0usize);
                    sh_w[d + 1usize] = p0.extract(1usize);
                    sh_w[d + 2usize] = p1.extract(0usize);
                    sh_w[d + 3usize] = p1.extract(1usize);
                }
            } else {
                #[unroll]
                for c in 0..16usize {
                    sh_w[dst + c] = f16::new(0.0);
                }
            }
        }
        stage_x_f32_to_half(
            x, &mut sh_x, tid, b_base, k_base, batch_u, vec4_cols, 1.0f32, 0usize, 128usize,
            64usize, stride,
        );
        sync_cube();
        wmma_step_128x128(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm, wn,
            64usize, stride,
        );
        sync_cube();
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 64usize;
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c02,
        p,
        lane,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c03,
        p,
        lane,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    let bm1 = bm + 16usize;
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c10,
        p,
        lane,
        bm1,
        rn,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c11,
        p,
        lane,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c12,
        p,
        lane,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
    store_wmma_tile_row_scaled_cuda(
        &mut sh_out,
        out,
        w_scales,
        &c13,
        p,
        lane,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 },
        has_row_scale,
    );
}
