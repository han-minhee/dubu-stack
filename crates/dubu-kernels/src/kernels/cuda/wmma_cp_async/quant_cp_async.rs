//! Double-buffered `cp.async` OCP FP8 (`F8_E4M3`) and `Q8_0 SoA` WMMA prefill kernels.

use super::half_cp_async::{
    stage_x_f32_to_half, stage_x_f32_to_half_128t, wmma_step_64x64, wmma_step_128x128,
};
use super::{
    decode_f8_e4m3_byte_cuda, decode_f8_e4m3_pair_f16_scaled_cuda, decode_i8_pair_f16_cuda,
    stage_u32_bytes_cp_async, store_wmma_tile_cuda, store_wmma_tile_row_scaled_cuda,
    swizzled_tile_coords_cuda,
};
use crate::kernels::fp16_util::sign_extend_i8;
use cubecl::frontend::barrier::{Barrier, copy_async};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

/// High-occupancy `64x64` `BK=64` double-buffered `cp.async` OCP FP8 (`F8_E4M3`) -> `2^-8 * FP16`
/// Tensor Core WMMA prefill GEMM (`sm_80+`, optimal on Ada `sm_89+`).
///
/// Streams 1-byte FP8 weights via 128-bit `cp.async`, decodes 2 FP8 weights at a time into
/// `2^-8 * f16` via bit-exact shift-pack (zero `f32` roundtrips), executes FP16 Tensor Core WMMA,
/// and applies `256.0 * row_scale` once in the epilogue (`39.0 KiB` total SMEM <= 48 KiB).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_cp_async_wmma_64x64_f16_cuda_kernel(
    w_fp8_u32: &[u32],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] tile_k: usize,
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
    let cols_u32 = cols_u / 4usize;
    let vec4_cols = cols_u / 4usize;
    let tile_k_u32 = comptime!(tile_k / 4usize);
    let num_k_tiles = cols_u / tile_k;

    let mut sh_fp8 = Shared::<[u32]>::new_aligned_slice(
        comptime!(2usize * 64usize * (tile_k / 4usize)),
        16usize,
    );
    let mut sh_w = Shared::<[f16]>::new_aligned_slice(comptime!(64usize * stride), 16usize);
    let mut sh_x =
        Shared::<[f16]>::new_aligned_slice(comptime!(2usize * 64usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let bar_even = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);
    let bar_odd = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);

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

    let chunks_per_row = comptime!(tile_k_u32 / 4usize);
    let copy_passes = comptime!((64usize * (tile_k_u32 / 4usize)) / 128usize);
    let decode_passes = comptime!((64usize * (tile_k / 4usize)) / 128usize);

    if num_k_tiles > 0usize {
        // Stage 0 FP8 bytes via 128-bit cp.async.
        #[unroll]
        for pass in 0..copy_passes {
            let idx = pass * 128usize + tid;
            let n_local = idx / chunks_per_row;
            let c_idx = idx % chunks_per_row;
            let gn = r_base + n_local;
            let dst = n_local * tile_k_u32 + c_idx * 4usize;
            if gn < rows_u {
                let src = gn * cols_u32 + c_idx * 4usize;
                copy_async(
                    &w_fp8_u32[src..src + 4usize],
                    &mut sh_fp8[dst..dst + 4usize],
                    4u32,
                );
            } else {
                #[unroll]
                for c in 0..4usize {
                    sh_fp8[dst + c] = 0u32;
                }
            }
        }
        bar_even.commit_copy_async();
        stage_x_f32_to_half_128t(
            x, &mut sh_x, tid, b_base, 0usize, batch_u, vec4_cols, 1.0f32, 0usize, tile_k, stride,
        );
        bar_even.arrive_and_wait();

        for k_tile in 0..num_k_tiles {
            let cur = k_tile & 1usize;
            let next = 1usize - cur;
            let has_next = k_tile + 1usize < num_k_tiles;

            // Decode cur stage FP8 -> 2^-8 * FP16 (2 bytes at a time, zero f32 roundtrip).
            let fp8_cur_off = cur * comptime!(64usize * (tile_k / 4usize));
            #[unroll]
            for pass in 0..decode_passes {
                let idx = pass * 128usize + tid;
                let n_local = idx / tile_k_u32;
                let ku = idx % tile_k_u32;
                let packed = sh_fp8[fp8_cur_off + n_local * tile_k_u32 + ku];
                let dst = n_local * stride + ku * 4usize;
                let b0 = packed & 0xFFu32;
                let b1 = (packed >> 8u32) & 0xFFu32;
                let b2 = (packed >> 16u32) & 0xFFu32;
                let b3 = packed >> 24u32;
                let p01 = if comptime!(is_fp8) {
                    decode_f8_e4m3_pair_f16_scaled_cuda(b0, b1)
                } else {
                    decode_i8_pair_f16_cuda(b0, b1)
                };
                let p23 = if comptime!(is_fp8) {
                    decode_f8_e4m3_pair_f16_scaled_cuda(b2, b3)
                } else {
                    decode_i8_pair_f16_cuda(b2, b3)
                };
                sh_w[dst] = p01.extract(0usize);
                sh_w[dst + 1usize] = p01.extract(1usize);
                sh_w[dst + 2usize] = p23.extract(0usize);
                sh_w[dst + 3usize] = p23.extract(1usize);
            }
            sync_cube();

            if has_next {
                let next_k_u32 = ((k_tile + 1usize) * tile_k) / 4usize;
                let fp8_next_off = next * comptime!(64usize * (tile_k / 4usize));
                #[unroll]
                for pass in 0..copy_passes {
                    let idx = pass * 128usize + tid;
                    let n_local = idx / chunks_per_row;
                    let c_idx = idx % chunks_per_row;
                    let gn = r_base + n_local;
                    let dst = fp8_next_off + n_local * tile_k_u32 + c_idx * 4usize;
                    if gn < rows_u {
                        let src = gn * cols_u32 + next_k_u32 + c_idx * 4usize;
                        copy_async(
                            &w_fp8_u32[src..src + 4usize],
                            &mut sh_fp8[dst..dst + 4usize],
                            4u32,
                        );
                    } else {
                        #[unroll]
                        for c in 0..4usize {
                            sh_fp8[dst + c] = 0u32;
                        }
                    }
                }
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let x_cur_off = cur * comptime!(64usize * stride);
            wmma_step_64x64(
                &sh_x, &sh_w, x_cur_off, 0usize, &c00, &c01, &c10, &c11, wm, wn, tile_k, stride,
            );

            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_x_f32_to_half_128t(
                    x, &mut sh_x, tid, b_base, next_k, batch_u, vec4_cols, 1.0f32, next, tile_k,
                    stride,
                );
                if next == 0usize {
                    bar_even.arrive_and_wait();
                } else {
                    bar_odd.arrive_and_wait();
                }
            }
        }
    }

    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 32usize;
    // Multiply epilogue by 256.0f32 for FP8 (restores 2^-8 * FP16); 1.0f32 for exact INT8.
    let epilogue_scale = if comptime!(is_fp8) { 256.0f32 } else { 1.0f32 };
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
        epilogue_scale,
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
        epilogue_scale,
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
        epilogue_scale,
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
        epilogue_scale,
        has_row_scale,
    );
}

/// Double-buffered `cp.async` OCP FP8 (`F8_E4M3` packed 4 bytes/`u32`) `128x128` BF16/FP16 WMMA
/// prefill GEMM (`sm_80+`, optimal on `sm_89+` Ada/Hopper/Blackwell/Rubin).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel<F: Float>(
    w_fp8_u32: &[u32],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] tile_k: usize,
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
    let cols_u32 = cols_u / 4usize;
    let vec4_cols = cols_u / 4usize;
    let tile_k_u32 = comptime!(tile_k / 4usize);
    let num_k_tiles = cols_u / tile_k;

    let mut sh_fp8 = Shared::<[u32]>::new_aligned_slice(
        comptime!(2usize * 128usize * (tile_k / 4usize)),
        16usize,
    );
    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 128usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let bar_even = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);
    let bar_odd = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);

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

    let decode_passes = comptime!((128usize * (tile_k / 4usize)) / 256usize);
    if num_k_tiles > 0usize {
        stage_u32_bytes_cp_async(
            w_fp8_u32,
            &mut sh_fp8,
            tid,
            r_base,
            0usize,
            rows_u,
            cols_u32,
            0usize,
            tile_k_u32,
        );
        bar_even.commit_copy_async();
        stage_x_f32_to_half(
            x, &mut sh_x, tid, b_base, 0usize, batch_u, vec4_cols, 1.0f32, 0usize, 128usize,
            tile_k, stride,
        );
        bar_even.arrive_and_wait();

        for k_tile in 0..num_k_tiles {
            let cur = k_tile & 1usize;
            let next = 1usize - cur;
            let has_next = k_tile + 1usize < num_k_tiles;

            // Decode cur stage FP8 bytes -> WMMA half/bf16 tile.
            let fp8_cur_off = cur * comptime!(128usize * (tile_k / 4usize));
            #[unroll]
            for pass in 0..decode_passes {
                let idx = pass * 256usize + tid;
                let n_local = idx / tile_k_u32;
                let ku = idx % tile_k_u32;
                let packed = sh_fp8[fp8_cur_off + n_local * tile_k_u32 + ku];
                let dst = n_local * stride + ku * 4usize;
                if comptime!(is_fp8) {
                    sh_w[dst] = F::cast_from(decode_f8_e4m3_byte_cuda(packed & 0xFFu32));
                    sh_w[dst + 1usize] =
                        F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 8u32) & 0xFFu32));
                    sh_w[dst + 2usize] =
                        F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 16u32) & 0xFFu32));
                    sh_w[dst + 3usize] =
                        F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 24u32) & 0xFFu32));
                } else {
                    sh_w[dst] = F::cast_from(sign_extend_i8(packed & 0xFFu32));
                    sh_w[dst + 1usize] = F::cast_from(sign_extend_i8((packed >> 8u32) & 0xFFu32));
                    sh_w[dst + 2usize] = F::cast_from(sign_extend_i8((packed >> 16u32) & 0xFFu32));
                    sh_w[dst + 3usize] = F::cast_from(sign_extend_i8(packed >> 24u32));
                }
            }
            sync_cube();

            // Issue next stage cp.async while Tensor Cores consume sh_w + sh_x[cur].
            if has_next {
                let next_k_u32 = ((k_tile + 1usize) * tile_k) / 4usize;
                stage_u32_bytes_cp_async(
                    w_fp8_u32,
                    &mut sh_fp8,
                    tid,
                    r_base,
                    next_k_u32,
                    rows_u,
                    cols_u32,
                    next,
                    tile_k_u32,
                );
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let x_cur_off = cur * comptime!(128usize * stride);
            wmma_step_128x128(
                &sh_x, &sh_w, x_cur_off, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13,
                wm, wn, tile_k, stride,
            );

            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_x_f32_to_half(
                    x, &mut sh_x, tid, b_base, next_k, batch_u, vec4_cols, 1.0f32, next, 128usize,
                    tile_k, stride,
                );
                if next == 0usize {
                    bar_even.arrive_and_wait();
                } else {
                    bar_odd.arrive_and_wait();
                }
            }
        }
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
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
        1.0f32,
        has_row_scale,
    );
}

/// Double-buffered `cp.async` `Q8_0 SoA` `128x128` BF16/FP16 WMMA prefill GEMM (`sm_80+`).
/// Streams `Q8_0` quantized int8 blocks via 128-bit `cp.async.cg` overlapped with Tensor Core WMMA.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_cp_async_wmma_128x128_cuda_kernel<F: Float>(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_f16: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] tile_k: usize,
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
    let qs_stride_u = qs_row_stride_u32 as usize;
    let sc_stride_u = scales_per_row_f16 as usize;
    let tile_k_u32 = comptime!(tile_k / 4usize);
    let num_k_tiles = cols_u / tile_k;

    let mut sh_qs = Shared::<[u32]>::new_aligned_slice(
        comptime!(2usize * 128usize * (tile_k / 4usize)),
        16usize,
    );
    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(128usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 128usize * stride), 16usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let bar_even = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);
    let bar_odd = Barrier::shared(CUBE_DIM, UNIT_POS == 0u32);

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

    let decode_passes = comptime!((128usize * (tile_k / 4usize)) / 256usize);
    if num_k_tiles > 0usize {
        stage_u32_bytes_cp_async(
            qs,
            &mut sh_qs,
            tid,
            r_base,
            0usize,
            rows_u,
            qs_stride_u,
            0usize,
            tile_k_u32,
        );
        bar_even.commit_copy_async();
        stage_x_f32_to_half(
            x, &mut sh_x, tid, b_base, 0usize, batch_u, vec4_cols, x_scale, 0usize, 128usize,
            tile_k, stride,
        );
        bar_even.arrive_and_wait();

        for k_tile in 0..num_k_tiles {
            let cur = k_tile & 1usize;
            let next = 1usize - cur;
            let has_next = k_tile + 1usize < num_k_tiles;
            let k_blk_base = (k_tile * tile_k) / 32usize;

            let qs_cur_off = cur * comptime!(128usize * (tile_k / 4usize));
            #[unroll]
            for pass in 0..decode_passes {
                let idx = pass * 256usize + tid;
                let n_local = idx / tile_k_u32;
                let ku = idx % tile_k_u32;
                let gn = r_base + n_local;
                let dst = n_local * stride + ku * 4usize;
                if gn < rows_u {
                    let packed = sh_qs[qs_cur_off + n_local * tile_k_u32 + ku];
                    let blk_off = ku / 8usize;
                    let d = f32::cast_from(scales[gn * sc_stride_u + k_blk_base + blk_off]);
                    sh_w[dst] = F::cast_from(d * sign_extend_i8(packed & 0xFFu32));
                    sh_w[dst + 1usize] =
                        F::cast_from(d * sign_extend_i8((packed >> 8u32) & 0xFFu32));
                    sh_w[dst + 2usize] =
                        F::cast_from(d * sign_extend_i8((packed >> 16u32) & 0xFFu32));
                    sh_w[dst + 3usize] =
                        F::cast_from(d * sign_extend_i8((packed >> 24u32) & 0xFFu32));
                } else {
                    sh_w[dst] = F::new(0.0);
                    sh_w[dst + 1usize] = F::new(0.0);
                    sh_w[dst + 2usize] = F::new(0.0);
                    sh_w[dst + 3usize] = F::new(0.0);
                }
            }
            sync_cube();

            if has_next {
                let next_k_u32 = ((k_tile + 1usize) * tile_k) / 4usize;
                stage_u32_bytes_cp_async(
                    qs,
                    &mut sh_qs,
                    tid,
                    r_base,
                    next_k_u32,
                    rows_u,
                    qs_stride_u,
                    next,
                    tile_k_u32,
                );
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let x_cur_off = cur * comptime!(128usize * stride);
            wmma_step_128x128(
                &sh_x, &sh_w, x_cur_off, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13,
                wm, wn, tile_k, stride,
            );

            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_x_f32_to_half(
                    x, &mut sh_x, tid, b_base, next_k, batch_u, vec4_cols, x_scale, next, 128usize,
                    tile_k, stride,
                );
                if next == 0usize {
                    bar_even.arrive_and_wait();
                } else {
                    bar_odd.arrive_and_wait();
                }
            }
        }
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
