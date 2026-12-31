//! Capability-gated double-buffered `cp.async` (`sm_80+`) + BF16 / FP8 (`F8_E4M3`) / `Q8_0`
//! WMMA prefill tiling kernels scalable across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`),
//! Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`), and future `sm_130+` NVIDIA architectures.
//!
//! Uses CubeCL's `Barrier::shared` + `copy_async` (`cp.async.cg.shared::cta.global` +
//! `cp.async.mbarrier.arrive.shared::cta.b64`) with 16-byte-aligned shared-memory row strides
//! (`tile_k + 8`) so global->shared weight streaming overlaps with Tensor Core WMMA compute.

use super::{CudaCapabilities, cuda_cp_async_enabled};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::frontend::barrier::{Barrier, copy_async};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::{bf16, f16};

/// Bit-exact branchless OCP FP8 E4M3FN byte-pair -> `2^-8 * IEEE FP16` (`Vector<f16, 2>`).
///
/// Exact for `0x00`, all 240 normals, and all 14 subnormals (with `0x7F`/`0xFF` NaN masked to `0`).
/// The GEMM epilogue multiplies by `256.0f32` once per output element, eliminating all `f32`
/// dequantization branches and conversions from the inner K-loop.
#[cube]
fn decode_f8_e4m3_pair_f16_scaled_cuda(b0: u32, b1: u32) -> Vector<f16, Const<2>> {
    let m0 = select((b0 & 0x7Fu32) == 0x7Fu32, 0u32, b0);
    let m1 = select((b1 & 0x7Fu32) == 0x7Fu32, 0u32, b1);
    let u = m0 | (m1 << 16u32);
    let h2 = ((u & 0x0080_0080u32) << 8u32) | ((u & 0x007F_007Fu32) << 7u32);
    Vector::<f16, Const<2>>::reinterpret(h2)
}

/// 8-wide L2-swizzled CTA tile coordinates `(r_tile_idx, b_tile_idx)` to maximize L2 reuse
/// across Ada/Hopper/Blackwell's large L2 caches (e.g., 48 MiB L2 on NVIDIA L4).
#[cube]
fn swizzled_tile_coords_cuda(n_tiles: usize, m_tiles: usize) -> (usize, usize) {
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_w_half_cp_async_64<F: Float>(
    w: &[F],
    sh_w: &mut Shared<[F]>,
    tid: usize,
    r_base: usize,
    k_base: usize,
    rows_u: usize,
    cols_u: usize,
    stage: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    // 128 threads cooperatively stage 64 rows x tile_k (8 elems per 16B cp.async chunk).
    let k_chunks = comptime!(tile_k / 8usize);
    let n_passes = comptime!((64usize * (tile_k / 8usize)) / 128usize);
    let stage_off = stage * comptime!(64usize * stride);
    #[unroll]
    for pass in 0..n_passes {
        let idx = pass * 128usize + tid;
        let n_local = idx / k_chunks;
        let k_c = idx % k_chunks;
        let gn = r_base + n_local;
        let dst = stage_off + n_local * stride + k_c * 8usize;
        if gn < rows_u {
            let src = gn * cols_u + k_base + k_c * 8usize;
            copy_async(&w[src..src + 8usize], &mut sh_w[dst..dst + 8usize], 8u32);
        } else {
            #[unroll]
            for c in 0..8usize {
                sh_w[dst + c] = F::new(0.0);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_x_f32_to_half_128t<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    b_base: usize,
    k_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    stage: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let kv_count = comptime!(tile_k / 4usize);
    let n_passes = comptime!((64usize * (tile_k / 4usize)) / 128usize);
    let stage_off = stage * comptime!(64usize * stride);
    let k_v4_base = k_base / 4usize;
    let sv = Vector::new(x_scale);
    #[unroll]
    for pass in 0..n_passes {
        let idx = pass * 128usize + tid;
        let m_local = idx / kv_count;
        let kv = idx % kv_count;
        let gm = b_base + m_local;
        let xv = if gm < batch_u {
            x[gm * vec4_cols + k_v4_base + kv] * sv
        } else {
            Vector::new(0.0f32)
        };
        let dst = stage_off + m_local * stride + kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[dst + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_step_64x64<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    x_stage_off: usize,
    w_stage_off: usize,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let x_base = x_stage_off + (wm * 32usize) * stride;
    let w_base = w_stage_off + (wn * 32usize) * stride;
    let x_end = x_stage_off + comptime!(64usize * stride);
    let w_end = w_stage_off + comptime!(64usize * stride);
    let k_steps = comptime!(tile_k / 16usize);
    #[unroll]
    for k_sub in 0..k_steps {
        let k_off = k_sub * 16usize;
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, x_end), stride as u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 16usize * stride + k_off, x_end),
            stride as u32,
        );
        cmma::load(&mut b_mat, sh_w.slice(w_base + k_off, w_end), stride as u32);
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 16usize * stride + k_off, w_end),
            stride as u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

/// High-occupancy `64x64` `BK=64` double-buffered `cp.async` BF16/FP16 WMMA prefill GEMM (`sm_80+`).
///
/// Uses 4 warps (128 threads), `40.0 KiB` total SMEM (fits cleanly inside the default 48 KiB
/// static SMEM limit on Ada L4 / Ampere / RTX 40-50 without opt-in dynamic SMEM), 8-wide L2 tile
/// swizzling, and generates 4x as many CTAs as `128x128` to eliminate SM wave-quantization tail
/// stalls at `batch = 16..128`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_half_cp_async_wmma_64x64_cuda_kernel<F: Float>(
    w: &[F],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize; // 0..4 (4 warps: 2 along M x 2 along N)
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
    let num_k_tiles = cols_u / tile_k;

    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 64usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 64usize * stride), 16usize);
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

    if num_k_tiles > 0usize {
        stage_w_half_cp_async_64(
            w, &mut sh_w, tid, r_base, 0usize, rows_u, cols_u, 0usize, tile_k, stride,
        );
        bar_even.commit_copy_async();
        stage_x_f32_to_half_128t(
            x, &mut sh_x, tid, b_base, 0usize, batch_u, vec4_cols, x_scale, 0usize, tile_k, stride,
        );
        bar_even.arrive_and_wait();

        for k_tile in 0..num_k_tiles {
            let cur = k_tile & 1usize;
            let next = 1usize - cur;
            let has_next = k_tile + 1usize < num_k_tiles;
            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_w_half_cp_async_64(
                    w, &mut sh_w, tid, r_base, next_k, rows_u, cols_u, next, tile_k, stride,
                );
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let cur_off = cur * comptime!(64usize * stride);
            wmma_step_64x64(
                &sh_x, &sh_w, cur_off, cur_off, &c00, &c01, &c10, &c11, wm, wn, tile_k, stride,
            );

            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_x_f32_to_half_128t(
                    x, &mut sh_x, tid, b_base, next_k, batch_u, vec4_cols, x_scale, next, tile_k,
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
}

/// High-occupancy `64x64` `BK=64` double-buffered `cp.async` OCP FP8 (`F8_E4M3`) -> `2^-8 * FP16`
/// Tensor Core WMMA prefill GEMM (`sm_80+`, optimal on Ada `sm_89+`).
///
/// Streams 1-byte FP8 weights via 128-bit `cp.async`, decodes 2 FP8 weights at a time into
/// `2^-8 * f16` via bit-exact shift-pack (zero `f32` roundtrips), executes FP16 Tensor Core WMMA,
/// and applies `256.0 * row_scale` once in the epilogue (`39.0 KiB` total SMEM <= 48 KiB).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f8_e4m3_cp_async_wmma_64x64_f16_cuda_kernel(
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
                let p01 = decode_f8_e4m3_pair_f16_scaled_cuda(
                    packed & 0xFFu32,
                    (packed >> 8u32) & 0xFFu32,
                );
                let p23 = decode_f8_e4m3_pair_f16_scaled_cuda(
                    (packed >> 16u32) & 0xFFu32,
                    packed >> 24u32,
                );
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
    // Multiply epilogue by 256.0f32 to restore exact OCP FP8 E4M3FN value from 2^-8 * FP16.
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
        has_row_scale,
    );
}

/// Decode a single OCP FP8 E4M3FN byte (`0..255`) to `f32`, matching
/// `crate::core::dequantize_f8_e4m3_byte` (subnormals exact, NaN clamped to `0.0`).
#[cube]
fn decode_f8_e4m3_byte_cuda(b: u32) -> f32 {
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
fn stage_w_half_cp_async<F: Float>(
    w: &[F],
    sh_w: &mut Shared<[F]>,
    tid: usize,
    r_base: usize,
    k_base: usize,
    rows_u: usize,
    cols_u: usize,
    stage: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let k_chunks = comptime!(tile_k / 8usize);
    let n_passes = comptime!((128usize * (tile_k / 8usize)) / 256usize);
    let stage_off = stage * comptime!(128usize * stride);
    #[unroll]
    for pass in 0..n_passes {
        let idx = pass * 256usize + tid;
        let n_local = idx / k_chunks;
        let k_c = idx % k_chunks;
        let gn = r_base + n_local;
        let dst = stage_off + n_local * stride + k_c * 8usize;
        if gn < rows_u {
            let src = gn * cols_u + k_base + k_c * 8usize;
            copy_async(&w[src..src + 8usize], &mut sh_w[dst..dst + 8usize], 8u32);
        } else {
            #[unroll]
            for c in 0..8usize {
                sh_w[dst + c] = F::new(0.0);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_x_f32_to_half<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    b_base: usize,
    k_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    stage: usize,
    #[comptime] tile_m: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let kv_count = comptime!(tile_k / 4usize);
    let n_passes = comptime!((tile_m * (tile_k / 4usize)) / 256usize);
    let stage_off = stage * comptime!(tile_m * stride);
    let k_v4_base = k_base / 4usize;
    let sv = Vector::new(x_scale);
    #[unroll]
    for pass in 0..n_passes {
        let idx = pass * 256usize + tid;
        let m_local = idx / kv_count;
        let kv = idx % kv_count;
        let gm = b_base + m_local;
        let xv = if gm < batch_u {
            x[gm * vec4_cols + k_v4_base + kv] * sv
        } else {
            Vector::new(0.0f32)
        };
        let dst = stage_off + m_local * stride + kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[dst + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_step_128x128<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    x_stage_off: usize,
    w_stage_off: usize,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c02: &cmma::Matrix<f32>,
    c03: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c12: &cmma::Matrix<f32>,
    c13: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let x_base = x_stage_off + (wm * 32usize) * stride;
    let w_base = w_stage_off + (wn * 64usize) * stride;
    let x_end = x_stage_off + comptime!(128usize * stride);
    let w_end = w_stage_off + comptime!(128usize * stride);
    let k_steps = comptime!(tile_k / 16usize);
    #[unroll]
    for k_sub in 0..k_steps {
        let k_off = k_sub * 16usize;
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, x_end), stride as u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 16usize * stride + k_off, x_end),
            stride as u32,
        );
        cmma::load(&mut b_mat, sh_w.slice(w_base + k_off, w_end), stride as u32);
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 16usize * stride + k_off, w_end),
            stride as u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 32usize * stride + k_off, w_end),
            stride as u32,
        );
        cmma::execute(&a0, &b_mat, c02, c02);
        cmma::execute(&a1, &b_mat, c12, c12);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 48usize * stride + k_off, w_end),
            stride as u32,
        );
        cmma::execute(&a0, &b_mat, c03, c03);
        cmma::execute(&a1, &b_mat, c13, c13);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_step_64x128<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    x_stage_off: usize,
    w_stage_off: usize,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let x_base = x_stage_off + (wm * 32usize) * stride;
    let w_base = w_stage_off + (wn * 32usize) * stride;
    let x_end = x_stage_off + comptime!(64usize * stride);
    let w_end = w_stage_off + comptime!(128usize * stride);
    let k_steps = comptime!(tile_k / 16usize);
    #[unroll]
    for k_sub in 0..k_steps {
        let k_off = k_sub * 16usize;
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, x_end), stride as u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 16usize * stride + k_off, x_end),
            stride as u32,
        );
        cmma::load(&mut b_mat, sh_w.slice(w_base + k_off, w_end), stride as u32);
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 16usize * stride + k_off, w_end),
            stride as u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_tile_cuda(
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
fn store_wmma_tile_row_scaled_cuda(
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

/// Double-buffered `cp.async` `128x128` BF16/FP16 WMMA prefill GEMM (`sm_80+`, `BK = 32` or `64`).
/// Streams `W` directly from global memory into 2-stage shared memory via 128-bit `cp.async.cg`
/// overlapped with Tensor Core WMMA execution on the active stage.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_half_cp_async_wmma_128x128_cuda_kernel<F: Float>(
    w: &[F],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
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
    let num_k_tiles = cols_u / tile_k;

    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 128usize * stride), 16usize);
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

    if num_k_tiles > 0usize {
        stage_w_half_cp_async(
            w, &mut sh_w, tid, r_base, 0usize, rows_u, cols_u, 0usize, tile_k, stride,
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
            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_w_half_cp_async(
                    w, &mut sh_w, tid, r_base, next_k, rows_u, cols_u, next, tile_k, stride,
                );
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let cur_off = cur * comptime!(128usize * stride);
            wmma_step_128x128(
                &sh_x, &sh_w, cur_off, cur_off, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm,
                wn, tile_k, stride,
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

/// Double-buffered `cp.async` `64x128` BF16/FP16 WMMA prefill GEMM (`sm_80+`, `BK = 32` or `64`).
/// Higher SM occupancy for small/medium prefill batches (`batch = 16..127`) across L4/A100/H100/Blackwell.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_half_cp_async_wmma_64x128_cuda_kernel<F: Float>(
    w: &[F],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] tile_k: usize,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 128usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let num_k_tiles = cols_u / tile_k;

    let mut sh_w = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 128usize * stride), 16usize);
    let mut sh_x = Shared::<[F]>::new_aligned_slice(comptime!(2usize * 64usize * stride), 16usize);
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

    if num_k_tiles > 0usize {
        stage_w_half_cp_async(
            w, &mut sh_w, tid, r_base, 0usize, rows_u, cols_u, 0usize, tile_k, stride,
        );
        bar_even.commit_copy_async();
        stage_x_f32_to_half(
            x, &mut sh_x, tid, b_base, 0usize, batch_u, vec4_cols, x_scale, 0usize, 64usize,
            tile_k, stride,
        );
        bar_even.arrive_and_wait();

        for k_tile in 0..num_k_tiles {
            let cur = k_tile & 1usize;
            let next = 1usize - cur;
            let has_next = k_tile + 1usize < num_k_tiles;
            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_w_half_cp_async(
                    w, &mut sh_w, tid, r_base, next_k, rows_u, cols_u, next, tile_k, stride,
                );
                if next == 0usize {
                    bar_even.commit_copy_async();
                } else {
                    bar_odd.commit_copy_async();
                }
            }

            let x_cur_off = cur * comptime!(64usize * stride);
            let w_cur_off = cur * comptime!(128usize * stride);
            wmma_step_64x128(
                &sh_x, &sh_w, x_cur_off, w_cur_off, &c00, &c01, &c10, &c11, wm, wn, tile_k, stride,
            );

            if has_next {
                let next_k = (k_tile + 1usize) * tile_k;
                stage_x_f32_to_half(
                    x, &mut sh_x, tid, b_base, next_k, batch_u, vec4_cols, x_scale, next, 64usize,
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
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_u32_bytes_cp_async(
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

/// Double-buffered `cp.async` OCP FP8 (`F8_E4M3` packed 4 bytes/`u32`) `128x128` BF16/FP16 WMMA
/// prefill GEMM (`sm_80+`, optimal on `sm_89+` Ada/Hopper/Blackwell/Rubin).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel<F: Float>(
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
                sh_w[dst] = F::cast_from(decode_f8_e4m3_byte_cuda(packed & 0xFFu32));
                sh_w[dst + 1usize] =
                    F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 8u32) & 0xFFu32));
                sh_w[dst + 2usize] =
                    F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 16u32) & 0xFFu32));
                sh_w[dst + 3usize] =
                    F::cast_from(decode_f8_e4m3_byte_cuda((packed >> 24u32) & 0xFFu32));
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
pub(crate) fn gemm_q8_0_cp_async_wmma_128x128_cuda_kernel<F: Float>(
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

#[cube]
fn decode_q4k_direct_scales_wmma(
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

/// High-occupancy `64x64x64` (`4` warps / `128` threads, `22.5 KiB` SMEM = 4 CTAs/SM on L4/A100,
/// 8-wide L2 swizzle) raw GGML `Q4_K Direct` FP16 WMMA kernel for medium-batch (`B = 17..=127`)
/// CUDA decode & prefill where `64x128` under-populates high-SM GPUs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_direct_wmma_64x64_bk64_cuda_kernel(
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
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_wmma(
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
pub(crate) fn gemm_half_bk64_wmma_64x64_cuda_kernel<F: Float>(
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
pub(crate) fn gemm_half_bk64_wmma_128x128_cuda_kernel<F: Float>(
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
pub(crate) fn gemm_f8_e4m3_bk64_wmma_64x64_f16_cuda_kernel(
    w_fp8_v4: &[Vector<u32, Const<4>>],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] has_row_scale: bool,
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
                    let p0 = decode_f8_e4m3_pair_f16_scaled_cuda(
                        packed & 0xFFu32,
                        (packed >> 8u32) & 0xFFu32,
                    );
                    let p1 = decode_f8_e4m3_pair_f16_scaled_cuda(
                        (packed >> 16u32) & 0xFFu32,
                        (packed >> 24u32) & 0xFFu32,
                    );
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
        has_row_scale,
    );
}

/// Vectorized `BK=64` single-stage `128x128` OCP FP8 (`F8_E4M3`) FP16 WMMA prefill kernel
/// (bit-exact 2-op `decode_f8_e4m3_pair_f16_scaled_cuda` + `256.0` epilogue + 8-wide L2 swizzle)
/// for `sm_80`/`sm_89` when hardware `cp.async` `mbarrier` is unavailable.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f8_e4m3_bk64_wmma_128x128_cuda_kernel(
    w_fp8_v4: &[Vector<u32, Const<4>>],
    w_scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] has_row_scale: bool,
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
                    let p0 = decode_f8_e4m3_pair_f16_scaled_cuda(
                        packed & 0xFFu32,
                        (packed >> 8u32) & 0xFFu32,
                    );
                    let p1 = decode_f8_e4m3_pair_f16_scaled_cuda(
                        (packed >> 16u32) & 0xFFu32,
                        (packed >> 24u32) & 0xFFu32,
                    );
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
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
        256.0f32,
        has_row_scale,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_half_cp_async<F: Float + CubeElement>(
    dev: &Device,
    w_arg: BufferArg,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    tile_m: usize,
    tile_n: usize,
    tile_k: usize,
    stride: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let count = CubeCount::Static(
        rows.div_ceil(tile_n) as u32,
        batch.div_ceil(tile_m) as u32,
        1,
    );
    unsafe {
        if tile_m == 64 && tile_n == 64 {
            gemm_half_cp_async_wmma_64x64_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        } else if tile_m == 128 {
            gemm_half_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        } else {
            gemm_half_cp_async_wmma_64x128_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        }
    }
    dev.record_launch();
}

/// Capability-gated CUDA high-occupancy `64x64x64` (`4` warps, 8-wide L2 swizzle) raw GGML
/// `Q4_K Direct` FP16 WMMA kernel for medium-batch (`B = 9..=48`) decode & prefill where
/// `64x128` under-populates high-SM GPUs.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q4k_direct_wmma_64x64_cuda(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || caps.sm_version < 80
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || !(9..=48).contains(&batch)
        || rows == 0
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q4k_direct_wmma_64x64_bk64_cuda_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            raw_u32.as_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

/// Capability-gated CUDA BF16 WMMA prefill GEMM (`sm_80+`): uses double-buffered `cp.async`
/// when hardware `mbarrier` is available (`sm_90+`), and vectorized `BK=64` 128-bit L2-swizzled
/// `64x64` / `128x128` Tensor Core staging on Ampere/Ada (`sm_80`/`sm_89`).
pub fn try_gemm_bf16_cp_async_wmma_cuda(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_bf16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_packed.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, false);
    if !cfg.use_bf16 {
        return false;
    }
    if cfg.use_cp_async {
        launch_half_cp_async::<bf16>(
            dev,
            w_packed.as_bf16_arg(),
            x,
            out,
            batch,
            rows,
            cols,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.smem_stride_elems,
            1.0,
            1.0,
        );
        return true;
    }
    if caps.sm_version >= 80 && cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        unsafe {
            if cfg.tile_m == 64 && cfg.tile_n == 64 {
                let count =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_half_bk64_wmma_64x64_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0,
                    1.0,
                    72,
                );
            } else {
                let count =
                    CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
                gemm_half_bk64_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0,
                    1.0,
                    72,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Capability-gated CUDA FP16 WMMA prefill GEMM (`sm_80+`): uses double-buffered `cp.async`
/// when hardware `mbarrier` is available (`sm_90+`), and vectorized `BK=64` 128-bit L2-swizzled
/// `64x64` / `128x128` Tensor Core staging on Ampere/Ada (`sm_80`/`sm_89`).
pub fn try_gemm_f16_cp_async_wmma_cuda(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_packed.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, false);
    if cfg.use_cp_async {
        // F16 WMMA down-scales activations by 1/16 to prevent intermediate FP16 overflow.
        launch_half_cp_async::<f16>(
            dev,
            w_packed.as_f16_arg(),
            x,
            out,
            batch,
            rows,
            cols,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.smem_stride_elems,
            1.0 / 16.0,
            16.0,
        );
        return true;
    }
    if caps.sm_version >= 80 && cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        unsafe {
            if cfg.tile_m == 64 && cfg.tile_n == 64 {
                let count =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_half_bk64_wmma_64x64_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0 / 16.0,
                    16.0,
                    72,
                );
            } else {
                let count =
                    CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
                gemm_half_bk64_wmma_128x128_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0 / 16.0,
                    16.0,
                    72,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Capability-gated CUDA `cp.async` double-buffered FP8 (`F8_E4M3`) WMMA prefill GEMM (`sm_80+`,
/// native FP8 tensor-core tier on `sm_89+`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_cp_async_wmma_cuda(
    dev: &Device,
    w_fp8_u32: &GpuBuffer,
    w_scales: Option<&GpuBuffer>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_fp8_u32.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, true);
    let (has_row_scale, scales_buf) = match w_scales {
        Some(s) => (true, s),
        None => (false, x),
    };
    if cfg.use_cp_async && cfg.tile_m == 64 && matches!(cfg.tile_n, 64 | 128) {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f8_e4m3_cp_async_wmma_64x64_f16_cuda_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_fp8_u32.as_arg(),
                scales_buf.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                cfg.tile_k,
                cfg.smem_stride_elems,
                has_row_scale,
            );
        }
        dev.record_launch();
        return true;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    let dim = CubeDim::new_1d(256);
    if cfg.use_cp_async && cfg.tile_m == 128 {
        unsafe {
            if cfg.use_bf16 {
                gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    dim,
                    w_fp8_u32.as_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    cfg.tile_k,
                    cfg.smem_stride_elems,
                    has_row_scale,
                );
            } else {
                gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    dim,
                    w_fp8_u32.as_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    cfg.tile_k,
                    cfg.smem_stride_elems,
                    has_row_scale,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    if cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        unsafe {
            if cfg.tile_m == 64 && cfg.tile_n == 64 {
                let count64 =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_f8_e4m3_bk64_wmma_64x64_f16_cuda_kernel::launch_unchecked(
                    &dev.client,
                    count64,
                    CubeDim::new_1d(128),
                    w_fp8_u32.as_vec4_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    72,
                    has_row_scale,
                );
            } else {
                gemm_f8_e4m3_bk64_wmma_128x128_cuda_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w_fp8_u32.as_vec4_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    72,
                    has_row_scale,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Capability-gated CUDA `cp.async` double-buffered `Q8_0 SoA` BF16 WMMA prefill GEMM (`sm_80+`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_cp_async_wmma_cuda(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_scale: f32,
    inv_x_scale: f32,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_bf16_f32
        || batch < 128
        || cols < 32
        || !cols.is_multiple_of(32)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, true);
    let smem_128 = 2 * (128 + 128) * (cfg.tile_k as usize) * 2;
    if !cfg.use_cp_async
        || !cfg.use_bf16
        || (cfg.tile_m != 128 && smem_128 > caps.max_shared_mem_bytes)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    let dim = CubeDim::new_1d(256);
    unsafe {
        gemm_q8_0_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            (scales_per_row_u32 * 2) as u32,
            x_scale,
            inv_x_scale,
            cfg.tile_k,
            cfg.smem_stride_elems,
        );
    }
    dev.record_launch();
    true
}
