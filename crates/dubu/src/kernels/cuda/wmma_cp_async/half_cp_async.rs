//! Double-buffered `cp.async` BF16/FP16 WMMA prefill kernels (`64x64`, `64x128`, `128x128`).

use super::{store_wmma_tile_cuda, swizzled_tile_coords_cuda};
use cubecl::frontend::barrier::{Barrier, copy_async};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_w_half_cp_async_64<F: Float>(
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
pub(super) fn stage_x_f32_to_half_128t<F: Float>(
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
pub(super) fn wmma_step_64x64<F: Float>(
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
pub(super) fn stage_x_f32_to_half<F: Float>(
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
pub(super) fn wmma_step_128x128<F: Float>(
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
