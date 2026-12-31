use super::super::formats_gemv::i8_low_to_i32;
use super::super::*;
use super::{
    dequant_rq_half_f16, load_rq_block32_row, load_rq_tile_64x32_f16_u32, load_rq_tile_vec4_64t,
};
use crate::kernels::gemm::{load_x_tile_64x32_f32_vec4, store_tile_64x64};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

mod batched_b2_8;
/// Split-Wave64 `64x64x32` `vec4` register-tiled (`16 KiB` SMEM, `4x8` tile)
/// portable prefill GEMM for all `.dubu` UMA Row-Quad formats (`CubeDim = 128`).
/// Wave 0 (`tid 0..64`) dequantizes weights while Wave 1 (`tid 64..128`) loads activations.
mod xmx;
pub(crate) use batched_b2_8::gemv_rq_batched_b2_8_kernel;
pub(crate) use xmx::gemm_rq_xmx_64x64_bk64_256t_kernel;
pub(crate) use xmx::gemm_rq_xmx_64x64_kernel;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_tiled_f32_vec4_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    for blk in 0..bpr {
        if tid < 64usize {
            load_rq_tile_vec4_64t(
                plane_a, plane_b, scales_a, scales_b, &mut buf_w, blk, r_base, rows_u, bpr, tid,
                fmt_id,
            );
        } else {
            load_x_tile_64x32_f32_vec4(
                x_rot,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < 32usize {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        r_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_tiled_f32_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % 32usize; // weight row inside 32-row tile
    let ty = tid / 32usize; // 0..8 (each thread computes 4 batch tokens: ty, ty+8, ty+16, ty+24)
    let r_base = (CUBE_POS_X as usize) * 32usize;
    let t_base = (CUBE_POS_Y as usize) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;

    let mut sh_w = Shared::<[f32]>::new_slice(32usize * 33usize);
    let mut sh_x = Shared::<[f32]>::new_slice(32usize * 33usize);

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let gr = r_base + tx;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;

    for blk in 0..bpr {
        // Load 32x32 X tile into sh_x[t_loc * 33 + k]
        for pass in 0..4usize {
            let t_loc = ty + pass * 8usize;
            let gt = t_base + t_loc;
            sh_x[t_loc * 33usize + tx] = if gt < batch_u {
                x_rot[gt * cols_u + blk * 32usize + tx]
            } else {
                0.0f32
            };
        }
        // Cooperative load/dequantize 32 weight rows x 32 K into sh_w[r_loc * 33 + k]
        if ty == 0usize {
            if row_valid {
                let vals = load_rq_block32_row(
                    plane_a, plane_b, scales_a, scales_b, rq, r_in_q, blk, bpr, fmt_id,
                );
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = vals[k];
                }
            } else {
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = 0.0f32;
                }
            }
        }
        sync_cube();

        for k in 0..32usize {
            let wv = sh_w[tx * 33usize + k];
            acc0 = fma(wv, sh_x[ty * 33usize + k], acc0);
            acc1 = fma(wv, sh_x[(ty + 8usize) * 33usize + k], acc1);
            acc2 = fma(wv, sh_x[(ty + 16usize) * 33usize + k], acc2);
            acc3 = fma(wv, sh_x[(ty + 24usize) * 33usize + k], acc3);
        }
        sync_cube();
    }

    if row_valid {
        let gt0 = t_base + ty;
        let gt1 = t_base + ty + 8usize;
        let gt2 = t_base + ty + 16usize;
        let gt3 = t_base + ty + 24usize;
        if gt0 < batch_u {
            out[gt0 * rows_u + gr] = acc0;
        }
        if gt1 < batch_u {
            out[gt1 * rows_u + gr] = acc1;
        }
        if gt2 < batch_u {
            out[gt2 * rows_u + gr] = acc2;
        }
        if gt3 < batch_u {
            out[gt3 * rows_u + gr] = acc3;
        }
    }
}
/// Wave32 `64x64x32` Apple `8x8x8` CMMA kernel for all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_rq_tile_64x32_f16_u32(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (`128t`, `14.5 KiB` shmem) `64x32x64` (`BK=64`) Apple `8x8x8` CMMA kernel
/// for `batch >= 17` across all canonical `.dubu` UMA Row-Quad formats (`UProg45`/`UProg46`/etc.).
/// One thread owns one full 32-element block (zero redundant loads/scale unpacks, half barriers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x32_4sg_bk64_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let sh_w_off = w_r * 72usize + w_kc * 32usize;

    for blk_pair in 0..k_pairs {
        crate::kernels::gemm::cmma8_load_x_32x64_128t(
            x_rot, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let blk = blk_pair * 2usize + w_kc;
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk,
            0usize, sh_w_off, fmt_id,
        );
        dequant_rq_half_f16(
            plane_a,
            plane_b,
            scales_a,
            scales_b,
            &mut sh_w,
            row_valid,
            rq,
            r_in_q,
            bpr,
            blk,
            1usize,
            sh_w_off + 16usize,
            fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x32x32` Apple `8x8x8` CMMA kernel (`CubeDim = 256`, `2x4` warps owning `16x16`)
/// for `17 <= batch <= 32` across all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x32_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let wm = p / 4usize;
    let wn = p % 4usize;
    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_32x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_rq_tile_64x32_f16_u32(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_16x16_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn, 1280usize,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + wm * 16usize,
        r_base + wn * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x16x32` Apple `8x8x8` CMMA kernel (`CubeDim = 256`, `1x8` warps owning `16x8`)
/// for `9 <= batch <= 16` across all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x16_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(640usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_16x32_256t(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_rq_tile_64x32_f16_u32(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_16x8_step_bk32(&sh_x, &sh_w, &c0, &c1, p);
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_16x8_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        p,
        lane,
        b_base,
        r_base + p * 8usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x8x32` Apple `8x8x8` CMMA kernel (`CubeDim = 256`, `1x8` warps owning `8x8`)
/// for `5 <= batch <= 8` across all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x8_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 8usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(320usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_8x32_256t(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_rq_tile_64x32_f16_u32(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_8x8_step_bk32(&sh_x, &sh_w, &c0, p);
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_8x8_tile(
        &mut sh_out,
        out,
        &c0,
        p,
        lane,
        b_base,
        r_base + p * 8usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
