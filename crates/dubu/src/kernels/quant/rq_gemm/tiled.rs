use super::super::formats_gemv::i8_low_to_i32;
use super::super::*;
use super::{
    dequant_rq_half_f16, load_rq_block32_row, load_rq_tile_64x32_f16_u32, load_rq_tile_vec4_64t,
};
use crate::kernels::gemm::{load_x_tile_64x32_f32_vec4, store_tile_64x64};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Split-Wave64 `64x64x32` `vec4` register-tiled (`16 KiB` SMEM, `4x8` tile)
/// portable prefill GEMM for all `.dubu` UMA Row-Quad formats (`CubeDim = 128`).
/// Wave 0 (`tid 0..64`) dequantizes weights while Wave 1 (`tid 64..128`) loads activations.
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

/// Intel XMX `8x16x16` kernel (`64x64x32`, `CubeDim = 128`) for all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_xmx_64x64_kernel(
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
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();
    let c4 = crate::kernels::gemm::zero_xmx_acc();
    let c5 = crate::kernels::gemm::zero_xmx_acc();
    let c6 = crate::kernels::gemm::zero_xmx_acc();
    let c7 = crate::kernels::gemm::zero_xmx_acc();

    // 128 threads = 64 rows x 2 halves; each half decodes 16 scalar f16 weights.
    let w_r = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = w_r * 40usize + half * 16usize;

    for blk in 0..bpr {
        crate::kernels::gemm::cmma_xmx_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half,
            w_sh_off, fmt_id,
        );
        sync_cube();
        crate::kernels::gemm::cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_8x16_slot(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    plane_dim: usize,
    m_glob: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut e = lane;
    while e < 128usize {
        let ot = m_glob + (e / 16usize);
        let orow = n_glob + (e % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + e];
        }
        e += plane_dim;
    }
    sync_plane();
}

/// Intel XMX `8x16x16` high-occupancy kernel (`BM=64, BN=64, BK=64`, `LDK=64` pad=0, `CubeDim=256`,
/// `20 KiB` SLM) for all canonical `.dubu` UMA Row-Quad formats (`cols % 64 == 0`).
/// Maps 1 thread per 16-element weight half (zero inner load loop), halves barriers vs `BK=32`,
/// avoids SLM padding penalties on Xe2/Xe3 Vulkan, and dynamically supports both SIMD32 (8 planes,
/// 4×2 owning `16×32`) and SIMD16 (16 planes, 8×2 owning `8×32`, 2-wave epilogue).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_xmx_64x64_bk64_256t_kernel(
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
    const SH64: usize = 64usize * 64usize;
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let two_m = n_planes < 16usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH64);
    let mut sh_w = Shared::<[f16]>::new_slice(SH64);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = r_loc * 64usize + w_k * 16usize;

    let wm = p / 2usize;
    let wn = p % 2usize;
    let m0_loc = select(two_m, wm * 16usize, wm * 8usize);
    let n0_loc = wn * 32usize;
    let x_m0_base = m0_loc * 64usize;
    let x_m1_base = (m0_loc + 8usize) * 64usize;
    let w_n0_base = n0_loc * 64usize;
    let w_n1_base = (n0_loc + 16usize) * 64usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + x_kv;
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let sh_off = m * 64usize + x_kv * 4usize;
            if gb < batch_u {
                let xv = x_rot[gb * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = z;
                }
            }
        }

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
            blk_base + blk_sub,
            half,
            w_sh_off,
            fmt_id,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut b0, sh_w.slice(w_n0_base + k_off, SH64), 64u32);
            cmma::load(&mut b1, sh_w.slice(w_n1_base + k_off, SH64), 64u32);
            cmma::load(&mut a0, sh_x.slice(x_m0_base + k_off, SH64), 64u32);
            cmma::execute(&a0, &b0, &c0, &c0);
            cmma::execute(&a0, &b1, &c1, &c1);
            if two_m {
                cmma::load(&mut a1, sh_x.slice(x_m1_base + k_off, SH64), 64u32);
                cmma::execute(&a1, &b0, &c2, &c2);
                cmma::execute(&a1, &b1, &c3, &c3);
            }
        }
        sync_cube();
        blk_base += 2usize;
    }

    let m0_glob = b_base + m0_loc;
    let n0_glob = r_base + n0_loc;
    if p < 8usize {
        let sh_base = p * 128usize;
        store_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c0,
            sh_base,
            lane,
            plane_dim,
            m0_glob,
            n0_glob,
            batch_u,
            rows_u,
        );
        store_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c1,
            sh_base,
            lane,
            plane_dim,
            m0_glob,
            n0_glob + 16usize,
            batch_u,
            rows_u,
        );
        if two_m {
            store_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c2,
                sh_base,
                lane,
                plane_dim,
                m0_glob + 8usize,
                n0_glob,
                batch_u,
                rows_u,
            );
            store_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c3,
                sh_base,
                lane,
                plane_dim,
                m0_glob + 8usize,
                n0_glob + 16usize,
                batch_u,
                rows_u,
            );
        }
    }
    sync_cube();
    if p >= 8usize {
        let sh_base = (p - 8usize) * 128usize;
        store_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c0,
            sh_base,
            lane,
            plane_dim,
            m0_glob,
            n0_glob,
            batch_u,
            rows_u,
        );
        store_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c1,
            sh_base,
            lane,
            plane_dim,
            m0_glob,
            n0_glob + 16usize,
            batch_u,
            rows_u,
        );
    }
}

/// Multi-token batched Row-Quad GEMV (`2 <= batch <= 8`) for all 7 canonical `.dubu`
/// UMA Row-Quad formats (`fmt_id = 0..=6`). Loads each weight block once across all
/// `batch` tokens to eliminate the `64x64` prefill tile cliff on small batches.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_rq_batched_b2_8_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] fmt_id: u32,
    #[comptime] max_b: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let vec4_cols = (cols as usize) / 4usize;
    let t_base = (CUBE_POS_Z as usize) * comptime!(max_b as usize);
    let rem_b = (batch as usize) - t_base;
    let bc = if rem_b < comptime!(max_b as usize) {
        rem_b
    } else {
        comptime!(max_b as usize)
    };
    let sc_bpr = if comptime!(fmt_id == 6u32) {
        bpr / 2usize
    } else {
        bpr
    };

    let mut a0 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a1 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a2 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a3 = Array::<f32>::new(comptime!(max_b as usize));
    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        a0[t] = 0.0f32;
        a1[t] = 0.0f32;
        a2[t] = 0.0f32;
        a3[t] = 0.0f32;
    }

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sc_idx = if comptime!(fmt_id == 6u32) {
                b_idx / 2usize
            } else {
                b_idx
            };
            let sp = scales_a[rq * sc_bpr + sc_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d1 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d2 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d3 = Array::<f32>::new(comptime!(max_b as usize));
            let mut sx = Array::<f32>::new(comptime!(max_b as usize));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                d0[t] = 0.0f32;
                d1[t] = 0.0f32;
                d2[t] = 0.0f32;
                d3[t] = 0.0f32;
                sx[t] = 0.0f32;
            }

            if comptime!(fmt_id == 0u32 || fmt_id == 1u32 || fmt_id == 6u32) {
                // U2_I8 / U3_SLICED / U2_I8_64
                let has_b1 = comptime!(fmt_id == 1u32);
                let bias = if comptime!(fmt_id == 1u32) {
                    3.5f32
                } else {
                    1.5f32
                };
                let mut v1 = Vector::new(0u32);
                if comptime!(has_b1) {
                    v1 = plane_b[rq * bpr + b_idx];
                }
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                let m2 = v1.extract(2usize);
                let m3 = v1.extract(3usize);

                #[unroll]
                for half in 0..2usize {
                    let v2 = plane_a[(rq * bpr + b_idx) * 2usize + half];
                    let w0 = v2.extract(0usize);
                    let w1 = v2.extract(1usize);
                    let w2 = v2.extract(2usize);
                    let w3 = v2.extract(3usize);
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh2 = (k4 * 8usize) as u32;
                        let sh1 = (half * 16usize + k4 * 4usize) as u32;
                        let q0_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> sh2) & 3u32) << 1u32) | ((m0 >> sh1) & 1u32)
                        } else {
                            (w0 >> sh2) & 3u32
                        });
                        let q0_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 2u32)) & 3u32
                        });
                        let q0_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 4u32)) & 3u32
                        });
                        let q0_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 6u32)) & 3u32
                        });

                        let q1_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> sh2) & 3u32) << 1u32) | ((m1 >> sh1) & 1u32)
                        } else {
                            (w1 >> sh2) & 3u32
                        });
                        let q1_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 2u32)) & 3u32
                        });
                        let q1_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 4u32)) & 3u32
                        });
                        let q1_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 6u32)) & 3u32
                        });

                        let q2_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> sh2) & 3u32) << 1u32) | ((m2 >> sh1) & 1u32)
                        } else {
                            (w2 >> sh2) & 3u32
                        });
                        let q2_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 2u32)) & 3u32
                        });
                        let q2_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 4u32)) & 3u32
                        });
                        let q2_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 6u32)) & 3u32
                        });

                        let q3_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> sh2) & 3u32) << 1u32) | ((m3 >> sh1) & 1u32)
                        } else {
                            (w3 >> sh2) & 3u32
                        });
                        let q3_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 2u32)) & 3u32
                        });
                        let q3_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 4u32)) & 3u32
                        });
                        let q3_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 6u32)) & 3u32
                        });

                        let xb = b_idx * 8usize + half * 4usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    q0_3,
                                    xf3,
                                    fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    q1_3,
                                    xf3,
                                    fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    q2_3,
                                    xf3,
                                    fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    q3_3,
                                    xf3,
                                    fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = bias * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else if comptime!(fmt_id == 2u32) {
                // U_RES24: base 2-bit plane_a + residual 2-bit plane_b, separate UE5M3 scales
                let spr = scales_b[rq * bpr + b_idx];
                let sr0 = unpack_ue5m3(spr);
                let sr1 = unpack_ue5m3(spr >> 8u32);
                let sr2 = unpack_ue5m3(spr >> 16u32);
                let sr3 = unpack_ue5m3(spr >> 24u32);
                let mut db0 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db1 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db2 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db3 = Array::<f32>::new(comptime!(max_b as usize));
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    db0[t] = 0.0f32;
                    db1[t] = 0.0f32;
                    db2[t] = 0.0f32;
                    db3[t] = 0.0f32;
                }
                #[unroll]
                for half in 0..2usize {
                    let va = plane_a[(rq * bpr + b_idx) * 2usize + half];
                    let vb = plane_b[(rq * bpr + b_idx) * 2usize + half];
                    let wa0 = va.extract(0usize);
                    let wa1 = va.extract(1usize);
                    let wa2 = va.extract(2usize);
                    let wa3 = va.extract(3usize);
                    let wb0 = vb.extract(0usize);
                    let wb1 = vb.extract(1usize);
                    let wb2 = vb.extract(2usize);
                    let wb3 = vb.extract(3usize);
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh = (k4 * 8usize) as u32;
                        let qa0_0 = u32_to_f32_magic((wa0 >> sh) & 3u32);
                        let qa0_1 = u32_to_f32_magic((wa0 >> (sh + 2u32)) & 3u32);
                        let qa0_2 = u32_to_f32_magic((wa0 >> (sh + 4u32)) & 3u32);
                        let qa0_3 = u32_to_f32_magic((wa0 >> (sh + 6u32)) & 3u32);
                        let qa1_0 = u32_to_f32_magic((wa1 >> sh) & 3u32);
                        let qa1_1 = u32_to_f32_magic((wa1 >> (sh + 2u32)) & 3u32);
                        let qa1_2 = u32_to_f32_magic((wa1 >> (sh + 4u32)) & 3u32);
                        let qa1_3 = u32_to_f32_magic((wa1 >> (sh + 6u32)) & 3u32);
                        let qa2_0 = u32_to_f32_magic((wa2 >> sh) & 3u32);
                        let qa2_1 = u32_to_f32_magic((wa2 >> (sh + 2u32)) & 3u32);
                        let qa2_2 = u32_to_f32_magic((wa2 >> (sh + 4u32)) & 3u32);
                        let qa2_3 = u32_to_f32_magic((wa2 >> (sh + 6u32)) & 3u32);
                        let qa3_0 = u32_to_f32_magic((wa3 >> sh) & 3u32);
                        let qa3_1 = u32_to_f32_magic((wa3 >> (sh + 2u32)) & 3u32);
                        let qa3_2 = u32_to_f32_magic((wa3 >> (sh + 4u32)) & 3u32);
                        let qa3_3 = u32_to_f32_magic((wa3 >> (sh + 6u32)) & 3u32);

                        let qb0_0 = u32_to_f32_magic((wb0 >> sh) & 3u32);
                        let qb0_1 = u32_to_f32_magic((wb0 >> (sh + 2u32)) & 3u32);
                        let qb0_2 = u32_to_f32_magic((wb0 >> (sh + 4u32)) & 3u32);
                        let qb0_3 = u32_to_f32_magic((wb0 >> (sh + 6u32)) & 3u32);
                        let qb1_0 = u32_to_f32_magic((wb1 >> sh) & 3u32);
                        let qb1_1 = u32_to_f32_magic((wb1 >> (sh + 2u32)) & 3u32);
                        let qb1_2 = u32_to_f32_magic((wb1 >> (sh + 4u32)) & 3u32);
                        let qb1_3 = u32_to_f32_magic((wb1 >> (sh + 6u32)) & 3u32);
                        let qb2_0 = u32_to_f32_magic((wb2 >> sh) & 3u32);
                        let qb2_1 = u32_to_f32_magic((wb2 >> (sh + 2u32)) & 3u32);
                        let qb2_2 = u32_to_f32_magic((wb2 >> (sh + 4u32)) & 3u32);
                        let qb2_3 = u32_to_f32_magic((wb2 >> (sh + 6u32)) & 3u32);
                        let qb3_0 = u32_to_f32_magic((wb3 >> sh) & 3u32);
                        let qb3_1 = u32_to_f32_magic((wb3 >> (sh + 2u32)) & 3u32);
                        let qb3_2 = u32_to_f32_magic((wb3 >> (sh + 4u32)) & 3u32);
                        let qb3_3 = u32_to_f32_magic((wb3 >> (sh + 6u32)) & 3u32);

                        let xb = b_idx * 8usize + half * 4usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    qa0_3,
                                    xf3,
                                    fma(qa0_2, xf2, fma(qa0_1, xf1, fma(qa0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    qa1_3,
                                    xf3,
                                    fma(qa1_2, xf2, fma(qa1_1, xf1, fma(qa1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    qa2_3,
                                    xf3,
                                    fma(qa2_2, xf2, fma(qa2_1, xf1, fma(qa2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    qa3_3,
                                    xf3,
                                    fma(qa3_2, xf2, fma(qa3_1, xf1, fma(qa3_0, xf0, d3[t]))),
                                );
                                db0[t] = fma(
                                    qb0_3,
                                    xf3,
                                    fma(qb0_2, xf2, fma(qb0_1, xf1, fma(qb0_0, xf0, db0[t]))),
                                );
                                db1[t] = fma(
                                    qb1_3,
                                    xf3,
                                    fma(qb1_2, xf2, fma(qb1_1, xf1, fma(qb1_0, xf0, db1[t]))),
                                );
                                db2[t] = fma(
                                    qb2_3,
                                    xf3,
                                    fma(qb2_2, xf2, fma(qb2_1, xf1, fma(qb2_0, xf0, db2[t]))),
                                );
                                db3[t] = fma(
                                    qb3_3,
                                    xf3,
                                    fma(qb3_2, xf2, fma(qb3_1, xf1, fma(qb3_0, xf0, db3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 1.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, fma(sr0, db0[t] - bx, a0[t]));
                        a1[t] = fma(s1, d1[t] - bx, fma(sr1, db1[t] - bx, a1[t]));
                        a2[t] = fma(s2, d2[t] - bx, fma(sr2, db2[t] - bx, a2[t]));
                        a3[t] = fma(s3, d3[t] - bx, fma(sr3, db3[t] - bx, a3[t]));
                    }
                }
            } else if comptime!(fmt_id == 3u32) {
                // U_PROG45: 4-bit plane_a (4 vec4/blk) + 1-bit plane_b (1 vec4/blk), bias 15.5
                let v1 = plane_b[rq * bpr + b_idx];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                let m2 = v1.extract(2usize);
                let m3 = v1.extract(3usize);
                #[unroll]
                for chunk in 0..4usize {
                    let v4 = plane_a[(rq * bpr + b_idx) * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);
                    #[unroll]
                    for k4 in 0..2usize {
                        let sh4 = (k4 * 16usize) as u32;
                        let sh1 = (chunk * 8usize + k4 * 4usize) as u32;
                        let q0_0 = u32_to_f32_magic(
                            (((w0 >> sh4) & 15u32) << 1u32) | ((m0 >> sh1) & 1u32),
                        );
                        let q0_1 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q0_2 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q0_3 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q1_0 = u32_to_f32_magic(
                            (((w1 >> sh4) & 15u32) << 1u32) | ((m1 >> sh1) & 1u32),
                        );
                        let q1_1 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q1_2 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q1_3 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q2_0 = u32_to_f32_magic(
                            (((w2 >> sh4) & 15u32) << 1u32) | ((m2 >> sh1) & 1u32),
                        );
                        let q2_1 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q2_2 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q2_3 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q3_0 = u32_to_f32_magic(
                            (((w3 >> sh4) & 15u32) << 1u32) | ((m3 >> sh1) & 1u32),
                        );
                        let q3_1 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q3_2 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q3_3 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 3u32)) & 1u32),
                        );
                        let xb = b_idx * 8usize + chunk * 2usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    q0_3,
                                    xf3,
                                    fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    q1_3,
                                    xf3,
                                    fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    q2_3,
                                    xf3,
                                    fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    q3_3,
                                    xf3,
                                    fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 15.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else if comptime!(fmt_id == 4u32) {
                // U_PROG46: 4-bit plane_a (4 vec4/blk) + 2-bit plane_b (2 vec4/blk), bias 31.5
                #[unroll]
                for half in 0..2usize {
                    let vb2 = plane_b[(rq * bpr + b_idx) * 2usize + half];
                    let b2_0 = vb2.extract(0usize);
                    let b2_1 = vb2.extract(1usize);
                    let b2_2 = vb2.extract(2usize);
                    let b2_3 = vb2.extract(3usize);
                    #[unroll]
                    for c_sub in 0..2usize {
                        let chunk = half * 2usize + c_sub;
                        let v4 = plane_a[(rq * bpr + b_idx) * 4usize + chunk];
                        let w0 = v4.extract(0usize);
                        let w1 = v4.extract(1usize);
                        let w2 = v4.extract(2usize);
                        let w3 = v4.extract(3usize);
                        #[unroll]
                        for k4 in 0..2usize {
                            let sh4 = (k4 * 16usize) as u32;
                            let sh2 = (c_sub * 16usize + k4 * 8usize) as u32;
                            let q0_0 = u32_to_f32_magic(
                                (((w0 >> sh4) & 15u32) << 2u32) | ((b2_0 >> sh2) & 3u32),
                            );
                            let q0_1 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q0_2 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q0_3 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q1_0 = u32_to_f32_magic(
                                (((w1 >> sh4) & 15u32) << 2u32) | ((b2_1 >> sh2) & 3u32),
                            );
                            let q1_1 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q1_2 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q1_3 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q2_0 = u32_to_f32_magic(
                                (((w2 >> sh4) & 15u32) << 2u32) | ((b2_2 >> sh2) & 3u32),
                            );
                            let q2_1 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q2_2 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q2_3 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q3_0 = u32_to_f32_magic(
                                (((w3 >> sh4) & 15u32) << 2u32) | ((b2_3 >> sh2) & 3u32),
                            );
                            let q3_1 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q3_2 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q3_3 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 6u32)) & 3u32),
                            );
                            let xb = b_idx * 8usize + chunk * 2usize + k4;
                            #[unroll]
                            for t in 0..comptime!(max_b as usize) {
                                if t < bc {
                                    let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                    let xf0 = xv.extract(0usize);
                                    let xf1 = xv.extract(1usize);
                                    let xf2 = xv.extract(2usize);
                                    let xf3 = xv.extract(3usize);
                                    sx[t] += xf0 + xf1 + xf2 + xf3;
                                    d0[t] = fma(
                                        q0_3,
                                        xf3,
                                        fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                    );
                                    d1[t] = fma(
                                        q1_3,
                                        xf3,
                                        fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                    );
                                    d2[t] = fma(
                                        q2_3,
                                        xf3,
                                        fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                    );
                                    d3[t] = fma(
                                        q3_3,
                                        xf3,
                                        fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                    );
                                }
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 31.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else {
                // U8_H: signed int8 (8 vec4/blk), zero bias
                #[unroll]
                for kq in 0..8usize {
                    let vq = plane_a[(rq * bpr + b_idx) * 8usize + kq];
                    let w0 = vq.extract(0usize);
                    let w1 = vq.extract(1usize);
                    let w2 = vq.extract(2usize);
                    let w3 = vq.extract(3usize);
                    let q0_0 = f32::cast_from(i8_low_to_i32(w0));
                    let q0_1 = f32::cast_from(i8_low_to_i32(w0 >> 8u32));
                    let q0_2 = f32::cast_from(i8_low_to_i32(w0 >> 16u32));
                    let q0_3 = f32::cast_from(i8_low_to_i32(w0 >> 24u32));
                    let q1_0 = f32::cast_from(i8_low_to_i32(w1));
                    let q1_1 = f32::cast_from(i8_low_to_i32(w1 >> 8u32));
                    let q1_2 = f32::cast_from(i8_low_to_i32(w1 >> 16u32));
                    let q1_3 = f32::cast_from(i8_low_to_i32(w1 >> 24u32));
                    let q2_0 = f32::cast_from(i8_low_to_i32(w2));
                    let q2_1 = f32::cast_from(i8_low_to_i32(w2 >> 8u32));
                    let q2_2 = f32::cast_from(i8_low_to_i32(w2 >> 16u32));
                    let q2_3 = f32::cast_from(i8_low_to_i32(w2 >> 24u32));
                    let q3_0 = f32::cast_from(i8_low_to_i32(w3));
                    let q3_1 = f32::cast_from(i8_low_to_i32(w3 >> 8u32));
                    let q3_2 = f32::cast_from(i8_low_to_i32(w3 >> 16u32));
                    let q3_3 = f32::cast_from(i8_low_to_i32(w3 >> 24u32));
                    let xb = b_idx * 8usize + kq;
                    #[unroll]
                    for t in 0..comptime!(max_b as usize) {
                        if t < bc {
                            let xv = x_rot[(t_base + t) * vec4_cols + xb];
                            let xf0 = xv.extract(0usize);
                            let xf1 = xv.extract(1usize);
                            let xf2 = xv.extract(2usize);
                            let xf3 = xv.extract(3usize);
                            d0[t] = fma(
                                q0_3,
                                xf3,
                                fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                            );
                            d1[t] = fma(
                                q1_3,
                                xf3,
                                fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                            );
                            d2[t] = fma(
                                q2_3,
                                xf3,
                                fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                            );
                            d3[t] = fma(
                                q3_3,
                                xf3,
                                fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                            );
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        a0[t] = fma(s0, d0[t], a0[t]);
                        a1[t] = fma(s1, d1[t], a1[t]);
                        a2[t] = fma(s2, d2[t], a2[t]);
                        a3[t] = fma(s3, d3[t], a3[t]);
                    }
                }
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        let r0 = plane_sum(a0[t]);
        let r1 = plane_sum(a1[t]);
        let r2 = plane_sum(a2[t]);
        let r3 = plane_sum(a3[t]);
        if t < bc && UNIT_POS_PLANE == 0u32 && row0 < rows_u {
            let base = (t_base + t) * rows_u + row0;
            out[base] = r0;
            if row0 + 1usize < rows_u {
                out[base + 1usize] = r1;
            }
            if row0 + 2usize < rows_u {
                out[base + 2usize] = r2;
            }
            if row0 + 3usize < rows_u {
                out[base + 3usize] = r3;
            }
        }
    }
}
