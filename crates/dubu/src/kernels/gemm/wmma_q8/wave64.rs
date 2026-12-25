use super::super::*;
use super::{load_wmma_128x128_bk32_tile, wmma_run_wave32, wmma_run_wave64};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Coalesced Split-K 64x128x32 Wave32/Wave64 WMMA/CMMA `Q8_0` SoA GEMM (`bf16`/`f16` inputs, `f32` accumulators).
/// Uses 23 KiB LDS (`STRIDE_K = 40`) for 2 WGs/CU occupancy, coprime WG K-stagger, and 16B coalesced global loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_64x128_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    if PLANE_DIM == 32u32 {
        wmma_run_wave32(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    } else {
        wmma_run_wave64(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    }
}
/// Dedicated Wave64 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave32 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_64x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    wmma_run_wave64(
        qs,
        scales,
        x,
        &mut sh_x,
        &mut sh_w,
        &mut sh_out,
        out,
        tid,
        p,
        lane,
        b_base,
        r_base,
        out_base,
        batch_u,
        rows_u,
        vec4_cols,
        vec4_w_stride,
        spr_f16,
        t_start,
        t_end,
        x_scale,
        inv_x_scale,
    );
}
/// Dedicated Wave64 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_128x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(comptime!(128usize * stride));
    let mut sh_w = Shared::<[F]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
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
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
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
    let mut a2 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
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

    for blk in t_start..t_end {
        load_wmma_128x128_bk32_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
            stride,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(
                    (wm * 64usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(
                    (wm * 64usize + 16usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(
                    (wm * 64usize + 32usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(
                    (wm * 64usize + 48usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );

            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 64usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::execute(&a2, &b_mat, &c20, &c20);
            cmma::execute(&a3, &b_mat, &c30, &c30);

            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 64usize + 16usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::execute(&a2, &b_mat, &c21, &c21);
            cmma::execute(&a3, &b_mat, &c31, &c31);

            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 64usize + 32usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::execute(&a2, &b_mat, &c22, &c22);
            cmma::execute(&a3, &b_mat, &c32, &c32);

            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 64usize + 48usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
            cmma::execute(&a2, &b_mat, &c23, &c23);
            cmma::execute(&a3, &b_mat, &c33, &c33);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 64usize;
    let r_warp = r_base + wn * 64usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c20,
        p,
        lane,
        b_warp + 32usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c21,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c22,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c23,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c30,
        p,
        lane,
        b_warp + 48usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c31,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c32,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c33,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}
