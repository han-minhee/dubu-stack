use super::super::*;
use super::{load_wmma_64x128_bk64_tile, load_wmma_128x128_bk32_tile, wmma_run_wave32};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Dedicated Wave32 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave64 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_64x128_w32_kernel<F: Float>(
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
}
/// Dedicated Wave32 64x128x64 WMMA/CMMA `Q8_0` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU, halved `sync_cube()` and scale loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_64x128_bk64_w32_kernel<F: Float>(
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
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(comptime!(64usize * stride));
    let mut sh_w = Shared::<[F]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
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

    for blk in t_start..t_end {
        load_wmma_64x128_bk64_tile(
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
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * stride + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(
                    (wm * 32usize + 16usize) * stride + k_off,
                    comptime!(64usize * stride),
                ),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 32usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (wn * 32usize + 16usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32_half(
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
    store_wmma_tile_f32_half(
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
    store_wmma_tile_f32_half(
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
    store_wmma_tile_f32_half(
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
}
/// Dedicated Wave32 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_128x128_w32_kernel<F: Float>(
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
                    (wm * 32usize) * stride + k_off,
                    comptime!(128usize * stride),
                ),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(
                    (wm * 32usize + 16usize) * stride + k_off,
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
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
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
}
