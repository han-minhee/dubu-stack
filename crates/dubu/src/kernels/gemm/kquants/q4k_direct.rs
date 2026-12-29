use super::super::*;
use super::{
    decode_q4k_direct_scales_gemm, store_wmma_64x128_tiles_half, wmma_64x128_load_x_bk64,
    wmma_64x128_step_bk64_w32, wmma_128x128_load_x_bk32,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Wave32 `128x128` WMMA GEMM reading raw GGML `Q4_K` (`144 B = 9 x vec4<u32>`) directly.
/// Single pass over all 128 rows (`w_r0 = tid / 2`, `half = tid % 2`), zero register arrays,
/// `26 KiB` LDS -> 2 WGs/CU on `gfx1151`. Reuses loaded `qv` across lo and hi 32-col halves.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_direct_wmma_128x128_w32_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let chunk_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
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
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let rb = gr * row_stride_v4;
    let sh_row = w_r0 * stride + half * 16usize;

    for chunk_idx in 0..chunk_tiles {
        let sb = chunk_idx / 4usize;
        let chunk = chunk_idx % 4usize;
        let sb_off = rb + sb * 9usize;

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize,
            b_base,
            batch_u,
            vec4_cols,
            stride,
        );
        let hdr = if valid {
            raw_v4[sb_off]
        } else {
            Vector::new(0u32)
        };
        let qv = if valid {
            raw_v4[sb_off + 1usize + chunk * 2usize + half]
        } else {
            Vector::new(0u32)
        };
        let d = unpack_f16_lo(hdr.extract(0usize));
        let dmin = unpack_f16_hi(hdr.extract(0usize));
        let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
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
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d0, -min0));
            }
        }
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

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize + 1usize,
            b_base,
            batch_u,
            vec4_cols,
            stride,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize + 4usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d1, -min1));
            }
        }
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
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
        0usize,
        1.0f32,
    );
}
/// Wave32 `64x128x64` WMMA GEMM reading raw GGML `Q4_K` (`144 B/sb`) directly.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_direct_wmma_64x128_bk64_w32_kernel(
    raw_u32: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let row_stride_u32 = (cols_u / 256usize) * 36usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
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
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sb = blk / 4usize;
        let chunk = blk % 4usize;
        let sb_off = sb * 36usize;
        let q_off = sb_off + 4usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let rb = gr * row_stride_u32;
            let hdr0 = if valid { raw_u32[rb + sb_off] } else { 0u32 };
            let sw0 = if valid {
                raw_u32[rb + sb_off + 1usize]
            } else {
                0u32
            };
            let sw1 = if valid {
                raw_u32[rb + sb_off + 2usize]
            } else {
                0u32
            };
            let sw2 = if valid {
                raw_u32[rb + sb_off + 3usize]
            } else {
                0u32
            };
            let qw = if valid { raw_u32[rb + q_off] } else { 0u32 };
            let d = unpack_f16_lo(hdr0);
            let dmin = unpack_f16_hi(hdr0);
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(sw0, sw1, sw2, chunk);
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);
            let sh_row = lr * 72usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(b & 0x0Fu32) * d0 - min0);
                sh_w[sh_row + 32usize + byte_i] =
                    f16::cast_from(f32::cast_from(b >> 4u32) * d1 - min1);
            }
        }
        sync_cube();
        wmma_64x128_step_bk64_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    store_wmma_64x128_tiles_half(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
    );
}
/// Fused Wave32 `128x64` WMMA `Q4KDirect` Gate + Up + SwiGLU (`1` pass `vec4<u32>`, `26 KiB` LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_direct_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_raw: &[Vector<u32, Const<4>>],
    u_raw: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let chunk_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let g00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let valid = gr < rows_u;
    let rb = gr * row_stride_v4;
    let sh_row = w_r0 * stride + half * 16usize;

    let x_m0 = (wm * 32usize) * stride;
    let x_m1 = (wm * 32usize + 16usize) * stride;
    let wg0 = (wn * 32usize) * stride;
    let wg1 = (wn * 32usize + 16usize) * stride;
    let wu0 = (64usize + wn * 32usize) * stride;
    let wu1 = (64usize + wn * 32usize + 16usize) * stride;

    for chunk_idx in 0..chunk_tiles {
        let sb = chunk_idx / 4usize;
        let chunk = chunk_idx % 4usize;
        let sb_off = rb + sb * 9usize;
        let q_off = sb_off + 1usize + chunk * 2usize + half;

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize,
            b_base,
            batch_u,
            vec4_cols,
            stride,
        );
        let hdr = if valid {
            if is_up { u_raw[sb_off] } else { g_raw[sb_off] }
        } else {
            Vector::new(0u32)
        };
        let qv = if valid {
            if is_up { u_raw[q_off] } else { g_raw[q_off] }
        } else {
            Vector::new(0u32)
        };
        let d = unpack_f16_lo(hdr.extract(0usize));
        let dmin = unpack_f16_hi(hdr.extract(0usize));
        let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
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
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d0, -min0));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize + 1usize,
            b_base,
            batch_u,
            vec4_cols,
            stride,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize + 4usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d1, -min1));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    let bw = b_base + wm * 32usize;
    let rw = r_base + wn * 32usize;
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g00,
        &u00,
        p,
        lane,
        bw,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g01,
        &u01,
        p,
        lane,
        bw,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g10,
        &u10,
        p,
        lane,
        bw + 16usize,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g11,
        &u11,
        p,
        lane,
        bw + 16usize,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::kernels::hiprtc::try_gemm_q4k_direct(dev, raw_u32, x, out, batch, rows, cols)
    {
        return;
    }
    if super::super::cmma_xmx::try_gemm_q4k_direct_xmx(dev, raw_u32, x, out, batch, rows, cols) {
        return;
    }
    if (9..=48).contains(&batch)
        && crate::kernels::cuda::try_gemm_q4k_direct_wmma_64x64_cuda(
            dev, raw_u32, x, out, batch, rows, cols,
        )
    {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        if batch >= 128 && raw_u32.len.is_multiple_of(4) {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
            unsafe {
                gemm_q4k_direct_wmma_128x128_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    raw_u32.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    dev.wmma_f16_stride(32),
                );
            }
            dev.record_launch();
            return;
        }
        if batch >= 9 {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
            unsafe {
                gemm_q4k_direct_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    raw_u32.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
            dev.record_launch();
            return;
        }
    }
    crate::kernels::gemv::gemv_q4k_direct(dev, raw_u32, x, out, rows, cols, batch.min(8));
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_direct_gate_up_swiglu_wmma(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::kernels::hiprtc::try_gemm_q4k_direct_gate_up_swiglu(
            dev, g_raw, u_raw, x, out, batch, rows, cols,
        )
    {
        return true;
    }
    if super::super::cmma_xmx::try_gemm_q4k_direct_gate_up_swiglu_xmx(
        dev, g_raw, u_raw, x, out, batch, rows, cols,
    ) {
        return true;
    }
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(256)
        || !g_raw.len.is_multiple_of(4)
        || !u_raw.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q4k_direct_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            g_raw.as_vec4_arg(),
            u_raw.as_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            dev.wmma_f16_stride(32),
        );
    }
    dev.record_launch();
    true
}
