use super::super::cmma8_metal::*;
use super::super::tile_helpers::*;
use super::super::*;
use super::{
    gemm_plane_grid, load_q6k_direct_sub16_to_sh, store_wmma_64x128_tiles_half,
    wmma_64x128_load_x_bk64, wmma_64x128_step_bk64_w32, wmma_128x128_load_x_bk32,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Wave32 `64x128x64` WMMA `Q6_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_wmma_64x128_bk64_w32_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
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
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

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

    let kc = tid % 8usize;
    let w_r0 = tid / 8usize;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = (s_off % 2usize) != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 4usize + s_off;
        let sc_idx = s_idx / 2usize;
        let ql_idx = s_idx * 2usize + wi;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * sc_stride + sc_idx]
            } else {
                0u32
            };
            let d = if valid {
                select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w))
            } else {
                0.0f32
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + ql_idx]
            } else {
                0u32
            };
            let sh_row = lr * 72usize + kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q_u6 = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * d);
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
/// Wave32 `128x128` WMMA `Q6_K` SoA GEMM (`bk = 32`, `26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_wmma_128x128_w32_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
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
    let k_tiles = cols_u / 32usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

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

    let kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = s_off != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, stride);
        let s_idx = blk * 2usize + s_off;
        let ql_idx = s_idx * 2usize + wi;

        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * sc_stride + blk]
            } else {
                0u32
            };
            let d = if valid {
                select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w))
            } else {
                0.0f32
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + ql_idx]
            } else {
                0u32
            };
            let sh_row = lr * stride + kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q_u6 = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * d);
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
/// Fused Wave32 `128x64` WMMA `Q6_K` SoA Gate + Up + SwiGLU (`26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_ql: &[u32],
    g_qh: &[u32],
    g_scales: &[u32],
    u_ql: &[u32],
    u_qh: &[u32],
    u_scales: &[u32],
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
    let k_tiles = cols_u / 32usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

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

    let kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = s_off != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    let x_m0 = (wm * 32usize) * stride;
    let x_m1 = (wm * 32usize + 16usize) * stride;
    let wg0 = (wn * 32usize) * stride;
    let wg1 = (wn * 32usize + 16usize) * stride;
    let wu0 = (64usize + wn * 32usize) * stride;
    let wu1 = (64usize + wn * 32usize + 16usize) * stride;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, stride);
        let s_idx = blk * 2usize + s_off;
        let ql_idx = s_idx * 2usize + wi;

        // Pass 0: gate rows (0..64)
        let g_sc_w = if valid {
            g_scales[gr * sc_stride + blk]
        } else {
            0u32
        };
        let g_d = if valid {
            select(hi_sc, unpack_f16_hi(g_sc_w), unpack_f16_lo(g_sc_w))
        } else {
            0.0f32
        };
        let g_qh_w = if valid {
            g_qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let g_ql_w = if valid {
            g_ql[gr * ql_stride + ql_idx]
        } else {
            0u32
        };
        let g_sh_row = w_r0 * stride + kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q_u6 = ((g_ql_w >> l_sh) & 0x0Fu32) | (((g_qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[g_sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * g_d);
        }

        // Pass 1: up rows (64..128)
        let u_sc_w = if valid {
            u_scales[gr * sc_stride + blk]
        } else {
            0u32
        };
        let u_d = if valid {
            select(hi_sc, unpack_f16_hi(u_sc_w), unpack_f16_lo(u_sc_w))
        } else {
            0.0f32
        };
        let u_qh_w = if valid {
            u_qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let u_ql_w = if valid {
            u_ql[gr * ql_stride + ql_idx]
        } else {
            0u32
        };
        let u_sh_row = (64usize + w_r0) * stride + kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q_u6 = ((u_ql_w >> l_sh) & 0x0Fu32) | (((u_qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[u_sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * u_d);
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
pub fn gemm_q6k_gate_up_swiglu_wmma(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_scales: &GpuBuffer,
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
        && crate::kernels::hiprtc::try_gemm_q6k_soa_gate_up_swiglu(
            dev, g_ql, g_qh, g_scales, u_ql, u_qh, u_scales, x, out, batch, rows, cols,
        )
    {
        return true;
    }
    if super::super::cmma_xmx::try_gemm_q6k_gate_up_swiglu_xmx(
        dev, g_ql, g_qh, g_scales, u_ql, u_qh, u_scales, x, out, batch, rows, cols,
    ) {
        return true;
    }
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(256)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q6k_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            g_ql.as_arg(),
            g_qh.as_arg(),
            g_scales.as_arg(),
            u_ql.as_arg(),
            u_qh.as_arg(),
            u_scales.as_arg(),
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
/// Wave32 `128x128` WMMA GEMM reading compact raw GGML `Q6_K` (`210 B/sb`, `cols % 512 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_direct_wmma_128x128_w32_kernel(
    raw_u32: &[u32],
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
    let k_tiles = cols_u / 32usize;
    let row_bytes = (cols_u / 256usize) * 210usize;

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
    let half_k = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let rb = gr * row_bytes;
    let sh_row = w_r0 * stride + half_k * 16usize;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, stride);
        let sub = (blk % 8usize) * 2usize + half_k;
        let sb = blk / 8usize;
        load_q6k_direct_sub16_to_sh(raw_u32, rb, sb, sub, valid, &mut sh_w, sh_row);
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
#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(512)
        && x.len.is_multiple_of(4)
        && batch >= 16
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
        unsafe {
            gemm_q6k_direct_wmma_128x128_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                raw_u32.as_arg(),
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
    let mut b_off = 0usize;
    while b_off < batch {
        let chunk = (batch - b_off).min(8);
        let x_slice = if b_off == 0 && chunk == batch {
            x.clone()
        } else {
            x.slice_elems(b_off * cols, chunk * cols)
        };
        let out_slice = if b_off == 0 && chunk == batch {
            out.clone()
        } else {
            out.slice_elems(b_off * rows, chunk * rows)
        };
        crate::kernels::gemv::gemv_q6k_direct(
            dev, raw_u32, &x_slice, &out_slice, rows, cols, chunk,
        );
        b_off += chunk;
    }
}
/// Fused Wave32 `128x64` WMMA `Q6KDirect` Gate + Up + SwiGLU (`26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_direct_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_raw: &[u32],
    u_raw: &[u32],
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
    let k_tiles = cols_u / 32usize;
    let row_bytes = (cols_u / 256usize) * 210usize;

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
    let half_k = tid % 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let valid = gr < rows_u;
    let rb = gr * row_bytes;
    let sh_row = w_r0 * stride + half_k * 16usize;

    let x_m0 = (wm * 32usize) * stride;
    let x_m1 = (wm * 32usize + 16usize) * stride;
    let wg0 = (wn * 32usize) * stride;
    let wg1 = (wn * 32usize + 16usize) * stride;
    let wu0 = (64usize + wn * 32usize) * stride;
    let wu1 = (64usize + wn * 32usize + 16usize) * stride;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, stride);
        let sub = (blk % 8usize) * 2usize + half_k;
        let sb = blk / 8usize;
        if is_up {
            load_q6k_direct_sub16_to_sh(u_raw, rb, sb, sub, valid, &mut sh_w, sh_row);
        } else {
            load_q6k_direct_sub16_to_sh(g_raw, rb, sb, sub, valid, &mut sh_w, sh_row);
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
pub fn gemm_q6k_direct_gate_up_swiglu_wmma(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(512)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q6k_direct_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            g_raw.as_arg(),
            u_raw.as_arg(),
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
/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q6_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let b_base = (CUBE_POS_Z as usize) * 4usize;
    let blocks_per_row = cols_u / 256usize;
    let n_sub = blocks_per_row * 16usize;
    let x_v4_stride = cols_u / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let qh_base = row * n_sub;
        let sc_base = row * blocks_per_row * if compact { 5usize } else { 8usize };
        let ql_base = row * (n_sub * 2usize);
        let x0_base = b_base * x_v4_stride;
        let x1_base = select(b_rem > 1usize, x0_base + x_v4_stride, x0_base);
        let x2_base = select(b_rem > 2usize, x0_base + 2usize * x_v4_stride, x0_base);
        let x3_base = select(b_rem > 3usize, x0_base + 3usize * x_v4_stride, x0_base);

        let mut s_idx = lane;
        while s_idx < n_sub {
            let d = if compact {
                crate::kernels::q4k_scales::unpack_q6k_compact_sub(
                    scales,
                    sc_base + (s_idx >> 4usize) * 5usize,
                    s_idx & 15usize,
                )
            } else {
                let sc_w = scales[sc_base + s_idx / 2usize];
                select(
                    (s_idx % 2usize) == 0usize,
                    unpack_f16_lo(sc_w),
                    unpack_f16_hi(sc_w),
                )
            };
            let qh_w = qh[qh_base + s_idx];
            let xv_base = s_idx * 4usize;

            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s_idx * 2usize + wi];
                let xv0_0 = x[x0_base + xv_base + wi * 2usize];
                let xv0_1 = x[x0_base + xv_base + wi * 2usize + 1usize];
                let xv1_0 = x[x1_base + xv_base + wi * 2usize];
                let xv1_1 = x[x1_base + xv_base + wi * 2usize + 1usize];
                let xv2_0 = x[x2_base + xv_base + wi * 2usize];
                let xv2_1 = x[x2_base + xv_base + wi * 2usize + 1usize];
                let xv3_0 = x[x3_base + xv_base + wi * 2usize];
                let xv3_1 = x[x3_base + xv_base + wi * 2usize + 1usize];

                #[unroll]
                for ni in 0..4usize {
                    let e = wi * 8usize + ni;
                    let q_u6 = ((qw >> ((ni * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
                    acc0 = fma(w, xv0_0.extract(ni), acc0);
                    acc1 = fma(w, xv1_0.extract(ni), acc1);
                    acc2 = fma(w, xv2_0.extract(ni), acc2);
                    acc3 = fma(w, xv3_0.extract(ni), acc3);
                }
                #[unroll]
                for ni in 0..4usize {
                    let e = wi * 8usize + ni + 4usize;
                    let q_u6 = ((qw >> (((ni + 4usize) * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
                    acc0 = fma(w, xv0_1.extract(ni), acc0);
                    acc1 = fma(w, xv1_1.extract(ni), acc1);
                    acc2 = fma(w, xv2_1.extract(ni), acc2);
                    acc3 = fma(w, xv3_1.extract(ni), acc3);
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let o0 = b_base * rows_u + row;
        out[o0] = s0;
        if b_rem > 1usize {
            out[o0 + rows_u] = s1;
        }
        if b_rem > 2usize {
            out[o0 + 2usize * rows_u] = s2;
        }
        if b_rem > 3usize {
            out[o0 + 3usize * rows_u] = s3;
        }
    }
}
/// High-throughput `64x64x32` `vec4`-shared `f32` `Q6_K` SoA GEMM (`CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_64x64_q6k_f32_vec4_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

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

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let sub_off = kc / 2usize;
    let wi = kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;

    for blk in 0..k_tiles {
        if tid < 64usize {
            let sc0 = if v0 {
                scales[gm0 * k_tiles + blk]
            } else {
                0u32
            };
            let sc1 = if v1 {
                scales[gm1 * k_tiles + blk]
            } else {
                0u32
            };
            let sc2 = if v2 {
                scales[gm2 * k_tiles + blk]
            } else {
                0u32
            };
            let sc3 = if v3 {
                scales[gm3 * k_tiles + blk]
            } else {
                0u32
            };
            let d_vec = if sub_off == 0usize {
                pack_f32_vec4(
                    if v0 { unpack_f16_lo(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_lo(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_lo(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_lo(sc3) } else { 0.0f32 },
                )
            } else {
                pack_f32_vec4(
                    if v0 { unpack_f16_hi(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_hi(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_hi(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_hi(sc3) } else { 0.0f32 },
                )
            };

            let s_idx = blk * 2usize + sub_off;
            let qh0 = if v0 { qh[gm0 * n_sub + s_idx] } else { 0u32 };
            let qh1 = if v1 { qh[gm1 * n_sub + s_idx] } else { 0u32 };
            let qh2 = if v2 { qh[gm2 * n_sub + s_idx] } else { 0u32 };
            let qh3 = if v3 { qh[gm3 * n_sub + s_idx] } else { 0u32 };

            let ql_idx = s_idx * 2usize + wi;
            let ql0 = if v0 {
                ql[gm0 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql1 = if v1 {
                ql[gm1 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql2 = if v2 {
                ql[gm2 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql3 = if v3 {
                ql[gm3 * ql_stride + ql_idx]
            } else {
                0u32
            };

            let k_base = kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q0 = ((ql0 >> l_sh) & 0x0Fu32) | (((qh0 >> h_sh) & 0x03u32) << 4u32);
                let q1 = ((ql1 >> l_sh) & 0x0Fu32) | (((qh1 >> h_sh) & 0x03u32) << 4u32);
                let q2 = ((ql2 >> l_sh) & 0x0Fu32) | (((qh2 >> h_sh) & 0x03u32) << 4u32);
                let q3 = ((ql3 >> l_sh) & 0x0Fu32) | (((qh3 >> h_sh) & 0x03u32) << 4u32);
                let wv = pack_f32_vec4(
                    u6_to_f32_signed_magic(q0),
                    u6_to_f32_signed_magic(q1),
                    u6_to_f32_signed_magic(q2),
                    u6_to_f32_signed_magic(q3),
                );
                buf_w[(k_base + w_i) * 16usize + mg] = wv * d_vec;
            }
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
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
        while k < BLK64_K {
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
        m_base + th_r * 4usize,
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
#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_soa(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    assert!(
        x.len.is_multiple_of(4) && cols >= 256,
        "gemm_q6k_soa requires vec4-aligned x and cols >= 256"
    );
    let compact = crate::kernels::q4k_scales::q6k_soa_is_compact(scales.len, rows, cols);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if !compact
        && batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::kernels::hiprtc::try_gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, rows, cols)
    {
        return;
    }
    if !compact
        && super::super::cmma_xmx::try_gemm_q6k_soa_xmx(
            dev, ql, qh, scales, x, out, batch, rows, cols,
        )
    {
        return;
    }
    if !compact
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        static Q6K_WMMA128_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q6k_wmma128_on =
            crate::kernels::env::cached_env_bool(&Q6K_WMMA128_ON, "DUBU_Q6K_WMMA128", true);
        if q6k_wmma128_on && batch >= 128 {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
            unsafe {
                gemm_q6k_wmma_128x128_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    ql.as_arg(),
                    qh.as_arg(),
                    scales.as_arg(),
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
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q6k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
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
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let tile_mode = {
            static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
            *MODE.get_or_init(|| match std::env::var("DUBU_METAL_CMMA_TILE").as_deref() {
                Ok("64x64") => 1,
                Ok("64x32") => 2,
                Ok("4sg") => 0,
                Ok("4sg_bk64") => 3,
                _ => 3,
            })
        };
        if tile_mode == 3 || compact {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q6k_cmma8_64x32_4sg_bk64_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    ql.as_arg(),
                    qh.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    compact,
                );
            }
        } else if tile_mode == 0 {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q6k_cmma8_64x32_4sg_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    ql.as_arg(),
                    qh.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    compact,
                );
            }
        } else if (tile_mode == 2 && batch <= 128) || (tile_mode != 2 && batch <= 32) {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q6k_cmma8_64x32_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    ql.as_arg(),
                    qh.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
            unsafe {
                gemm_q6k_cmma8_64x64_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    ql.as_arg(),
                    qh.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if !compact && batch >= 8 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64(batch, rows);
        unsafe {
            gemm_64x64_q6k_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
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
    let (cube_dim, cubes_x, cubes_y) = gemm_plane_grid(dev, rows);
    let cubes_z = (batch as u32).div_ceil(4).max(1);
    unsafe {
        gemm_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
}
