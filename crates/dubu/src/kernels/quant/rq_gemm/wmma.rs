use super::super::*;
use super::{dequant_rq_half_f16, load_rq_tile_64x32_f16};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Register-to-tile `16x16x16` WMMA (`+8` padded `64x40` LDS tiles, zero SMEM LUTs) prefill GEMM
/// for all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_wmma_tile16_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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

    let t_in_pass = tid / 8usize;
    let k_v = tid % 8usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + k_v];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        load_rq_tile_64x32_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        load_rq_tile_64x32_f16(
            plane_a,
            plane_b,
            scales_a,
            scales_b,
            &mut sh_w,
            blk,
            r_base,
            rows_u,
            bpr,
            tid + 128usize,
            fmt_id,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();
}
/// 16-wave/CU (`21,504 B` LDS -> 2 WGs/CU, `CubeDim=256`) `K_tile = 64` WMMA (`64 x 64`)
/// prefill GEMM for all canonical `.dubu` UMA Row-Quad formats (`U2_I8`, `U2_I8_64`, `U3_SLICED`,
/// `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_wmma_tile64_k64_kernel(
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
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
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

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = r_loc * stride + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * stride + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx,
            half, w_sh_off, fmt_id,
        );
        sync_cube();

        let x_m0_base = (wm * 32usize) * stride;
        let x_m1_base = (wm * 32usize + 16usize) * stride;
        let w_n_base = (wn * 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m0_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m1_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();

    if wm == 1usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
}
/// 16-wave/CU (`30,208 B` LDS -> 2 WGs/CU, `CubeDim=256`) `64 x 128 x 64` WMMA
/// prefill GEMM for all canonical `.dubu` UMA Row-Quad formats (`U2_I8`, `U2_I8_64`, `U3_SLICED`,
/// `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_wmma_64x128_k64_kernel(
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
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;
    let r_loc0 = tid / 4usize;
    let r_loc1 = r_loc0 + 64usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;

    let gr0 = r_base + r_loc0;
    let v0 = gr0 < rows_u;
    let rq0 = gr0 / 4usize;
    let r_in_q0 = gr0 & 3usize;
    let w_sh0 = r_loc0 * stride + w_k * 16usize;

    let gr1 = r_base + r_loc1;
    let v1 = gr1 < rows_u;
    let rq1 = gr1 / 4usize;
    let r_in_q1 = gr1 & 3usize;
    let w_sh1 = r_loc1 * stride + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * stride + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, v0, rq0, r_in_q0, bpr, blk_idx, half,
            w_sh0, fmt_id,
        );
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, v1, rq1, r_in_q1, bpr, blk_idx, half,
            w_sh1, fmt_id,
        );
        sync_cube();

        let x_m0 = (wm * 32usize) * stride;
        let x_m1 = (wm * 32usize + 16usize) * stride;
        let w_n0 = (wn * 32usize) * stride;
        let w_n1 = (wn * 32usize + 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(w_n0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(w_n1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c00,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c01,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c10,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c11,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();
    if wm == 1usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c00,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c01,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c10,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c11,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
}
/// High-occupancy `32x32x64` WMMA (`12,800 B` LDS -> 4 WGs/CU) for small-row/small-grid
/// `.dubu` UMA Row-Quad GEMMs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_wmma_tile32_k64_kernel(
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
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let t_base = (swz / n_tiles) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(32usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(32usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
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

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = r_loc * stride + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 8usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * stride + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx,
            half, w_sh_off, fmt_id,
        );
        sync_cube();

        let x_m_base = (wm * 16usize) * stride;
        let w_n_base = (wn * 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m_base + k_off, comptime!(32usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(32usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 16usize;
    let wr0 = r_base + wn * 16usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}
/// Zero-bank-conflict `128x128x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// WMMA prefill GEMM for canonical UMA Row-Quad formats: ALL 256 threads active, direct `&[u32]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_wmma_128x128_k32_kernel(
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
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let t_base = (swz / n_tiles) * 128usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = r_loc * stride + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + x_r0;
            let gt = t_base + m;
            let tx_off = m * stride + x_kv * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + x_kv];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        dequant_rq_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half,
            w_sh_off, fmt_id,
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

    let b_warp = t_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
    crate::kernels::gemm::store_wmma_tile_f32(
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
