use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Batched BF16 packed GEMM/GEMV (`weights [rows, cols/2] u32`), tiling `4` batch tokens per Z cube.
#[cube(launch_unchecked)]
pub(super) fn gemm_bf16_tile4_kernel(
    w: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let half_cols = cols_u / 2usize;
    let rows_u = rows as usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let batch_u = batch as usize;
    let active_t = (batch_u - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc2 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc3 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * half_cols;
        let r1_off = (row0 + 1usize).min(rows_u - 1usize) * half_cols;
        let r2_off = (row0 + 2usize).min(rows_u - 1usize) * half_cols;
        let r3_off = (row0 + 3usize).min(rows_u - 1usize) * half_cols;

        let mut p = lane;
        while p < half_cols {
            let w0 = w[r0_off + p];
            let w1 = w[r1_off + p];
            let w2 = w[r2_off + p];
            let w3 = w[r3_off + p];
            let f0_lo = unpack_bf16_lo(w0);
            let f0_hi = unpack_bf16_hi(w0);
            let f1_lo = unpack_bf16_lo(w1);
            let f1_hi = unpack_bf16_hi(w1);
            let f2_lo = unpack_bf16_lo(w2);
            let f2_hi = unpack_bf16_hi(w2);
            let f3_lo = unpack_bf16_lo(w3);
            let f3_hi = unpack_bf16_hi(w3);
            let k0 = p * 2usize;

            for bt in 0..active_t {
                let xb = (t0 + bt) * cols_u + k0;
                let xv0 = x[xb];
                let xv1 = x[xb + 1usize];
                acc0[bt] = acc0[bt] + f0_lo * xv0 + f0_hi * xv1;
                acc1[bt] = acc1[bt] + f1_lo * xv0 + f1_hi * xv1;
                acc2[bt] = acc2[bt] + f2_lo * xv0 + f2_hi * xv1;
                acc3[bt] = acc3[bt] + f3_lo * xv0 + f3_hi * xv1;
            }
            p += stride;
        }
    }

    for bt in 0..active_t {
        let s0 = plane_sum(acc0[bt]);
        let s1 = plane_sum(acc1[bt]);
        let s2 = plane_sum(acc2[bt]);
        let s3 = plane_sum(acc3[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = s0;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = s1;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = s2;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = s3;
            }
        }
    }
}

/// Spill-free single-token **BF16** GEMV (`batch == 1`) with 4 rows/wave and `128-bit` vec4 loads.
#[cube(launch_unchecked)]
pub(super) fn gemv_bf16_row4_vec4_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let o2 = r2 * bpr;
        let o3 = r3 * bpr;

        let mut blk = lane;
        while blk < bpr {
            let xv0 = x[blk * 2usize];
            let xv1 = x[blk * 2usize + 1usize];
            let xf0 = xv0.extract(0usize);
            let xf1 = xv0.extract(1usize);
            let xf2 = xv0.extract(2usize);
            let xf3 = xv0.extract(3usize);
            let xf4 = xv1.extract(0usize);
            let xf5 = xv1.extract(1usize);
            let xf6 = xv1.extract(2usize);
            let xf7 = xv1.extract(3usize);

            let wv0 = w[o0 + blk];
            let w00 = wv0.extract(0usize);
            let w01 = wv0.extract(1usize);
            let w02 = wv0.extract(2usize);
            let w03 = wv0.extract(3usize);
            acc0 += unpack_bf16_lo(w00) * xf0
                + unpack_bf16_hi(w00) * xf1
                + unpack_bf16_lo(w01) * xf2
                + unpack_bf16_hi(w01) * xf3
                + unpack_bf16_lo(w02) * xf4
                + unpack_bf16_hi(w02) * xf5
                + unpack_bf16_lo(w03) * xf6
                + unpack_bf16_hi(w03) * xf7;

            let wv1 = w[o1 + blk];
            let w10 = wv1.extract(0usize);
            let w11 = wv1.extract(1usize);
            let w12 = wv1.extract(2usize);
            let w13 = wv1.extract(3usize);
            acc1 += unpack_bf16_lo(w10) * xf0
                + unpack_bf16_hi(w10) * xf1
                + unpack_bf16_lo(w11) * xf2
                + unpack_bf16_hi(w11) * xf3
                + unpack_bf16_lo(w12) * xf4
                + unpack_bf16_hi(w12) * xf5
                + unpack_bf16_lo(w13) * xf6
                + unpack_bf16_hi(w13) * xf7;

            let wv2 = w[o2 + blk];
            let w20 = wv2.extract(0usize);
            let w21 = wv2.extract(1usize);
            let w22 = wv2.extract(2usize);
            let w23 = wv2.extract(3usize);
            acc2 += unpack_bf16_lo(w20) * xf0
                + unpack_bf16_hi(w20) * xf1
                + unpack_bf16_lo(w21) * xf2
                + unpack_bf16_hi(w21) * xf3
                + unpack_bf16_lo(w22) * xf4
                + unpack_bf16_hi(w22) * xf5
                + unpack_bf16_lo(w23) * xf6
                + unpack_bf16_hi(w23) * xf7;

            let wv3 = w[o3 + blk];
            let w30 = wv3.extract(0usize);
            let w31 = wv3.extract(1usize);
            let w32 = wv3.extract(2usize);
            let w33 = wv3.extract(3usize);
            acc3 += unpack_bf16_lo(w30) * xf0
                + unpack_bf16_hi(w30) * xf1
                + unpack_bf16_lo(w31) * xf2
                + unpack_bf16_hi(w31) * xf3
                + unpack_bf16_lo(w32) * xf4
                + unpack_bf16_hi(w32) * xf5
                + unpack_bf16_lo(w33) * xf6
                + unpack_bf16_hi(w33) * xf7;

            blk += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// Hardware WMMA (`16x16x16` `f16 -> f32`) **BF16** GEMM (`64` tokens x `64` rows per WG).
#[cube(launch_unchecked)]
pub(super) fn gemm_bf16_wmma_tile16_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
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
    let w_vec4_stride = cols_u / 8usize;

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
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let row_vec4_base = if row_valid {
        gr * w_vec4_stride
    } else {
        0usize
    };
    let w_sh_off = r_loc * 40usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + blk * 8usize + k_v];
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

        if row_valid {
            #[unroll]
            for hv in 0..2usize {
                let wv = w[row_vec4_base + blk * 4usize + half * 2usize + hv];
                let sh_b = w_sh_off + hv * 8usize;
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[sh_b + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[sh_b + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            }
        } else {
            let z = f16::new(0.0);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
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
}

/// High-occupancy `32x32x64` WMMA (`12.8 KB` LDS -> 4 WGs/CU) for **BF16** small-row/small-grid GEMMs
/// (e.g. MSA Indexer `ik_proj`/`iq_proj`).
#[cube(launch_unchecked)]
pub(super) fn gemm_bf16_wmma_tile32_k64_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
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
    let w_vec4_stride = cols_u / 8usize;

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
    let w_sub = tid % 4usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let row_vec4_base = if row_valid {
        gr * w_vec4_stride
    } else {
        0usize
    };
    let w_sh_off = r_loc * stride + w_sub * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 8usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * stride + k_v * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + x_vec_base];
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

        if row_valid {
            let w_k_base = row_vec4_base + blk_base * 4usize + w_sub * 2usize;
            #[unroll]
            for hv in 0..2usize {
                let wv = w[w_k_base + hv];
                let sh_b = w_sh_off + hv * 8usize;
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[sh_b + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[sh_b + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            }
        } else {
            let z = f16::new(0.0);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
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

/// High-occupancy `16x16x128` Split-K4 WMMA (`12,544 B` LDS -> 5 WGs/CU) for **BF16** small-row/small-grid GEMMs
/// (e.g. MSA Indexer `ik_proj`/`iq_proj` across small grids).
#[cube(launch_unchecked)]
pub(super) fn gemm_bf16_wmma_tile16_k128_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 16usize;
    let t_base = (CUBE_POS_Y as usize) * 16usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let w_vec4_stride = cols_u / 8usize;
    let n_k128 = cols_u / 128usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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

    let x_row_in = tid / 32usize;
    let x_kv = tid % 32usize;
    let w_row_in = tid / 16usize;
    let w_kv = tid % 16usize;

    for k128 in 0..n_k128 {
        let x_vec_base = k128 * 32usize + x_kv;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 4usize + x_row_in;
            let gt = t_base + t_loc;
            let tx_off = t_loc * stride + x_kv * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + x_vec_base];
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

        let w_vec_base = k128 * 16usize + w_kv;
        #[unroll]
        for pass in 0..2usize {
            let r_loc = pass * 8usize + w_row_in;
            let gr = r_base + r_loc;
            let tw_off = r_loc * stride + w_kv * 8usize;
            if gr < rows_u {
                let wv = w[gr * w_vec4_stride + w_vec_base];
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[tw_off + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[tw_off + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for i in 0..8usize {
                    sh_w[tw_off + i] = z;
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = p * 32usize + k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if p == 0usize {
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = t_base + (idx / 16usize);
            let orow = r_base + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[idx]
                    + sh_out[256usize + idx]
                    + sh_out[512usize + idx]
                    + sh_out[768usize + idx];
            }
        }
    }
}

pub fn gemm_bf16(
    dev: &Device,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1 && cols.is_multiple_of(8) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_bf16_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        let wgs_32 = rows.div_ceil(32) * batch.div_ceil(32);
        if cols.is_multiple_of(128) && wgs_32 < 64 {
            let grid_x = rows.div_ceil(16) as u32;
            let grid_y = batch.div_ceil(16) as u32;
            unsafe {
                gemm_bf16_wmma_tile16_k128_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    dev.wmma_f16_stride(128),
                );
            }
            dev.record_launch();
            return;
        }
        if cols.is_multiple_of(64) && wgs_64 < 64 {
            let grid_x = rows.div_ceil(32) as u32;
            let grid_y = batch.div_ceil(32) as u32;
            unsafe {
                gemm_bf16_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    dev.wmma_f16_stride(64),
                );
            }
            dev.record_launch();
            return;
        }
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_bf16_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_bf16_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Pack `n_elems` `f32` values into `n_elems / 2` packed BF16 pairs (`u32`, RNE rounding).
#[cube(launch_unchecked)]
pub(super) fn pack_f32_to_bf16_u32_kernel(src_f32: &[f32], dst_bf16: &mut [u32], n_pairs: u32) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let ua = u32::reinterpret(src_f32[idx * 2usize]);
        let ub = u32::reinterpret(src_f32[idx * 2usize + 1usize]);
        let ra = select(
            (ua & 0x7FFF_FFFFu32) < 0x7F80_0000u32,
            (ua + 0x7FFFu32 + ((ua >> 16u32) & 1u32)) >> 16u32,
            ua >> 16u32,
        );
        let rb = select(
            (ub & 0x7FFF_FFFFu32) < 0x7F80_0000u32,
            (ub + 0x7FFFu32 + ((ub >> 16u32) & 1u32)) >> 16u32,
            ub >> 16u32,
        );
        dst_bf16[idx] = (ra & 0xFFFFu32) | ((rb & 0xFFFFu32) << 16u32);
    }
}

/// Add `local_f32` and `peer_bf16_u32` (packed BF16 pairs) into `dst_f32`.
#[cube(launch_unchecked)]
pub(super) fn add_f32_with_bf16_u32_kernel(
    local_f32: &[f32],
    peer_bf16: &[u32],
    dst_f32: &mut [f32],
    n_pairs: u32,
) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = peer_bf16[idx];
        dst_f32[idx * 2usize] = local_f32[idx * 2usize] + unpack_bf16_lo(p);
        dst_f32[idx * 2usize + 1usize] = local_f32[idx * 2usize + 1usize] + unpack_bf16_hi(p);
    }
}

/// Fused `residual += local_f32 + unpack_bf16(peer_bf16)`.
#[cube(launch_unchecked)]
pub(super) fn add_residual_comm_bf16_u32_kernel(
    residual: &mut [f32],
    local_f32: &[f32],
    peer_bf16: &[u32],
    n_pairs: u32,
) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = peer_bf16[idx];
        let e0 = idx * 2usize;
        let e1 = e0 + 1usize;
        residual[e0] = residual[e0] + local_f32[e0] + unpack_bf16_lo(p);
        residual[e1] = residual[e1] + local_f32[e1] + unpack_bf16_hi(p);
    }
}

/// Unpack `n_elems / 2` packed BF16 pairs (`u32`) into `dst_f32`.
#[cube(launch_unchecked)]
pub(super) fn unpack_bf16_u32_to_f32_kernel(src_bf16: &[u32], dst_f32: &mut [f32], n_pairs: u32) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = src_bf16[idx];
        dst_f32[idx * 2usize] = unpack_bf16_lo(p);
        dst_f32[idx * 2usize + 1usize] = unpack_bf16_hi(p);
    }
}

pub fn pack_f32_to_bf16_u32(
    dev: &Device,
    src_f32: &GpuBuffer,
    dst_bf16_u32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "pack_f32_to_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        pack_f32_to_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            src_f32.as_arg(),
            dst_bf16_u32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn add_f32_with_bf16_u32(
    dev: &Device,
    local_f32: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    dst_f32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "add_f32_with_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        add_f32_with_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            local_f32.as_arg(),
            peer_bf16_u32.as_arg(),
            dst_f32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn add_residual_comm_bf16_u32(
    dev: &Device,
    residual: &GpuBuffer,
    local_f32: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "add_residual_comm_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        add_residual_comm_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            residual.as_arg(),
            local_f32.as_arg(),
            peer_bf16_u32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn unpack_bf16_u32_to_f32(
    dev: &Device,
    src_bf16_u32: &GpuBuffer,
    dst_f32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "unpack_bf16_u32_to_f32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        unpack_bf16_u32_to_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            src_bf16_u32.as_arg(),
            dst_f32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}
