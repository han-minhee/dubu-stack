use super::super::fwht::*;
use super::super::*;
use super::dequant_uprog24_half_magic;
use super::dequant_uprog24_half_magic_v4;
use super::store_f16_vec4;
use super::store_zero_f16_vec4;
use super::u4_to_f32_unsigned_magic;
use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Fused `64x64x64` WMMA `gate + up + SwiGLU (+ optional FWHT)`
/// prefill kernel for `U_PROG24`: loads `sh_x` once per K-step and eliminates `fused_swiglu`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_uprog24_gate_up_swiglu_wmma_w32_kernel(
    g_hi: &[u32],
    g_lo: &[u32],
    g_sc: &[u32],
    u_hi: &[u32],
    u_lo: &[u32],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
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
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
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
    let mut b_g = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b_u = unsafe {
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
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_g = r_loc * stride + w_k * 16usize;
    let w_sh_u = (64usize + r_loc) * stride + w_k * 16usize;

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
        dequant_uprog24_half_magic(
            g_hi, g_lo, g_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx, half, w_sh_g,
        );
        dequant_uprog24_half_magic(
            u_hi, u_lo, u_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx, half, w_sh_u,
        );
        sync_cube();

        let x_m0 = (wm * 32usize) * stride;
        let x_m1 = (wm * 32usize + 16usize) * stride;
        let w_g = (wn * 16usize) * stride;
        let w_u = (64usize + wn * 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, 64usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, 64usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b_g,
                sh_w.slice(w_g + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b_u,
                sh_w.slice(w_u + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b_g, &g0, &g0);
            cmma::execute(&a1, &b_g, &g1, &g1);
            cmma::execute(&a0, &b_u, &u0, &u0);
            cmma::execute(&a1, &b_u, &u1, &u1);
        }
        sync_cube();
        blk_base += 2usize;
    }

    crate::kernels::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        0usize,
        t_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::kernels::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        0usize,
        t_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::kernels::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        1usize,
        t_base + 32usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::kernels::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        1usize,
        t_base + 48usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
}
/// `128x64x32`
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for `U_PROG24`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_uprog24_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_hi: &[u32],
    g_lo: &[u32],
    g_sc: &[u32],
    u_hi: &[u32],
    u_lo: &[u32],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let is_up = r_loc >= 64usize;
    let gr = r_base + (r_loc % 64usize);
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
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

        if is_up {
            dequant_uprog24_half_magic(
                u_hi, u_lo, u_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
                w_sh_off,
            );
        } else {
            dequant_uprog24_half_magic(
                g_hi, g_lo, g_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
                w_sh_off,
            );
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * stride;
        let x_m1 = (wm * 32usize + 16usize) * stride;
        let wg0 = (wn * 32usize) * stride;
        let wg1 = (wn * 32usize + 16usize) * stride;
        let wu0 = (64usize + wn * 32usize) * stride;
        let wu1 = (64usize + wn * 32usize + 16usize) * stride;
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg0 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg1 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu0 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu1 + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    if fuse_fwht {
        #[unroll]
        for wm_t in 0..4usize {
            crate::kernels::gemm::store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g00,
                &u00,
                &g01,
                &u01,
                p,
                wm,
                wn,
                lane,
                wm_t,
                t_base + wm_t * 32usize,
                r_base,
                batch_u,
                rows_u,
                1.0f32,
            );
            crate::kernels::gemm::store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g10,
                &u10,
                &g11,
                &u11,
                p,
                wm,
                wn,
                lane,
                wm_t,
                t_base + wm_t * 32usize + 16usize,
                r_base,
                batch_u,
                rows_u,
                1.0f32,
            );
        }
    } else {
        let bw = t_base + wm * 32usize;
        let rw = r_base + wn * 32usize;
        crate::kernels::gemm::store_gate_up_swiglu_128x64_direct(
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
        crate::kernels::gemm::store_gate_up_swiglu_128x64_direct(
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
        crate::kernels::gemm::store_gate_up_swiglu_128x64_direct(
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
        crate::kernels::gemm::store_gate_up_swiglu_128x64_direct(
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
}
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_uprog24_cmma8_gate_up_swiglu_strip(
    sh_out_g: &mut Shared<[f32]>,
    sh_out_u: &mut Shared<[f32]>,
    out: &mut [f32],
    gm_mat: &cmma::Matrix<f32>,
    um_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] fuse_fwht: bool,
) {
    let sh_base = p * 64usize;
    cmma::store(
        sh_out_g.slice_mut(sh_base, sh_base + 64usize),
        gm_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out_u.slice_mut(sh_base, sh_base + 64usize),
        um_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    if comptime!(fuse_fwht) {
        sync_cube();
        let lane_u32 = lane as u32;
        let src_p = lane / 8usize;
        let src_c = lane % 8usize;
        #[unroll]
        for pass in 0..2usize {
            let tok = p * 2usize + pass;
            let gm = b_tile + tok;
            if gm < batch_u {
                let idx = src_p * 64usize + tok * 8usize + src_c;
                let gv = sh_out_g[idx];
                let uv = sh_out_u[idx];
                let val = (gv / (1.0f32 + f32::exp(-gv))) * uv;
                let rv = shuffle_fwht32_lane(val, lane_u32);
                out[gm * rows_u + r_base + lane] = rv;
            }
        }
        sync_cube();
    } else {
        sync_plane();
        let r_tile = r_base + p * 8usize;
        let mut idx = lane;
        while idx < 64usize {
            let gm = b_tile + (idx / 8usize);
            let gn = r_tile + (idx % 8usize);
            if gm < batch_u && gn < rows_u {
                let gv = sh_out_g[sh_base + idx];
                let uv = sh_out_u[sh_base + idx];
                out[gm * rows_u + gn] = (gv / (1.0f32 + f32::exp(-gv))) * uv;
            }
            idx += 32usize;
        }
        sync_plane();
    }
}

/// 4-simdgroup (`128t`, `15.5 KiB` shmem <= `16 KiB` -> 2 TGs/core on Apple Silicon) fused
/// `U_PROG24` Gate + Up + SwiGLU (+ optional fused `FWHT_32`) Apple CMMA `8x8x8` kernel
/// (`BM=32`, `BN=32`, `BK=64`). Loads `x_rot` once per K-pair, uses coalesced `vec2<u32>`
/// weight loads with `f16x4` threadgroup stores, and eliminates intermediate `gate`/`up` DRAM
/// round-trips (plus the separate `fwht_rows_block32` launch when `fuse_fwht == true`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_gate_up_swiglu_cmma8_4sg_bk64_metal_kernel(
    g_hi: &[Vector<u32, Const<2>>],
    g_lo: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_hi: &[Vector<u32, Const<2>>],
    u_lo: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out_g = Shared::<[f32]>::new_slice(256usize);
    let mut sh_out_u = Shared::<[f32]>::new_slice(256usize);

    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut bg = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut bu = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    let is_up = tid >= 64usize;
    let lt = tid & 63usize;
    let w_r = lt / 2usize;
    let w_kc = lt % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off_v4 = (select(is_up, 32usize, 0usize) + w_r) * 18usize + w_kc * 8usize;
    let g_row_off = (p * 8usize) * 72usize;
    let u_row_off = (32usize + p * 8usize) * 72usize;

    for blk_pair in 0..k_pairs {
        crate::kernels::gemm::cmma8_load_x_32x64_128t(
            x_rot, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let blk = blk_pair * 2usize + w_kc;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let sc_word = if is_up {
                u_sc[rq * bpr + blk]
            } else {
                g_sc[rq * bpr + blk]
            };
            let s = unpack_ue5m3(sc_word >> sc_sh);
            let bias = -7.5f32 * s;
            let bp = gr * bpr + blk;
            let (hv, lv) = if is_up {
                (u_hi[bp], u_lo[bp])
            } else {
                (g_hi[bp], g_lo[bp])
            };
            #[unroll]
            for half in 0..2usize {
                let h = hv.extract(half);
                let l = lv.extract(half);
                let dst_v4 = sh_w_off_v4 + half * 4usize;
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let sh = ((q * 4usize + j) * 2usize) as u32;
                        let qv = (((h >> sh) & 3u32) << 2u32) | ((l >> sh) & 3u32);
                        v.insert(
                            j,
                            f16::cast_from(fma(u4_to_f32_unsigned_magic(qv), s, bias)),
                        );
                    }
                    sh_w_v4[dst_v4 + q] = v;
                }
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..8usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
            cmma::load(
                &mut a1,
                sh_x.slice(8usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(16usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(24usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(&mut bg, sh_w.slice(g_row_off + k_off, 4608usize), 72u32);
            cmma::load(&mut bu, sh_w.slice(u_row_off + k_off, 4608usize), 72u32);

            cmma::execute(&a0, &bg, &g0, &g0);
            cmma::execute(&a1, &bg, &g1, &g1);
            cmma::execute(&a2, &bg, &g2, &g2);
            cmma::execute(&a3, &bg, &g3, &g3);
            cmma::execute(&a0, &bu, &u0, &u0);
            cmma::execute(&a1, &bu, &u1, &u1);
            cmma::execute(&a2, &bu, &u2, &u2);
            cmma::execute(&a3, &bu, &u3, &u3);
        }
        sync_cube();
    }

    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g0,
        &u0,
        p,
        lane,
        b_base,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g1,
        &u1,
        p,
        lane,
        b_base + 8usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g2,
        &u2,
        p,
        lane,
        b_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g3,
        &u3,
        p,
        lane,
        b_base + 24usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_gate_up_swiglu_wmma(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fuse_fwht: bool,
) -> bool {
    if batch < 16
        || rows == 0
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    if dev.supports_cmma_f16_f32 && (!fuse_fwht || rows.is_multiple_of(64)) {
        let grid_x = rows.div_ceil(64) as u32;
        if batch >= 128 {
            let grid_y = batch.div_ceil(128) as u32;
            unsafe {
                gemm_uprog24_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(256),
                    g_hi.as_arg(),
                    g_lo.as_arg(),
                    g_sc.as_arg(),
                    u_hi.as_arg(),
                    u_lo.as_arg(),
                    u_sc.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fuse_fwht,
                    super::wmma_stride(dev, 32),
                );
            }
            dev.record_launch();
            return true;
        }
        if cols.is_multiple_of(64) {
            let grid_y = batch.div_ceil(64) as u32;
            unsafe {
                gemm_uprog24_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(256),
                    g_hi.as_arg(),
                    g_lo.as_arg(),
                    g_sc.as_arg(),
                    u_hi.as_arg(),
                    u_lo.as_arg(),
                    u_sc.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fuse_fwht,
                    super::wmma_stride(dev, 64),
                );
            }
            dev.record_launch();
            return true;
        }
    }
    if dev.supports_cmma8_f16_f32
        && cols.is_multiple_of(64)
        && g_hi.len.is_multiple_of(2)
        && g_lo.len.is_multiple_of(2)
        && u_hi.len.is_multiple_of(2)
        && u_lo.len.is_multiple_of(2)
        && (!fuse_fwht || rows.is_multiple_of(32))
    {
        let grid_x = rows.div_ceil(32) as u32;
        let grid_y = batch.div_ceil(32) as u32;
        unsafe {
            gemm_uprog24_gate_up_swiglu_cmma8_4sg_bk64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                g_hi.as_vec2_arg(),
                g_lo.as_vec2_arg(),
                g_sc.as_arg(),
                u_hi.as_vec2_arg(),
                u_lo.as_vec2_arg(),
                u_sc.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return true;
    }
    false
}
/// Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24`:
/// `lo_rot [batch, hc_lr]` -> `up [4 * h, hc_lr]` (`U_PROG24`) -> sigmoid gate collapse with `xn [batch, 4, h]`
/// -> optional `cur [batch, h]` and/or `cur_fwht [batch, h]` (`FWHT_32` fused via warp shuffles).
/// Grid: `(h / 32, batch.div_ceil(32), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s = p` per warp).
/// Shared memory fits in 32 KiB with either row stride.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_wmma_hc_up_collapse_w32_kernel(
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    lo_rot: &[Vector<f32, Const<4>>],
    xn: &[f32],
    cur: &mut [f32],
    cur_fwht: &mut [f32],
    batch: u32,
    h: u32,
    cols: u32,
    #[comptime] write_cur: bool,
    #[comptime] write_cur_fwht: bool,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let batch_u = batch as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(32usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_cur = Shared::<[f32]>::new_slice(16usize * 32usize);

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

    // 4 threads/row x 32 rows = 128 threads -> each thread loads 16 f32s (4 vec4s) for X[32 x 64].
    let xm = tid / 4usize;
    let xk16 = tid % 4usize;
    let gm_x = b_base + xm;
    let x_valid = gm_x < batch_u;
    let x_sh_off = xm * stride + xk16 * 16usize;

    // 4 threads/row x 32 rows x 4 stream passes -> all 128 threads active for W[128 x 64].
    let w_r = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let w_k16_off = w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let blk_idx = blk_base + blk_sub;
        if x_valid {
            let xv_base = gm_x * vec4_cols + blk_base * 8usize + xk16 * 4usize;
            #[unroll]
            for v_i in 0..4usize {
                let xv = lo_rot[xv_base + v_i];
                #[unroll]
                for c in 0..4usize {
                    sh_x[x_sh_off + v_i * 4usize + c] = f16::cast_from(xv.extract(c));
                }
            }
        } else {
            let z = f16::new(0.0);
            #[unroll]
            for c in 0..16usize {
                sh_x[x_sh_off + c] = z;
            }
        }

        #[unroll]
        for pass in 0..4usize {
            let gr = pass * h_u + d_base + w_r;
            let rq = gr / 4usize;
            let sc_sh = ((gr & 3usize) * 8usize) as u32;
            let row_off = gr * bpr * 2usize;
            let w_sh_off = (pass * 32usize + w_r) * stride + w_k16_off;
            dequant_uprog24_half_magic(
                up_hi, up_lo, up_sc, &mut sh_w, true, row_off, rq, sc_sh, bpr, blk_idx, half,
                w_sh_off,
            );
        }
        sync_cube();

        let p_w_base = p * 32usize * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 32usize * stride), stride as u32);
            cmma::load(
                &mut a1,
                sh_x.slice(16usize * stride + k_off, 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(p_w_base + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(p_w_base + 16usize * stride + k_off, 128usize * stride),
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

    let inv_hc = 0.25f32;
    let lane_u32 = lane as u32;
    #[unroll]
    for m_half in 0..2usize {
        let m_off = m_half * 16usize;
        if comptime!(true) {
            if m_half == 0usize {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c00,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            } else {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c10,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            #[unroll]
            for e in 0..2usize {
                let idx = tid + e * 128usize;
                let t_loc = idx / 16usize;
                let d16 = idx % 16usize;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let mut acc = 0.0f32;
                    #[unroll]
                    for s in 0..4usize {
                        let g_v = sh_out[s * 256usize + idx];
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                        acc = fma(xn[(gm * 4usize + s) * h_u + d_base + d16], sig, acc);
                    }
                    sh_cur[t_loc * 32usize + d16] = acc * inv_hc;
                }
            }
            sync_cube();

            if m_half == 0usize {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c01,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            } else {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c11,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            #[unroll]
            for e in 0..2usize {
                let idx = tid + e * 128usize;
                let t_loc = idx / 16usize;
                let d16 = idx % 16usize;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let mut acc = 0.0f32;
                    #[unroll]
                    for s in 0..4usize {
                        let g_v = sh_out[s * 256usize + idx];
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                        acc = fma(
                            xn[(gm * 4usize + s) * h_u + d_base + 16usize + d16],
                            sig,
                            acc,
                        );
                    }
                    sh_cur[t_loc * 32usize + 16usize + d16] = acc * inv_hc;
                }
            }
            sync_cube();

            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 4usize + p;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let v = sh_cur[t_loc * 32usize + lane];
                    if comptime!(write_cur) {
                        cur[gm * h_u + d_base + lane] = v;
                    }
                    if comptime!(write_cur_fwht) {
                        let rv = shuffle_fwht32_lane(v, lane_u32);
                        cur_fwht[gm * h_u + d_base + lane] = rv;
                    }
                }
            }
            if m_half == 0usize {
                sync_cube();
            }
        }
    }
}
/// Wave32 FP16 WMMA fused HC Up-Collapse v2 for `U_PROG24` (`hc == 4`, `h % 32 == 0`,
/// `cols % 64 == 0`): `64`-token x `32`-d tile, `CubeDim::new_1d(256)` (`8` Wave32 warps),
/// grid `(h / 32, batch.div_ceil(64), 1)`.
///
/// Each warp owns one stream and one 32-token half (`warp_s = p % 4`, `warp_t = p / 4`),
/// holding all four 16x16 accumulators (`M0/M1 x D0/D1`). After the K loop the 32 matrices
/// are committed once to `sh_out`; the collapse + `FWHT_32` epilogue then reads the four
/// stream gates by `(token, d)` directly and writes `cur`/`cur_fwht` without an `sh_cur`
/// round-trip. Weight dequant and weight L2 traffic halve vs the 32-token kernel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel(
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    lo_rot: &[Vector<f32, Const<4>>],
    xn: &[f32],
    streams: &[f32],
    inv_rms: &[f32],
    norm_w: &[f32],
    cur: &mut [f32],
    cur_fwht: &mut [f32],
    batch: u32,
    h: u32,
    cols: u32,
    #[comptime] write_cur: bool,
    #[comptime] write_cur_fwht: bool,
    #[comptime] norm_reconstruct: bool,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let warp_s = p % 4usize;
    let warp_t = p / 4usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(comptime!(32usize * 256usize));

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

    // 16 threads/row x 16 rows x 4 passes = 64 tokens x 64 K columns (4 vec4s/thread/pass).
    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    // 4 threads/row x 64 rows x 2 passes = 128 weight rows x 64 K columns.
    let w_r0 = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;

    let stride_v4 = stride / 4usize;
    let full_tile = b_base + 64usize <= batch_u;
    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        if full_tile {
            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 16usize + t_in_pass;
                let gt = b_base + t_loc;
                let tx_off_v4 = t_loc * stride_v4 + k_v;
                let xv = lo_rot[gt * vec4_cols + x_vec_base];
                store_f16_vec4(&mut sh_x, tx_off_v4, xv);
            }
        } else {
            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 16usize + t_in_pass;
                let gt = b_base + t_loc;
                let tx_off_v4 = t_loc * stride_v4 + k_v;
                if gt < batch_u {
                    let xv = lo_rot[gt * vec4_cols + x_vec_base];
                    store_f16_vec4(&mut sh_x, tx_off_v4, xv);
                } else {
                    store_zero_f16_vec4(&mut sh_x, tx_off_v4);
                }
            }
        }

        #[unroll]
        for pass in 0..2usize {
            let r_idx = pass * 64usize + w_r0;
            let stream = r_idx / 32usize;
            let d_local = r_idx % 32usize;
            let gr = stream * h_u + d_base + d_local;
            let rq = gr / 4usize;
            let sc_sh = ((gr & 3usize) * 8usize) as u32;
            let row_off = gr * bpr * 2usize;
            let w_off_v4 = r_idx * stride_v4 + w_k * 4usize;
            let blk_idx = blk_base + blk_sub;
            dequant_uprog24_half_magic_v4(
                up_hi, up_lo, up_sc, &mut sh_w, true, row_off, rq, sc_sh, bpr, blk_idx, half,
                w_off_v4,
            );
        }
        sync_cube();

        let x_m0_base = (warp_t * 32usize) * stride;
        let x_m1_base = (warp_t * 32usize + 16usize) * stride;
        let w_n0_base = (warp_s * 32usize) * stride;
        let w_n1_base = (warp_s * 32usize + 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0_base + k_off, x_m0_base + 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1_base + k_off, x_m0_base + 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(w_n0_base + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(w_n1_base + k_off, 128usize * stride),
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

    // Commit all 32 gate matrices (8 warps x 4 16x16 fragments) to LDS in one shot.
    let out_base = p * 1024usize;
    cmma::store(
        sh_out.slice_mut(out_base, out_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 256usize, out_base + 512usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 512usize, out_base + 768usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 768usize, out_base + 1024usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    let inv_hc = 0.25f32;
    let lane_u32 = lane as u32;
    let d_sub = lane / 16usize;
    let d16 = lane % 16usize;
    #[unroll]
    for pass in 0..8usize {
        let t_loc = pass * 8usize + p;
        let gm = b_base + t_loc;
        if gm < batch_u {
            let hb = t_loc / 32usize;
            let within = t_loc % 32usize;
            let m_sub = within / 16usize;
            let row_in_mat = within % 16usize;
            let elem = row_in_mat * 16usize + d16;
            let frag_off = (m_sub * 2usize + d_sub) * 256usize;
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[(hb * 4usize + s) * 1024usize + frag_off + elem];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                let x_v = if comptime!(norm_reconstruct) {
                    (streams[(gm * 4usize + s) * h_u + d_base + lane] * inv_rms[gm * 4usize + s])
                        * norm_w[s * h_u + d_base + lane]
                } else {
                    xn[(gm * 4usize + s) * h_u + d_base + lane]
                };
                acc = fma(x_v, sig, acc);
            }
            let v = acc * inv_hc;
            if comptime!(write_cur) {
                cur[gm * h_u + d_base + lane] = v;
            }
            if comptime!(write_cur_fwht) {
                let rv = shuffle_fwht32_lane(v, lane_u32);
                cur_fwht[gm * h_u + d_base + lane] = rv;
            }
        }
    }
}

/// Launch Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24` (`hc == 4`, `h % 32 == 0`, `cols % 64 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_wmma_hc_up_collapse_w32(
    dev: &Device,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    lo_rot: &GpuBuffer,
    xn: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    cur_fwht_opt: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    cols: usize,
) -> bool {
    if batch == 0
        || hc != 4
        || !h.is_multiple_of(32)
        || !cols.is_multiple_of(64)
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !lo_rot.len.is_multiple_of(4)
        || (cur_opt.is_none() && cur_fwht_opt.is_none())
    {
        return false;
    }
    let write_cur = cur_opt.is_some();
    let write_cur_fwht = cur_fwht_opt.is_some();
    let cur = cur_opt.unwrap_or_else(|| cur_fwht_opt.unwrap());
    let cur_fwht = cur_fwht_opt.unwrap_or_else(|| cur_opt.unwrap());
    let grid_x = (h / 32) as u32;
    if hc_upv2_enabled() && dev.profile.max_shared_mem_bytes >= HC_UPV2_REQUIRED_LDS {
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                lo_rot.as_vec4_arg(),
                xn.as_arg(),
                xn.as_arg(),
                xn.as_arg(),
                xn.as_arg(),
                cur.as_arg(),
                cur_fwht.as_arg(),
                batch as u32,
                h as u32,
                cols as u32,
                write_cur,
                write_cur_fwht,
                false,
                super::wmma_stride(dev, 64),
            );
        }
        dev.record_launch();
        return true;
    }
    let grid_y = batch.div_ceil(32) as u32;
    unsafe {
        gemm_uprog24_wmma_hc_up_collapse_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(128),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            lo_rot.as_vec4_arg(),
            xn.as_arg(),
            cur.as_arg(),
            cur_fwht.as_arg(),
            batch as u32,
            h as u32,
            cols as u32,
            write_cur,
            write_cur_fwht,
            super::wmma_stride(dev, 64),
        );
    }
    dev.record_launch();
    true
}

/// Launch the v2 HC up/collapse kernel reconstructing normalized `xn` from
/// `streams * inv_rms * norm_w` inside the collapse epilogue (drops the f32 `xn` write).
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_wmma_hc_up_collapse_w32_slim(
    dev: &Device,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    lo_rot: &GpuBuffer,
    streams: &GpuBuffer,
    inv_rms: &GpuBuffer,
    norm_w: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    cur_fwht_opt: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    cols: usize,
) -> bool {
    if batch == 0
        || hc != 4
        || !h.is_multiple_of(32)
        || !cols.is_multiple_of(64)
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !lo_rot.len.is_multiple_of(4)
        || !hc_upv2_enabled()
        || dev.profile.max_shared_mem_bytes < HC_UPV2_REQUIRED_LDS
        || (cur_opt.is_none() && cur_fwht_opt.is_none())
    {
        return false;
    }
    let write_cur = cur_opt.is_some();
    let write_cur_fwht = cur_fwht_opt.is_some();
    let cur = cur_opt.unwrap_or_else(|| cur_fwht_opt.unwrap());
    let cur_fwht = cur_fwht_opt.unwrap_or_else(|| cur_opt.unwrap());
    let grid_x = (h / 32) as u32;
    let grid_y = batch.div_ceil(64) as u32;
    unsafe {
        gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            lo_rot.as_vec4_arg(),
            streams.as_arg(),
            streams.as_arg(),
            inv_rms.as_arg(),
            norm_w.as_arg(),
            cur.as_arg(),
            cur_fwht.as_arg(),
            batch as u32,
            h as u32,
            cols as u32,
            write_cur,
            write_cur_fwht,
            true,
            super::wmma_stride(dev, 64),
        );
    }
    dev.record_launch();
    true
}

/// Shared-memory footprint (`~57.5 KiB`) required by `gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel`.
/// Guards 32 KiB threadgroup-memory GPUs (including future Apple M5 Metal 4 `cooperative_tensor`)
/// onto the `27.9 KiB` v1 kernel instead of overflowing threadgroup memory.
const HC_UPV2_REQUIRED_LDS: usize = 60 * 1024;

fn hc_upv2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if let Some(v) = crate::kernels::env::env_opt_bool("DUBU_QWEN4_HC_UPV2") {
            return v;
        }
        crate::kernels::env::env_bool("DUBU_QWEN4_HC_FAST", false)
    })
}

#[cfg(test)]
mod metal_cmma8_fused_tests {
    use super::*;
    use crate::kernels::backend::BackendPreference;

    #[test]
    fn gpu_uprog24_gate_up_swiglu_cmma8_metal_parity() {
        let Ok(dev) = Device::init(BackendPreference::Auto) else {
            return;
        };
        if dev.supports_cmma_f16_f32 || !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
            return;
        }
        let rows = 96usize;
        let cols = 128usize;
        let wg: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();
        let wu: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.3)
            .collect();
        let pg = crate::core::quantize_uprog24(&wg, rows, cols).unwrap();
        let pu = crate::core::quantize_uprog24(&wu, rows, cols).unwrap();
        let (ghi, glo, gsc) = (
            dev.create_u32(&pg.plane_hi),
            dev.create_u32(&pg.plane_lo),
            dev.create_u32(&pg.scales),
        );
        let (uhi, ulo, usc) = (
            dev.create_u32(&pu.plane_hi),
            dev.create_u32(&pu.plane_lo),
            dev.create_u32(&pu.scales),
        );

        for batch in [16usize, 32, 48] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let gx_rot = dev.empty_f32(batch * cols);
            fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);

            let og = dev.empty_f32(batch * rows);
            let ou = dev.empty_f32(batch * rows);
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            super::super::gemm_uprog24_full(
                &dev, &ghi, &glo, &gsc, &gx_rot, &og, batch, rows, cols,
            );
            super::super::gemm_uprog24_full(
                &dev, &uhi, &ulo, &usc, &gx_rot, &ou, batch, rows, cols,
            );
            crate::kernels::activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(
                    gemm_uprog24_gate_up_swiglu_wmma(
                        &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &gx_rot, &out, batch, rows, cols,
                        fuse_fwht,
                    ),
                    "cmma8 fused uprog24 gate_up_swiglu must dispatch on Metal"
                );
                let got = dev.read_f32(&out).unwrap();
                let exp = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = got
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 2e-3,
                    "uprog24 cmma8 gate_up_swiglu batch={batch} fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }
    }
}
