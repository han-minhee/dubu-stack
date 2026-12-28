use super::super::*;
use super::dequant_rq_half_f16;
use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Fused `64x64x64` (`30,208 B` LDS -> 2 WGs/CU) WMMA `gate + up + SwiGLU (+ optional FWHT)`
/// prefill kernel for canonical UMA Row-Quad formats (`U2_I8`, `U3_SLICED`, `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_rq_gate_up_swiglu_wmma_w32_kernel(
    g_a: &[u32],
    g_b: &[u32],
    g_sa: &[u32],
    g_sb: &[u32],
    u_a: &[u32],
    u_b: &[u32],
    u_sa: &[u32],
    u_sb: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q = gr & 3usize;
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
        dequant_rq_half_f16(
            g_a, g_b, g_sa, g_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_g,
            fmt_id,
        );
        dequant_rq_half_f16(
            u_a, u_b, u_sa, u_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_u,
            fmt_id,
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
                sh_x.slice(x_m0 + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_g,
                sh_w.slice(w_g + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_u,
                sh_w.slice(w_u + k_off, comptime!(128usize * stride)),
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
/// Zero-bank-conflict `128x64x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for canonical UMA Row-Quad formats.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_rq_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_a: &[u32],
    g_b: &[u32],
    g_sa: &[u32],
    g_sb: &[u32],
    u_a: &[u32],
    u_b: &[u32],
    u_sa: &[u32],
    u_sb: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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

        if is_up {
            dequant_rq_half_f16(
                u_a, u_b, u_sa, u_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half, w_sh_off,
                fmt_id,
            );
        } else {
            dequant_rq_half_f16(
                g_a, g_b, g_sa, g_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half, w_sh_off,
                fmt_id,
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
/// 16-point Walsh-Hadamard butterfly using only `plane_shuffle_xor` masks `1, 2, 4, 8`.
/// Valid on both SIMD16 (`plane_dim == 16`) and SIMD32 (`plane_dim == 32`, operating on two
/// independent 16-lane halves simultaneously) so Intel variable-subgroup pipelines stay legal.
#[cube]
fn fwht16_lane(mut v: f32, lane16: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane16 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane16 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane16 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    select((lane16 & 8u32) != 0u32, p8 - v, v + p8)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn emit_xmx_swiglu_pair_elem(
    out: &mut [f32],
    v0: f32,
    v1: f32,
    ot: usize,
    c16: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] fuse_fwht: bool,
) {
    if comptime!(fuse_fwht) {
        let a = fwht16_lane(v0, c16 as u32);
        let b = fwht16_lane(v1, c16 as u32);
        let r0 = (a + b) * 0.176_776_7_f32;
        let r1 = (a - b) * 0.176_776_7_f32;
        if ot < batch_u {
            let oc0 = n_glob + c16;
            let oc1 = oc0 + 16usize;
            if oc0 < rows_u {
                out[ot * rows_u + oc0] = r0;
            }
            if oc1 < rows_u {
                out[ot * rows_u + oc1] = r1;
            }
        }
    } else if ot < batch_u {
        let oc0 = n_glob + c16;
        let oc1 = oc0 + 16usize;
        if oc0 < rows_u {
            out[ot * rows_u + oc0] = v0;
        }
        if oc1 < rows_u {
            out[ot * rows_u + oc1] = v1;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_swiglu_8x32_w32(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0: &cmma::Matrix<f32>,
    u0: &cmma::Matrix<f32>,
    g1: &cmma::Matrix<f32>,
    u1: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    m_glob: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] fuse_fwht: bool,
) {
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let ga0 = sh_out[sh_base + lane];
    let ga1 = sh_out[sh_base + lane + 32usize];
    let ga2 = sh_out[sh_base + lane + 64usize];
    let ga3 = sh_out[sh_base + lane + 96usize];
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let v0_0 = (ga0 / (1.0f32 + f32::exp(-ga0))) * sh_out[sh_base + lane];
    let v0_1 = (ga1 / (1.0f32 + f32::exp(-ga1))) * sh_out[sh_base + lane + 32usize];
    let v0_2 = (ga2 / (1.0f32 + f32::exp(-ga2))) * sh_out[sh_base + lane + 64usize];
    let v0_3 = (ga3 / (1.0f32 + f32::exp(-ga3))) * sh_out[sh_base + lane + 96usize];
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let gb0 = sh_out[sh_base + lane];
    let gb1 = sh_out[sh_base + lane + 32usize];
    let gb2 = sh_out[sh_base + lane + 64usize];
    let gb3 = sh_out[sh_base + lane + 96usize];
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let v1_0 = (gb0 / (1.0f32 + f32::exp(-gb0))) * sh_out[sh_base + lane];
    let v1_1 = (gb1 / (1.0f32 + f32::exp(-gb1))) * sh_out[sh_base + lane + 32usize];
    let v1_2 = (gb2 / (1.0f32 + f32::exp(-gb2))) * sh_out[sh_base + lane + 64usize];
    let v1_3 = (gb3 / (1.0f32 + f32::exp(-gb3))) * sh_out[sh_base + lane + 96usize];
    sync_plane();

    let c16 = lane & 15usize;
    let r_off = lane / 16usize;
    emit_xmx_swiglu_pair_elem(
        out,
        v0_0,
        v1_0,
        m_glob + r_off,
        c16,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_1,
        v1_1,
        m_glob + 2usize + r_off,
        c16,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_2,
        v1_2,
        m_glob + 4usize + r_off,
        c16,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_3,
        v1_3,
        m_glob + 6usize + r_off,
        c16,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_swiglu_8x32_w16(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0: &cmma::Matrix<f32>,
    u0: &cmma::Matrix<f32>,
    g1: &cmma::Matrix<f32>,
    u1: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    m_glob: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] fuse_fwht: bool,
) {
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let ga0 = sh_out[sh_base + lane];
    let ga1 = sh_out[sh_base + lane + 16usize];
    let ga2 = sh_out[sh_base + lane + 32usize];
    let ga3 = sh_out[sh_base + lane + 48usize];
    let ga4 = sh_out[sh_base + lane + 64usize];
    let ga5 = sh_out[sh_base + lane + 80usize];
    let ga6 = sh_out[sh_base + lane + 96usize];
    let ga7 = sh_out[sh_base + lane + 112usize];
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let v0_0 = (ga0 / (1.0f32 + f32::exp(-ga0))) * sh_out[sh_base + lane];
    let v0_1 = (ga1 / (1.0f32 + f32::exp(-ga1))) * sh_out[sh_base + lane + 16usize];
    let v0_2 = (ga2 / (1.0f32 + f32::exp(-ga2))) * sh_out[sh_base + lane + 32usize];
    let v0_3 = (ga3 / (1.0f32 + f32::exp(-ga3))) * sh_out[sh_base + lane + 48usize];
    let v0_4 = (ga4 / (1.0f32 + f32::exp(-ga4))) * sh_out[sh_base + lane + 64usize];
    let v0_5 = (ga5 / (1.0f32 + f32::exp(-ga5))) * sh_out[sh_base + lane + 80usize];
    let v0_6 = (ga6 / (1.0f32 + f32::exp(-ga6))) * sh_out[sh_base + lane + 96usize];
    let v0_7 = (ga7 / (1.0f32 + f32::exp(-ga7))) * sh_out[sh_base + lane + 112usize];
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let gb0 = sh_out[sh_base + lane];
    let gb1 = sh_out[sh_base + lane + 16usize];
    let gb2 = sh_out[sh_base + lane + 32usize];
    let gb3 = sh_out[sh_base + lane + 48usize];
    let gb4 = sh_out[sh_base + lane + 64usize];
    let gb5 = sh_out[sh_base + lane + 80usize];
    let gb6 = sh_out[sh_base + lane + 96usize];
    let gb7 = sh_out[sh_base + lane + 112usize];
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let v1_0 = (gb0 / (1.0f32 + f32::exp(-gb0))) * sh_out[sh_base + lane];
    let v1_1 = (gb1 / (1.0f32 + f32::exp(-gb1))) * sh_out[sh_base + lane + 16usize];
    let v1_2 = (gb2 / (1.0f32 + f32::exp(-gb2))) * sh_out[sh_base + lane + 32usize];
    let v1_3 = (gb3 / (1.0f32 + f32::exp(-gb3))) * sh_out[sh_base + lane + 48usize];
    let v1_4 = (gb4 / (1.0f32 + f32::exp(-gb4))) * sh_out[sh_base + lane + 64usize];
    let v1_5 = (gb5 / (1.0f32 + f32::exp(-gb5))) * sh_out[sh_base + lane + 80usize];
    let v1_6 = (gb6 / (1.0f32 + f32::exp(-gb6))) * sh_out[sh_base + lane + 96usize];
    let v1_7 = (gb7 / (1.0f32 + f32::exp(-gb7))) * sh_out[sh_base + lane + 112usize];
    sync_plane();

    emit_xmx_swiglu_pair_elem(
        out, v0_0, v1_0, m_glob, lane, n_glob, batch_u, rows_u, fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_1,
        v1_1,
        m_glob + 1usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_2,
        v1_2,
        m_glob + 2usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_3,
        v1_3,
        m_glob + 3usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_4,
        v1_4,
        m_glob + 4usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_5,
        v1_5,
        m_glob + 5usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_6,
        v1_6,
        m_glob + 6usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    emit_xmx_swiglu_pair_elem(
        out,
        v0_7,
        v1_7,
        m_glob + 7usize,
        lane,
        n_glob,
        batch_u,
        rows_u,
        fuse_fwht,
    );
}

/// Fused Intel XMX `8x16x16` `gate + up + SwiGLU (+ optional block-32 FWHT)` prefill kernel
/// (`BM=64, BN=64, BK=64`, `LDK=64` pad=0, `CubeDim=256`, `28 KiB` SLM) for canonical `.dubu`
/// Row-Quad formats (`U2_I8`, `U3_SLICED`, `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
/// Supports both SIMD32 (Panther Lake Xe3 / Lunar Lake Xe2) and SIMD16 (Arc B580/B570/A770)
/// dynamically, with zero epilogue workgroup barriers for fused block-32 FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_rq_gate_up_swiglu_xmx_64x64_kernel(
    g_a: &[u32],
    g_b: &[u32],
    g_sa: &[u32],
    g_sb: &[u32],
    u_a: &[u32],
    u_b: &[u32],
    u_sa: &[u32],
    u_sb: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
    #[comptime] fuse_fwht: bool,
) {
    const SH64: usize = 64usize * 64usize;
    const SHW64: usize = 128usize * 64usize;
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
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
    let mut sh_w = Shared::<[f16]>::new_slice(SHW64);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = crate::kernels::gemm::zero_xmx_acc();
    let g1 = crate::kernels::gemm::zero_xmx_acc();
    let g2 = crate::kernels::gemm::zero_xmx_acc();
    let g3 = crate::kernels::gemm::zero_xmx_acc();
    let u0 = crate::kernels::gemm::zero_xmx_acc();
    let u1 = crate::kernels::gemm::zero_xmx_acc();
    let u2 = crate::kernels::gemm::zero_xmx_acc();
    let u3 = crate::kernels::gemm::zero_xmx_acc();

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
    let mut b_mat = unsafe {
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
    let w_sh_g = r_loc * 64usize + w_k * 16usize;
    let w_sh_u = (64usize + r_loc) * 64usize + w_k * 16usize;

    let wm = p / 2usize;
    let wn = p % 2usize;
    let m0_loc = select(two_m, wm * 16usize, wm * 8usize);
    let n0_loc = wn * 32usize;
    let x_m0_base = m0_loc * 64usize;
    let x_m1_base = (m0_loc + 8usize) * 64usize;
    let wg0_base = n0_loc * 64usize;
    let wg1_base = (n0_loc + 16usize) * 64usize;
    let wu0_base = (64usize + n0_loc) * 64usize;
    let wu1_base = (64usize + n0_loc + 16usize) * 64usize;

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

        let blk_idx = blk_base + blk_sub;
        dequant_rq_half_f16(
            g_a, g_b, g_sa, g_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_g,
            fmt_id,
        );
        dequant_rq_half_f16(
            u_a, u_b, u_sa, u_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_u,
            fmt_id,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0_base + k_off, SH64), 64u32);
            if two_m {
                cmma::load(&mut a1, sh_x.slice(x_m1_base + k_off, SH64), 64u32);
            }
            cmma::load(&mut b_mat, sh_w.slice(wg0_base + k_off, SHW64), 64u32);
            cmma::execute(&a0, &b_mat, &g0, &g0);
            if two_m {
                cmma::execute(&a1, &b_mat, &g2, &g2);
            }
            cmma::load(&mut b_mat, sh_w.slice(wg1_base + k_off, SHW64), 64u32);
            cmma::execute(&a0, &b_mat, &g1, &g1);
            if two_m {
                cmma::execute(&a1, &b_mat, &g3, &g3);
            }
            cmma::load(&mut b_mat, sh_w.slice(wu0_base + k_off, SHW64), 64u32);
            cmma::execute(&a0, &b_mat, &u0, &u0);
            if two_m {
                cmma::execute(&a1, &b_mat, &u2, &u2);
            }
            cmma::load(&mut b_mat, sh_w.slice(wu1_base + k_off, SHW64), 64u32);
            cmma::execute(&a0, &b_mat, &u1, &u1);
            if two_m {
                cmma::execute(&a1, &b_mat, &u3, &u3);
            }
        }
        sync_cube();
        blk_base += 2usize;
    }

    let m0_glob = b_base + m0_loc;
    let n0_glob = r_base + n0_loc;
    if two_m {
        let sh_base = p * 128usize;
        store_xmx_swiglu_8x32_w32(
            &mut sh_out,
            out,
            &g0,
            &u0,
            &g1,
            &u1,
            sh_base,
            lane,
            m0_glob,
            n0_glob,
            batch_u,
            rows_u,
            fuse_fwht,
        );
        store_xmx_swiglu_8x32_w32(
            &mut sh_out,
            out,
            &g2,
            &u2,
            &g3,
            &u3,
            sh_base,
            lane,
            m0_glob + 8usize,
            n0_glob,
            batch_u,
            rows_u,
            fuse_fwht,
        );
    } else {
        if p < 8usize {
            let sh_base = p * 128usize;
            store_xmx_swiglu_8x32_w16(
                &mut sh_out,
                out,
                &g0,
                &u0,
                &g1,
                &u1,
                sh_base,
                lane,
                m0_glob,
                n0_glob,
                batch_u,
                rows_u,
                fuse_fwht,
            );
        }
        sync_cube();
        if p >= 8usize {
            let sh_base = (p - 8usize) * 128usize;
            store_xmx_swiglu_8x32_w16(
                &mut sh_out,
                out,
                &g0,
                &u0,
                &g1,
                &u1,
                sh_base,
                lane,
                m0_glob,
                n0_glob,
                batch_u,
                rows_u,
                fuse_fwht,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_rq_gate_up_swiglu_wmma(
    dev: &Device,
    g_a: &GpuBuffer,
    g_b: &GpuBuffer,
    g_sa: &GpuBuffer,
    g_sb: &GpuBuffer,
    u_a: &GpuBuffer,
    u_b: &GpuBuffer,
    u_sa: &GpuBuffer,
    u_sb: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
    fuse_fwht: bool,
) -> bool {
    if batch < 16
        || rows == 0
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
        || (fuse_fwht && !rows.is_multiple_of(64))
    {
        return false;
    }
    if crate::kernels::gemm::can_use_xmx(dev)
        && dev.profile.family == crate::core::TargetFamily::IntelGpu
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && (dev.profile.plane_dim == 16 || dev.profile.plane_dim == 32)
        && cols.is_multiple_of(64)
        && std::env::var_os("DUBU_INTEL_NO_FUSED_RQ_XMX").is_none()
    {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_rq_gate_up_swiglu_xmx_64x64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                g_a.as_arg(),
                g_b.as_arg(),
                g_sa.as_arg(),
                g_sb.as_arg(),
                u_a.as_arg(),
                u_b.as_arg(),
                u_sa.as_arg(),
                u_sb.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return true;
    }
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return false;
    }
    let tiles_r = (rows as u32).div_ceil(64).max(1);
    if batch >= 128 {
        let tiles_t = (batch as u32).div_ceil(128).max(1);
        unsafe {
            gemm_rq_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                g_a.as_arg(),
                g_b.as_arg(),
                g_sa.as_arg(),
                g_sb.as_arg(),
                u_a.as_arg(),
                u_b.as_arg(),
                u_sa.as_arg(),
                u_sb.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
                fuse_fwht,
                dev.wmma_f16_stride(32),
            );
        }
        dev.record_launch();
        return true;
    }
    if !cols.is_multiple_of(64) {
        return false;
    }
    let tiles_t = (batch as u32).div_ceil(64).max(1);
    unsafe {
        gemm_rq_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles_r, tiles_t, 1),
            CubeDim::new_1d(256),
            g_a.as_arg(),
            g_b.as_arg(),
            g_sa.as_arg(),
            g_sb.as_arg(),
            u_a.as_arg(),
            u_b.as_arg(),
            u_sa.as_arg(),
            u_sb.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            fmt_id,
            fuse_fwht,
            dev.wmma_f16_stride(64),
        );
    }
    dev.record_launch();
    true
}
