use super::router::*;
use super::uprog24_wmma::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::unpack_ue5m3;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

// Grouped Tile-16 Hardware WMMA MoE Prefill for Row-Quad U3_SLICED & U2_I8

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn dequant_rq_row32_f16(
    plane_b2: &[u32],
    plane_b1: &[u32],
    sc: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    b2_exp_v4: usize,
    b1_exp_v4: usize,
    sc_exp_base: usize,
    rq_idx: usize,
    r_in_q: usize,
    bpr: usize,
    sc_sh: u32,
    blk_idx: usize,
    w_off: usize,
    #[comptime] has_b1: bool,
) {
    if row_valid {
        let q_blk = rq_idx * bpr + blk_idx;
        let s = unpack_ue5m3(sc[sc_exp_base + q_blk] >> sc_sh);
        let bias = if comptime!(has_b1) { -3.5f32 } else { -1.5f32 } * s;
        let w1_all = if comptime!(has_b1) {
            plane_b1[(b1_exp_v4 + q_blk) * 4usize + r_in_q]
        } else {
            u32::new(0i64)
        };
        #[unroll]
        for half in 0..2usize {
            let w2 = plane_b2[(b2_exp_v4 + q_blk * 2usize + half) * 4usize + r_in_q];
            let w1 = w1_all >> ((half * 16usize) as u32);
            #[unroll]
            for i in 0..16usize {
                let u = if comptime!(has_b1) {
                    (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32) | ((w1 >> (i as u32)) & 1u32)
                } else {
                    (w2 >> ((i * 2usize) as u32)) & 3u32
                };
                sh_w[w_off + half * 16usize + i] =
                    f16::cast_from(fma(crate::kernels::quant::u32_to_f32_magic(u), s, bias));
            }
        }
    } else {
        let z = f16::new(0.0);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1
/// for Row-Quad `U3_SLICED` (`has_b1 = true`) and `U2_I8` (`has_b1 = false`) MoE.
/// Supports gated (`act_kind != 4`) and ungated (`act_kind == 4`, reads `up_*` only) activations,
/// plus optional in-register `FWHT_32` fusion (`fuse_fwht = true`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_stage1_rq_wmma_tile16_k128_w256_kernel(
    gate_b2: &[u32],
    gate_b1: &[u32],
    gate_sc: &[u32],
    up_b2: &[u32],
    up_b1: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    b2_exp_v4_stride: u32,
    b1_exp_v4_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] has_b1: bool,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
    #[comptime] stride: usize,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_k = h_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let b2_exp_v4 = exp_id * (b2_exp_v4_stride as usize);
    let b1_exp_v4 = exp_id * (b1_exp_v4_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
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

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * stride + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * stride + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let r_in_q = g_row & 3usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let w_off = wr_in * stride + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * stride;

    if !tx_v0 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = x_rot[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x_rot[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        if comptime!(act_kind != 4u32) {
            dequant_rq_row32_f16(
                gate_b2, gate_b1, gate_sc, &mut sh_w, row_valid, b2_exp_v4, b1_exp_v4, sc_base,
                rq_idx, r_in_q, bpr, sc_sh, blk_idx, w_off, has_b1,
            );
            sync_cube();
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_base_sub + k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_x.slice(k_off, comptime!(16usize * stride)),
                    stride as u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                    stride as u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
            }
            sync_cube();
        }

        dequant_rq_row32_f16(
            up_b2, up_b1, up_sc, &mut sh_w, row_valid, b2_exp_v4, b1_exp_v4, sc_base, rq_idx,
            r_in_q, bpr, sc_sh, blk_idx, w_off, has_b1,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 4usize;
    }

    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if comptime!(act_kind != 4u32) {
        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_g,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        if k_grp == 0usize {
            g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
            g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
            g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
            g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
            g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
            g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
            g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
            g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if fuse_fwht {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        if k_grp == 0usize {
            s0 = moe_act_val(
                g0,
                sh_out[p_lo + lane] + sh_out[p_hi + lane],
                alpha,
                limit,
                act_kind,
            );
            s1 = moe_act_val(
                g1,
                sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize],
                alpha,
                limit,
                act_kind,
            );
            s2 = moe_act_val(
                g2,
                sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize],
                alpha,
                limit,
                act_kind,
            );
            s3 = moe_act_val(
                g3,
                sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize],
                alpha,
                limit,
                act_kind,
            );
            s4 = moe_act_val(
                g4,
                sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize],
                alpha,
                limit,
                act_kind,
            );
            s5 = moe_act_val(
                g5,
                sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize],
                alpha,
                limit,
                act_kind,
            );
            s6 = moe_act_val(
                g6,
                sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize],
                alpha,
                limit,
                act_kind,
            );
            s7 = moe_act_val(
                g7,
                sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize],
                alpha,
                limit,
                act_kind,
            );
        }
        sync_cube();
        if k_grp == 0usize {
            let wn16 = wn * 16usize;
            let idx0 = lane;
            sh_out[(idx0 / 16usize) * 64usize + wn16 + (idx0 % 16usize)] = s0;
            let idx1 = lane + 32usize;
            sh_out[(idx1 / 16usize) * 64usize + wn16 + (idx1 % 16usize)] = s1;
            let idx2 = lane + 64usize;
            sh_out[(idx2 / 16usize) * 64usize + wn16 + (idx2 % 16usize)] = s2;
            let idx3 = lane + 96usize;
            sh_out[(idx3 / 16usize) * 64usize + wn16 + (idx3 % 16usize)] = s3;
            let idx4 = lane + 128usize;
            sh_out[(idx4 / 16usize) * 64usize + wn16 + (idx4 % 16usize)] = s4;
            let idx5 = lane + 160usize;
            sh_out[(idx5 / 16usize) * 64usize + wn16 + (idx5 % 16usize)] = s5;
            let idx6 = lane + 192usize;
            sh_out[(idx6 / 16usize) * 64usize + wn16 + (idx6 % 16usize)] = s6;
            let idx7 = lane + 224usize;
            sh_out[(idx7 / 16usize) * 64usize + wn16 + (idx7 % 16usize)] = s7;
        }
        sync_cube();

        let blk32 = p % 2usize;
        let m_grp = p / 2usize;
        let out_col = r_base + blk32 * 32usize + lane;
        let col_ok = out_col < dff_u;
        let lane_u32 = lane as u32;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 4usize + m_grp;
            if lm < cnt {
                let v = sh_out[lm * 64usize + blk32 * 32usize + lane];
                let rv = moe_shuffle_fwht32_lane(v, lane_u32);
                if col_ok {
                    let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                        + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                    act_out[sl * dff_u + out_col] = rv;
                }
            }
        }
    } else if k_grp == 0usize {
        let out_row_base = r_base + wn * 16usize;
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
            act_kind,
        );
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2
/// for Row-Quad `U3_SLICED` (`has_b1 = true`) and `U2_I8` (`has_b1 = false`) MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_rq_wmma_tile16_k128_w256_kernel(
    down_b2: &[u32],
    down_b1: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    b2_exp_v4_stride: u32,
    b1_exp_v4_stride: u32,
    sc_exp_stride: u32,
    #[comptime] has_b1: bool,
    #[comptime] stride: usize,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_k = dff_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let b2_exp_v4 = exp_id * (b2_exp_v4_stride as usize);
    let b1_exp_v4 = exp_id * (b1_exp_v4_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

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

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * stride + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * stride + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let r_in_q = g_row & 3usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let w_off = wr_in * stride + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * stride;

    if !tx_v0 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = act_rot[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act_rot[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        dequant_rq_row32_f16(
            down_b2, down_b1, down_sc, &mut sh_w, row_valid, b2_exp_v4, b1_exp_v4, sc_base, rq_idx,
            r_in_q, bpr, sc_sh, blk_idx, w_off, has_b1,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

/// Returns `true` when grouped tile-16 hardware WMMA MoE prefill can run for Row-Quad `U3_SLICED` / `U2_I8`.
#[inline]
pub fn moe_rq_wmma_tile16_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    _k_used: usize,
) -> bool {
    batch >= moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_forward_rq_grouped_wmma_inner(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    has_b1: bool,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    let b1_ok = !has_b1
        || (gate_b1.len.is_multiple_of(4)
            && up_b1.len.is_multiple_of(4)
            && down_b1.len.is_multiple_of(4));
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !x_rot.len.is_multiple_of(4)
        || !act_rot_scratch.len.is_multiple_of(4)
        || !gate_b2.len.is_multiple_of(4)
        || !up_b2.len.is_multiple_of(4)
        || !down_b2.len.is_multiple_of(4)
        || !b1_ok
    {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_v4_stride = gu_sc_stride;
    let gu_b2_v4_stride = gu_sc_stride * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_v4_stride = dn_sc_stride;
    let dn_b2_v4_stride = dn_sc_stride * 2;
    if has_b1 && (!gu_sc_stride.is_multiple_of(4) || !dn_sc_stride.is_multiple_of(4)) {
        return false;
    }
    if !gu_sc_stride.is_multiple_of(2) || !dn_sc_stride.is_multiple_of(2) {
        return false;
    }

    let n_slots = batch * k_used;
    let n_experts = (up_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);

    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_moe_forward_rq_wmma_i8(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        down_b2,
        down_b1,
        down_sc,
        x_rot,
        tm_buf,
        tc_buf,
        slot_out,
        batch,
        h,
        d_ff,
        k_used,
        max_tiles,
        gu_b2_v4_stride,
        gu_b1_v4_stride,
        gu_sc_stride,
        dn_b2_v4_stride,
        dn_b1_v4_stride,
        dn_sc_stride,
        alpha,
        limit,
        act_kind as i32,
        has_b1,
    ) {
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return true;
    }
    unsafe {
        moe_stage1_rq_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_b2.as_arg(),
            gate_b1.as_arg(),
            gate_sc.as_arg(),
            up_b2.as_arg(),
            up_b1.as_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_rot_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_v4_stride as u32,
            gu_b1_v4_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            has_b1,
            act_kind,
            true,
            dev.wmma_f16_stride(128),
        );
        moe_down_rq_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            down_b2.as_arg(),
            down_b1.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_v4_stride as u32,
            dn_b1_v4_stride as u32,
            dn_sc_stride as u32,
            has_b1,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn moe_stage1_rq_grouped_wmma_inner(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    has_b1: bool,
    fuse_fwht: bool,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    let b1_ok = !has_b1 || (gate_b1.len.is_multiple_of(4) && up_b1.len.is_multiple_of(4));
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !x_rot.len.is_multiple_of(4)
        || !gate_b2.len.is_multiple_of(4)
        || !up_b2.len.is_multiple_of(4)
        || !b1_ok
    {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_v4_stride = gu_sc_stride;
    let gu_b2_v4_stride = gu_sc_stride * 2;
    if has_b1 && !gu_sc_stride.is_multiple_of(4) {
        return false;
    }
    if !gu_sc_stride.is_multiple_of(2) {
        return false;
    }

    let n_slots = batch * k_used;
    let n_experts = (up_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, need_build) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if need_build {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_moe_stage1_rq_wmma_i8(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        tm_buf,
        tc_buf,
        act_out,
        batch,
        h,
        d_ff,
        k_used,
        max_tiles,
        gu_b2_v4_stride,
        gu_b1_v4_stride,
        gu_sc_stride,
        alpha,
        limit,
        act_kind as i32,
        has_b1,
        fuse_fwht,
    ) {
        return true;
    }

    unsafe {
        moe_stage1_rq_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_b2.as_arg(),
            gate_b1.as_arg(),
            gate_sc.as_arg(),
            up_b2.as_arg(),
            up_b1.as_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_v4_stride as u32,
            gu_b1_v4_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            has_b1,
            act_kind,
            fuse_fwht,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
fn moe_stage2_rq_grouped_wmma_inner(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    has_b1: bool,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    let b1_ok = !has_b1 || down_b1.len.is_multiple_of(4);
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !act_rot.len.is_multiple_of(4)
        || !down_b2.len.is_multiple_of(4)
        || !b1_ok
    {
        return false;
    }
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_v4_stride = dn_sc_stride;
    let dn_b2_v4_stride = dn_sc_stride * 2;
    if has_b1 && !dn_sc_stride.is_multiple_of(4) {
        return false;
    }
    if !dn_sc_stride.is_multiple_of(2) {
        return false;
    }

    let n_slots = batch * k_used;
    let n_experts = (down_sc.len / dn_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, need_build) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if need_build {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }

    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_moe_stage2_rq_wmma_i8(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot,
        tm_buf,
        tc_buf,
        slot_out,
        batch,
        h,
        d_ff,
        k_used,
        max_tiles,
        dn_b2_v4_stride,
        dn_b1_v4_stride,
        dn_sc_stride,
        has_b1,
    ) {
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return true;
    }
    unsafe {
        moe_down_rq_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            down_b2.as_arg(),
            down_b1.as_arg(),
            down_sc.as_arg(),
            act_rot.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_v4_stride as u32,
            dn_b1_v4_stride as u32,
            dn_sc_stride as u32,
            has_b1,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
    true
}

/// Grouped tile-16 hardware WMMA stage-1 launcher for `U3_SLICED` (`3.25 bpw`) MoE prefill.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_grouped_wmma(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    fuse_fwht: bool,
) -> bool {
    moe_stage1_rq_grouped_wmma_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        tiles_prebuilt,
        act_out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        true,
        fuse_fwht,
    )
}

/// Grouped tile-16 hardware WMMA stage-1 launcher for `U2_I8` (`2.25 bpw`) MoE prefill.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_grouped_wmma(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    fuse_fwht: bool,
) -> bool {
    moe_stage1_rq_grouped_wmma_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        tiles_prebuilt,
        act_out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        false,
        fuse_fwht,
    )
}

/// Grouped tile-16 hardware WMMA stage-2 launcher for `U3_SLICED` (`3.25 bpw`) MoE prefill.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced_grouped_wmma(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    moe_stage2_rq_grouped_wmma_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        tiles_prebuilt,
        out,
        batch,
        h,
        d_ff,
        k_used,
        true,
    )
}

/// Grouped tile-16 hardware WMMA stage-2 launcher for `U2_I8` (`2.25 bpw`) MoE prefill.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8_grouped_wmma(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    moe_stage2_rq_grouped_wmma_inner(
        dev,
        down_b2,
        down_b2,
        down_sc,
        act_rot,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        tiles_prebuilt,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    )
}

/// Grouped tile-16 hardware WMMA forward for `U3_SLICED` (`3.25 bpw`) MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced_grouped_wmma(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) -> bool {
    moe_forward_rq_grouped_wmma_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        down_b2,
        down_b1,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_rot_scratch,
        shared_out,
        slot_scratch,
        tile_scratch,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        true,
    )
}

/// Grouped tile-16 hardware WMMA forward for `U2_I8` (`2.25 bpw`) MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8_grouped_wmma(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) -> bool {
    moe_forward_rq_grouped_wmma_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        down_b2,
        down_b2,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_rot_scratch,
        shared_out,
        slot_scratch,
        tile_scratch,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
        false,
    )
}
