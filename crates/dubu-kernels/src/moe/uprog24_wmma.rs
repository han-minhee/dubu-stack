#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::q8_0_wmma::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;

#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::q8_0_wmma::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use super::*;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::unpack_ue5m3;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(clippy::too_many_arguments)]
#[cube]
pub(super) fn wmma_stage1_tile16_epilogue(
    tile_meta: &[u32],
    sh_out: &mut Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    r_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    p: usize,
    lane: usize,
    k_grp: usize,
    wn: usize,
    p_lo: usize,
    p_hi: usize,
    g0: f32,
    g1: f32,
    g2: f32,
    g3: f32,
    g4: f32,
    g5: f32,
    g6: f32,
    g7: f32,
    alpha: f32,
    limit: f32,
    #[comptime] fuse_fwht: bool,
    #[comptime] act_kind: u32,
) {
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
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

#[cube]
pub(super) fn dequant_uprog24_row32(
    plane_hi: &[u32],
    plane_lo: &[u32],
    sc: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    row_bp_base: usize,
    row_sc_base: usize,
    sc_sh: u32,
    blk_idx: usize,
    w_off: usize,
) {
    if row_valid {
        let s = unpack_ue5m3(sc[row_sc_base + blk_idx] >> sc_sh);
        let ho = row_bp_base + blk_idx * 2usize;
        #[unroll]
        for half in 0..2usize {
            let hi = plane_hi[ho + half];
            let lo = plane_lo[ho + half];
            #[unroll]
            for i in 0..16usize {
                let sh = (i * 2usize) as u32;
                let q4 = (((hi >> sh) & 3u32) << 2u32) | ((lo >> sh) & 3u32);
                sh_w[w_off + half * 16usize + i] =
                    f16::cast_from(s * (f32::cast_from(q4) - 7.5f32));
            }
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn write_uprog24_swiglu_splitk_elem(
    tile_meta: &[u32],
    sh_out: &Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    p_lo: usize,
    p_hi: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let idx = lane + e * 32usize;
    let lm = idx / 16usize;
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        let uv = sh_out[p_lo + idx] + sh_out[p_hi + idx];
        act_out[sl * dff_u + gr] = moe_act_val(gv, uv, alpha, limit, act_kind);
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1 for `U_PROG24` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_uprog24_wmma_tile16_k128_w256_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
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

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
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
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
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
            dequant_uprog24_row32(
                gate_hi,
                gate_lo,
                gate_sc,
                &mut sh_w,
                row_valid,
                row_bp_base,
                row_sc_base,
                sc_sh,
                blk_idx,
                w_off,
            );
            sync_cube();

            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_base_sub + k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                    132u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
            }
            sync_cube();
        }

        dequant_uprog24_row32(
            up_hi,
            up_lo,
            up_sc,
            &mut sh_w,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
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

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2 for `U_PROG24` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_uprog24_wmma_tile16_k128_w256_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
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

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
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
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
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
        dequant_uprog24_row32(
            down_hi,
            down_lo,
            down_sc,
            &mut sh_w,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn write_swiglu_tile_elem(
    tile_meta: &[u32],
    sh_out: &Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    sh_base: usize,
    m_off: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
) {
    let idx = lane + e * 32usize;
    let lm = m_off + (idx / 16usize);
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        act_out[sl * dff_u + gr] = swiglu_oai_val(gv, sh_out[sh_base + idx], alpha, limit);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn write_swiglu_splitk_elem(
    tile_meta: &[u32],
    sh_out: &mut Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    p_lo: usize,
    p_hi: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let idx = lane + e * 32usize;
    let lm = idx / 16usize;
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        let uv = sh_out[p_lo + idx] + sh_out[p_hi + idx];
        act_out[sl * dff_u + gr] = moe_act_val(gv, uv, alpha, limit, act_kind);
    }
}

/// Builds up to 16-slot expert tile metadata directly on GPU (`CubeDim=256`, 1 WG, up to 512 experts)
/// via chunked LDS `sh_top[2048]` (supports arbitrary `n_slots`).
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
pub(super) fn moe_build_tiles16_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let e0 = tid;
    let e1 = tid + 256usize;
    let e0_u = e0 as u32;
    let e1_u = e1 as u32;

    let mut sh_top = Shared::<[u32]>::new_slice(2048usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(512usize);
    let mut sh_off = Shared::<[u32]>::new_slice(512usize);

    let mut cnt0 = 0usize;
    let mut cnt1 = 0usize;
    let mut base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        for i in 0..chunk {
            let ex = sh_top[i];
            if ex == e0_u {
                cnt0 += 1usize;
            } else if ex == e1_u {
                cnt1 += 1usize;
            }
        }
        sync_cube();
        base += 2048usize;
    }
    sh_cnt[e0] = ((cnt0 + 15usize) / 16usize) as u32;
    sh_cnt[e1] = ((cnt1 + 15usize) / 16usize) as u32;
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for e in 0..512usize {
            sh_off[e] = acc;
            acc += sh_cnt[e];
        }
        tile_count[0] = acc;
    }
    sync_cube();

    let base_tile0 = sh_off[e0] as usize;
    let base_tile1 = sh_off[e1] as usize;
    let mut seen0 = 0usize;
    let mut seen1 = 0usize;
    base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        if cnt0 > 0usize || cnt1 > 0usize {
            for i in 0..chunk {
                let ex = sh_top[i];
                if ex == e0_u {
                    let g = base + i;
                    let tile_idx = base_tile0 + (seen0 / 16usize);
                    let pos = seen0 % 16usize;
                    let tm = tile_idx * 34usize;
                    if pos == 0usize {
                        let rem = cnt0 - seen0;
                        let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                        tile_meta[tm] = e0_u;
                        tile_meta[tm + 1usize] = tcnt;
                    }
                    tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                    tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                    seen0 += 1usize;
                } else if ex == e1_u {
                    let g = base + i;
                    let tile_idx = base_tile1 + (seen1 / 16usize);
                    let pos = seen1 % 16usize;
                    let tm = tile_idx * 34usize;
                    if pos == 0usize {
                        let rem = cnt1 - seen1;
                        let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                        tile_meta[tm] = e1_u;
                        tile_meta[tm + 1usize] = tcnt;
                    }
                    tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                    tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                    seen1 += 1usize;
                }
            }
        }
        sync_cube();
        base += 2048usize;
    }
}

pub fn moe_build_tiles16_gpu(
    dev: &UmaDevice,
    top_idx: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    n_slots: usize,
    k_used: usize,
) {
    unsafe {
        moe_build_tiles16_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tile_meta.as_arg(),
            tile_count.as_arg(),
            n_slots as u32,
            k_used as u32,
        );
    }
    dev.record_launch();
}

/// Sparse multi-token grouped Stage 1 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_gate_up_uprog24_sparse_tile16_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let mut g00 = 0.0f32;
        let mut g01 = 0.0f32;
        let mut g02 = 0.0f32;
        let mut g03 = 0.0f32;
        let mut g10 = 0.0f32;
        let mut g11 = 0.0f32;
        let mut g12 = 0.0f32;
        let mut g13 = 0.0f32;
        let mut g20 = 0.0f32;
        let mut g21 = 0.0f32;
        let mut g22 = 0.0f32;
        let mut g23 = 0.0f32;
        let mut g30 = 0.0f32;
        let mut g31 = 0.0f32;
        let mut g32 = 0.0f32;
        let mut g33 = 0.0f32;
        let mut u00 = 0.0f32;
        let mut u01 = 0.0f32;
        let mut u02 = 0.0f32;
        let mut u03 = 0.0f32;
        let mut u10 = 0.0f32;
        let mut u11 = 0.0f32;
        let mut u12 = 0.0f32;
        let mut u13 = 0.0f32;
        let mut u20 = 0.0f32;
        let mut u21 = 0.0f32;
        let mut u22 = 0.0f32;
        let mut u23 = 0.0f32;
        let mut u30 = 0.0f32;
        let mut u31 = 0.0f32;
        let mut u32 = 0.0f32;
        let mut u33 = 0.0f32;

        if row0 < dff_u {
            let r0_off = row0 * bpr * 2usize;
            let r1_off = if row0 + 1usize < dff_u {
                (row0 + 1usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r2_off = if row0 + 2usize < dff_u {
                (row0 + 2usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r3_off = if row0 + 3usize < dff_u {
                (row0 + 3usize) * bpr * 2usize
            } else {
                r0_off
            };

            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp);
                let gs1 = unpack_ue5m3(g_sp >> 8u32);
                let gs2 = unpack_ue5m3(g_sp >> 16u32);
                let gs3 = unpack_ue5m3(g_sp >> 24u32);
                let us0 = unpack_ue5m3(u_sp);
                let us1 = unpack_ue5m3(u_sp >> 8u32);
                let us2 = unpack_ue5m3(u_sp >> 16u32);
                let us3 = unpack_ue5m3(u_sp >> 24u32);

                let mut dg00 = 0.0f32;
                let mut dg01 = 0.0f32;
                let mut dg02 = 0.0f32;
                let mut dg03 = 0.0f32;
                let mut dg10 = 0.0f32;
                let mut dg11 = 0.0f32;
                let mut dg12 = 0.0f32;
                let mut dg13 = 0.0f32;
                let mut dg20 = 0.0f32;
                let mut dg21 = 0.0f32;
                let mut dg22 = 0.0f32;
                let mut dg23 = 0.0f32;
                let mut dg30 = 0.0f32;
                let mut dg31 = 0.0f32;
                let mut dg32 = 0.0f32;
                let mut dg33 = 0.0f32;
                let mut du00 = 0.0f32;
                let mut du01 = 0.0f32;
                let mut du02 = 0.0f32;
                let mut du03 = 0.0f32;
                let mut du10 = 0.0f32;
                let mut du11 = 0.0f32;
                let mut du12 = 0.0f32;
                let mut du13 = 0.0f32;
                let mut du20 = 0.0f32;
                let mut du21 = 0.0f32;
                let mut du22 = 0.0f32;
                let mut du23 = 0.0f32;
                let mut du30 = 0.0f32;
                let mut du31 = 0.0f32;
                let mut du32 = 0.0f32;
                let mut du33 = 0.0f32;
                let mut sx0 = 0.0f32;
                let mut sx1 = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sx3 = 0.0f32;

                for half in 0..2usize {
                    let bp_off = b_idx * 2usize + half;
                    let mut gh0 = gate_hi[bp_base + r0_off + bp_off];
                    let mut gl0 = gate_lo[bp_base + r0_off + bp_off];
                    let mut gh1 = gate_hi[bp_base + r1_off + bp_off];
                    let mut gl1 = gate_lo[bp_base + r1_off + bp_off];
                    let mut gh2 = gate_hi[bp_base + r2_off + bp_off];
                    let mut gl2 = gate_lo[bp_base + r2_off + bp_off];
                    let mut gh3 = gate_hi[bp_base + r3_off + bp_off];
                    let mut gl3 = gate_lo[bp_base + r3_off + bp_off];

                    let mut uh0 = up_hi[bp_base + r0_off + bp_off];
                    let mut ul0 = up_lo[bp_base + r0_off + bp_off];
                    let mut uh1 = up_hi[bp_base + r1_off + bp_off];
                    let mut ul1 = up_lo[bp_base + r1_off + bp_off];
                    let mut uh2 = up_hi[bp_base + r2_off + bp_off];
                    let mut ul2 = up_lo[bp_base + r2_off + bp_off];
                    let mut uh3 = up_hi[bp_base + r3_off + bp_off];
                    let mut ul3 = up_lo[bp_base + r3_off + bp_off];

                    let k_base = b_idx * 32usize + half * 16usize;
                    for i in 0..16usize {
                        let gw0 = f32::cast_from(((gh0 & 3u32) << 2u32) | (gl0 & 3u32));
                        let gw1 = f32::cast_from(((gh1 & 3u32) << 2u32) | (gl1 & 3u32));
                        let gw2 = f32::cast_from(((gh2 & 3u32) << 2u32) | (gl2 & 3u32));
                        let gw3 = f32::cast_from(((gh3 & 3u32) << 2u32) | (gl3 & 3u32));
                        let uw0 = f32::cast_from(((uh0 & 3u32) << 2u32) | (ul0 & 3u32));
                        let uw1 = f32::cast_from(((uh1 & 3u32) << 2u32) | (ul1 & 3u32));
                        let uw2 = f32::cast_from(((uh2 & 3u32) << 2u32) | (ul2 & 3u32));
                        let uw3 = f32::cast_from(((uh3 & 3u32) << 2u32) | (ul3 & 3u32));

                        let xv0 = x_rot[t0 * h_u + k_base + i];
                        sx0 += xv0;
                        dg00 = fma(gw0, xv0, dg00);
                        dg10 = fma(gw1, xv0, dg10);
                        dg20 = fma(gw2, xv0, dg20);
                        dg30 = fma(gw3, xv0, dg30);
                        du00 = fma(uw0, xv0, du00);
                        du10 = fma(uw1, xv0, du10);
                        du20 = fma(uw2, xv0, du20);
                        du30 = fma(uw3, xv0, du30);

                        if sub >= 2usize {
                            let xv1 = x_rot[t1 * h_u + k_base + i];
                            sx1 += xv1;
                            dg01 = fma(gw0, xv1, dg01);
                            dg11 = fma(gw1, xv1, dg11);
                            dg21 = fma(gw2, xv1, dg21);
                            dg31 = fma(gw3, xv1, dg31);
                            du01 = fma(uw0, xv1, du01);
                            du11 = fma(uw1, xv1, du11);
                            du21 = fma(uw2, xv1, du21);
                            du31 = fma(uw3, xv1, du31);
                        }
                        if sub >= 3usize {
                            let xv2 = x_rot[t2 * h_u + k_base + i];
                            sx2 += xv2;
                            dg02 = fma(gw0, xv2, dg02);
                            dg12 = fma(gw1, xv2, dg12);
                            dg22 = fma(gw2, xv2, dg22);
                            dg32 = fma(gw3, xv2, dg32);
                            du02 = fma(uw0, xv2, du02);
                            du12 = fma(uw1, xv2, du12);
                            du22 = fma(uw2, xv2, du22);
                            du32 = fma(uw3, xv2, du32);
                        }
                        if sub == 4usize {
                            let xv3 = x_rot[t3 * h_u + k_base + i];
                            sx3 += xv3;
                            dg03 = fma(gw0, xv3, dg03);
                            dg13 = fma(gw1, xv3, dg13);
                            dg23 = fma(gw2, xv3, dg23);
                            dg33 = fma(gw3, xv3, dg33);
                            du03 = fma(uw0, xv3, du03);
                            du13 = fma(uw1, xv3, du13);
                            du23 = fma(uw2, xv3, du23);
                            du33 = fma(uw3, xv3, du33);
                        }

                        gh0 >>= 2u32;
                        gl0 >>= 2u32;
                        gh1 >>= 2u32;
                        gl1 >>= 2u32;
                        gh2 >>= 2u32;
                        gl2 >>= 2u32;
                        gh3 >>= 2u32;
                        gl3 >>= 2u32;
                        uh0 >>= 2u32;
                        ul0 >>= 2u32;
                        uh1 >>= 2u32;
                        ul1 >>= 2u32;
                        uh2 >>= 2u32;
                        ul2 >>= 2u32;
                        uh3 >>= 2u32;
                        ul3 >>= 2u32;
                    }
                }

                let bx0 = 7.5f32 * sx0;
                g00 = fma(gs0, dg00 - bx0, g00);
                g10 = fma(gs1, dg10 - bx0, g10);
                g20 = fma(gs2, dg20 - bx0, g20);
                g30 = fma(gs3, dg30 - bx0, g30);
                u00 = fma(us0, du00 - bx0, u00);
                u10 = fma(us1, du10 - bx0, u10);
                u20 = fma(us2, du20 - bx0, u20);
                u30 = fma(us3, du30 - bx0, u30);
                if sub >= 2usize {
                    let bx1 = 7.5f32 * sx1;
                    g01 = fma(gs0, dg01 - bx1, g01);
                    g11 = fma(gs1, dg11 - bx1, g11);
                    g21 = fma(gs2, dg21 - bx1, g21);
                    g31 = fma(gs3, dg31 - bx1, g31);
                    u01 = fma(us0, du01 - bx1, u01);
                    u11 = fma(us1, du11 - bx1, u11);
                    u21 = fma(us2, du21 - bx1, u21);
                    u31 = fma(us3, du31 - bx1, u31);
                }
                if sub >= 3usize {
                    let bx2 = 7.5f32 * sx2;
                    g02 = fma(gs0, dg02 - bx2, g02);
                    g12 = fma(gs1, dg12 - bx2, g12);
                    g22 = fma(gs2, dg22 - bx2, g22);
                    g32 = fma(gs3, dg32 - bx2, g32);
                    u02 = fma(us0, du02 - bx2, u02);
                    u12 = fma(us1, du12 - bx2, u12);
                    u22 = fma(us2, du22 - bx2, u22);
                    u32 = fma(us3, du32 - bx2, u32);
                }
                if sub == 4usize {
                    let bx3 = 7.5f32 * sx3;
                    g03 = fma(gs0, dg03 - bx3, g03);
                    g13 = fma(gs1, dg13 - bx3, g13);
                    g23 = fma(gs2, dg23 - bx3, g23);
                    g33 = fma(gs3, dg33 - bx3, g33);
                    u03 = fma(us0, du03 - bx3, u03);
                    u13 = fma(us1, du13 - bx3, u13);
                    u23 = fma(us2, du23 - bx3, u23);
                    u33 = fma(us3, du33 - bx3, u33);
                }
                b_idx += stride;
            }
        }

        let sg00 = plane_sum(g00);
        let sg10 = plane_sum(g10);
        let sg20 = plane_sum(g20);
        let sg30 = plane_sum(g30);
        let su00 = plane_sum(u00);
        let su10 = plane_sum(u10);
        let su20 = plane_sum(u20);
        let su30 = plane_sum(u30);
        let sg01 = plane_sum(g01);
        let sg11 = plane_sum(g11);
        let sg21 = plane_sum(g21);
        let sg31 = plane_sum(g31);
        let su01 = plane_sum(u01);
        let su11 = plane_sum(u11);
        let su21 = plane_sum(u21);
        let su31 = plane_sum(u31);
        let sg02 = plane_sum(g02);
        let sg12 = plane_sum(g12);
        let sg22 = plane_sum(g22);
        let sg32 = plane_sum(g32);
        let su02 = plane_sum(u02);
        let su12 = plane_sum(u12);
        let su22 = plane_sum(u22);
        let su32 = plane_sum(u32);
        let sg03 = plane_sum(g03);
        let sg13 = plane_sum(g13);
        let sg23 = plane_sum(g23);
        let sg33 = plane_sum(g33);
        let su03 = plane_sum(u03);
        let su13 = plane_sum(u13);
        let su23 = plane_sum(u23);
        let su33 = plane_sum(u33);

        if comptime!(fuse_fwht) {
            let block_row0 = (CUBE_POS_X as usize) * 32usize;
            let sl0 = (t0 * ku + k0) * dff_u + block_row0;
            if lane == 0usize {
                let p_off = plane_in_cube * 4usize;
                if row0 < dff_u {
                    sh_fwht[p_off] = moe_act_val(sg00, su00, alpha, limit, act_kind);
                }
                if row0 + 1usize < dff_u {
                    sh_fwht[p_off + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    sh_fwht[p_off + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    sh_fwht[p_off + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
                }
            }
            sync_cube();
            if tid < 32usize && block_row0 + tid < dff_u {
                act_out[sl0 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
            }
            sync_cube();
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl1 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl2 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl3 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
        } else if lane == 0usize && row0 < dff_u {
            let sl0 = (t0 * ku + k0) * dff_u + row0;
            act_out[sl0] = moe_act_val(sg00, su00, alpha, limit, act_kind);
            if row0 + 1usize < dff_u {
                act_out[sl0 + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
            }
            if row0 + 2usize < dff_u {
                act_out[sl0 + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
            }
            if row0 + 3usize < dff_u {
                act_out[sl0 + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
            }
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + row0;
                act_out[sl1] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl1 + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl1 + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl1 + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                }
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + row0;
                act_out[sl2] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl2 + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl2 + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl2 + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                }
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + row0;
                act_out[sl3] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl3 + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl3 + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl3 + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                }
            }
        }
        p0 += 4usize;
    }
}

/// Sparse multi-token grouped Stage 2 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_uprog24_sparse_tile16_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    if row0 >= h_u {
        terminate!();
    }
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr * 2usize;
    let r1_off = if row0 + 1usize < h_u {
        (row0 + 1usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r2_off = if row0 + 2usize < h_u {
        (row0 + 2usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r3_off = if row0 + 3usize < h_u {
        (row0 + 3usize) * bpr * 2usize
    } else {
        r0_off
    };

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let sl0 = t0 * ku + k0;
        let sl1 = t1 * ku + k1;
        let sl2 = t2 * ku + k2;
        let sl3 = t3 * ku + k3;

        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a02 = 0.0f32;
        let mut a03 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut a12 = 0.0f32;
        let mut a13 = 0.0f32;
        let mut a20 = 0.0f32;
        let mut a21 = 0.0f32;
        let mut a22 = 0.0f32;
        let mut a23 = 0.0f32;
        let mut a30 = 0.0f32;
        let mut a31 = 0.0f32;
        let mut a32 = 0.0f32;
        let mut a33 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut d20 = 0.0f32;
            let mut d21 = 0.0f32;
            let mut d22 = 0.0f32;
            let mut d23 = 0.0f32;
            let mut d30 = 0.0f32;
            let mut d31 = 0.0f32;
            let mut d32 = 0.0f32;
            let mut d33 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 2usize + half;
                let mut h0 = down_hi[bp_base + r0_off + bp_off];
                let mut l0 = down_lo[bp_base + r0_off + bp_off];
                let mut h1 = down_hi[bp_base + r1_off + bp_off];
                let mut l1 = down_lo[bp_base + r1_off + bp_off];
                let mut h2 = down_hi[bp_base + r2_off + bp_off];
                let mut l2 = down_lo[bp_base + r2_off + bp_off];
                let mut h3 = down_hi[bp_base + r3_off + bp_off];
                let mut l3 = down_lo[bp_base + r3_off + bp_off];

                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let w0 = f32::cast_from(((h0 & 3u32) << 2u32) | (l0 & 3u32));
                    let w1 = f32::cast_from(((h1 & 3u32) << 2u32) | (l1 & 3u32));
                    let w2 = f32::cast_from(((h2 & 3u32) << 2u32) | (l2 & 3u32));
                    let w3 = f32::cast_from(((h3 & 3u32) << 2u32) | (l3 & 3u32));

                    let xv0 = act_rot[sl0 * dff_u + k_base + i];
                    sx0 += xv0;
                    d00 = fma(w0, xv0, d00);
                    d10 = fma(w1, xv0, d10);
                    d20 = fma(w2, xv0, d20);
                    d30 = fma(w3, xv0, d30);
                    if sub >= 2usize {
                        let xv1 = act_rot[sl1 * dff_u + k_base + i];
                        sx1 += xv1;
                        d01 = fma(w0, xv1, d01);
                        d11 = fma(w1, xv1, d11);
                        d21 = fma(w2, xv1, d21);
                        d31 = fma(w3, xv1, d31);
                    }
                    if sub >= 3usize {
                        let xv2 = act_rot[sl2 * dff_u + k_base + i];
                        sx2 += xv2;
                        d02 = fma(w0, xv2, d02);
                        d12 = fma(w1, xv2, d12);
                        d22 = fma(w2, xv2, d22);
                        d32 = fma(w3, xv2, d32);
                    }
                    if sub == 4usize {
                        let xv3 = act_rot[sl3 * dff_u + k_base + i];
                        sx3 += xv3;
                        d03 = fma(w0, xv3, d03);
                        d13 = fma(w1, xv3, d13);
                        d23 = fma(w2, xv3, d23);
                        d33 = fma(w3, xv3, d33);
                    }
                    h0 >>= 2u32;
                    l0 >>= 2u32;
                    h1 >>= 2u32;
                    l1 >>= 2u32;
                    h2 >>= 2u32;
                    l2 >>= 2u32;
                    h3 >>= 2u32;
                    l3 >>= 2u32;
                }
            }

            let bx0 = 7.5f32 * sx0;
            a00 = fma(s0, d00 - bx0, a00);
            a10 = fma(s1, d10 - bx0, a10);
            a20 = fma(s2, d20 - bx0, a20);
            a30 = fma(s3, d30 - bx0, a30);
            if sub >= 2usize {
                let bx1 = 7.5f32 * sx1;
                a01 = fma(s0, d01 - bx1, a01);
                a11 = fma(s1, d11 - bx1, a11);
                a21 = fma(s2, d21 - bx1, a21);
                a31 = fma(s3, d31 - bx1, a31);
            }
            if sub >= 3usize {
                let bx2 = 7.5f32 * sx2;
                a02 = fma(s0, d02 - bx2, a02);
                a12 = fma(s1, d12 - bx2, a12);
                a22 = fma(s2, d22 - bx2, a22);
                a32 = fma(s3, d32 - bx2, a32);
            }
            if sub == 4usize {
                let bx3 = 7.5f32 * sx3;
                a03 = fma(s0, d03 - bx3, a03);
                a13 = fma(s1, d13 - bx3, a13);
                a23 = fma(s2, d23 - bx3, a23);
                a33 = fma(s3, d33 - bx3, a33);
            }
            b_idx += stride;
        }

        let r00 = plane_sum(a00);
        let r10 = plane_sum(a10);
        let r20 = plane_sum(a20);
        let r30 = plane_sum(a30);
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        let r21 = plane_sum(a21);
        let r31 = plane_sum(a31);
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        let r22 = plane_sum(a22);
        let r32 = plane_sum(a32);
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        let r23 = plane_sum(a23);
        let r33 = plane_sum(a33);

        if lane == 0usize {
            let ob0 = sl0 * h_u + row0;
            slot_out[ob0] = r00;
            if row0 + 1usize < h_u {
                slot_out[ob0 + 1usize] = r10;
            }
            if row0 + 2usize < h_u {
                slot_out[ob0 + 2usize] = r20;
            }
            if row0 + 3usize < h_u {
                slot_out[ob0 + 3usize] = r30;
            }
            if sub >= 2usize {
                let ob1 = sl1 * h_u + row0;
                slot_out[ob1] = r01;
                if row0 + 1usize < h_u {
                    slot_out[ob1 + 1usize] = r11;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob1 + 2usize] = r21;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob1 + 3usize] = r31;
                }
            }
            if sub >= 3usize {
                let ob2 = sl2 * h_u + row0;
                slot_out[ob2] = r02;
                if row0 + 1usize < h_u {
                    slot_out[ob2 + 1usize] = r12;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob2 + 2usize] = r22;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob2 + 3usize] = r32;
                }
            }
            if sub == 4usize {
                let ob3 = sl3 * h_u + row0;
                slot_out[ob3] = r03;
                if row0 + 1usize < h_u {
                    slot_out[ob3 + 1usize] = r13;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob3 + 2usize] = r23;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob3 + 3usize] = r33;
                }
            }
        }
        p0 += 4usize;
    }
}

#[cube]
pub(super) fn moe_shuffle_fwht32_lane(mut v: f32, lane32: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    v * 0.176_776_7_f32
}

/// Minimum batch size for GPU tile16 WMMA MoE weight-reuse (tunable via `DUBU_MOE_WMMA_MIN_BATCH`, default 8).
pub fn moe_wmma_min_batch() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("DUBU_MOE_WMMA_MIN_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, 64))
            .unwrap_or(8)
    })
}

/// Returns `true` when Wave32 hardware WMMA `tile16` (`M16 x N64 x K128`) can run on `dev`.
pub fn moe_wmma_tile16_eligible(
    dev: &UmaDevice,
    batch: usize,
    h: usize,
    d_ff: usize,
    _k_used: usize,
    vec4_buf_len: usize,
) -> bool {
    batch >= moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
        && vec4_buf_len.is_multiple_of(4)
}

/// GPU tile-16 builder supporting up to `MAX_EXPERTS_GPU` (512) experts (used by Qwen4 256-expert tiled MoE).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
pub(super) fn moe_build_tiles16_any_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
    n_experts: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let n_exp = n_experts as usize;

    let mut sh_top = Shared::<[u32]>::new_slice(2048usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_off = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_exact = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);

    let mut e_init = tid;
    while e_init < n_exp {
        sh_exact[e_init] = 0u32;
        e_init += 256usize;
    }
    sync_cube();

    let mut base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        let mut e = tid;
        while e < n_exp {
            let exp_u = e as u32;
            let mut cnt = 0u32;
            for i in 0..chunk {
                if sh_top[i] == exp_u {
                    cnt += 1u32;
                }
            }
            sh_exact[e] += cnt;
            e += 256usize;
        }
        sync_cube();
        base += 2048usize;
    }

    let mut e_t = tid;
    while e_t < n_exp {
        let cnt = sh_exact[e_t] as usize;
        sh_cnt[e_t] = ((cnt + 15usize) / 16usize) as u32;
        e_t += 256usize;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_exp {
            sh_off[ex] = acc;
            acc += sh_cnt[ex];
        }
        tile_count[0] = acc;
    }
    sync_cube();

    let mut sh_seen = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut e_s = tid;
    while e_s < n_exp {
        sh_seen[e_s] = 0u32;
        e_s += 256usize;
    }
    sync_cube();

    base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        let mut ew = tid;
        while ew < n_exp {
            let cnt = sh_exact[ew] as usize;
            if cnt > 0usize {
                let exp_u = ew as u32;
                let base_tile = sh_off[ew] as usize;
                let mut seen = sh_seen[ew] as usize;
                for i in 0..chunk {
                    if sh_top[i] == exp_u {
                        let g = base + i;
                        let tile_idx = base_tile + (seen / 16usize);
                        let pos = seen % 16usize;
                        let tm = tile_idx * 34usize;
                        if pos == 0usize {
                            let rem = cnt - seen;
                            let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                            tile_meta[tm] = exp_u;
                            tile_meta[tm + 1usize] = tcnt;
                        }
                        tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                        tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                        seen += 1usize;
                    }
                }
                sh_seen[ew] = seen as u32;
            }
            ew += 256usize;
        }
        sync_cube();
        base += 2048usize;
    }
}
