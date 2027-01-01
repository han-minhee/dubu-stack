use super::*;

#[cube]
pub(in super::super) fn dequant_q8_0_soa_row32_f16(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    exp_row: usize,
    vec4s_stride: usize,
    sc_stride: usize,
    blk_idx: usize,
    w_off: usize,
) {
    if row_valid {
        let p = exp_row * vec4s_stride + blk_idx * 2usize;
        let q_lo = qs[p];
        let q_hi = qs[p + 1usize];
        let sw = scales[exp_row * sc_stride + (blk_idx / 2usize)];
        let d = select(
            (blk_idx & 1usize) != 0usize,
            unpack_f16_hi(sw),
            unpack_f16_lo(sw),
        );
        #[unroll]
        for w in 0..4usize {
            let w0 = q_lo.extract(w);
            let w1 = q_hi.extract(w);
            let o0 = w_off + w * 4usize;
            let o1 = w_off + 16usize + w * 4usize;
            sh_w[o0] = f16::cast_from(d * sign_extend_i8(w0));
            sh_w[o0 + 1usize] = f16::cast_from(d * sign_extend_i8(w0 >> 8u32));
            sh_w[o0 + 2usize] = f16::cast_from(d * sign_extend_i8(w0 >> 16u32));
            sh_w[o0 + 3usize] = f16::cast_from(d * sign_extend_i8(w0 >> 24u32));
            sh_w[o1] = f16::cast_from(d * sign_extend_i8(w1));
            sh_w[o1 + 1usize] = f16::cast_from(d * sign_extend_i8(w1 >> 8u32));
            sh_w[o1 + 2usize] = f16::cast_from(d * sign_extend_i8(w1 >> 16u32));
            sh_w[o1 + 3usize] = f16::cast_from(d * sign_extend_i8(w1 >> 24u32));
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
/// for `Q8_0SoA` MoE. Supports gated (`act_kind != 4`) and ungated (`act_kind == 4`, reads `up_*` only)
/// activations plus optional in-register `FWHT_32` fusion (`fuse_fwht = true`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in super::super) fn moe_stage1_q8_0_soa_wmma_tile16_k128_w256_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_qs: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    alpha: f32,
    limit: f32,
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
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let exp_row_base = exp_id * dff_u;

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
    let exp_row = exp_row_base + g_row;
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
            let xv = x[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        if comptime!(act_kind != 4u32) {
            dequant_q8_0_soa_row32_f16(
                gate_qs,
                gate_sc,
                &mut sh_w,
                row_valid,
                exp_row,
                vec4s_stride,
                sc_stride,
                blk_idx,
                w_off,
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

        dequant_q8_0_soa_row32_f16(
            up_qs,
            up_sc,
            &mut sh_w,
            row_valid,
            exp_row,
            vec4s_stride,
            sc_stride,
            blk_idx,
            w_off,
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
/// for `Q8_0SoA` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(in super::super) fn moe_down_q8_0_soa_wmma_tile16_k128_w256_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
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
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let exp_row_base = exp_id * h_u;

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
    let exp_row = exp_row_base + g_row;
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
            let xv = act[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        dequant_q8_0_soa_row32_f16(
            down_qs,
            down_sc,
            &mut sh_w,
            row_valid,
            exp_row,
            vec4s_stride,
            sc_stride,
            blk_idx,
            w_off,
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
