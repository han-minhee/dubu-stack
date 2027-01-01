use super::*;

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights (full warp utilization for `batch <= 32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q8_0_cmma8_64x32_metal_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..2usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 2usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights (legacy 160 B or compact 148 B).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_cmma8_64x32_metal_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;
    let k_pairs = k_tiles / 2usize;

    for blk_pair in 0..k_pairs {
        let blk_lo = blk_pair * 2usize;
        let blk_hi = blk_lo + 1usize;
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let q_base = sb * 32usize + chunk * 8usize + w_kc * 2usize;
        let qw0 = if row_valid {
            qs[gr * qs_stride + q_base]
        } else {
            0u32
        };
        let qw1 = if row_valid {
            qs[gr * qs_stride + q_base + 1usize]
        } else {
            0u32
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                unpack_q4k_compact_chunk(scales_mins, gr * sm_row + sb * 5usize, chunk)
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };

        cmma8_load_x_32x32(
            x, &mut sh_x, tid, blk_lo, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_lo - m_lo);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_lo - m_lo);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();

        cmma8_load_x_32x32(
            x, &mut sh_x, tid, blk_hi, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize + 4usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_hi - m_hi);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_hi - m_hi);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights (full warp utilization for `batch <= 32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_cmma8_64x32_metal_kernel(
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let n_sub = cols_u / 16usize;
    let ql_stride = (cols_u / 256usize) * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sc_w = if row_valid {
            scales[gr * k_tiles + blk]
        } else {
            0u32
        };
        let d = if sub_off == 0usize {
            unpack_f16_lo(sc_w)
        } else {
            unpack_f16_hi(sc_w)
        };
        let s_idx = blk * 2usize + sub_off;
        let qh_w = if row_valid {
            qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let ql_w = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize + wi]
        } else {
            0u32
        };
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_w_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
