use super::*;

/// Load `64 x 64` `X` tile (`f32 vec4 -> f16x4`) into `sh_x` (`stride = 72`) using 256 threads.
#[cube]
pub(crate) fn cmma8_load_x_64x64_256t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    blk_pair: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let k_vec_base = blk_pair * 16usize + x_kv;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv0 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base]
        } else {
            Vector::new(0.0f32)
        };
        let xv1 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base + 8usize]
        } else {
            Vector::new(0.0f32)
        };
        let off_v4 = m * 18usize + x_kv;
        store_sh_x_f16_v4(sh_x, off_v4, xv0, 1.0f32);
        store_sh_x_f16_v4(sh_x, off_v4 + 8usize, xv1, 1.0f32);
    }
}

/// Wave32 `64x64x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights (legacy 160 B or compact 148 B).
/// Stages both low and high nibbles of a 64-K chunk together to eliminate the second `sync_cube()` pair.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_cmma8_64x64_metal_kernel(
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
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_pairs = cols_u / 64usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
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
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 8usize;
    let wm = p / 4usize;
    let wn = p % 4usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        cmma8_load_x_64x64_256t(x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols);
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
        let neg_m_lo = -m_lo;
        let neg_m_hi = -m_hi;
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize) as u32;
            let nib0_lo = (qw0 >> sh) & 0x0Fu32;
            let nib1_lo = (qw1 >> sh) & 0x0Fu32;
            let nib0_hi = (qw0 >> (sh + 4u32)) & 0x0Fu32;
            let nib1_hi = (qw1 >> (sh + 4u32)) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib0_lo), d_lo, neg_m_lo));
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib1_lo), d_lo, neg_m_lo));
            sh_w[sh_w_off + 32usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib0_hi), d_hi, neg_m_hi));
            sh_w[sh_w_off + 36usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib1_hi), d_hi, neg_m_hi));
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 8usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice((wm * 32usize + 16usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice((wm * 32usize + 24usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice((wn * 16usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice((wn * 16usize + 8usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a2, &b0, &c20, &c20);
            cmma::execute(&a3, &b0, &c30, &c30);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b1, &c11, &c11);
            cmma::execute(&a2, &b1, &c21, &c21);
            cmma::execute(&a3, &b1, &c31, &c31);
        }
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_cmma8_64x64_metal_kernel(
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
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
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
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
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
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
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
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
