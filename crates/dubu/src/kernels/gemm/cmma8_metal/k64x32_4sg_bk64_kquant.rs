use super::*;

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q4_K` SoA.
/// Stages both low and high nibbles of a 64-K chunk together to halve `sync_cube()` barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_cmma8_64x32_4sg_bk64_metal_kernel(
    qs: &[Vector<u32, Const<4>>],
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
    let k_pairs = cols_u / 64usize;
    let qs_vec4_stride = (cols_u / 256usize) * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 16usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let k_vec_base = blk_pair * 16usize + x_kv;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 16usize + x_r0;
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
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv0.extract(c));
                sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c));
            }
        }
        let qv = if row_valid {
            qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_kc]
        } else {
            Vector::new(0u32)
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
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            let dst = sh_w_off + wi * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let nib_lo = (qw >> sh) & 0x0Fu32;
                let nib_hi = (qw >> (sh + 4u32)) & 0x0Fu32;
                sh_w[dst + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_lo), d_lo, neg_m_lo));
                sh_w[dst + 32usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_hi), d_hi, neg_m_hi));
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_cmma8_64x32_4sg_bk64_metal_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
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
    let k_pairs = cols_u / 64usize;
    let n_sub = cols_u / 16usize;
    let ql_stride = (cols_u / 256usize) * 32usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 2usize;
    let sub_off = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + sub_off * 16usize;

    for blk_pair in 0..k_pairs {
        let k_vec_base = blk_pair * 16usize + x_kv;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 16usize + x_r0;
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
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv0.extract(c));
                sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c));
            }
        }
        #[unroll]
        for half in 0..2usize {
            let blk = blk_pair * 2usize + half;
            let d = if row_valid {
                if compact {
                    let (d0, d1) = unpack_q6k_compact_pair(
                        scales,
                        gr * sc_row + (blk >> 3usize) * 5usize,
                        blk & 7usize,
                    );
                    select(sub_off == 0usize, d0, d1)
                } else {
                    let sc_w = scales[gr * sc_row + blk];
                    if sub_off == 0usize {
                        unpack_f16_lo(sc_w)
                    } else {
                        unpack_f16_hi(sc_w)
                    }
                }
            } else {
                0.0f32
            };
            let s_idx = blk * 2usize + sub_off;
            let qh_w = if row_valid {
                qh[gr * n_sub + s_idx]
            } else {
                0u32
            };
            let ql_w0 = if row_valid {
                ql[gr * ql_stride + s_idx * 2usize]
            } else {
                0u32
            };
            let ql_w1 = if row_valid {
                ql[gr * ql_stride + s_idx * 2usize + 1usize]
            } else {
                0u32
            };
            let dst_half = sh_w_off + half * 32usize;
            #[unroll]
            for wi in 0..2usize {
                let ql_w = select(wi == 0usize, ql_w0, ql_w1);
                let qh_shift_base = (wi * 16usize) as u32;
                let dst = dst_half + wi * 8usize;
                let neg32d = -32.0f32 * d;
                #[unroll]
                for w_i in 0..8usize {
                    let l_sh = (w_i * 4usize) as u32;
                    let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                    let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                    sh_w[dst + w_i] = f16::cast_from(fma(f32::cast_from(q), d, neg32d));
                }
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`, `14.5 KiB` shmem) Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q8_0_cmma8_64x32_4sg_bk64_metal_kernel(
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
    let k_pairs = cols_u / 64usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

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

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 32usize;

    for blk_pair in 0..k_pairs {
        cmma8_load_x_32x64_128t(
            x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, x_scale,
        );
        let blk = blk_pair * 2usize + w_kc;
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..8usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + sub]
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
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// 4-simdgroup (128-thread) `64x32x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q8_0_cmma8_64x32_4sg_metal_kernel(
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
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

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

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 16usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32_128t(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..4usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 4usize + sub]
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
        cmma8_64x32_4sg_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}
