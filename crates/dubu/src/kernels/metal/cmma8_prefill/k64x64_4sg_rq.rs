use super::*;

/// 4-simdgroup (`128t`, `10.0 KiB <= 32 KiB`, `3` concurrent TGs/core!) `64x64x32` (`4x4` CMMA)
/// Apple Silicon prefill GEMM kernel for Row-Quad `DQ3`/`DQ3X` (`fmt_id=1`), `DQ5` (`fmt_id=3`),
/// and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_4sg_bk32_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2304usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 128 threads = 16 Row-Quads x 2 halves x 4 rows-in-quad (unit-stride coalesced plane_a!).
    let r_in_q = tid & 3usize;
    let half = (tid >> 2usize) & 1usize;
    let rq_local = tid >> 3usize;
    let w_r = rq_local * 4usize + r_in_q;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let half_bit_sh = (half * 16usize) as u32;
    let sh_w_off_v4 = w_r * 9usize + half * 4usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk in 0..bpr {
        stage_x_64x32_half4(
            x_rot, &mut sh_x, 0usize, b_base, batch_u, vec4_cols, blk, x_r0, x_kv,
        );
        stage_w_rq_64x32_half4(
            plane_a,
            plane_b,
            scales,
            &mut sh_w,
            0usize,
            row_valid,
            rq,
            r_in_q,
            bpr,
            sc_sh,
            half,
            half_bit_sh,
            blk,
            sh_w_off_v4,
            fmt_id,
        );
        sync_cube();
        cmma8_64x64_step_bk32_4sg(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20,
            &c21, &c22, &c23, &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

/// 4-simdgroup (`128t`, `19.0 KiB <= 32 KiB`) `64x64x64` (`BK=64`, `4x4` CMMA, `128` MMAs/step,
/// `2.00` MMA/load, `2x` fewer `scales`/`plane_b1` loads) Apple Silicon prefill GEMM kernel for
/// Row-Quad `DQ3`/`DQ3X` (`fmt_id=1`), `DQ5` (`fmt_id=3`), and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_4sg_bk64_metal_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 128 threads = 16 Row-Quads x 2 full 32-elem blocks x 4 rows-in-quad:
    // each thread loads scales[base] and plane_b1[base] ONCE per 32 weights (2x fewer loads!).
    let r_in_q = tid & 3usize;
    let blk_sub = (tid >> 2usize) & 1usize;
    let rq_local = tid >> 3usize;
    let w_r = rq_local * 4usize + r_in_q;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let sh_w_off_v4 = w_r * 18usize + blk_sub * 8usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk_pair in 0..k_pairs {
        let k_vec_base = blk_pair * 16usize + x_kv;
        let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let dst_v4 = m * 18usize + x_kv;
            if gb < batch_u {
                let xv0 = x_rot[gb * vec4_cols + k_vec_base];
                let xv1 = x_rot[gb * vec4_cols + k_vec_base + 8usize];
                let mut h0 = Vector::<f16, Const<4>>::empty();
                let mut h1 = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for c in 0..4usize {
                    h0.insert(c, f16::cast_from(xv0.extract(c)));
                    h1.insert(c, f16::cast_from(xv1.extract(c)));
                }
                sh_x_v4[dst_v4] = h0;
                sh_x_v4[dst_v4 + 8usize] = h1;
            } else {
                let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
                sh_x_v4[dst_v4] = z;
                sh_x_v4[dst_v4 + 8usize] = z;
            }
        }

        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let base = rq * bpr + blk;
            let half_s = 0.5f32 * unpack_ue5m3(scales[base] >> sc_sh);
            if comptime!(fmt_id == 1u32) {
                let w1_full = plane_b[base * 4usize + r_in_q];
                #[unroll]
                for half in 0..2usize {
                    let w2 = plane_a[(base * 2usize + half) * 4usize + r_in_q];
                    let w1 = w1_full >> ((half * 16usize) as u32);
                    #[unroll]
                    for q in 0..4usize {
                        let mut v = Vector::<f16, Const<4>>::empty();
                        #[unroll]
                        for j in 0..4usize {
                            let idx = q * 4usize + j;
                            let u2 = (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 2u32)
                                | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                            let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388615.0f32) * half_s;
                            v.insert(j, f16::cast_from(w));
                        }
                        sh_w_v4[sh_w_off_v4 + half * 4usize + q] = v;
                    }
                }
            } else if comptime!(fmt_id == 3u32) {
                let w1_full = plane_b[base * 4usize + r_in_q];
                #[unroll]
                for chunk in 0..4usize {
                    let w4 = plane_a[(base * 4usize + chunk) * 4usize + r_in_q];
                    let w1_c = w1_full >> ((chunk * 8usize) as u32);
                    #[unroll]
                    for q in 0..2usize {
                        let mut v = Vector::<f16, Const<4>>::empty();
                        #[unroll]
                        for j in 0..4usize {
                            let loc = q * 4usize + j;
                            let u2 = (((w4 >> ((loc * 4usize) as u32)) & 15u32) << 2u32)
                                | (((w1_c >> (loc as u32)) & 1u32) << 1u32);
                            let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                            v.insert(j, f16::cast_from(w));
                        }
                        sh_w_v4[sh_w_off_v4 + chunk * 2usize + q] = v;
                    }
                }
            } else {
                #[unroll]
                for half in 0..2usize {
                    let w2 = plane_b[(base * 2usize + half) * 4usize + r_in_q];
                    #[unroll]
                    for c_sub in 0..2usize {
                        let chunk = half * 2usize + c_sub;
                        let w4 = plane_a[(base * 4usize + chunk) * 4usize + r_in_q];
                        let w2_c = w2 >> ((c_sub * 16usize) as u32);
                        #[unroll]
                        for q in 0..2usize {
                            let mut v = Vector::<f16, Const<4>>::empty();
                            #[unroll]
                            for j in 0..4usize {
                                let loc = q * 4usize + j;
                                let u2 = (((w4 >> ((loc * 4usize) as u32)) & 15u32) << 3u32)
                                    | (((w2_c >> ((loc * 2usize) as u32)) & 3u32) << 1u32);
                                let w =
                                    (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                                v.insert(j, f16::cast_from(w));
                            }
                            sh_w_v4[sh_w_off_v4 + chunk * 2usize + q] = v;
                        }
                    }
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

        cmma8_64x64_step_bk64_4sg(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20, &c21, &c22, &c23,
            &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

// ============================================================================
// High-occupancy 4-simdgroup (`128t`, `6.625 KiB <= 32 KiB`, 4 TGs/core) `64x16x32`
// batched-decode kernels (`9 <= batch <= 16`) for `DQ4` & Row-Quad `DQ3`/`DQ5`/`DQ6`.
