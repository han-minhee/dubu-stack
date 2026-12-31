use super::*;

/// 4-simdgroup (`128t`, `10.0 KiB <= 32 KiB`, `3` concurrent TGs/core!) `64x64x32` (`4x4` CMMA,
/// `2.00` MMA/load) Apple Silicon prefill GEMM kernel for `U_PROG24` (`DQ4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x64_4sg_bk32_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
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

    let w_r = tid >> 1usize;
    let half = tid & 1usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let sh_w_off_v4 = w_r * 9usize + half * 4usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk in 0..bpr {
        stage_x_64x32_half4(
            x_rot, &mut sh_x, 0usize, b_base, batch_u, vec4_cols, blk, x_r0, x_kv,
        );
        stage_w_uprog24_64x32_half4(
            plane_hi,
            plane_lo,
            scales,
            &mut sh_w,
            0usize,
            row_valid,
            rq,
            bpr,
            sc_sh,
            row_off,
            blk,
            half,
            sh_w_off_v4,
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

/// Execute `BK=64` (`8 x 8` = 128 MMAs per barrier pair) step for a 4-simdgroup (`128t`) `64x64`
/// threadgroup (`stride = 72`, `sh_len = 4608`, `4x4` = 16 accumulators/simdgroup, `2.00` MMA/load).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmma8_64x64_step_bk64_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c02: &cmma::Matrix<f32>,
    c03: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c12: &cmma::Matrix<f32>,
    c13: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c22: &cmma::Matrix<f32>,
    c23: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    c32: &cmma::Matrix<f32>,
    c33: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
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

    let xm_base = (wm * 32usize) * 72usize;
    let wn_base = (wn * 32usize) * 72usize;

    #[unroll]
    for k_sub in 0..8usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(xm_base + k_off, 4608usize), 72u32);
        cmma::load(
            &mut a1,
            sh_x.slice(xm_base + 8usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(xm_base + 16usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(xm_base + 24usize * 72usize + k_off, 4608usize),
            72u32,
        );

        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, 4608usize), 72u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a2, &b0, c20, c20);
        cmma::execute(&a3, &b0, c30, c30);
        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
        cmma::execute(&a2, &b1, c21, c21);
        cmma::execute(&a3, &b1, c31, c31);

        cmma::load(
            &mut b0,
            sh_w.slice(wn_base + 16usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 24usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::execute(&a0, &b0, c02, c02);
        cmma::execute(&a1, &b0, c12, c12);
        cmma::execute(&a2, &b0, c22, c22);
        cmma::execute(&a3, &b0, c32, c32);
        cmma::execute(&a0, &b1, c03, c03);
        cmma::execute(&a1, &b1, c13, c13);
        cmma::execute(&a2, &b1, c23, c23);
        cmma::execute(&a3, &b1, c33, c33);
    }
}

/// 4-simdgroup (`128t`, `19.0 KiB <= 32 KiB`) `64x64x64` (`BK=64`, `4x4` CMMA, `128` MMAs/step,
/// `2.00` MMA/load, 64-bit `uint2` weight loads, `2x` fewer `scales` loads) Apple Silicon prefill
/// GEMM kernel for `U_PROG24` (`DQ4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x64_4sg_bk64_metal_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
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

    // 128 threads = 64 rows x 2 full 32-element blocks (each thread loads 1 uint2 hi + 1 uint2 lo + 1 scale).
    let w_r = tid >> 1usize;
    let blk_sub = tid & 1usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_blk_off = if row_valid { gr * bpr } else { 0usize };
    let sh_w_off_v4 = w_r * 18usize + blk_sub * 8usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk_pair in 0..k_pairs {
        // Stage X[64 x 64] via 128-bit float4 loads -> 64-bit half4 threadgroup stores.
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

        // Stage W[64 x 64]: 1 thread decodes 1 full 32-elem block (1 scale, 1 uint2 hi, 1 uint2 lo).
        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let half_s = 0.5f32 * unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let h_pair = plane_hi[row_blk_off + blk];
            let l_pair = plane_lo[row_blk_off + blk];
            #[unroll]
            for half in 0..2usize {
                let hv = h_pair.extract(half);
                let lv = l_pair.extract(half);
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let sh = ((q * 4usize + j) * 2usize) as u32;
                        let u2 = (((hv >> sh) & 3u32) << 3u32) | (((lv >> sh) & 3u32) << 1u32);
                        let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388623.0f32) * half_s;
                        v.insert(j, f16::cast_from(w));
                    }
                    sh_w_v4[sh_w_off_v4 + half * 4usize + q] = v;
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
