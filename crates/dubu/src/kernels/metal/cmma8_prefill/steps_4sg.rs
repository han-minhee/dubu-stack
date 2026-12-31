use super::*;

/// Execute `BK=32` (`4 x 8`) step for a 4-simdgroup (`128t`) `64x64` threadgroup where each
/// simdgroup owns a `32 x 32` (`4 x 4` = 16 accumulators) output subtile (`stride = 36`).
/// Achieves `2.00` MMAs per `cmma::load` (`+50%` over `8sg` `4x2`'s `1.33`) while reusing `b0/b1`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmma8_64x64_step_bk32_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    x_buf_off: usize,
    w_buf_off: usize,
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

    let xm_base = x_buf_off + (wm * 32usize) * 36usize;
    let wn_base = w_buf_off + (wn * 32usize) * 36usize;
    let x_end = x_buf_off + 2304usize;
    let w_end = w_buf_off + 2304usize;

    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(xm_base + k_off, x_end), 36u32);
        cmma::load(
            &mut a1,
            sh_x.slice(xm_base + 8usize * 36usize + k_off, x_end),
            36u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(xm_base + 16usize * 36usize + k_off, x_end),
            36u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(xm_base + 24usize * 36usize + k_off, x_end),
            36u32,
        );

        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, w_end), 36u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 36usize + k_off, w_end),
            36u32,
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
            sh_w.slice(wn_base + 16usize * 36usize + k_off, w_end),
            36u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 24usize * 36usize + k_off, w_end),
            36u32,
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_one_8x8_tile_4sg(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p_off: usize,
    lane: usize,
    gm0: usize,
    gn0: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out.slice_mut(p_off, p_off + 64usize),
        c,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..2usize {
        let idx = lane + e * 32usize;
        let gm = gm0 + (idx / 8usize);
        let gn = gn0 + (idx & 7usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[p_off + idx];
        }
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_cmma8_64x64_4sg_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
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
    p: usize,
    lane: usize,
    gm0: usize,
    gn0: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let p_off = p * 64usize;
    store_one_8x8_tile_4sg(sh_out, out, c00, p_off, lane, gm0, gn0, batch_u, rows_u);
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c01,
        p_off,
        lane,
        gm0,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c02,
        p_off,
        lane,
        gm0,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c03,
        p_off,
        lane,
        gm0,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c10,
        p_off,
        lane,
        gm0 + 8usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c11,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c12,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c13,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c20,
        p_off,
        lane,
        gm0 + 16usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c21,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c22,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c23,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c30,
        p_off,
        lane,
        gm0 + 24usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c31,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c32,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c33,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_x_64x32_half4(
    x_rot: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    x_v4_buf_off: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    blk: usize,
    x_r0: usize,
    x_kv: usize,
) {
    let k_vec = blk * 8usize + x_kv;
    let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let dst_v4 = x_v4_buf_off + m * 9usize + x_kv;
        if gb < batch_u {
            let xv = x_rot[gb * vec4_cols + k_vec];
            let mut h = Vector::<f16, Const<4>>::empty();
            #[unroll]
            for c in 0..4usize {
                h.insert(c, f16::cast_from(xv.extract(c)));
            }
            sh_x_v4[dst_v4] = h;
        } else {
            sh_x_v4[dst_v4] = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_w_uprog24_64x32_half4(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_v4_buf_off: usize,
    row_valid: bool,
    rq: usize,
    bpr: usize,
    sc_sh: u32,
    row_off: usize,
    blk: usize,
    half: usize,
    sh_w_off_v4: usize,
) {
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if row_valid {
        let half_s = 0.5f32 * unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
        let bp = row_off + blk * 2usize + half;
        let hv = plane_hi[bp];
        let lv = plane_lo[bp];
        #[unroll]
        for q in 0..4usize {
            let mut v = Vector::<f16, Const<4>>::empty();
            #[unroll]
            for j in 0..4usize {
                let sh = ((q * 4usize + j) * 2usize) as u32;
                // Bit-exact centered 2*u - 15 via IEEE magic constant (8388608 + 2*u - 8388623).
                let u2 = (((hv >> sh) & 3u32) << 3u32) | (((lv >> sh) & 3u32) << 1u32);
                let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388623.0f32) * half_s;
                v.insert(j, f16::cast_from(w));
            }
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        #[unroll]
        for q in 0..4usize {
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = z;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_w_rq_64x32_half4(
    plane_a: &[u32],
    plane_b: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_v4_buf_off: usize,
    row_valid: bool,
    rq: usize,
    r_in_q: usize,
    bpr: usize,
    sc_sh: u32,
    half: usize,
    half_bit_sh: u32,
    blk: usize,
    sh_w_off_v4: usize,
    #[comptime] fmt_id: u32,
) {
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if row_valid {
        let base = rq * bpr + blk;
        let half_s = 0.5f32 * unpack_ue5m3(scales[base] >> sc_sh);
        if comptime!(fmt_id == 1u32) {
            let w2 = plane_a[(base * 2usize + half) * 4usize + r_in_q];
            let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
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
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
        } else if comptime!(fmt_id == 3u32) {
            let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
            let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
            let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let idx = q * 4usize + j;
                    let u2 = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 2u32)
                        | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let loc = q * 4usize + j;
                    let idx = 8usize + loc;
                    let u2 = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 2u32)
                        | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + 2usize + q] = v;
            }
        } else {
            let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
            let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
            let w2 = plane_b[(base * 2usize + half) * 4usize + r_in_q];
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let idx = q * 4usize + j;
                    let u2 = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 3u32)
                        | (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let loc = q * 4usize + j;
                    let idx = 8usize + loc;
                    let u2 = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 3u32)
                        | (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + 2usize + q] = v;
            }
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        #[unroll]
        for q in 0..4usize {
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = z;
        }
    }
}
