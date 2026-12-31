use super::*;

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) step: 14.5 KiB shmem, halves barriers.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_64x32_4sg_step_bk64(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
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
    #[unroll]
    for k_sub in 0..8usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
        cmma::load(
            &mut a1,
            sh_x.slice(8usize * 72usize + k_off, 2304usize),
            72u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(16usize * 72usize + k_off, 2304usize),
            72u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(24usize * 72usize + k_off, 2304usize),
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

        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a2, &b0, c20, c20);
        cmma::execute(&a3, &b0, c30, c30);

        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
        cmma::execute(&a2, &b1, c21, c21);
        cmma::execute(&a3, &b1, c31, c31);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_cmma8_gate_up_swiglu_tile(
    sh_out_g: &mut Shared<[f32]>,
    sh_out_u: &mut Shared<[f32]>,
    out: &mut [f32],
    gm_mat: &cmma::Matrix<f32>,
    um_mat: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out_g.slice_mut(sh_base, sh_base + 64usize),
        gm_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out_u.slice_mut(sh_base, sh_base + 64usize),
        um_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut idx = lane;
    while idx < 64usize {
        let gm = b_tile + (idx / 8usize);
        let gn = r_tile + (idx % 8usize);
        if gm < batch_u && gn < rows_u {
            let gv = sh_out_g[sh_base + idx];
            let uv = sh_out_u[sh_base + idx];
            out[gm * rows_u + gn] = (gv / (1.0f32 + f32::exp(-gv))) * uv;
        }
        idx += 32usize;
    }
    sync_plane();
}

/// 4-simdgroup (`128t`, `15.5 KiB` shmem) fused `Q4_K` SoA Gate + Up + SwiGLU (`32` rows × `32` batch, `BK=64`).
/// Eliminates the intermediate `gate` and `up` DRAM round-trips and loads `sh_x` once per pair.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_cmma8_gate_up_swiglu_4sg_bk64_metal_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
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
    let r_base = (swz % n_tiles) * 32usize;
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
    let mut sh_out_g = Shared::<[f32]>::new_slice(256usize);
    let mut sh_out_u = Shared::<[f32]>::new_slice(256usize);

    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u3 = cmma::Matrix::<f32>::from_value(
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
    let mut bg = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut bu = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    let is_up = tid >= 64usize;
    let lt = tid & 63usize;
    let w_r = lt / 2usize;
    let w_kc = lt % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = (select(is_up, 32usize, 0usize) + w_r) * 72usize + w_kc * 16usize;
    let g_row_off = (p * 8usize) * 72usize;
    let u_row_off = (32usize + p * 8usize) * 72usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        cmma8_load_x_32x64_128t(
            x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let q_idx = gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_kc;
        let qv = if row_valid {
            if is_up { u_qs[q_idx] } else { g_qs[q_idx] }
        } else {
            Vector::new(0u32)
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                let sm_off = gr * sm_row + sb * 5usize;
                if is_up {
                    unpack_q4k_compact_chunk(u_scales_mins, sm_off, chunk)
                } else {
                    unpack_q4k_compact_chunk(g_scales_mins, sm_off, chunk)
                }
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let (sm0, sm1) = if is_up {
                    (u_scales_mins[sm_off], u_scales_mins[sm_off + 1usize])
                } else {
                    (g_scales_mins[sm_off], g_scales_mins[sm_off + 1usize])
                };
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
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
            cmma::load(
                &mut a1,
                sh_x.slice(8usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(16usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(24usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(&mut bg, sh_w.slice(g_row_off + k_off, 4608usize), 72u32);
            cmma::load(&mut bu, sh_w.slice(u_row_off + k_off, 4608usize), 72u32);

            cmma::execute(&a0, &bg, &g0, &g0);
            cmma::execute(&a1, &bg, &g1, &g1);
            cmma::execute(&a2, &bg, &g2, &g2);
            cmma::execute(&a3, &bg, &g3, &g3);
            cmma::execute(&a0, &bu, &u0, &u0);
            cmma::execute(&a1, &bu, &u1, &u1);
            cmma::execute(&a2, &bu, &u2, &u2);
            cmma::execute(&a3, &bu, &u3, &u3);
        }
        sync_cube();
    }

    let sh_base = p * 64usize;
    let r_tile = r_base + p * 8usize;
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g0,
        &u0,
        sh_base,
        lane,
        b_base,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g1,
        &u1,
        sh_base,
        lane,
        b_base + 8usize,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g2,
        &u2,
        sh_base,
        lane,
        b_base + 16usize,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g3,
        &u3,
        sh_base,
        lane,
        b_base + 24usize,
        r_tile,
        batch_u,
        rows_u,
    );
}
