use super::*;

/// Intel XMX `8x16x16` GEMM (`64x64x32`, `CubeDim = 128`) for `U_PROG24` (`4.25 bpw`) weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_xmx_64x64_kernel(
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
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();
    let c4 = crate::kernels::gemm::zero_xmx_acc();
    let c5 = crate::kernels::gemm::zero_xmx_acc();
    let c6 = crate::kernels::gemm::zero_xmx_acc();
    let c7 = crate::kernels::gemm::zero_xmx_acc();

    // 128 threads = 64 rows x 2 halves; each half decodes 16 scalar f16 weights.
    let w_r = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let row_off = gr * bpr * 2usize;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off = w_r * 40usize + half * 16usize;

    for blk in 0..bpr {
        crate::kernels::gemm::cmma_xmx_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
            sh_w_off,
        );
        sync_cube();
        crate::kernels::gemm::cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_uprog24_xmx_8x16_slot(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    plane_dim: usize,
    m_glob: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut e = lane;
    while e < 128usize {
        let ot = m_glob + (e / 16usize);
        let orow = n_glob + (e % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + e];
        }
        e += plane_dim;
    }
    sync_plane();
}

/// Intel XMX `8x16x16` discrete-Arc kernel (`BM=64, BN=64, BK=64`, `LDK=64` pad=0, `CubeDim=256`,
/// `20 KiB` SLM) for `U_PROG24` (`cols % 64 == 0`), supporting both SIMD32 (8 planes) and SIMD16 (16 planes).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_xmx_64x64_bk64_256t_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] two_m: bool,
) {
    const SH64: usize = 64usize * 64usize;
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH64);
    let mut sh_w = Shared::<[f16]>::new_slice(SH64);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let w_r = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let row_off = gr * bpr * 2usize;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let w_sh_off = w_r * 64usize + w_k * 16usize;

    let x_base = if two_m {
        (p / 2usize) * 16usize * 64usize
    } else {
        (p / 2usize) * 8usize * 64usize
    };
    let w_base = (p % 2usize) * 32usize * 64usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + x_kv;
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x_rot[gb * vec4_cols + x_vec_base]
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 64usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }
        dequant_uprog24_half_magic(
            plane_hi,
            plane_lo,
            scales,
            &mut sh_w,
            row_valid,
            row_off,
            rq,
            sc_sh,
            bpr,
            blk_base + blk_sub,
            half,
            w_sh_off,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH64), 64u32);
            if two_m {
                cmma::load(
                    &mut a1,
                    sh_x.slice(x_base + 8usize * 64usize + k_off, SH64),
                    64u32,
                );
            }
            cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64), 64u32);
            cmma::load(
                &mut b1,
                sh_w.slice(w_base + 16usize * 64usize + k_off, SH64),
                64u32,
            );
            cmma::execute(&a0, &b0, &c0, &c0);
            cmma::execute(&a0, &b1, &c1, &c1);
            if two_m {
                cmma::execute(&a1, &b0, &c2, &c2);
                cmma::execute(&a1, &b1, &c3, &c3);
            }
        }
        sync_cube();
        blk_base += 2usize;
    }

    let m0 = if two_m {
        b_base + (p / 2usize) * 16usize
    } else {
        b_base + (p / 2usize) * 8usize
    };
    let n0 = r_base + (p % 2usize) * 32usize;
    if two_m {
        let slot = p * 128usize;
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c0,
            slot,
            lane,
            plane_dim,
            m0,
            n0,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c1,
            slot,
            lane,
            plane_dim,
            m0,
            n0 + 16usize,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c2,
            slot,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c3,
            slot,
            lane,
            plane_dim,
            m0 + 8usize,
            n0 + 16usize,
            batch_u,
            rows_u,
        );
    } else {
        if p < 8usize {
            let slot = p * 128usize;
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c0,
                slot,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
            );
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c1,
                slot,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
            );
        }
        sync_cube();
        if p >= 8usize {
            let slot = (p - 8usize) * 128usize;
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c0,
                slot,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
            );
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c1,
                slot,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
            );
        }
    }
}
