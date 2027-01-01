use super::*;

#[cube]
pub(in crate::kernels::gemm) fn cmma_xmx_load_x_bm_32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    #[comptime] bm: usize,
) {
    // 128 threads x (bm/16) passes = (bm * 8) vec4 (bm rows x 32 cols).
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let n_passes = comptime!(bm / 16usize);
    #[unroll]
    for pass in 0..n_passes {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * LDK32 + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
pub(crate) fn cmma_xmx_load_x_64x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    cmma_xmx_load_x_bm_32(
        x, sh_x, tid, k_blk, b_base, batch_u, vec4_cols, x_scale, 64usize,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_step_bm_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    #[comptime] bm: usize,
) {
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
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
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
    let sh_x_len = comptime!(bm * LDK32);
    let wm = p / 4usize;
    let wn = p % 4usize;
    let two_m = n_planes < 8usize;
    let half_bm = comptime!(bm / 2usize);
    let x_base = wm * half_bm * LDK32;
    let w_base = wn * 16usize * LDK32;

    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH32_LEN), LDK32_U32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), LDK32_U32);
        cmma::execute(&a0, &b0, c0, c0);
        if bm >= 32usize {
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * LDK32 + k_off, sh_x_len),
                LDK32_U32,
            );
            cmma::execute(&a1, &b0, c1, c1);
            if bm == 64usize {
                cmma::load(
                    &mut a2,
                    sh_x.slice(x_base + 16usize * LDK32 + k_off, sh_x_len),
                    LDK32_U32,
                );
                cmma::load(
                    &mut a3,
                    sh_x.slice(x_base + 24usize * LDK32 + k_off, sh_x_len),
                    LDK32_U32,
                );
                cmma::execute(&a2, &b0, c2, c2);
                cmma::execute(&a3, &b0, c3, c3);
                if two_m {
                    let x2 = 32usize * LDK32 + k_off;
                    cmma::load(&mut a0, sh_x.slice(x2, sh_x_len), LDK32_U32);
                    cmma::load(
                        &mut a1,
                        sh_x.slice(x2 + 8usize * LDK32, sh_x_len),
                        LDK32_U32,
                    );
                    cmma::load(
                        &mut a2,
                        sh_x.slice(x2 + 16usize * LDK32, sh_x_len),
                        LDK32_U32,
                    );
                    cmma::load(
                        &mut a3,
                        sh_x.slice(x2 + 24usize * LDK32, sh_x_len),
                        LDK32_U32,
                    );
                    cmma::execute(&a0, &b0, c4, c4);
                    cmma::execute(&a1, &b0, c5, c5);
                    cmma::execute(&a2, &b0, c6, c6);
                    cmma::execute(&a3, &b0, c7, c7);
                }
            } else if two_m {
                cmma::load(
                    &mut a2,
                    sh_x.slice(x_base + 16usize * LDK32 + k_off, sh_x_len),
                    LDK32_U32,
                );
                cmma::load(
                    &mut a3,
                    sh_x.slice(x_base + 24usize * LDK32 + k_off, sh_x_len),
                    LDK32_U32,
                );
                cmma::execute(&a2, &b0, c2, c2);
                cmma::execute(&a3, &b0, c3, c3);
            }
        } else if two_m {
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * LDK32 + k_off, sh_x_len),
                LDK32_U32,
            );
            cmma::execute(&a1, &b0, c1, c1);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma_xmx_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
) {
    cmma_xmx_step_bm_bk32(
        sh_x, sh_w, c0, c1, c2, c3, c4, c5, c6, c7, p, n_planes, 64usize,
    );
}

#[cube]
pub(in crate::kernels::gemm) fn cmma_xmx_load_x_bm_64(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    #[comptime] bm: usize,
) {
    // 128 threads x (bm/8) passes = (bm * 16) vec4 (bm rows x 64 cols).
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let n_passes = comptime!(bm / 8usize);
    #[unroll]
    for pass in 0..n_passes {
        let m = pass * 8usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * LDK64 + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_step_bm_bk64(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    #[comptime] bm: usize,
) {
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
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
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
    let sh_x_len = comptime!(bm * LDK64);
    let wm = p / 4usize;
    let wn = p % 4usize;
    let two_m = n_planes < 8usize;
    let half_bm = comptime!(bm / 2usize);
    let x_base = wm * half_bm * LDK64;
    let w_base = wn * 16usize * LDK64;

    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_LEN), LDK64_U32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), LDK64_U32);
        cmma::execute(&a0, &b0, c0, c0);
        if bm >= 32usize {
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * LDK64 + k_off, sh_x_len),
                LDK64_U32,
            );
            cmma::execute(&a1, &b0, c1, c1);
            if bm == 64usize {
                cmma::load(
                    &mut a2,
                    sh_x.slice(x_base + 16usize * LDK64 + k_off, sh_x_len),
                    LDK64_U32,
                );
                cmma::load(
                    &mut a3,
                    sh_x.slice(x_base + 24usize * LDK64 + k_off, sh_x_len),
                    LDK64_U32,
                );
                cmma::execute(&a2, &b0, c2, c2);
                cmma::execute(&a3, &b0, c3, c3);
                if two_m {
                    let x2 = 32usize * LDK64 + k_off;
                    cmma::load(&mut a0, sh_x.slice(x2, sh_x_len), LDK64_U32);
                    cmma::load(
                        &mut a1,
                        sh_x.slice(x2 + 8usize * LDK64, sh_x_len),
                        LDK64_U32,
                    );
                    cmma::load(
                        &mut a2,
                        sh_x.slice(x2 + 16usize * LDK64, sh_x_len),
                        LDK64_U32,
                    );
                    cmma::load(
                        &mut a3,
                        sh_x.slice(x2 + 24usize * LDK64, sh_x_len),
                        LDK64_U32,
                    );
                    cmma::execute(&a0, &b0, c4, c4);
                    cmma::execute(&a1, &b0, c5, c5);
                    cmma::execute(&a2, &b0, c6, c6);
                    cmma::execute(&a3, &b0, c7, c7);
                }
            } else if two_m {
                cmma::load(
                    &mut a2,
                    sh_x.slice(x_base + 16usize * LDK64 + k_off, sh_x_len),
                    LDK64_U32,
                );
                cmma::load(
                    &mut a3,
                    sh_x.slice(x_base + 24usize * LDK64 + k_off, sh_x_len),
                    LDK64_U32,
                );
                cmma::execute(&a2, &b0, c2, c2);
                cmma::execute(&a3, &b0, c3, c3);
            }
        } else if two_m {
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * LDK64 + k_off, sh_x_len),
                LDK64_U32,
            );
            cmma::execute(&a1, &b0, c1, c1);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_tile(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 128usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut i = lane;
    while i < 128usize {
        let gm = m_tile + (i / 16usize);
        let gn = n_tile + (i % 16usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[sh_base + i] * inv_x_scale;
        }
        i += plane_dim;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_tile_swiglu(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g_mat: &cmma::Matrix<f32>,
    u_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let sh_base = p * 128usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut g_regs = Array::<f32>::new(8usize);
    let mut i = lane;
    let mut k = 0usize;
    while i < 128usize {
        g_regs[k] = sh_out[sh_base + i];
        i += plane_dim;
        k += 1usize;
    }
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    i = lane;
    k = 0usize;
    while i < 128usize {
        let gm = m_tile + (i / 16usize);
        let gn = n_tile + (i % 16usize);
        if gm < batch_u && gn < rows_u {
            let g = g_regs[k];
            let u = sh_out[sh_base + i];
            let sig = 1.0f32 / (1.0f32 + f32::exp(-g));
            out[gm * rows_u + gn] = g * sig * u;
        }
        i += plane_dim;
        k += 1usize;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_bm_64_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] bm: usize,
) {
    let wm = p / 4usize;
    let wn = p % 4usize;
    let two_m = n_planes < 8usize;
    let half_bm = comptime!(bm / 2usize);
    let m0 = b_base + wm * half_bm;
    let n0 = r_base + wn * 16usize;
    store_xmx_tile(
        sh_out,
        out,
        c0,
        p,
        lane,
        plane_dim,
        m0,
        n0,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    if bm >= 32usize {
        store_xmx_tile(
            sh_out,
            out,
            c1,
            p,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
        if bm == 64usize {
            store_xmx_tile(
                sh_out,
                out,
                c2,
                p,
                lane,
                plane_dim,
                m0 + 16usize,
                n0,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            store_xmx_tile(
                sh_out,
                out,
                c3,
                p,
                lane,
                plane_dim,
                m0 + 24usize,
                n0,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            if two_m {
                let m1 = b_base + 32usize;
                store_xmx_tile(
                    sh_out,
                    out,
                    c4,
                    p,
                    lane,
                    plane_dim,
                    m1,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
                store_xmx_tile(
                    sh_out,
                    out,
                    c5,
                    p,
                    lane,
                    plane_dim,
                    m1 + 8usize,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
                store_xmx_tile(
                    sh_out,
                    out,
                    c6,
                    p,
                    lane,
                    plane_dim,
                    m1 + 16usize,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
                store_xmx_tile(
                    sh_out,
                    out,
                    c7,
                    p,
                    lane,
                    plane_dim,
                    m1 + 24usize,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
            }
        } else if two_m {
            store_xmx_tile(
                sh_out,
                out,
                c2,
                p,
                lane,
                plane_dim,
                m0 + 16usize,
                n0,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            store_xmx_tile(
                sh_out,
                out,
                c3,
                p,
                lane,
                plane_dim,
                m0 + 24usize,
                n0,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        }
    } else if two_m {
        store_xmx_tile(
            sh_out,
            out,
            c1,
            p,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_xmx_64x64_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_xmx_bm_64_tiles(
        sh_out,
        out,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        64usize,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_bm_64_swiglu_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0: &cmma::Matrix<f32>,
    g1: &cmma::Matrix<f32>,
    g2: &cmma::Matrix<f32>,
    g3: &cmma::Matrix<f32>,
    g4: &cmma::Matrix<f32>,
    g5: &cmma::Matrix<f32>,
    g6: &cmma::Matrix<f32>,
    g7: &cmma::Matrix<f32>,
    u0: &cmma::Matrix<f32>,
    u1: &cmma::Matrix<f32>,
    u2: &cmma::Matrix<f32>,
    u3: &cmma::Matrix<f32>,
    u4: &cmma::Matrix<f32>,
    u5: &cmma::Matrix<f32>,
    u6: &cmma::Matrix<f32>,
    u7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] bm: usize,
) {
    let wm = p / 4usize;
    let wn = p % 4usize;
    let two_m = n_planes < 8usize;
    let half_bm = comptime!(bm / 2usize);
    let m0 = b_base + wm * half_bm;
    let n0 = r_base + wn * 16usize;
    store_xmx_tile_swiglu(
        sh_out, out, g0, u0, p, lane, plane_dim, m0, n0, batch_u, rows_u,
    );
    if bm >= 32usize {
        store_xmx_tile_swiglu(
            sh_out,
            out,
            g1,
            u1,
            p,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
        );
        if bm == 64usize {
            store_xmx_tile_swiglu(
                sh_out,
                out,
                g2,
                u2,
                p,
                lane,
                plane_dim,
                m0 + 16usize,
                n0,
                batch_u,
                rows_u,
            );
            store_xmx_tile_swiglu(
                sh_out,
                out,
                g3,
                u3,
                p,
                lane,
                plane_dim,
                m0 + 24usize,
                n0,
                batch_u,
                rows_u,
            );
            if two_m {
                let m1 = b_base + 32usize;
                store_xmx_tile_swiglu(
                    sh_out, out, g4, u4, p, lane, plane_dim, m1, n0, batch_u, rows_u,
                );
                store_xmx_tile_swiglu(
                    sh_out,
                    out,
                    g5,
                    u5,
                    p,
                    lane,
                    plane_dim,
                    m1 + 8usize,
                    n0,
                    batch_u,
                    rows_u,
                );
                store_xmx_tile_swiglu(
                    sh_out,
                    out,
                    g6,
                    u6,
                    p,
                    lane,
                    plane_dim,
                    m1 + 16usize,
                    n0,
                    batch_u,
                    rows_u,
                );
                store_xmx_tile_swiglu(
                    sh_out,
                    out,
                    g7,
                    u7,
                    p,
                    lane,
                    plane_dim,
                    m1 + 24usize,
                    n0,
                    batch_u,
                    rows_u,
                );
            }
        } else if two_m {
            store_xmx_tile_swiglu(
                sh_out,
                out,
                g2,
                u2,
                p,
                lane,
                plane_dim,
                m0 + 16usize,
                n0,
                batch_u,
                rows_u,
            );
            store_xmx_tile_swiglu(
                sh_out,
                out,
                g3,
                u3,
                p,
                lane,
                plane_dim,
                m0 + 24usize,
                n0,
                batch_u,
                rows_u,
            );
        }
    } else if two_m {
        store_xmx_tile_swiglu(
            sh_out,
            out,
            g1,
            u1,
            p,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
        );
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_64x64_swiglu_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0: &cmma::Matrix<f32>,
    g1: &cmma::Matrix<f32>,
    g2: &cmma::Matrix<f32>,
    g3: &cmma::Matrix<f32>,
    g4: &cmma::Matrix<f32>,
    g5: &cmma::Matrix<f32>,
    g6: &cmma::Matrix<f32>,
    g7: &cmma::Matrix<f32>,
    u0: &cmma::Matrix<f32>,
    u1: &cmma::Matrix<f32>,
    u2: &cmma::Matrix<f32>,
    u3: &cmma::Matrix<f32>,
    u4: &cmma::Matrix<f32>,
    u5: &cmma::Matrix<f32>,
    u6: &cmma::Matrix<f32>,
    u7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
) {
    store_xmx_bm_64_swiglu_tiles(
        sh_out, out, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7, p, n_planes,
        lane, plane_dim, b_base, r_base, batch_u, rows_u, 64usize,
    );
}

#[cube]
pub(crate) fn zero_xmx_acc() -> cmma::Matrix<f32> {
    cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    )
}
