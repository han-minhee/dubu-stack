use super::*;

#[inline]
pub(crate) fn can_use_xmx(dev: &Device) -> bool {
    !dev.supports_cmma_f16_f32
        && dev.supports_cmma_xmx_f16_f32
        && dev.profile.max_shared_mem_bytes >= 16 * 1024
        && dev.plane_size_min >= 16
}

#[inline]
pub(crate) fn can_use_xmx_256t_pad0(dev: &Device) -> bool {
    dev.profile.family == crate::core::TargetFamily::IntelGpu
        && (dev.profile.plane_dim == 16 || dev.profile.plane_dim == 32)
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
}

/// Whether discrete Intel Arc (`B580`/`B570` Xe2, `A770` Alchemist, future `Xe4` discrete with
/// `>= 64 KiB` SLM and large L2/VRAM BW) should promote Row-Quad / `U_PROG24` XMX GEMM to
/// `BK=64, CubeDim=256` (`20 KiB` SLM), while Core Ultra iGPUs keep `BK=32, CubeDim=128` (`12 KiB` SLM).
#[inline]
pub(crate) fn can_use_xmx_rq_bk64_256t(dev: &Device, cols: usize) -> bool {
    dev.profile.family == crate::core::TargetFamily::IntelGpu
        && cols.is_multiple_of(64)
        && (dev.profile.plane_dim == 16 || dev.profile.plane_dim == 32)
        && ((!dev.profile.unified_memory && dev.profile.max_shared_mem_bytes >= 64 * 1024)
            || std::env::var_os("DUBU_INTEL_RQ_XMX_BK64").is_some())
        && std::env::var_os("DUBU_INTEL_RQ_XMX_BK32").is_none()
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_load_x_bm_64_pad0(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    #[comptime] bm: usize,
    #[comptime] n_threads: usize,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let row_step = comptime!(n_threads / 16usize);
    let n_passes = comptime!(bm / row_step);
    #[unroll]
    for pass in 0..n_passes {
        let m = pass * row_step + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 64usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_load_x_64x64_pad0(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    #[comptime] n_threads: usize,
) {
    cmma_xmx_load_x_bm_64_pad0(
        x, sh_x, tid, k_blk, b_base, batch_u, vec4_cols, x_scale, 64usize, n_threads,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_step_bm_bk64_256t(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
) {
    // Dynamic M-tile specialization keeping all planes active:
    // - bm=64: SIMD32 4x2 (16x32, c0..c3), SIMD16 8x2 (8x32, c0..c1)
    // - bm=32: SIMD32 4x2 (8x32, c0..c1),  SIMD16 4x4 (8x16, c0)
    // - bm=16: SIMD32 2x4 (8x16, c0),      SIMD16 p<8 2x4 (dispatch routes SIMD16 bm=16 to 128t)
    const SH64_P0: usize = 4096usize;
    let sh_x_len = comptime!(bm * 64usize);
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
    if bm == 64usize {
        let x_base = if two_m {
            (p / 2usize) * 16usize * 64usize
        } else {
            (p / 2usize) * 8usize * 64usize
        };
        let w_base = (p % 2usize) * 32usize * 64usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), 64u32);
            if two_m {
                cmma::load(
                    &mut a1,
                    sh_x.slice(x_base + 8usize * 64usize + k_off, sh_x_len),
                    64u32,
                );
            }
            cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_P0), 64u32);
            cmma::load(
                &mut b1,
                sh_w.slice(w_base + 16usize * 64usize + k_off, SH64_P0),
                64u32,
            );
            cmma::execute(&a0, &b0, c0, c0);
            cmma::execute(&a0, &b1, c1, c1);
            if two_m {
                cmma::execute(&a1, &b0, c2, c2);
                cmma::execute(&a1, &b1, c3, c3);
            }
        }
    } else if bm == 32usize {
        if two_m {
            let x_base = (p / 2usize) * 8usize * 64usize;
            let w_base = (p % 2usize) * 32usize * 64usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), 64u32);
                cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_P0), 64u32);
                cmma::load(
                    &mut b1,
                    sh_w.slice(w_base + 16usize * 64usize + k_off, SH64_P0),
                    64u32,
                );
                cmma::execute(&a0, &b0, c0, c0);
                cmma::execute(&a0, &b1, c1, c1);
            }
        } else {
            let x_base = (p / 4usize) * 8usize * 64usize;
            let w_base = (p % 4usize) * 16usize * 64usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), 64u32);
                cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_P0), 64u32);
                cmma::execute(&a0, &b0, c0, c0);
            }
        }
    } else if two_m || p < 8usize {
        let x_base = (p / 4usize) * 8usize * 64usize;
        let w_base = (p % 4usize) * 16usize * 64usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, sh_x_len), 64u32);
            cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_P0), 64u32);
            cmma::execute(&a0, &b0, c0, c0);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn cmma_xmx_step_bk64_256t_2x2(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    #[comptime] two_m: bool,
) {
    cmma_xmx_step_bm_bk64_256t(sh_x, sh_w, c0, c1, c2, c3, p, 64usize, two_m);
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_bm_2x2_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
) {
    if bm == 64usize {
        let m0 = if two_m {
            b_base + (p / 2usize) * 16usize
        } else {
            b_base + (p / 2usize) * 8usize
        };
        let n0 = r_base + (p % 2usize) * 32usize;
        if two_m {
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
            store_xmx_tile(
                sh_out,
                out,
                c1,
                p,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            store_xmx_tile(
                sh_out,
                out,
                c2,
                p,
                lane,
                plane_dim,
                m0 + 8usize,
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
                m0 + 8usize,
                n0 + 16usize,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        } else {
            // SIMD16 (16 planes): two-wave epilogue reusing 8 x 128-f32 slots in `sh_out`.
            if p < 8usize {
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
                store_xmx_tile(
                    sh_out,
                    out,
                    c1,
                    p,
                    lane,
                    plane_dim,
                    m0,
                    n0 + 16usize,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
            }
            sync_cube();
            if p >= 8usize {
                let slot = p - 8usize;
                store_xmx_tile(
                    sh_out,
                    out,
                    c0,
                    slot,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
                store_xmx_tile(
                    sh_out,
                    out,
                    c1,
                    slot,
                    lane,
                    plane_dim,
                    m0,
                    n0 + 16usize,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
            }
        }
    } else if bm == 32usize {
        if two_m {
            let m0 = b_base + (p / 2usize) * 8usize;
            let n0 = r_base + (p % 2usize) * 32usize;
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
            store_xmx_tile(
                sh_out,
                out,
                c1,
                p,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        } else {
            let m0 = b_base + (p / 4usize) * 8usize;
            let n0 = r_base + (p % 4usize) * 16usize;
            if p < 8usize {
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
            }
            sync_cube();
            if p >= 8usize {
                store_xmx_tile(
                    sh_out,
                    out,
                    c0,
                    p - 8usize,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    inv_x_scale,
                );
            }
        }
    } else if two_m || p < 8usize {
        let m0 = b_base + (p / 4usize) * 8usize;
        let n0 = r_base + (p % 4usize) * 16usize;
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
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn store_xmx_2x2_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] two_m: bool,
) {
    store_xmx_bm_2x2_tiles(
        sh_out,
        out,
        c0,
        c1,
        c2,
        c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        64usize,
        two_m,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn load_q4k_direct_tile_64x64_pad0(
    raw_v4: &[Vector<u32, Const<4>>],
    sh_w: &mut Shared<[f16]>,
    w_r: usize,
    half: usize,
    r_base: usize,
    rows_u: usize,
    row_stride_v4: usize,
    blk: usize,
) {
    let gr = r_base + w_r;
    let valid = gr < rows_u;
    let sb = blk / 4usize;
    let chunk = blk % 4usize;
    let rb = gr * row_stride_v4;
    let sb_off = sb * 9usize;
    let q_off = sb_off + 1usize + chunk * 2usize + half;
    let hdr = if valid {
        raw_v4[rb + sb_off]
    } else {
        Vector::new(0u32)
    };
    let qv = if valid {
        raw_v4[rb + q_off]
    } else {
        Vector::new(0u32)
    };
    let dm = unpack_f16_pair(hdr.extract(0usize));
    let d = dm.extract(0usize);
    let dmin = dm.extract(1usize);
    let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
        hdr.extract(1usize),
        hdr.extract(2usize),
        hdr.extract(3usize),
        chunk,
    );
    let dd0 = d * f32::cast_from(sc0);
    let mm0 = dmin * f32::cast_from(m0);
    let dd1 = d * f32::cast_from(sc1);
    let mm1 = dmin * f32::cast_from(m1);
    let row_base = w_r * 64usize + half * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        let b0 = qw & 0xFFu32;
        let b1 = (qw >> 8u32) & 0xFFu32;
        let b2 = (qw >> 16u32) & 0xFFu32;
        let b3 = (qw >> 24u32) & 0xFFu32;
        let off = row_base + wi * 4usize;
        sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * dd0 - mm0);
        let off_hi = off + 32usize;
        sh_w[off_hi] = f16::cast_from(f32::cast_from(b0 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 1usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 2usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 3usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * dd1 - mm1);
    }
}

/// Intel Xe3 `64x64x64` XMX GEMM for raw GGML `Q4_K` (`CubeDim=256`, `20 KiB` SLM -> `2 WGs/core`).
/// Overlaps `X` (`tid 0..128`) and `W` (`tid 128..256`) loads with zero wave divergence.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_direct_xmx_64x64_bk64_256t_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * bm;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * 64usize));
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_bm_64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            load_q4k_direct_tile_64x64_pad0(
                raw_v4,
                &mut sh_w,
                wt / 2usize,
                wt % 2usize,
                r_base,
                rows_u,
                row_stride_v4,
                blk,
            );
        }
        sync_cube();
        cmma_xmx_step_bm_bk64_256t(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, bm, two_m);
        sync_cube();
    }
    store_xmx_bm_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        bm,
        two_m,
    );
}

/// Fused Intel Xe3 Gate+Up+SwiGLU `64x64x32` (`CubeDim=256`, `16 KiB` SLM -> `3 WGs/core`, `2-sync`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk32_256t_kernel(
    g_raw: &[Vector<u32, Const<4>>],
    u_raw: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;
    const SH32_P0: usize = 2048usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_g = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_u = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 4usize;
    let w_kw = tid % 4usize;
    let is_hi = (w_kw & 2usize) != 0usize;
    let sub_w = w_kw & 1usize;
    let x_base = (p / 2usize) * 16usize * 32usize;
    let w_base = (p % 2usize) * 32usize * 32usize;

    for blk in 0..k_tiles {
        let sb = blk / 8usize;
        let in_sb = blk % 8usize;
        let chunk = in_sb / 2usize;
        let is_hi_nib = (in_sb & 1usize) != 0usize;
        let sb_off = sb * 9usize;
        let q_off = sb_off + 1usize + chunk * 2usize + select(is_hi, 1usize, 0usize);

        #[unroll]
        for pass in 0..2usize {
            let m = pass * 32usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 8usize + x_kv]
            } else {
                Vector::new(0.0f32)
            };
            let off = m * 32usize + x_kv * 4usize;
            sh_x[off] = f16::cast_from(xv.extract(0usize));
            sh_x[off + 1usize] = f16::cast_from(xv.extract(1usize));
            sh_x[off + 2usize] = f16::cast_from(xv.extract(2usize));
            sh_x[off + 3usize] = f16::cast_from(xv.extract(3usize));
        }

        let gr = r_base + w_r;
        let valid = gr < rows_u;
        let rb = gr * row_stride_v4;
        let gh = if valid {
            g_raw[rb + sb_off]
        } else {
            Vector::new(0u32)
        };
        let gq = if valid {
            g_raw[rb + q_off]
        } else {
            Vector::new(0u32)
        };
        let uh = if valid {
            u_raw[rb + sb_off]
        } else {
            Vector::new(0u32)
        };
        let uq = if valid {
            u_raw[rb + q_off]
        } else {
            Vector::new(0u32)
        };
        let gdm = unpack_f16_pair(gh.extract(0usize));
        let udm = unpack_f16_pair(uh.extract(0usize));
        let (gs0, gm0, gs1, gm1) = decode_q4k_direct_scales_gemm(
            gh.extract(1usize),
            gh.extract(2usize),
            gh.extract(3usize),
            chunk,
        );
        let (us0, um0, us1, um1) = decode_q4k_direct_scales_gemm(
            uh.extract(1usize),
            uh.extract(2usize),
            uh.extract(3usize),
            chunk,
        );
        let gd = gdm.extract(0usize) * f32::cast_from(select(is_hi_nib, gs1, gs0));
        let gm = gdm.extract(1usize) * f32::cast_from(select(is_hi_nib, gm1, gm0));
        let ud = udm.extract(0usize) * f32::cast_from(select(is_hi_nib, us1, us0));
        let um = udm.extract(1usize) * f32::cast_from(select(is_hi_nib, um1, um0));
        let nib_sh = select(is_hi_nib, 4u32, 0u32);
        let off_w = w_r * 32usize + w_kw * 8usize;
        #[unroll]
        for wi in 0..2usize {
            let gw = select(sub_w == 0usize, gq.extract(wi), gq.extract(2usize + wi));
            let uw = select(sub_w == 0usize, uq.extract(wi), uq.extract(2usize + wi));
            #[unroll]
            for bi in 0..4usize {
                let sh = (bi * 8usize) as u32 + nib_sh;
                sh_g[off_w + wi * 4usize + bi] =
                    f16::cast_from(f32::cast_from((gw >> sh) & 0x0Fu32) * gd - gm);
                sh_u[off_w + wi * 4usize + bi] =
                    f16::cast_from(f32::cast_from((uw >> sh) & 0x0Fu32) * ud - um);
            }
        }
        sync_cube();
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
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::load(&mut b0, sh_g.slice(w_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut b1,
                sh_g.slice(w_base + 16usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::execute(&a0, &b0, &g0, &g0);
            cmma::execute(&a0, &b1, &g1, &g1);
            cmma::execute(&a1, &b0, &g2, &g2);
            cmma::execute(&a1, &b1, &g3, &g3);
            cmma::load(&mut b0, sh_u.slice(w_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut b1,
                sh_u.slice(w_base + 16usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::execute(&a0, &b0, &u0, &u0);
            cmma::execute(&a0, &b1, &u1, &u1);
            cmma::execute(&a1, &b0, &u2, &u2);
            cmma::execute(&a1, &b1, &u3, &u3);
        }
        sync_cube();
    }
    let m0 = b_base + (p / 2usize) * 16usize;
    let n0 = r_base + (p % 2usize) * 32usize;
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        lane,
        plane_dim,
        m0,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        lane,
        plane_dim,
        m0,
        n0 + 16usize,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g2,
        &u2,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g3,
        &u3,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0 + 16usize,
        batch_u,
        rows_u,
    );
}
