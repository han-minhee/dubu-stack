use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn load_q4k_direct_tile_64x64(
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
    let row_base = w_r * LDK64 + half * 16usize;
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

/// Intel XMX `8x16x16` GEMM for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>`), `64x64x64` tile, `CubeDim = 128`.
/// Single pass over all 64 rows (`64 rows x 2 halves`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_direct_xmx_64x64_bk64_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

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

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * LDK64));
    let mut sh_w = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    let w_r = tid / 2usize;
    let half = tid % 2usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_64(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm,
        );
        load_q4k_direct_tile_64x64(
            raw_v4,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bm_bk64(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes, bm,
        );
        sync_cube();
    }

    store_xmx_bm_64_tiles(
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
        bm,
    );
}

/// Fused Intel XMX `8x16x16` Gate + Up + SwiGLU for raw GGML `Q4_K` (`BMx64x64`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk64_kernel(
    g_raw: &[Vector<u32, Const<4>>],
    u_raw: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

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

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * LDK64));
    let mut sh_w = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let g4 = zero_xmx_acc();
    let g5 = zero_xmx_acc();
    let g6 = zero_xmx_acc();
    let g7 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();
    let u4 = zero_xmx_acc();
    let u5 = zero_xmx_acc();
    let u6 = zero_xmx_acc();
    let u7 = zero_xmx_acc();

    let w_r = tid / 2usize;
    let half = tid % 2usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_64(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm,
        );
        load_q4k_direct_tile_64x64(
            g_raw,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bm_bk64(
            &sh_x, &sh_w, &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, p, n_planes, bm,
        );
        sync_cube();
        load_q4k_direct_tile_64x64(
            u_raw,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bm_bk64(
            &sh_x, &sh_w, &u0, &u1, &u2, &u3, &u4, &u5, &u6, &u7, p, n_planes, bm,
        );
        sync_cube();
    }

    store_xmx_bm_64_swiglu_tiles(
        &mut sh_out,
        out,
        &g0,
        &g1,
        &g2,
        &g3,
        &g4,
        &g5,
        &g6,
        &g7,
        &u0,
        &u1,
        &u2,
        &u3,
        &u4,
        &u5,
        &u6,
        &u7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        bm,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn load_q6k_soa_tile_64x32(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_r0: usize,
    w_kc: usize,
    sub_off: usize,
    wi: usize,
    qh_shift_base: u32,
    r_base: usize,
    rows_u: usize,
    n_sub: usize,
    ql_stride: usize,
    k_tiles: usize,
    blk: usize,
) {
    let s_idx = blk * 2usize + s_off_val(sub_off);
    #[unroll]
    for pass in 0..2usize {
        let lr = pass * 32usize + w_r0;
        let gr = r_base + lr;
        let valid = gr < rows_u;
        let sc_w = if valid {
            scales[gr * k_tiles + blk]
        } else {
            0u32
        };
        let d = if sub_off == 0usize {
            unpack_f16_lo(sc_w)
        } else {
            unpack_f16_hi(sc_w)
        };
        let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
        let ql_w = if valid {
            ql[gr * ql_stride + s_idx * 2usize + wi]
        } else {
            0u32
        };
        let sh_off = lr * LDK32 + w_kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
    }
}

/// Intel XMX `8x16x16` GEMM for `Q6_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_soa_xmx_64x64_bk32_kernel(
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
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = cols_u / 32usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    let w_r0 = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q6k_soa_tile_64x32(
            ql,
            qh,
            scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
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

/// Fused Intel XMX `8x16x16` Gate + Up + SwiGLU for `Q6_K` SoA (`64x64x32`, `14 KiB` SLM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_gate_up_swiglu_xmx_64x64_bk32_kernel(
    g_ql: &[u32],
    g_qh: &[u32],
    g_scales: &[u32],
    u_ql: &[u32],
    u_qh: &[u32],
    u_scales: &[u32],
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
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = cols_u / 32usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let g4 = zero_xmx_acc();
    let g5 = zero_xmx_acc();
    let g6 = zero_xmx_acc();
    let g7 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();
    let u4 = zero_xmx_acc();
    let u5 = zero_xmx_acc();
    let u6 = zero_xmx_acc();
    let u7 = zero_xmx_acc();

    let w_r0 = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q6k_soa_tile_64x32(
            g_ql,
            g_qh,
            g_scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, p, n_planes,
        );
        sync_cube();
        load_q6k_soa_tile_64x32(
            u_ql,
            u_qh,
            u_scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &u0, &u1, &u2, &u3, &u4, &u5, &u6, &u7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_swiglu_tiles(
        &mut sh_out,
        out,
        &g0,
        &g1,
        &g2,
        &g3,
        &g4,
        &g5,
        &g6,
        &g7,
        &u0,
        &u1,
        &u2,
        &u3,
        &u4,
        &u5,
        &u6,
        &u7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
    );
}

#[cube]
pub(in crate::kernels::gemm) fn s_off_val(s: usize) -> usize {
    s
}

/// Intel XMX `8x16x16` GEMM for `Q8_0` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q8_0_soa_xmx_64x64_bk32_kernel(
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
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows x 8 u32 words (4 passes = 64 rows).
    let w_r0 = tid / 8usize;
    let w_kc = tid % 8usize;
    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let d = if valid {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
            let qw = if valid {
                qs[gr * qs_stride + blk * 8usize + w_kc]
            } else {
                0u32
            };
            let sh_off = lr * LDK32 + w_kc * 4usize;
            sh_w[sh_off] = f16::cast_from(sign_extend_i8(qw) * d);
            sh_w[sh_off + 1usize] = f16::cast_from(sign_extend_i8(qw >> 8u32) * d);
            sh_w[sh_off + 2usize] = f16::cast_from(sign_extend_i8(qw >> 16u32) * d);
            sh_w[sh_off + 3usize] = f16::cast_from(sign_extend_i8(qw >> 24u32) * d);
        }
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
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
        inv_x_scale,
    );
}
