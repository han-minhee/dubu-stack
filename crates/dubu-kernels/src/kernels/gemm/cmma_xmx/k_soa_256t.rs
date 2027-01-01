use super::*;

/// Intel Xe3 `64x64x64` XMX GEMM for `Q4_K` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_soa_xmx_64x64_bk64_256t_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
    #[comptime] compact: bool,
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
    let sb_per_row = cols_u / 256usize;
    let qs_stride = sb_per_row * 32usize;
    let spr_u32 = sb_per_row * 8usize;
    let compact_sm_row = sb_per_row * 5usize;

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
            let w_r0 = wt / 8usize;
            let w_kc = wt % 8usize;
            let sb = blk / 4usize;
            let chunk = blk % 4usize;
            let sm_off = sb * 8usize + chunk * 2usize;
            let q_off = sb * 32usize + chunk * 8usize + w_kc;
            #[unroll]
            for pass in 0..4usize {
                let lr = pass * 16usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let (d0, m0, d1, m1) = if valid {
                    if compact {
                        unpack_q4k_compact_chunk(
                            scales_mins,
                            gr * compact_sm_row + sb * 5usize,
                            chunk,
                        )
                    } else {
                        let w0 = scales_mins[gr * spr_u32 + sm_off];
                        let w1 = scales_mins[gr * spr_u32 + sm_off + 1usize];
                        (
                            unpack_f16_lo(w0),
                            unpack_f16_hi(w0),
                            unpack_f16_lo(w1),
                            unpack_f16_hi(w1),
                        )
                    }
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                let qw = if valid {
                    qs[gr * qs_stride + q_off]
                } else {
                    0u32
                };
                let b0 = qw & 0xFFu32;
                let b1 = (qw >> 8u32) & 0xFFu32;
                let b2 = (qw >> 16u32) & 0xFFu32;
                let b3 = (qw >> 24u32) & 0xFFu32;
                let off = lr * 64usize + w_kc * 4usize;
                sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * d0 - m0);
                sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * d0 - m0);
                sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * d0 - m0);
                sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * d0 - m0);
                sh_w[off + 32usize] = f16::cast_from(f32::cast_from(b0 >> 4u32) * d1 - m1);
                sh_w[off + 33usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * d1 - m1);
                sh_w[off + 34usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * d1 - m1);
                sh_w[off + 35usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * d1 - m1);
            }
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

/// Intel Xe3 `64x64x64` XMX GEMM for `Q6_K` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q6k_soa_xmx_64x64_bk64_256t_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] two_m: bool,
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
    let n_sub = (cols_u / 256usize) * 16usize;
    let k32 = cols_u / 32usize;
    let k_tiles = cols_u / 64usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            let w_r0 = wt / 8usize;
            let w_kc = wt % 8usize;
            let sub_off = w_kc / 2usize;
            let wi = w_kc % 2usize;
            let qh_shift_base = (wi * 16usize) as u32;
            let s_idx = blk * 4usize + sub_off;
            let sc_idx = blk * 2usize + (sub_off / 2usize);
            let hi_sc = (sub_off & 1usize) != 0usize;
            #[unroll]
            for pass in 0..4usize {
                let lr = pass * 16usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let sc_w = if valid {
                    scales[gr * k32 + sc_idx]
                } else {
                    0u32
                };
                let d = select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w));
                let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
                let ql_w = if valid {
                    ql[gr * ql_stride + s_idx * 2usize + wi]
                } else {
                    0u32
                };
                let sh_off = lr * 64usize + w_kc * 8usize;
                #[unroll]
                for w_i in 0..8usize {
                    let l_sh = (w_i * 4usize) as u32;
                    let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                    let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                    sh_w[sh_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
                }
            }
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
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
        two_m,
    );
}

/// Intel Xe3 `64x64x64` XMX GEMM for `Q8_0` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q8_0_soa_xmx_64x64_bk64_256t_kernel(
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
    #[comptime] two_m: bool,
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
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            let w_r0 = wt / 16usize;
            let w_kc = wt % 16usize;
            let sc_blk = blk * 2usize + (w_kc / 8usize);
            #[unroll]
            for pass in 0..8usize {
                let lr = pass * 8usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let d = if valid {
                    f32::cast_from(scales[gr * spr_f16 + sc_blk])
                } else {
                    0.0f32
                };
                let qw = if valid {
                    qs[gr * qs_stride + blk * 16usize + w_kc]
                } else {
                    0u32
                };
                let sh_off = lr * 64usize + w_kc * 4usize;
                sh_w[sh_off] = f16::cast_from(sign_extend_i8(qw) * d);
                sh_w[sh_off + 1usize] = f16::cast_from(sign_extend_i8(qw >> 8u32) * d);
                sh_w[sh_off + 2usize] = f16::cast_from(sign_extend_i8(qw >> 16u32) * d);
                sh_w[sh_off + 3usize] = f16::cast_from(sign_extend_i8(qw >> 24u32) * d);
            }
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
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
        inv_x_scale,
        two_m,
    );
}
