use super::*;

#[inline]
pub(super) fn select_xmx_bm(batch: usize) -> usize {
    if batch <= 16 {
        16
    } else if batch <= 32 {
        32
    } else {
        64
    }
}

pub(in crate::kernels::gemm) fn try_gemm_q4k_direct_xmx(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || dev.profile.max_shared_mem_bytes < 24 * 1024
        || batch < 9
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let bm = select_xmx_bm(batch);
    let two_m = dev.profile.plane_dim == 32;
    let use_coop_w = intel_xmx_coop_w_mode().enabled_for_bm(bm);
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(bm) as u32, 1);
    unsafe {
        if can_use_xmx_256t_pad0(dev) && use_coop_w {
            gemm_q4k_direct_xmx_64x64_bk64_coop_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                raw_u32.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
                two_m,
            );
        } else if can_use_xmx_256t_pad0(dev) && !(bm == 16 && !two_m) {
            gemm_q4k_direct_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                raw_u32.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
                two_m,
            );
        } else {
            gemm_q4k_direct_xmx_64x64_bk64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                raw_u32.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q4k_direct_gate_up_swiglu_xmx(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || dev.profile.max_shared_mem_bytes < 24 * 1024
        || batch < 16
        || rows == 0
        || !cols.is_multiple_of(256)
        || !g_raw.len.is_multiple_of(4)
        || !u_raw.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let bm = select_xmx_bm(batch);
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(bm) as u32, 1);
    unsafe {
        if bm == 64
            && dev.profile.plane_dim == 32
            && can_use_xmx_256t_pad0(dev)
            && (!dev.profile.unified_memory || batch >= 64)
        {
            gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk32_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                g_raw.as_vec4_arg(),
                u_raw.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        } else {
            gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                g_raw.as_vec4_arg(),
                u_raw.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q6k_soa_xmx(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(256) || !x.len.is_multiple_of(4) {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        if can_use_xmx_256t_pad0(dev) {
            gemm_q6k_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.profile.plane_dim == 32,
            );
        } else {
            gemm_q6k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q6k_gate_up_swiglu_xmx(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || batch < 16
        || rows == 0
        || !cols.is_multiple_of(256)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q6k_gate_up_swiglu_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            g_ql.as_arg(),
            g_qh.as_arg(),
            g_scales.as_arg(),
            u_ql.as_arg(),
            u_qh.as_arg(),
            u_scales.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q8_0_soa_xmx(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(32) || !x.len.is_multiple_of(4) {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        if can_use_xmx_256t_pad0(dev) && cols.is_multiple_of(64) {
            gemm_q8_0_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale,
                inv_x_scale,
                dev.profile.plane_dim == 32,
            );
        } else {
            gemm_q8_0_soa_xmx_64x64_bk32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale,
                inv_x_scale,
            );
        }
    }
    dev.record_launch();
    true
}

/// Intel XMX `8x16x16` GEMM for `Q4_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_soa_xmx_64x64_bk32_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] compact: bool,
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
    let k_tiles = cols_u / 32usize;
    let sb_per_row = cols_u / 256usize;
    let qs_stride = sb_per_row * 32usize;
    let compact_sm_row = sb_per_row * 5usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * LDK32));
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

    // 128 threads: 16 rows x 8 u32 words (4 passes = 64 rows x 32 cols).
    let w_r0 = tid / 8usize;
    let w_kc = tid % 8usize;
    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_32(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm,
        );
        let sb = blk / 8usize;
        let in_sb = blk % 8usize;
        let chunk = in_sb / 2usize;
        let is_hi_nib = (in_sb & 1usize) != 0usize;
        let q_off = sb * 32usize + chunk * 8usize + w_kc;
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let (d, m) = if valid {
                if compact {
                    unpack_q4k_compact_sub(scales_mins, gr * compact_sm_row + sb * 5usize, in_sb)
                } else {
                    let sm = scales_mins[gr * k_tiles + blk];
                    (unpack_f16_lo(sm), unpack_f16_hi(sm))
                }
            } else {
                (0.0f32, 0.0f32)
            };
            let qw = if valid {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh = select(is_hi_nib, 4u32, 0u32);
            let n0 = (qw >> sh) & 0x0Fu32;
            let n1 = (qw >> (8u32 + sh)) & 0x0Fu32;
            let n2 = (qw >> (16u32 + sh)) & 0x0Fu32;
            let n3 = (qw >> (24u32 + sh)) & 0x0Fu32;
            let sh_off = lr * LDK32 + w_kc * 4usize;
            sh_w[sh_off] = f16::cast_from(f32::cast_from(n0) * d - m);
            sh_w[sh_off + 1usize] = f16::cast_from(f32::cast_from(n1) * d - m);
            sh_w[sh_off + 2usize] = f16::cast_from(f32::cast_from(n2) * d - m);
            sh_w[sh_off + 3usize] = f16::cast_from(f32::cast_from(n3) * d - m);
        }
        sync_cube();
        cmma_xmx_step_bm_bk32(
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

/// Intel XMX `8x16x16` GEMM for `Q5_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q5k_soa_xmx_64x64_bk32_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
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
    let n_sub = cols_u / 32usize;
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

    // 128 threads: 64 rows x 2 halves (each half unpacks 16 scalar f16 weights).
    let w_r0 = tid / 2usize;
    let w_half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let row_sub_base = gr * n_sub;
    let sh_w_base = w_r0 * LDK32 + w_half * 16usize;
    let hb_base = (w_half * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        if valid {
            let idx = row_sub_base + blk;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let dm = unpack_f16_pair(sm);
            let d = dm.extract(0usize);
            let m = dm.extract(1usize);
            let qw0 = if w_half == 0usize {
                qs_v.extract(0usize)
            } else {
                qs_v.extract(2usize)
            };
            let qw1 = if w_half == 0usize {
                qs_v.extract(1usize)
            } else {
                qs_v.extract(3usize)
            };
            #[unroll]
            for n in 0..8usize {
                let sh_b = (n * 4usize) as u32;
                let v0 =
                    ((qw0 >> sh_b) & 0x0Fu32) | (((qh_w >> (hb_base + n as u32)) & 1u32) << 4u32);
                sh_w[sh_w_base + n] = f16::cast_from(d * f32::cast_from(v0) - m);
                let u0 = ((qw1 >> sh_b) & 0x0Fu32)
                    | (((qh_w >> (hb_base + (8usize + n) as u32)) & 1u32) << 4u32);
                sh_w[sh_w_base + 8usize + n] = f16::cast_from(d * f32::cast_from(u0) - m);
            }
        } else {
            let z = f16::new(0.0);
            #[unroll]
            for i in 0..16usize {
                sh_w[sh_w_base + i] = z;
            }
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
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q4k_soa_xmx(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(256) || !x.len.is_multiple_of(4) {
        return false;
    }
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let bm = select_xmx_bm(batch);
    let two_m = dev.profile.plane_dim == 32;
    let use_coop_w = intel_xmx_coop_w_mode().enabled_for_bm(bm);
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(bm) as u32, 1);
    unsafe {
        if can_use_xmx_256t_pad0(dev) && use_coop_w {
            gemm_q4k_soa_xmx_64x64_bk64_coop_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
                two_m,
                compact,
            );
        } else if can_use_xmx_256t_pad0(dev) && !(bm == 16 && !two_m) {
            gemm_q4k_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
                two_m,
                compact,
            );
        } else {
            gemm_q4k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                bm,
                compact,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn try_gemm_q5k_soa_xmx(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || batch < 9
        || !cols.is_multiple_of(256)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q5k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}
