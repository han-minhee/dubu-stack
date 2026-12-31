use super::*;

// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_x_16x32_128t_half4(
    x_rot: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    blk: usize,
    x_r: usize,
    x_kv: usize,
) {
    let gb = b_base + x_r;
    let dst_v4 = x_r * 9usize + x_kv;
    let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if gb < batch_u {
        let xv = x_rot[gb * vec4_cols + blk * 8usize + x_kv];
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmma8_64x16_step_bk32_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    p: usize,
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
    let wn_base = (p * 16usize) * 36usize;
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 576usize), 36u32);
        cmma::load(
            &mut a1,
            sh_x.slice(8usize * 36usize + k_off, 576usize),
            36u32,
        );
        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, 2304usize), 36u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 36usize + k_off, 2304usize),
            36u32,
        );
        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
    }
}

/// 4-simdgroup (`128t`, `6.625 KiB <= 32 KiB`, `4` concurrent TGs/core!) `64x16x32` (`2x2` CMMA/sg)
/// Apple Silicon batched-decode kernel for `U_PROG24` (`DQ4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x16_4sg_bk32_metal_kernel(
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
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(576usize);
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

    let w_r = tid >> 1usize;
    let half = tid & 1usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let sh_w_off_v4 = w_r * 9usize + half * 4usize;
    let x_kv = tid & 7usize;
    let x_r = tid >> 3usize;

    for blk in 0..bpr {
        stage_x_16x32_128t_half4(x_rot, &mut sh_x, b_base, batch_u, vec4_cols, blk, x_r, x_kv);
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
        cmma8_64x16_step_bk32_4sg(&sh_x, &sh_w, &c00, &c01, &c10, &c11, p);
        sync_cube();
    }

    let p_off = p * 64usize;
    let gn0 = r_base + p * 16usize;
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c00,
        p_off,
        lane,
        b_base,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c01,
        p_off,
        lane,
        b_base,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c10,
        p_off,
        lane,
        b_base + 8usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c11,
        p_off,
        lane,
        b_base + 8usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
}

/// 4-simdgroup (`128t`, `6.625 KiB <= 32 KiB`, `4` concurrent TGs/core!) `64x16x32` (`2x2` CMMA/sg)
/// Apple Silicon batched-decode kernel for Row-Quad `DQ3` (`fmt_id=1`), `DQ5` (`fmt_id=3`),
/// and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x16_4sg_bk32_metal_kernel(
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
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(576usize);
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

    let w_r = tid >> 1usize;
    let half = tid & 1usize;
    let half_bit_sh = (half * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let sh_w_off_v4 = w_r * 9usize + half * 4usize;
    let x_kv = tid & 7usize;
    let x_r = tid >> 3usize;

    for blk in 0..bpr {
        stage_x_16x32_128t_half4(x_rot, &mut sh_x, b_base, batch_u, vec4_cols, blk, x_r, x_kv);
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
        cmma8_64x16_step_bk32_4sg(&sh_x, &sh_w, &c00, &c01, &c10, &c11, p);
        sync_cube();
    }

    let p_off = p * 64usize;
    let gn0 = r_base + p * 16usize;
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c00,
        p_off,
        lane,
        b_base,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c01,
        p_off,
        lane,
        b_base,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c10,
        p_off,
        lane,
        b_base + 8usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        &mut sh_out,
        out,
        &c11,
        p_off,
        lane,
        b_base + 8usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
}

/// Launch the 4-simdgroup (`128t`, `6.625 KiB`, `4` TGs/core) `64x16x32` Apple Silicon `cmma8`
/// batched-decode kernel for `U_PROG24` (`DQ4`).
#[allow(clippy::too_many_arguments)]
pub fn launch_uprog24_cmma8_64x16_4sg_bk32(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    let grid_x = rows.div_ceil(64) as u32;
    let grid_y = batch.div_ceil(16) as u32;
    unsafe {
        gemm_uprog24_cmma8_64x16_4sg_bk32_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(128),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Launch the 4-simdgroup (`128t`, `6.625 KiB`, `4` TGs/core) `64x16x32` Apple Silicon `cmma8`
/// batched-decode kernel for Row-Quad `DQ3` (`fmt_id=1`), `DQ5` (`fmt_id=3`), or `DQ6` (`fmt_id=4`).
#[allow(clippy::too_many_arguments)]
pub fn launch_rq_cmma8_64x16_4sg_bk32(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) {
    let grid_x = rows.div_ceil(64) as u32;
    let grid_y = batch.div_ceil(16) as u32;
    unsafe {
        gemm_rq_cmma8_64x16_4sg_bk32_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(128),
            plane_a.as_arg(),
            plane_b.as_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            fmt_id,
        );
    }
    dev.record_launch();
}

// ============================================================================
// High-occupancy 4-simdgroup (`128t`, `6.06 KiB <= 32 KiB`, 5 TGs/core!) `64x8x32`
// batched-decode kernels (`5 <= batch <= 8`) for `DQ4` & Row-Quad `DQ3`/`DQ5`/`DQ6`.
