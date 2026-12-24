use super::super::*;
use super::{
    gemm_plane_grid, store_wmma_64x128_tiles_half, wmma_64x128_load_x_bk64,
    wmma_64x128_step_bk64_w32,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q5_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q5k_soa_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let b_base = (CUBE_POS_Z as usize) * 4usize;
    let n_sub = (cols_u / 256usize) * 8usize;
    let x_v4_stride = cols_u / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let sub_base = row * n_sub;
        let x0_base = b_base * x_v4_stride;
        let x1_base = select(b_rem > 1usize, x0_base + x_v4_stride, x0_base);
        let x2_base = select(b_rem > 2usize, x0_base + 2usize * x_v4_stride, x0_base);
        let x3_base = select(b_rem > 3usize, x0_base + 3usize * x_v4_stride, x0_base);

        let mut s_idx = lane;
        while s_idx < n_sub {
            let sm = scales_mins[sub_base + s_idx];
            let qh_w = qh[sub_base + s_idx];
            let qs_v = qs[sub_base + s_idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xv_base = s_idx * 8usize;

            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let xv0_0 = x[x0_base + xv_base + wi * 2usize];
                let xv0_1 = x[x0_base + xv_base + wi * 2usize + 1usize];
                let xv1_0 = x[x1_base + xv_base + wi * 2usize];
                let xv1_1 = x[x1_base + xv_base + wi * 2usize + 1usize];
                let xv2_0 = x[x2_base + xv_base + wi * 2usize];
                let xv2_1 = x[x2_base + xv_base + wi * 2usize + 1usize];
                let xv3_0 = x[x3_base + xv_base + wi * 2usize];
                let xv3_1 = x[x3_base + xv_base + wi * 2usize + 1usize];

                #[unroll]
                for ni in 0..4usize {
                    let sh4 = (ni * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni) as u32;
                    let qv = ((qw >> sh4) & 0x0Fu32) | (((qh_w >> hb_sh) & 1u32) << 4u32);
                    let w = d * f32::cast_from(qv) - m;
                    acc0 = fma(w, xv0_0.extract(ni), acc0);
                    acc1 = fma(w, xv1_0.extract(ni), acc1);
                    acc2 = fma(w, xv2_0.extract(ni), acc2);
                    acc3 = fma(w, xv3_0.extract(ni), acc3);
                }
                #[unroll]
                for ni in 0..4usize {
                    let sh4 = ((ni + 4usize) * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni + 4usize) as u32;
                    let qv = ((qw >> sh4) & 0x0Fu32) | (((qh_w >> hb_sh) & 1u32) << 4u32);
                    let w = d * f32::cast_from(qv) - m;
                    acc0 = fma(w, xv0_1.extract(ni), acc0);
                    acc1 = fma(w, xv1_1.extract(ni), acc1);
                    acc2 = fma(w, xv2_1.extract(ni), acc2);
                    acc3 = fma(w, xv3_1.extract(ni), acc3);
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let o0 = b_base * rows_u + row;
        out[o0] = s0;
        if b_rem > 1usize {
            out[o0 + rows_u] = s1;
        }
        if b_rem > 2usize {
            out[o0 + 2usize * rows_u] = s2;
        }
        if b_rem > 3usize {
            out[o0 + 3usize * rows_u] = s3;
        }
    }
}
/// Wave32 FP16 `16x16x16` WMMA `64x128` (`BK = 64`) GEMM for UMA-SoA `Q5_K` weights (`CubeDim = 256`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q5k_wmma_64x128_bk64_w32_kernel(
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

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let n_sub = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_sub = tid % 2usize;
    let w_r0 = tid / 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let row_sub_base = gr * n_sub;
    let sh_w_base = w_r0 * 72usize + w_sub * 32usize;

    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 2usize + w_sub;
        if valid {
            let idx = row_sub_base + s_idx;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let base = sh_w_base + wi * 8usize;
                #[unroll]
                for ni in 0..8usize {
                    let sh4 = (ni * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni) as u32;
                    let qv = ((qw >> sh4) & 0x0Fu32) | (((qh_w >> hb_sh) & 1u32) << 4u32);
                    sh_w[base + ni] = f16::cast_from(d * f32::cast_from(qv) - m);
                }
            }
        } else {
            let z = f16::new(0.0);
            #[unroll]
            for i in 0..32usize {
                sh_w[sh_w_base + i] = z;
            }
        }
        sync_cube();
        wmma_64x128_step_bk64_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    store_wmma_64x128_tiles_half(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q5k_soa(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    assert!(
        qs.len.is_multiple_of(4) && x.len.is_multiple_of(4) && cols >= 256,
        "gemm_q5k_soa requires vec4-aligned qs/x and cols >= 256"
    );
    if super::super::cmma_xmx::try_gemm_q5k_soa_xmx(
        dev,
        qs,
        qh,
        scales_mins,
        x,
        out,
        batch,
        rows,
        cols,
    ) {
        return;
    }
    static Q5K_WMMA_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let wmma_on = *Q5K_WMMA_ON.get_or_init(|| {
        std::env::var("DUBU_Q5K_WMMA")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    });
    if wmma_on
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q5k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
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
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemm_plane_grid(dev, rows);
    let cubes_z = (batch as u32).div_ceil(4).max(1);
    unsafe {
        gemm_q5k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
