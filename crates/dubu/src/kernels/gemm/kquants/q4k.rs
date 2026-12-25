use super::super::cmma8_metal::*;
use super::super::f32_f16::*;
use super::super::tile_helpers::*;
use super::super::*;
use super::{
    store_wmma_64x128_tiles_half, wmma_64x128_load_x_bk32, wmma_64x128_load_x_bk64,
    wmma_64x128_step_bk64_w32, wmma_64x128_step_w32,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{q4k_soa_is_compact, unpack_q4k_compact_sub};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Wave32 `64x128x64` WMMA `Q4_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`, halves `sync_cube()` and `qs` loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_wmma_64x128_bk64_w32_kernel(
    qs: &[u32],
    scales_mins: &[f16],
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
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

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
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sb = blk / 4usize;
        let chunk = blk % 4usize;
        let sm_base = sb * 16usize + chunk * 4usize;
        let q_off = sb * 32usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let d0 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base])
            } else {
                0.0f32
            };
            let m0 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 1usize])
            } else {
                0.0f32
            };
            let d1 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 2usize])
            } else {
                0.0f32
            };
            let m1 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 3usize])
            } else {
                0.0f32
            };
            let qw = if valid {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh_row = lr * 72usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let nib_lo = b & 0x0Fu32;
                let nib_hi = b >> 4u32;
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(nib_lo) * d0 - m0);
                sh_w[sh_row + 32usize + byte_i] = f16::cast_from(f32::cast_from(nib_hi) * d1 - m1);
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
/// Wave32 `64x128x32` WMMA `Q4_K` SoA GEMM (`f16 -> f32` tensor cores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_wmma_64x128_w32_kernel(
    qs: &[u32],
    scales_mins: &[f16],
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
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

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
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sb = blk / 8usize;
        let kt = blk % 8usize;
        let chunk = kt / 2usize;
        let use_hi = (kt % 2usize) != 0usize;
        let sm_off = blk * 2usize;
        let q_off = sb * 32usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let d = if gr < rows_u {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off])
            } else {
                0.0f32
            };
            let m = if gr < rows_u {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 1usize])
            } else {
                0.0f32
            };
            let qw = if gr < rows_u {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh_row = lr * 40usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let nib = select(use_hi, b >> 4u32, b & 0x0Fu32);
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(nib) * d - m);
            }
        }
        sync_cube();
        wmma_64x128_step_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}
/// `64x64x32` F32 `vec4`-shared register-tiled prefill GEMM (`4x8` tile/thread, `CubeDim = 128`)
/// for UMA-SoA `Q4_K` on non-F16 backends (e.g., Qualcomm Adreno / `wgpu`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_64x64_q4k_f32_vec4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let sb_per_row = cols_u / 256usize;
    let compact_sm_row = sb_per_row * 5usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;

    for blk in 0..k_tiles {
        if tid < 64usize {
            let sb = blk / 8usize;
            let kt = blk % 8usize;
            let chunk = kt / 2usize;
            let use_hi = (kt % 2usize) != 0usize;

            let (d0, m0) = if v0 {
                if compact {
                    unpack_q4k_compact_sub(
                        scales_mins,
                        gm0 * compact_sm_row + sb * 5usize,
                        kt,
                    )
                } else {
                    let sm = scales_mins[gm0 * k_tiles + blk];
                    (unpack_f16_lo(sm), unpack_f16_hi(sm))
                }
            } else {
                (0.0f32, 0.0f32)
            };
            let (d1, m1) = if v1 {
                if compact {
                    unpack_q4k_compact_sub(
                        scales_mins,
                        gm1 * compact_sm_row + sb * 5usize,
                        kt,
                    )
                } else {
                    let sm = scales_mins[gm1 * k_tiles + blk];
                    (unpack_f16_lo(sm), unpack_f16_hi(sm))
                }
            } else {
                (0.0f32, 0.0f32)
            };
            let (d2, m2) = if v2 {
                if compact {
                    unpack_q4k_compact_sub(
                        scales_mins,
                        gm2 * compact_sm_row + sb * 5usize,
                        kt,
                    )
                } else {
                    let sm = scales_mins[gm2 * k_tiles + blk];
                    (unpack_f16_lo(sm), unpack_f16_hi(sm))
                }
            } else {
                (0.0f32, 0.0f32)
            };
            let (d3, m3) = if v3 {
                if compact {
                    unpack_q4k_compact_sub(
                        scales_mins,
                        gm3 * compact_sm_row + sb * 5usize,
                        kt,
                    )
                } else {
                    let sm = scales_mins[gm3 * k_tiles + blk];
                    (unpack_f16_lo(sm), unpack_f16_hi(sm))
                }
            } else {
                (0.0f32, 0.0f32)
            };

            let d_vec = pack_f32_vec4(d0, d1, d2, d3);
            let m_vec = pack_f32_vec4(m0, m1, m2, m3);
            let neg_m_vec = Vector::new(0.0f32) - m_vec;
            let shift_nib = select(use_hi, 4u32, 0u32);

            let q_base = sb * 32usize + chunk * 8usize + kc * 2usize;
            #[unroll]
            for sub in 0..2usize {
                let q_off = q_base + sub;
                let q0 = if v0 {
                    qs[gm0 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q1 = if v1 {
                    qs[gm1 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q2 = if v2 {
                    qs[gm2 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q3 = if v3 {
                    qs[gm3 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q0s = q0 >> shift_nib;
                let q1s = q1 >> shift_nib;
                let q2s = q2 >> shift_nib;
                let q3s = q3 >> shift_nib;
                let k_base = kc * 8usize + sub * 4usize;

                #[unroll]
                for byte_i in 0..4usize {
                    let sh = (byte_i * 8usize) as u32;
                    let nv = pack_f32_vec4(
                        u4_to_f32_unsigned_magic((q0s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q1s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q2s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q3s >> sh) & 0x0Fu32),
                    );
                    buf_w[(k_base + byte_i) * 16usize + mg] = fma(nv, d_vec, neg_m_vec);
                }
            }
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        m_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_soa(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    if !compact
        && super::super::cmma_xmx::try_gemm_q4k_soa_xmx(
            dev,
            qs,
            scales_mins,
            x,
            out,
            batch,
            rows,
            cols,
        )
    {
        return;
    }
    if dev.supports_cmma_f16_f32
        && !compact
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            if dev.profile.max_shared_mem_bytes >= 48 * 1024 {
                gemm_q4k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            } else {
                gemm_q4k_wmma_64x128_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && !compact
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        if batch <= 32 {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q4k_cmma8_64x32_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
            unsafe {
                gemm_q4k_cmma8_64x64_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && !compact && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q4k_f16_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales_mins.as_f16_arg(),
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
    if (!dev.supports_f16 || compact)
        && batch >= 8
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let (count, dim) = gemm_grid_64x64(batch, rows);
        unsafe {
            gemm_64x64_q4k_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                compact,
            );
        }
        dev.record_launch();
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_q4k_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            compact,
        );
    }
    dev.record_launch();
}
