//! High-throughput Apple Silicon `cmma8` (`8x8x8`) `64x64x64` (`BK=64`, `20.0 KiB < 32 KiB`
//! threadgroup memory) prefill GEMM kernels with 64-bit `half4` threadgroup staging.

use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::{u4_to_f32_magic, unpack_ue5m3};

mod k64x16;
mod k64x64_4sg_rq;
mod k64x64_4sg_uprog;
mod k64x64_rq;
mod k64x8;
mod steps_4sg;

pub use k64x8::{launch_rq_cmma8_64x8_4sg_bk32, launch_uprog24_cmma8_64x8_4sg_bk32};
pub use k64x16::{launch_rq_cmma8_64x16_4sg_bk32, launch_uprog24_cmma8_64x16_4sg_bk32};
pub(crate) use k64x64_4sg_rq::*;
pub(crate) use k64x64_4sg_uprog::*;
pub use k64x64_rq::launch_rq_cmma8_64x64_bk64;
use steps_4sg::*;

#[cfg(test)]
pub(crate) static TEST_BYPASS_RQ_64X64: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test / tuning variant override for `64x64` Metal `cmma8` prefill:
/// `0` = default (`64x64x32` 4-simdgroup `10.0 KiB`, 3 TGs/core), `1` = `64x64x64` 8sg `20.0 KiB`,
/// `2` = `64x64x32` 4sg `10.0 KiB` (3 TGs/core), `3` = `64x64x64` 4sg `19.0 KiB` (`128` MMAs/step, 2x fewer scale loads).
#[cfg(test)]
pub(crate) static TEST_CMMA_64X64_VARIANT: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Exact threadgroup memory footprint of the 4-simdgroup (`128t`, `4x4` CMMA) `64x64x32` kernel:
/// `sh_x` (`64*36*2`) + `sh_w` (`64*36*2`) + `sh_out` (`4*64*4`) = `10,240 B` (`10.0 KiB <= 32 KiB`,
/// allowing 3 concurrent threadgroups per Apple Silicon GPU core).
pub const METAL_CMMA8_64X64_BK32_4SG_SHMEM_BYTES: usize = 64 * 36 * 2 + 64 * 36 * 2 + 4 * 64 * 4;

/// Exact threadgroup memory footprint of the 4-simdgroup (`128t`, `4x4` CMMA) `64x64x64` (`BK=64`)
/// kernel: `sh_x` (`64*72*2`) + `sh_w` (`64*72*2`) + `sh_out` (`4*64*4`) = `19,456 B` (`19.0 KiB <= 32 KiB`).
pub const METAL_CMMA8_64X64_BK64_4SG_SHMEM_BYTES: usize = 64 * 72 * 2 + 64 * 72 * 2 + 4 * 64 * 4;

/// Exact threadgroup memory footprint of the 4-simdgroup (`128t`, `2x2` CMMA/sg) `64x16x32`
/// batched-decode kernel (`9 <= batch <= 16`): `sh_x` (`16*36*2`) + `sh_w` (`64*36*2`) +
/// `sh_out` (`4*64*4`) = `6,784 B` (`6.625 KiB <= 32 KiB`, allowing 4 concurrent TGs/core).
pub const METAL_CMMA8_64X16_BK32_4SG_SHMEM_BYTES: usize = 16 * 36 * 2 + 64 * 36 * 2 + 4 * 64 * 4;

/// Exact threadgroup memory footprint of the 4-simdgroup (`128t`, `1x2` CMMA/sg) `64x8x32`
/// batched-decode kernel (`5 <= batch <= 8`): `sh_x` (`8*36*2`) + `sh_w` (`64*36*2`) +
/// `sh_out` (`4*64*4`) = `6,208 B` (`6.06 KiB <= 32 KiB`, allowing 5 concurrent TGs/core).
pub const METAL_CMMA8_64X8_BK32_4SG_SHMEM_BYTES: usize = 8 * 36 * 2 + 64 * 36 * 2 + 4 * 64 * 4;

#[inline]
pub(super) fn cmma_64x64_variant() -> u32 {
    #[cfg(test)]
    {
        let ov = TEST_CMMA_64X64_VARIANT.load(std::sync::atomic::Ordering::Relaxed);
        if matches!(ov, 1..=3) {
            return ov;
        }
    }
    static VAR: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAR.get_or_init(|| {
        match std::env::var("DUBU_METAL_CMMA_64X64_VARIANT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("8sg") | Some("1") => 1u32,
            Some("4sg_bk32") | Some("2") => 2u32,
            Some("4sg_bk64") | Some("3") => 3u32,
            _ => 2u32,
        }
    })
}

/// Execute `BK=64` (`8 x 8`) step for an `8x8x8` CMMA simdgroup owning a `32 x 16` output
/// subtile (`4 x 2` tiles) inside a `64x64` threadgroup (`stride = 72`, `sh_len = 4608`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmma8_64x64_step_bk64(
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
    wm: usize,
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

    let xm_base = (wm * 32usize) * 72usize;
    let wn_base = (wn * 16usize) * 72usize;

    #[unroll]
    for k_sub in 0..8usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(xm_base + k_off, 4608usize), 72u32);
        cmma::load(
            &mut a1,
            sh_x.slice(xm_base + 8usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(xm_base + 16usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(xm_base + 24usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, 4608usize), 72u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 72usize + k_off, 4608usize),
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

/// 8-simdgroup (`256t`, `20.0 KiB < 32 KiB` threadgroup memory) `64x64x64` (`BK=64`) Apple CMMA
/// `8x8x8` prefill GEMM kernel for `U_PROG24`.
///
/// Halves weight DRAM/SLC reads vs `64x32` at `batch >= 64` and halves `sync_cube()` barriers vs
/// `64x64x32`, using 64-bit `half4` threadgroup stores for both `sh_x` and `sh_w`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x64_bk64_metal_kernel(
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
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    // 4608*2 (9216) + 4608*2 (9216) + 512*4 (2048) = 20,480 B (20.0 KiB < 32 KiB ceiling).
    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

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
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 256 threads = 64 rows x 4 16-element weight halves (each thread decodes 16 f16 -> 4 half4s).
    let w_r = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let sh_w_off_v4 = w_r * 18usize + w_k * 4usize;

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;

    for blk_pair in 0..k_pairs {
        // Load X[64 x 64] using 128-bit float4 global loads + 64-bit half4 threadgroup stores.
        let k_vec_base = blk_pair * 16usize + x_kv;
        let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 32usize + x_r0;
            let gb = b_base + m;
            let dst_v4 = m * 18usize + x_kv;
            if gb < batch_u {
                let xv0 = x_rot[gb * vec4_cols + k_vec_base];
                let xv1 = x_rot[gb * vec4_cols + k_vec_base + 8usize];
                let mut h0 = Vector::<f16, Const<4>>::empty();
                let mut h1 = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for c in 0..4usize {
                    h0.insert(c, f16::cast_from(xv0.extract(c)));
                    h1.insert(c, f16::cast_from(xv1.extract(c)));
                }
                sh_x_v4[dst_v4] = h0;
                sh_x_v4[dst_v4 + 8usize] = h1;
            } else {
                let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
                sh_x_v4[dst_v4] = z;
                sh_x_v4[dst_v4 + 8usize] = z;
            }
        }

        // Dequant W[64 x 64] using 64-bit half4 threadgroup stores.
        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let bias = -7.5f32 * s;
            let bp = row_off + blk * 2usize + half;
            let hv = plane_hi[bp];
            let lv = plane_lo[bp];
            #[unroll]
            for q in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let sh = ((q * 4usize + j) * 2usize) as u32;
                    let qv = (((hv >> sh) & 3u32) << 2u32) | ((lv >> sh) & 3u32);
                    v.insert(j, f16::cast_from(fma(u4_to_f32_magic(qv), s, bias)));
                }
                sh_w_v4[sh_w_off_v4 + q] = v;
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..4usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();

        cmma8_64x64_step_bk64(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }

    crate::kernels::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Launch the `64x64` Apple Silicon `cmma8` `U_PROG24` prefill kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_uprog24_cmma8_64x64_bk64(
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
    let grid_y = batch.div_ceil(64) as u32;
    match cmma_64x64_variant() {
        1 => unsafe {
            gemm_uprog24_full_cmma8_64x64_bk64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        },
        2 => unsafe {
            gemm_uprog24_cmma8_64x64_4sg_bk32_metal_kernel::launch_unchecked(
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
        },
        _ if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2) => unsafe {
            gemm_uprog24_cmma8_64x64_4sg_bk64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        },
        _ => unsafe {
            gemm_uprog24_full_cmma8_64x64_bk64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        },
    }
    dev.record_launch();
}
