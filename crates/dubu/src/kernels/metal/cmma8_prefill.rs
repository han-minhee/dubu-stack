//! High-throughput Apple Silicon `cmma8` (`8x8x8`) `64x64x64` (`BK=64`, `20.0 KiB < 32 KiB`
//! threadgroup memory) prefill GEMM kernels with 64-bit `half4` threadgroup staging.

use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::{u4_to_f32_magic, unpack_ue5m3};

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
fn cmma_64x64_variant() -> u32 {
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
fn cmma8_64x64_step_bk64(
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

#[cube]
#[inline]
fn rq_u_code_to_f32_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | q) - 8388608.0f32
}

/// 8-simdgroup (`256t`, `20.0 KiB <= 32 KiB` threadgroup memory) `64x64x64` (`BK=64`) Apple CMMA
/// `8x8x8` prefill GEMM kernel for Row-Quad `DQ3`/`DQ3X` (`fmt_id=1`), `DQ5` (`fmt_id=3`), and
/// `DQ6` (`fmt_id=4`) weights with 64-bit `half4` threadgroup stores.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_bk64_metal_kernel(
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

    // 4608*2 + 4608*2 + 512*4 = 20,480 B (20.0 KiB < 32 KiB Apple Silicon limit).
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

    // 256 threads = 16 Row-Quads × 2 blocks × 2 16-elem halves × 4 rows-in-quad:
    // mapping `r_in_q` (0..4) innermost and `half`/`blk_sub` next makes every half-warp (16 threads)
    // issue a single unit-stride 64-byte coalesced load from `plane_a` and broadcast `scales`.
    let r_in_q = tid & 3usize;
    let half = (tid >> 2usize) & 1usize;
    let blk_sub = (tid >> 3usize) & 1usize;
    let rq_local = tid >> 4usize;
    let w_r = rq_local * 4usize + r_in_q;
    let w_k = blk_sub * 2usize + half;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let half_bit_sh = (half * 16usize) as u32;
    let sh_w_off_v4 = w_r * 18usize + w_k * 4usize;

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;

    for blk_pair in 0..k_pairs {
        // Load X[64 x 64] via 128-bit float4 global loads + 64-bit half4 threadgroup stores.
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

        // Dequant Row-Quad W[64 x 64] into 64-bit half4 threadgroup stores.
        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let base = rq * bpr + blk;
            let s = unpack_ue5m3(scales[base] >> sc_sh);
            if comptime!(fmt_id == 1u32) {
                // U3_SLICED / U_SPQ3_LDLQ (3-bit)
                let bias = -3.5f32 * s;
                let w2 = plane_a[(base * 2usize + half) * 4usize + r_in_q];
                let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let idx = q * 4usize + j;
                        let u = (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 1u32)
                            | ((w1 >> (idx as u32)) & 1u32);
                        v.insert(j, f16::cast_from(fma(rq_u_code_to_f32_magic(u), s, bias)));
                    }
                    sh_w_v4[sh_w_off_v4 + q] = v;
                }
            } else if comptime!(fmt_id == 3u32) {
                // U_PROG45 (5-bit)
                let bias = -15.5f32 * s;
                let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
                let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
                let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
                #[unroll]
                for q in 0..2usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let idx = q * 4usize + j;
                        let u = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 1u32)
                            | ((w1 >> (idx as u32)) & 1u32);
                        v.insert(j, f16::cast_from(fma(rq_u_code_to_f32_magic(u), s, bias)));
                    }
                    sh_w_v4[sh_w_off_v4 + q] = v;
                }
                #[unroll]
                for q in 0..2usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let loc = q * 4usize + j;
                        let idx = 8usize + loc;
                        let u = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 1u32)
                            | ((w1 >> (idx as u32)) & 1u32);
                        v.insert(j, f16::cast_from(fma(rq_u_code_to_f32_magic(u), s, bias)));
                    }
                    sh_w_v4[sh_w_off_v4 + 2usize + q] = v;
                }
            } else {
                // U_PROG46 (6-bit, fmt_id == 4)
                let bias = -31.5f32 * s;
                let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
                let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
                let w2 = plane_b[(base * 2usize + half) * 4usize + r_in_q];
                #[unroll]
                for q in 0..2usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let idx = q * 4usize + j;
                        let u = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 2u32)
                            | ((w2 >> ((idx * 2usize) as u32)) & 3u32);
                        v.insert(j, f16::cast_from(fma(rq_u_code_to_f32_magic(u), s, bias)));
                    }
                    sh_w_v4[sh_w_off_v4 + q] = v;
                }
                #[unroll]
                for q in 0..2usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let loc = q * 4usize + j;
                        let idx = 8usize + loc;
                        let u = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 2u32)
                            | ((w2 >> ((idx * 2usize) as u32)) & 3u32);
                        v.insert(j, f16::cast_from(fma(rq_u_code_to_f32_magic(u), s, bias)));
                    }
                    sh_w_v4[sh_w_off_v4 + 2usize + q] = v;
                }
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

/// Launch the `64x64` Apple Silicon `cmma8` Row-Quad prefill kernel
/// for `DQ3`/`DQ3X` (`fmt_id = 1`), `DQ5` (`fmt_id = 3`), or `DQ6` (`fmt_id = 4`).
#[allow(clippy::too_many_arguments)]
pub fn launch_rq_cmma8_64x64_bk64(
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
    let grid_y = batch.div_ceil(64) as u32;
    match cmma_64x64_variant() {
        1 => unsafe {
            gemm_rq_cmma8_64x64_bk64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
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
        },
        2 => unsafe {
            gemm_rq_cmma8_64x64_4sg_bk32_metal_kernel::launch_unchecked(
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
        },
        _ => unsafe {
            gemm_rq_cmma8_64x64_4sg_bk64_metal_kernel::launch_unchecked(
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
        },
    }
    dev.record_launch();
}

/// Execute `BK=32` (`4 x 8`) step for a 4-simdgroup (`128t`) `64x64` threadgroup where each
/// simdgroup owns a `32 x 32` (`4 x 4` = 16 accumulators) output subtile (`stride = 36`).
/// Achieves `2.00` MMAs per `cmma::load` (`+50%` over `8sg` `4x2`'s `1.33`) while reusing `b0/b1`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma8_64x64_step_bk32_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    x_buf_off: usize,
    w_buf_off: usize,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c02: &cmma::Matrix<f32>,
    c03: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c12: &cmma::Matrix<f32>,
    c13: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c22: &cmma::Matrix<f32>,
    c23: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    c32: &cmma::Matrix<f32>,
    c33: &cmma::Matrix<f32>,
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

    let xm_base = x_buf_off + (wm * 32usize) * 36usize;
    let wn_base = w_buf_off + (wn * 32usize) * 36usize;
    let x_end = x_buf_off + 2304usize;
    let w_end = w_buf_off + 2304usize;

    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(xm_base + k_off, x_end), 36u32);
        cmma::load(
            &mut a1,
            sh_x.slice(xm_base + 8usize * 36usize + k_off, x_end),
            36u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(xm_base + 16usize * 36usize + k_off, x_end),
            36u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(xm_base + 24usize * 36usize + k_off, x_end),
            36u32,
        );

        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, w_end), 36u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 36usize + k_off, w_end),
            36u32,
        );
        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a2, &b0, c20, c20);
        cmma::execute(&a3, &b0, c30, c30);
        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
        cmma::execute(&a2, &b1, c21, c21);
        cmma::execute(&a3, &b1, c31, c31);

        cmma::load(
            &mut b0,
            sh_w.slice(wn_base + 16usize * 36usize + k_off, w_end),
            36u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 24usize * 36usize + k_off, w_end),
            36u32,
        );
        cmma::execute(&a0, &b0, c02, c02);
        cmma::execute(&a1, &b0, c12, c12);
        cmma::execute(&a2, &b0, c22, c22);
        cmma::execute(&a3, &b0, c32, c32);
        cmma::execute(&a0, &b1, c03, c03);
        cmma::execute(&a1, &b1, c13, c13);
        cmma::execute(&a2, &b1, c23, c23);
        cmma::execute(&a3, &b1, c33, c33);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_one_8x8_tile_4sg(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p_off: usize,
    lane: usize,
    gm0: usize,
    gn0: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out.slice_mut(p_off, p_off + 64usize),
        c,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..2usize {
        let idx = lane + e * 32usize;
        let gm = gm0 + (idx / 8usize);
        let gn = gn0 + (idx & 7usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[p_off + idx];
        }
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_cmma8_64x64_4sg_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c02: &cmma::Matrix<f32>,
    c03: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c12: &cmma::Matrix<f32>,
    c13: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c22: &cmma::Matrix<f32>,
    c23: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    c32: &cmma::Matrix<f32>,
    c33: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    gm0: usize,
    gn0: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let p_off = p * 64usize;
    store_one_8x8_tile_4sg(sh_out, out, c00, p_off, lane, gm0, gn0, batch_u, rows_u);
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c01,
        p_off,
        lane,
        gm0,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c02,
        p_off,
        lane,
        gm0,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c03,
        p_off,
        lane,
        gm0,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c10,
        p_off,
        lane,
        gm0 + 8usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c11,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c12,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c13,
        p_off,
        lane,
        gm0 + 8usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c20,
        p_off,
        lane,
        gm0 + 16usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c21,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c22,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c23,
        p_off,
        lane,
        gm0 + 16usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c30,
        p_off,
        lane,
        gm0 + 24usize,
        gn0,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c31,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 8usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c32,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 16usize,
        batch_u,
        rows_u,
    );
    store_one_8x8_tile_4sg(
        sh_out,
        out,
        c33,
        p_off,
        lane,
        gm0 + 24usize,
        gn0 + 24usize,
        batch_u,
        rows_u,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_x_64x32_half4(
    x_rot: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    x_v4_buf_off: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    blk: usize,
    x_r0: usize,
    x_kv: usize,
) {
    let k_vec = blk * 8usize + x_kv;
    let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let dst_v4 = x_v4_buf_off + m * 9usize + x_kv;
        if gb < batch_u {
            let xv = x_rot[gb * vec4_cols + k_vec];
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
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_w_uprog24_64x32_half4(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_v4_buf_off: usize,
    row_valid: bool,
    rq: usize,
    bpr: usize,
    sc_sh: u32,
    row_off: usize,
    blk: usize,
    half: usize,
    sh_w_off_v4: usize,
) {
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if row_valid {
        let half_s = 0.5f32 * unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
        let bp = row_off + blk * 2usize + half;
        let hv = plane_hi[bp];
        let lv = plane_lo[bp];
        #[unroll]
        for q in 0..4usize {
            let mut v = Vector::<f16, Const<4>>::empty();
            #[unroll]
            for j in 0..4usize {
                let sh = ((q * 4usize + j) * 2usize) as u32;
                // Bit-exact centered 2*u - 15 via IEEE magic constant (8388608 + 2*u - 8388623).
                let u2 = (((hv >> sh) & 3u32) << 3u32) | (((lv >> sh) & 3u32) << 1u32);
                let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388623.0f32) * half_s;
                v.insert(j, f16::cast_from(w));
            }
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        #[unroll]
        for q in 0..4usize {
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = z;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_w_rq_64x32_half4(
    plane_a: &[u32],
    plane_b: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_v4_buf_off: usize,
    row_valid: bool,
    rq: usize,
    r_in_q: usize,
    bpr: usize,
    sc_sh: u32,
    half: usize,
    half_bit_sh: u32,
    blk: usize,
    sh_w_off_v4: usize,
    #[comptime] fmt_id: u32,
) {
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if row_valid {
        let base = rq * bpr + blk;
        let half_s = 0.5f32 * unpack_ue5m3(scales[base] >> sc_sh);
        if comptime!(fmt_id == 1u32) {
            let w2 = plane_a[(base * 2usize + half) * 4usize + r_in_q];
            let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
            #[unroll]
            for q in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let idx = q * 4usize + j;
                    let u2 = (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 2u32)
                        | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388615.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
        } else if comptime!(fmt_id == 3u32) {
            let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
            let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
            let w1 = plane_b[base * 4usize + r_in_q] >> half_bit_sh;
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let idx = q * 4usize + j;
                    let u2 = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 2u32)
                        | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let loc = q * 4usize + j;
                    let idx = 8usize + loc;
                    let u2 = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 2u32)
                        | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + 2usize + q] = v;
            }
        } else {
            let w4_0 = plane_a[(base * 4usize + half * 2usize) * 4usize + r_in_q];
            let w4_1 = plane_a[(base * 4usize + half * 2usize + 1usize) * 4usize + r_in_q];
            let w2 = plane_b[(base * 2usize + half) * 4usize + r_in_q];
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let idx = q * 4usize + j;
                    let u2 = (((w4_0 >> ((idx * 4usize) as u32)) & 15u32) << 3u32)
                        | (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = v;
            }
            #[unroll]
            for q in 0..2usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let loc = q * 4usize + j;
                    let idx = 8usize + loc;
                    let u2 = (((w4_1 >> ((loc * 4usize) as u32)) & 15u32) << 3u32)
                        | (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 1u32);
                    let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                    v.insert(j, f16::cast_from(w));
                }
                sh_w_v4[w_v4_buf_off + sh_w_off_v4 + 2usize + q] = v;
            }
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        #[unroll]
        for q in 0..4usize {
            sh_w_v4[w_v4_buf_off + sh_w_off_v4 + q] = z;
        }
    }
}

/// 4-simdgroup (`128t`, `10.0 KiB <= 32 KiB`, `3` concurrent TGs/core!) `64x64x32` (`4x4` CMMA,
/// `2.00` MMA/load) Apple Silicon prefill GEMM kernel for `U_PROG24` (`DQ4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x64_4sg_bk32_metal_kernel(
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
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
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
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk in 0..bpr {
        stage_x_64x32_half4(
            x_rot, &mut sh_x, 0usize, b_base, batch_u, vec4_cols, blk, x_r0, x_kv,
        );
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
        cmma8_64x64_step_bk32_4sg(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20,
            &c21, &c22, &c23, &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

/// Execute `BK=64` (`8 x 8` = 128 MMAs per barrier pair) step for a 4-simdgroup (`128t`) `64x64`
/// threadgroup (`stride = 72`, `sh_len = 4608`, `4x4` = 16 accumulators/simdgroup, `2.00` MMA/load).
#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma8_64x64_step_bk64_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c02: &cmma::Matrix<f32>,
    c03: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c12: &cmma::Matrix<f32>,
    c13: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c22: &cmma::Matrix<f32>,
    c23: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    c32: &cmma::Matrix<f32>,
    c33: &cmma::Matrix<f32>,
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
    let wn_base = (wn * 32usize) * 72usize;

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

        cmma::load(
            &mut b0,
            sh_w.slice(wn_base + 16usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 24usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::execute(&a0, &b0, c02, c02);
        cmma::execute(&a1, &b0, c12, c12);
        cmma::execute(&a2, &b0, c22, c22);
        cmma::execute(&a3, &b0, c32, c32);
        cmma::execute(&a0, &b1, c03, c03);
        cmma::execute(&a1, &b1, c13, c13);
        cmma::execute(&a2, &b1, c23, c23);
        cmma::execute(&a3, &b1, c33, c33);
    }
}

/// 4-simdgroup (`128t`, `19.0 KiB <= 32 KiB`) `64x64x64` (`BK=64`, `4x4` CMMA, `128` MMAs/step,
/// `2.00` MMA/load, 64-bit `uint2` weight loads, `2x` fewer `scales` loads) Apple Silicon prefill
/// GEMM kernel for `U_PROG24` (`DQ4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x64_4sg_bk64_metal_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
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

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 128 threads = 64 rows x 2 full 32-element blocks (each thread loads 1 uint2 hi + 1 uint2 lo + 1 scale).
    let w_r = tid >> 1usize;
    let blk_sub = tid & 1usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_blk_off = if row_valid { gr * bpr } else { 0usize };
    let sh_w_off_v4 = w_r * 18usize + blk_sub * 8usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk_pair in 0..k_pairs {
        // Stage X[64 x 64] via 128-bit float4 loads -> 64-bit half4 threadgroup stores.
        let k_vec_base = blk_pair * 16usize + x_kv;
        let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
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

        // Stage W[64 x 64]: 1 thread decodes 1 full 32-elem block (1 scale, 1 uint2 hi, 1 uint2 lo).
        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let half_s = 0.5f32 * unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let h_pair = plane_hi[row_blk_off + blk];
            let l_pair = plane_lo[row_blk_off + blk];
            #[unroll]
            for half in 0..2usize {
                let hv = h_pair.extract(half);
                let lv = l_pair.extract(half);
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let sh = ((q * 4usize + j) * 2usize) as u32;
                        let u2 = (((hv >> sh) & 3u32) << 3u32) | (((lv >> sh) & 3u32) << 1u32);
                        let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388623.0f32) * half_s;
                        v.insert(j, f16::cast_from(w));
                    }
                    sh_w_v4[sh_w_off_v4 + half * 4usize + q] = v;
                }
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..8usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();

        cmma8_64x64_step_bk64_4sg(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20, &c21, &c22, &c23,
            &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

/// 4-simdgroup (`128t`, `10.0 KiB <= 32 KiB`, `3` concurrent TGs/core!) `64x64x32` (`4x4` CMMA)
/// Apple Silicon prefill GEMM kernel for Row-Quad `DQ3`/`DQ3X` (`fmt_id=1`), `DQ5` (`fmt_id=3`),
/// and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_4sg_bk32_metal_kernel(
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
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 128 threads = 16 Row-Quads x 2 halves x 4 rows-in-quad (unit-stride coalesced plane_a!).
    let r_in_q = tid & 3usize;
    let half = (tid >> 2usize) & 1usize;
    let rq_local = tid >> 3usize;
    let w_r = rq_local * 4usize + r_in_q;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let half_bit_sh = (half * 16usize) as u32;
    let sh_w_off_v4 = w_r * 9usize + half * 4usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk in 0..bpr {
        stage_x_64x32_half4(
            x_rot, &mut sh_x, 0usize, b_base, batch_u, vec4_cols, blk, x_r0, x_kv,
        );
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
        cmma8_64x64_step_bk32_4sg(
            &sh_x, &sh_w, 0usize, 0usize, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20,
            &c21, &c22, &c23, &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

/// 4-simdgroup (`128t`, `19.0 KiB <= 32 KiB`) `64x64x64` (`BK=64`, `4x4` CMMA, `128` MMAs/step,
/// `2.00` MMA/load, `2x` fewer `scales`/`plane_b1` loads) Apple Silicon prefill GEMM kernel for
/// Row-Quad `DQ3`/`DQ3X` (`fmt_id=1`), `DQ5` (`fmt_id=3`), and `DQ6` (`fmt_id=4`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x64_4sg_bk64_metal_kernel(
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

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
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
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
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
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    // 128 threads = 16 Row-Quads x 2 full 32-elem blocks x 4 rows-in-quad:
    // each thread loads scales[base] and plane_b1[base] ONCE per 32 weights (2x fewer loads!).
    let r_in_q = tid & 3usize;
    let blk_sub = (tid >> 2usize) & 1usize;
    let rq_local = tid >> 3usize;
    let w_r = rq_local * 4usize + r_in_q;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let sh_w_off_v4 = w_r * 18usize + blk_sub * 8usize;
    let x_kv = tid & 7usize;
    let x_r0 = tid >> 3usize;
    let wm = p >> 1usize;
    let wn = p & 1usize;

    for blk_pair in 0..k_pairs {
        let k_vec_base = blk_pair * 16usize + x_kv;
        let sh_x_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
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

        let blk = blk_pair * 2usize + blk_sub;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let base = rq * bpr + blk;
            let half_s = 0.5f32 * unpack_ue5m3(scales[base] >> sc_sh);
            if comptime!(fmt_id == 1u32) {
                let w1_full = plane_b[base * 4usize + r_in_q];
                #[unroll]
                for half in 0..2usize {
                    let w2 = plane_a[(base * 2usize + half) * 4usize + r_in_q];
                    let w1 = w1_full >> ((half * 16usize) as u32);
                    #[unroll]
                    for q in 0..4usize {
                        let mut v = Vector::<f16, Const<4>>::empty();
                        #[unroll]
                        for j in 0..4usize {
                            let idx = q * 4usize + j;
                            let u2 = (((w2 >> ((idx * 2usize) as u32)) & 3u32) << 2u32)
                                | (((w1 >> (idx as u32)) & 1u32) << 1u32);
                            let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388615.0f32) * half_s;
                            v.insert(j, f16::cast_from(w));
                        }
                        sh_w_v4[sh_w_off_v4 + half * 4usize + q] = v;
                    }
                }
            } else if comptime!(fmt_id == 3u32) {
                let w1_full = plane_b[base * 4usize + r_in_q];
                #[unroll]
                for chunk in 0..4usize {
                    let w4 = plane_a[(base * 4usize + chunk) * 4usize + r_in_q];
                    let w1_c = w1_full >> ((chunk * 8usize) as u32);
                    #[unroll]
                    for q in 0..2usize {
                        let mut v = Vector::<f16, Const<4>>::empty();
                        #[unroll]
                        for j in 0..4usize {
                            let loc = q * 4usize + j;
                            let u2 = (((w4 >> ((loc * 4usize) as u32)) & 15u32) << 2u32)
                                | (((w1_c >> (loc as u32)) & 1u32) << 1u32);
                            let w = (f32::reinterpret(0x4B00_0000u32 | u2) - 8388639.0f32) * half_s;
                            v.insert(j, f16::cast_from(w));
                        }
                        sh_w_v4[sh_w_off_v4 + chunk * 2usize + q] = v;
                    }
                }
            } else {
                #[unroll]
                for half in 0..2usize {
                    let w2 = plane_b[(base * 2usize + half) * 4usize + r_in_q];
                    #[unroll]
                    for c_sub in 0..2usize {
                        let chunk = half * 2usize + c_sub;
                        let w4 = plane_a[(base * 4usize + chunk) * 4usize + r_in_q];
                        let w2_c = w2 >> ((c_sub * 16usize) as u32);
                        #[unroll]
                        for q in 0..2usize {
                            let mut v = Vector::<f16, Const<4>>::empty();
                            #[unroll]
                            for j in 0..4usize {
                                let loc = q * 4usize + j;
                                let u2 = (((w4 >> ((loc * 4usize) as u32)) & 15u32) << 3u32)
                                    | (((w2_c >> ((loc * 2usize) as u32)) & 3u32) << 1u32);
                                let w =
                                    (f32::reinterpret(0x4B00_0000u32 | u2) - 8388671.0f32) * half_s;
                                v.insert(j, f16::cast_from(w));
                            }
                            sh_w_v4[sh_w_off_v4 + chunk * 2usize + q] = v;
                        }
                    }
                }
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..8usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();

        cmma8_64x64_step_bk64_4sg(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, &c20, &c21, &c22, &c23,
            &c30, &c31, &c32, &c33, wm, wn,
        );
        sync_cube();
    }

    store_cmma8_64x64_4sg_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        &c20,
        &c21,
        &c22,
        &c23,
        &c30,
        &c31,
        &c32,
        &c33,
        p,
        lane,
        b_base + wm * 32usize,
        r_base + wn * 32usize,
        batch_u,
        rows_u,
    );
}

// ============================================================================
// High-occupancy 4-simdgroup (`128t`, `6.625 KiB <= 32 KiB`, 4 TGs/core) `64x16x32`
// batched-decode kernels (`9 <= batch <= 16`) for `DQ4` & Row-Quad `DQ3`/`DQ5`/`DQ6`.
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_x_16x32_128t_half4(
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
fn cmma8_64x16_step_bk32_4sg(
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
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn stage_x_8x32_128t_half4(
    x_rot: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    blk: usize,
    x_r: usize,
    x_kv: usize,
) {
    if x_r < 8usize {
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
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma8_64x8_step_bk32_4sg(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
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
        cmma::load(&mut a0, sh_x.slice(k_off, 288usize), 36u32);
        cmma::load(&mut b0, sh_w.slice(wn_base + k_off, 2304usize), 36u32);
        cmma::load(
            &mut b1,
            sh_w.slice(wn_base + 8usize * 36usize + k_off, 2304usize),
            36u32,
        );
        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a0, &b1, c01, c01);
    }
}

/// 4-simdgroup (`128t`, `6.06 KiB <= 32 KiB`, `5` concurrent TGs/core!) `64x8x32` (`1x2` CMMA/sg)
/// Apple Silicon batched-decode kernel for `U_PROG24` (`DQ4`, `5 <= batch <= 8`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_cmma8_64x8_4sg_bk32_metal_kernel(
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
    let b_base = (CUBE_POS_Y as usize) * 8usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(288usize);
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
        stage_x_8x32_128t_half4(x_rot, &mut sh_x, b_base, batch_u, vec4_cols, blk, x_r, x_kv);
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
        cmma8_64x8_step_bk32_4sg(&sh_x, &sh_w, &c00, &c01, p);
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
}

/// 4-simdgroup (`128t`, `6.06 KiB <= 32 KiB`, `5` concurrent TGs/core!) `64x8x32` (`1x2` CMMA/sg)
/// Apple Silicon batched-decode kernel for Row-Quad `DQ3`/`DQ5`/`DQ6` (`5 <= batch <= 8`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rq_cmma8_64x8_4sg_bk32_metal_kernel(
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
    let b_base = (CUBE_POS_Y as usize) * 8usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(288usize);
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
        stage_x_8x32_128t_half4(x_rot, &mut sh_x, b_base, batch_u, vec4_cols, blk, x_r, x_kv);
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
        cmma8_64x8_step_bk32_4sg(&sh_x, &sh_w, &c00, &c01, p);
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
}

/// Launch the 4-simdgroup (`128t`, `6.06 KiB`, `5` TGs/core) `64x8x32` Apple Silicon `cmma8`
/// batched-decode kernel for `U_PROG24` (`DQ4`).
#[allow(clippy::too_many_arguments)]
pub fn launch_uprog24_cmma8_64x8_4sg_bk32(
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
    let grid_y = batch.div_ceil(8) as u32;
    unsafe {
        gemm_uprog24_cmma8_64x8_4sg_bk32_metal_kernel::launch_unchecked(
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

/// Launch the 4-simdgroup (`128t`, `6.06 KiB`, `5` TGs/core) `64x8x32` Apple Silicon `cmma8`
/// batched-decode kernel for Row-Quad `DQ3`/`DQ5`/`DQ6`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rq_cmma8_64x8_4sg_bk32(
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
    let grid_y = batch.div_ceil(8) as u32;
    unsafe {
        gemm_rq_cmma8_64x8_4sg_bk32_metal_kernel::launch_unchecked(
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
