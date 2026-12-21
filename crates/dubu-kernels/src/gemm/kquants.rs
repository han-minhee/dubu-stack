#[allow(unused_imports)]
use super::cmma_i8::*;
#[allow(unused_imports)]
use super::cmma8_metal::*;
#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::tile_helpers::*;
#[allow(unused_imports)]
use super::wmma_q8::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wmma_64x128_load_x_bk32<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wmma_64x128_step_w32<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize) * 40usize + k_off, 5120usize),
            40u32,
        );
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 5120usize),
            40u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn wmma_64x128_load_x_bk64<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn wmma_64x128_step_bk64_w32<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 16usize) * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize) * 72usize + k_off, 9216usize),
            72u32,
        );
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize + 16usize) * 72usize + k_off, 9216usize),
            72u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_wmma_64x128_tiles_half(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    wm: usize,
    wn: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32_half(
        sh_out, out, c00, p, lane, b_warp, r_warp, batch_u, rows_u, 0usize, 1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c11,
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

/// Wave32 `64x128x64` WMMA `Q4_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`, halves `sync_cube()` and `qs` loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_wmma_64x128_bk64_w32_kernel(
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

/// Wave32 `64x128x64` WMMA `Bf16Packed` GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
///
/// Unpacks `2 bf16` weights per `u32` word via bitcast (`lo << 16`, `hi & 0xFFFF_0000`)
/// into `f16` LDS tiles so `dev.supports_cmma_f16_f32` accelerates BF16 DiT projections
/// (e.g. Krea 2 Turbo) without duplicating `bf16` WMMA probes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_bf16_packed_wmma_64x128_bk64_w32_kernel(
    w_packed: &[Vector<u32, Const<4>>],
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
    let vec4_w_cols = cols_u / 8usize;
    let k_tiles = cols_u / 64usize;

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
    let w_v4 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let wv = if gr < rows_u {
                w_packed[gr * vec4_w_cols + blk * 8usize + w_v4]
            } else {
                Vector::new(0u32)
            };
            let sh_off = lr * 72usize + w_v4 * 8usize;
            #[unroll]
            for c in 0..4usize {
                let word = wv.extract(c);
                let lo = f32::reinterpret((word & 0xFFFFu32) << 16u32);
                let hi = f32::reinterpret(word & 0xFFFF_0000u32);
                sh_w[sh_off + c * 2usize] = f16::cast_from(lo);
                sh_w[sh_off + c * 2usize + 1usize] = f16::cast_from(hi);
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

/// Wave32 `64x128x64` WMMA `F16Packed` GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_f16_packed_wmma_64x128_bk64_w32_kernel(
    w_packed: &[Vector<f16, Const<4>>],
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
    let w_v4 = tid % 16usize;
    let w_r0 = tid / 16usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        #[unroll]
        for pass in 0..8usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let wv = if gr < rows_u {
                w_packed[gr * vec4_cols + blk * 16usize + w_v4]
            } else {
                Vector::new(f16::cast_from(0.0f32))
            };
            let sh_off = lr * 72usize + w_v4 * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_w[sh_off + c] = wv.extract(c);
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

/// Wave32 `64x128x64` WMMA `Q6_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_wmma_64x128_bk64_w32_kernel(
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

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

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

    let kc = tid % 8usize;
    let w_r0 = tid / 8usize;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = (s_off % 2usize) != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 4usize + s_off;
        let sc_idx = s_idx / 2usize;
        let ql_idx = s_idx * 2usize + wi;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * sc_stride + sc_idx]
            } else {
                0u32
            };
            let d = if valid {
                select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w))
            } else {
                0.0f32
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + ql_idx]
            } else {
                0u32
            };
            let sh_row = lr * 72usize + kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q_u6 = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * d);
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

/// Wave32 `64x128x32` WMMA `Q4_0` SoA GEMM (`f16 -> f32` tensor cores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4_0_wmma_64x128_w32_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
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
    let blocks_per_row = cols_u / 32usize;
    let qs_stride = blocks_per_row * 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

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

    let w_kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    for blk in 0..blocks_per_row {
        wmma_64x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + w_r0;
            let gr = r_base + lr;
            let d = if gr < rows_u {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
            let qw = if gr < rows_u {
                qs[gr * qs_stride + blk * 4usize + w_kc]
            } else {
                0u32
            };
            let sh_row = lr * 40usize + w_kc * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let lo = (f32::cast_from(b & 0x0Fu32) - 8.0f32) * d;
                let hi = (f32::cast_from(b >> 4u32) - 8.0f32) * d;
                sh_w[sh_row + byte_i] = f16::cast_from(lo);
                sh_w[sh_row + 16usize + byte_i] = f16::cast_from(hi);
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

/// Wave32 `64x128x32` WMMA `Q4_K` SoA GEMM (`f16 -> f32` tensor cores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_wmma_64x128_w32_kernel(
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

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_0_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q4_0_wmma_64x128_w32_kernel::launch_unchecked(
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
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q4_0_cmma8_64x64_metal_kernel::launch_unchecked(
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
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q_f16_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                (cols / 8) as u32,
                scales_per_row_u32 as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 8,
            scales_per_row_u32,
            2,
        );
        return;
    }
    let (count, dim) = gemm_grid_32x32(batch, rows);
    unsafe {
        gemm_q4_0_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

/// `64x64x32` F32 `vec4`-shared register-tiled prefill GEMM (`4x8` tile/thread, `CubeDim = 128`)
/// for UMA-SoA `Q4_K` on non-F16 backends (e.g., Qualcomm Adreno / `wgpu`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_64x64_q4k_f32_vec4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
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

            let sm0 = if v0 {
                scales_mins[gm0 * k_tiles + blk]
            } else {
                0u32
            };
            let sm1 = if v1 {
                scales_mins[gm1 * k_tiles + blk]
            } else {
                0u32
            };
            let sm2 = if v2 {
                scales_mins[gm2 * k_tiles + blk]
            } else {
                0u32
            };
            let sm3 = if v3 {
                scales_mins[gm3 * k_tiles + blk]
            } else {
                0u32
            };

            let d_vec = pack_f32_vec4(
                unpack_f16_lo(sm0),
                unpack_f16_lo(sm1),
                unpack_f16_lo(sm2),
                unpack_f16_lo(sm3),
            );
            let m_vec = pack_f32_vec4(
                unpack_f16_hi(sm0),
                unpack_f16_hi(sm1),
                unpack_f16_hi(sm2),
                unpack_f16_hi(sm3),
            );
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

#[cube]
pub(super) fn decode_q4k_direct_scales_gemm(
    sw0: u32,
    sw1: u32,
    sw2: u32,
    chunk: usize,
) -> (u32, u32, u32, u32) {
    let is_hi = chunk >= 2usize;
    let sh = ((chunk & 1usize) * 16usize) as u32;
    let s0_lo = (sw0 >> sh) & 63u32;
    let m0_lo = (sw1 >> sh) & 63u32;
    let s1_lo = (sw0 >> (sh + 8u32)) & 63u32;
    let m1_lo = (sw1 >> (sh + 8u32)) & 63u32;
    let sw2_h = sw2 >> sh;
    let s0_hi = (sw2_h & 0x0Fu32) | (((sw0 >> (sh + 6u32)) & 3u32) << 4u32);
    let m0_hi = ((sw2_h >> 4u32) & 0x0Fu32) | (((sw1 >> (sh + 6u32)) & 3u32) << 4u32);
    let s1_hi = ((sw2_h >> 8u32) & 0x0Fu32) | (((sw0 >> (sh + 14u32)) & 3u32) << 4u32);
    let m1_hi = ((sw2_h >> 12u32) & 0x0Fu32) | (((sw1 >> (sh + 14u32)) & 3u32) << 4u32);
    (
        select(is_hi, s0_hi, s0_lo),
        select(is_hi, m0_hi, m0_lo),
        select(is_hi, s1_hi, s1_lo),
        select(is_hi, m1_hi, m1_lo),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_128x128_load_x_bk32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk32: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk32 * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 36usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
        }
    }
}

/// Wave32 `128x128` WMMA GEMM reading raw GGML `Q4_K` (`144 B = 9 x vec4<u32>`) directly.
/// Single pass over all 128 rows (`w_r0 = tid / 2`, `half = tid % 2`), zero register arrays,
/// `26 KiB` LDS -> 2 WGs/CU on `gfx1151`. Reuses loaded `qv` across lo and hi 32-col halves.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_direct_wmma_128x128_w32_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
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
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let chunk_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let rb = gr * row_stride_v4;
    let sh_row = w_r0 * 36usize + half * 16usize;

    for chunk_idx in 0..chunk_tiles {
        let sb = chunk_idx / 4usize;
        let chunk = chunk_idx % 4usize;
        let sb_off = rb + sb * 9usize;

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize,
            b_base,
            batch_u,
            vec4_cols,
        );
        let hdr = if valid {
            raw_v4[sb_off]
        } else {
            Vector::new(0u32)
        };
        let qv = if valid {
            raw_v4[sb_off + 1usize + chunk * 2usize + half]
        } else {
            Vector::new(0u32)
        };
        let d = unpack_f16_lo(hdr.extract(0usize));
        let dmin = unpack_f16_hi(hdr.extract(0usize));
        let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
            hdr.extract(1usize),
            hdr.extract(2usize),
            hdr.extract(3usize),
            chunk,
        );
        let d0 = d * f32::cast_from(sc0);
        let min0 = dmin * f32::cast_from(m0);
        let d1 = d * f32::cast_from(sc1);
        let min1 = dmin * f32::cast_from(m1);
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d0, -min0));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize + 1usize,
            b_base,
            batch_u,
            vec4_cols,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize + 4usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d1, -min1));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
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
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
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
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

/// Wave32 `64x128x64` WMMA GEMM reading raw GGML `Q4_K` (`144 B/sb`) directly.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_direct_wmma_64x128_bk64_w32_kernel(
    raw_u32: &[u32],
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
    let row_stride_u32 = (cols_u / 256usize) * 36usize;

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
        let sb_off = sb * 36usize;
        let q_off = sb_off + 4usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let rb = gr * row_stride_u32;
            let hdr0 = if valid { raw_u32[rb + sb_off] } else { 0u32 };
            let sw0 = if valid {
                raw_u32[rb + sb_off + 1usize]
            } else {
                0u32
            };
            let sw1 = if valid {
                raw_u32[rb + sb_off + 2usize]
            } else {
                0u32
            };
            let sw2 = if valid {
                raw_u32[rb + sb_off + 3usize]
            } else {
                0u32
            };
            let qw = if valid { raw_u32[rb + q_off] } else { 0u32 };
            let d = unpack_f16_lo(hdr0);
            let dmin = unpack_f16_hi(hdr0);
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(sw0, sw1, sw2, chunk);
            let d0 = d * f32::cast_from(sc0);
            let min0 = dmin * f32::cast_from(m0);
            let d1 = d * f32::cast_from(sc1);
            let min1 = dmin * f32::cast_from(m1);
            let sh_row = lr * 72usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(b & 0x0Fu32) * d0 - min0);
                sh_w[sh_row + 32usize + byte_i] =
                    f16::cast_from(f32::cast_from(b >> 4u32) * d1 - min1);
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

/// Fused Wave32 `128x64` WMMA `Q4KDirect` Gate + Up + SwiGLU (`1` pass `vec4<u32>`, `26 KiB` LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_direct_gate_up_swiglu_wmma_128x64_w32_kernel(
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

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let chunk_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let g00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let valid = gr < rows_u;
    let rb = gr * row_stride_v4;
    let sh_row = w_r0 * 36usize + half * 16usize;

    let x_m0 = (wm * 32usize) * 36usize;
    let x_m1 = (wm * 32usize + 16usize) * 36usize;
    let wg0 = (wn * 32usize) * 36usize;
    let wg1 = (wn * 32usize + 16usize) * 36usize;
    let wu0 = (64usize + wn * 32usize) * 36usize;
    let wu1 = (64usize + wn * 32usize + 16usize) * 36usize;

    for chunk_idx in 0..chunk_tiles {
        let sb = chunk_idx / 4usize;
        let chunk = chunk_idx % 4usize;
        let sb_off = rb + sb * 9usize;
        let q_off = sb_off + 1usize + chunk * 2usize + half;

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize,
            b_base,
            batch_u,
            vec4_cols,
        );
        let hdr = if valid {
            if is_up { u_raw[sb_off] } else { g_raw[sb_off] }
        } else {
            Vector::new(0u32)
        };
        let qv = if valid {
            if is_up { u_raw[q_off] } else { g_raw[q_off] }
        } else {
            Vector::new(0u32)
        };
        let d = unpack_f16_lo(hdr.extract(0usize));
        let dmin = unpack_f16_hi(hdr.extract(0usize));
        let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
            hdr.extract(1usize),
            hdr.extract(2usize),
            hdr.extract(3usize),
            chunk,
        );
        let d0 = d * f32::cast_from(sc0);
        let min0 = dmin * f32::cast_from(m0);
        let d1 = d * f32::cast_from(sc1);
        let min1 = dmin * f32::cast_from(m1);
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d0, -min0));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 36u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 36u32);
            cmma::load(&mut b_mat, sh_w.slice(wg0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(&mut b_mat, sh_w.slice(wg1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(&mut b_mat, sh_w.slice(wu0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(&mut b_mat, sh_w.slice(wu1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();

        wmma_128x128_load_x_bk32(
            x,
            &mut sh_x,
            tid,
            chunk_idx * 2usize + 1usize,
            b_base,
            batch_u,
            vec4_cols,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize + 4usize) as u32)) & 0x0Fu32;
                sh_w[sh_row + wi * 4usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(b), d1, -min1));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 36u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 36u32);
            cmma::load(&mut b_mat, sh_w.slice(wg0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(&mut b_mat, sh_w.slice(wg1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(&mut b_mat, sh_w.slice(wu0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(&mut b_mat, sh_w.slice(wu1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    let bw = b_base + wm * 32usize;
    let rw = r_base + wn * 32usize;
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g00,
        &u00,
        p,
        lane,
        bw,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g01,
        &u01,
        p,
        lane,
        bw,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g10,
        &u10,
        p,
        lane,
        bw + 16usize,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g11,
        &u11,
        p,
        lane,
        bw + 16usize,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `128x128` WMMA `Q6_K` SoA GEMM (`bk = 32`, `26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_wmma_128x128_w32_kernel(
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

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = s_off != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 2usize + s_off;
        let ql_idx = s_idx * 2usize + wi;

        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * sc_stride + blk]
            } else {
                0u32
            };
            let d = if valid {
                select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w))
            } else {
                0.0f32
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + ql_idx]
            } else {
                0u32
            };
            let sh_row = lr * 36usize + kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q_u6 = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * d);
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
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
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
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
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_direct(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::hiprtc::try_gemm_q4k_direct(dev, raw_u32, x, out, batch, rows, cols)
    {
        return;
    }
    if super::cmma_xmx::try_gemm_q4k_direct_xmx(dev, raw_u32, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        if batch >= 128 && raw_u32.len.is_multiple_of(4) {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
            unsafe {
                gemm_q4k_direct_wmma_128x128_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    raw_u32.as_vec4_arg(),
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
        if batch >= 9 {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
            unsafe {
                gemm_q4k_direct_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    raw_u32.as_arg(),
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
    }
    crate::gemv::gemv_q4k_direct(dev, raw_u32, x, out, rows, cols, batch.min(8));
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_direct_gate_up_swiglu_wmma(
    dev: &UmaDevice,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::hiprtc::try_gemm_q4k_direct_gate_up_swiglu(
            dev, g_raw, u_raw, x, out, batch, rows, cols,
        )
    {
        return true;
    }
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(256)
        || !g_raw.len.is_multiple_of(4)
        || !u_raw.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q4k_direct_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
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
    }
    dev.record_launch();
    true
}

/// Fused Wave32 `128x64` WMMA `Q6_K` SoA Gate + Up + SwiGLU (`26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_gate_up_swiglu_wmma_128x64_w32_kernel(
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

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let g00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = s_off != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    let x_m0 = (wm * 32usize) * 36usize;
    let x_m1 = (wm * 32usize + 16usize) * 36usize;
    let wg0 = (wn * 32usize) * 36usize;
    let wg1 = (wn * 32usize + 16usize) * 36usize;
    let wu0 = (64usize + wn * 32usize) * 36usize;
    let wu1 = (64usize + wn * 32usize + 16usize) * 36usize;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 2usize + s_off;
        let ql_idx = s_idx * 2usize + wi;

        // Pass 0: gate rows (0..64)
        let g_sc_w = if valid {
            g_scales[gr * sc_stride + blk]
        } else {
            0u32
        };
        let g_d = if valid {
            select(hi_sc, unpack_f16_hi(g_sc_w), unpack_f16_lo(g_sc_w))
        } else {
            0.0f32
        };
        let g_qh_w = if valid {
            g_qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let g_ql_w = if valid {
            g_ql[gr * ql_stride + ql_idx]
        } else {
            0u32
        };
        let g_sh_row = w_r0 * 36usize + kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q_u6 = ((g_ql_w >> l_sh) & 0x0Fu32) | (((g_qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[g_sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * g_d);
        }

        // Pass 1: up rows (64..128)
        let u_sc_w = if valid {
            u_scales[gr * sc_stride + blk]
        } else {
            0u32
        };
        let u_d = if valid {
            select(hi_sc, unpack_f16_hi(u_sc_w), unpack_f16_lo(u_sc_w))
        } else {
            0.0f32
        };
        let u_qh_w = if valid {
            u_qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let u_ql_w = if valid {
            u_ql[gr * ql_stride + ql_idx]
        } else {
            0u32
        };
        let u_sh_row = (64usize + w_r0) * 36usize + kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q_u6 = ((u_ql_w >> l_sh) & 0x0Fu32) | (((u_qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[u_sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * u_d);
        }

        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 36u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 36u32);
            cmma::load(&mut b_mat, sh_w.slice(wg0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(&mut b_mat, sh_w.slice(wg1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(&mut b_mat, sh_w.slice(wu0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(&mut b_mat, sh_w.slice(wu1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    let bw = b_base + wm * 32usize;
    let rw = r_base + wn * 32usize;
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g00,
        &u00,
        p,
        lane,
        bw,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g01,
        &u01,
        p,
        lane,
        bw,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g10,
        &u10,
        p,
        lane,
        bw + 16usize,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g11,
        &u11,
        p,
        lane,
        bw + 16usize,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_gate_up_swiglu_wmma(
    dev: &UmaDevice,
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
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::hiprtc::try_gemm_q6k_soa_gate_up_swiglu(
            dev, g_ql, g_qh, g_scales, u_ql, u_qh, u_scales, x, out, batch, rows, cols,
        )
    {
        return true;
    }
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(256)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q6k_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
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

#[cube]
fn read_u32_haligned_gemm(raw: &[u32], byte_off: usize) -> u32 {
    let wi = byte_off / 4usize;
    let w0 = raw[wi];
    if (byte_off & 2usize) != 0usize {
        (w0 >> 16u32) | (raw[wi + 1usize] << 16u32)
    } else {
        w0
    }
}

#[cube]
fn read_f16_haligned_gemm(raw: &[u32], byte_off: usize) -> f32 {
    let w = raw[byte_off / 4usize];
    if (byte_off & 2usize) != 0usize {
        unpack_f16_hi(w)
    } else {
        unpack_f16_lo(w)
    }
}

#[cube]
fn sign_ext_i8_f32_gemm(word: u32, byte_idx: u32) -> f32 {
    let b = (word >> (byte_idx * 8u32)) & 0xFFu32;
    select(b >= 128u32, f32::cast_from(b) - 256.0f32, f32::cast_from(b))
}

/// Dequantize 16 weights from compact raw GGML `Q6_K` (`210 B/sb`) into `sh_w[sh_row..sh_row+16]`.
/// `sub` is `0..16` (each 16-weight sub-block shares one signed `i8` scale).
#[cube]
fn load_q6k_direct_sub16_to_sh(
    raw: &[u32],
    row_byte_base: usize,
    sb: usize,
    sub: usize,
    valid: bool,
    sh_w: &mut Shared<[f16]>,
    sh_row: usize,
) {
    if !valid {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..16usize {
            sh_w[sh_row + i] = z;
        }
    } else {
        let sb_off = row_byte_base + sb * 210usize;
        let d = read_f16_haligned_gemm(raw, sb_off + 208usize);
        let half = sub / 8usize;
        let hsub = sub % 8usize; // 0..8
        let quad = hsub / 2usize; // 0..4 (0: lo/0..32, 1: lo/32..64, 2: hi/64..96, 3: hi/96..128)
        let lo_hi16 = hsub % 2usize; // 0: l=0..16, 1: l=16..32
        let sc_word = read_u32_haligned_gemm(raw, sb_off + 192usize + (sub / 4usize) * 4usize);
        let sc = d * sign_ext_i8_f32_gemm(sc_word, (sub % 4usize) as u32);

        let ql_half_off = sb_off + half * 64usize + (quad & 1usize) * 32usize + lo_hi16 * 16usize;
        let qh_half_off = sb_off + 128usize + half * 32usize + lo_hi16 * 16usize;
        let ql_sh = ((quad >> 1usize) * 4usize) as u32;
        let qh_sh = (quad * 2usize) as u32;

        #[unroll]
        for g in 0..4usize {
            let ql_w = read_u32_haligned_gemm(raw, ql_half_off + g * 4usize) >> ql_sh;
            let qh_w = read_u32_haligned_gemm(raw, qh_half_off + g * 4usize) >> qh_sh;
            #[unroll]
            for bi in 0..4usize {
                let b_sh = (bi * 8usize) as u32;
                let q_u6 = ((ql_w >> b_sh) & 0x0Fu32) | (((qh_w >> b_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + g * 4usize + bi] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * sc);
            }
        }
    }
}

/// Wave32 `128x128` WMMA GEMM reading compact raw GGML `Q6_K` (`210 B/sb`, `cols % 512 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_direct_wmma_128x128_w32_kernel(
    raw_u32: &[u32],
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
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let row_bytes = (cols_u / 256usize) * 210usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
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
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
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
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half_k = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let rb = gr * row_bytes;
    let sh_row = w_r0 * 36usize + half_k * 16usize;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sub = (blk % 8usize) * 2usize + half_k;
        let sb = blk / 8usize;
        load_q6k_direct_sub16_to_sh(raw_u32, rb, sb, sub, valid, &mut sh_w, sh_row);
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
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
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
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
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_direct(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(512)
        && x.len.is_multiple_of(4)
        && batch >= 16
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
        unsafe {
            gemm_q6k_direct_wmma_128x128_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                raw_u32.as_arg(),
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
    let mut b_off = 0usize;
    while b_off < batch {
        let chunk = (batch - b_off).min(8);
        let x_slice = if b_off == 0 && chunk == batch {
            x.clone()
        } else {
            x.slice_elems(b_off * cols, chunk * cols)
        };
        let out_slice = if b_off == 0 && chunk == batch {
            out.clone()
        } else {
            out.slice_elems(b_off * rows, chunk * rows)
        };
        crate::gemv::gemv_q6k_direct(dev, raw_u32, &x_slice, &out_slice, rows, cols, chunk);
        b_off += chunk;
    }
}

/// Fused Wave32 `128x64` WMMA `Q6KDirect` Gate + Up + SwiGLU (`26 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_direct_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_raw: &[u32],
    u_raw: &[u32],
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let row_bytes = (cols_u / 256usize) * 210usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let g00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let w_r0 = tid / 2usize;
    let half_k = tid % 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let valid = gr < rows_u;
    let rb = gr * row_bytes;
    let sh_row = w_r0 * 36usize + half_k * 16usize;

    let x_m0 = (wm * 32usize) * 36usize;
    let x_m1 = (wm * 32usize + 16usize) * 36usize;
    let wg0 = (wn * 32usize) * 36usize;
    let wg1 = (wn * 32usize + 16usize) * 36usize;
    let wu0 = (64usize + wn * 32usize) * 36usize;
    let wu1 = (64usize + wn * 32usize + 16usize) * 36usize;

    for blk in 0..k_tiles {
        wmma_128x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sub = (blk % 8usize) * 2usize + half_k;
        let sb = blk / 8usize;
        if is_up {
            load_q6k_direct_sub16_to_sh(u_raw, rb, sb, sub, valid, &mut sh_w, sh_row);
        } else {
            load_q6k_direct_sub16_to_sh(g_raw, rb, sb, sub, valid, &mut sh_w, sh_row);
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 36u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 36u32);
            cmma::load(&mut b_mat, sh_w.slice(wg0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(&mut b_mat, sh_w.slice(wg1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(&mut b_mat, sh_w.slice(wu0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(&mut b_mat, sh_w.slice(wu1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    let bw = b_base + wm * 32usize;
    let rw = r_base + wn * 32usize;
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g00,
        &u00,
        p,
        lane,
        bw,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g01,
        &u01,
        p,
        lane,
        bw,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g10,
        &u10,
        p,
        lane,
        bw + 16usize,
        rw,
        batch_u,
        rows_u,
        1.0f32,
    );
    store_gate_up_swiglu_128x64_direct(
        &mut sh_out,
        out,
        &g11,
        &u11,
        p,
        lane,
        bw + 16usize,
        rw + 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_direct_gate_up_swiglu_wmma(
    dev: &UmaDevice,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if batch < 64
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(512)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q6k_direct_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            g_raw.as_arg(),
            u_raw.as_arg(),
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
pub fn gemm_q4k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if super::cmma_xmx::try_gemm_q4k_soa_xmx(dev, qs, scales_mins, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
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
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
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
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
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
    if !dev.supports_f16 && batch >= 8 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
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
        );
    }
    dev.record_launch();
}

pub(super) fn gemm_plane_grid(dev: &UmaDevice, rows: usize) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev
        .profile
        .preferred_gemv_cube_dim(rows)
        .max(plane_dim)
        .min(dev.max_units_per_cube);
    let rows_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (rows as u32).div_ceil(rows_per_cube).max(1);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    (cube_dim, cubes_x, cubes_y)
}

/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q5_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q5k_soa_kernel(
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

/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q6_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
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
    let n_sub = (cols_u / 256usize) * 16usize;
    let x_v4_stride = cols_u / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let qh_base = row * n_sub;
        let sc_base = row * (n_sub / 2usize);
        let ql_base = row * (n_sub * 2usize);
        let x0_base = b_base * x_v4_stride;
        let x1_base = select(b_rem > 1usize, x0_base + x_v4_stride, x0_base);
        let x2_base = select(b_rem > 2usize, x0_base + 2usize * x_v4_stride, x0_base);
        let x3_base = select(b_rem > 3usize, x0_base + 3usize * x_v4_stride, x0_base);

        let mut s_idx = lane;
        while s_idx < n_sub {
            let sc_w = scales[sc_base + s_idx / 2usize];
            let d = select(
                (s_idx % 2usize) == 0usize,
                unpack_f16_lo(sc_w),
                unpack_f16_hi(sc_w),
            );
            let qh_w = qh[qh_base + s_idx];
            let xv_base = s_idx * 4usize;

            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s_idx * 2usize + wi];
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
                    let e = wi * 8usize + ni;
                    let q_u6 = ((qw >> ((ni * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
                    acc0 = fma(w, xv0_0.extract(ni), acc0);
                    acc1 = fma(w, xv1_0.extract(ni), acc1);
                    acc2 = fma(w, xv2_0.extract(ni), acc2);
                    acc3 = fma(w, xv3_0.extract(ni), acc3);
                }
                #[unroll]
                for ni in 0..4usize {
                    let e = wi * 8usize + ni + 4usize;
                    let q_u6 = ((qw >> (((ni + 4usize) * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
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
pub(super) fn gemm_q5k_wmma_64x128_bk64_w32_kernel(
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
            let z = f16::new(0.0f32);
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
    dev: &UmaDevice,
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
    if super::cmma_xmx::try_gemm_q5k_soa_xmx(dev, qs, qh, scales_mins, x, out, batch, rows, cols) {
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

/// High-throughput `64x64x32` `vec4`-shared `f32` `Q6_K` SoA GEMM (`CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_64x64_q6k_f32_vec4_kernel(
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
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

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
    let sub_off = kc / 2usize;
    let wi = kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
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
            let sc0 = if v0 {
                scales[gm0 * k_tiles + blk]
            } else {
                0u32
            };
            let sc1 = if v1 {
                scales[gm1 * k_tiles + blk]
            } else {
                0u32
            };
            let sc2 = if v2 {
                scales[gm2 * k_tiles + blk]
            } else {
                0u32
            };
            let sc3 = if v3 {
                scales[gm3 * k_tiles + blk]
            } else {
                0u32
            };
            let d_vec = if sub_off == 0usize {
                pack_f32_vec4(
                    if v0 { unpack_f16_lo(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_lo(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_lo(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_lo(sc3) } else { 0.0f32 },
                )
            } else {
                pack_f32_vec4(
                    if v0 { unpack_f16_hi(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_hi(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_hi(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_hi(sc3) } else { 0.0f32 },
                )
            };

            let s_idx = blk * 2usize + sub_off;
            let qh0 = if v0 { qh[gm0 * n_sub + s_idx] } else { 0u32 };
            let qh1 = if v1 { qh[gm1 * n_sub + s_idx] } else { 0u32 };
            let qh2 = if v2 { qh[gm2 * n_sub + s_idx] } else { 0u32 };
            let qh3 = if v3 { qh[gm3 * n_sub + s_idx] } else { 0u32 };

            let ql_idx = s_idx * 2usize + wi;
            let ql0 = if v0 {
                ql[gm0 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql1 = if v1 {
                ql[gm1 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql2 = if v2 {
                ql[gm2 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql3 = if v3 {
                ql[gm3 * ql_stride + ql_idx]
            } else {
                0u32
            };

            let k_base = kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q0 = ((ql0 >> l_sh) & 0x0Fu32) | (((qh0 >> h_sh) & 0x03u32) << 4u32);
                let q1 = ((ql1 >> l_sh) & 0x0Fu32) | (((qh1 >> h_sh) & 0x03u32) << 4u32);
                let q2 = ((ql2 >> l_sh) & 0x0Fu32) | (((qh2 >> h_sh) & 0x03u32) << 4u32);
                let q3 = ((ql3 >> l_sh) & 0x0Fu32) | (((qh3 >> h_sh) & 0x03u32) << 4u32);
                let wv = pack_f32_vec4(
                    u6_to_f32_signed_magic(q0),
                    u6_to_f32_signed_magic(q1),
                    u6_to_f32_signed_magic(q2),
                    u6_to_f32_signed_magic(q3),
                );
                buf_w[(k_base + w_i) * 16usize + mg] = wv * d_vec;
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
pub fn gemm_q6k_soa(
    dev: &UmaDevice,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    assert!(
        x.len.is_multiple_of(4) && cols >= 256,
        "gemm_q6k_soa requires vec4-aligned x and cols >= 256"
    );
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 32
        && rows >= 32
        && cols.is_multiple_of(256)
        && crate::hiprtc::try_gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, rows, cols)
    {
        return;
    }
    if super::cmma_xmx::try_gemm_q6k_soa_xmx(dev, ql, qh, scales, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        static Q6K_WMMA128_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q6k_wmma128_on = *Q6K_WMMA128_ON.get_or_init(|| {
            std::env::var("DUBU_Q6K_WMMA128")
                .ok()
                .as_deref()
                .map(str::trim)
                != Some("0")
        });
        if q6k_wmma128_on && batch >= 128 {
            let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
            unsafe {
                gemm_q6k_wmma_128x128_w32_kernel::launch_unchecked(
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
                );
            }
            dev.record_launch();
            return;
        }
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q6k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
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
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q6k_cmma8_64x64_metal_kernel::launch_unchecked(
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
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 8 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64(batch, rows);
        unsafe {
            gemm_64x64_q6k_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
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
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemm_plane_grid(dev, rows);
    let cubes_z = (batch as u32).div_ceil(4).max(1);
    unsafe {
        gemm_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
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
