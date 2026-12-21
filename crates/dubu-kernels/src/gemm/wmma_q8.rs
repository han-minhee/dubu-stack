#[allow(unused_imports)]
use super::cmma_i8::*;
#[allow(unused_imports)]
use super::cmma8_metal::*;
#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::tile_helpers::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::sign_extend_i8;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use dubu_core::TargetFamily;
use half::{bf16, f16};

#[allow(unused_imports)]
use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_wmma_bk32_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let gr = r_base + w_r0;
    let d = if gr < rows_u {
        f32::cast_from(scales[gr * spr_f16 + blk])
    } else {
        0.0f32
    };
    let qv = if gr < rows_u {
        qs[gr * vec4_w_stride + blk * 2usize + w_kv]
    } else {
        Vector::new(0u32)
    };
    let sh_off = w_r0 * 40usize + w_kv * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        #[unroll]
        for c in 0..4usize {
            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
            sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_wmma_64x128_bk64_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 16usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 68usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 4usize;
    let w_r0 = tid / 4usize;
    let blk2 = blk * 2usize + (w_kv / 2usize);
    #[unroll]
    for pass in 0..2usize {
        let lr = pass * 64usize + w_r0;
        let gr = r_base + lr;
        let d = if gr < rows_u {
            f32::cast_from(scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qv = if gr < rows_u {
            qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        let sh_off = lr * 68usize + w_kv * 16usize;
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_wmma_128x128_bk32_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 36usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let gr = r_base + w_r0;
    let d = if gr < rows_u {
        f32::cast_from(scales[gr * spr_f16 + blk])
    } else {
        0.0f32
    };
    let qv = if gr < rows_u {
        qs[gr * vec4_w_stride + blk * 2usize + w_kv]
    } else {
        Vector::new(0u32)
    };
    let sh_off = w_r0 * 36usize + w_kv * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        #[unroll]
        for c in 0..4usize {
            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
            sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn wmma_run_wave32<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    out_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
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

    for blk in t_start..t_end {
        load_wmma_bk32_tile(
            qs,
            scales,
            x,
            sh_x,
            sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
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
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32(
        sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn wmma_run_wave64<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    out_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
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

    for blk in t_start..t_end {
        load_wmma_bk32_tile(
            qs,
            scales,
            x,
            sh_x,
            sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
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
                sh_w.slice((wn * 64usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
    store_wmma_tile_f32(
        sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

/// Coalesced Split-K 64x128x32 Wave32/Wave64 WMMA/CMMA `Q8_0` SoA GEMM (`bf16`/`f16` inputs, `f32` accumulators).
/// Uses 23 KiB LDS (`STRIDE_K = 40`) for 2 WGs/CU occupancy, coprime WG K-stagger, and 16B coalesced global loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_64x128_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    if PLANE_DIM == 32u32 {
        wmma_run_wave32(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    } else {
        wmma_run_wave64(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    }
}

/// Dedicated Wave32 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave64 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_64x128_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    wmma_run_wave32(
        qs,
        scales,
        x,
        &mut sh_x,
        &mut sh_w,
        &mut sh_out,
        out,
        tid,
        p,
        lane,
        b_base,
        r_base,
        out_base,
        batch_u,
        rows_u,
        vec4_cols,
        vec4_w_stride,
        spr_f16,
        t_start,
        t_end,
        x_scale,
        inv_x_scale,
    );
}

/// Dedicated Wave32 64x128x64 WMMA/CMMA `Q8_0` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU, halved `sync_cube()` and scale loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_64x128_bk64_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(4352usize);
    let mut sh_w = Shared::<[F]>::new_slice(8704usize);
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

    for blk in t_start..t_end {
        load_wmma_64x128_bk64_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 68usize + k_off, 4352usize),
                68u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 68usize + k_off, 4352usize),
                68u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 68usize + k_off, 8704usize),
                68u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 68usize + k_off, 8704usize),
                68u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

/// Dedicated Wave32 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_128x128_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(4608usize);
    let mut sh_w = Shared::<[F]>::new_slice(4608usize);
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

    for blk in t_start..t_end {
        load_wmma_128x128_bk32_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
    );
}

/// Dedicated Wave64 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave32 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_64x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    wmma_run_wave64(
        qs,
        scales,
        x,
        &mut sh_x,
        &mut sh_w,
        &mut sh_out,
        out,
        tid,
        p,
        lane,
        b_base,
        r_base,
        out_base,
        batch_u,
        rows_u,
        vec4_cols,
        vec4_w_stride,
        spr_f16,
        t_start,
        t_end,
        x_scale,
        inv_x_scale,
    );
}

/// Dedicated Wave64 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_128x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(4608usize);
    let mut sh_w = Shared::<[F]>::new_slice(4608usize);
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
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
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
    let mut a2 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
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

    for blk in t_start..t_end {
        load_wmma_128x128_bk32_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice((wm * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice((wm * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::execute(&a2, &b_mat, &c20, &c20);
            cmma::execute(&a3, &b_mat, &c30, &c30);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::execute(&a2, &b_mat, &c21, &c21);
            cmma::execute(&a3, &b_mat, &c31, &c31);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::execute(&a2, &b_mat, &c22, &c22);
            cmma::execute(&a3, &b_mat, &c32, &c32);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
            cmma::execute(&a2, &b_mat, &c23, &c23);
            cmma::execute(&a3, &b_mat, &c33, &c33);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 64usize;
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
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
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c20,
        p,
        lane,
        b_warp + 32usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c21,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c22,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c23,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c30,
        p,
        lane,
        b_warp + 48usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c31,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c32,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c33,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_wmma_q8_0<F: Float + CubeElement>(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let is_w32_hip = dev.plane_size_min == 32 && dev.profile.plane_dim == 32;
    let is_w64_uma = dev.profile.plane_dim == 64;
    let use_128 = if is_w32_hip {
        batch >= 192
    } else {
        batch >= 65 && is_w64_uma
    };
    let tile_m = if use_128 { 128 } else { 64 };
    let use_bk64 = !use_128
        && is_w32_hip
        && cols.is_multiple_of(64)
        && dev.profile.max_shared_mem_bytes >= 48 * 1024;
    let m_tiles = batch.div_ceil(tile_m);
    let n_tiles = rows.div_ceil(128);
    let k_units = if use_bk64 { cols / 64 } else { cols / 32 };
    let k_split = pick_gemm_ksplit(
        partial_scratch,
        m_tiles,
        n_tiles,
        k_units,
        batch,
        rows,
        cols,
    );
    let target = if k_split > 1 {
        partial_scratch.unwrap()
    } else {
        out
    };
    let count = CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split);
    let dim = CubeDim::new_1d(256);
    unsafe {
        if is_w32_hip {
            if use_128 {
                gemm_q8_0_wmma_128x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else if use_bk64 {
                gemm_q8_0_wmma_64x128_bk64_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else {
                gemm_q8_0_wmma_64x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else if is_w64_uma {
            if use_128 {
                gemm_q8_0_wmma_128x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else {
                gemm_q8_0_wmma_64x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else {
            gemm_q8_0_wmma_64x128_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                k_split,
                x_scale,
                inv_x_scale,
            );
        }
    }
    dev.record_launch();
    if k_split > 1 {
        reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_scratch(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_prequantized_scratch(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_soa_with_scratch_inner(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) {
    let vec4_ok = cols.is_multiple_of(32)
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4);
    let (x_scale_f16, inv_x_scale_f16) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };

    match uma_gemm_mode() {
        GemmModeOverride::CmmaI8 => {
            if try_cmma_i8_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                x_already_quantized,
            ) {
                return;
            }
        }
        GemmModeOverride::WmmaF16 => {
            if dev.supports_cmma_f16_f32 && vec4_ok {
                launch_wmma_q8_0::<f16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
                return;
            }
        }
        GemmModeOverride::WmmaBf16 => {
            if dev.supports_cmma_bf16_f32 && vec4_ok {
                launch_wmma_q8_0::<bf16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    1.0f32,
                    1.0f32,
                );
                return;
            }
        }
        GemmModeOverride::Dp4a => {
            if try_dp4a_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                x_already_quantized,
            ) {
                return;
            }
        }
        GemmModeOverride::Auto => {}
    }

    if try_cmma_i8_gemm(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        x_already_quantized,
    ) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && vec4_ok
        && !(dev.supports_cmma_bf16_f32
            && cols > 8192
            && dev.profile.family != TargetFamily::AmdRdnaUma)
    {
        launch_wmma_q8_0::<f16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            x_scale_f16,
            inv_x_scale_f16,
        );
        return;
    }
    if dev.supports_cmma_bf16_f32 && vec4_ok {
        launch_wmma_q8_0::<bf16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            1.0f32,
            1.0f32,
        );
        return;
    }
    if try_dp4a_gemm(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        x_already_quantized,
    ) {
        return;
    }
    if super::cmma_xmx::try_gemm_q8_0_soa_xmx(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    ) {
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
            gemm_q8_0_cmma8_64x64_metal_kernel::launch_unchecked(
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
                x_scale_f16,
                inv_x_scale_f16,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols <= 8192 && cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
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
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                false,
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
            qs_row_stride_u32,
            scales_per_row_u32,
            1,
        );
        return;
    }
    let (count, dim) = gemm_grid_32x32(batch, rows);
    unsafe {
        gemm_q8_0_soa_kernel::launch_unchecked(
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
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

/// Wave32 FP16 WMMA fused HC Up-Collapse (`batch x hc_lr` Q8_1 -> `[hc, h, hc_lr]` Q8_0 -> sigmoid gate collapse -> `cur` F32 and/or Q8_1).
/// Grid: `(h / 32, batch.div_ceil(16), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s in 0..4` per warp).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_hc_up_collapse_w32_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    lo_q8_qs: &[Vector<u32, Const<4>>],
    lo_q8_scales: &[f32],
    xn: &[f32],
    cur: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    batch: u32,
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_k = cols_u / 32usize;
    let out_blocks_h = h_u / 32usize;
    let blk_d = d_base / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_cur = Shared::<[f32]>::new_slice(16usize * 32usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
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

    for bk in 0..blocks_k {
        if tid < 32usize {
            let xm = tid / 2usize;
            let xkv = tid % 2usize;
            let gm = b_base + xm;
            let sh_off = xm * 40usize + xkv * 16usize;
            if gm < batch_u {
                let xd = lo_q8_scales[gm * blocks_k + bk];
                let xq = lo_q8_qs[(gm * blocks_k + bk) * 2usize + xkv];
                #[unroll]
                for wi in 0..4usize {
                    let qw = xq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..16usize {
                    sh_x[sh_off + c] = z;
                }
            }
        }

        let r64 = tid / 2usize;
        let wkv = tid % 2usize;
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + r64;
            let s_w = lr / 32usize;
            let d_loc = lr % 32usize;
            let gr = s_w * h_u + d_base + d_loc;
            let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
            let wq = up_qs[gr * vec4_w_stride + bk * 2usize + wkv];
            let sh_off = lr * 40usize + wkv * 16usize;
            #[unroll]
            for wi in 0..4usize {
                let qw = wq.extract(wi);
                #[unroll]
                for c in 0..4usize {
                    let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                    sh_w[sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 32usize) * 40usize + k_off, 128usize * 40usize),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (p * 32usize + 16usize) * 40usize + k_off,
                    128usize * 40usize,
                ),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();
    }

    let inv_hc = 1.0f32 / f32::cast_from(hc_u);

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + d16], sig, acc);
            }
            sh_cur[t * 32usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + 16usize + d16], sig, acc);
            }
            sh_cur[t * 32usize + 16usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    if write_f32 {
        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let t = idx / 32usize;
            let d32 = idx % 32usize;
            let gm = b_base + t;
            if gm < batch_u {
                cur[gm * h_u + d_base + d32] = sh_cur[idx];
            }
        }
    }
    if write_q8_1 {
        let qm = tid / 8usize;
        let ql = tid % 8usize;
        let gm = b_base + qm;
        if gm < batch_u {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_cur[base4];
            let v1 = sh_cur[base4 + 1usize];
            let v2 = sh_cur[base4 + 2usize];
            let v3 = sh_cur[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = gm * out_blocks_h + blk_d;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                out_q8_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[out_blk * 8usize + ql] = packed;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_q8_1_hc_up_collapse_q8_1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    xn: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    hc_lr: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let write_f32 = cur_opt.is_some();
    let write_q8_1 = out_q8_qs.is_some() && out_q8_scales.is_some();
    let cur = cur_opt.unwrap_or_else(|| out_q8_qs.expect("cur_opt or out_q8_qs required"));
    let qs_out = out_q8_qs.unwrap_or(cur);
    let sc_out = out_q8_scales.unwrap_or(cur);
    if dev.profile.plane_dim == 32 && dev.supports_cmma_f16_f32 && hc == 4 {
        assert!(
            h.is_multiple_of(32) && hc_lr.is_multiple_of(32),
            "gemm_q8_0_q8_1_hc_up_collapse_q8_1 Wave32 WMMA requires h%32==0 and hc_lr%32==0"
        );
        let n_tiles = (h / 32) as u32;
        let m_tiles = batch.div_ceil(16) as u32;
        unsafe {
            gemm_q8_0_wmma_hc_up_collapse_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles, m_tiles, 1),
                CubeDim::new_1d(128),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                lo_q8_qs.as_vec4_arg(),
                lo_q8_scales.as_arg(),
                xn.as_arg(),
                cur.as_arg(),
                qs_out.as_arg(),
                sc_out.as_arg(),
                batch as u32,
                hc as u32,
                h as u32,
                hc_lr as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                write_f32,
                write_q8_1,
            );
        }
        dev.record_launch();
        return;
    }
    assert!(
        h.is_multiple_of(128) && hc_lr.is_multiple_of(64),
        "gemm_q8_0_q8_1_hc_up_collapse_q8_1 requires h%128==0 and hc_lr%64==0"
    );
    let n_tiles = (h / 128) as u32;
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q8_0_q8_1_cmma_i8_hc_up_collapse_w64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(256),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            lo_q8_qs.as_vec4_arg(),
            lo_q8_scales.as_arg(),
            xn.as_arg(),
            cur.as_arg(),
            qs_out.as_arg(),
            sc_out.as_arg(),
            batch as u32,
            hc as u32,
            h as u32,
            hc_lr as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_strided(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    if super::wmma_128::try_launch_q8_0_128x128(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    ) {
        return;
    }
    gemm_q8_0_soa_with_scratch(
        dev,
        qs,
        scales,
        x,
        out,
        None,
        None,
        None,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_q8_0_gate_up_swiglu_wmma_w32_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;

    // 31,744 B total LDS (<= 32 KiB -> 2 WGs/CU on RDNA 3.5, safe on Adreno/Metal).
    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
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
    let mut b_g = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b_u = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let scale_vec = Vector::new(x_scale);
    let w_kv = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr = r_base + w_r0;
    let row_valid = gr < rows_u;
    let sh_g_off = w_r0 * 72usize + w_kv * 16usize;
    let sh_u_off = (64usize + w_r0) * 72usize + w_kv * 16usize;

    for blk in 0..k_tiles {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 16usize + x_kv] * scale_vec
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk2 = blk * 2usize + (w_kv / 2usize);
        let dg = if row_valid {
            f32::cast_from(g_scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qg = if row_valid {
            g_qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qg.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_g_off + wi * 4usize + c] = f16::cast_from(q_f * dg);
            }
        }

        let du = if row_valid {
            f32::cast_from(u_scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qu = if row_valid {
            u_qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qu.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_u_off + wi * 4usize + c] = f16::cast_from(q_f * du);
            }
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * 72usize;
        let x_m1 = (wm * 32usize + 16usize) * 72usize;
        let w_g = (wn * 16usize) * 72usize;
        let w_u = (64usize + wn * 16usize) * 72usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 72u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 72u32);
            cmma::load(&mut b_g, sh_w.slice(w_g + k_off, 9216usize), 72u32);
            cmma::load(&mut b_u, sh_w.slice(w_u + k_off, 9216usize), 72u32);
            cmma::execute(&a0, &b_g, &g0, &g0);
            cmma::execute(&a1, &b_g, &g1, &g1);
            cmma::execute(&a0, &b_u, &u0, &u0);
            cmma::execute(&a1, &b_u, &u1, &u1);
        }
        sync_cube();
    }

    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        0usize,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        0usize,
        b_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        1usize,
        b_base + 32usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        1usize,
        b_base + 48usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
}

/// Zero-bank-conflict `128x64x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for `Q8_0` SoA.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_q8_0_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] fuse_fwht: bool,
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
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let scale_vec = Vector::new(x_scale);
    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let row_valid = gr < rows_u;
    let sh_w_off = w_r0 * 36usize + w_kv * 16usize;

    for blk in 0..k_tiles {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 36usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }

        let d = if row_valid {
            f32::cast_from(if is_up {
                u_scales[gr * spr_f16 + blk]
            } else {
                g_scales[gr * spr_f16 + blk]
            })
        } else {
            0.0f32
        };
        let qv = if row_valid {
            if is_up {
                u_qs[gr * vec4_w_stride + blk * 2usize + w_kv]
            } else {
                g_qs[gr * vec4_w_stride + blk * 2usize + w_kv]
            }
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_w_off + wi * 4usize + c] = f16::cast_from(q_f * d);
            }
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * 36usize;
        let x_m1 = (wm * 32usize + 16usize) * 36usize;
        let wg0 = (wn * 32usize) * 36usize;
        let wg1 = (wn * 32usize + 16usize) * 36usize;
        let wu0 = (64usize + wn * 32usize) * 36usize;
        let wu1 = (64usize + wn * 32usize + 16usize) * 36usize;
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

    if fuse_fwht {
        #[unroll]
        for wm_t in 0..4usize {
            store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g00,
                &u00,
                &g01,
                &u01,
                p,
                wm,
                wn,
                lane,
                wm_t,
                b_base + wm_t * 32usize,
                r_base,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g10,
                &u10,
                &g11,
                &u11,
                p,
                wm,
                wn,
                lane,
                wm_t,
                b_base + wm_t * 32usize + 16usize,
                r_base,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        }
    } else {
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
            inv_x_scale,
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
            inv_x_scale,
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
            inv_x_scale,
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
            inv_x_scale,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_gate_up_swiglu_wmma(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    fuse_fwht: bool,
) -> bool {
    if batch < 16
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(32)
        || !g_qs.len.is_multiple_of(4)
        || !u_qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
        || (fuse_fwht && !rows.is_multiple_of(64))
    {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let n_tiles = rows.div_ceil(64) as u32;
    if batch >= 128 {
        let m_tiles = batch.div_ceil(128) as u32;
        unsafe {
            gemm_q8_0_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles, m_tiles, 1),
                CubeDim::new_1d(256),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale,
                inv_x_scale,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return true;
    }
    if !cols.is_multiple_of(64) {
        return false;
    }
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q8_0_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(256),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            x_scale,
            inv_x_scale,
            fuse_fwht,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa(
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
    gemm_q8_0_soa_strided(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
    );
}
