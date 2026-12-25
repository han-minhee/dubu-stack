use super::super::*;
use crate::kernels::fp16_util::sign_extend_i8;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_wmma_bk32_tile<F: Float>(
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
pub(crate) fn load_wmma_64x128_bk64_tile<F: Float>(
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
    #[comptime] stride: usize,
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
        let sh_off = m * stride + x_kv * 4usize;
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
        let sh_off = lr * stride + w_kv * 16usize;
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
pub(crate) fn load_wmma_128x128_bk32_tile<F: Float>(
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
    #[comptime] stride: usize,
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
        let sh_off = m * stride + x_kv * 4usize;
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
    let sh_off = w_r0 * stride + w_kv * 16usize;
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
pub(crate) fn wmma_run_wave32<F: Float>(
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
pub(crate) fn wmma_run_wave64<F: Float>(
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
