use super::swizzle_tile_packed;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::sign_extend_i8;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

const LDK32: usize = 36;

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_x_128x32_bk32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk32: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let sv = Vector::new(x_scale);
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk32 * 8usize + x_kv] * sv
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * LDK32 + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_128x128_step_bk32_w32(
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
    wm: usize,
    wn: usize,
) {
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
    let x_base = (wm * 32usize) * LDK32;
    let w_base = (wn * 64usize) * LDK32;
    let total = 128usize * LDK32;
    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, total), LDK32 as u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 16usize * LDK32 + k_off, total),
            LDK32 as u32,
        );
        cmma::load(&mut b_mat, sh_w.slice(w_base + k_off, total), LDK32 as u32);
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 16usize * LDK32 + k_off, total),
            LDK32 as u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 32usize * LDK32 + k_off, total),
            LDK32 as u32,
        );
        cmma::execute(&a0, &b_mat, c02, c02);
        cmma::execute(&a1, &b_mat, c12, c12);
        cmma::load(
            &mut b_mat,
            sh_w.slice(w_base + 48usize * LDK32 + k_off, total),
            LDK32 as u32,
        );
        cmma::execute(&a0, &b_mat, c03, c03);
        cmma::execute(&a1, &b_mat, c13, c13);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_tile_bk32(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let gm = b_tile + (idx / 16usize);
        let gn = r_tile + (idx % 16usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
        }
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_all_bk32(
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
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    wm: usize,
    wn: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let bm = b_base + wm * 32usize;
    let rn = r_base + wn * 64usize;
    store_tile_bk32(
        sh_out,
        out,
        c00,
        p,
        lane,
        bm,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c01,
        p,
        lane,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c02,
        p,
        lane,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c03,
        p,
        lane,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    let bm1 = bm + 16usize;
    store_tile_bk32(
        sh_out,
        out,
        c10,
        p,
        lane,
        bm1,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c11,
        p,
        lane,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c12,
        p,
        lane,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_bk32(
        sh_out,
        out,
        c13,
        p,
        lane,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `128x128x32` WMMA `Bf16Packed` GEMM (`26,624 B` LDS -> 2 WGs/CU = 16 waves/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_bf16_packed_wmma_128x128_bk32_w32_kernel(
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
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_cols = cols_u / 8usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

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

    // 128 rows × 32 bf16 = 128 × 16 u32 = 128 × 4 vec4<u32> = 512 vec4 -> 2 passes/thread.
    let w_v4 = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr0 = r_base + w_r0;
    let gr1 = gr0 + 64usize;
    let ok0 = gr0 < rows_u;
    let ok1 = gr1 < rows_u;
    let sh_w0 = w_r0 * LDK32 + w_v4 * 8usize;
    let sh_w1 = (w_r0 + 64usize) * LDK32 + w_v4 * 8usize;

    for blk in 0..k_tiles {
        load_x_128x32_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let wcol = blk * 4usize + w_v4;
        let q0 = if ok0 {
            w_packed[gr0 * vec4_w_cols + wcol]
        } else {
            Vector::new(0u32)
        };
        let q1 = if ok1 {
            w_packed[gr1 * vec4_w_cols + wcol]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for c in 0..4usize {
            let u0 = q0.extract(c);
            sh_w[sh_w0 + c * 2usize] = f16::cast_from(f32::reinterpret((u0 & 0xFFFFu32) << 16u32));
            sh_w[sh_w0 + c * 2usize + 1usize] =
                f16::cast_from(f32::reinterpret(u0 & 0xFFFF_0000u32));
            let u1 = q1.extract(c);
            sh_w[sh_w1 + c * 2usize] = f16::cast_from(f32::reinterpret((u1 & 0xFFFFu32) << 16u32));
            sh_w[sh_w1 + c * 2usize + 1usize] =
                f16::cast_from(f32::reinterpret(u1 & 0xFFFF_0000u32));
        }
        sync_cube();
        wmma_128x128_step_bk32_w32(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm, wn,
        );
        sync_cube();
    }

    store_all_bk32(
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
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `128x128x32` WMMA `F16Packed` GEMM (`26,624 B` LDS -> 2 WGs/CU = 16 waves/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_f16_packed_wmma_128x128_bk32_w32_kernel(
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
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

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

    let w_v4 = tid % 8usize;
    let w_r0 = tid / 8usize;
    let z = Vector::new(f16::cast_from(0.0f32));

    for blk in 0..k_tiles {
        load_x_128x32_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + w_r0;
            let gr = r_base + m;
            let wv = if gr < rows_u {
                w_packed[gr * vec4_cols + blk * 8usize + w_v4]
            } else {
                z
            };
            let sh_off = m * LDK32 + w_v4 * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_w[sh_off + c] = wv.extract(c);
            }
        }
        sync_cube();
        wmma_128x128_step_bk32_w32(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm, wn,
        );
        sync_cube();
    }

    store_all_bk32(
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
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `128x128x32` WMMA `Q8_0 SoA` GEMM (`26,624 B` LDS -> 2 WGs/CU = 16 waves/CU on `gfx1151`).
///
/// Single pass (`256` threads = `128` rows × `2` `vec4<u32>` halves) with zero register arrays.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_wmma_128x128_bk32_w32_kernel(
    qs: &[Vector<u32, Const<4>>],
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
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * LDK32);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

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

    // 256 threads = 128 rows × 2 halves (1 vec4<u32> = 16 i8 weights per thread!).
    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let sh_off = w_r0 * LDK32 + half * 16usize;

    for blk in 0..k_tiles {
        load_x_128x32_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        let qv = if valid {
            qs[gr * vec4_w_stride + blk * 2usize + half]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_off + wi * 4usize + c] = f16::cast_from(q_f * d);
            }
        }
        sync_cube();
        wmma_128x128_step_bk32_w32(
            &sh_x, &sh_w, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, wm, wn,
        );
        sync_cube();
    }

    store_all_bk32(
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
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

pub(super) fn try_launch_bf16_128x128(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 128
        && rows >= 128
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4))
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_bf16_packed_wmma_128x128_bk32_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            w_packed.as_vec4_arg(),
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

pub(super) fn try_launch_f16_128x128(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 128
        && rows >= 128
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2))
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_f16_packed_wmma_128x128_bk32_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            w_packed.as_f16_vec4_arg(),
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
pub(super) fn try_launch_q8_0_128x128(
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
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 128
        && rows >= 128
        && cols.is_multiple_of(32)
        && qs.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4)
        && x.len.is_multiple_of(4))
    {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    unsafe {
        gemm_q8_0_wmma_128x128_bk32_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            qs.as_vec4_arg(),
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
    dev.record_launch();
    true
}
