use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{unpack_q4k_compact_chunk, unpack_q6k_compact_pair};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Load `64 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using 256 threads.
#[cube]
pub(crate) fn cmma8_load_x_64x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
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
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

/// Load `32 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using 256 threads.
#[cube]
pub(crate) fn cmma8_load_x_32x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let m = tid / 8usize;
    let gb = b_base + m;
    let xv = if gb < batch_u {
        x[gb * vec4_cols + k_blk * 8usize + x_kv]
    } else {
        Vector::new(0.0f32)
    };
    let sh_off = m * 40usize + x_kv * 4usize;
    #[unroll]
    for c in 0..4usize {
        sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
    }
}

/// Load `16 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using 128 threads.
#[cube]
pub(crate) fn cmma8_load_x_16x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let m = tid / 8usize;
    let gb = b_base + m;
    let xv = if gb < batch_u {
        x[gb * vec4_cols + k_blk * 8usize + x_kv]
    } else {
        Vector::new(0.0f32)
    };
    let sh_off = m * 40usize + x_kv * 4usize;
    #[unroll]
    for c in 0..4usize {
        sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
    }
}

/// Execute `BK=32` (`4 x 8`) step for an `8x8x8` CMMA warp owning a `16 x 16` output subtile (`2 x 2` tiles).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_16x16_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
    #[comptime] sh_x_len: usize,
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
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 16usize) * 40usize + k_off, sh_x_len),
            40u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 16usize + 8usize) * 40usize + k_off, sh_x_len),
            40u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice((wn * 16usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );

        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
    }
}

/// Store all 4 `8x8` tiles owned by one warp owning a `16 x 16` output subtile.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_cmma8_16x16_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_warp: usize,
    r_warp: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c01,
        p,
        lane,
        b_warp,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c10,
        p,
        lane,
        b_warp + 8usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c11,
        p,
        lane,
        b_warp + 8usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Load `16 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using first 128 threads.
#[cube]
pub(crate) fn cmma8_load_x_16x32_256t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    if tid < 128usize {
        cmma8_load_x_16x32(x, sh_x, tid, k_blk, b_base, batch_u, vec4_cols, x_scale);
    }
}

/// Load `8 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using first 64 threads.
#[cube]
pub(crate) fn cmma8_load_x_8x32_256t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    if tid < 64usize {
        cmma8_load_x_16x32(x, sh_x, tid, k_blk, b_base, batch_u, vec4_cols, x_scale);
    }
}

/// Execute `BK=32` (`4 x 8`) step for an `8x8x8` CMMA warp owning a `16 x 8` output subtile (`2 x 1` tiles).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_16x8_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 640usize), 40u32);
        cmma::load(
            &mut a1,
            sh_x.slice(8usize * 40usize + k_off, 640usize),
            40u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a1, &b0, c1, c1);
    }
}

/// Execute `BK=32` (`4 x 8`) step for an `8x8x8` CMMA warp owning an `8 x 8` output subtile (`1 x 1` tile).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_8x8_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 320usize), 40u32);
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::execute(&a0, &b0, c0, c0);
    }
}

/// Store both `8x8` tiles owned by one warp owning a `16 x 8` output subtile.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_cmma8_16x8_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_warp: usize,
    r_warp: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c0,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c1,
        p,
        lane,
        b_warp + 8usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Store one `8x8` tile owned by one warp owning an `8 x 8` output subtile.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_cmma8_8x8_tile(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_warp: usize,
    r_warp: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c0,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Execute `BK=32` (`4 x 8`) step for an `8x8x8` CMMA warp owning a `32 x 16` output subtile (`4 x 2` tiles).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_64x64_step_bk32(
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
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice((wm * 32usize + 24usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice((wn * 16usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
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

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_cmma8_tile_8x8(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    if b_tile + 8usize <= batch_u && r_tile + 8usize <= rows_u && inv_x_scale == 1.0f32 {
        let base = b_tile * rows_u + r_tile;
        cmma::store(
            out.slice_mut(base, base + 7usize * rows_u + 8usize),
            c_mat,
            rows_u as u32,
            MatrixLayout::RowMajor,
        );
    } else {
        let sh_base = p * 64usize;
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 64usize),
            c_mat,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let mut idx = lane;
        while idx < 64usize {
            let gm = b_tile + (idx / 8usize);
            let gn = r_tile + (idx % 8usize);
            if gm < batch_u && gn < rows_u {
                out[gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
            }
            idx += 32usize;
        }
        sync_plane();
    }
}

/// Store all 8 `8x8` tiles owned by one warp in a `64x64` (`2x4` warp) CMMA8 workgroup.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_cmma8_64x64_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_warp: usize,
    r_warp: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c01,
        p,
        lane,
        b_warp,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c10,
        p,
        lane,
        b_warp + 8usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c11,
        p,
        lane,
        b_warp + 8usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c20,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c21,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c30,
        p,
        lane,
        b_warp + 24usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c31,
        p,
        lane,
        b_warp + 24usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `F16Packed` weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_f16_packed_cmma8_64x64_metal_kernel(
    w: &[Vector<f16, Const<4>>],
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
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        #[unroll]
        for sub in 0..2usize {
            let kv = blk * 8usize + w_kc * 2usize + sub;
            let wv = if row_valid {
                w[gr * vec4_cols + kv]
            } else {
                Vector::new(f16::new(0.0))
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_w[dst + c] = wv.extract(c);
            }
        }
        sync_cube();
        cmma8_64x64_step_bk32(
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
    store_cmma8_64x64_tiles(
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

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_cmma8_64x64_metal_kernel(
    qs: &[u32],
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..2usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 2usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_64x64_step_bk32(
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
    store_cmma8_64x64_tiles(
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
        inv_x_scale,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q4_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4_0_cmma8_64x64_metal_kernel(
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = k_tiles * 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_row = w_r * 40usize + w_kc * 4usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        let qw = if row_valid {
            qs[gr * qs_stride + blk * 4usize + w_kc]
        } else {
            0u32
        };
        #[unroll]
        for byte_i in 0..4usize {
            let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
            sh_w[sh_row + byte_i] = f16::cast_from((f32::cast_from(b & 0x0Fu32) - 8.0f32) * d);
            sh_w[sh_row + 16usize + byte_i] =
                f16::cast_from((f32::cast_from(b >> 4u32) - 8.0f32) * d);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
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
    store_cmma8_64x64_tiles(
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

/// Load `64 x 64` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 72`) using 256 threads.
#[cube]
pub(crate) fn cmma8_load_x_64x64_256t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    blk_pair: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let k_vec_base = blk_pair * 16usize + x_kv;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv0 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base]
        } else {
            Vector::new(0.0f32)
        };
        let xv1 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base + 8usize]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv0.extract(c));
            sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c));
        }
    }
}

/// Wave32 `64x64x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights (legacy 160 B or compact 148 B).
/// Stages both low and high nibbles of a 64-K chunk together to eliminate the second `sync_cube()` pair.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_cmma8_64x64_metal_kernel(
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
    let k_pairs = cols_u / 64usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 8usize;
    let wm = p / 4usize;
    let wn = p % 4usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        cmma8_load_x_64x64_256t(x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols);
        let q_base = sb * 32usize + chunk * 8usize + w_kc * 2usize;
        let qw0 = if row_valid {
            qs[gr * qs_stride + q_base]
        } else {
            0u32
        };
        let qw1 = if row_valid {
            qs[gr * qs_stride + q_base + 1usize]
        } else {
            0u32
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                unpack_q4k_compact_chunk(scales_mins, gr * sm_row + sb * 5usize, chunk)
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let neg_m_lo = -m_lo;
        let neg_m_hi = -m_hi;
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize) as u32;
            let nib0_lo = (qw0 >> sh) & 0x0Fu32;
            let nib1_lo = (qw1 >> sh) & 0x0Fu32;
            let nib0_hi = (qw0 >> (sh + 4u32)) & 0x0Fu32;
            let nib1_hi = (qw1 >> (sh + 4u32)) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib0_lo), d_lo, neg_m_lo));
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib1_lo), d_lo, neg_m_lo));
            sh_w[sh_w_off + 32usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib0_hi), d_hi, neg_m_hi));
            sh_w[sh_w_off + 36usize + byte_i] =
                f16::cast_from(fma(u4_to_f32_unsigned_magic(nib1_hi), d_hi, neg_m_hi));
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 8usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice((wm * 32usize + 16usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice((wm * 32usize + 24usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice((wn * 16usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice((wn * 16usize + 8usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a2, &b0, &c20, &c20);
            cmma::execute(&a3, &b0, &c30, &c30);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b1, &c11, &c11);
            cmma::execute(&a2, &b1, &c21, &c21);
            cmma::execute(&a3, &b1, &c31, &c31);
        }
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base + wm * 32usize,
        r_base + wn * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_cmma8_64x64_metal_kernel(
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sc_w = if row_valid {
            scales[gr * k_tiles + blk]
        } else {
            0u32
        };
        let d = if sub_off == 0usize {
            unpack_f16_lo(sc_w)
        } else {
            unpack_f16_hi(sc_w)
        };
        let s_idx = blk * 2usize + sub_off;
        let qh_w = if row_valid {
            qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let ql_w = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize + wi]
        } else {
            0u32
        };
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_w_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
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
    store_cmma8_64x64_tiles(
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

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights (full warp utilization for `batch <= 32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_cmma8_64x32_metal_kernel(
    qs: &[u32],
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..2usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 2usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights (legacy 160 B or compact 148 B).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_cmma8_64x32_metal_kernel(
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
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;
    let k_pairs = k_tiles / 2usize;

    for blk_pair in 0..k_pairs {
        let blk_lo = blk_pair * 2usize;
        let blk_hi = blk_lo + 1usize;
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let q_base = sb * 32usize + chunk * 8usize + w_kc * 2usize;
        let qw0 = if row_valid {
            qs[gr * qs_stride + q_base]
        } else {
            0u32
        };
        let qw1 = if row_valid {
            qs[gr * qs_stride + q_base + 1usize]
        } else {
            0u32
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                unpack_q4k_compact_chunk(scales_mins, gr * sm_row + sb * 5usize, chunk)
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };

        cmma8_load_x_32x32(
            x, &mut sh_x, tid, blk_lo, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_lo - m_lo);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_lo - m_lo);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();

        cmma8_load_x_32x32(
            x, &mut sh_x, tid, blk_hi, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize + 4usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_hi - m_hi);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_hi - m_hi);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Load `32 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using 128 threads.
#[cube]
pub(crate) fn cmma8_load_x_32x32_128t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

/// Execute `BK=32` (`4 x 8`) step for a 4-simdgroup `64 x 32` CMMA8 workgroup where every warp
/// shares the `32 x 32` `sh_x` tile (`wm = 0`) and owns `16` output rows (`wn = p`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_64x32_4sg_step_bk32(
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
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 1280usize), 40u32);
        cmma::load(
            &mut a1,
            sh_x.slice(8usize * 40usize + k_off, 1280usize),
            40u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(16usize * 40usize + k_off, 1280usize),
            40u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(24usize * 40usize + k_off, 1280usize),
            40u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice((wn * 16usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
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

/// Load `32 x 64` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 72`) using 128 threads.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_load_x_32x64_128t(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    blk_pair: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let k_vec_base = blk_pair * 16usize + x_kv;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv0 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base]
        } else {
            Vector::new(0.0f32)
        };
        let xv1 = if gb < batch_u {
            x[gb * vec4_cols + k_vec_base + 8usize]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv0.extract(c) * x_scale);
            sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c) * x_scale);
        }
    }
}

/// 4-simdgroup (128-thread) `64x32x32` Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights (legacy 160 B or compact 148 B).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_cmma8_64x32_4sg_metal_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_vec4_stride = (cols_u / 256usize) * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 16usize;
    let k_pairs = k_tiles / 2usize;

    for blk_pair in 0..k_pairs {
        let blk_lo = blk_pair * 2usize;
        let blk_hi = blk_lo + 1usize;
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let qv = if row_valid {
            qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_kc]
        } else {
            Vector::new(0u32)
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                unpack_q4k_compact_chunk(scales_mins, gr * sm_row + sb * 5usize, chunk)
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };

        // Phase A: low nibbles (`blk_lo`)
        cmma8_load_x_32x32_128t(
            x, &mut sh_x, tid, blk_lo, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            let dst = sh_w_off + wi * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let nib = (qw >> ((byte_i * 8usize) as u32)) & 0x0Fu32;
                sh_w[dst + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib) * d_lo - m_lo);
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();

        // Phase B: high nibbles (`blk_hi`) from already-loaded `qv` vector register
        cmma8_load_x_32x32_128t(
            x, &mut sh_x, tid, blk_hi, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            let dst = sh_w_off + wi * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let nib = (qw >> ((byte_i * 8usize + 4usize) as u32)) & 0x0Fu32;
                sh_w[dst + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib) * d_hi - m_hi);
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_cmma8_64x32_4sg_metal_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let n_sub = cols_u / 16usize;
    let ql_stride = (cols_u / 256usize) * 32usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 2usize;
    let sub_off = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + sub_off * 16usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32_128t(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let d = if row_valid {
            if compact {
                let (d0, d1) = unpack_q6k_compact_pair(
                    scales,
                    gr * sc_row + (blk >> 3usize) * 5usize,
                    blk & 7usize,
                );
                select(sub_off == 0usize, d0, d1)
            } else {
                let sc_w = scales[gr * sc_row + blk];
                if sub_off == 0usize {
                    unpack_f16_lo(sc_w)
                } else {
                    unpack_f16_hi(sc_w)
                }
            }
        } else {
            0.0f32
        };
        let s_idx = blk * 2usize + sub_off;
        let qh_w = if row_valid {
            qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let ql_w0 = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize]
        } else {
            0u32
        };
        let ql_w1 = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize + 1usize]
        } else {
            0u32
        };
        #[unroll]
        for wi in 0..2usize {
            let ql_w = select(wi == 0usize, ql_w0, ql_w1);
            let qh_shift_base = (wi * 16usize) as u32;
            let dst = sh_w_off + wi * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[dst + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) step: 14.5 KiB shmem, halves barriers.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_64x32_4sg_step_bk64(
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
    #[unroll]
    for k_sub in 0..8usize {
        let k_off = k_sub * 8usize;
        cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
        cmma::load(
            &mut a1,
            sh_x.slice(8usize * 72usize + k_off, 2304usize),
            72u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(16usize * 72usize + k_off, 2304usize),
            72u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(24usize * 72usize + k_off, 2304usize),
            72u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 16usize) * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice((wn * 16usize + 8usize) * 72usize + k_off, 4608usize),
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_cmma8_gate_up_swiglu_tile(
    sh_out_g: &mut Shared<[f32]>,
    sh_out_u: &mut Shared<[f32]>,
    out: &mut [f32],
    gm_mat: &cmma::Matrix<f32>,
    um_mat: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out_g.slice_mut(sh_base, sh_base + 64usize),
        gm_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out_u.slice_mut(sh_base, sh_base + 64usize),
        um_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut idx = lane;
    while idx < 64usize {
        let gm = b_tile + (idx / 8usize);
        let gn = r_tile + (idx % 8usize);
        if gm < batch_u && gn < rows_u {
            let gv = sh_out_g[sh_base + idx];
            let uv = sh_out_u[sh_base + idx];
            out[gm * rows_u + gn] = (gv / (1.0f32 + f32::exp(-gv))) * uv;
        }
        idx += 32usize;
    }
    sync_plane();
}

/// 4-simdgroup (`128t`, `15.5 KiB` shmem) fused `Q4_K` SoA Gate + Up + SwiGLU (`32` rows × `32` batch, `BK=64`).
/// Eliminates the intermediate `gate` and `up` DRAM round-trips and loads `sh_x` once per pair.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_cmma8_gate_up_swiglu_4sg_bk64_metal_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales_mins: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_pairs = cols_u / 64usize;
    let qs_vec4_stride = (cols_u / 256usize) * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out_g = Shared::<[f32]>::new_slice(256usize);
    let mut sh_out_u = Shared::<[f32]>::new_slice(256usize);

    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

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
    let mut bg = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut bu = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    let is_up = tid >= 64usize;
    let lt = tid & 63usize;
    let w_r = lt / 2usize;
    let w_kc = lt % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = (select(is_up, 32usize, 0usize) + w_r) * 72usize + w_kc * 16usize;
    let g_row_off = (p * 8usize) * 72usize;
    let u_row_off = (32usize + p * 8usize) * 72usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        cmma8_load_x_32x64_128t(
            x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let q_idx = gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_kc;
        let qv = if row_valid {
            if is_up { u_qs[q_idx] } else { g_qs[q_idx] }
        } else {
            Vector::new(0u32)
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                let sm_off = gr * sm_row + sb * 5usize;
                if is_up {
                    unpack_q4k_compact_chunk(u_scales_mins, sm_off, chunk)
                } else {
                    unpack_q4k_compact_chunk(g_scales_mins, sm_off, chunk)
                }
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let (sm0, sm1) = if is_up {
                    (u_scales_mins[sm_off], u_scales_mins[sm_off + 1usize])
                } else {
                    (g_scales_mins[sm_off], g_scales_mins[sm_off + 1usize])
                };
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let neg_m_lo = -m_lo;
        let neg_m_hi = -m_hi;
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            let dst = sh_w_off + wi * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let nib_lo = (qw >> sh) & 0x0Fu32;
                let nib_hi = (qw >> (sh + 4u32)) & 0x0Fu32;
                sh_w[dst + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_lo), d_lo, neg_m_lo));
                sh_w[dst + 32usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_hi), d_hi, neg_m_hi));
            }
        }
        sync_cube();
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
            cmma::load(
                &mut a1,
                sh_x.slice(8usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(16usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(24usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(&mut bg, sh_w.slice(g_row_off + k_off, 4608usize), 72u32);
            cmma::load(&mut bu, sh_w.slice(u_row_off + k_off, 4608usize), 72u32);

            cmma::execute(&a0, &bg, &g0, &g0);
            cmma::execute(&a1, &bg, &g1, &g1);
            cmma::execute(&a2, &bg, &g2, &g2);
            cmma::execute(&a3, &bg, &g3, &g3);
            cmma::execute(&a0, &bu, &u0, &u0);
            cmma::execute(&a1, &bu, &u1, &u1);
            cmma::execute(&a2, &bu, &u2, &u2);
            cmma::execute(&a3, &bu, &u3, &u3);
        }
        sync_cube();
    }

    let sh_base = p * 64usize;
    let r_tile = r_base + p * 8usize;
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g0,
        &u0,
        sh_base,
        lane,
        b_base,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g1,
        &u1,
        sh_base,
        lane,
        b_base + 8usize,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g2,
        &u2,
        sh_base,
        lane,
        b_base + 16usize,
        r_tile,
        batch_u,
        rows_u,
    );
    store_cmma8_gate_up_swiglu_tile(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g3,
        &u3,
        sh_base,
        lane,
        b_base + 24usize,
        r_tile,
        batch_u,
        rows_u,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q4_K` SoA.
/// Stages both low and high nibbles of a 64-K chunk together to halve `sync_cube()` barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q4k_cmma8_64x32_4sg_bk64_metal_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_pairs = cols_u / 64usize;
    let qs_vec4_stride = (cols_u / 256usize) * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = (cols_u / 256usize) * sm_stride;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 16usize;

    for blk_pair in 0..k_pairs {
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let k_vec_base = blk_pair * 16usize + x_kv;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv0 = if gb < batch_u {
                x[gb * vec4_cols + k_vec_base]
            } else {
                Vector::new(0.0f32)
            };
            let xv1 = if gb < batch_u {
                x[gb * vec4_cols + k_vec_base + 8usize]
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv0.extract(c));
                sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c));
            }
        }
        let qv = if row_valid {
            qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_kc]
        } else {
            Vector::new(0u32)
        };
        let (d_lo, m_lo, d_hi, m_hi) = if row_valid {
            if compact {
                unpack_q4k_compact_chunk(scales_mins, gr * sm_row + sb * 5usize, chunk)
            } else {
                let sm_off = gr * sm_row + sb * 8usize + chunk * 2usize;
                let sm0 = scales_mins[sm_off];
                let sm1 = scales_mins[sm_off + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            }
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let neg_m_lo = -m_lo;
        let neg_m_hi = -m_hi;
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            let dst = sh_w_off + wi * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let nib_lo = (qw >> sh) & 0x0Fu32;
                let nib_hi = (qw >> (sh + 4u32)) & 0x0Fu32;
                sh_w[dst + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_lo), d_lo, neg_m_lo));
                sh_w[dst + 32usize + byte_i] =
                    f16::cast_from(fma(u4_to_f32_unsigned_magic(nib_hi), d_hi, neg_m_hi));
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_cmma8_64x32_4sg_bk64_metal_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_pairs = cols_u / 64usize;
    let n_sub = cols_u / 16usize;
    let ql_stride = (cols_u / 256usize) * 32usize;
    let sc_row = (cols_u / 256usize) * if compact { 5usize } else { 8usize };

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 2usize;
    let sub_off = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + sub_off * 16usize;

    for blk_pair in 0..k_pairs {
        let k_vec_base = blk_pair * 16usize + x_kv;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv0 = if gb < batch_u {
                x[gb * vec4_cols + k_vec_base]
            } else {
                Vector::new(0.0f32)
            };
            let xv1 = if gb < batch_u {
                x[gb * vec4_cols + k_vec_base + 8usize]
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv0.extract(c));
                sh_x[sh_off + 32usize + c] = f16::cast_from(xv1.extract(c));
            }
        }
        #[unroll]
        for half in 0..2usize {
            let blk = blk_pair * 2usize + half;
            let d = if row_valid {
                if compact {
                    let (d0, d1) = unpack_q6k_compact_pair(
                        scales,
                        gr * sc_row + (blk >> 3usize) * 5usize,
                        blk & 7usize,
                    );
                    select(sub_off == 0usize, d0, d1)
                } else {
                    let sc_w = scales[gr * sc_row + blk];
                    if sub_off == 0usize {
                        unpack_f16_lo(sc_w)
                    } else {
                        unpack_f16_hi(sc_w)
                    }
                }
            } else {
                0.0f32
            };
            let s_idx = blk * 2usize + sub_off;
            let qh_w = if row_valid {
                qh[gr * n_sub + s_idx]
            } else {
                0u32
            };
            let ql_w0 = if row_valid {
                ql[gr * ql_stride + s_idx * 2usize]
            } else {
                0u32
            };
            let ql_w1 = if row_valid {
                ql[gr * ql_stride + s_idx * 2usize + 1usize]
            } else {
                0u32
            };
            let dst_half = sh_w_off + half * 32usize;
            #[unroll]
            for wi in 0..2usize {
                let ql_w = select(wi == 0usize, ql_w0, ql_w1);
                let qh_shift_base = (wi * 16usize) as u32;
                let dst = dst_half + wi * 8usize;
                let neg32d = -32.0f32 * d;
                #[unroll]
                for w_i in 0..8usize {
                    let l_sh = (w_i * 4usize) as u32;
                    let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                    let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                    sh_w[dst + w_i] = f16::cast_from(fma(f32::cast_from(q), d, neg32d));
                }
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// 4-simdgroup (128-thread) `64x32x64` (`BK=64`, `14.5 KiB` shmem) Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_cmma8_64x32_4sg_bk64_metal_kernel(
    qs: &[u32],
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_pairs = cols_u / 64usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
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

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 72usize + w_kc * 32usize;

    for blk_pair in 0..k_pairs {
        cmma8_load_x_32x64_128t(
            x, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, x_scale,
        );
        let blk = blk_pair * 2usize + w_kc;
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..8usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// 4-simdgroup (128-thread) `64x32x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_cmma8_64x32_4sg_metal_kernel(
    qs: &[u32],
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 16usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32_128t(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..4usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 4usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_64x32_4sg_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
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
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights (full warp utilization for `batch <= 32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q6k_cmma8_64x32_metal_kernel(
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
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let n_sub = cols_u / 16usize;
    let ql_stride = (cols_u / 256usize) * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_32x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sc_w = if row_valid {
            scales[gr * k_tiles + blk]
        } else {
            0u32
        };
        let d = if sub_off == 0usize {
            unpack_f16_lo(sc_w)
        } else {
            unpack_f16_hi(sc_w)
        };
        let s_idx = blk * 2usize + sub_off;
        let qh_w = if row_valid {
            qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let ql_w = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize + wi]
        } else {
            0u32
        };
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_w_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
        sync_cube();
        cmma8_16x16_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            p / 4usize,
            p % 4usize,
            1280usize,
        );
        sync_cube();
    }
    store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + (p / 4usize) * 16usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
