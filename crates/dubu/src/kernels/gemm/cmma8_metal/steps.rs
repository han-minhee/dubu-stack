use super::*;

/// Vectorized 64-bit `half4` threadgroup store helper (`f32x4 * scale -> f16x4`).
#[cube]
pub(in crate::kernels::gemm) fn store_sh_x_f16_v4(
    sh_x: &mut Shared<[f16]>,
    off_v4: usize,
    xv: Vector<f32, Const<4>>,
    x_scale: f32,
) {
    let sh_v4 = sh_x.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    let mut hv = Vector::<f16, Const<4>>::empty();
    #[unroll]
    for c in 0..4usize {
        hv.insert(c, f16::cast_from(xv.extract(c) * x_scale));
    }
    sh_v4[off_v4] = hv;
}

/// Load `64 x 32` `X` tile (`f32 vec4 -> f16x4`) into `sh_x` (`stride = 40`) using 256 threads.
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
        store_sh_x_f16_v4(sh_x, m * 10usize + x_kv, xv, x_scale);
    }
}

/// Load `32 x 32` `X` tile (`f32 vec4 -> f16x4`) into `sh_x` (`stride = 40`) using 256 threads.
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
    store_sh_x_f16_v4(sh_x, m * 10usize + x_kv, xv, x_scale);
}

/// Load `16 x 32` `X` tile (`f32 vec4 -> f16x4`) into `sh_x` (`stride = 40`) using 128 threads.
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
    store_sh_x_f16_v4(sh_x, m * 10usize + x_kv, xv, x_scale);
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
pub(in crate::kernels::gemm) fn store_cmma8_tile_8x8(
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
