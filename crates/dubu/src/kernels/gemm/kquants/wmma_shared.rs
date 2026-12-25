use super::super::*;
use crate::kernels::backend::Device;
use crate::kernels::fp16_util::{
    read_f16_haligned as read_f16_haligned_gemm, read_u32_haligned as read_u32_haligned_gemm,
    sign_ext_i8_f32 as sign_ext_i8_f32_gemm,
};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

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
pub(crate) fn wmma_64x128_load_x_bk64<F: Float>(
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
pub(crate) fn wmma_64x128_step_bk64_w32<F: Float>(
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
pub(crate) fn store_wmma_64x128_tiles_half(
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
#[cube]
pub(crate) fn decode_q4k_direct_scales_gemm(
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
pub(crate) fn wmma_128x128_load_x_bk32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk32: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    #[comptime] stride: usize,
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
        let sh_off = m * stride + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
        }
    }
}
/// Dequantize 16 weights from compact raw GGML `Q6_K` (`210 B/sb`) into `sh_w[sh_row..sh_row+16]`.
/// `sub` is `0..16` (each 16-weight sub-block shares one signed `i8` scale).
#[cube]
pub(crate) fn load_q6k_direct_sub16_to_sh(
    raw: &[u32],
    row_byte_base: usize,
    sb: usize,
    sub: usize,
    valid: bool,
    sh_w: &mut Shared<[f16]>,
    sh_row: usize,
) {
    if !valid {
        let z = f16::new(0.0);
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
pub(crate) fn gemm_plane_grid(dev: &Device, rows: usize) -> (u32, u32, u32) {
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
