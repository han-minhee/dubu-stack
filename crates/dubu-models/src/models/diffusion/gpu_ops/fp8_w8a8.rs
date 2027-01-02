use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use dubu_kernels::kernels::{Device, GpuBuffer};

use super::kernels::grid_2d;

/// Branchless bit-exact OCP FP8 E4M3FN byte -> FP32 decode matching `fp8_e4m3fn_to_f32`.
#[cube]

fn fp8_e4m3fn_decode(byte_val: u32) -> f32 {
    let b = byte_val & 0xFFu32;
    let sign_bit = b & 0x80u32;
    let exp = (b >> 3u32) & 0x0Fu32;
    let man = b & 0x07u32;
    let is_nan = exp == 15u32 && man == 7u32;
    let is_sub = exp == 0u32;
    let normal_bits = (sign_bit << 24u32) | ((exp + 120u32) << 23u32) | (man << 20u32);
    let normal_val = f32::reinterpret(normal_bits);
    let sub_mag = f32::cast_from(man) * 0.001_953_125_f32;
    let sub_val = select(sign_bit != 0u32, -sub_mag, sub_mag);
    select(is_nan, f32::new(0.0), select(is_sub, sub_val, normal_val))
}

/// Portable exact FP8 E4M3FN GEMM fallback (`out[b, r] = scale * sum_c x[b, c] * fp8(w[r, c])`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_f32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] per_row_scale: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (batch as usize) * (rows as usize);
    if idx < total {
        let r_u = rows as usize;
        let c_u = cols as usize;
        let b = idx / r_u;
        let r = idx % r_u;
        let words_per_row = c_u / 4usize;
        let w_base = r * words_per_row;
        let x_base = b * c_u;

        let mut acc = f32::new(0.0);
        for w_i in 0..words_per_row {
            let word = w_packed[w_base + w_i];
            let c0 = x_base + w_i * 4usize;
            acc += x[c0] * fp8_e4m3fn_decode(word);
            acc += x[c0 + 1usize] * fp8_e4m3fn_decode(word >> 8u32);
            acc += x[c0 + 2usize] * fp8_e4m3fn_decode(word >> 16u32);
            acc += x[c0 + 3usize] * fp8_e4m3fn_decode(word >> 24u32);
        }
        let sc = if comptime!(per_row_scale) {
            scales[r]
        } else {
            scales[0usize]
        };
        out[idx] = acc * sc;
    }
}

/// Store one 16x16 FP32 WMMA accumulator fragment with FP8 per-tensor or per-row scale epilogue.
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_fp8_wmma_tile_f32(
    sh_out: &mut Shared<[f32]>,
    scales: &[f32],
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] per_row_scale: bool,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gm = m_tile + lm;
        let gn = n_tile + ln;
        if gm < batch_u && gn < rows_u {
            let sc = if comptime!(per_row_scale) {
                scales[gn]
            } else {
                scales[0usize]
            };
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * sc;
        }
    }
    sync_plane();
}

/// Wave32 `64×128` `BK=32` FP16 WMMA Tensor Core GEMM reading packed 1-byte/weight OCP FP8 E4M3FN
/// weights directly from VRAM and decoding on the fly into `f16` shared tiles (`< 20 KiB` LDS,
/// 2 WGs/CU on RDNA 3.5).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_wmma_64x128_w32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] stride: usize,
    #[comptime] per_row_scale: bool,
) {
    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    // L2 cache swizzling in 8-wide N-tile strips to maximize weight L2 reuse across M tiles.
    let tile_idx = if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    };
    let b_base = (tile_idx / n_tiles) * 64usize;
    let r_base = (tile_idx % n_tiles) * 128usize;

    let tid = UNIT_POS_X as usize; // 0..128 (4 Wave32 planes)
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 2usize; // 0..2 -> 32 rows of M
    let wn = p % 2usize; // 0..2 -> 64 cols of N

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * stride);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * stride);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let kv = tid % 8usize;
    let r0 = tid / 8usize; // 0..16
    let k_tiles = cols_u / 32usize;
    let total_sh_x = 64usize * stride;
    let total_sh_w = 128usize * stride;

    for kt in 0..k_tiles {
        let k_word_off = kt * 8usize + kv;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 16usize + r0;
            let gm = b_base + lm;
            let xv = if gm < batch_u {
                x[gm * vec4_cols + k_word_off]
            } else {
                Vector::new(0.0f32)
            };
            let x_off = lm * stride + kv * 4usize;
            #[unroll]
            for j in 0..4usize {
                sh_x[x_off + j] = f16::cast_from(xv.extract(j));
            }
        }
        #[unroll]
        for pass in 0..8usize {
            let ln = pass * 16usize + r0;
            let gn = r_base + ln;
            let word = if gn < rows_u {
                w_packed[gn * words_per_row + k_word_off]
            } else {
                0u32
            };
            let w_off = ln * stride + kv * 4usize;
            sh_w[w_off] = f16::cast_from(fp8_e4m3fn_decode(word));
            sh_w[w_off + 1usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 8u32));
            sh_w[w_off + 2usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 16u32));
            sh_w[w_off + 3usize] = f16::cast_from(fp8_e4m3fn_decode(word >> 24u32));
        }
        sync_cube();

        let x_base = wm * 32usize * stride;
        let w_base = wn * 64usize * stride;
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_base + k_off, total_sh_x),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 16usize * stride + k_off, total_sh_x),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(w_base + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(w_base + 16usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b2,
                sh_w.slice(w_base + 32usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::load(
                &mut b3,
                sh_w.slice(w_base + 48usize * stride + k_off, total_sh_w),
                stride as u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a0, &b2, &c02, &c02);
            cmma::execute(&a0, &b3, &c03, &c03);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
            cmma::execute(&a1, &b2, &c12, &c12);
            cmma::execute(&a1, &b3, &c13, &c13);
        }
        sync_cube();
    }

    let m0 = b_base + wm * 32usize;
    let n0 = r_base + wn * 64usize;
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c00,
        p,
        lane,
        m0,
        n0,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c01,
        p,
        lane,
        m0,
        n0 + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c02,
        p,
        lane,
        m0,
        n0 + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c03,
        p,
        lane,
        m0,
        n0 + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c10,
        p,
        lane,
        m0 + 16usize,
        n0,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c11,
        p,
        lane,
        m0 + 16usize,
        n0 + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c12,
        p,
        lane,
        m0 + 16usize,
        n0 + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    store_fp8_wmma_tile_f32(
        &mut sh_out,
        scales,
        out,
        &c13,
        p,
        lane,
        m0 + 16usize,
        n0 + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
}

const FP8_LDK32_V8: usize = 5;

#[inline]
fn is_rdna3_hip_wmma(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(
            dev.profile.family,
            dubu_core::core::TargetFamily::AmdRdnaUma
        )
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && !dubu_kernels::kernels::tunables::disable_rdna3_manual_wmma()
}

/// Fast branchless bit-exact OCP FP8 E4M3FN byte -> FP16 decode (all 256 byte values).
#[cube]
fn fp8_e4m3fn_decode_f16(byte_val: u32) -> f16 {
    let b = byte_val & 0xFFu32;
    let abs_b = b & 0x7Fu32;
    let sign_bit = b & 0x80u32;
    let normal = f32::reinterpret((sign_bit << 24u32) | ((abs_b << 20u32) + 0x3C00_0000u32));
    let sub_mag = f32::cast_from(abs_b) * 0.001_953_125_f32;
    let sub = select(sign_bit != 0u32, -sub_mag, sub_mag);
    let val = select(
        abs_b == 0x7Fu32,
        f32::new(0.0),
        select(abs_b < 8u32, sub, normal),
    );
    f16::cast_from(val)
}

#[cube]
fn fp8_pack_f16x8(
    v0: f16,
    v1: f16,
    v2: f16,
    v3: f16,
    v4: f16,
    v5: f16,
    v6: f16,
    v7: f16,
) -> Vector<f16, Const<8>> {
    let mut out = Vector::<f16, Const<8>>::empty();
    out.insert(0usize, v0);
    out.insert(1usize, v1);
    out.insert(2usize, v2);
    out.insert(3usize, v3);
    out.insert(4usize, v4);
    out.insert(5usize, v5);
    out.insert(6usize, v6);
    out.insert(7usize, v7);
    out
}

#[cube]
fn fp8_lut_u32x2_to_f16x8(lut: &Shared<[f16]>, w0: u32, w1: u32) -> Vector<f16, Const<8>> {
    fp8_pack_f16x8(
        lut[(w0 & 0xFFu32) as usize],
        lut[((w0 >> 8u32) & 0xFFu32) as usize],
        lut[((w0 >> 16u32) & 0xFFu32) as usize],
        lut[(w0 >> 24u32) as usize],
        lut[(w1 & 0xFFu32) as usize],
        lut[((w1 >> 8u32) & 0xFFu32) as usize],
        lut[((w1 >> 16u32) & 0xFFu32) as usize],
        lut[(w1 >> 24u32) as usize],
    )
}

#[cube]
fn fp8_zero_rdna3_acc() -> Array<Vector<f32, Const<1>>> {
    let mut c = Array::<Vector<f32, Const<1>>>::new(8usize);
    let z = Vector::<f32, Const<1>>::new(0.0f32);
    #[unroll]
    for i in 0..8usize {
        c[i] = z;
    }
    c
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn fp8_store_tile_rdna3(
    out: &mut [f32],
    scales: &[f32],
    c: &Array<Vector<f32, Const<1>>>,
    lane16: usize,
    half: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] per_row_scale: bool,
) {
    let gn = r_tile + lane16;
    if gn < rows_u {
        let sc = if comptime!(per_row_scale) {
            scales[gn]
        } else {
            scales[0usize]
        };
        #[unroll]
        for i in 0..8usize {
            let gm = b_tile + i * 2usize + half;
            if gm < batch_u {
                out[gm * rows_u + gn] = c[i].extract(0usize) * sc;
            }
        }
    }
}

/// RDNA 3 / 3.5 Wave32 `128×128` `BK=32` software-pipelined native `v_wmma_f32_16x16x16_f16`
/// OCP FP8 E4M3FN GEMM.
///
/// Uses 8 Wave32 warps (256 threads), `16B` vectorized `Vector<u32, Const<4>>` weight loads
/// (16 FP8 weights per thread per `BK=32` tile = half the VRAM traffic of BF16), a 256-entry
/// shared-memory `f16` decode LUT (`512 B`, initialized once across all 256 threads; `20.5 KiB`
/// total LDS = 3 WGs/CU), register-prefetched software pipelining overlapping next-tile global
/// loads with all 16 WMMA ops, and direct VGPR-to-global coalesced scale epilogue.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_fp8_e4m3_wmma_128x128_bk32_rdna3_kernel(
    w_packed: &[Vector<u32, Const<4>>],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] per_row_scale: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let lane16 = lane & 15usize;
    let half = lane >> 4usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    let swz = if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    };
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_cols = cols_u / 16usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * FP8_LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * FP8_LDK32_V8, 16usize);
    let mut sh_lut = Shared::<[f16]>::new_slice(256usize);
    sh_lut[tid] = fp8_e4m3fn_decode_f16(tid as u32);
    sync_cube();

    let wm = p / 2usize;
    let wn = p % 2usize;

    let mut c00 = fp8_zero_rdna3_acc();
    let mut c01 = fp8_zero_rdna3_acc();
    let mut c02 = fp8_zero_rdna3_acc();
    let mut c03 = fp8_zero_rdna3_acc();
    let mut c10 = fp8_zero_rdna3_acc();
    let mut c11 = fp8_zero_rdna3_acc();
    let mut c12 = fp8_zero_rdna3_acc();
    let mut c13 = fp8_zero_rdna3_acc();

    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 16usize, 16usize);
    let mut a0 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut a1 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut b0 = Array::<Vector<f16, Const<8>>>::new(2usize);

    let x_kv = tid % 4usize;
    let x_r0 = tid / 4usize;
    let gb0 = b_base + x_r0;
    let gb1 = b_base + x_r0 + 64usize;
    let ok_x0 = gb0 < batch_u;
    let ok_x1 = gb1 < batch_u;
    let sh_x0 = x_r0 * FP8_LDK32_V8 + x_kv;
    let sh_x1 = (x_r0 + 64usize) * FP8_LDK32_V8 + x_kv;

    let w_pair = tid % 2usize;
    let w_row = tid / 2usize;
    let gr = r_base + w_row;
    let ok_w = gr < rows_u;
    let sh_w_base = w_row * FP8_LDK32_V8 + w_pair * 2usize;

    let x_row0 = (wm * 32usize + lane16) * FP8_LDK32_V8;
    let x_row1 = (wm * 32usize + 16usize + lane16) * FP8_LDK32_V8;
    let w_row_base = (wn * 64usize + lane16) * FP8_LDK32_V8;
    let z4 = Vector::new(0.0f32);
    let zu4 = Vector::new(0u32);

    // Prologue: load tile 0 into registers and store to LDS.
    let mut xv0a = if ok_x0 {
        x[gb0 * vec4_cols + x_kv * 2usize]
    } else {
        z4
    };
    let mut xv0b = if ok_x0 {
        x[gb0 * vec4_cols + x_kv * 2usize + 1usize]
    } else {
        z4
    };
    let mut xv1a = if ok_x1 {
        x[gb1 * vec4_cols + x_kv * 2usize]
    } else {
        z4
    };
    let mut xv1b = if ok_x1 {
        x[gb1 * vec4_cols + x_kv * 2usize + 1usize]
    } else {
        z4
    };
    let mut wq = if ok_w {
        w_packed[gr * vec4_w_cols + w_pair]
    } else {
        zu4
    };

    sh_x[sh_x0] = fp8_pack_f16x8(
        f16::cast_from(xv0a.extract(0usize)),
        f16::cast_from(xv0a.extract(1usize)),
        f16::cast_from(xv0a.extract(2usize)),
        f16::cast_from(xv0a.extract(3usize)),
        f16::cast_from(xv0b.extract(0usize)),
        f16::cast_from(xv0b.extract(1usize)),
        f16::cast_from(xv0b.extract(2usize)),
        f16::cast_from(xv0b.extract(3usize)),
    );
    sh_x[sh_x1] = fp8_pack_f16x8(
        f16::cast_from(xv1a.extract(0usize)),
        f16::cast_from(xv1a.extract(1usize)),
        f16::cast_from(xv1a.extract(2usize)),
        f16::cast_from(xv1a.extract(3usize)),
        f16::cast_from(xv1b.extract(0usize)),
        f16::cast_from(xv1b.extract(1usize)),
        f16::cast_from(xv1b.extract(2usize)),
        f16::cast_from(xv1b.extract(3usize)),
    );
    sh_w[sh_w_base] = fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(0usize), wq.extract(1usize));
    sh_w[sh_w_base + 1usize] =
        fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(2usize), wq.extract(3usize));
    sync_cube();

    for blk in 0..k_tiles {
        let next_blk = blk + 1usize;
        let has_next = next_blk < k_tiles;
        // Software-pipelined prefetch: issue global loads for `next_blk` BEFORE the 16 WMMAs.
        if has_next {
            let x_col = next_blk * 8usize + x_kv * 2usize;
            if ok_x0 {
                let off0 = gb0 * vec4_cols + x_col;
                xv0a = x[off0];
                xv0b = x[off0 + 1usize];
            }
            if ok_x1 {
                let off1 = gb1 * vec4_cols + x_col;
                xv1a = x[off1];
                xv1b = x[off1 + 1usize];
            }
            if ok_w {
                wq = w_packed[gr * vec4_w_cols + next_blk * 2usize + w_pair];
            }
        }

        #[unroll]
        for k_sub in 0..2usize {
            let k_v8 = k_sub * 2usize;
            a0[0usize] = sh_x[x_row0 + k_v8];
            a0[1usize] = sh_x[x_row0 + k_v8 + 1usize];
            a1[0usize] = sh_x[x_row1 + k_v8];
            a1[1usize] = sh_x[x_row1 + k_v8 + 1usize];

            // Note: cubecl's RDNA manual WMMA lowering swaps (A, B) before issuing
            // `v_wmma_f32_16x16x16_f16`, so passing (&b0, &a0) feeds (X, W) to the hardware
            // instruction and leaves lane (half, lane16) holding D[m = i*2 + half, n = lane16]
            // for 100% coalesced row-major stores.
            b0[0usize] = sh_w[w_row_base + k_v8];
            b0[1usize] = sh_w[w_row_base + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c00);
            def.execute_inplace(&b0, &a1, &mut c10);

            let w1 = w_row_base + 16usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w1 + k_v8];
            b0[1usize] = sh_w[w1 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c01);
            def.execute_inplace(&b0, &a1, &mut c11);

            let w2 = w_row_base + 32usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w2 + k_v8];
            b0[1usize] = sh_w[w2 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c02);
            def.execute_inplace(&b0, &a1, &mut c12);

            let w3 = w_row_base + 48usize * FP8_LDK32_V8;
            b0[0usize] = sh_w[w3 + k_v8];
            b0[1usize] = sh_w[w3 + k_v8 + 1usize];
            def.execute_inplace(&b0, &a0, &mut c03);
            def.execute_inplace(&b0, &a1, &mut c13);
        }

        if has_next {
            sync_cube();
            sh_x[sh_x0] = fp8_pack_f16x8(
                f16::cast_from(xv0a.extract(0usize)),
                f16::cast_from(xv0a.extract(1usize)),
                f16::cast_from(xv0a.extract(2usize)),
                f16::cast_from(xv0a.extract(3usize)),
                f16::cast_from(xv0b.extract(0usize)),
                f16::cast_from(xv0b.extract(1usize)),
                f16::cast_from(xv0b.extract(2usize)),
                f16::cast_from(xv0b.extract(3usize)),
            );
            sh_x[sh_x1] = fp8_pack_f16x8(
                f16::cast_from(xv1a.extract(0usize)),
                f16::cast_from(xv1a.extract(1usize)),
                f16::cast_from(xv1a.extract(2usize)),
                f16::cast_from(xv1a.extract(3usize)),
                f16::cast_from(xv1b.extract(0usize)),
                f16::cast_from(xv1b.extract(1usize)),
                f16::cast_from(xv1b.extract(2usize)),
                f16::cast_from(xv1b.extract(3usize)),
            );
            sh_w[sh_w_base] =
                fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(0usize), wq.extract(1usize));
            sh_w[sh_w_base + 1usize] =
                fp8_lut_u32x2_to_f16x8(&sh_lut, wq.extract(2usize), wq.extract(3usize));
            sync_cube();
        }
    }

    let bm = b_base + wm * 32usize;
    let bm1 = bm + 16usize;
    let rn = r_base + wn * 64usize;
    fp8_store_tile_rdna3(
        out,
        scales,
        &c00,
        lane16,
        half,
        bm,
        rn,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c01,
        lane16,
        half,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c02,
        lane16,
        half,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c03,
        lane16,
        half,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c10,
        lane16,
        half,
        bm1,
        rn,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c11,
        lane16,
        half,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c12,
        lane16,
        half,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
    fp8_store_tile_rdna3(
        out,
        scales,
        &c13,
        lane16,
        half,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        per_row_scale,
    );
}

/// Dispatch native GPU OCP FP8 E4M3FN GEMM (RDNA 3/3.5 `128×128` native WMMA on HIP,
/// portable Wave32 `64×128` CMMA on other Wave32 targets, and exact F32 fallback otherwise).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_e4m3_gpu(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) {
    if batch == 0 || rows == 0 || cols == 0 {
        return;
    }
    if dev.profile.backend_name == "cuda"
        && dubu_kernels::kernels::cuda::gemm_f8_e4m3_cp_async_wmma_cuda(
            dev,
            w_packed,
            per_row_scale.then_some(scales),
            x,
            out,
            batch,
            rows,
            cols,
        )
    {
        return;
    }
    if batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4)
        && is_rdna3_hip_wmma(dev)
    {
        let gx = rows.div_ceil(128) as u32;
        let gy = batch.div_ceil(128) as u32;
        unsafe {
            gemm_fp8_e4m3_wmma_128x128_bk32_rdna3_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(256),
                w_packed.as_vec4_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                per_row_scale,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
    {
        let gx = rows.div_ceil(128) as u32;
        let gy = batch.div_ceil(64) as u32;
        let stride = dev.wmma_f16_stride(32);
        unsafe {
            gemm_fp8_e4m3_wmma_64x128_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(128),
                w_packed.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                stride,
                per_row_scale,
            );
        }
        dev.record_launch();
        return;
    }
    if dubu_kernels::kernels::gemm::try_gemm_fp8_e4m3_xmx_or_tiled(
        dev,
        w_packed,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        per_row_scale,
    ) {
        return;
    }

    let total = batch * rows;
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        gemm_fp8_e4m3_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            w_packed.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            per_row_scale,
        );
    }
    dev.record_launch();
}

/// Portable exact per-row W8A8 INT8 GEMM (`out[b, r] = scales[r] * sum_c x[b, c] * i8(w[r, c])`).
#[cube]
fn unpack_i8_from_u32(word: u32, shift: u32) -> f32 {
    let byte = (word >> shift) & 0xFFu32;
    let signed = select(
        byte >= 128u32,
        i32::cast_from(byte) - 256i32,
        i32::cast_from(byte),
    );
    f32::cast_from(signed)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_w8a8_per_row_f32_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (batch as usize) * (rows as usize);
    if idx < total {
        let r_u = rows as usize;
        let c_u = cols as usize;
        let b = idx / r_u;
        let r = idx % r_u;
        let words_per_row = c_u / 4usize;
        let w_base = r * words_per_row;
        let x_base = b * c_u;

        let mut acc = f32::new(0.0);
        for w_i in 0..words_per_row {
            let word = w_packed[w_base + w_i];
            let c0 = x_base + w_i * 4usize;
            acc += x[c0] * unpack_i8_from_u32(word, 0u32);
            acc += x[c0 + 1usize] * unpack_i8_from_u32(word, 8u32);
            acc += x[c0 + 2usize] * unpack_i8_from_u32(word, 16u32);
            acc += x[c0 + 3usize] * unpack_i8_from_u32(word, 24u32);
        }
        out[idx] = acc * scales[r];
    }
}

/// Portable exact per-row W8A8 INT8 GEMM fallback (used on non-HIP targets or small/unaligned shapes).
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8_per_row_f32_gpu(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    let total = batch * rows;
    if total == 0 || cols == 0 {
        return;
    }
    if dubu_kernels::kernels::gemm::try_gemm_w8a8_per_row_xmx_or_tiled(
        dev, w_packed, scales, x, out, batch, rows, cols,
    ) {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        gemm_w8a8_per_row_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            w_packed.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
