//! Cross-vendor INT8 (`W8A8` per-row) and OCP FP8 (`E4M3FN`) DiT GEMM kernels.
//!
//! Provides:
//! - Intel Xe/Xe2/Xe3 XMX (`8x16x16`) kernels (`BM=16/32/64, BN=64, BK=64, CubeDim=256`)
//!   using a bit-exact `512 B` 256-entry `f16` SLM decode LUT, `vec4<u32>` packed loads,
//!   and scale-hoisted epilogues (zero scale multiply inside the K loop).
//! - Portable register-tiled SLM `f32` kernels (`BM=32, BN=64, BK=32, CubeDim=256`,
//!   `2x4` outputs per thread, `12 KiB` SLM) for non-XMX targets such as Adreno X2-90 and
//!   Apple Silicon `metal-native` (eliminating the 1-thread-per-element scalar fallback).
//! - Capability readiness helper [`can_use_xmx_i8`] for future Intel Xe3 `8x16x32` INT8 DPAS.

use super::*;

/// Dispatch strategy selected for packed FP8 (`E4M3FN`) or `W8A8 INT8` DiT GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitQuantDispatch {
    /// Intel XMX `8x16x16` (`f16 x f16 -> f32`) with 256-entry SLM decode LUT.
    XmxF16,
    /// Portable SLM-tiled `vec4` `f32` GEMM (`BM=32, BN=64, BK=32`, 8 outputs/thread).
    TiledF32,
    /// Caller should use its scalar/small-batch fallback.
    Fallback,
}

/// Bit-exact host-side OCP FP8 E4M3FN byte -> `f32` decode (`0x7F`/`0xFF` NaN -> `0.0`).
#[inline]
pub fn fp8_e4m3fn_decode_f32_host(byte: u8) -> f32 {
    let b = byte as u32;
    let abs_b = b & 0x7F;
    let sign_bit = b & 0x80;
    if abs_b == 0x7F {
        return 0.0;
    }
    if abs_b < 8 {
        let mag = (abs_b as f32) * 0.001_953_125_f32;
        if sign_bit != 0 { -mag } else { mag }
    } else {
        f32::from_bits((sign_bit << 24) | ((abs_b << 20) + 0x3C00_0000))
    }
}

/// Bit-exact host-side signed INT8 byte -> `f32` decode (`-128.0..=127.0`).
#[inline]
pub fn i8_byte_decode_f32_host(byte: u8) -> f32 {
    (byte as i8) as f32
}

/// Whether Intel XMX `8x16x32` INT8 DPAS (`i8 x i8 -> i32`) is exposed by CubeCL on `dev`.
///
/// Reserved for promoting `W8A8 INT8` / `Q8_0` prefill to native 2x-rate DPAS once drivers
/// and CubeCL emit cooperative `8x16x32` `i8` matrix descriptors.
#[inline]
pub fn can_use_xmx_i8(dev: &Device) -> bool {
    dev.profile.family == dubu_core::core::TargetFamily::IntelGpu
        && dev.supports_cmma_xmx_i8_i32
        && dev.profile.max_shared_mem_bytes >= 24 * 1024
        && dev.plane_size_min >= 16
}

/// Pure host-testable dispatch selector for FP8/INT8 DiT GEMMs.
#[inline]
pub fn select_dit_quant_dispatch(
    xmx_available: bool,
    xmx_256t_ok: bool,
    max_shared_mem_bytes: usize,
    batch: usize,
    rows: usize,
    cols: usize,
    w_vec4_aligned: bool,
    x_vec4_aligned: bool,
) -> DitQuantDispatch {
    if batch == 0 || rows == 0 || cols == 0 {
        return DitQuantDispatch::Fallback;
    }
    if xmx_available
        && xmx_256t_ok
        && batch >= 9
        && cols.is_multiple_of(64)
        && w_vec4_aligned
        && x_vec4_aligned
        && max_shared_mem_bytes >= 24 * 1024
    {
        return DitQuantDispatch::XmxF16;
    }
    if batch >= 4 && cols.is_multiple_of(32) && x_vec4_aligned && max_shared_mem_bytes >= 16 * 1024
    {
        return DitQuantDispatch::TiledF32;
    }
    DitQuantDispatch::Fallback
}

/// Branchless bit-exact OCP FP8 E4M3FN byte -> IEEE `f16` (exact for all 256 byte values).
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

/// Branchless bit-exact OCP FP8 E4M3FN byte -> `f32`.
#[cube]
pub(super) fn fp8_e4m3fn_decode_f32(byte_val: u32) -> f32 {
    let b = byte_val & 0xFFu32;
    let abs_b = b & 0x7Fu32;
    let sign_bit = b & 0x80u32;
    let normal = f32::reinterpret((sign_bit << 24u32) | ((abs_b << 20u32) + 0x3C00_0000u32));
    let sub_mag = f32::cast_from(abs_b) * 0.001_953_125_f32;
    let sub = select(sign_bit != 0u32, -sub_mag, sub_mag);
    select(
        abs_b == 0x7Fu32,
        f32::new(0.0),
        select(abs_b < 8u32, sub, normal),
    )
}

/// Decode one byte (`0..255`) as two's-complement `i8` -> IEEE `f16` (exact for all 256 values).
#[cube]
fn i8_byte_decode_f16(byte_val: u32) -> f16 {
    f16::cast_from(sign_extend_i8(byte_val & 0xFFu32))
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_tile_scaled(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    scales: &[f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] per_row_scale: bool,
) {
    let sh_base = p * 128usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut idx = lane;
    while idx < 128usize {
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
        idx += plane_dim;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_bm_2x2_tiles_scaled(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    scales: &[f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
    #[comptime] per_row_scale: bool,
) {
    if bm == 64usize {
        let m0 = if two_m {
            b_base + (p / 2usize) * 16usize
        } else {
            b_base + (p / 2usize) * 8usize
        };
        let n0 = r_base + (p % 2usize) * 32usize;
        if two_m {
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c0,
                p,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
                per_row_scale,
            );
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c1,
                p,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                per_row_scale,
            );
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c2,
                p,
                lane,
                plane_dim,
                m0 + 8usize,
                n0,
                batch_u,
                rows_u,
                per_row_scale,
            );
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c3,
                p,
                lane,
                plane_dim,
                m0 + 8usize,
                n0 + 16usize,
                batch_u,
                rows_u,
                per_row_scale,
            );
        } else {
            // SIMD16 (16 planes): two-wave epilogue reusing 8 x 128-f32 slots in `sh_out`.
            if p < 8usize {
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c0,
                    p,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c1,
                    p,
                    lane,
                    plane_dim,
                    m0,
                    n0 + 16usize,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
            }
            sync_cube();
            if p >= 8usize {
                let slot = p - 8usize;
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c0,
                    slot,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c1,
                    slot,
                    lane,
                    plane_dim,
                    m0,
                    n0 + 16usize,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
            }
        }
    } else if bm == 32usize {
        if two_m {
            let m0 = b_base + (p / 2usize) * 8usize;
            let n0 = r_base + (p % 2usize) * 32usize;
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c0,
                p,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
                per_row_scale,
            );
            store_xmx_tile_scaled(
                sh_out,
                out,
                scales,
                c1,
                p,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                per_row_scale,
            );
        } else {
            let m0 = b_base + (p / 4usize) * 8usize;
            let n0 = r_base + (p % 4usize) * 16usize;
            if p < 8usize {
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c0,
                    p,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
            }
            sync_cube();
            if p >= 8usize {
                store_xmx_tile_scaled(
                    sh_out,
                    out,
                    scales,
                    c0,
                    p - 8usize,
                    lane,
                    plane_dim,
                    m0,
                    n0,
                    batch_u,
                    rows_u,
                    per_row_scale,
                );
            }
        }
    } else if two_m || p < 8usize {
        let m0 = b_base + (p / 4usize) * 8usize;
        let n0 = r_base + (p % 4usize) * 16usize;
        store_xmx_tile_scaled(
            sh_out,
            out,
            scales,
            c0,
            p,
            lane,
            plane_dim,
            m0,
            n0,
            batch_u,
            rows_u,
            per_row_scale,
        );
    }
}

/// Decode 4 packed bytes from `word` via a 256-entry `f16` SLM LUT into `sh_w[off..off+4]`.
#[cube]
fn decode_lut_word_to_sh(sh_lut: &Shared<[f16]>, sh_w: &mut Shared<[f16]>, off: usize, word: u32) {
    sh_w[off] = sh_lut[(word & 0xFFu32) as usize];
    sh_w[off + 1usize] = sh_lut[((word >> 8u32) & 0xFFu32) as usize];
    sh_w[off + 2usize] = sh_lut[((word >> 16u32) & 0xFFu32) as usize];
    sh_w[off + 3usize] = sh_lut[(word >> 24u32) as usize];
}

/// Intel XMX `8x16x16` GEMM for packed 1-byte/weight OCP FP8 (`E4M3FN`) or `W8A8 INT8`
/// (`BM=16/32/64, BN=64, BK=64, CubeDim=256`, `20.5 KiB` max SLM at `BM=64`).
///
/// Uses ALL 256 threads cooperatively to load `X` (`vec4<f32>`) and decode `W` (`vec4<u32>` =
/// 16 packed weights per thread) through a bit-exact `512 B` 256-entry `f16` SLM LUT, with
/// per-row or per-tensor scales hoisted strictly to the epilogue.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_packed_b8_xmx_64x64_bk64_256t_kernel(
    w_packed: &[Vector<u32, Const<4>>],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
    #[comptime] per_row_scale: bool,
    #[comptime] is_fp8: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * bm;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_cols = cols_u / 16usize;
    let k_tiles = cols_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * 64usize));
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);
    let mut sh_lut = Shared::<[f16]>::new_slice(256usize);
    sh_lut[tid] = if comptime!(is_fp8) {
        fp8_e4m3fn_decode_f16(tid as u32)
    } else {
        i8_byte_decode_f16(tid as u32)
    };
    sync_cube();

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    // 256 threads = 64 rows x 4 vec4<u32> words (100% cooperative W load, zero idle threads).
    let w_r = tid / 4usize;
    let w_v = tid % 4usize;
    let gr = r_base + w_r;
    let ok_w = gr < rows_u;
    let sh_w_off = w_r * 64usize + w_v * 16usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_64_pad0(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm, 256usize,
        );
        let wv = if ok_w {
            w_packed[gr * vec4_w_cols + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        decode_lut_word_to_sh(&sh_lut, &mut sh_w, sh_w_off, wv.extract(0usize));
        decode_lut_word_to_sh(&sh_lut, &mut sh_w, sh_w_off + 4usize, wv.extract(1usize));
        decode_lut_word_to_sh(&sh_lut, &mut sh_w, sh_w_off + 8usize, wv.extract(2usize));
        decode_lut_word_to_sh(&sh_lut, &mut sh_w, sh_w_off + 12usize, wv.extract(3usize));
        sync_cube();
        cmma_xmx_step_bm_bk64_256t(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, bm, two_m);
        sync_cube();
    }

    store_xmx_bm_2x2_tiles_scaled(
        &mut sh_out,
        out,
        scales,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        bm,
        two_m,
        per_row_scale,
    );
}

mod tiled;
use tiled::gemm_packed_b8_tiled_f32_32x64_kernel;

#[allow(clippy::too_many_arguments)]
fn try_launch_packed_b8_xmx_or_tiled(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
    is_fp8: bool,
) -> bool {
    let min_scales = if per_row_scale { rows } else { 1 };
    let Some(min_out) = batch.checked_mul(rows) else {
        return false;
    };
    if scales.len < min_scales || out.len < min_out {
        return false;
    }
    let mode = select_dit_quant_dispatch(
        can_use_xmx(dev),
        can_use_xmx_256t_pad0(dev),
        dev.profile.max_shared_mem_bytes,
        batch,
        rows,
        cols,
        w_packed.len.is_multiple_of(4),
        x.len.is_multiple_of(4),
    );
    match mode {
        DitQuantDispatch::XmxF16 => {
            let bm = select_xmx_bm(batch);
            let two_m = dev.profile.plane_dim == 32;
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(bm) as u32, 1);
            unsafe {
                gemm_packed_b8_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    bm,
                    two_m,
                    per_row_scale,
                    is_fp8,
                );
            }
            dev.record_launch();
            true
        }
        DitQuantDispatch::TiledF32 => {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_packed_b8_tiled_f32_32x64_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    per_row_scale,
                    is_fp8,
                );
            }
            dev.record_launch();
            true
        }
        DitQuantDispatch::Fallback => false,
    }
}

/// Dispatch Intel XMX (`8x16x16` + `512 B` LUT) or portable SLM-tiled `vec4` GEMM for packed
/// OCP FP8 (`E4M3FN`, 4 bytes/`u32`) DiT weights with hoisted per-row or per-tensor scales.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_fp8_e4m3_xmx_or_tiled(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) -> bool {
    try_launch_packed_b8_xmx_or_tiled(
        dev,
        w_packed,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        per_row_scale,
        true,
    )
}

/// Dispatch Intel XMX (`8x16x16` + `512 B` LUT) or portable SLM-tiled `vec4` GEMM for packed
/// `W8A8` per-row signed `INT8` (4 bytes/`u32`) DiT weights with hoisted per-row scales.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_xmx_or_tiled(
    dev: &Device,
    w_packed: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if dev.profile.backend_name == "cuda"
        && crate::kernels::cuda::try_gemm_w8a8_per_row_cp_async_wmma_cuda(
            dev, w_packed, scales, x, out, batch, rows, cols,
        )
    {
        return true;
    }
    try_launch_packed_b8_xmx_or_tiled(
        dev, w_packed, scales, x, out, batch, rows, cols, true, false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3fn_and_i8_lut_decoders_are_bit_exact() {
        for b in 0u8..=255u8 {
            let got = fp8_e4m3fn_decode_f32_host(b);
            let expected = if (b & 0x7F) == 0x7F {
                0.0
            } else {
                dubu_core::core::quant::dequantize_f8_e4m3_byte(b)
            };
            assert_eq!(got.to_bits(), expected.to_bits(), "fp8 byte=0x{b:02x}");
            // Every finite FP8 E4M3FN value fits exactly in IEEE f16 with zero rounding error.
            let h = f16::from_f32(got);
            assert_eq!(
                h.to_f32().to_bits(),
                got.to_bits(),
                "fp8->f16 lossy 0x{b:02x}"
            );

            let i8_got = i8_byte_decode_f32_host(b);
            assert_eq!(i8_got, (b as i8) as f32);
            assert_eq!(f16::from_f32(i8_got).to_f32(), i8_got);
        }
        assert_eq!(fp8_e4m3fn_decode_f32_host(0x7E), 448.0);
        assert_eq!(fp8_e4m3fn_decode_f32_host(0xFE), -448.0);
        assert_eq!(fp8_e4m3fn_decode_f32_host(0x7F), 0.0);
        assert_eq!(fp8_e4m3fn_decode_f32_host(0xFF), 0.0);
    }

    #[test]
    fn dit_quant_dispatch_routes_xe3_adreno_and_metal() {
        // Intel Xe3 (XMX available, 32 KiB+ SLM, aligned BK=64) -> XmxF16.
        assert_eq!(
            select_dit_quant_dispatch(true, true, 64 * 1024, 64, 4096, 4096, true, true),
            DitQuantDispatch::XmxF16
        );
        // Adreno X2-90 / Apple M4 (no XMX, 32 KiB SLM, BK=32) -> TiledF32.
        assert_eq!(
            select_dit_quant_dispatch(false, false, 32 * 1024, 32, 3072, 9216, true, true),
            DitQuantDispatch::TiledF32
        );
        // Unaligned cols % 64 != 0 on Xe3 degrades cleanly to TiledF32 if cols % 32 == 0.
        assert_eq!(
            select_dit_quant_dispatch(true, true, 64 * 1024, 16, 1024, 160, true, true),
            DitQuantDispatch::TiledF32
        );
        // Tiny batch or unaligned K falls back cleanly.
        assert_eq!(
            select_dit_quant_dispatch(true, true, 64 * 1024, 2, 1024, 1024, true, true),
            DitQuantDispatch::Fallback
        );
        assert_eq!(
            select_dit_quant_dispatch(false, false, 32 * 1024, 32, 1024, 100, true, true),
            DitQuantDispatch::Fallback
        );
    }
}
