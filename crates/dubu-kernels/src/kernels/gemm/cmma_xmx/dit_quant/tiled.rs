use super::*;

/// Portable SLM-tiled `vec4` `f32` GEMM for packed FP8 (`E4M3FN`) or `W8A8 INT8` weights
/// (`BM=32, BN=64, BK=32, CubeDim=256`, 16×16 thread grid -> `2x4` outputs/thread, `12 KiB` SLM).
///
/// Reuses each loaded weight across 32 batch rows (vs 1 in the scalar fallback) and hoists
/// scales to the epilogue, speeding up Adreno X2-90 and Apple Silicon `metal-native` targets
/// without requiring `16x16x16` CMMA.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_packed_b8_tiled_f32_32x64_kernel(
    w_packed: &[u32],
    scales: &[f32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] per_row_scale: bool,
    #[comptime] is_fp8: bool,
) {
    let tid = UNIT_POS_X as usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;

    // 12 KiB SLM total + 1 KiB decode LUT = 13 KiB.
    let mut sh_x = Shared::<[f32]>::new_slice(32usize * 32usize);
    let mut sh_w = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut sh_lut = Shared::<[f32]>::new_slice(256usize);
    sh_lut[tid] = if comptime!(is_fp8) {
        fp8_e4m3fn_decode_f32(tid as u32)
    } else {
        sign_extend_i8(tid as u32)
    };
    sync_cube();

    let tm = tid / 16usize; // 0..16 -> 2 rows per thread
    let tn = tid % 16usize; // 0..16 -> 4 cols per thread
    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc02 = 0.0f32;
    let mut acc03 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;
    let mut acc12 = 0.0f32;
    let mut acc13 = 0.0f32;

    let x_r = tid / 8usize;
    let x_kv = tid % 8usize;
    let w_r0 = tid / 8usize;
    let w_kv = tid % 8usize;

    for blk in 0..k_tiles {
        let gb = b_base + x_r;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let x_off = x_r * 32usize + x_kv * 4usize;
        sh_x[x_off] = xv.extract(0usize);
        sh_x[x_off + 1usize] = xv.extract(1usize);
        sh_x[x_off + 2usize] = xv.extract(2usize);
        sh_x[x_off + 3usize] = xv.extract(3usize);

        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let word = if gr < rows_u {
                w_packed[gr * words_per_row + blk * 8usize + w_kv]
            } else {
                0u32
            };
            let w_off = lr * 32usize + w_kv * 4usize;
            sh_w[w_off] = sh_lut[(word & 0xFFu32) as usize];
            sh_w[w_off + 1usize] = sh_lut[((word >> 8u32) & 0xFFu32) as usize];
            sh_w[w_off + 2usize] = sh_lut[((word >> 16u32) & 0xFFu32) as usize];
            sh_w[w_off + 3usize] = sh_lut[(word >> 24u32) as usize];
        }
        sync_cube();

        let xm0 = tm * 32usize;
        let xm1 = (tm + 16usize) * 32usize;
        let wn0 = tn * 32usize;
        let wn1 = (tn + 16usize) * 32usize;
        let wn2 = (tn + 32usize) * 32usize;
        let wn3 = (tn + 48usize) * 32usize;
        for k in 0..32usize {
            let a0 = sh_x[xm0 + k];
            let a1 = sh_x[xm1 + k];
            let b0 = sh_w[wn0 + k];
            let b1 = sh_w[wn1 + k];
            let b2 = sh_w[wn2 + k];
            let b3 = sh_w[wn3 + k];
            acc00 = fma(a0, b0, acc00);
            acc01 = fma(a0, b1, acc01);
            acc02 = fma(a0, b2, acc02);
            acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10);
            acc11 = fma(a1, b1, acc11);
            acc12 = fma(a1, b2, acc12);
            acc13 = fma(a1, b3, acc13);
        }
        sync_cube();
    }

    let gm0 = b_base + tm;
    let gm1 = b_base + tm + 16usize;
    let gn0 = r_base + tn;
    let gn1 = r_base + tn + 16usize;
    let gn2 = r_base + tn + 32usize;
    let gn3 = r_base + tn + 48usize;
    let s0 = if comptime!(per_row_scale) {
        if gn0 < rows_u { scales[gn0] } else { 0.0f32 }
    } else {
        scales[0usize]
    };
    let s1 = if comptime!(per_row_scale) {
        if gn1 < rows_u { scales[gn1] } else { 0.0f32 }
    } else {
        scales[0usize]
    };
    let s2 = if comptime!(per_row_scale) {
        if gn2 < rows_u { scales[gn2] } else { 0.0f32 }
    } else {
        scales[0usize]
    };
    let s3 = if comptime!(per_row_scale) {
        if gn3 < rows_u { scales[gn3] } else { 0.0f32 }
    } else {
        scales[0usize]
    };
    if gm0 < batch_u {
        let base = gm0 * rows_u;
        if gn0 < rows_u {
            out[base + gn0] = acc00 * s0;
        }
        if gn1 < rows_u {
            out[base + gn1] = acc01 * s1;
        }
        if gn2 < rows_u {
            out[base + gn2] = acc02 * s2;
        }
        if gn3 < rows_u {
            out[base + gn3] = acc03 * s3;
        }
    }
    if gm1 < batch_u {
        let base = gm1 * rows_u;
        if gn0 < rows_u {
            out[base + gn0] = acc10 * s0;
        }
        if gn1 < rows_u {
            out[base + gn1] = acc11 * s1;
        }
        if gn2 < rows_u {
            out[base + gn2] = acc12 * s2;
        }
        if gn3 < rows_u {
            out[base + gn3] = acc13 * s3;
        }
    }
}
