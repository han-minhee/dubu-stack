//! FP8 E4M3FN and W8A8 INT8 ConvRot (regular Hadamard) conversion routines.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::FP8_E4M3FN_MAX;

/// Convert an OCP FP8 E4M3FN byte to `f32` (NaN encoding `0x7F` maps to `0.0`).
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 7) as f32;
    let val = if exp == 0 {
        man * (-9.0f32).exp2()
    } else {
        (1.0 + man * 0.125) * ((exp - 7) as f32).exp2()
    };
    sign * val
}

/// Apply the normalized regular Hadamard transform `H_G = kron(H4, ..., H4) / sqrt(G)` in-place
/// to a single block of length `G` (`G` must be a power of 4: `4`, `16`, `64`, `256`).
///
/// Matches `comfy_kitchen.tensor.int8_utils._build_hadamard` bit-for-bit:
/// `H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]`.
/// Because `H4` is symmetric and orthogonal (`H_G^T = H_G`, `H_G^2 = I`), the same routine
/// performs both forward weight rotation (`W @ H_G^T`) and inverse rotation (`W_rot @ H_G`).
pub fn apply_regular_hadamard_block_inplace(block: &mut [f32]) -> Result<()> {
    let n = block.len();
    ensure!(
        n >= 4 && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2),
        "regular Hadamard block size must be a power of 4, got {n}"
    );
    let mut stride = 1usize;
    while stride < n {
        let step = stride * 4;
        let mut base = 0usize;
        while base < n {
            for offset in 0..stride {
                let i0 = base + offset;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let a = block[i0];
                let b = block[i1];
                let c = block[i2];
                let d = block[i3];
                let sum = a + b + c + d;
                block[i0] = sum - 2.0 * d;
                block[i1] = sum - 2.0 * c;
                block[i2] = sum - 2.0 * b;
                block[i3] = sum - 2.0 * a;
            }
            base += step;
        }
        stride = step;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    for v in block.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Fold a low-rank LoRA delta into a row-major weight matrix in place:
/// `W'[out_dim, in_dim] = W + scale * (B[out_dim, rank] @ A[rank, in_dim])`.
pub fn apply_lora_delta_f32(
    weight: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    lora_b: &[f32],
    lora_a: &[f32],
    rank: usize,
    scale: f32,
) -> Result<()> {
    ensure!(rank > 0, "LoRA rank must be > 0");
    ensure!(scale.is_finite(), "LoRA scale must be finite, got {scale}");
    let expected_w = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| anyhow::anyhow!("weight shape {out_dim}x{in_dim} overflows usize"))?;
    let expected_b = out_dim
        .checked_mul(rank)
        .ok_or_else(|| anyhow::anyhow!("lora_b shape {out_dim}x{rank} overflows usize"))?;
    let expected_a = rank
        .checked_mul(in_dim)
        .ok_or_else(|| anyhow::anyhow!("lora_a shape {rank}x{in_dim} overflows usize"))?;
    ensure!(
        weight.len() == expected_w,
        "weight length {} != out_dim({out_dim}) * in_dim({in_dim})",
        weight.len()
    );
    ensure!(
        lora_b.len() == expected_b,
        "lora_b length {} != out_dim({out_dim}) * rank({rank})",
        lora_b.len()
    );
    ensure!(
        lora_a.len() == expected_a,
        "lora_a length {} != rank({rank}) * in_dim({in_dim})",
        lora_a.len()
    );
    ensure!(
        lora_b.iter().all(|v| v.is_finite()) && lora_a.iter().all(|v| v.is_finite()),
        "LoRA factors must be finite"
    );
    if scale == 0.0 || out_dim == 0 || in_dim == 0 {
        return Ok(());
    }
    weight
        .par_chunks_exact_mut(in_dim)
        .enumerate()
        .for_each(|(r, w_row)| {
            let b_row = &lora_b[r * rank..(r + 1) * rank];
            for (k, &bk) in b_row.iter().enumerate() {
                let s_bk = scale * bk;
                if s_bk == 0.0 {
                    continue;
                }
                let a_row = &lora_a[k * in_dim..(k + 1) * in_dim];
                for (w, &ak) in w_row.iter_mut().zip(a_row.iter()) {
                    *w += s_bk * ak;
                }
            }
        });
    Ok(())
}

/// Fold an offline LoRA delta `scale * (B @ A)` into `weights` before applying regular
/// Hadamard `convrot` rotation and per-row symmetric INT8 quantization.
///
/// By linearity of `H_G`, `(W + ΔW) H_G = W H_G + ΔW H_G`, preserving exact rotated-domain
/// semantics while keeping runtime inference on the single INT8 WMMA path.
#[allow(clippy::too_many_arguments)]
pub fn quantize_w8a8_int8_convrot_with_lora(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    lora_b: &[f32],
    lora_a: &[f32],
    rank: usize,
    scale: f32,
) -> Result<(Vec<i8>, Vec<f32>)> {
    let expected_w = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("weight shape {rows}x{cols} overflows usize"))?;
    ensure!(
        weights.len() == expected_w,
        "weight length {} != rows({rows}) * cols({cols})",
        weights.len()
    );
    let mut merged = weights.to_vec();
    apply_lora_delta_f32(&mut merged, rows, cols, lora_b, lora_a, rank, scale)?;
    quantize_w8a8_int8_convrot(&merged, rows, cols, group_size)
}

/// Quantize a 2D weight matrix `[rows, cols]` to ComfyUI-compatible W8A8 INT8 ConvRot.
///
/// Returns `(q_i8_row_major, row_scales_f32)`.
pub fn quantize_w8a8_int8_convrot(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    ensure!(
        weights.len() == rows * cols,
        "weight length {} != rows({rows}) * cols({cols})",
        weights.len()
    );
    ensure!(
        group_size >= 4
            && group_size.is_power_of_two()
            && group_size.trailing_zeros().is_multiple_of(2)
            && cols.is_multiple_of(group_size),
        "invalid ConvRot group_size={group_size} for cols={cols}"
    );

    let mut q_out = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];

    q_out
        .par_chunks_mut(cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .try_for_each(|(r, (q_row, scale_slot))| -> Result<()> {
            let mut buf = weights[r * cols..(r + 1) * cols].to_vec();
            for grp in buf.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp)?;
            }
            let max_abs = buf.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 127.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            *scale_slot = scale;
            for (dst, &val) in q_row.iter_mut().zip(buf.iter()) {
                let q = (val * inv_scale).round().clamp(-127.0, 127.0);
                *dst = q as i8;
            }
            Ok(())
        })?;

    Ok((q_out, scales))
}

/// Dequantize a W8A8 INT8 ConvRot matrix back to FP32 for verification / PSNR checks.
pub fn dequantize_w8a8_int8_convrot(
    q_weights: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    ensure!(q_weights.len() == rows * cols);
    ensure!(scales.len() == rows);
    ensure!(cols.is_multiple_of(group_size));

    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<()> {
            let s = scales[r];
            let q_row = &q_weights[r * cols..(r + 1) * cols];
            for (d, &q) in dst.iter_mut().zip(q_row.iter()) {
                *d = (q as f32) * s;
            }
            for grp in dst.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp)?;
            }
            Ok(())
        })?;
    Ok(out)
}

/// Convert an FP32 value to OCP FP8 E4M3FN (`F8_E4M3`: 1 sign, 4 exp bias 7, 3 mantissa, no Inf,
/// max finite = `448.0`, NaN = `0x7F`/`0xFF`) using round-to-nearest-even.
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= FP8_E4M3FN_MAX {
        return sign | 0x7E;
    }
    // Smallest positive normal in E4M3FN is 2^(1 - 7) = 2^-6 = 0.015625.
    // Subnormals are m * 2^-9 for m in 1..=7.
    let bits = ax.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_man = bits & 0x007F_FFFF;

    if f_exp < -6 {
        // Subnormal or underflow to zero: scale by 2^9 and round-to-nearest-even.
        let scaled = ax * 512.0; // 2^9
        let m = scaled.round_ties_even() as u32;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            // Rounded up into smallest normal (exp=1, man=0).
            return sign | (1 << 3);
        }
        return sign | (m as u8);
    }

    // Normal number: biased exponent in 1..=15.
    let mut exp = (f_exp + 7) as u32;
    // Top 3 mantissa bits are bits 22..20; remaining 20 bits determine tie-to-even rounding.
    let mut man = f_man >> 20;
    let rem = f_man & 0x000F_FFFF;
    let half = 0x0008_0000;
    if rem > half || (rem == half && (man & 1) != 0) {
        man += 1;
        if man == 8 {
            man = 0;
            exp += 1;
        }
    }
    if exp >= 15 && man >= 7 {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (man as u8)
}

/// Quantize a weight matrix to per-tensor scaled OCP FP8 E4M3FN matching ComfyUI `float8_e4m3fn`.
pub fn quantize_fp8_e4m3_scaled(weights: &[f32]) -> (Vec<u8>, f32) {
    let max_abs = weights
        .par_iter()
        .fold(|| 0.0f32, |acc, &v| acc.max(v.abs()))
        .reduce(|| 0.0f32, f32::max);
    let scale = (max_abs / FP8_E4M3FN_MAX).max(1e-12);
    let inv_scale = 1.0 / scale;
    let q: Vec<u8> = weights
        .par_iter()
        .map(|&v| f32_to_fp8_e4m3fn((v * inv_scale).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)))
        .collect();
    (q, scale)
}

/// Dequantize a per-tensor scaled OCP FP8 E4M3FN matrix back to FP32.
pub fn dequantize_fp8_e4m3_scaled(q: &[u8], scale: f32) -> Vec<f32> {
    q.par_iter()
        .map(|&b| fp8_e4m3fn_to_f32(b) * scale)
        .collect()
}
