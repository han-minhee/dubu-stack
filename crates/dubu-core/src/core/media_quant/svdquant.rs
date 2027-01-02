//! SVDQuant W4A4 + FP16 low-rank factorization and LoRA compatibility checks.

use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::metrics::{
    dequantize_w4_symmetric_per_row, distortion_metrics, quantize_w4_symmetric_per_row,
};
use super::{
    SVDQUANT_OVERSAMPLE, SVDQUANT_POWER_ITERS, SVDQUANT_PRNG_SEED, validate_svdquant_rank,
};

#[derive(Debug, Clone)]
/// Quantized SVDQuant W4A4 tensor: packed INT4 residual, per-row scales, and FP16 low-rank
/// factors `L (rows x rank)` and `R (rank x cols)`.
pub struct SvdQuantW4A4Result {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub packed_cols: usize,
    pub packed_q: Vec<u8>,
    pub scales: Vec<f32>,
    pub l_f16: Vec<f16>,
    pub r_f16: Vec<f16>,
    pub psnr_db: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f32,
}

fn add_low_rank_f16_product_scaled(
    l_f16: &[f16],
    r_f16: &[f16],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        scale.is_finite(),
        "low-rank composition scale must be finite (got {scale})"
    );
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("low-rank output shape overflow"))?;
    ensure!(out.len() == expected, "low-rank output length mismatch");
    ensure!(
        l_f16.len() == rows.checked_mul(rank).unwrap_or(0),
        "low-rank L length {} != rows({rows}) * rank({rank})",
        l_f16.len()
    );
    ensure!(
        r_f16.len() == rank.checked_mul(cols).unwrap_or(0),
        "low-rank R length {} != rank({rank}) * cols({cols})",
        r_f16.len()
    );
    ensure!(
        l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor contains NaN/Inf"
    );
    ensure!(
        r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor contains NaN/Inf"
    );
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(i, out_row)| -> Result<()> {
            let l_row = &l_f16[i * rank..(i + 1) * rank];
            for (a, &lv) in l_row.iter().enumerate() {
                let lf = lv.to_f32() * scale;
                if lf == 0.0 {
                    continue;
                }
                if !lf.is_finite() {
                    return Err(anyhow::anyhow!(
                        "low-rank factor scaling overflowed to non-finite value"
                    ));
                }
                let r_row = &r_f16[a * cols..(a + 1) * cols];
                for (dst, &rv) in out_row.iter_mut().zip(r_row.iter()) {
                    *dst += lf * rv.to_f32();
                }
            }
            Ok(())
        })?;
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "low-rank reconstruction overflowed to non-finite values"
    );
    Ok(())
}

fn add_low_rank_f16_product(
    l_f16: &[f16],
    r_f16: &[f16],
    rows: usize,
    cols: usize,
    rank: usize,
    out: &mut [f32],
) -> Result<()> {
    add_low_rank_f16_product_scaled(l_f16, r_f16, rows, cols, rank, 1.0, out)
}

/// Optional FP16 LoRA delta composed additively on top of an SVDQuant W4A4 tensor.
///
/// `delta = scale * L_f16 * R_f16` is merged in the exact same low-rank basis as the
/// SVDQuant branch (subtracted before W4 residual quantization), so base row scales apply
/// only to the INT4 residual and are never double-counted on the low-rank or LoRA terms.
#[derive(Debug, Clone, PartialEq)]
pub struct SvdQuantLoraDelta {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub scale: f32,
    pub l_f16: Vec<f16>,
    pub r_f16: Vec<f16>,
}

impl SvdQuantLoraDelta {
    /// Validate FP16 LoRA factors and alpha/rank scale before composition.
    pub fn new(
        rows: usize,
        cols: usize,
        rank: usize,
        l_f16: Vec<f16>,
        r_f16: Vec<f16>,
        scale: f32,
    ) -> Result<Self> {
        ensure!(rows > 0 && cols > 0, "LoRA rows/cols must be > 0");
        ensure!(rank > 0, "LoRA rank must be > 0");
        ensure!(scale.is_finite(), "LoRA scale must be finite (got {scale})");
        let expected_l = rows
            .checked_mul(rank)
            .ok_or_else(|| anyhow::anyhow!("LoRA L shape overflow"))?;
        let expected_r = rank
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("LoRA R shape overflow"))?;
        ensure!(
            l_f16.len() == expected_l,
            "LoRA L length {} != rows({rows}) * rank({rank})",
            l_f16.len()
        );
        ensure!(
            r_f16.len() == expected_r,
            "LoRA R length {} != rank({rank}) * cols({cols})",
            r_f16.len()
        );
        ensure!(
            l_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA L factor contains NaN/Inf"
        );
        ensure!(
            r_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA R factor contains NaN/Inf"
        );
        Ok(Self {
            rows,
            cols,
            rank,
            scale,
            l_f16,
            r_f16,
        })
    }

    fn validate_against(&self, result: &SvdQuantW4A4Result) -> Result<()> {
        ensure!(self.rows > 0 && self.cols > 0, "LoRA rows/cols must be > 0");
        ensure!(self.rank > 0, "LoRA rank must be > 0");
        ensure!(
            self.rows == result.rows && self.cols == result.cols,
            "LoRA shape {}x{} != SVDQuant shape {}x{}",
            self.rows,
            self.cols,
            result.rows,
            result.cols
        );
        ensure!(
            self.scale.is_finite(),
            "LoRA scale must be finite (got {})",
            self.scale
        );
        ensure!(
            self.l_f16.len() == self.rows.saturating_mul(self.rank),
            "LoRA L length mismatch"
        );
        ensure!(
            self.r_f16.len() == self.rank.saturating_mul(self.cols),
            "LoRA R length mismatch"
        );
        ensure!(
            self.l_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA L factor contains NaN/Inf"
        );
        ensure!(
            self.r_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA R factor contains NaN/Inf"
        );
        Ok(())
    }
}

/// Inspection report from [`svdquant_lora_compat_check`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvdQuantLoraCompatReport {
    pub rows: usize,
    pub cols: usize,
    pub base_rank: usize,
    pub lora_rank: Option<usize>,
    pub lora_scale: f32,
    pub effective_low_rank_rank: usize,
    pub low_rank_branch_bytes: u64,
    pub lora_delta_bytes: u64,
    pub composition_max_abs_diff: f32,
    pub finite: bool,
}

/// Reconstruct `dequant_w4(packed_q) + L_base * R_base + optional LoRA delta`.
///
/// The W4 dequantization is applied exactly once; low-rank base and LoRA delta are
/// additive terms outside the per-row W4 residual scales.
pub fn reconstruct_svdquant_w4a4_with_lora(
    result: &SvdQuantW4A4Result,
    lora: Option<&SvdQuantLoraDelta>,
) -> Result<Vec<f32>> {
    let mut out = reconstruct_svdquant_w4a4(result)?;
    if let Some(lora) = lora {
        lora.validate_against(result)?;
        add_low_rank_f16_product_scaled(
            &lora.l_f16,
            &lora.r_f16,
            lora.rows,
            lora.cols,
            lora.rank,
            lora.scale,
            &mut out,
        )?;
    }
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "SVDQuant reconstruction with LoRA contains non-finite values"
    );
    Ok(out)
}

/// Validate SVDQuant rank metadata and optional FP16 LoRA delta composition, returning
/// an inspection report with finite-value guards.
pub fn svdquant_lora_compat_check(
    result: &SvdQuantW4A4Result,
    lora: Option<&SvdQuantLoraDelta>,
) -> Result<SvdQuantLoraCompatReport> {
    validate_svdquant_rank(result.rank)?;
    ensure!(
        result.rows > 0 && result.cols > 0,
        "SVDQuant rows/cols must be > 0"
    );
    if let Some(lora) = lora {
        lora.validate_against(result)?;
    }
    let composed = reconstruct_svdquant_w4a4_with_lora(result, lora)?;
    let base = reconstruct_svdquant_w4a4(result)?;
    let mut composition_max_abs_diff = 0.0f32;
    if let Some(lora) = lora {
        let mut reference = base;
        add_low_rank_f16_product_scaled(
            &lora.l_f16,
            &lora.r_f16,
            lora.rows,
            lora.cols,
            lora.rank,
            lora.scale,
            &mut reference,
        )?;
        for (a, b) in composed.iter().zip(reference.iter()) {
            composition_max_abs_diff = composition_max_abs_diff.max((a - b).abs());
        }
    }
    let max_abs = composed.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    Ok(SvdQuantLoraCompatReport {
        rows: result.rows,
        cols: result.cols,
        base_rank: result.rank,
        lora_rank: lora.map(|d| d.rank),
        lora_scale: lora.map_or(1.0, |d| d.scale),
        effective_low_rank_rank: result.rank + lora.map_or(0, |d| d.rank),
        low_rank_branch_bytes: (result.l_f16.len() + result.r_f16.len()) as u64 * 2,
        lora_delta_bytes: lora.map_or(0, |d| (d.l_f16.len() + d.r_f16.len()) as u64 * 2),
        composition_max_abs_diff,
        finite: max_abs.is_finite() && composition_max_abs_diff.is_finite(),
    })
}

/// Reconstruct `L_f16 * R_f16 + dequant_w4(packed_q)` for a quantized SVDQuant tensor.
pub fn reconstruct_svdquant_w4a4(result: &SvdQuantW4A4Result) -> Result<Vec<f32>> {
    validate_svdquant_rank(result.rank)?;
    ensure!(
        result.scales.iter().all(|s| s.is_finite()),
        "SVDQuant scales contain NaN/Inf"
    );
    ensure!(
        result.l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor contains NaN/Inf"
    );
    ensure!(
        result.r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor contains NaN/Inf"
    );
    let mut out = dequantize_w4_symmetric_per_row(
        &result.packed_q,
        &result.scales,
        result.rows,
        result.cols,
    )?;
    add_low_rank_f16_product(
        &result.l_f16,
        &result.r_f16,
        result.rows,
        result.cols,
        result.rank,
        &mut out,
    )?;
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "SVDQuant reconstruction contains non-finite values"
    );
    Ok(out)
}

/// Deterministic SplitMix64 PRNG for the randomized SVD range finder.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_unit(&mut self) -> f32 {
        let unit = |bits: u64| -> f32 {
            let u = ((bits >> 40) as f32) / ((1u64 << 24) as f32);
            u * 2.0 - 1.0
        };
        let a = self.next_u64();
        let b = self.next_u64();
        0.5 * (unit(a) + unit(b))
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc as f32
}

/// Column-major modified Gram-Schmidt with one reorthogonalization pass.
fn orthonormalize_columns(data: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("orthonormalize shape overflow"))?;
    ensure!(
        data.len() == expected,
        "orthonormalize buffer length mismatch"
    );
    for j in 0..cols {
        let (prefix, rest) = data.split_at_mut(j * rows);
        let col_j = &mut rest[..rows];
        for _pass in 0..2 {
            for col_i in prefix.chunks_exact(rows) {
                let dot = dot_f32(col_j, col_i);
                if dot != 0.0 {
                    for (a, &b) in col_j.iter_mut().zip(col_i.iter()) {
                        *a -= dot * b;
                    }
                }
            }
        }
        let norm = col_j
            .iter()
            .fold(0.0f64, |acc, &v| acc + (v as f64) * (v as f64))
            .sqrt();
        ensure!(
            norm.is_finite(),
            "orthonormalization produced non-finite norm"
        );
        if norm > 1e-15 {
            let inv = (1.0 / norm) as f32;
            for v in col_j.iter_mut() {
                *v *= inv;
            }
        } else {
            for v in col_j.iter_mut() {
                *v = 0.0;
            }
        }
    }
    Ok(())
}

/// Jacobi eigendecomposition of a real symmetric matrix, returning eigenvalues sorted
/// descending and eigenvectors as columns (row-major `n x n`).
fn jacobi_symmetric_eigen(matrix: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    ensure!(
        matrix.len() == n.checked_mul(n).unwrap_or(0),
        "jacobi matrix length mismatch"
    );
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a = matrix.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    const MAX_SWEEPS: usize = 64;
    for _sweep in 0..MAX_SWEEPS {
        let mut off = 0.0f64;
        let mut diag_max = 0.0f64;
        for i in 0..n {
            let diag = a[i * n + i].abs();
            diag_max = diag_max.max(diag);
            for j in (i + 1)..n {
                let val = a[i * n + j];
                off += val * val;
            }
        }
        if off <= 1e-28 * n as f64 * (1.0 + diag_max * diag_max) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                if apq.abs() <= f64::EPSILON * (1.0 + app.abs() + aqq.abs()) {
                    continue;
                }
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
                let new_app = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                let new_aqq = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * n + p] = new_app;
                a[q * n + q] = new_aqq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    ensure!(
        pairs.iter().all(|(val, _)| val.is_finite()),
        "jacobi eigen decomposition produced non-finite eigenvalue"
    );
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let values = pairs.iter().map(|(val, _)| *val).collect();
    let mut vectors = vec![0.0f64; n * n];
    for (out_col, &(_val, src_col)) in pairs.iter().enumerate() {
        for row in 0..n {
            vectors[row * n + out_col] = v[row * n + src_col];
        }
    }
    Ok((values, vectors))
}

/// Deterministic randomized truncated SVD returning `L (rows x rank)` and
/// `R (rank x cols)` factors such that `W ~= L * R`. Extra rank slots are zero-padded
/// when `rank` exceeds the smaller matrix dimension.
fn randomized_truncated_svd(
    weights: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let l_out_len = rows
        .checked_mul(rank)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant L shape overflow"))?;
    let r_out_len = rank
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant R shape overflow"))?;
    let mut l_out = vec![0.0f32; l_out_len];
    let mut r_out = vec![0.0f32; r_out_len];
    let k = rank.min(rows).min(cols);
    if k == 0 || weights.iter().all(|&v| v == 0.0) {
        return Ok((l_out, r_out));
    }
    let min_dim = rows.min(cols);
    let l_dim = k
        .checked_add(SVDQUANT_OVERSAMPLE)
        .unwrap_or(min_dim)
        .min(min_dim);
    ensure!(l_dim > 0, "randomized SVD subspace must be non-empty");

    let mut prng = SplitMix64::new(SVDQUANT_PRNG_SEED);
    let mut omega = vec![0.0f32; l_dim * cols];
    for slot in omega.iter_mut() {
        *slot = prng.next_signed_unit();
    }

    // Y = W * Omega (rows x l_dim, column-major).
    let mut y = vec![0.0f32; l_dim * rows];
    y.par_chunks_mut(rows).enumerate().for_each(|(j, y_col)| {
        let o_col = &omega[j * cols..(j + 1) * cols];
        for i in 0..rows {
            y_col[i] = dot_f32(&weights[i * cols..(i + 1) * cols], o_col);
        }
    });

    for _ in 0..SVDQUANT_POWER_ITERS {
        orthonormalize_columns(&mut y, rows, l_dim)?;
        // Z = W^T * Y (cols x l_dim, column-major).
        let mut z = vec![0.0f32; l_dim * cols];
        z.par_chunks_mut(cols).enumerate().for_each(|(j, z_col)| {
            let q_col = &y[j * rows..(j + 1) * rows];
            for r in 0..rows {
                let coeff = q_col[r];
                if coeff != 0.0 {
                    let w_row = &weights[r * cols..(r + 1) * cols];
                    for (dst, &wv) in z_col.iter_mut().zip(w_row.iter()) {
                        *dst += coeff * wv;
                    }
                }
            }
        });
        orthonormalize_columns(&mut z, cols, l_dim)?;
        // Y = W * Z (rows x l_dim, column-major).
        let mut y_next = vec![0.0f32; l_dim * rows];
        y_next
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(j, y_col)| {
                let z_col = &z[j * cols..(j + 1) * cols];
                for i in 0..rows {
                    y_col[i] = dot_f32(&weights[i * cols..(i + 1) * cols], z_col);
                }
            });
        y = y_next;
    }
    orthonormalize_columns(&mut y, rows, l_dim)?;
    let q = y;

    // B = Q^T * W (l_dim x cols, row-major).
    let mut b = vec![0.0f32; l_dim * cols];
    b.par_chunks_mut(cols).enumerate().for_each(|(j, b_row)| {
        let q_col = &q[j * rows..(j + 1) * rows];
        for r in 0..rows {
            let coeff = q_col[r];
            if coeff != 0.0 {
                let w_row = &weights[r * cols..(r + 1) * cols];
                for (dst, &wv) in b_row.iter_mut().zip(w_row.iter()) {
                    *dst += coeff * wv;
                }
            }
        }
    });

    // C = B * B^T (l_dim x l_dim, f64).
    let mut c = vec![0.0f64; l_dim * l_dim];
    for i in 0..l_dim {
        let bi = &b[i * cols..(i + 1) * cols];
        for j in i..l_dim {
            let bj = &b[j * cols..(j + 1) * cols];
            let mut sum = 0.0f64;
            for (&x, &y_val) in bi.iter().zip(bj.iter()) {
                sum += (x as f64) * (y_val as f64);
            }
            c[i * l_dim + j] = sum;
            c[j * l_dim + i] = sum;
        }
    }
    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&c, l_dim)?;

    let mut u_cols = vec![0.0f32; k * rows];
    u_cols
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(a, u_col)| {
            for j in 0..l_dim {
                let coeff = eigvecs[j * l_dim + a] as f32;
                if coeff != 0.0 {
                    let q_col = &q[j * rows..(j + 1) * rows];
                    for (dst, &qv) in u_col.iter_mut().zip(q_col.iter()) {
                        *dst += coeff * qv;
                    }
                }
            }
        });
    let mut v_cols = vec![0.0f32; k * cols];
    let sigmas: Vec<f64> = eigvals[..k].iter().map(|eig| eig.max(0.0).sqrt()).collect();
    v_cols
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(a, v_col)| {
            let sigma = sigmas[a];
            if !sigma.is_finite() || sigma <= 1e-30 {
                return;
            }
            let inv_sigma = (1.0 / sigma) as f32;
            for j in 0..l_dim {
                let coeff = (eigvecs[j * l_dim + a] as f32) * inv_sigma;
                if coeff != 0.0 {
                    let b_row = &b[j * cols..(j + 1) * cols];
                    for (dst, &bv) in v_col.iter_mut().zip(b_row.iter()) {
                        *dst += coeff * bv;
                    }
                }
            }
        });

    // Split each singular value sigma across L and R as sqrt(sigma) * U and
    // sqrt(sigma) * V^T for balanced FP16 dynamic range.
    for a in 0..k {
        let sigma = sigmas[a];
        let split = if sigma.is_finite() && sigma > 0.0 {
            sigma.sqrt() as f32
        } else {
            0.0
        };
        for i in 0..rows {
            l_out[i * rank + a] = u_cols[a * rows + i] * split;
        }
        for c_idx in 0..cols {
            r_out[a * cols + c_idx] = v_cols[a * cols + c_idx] * split;
        }
    }
    Ok((l_out, r_out))
}

/// Quantize a 2D weight matrix `[rows, cols]` with SVDQuant W4A4: a deterministic FP16
/// rank-`r` low-rank branch plus a symmetric signed INT4 residual quantized with per-row
/// FP32 scales.
pub fn quantize_svdquant_w4a4(
    weights: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<SvdQuantW4A4Result> {
    validate_svdquant_rank(rank)?;
    ensure!(rows > 0, "SVDQuant rows must be > 0");
    ensure!(cols > 0, "SVDQuant cols must be > 0");
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant shape {rows}x{cols} overflow"))?;
    ensure!(
        weights.len() == expected,
        "SVDQuant weight length {} != rows({rows}) * cols({cols})",
        weights.len()
    );
    ensure!(
        weights.iter().all(|v| v.is_finite()),
        "SVDQuant weight contains NaN/Inf"
    );

    let (l_f32, r_f32) = randomized_truncated_svd(weights, rows, cols, rank)?;
    let l_f16: Vec<f16> = l_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let r_f16: Vec<f16> = r_f32.iter().map(|&v| f16::from_f32(v)).collect();
    ensure!(
        l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor overflowed FP16"
    );
    ensure!(
        r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor overflowed FP16"
    );

    let mut low_rank = vec![0.0f32; expected];
    add_low_rank_f16_product(&l_f16, &r_f16, rows, cols, rank, &mut low_rank)?;
    let mut residual = vec![0.0f32; expected];
    for ((dst, &w), &lr) in residual.iter_mut().zip(weights.iter()).zip(low_rank.iter()) {
        *dst = w - lr;
        ensure!(
            dst.is_finite(),
            "SVDQuant residual overflowed FP32 during low-rank subtraction"
        );
    }
    let (packed_q, scales) = quantize_w4_symmetric_per_row(&residual, rows, cols)?;
    let mut result = SvdQuantW4A4Result {
        rows,
        cols,
        rank,
        packed_cols: cols.div_ceil(2),
        packed_q,
        scales,
        l_f16,
        r_f16,
        psnr_db: 0.0,
        sqnr_db: 0.0,
        max_abs_err: 0.0,
    };
    let reconstructed = reconstruct_svdquant_w4a4(&result)?;
    let (psnr_db, sqnr_db, max_abs_err) = distortion_metrics(weights, &reconstructed)?;
    result.psnr_db = psnr_db;
    result.sqnr_db = sqnr_db;
    result.max_abs_err = max_abs_err;
    Ok(result)
}
