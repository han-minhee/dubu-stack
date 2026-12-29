use rayon::prelude::*;

use crate::core::dtype::{CoreError, Result};
use crate::core::rowquad::RepackedUProg24;
use crate::core::rowquad::{
    RepackedU2I8, RepackedU3Sliced, RepackedUProg45, RepackedUProg46, RepackedUSpq3Ldlq,
    SPQ3_LDLQ_OUTLIERS_PER_ROW, pack_b1_rowquad, pack_b2_rowquad, pack_b4_rowquad,
};
use crate::core::rowquad::{
    bf16_bits_to_f32, f32_to_bf16_bits, f32_to_ue5m3, fwht_block32_inplace,
    pack_rowquad_ue5m3_scales, search_best_ue5m3_byte, ue5m3_to_f32, validate_quant_shape,
};

/// Branchless non-negative round-and-clamp (`x.round().clamp(0.0, max_code_f) as u8`) without
/// calling `libm::roundf`, enabling SSE2/AVX2 auto-vectorization in tight quantization loops.
#[inline(always)]
pub(crate) fn fast_round_clamp_u8(x: f32, max_code_f: f32) -> u8 {
    (x + 0.5).clamp(0.0, max_code_f) as u8
}

/// Unscaled 32-point Walsh-Hadamard transform (`W_32`, entries `±1`, `W_32^2 = 32 I`) in `f64`.
///
/// Using unscaled transforms with `d_scaled[i] = d[i] / 32.0` eliminates all per-transform
/// scaling multiplications and evaluates `H_rot * e = H_32 diag(d) H_32^T e` in `O(32 log 32)`.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f64(x: &mut [f64; 32]) {
    // Stage 1: stride 1
    let mut i = 0;
    while i < 32 {
        let a = x[i];
        let b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
        i += 2;
    }
    // Stage 2: stride 2
    let mut i = 0;
    while i < 32 {
        for j in 0..2 {
            let a = x[i + j];
            let b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
        i += 4;
    }
    // Stage 3: stride 4
    let mut i = 0;
    while i < 32 {
        for j in 0..4 {
            let a = x[i + j];
            let b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
        i += 8;
    }
    // Stage 4: stride 8
    let mut i = 0;
    while i < 32 {
        for j in 0..8 {
            let a = x[i + j];
            let b = x[i + j + 8];
            x[i + j] = a + b;
            x[i + j + 8] = a - b;
        }
        i += 16;
    }
    // Stage 5: stride 16
    for j in 0..16 {
        let a = x[j];
        let b = x[j + 16];
        x[j] = a + b;
        x[j + 16] = a - b;
    }
}

/// Unscaled 32-point Walsh-Hadamard transform (`W_32`) in `f32` for SIMD-friendly inner loops.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f32(x: &mut [f32; 32]) {
    let mut i = 0;
    while i < 32 {
        let a = x[i];
        let b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
        i += 2;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..2 {
            let a = x[i + j];
            let b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
        i += 4;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..4 {
            let a = x[i + j];
            let b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
        i += 8;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..8 {
            let a = x[i + j];
            let b = x[i + j + 8];
            x[i + j] = a + b;
            x[i + j + 8] = a - b;
        }
        i += 16;
    }
    for j in 0..16 {
        let a = x[j];
        let b = x[j + 16];
        x[j] = a + b;
        x[j + 16] = a - b;
    }
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated loss `e^T (H_32 diag(d) H_32^T) e` in `f32`.
/// `d_scaled[k] = d[k].max(1e-6) / 32.0`.
#[inline(always)]
pub(crate) fn diag_block32_loss_only_f32(e: &[f32; 32], d_scaled: &[f32; 32]) -> f32 {
    let mut t = *e;
    fwht32_unscaled_f32(&mut t);
    let mut loss = 0.0f32;
    for i in 0..32 {
        let ti = t[i];
        loss += d_scaled[i] * ti * ti;
    }
    loss
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated gradient `r = (H_32 diag(d) H_32^T) e` in `f32`.
#[inline(always)]
pub(crate) fn diag_block32_grad_f32(e: &[f32; 32], d_scaled: &[f32; 32], r_out: &mut [f32; 32]) {
    let mut t = *e;
    fwht32_unscaled_f32(&mut t);
    for i in 0..32 {
        t[i] *= d_scaled[i];
    }
    fwht32_unscaled_f32(&mut t);
    *r_out = t;
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated loss & gradient in `f64`.
#[inline(always)]
pub(crate) fn diag_block32_loss_and_grad_f64(
    e: &[f64; 32],
    d_scaled: &[f64; 32],
    r_out: &mut [f64; 32],
) -> f64 {
    let mut t = *e;
    fwht32_unscaled_f64(&mut t);
    let mut loss = 0.0f64;
    for i in 0..32 {
        let ti = t[i];
        let dt = d_scaled[i] * ti;
        loss += ti * dt;
        t[i] = dt;
    }
    fwht32_unscaled_f64(&mut t);
    *r_out = t;
    loss
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated matrix-vector product `out = H_rot * v` in `f64`.
#[inline(always)]
pub(crate) fn diag_block32_matvec_f64(v: &[f64; 32], d_scaled: &[f64; 32], out: &mut [f64; 32]) {
    let mut t = *v;
    fwht32_unscaled_f64(&mut t);
    for i in 0..32 {
        t[i] *= d_scaled[i];
    }
    fwht32_unscaled_f64(&mut t);
    *out = t;
}

/// Precomputed per-32-column diagonal-imatrix block representation for fast BlockLDLQ & GSQ.
#[derive(Clone)]
pub(crate) struct DiagBlock32 {
    pub d_scaled_f64: [f64; 32],
    pub d_scaled_f32: [f32; 32],
    pub d_mean: f64,
    pub h_blk: [f64; 1024],
    pub u_blk: [f64; 1024],
    pub ldl_ok: bool,
}

/// Dense symmetric input Hessian `H = X^T X` (or rotated `H_rot = H_32 X^T X H_32^T`)
/// stored in row-major `f64` for second-order BlockLDLQ quantization and trace distortion scoring.
#[derive(Debug, Clone)]
pub struct HessianMatrix {
    pub cols: usize,
    pub data: Vec<f64>,
    pub token_count: f64,
}

impl HessianMatrix {
    pub fn zeros(cols: usize) -> Self {
        Self {
            cols,
            data: vec![0.0; cols * cols],
            token_count: 0.0,
        }
    }

    /// Construct a diagonal Hessian from a 1D imatrix variance vector.
    pub fn from_diagonal(diag: &[f32], token_count: f64) -> Self {
        let cols = diag.len();
        let mut h = Self::zeros(cols);
        for (i, &v) in diag.iter().enumerate() {
            h.data[i * cols + i] = (v as f64).max(0.0);
        }
        h.token_count = token_count.max(1.0);
        h
    }

    /// Accumulate `X^T X` over `n_tokens` row-major activation vectors `[n_tokens, cols]`.
    pub fn accumulate_activations(&mut self, x_rows: &[f32], n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        if x_rows.len() != n_tokens * self.cols {
            return Err(CoreError::ShapeMismatch(format!(
                "Hessian accumulate expected {} elems, got {}",
                n_tokens * self.cols,
                x_rows.len()
            )));
        }
        let c = self.cols;
        for t in 0..n_tokens {
            let row = &x_rows[t * c..(t + 1) * c];
            for i in 0..c {
                let xi = row[i] as f64;
                if xi == 0.0 {
                    continue;
                }
                let base = i * c;
                for j in i..c {
                    self.data[base + j] += xi * (row[j] as f64);
                }
            }
        }
        // Symmetrize upper -> lower
        for i in 0..c {
            for j in (i + 1)..c {
                self.data[j * c + i] = self.data[i * c + j];
            }
        }
        self.token_count += n_tokens as f64;
        Ok(())
    }

    /// Return normalized `H / max(token_count, 1)`.
    pub fn normalized(&self) -> Self {
        let inv = if self.token_count > 0.0 {
            1.0 / self.token_count
        } else {
            1.0
        };
        Self {
            cols: self.cols,
            data: self.data.iter().map(|&v| v * inv).collect(),
            token_count: 1.0,
        }
    }

    /// Compute `H_rot = H_32 * H * H_32^T` across 32-element blocks (`cols % 32 == 0`).
    pub fn rotate_fwht32(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(32) {
            return Err(CoreError::ShapeMismatch(format!(
                "rotate_fwht32 cols {} must be divisible by 32",
                self.cols
            )));
        }
        let c = self.cols;
        let mut tmp = vec![0.0f64; c * c];
        // Left-multiply rows by H_32 along each 32-elem column block: tmp = H * H_32^T
        tmp.par_chunks_mut(c).enumerate().for_each(|(r, dst_row)| {
            let src_row = &self.data[r * c..(r + 1) * c];
            let mut blk = [0.0f32; 32];
            for b in 0..(c / 32) {
                for k in 0..32 {
                    blk[k] = src_row[b * 32 + k] as f32;
                }
                fwht_block32_inplace(&mut blk);
                for k in 0..32 {
                    dst_row[b * 32 + k] = blk[k] as f64;
                }
            }
        });

        // Multiply on the left by H_32 (across each 32-row strip along columns) in parallel.
        let mut out = vec![0.0f64; c * c];
        out.par_chunks_mut(32 * c)
            .enumerate()
            .for_each(|(rb, out_strip)| {
                let r0 = rb * 32;
                let mut blk = [0.0f32; 32];
                for col in 0..c {
                    for k in 0..32 {
                        blk[k] = tmp[(r0 + k) * c + col] as f32;
                    }
                    fwht_block32_inplace(&mut blk);
                    for k in 0..32 {
                        out_strip[k * c + col] = blk[k] as f64;
                    }
                }
            });
        // Enforce exact symmetry
        for i in 0..c {
            for j in (i + 1)..c {
                let avg = 0.5 * (out[i * c + j] + out[j * c + i]);
                out[i * c + j] = avg;
                out[j * c + i] = avg;
            }
        }
        Ok(Self {
            cols: c,
            data: out,
            token_count: self.token_count,
        })
    }

    /// Token-count-adaptive Tikhonov damping and shrinkage toward a layer's mean expert covariance
    /// for rare cold MoE experts (`N_tok < 50`).
    pub fn damp_moe_expert(&self, layer_mean: Option<&Self>, base_lambda: f64) -> Self {
        let c = self.cols;
        let n_tok = self.token_count.max(0.0);
        let mut out = self.normalized();
        if let Some(mean) = layer_mean
            && mean.cols == c
        {
            let mean_norm = mean.normalized();
            // Shrink rare cold experts smoothly toward the layer mean covariance
            let alpha = (50.0 / (n_tok + 50.0)).clamp(0.0, 1.0);
            if n_tok < 1.0 {
                out.data.copy_from_slice(&mean_norm.data);
            } else if alpha > 0.0 {
                for (d, &m) in out.data.iter_mut().zip(mean_norm.data.iter()) {
                    *d = (1.0 - alpha) * (*d) + alpha * m;
                }
            }
        }
        let mut diag_mean = 0.0f64;
        for i in 0..c {
            diag_mean += out.data[i * c + i].max(0.0);
        }
        diag_mean /= (c.max(1)) as f64;
        if diag_mean <= 0.0 {
            diag_mean = 1.0;
        }
        let lambda = base_lambda.max(1e-5) / n_tok.max(1.0).sqrt();
        let damp = lambda * diag_mean;
        for i in 0..c {
            out.data[i * c + i] += damp;
        }
        out
    }

    /// Compute reverse/upper-triangular factorization `H = U * D * U^T` where `U` is unit upper-triangular
    /// (`U[i, i] = 1.0`, `U[i, j] = 0` for `i > j`), suitable for forward column quantization `0..cols`.
    pub fn factor_upper_ldl(&self) -> Result<UpperLdlFactor> {
        let c = self.cols;
        if c == 0 {
            return Err(CoreError::ShapeMismatch("empty Hessian".into()));
        }
        let mut diag_mean = 0.0f64;
        for i in 0..c {
            diag_mean += self.data[i * c + i].max(0.0);
        }
        diag_mean = (diag_mean / c as f64).max(1e-8);

        for attempt in 0..6 {
            let damp = diag_mean * (1e-4 * 10.0f64.powi(attempt));
            let mut a = self.data.clone();
            for i in 0..c {
                a[i * c + i] += damp;
            }
            // Reverse-order LDL^T: factor from k = c-1 down to 0 -> produces upper unit U and D
            let mut u = vec![0.0f64; c * c];
            let mut d = vec![0.0f64; c];
            let mut u_k_d = vec![0.0f64; c];
            let mut ok = true;
            for k in (0..c).rev() {
                let mut sum_d = 0.0f64;
                let u_k = &u[k * c..(k + 1) * c];
                for m in (k + 1)..c {
                    let u_km = u_k[m];
                    let ud = u_km * d[m];
                    u_k_d[m] = ud;
                    sum_d += u_km * ud;
                }
                let dk = a[k * c + k] - sum_d;
                if !dk.is_finite() || dk <= 1e-12 * diag_mean {
                    ok = false;
                    break;
                }
                d[k] = dk;
                u[k * c + k] = 1.0;
                let inv_dk = 1.0 / dk;
                let tail_ukd = &u_k_d[(k + 1)..c];
                if k >= 256 && tail_ukd.len() >= 128 {
                    u[..k * c]
                        .par_chunks_mut(c)
                        .enumerate()
                        .for_each(|(i, u_i)| {
                            let u_i_tail = &u_i[(k + 1)..c];
                            let mut sum = 0.0f64;
                            for (ui_m, &ukd_m) in u_i_tail.iter().zip(tail_ukd.iter()) {
                                sum += (*ui_m) * ukd_m;
                            }
                            u_i[k] = (a[i * c + k] - sum) * inv_dk;
                        });
                } else {
                    for i in 0..k {
                        let u_i_tail = &u[i * c + k + 1..(i + 1) * c];
                        let mut sum = 0.0f64;
                        for (ui_m, &ukd_m) in u_i_tail.iter().zip(tail_ukd.iter()) {
                            sum += (*ui_m) * ukd_m;
                        }
                        u[i * c + k] = (a[i * c + k] - sum) * inv_dk;
                    }
                }
            }
            if ok {
                return Ok(UpperLdlFactor { cols: c, u, d });
            }
        }

        // Safe diagonal fallback
        let mut u = vec![0.0f64; c * c];
        let mut d = vec![0.0f64; c];
        for i in 0..c {
            u[i * c + i] = 1.0;
            d[i] = self.data[i * c + i].max(diag_mean * 1e-3);
        }
        Ok(UpperLdlFactor { cols: c, u, d })
    }

    /// Exact normalized output trace distortion:
    /// `tr((W - W_hat) * H * (W - W_hat)^T) / tr(W * H * W^T)`.
    pub fn normalized_trace_distortion(&self, w_orig: &[f32], w_quant: &[f32], rows: usize) -> f64 {
        let c = self.cols;
        if rows == 0 || c == 0 || w_orig.len() != rows * c || w_quant.len() != rows * c {
            return 0.0;
        }
        let mut err_tr = 0.0f64;
        let mut ref_tr = 0.0f64;
        for r in 0..rows {
            let wo = &w_orig[r * c..(r + 1) * c];
            let wq = &w_quant[r * c..(r + 1) * c];
            for i in 0..c {
                let ei = (wo[i] - wq[i]) as f64;
                let wi = wo[i] as f64;
                let mut h_e = 0.0f64;
                let mut h_w = 0.0f64;
                let h_row = &self.data[i * c..(i + 1) * c];
                for j in 0..c {
                    let hij = h_row[j];
                    h_e += hij * ((wo[j] - wq[j]) as f64);
                    h_w += hij * (wo[j] as f64);
                }
                err_tr += ei * h_e;
                ref_tr += wi * h_w;
            }
        }
        if ref_tr <= 1e-15 {
            0.0
        } else {
            (err_tr / ref_tr).max(0.0)
        }
    }
}

/// Upper-unit LDL factorization `H = U * diag(D) * U^T` for forward-column LDLQ error feedback.
#[derive(Debug, Clone)]
pub struct UpperLdlFactor {
    pub cols: usize,
    pub u: Vec<f64>,
    pub d: Vec<f64>,
}

/// Quantize a weight matrix `[rows, cols]` in the rotated FWHT-32 domain using **BlockLDLQ**
/// second-order linear error feedback, returning per-block `UE5M3` scales and integer codes `0..2^b`.
#[allow(clippy::too_many_arguments)]
pub fn block_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block_ldlq", weights, rows, cols, 32)?;
    if h_rot.cols != cols {
        return Err(CoreError::ShapeMismatch(format!(
            "block_ldlq Hessian cols {} != weight cols {cols}",
            h_rot.cols
        )));
    }
    let ldl = h_rot.factor_upper_ldl()?;
    let bpr = cols / 32;
    let max_code_f = max_code as f32;

    // Pre-extract contiguous 32×32 diagonal blocks in exact f64 (preserves full precision on
    // ill-conditioned correlated Hessians while keeping each 8 KiB block L1-resident).
    let mut h_blks_f64 = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            let src = &h_rot.data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32];
            h64[i * 32..(i + 1) * 32].copy_from_slice(src);
        }
        h_blks_f64.push(h64);
    }

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; cols], vec![0.0f64; cols], vec![0.0f64; cols]),
            |(w_rot, err, h_err), (row, (sc_row, q_row))| {
                w_rot.copy_from_slice(&weights[row * cols..(row + 1) * cols]);
                for b in 0..bpr {
                    fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
                }

                let mut w_eff_blk = [0.0f32; 32];
                for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                    let c0 = b * 32;
                    // Contiguous inter-block error feedback: fb_blk[0..32] += err[i] * U[i, c0..c0+32].
                    let mut fb_blk = [0.0f64; 32];
                    for i in 0..c0 {
                        let ei = err[i];
                        if ei == 0.0 {
                            continue;
                        }
                        let u_slice = &ldl.u[i * cols + c0..i * cols + c0 + 32];
                        for k in 0..32 {
                            fb_blk[k] += ei * u_slice[k];
                        }
                    }
                    let mut sum_sq = 0.0f32;
                    let mut amax = 0.0f32;
                    for k in 0..32 {
                        let v = w_rot[c0 + k] + fb_blk[k] as f32;
                        w_eff_blk[k] = v;
                        sum_sq += v * v;
                        amax = amax.max(v.abs());
                    }
                    let rms = (sum_sq / 32.0).sqrt();
                    let h64 = &h_blks_f64[b];
                    let half_off_f64 = half_offset as f64;
                    let s_byte =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let s64 = s as f64;
                            let mut e_blk = [0.0f64; 32];
                            for k in 0..32 {
                                let v = w_eff_blk[k];
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f64;
                                e_blk[k] = (q - half_off_f64) * s64 - (v as f64);
                            }
                            let mut loss = 0.0f64;
                            for k in 0..32 {
                                let row_h = &h64[k * 32..(k + 1) * 32];
                                let mut h_e = 0.0f64;
                                for m in 0..32 {
                                    h_e += row_h[m] * e_blk[m];
                                }
                                loss += e_blk[k] * h_e;
                            }
                            loss as f32
                        });
                    let s_eff = ue5m3_to_f32(s_byte);
                    *sc_slot = s_byte;
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Sequential intra-block LDLQ rounding with contiguous row updates on fb_blk.
                    for k in 0..32 {
                        let col = c0 + k;
                        let target = w_rot[col] + fb_blk[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[col] = q;
                        let w_hat = (q as f32 - half_offset) * s_eff;
                        let ek = (w_rot[col] - w_hat) as f64;
                        err[col] = ek;
                        if ek != 0.0 && k + 1 < 32 {
                            let u_row = &ldl.u[col * cols + c0..col * cols + c0 + 32];
                            for j in (k + 1)..32 {
                                fb_blk[j] += ek * u_row[j];
                            }
                        }
                    }
                }

                if e2e_qp_polish {
                    refine_row_ue5m3_scales_e2e_qp_with_scratch(
                        w_rot,
                        &h_rot.data,
                        &h_blks_f64,
                        cols,
                        half_offset,
                        q_row,
                        sc_row,
                        err,
                        h_err,
                    );
                }
            },
        );

    Ok((all_scales, all_codes))
}

/// EfficientQAT E2E-QP-style scale-only coordinate recovery in rotated Hessian space:
/// freezes quantized integer codes `q_row` and polishes each block's `UE5M3` scale byte
/// (checking `±2` neighborhood plus exact closed-form quadratic optimum `s* = B / A` `±1`)
/// to minimize `(w_rot - w_hat)^T H_rot (w_rot - w_hat)`.
pub fn refine_row_ue5m3_scales_e2e_qp(
    w_rot: &[f32],
    h_rot_data: &[f64],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
) {
    let bpr = cols / 32;
    let mut h_blks = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            h64[i * 32..(i + 1) * 32]
                .copy_from_slice(&h_rot_data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32]);
        }
        h_blks.push(h64);
    }
    let mut err = vec![0.0f64; cols];
    let mut h_err = vec![0.0f64; cols];
    refine_row_ue5m3_scales_e2e_qp_with_scratch(
        w_rot,
        h_rot_data,
        &h_blks,
        cols,
        half_offset,
        q_row,
        sc_row,
        &mut err,
        &mut h_err,
    );
}

#[allow(clippy::too_many_arguments)]
fn refine_row_ue5m3_scales_e2e_qp_with_scratch(
    w_rot: &[f32],
    h_rot_data: &[f64],
    h_blks: &[[f64; 1024]],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
    err: &mut [f64],
    h_err: &mut [f64],
) {
    let bpr = cols / 32;
    let half_off = half_offset as f64;
    for (b, &sb) in sc_row.iter().enumerate().take(bpr) {
        let s = ue5m3_to_f32(sb) as f64;
        let c0 = b * 32;
        for k in 0..32 {
            let c = c0 + k;
            let wh = (q_row[c] as f64 - half_off) * s;
            err[c] = (w_rot[c] as f64) - wh;
        }
    }

    // Precompute h_err = H_rot * err once per row; maintain incrementally via symmetric row AXPY.
    for (i, slot) in h_err.iter_mut().enumerate().take(cols) {
        let row_h = &h_rot_data[i * cols..(i + 1) * cols];
        let mut sum = 0.0f64;
        for j in 0..cols {
            sum += row_h[j] * err[j];
        }
        *slot = sum;
    }

    for pass in 0..2 {
        let mut any_changed = false;
        for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
            let c0 = b * 32;
            let cur_b = *sc_slot;
            if cur_b == 0 {
                continue;
            }
            let h_blk = &h_blks[b];

            // cross[k] = h_err[c0 + k] - sum_m H_blk[k, m] * err[c0 + m], and g[k] = q - half_off.
            let mut g = [0.0f64; 32];
            for k in 0..32 {
                g[k] = q_row[c0 + k] as f64 - half_off;
            }
            // Loss(s) = (w - s*g)^T H_blk (w - s*g) + 2*(w - s*g)^T cross
            //         = s^2 * (g^T H_blk g) - 2*s * (g^T (H_blk w + cross)) + const
            let mut a_quad = 0.0f64;
            let mut b_quad = 0.0f64;
            for k in 0..32 {
                let row_h = &h_blk[k * 32..(k + 1) * 32];
                let mut h_g = 0.0f64;
                let mut h_e_blk = 0.0f64;
                for m in 0..32 {
                    let hkm = row_h[m];
                    h_g += hkm * g[m];
                    h_e_blk += hkm * err[c0 + m];
                }
                let cross_k = h_err[c0 + k] - h_e_blk;
                a_quad += g[k] * h_g;
                b_quad += h_g * (w_rot[c0 + k] as f64) + g[k] * cross_k;
            }

            let lo = cur_b.saturating_sub(2).max(8);
            let hi = cur_b.saturating_add(2);
            let mut best_b = cur_b;
            let s_cur = ue5m3_to_f32(cur_b) as f64;
            let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);

            for cand in lo..=hi {
                let s = ue5m3_to_f32(cand) as f64;
                let val = s * (a_quad * s - 2.0 * b_quad);
                if val < best_val {
                    best_val = val;
                    best_b = cand;
                }
            }

            if best_b != cur_b {
                any_changed = true;
                *sc_slot = best_b;
                let s_new = ue5m3_to_f32(best_b) as f64;
                let ds = s_cur - s_new; // new_err - old_err = (s_cur - s_new) * g
                let mut de_blk = [0.0f64; 32];
                for k in 0..32 {
                    let c = c0 + k;
                    de_blk[k] = ds * g[k];
                    err[c] = (w_rot[c] as f64) - g[k] * s_new;
                }
                // On the last pass, earlier blocks 0..=b are never revisited; only update suffix.
                let i_start = if pass == 1 { c0 + 32 } else { 0 };
                if i_start < cols {
                    let h_err_dst = &mut h_err[i_start..cols];
                    for k4 in (0..32).step_by(4) {
                        let d0 = de_blk[k4];
                        let d1 = de_blk[k4 + 1];
                        let d2 = de_blk[k4 + 2];
                        let d3 = de_blk[k4 + 3];
                        let r0 = &h_rot_data[(c0 + k4) * cols + i_start..(c0 + k4 + 1) * cols];
                        let r1 = &h_rot_data[(c0 + k4 + 1) * cols + i_start..(c0 + k4 + 2) * cols];
                        let r2 = &h_rot_data[(c0 + k4 + 2) * cols + i_start..(c0 + k4 + 3) * cols];
                        let r3 = &h_rot_data[(c0 + k4 + 3) * cols + i_start..(c0 + k4 + 4) * cols];
                        for idx in 0..h_err_dst.len() {
                            h_err_dst[idx] +=
                                d0 * r0[idx] + d1 * r1[idx] + d2 * r2[idx] + d3 * r3[idx];
                        }
                    }
                }
            }
        }
        if pass == 0 && !any_changed {
            break;
        }
    }
}

#[inline]
pub(crate) fn pack_codes_b2(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 2];
    rm.par_chunks_mut(bpr * 2)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let mut w0 = 0u32;
                let mut w1 = 0u32;
                let base = b * 32;
                for i in 0..16 {
                    let q0 = ((src_row[base + i] as u32) >> shift_right) & 3;
                    let q1 = ((src_row[base + i + 16] as u32) >> shift_right) & 3;
                    w0 |= q0 << (i * 2);
                    w1 |= q1 << (i * 2);
                }
                dst_row[b * 2] = w0;
                dst_row[b * 2 + 1] = w1;
            }
        });
    pack_b2_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b1(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr];
    rm.par_chunks_mut(bpr).enumerate().for_each(|(r, dst_row)| {
        let src_row = &codes[r * cols..(r + 1) * cols];
        for (b, slot) in dst_row.iter_mut().enumerate().take(bpr) {
            let mut w = 0u32;
            let base = b * 32;
            for i in 0..32 {
                w |= (((src_row[base + i] as u32) >> shift_right) & 1) << i;
            }
            *slot = w;
        }
    });
    pack_b1_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b4(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 4];
    rm.par_chunks_mut(bpr * 4)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let base = b * 32;
                for chunk in 0..4 {
                    let mut w = 0u32;
                    let cbase = base + chunk * 8;
                    for j in 0..8 {
                        let nib = ((src_row[cbase + j] as u32) >> shift_right) & 0x0F;
                        w |= nib << (j * 4);
                    }
                    dst_row[b * 4 + chunk] = w;
                }
            }
        });
    pack_b4_rowquad(&rm, rows, bpr)
}

pub fn quantize_u2_i8_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 1.5, 3, 0.996, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 3.5, 7, 0.586, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedU3Sliced {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uspq3_ldlq_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_hess", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Rank outlier sensitivity by h_rot[c, c] * w_rot[c]^2
    let mut w_scrubbed_spatial = vec![0.0f32; rows * cols];
    let mut outlier_cols = vec![0usize; rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    w_scrubbed_spatial
        .par_chunks_mut(cols)
        .zip(outlier_cols.par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW))
        .enumerate()
        .for_each(|(r, (sp_row, out_cols))| {
            let rot_row = &w_rot_orig[r * cols..(r + 1) * cols];
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let ha = h_rot.data[a * cols + a].max(1e-8) as f32;
                let hb = h_rot.data[b * cols + b].max(1e-8) as f32;
                let wa = ha * rot_row[a] * rot_row[a];
                let wb = hb * rot_row[b] * rot_row[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();
            sp_row.copy_from_slice(rot_row);
            for (slot, &c) in chosen.iter().enumerate() {
                out_cols[slot] = c;
                sp_row[c] = 0.0;
            }
            for b in 0..bpr {
                fwht_block32_inplace(&mut sp_row[b * 32..(b + 1) * 32]);
            }
        });

    let dense = quantize_u3_sliced_block_ldlq(&w_scrubbed_spatial, rows, cols, h_rot, e2e_qp)?;
    let padded_rows = dense.padded_rows;
    let mut outliers = vec![0u32; padded_rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    outliers[..rows * SPQ3_LDLQ_OUTLIERS_PER_ROW]
        .par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW)
        .enumerate()
        .for_each(|(row, out_row)| {
            let orig_rot = &w_rot_orig[row * cols..(row + 1) * cols];
            let row_cols = &outlier_cols
                [row * SPQ3_LDLQ_OUTLIERS_PER_ROW..(row + 1) * SPQ3_LDLQ_OUTLIERS_PER_ROW];
            for slot in 0..k_keep {
                let c = row_cols[slot];
                let b = c / 32;
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    // Verify bf16 roundtrip helper import stays used cleanly
    let _ = bf16_bits_to_f32(0);
    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 7.5, 15, 0.29, e2e_qp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * bpr * 2];
    let mut plane_lo = vec![0u32; padded_rows * bpr * 2];
    for r in 0..rows {
        for b in 0..bpr {
            let mut hi0 = 0u32;
            let mut hi1 = 0u32;
            let mut lo0 = 0u32;
            let mut lo1 = 0u32;
            for i in 0..16 {
                let q0 = codes[r * cols + b * 32 + i] as u32;
                let q1 = codes[r * cols + b * 32 + i + 16] as u32;
                hi0 |= (q0 >> 2) << (i * 2);
                hi1 |= (q1 >> 2) << (i * 2);
                lo0 |= (q0 & 3) << (i * 2);
                lo1 |= (q1 & 3) << (i * 2);
            }
            plane_hi[(r * bpr + b) * 2] = hi0;
            plane_hi[(r * bpr + b) * 2 + 1] = hi1;
            plane_lo[(r * bpr + b) * 2] = lo0;
            plane_lo[(r * bpr + b) * 2 + 1] = lo1;
        }
    }
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 15.5, 31, 0.145, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedUProg45 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog46_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 31.5, 63, 0.0725, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedUProg46 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 2),
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

fn factor_upper_ldl_32(h_blk: &[f64; 1024]) -> ([f64; 1024], bool) {
    let mut diag_mean = 0.0f64;
    for i in 0..32 {
        diag_mean += h_blk[i * 32 + i].max(0.0);
    }
    diag_mean = (diag_mean / 32.0).max(1e-8);

    for attempt in 0..5 {
        let damp = diag_mean * (1e-4 * 10.0f64.powi(attempt));
        let mut a = *h_blk;
        for i in 0..32 {
            a[i * 32 + i] += damp;
        }
        let mut u = [0.0f64; 1024];
        let mut d = [0.0f64; 32];
        let mut ok = true;
        for k in (0..32).rev() {
            let mut sum_d = 0.0f64;
            for m in (k + 1)..32 {
                let u_km = u[k * 32 + m];
                sum_d += u_km * u_km * d[m];
            }
            let dk = a[k * 32 + k] - sum_d;
            if !dk.is_finite() || dk <= 1e-12 * diag_mean {
                ok = false;
                break;
            }
            d[k] = dk;
            u[k * 32 + k] = 1.0;
            let inv_dk = 1.0 / dk;
            for i in 0..k {
                let mut sum = 0.0f64;
                for m in (k + 1)..32 {
                    sum += u[i * 32 + m] * u[k * 32 + m] * d[m];
                }
                u[i * 32 + k] = (a[i * 32 + k] - sum) * inv_dk;
            }
        }
        if ok {
            return (u, true);
        }
    }
    ([0.0f64; 1024], false)
}

pub(crate) fn block32_diag_blocks(diag: &[f32]) -> Vec<DiagBlock32> {
    let bpr = diag.len() / 32;
    (0..bpr)
        .into_par_iter()
        .map(|b| {
            let mut d_scaled_f64 = [0.0f64; 32];
            let mut d_scaled_f32 = [0.0f32; 32];
            let mut d_fwht = [0.0f64; 32];
            let mut d_mean = 0.0f64;
            for k in 0..32 {
                let dk = (diag[b * 32 + k] as f64).max(1e-6);
                let ds = dk * (1.0 / 32.0);
                d_scaled_f64[k] = ds;
                d_scaled_f32[k] = ds as f32;
                d_fwht[k] = ds;
                d_mean += ds;
            }
            fwht32_unscaled_f64(&mut d_fwht);
            let mut h_blk = [0.0f64; 1024];
            for i in 0..32 {
                for j in 0..32 {
                    h_blk[i * 32 + j] = d_fwht[i ^ j];
                }
            }
            let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
            DiagBlock32 {
                d_scaled_f64,
                d_scaled_f32,
                d_mean,
                h_blk,
                u_blk,
                ldl_ok,
            }
        })
        .collect()
}

/// Fast `O(cols)`-memory BlockLDLQ + E2E-QP quantizer when only a diagonal imatrix variance
/// vector is available (`H_32 diag(d) H_32^T` is strictly 32×32 block-diagonal).
#[allow(clippy::too_many_arguments)]
pub fn block32_diag_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block32_diag_ldlq", weights, rows, cols, 32)?;
    if let Some(d) = diag_opt
        && d.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_diag_ldlq diag len {} != cols {cols}",
            d.len()
        )));
    }
    let bpr = cols / 32;
    let max_code_f = max_code as f32;
    let half_off_f64 = half_offset as f64;
    let blocks = diag_opt.map(block32_diag_blocks);

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut blk = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                blk.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut blk);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &blk {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();

                if let Some(ref blks) = blocks {
                    let db = &blks[b];
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e_blk = [0.0f32; 32];
                            for k in 0..32 {
                                let q =
                                    fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f)
                                        as f32;
                                e_blk[k] = (q - half_offset) * s - blk[k];
                            }
                            diag_block32_loss_only_f32(&e_blk, &db.d_scaled_f32)
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Contiguous row-wise intra-block LDLQ feedback.
                    let mut fb = [0.0f64; 32];
                    let mut g = [0.0f64; 32];
                    for k in 0..32 {
                        let target = blk[k] + fb[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        g[k] = gk;
                        let ek = (blk[k] as f64) - gk * (s_eff as f64);
                        if db.ldl_ok && ek != 0.0 && k + 1 < 32 {
                            let u_row = &db.u_blk[k * 32..(k + 1) * 32];
                            for j in (k + 1)..32 {
                                fb[j] += ek * u_row[j];
                            }
                        }
                    }

                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        // Exact O(32 log 32) 1D quadratic scale evaluation:
                        // Loss(s) = s^2 * (g^T H g) - 2*s * (g^T H w) + const
                        let mut h_g = [0.0f64; 32];
                        diag_block32_matvec_f64(&g, &db.d_scaled_f64, &mut h_g);
                        let mut a_quad = 0.0f64;
                        let mut b_quad = 0.0f64;
                        for k in 0..32 {
                            a_quad += g[k] * h_g[k];
                            b_quad += h_g[k] * (blk[k] as f64);
                        }
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                } else {
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e = 0.0f32;
                            for &v in &blk {
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f32;
                                let d = (q - half_offset) * s - v;
                                e += d * d;
                            }
                            e
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                    let mut a_quad = 0.0f64;
                    let mut b_quad = 0.0f64;
                    for k in 0..32 {
                        let q = fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        a_quad += gk * gk;
                        b_quad += gk * (blk[k] as f64);
                    }
                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                }
            }
        });

    Ok((all_scales, all_codes))
}

pub fn quantize_u2_i8_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 1.5, 3, 0.996, e2e_qp,
    )?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 3.5, 7, 0.586, e2e_qp,
    )?;
    let bpr = cols / 32;
    Ok(RepackedU3Sliced {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uspq3_ldlq_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_diag", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Diagonal importance rotated into each block's diagonal h_rot[b*32..]. Note h_rot[c, c] = avg(d_blk).
    let inv_32 = 1.0f32 / 32.0;
    let blk_mean_d: Vec<f32> = if let Some(d) = diag_opt {
        (0..bpr)
            .map(|b| (d[b * 32..(b + 1) * 32].iter().copied().sum::<f32>() * inv_32).max(1e-8))
            .collect()
    } else {
        vec![1.0f32; bpr]
    };

    let mut w_scrubbed_spatial = vec![0.0f32; rows * cols];
    let mut outlier_cols = vec![0usize; rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    w_scrubbed_spatial
        .par_chunks_mut(cols)
        .zip(outlier_cols.par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW))
        .enumerate()
        .for_each(|(r, (sp_row, out_cols))| {
            let rot_row = &w_rot_orig[r * cols..(r + 1) * cols];
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let wa = blk_mean_d[a / 32] * rot_row[a] * rot_row[a];
                let wb = blk_mean_d[b / 32] * rot_row[b] * rot_row[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();
            sp_row.copy_from_slice(rot_row);
            for (slot, &c) in chosen.iter().enumerate() {
                out_cols[slot] = c;
                sp_row[c] = 0.0;
            }
            for b in 0..bpr {
                fwht_block32_inplace(&mut sp_row[b * 32..(b + 1) * 32]);
            }
        });

    let dense =
        quantize_u3_sliced_block32_diag_ldlq(&w_scrubbed_spatial, rows, cols, diag_opt, e2e_qp)?;
    let padded_rows = dense.padded_rows;
    let mut outliers = vec![0u32; padded_rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    outliers[..rows * SPQ3_LDLQ_OUTLIERS_PER_ROW]
        .par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW)
        .enumerate()
        .for_each(|(row, out_row)| {
            let orig_rot = &w_rot_orig[row * cols..(row + 1) * cols];
            let row_cols = &outlier_cols
                [row * SPQ3_LDLQ_OUTLIERS_PER_ROW..(row + 1) * SPQ3_LDLQ_OUTLIERS_PER_ROW];
            for slot in 0..k_keep {
                let c = row_cols[slot];
                let b = c / 32;
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 7.5, 15, 0.29, e2e_qp,
    )?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * bpr * 2];
    let mut plane_lo = vec![0u32; padded_rows * bpr * 2];
    for r in 0..rows {
        for b in 0..bpr {
            let mut hi0 = 0u32;
            let mut hi1 = 0u32;
            let mut lo0 = 0u32;
            let mut lo1 = 0u32;
            for i in 0..16 {
                let q0 = codes[r * cols + b * 32 + i] as u32;
                let q1 = codes[r * cols + b * 32 + i + 16] as u32;
                hi0 |= (q0 >> 2) << (i * 2);
                hi1 |= (q1 >> 2) << (i * 2);
                lo0 |= (q0 & 3) << (i * 2);
                lo1 |= (q1 & 3) << (i * 2);
            }
            plane_hi[(r * bpr + b) * 2] = hi0;
            plane_hi[(r * bpr + b) * 2 + 1] = hi1;
            plane_lo[(r * bpr + b) * 2] = lo0;
            plane_lo[(r * bpr + b) * 2 + 1] = lo1;
        }
    }
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 15.5, 31, 0.145, e2e_qp,
    )?;
    let bpr = cols / 32;
    Ok(RepackedUProg45 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog46_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 31.5, 63, 0.0725, e2e_qp,
    )?;
    let bpr = cols / 32;
    Ok(RepackedUProg46 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 2),
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rowquad::{
        dequantize_u2_i8_row, dequantize_u3_sliced_row, quantize_u2_i8_with_imatrix,
        quantize_u3_sliced_with_imatrix,
    };

    #[test]
    fn block_ldlq_beats_diagonal_imatrix_on_correlated_hessian() {
        let rows = 8;
        let cols = 128;
        let n_tokens = 256;

        // Build correlated activations: strong cross-block & intra-block feature correlation
        let mut x = vec![0.0f32; n_tokens * cols];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_n = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / 16_777_216.0f32) - 0.5
        };
        for t in 0..n_tokens {
            let f0 = next_n() * 4.0;
            let f1 = next_n() * 4.0;
            for c in 0..cols {
                let corr = if c % 4 == 0 {
                    f0
                } else if c % 4 == 1 {
                    0.92 * f0 + 0.1 * f1
                } else {
                    0.5 * f1 + next_n() * 0.4
                };
                x[t * cols + c] = corr;
            }
        }

        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tokens).unwrap();
        let h_rot = h.rotate_fwht32().unwrap();
        let diag: Vec<f32> = (0..cols)
            .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
            .collect();

        let mut w = vec![0.0f32; rows * cols];
        for (i, w_slot) in w.iter_mut().enumerate().take(rows * cols) {
            *w_slot = ((i as f32) * 0.13).sin() * 0.25 + ((i as f32) * 0.07).cos() * 0.12;
        }

        // Compare U2_I8 (2.25 bpw) & U3_SLICED (3.25 bpw): BlockLDLQ vs diagonal imatrix
        let h_norm = h.normalized();
        let q2_diag = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q2_ldlq = quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let mut rec_diag = vec![0.0f32; rows * cols];
        let mut rec_ldlq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_u2_i8_row(&q2_diag, r, &mut rec_diag[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_row(&q2_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols]).unwrap();
        }
        let d2_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
        let d2_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
        assert!(
            d2_ldlq < d2_diag,
            "U2_I8 BlockLDLQ distortion ({d2_ldlq:.6}) must be < diagonal imatrix ({d2_diag:.6})"
        );

        let q3_diag = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q3_ldlq = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        for r in 0..rows {
            dequantize_u3_sliced_row(&q3_diag, r, &mut rec_diag[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d3_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
        let d3_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
        assert!(
            d3_ldlq < d3_diag,
            "U3_SLICED BlockLDLQ distortion ({d3_ldlq:.6}) must be < diagonal imatrix ({d3_diag:.6})"
        );
    }

    #[test]
    fn rare_cold_moe_expert_hessian_damping_handles_rank_deficiency() {
        let cols = 64;
        let mut mean_h = HessianMatrix::zeros(cols);
        let x_mean = vec![1.0f32; 200 * cols];
        mean_h.accumulate_activations(&x_mean, 200).unwrap();

        // Cold expert saw only 3 tokens -> rank 3 < 64
        let mut cold_h = HessianMatrix::zeros(cols);
        let mut x_cold = vec![0.0f32; 3 * cols];
        for t in 0..3 {
            x_cold[t * cols + t] = 5.0;
        }
        cold_h.accumulate_activations(&x_cold, 3).unwrap();
        let damped = cold_h.damp_moe_expert(Some(&mean_h), 0.05);
        let rot = damped.rotate_fwht32().unwrap();
        let ldl = rot.factor_upper_ldl().unwrap();
        assert!(ldl.d.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(ldl.u.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fast_block32_diag_ldlq_matches_full_diagonal_hessian() {
        let rows = 8;
        let cols = 128;
        let mut w = vec![0.0f32; rows * cols];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.19).sin() * 0.3 + ((i as f32) * 0.07).cos() * 0.1;
        }
        let diag: Vec<f32> = (0..cols).map(|c| 1.0 + ((c % 32) as f32) * 0.25).collect();
        let h_rot = HessianMatrix::from_diagonal(&diag, 64.0)
            .rotate_fwht32()
            .unwrap();

        let full = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let fast = quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true).unwrap();
        let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
        let mut rec_full = vec![0.0f32; rows * cols];
        let mut rec_fast = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_u3_sliced_row(&full, r, &mut rec_full[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&fast, r, &mut rec_fast[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d_full = h_diag.normalized_trace_distortion(&w, &rec_full, rows);
        let d_fast = h_diag.normalized_trace_distortion(&w, &rec_fast, rows);
        assert!(
            (d_full - d_fast).abs() < 1e-3,
            "fast block32 diag LDLQ distortion {d_fast:.6} drifted from full diagonal {d_full:.6}"
        );
    }

    #[test]
    fn hessian_archive_roundtrip_and_auto_rotation() {
        let cols = 64;
        let mut h = HessianMatrix::zeros(cols);
        let mut x = vec![0.0f32; 48 * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin() + if i % 7 == 0 { 1.5 } else { 0.0 };
        }
        h.accumulate_activations(&x, 48).unwrap();
        let expected_rot = h.rotate_fwht32().unwrap();

        let mut archive = HessianArchive::new();
        archive.insert("blk.0.attn_q.weight", &h, false).unwrap();
        archive
            .insert("blk.0.attn_k.weight", &expected_rot, true)
            .unwrap();

        let tmp = std::env::temp_dir().join(format!(
            "dubu_hess_arch_test_{}.dubu-hes",
            std::process::id()
        ));
        archive.write_to(&tmp).unwrap();
        let loaded = HessianArchive::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.len(), 2);
        assert!(
            loaded
                .get_rotated("blk.9.missing.weight", cols)
                .unwrap()
                .is_none()
        );

        let got_from_unrot = loaded
            .get_rotated("blk.0.attn_q.weight", cols)
            .unwrap()
            .unwrap();
        let got_from_rot = loaded
            .get_rotated("blk.0.attn_k.weight", cols)
            .unwrap()
            .unwrap();
        assert!((got_from_unrot.token_count - 48.0).abs() < 1e-6);
        assert!((got_from_rot.token_count - 48.0).abs() < 1e-6);
        let max_err_unrot = expected_rot
            .data
            .iter()
            .zip(got_from_unrot.data.iter())
            .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
        let max_err_rot = expected_rot
            .data
            .iter()
            .zip(got_from_rot.data.iter())
            .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err_unrot < 1e-4, "max_err_unrot={max_err_unrot}");
        assert!(max_err_rot < 1e-4, "max_err_rot={max_err_rot}");
    }

    #[test]
    fn diag_fwht32_loss_and_grad_matches_dense_rotated_hessian() {
        let diag: Vec<f32> = (0..64)
            .map(|c| {
                if c % 32 == 3 {
                    75.0
                } else if c % 7 == 0 {
                    11.5
                } else {
                    1.0 + (c as f32) * 0.05
                }
            })
            .collect();
        let blocks = block32_diag_blocks(&diag);
        assert_eq!(blocks.len(), 2);

        for (b, db) in blocks.iter().enumerate() {
            let mut e64 = [0.0f64; 32];
            let mut e32 = [0.0f32; 32];
            for i in 0..32 {
                let v = (((b * 32 + i) as f32) * 0.37).sin() * 0.8;
                e64[i] = v as f64;
                e32[i] = v;
            }
            // Dense reference: r_ref = h_blk * e, loss_ref = e^T r_ref
            let mut r_ref = [0.0f64; 32];
            let mut loss_ref = 0.0f64;
            for i in 0..32 {
                let mut sum = 0.0f64;
                for j in 0..32 {
                    sum += db.h_blk[i * 32 + j] * e64[j];
                }
                r_ref[i] = sum;
                loss_ref += e64[i] * sum;
            }
            let mut r_fast = [0.0f64; 32];
            let loss_fast = diag_block32_loss_and_grad_f64(&e64, &db.d_scaled_f64, &mut r_fast);
            assert!(
                (loss_fast - loss_ref).abs() <= 1e-11 * loss_ref.abs().max(1.0),
                "f64 diag FWHT loss mismatch: fast={loss_fast} ref={loss_ref}"
            );
            for i in 0..32 {
                assert!(
                    (r_fast[i] - r_ref[i]).abs() <= 1e-11 * r_ref[i].abs().max(1.0),
                    "f64 diag FWHT grad[{i}] mismatch: fast={} ref={}",
                    r_fast[i],
                    r_ref[i]
                );
            }
            let loss_f32 = diag_block32_loss_only_f32(&e32, &db.d_scaled_f32) as f64;
            assert!(
                (loss_f32 - loss_ref).abs() <= 1e-5 * loss_ref.abs().max(1.0),
                "f32 diag FWHT loss mismatch: fast={loss_f32} ref={loss_ref}"
            );
        }
    }

    #[test]
    fn e2e_qp_incremental_h_err_is_monotonic() {
        let cols = 128usize;
        let n_tok = 192usize;
        let mut x = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            let f = ((t as f32) * 0.23).sin() * 2.0;
            for c in 0..cols {
                x[t * cols + c] = if c % 3 == 0 {
                    f
                } else {
                    0.7 * f + (((t * cols + c) as f32) * 0.11).cos() * 0.5
                };
            }
        }
        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tok).unwrap();
        let h_rot = h.rotate_fwht32().unwrap();
        let w: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.17).sin() * 0.35)
            .collect();
        let (sc_no_qp, q_no_qp) =
            block_ldlq_quantize_fwht_codes(&w, 1, cols, &h_rot, 3.5, 7, 0.586, false).unwrap();
        let mut w_rot = w.clone();
        for b in 0..(cols / 32) {
            fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
        }
        let eval_row = |sc: &[u8]| -> f64 {
            let mut e = vec![0.0f64; cols];
            for (b, &sb) in sc.iter().enumerate() {
                let s = ue5m3_to_f32(sb) as f64;
                for k in 0..32 {
                    let c = b * 32 + k;
                    e[c] = (w_rot[c] as f64) - (q_no_qp[c] as f64 - 3.5) * s;
                }
            }
            let mut loss = 0.0f64;
            for i in 0..cols {
                let row = &h_rot.data[i * cols..(i + 1) * cols];
                let mut he = 0.0f64;
                for j in 0..cols {
                    he += row[j] * e[j];
                }
                loss += e[i] * he;
            }
            loss
        };
        let before = eval_row(&sc_no_qp);
        let mut sc_qp = sc_no_qp.clone();
        refine_row_ue5m3_scales_e2e_qp(&w_rot, &h_rot.data, cols, 3.5, &q_no_qp, &mut sc_qp);
        let after = eval_row(&sc_qp);
        assert!(
            after <= before + 1e-12,
            "E2E-QP scale polish regressed loss: after={after} > before={before}"
        );
    }
}

/// Magic bytes for binary Hessian archive sidecars (`.dubu-hes`).
pub const HESSIAN_ARCHIVE_MAGIC: &[u8; 8] = b"DUBUHES1";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveEntry {
    name: String,
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    offset: u64,
    len: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveHeader {
    version: u32,
    entries: Vec<HessianArchiveEntry>,
}

/// Compact deterministic binary archive (`DUBUHES1`) holding symmetric activation Hessians
/// (`f32` upper-triangular packed payloads) indexed by tensor name.
#[derive(Debug, Clone, Default)]
pub struct HessianArchive {
    entries: std::collections::BTreeMap<String, StoredHessian>,
}

#[derive(Debug, Clone)]
struct StoredHessian {
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    upper_f32: Vec<f32>,
}

impl HessianArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert(
        &mut self,
        name: impl Into<String>,
        h: &HessianMatrix,
        is_rotated: bool,
    ) -> Result<()> {
        let c = h.cols;
        if c == 0 || h.data.len() != c * c {
            return Err(CoreError::ShapeMismatch(format!(
                "HessianArchive insert shape mismatch: cols={c}, len={}",
                h.data.len()
            )));
        }
        let tri_len = c * (c + 1) / 2;
        let mut upper = Vec::with_capacity(tri_len);
        for i in 0..c {
            for j in i..c {
                let avg = 0.5 * (h.data[i * c + j] + h.data[j * c + i]);
                upper.push(avg as f32);
            }
        }
        self.entries.insert(
            name.into(),
            StoredHessian {
                cols: c,
                token_count: h.token_count,
                is_rotated,
                upper_f32: upper,
            },
        );
        Ok(())
    }

    pub fn write_to<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("create Hessian archive: {e}")))?;
        // Reserve 16-byte preamble: magic (8B) + header_offset (8B).
        file.write_all(HESSIAN_ARCHIVE_MAGIC)
            .map_err(|e| CoreError::CacheError(format!("write Hessian magic: {e}")))?;
        file.write_all(&0u64.to_le_bytes()).map_err(|e| {
            CoreError::CacheError(format!("write Hessian header offset placeholder: {e}"))
        })?;

        let mut offset = 16u64;
        let mut index = Vec::with_capacity(self.entries.len());
        for (name, stored) in &self.entries {
            let bytes = bytemuck::cast_slice::<f32, u8>(&stored.upper_f32);
            file.write_all(bytes)
                .map_err(|e| CoreError::CacheError(format!("write Hessian payload {name}: {e}")))?;
            index.push(HessianArchiveEntry {
                name: name.clone(),
                cols: stored.cols,
                token_count: stored.token_count,
                is_rotated: stored.is_rotated,
                offset,
                len: bytes.len() as u64,
            });
            offset += bytes.len() as u64;
        }
        let header = HessianArchiveHeader {
            version: 1,
            entries: index,
        };
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| CoreError::CacheError(format!("serialize Hessian header: {e}")))?;
        file.write_all(&header_json)
            .map_err(|e| CoreError::CacheError(format!("write Hessian header: {e}")))?;
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(8))
            .map_err(|e| CoreError::CacheError(format!("seek Hessian offset: {e}")))?;
        file.write_all(&offset.to_le_bytes())
            .map_err(|e| CoreError::CacheError(format!("patch Hessian offset: {e}")))?;
        file.flush()
            .map_err(|e| CoreError::CacheError(format!("flush Hessian archive: {e}")))?;
        Ok(())
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("read Hessian archive: {e}")))?;
        if bytes.len() < 16 || &bytes[0..8] != HESSIAN_ARCHIVE_MAGIC {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: bad DUBUHES1 magic".into(),
            ));
        }
        let header_off = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        if header_off < 16 || header_off > bytes.len() {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: header offset out of range".into(),
            ));
        }
        let header: HessianArchiveHeader = serde_json::from_slice(&bytes[header_off..])
            .map_err(|e| CoreError::CacheError(format!("parse Hessian header: {e}")))?;
        if header.version != 1 {
            return Err(CoreError::CacheError(format!(
                "unsupported Hessian archive version {}",
                header.version
            )));
        }
        let mut entries = std::collections::BTreeMap::new();
        for meta in header.entries {
            let tri_len = meta
                .cols
                .checked_mul(meta.cols.saturating_add(1))
                .map(|v| v / 2)
                .ok_or_else(|| CoreError::CacheError("Hessian entry size overflow".into()))?;
            let expected_bytes = tri_len
                .checked_mul(4)
                .ok_or_else(|| CoreError::CacheError("Hessian entry byte overflow".into()))?;
            let start = meta.offset as usize;
            let end = start
                .checked_add(meta.len as usize)
                .ok_or_else(|| CoreError::CacheError("Hessian payload range overflow".into()))?;
            if meta.len as usize != expected_bytes || end > header_off {
                return Err(CoreError::CacheError(format!(
                    "corrupt Hessian entry {} (len={}, expected={}, end={}, header_off={header_off})",
                    meta.name, meta.len, expected_bytes, end
                )));
            }
            let mut upper = vec![0.0f32; tri_len];
            for (dst, chunk) in upper.iter_mut().zip(bytes[start..end].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            entries.insert(
                meta.name,
                StoredHessian {
                    cols: meta.cols,
                    token_count: meta.token_count,
                    is_rotated: meta.is_rotated,
                    upper_f32: upper,
                },
            );
        }
        Ok(Self { entries })
    }

    pub fn get_rotated(&self, name: &str, cols: usize) -> Result<Option<HessianMatrix>> {
        let Some(stored) = self.entries.get(name) else {
            return Ok(None);
        };
        if stored.cols != cols {
            return Err(CoreError::ShapeMismatch(format!(
                "Hessian {name} cols {} != requested {cols}",
                stored.cols
            )));
        }
        let mut h = HessianMatrix::zeros(cols);
        h.token_count = stored.token_count;
        let mut idx = 0usize;
        for i in 0..cols {
            for j in i..cols {
                let v = stored.upper_f32[idx] as f64;
                h.data[i * cols + j] = v;
                h.data[j * cols + i] = v;
                idx += 1;
            }
        }
        if stored.is_rotated {
            Ok(Some(h))
        } else {
            Ok(Some(h.rotate_fwht32()?))
        }
    }
}
