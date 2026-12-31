use super::*;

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

/// Precomputed per-32-column block-diagonal rotated Hessian block (`DUBUHB32` 528-f32 layout).
#[derive(Clone)]
pub(crate) struct Block32Factor {
    pub h_blk: [f64; 1024],
    pub u_blk: [f64; 1024],
    pub ldl_ok: bool,
}

/// Expand & LDL-factor `cols / 32` packed upper-triangular `32 × 32` rotated Hessian blocks
/// (`(cols / 32) * 528` `f32` entries matching `DUBUHB32` order: `i in 0..32`, `j in i..32`).
pub(crate) fn block32_upper_factors(
    upper_blocks: &[f32],
    cols: usize,
) -> Result<Vec<Block32Factor>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_hessian cols {cols} must be non-zero and divisible by 32"
        )));
    }
    let bpr = cols / 32;
    let expected = bpr * BLOCK32_UPPER_ELEMS;
    if upper_blocks.len() != expected {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_hessian upper_blocks len {} != expected {} ({bpr} blocks * {BLOCK32_UPPER_ELEMS})",
            upper_blocks.len(),
            expected
        )));
    }
    Ok((0..bpr)
        .into_par_iter()
        .map(|b| {
            let src = &upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let mut h_blk = [0.0f64; 1024];
            let mut idx = 0usize;
            for i in 0..32 {
                for j in i..32 {
                    let v = src[idx] as f64;
                    h_blk[i * 32 + j] = v;
                    h_blk[j * 32 + i] = v;
                    idx += 1;
                }
            }
            let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
            Block32Factor {
                h_blk,
                u_blk,
                ldl_ok,
            }
        })
        .collect())
}

/// Build a masked `Block32Factor` where sparse outlier slots (bits set in `outlier_mask`)
/// are decoupled (`H[i, :] = H[:, i] = 0`, tiny diagonal `eps`) so dense quantization
/// optimizes the exact post-outlier objective `sum_{j,k not in S} e_j H[j,k] e_k`.
pub(crate) fn block32_factor_masked(base: &Block32Factor, outlier_mask: u32) -> Block32Factor {
    let mut h_blk = base.h_blk;
    let mut trace = 0.0f64;
    for i in 0..32 {
        trace += h_blk[i * 32 + i].max(0.0);
    }
    let eps = (trace / 32.0).max(1e-12) * 1e-10;
    for i in 0..32 {
        if (outlier_mask & (1u32 << i)) != 0 {
            for j in 0..32 {
                h_blk[i * 32 + j] = 0.0;
                h_blk[j * 32 + i] = 0.0;
            }
            h_blk[i * 32 + i] = eps;
        }
    }
    let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
    Block32Factor {
        h_blk,
        u_blk,
        ldl_ok,
    }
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

pub(super) fn factor_upper_ldl_32(h_blk: &[f64; 1024]) -> ([f64; 1024], bool) {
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
