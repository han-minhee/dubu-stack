use super::{Conv1dWeights, ConvTranspose1dWeights, SNAKE_EPS, SnakeBetaWeights};

/// Exact `SnakeBeta` activation: `x + (1 / (exp(beta) + 1e-9)) * sin(x * exp(alpha))^2`.
#[inline]
pub fn snake_beta_scalar(x: f32, alpha_log: f32, beta_log: f32) -> f32 {
    let a = alpha_log.exp();
    let b = beta_log.exp();
    let s = (x * a).sin();
    x + (1.0 / (b + SNAKE_EPS)) * (s * s)
}

pub(super) fn snake_beta_cpu(
    x: &mut [f32],
    batch: usize,
    channels: usize,
    len: usize,
    act: &SnakeBetaWeights,
) {
    for b in 0..batch {
        for c in 0..channels {
            let a = act.alpha[c];
            let be = act.beta[c];
            let off = (b * channels + c) * len;
            for t in 0..len {
                x[off + t] = snake_beta_scalar(x[off + t], a, be);
            }
        }
    }
}

pub(super) fn layernorm_cpu(
    x: &[f32],
    rows: usize,
    cols: usize,
    gamma: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = (row[c] - mean) * inv * gamma[c];
        }
    }
    out
}

pub(super) fn linear_cpu(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    dubu_kernels::kernels::cpu_dense::linear(x, w, b, &mut out, out_dim, in_dim);
    out
}

pub(super) fn build_earvae_rope_tables(seq_len: usize, rot_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos_tab = vec![1.0f32; seq_len * rot_dim];
    let mut sin_tab = vec![0.0f32; seq_len * rot_dim];
    for t in 0..seq_len {
        for j in 0..half {
            let inv_freq = 1.0 / 10000.0f32.powf((2 * j) as f32 / rot_dim as f32);
            let angle = t as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos_tab[t * rot_dim + j] = c;
            cos_tab[t * rot_dim + half + j] = c;
            sin_tab[t * rot_dim + j] = s;
            sin_tab[t * rot_dim + half + j] = s;
        }
    }
    (cos_tab, sin_tab)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_rotate_half_rope_cpu(
    x: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rot_dim: usize,
) {
    let half = rot_dim / 2;
    for b in 0..batch {
        for t in 0..seq_len {
            let cs = &cos_tab[t * rot_dim..(t + 1) * rot_dim];
            let sn = &sin_tab[t * rot_dim..(t + 1) * rot_dim];
            for h in 0..num_heads {
                let base = ((b * seq_len + t) * num_heads + h) * head_dim;
                for j in 0..half {
                    let x1 = x[base + j];
                    let x2 = x[base + half + j];
                    x[base + j] = x1 * cs[j] - x2 * sn[j];
                    x[base + half + j] = x2 * cs[half + j] + x1 * sn[half + j];
                }
            }
        }
    }
}

pub(super) fn bidirectional_mha_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let dim = num_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; batch * seq_len * dim];
    for b in 0..batch {
        for qi in 0..seq_len {
            for h in 0..num_heads {
                let qb = (b * seq_len + qi) * dim + h * head_dim;
                let mut scores = vec![0.0f32; seq_len];
                let mut mx = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kb = (b * seq_len + ki) * dim + h * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[qb + d] * k[kb + d];
                    }
                    *sc = dot * scale;
                    mx = mx.max(*sc);
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum_e += *sc;
                }
                let inv = 1.0 / sum_e.max(1e-30);
                for (ki, &p) in scores.iter().enumerate() {
                    let vb = (b * seq_len + ki) * dim + h * head_dim;
                    let w = p * inv;
                    for d in 0..head_dim {
                        out[qb + d] += w * v[vb + d];
                    }
                }
            }
        }
    }
    out
}

pub(super) fn conv1d_cpu(x: &[f32], batch: usize, len: usize, conv: &Conv1dWeights) -> Vec<f32> {
    let (oc, ic, k, dil, pad) = (conv.out_c, conv.in_c, conv.kernel, conv.dilation, conv.pad);
    let out_len = len + 2 * pad - dil * (k - 1);
    let mut out = vec![0.0f32; batch * oc * out_len];
    for b in 0..batch {
        for o in 0..oc {
            let bias = conv.bias.as_ref().map_or(0.0, |bv| bv[o]);
            for ot in 0..out_len {
                let mut acc = bias;
                for i in 0..ic {
                    for dk in 0..k {
                        let it = ot as isize + (dk * dil) as isize - pad as isize;
                        if it >= 0 && it < len as isize {
                            let x_idx = (b * ic + i) * len + it as usize;
                            let w_idx = (o * ic + i) * k + dk;
                            acc += x[x_idx] * conv.weight[w_idx];
                        }
                    }
                }
                out[(b * oc + o) * out_len + ot] = acc;
            }
        }
    }
    out
}

pub(super) fn conv_transpose1d_cpu(
    x: &[f32],
    batch: usize,
    len: usize,
    conv: &ConvTranspose1dWeights,
) -> (Vec<f32>, usize) {
    let (ic, oc, k, stride, pad) = (conv.in_c, conv.out_c, conv.kernel, conv.stride, conv.pad);
    let out_len = ((len - 1) * stride + k) - 2 * pad;
    let mut out = vec![0.0f32; batch * oc * out_len];
    for b in 0..batch {
        for (o, &bias) in conv.bias.iter().enumerate().take(oc) {
            let base = (b * oc + o) * out_len;
            out[base..base + out_len].fill(bias);
        }
        for i in 0..ic {
            for it in 0..len {
                let xv = x[(b * ic + i) * len + it];
                for o in 0..oc {
                    let w_base = (i * oc + o) * k;
                    let o_base = (b * oc + o) * out_len;
                    for dk in 0..k {
                        let ot = (it * stride + dk) as isize - pad as isize;
                        if ot >= 0 && ot < out_len as isize {
                            out[o_base + ot as usize] += xv * conv.weight[w_base + dk];
                        }
                    }
                }
            }
        }
    }
    (out, out_len)
}

// ---------------------------------------------------------------------------
// CubeCL GPU kernels & GpuEarVaeDecoder
