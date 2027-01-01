//! Model-agnostic host-side dense math primitives shared across diffusion engines.

use anyhow::{Result, ensure};

/// Row-major dense linear layer (`weight` shape `[out_dim, in_dim]`).
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    pub fn new(
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        ensure!(
            weight.len() == out_dim * in_dim,
            "linear weight len ({}) != {out_dim}*{in_dim}",
            weight.len()
        );
        if let Some(b) = &bias {
            ensure!(
                b.len() == out_dim,
                "linear bias len ({}) != {out_dim}",
                b.len()
            );
        }
        Ok(Self {
            out_dim,
            in_dim,
            weight,
            bias,
        })
    }

    /// Forward pass over `[seq_len, in_dim]` returning `[seq_len, out_dim]`.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        ensure!(
            x.len() == seq_len * self.in_dim,
            "linear input len ({}) != {seq_len}*{}",
            x.len(),
            self.in_dim
        );
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        dubu_kernels::kernels::cpu_dense::linear(
            x,
            &self.weight,
            self.bias.as_deref(),
            &mut out,
            self.out_dim,
            self.in_dim,
        );
        Ok(out)
    }
}

/// RMS normalization over the last dimension of `[seq_len, dim]`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    let dim = weight.len();
    ensure!(
        dim > 0 && x.len().is_multiple_of(dim),
        "rms_norm shape mismatch"
    );
    let seq_len = x.len() / dim;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..seq_len {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean_sq = src.iter().map(|v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for ((d, s), w) in dst.iter_mut().zip(src.iter()).zip(weight.iter()) {
            *d = s * inv_rms * w;
        }
    }
    Ok(out)
}

/// Multi-head scaled dot-product attention over `[seq_len, num_heads * head_dim]`.
pub fn single_stream_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let attn_dim = num_heads * head_dim;
    ensure!(
        q.len() == seq_len * attn_dim
            && k.len() == seq_len * attn_dim
            && v.len() == seq_len * attn_dim,
        "attention Q/K/V length mismatch"
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * attn_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        for qi in 0..seq_len {
            let q_base = (qi * num_heads + h) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let k_base = (ki * num_heads + h) * head_dim;
                let k_slice = &k[k_base..k_base + head_dim];
                let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let o_base = (qi * num_heads + h) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (ki, &w) in scores.iter().enumerate() {
                    let v_base = (ki * num_heads + h) * head_dim;
                    acc += w * inv_denom * v[v_base + d];
                }
                out[o_base + d] = acc;
            }
        }
    }
    Ok(out)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU MLP: `fc2(silu(gate) * up)` where `[gate, up] = fc1(x)`.
pub fn swiglu_mlp(
    x: &[f32],
    seq_len: usize,
    fc1: &LinearLayer,
    fc2: &LinearLayer,
) -> Result<Vec<f32>> {
    ensure!(
        fc1.out_dim.is_multiple_of(2) && fc1.out_dim / 2 == fc2.in_dim,
        "SwiGLU dimension mismatch: fc1.out_dim={}, fc2.in_dim={}",
        fc1.out_dim,
        fc2.in_dim
    );
    let inner = fc2.in_dim;
    let h = fc1.forward(x, seq_len)?;
    let mut act = vec![0.0f32; seq_len * inner];
    for t in 0..seq_len {
        let row = &h[t * fc1.out_dim..(t + 1) * fc1.out_dim];
        let dst = &mut act[t * inner..(t + 1) * inner];
        for i in 0..inner {
            dst[i] = silu(row[i]) * row[inner + i];
        }
    }
    fc2.forward(&act, seq_len)
}
