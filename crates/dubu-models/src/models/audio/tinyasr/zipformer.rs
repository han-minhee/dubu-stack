use anyhow::Result;

use super::tzf::{Int4BlockMatrix, int4_gemm_simd, quantize_int4_blockwise};
use super::{TinyAsrArch, TinyAsrConfig};

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `Swash(x) = 0.25 * softplus(4x - 1.0) - 0.08 * x - 0.07831542` matching `tinyasr/src/zapformer.rs`.
pub fn swash_inplace(x: &mut [f32]) {
    for v in x {
        let z = *v;
        *v = 0.25 * softplus(4.0 * z - 1.0) - 0.08 * z - 0.078_315_42;
    }
}

fn bias_norm_rows(x: &[f32], rows: usize, dim: usize, bias: &[f32], scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut ms = 0.0f32;
        for c in 0..dim {
            let d = xr[c] - bias[c];
            ms += d * d;
        }
        let inv = ((ms / (dim as f32)) + 1e-5).sqrt().recip() * scale;
        let or = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            or[c] = xr[c] * inv;
        }
    }
    out
}

fn linear_rows(x: &[f32], rows: usize, w: &Int4BlockMatrix, bias: &[f32]) -> Vec<f32> {
    let mut y = int4_gemm_simd(x, w, rows);
    let cols = w.rows;
    for r in 0..rows {
        let row = &mut y[r * cols..(r + 1) * cols];
        for (c, v) in row.iter_mut().enumerate() {
            *v += bias[c];
        }
    }
    y
}

#[derive(Debug, Clone)]
pub struct TinyAsrEncoderLayer {
    pub dim: usize,
    pub ffn_dim: usize,
    pub heads: usize,
    pub kernel_size: usize,
    pub arch: TinyAsrArch,
    pub norm_bias: Vec<f32>,
    pub norm_scale: f32,
    pub ff1_in: Int4BlockMatrix,
    pub ff1_in_b: Vec<f32>,
    pub ff1_out: Int4BlockMatrix,
    pub ff1_out_b: Vec<f32>,
    pub attn_qkv: Int4BlockMatrix,
    pub attn_qkv_b: Vec<f32>,
    pub attn_out: Int4BlockMatrix,
    pub attn_out_b: Vec<f32>,
    pub conv_in: Int4BlockMatrix,
    pub conv_in_b: Vec<f32>,
    pub conv_dw: Vec<f32>, // [dim, kernel_size]
    pub conv_out: Int4BlockMatrix,
    pub conv_out_b: Vec<f32>,
    pub ff2_in: Int4BlockMatrix,
    pub ff2_in_b: Vec<f32>,
    pub ff2_out: Int4BlockMatrix,
    pub ff2_out_b: Vec<f32>,
    pub bypass_scale: f32,
}

impl TinyAsrEncoderLayer {
    pub fn forward(&self, x: &[f32], seq: usize, left_ctx: Option<&[f32]>) -> Vec<f32> {
        let d = self.dim;
        let full_seq = left_ctx.map_or(0, |c| c.len() / d) + seq;
        let full_x = if let Some(ctx) = left_ctx {
            let mut buf = Vec::with_capacity(full_seq * d);
            buf.extend_from_slice(ctx);
            buf.extend_from_slice(x);
            buf
        } else {
            x.to_vec()
        };
        let ctx_len = full_seq - seq;

        // 1. Half-step Macaron FFN1
        let n1 = bias_norm_rows(x, seq, d, &self.norm_bias, self.norm_scale);
        let mut h1 = linear_rows(&n1, seq, &self.ff1_in, &self.ff1_in_b);
        match self.arch {
            TinyAsrArch::Zipformer2 => {
                for v in &mut h1 {
                    *v = silu(*v);
                }
            }
            TinyAsrArch::ZapformerV10 => swash_inplace(&mut h1),
        }
        let f1 = linear_rows(&h1, seq, &self.ff1_out, &self.ff1_out_b);
        let mut cur: Vec<f32> = x.iter().zip(f1.iter()).map(|(a, b)| a + 0.5 * b).collect();

        // 2. Self-attention with optional cached left context
        let n_kv = bias_norm_rows(&full_x, full_seq, d, &self.norm_bias, self.norm_scale);
        let qkv_full = linear_rows(&n_kv, full_seq, &self.attn_qkv, &self.attn_qkv_b);
        let hd = d / self.heads;
        let scale = (hd as f32).sqrt().recip();
        let mut attn = vec![0.0f32; seq * d];
        let mut scores = vec![0.0f32; full_seq];
        for h in 0..self.heads {
            for tq in 0..seq {
                let q_row = &qkv_full
                    [(ctx_len + tq) * 3 * d + h * hd..(ctx_len + tq) * 3 * d + (h + 1) * hd];
                let max_k = if matches!(self.arch, TinyAsrArch::ZapformerV10) {
                    ctx_len + tq + 1
                } else {
                    full_seq
                };
                let mut max_s = f32::NEG_INFINITY;
                for (tk, slot) in scores.iter_mut().enumerate().take(max_k) {
                    let k_row = &qkv_full[tk * 3 * d + d + h * hd..tk * 3 * d + d + (h + 1) * hd];
                    let mut dot = 0.0f32;
                    for c in 0..hd {
                        dot += q_row[c] * k_row[c];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                for sc in scores.iter_mut().take(max_k) {
                    let e = (*sc - max_s).exp();
                    *sc = e;
                    denom += e;
                }
                let inv = denom.recip();
                let dst = &mut attn[tq * d + h * hd..tq * d + (h + 1) * hd];
                for (tk, &p) in scores.iter().take(max_k).enumerate() {
                    let w = p * inv;
                    let v_row =
                        &qkv_full[tk * 3 * d + 2 * d + h * hd..tk * 3 * d + 2 * d + (h + 1) * hd];
                    for c in 0..hd {
                        dst[c] += w * v_row[c];
                    }
                }
            }
        }
        let ao = linear_rows(&attn, seq, &self.attn_out, &self.attn_out_b);
        for (a, b) in cur.iter_mut().zip(ao.iter()) {
            *a += *b;
        }

        // 3. Depthwise convolution module (GLU -> causal/symmetric DWConv -> silu -> out)
        let cin = linear_rows(&cur, seq, &self.conv_in, &self.conv_in_b);
        let mut gated = vec![0.0f32; seq * d];
        for t in 0..seq {
            for c in 0..d {
                let a = cin[t * 2 * d + c];
                let g = cin[t * 2 * d + d + c];
                gated[t * d + c] = a * (1.0 / (1.0 + (-g).exp()));
            }
        }
        let mut dw_out = vec![0.0f32; seq * d];
        let ksz = self.kernel_size;
        let pad = ksz / 2;
        for t in 0..seq {
            for c in 0..d {
                let mut acc = 0.0f32;
                for k in 0..ksz {
                    let src_t = if matches!(self.arch, TinyAsrArch::ZapformerV10) {
                        t as isize - (ksz as isize - 1 - k as isize)
                    } else {
                        t as isize + k as isize - pad as isize
                    };
                    if src_t >= 0 && (src_t as usize) < seq {
                        acc += gated[(src_t as usize) * d + c] * self.conv_dw[c * ksz + k];
                    }
                }
                dw_out[t * d + c] = silu(acc);
            }
        }
        let co = linear_rows(&dw_out, seq, &self.conv_out, &self.conv_out_b);
        for (a, b) in cur.iter_mut().zip(co.iter()) {
            *a += *b;
        }

        // 4. Half-step Macaron FFN2 + bypass mix
        let n2 = bias_norm_rows(&cur, seq, d, &self.norm_bias, self.norm_scale);
        let mut h2 = linear_rows(&n2, seq, &self.ff2_in, &self.ff2_in_b);
        match self.arch {
            TinyAsrArch::Zipformer2 => {
                for v in &mut h2 {
                    *v = silu(*v);
                }
            }
            TinyAsrArch::ZapformerV10 => swash_inplace(&mut h2),
        }
        let f2 = linear_rows(&h2, seq, &self.ff2_out, &self.ff2_out_b);
        for i in 0..cur.len() {
            cur[i] = (cur[i] + 0.5 * f2[i]) * self.bypass_scale + x[i] * (1.0 - self.bypass_scale);
        }
        cur
    }
}

#[derive(Debug, Clone)]
pub struct TinyAsrStack {
    pub downsample: usize,
    pub proj_in: Option<(Int4BlockMatrix, Vec<f32>)>,
    pub layers: Vec<TinyAsrEncoderLayer>,
}

/// Multi-rate Zipformer2 / Zapformer encoder.
#[derive(Debug, Clone)]
pub struct TinyAsrEncoder {
    pub config: TinyAsrConfig,
    pub embed: Int4BlockMatrix,
    pub embed_b: Vec<f32>,
    pub stacks: Vec<TinyAsrStack>,
}

fn downsample_avg(x: &[f32], seq: usize, d: usize, factor: usize) -> (Vec<f32>, usize) {
    if factor <= 1 {
        return (x.to_vec(), seq);
    }
    let out_t = seq.div_ceil(factor);
    let mut out = vec![0.0f32; out_t * d];
    for ot in 0..out_t {
        let t0 = ot * factor;
        let t1 = (t0 + factor).min(seq);
        let inv = ((t1 - t0) as f32).recip();
        for t in t0..t1 {
            for c in 0..d {
                out[ot * d + c] += x[t * d + c] * inv;
            }
        }
    }
    (out, out_t)
}

fn upsample_repeat(x: &[f32], seq: usize, d: usize, factor: usize, target_t: usize) -> Vec<f32> {
    if factor <= 1 {
        return x.to_vec();
    }
    let mut out = vec![0.0f32; target_t * d];
    for t in 0..target_t {
        let src_t = (t / factor).min(seq.saturating_sub(1));
        out[t * d..(t + 1) * d].copy_from_slice(&x[src_t * d..(src_t + 1) * d]);
    }
    out
}

impl TinyAsrEncoder {
    pub fn new_synthetic(config: TinyAsrConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xA24B_1E3C_7D9F_0011);
        let rng_vec = |st: &mut u64, n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    *st ^= *st << 13;
                    *st ^= *st >> 7;
                    *st ^= *st << 17;
                    (((*st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let qmat = |st: &mut u64, rows: usize, cols: usize, s: f32| {
            quantize_int4_blockwise(&rng_vec(st, rows * cols, s), rows, cols, 32)
        };
        let d0 = config.encoder_dim[0];
        let embed = qmat(&mut st, d0, config.n_mels, 0.15);
        let embed_b = rng_vec(&mut st, d0, 0.01);
        let mut prev_d = d0;
        let mut stacks = Vec::new();
        for s_idx in 0..config.num_encoder_layers.len() {
            let d = config.encoder_dim[s_idx];
            let ffn = config.feedforward_dim[s_idx];
            let heads = config.num_heads[s_idx];
            let ds = config.downsampling_factor[s_idx];
            let ksz = config.cnn_module_kernel[s_idx];
            let proj_in = if d != prev_d {
                Some((qmat(&mut st, d, prev_d, 0.1), rng_vec(&mut st, d, 0.01)))
            } else {
                None
            };
            let mut layers = Vec::new();
            for _ in 0..config.num_encoder_layers[s_idx] {
                layers.push(TinyAsrEncoderLayer {
                    dim: d,
                    ffn_dim: ffn,
                    heads,
                    kernel_size: ksz,
                    arch: config.architecture,
                    norm_bias: vec![0.0; d],
                    norm_scale: 1.0,
                    ff1_in: qmat(&mut st, ffn, d, 0.08),
                    ff1_in_b: rng_vec(&mut st, ffn, 0.01),
                    ff1_out: qmat(&mut st, d, ffn, 0.08),
                    ff1_out_b: rng_vec(&mut st, d, 0.01),
                    attn_qkv: qmat(&mut st, 3 * d, d, 0.08),
                    attn_qkv_b: rng_vec(&mut st, 3 * d, 0.01),
                    attn_out: qmat(&mut st, d, d, 0.08),
                    attn_out_b: rng_vec(&mut st, d, 0.01),
                    conv_in: qmat(&mut st, 2 * d, d, 0.08),
                    conv_in_b: rng_vec(&mut st, 2 * d, 0.01),
                    conv_dw: rng_vec(&mut st, d * ksz, 0.08),
                    conv_out: qmat(&mut st, d, d, 0.08),
                    conv_out_b: rng_vec(&mut st, d, 0.01),
                    ff2_in: qmat(&mut st, ffn, d, 0.08),
                    ff2_in_b: rng_vec(&mut st, ffn, 0.01),
                    ff2_out: qmat(&mut st, d, ffn, 0.08),
                    ff2_out_b: rng_vec(&mut st, d, 0.01),
                    bypass_scale: 0.5,
                });
            }
            stacks.push(TinyAsrStack {
                downsample: ds,
                proj_in,
                layers,
            });
            prev_d = d;
        }
        Self {
            config,
            embed,
            embed_b,
            stacks,
        }
    }

    /// Encode `[n_frames, n_mels]` features into `[n_frames, last_encoder_dim]`.
    pub fn forward(&self, fbank: &[f32], n_frames: usize) -> Result<Vec<f32>> {
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let mut x = linear_rows(fbank, n_frames, &self.embed, &self.embed_b);
        let mut cur_d = self.config.encoder_dim[0];
        for stack in &self.stacks {
            if let Some((pw, pb)) = &stack.proj_in {
                x = linear_rows(&x, n_frames, pw, pb);
                cur_d = pw.rows;
            }
            let (mut s_x, s_t) = downsample_avg(&x, n_frames, cur_d, stack.downsample);
            for layer in &stack.layers {
                s_x = layer.forward(&s_x, s_t, None);
            }
            let up = upsample_repeat(&s_x, s_t, cur_d, stack.downsample, n_frames);
            for (a, b) in x.iter_mut().zip(up.iter()) {
                *a = 0.5 * (*a + *b);
            }
        }
        Ok(x)
    }
}
