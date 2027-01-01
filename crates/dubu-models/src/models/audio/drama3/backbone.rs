//! `Drama3` 40-layer hybrid DeltaNet:GQA backbone with native blockwise `[128,128]` FP8
//! E4M3FN `bsgemm-moe` (256 experts top-8 + sigmoid-gated shared expert) and zero-centered RMSNorm.

use super::Drama3Config;
use crate::models::audio::gemm_fp8_block128_cpu;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Zero-centered RMSNorm matching `layernorm_zero_centered_gamma = true`:
/// `out[i] = rms_norm(x)[i] * (1.0 + weight[i])`.
pub fn zero_centered_rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = (ms + eps).sqrt().recip();
    x.iter()
        .zip(weight.iter())
        .map(|(&a, &w)| a * inv * (1.0 + w))
        .collect()
}

fn matvec_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += wr[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

/// Native blockwise FP8 E4M3FN matrix keeping expert weights at 1 byte/weight in memory.
#[derive(Debug, Clone)]
pub struct Fp8BlockMatrix {
    pub rows: usize,
    pub cols: usize,
    pub block_r: usize,
    pub block_c: usize,
    pub data: Vec<u8>,
    pub scale_inv: Vec<f32>,
}

impl Fp8BlockMatrix {
    pub fn synthetic(rows: usize, cols: usize, block_r: usize, block_c: usize, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xF8E4_3F00_0000_0001);
        let data: Vec<u8> = (0..rows * cols)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                // Keep exponent small (0x20..0x37 -> well-behaved FP8 magnitudes).
                let sign = ((st >> 8) as u8) & 0x80;
                let exp = 0x20u8 | (((st >> 3) as u8) & 0x17);
                let man = (st as u8) & 0x07;
                sign | exp | man
            })
            .collect();
        let sr = rows.div_ceil(block_r.max(1));
        let sc = cols.div_ceil(block_c.max(1));
        Self {
            rows,
            cols,
            block_r,
            block_c,
            data,
            scale_inv: vec![0.05; sr * sc],
        }
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        gemm_fp8_block128_cpu(
            x,
            &self.data,
            &self.scale_inv,
            1,
            self.rows,
            self.cols,
            self.block_r,
            self.block_c,
        )
        .unwrap_or_else(|_| vec![0.0; self.rows])
    }
}

#[derive(Debug, Clone)]
pub struct Drama3DeltaNetState {
    pub ssm: Vec<f32>,
    pub conv: Vec<f32>,
}

#[derive(Debug, Clone)]
struct Fp8Expert {
    gate: Fp8BlockMatrix,
    up: Fp8BlockMatrix,
    down: Fp8BlockMatrix,
}

#[derive(Debug, Clone)]
struct DenseExpert {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

#[derive(Debug, Clone)]
struct Drama3Layer {
    is_full_attn: bool,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    // Gated DeltaNet
    dn_qkv: Vec<f32>,
    dn_z: Vec<f32>,
    dn_a: Vec<f32>,
    dn_b: Vec<f32>,
    dn_out: Vec<f32>,
    dn_conv_w: Vec<f32>,
    dn_a_log: Vec<f32>,
    dn_dt_bias: Vec<f32>,
    dn_norm: Vec<f32>,
    // Full GQA with output gate & QK norm
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    // FP8 MoE + gated shared expert
    router: Vec<f32>,
    experts: Vec<Fp8Expert>,
    shared: DenseExpert,
    shared_gate: Vec<f32>,
}

/// Pure-Rust `fishaudio/drama-3` hybrid text+semantic backbone.
#[derive(Debug, Clone)]
pub struct Drama3TextBackbone {
    pub config: Drama3Config,
    pub embed_tokens: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    layers: Vec<Drama3Layer>,
}

impl Drama3TextBackbone {
    pub fn new_synthetic(config: Drama3Config, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xD3A4_A300_35B0_03B0);
        let mut rng_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (((st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let h = config.hidden_size;
        let vh = config.linear_value_heads;
        let lhd = config.linear_head_dim;
        let v_dim = vh * lhd;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let q_dim = config.num_heads * config.head_dim;
        let [br, bc] = config.fp8_block_size;
        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let is_full = (l + 1).is_multiple_of(config.full_attn_interval.max(1));
            let experts = (0..config.num_experts)
                .map(|e| Fp8Expert {
                    gate: Fp8BlockMatrix::synthetic(
                        config.moe_intermediate_size,
                        h,
                        br,
                        bc,
                        seed + (l as u64) * 97 + (e as u64) * 13,
                    ),
                    up: Fp8BlockMatrix::synthetic(
                        config.moe_intermediate_size,
                        h,
                        br,
                        bc,
                        seed + (l as u64) * 97 + (e as u64) * 13 + 1,
                    ),
                    down: Fp8BlockMatrix::synthetic(
                        h,
                        config.moe_intermediate_size,
                        br,
                        bc,
                        seed + (l as u64) * 97 + (e as u64) * 13 + 2,
                    ),
                })
                .collect();
            layers.push(Drama3Layer {
                is_full_attn: is_full,
                in_norm: vec![0.0; h], // zero-centered gamma => effective scale 1.0
                post_norm: vec![0.0; h],
                dn_qkv: rng_vec(3 * v_dim * h, 0.08),
                dn_z: rng_vec(v_dim * h, 0.08),
                dn_a: rng_vec(vh * h, 0.08),
                dn_b: rng_vec(vh * h, 0.08),
                dn_out: rng_vec(h * v_dim, 0.08),
                dn_conv_w: rng_vec(3 * v_dim * config.linear_conv_kernel, 0.1),
                dn_a_log: vec![-1.0; vh],
                dn_dt_bias: vec![0.0; vh],
                dn_norm: vec![0.0; lhd],
                q_proj: rng_vec(q_dim * h, 0.08),
                k_proj: rng_vec(kv_dim * h, 0.08),
                v_proj: rng_vec(kv_dim * h, 0.08),
                o_proj: rng_vec(h * q_dim, 0.08),
                q_norm: vec![0.0; config.head_dim],
                k_norm: vec![0.0; config.head_dim],
                router: rng_vec(config.num_experts * h, 0.08),
                experts,
                shared: DenseExpert {
                    gate: rng_vec(config.shared_intermediate_size * h, 0.08),
                    up: rng_vec(config.shared_intermediate_size * h, 0.08),
                    down: rng_vec(h * config.shared_intermediate_size, 0.08),
                },
                shared_gate: rng_vec(h, 0.08),
            });
        }
        Self {
            embed_tokens: rng_vec(config.vocab_size * h, 0.1),
            final_norm: vec![0.0; h],
            lm_head: rng_vec(config.vocab_size * h, 0.08),
            config,
            layers,
        }
    }

    pub fn new_states(&self) -> Vec<Drama3DeltaNetState> {
        let vh = self.config.linear_value_heads;
        let lhd = self.config.linear_head_dim;
        let v_dim = vh * lhd;
        let hist = self.config.linear_conv_kernel.saturating_sub(1);
        self.layers
            .iter()
            .map(|_| Drama3DeltaNetState {
                ssm: vec![0.0; vh * lhd * lhd],
                conv: vec![0.0; hist * 3 * v_dim],
            })
            .collect()
    }

    /// Run one autoregressive step returning `(hidden_state, logits)`.
    pub fn forward_step(
        &self,
        token_id: u32,
        dn_states: &mut [Drama3DeltaNetState],
        kv_cache: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)],
    ) -> (Vec<f32>, Vec<f32>) {
        let h = self.config.hidden_size;
        let tid = (token_id as usize).min(self.config.vocab_size - 1);
        let mut x = self.embed_tokens[tid * h..(tid + 1) * h].to_vec();
        let eps = self.config.rms_norm_eps;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let xn = zero_centered_rms_norm(&x, &layer.in_norm, eps);
            let attn_out = if layer.is_full_attn {
                let q_raw = matvec_f32(
                    &layer.q_proj,
                    &xn,
                    self.config.num_heads * self.config.head_dim,
                    h,
                );
                let k_raw = matvec_f32(
                    &layer.k_proj,
                    &xn,
                    self.config.num_kv_heads * self.config.head_dim,
                    h,
                );
                let v = matvec_f32(
                    &layer.v_proj,
                    &xn,
                    self.config.num_kv_heads * self.config.head_dim,
                    h,
                );
                let hd = self.config.head_dim;
                let mut q = vec![0.0f32; q_raw.len()];
                for hi in 0..self.config.num_heads {
                    let n =
                        zero_centered_rms_norm(&q_raw[hi * hd..(hi + 1) * hd], &layer.q_norm, eps);
                    q[hi * hd..(hi + 1) * hd].copy_from_slice(&n);
                }
                let mut k = vec![0.0f32; k_raw.len()];
                for hi in 0..self.config.num_kv_heads {
                    let n =
                        zero_centered_rms_norm(&k_raw[hi * hd..(hi + 1) * hd], &layer.k_norm, eps);
                    k[hi * hd..(hi + 1) * hd].copy_from_slice(&n);
                }
                kv_cache[l_idx].0.push(k);
                kv_cache[l_idx].1.push(v);
                let tlen = kv_cache[l_idx].0.len();
                let group = (self.config.num_heads / self.config.num_kv_heads).max(1);
                let scale = (hd as f32).sqrt().recip();
                let mut ao = vec![0.0f32; self.config.num_heads * hd];
                let mut scores = vec![0.0f32; tlen];
                for hi in 0..self.config.num_heads {
                    let kvh = hi / group;
                    let qr = &q[hi * hd..(hi + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..tlen {
                        let kr = &kv_cache[l_idx].0[t][kvh * hd..(kvh + 1) * hd];
                        let s = qr.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut den = 0.0f32;
                    for s in &mut scores {
                        let e = (*s - max_s).exp();
                        *s = e;
                        den += e;
                    }
                    let inv = den.recip();
                    let dst = &mut ao[hi * hd..(hi + 1) * hd];
                    for (t, &p) in scores.iter().enumerate() {
                        let w = p * inv;
                        let vr = &kv_cache[l_idx].1[t][kvh * hd..(kvh + 1) * hd];
                        for c in 0..hd {
                            dst[c] += w * vr[c];
                        }
                    }
                }
                matvec_f32(&layer.o_proj, &ao, h, ao.len())
            } else {
                let vh = self.config.linear_value_heads;
                let lhd = self.config.linear_head_dim;
                let v_dim = vh * lhd;
                let ck = self.config.linear_conv_kernel;
                let hist = ck.saturating_sub(1);
                let qkv_raw = matvec_f32(&layer.dn_qkv, &xn, 3 * v_dim, h);
                let z = matvec_f32(&layer.dn_z, &xn, v_dim, h);
                let a = matvec_f32(&layer.dn_a, &xn, vh, h);
                let b = matvec_f32(&layer.dn_b, &xn, vh, h);
                let st = &mut dn_states[l_idx];
                let mut conv_out = vec![0.0f32; 3 * v_dim];
                for c in 0..3 * v_dim {
                    let mut acc = qkv_raw[c] * layer.dn_conv_w[c * ck + ck - 1];
                    for k in 0..hist {
                        acc += st.conv[k * 3 * v_dim + c] * layer.dn_conv_w[c * ck + k];
                    }
                    conv_out[c] = silu(acc);
                }
                if hist > 1 {
                    st.conv.copy_within(3 * v_dim.., 0);
                }
                if hist > 0 {
                    st.conv[(hist - 1) * 3 * v_dim..].copy_from_slice(&qkv_raw);
                }
                let q = &conv_out[..v_dim];
                let k = &conv_out[v_dim..2 * v_dim];
                let v = &conv_out[2 * v_dim..];
                let mut o = vec![0.0f32; v_dim];
                let scale = (lhd as f32).sqrt().recip();
                for hi in 0..vh {
                    let decay = (-layer.dn_a_log[hi].exp()
                        * softplus(a[hi] + layer.dn_dt_bias[hi]))
                    .clamp(-10.0, 0.0)
                    .exp();
                    let beta = 1.0 / (1.0 + (-b[hi]).exp());
                    let sm = &mut st.ssm[hi * lhd * lhd..(hi + 1) * lhd * lhd];
                    for s in sm.iter_mut() {
                        *s *= decay;
                    }
                    let kh = &k[hi * lhd..(hi + 1) * lhd];
                    let vh_s = &v[hi * lhd..(hi + 1) * lhd];
                    let qh = &q[hi * lhd..(hi + 1) * lhd];
                    for dv in 0..lhd {
                        let mut pred = 0.0f32;
                        for dk in 0..lhd {
                            pred += sm[dk * lhd + dv] * kh[dk];
                        }
                        let err = vh_s[dv] - pred;
                        for dk in 0..lhd {
                            sm[dk * lhd + dv] += beta * kh[dk] * err;
                        }
                    }
                    let mut oh = vec![0.0f32; lhd];
                    for dv in 0..lhd {
                        let mut acc = 0.0f32;
                        for dk in 0..lhd {
                            acc += sm[dk * lhd + dv] * qh[dk];
                        }
                        oh[dv] = acc * scale;
                    }
                    let on = zero_centered_rms_norm(&oh, &layer.dn_norm, eps);
                    for dv in 0..lhd {
                        o[hi * lhd + dv] = on[dv] * silu(z[hi * lhd + dv]);
                    }
                }
                matvec_f32(&layer.dn_out, &o, h, v_dim)
            };
            for (a, b) in x.iter_mut().zip(attn_out.iter()) {
                *a += *b;
            }

            // FP8 blockwise MoE (top-k active experts) + sigmoid-gated shared expert
            let fn_in = zero_centered_rms_norm(&x, &layer.post_norm, eps);
            let r_logits = matvec_f32(&layer.router, &fn_in, self.config.num_experts, h);
            let max_r = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = r_logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i, (l - max_r).exp()))
                .collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let k_tok = self.config.num_experts_per_tok.min(layer.experts.len());
            let w_sum: f32 = probs.iter().take(k_tok).map(|p| p.1).sum::<f32>().max(1e-6);
            let mut ffn = vec![0.0f32; h];
            for &(ei, sc) in probs.iter().take(k_tok) {
                let w = sc / w_sum;
                let ex = &layer.experts[ei];
                let g = ex.gate.matvec(&fn_in);
                let u = ex.up.matvec(&fn_in);
                let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
                let eo = ex.down.matvec(&act);
                for (a, b) in ffn.iter_mut().zip(eo.iter()) {
                    *a += w * *b;
                }
            }
            let sh_gate_dot: f32 = layer
                .shared_gate
                .iter()
                .zip(fn_in.iter())
                .map(|(a, b)| a * b)
                .sum();
            let sh_gate = 1.0 / (1.0 + (-sh_gate_dot).exp());
            let sg = matvec_f32(
                &layer.shared.gate,
                &fn_in,
                self.config.shared_intermediate_size,
                h,
            );
            let su = matvec_f32(
                &layer.shared.up,
                &fn_in,
                self.config.shared_intermediate_size,
                h,
            );
            let sact: Vec<f32> = sg
                .iter()
                .zip(su.iter())
                .map(|(&a, &b)| silu(a) * b)
                .collect();
            let so = matvec_f32(
                &layer.shared.down,
                &sact,
                h,
                self.config.shared_intermediate_size,
            );
            for (a, b) in ffn.iter_mut().zip(so.iter()) {
                *a += sh_gate * *b;
            }
            for (a, b) in x.iter_mut().zip(ffn.iter()) {
                *a += *b;
            }
        }
        let h_final = zero_centered_rms_norm(&x, &self.final_norm, eps);
        let logits = matvec_f32(&self.lm_head, &h_final, self.config.vocab_size, h);
        (h_final, logits)
    }
}
