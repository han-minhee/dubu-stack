use super::GroovaMusicConfig;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rms_norm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = (ms + eps).sqrt().recip();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = bias.map_or(0.0, |b| b[r]);
        for c in 0..cols {
            acc += wr[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

/// Finite Scalar Quantization (FSQ) projection matching GroovaMusic `ScalarQuantizationLayer`.
pub fn scalar_quantize_fsq(x: &[f32], scale: f32) -> Vec<f32> {
    let sc = scale.max(1.0);
    x.iter()
        .map(|&v| {
            let t = v.tanh();
            (t * sc).round() / sc
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct GroovaProducerLayer {
    pub hidden: usize,
    pub inter: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub in_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub q_bias: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub v_bias: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl GroovaProducerLayer {
    pub fn forward_step(
        &self,
        x: &[f32],
        k_cache: &mut Vec<Vec<f32>>,
        v_cache: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let h = self.hidden;
        let hd = h / self.n_heads;
        let kv_dim = self.n_kv_heads * hd;
        let xn = rms_norm_vec(x, &self.in_norm, 1e-6);
        let q = matvec(&self.q_proj, &xn, h, h, Some(&self.q_bias));
        let k = matvec(&self.k_proj, &xn, kv_dim, h, Some(&self.k_bias));
        let v = matvec(&self.v_proj, &xn, kv_dim, h, Some(&self.v_bias));
        k_cache.push(k);
        v_cache.push(v);

        let t_len = k_cache.len();
        let scale = (hd as f32).sqrt().recip();
        let group = (self.n_heads / self.n_kv_heads).max(1);
        let mut attn = vec![0.0f32; h];
        let mut scores = vec![0.0f32; t_len];
        for hd_i in 0..self.n_heads {
            let kvh = hd_i / group;
            let qr = &q[hd_i * hd..(hd_i + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..t_len {
                let kr = &k_cache[t][kvh * hd..(kvh + 1) * hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qr[d] * kr[d];
                }
                let s = dot * scale;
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
            let dst = &mut attn[hd_i * hd..(hd_i + 1) * hd];
            for (t, &p) in scores.iter().enumerate() {
                let w = p * inv;
                let vr = &v_cache[t][kvh * hd..(kvh + 1) * hd];
                for d in 0..hd {
                    dst[d] += w * vr[d];
                }
            }
        }
        let ao = matvec(&self.o_proj, &attn, h, h, None);
        let cur: Vec<f32> = x.iter().zip(ao.iter()).map(|(a, b)| a + b).collect();
        let fn_in = rms_norm_vec(&cur, &self.post_norm, 1e-6);
        let g = matvec(&self.gate_proj, &fn_in, self.inter, h, None);
        let u = matvec(&self.up_proj, &fn_in, self.inter, h, None);
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
        let ffn = matvec(&self.down_proj, &act, h, self.inter, None);
        cur.iter().zip(ffn.iter()).map(|(a, b)| a + b).collect()
    }
}

/// Producer AR model (`base_lm` + optional `abc_head` + `residual_lm` + `stop_head`).
#[derive(Debug, Clone)]
pub struct GroovaMusicProducer {
    pub config: GroovaMusicConfig,
    pub embed_tokens: Vec<f32>,
    pub abc_head: Vec<f32>,
    pub enc_to_lm_w: Vec<f32>,
    pub enc_to_lm_b: Vec<f32>,
    pub fusion_w: Vec<f32>,
    pub fusion_b: Vec<f32>,
    pub lm_to_dit_w: Vec<f32>,
    pub res_to_dit_w: Vec<f32>,
    pub stop_proj_w: Vec<f32>,
    pub stop_head_w: Vec<f32>,
    pub base_layers: Vec<GroovaProducerLayer>,
    pub residual_layers: Vec<GroovaProducerLayer>,
}

impl GroovaMusicProducer {
    pub fn new_synthetic(config: GroovaMusicConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x1357_9BDF_2468_ACE0);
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
        let h = config.lm_hidden_size;
        let inter = config.lm_intermediate_size;
        let hd = h / config.lm_num_heads;
        let kv_d = config.lm_num_kv_heads * hd;
        let mk_layer = |g: &mut dyn FnMut(usize, f32) -> Vec<f32>| GroovaProducerLayer {
            hidden: h,
            inter,
            n_heads: config.lm_num_heads,
            n_kv_heads: config.lm_num_kv_heads,
            in_norm: vec![1.0; h],
            q_proj: g(h * h, 0.08),
            q_bias: g(h, 0.01),
            k_proj: g(kv_d * h, 0.08),
            k_bias: g(kv_d, 0.01),
            v_proj: g(kv_d * h, 0.08),
            v_bias: g(kv_d, 0.01),
            o_proj: g(h * h, 0.08),
            post_norm: vec![1.0; h],
            gate_proj: g(inter * h, 0.08),
            up_proj: g(inter * h, 0.08),
            down_proj: g(h * inter, 0.08),
        };
        Self {
            embed_tokens: rng_vec(config.lm_vocab_size * h, 0.1),
            abc_head: rng_vec(config.lm_vocab_size * h, 0.08),
            enc_to_lm_w: rng_vec(h * config.feat_dim, 0.08),
            enc_to_lm_b: g_zero(h),
            fusion_w: rng_vec(h * 2 * h, 0.08),
            fusion_b: g_zero(h),
            lm_to_dit_w: rng_vec(config.dit_hidden_dim * h, 0.08),
            res_to_dit_w: rng_vec(config.dit_hidden_dim * h, 0.08),
            stop_proj_w: rng_vec(h * h, 0.08),
            stop_head_w: rng_vec(2 * h, 0.08),
            base_layers: (0..config.lm_num_layers)
                .map(|_| mk_layer(&mut rng_vec))
                .collect(),
            residual_layers: (0..config.residual_lm_num_layers)
                .map(|_| mk_layer(&mut rng_vec))
                .collect(),
            config,
        }
    }

    /// Run one autoregressive text token step through `base_lm` and return `(hidden, abc_logits)`.
    pub fn step_text_token(
        &self,
        token_id: u32,
        kv_cache: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)],
    ) -> (Vec<f32>, Vec<f32>) {
        let h = self.config.lm_hidden_size;
        let tid = (token_id as usize).min(self.config.lm_vocab_size - 1);
        let mut x = self.embed_tokens[tid * h..(tid + 1) * h].to_vec();
        for (layer, (kc, vc)) in self.base_layers.iter().zip(kv_cache.iter_mut()) {
            x = layer.forward_step(&x, kc, vc);
        }
        let logits = matvec(&self.abc_head, &x, self.config.lm_vocab_size, h, None);
        (x, logits)
    }

    /// Fuse `base_lm` hidden state + acoustic patch through `residual_lm` and return
    /// `(dit_cond, stop_prob)`.
    pub fn step_acoustic_cond(
        &self,
        lm_hidden: &[f32],
        acoustic_feat: &[f32],
        res_kv: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)],
    ) -> (Vec<f32>, f32) {
        let h = self.config.lm_hidden_size;
        let enc = matvec(
            &self.enc_to_lm_w,
            acoustic_feat,
            h,
            self.config.feat_dim,
            Some(&self.enc_to_lm_b),
        );
        let q_enc = scalar_quantize_fsq(&enc, 8.0);
        let mut concat = Vec::with_capacity(2 * h);
        concat.extend_from_slice(lm_hidden);
        concat.extend_from_slice(&q_enc);
        let mut res_h = matvec(&self.fusion_w, &concat, h, 2 * h, Some(&self.fusion_b));
        for (layer, (kc, vc)) in self.residual_layers.iter().zip(res_kv.iter_mut()) {
            res_h = layer.forward_step(&res_h, kc, vc);
        }
        let dit_b = matvec(
            &self.lm_to_dit_w,
            lm_hidden,
            self.config.dit_hidden_dim,
            h,
            None,
        );
        let dit_r = matvec(
            &self.res_to_dit_w,
            &res_h,
            self.config.dit_hidden_dim,
            h,
            None,
        );
        let dit_cond: Vec<f32> = dit_b.iter().zip(dit_r.iter()).map(|(a, b)| a + b).collect();

        let sp: Vec<f32> = matvec(&self.stop_proj_w, lm_hidden, h, h, None)
            .into_iter()
            .map(silu)
            .collect();
        let stop_logits = matvec(&self.stop_head_w, &sp, 2, h, None);
        let d = (stop_logits[1] - stop_logits[0]).clamp(-20.0, 20.0);
        let stop_prob = 1.0 / (1.0 + (-d).exp());
        (dit_cond, stop_prob)
    }
}

fn g_zero(n: usize) -> Vec<f32> {
    vec![0.0; n]
}
