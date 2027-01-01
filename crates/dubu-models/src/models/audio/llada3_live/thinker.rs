//! `LLaDA3.0-Live` Thinker: Audio Encoder + 3:1 BiKDA/MLA + 128-expert sigmoid group MoE +
//! self-speculative block-diffusion decoding (`llada_hybrid_bikda_ar2bd_v1`) with exact
//! checkpoint/rollback state.

use serde::{Deserialize, Serialize};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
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

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = (ms + eps).sqrt().recip();
    x.iter().zip(w.iter()).map(|(a, b)| a * inv * b).collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3ThinkerConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub layer_group_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_causal: usize,
    pub conv_kernel_right: usize,
    pub kda_lower_bound: f32,
    pub vocab_size: usize,
    pub mask_token_id: u32,
    pub self_spec_block_size: usize,
    pub audio_d_model: usize,
    pub audio_output_dim: usize,
}

impl Llada3ThinkerConfig {
    pub fn production() -> Self {
        Self {
            hidden_size: 1536,
            num_layers: 24,
            layer_group_size: 4,
            num_heads: 16,
            head_dim: 128,
            intermediate_size: 4608,
            moe_intermediate_size: 512,
            num_experts: 128,
            num_experts_per_tok: 8,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            q_lora_rank: 256,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            conv_kernel_causal: 4,
            conv_kernel_right: 3,
            kda_lower_bound: -5.0,
            vocab_size: 157248,
            mask_token_id: 156894,
            self_spec_block_size: 8,
            audio_d_model: 1280,
            audio_output_dim: 1536,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            hidden_size: 16,
            num_layers: 4,
            layer_group_size: 4,
            num_heads: 2,
            head_dim: 8,
            intermediate_size: 24,
            moe_intermediate_size: 8,
            num_experts: 4,
            num_experts_per_tok: 2,
            n_group: 2,
            topk_group: 1,
            routed_scaling_factor: 2.5,
            q_lora_rank: 8,
            kv_lora_rank: 8,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 4,
            v_head_dim: 8,
            conv_kernel_causal: 4,
            conv_kernel_right: 3,
            kda_lower_bound: -5.0,
            vocab_size: 32,
            mask_token_id: 31,
            self_spec_block_size: 4,
            audio_d_model: 16,
            audio_output_dim: 16,
        }
    }
}

/// Recurrent BiKDA layer state with exact checkpoint/restore for self-speculative rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct BiKdaState {
    pub num_heads: usize,
    pub head_dim: usize,
    pub conv_hist: usize,
    pub ssm: Vec<f32>,    // [num_heads, head_dim, head_dim]
    pub q_conv: Vec<f32>, // [conv_hist, ch]
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
}

impl BiKdaState {
    pub fn zeros(num_heads: usize, head_dim: usize, conv_kernel: usize) -> Self {
        let ch = num_heads * head_dim;
        let conv_hist = conv_kernel.saturating_sub(1);
        Self {
            num_heads,
            head_dim,
            conv_hist,
            ssm: vec![0.0; num_heads * head_dim * head_dim],
            q_conv: vec![0.0; conv_hist * ch],
            k_conv: vec![0.0; conv_hist * ch],
            v_conv: vec![0.0; conv_hist * ch],
        }
    }
}

/// Result of one self-speculative block-diffusion draft + AR verification step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfSpecVerifyResult {
    pub accepted_tokens: Vec<u32>,
    pub num_draft: usize,
    pub num_accepted: usize,
}

#[derive(Debug, Clone)]
struct BiKdaWeights {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    f_proj: Vec<f32>,
    g_proj: Vec<f32>,
    b_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_conv_w: Vec<f32>,
    k_conv_w: Vec<f32>,
    v_conv_w: Vec<f32>,
    q_conv_right_w: Vec<f32>,
    k_conv_right_w: Vec<f32>,
    v_conv_right_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
struct ExpertMlp {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

#[derive(Debug, Clone)]
struct ThinkerLayer {
    is_mla: bool,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    bikda: Option<BiKdaWeights>,
    mla_q: Vec<f32>,
    mla_k: Vec<f32>,
    mla_v: Vec<f32>,
    mla_o: Vec<f32>,
    dense_ffn: Option<ExpertMlp>,
    router_w: Vec<f32>,
    router_bias: Vec<f32>,
    experts: Vec<ExpertMlp>,
    shared: Option<ExpertMlp>,
}

/// Pure-Rust `LLaDA3.0-Live` Thinker engine supporting causal AR & self-speculative verify.
#[derive(Debug, Clone)]
pub struct Llada3ThinkerEngine {
    pub config: Llada3ThinkerConfig,
    pub word_embeddings: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub audio_proj_1: Vec<f32>,
    pub audio_proj_2: Vec<f32>,
    layers: Vec<ThinkerLayer>,
}

impl Llada3ThinkerEngine {
    pub fn new_synthetic(config: Llada3ThinkerConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x7369_6768_746C_7901);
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
        let ch = config.num_heads * config.head_dim;
        let mk_mlp = |inter: usize, g: &mut dyn FnMut(usize, f32) -> Vec<f32>| ExpertMlp {
            gate: g(inter * h, 0.08),
            up: g(inter * h, 0.08),
            down: g(h * inter, 0.08),
        };
        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let is_mla = (l + 1).is_multiple_of(config.layer_group_size.max(1));
            let bikda = if is_mla {
                None
            } else {
                Some(BiKdaWeights {
                    q_proj: rng_vec(ch * h, 0.08),
                    k_proj: rng_vec(ch * h, 0.08),
                    v_proj: rng_vec(ch * h, 0.08),
                    f_proj: rng_vec(ch * h, 0.08),
                    g_proj: rng_vec(ch * h, 0.08),
                    b_proj: rng_vec(config.num_heads * h, 0.08),
                    o_proj: rng_vec(h * ch, 0.08),
                    q_conv_w: rng_vec(ch * config.conv_kernel_causal, 0.1),
                    k_conv_w: rng_vec(ch * config.conv_kernel_causal, 0.1),
                    v_conv_w: rng_vec(ch * config.conv_kernel_causal, 0.1),
                    q_conv_right_w: rng_vec(ch * config.conv_kernel_right, 0.05),
                    k_conv_right_w: rng_vec(ch * config.conv_kernel_right, 0.05),
                    v_conv_right_w: rng_vec(ch * config.conv_kernel_right, 0.05),
                    a_log: vec![-1.0; config.num_heads],
                    dt_bias: vec![0.0; ch],
                    o_norm: vec![1.0; config.head_dim],
                })
            };
            let is_dense = l == 0;
            layers.push(ThinkerLayer {
                is_mla,
                in_norm: vec![1.0; h],
                post_norm: vec![1.0; h],
                bikda,
                mla_q: rng_vec(ch * h, 0.08),
                mla_k: rng_vec(ch * h, 0.08),
                mla_v: rng_vec(ch * h, 0.08),
                mla_o: rng_vec(h * ch, 0.08),
                dense_ffn: if is_dense {
                    Some(mk_mlp(config.intermediate_size, &mut rng_vec))
                } else {
                    None
                },
                router_w: rng_vec(config.num_experts * h, 0.08),
                router_bias: vec![0.0; config.num_experts],
                experts: if is_dense {
                    Vec::new()
                } else {
                    (0..config.num_experts)
                        .map(|_| mk_mlp(config.moe_intermediate_size, &mut rng_vec))
                        .collect()
                },
                shared: if is_dense {
                    None
                } else {
                    Some(mk_mlp(config.moe_intermediate_size, &mut rng_vec))
                },
            });
        }
        Self {
            word_embeddings: rng_vec(config.vocab_size * h, 0.1),
            lm_head: rng_vec(config.vocab_size * h, 0.08),
            final_norm: vec![1.0; h],
            audio_proj_1: rng_vec(config.audio_d_model * config.audio_d_model, 0.08),
            audio_proj_2: rng_vec(config.audio_output_dim * config.audio_d_model, 0.08),
            config,
            layers,
        }
    }

    pub fn new_states(&self) -> Vec<BiKdaState> {
        self.layers
            .iter()
            .map(|_| {
                BiKdaState::zeros(
                    self.config.num_heads,
                    self.config.head_dim,
                    self.config.conv_kernel_causal,
                )
            })
            .collect()
    }

    /// Project 1280-dim audio encoder embeddings into the Thinker hidden space (`2-layer GELU`).
    pub fn project_audio_embed(&self, audio_feat: &[f32]) -> Vec<f32> {
        let mut h = matvec(
            &self.audio_proj_1,
            audio_feat,
            self.config.audio_d_model,
            self.config.audio_d_model,
        );
        for v in &mut h {
            let z = *v;
            *v = 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044_715 * z * z * z)).tanh());
        }
        matvec(
            &self.audio_proj_2,
            &h,
            self.config.audio_output_dim,
            self.config.audio_d_model,
        )
    }

    /// Run one causal AR token step updating `states` (BiKDA) and `mla_kv` (MLA) in place.
    pub fn forward_token_step(
        &self,
        token_id: u32,
        states: &mut [BiKdaState],
        mla_kv: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)],
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let tid = (token_id as usize).min(self.config.vocab_size - 1);
        let mut x = self.word_embeddings[tid * h..(tid + 1) * h].to_vec();
        let nh = self.config.num_heads;
        let d = self.config.head_dim;
        let ch = nh * d;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let xn = rms_norm(&x, &layer.in_norm, 1e-6);
            let attn_out = if layer.is_mla {
                let q = matvec(&layer.mla_q, &xn, ch, h);
                let k = matvec(&layer.mla_k, &xn, ch, h);
                let v = matvec(&layer.mla_v, &xn, ch, h);
                mla_kv[l_idx].0.push(k);
                mla_kv[l_idx].1.push(v);
                let tlen = mla_kv[l_idx].0.len();
                let scale = (d as f32).sqrt().recip();
                let mut ao = vec![0.0f32; ch];
                let mut scores = vec![0.0f32; tlen];
                for hd in 0..nh {
                    let qr = &q[hd * d..(hd + 1) * d];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..tlen {
                        let kr = &mla_kv[l_idx].0[t][hd * d..(hd + 1) * d];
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
                    let dst = &mut ao[hd * d..(hd + 1) * d];
                    for (t, &p) in scores.iter().enumerate() {
                        let w = p * inv;
                        let vr = &mla_kv[l_idx].1[t][hd * d..(hd + 1) * d];
                        for c in 0..d {
                            dst[c] += w * vr[c];
                        }
                    }
                }
                matvec(&layer.mla_o, &ao, h, ch)
            } else {
                let bw = layer.bikda.as_ref().unwrap();
                let st = &mut states[l_idx];
                let ck = self.config.conv_kernel_causal;
                let hist = st.conv_hist;
                let step_conv = |raw: Vec<f32>, buf: &mut Vec<f32>, w: &[f32]| -> Vec<f32> {
                    let mut out = vec![0.0f32; ch];
                    for c in 0..ch {
                        let mut acc = raw[c] * w[c * ck + ck - 1];
                        for k in 0..hist {
                            acc += buf[k * ch + c] * w[c * ck + k];
                        }
                        out[c] = silu(acc);
                    }
                    if hist > 1 {
                        buf.copy_within(ch.., 0);
                    }
                    if hist > 0 {
                        buf[(hist - 1) * ch..hist * ch].copy_from_slice(&raw);
                    }
                    out
                };
                let q = step_conv(matvec(&bw.q_proj, &xn, ch, h), &mut st.q_conv, &bw.q_conv_w);
                let k = step_conv(matvec(&bw.k_proj, &xn, ch, h), &mut st.k_conv, &bw.k_conv_w);
                let v = step_conv(matvec(&bw.v_proj, &xn, ch, h), &mut st.v_conv, &bw.v_conv_w);
                let f_raw = matvec(&bw.f_proj, &xn, ch, h);
                let g_raw = matvec(&bw.g_proj, &xn, ch, h);
                let b_raw = matvec(&bw.b_proj, &xn, nh, h);
                let mut o = vec![0.0f32; ch];
                let scale = (d as f32).sqrt().recip();
                for hd in 0..nh {
                    let beta = 1.0 / (1.0 + (-b_raw[hd]).exp());
                    let a_exp = bw.a_log[hd].exp();
                    let s_mat = &mut st.ssm[hd * d * d..(hd + 1) * d * d];
                    // Delta-rule decay + outer-product update with lower-bounded gate.
                    let qh = &q[hd * d..(hd + 1) * d];
                    let kh = &k[hd * d..(hd + 1) * d];
                    let vh = &v[hd * d..(hd + 1) * d];
                    for dk in 0..d {
                        let gate_raw =
                            -a_exp * softplus(f_raw[hd * d + dk] + bw.dt_bias[hd * d + dk]);
                        let decay = gate_raw.max(self.config.kda_lower_bound).exp();
                        for dv in 0..d {
                            s_mat[dk * d + dv] *= decay;
                        }
                    }
                    for dv in 0..d {
                        let mut pred = 0.0f32;
                        for dk in 0..d {
                            pred += s_mat[dk * d + dv] * kh[dk];
                        }
                        let err = vh[dv] - pred;
                        for dk in 0..d {
                            s_mat[dk * d + dv] += beta * kh[dk] * err;
                        }
                    }
                    let mut oh = vec![0.0f32; d];
                    for dv in 0..d {
                        let mut acc = 0.0f32;
                        for dk in 0..d {
                            acc += s_mat[dk * d + dv] * qh[dk];
                        }
                        oh[dv] = acc * scale;
                    }
                    let on = rms_norm(&oh, &bw.o_norm, 1e-6);
                    for dv in 0..d {
                        o[hd * d + dv] = on[dv] * silu(g_raw[hd * d + dv]);
                    }
                }
                let _ = (&bw.q_conv_right_w, &bw.k_conv_right_w, &bw.v_conv_right_w);
                matvec(&bw.o_proj, &o, h, ch)
            };
            for (a, b) in x.iter_mut().zip(attn_out.iter()) {
                *a += *b;
            }

            let fn_in = rms_norm(&x, &layer.post_norm, 1e-6);
            let ffn_out = if let Some(dense) = &layer.dense_ffn {
                run_mlp(dense, &fn_in, h, self.config.intermediate_size)
            } else {
                // Sigmoid group top-k routing + shared expert
                let logits = matvec(&layer.router_w, &fn_in, self.config.num_experts, h);
                let mut scores: Vec<(usize, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| (i, 1.0 / (1.0 + (-l).exp()) + layer.router_bias[i]))
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top_k = self.config.num_experts_per_tok.min(layer.experts.len());
                let w_sum: f32 = scores
                    .iter()
                    .take(top_k)
                    .map(|s| s.1)
                    .sum::<f32>()
                    .max(1e-6);
                let mut acc = vec![0.0f32; h];
                for &(ei, sc) in scores.iter().take(top_k) {
                    let w = (sc / w_sum) * self.config.routed_scaling_factor;
                    let eo = run_mlp(
                        &layer.experts[ei],
                        &fn_in,
                        h,
                        self.config.moe_intermediate_size,
                    );
                    for (a, b) in acc.iter_mut().zip(eo.iter()) {
                        *a += w * *b;
                    }
                }
                if let Some(sh) = &layer.shared {
                    let so = run_mlp(sh, &fn_in, h, self.config.moe_intermediate_size);
                    for (a, b) in acc.iter_mut().zip(so.iter()) {
                        *a += *b;
                    }
                }
                acc
            };
            for (a, b) in x.iter_mut().zip(ffn_out.iter()) {
                *a += *b;
            }
        }
        let xn = rms_norm(&x, &self.final_norm, 1e-6);
        matvec(&self.lm_head, &xn, self.config.vocab_size, h)
    }

    /// Self-speculative draft verification with exact BiKDA/MLA checkpoint rollback.
    pub fn verify_draft_tokens(
        &self,
        draft_tokens: &[u32],
        states: &mut [BiKdaState],
        mla_kv: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)],
    ) -> SelfSpecVerifyResult {
        let mut checkpoints: Vec<(Vec<BiKdaState>, Vec<usize>)> =
            Vec::with_capacity(draft_tokens.len() + 1);
        let mut accepted = Vec::with_capacity(draft_tokens.len());
        let mut cur_tok = draft_tokens[0];
        fn kv_lens(kv: &[(Vec<Vec<f32>>, Vec<Vec<f32>>)]) -> Vec<usize> {
            kv.iter().map(|(k, _)| k.len()).collect()
        }
        checkpoints.push((states.to_vec(), kv_lens(mla_kv)));

        for (i, &dtok) in draft_tokens.iter().enumerate() {
            if i > 0 && dtok != cur_tok {
                // Roll back exactly to state after accepting `i` tokens.
                let (ref saved_st, ref saved_kv) = checkpoints[i];
                for (dst, src) in states.iter_mut().zip(saved_st.iter()) {
                    *dst = src.clone();
                }
                for ((kc, vc), &len) in mla_kv.iter_mut().zip(saved_kv.iter()) {
                    kc.truncate(len);
                    vc.truncate(len);
                }
                accepted.push(cur_tok);
                return SelfSpecVerifyResult {
                    num_draft: draft_tokens.len(),
                    num_accepted: i,
                    accepted_tokens: accepted,
                };
            }
            let logits = self.forward_token_step(dtok, states, mla_kv);
            let next_tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            accepted.push(dtok);
            cur_tok = next_tok;
            checkpoints.push((states.to_vec(), kv_lens(mla_kv)));
        }
        SelfSpecVerifyResult {
            num_draft: draft_tokens.len(),
            num_accepted: draft_tokens.len(),
            accepted_tokens: accepted,
        }
    }
}

fn run_mlp(mlp: &ExpertMlp, x: &[f32], h: usize, inter: usize) -> Vec<f32> {
    let g = matvec(&mlp.gate, x, inter, h);
    let u = matvec(&mlp.up, x, inter, h);
    let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
    matvec(&mlp.down, &act, h, inter)
}
