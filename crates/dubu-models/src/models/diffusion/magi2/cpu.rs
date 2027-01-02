use super::store::{
    Magi2AttentionWeights, Magi2DenseMlpWeights, Magi2LayerWeights, Magi2MhcWeights,
    Magi2MlpWeights, Magi2MoeLayerWeights, Magi2Weights,
};
use super::*;

// ---------------------------------------------------------------------------
// Core math (exact match to SandAI-org/MAGI-2/inference/model/magi2.py)
// ---------------------------------------------------------------------------

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn swiglu7_pair(gate: f32, linear: f32) -> f32 {
    let g = gate.min(SWIGLU7_CLAMP);
    let u = linear.clamp(-SWIGLU7_CLAMP, SWIGLU7_CLAMP);
    g * sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)
}

/// Apply `swiglu7` over `[rows, 2 * inner]` (`[gate | linear]`) -> `[rows, inner]`.
pub fn swiglu7_cpu(gate_up: &[f32], rows: usize, inner: usize) -> Result<Vec<f32>> {
    ensure!(gate_up.len() == rows * 2 * inner, "swiglu7 len mismatch");
    let mut out = vec![0.0f32; rows * inner];
    for r in 0..rows {
        let src = &gate_up[r * 2 * inner..(r + 1) * 2 * inner];
        let dst = &mut out[r * inner..(r + 1) * inner];
        for c in 0..inner {
            dst[c] = swiglu7_pair(src[c], src[inner + c]);
        }
    }
    Ok(out)
}

/// Modality-sorted sequence permutation matching upstream `ForwardContext`.
#[derive(Debug, Clone)]
pub struct ForwardContext {
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub sizes: [usize; NUM_MODALITIES],
    pub valid: usize,
}

impl ForwardContext {
    pub fn new(modality: &[u32], valid: usize) -> Result<Self> {
        let n = modality.len();
        ensure!(valid <= n, "valid ({valid}) > seq_len ({n})");
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by_key(|&i| modality[i]);
        let mut inv_perm = vec![0usize; n];
        for (sorted_pos, &orig_pos) in perm.iter().enumerate() {
            inv_perm[orig_pos] = sorted_pos;
        }
        let mut sizes = [0usize; NUM_MODALITIES];
        for &m in modality {
            ensure!((m as usize) < NUM_MODALITIES, "invalid modality id {m}");
            sizes[m as usize] += 1;
        }
        Ok(Self {
            perm,
            inv_perm,
            sizes,
            valid,
        })
    }
}

/// RMSNorm over last dimension `dim`. If `weight` is `Some`, supports either shared `[dim]`
/// or per-modality `[NUM_MODALITIES * dim]` applied via `sizes`.
pub fn magi2_rms_norm_cpu(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    sizes: &[usize; NUM_MODALITIES],
    eps: f32,
) -> Result<Vec<f32>> {
    ensure!(x.len() == rows * dim, "rms_norm input len mismatch");
    let mut out = vec![0.0f32; rows * dim];
    let per_mod = weight.is_some_and(|w| w.len() == NUM_MODALITIES * dim);
    if let Some(w) = weight {
        ensure!(
            w.len() == dim || per_mod,
            "rms_norm weight len ({}) must be {dim} or {}",
            w.len(),
            NUM_MODALITIES * dim
        );
    }

    let mut cur_mod = 0usize;
    let mut mod_end = sizes[0];
    for r in 0..rows {
        while per_mod && r >= mod_end && cur_mod + 1 < NUM_MODALITIES {
            cur_mod += 1;
            mod_end += sizes[cur_mod];
        }
        let src = &x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in src {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / dim as f32 + eps).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        match weight {
            None => {
                for c in 0..dim {
                    dst[c] = src[c] * inv_rms;
                }
            }
            Some(w) => {
                let w_off = if per_mod { cur_mod * dim } else { 0 };
                for c in 0..dim {
                    dst[c] = src[c] * inv_rms * w[w_off + c];
                }
            }
        }
    }
    Ok(out)
}

/// Bias-free grouped linear supporting `num_modality = 1` or `NUM_MODALITIES`.
#[derive(Debug, Clone)]
pub struct GroupedLinear {
    pub num_modality: usize,
    pub in_features: usize,
    pub out_features: usize,
    /// Row-major `[num_modality * out_features, in_features]`.
    pub weight: Vec<f32>,
}

impl GroupedLinear {
    pub fn new(
        num_modality: usize,
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
    ) -> Result<Self> {
        ensure!(
            weight.len() == num_modality * out_features * in_features,
            "GroupedLinear weight len mismatch"
        );
        Ok(Self {
            num_modality,
            in_features,
            out_features,
            weight,
        })
    }

    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) -> Result<Vec<f32>> {
        ensure!(
            x.len() == rows * self.in_features,
            "GroupedLinear x len mismatch"
        );
        let mut out = vec![0.0f32; rows * self.out_features];
        let k = self.in_features;
        let o = self.out_features;
        if self.num_modality == 1 {
            dubu_kernels::kernels::cpu_dense::linear(x, &self.weight, None, &mut out, o, k);
            return Ok(out);
        }
        ensure!(
            self.num_modality == NUM_MODALITIES,
            "unsupported num_modality"
        );
        let size_sum = sizes
            .iter()
            .try_fold(0usize, |acc, &cnt| acc.checked_add(cnt))
            .context("GroupedLinear modality size sum overflow")?;
        ensure!(
            size_sum == rows,
            "GroupedLinear modality sizes sum ({size_sum}) != rows ({rows})"
        );
        let mut row_start = 0usize;
        for (m, &cnt) in sizes.iter().enumerate() {
            let wm = &self.weight[m * o * k..(m + 1) * o * k];
            let end = row_start + cnt;
            dubu_kernels::kernels::cpu_dense::linear(
                &x[row_start * k..end * k],
                wm,
                None,
                &mut out[row_start * o..end * o],
                o,
                k,
            );
            row_start += cnt;
        }
        Ok(out)
    }
}

/// Apply MAGI-2 `[sin | cos]` RoPE to the first `rope_dim` features of `x [rows, heads, head_dim]`.
pub fn apply_magi2_rope_cpu(
    x: &mut [f32],
    rope: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
) -> Result<()> {
    let half = rope_dim / 2;
    ensure!(rope_dim <= head_dim && rope_dim.is_multiple_of(2));
    ensure!(x.len() == rows * heads * head_dim);
    ensure!(rope.len() == rows * rope_dim);
    for r in 0..rows {
        let sin = &rope[r * rope_dim..r * rope_dim + half];
        let cos = &rope[r * rope_dim + half..(r + 1) * rope_dim];
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for p in 0..half {
                let x1 = x[base + p];
                let x2 = x[base + half + p];
                let s = sin[p];
                let c = cos[p];
                x[base + p] = x1 * c - x2 * s;
                x[base + half + p] = x2 * c + x1 * s;
            }
        }
    }
    Ok(())
}

/// Exact CPU GQA attention with learned FP32 attention `sinks` (`sigmoid(lse - sinks)`).
/// Padding rows `>= valid` output exact zeros.
pub fn attention_with_sinks_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sinks: &[f32],
    seq_len: usize,
    valid: usize,
    num_heads_q: usize,
    num_heads_kv: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(valid <= seq_len, "valid ({valid}) > seq_len ({seq_len})");
    ensure!(
        num_heads_q > 0 && num_heads_kv > 0 && head_dim > 0,
        "attention head dimensions must be positive"
    );
    ensure!(
        num_heads_q.is_multiple_of(num_heads_kv),
        "num_heads_q ({num_heads_q}) must be divisible by num_heads_kv ({num_heads_kv})"
    );
    let q_dim = num_heads_q
        .checked_mul(head_dim)
        .context("attention q_dim overflow")?;
    let kv_dim = num_heads_kv
        .checked_mul(head_dim)
        .context("attention kv_dim overflow")?;
    let q_len = seq_len
        .checked_mul(q_dim)
        .context("attention q buffer overflow")?;
    let kv_len = seq_len
        .checked_mul(kv_dim)
        .context("attention kv buffer overflow")?;
    ensure!(q.len() == q_len);
    ensure!(k.len() == kv_len);
    ensure!(v.len() == kv_len);
    ensure!(sinks.len() == num_heads_q);
    let group = num_heads_q / num_heads_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; q_len];
    let mut acc = vec![0.0f32; head_dim];

    for qi in 0..valid {
        for (h, &sink) in sinks.iter().enumerate().take(num_heads_q) {
            let kvh = h / group;
            let q_base = (qi * num_heads_q + h) * head_dim;
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;
            acc.fill(0.0);
            for ki in 0..valid {
                let k_base = (ki * num_heads_kv + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let s = dot * scale;
                let m_new = m_run.max(s);
                let alpha = if m_run.is_finite() {
                    (m_run - m_new).exp()
                } else {
                    0.0
                };
                let p = (s - m_new).exp();
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * v[k_base + d];
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
            }
            let lse = m_run + l_run.max(1e-30).ln();
            let sink_gate = sigmoid(lse - sink);
            let factor = if l_run > 0.0 { sink_gate / l_run } else { 0.0 };
            for d in 0..head_dim {
                out[q_base + d] = acc[d] * factor;
            }
        }
    }
    Ok(out)
}

/// Checked Sinkhorn-Knopp doubly stochastic projection writing into `m`.
pub(super) fn sinkhorn_knopp_into(
    logits: &[f32],
    m: &mut [f32],
    n: usize,
    iters: usize,
) -> Result<()> {
    let nn = n.checked_mul(n).context("sinkhorn matrix size overflow")?;
    ensure!(
        n > 0 && logits.len() == nn && m.len() == nn,
        "sinkhorn matrix size mismatch (n={n}, logits={}, out={})",
        logits.len(),
        m.len()
    );
    for r in 0..n {
        let row = &logits[r * n..(r + 1) * n];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for c in 0..n {
            let e = (row[c] - mx).exp();
            m[r * n + c] = e;
            s += e;
        }
        let inv = 1.0 / s.max(SINKHORN_EPS);
        for c in 0..n {
            m[r * n + c] = m[r * n + c] * inv + SINKHORN_EPS;
        }
    }
    for _ in 0..iters {
        // Column normalize (dim = -2)
        for c in 0..n {
            let mut s = 0.0f32;
            for r in 0..n {
                s += m[r * n + c];
            }
            let inv = 1.0 / (s + SINKHORN_EPS);
            for r in 0..n {
                m[r * n + c] *= inv;
            }
        }
        // Row normalize (dim = -1)
        for r in 0..n {
            let mut s = 0.0f32;
            for c in 0..n {
                s += m[r * n + c];
            }
            let inv = 1.0 / (s + SINKHORN_EPS);
            for c in 0..n {
                m[r * n + c] *= inv;
            }
        }
    }
    Ok(())
}

/// CPU Sinkhorn-Knopp doubly stochastic projection (`20` iterations, `softmax + 1e-12`).
pub fn sinkhorn_knopp_cpu(logits: &[f32], n: usize, iters: usize) -> Vec<f32> {
    let nn = n.checked_mul(n).expect("sinkhorn matrix size overflow");
    let mut m = vec![0.0f32; nn];
    sinkhorn_knopp_into(logits, &mut m, n, iters).expect("sinkhorn_knopp_cpu input mismatch");
    m
}

// ---------------------------------------------------------------------------
// Host weight structs & full CPU reference forward pass
// ---------------------------------------------------------------------------

pub(super) fn matvec_add_bias(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let wr = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b.map_or(0.0, |bv| bv[o]);
        for i in 0..in_dim {
            acc += x[i] * wr[i];
        }
        y[o] = acc;
    }
    y
}

/// CPU reference Multi-Head MoE forward (`x: [rows, mid_dim]`).
pub fn magi2_moe_cpu(
    x: &[f32],
    rows: usize,
    cfg: &Magi2Config,
    moe: &Magi2MoeLayerWeights,
) -> Result<Vec<f32>> {
    let mc = &cfg.moe_config;
    let mid = cfg.moe_mid_dim();
    let nh = mc.num_heads;
    let d_head = mid / nh;
    let ne = mc.num_experts;
    let top_k = mc.top_k;
    let d_exp = mc.expert_intermediate_size;
    let route_scale = mc.route_scale;
    ensure!(x.len() == rows * mid);

    let mut out = vec![0.0f32; rows * mid];
    for r in 0..rows {
        for h in 0..nh {
            let xh = &x[r * mid + h * d_head..r * mid + (h + 1) * d_head];
            let mut scores = vec![0.0f32; ne];
            let mut biased = vec![(0usize, 0.0f32); ne];
            for e in 0..ne {
                let r_off = (h * ne + e) * d_head;
                let rw = &moe.router_weight[r_off..r_off + d_head];
                let mut dot = 0.0f32;
                for j in 0..d_head {
                    dot += xh[j] * rw[j];
                }
                let s = sigmoid(dot);
                scores[e] = s;
                biased[e] = (e, s + moe.expert_bias[h * ne + e]);
            }
            biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut sum_s = 0.0f32;
            for &(e, _) in biased.iter().take(top_k) {
                sum_s += scores[e];
            }
            let norm = sum_s.max(SINKHORN_EPS);
            let dst = &mut out[r * mid + h * d_head..r * mid + (h + 1) * d_head];
            for &(e, _) in biased.iter().take(top_k) {
                let wt = (scores[e] / norm) * route_scale;
                let gu_off = (h * ne + e) * 2 * d_exp * d_head;
                let dn_off = (h * ne + e) * d_head * d_exp;
                let mut hid = vec![0.0f32; d_exp];
                for k in 0..d_exp {
                    let g_row = &moe.w_gate_up[gu_off + k * d_head..gu_off + (k + 1) * d_head];
                    let u_row = &moe.w_gate_up
                        [gu_off + (d_exp + k) * d_head..gu_off + (d_exp + k + 1) * d_head];
                    let mut dg = 0.0f32;
                    let mut du = 0.0f32;
                    for j in 0..d_head {
                        dg += xh[j] * g_row[j];
                        du += xh[j] * u_row[j];
                    }
                    hid[k] = swiglu7_pair(dg, du);
                }
                for j in 0..d_head {
                    let d_row = &moe.w_down[dn_off + j * d_exp..dn_off + (j + 1) * d_exp];
                    let mut acc = 0.0f32;
                    for k in 0..d_exp {
                        acc += hid[k] * d_row[k];
                    }
                    dst[j] += wt * acc;
                }
            }
        }
    }
    Ok(out)
}

/// Complete CPU reference MAGI-2 DiT model.
#[derive(Debug, Clone)]
pub struct Magi2Model {
    pub config: Magi2Config,
    pub weights: Magi2Weights,
}

impl Magi2Model {
    pub fn new(config: Magi2Config, weights: Magi2Weights) -> Result<Self> {
        config.validate()?;
        ensure!(
            weights.layers.len() == config.num_layers,
            "layer count mismatch"
        );
        Ok(Self { config, weights })
    }

    /// Generate a deterministic synthetic model for unit and CPU-vs-GPU parity tests.
    pub fn synthetic_for_test(config: Magi2Config, seed: u64) -> Result<Self> {
        config.validate()?;
        struct Rng(u64);
        impl Rng {
            fn f(&mut self, scale: f32) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((self.0 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
            }
            fn vec_r(&mut self, n: usize, scale: f32) -> Vec<f32> {
                (0..n).map(|_| self.f(scale)).collect()
            }
            fn vec_ones(&mut self, n: usize) -> Vec<f32> {
                (0..n).map(|_| 1.0 + self.f(0.1)).collect()
            }
        }
        let mut rng = Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));

        let c = config.hidden_size;
        let n = config.mhc_config.num_stream;
        let w = config.wide_dim();
        let d = config.head_dim;
        let q_sz = config.num_heads_q * d;
        let kv_sz = config.num_heads_kv * d;
        let h_dim = 2 * n + n * n;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let nm = if config.is_mm_layer(l) {
                NUM_MODALITIES
            } else {
                1
            };
            let attn = Magi2AttentionWeights {
                pre_norm: rng.vec_ones(nm * c),
                linear_g: GroupedLinear::new(
                    nm,
                    config.num_heads_q,
                    c,
                    rng.vec_r(nm * config.num_heads_q * c, 0.08),
                )?,
                linear_qkv: GroupedLinear::new(
                    nm,
                    q_sz + 2 * kv_sz,
                    c,
                    rng.vec_r(nm * (q_sz + 2 * kv_sz) * c, 0.08),
                )?,
                linear_proj: GroupedLinear::new(nm, c, q_sz, rng.vec_r(nm * c * q_sz, 0.08))?,
                sinks: rng.vec_r(config.num_heads_q, 0.5),
                q_norm: rng.vec_ones(nm * d),
                k_norm: rng.vec_ones(nm * d),
            };
            let mlp = if config.is_moe_layer(l) {
                let mc = &config.moe_config;
                let mid = config.moe_mid_dim();
                let d_head = mid / mc.num_heads;
                let le = mc.num_heads * mc.num_experts;
                Magi2MlpWeights::Moe(Magi2MoeLayerWeights {
                    pre_norm: rng.vec_ones(NUM_MODALITIES * c),
                    split_linear: GroupedLinear::new(1, mid, c, rng.vec_r(mid * c, 0.08))?,
                    merge_linear: GroupedLinear::new(1, c, mid, rng.vec_r(c * mid, 0.08))?,
                    router_weight: rng.vec_r(le * d_head, 0.15),
                    expert_bias: rng.vec_r(le, 0.1),
                    w_gate_up: rng.vec_r(le * 2 * mc.expert_intermediate_size * d_head, 0.08),
                    w_down: rng.vec_r(le * d_head * mc.expert_intermediate_size, 0.08),
                    shared_gate_up_proj: GroupedLinear::new(
                        1,
                        2 * mc.shared_expert_intermediate_size,
                        c,
                        rng.vec_r(2 * mc.shared_expert_intermediate_size * c, 0.08),
                    )?,
                    shared_down_proj: GroupedLinear::new(
                        1,
                        c,
                        mc.shared_expert_intermediate_size,
                        rng.vec_r(c * mc.shared_expert_intermediate_size, 0.08),
                    )?,
                    modality_gate_up_proj: GroupedLinear::new(
                        NUM_MODALITIES,
                        2 * mc.modality_specific_expert_intermediate_size,
                        c,
                        rng.vec_r(
                            NUM_MODALITIES * 2 * mc.modality_specific_expert_intermediate_size * c,
                            0.08,
                        ),
                    )?,
                    modality_down_proj: GroupedLinear::new(
                        NUM_MODALITIES,
                        c,
                        mc.modality_specific_expert_intermediate_size,
                        rng.vec_r(
                            NUM_MODALITIES * c * mc.modality_specific_expert_intermediate_size,
                            0.08,
                        ),
                    )?,
                })
            } else {
                Magi2MlpWeights::Dense(Magi2DenseMlpWeights {
                    pre_norm: rng.vec_ones(nm * c),
                    gate_up_proj: GroupedLinear::new(
                        nm,
                        2 * config.intermediate_size,
                        c,
                        rng.vec_r(nm * 2 * config.intermediate_size * c, 0.08),
                    )?,
                    down_proj: GroupedLinear::new(
                        nm,
                        c,
                        config.intermediate_size,
                        rng.vec_r(nm * c * config.intermediate_size, 0.08),
                    )?,
                })
            };
            let mhc_attn = Magi2MhcWeights {
                num_stream: n,
                proj: GroupedLinear::new(nm, h_dim, w, rng.vec_r(nm * h_dim * w, 0.05))?,
                bias: rng.vec_r(h_dim, 0.1),
            };
            let mhc_mlp = Magi2MhcWeights {
                num_stream: n,
                proj: GroupedLinear::new(nm, h_dim, w, rng.vec_r(nm * h_dim * w, 0.05))?,
                bias: rng.vec_r(h_dim, 0.1),
            };
            layers.push(Magi2LayerWeights {
                attention: attn,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
        }

        let weights = Magi2Weights {
            video_embedder_w: rng.vec_r(w * config.video_in_channels, 0.1),
            video_embedder_b: rng.vec_r(w, 0.02),
            audio_embedder_w: rng.vec_r(w * config.audio_in_channels, 0.1),
            audio_embedder_b: rng.vec_r(w, 0.02),
            text_embedder_w: rng.vec_r(w * config.text_in_channels, 0.1),
            text_embedder_b: rng.vec_r(w, 0.02),
            final_linear_video: rng.vec_r(config.video_in_channels * w, 0.1),
            final_linear_audio: rng.vec_r(config.audio_in_channels * w, 0.1),
            layers,
        };
        Self::new(config, weights)
    }

    /// Execute one denoising step on CPU. Returns `[seq_len, max(video_ch, audio_ch)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let seq_len = modality.len();
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let n = cfg.mhc_config.num_stream;
        let out_c = cfg.out_channels();
        let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();

        ensure!(latents.len() == seq_len * out_c, "latents len mismatch");
        ensure!(
            text.len() == text_rows * cfg.text_in_channels,
            "text len mismatch"
        );
        ensure!(
            time_channel_dim <= w && time_features.len() == seq_len * time_channel_dim,
            "time_features len mismatch"
        );

        let rope = compute_fourier_rope(coords, seq_len, cfg.head_dim, cfg.use_multimodal_rope)?;
        let rope_dim = cfg.rope_dim();

        // PreAdapter
        let mut hidden = vec![0.0f32; seq_len * w];
        let mut text_idx = 0usize;
        for r in 0..seq_len {
            let emb = match modality[r] {
                MODALITY_VIDEO => matvec_add_bias(
                    &latents[r * out_c..r * out_c + cfg.video_in_channels],
                    &self.weights.video_embedder_w,
                    Some(&self.weights.video_embedder_b),
                    w,
                    cfg.video_in_channels,
                ),
                MODALITY_AUDIO => matvec_add_bias(
                    &latents[r * out_c..r * out_c + cfg.audio_in_channels],
                    &self.weights.audio_embedder_w,
                    Some(&self.weights.audio_embedder_b),
                    w,
                    cfg.audio_in_channels,
                ),
                MODALITY_TEXT => {
                    let v = matvec_add_bias(
                        &text[text_idx * cfg.text_in_channels
                            ..(text_idx + 1) * cfg.text_in_channels],
                        &self.weights.text_embedder_w,
                        Some(&self.weights.text_embedder_b),
                        w,
                        cfg.text_in_channels,
                    );
                    text_idx += 1;
                    v
                }
                other => bail!("invalid modality {other}"),
            };
            hidden[r * w..(r + 1) * w].copy_from_slice(&emb);
            hidden[r * w..r * w + time_channel_dim]
                .copy_from_slice(&time_features[r * time_channel_dim..(r + 1) * time_channel_dim]);
        }

        // Permute into modality-sorted order
        let ctx = ForwardContext::new(modality, valid)?;
        let mut streams = vec![0.0f32; seq_len * w];
        for (sp, &op) in ctx.perm.iter().enumerate() {
            streams[sp * w..(sp + 1) * w].copy_from_slice(&hidden[op * w..(op + 1) * w]);
        }

        let nh_q = cfg.num_heads_q;
        let nh_kv = cfg.num_heads_kv;
        let hd = cfg.head_dim;
        let q_sz = nh_q * hd;
        let kv_sz = nh_kv * hd;
        let qkv_sz = q_sz + 2 * kv_sz;

        for layer in &self.weights.layers {
            // 1. Attention with mHC
            let (hp_a, hr_a, inp_a) = layer.mhc_attn.pre(&streams, seq_len, c, &ctx.sizes)?;
            let xn = magi2_rms_norm_cpu(
                &inp_a,
                seq_len,
                c,
                Some(&layer.attention.pre_norm),
                &ctx.sizes,
                MAGI2_NORM_EPS,
            )?;
            let g = layer.attention.linear_g.forward(&xn, seq_len, &ctx.sizes)?;
            let qkv = layer
                .attention
                .linear_qkv
                .forward(&xn, seq_len, &ctx.sizes)?;

            let mut q_mod = vec![0.0f32; seq_len * q_sz];
            let mut k_mod = vec![0.0f32; seq_len * kv_sz];
            let mut v_mod = vec![0.0f32; seq_len * kv_sz];
            for r in 0..seq_len {
                q_mod[r * q_sz..(r + 1) * q_sz]
                    .copy_from_slice(&qkv[r * qkv_sz..r * qkv_sz + q_sz]);
                k_mod[r * kv_sz..(r + 1) * kv_sz]
                    .copy_from_slice(&qkv[r * qkv_sz + q_sz..r * qkv_sz + q_sz + kv_sz]);
                v_mod[r * kv_sz..(r + 1) * kv_sz]
                    .copy_from_slice(&qkv[r * qkv_sz + q_sz + kv_sz..(r + 1) * qkv_sz]);
            }

            let head_sizes_q = [
                ctx.sizes[0] * nh_q,
                ctx.sizes[1] * nh_q,
                ctx.sizes[2] * nh_q,
            ];
            let head_sizes_kv = [
                ctx.sizes[0] * nh_kv,
                ctx.sizes[1] * nh_kv,
                ctx.sizes[2] * nh_kv,
            ];
            let q_normed = magi2_rms_norm_cpu(
                &q_mod,
                seq_len * nh_q,
                hd,
                Some(&layer.attention.q_norm),
                &head_sizes_q,
                MAGI2_NORM_EPS,
            )?;
            let k_normed = magi2_rms_norm_cpu(
                &k_mod,
                seq_len * nh_kv,
                hd,
                Some(&layer.attention.k_norm),
                &head_sizes_kv,
                MAGI2_NORM_EPS,
            )?;

            // Restore sequence order for RoPE + attention
            let mut q_seq = vec![0.0f32; seq_len * q_sz];
            let mut k_seq = vec![0.0f32; seq_len * kv_sz];
            let mut v_seq = vec![0.0f32; seq_len * kv_sz];
            for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
                q_seq[orig * q_sz..(orig + 1) * q_sz]
                    .copy_from_slice(&q_normed[sorted * q_sz..(sorted + 1) * q_sz]);
                k_seq[orig * kv_sz..(orig + 1) * kv_sz]
                    .copy_from_slice(&k_normed[sorted * kv_sz..(sorted + 1) * kv_sz]);
                v_seq[orig * kv_sz..(orig + 1) * kv_sz]
                    .copy_from_slice(&v_mod[sorted * kv_sz..(sorted + 1) * kv_sz]);
            }
            apply_magi2_rope_cpu(&mut q_seq, &rope, seq_len, nh_q, hd, rope_dim)?;
            apply_magi2_rope_cpu(&mut k_seq, &rope, seq_len, nh_kv, hd, rope_dim)?;

            let attn_seq = attention_with_sinks_cpu(
                &q_seq,
                &k_seq,
                &v_seq,
                &layer.attention.sinks,
                seq_len,
                ctx.valid,
                nh_q,
                nh_kv,
                hd,
            )?;

            // Back to modality order and apply sigmoid(g) output gate
            let mut gated = vec![0.0f32; seq_len * q_sz];
            for (sorted, &orig) in ctx.perm.iter().enumerate() {
                for h in 0..nh_q {
                    let gate = sigmoid(g[sorted * nh_q + h]);
                    for d in 0..hd {
                        gated[(sorted * nh_q + h) * hd + d] =
                            attn_seq[(orig * nh_q + h) * hd + d] * gate;
                    }
                }
            }
            let attn_out = layer
                .attention
                .linear_proj
                .forward(&gated, seq_len, &ctx.sizes)?;
            streams = Magi2MhcWeights::post(&streams, &attn_out, &hp_a, &hr_a, seq_len, n, c);

            // 2. MLP / Multi-Head MoE with mHC
            let (hp_m, hr_m, inp_m) = layer.mhc_mlp.pre(&streams, seq_len, c, &ctx.sizes)?;
            let mlp_out = match &layer.mlp {
                Magi2MlpWeights::Dense(dense) => {
                    let xm = magi2_rms_norm_cpu(
                        &inp_m,
                        seq_len,
                        c,
                        Some(&dense.pre_norm),
                        &ctx.sizes,
                        MAGI2_NORM_EPS,
                    )?;
                    let gu = dense.gate_up_proj.forward(&xm, seq_len, &ctx.sizes)?;
                    let act = swiglu7_cpu(&gu, seq_len, cfg.intermediate_size)?;
                    dense.down_proj.forward(&act, seq_len, &ctx.sizes)?
                }
                Magi2MlpWeights::Moe(moe) => {
                    let xm = magi2_rms_norm_cpu(
                        &inp_m,
                        seq_len,
                        c,
                        Some(&moe.pre_norm),
                        &ctx.sizes,
                        MAGI2_NORM_EPS,
                    )?;
                    let split = moe.split_linear.forward(&xm, seq_len, &ctx.sizes)?;
                    let moe_mid = magi2_moe_cpu(&split, seq_len, cfg, moe)?;
                    let routed = moe.merge_linear.forward(&moe_mid, seq_len, &ctx.sizes)?;

                    let sh_gu = moe.shared_gate_up_proj.forward(&xm, seq_len, &ctx.sizes)?;
                    let sh_act = swiglu7_cpu(
                        &sh_gu,
                        seq_len,
                        cfg.moe_config.shared_expert_intermediate_size,
                    )?;
                    let shared = moe.shared_down_proj.forward(&sh_act, seq_len, &ctx.sizes)?;

                    let sp_gu = moe
                        .modality_gate_up_proj
                        .forward(&xm, seq_len, &ctx.sizes)?;
                    let sp_act = swiglu7_cpu(
                        &sp_gu,
                        seq_len,
                        cfg.moe_config.modality_specific_expert_intermediate_size,
                    )?;
                    let specific = moe
                        .modality_down_proj
                        .forward(&sp_act, seq_len, &ctx.sizes)?;

                    let mut sum = vec![0.0f32; seq_len * c];
                    for i in 0..sum.len() {
                        sum[i] = routed[i] + shared[i] + specific[i];
                    }
                    sum
                }
            };
            streams = Magi2MhcWeights::post(&streams, &mlp_out, &hp_m, &hr_m, seq_len, n, c);
        }

        // Unpermute back to sequence order + PostAdapter
        let mut final_seq = vec![0.0f32; seq_len * w];
        for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
            final_seq[orig * w..(orig + 1) * w]
                .copy_from_slice(&streams[sorted * w..(sorted + 1) * w]);
        }
        let dummy_sizes = [seq_len, 0, 0];
        let normed_out =
            magi2_rms_norm_cpu(&final_seq, seq_len, w, None, &dummy_sizes, MAGI2_NORM_EPS)?;

        let mut out = vec![0.0f32; seq_len * out_c];
        for r in 0..seq_len {
            let xr = &normed_out[r * w..(r + 1) * w];
            match modality[r] {
                MODALITY_VIDEO => {
                    let y = matvec_add_bias(
                        xr,
                        &self.weights.final_linear_video,
                        None,
                        cfg.video_in_channels,
                        w,
                    );
                    out[r * out_c..r * out_c + cfg.video_in_channels].copy_from_slice(&y);
                }
                MODALITY_AUDIO => {
                    let y = matvec_add_bias(
                        xr,
                        &self.weights.final_linear_audio,
                        None,
                        cfg.audio_in_channels,
                        w,
                    );
                    out[r * out_c..r * out_c + cfg.audio_in_channels].copy_from_slice(&y);
                }
                _ => {}
            }
        }
        Ok(out)
    }
}
