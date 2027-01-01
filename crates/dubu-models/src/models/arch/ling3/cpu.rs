use crate::models::arch::{
    cpu_load_3d_slices, cpu_load_matrix, cpu_load_opt_matrix, cpu_load_opt_vec_any,
    cpu_load_vec_any, cpu_matmul, cpu_rms_norm, cpu_rope_ex, cpu_sigmoid,
};
use crate::models::config::{ModelConfig, Result};
use dubu_core::gguf::GgufFile;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

fn layer_norm_vec(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .zip(b.iter())
        .map(|((&xv, &wv), &bv)| (xv - mean) * inv * wv + bv)
        .collect()
}

pub struct CpuLing3Kda {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wf: Vec<f32>,
    wg: Vec<f32>,
    wb: Vec<f32>,
    wo: Vec<f32>,
    q_conv1d: Vec<f32>,
    k_conv1d: Vec<f32>,
    v_conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

pub struct CpuLing3Csa {
    wq_a: Vec<f32>,
    q_a_norm: Vec<f32>,
    wq_b: Vec<f32>,
    wkv_a_mqa: Vec<f32>,
    kv_a_norm: Vec<f32>,
    wk_b: Vec<f32>,
    wv_b: Vec<f32>,
    w_gate: Vec<f32>,
    wo: Vec<f32>,
    idx_q_b: Vec<f32>,
    idx_k: Vec<f32>,
    idx_k_gate: Vec<f32>,
    idx_k_gate_ape: Vec<f32>,
    idx_proj: Vec<f32>,
    idx_k_norm_w: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
}

pub enum CpuLing3Attn {
    Kda(CpuLing3Kda),
    Csa(CpuLing3Csa),
}

pub enum CpuLing3Ffn {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    },
    Moe {
        gate_inp: Vec<f32>,
        exp_bias: Option<Vec<f32>>,
        gate_exps: Vec<Vec<f32>>,
        up_exps: Vec<Vec<f32>>,
        down_exps: Vec<Vec<f32>>,
        shexp_gate: Option<Vec<f32>>,
        shexp_up: Option<Vec<f32>>,
        shexp_down: Option<Vec<f32>>,
    },
}

pub struct CpuLing3Layer {
    attn_norm: Vec<f32>,
    attn: CpuLing3Attn,
    ffn_norm: Vec<f32>,
    ffn: CpuLing3Ffn,
    expert_limit: f32,
    shared_limit: f32,
}

pub struct CpuLing3Model {
    pub cfg: ModelConfig,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    output: Vec<f32>,
    layers: Vec<CpuLing3Layer>,
}

impl CpuLing3Model {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(gguf)?;
        let l3 = &cfg.frontier.ling3;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = cpu_load_vec_any(gguf, &["output_norm.weight"])?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}");
            let attn_norm = cpu_load_vec_any(gguf, &[&format!("{p}.attn_norm.weight")])?;
            let ffn_norm = cpu_load_vec_any(gguf, &[&format!("{p}.ffn_norm.weight")])?;
            let attn = if l3.is_csa_layer(l) {
                CpuLing3Attn::Csa(CpuLing3Csa {
                    wq_a: cpu_load_matrix(gguf, &format!("{p}.attn_q_a.weight"))?,
                    q_a_norm: cpu_load_vec_any(gguf, &[&format!("{p}.attn_q_a_norm.weight")])?,
                    wq_b: cpu_load_matrix(gguf, &format!("{p}.attn_q_b.weight"))?,
                    wkv_a_mqa: cpu_load_matrix(gguf, &format!("{p}.attn_kv_a_mqa.weight"))?,
                    kv_a_norm: cpu_load_vec_any(gguf, &[&format!("{p}.attn_kv_a_norm.weight")])?,
                    wk_b: cpu_load_matrix(gguf, &format!("{p}.attn_k_b.weight"))?,
                    wv_b: cpu_load_matrix(gguf, &format!("{p}.attn_v_b.weight"))?,
                    w_gate: cpu_load_matrix(gguf, &format!("{p}.attn_gate.weight"))?,
                    wo: cpu_load_matrix(gguf, &format!("{p}.attn_output.weight"))?,
                    idx_q_b: cpu_load_matrix(gguf, &format!("{p}.indexer.attn_q_b.weight"))?,
                    idx_k: cpu_load_matrix(gguf, &format!("{p}.indexer.attn_k.weight"))?,
                    idx_k_gate: cpu_load_matrix(gguf, &format!("{p}.indexer.attn_k_gate.weight"))?,
                    idx_k_gate_ape: cpu_load_vec_any(
                        gguf,
                        &[&format!("{p}.indexer.attn_k_gate_ape.weight")],
                    )?,
                    idx_proj: cpu_load_matrix(gguf, &format!("{p}.indexer.proj.weight"))?,
                    idx_k_norm_w: cpu_load_vec_any(gguf, &[&format!("{p}.indexer.k_norm.weight")])?,
                    idx_k_norm_b: cpu_load_vec_any(gguf, &[&format!("{p}.indexer.k_norm.bias")])?,
                })
            } else {
                CpuLing3Attn::Kda(CpuLing3Kda {
                    wq: cpu_load_matrix(gguf, &format!("{p}.attn_q.weight"))?,
                    wk: cpu_load_matrix(gguf, &format!("{p}.attn_k.weight"))?,
                    wv: cpu_load_matrix(gguf, &format!("{p}.attn_v.weight"))?,
                    wf: cpu_load_matrix(gguf, &format!("{p}.attn_f.weight"))?,
                    wg: cpu_load_matrix(gguf, &format!("{p}.attn_g.weight"))?,
                    wb: cpu_load_matrix(gguf, &format!("{p}.attn_b.weight"))?,
                    wo: cpu_load_matrix(gguf, &format!("{p}.attn_output.weight"))?,
                    q_conv1d: cpu_load_vec_any(gguf, &[&format!("{p}.attn_q_conv1d.weight")])?,
                    k_conv1d: cpu_load_vec_any(gguf, &[&format!("{p}.attn_k_conv1d.weight")])?,
                    v_conv1d: cpu_load_vec_any(gguf, &[&format!("{p}.attn_v_conv1d.weight")])?,
                    a_log: cpu_load_vec_any(gguf, &[&format!("{p}.attn_a_log.weight")])?,
                    dt_bias: cpu_load_vec_any(gguf, &[&format!("{p}.attn_dt_bias.weight")])?,
                    o_norm: cpu_load_vec_any(gguf, &[&format!("{p}.attn_o_norm.weight")])?,
                })
            };
            let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
                CpuLing3Ffn::Dense {
                    gate: cpu_load_matrix(gguf, &format!("{p}.ffn_gate.weight"))?,
                    up: cpu_load_matrix(gguf, &format!("{p}.ffn_up.weight"))?,
                    down: cpu_load_matrix(gguf, &format!("{p}.ffn_down.weight"))?,
                }
            } else {
                CpuLing3Ffn::Moe {
                    gate_inp: cpu_load_matrix(gguf, &format!("{p}.ffn_gate_inp.weight"))?,
                    exp_bias: cpu_load_opt_vec_any(gguf, &[&format!("{p}.ffn_gate_inp.bias")])?,
                    gate_exps: cpu_load_3d_slices(gguf, &format!("{p}.ffn_gate_exps.weight"))?,
                    up_exps: cpu_load_3d_slices(gguf, &format!("{p}.ffn_up_exps.weight"))?,
                    down_exps: cpu_load_3d_slices(gguf, &format!("{p}.ffn_down_exps.weight"))?,
                    shexp_gate: cpu_load_opt_matrix(gguf, &format!("{p}.ffn_gate_shexp.weight"))?,
                    shexp_up: cpu_load_opt_matrix(gguf, &format!("{p}.ffn_up_shexp.weight"))?,
                    shexp_down: cpu_load_opt_matrix(gguf, &format!("{p}.ffn_down_shexp.weight"))?,
                }
            };
            layers.push(CpuLing3Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
                expert_limit: l3.expert_swiglu_limit(l),
                shared_limit: l3.shared_swiglu_limit(l),
            });
        }
        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let seq_len = tokens.len();
        let l3 = &self.cfg.frontier.ling3;

        let mut x: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| {
                let off = (t as usize) * h;
                self.token_embd[off..off + h].to_vec()
            })
            .collect();

        for lw in &self.layers {
            let normed: Vec<Vec<f32>> = x
                .iter()
                .map(|row| cpu_rms_norm(row, &lw.attn_norm, eps))
                .collect();
            let attn_out = match &lw.attn {
                CpuLing3Attn::Kda(kda) => {
                    let nh = l3.kda_num_heads;
                    let d = l3.kda_head_dim;
                    let ch = nh * d;
                    let ck = l3.kda_conv_kernel;
                    let hist = ck - 1;
                    let q_scale = (d as f32).powf(-0.5);
                    let mut state = vec![0.0f32; nh * d * d];
                    let mut q_hist = vec![vec![0.0f32; ch]; hist];
                    let mut k_hist = vec![vec![0.0f32; ch]; hist];
                    let mut v_hist = vec![vec![0.0f32; ch]; hist];
                    let mut outs = Vec::with_capacity(seq_len);
                    for row in &normed {
                        let q_lin = cpu_matmul(row, &kda.wq, 1, ch, h);
                        let k_lin = cpu_matmul(row, &kda.wk, 1, ch, h);
                        let v_lin = cpu_matmul(row, &kda.wv, 1, ch, h);
                        let f_lin = cpu_matmul(row, &kda.wf, 1, ch, h);
                        let b_lin = cpu_matmul(row, &kda.wb, 1, nh, h);
                        let g_lin = cpu_matmul(row, &kda.wg, 1, ch, h);

                        let conv_step =
                            |x_in: &[f32], hs: &mut Vec<Vec<f32>>, cw: &[f32]| -> Vec<f32> {
                                let mut out = vec![0.0f32; ch];
                                for c in 0..ch {
                                    let mut acc = 0.0f32;
                                    for k in 0..ck {
                                        let xv = if k < hist { hs[k][c] } else { x_in[c] };
                                        acc += xv * cw[c * ck + k];
                                    }
                                    out[c] = silu(acc);
                                }
                                if hist > 0 {
                                    hs.remove(0);
                                    hs.push(x_in.to_vec());
                                }
                                out
                            };
                        let q = conv_step(&q_lin, &mut q_hist, &kda.q_conv1d);
                        let k = conv_step(&k_lin, &mut k_hist, &kda.k_conv1d);
                        let v = conv_step(&v_lin, &mut v_hist, &kda.v_conv1d);

                        let mut y_all = vec![0.0f32; ch];
                        for hh in 0..nh {
                            let off = hh * d;
                            let q_ss: f32 = q[off..off + d].iter().map(|z| z * z).sum();
                            let k_ss: f32 = k[off..off + d].iter().map(|z| z * z).sum();
                            let q_inv = q_scale / (q_ss + 1e-6).sqrt();
                            let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
                            let qn: Vec<f32> = q[off..off + d].iter().map(|z| z * q_inv).collect();
                            let kn: Vec<f32> = k[off..off + d].iter().map(|z| z * k_inv).collect();
                            let a_exp = kda.a_log[hh].exp();
                            let beta = cpu_sigmoid(b_lin[hh]);
                            let decay: Vec<f32> = (0..d)
                                .map(|i| {
                                    let g_in = f_lin[off + i] + kda.dt_bias[off + i];
                                    let gk = if l3.kda_safe_gate {
                                        l3.kda_lower_bound * cpu_sigmoid(a_exp * g_in)
                                    } else {
                                        -a_exp * softplus(g_in)
                                    };
                                    gk.exp()
                                })
                                .collect();
                            let sb = hh * d * d;
                            let mut yh = vec![0.0f32; d];
                            for j in 0..d {
                                let mut pred = 0.0f32;
                                for i in 0..d {
                                    let sv = state[sb + j * d + i] * decay[i];
                                    state[sb + j * d + i] = sv;
                                    pred += sv * kn[i];
                                }
                                let delta = beta * (v[off + j] - pred);
                                let mut acc = 0.0f32;
                                for i in 0..d {
                                    let sv = state[sb + j * d + i] + kn[i] * delta;
                                    state[sb + j * d + i] = sv;
                                    acc += sv * qn[i];
                                }
                                yh[j] = acc;
                            }
                            let yn = cpu_rms_norm(&yh, &kda.o_norm, eps);
                            for j in 0..d {
                                y_all[off + j] = yn[j] * cpu_sigmoid(g_lin[off + j]);
                            }
                        }
                        outs.push(cpu_matmul(&y_all, &kda.wo, 1, h, ch));
                    }
                    outs
                }
                CpuLing3Attn::Csa(csa) => {
                    let nh = self.cfg.n_heads;
                    let q_lora = l3.q_lora_rank;
                    let kv_lora = l3.kv_lora_rank;
                    let qk_nope = l3.qk_nope_head_dim;
                    let rope_dim = l3.qk_rope_head_dim;
                    let key_mla = qk_nope + rope_dim;
                    let v_dim = l3.v_head_dim;
                    let abs_dim = kv_lora + rope_dim;
                    let scale = (key_mla as f32).powf(-0.5);
                    let ratio = l3.index_compress_ratio.max(1);
                    let budget = (l3.index_topk / ratio).max(1);
                    let idx_nh = l3.index_n_heads;
                    let idx_dim = l3.index_head_dim;

                    let mut k_cache = Vec::<Vec<f32>>::with_capacity(seq_len);
                    let mut idx_raw = Vec::<(Vec<f32>, Vec<f32>)>::with_capacity(seq_len);
                    let mut idx_pools = Vec::<Vec<f32>>::new();
                    let mut outs = Vec::with_capacity(seq_len);
                    for (t, row) in normed.iter().enumerate() {
                        let qa = cpu_rms_norm(
                            &cpu_matmul(row, &csa.wq_a, 1, q_lora, h),
                            &csa.q_a_norm,
                            eps,
                        );
                        let qb = cpu_matmul(&qa, &csa.wq_b, 1, nh * key_mla, q_lora);
                        let kv_a = cpu_matmul(row, &csa.wkv_a_mqa, 1, abs_dim, h);
                        let mut k_lat = cpu_rms_norm(&kv_a[..kv_lora], &csa.kv_a_norm, eps);
                        let mut k_pe = kv_a[kv_lora..abs_dim].to_vec();
                        cpu_rope_ex(
                            &mut k_pe,
                            t,
                            rope_dim,
                            0,
                            self.cfg.rope_theta,
                            false,
                            false,
                            None,
                        );
                        k_lat.extend_from_slice(&k_pe);
                        k_cache.push(k_lat);

                        let iv = cpu_matmul(row, &csa.idx_k, 1, idx_dim, h);
                        let ig = cpu_matmul(row, &csa.idx_k_gate, 1, idx_dim, h);
                        idx_raw.push((iv, ig));
                        if idx_raw.len().is_multiple_of(ratio) {
                            let blk = idx_raw.len() / ratio - 1;
                            let mut pooled = vec![0.0f32; idx_dim];
                            for d in 0..idx_dim {
                                let mut mx = f32::NEG_INFINITY;
                                for m in 0..ratio {
                                    mx = mx.max(
                                        idx_raw[blk * ratio + m].1[d]
                                            + csa.idx_k_gate_ape[m * idx_dim + d],
                                    );
                                }
                                let mut es = 0.0f32;
                                let mut ws = 0.0f32;
                                for m in 0..ratio {
                                    let ex = (idx_raw[blk * ratio + m].1[d]
                                        + csa.idx_k_gate_ape[m * idx_dim + d]
                                        - mx)
                                        .exp();
                                    es += ex;
                                    ws += ex * idx_raw[blk * ratio + m].0[d];
                                }
                                pooled[d] = ws / es;
                            }
                            let mut kn = layer_norm_vec(
                                &pooled,
                                &csa.idx_k_norm_w,
                                &csa.idx_k_norm_b,
                                l3.index_k_norm_eps,
                            );
                            cpu_rope_ex(
                                &mut kn[..rope_dim],
                                blk * ratio,
                                rope_dim,
                                0,
                                self.cfg.rope_theta,
                                !l3.indexer_rope_interleave,
                                false,
                                None,
                            );
                            idx_pools.push(kn);
                        }

                        let total = t + 1;
                        let sel: Vec<usize> = if total >= (budget + 1) * ratio
                            && idx_pools.len() > budget
                        {
                            let iq = cpu_matmul(&qa, &csa.idx_q_b, 1, idx_nh * idx_dim, q_lora);
                            let iw = cpu_matmul(row, &csa.idx_proj, 1, idx_nh, h);
                            let my_pool = t / ratio;
                            let mut scored: Vec<(usize, f32)> = (0..my_pool)
                                .map(|p| {
                                    let mut sh = 0.0f32;
                                    for hh in 0..idx_nh {
                                        let mut qh = iq[hh * idx_dim..(hh + 1) * idx_dim].to_vec();
                                        cpu_rope_ex(
                                            &mut qh[..rope_dim],
                                            t,
                                            rope_dim,
                                            0,
                                            self.cfg.rope_theta,
                                            !l3.indexer_rope_interleave,
                                            false,
                                            None,
                                        );
                                        let dot: f32 = qh
                                            .iter()
                                            .zip(idx_pools[p].iter())
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        sh += iw[hh] * dot.max(0.0);
                                    }
                                    (p, sh)
                                })
                                .collect();
                            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                            scored.truncate(budget);
                            let mut pos_list = Vec::new();
                            for (p, _) in scored {
                                for r in 0..ratio {
                                    pos_list.push(p * ratio + r);
                                }
                            }
                            for pos in (my_pool * ratio)..=t {
                                pos_list.push(pos);
                            }
                            pos_list
                        } else {
                            (0..total).collect()
                        };

                        let gates = cpu_matmul(row, &csa.w_gate, 1, nh, h);
                        let mut attn_cat = vec![0.0f32; nh * v_dim];
                        for hh in 0..nh {
                            let q_slice = &qb[hh * key_mla..(hh + 1) * key_mla];
                            let q_nope = &q_slice[..qk_nope];
                            let mut q_pe = q_slice[qk_nope..key_mla].to_vec();
                            cpu_rope_ex(
                                &mut q_pe,
                                t,
                                rope_dim,
                                0,
                                self.cfg.rope_theta,
                                false,
                                false,
                                None,
                            );
                            let wk_h =
                                &csa.wk_b[hh * kv_lora * qk_nope..(hh + 1) * kv_lora * qk_nope];
                            let mut q_abs = cpu_matmul(q_nope, wk_h, 1, kv_lora, qk_nope);
                            q_abs.extend_from_slice(&q_pe);
                            let mut logits: Vec<f32> = sel
                                .iter()
                                .map(|&p| {
                                    q_abs
                                        .iter()
                                        .zip(k_cache[p].iter())
                                        .map(|(a, b)| a * b)
                                        .sum::<f32>()
                                        * scale
                                })
                                .collect();
                            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut es = 0.0f32;
                            for lg in &mut logits {
                                *lg = (*lg - mx).exp();
                                es += *lg;
                            }
                            let mut ctx = vec![0.0f32; kv_lora];
                            for (w_raw, &p) in logits.iter().zip(sel.iter()) {
                                let w = w_raw / es;
                                for d in 0..kv_lora {
                                    ctx[d] += w * k_cache[p][d];
                                }
                            }
                            let wv_h = &csa.wv_b[hh * v_dim * kv_lora..(hh + 1) * v_dim * kv_lora];
                            let vh = cpu_matmul(&ctx, wv_h, 1, v_dim, kv_lora);
                            let g = cpu_sigmoid(gates[hh]);
                            for d in 0..v_dim {
                                attn_cat[hh * v_dim + d] = vh[d] * g;
                            }
                        }
                        outs.push(cpu_matmul(&attn_cat, &csa.wo, 1, h, nh * v_dim));
                    }
                    outs
                }
            };
            for t in 0..seq_len {
                for i in 0..h {
                    x[t][i] += attn_out[t][i];
                }
            }
            let fnorm: Vec<Vec<f32>> = x
                .iter()
                .map(|row| cpu_rms_norm(row, &lw.ffn_norm, eps))
                .collect();
            for t in 0..seq_len {
                let row = &fnorm[t];
                let fout = match &lw.ffn {
                    CpuLing3Ffn::Dense { gate, up, down } => {
                        let inter = gate.len() / h;
                        let g = cpu_matmul(row, gate, 1, inter, h);
                        let u = cpu_matmul(row, up, 1, inter, h);
                        let act: Vec<f32> = g
                            .iter()
                            .zip(u.iter())
                            .map(|(&gv, &uv)| {
                                let s = silu(gv);
                                if lw.expert_limit > 0.0 {
                                    s.min(lw.expert_limit)
                                        * uv.clamp(-lw.expert_limit, lw.expert_limit)
                                } else {
                                    s * uv
                                }
                            })
                            .collect();
                        cpu_matmul(&act, down, 1, h, inter)
                    }
                    CpuLing3Ffn::Moe {
                        gate_inp,
                        exp_bias,
                        gate_exps,
                        up_exps,
                        down_exps,
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                    } => {
                        let n_exp = self.cfg.n_experts;
                        let ku = self.cfg.n_experts_used;
                        let logits = cpu_matmul(row, gate_inp, 1, n_exp, h);
                        let scores: Vec<f32> = logits.iter().map(|&z| cpu_sigmoid(z)).collect();
                        let mut routing: Vec<f32> = scores
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| s + exp_bias.as_ref().map_or(0.0, |b| b[i]))
                            .collect();
                        if l3.n_group > 0 && l3.topk_group > 0 && l3.topk_group < l3.n_group {
                            let gs = n_exp / l3.n_group;
                            let mut gscores: Vec<(usize, f32)> = (0..l3.n_group)
                                .map(|g| {
                                    let mut vals = routing[g * gs..(g + 1) * gs].to_vec();
                                    vals.sort_by(|a, b| b.total_cmp(a));
                                    (g, vals.iter().take(2).sum())
                                })
                                .collect();
                            gscores.sort_by(|a, b| b.1.total_cmp(&a.1));
                            let keep: Vec<bool> = (0..l3.n_group)
                                .map(|g| gscores[..l3.topk_group].iter().any(|&(id, _)| id == g))
                                .collect();
                            for g in 0..l3.n_group {
                                if !keep[g] {
                                    for v in &mut routing[g * gs..(g + 1) * gs] {
                                        *v = f32::NEG_INFINITY;
                                    }
                                }
                            }
                        }
                        let mut idx: Vec<(usize, f32)> = routing.into_iter().enumerate().collect();
                        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
                        idx.truncate(ku);
                        let ws: f32 = idx.iter().map(|&(e, _)| scores[e]).sum();
                        let sc = if l3.norm_topk_prob && ku > 1 {
                            l3.routed_scaling_factor / (ws + 1e-20)
                        } else {
                            l3.routed_scaling_factor
                        };
                        let inter = self.cfg.expert_intermediate_size;
                        let mut acc = vec![0.0f32; h];
                        for &(e, _) in &idx {
                            let w = scores[e] * sc;
                            let g = cpu_matmul(row, &gate_exps[e], 1, inter, h);
                            let u = cpu_matmul(row, &up_exps[e], 1, inter, h);
                            let act: Vec<f32> = g
                                .iter()
                                .zip(u.iter())
                                .map(|(&gv, &uv)| {
                                    let s = silu(gv);
                                    if lw.expert_limit > 0.0 {
                                        s.min(lw.expert_limit)
                                            * uv.clamp(-lw.expert_limit, lw.expert_limit)
                                    } else {
                                        s * uv
                                    }
                                })
                                .collect();
                            let d = cpu_matmul(&act, &down_exps[e], 1, h, inter);
                            for i in 0..h {
                                acc[i] += w * d[i];
                            }
                        }
                        if let (Some(sg), Some(su), Some(sd)) = (shexp_gate, shexp_up, shexp_down) {
                            let si = sg.len() / h;
                            let g = cpu_matmul(row, sg, 1, si, h);
                            let u = cpu_matmul(row, su, 1, si, h);
                            let act: Vec<f32> = g
                                .iter()
                                .zip(u.iter())
                                .map(|(&gv, &uv)| {
                                    let s = silu(gv);
                                    if lw.shared_limit > 0.0 {
                                        s.min(lw.shared_limit)
                                            * uv.clamp(-lw.shared_limit, lw.shared_limit)
                                    } else {
                                        s * uv
                                    }
                                })
                                .collect();
                            let d = cpu_matmul(&act, sd, 1, h, si);
                            for i in 0..h {
                                acc[i] += d[i];
                            }
                        }
                        acc
                    }
                };
                for i in 0..h {
                    x[t][i] += fout[i];
                }
            }
        }
        let last_norm = cpu_rms_norm(&x[seq_len - 1], &self.output_norm, eps);
        cpu_matmul(&last_norm, &self.output, 1, self.cfg.vocab_size, h)
    }
}
