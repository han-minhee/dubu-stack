#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, add_into, copy_slice, cpu_forward_ffn,
    cpu_gelu_tanh, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix,
    cpu_load_opt_matrix_any, cpu_load_opt_vec_any, cpu_load_vec_any, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, dist_exchange_gpu_bf16_peer, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights,
    load_opt_matrix, load_opt_matrix_any, load_opt_vec, load_opt_vec_any, load_vec, load_vec_any,
    mul_broadcast_row,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, PreparedTensor, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_vec, matrix_q8_0_repack_byte_sizes_tp, prepare_matrix_tp_into,
    prepare_qkv_or_merge_tp_into, qkv_q8_0_repack_byte_sizes_tp, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use dubu_core::DubuShardFile;
#[allow(unused_imports)]
use dubu_dist::CommBackend;
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

// ---------- CPU Reference for Gemma 4 / Gemini 4 ----------

pub struct CpuGemma4Layer {
    is_swa: bool,
    has_kv_write: bool,
    n_kv_heads: usize,
    head_dim: usize,
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Option<Vec<f32>>,
    wv: Option<Vec<f32>>,
    wo: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Option<Vec<f32>>,
    attn_post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    #[allow(clippy::type_complexity)]
    ffn_dense_mlp: Option<(Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
    ffn_moe: Option<CpuFrontierFfn>,
    ffn_pre_norm_2: Option<Vec<f32>>,
    ffn_post_norm_1: Option<Vec<f32>>,
    ffn_post_norm_2: Option<Vec<f32>>,
    ffn_gate_inp_s: Option<Vec<f32>>,
    ffn_post_norm: Vec<f32>,
    ple_inp_gate: Option<Vec<f32>>,
    ple_proj: Option<Vec<f32>>,
    ple_post_norm: Option<Vec<f32>>,
    out_scale: Option<f32>,
}

pub struct CpuGemma4Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub rope_freqs: Option<Vec<f32>>,
    pub per_layer_tok_embd: Option<Vec<f32>>,
    pub per_layer_model_proj: Option<Vec<f32>>,
    pub per_layer_proj_norm: Option<Vec<f32>>,
    pub layers: Vec<CpuGemma4Layer>,
}

impl CpuGemma4Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let g4 = &cfg.frontier.gemma4;
        let swa_start_shared = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let rope_freqs = if gguf.tensors.contains_key("rope_freqs.weight") {
            Some(read_f32_vector(gguf, "rope_freqs.weight")?)
        } else {
            None
        };
        let per_layer_tok_embd = cpu_load_opt_matrix_any(
            gguf,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        )?;
        let per_layer_model_proj = cpu_load_opt_matrix(gguf, "per_layer_model_proj.weight")?;
        let per_layer_proj_norm = if gguf.tensors.contains_key("per_layer_proj_norm.weight") {
            Some(read_f32_vector(gguf, "per_layer_proj_norm.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let has_kv_write = l < swa_start_shared;
            let n_kv_heads = if is_swa {
                g4.n_kv_heads_swa
            } else {
                g4.n_kv_heads_global
            };
            let head_dim = if is_swa {
                g4.head_dim_swa
            } else {
                g4.head_dim_global
            };
            let ffn_dense_mlp = if gguf
                .tensors
                .contains_key(&format!("blk.{l}.ffn_gate.weight"))
            {
                let (inter, _) = gguf
                    .tensor_info(&format!("blk.{l}.ffn_gate.weight"))?
                    .matrix_shape()?;
                Some((
                    cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate.weight"))?,
                    cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?,
                    cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?,
                    inter,
                ))
            } else {
                None
            };
            let ffn_moe = if cfg.n_experts > 0
                && gguf
                    .tensors
                    .contains_key(&format!("blk.{l}.ffn_gate_inp.weight"))
            {
                Some(cpu_load_frontier_ffn(gguf, l, &cfg)?)
            } else {
                None
            };
            let opt_v = |s: &str| -> Result<Option<Vec<f32>>> {
                if gguf.tensors.contains_key(s) {
                    Ok(Some(read_f32_vector(gguf, s)?))
                } else {
                    Ok(None)
                }
            };
            let out_scale = if let Some(name) = [
                format!("blk.{l}.layer_output_scale.weight"),
                format!("blk.{l}.layer_scalar.weight"),
                format!("blk.{l}.out_scale.weight"),
            ]
            .iter()
            .find(|n| gguf.tensors.contains_key(*n))
            {
                Some(read_f32_vector(gguf, name)?[0])
            } else {
                None
            };

            layers.push(CpuGemma4Layer {
                is_swa,
                has_kv_write,
                n_kv_heads,
                head_dim,
                attn_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
                wk: if has_kv_write {
                    cpu_load_opt_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?
                } else {
                    None
                },
                wv: if has_kv_write {
                    cpu_load_opt_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?
                } else {
                    None
                },
                wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
                attn_q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm: if has_kv_write {
                    opt_v(&format!("blk.{l}.attn_k_norm.weight"))?
                } else {
                    None
                },
                attn_post_norm: cpu_load_vec_any(
                    gguf,
                    &[
                        &format!("blk.{l}.post_attention_norm.weight"),
                        &format!("blk.{l}.attn_post_norm.weight"),
                    ],
                )?,
                ffn_norm: read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_dense_mlp,
                ffn_moe,
                ffn_pre_norm_2: opt_v(&format!("blk.{l}.ffn_pre_norm_2.weight"))?,
                ffn_post_norm_1: opt_v(&format!("blk.{l}.ffn_post_norm_1.weight"))?,
                ffn_post_norm_2: opt_v(&format!("blk.{l}.ffn_post_norm_2.weight"))?,
                ffn_gate_inp_s: opt_v(&format!("blk.{l}.ffn_gate_inp_s.weight"))?,
                ffn_post_norm: cpu_load_vec_any(
                    gguf,
                    &[
                        &format!("blk.{l}.post_ffw_norm.weight"),
                        &format!("blk.{l}.ffn_post_norm.weight"),
                    ],
                )?,
                ple_inp_gate: cpu_load_opt_matrix_any(
                    gguf,
                    &[
                        &format!("blk.{l}.inp_gate.weight"),
                        &format!("blk.{l}.per_layer_inp_gate.weight"),
                    ],
                )?,
                ple_proj: cpu_load_opt_matrix_any(
                    gguf,
                    &[
                        &format!("blk.{l}.proj.weight"),
                        &format!("blk.{l}.per_layer_proj.weight"),
                    ],
                )?,
                ple_post_norm: cpu_load_opt_vec_any(
                    gguf,
                    &[
                        &format!("blk.{l}.post_norm.weight"),
                        &format!("blk.{l}.per_layer_post_norm.weight"),
                    ],
                )?,
                out_scale,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            rope_freqs,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let g4 = &self.cfg.frontier.gemma4;

        let mut x = vec![0.0f32; batch * h];
        for (b, &tok) in tokens.iter().enumerate() {
            for d in 0..h {
                x[b * h + d] = self.token_embd[(tok as usize) * h + d] * g4.embed_scale;
            }
        }

        let ple_all = if let (Some(tok_ple), Some(mproj), Some(pnorm)) = (
            &self.per_layer_tok_embd,
            &self.per_layer_model_proj,
            &self.per_layer_proj_norm,
        ) {
            let pdim = g4.ple_dim;
            let tot = self.cfg.n_layers * pdim;
            let mut ple_tok = vec![0.0f32; batch * tot];
            let s0 = (pdim as f32).sqrt() / std::f32::consts::SQRT_2;
            for (t, &tok) in tokens.iter().enumerate() {
                for i in 0..tot {
                    ple_tok[t * tot + i] = tok_ple[(tok as usize) * tot + i] * s0;
                }
            }
            let proj = cpu_matmul(&x, mproj, batch, tot, h);
            let ps = 1.0 / (h as f32).sqrt();
            let peps = eps / (ps * ps);
            for i in 0..batch * self.cfg.n_layers {
                let rn = cpu_rms_norm(&proj[i * pdim..(i + 1) * pdim], pnorm, peps);
                for d in 0..pdim {
                    ple_tok[i * pdim + d] += rn[d] / std::f32::consts::SQRT_2;
                }
            }
            Some(ple_tok)
        } else {
            None
        };

        let mut kv_caches: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; self.cfg.n_layers];
        let mut last_swa = None;
        let mut last_global = None;
        let attn_scale = self.cfg.frontier.attn_scale.unwrap_or(1.0);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let nh = self.cfg.n_heads;
            let nkv = layer.n_kv_heads;
            let hd = layer.head_dim;
            let theta = if layer.is_swa {
                g4.rope_theta_swa
            } else {
                self.cfg.rope_theta
            };
            let rot_dim = if layer.is_swa {
                g4.rope_dim_swa.min(hd)
            } else {
                g4.rope_dim_global.min(hd)
            };
            let freqs = if !layer.is_swa {
                self.rope_freqs.as_deref()
            } else {
                None
            };

            let mut normed = vec![0.0f32; batch * h];
            for b in 0..batch {
                normed[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    eps,
                ));
            }
            let mut q = cpu_matmul(&normed, &layer.wq, batch, nh * hd, h);
            for b in 0..batch {
                for head in 0..nh {
                    let off = (b * nh + head) * hd;
                    let qn = cpu_rms_norm(&q[off..off + hd], &layer.attn_q_norm, eps);
                    q[off..off + hd].copy_from_slice(&qn);
                    cpu_rope_ex(
                        &mut q[off..off + hd],
                        b,
                        rot_dim,
                        0,
                        theta,
                        self.cfg.rope_neox,
                        false,
                        freqs,
                    );
                }
            }

            if layer.has_kv_write {
                let mut k = cpu_matmul(&normed, layer.wk.as_ref().unwrap(), batch, nkv * hd, h);
                let mut v = if let Some(wv) = &layer.wv {
                    cpu_matmul(&normed, wv, batch, nkv * hd, h)
                } else {
                    k.clone()
                };
                for b in 0..batch {
                    for head in 0..nkv {
                        let off = (b * nkv + head) * hd;
                        if let Some(kn) = &layer.attn_k_norm {
                            let nrm = cpu_rms_norm(&k[off..off + hd], kn, eps);
                            k[off..off + hd].copy_from_slice(&nrm);
                        }
                        let vn = cpu_rms_norm_no_weight(&v[off..off + hd], eps);
                        v[off..off + hd].copy_from_slice(&vn);
                        cpu_rope_ex(
                            &mut k[off..off + hd],
                            b,
                            rot_dim,
                            0,
                            theta,
                            self.cfg.rope_neox,
                            false,
                            freqs,
                        );
                    }
                }
                kv_caches[l_idx] = Some((k, v));
                if layer.is_swa {
                    last_swa = Some(l_idx);
                } else {
                    last_global = Some(l_idx);
                }
            }

            let kv_src_idx = if layer.has_kv_write {
                l_idx
            } else if layer.is_swa {
                last_swa.unwrap()
            } else {
                last_global.unwrap()
            };
            let (k_src, v_src) = kv_caches[kv_src_idx].as_ref().unwrap();
            let gqa = nh / nkv;
            let mut attn = vec![0.0f32; batch * nh * hd];
            let win = if layer.is_swa {
                self.cfg.frontier.sliding_window
            } else {
                0
            };
            for b in 0..batch {
                let t0 = if win > 0 {
                    (b + 1).saturating_sub(win)
                } else {
                    0
                };
                for head in 0..nh {
                    let kh = head / gqa;
                    let qh = &q[(b * nh + head) * hd..(b * nh + head + 1) * hd];
                    let sc: Vec<f32> = (t0..=b)
                        .map(|t| {
                            let krow = &k_src[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
                            qh.iter().zip(krow.iter()).map(|(a, c)| a * c).sum::<f32>() * attn_scale
                        })
                        .collect();
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for (idx, t) in (t0..=b).enumerate() {
                        let w = ex[idx] / sm;
                        for d in 0..hd {
                            attn[(b * nh + head) * hd + d] += w * v_src[(t * nkv + kh) * hd + d];
                        }
                    }
                }
            }

            let o_raw = cpu_matmul(&attn, &layer.wo, batch, h, nh * hd);
            for b in 0..batch {
                let pn = cpu_rms_norm(&o_raw[b * h..(b + 1) * h], &layer.attn_post_norm, eps);
                for d in 0..h {
                    x[b * h + d] += pn[d];
                }
            }

            let ffn_res = if let Some(ref moe) = layer.ffn_moe {
                let mlp_part = if let Some((ref dg, ref du, ref dd, inter)) = layer.ffn_dense_mlp {
                    let mut fn1 = vec![0.0f32; batch * h];
                    for b in 0..batch {
                        fn1[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                            &x[b * h..(b + 1) * h],
                            &layer.ffn_norm,
                            eps,
                        ));
                    }
                    let g = cpu_matmul(&fn1, dg, batch, inter, h);
                    let u = cpu_matmul(&fn1, du, batch, inter, h);
                    let act: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&a, &b)| cpu_gelu_tanh(a) * b)
                        .collect();
                    let mut out = cpu_matmul(&act, dd, batch, h, inter);
                    if let Some(ref pn1) = layer.ffn_post_norm_1 {
                        for b in 0..batch {
                            let n = cpu_rms_norm(&out[b * h..(b + 1) * h], pn1, eps);
                            out[b * h..(b + 1) * h].copy_from_slice(&n);
                        }
                    }
                    Some(out)
                } else {
                    None
                };

                let mut router_in = vec![0.0f32; batch * h];
                let mut moe_in = vec![0.0f32; batch * h];
                let pn2_in = layer.ffn_pre_norm_2.as_deref().unwrap_or(&layer.ffn_norm);
                for b in 0..batch {
                    let rn = cpu_rms_norm_no_weight(&x[b * h..(b + 1) * h], eps);
                    for d in 0..h {
                        let s = layer.ffn_gate_inp_s.as_ref().map(|v| v[d]).unwrap_or(1.0);
                        router_in[b * h + d] = (rn[d] / (h as f32).sqrt()) * s;
                    }
                    moe_in[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &x[b * h..(b + 1) * h],
                        pn2_in,
                        eps,
                    ));
                }
                let mut mout = cpu_forward_ffn(&self.cfg, moe, &moe_in, Some(&router_in), batch);
                if let Some(ref pn2) = layer.ffn_post_norm_2 {
                    for b in 0..batch {
                        let n = cpu_rms_norm(&mout[b * h..(b + 1) * h], pn2, eps);
                        mout[b * h..(b + 1) * h].copy_from_slice(&n);
                    }
                }
                if let Some(mp) = mlp_part {
                    for i in 0..batch * h {
                        mout[i] += mp[i];
                    }
                }
                mout
            } else if let Some((ref dg, ref du, ref dd, inter)) = layer.ffn_dense_mlp {
                let mut fn1 = vec![0.0f32; batch * h];
                for b in 0..batch {
                    fn1[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &x[b * h..(b + 1) * h],
                        &layer.ffn_norm,
                        eps,
                    ));
                }
                let g = cpu_matmul(&fn1, dg, batch, inter, h);
                let u = cpu_matmul(&fn1, du, batch, inter, h);
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&a, &b)| cpu_gelu_tanh(a) * b)
                    .collect();
                cpu_matmul(&act, dd, batch, h, inter)
            } else {
                vec![0.0f32; batch * h]
            };

            for b in 0..batch {
                let pn = cpu_rms_norm(&ffn_res[b * h..(b + 1) * h], &layer.ffn_post_norm, eps);
                for d in 0..h {
                    x[b * h + d] += pn[d];
                }
            }

            if let (Some(pall), Some(pg), Some(pp), Some(ppn)) = (
                &ple_all,
                &layer.ple_inp_gate,
                &layer.ple_proj,
                &layer.ple_post_norm,
            ) {
                let pdim = g4.ple_dim;
                let mut g = cpu_matmul(&x, pg, batch, pdim, h);
                for b in 0..batch {
                    let base = b * self.cfg.n_layers * pdim + l_idx * pdim;
                    for d in 0..pdim {
                        g[b * pdim + d] = cpu_gelu_tanh(g[b * pdim + d]) * pall[base + d];
                    }
                }
                let pr = cpu_matmul(&g, pp, batch, h, pdim);
                for b in 0..batch {
                    let pn = cpu_rms_norm(&pr[b * h..(b + 1) * h], ppn, eps);
                    for d in 0..h {
                        x[b * h + d] += pn[d];
                    }
                }
            }

            if let Some(sc) = layer.out_scale {
                for v in &mut x {
                    *v *= sc;
                }
            }
        }

        let last = cpu_rms_norm(&x[(batch - 1) * h..], &self.output_norm, eps);
        let mut logits = cpu_matmul(&last, &self.output, 1, self.cfg.vocab_size, h);
        if self.cfg.frontier.final_logit_softcap > 0.0 {
            let cap = self.cfg.frontier.final_logit_softcap;
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        logits
    }
}
