#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, PackedMoeProj, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rope_ex, load_frontier_ffn_weights, load_matrix, load_opt_matrix, load_opt_vec, load_vec,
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
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, prepare_raw_slice, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use dubu_core::{DubuShardFile, dequantize_row};
#[allow(unused_imports)]
use dubu_dist::CommBackend;
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, indexer, moe, norm, rope, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use half::bf16;
#[allow(unused_imports)]
use std::time::Instant;

// ---------- CPU Reference for MiniMax M3.1 Flash ----------

pub struct CpuMiniMaxM3Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_proj: Option<Vec<f32>>,
    index_k_proj: Option<Vec<f32>>,
    index_q_norm: Option<Vec<f32>>,
    index_k_norm: Option<Vec<f32>>,
    is_msa: bool,
    ffn_norm: Vec<f32>,
    ffn: CpuFrontierFfn,
}

pub struct CpuMiniMaxM3Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub layers: Vec<CpuMiniMaxM3Layer>,
}

impl CpuMiniMaxM3Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let mm = &cfg.frontier.minimax_m3;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
            let iq_key = first_gguf_key(gguf, &iq_names);
            let ik_key = first_gguf_key(gguf, &ik_names);
            let iqn_key = first_gguf_key(gguf, &iqn_names);
            let ikn_key = first_gguf_key(gguf, &ikn_names);

            let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();
            layers.push(CpuMiniMaxM3Layer {
                attn_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
                q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                index_q_proj: if is_msa {
                    if let Some(k) = iq_key.as_deref() {
                        cpu_load_opt_matrix(gguf, k)?
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_k_proj: if is_msa {
                    if let Some(k) = ik_key.as_deref() {
                        cpu_load_opt_matrix(gguf, k)?
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_q_norm: if is_msa {
                    if let Some(k) = iqn_key.as_deref() {
                        Some(read_f32_vector(gguf, k)?)
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_k_norm: if is_msa {
                    if let Some(k) = ikn_key.as_deref() {
                        Some(read_f32_vector(gguf, k)?)
                    } else {
                        None
                    }
                } else {
                    None
                },
                is_msa,
                ffn_norm: read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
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
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let mm = &self.cfg.frontier.minimax_m3;
        let rot_dim = self.cfg.frontier.rope_dim.min(hd);
        let scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());
        let gqa = nh / nkv;

        let mut x = vec![0.0f32; batch * h];
        for (b, &tok) in tokens.iter().enumerate() {
            x[b * h..(b + 1) * h]
                .copy_from_slice(&self.token_embd[(tok as usize) * h..((tok as usize) + 1) * h]);
        }

        for layer in &self.layers {
            let mut normed = vec![0.0f32; batch * h];
            for b in 0..batch {
                normed[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    eps,
                ));
            }
            let mut q = cpu_matmul(&normed, &layer.wq, batch, nh * hd, h);
            let mut k = cpu_matmul(&normed, &layer.wk, batch, nkv * hd, h);
            let v = cpu_matmul(&normed, &layer.wv, batch, nkv * hd, h);

            for b in 0..batch {
                for head in 0..nh {
                    let off = (b * nh + head) * hd;
                    let qn = cpu_rms_norm(&q[off..off + hd], &layer.q_norm, eps);
                    q[off..off + hd].copy_from_slice(&qn);
                    cpu_rope_ex(
                        &mut q[off..off + hd],
                        b,
                        rot_dim,
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
                for kh in 0..nkv {
                    let off = (b * nkv + kh) * hd;
                    let kn = cpu_rms_norm(&k[off..off + hd], &layer.k_norm, eps);
                    k[off..off + hd].copy_from_slice(&kn);
                    cpu_rope_ex(
                        &mut k[off..off + hd],
                        b,
                        rot_dim,
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
            }

            let mut iq_opt = None;
            let mut ik_opt = None;
            if layer.is_msa
                && let (Some(iqp), Some(ikp)) = (&layer.index_q_proj, &layer.index_k_proj)
            {
                let idim = mm.msa_indexer_dim;
                let n_iq_heads = iqp.len() / (idim * h);
                let mut iq = cpu_matmul(&normed, iqp, batch, n_iq_heads * idim, h);
                let mut ik = cpu_matmul(&normed, ikp, batch, idim, h);
                for b in 0..batch {
                    for kh in 0..n_iq_heads {
                        let off = (b * n_iq_heads + kh) * idim;
                        if let Some(iqn) = &layer.index_q_norm {
                            let nrm = cpu_rms_norm(&iq[off..off + idim], iqn, eps);
                            iq[off..off + idim].copy_from_slice(&nrm);
                        }
                        cpu_rope_ex(
                            &mut iq[off..off + idim],
                            b,
                            rot_dim.min(idim),
                            0,
                            self.cfg.rope_theta,
                            self.cfg.rope_neox,
                            false,
                            None,
                        );
                    }
                    let koff = b * idim;
                    if let Some(ikn) = &layer.index_k_norm {
                        let nrm = cpu_rms_norm(&ik[koff..koff + idim], ikn, eps);
                        ik[koff..koff + idim].copy_from_slice(&nrm);
                    }
                    cpu_rope_ex(
                        &mut ik[koff..koff + idim],
                        b,
                        rot_dim.min(idim),
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
                iq_opt = Some((iq, n_iq_heads));
                ik_opt = Some(ik);
            }

            let mut attn = vec![0.0f32; batch * nh * hd];
            let bsize = mm.msa_block_size.max(1);
            for b in 0..batch {
                for head in 0..nh {
                    let kh = head / gqa;
                    let sel: Vec<usize> = if let (Some((iq, n_iq_heads)), Some(ik)) =
                        (&iq_opt, &ik_opt)
                    {
                        let idim = mm.msa_indexer_dim;
                        let n_blocks = (b + 1).div_ceil(bsize);
                        let q_blk = b / bsize;
                        let mut bscores = Vec::with_capacity(n_blocks);
                        for blk in 0..n_blocks {
                            if q_blk - blk < mm.msa_local_blocks {
                                bscores.push(1.0e30);
                            } else {
                                let p0 = blk * bsize;
                                let p1 = ((blk + 1) * bsize).min(b + 1);
                                let mut mx = f32::NEG_INFINITY;
                                for p in p0..p1 {
                                    let q_off = (b * *n_iq_heads + kh) * idim;
                                    let d: f32 = iq[q_off..q_off + idim]
                                        .iter()
                                        .zip(&ik[p * idim..(p + 1) * idim])
                                        .map(|(a, c)| a * c)
                                        .sum();
                                    mx = mx.max(d);
                                }
                                bscores.push(mx);
                            }
                        }
                        let mut chosen = Vec::new();
                        for blk in indexer::select_top_k_indices(&bscores, mm.msa_top_k.max(1)) {
                            for p in blk * bsize..((blk + 1) * bsize).min(b + 1) {
                                chosen.push(p);
                            }
                        }
                        chosen
                    } else {
                        (0..=b).collect()
                    };

                    let qh = &q[(b * nh + head) * hd..(b * nh + head + 1) * hd];
                    let sc: Vec<f32> = sel
                        .iter()
                        .map(|&t| {
                            let kr = &k[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
                            qh.iter().zip(kr.iter()).map(|(a, c)| a * c).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for (i, &t) in sel.iter().enumerate() {
                        let w = ex[i] / sm;
                        for d in 0..hd {
                            attn[(b * nh + head) * hd + d] += w * v[(t * nkv + kh) * hd + d];
                        }
                    }
                }
            }

            let ao = cpu_matmul(&attn, &layer.wo, batch, h, nh * hd);
            for i in 0..batch * h {
                x[i] += ao[i];
            }
            for b in 0..batch {
                normed[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    eps,
                ));
            }
            let fo = cpu_forward_ffn(&self.cfg, &layer.ffn, &normed, None, batch);
            for i in 0..batch * h {
                x[i] += fo[i];
            }
        }

        let last = cpu_rms_norm(&x[(batch - 1) * h..], &self.output_norm, eps);
        cpu_matmul(&last, &self.output, 1, self.cfg.vocab_size, h)
    }
}
