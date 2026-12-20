#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, RowPrefetchHandle,
    compute_ngram_hash_indices, copy_slice, cpu_forward_ffn, cpu_load_3d_slices,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, linear_blocksum,
    linear_normed_group, load_3d_matrix_slices, load_frontier_ffn_weights, load_matrix,
    load_opt_matrix, load_opt_vec, load_vec, mean_cols, scatter_strided_cols, signed_sqrt_dot_gate,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
#[allow(unused_imports)]
use dubu_core::{DubuShardFile, SsdOffloadMode, SsdOffloadStats};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, norm, rope};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

// ---------- CPU Reference for DeepSeek V4.1 Flash ----------

pub struct CpuDeepSeekMhc {
    fn_w: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

pub struct CpuDeepSeekLayer {
    attn_norm: Vec<f32>,
    attn_sinks: Option<Vec<f32>>,
    wq_a: Vec<f32>,
    attn_q_a_norm: Vec<f32>,
    wq_b: Vec<f32>,
    wkv: Vec<f32>,
    attn_kv_norm: Vec<f32>,
    wo_a: Vec<Vec<f32>>,
    wo_b: Vec<f32>,
    attn_comp_wkv: Option<Vec<f32>>,
    attn_comp_norm: Option<Vec<f32>>,
    attn_comp_wgate: Option<Vec<f32>>,
    attn_comp_wgate_rows: usize,
    indexer_attn_k: Option<Vec<f32>>,
    indexer_k_norm: Option<Vec<f32>>,
    indexer_attn_q_b: Option<Vec<f32>>,
    indexer_proj: Option<Vec<f32>>,
    attn_mhc: CpuDeepSeekMhc,
    ffn_mhc: CpuDeepSeekMhc,
    engram: Option<(Vec<f32>, Vec<f32>)>,
    ffn_norm: Vec<f32>,
    ffn: CpuFrontierFfn,
}

pub struct CpuDeepSeekV41Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub per_layer_tok_embd: Option<(Vec<f32>, usize)>,
    pub layers: Vec<CpuDeepSeekLayer>,
}

pub(super) fn cpu_load_mhc(gguf: &GgufFile, prefix: &str) -> Result<CpuDeepSeekMhc> {
    Ok(CpuDeepSeekMhc {
        fn_w: cpu_load_matrix(gguf, &format!("{prefix}_fn.weight"))?,
        base: read_f32_vector(gguf, &format!("{prefix}_base.weight"))?,
        scale: read_f32_vector(gguf, &format!("{prefix}_scale.weight"))?,
    })
}

impl CpuDeepSeekV41Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let ds = &cfg.frontier.deepseek41;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let per_layer_tok_embd = if gguf.tensors.contains_key("per_layer_token_embd.weight") {
            let (_, c) = gguf
                .tensor_info("per_layer_token_embd.weight")?
                .matrix_shape()?;
            Some((cpu_load_matrix(gguf, "per_layer_token_embd.weight")?, c))
        } else if gguf.tensors.contains_key("per_layer_tok_embd.weight") {
            let (_, c) = gguf
                .tensor_info("per_layer_tok_embd.weight")?
                .matrix_shape()?;
            Some((cpu_load_matrix(gguf, "per_layer_tok_embd.weight")?, c))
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
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let engram = if ds.engram_layers.contains(&l) {
                Some((
                    cpu_load_matrix(gguf, &format!("blk.{l}.engram_kv.weight"))?,
                    read_f32_vector(gguf, &format!("blk.{l}.engram_gate.weight"))?,
                ))
            } else {
                None
            };
            let wgate_name = format!("blk.{l}.attn_comp_wgate.weight");
            let wgate_rows = if gguf.tensors.contains_key(&wgate_name) {
                gguf.tensor_info(&wgate_name)?.matrix_shape()?.0
            } else {
                0
            };
            layers.push(CpuDeepSeekLayer {
                attn_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                attn_sinks: opt_v(&format!("blk.{l}.attn_sinks.weight"))?,
                wq_a: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q_a.weight"))?,
                attn_q_a_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_a_norm.weight"))?,
                wq_b: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q_b.weight"))?,
                wkv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_kv.weight"))?,
                attn_kv_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_kv_norm.weight"))?,
                wo_a: cpu_load_3d_slices(gguf, &format!("blk.{l}.attn_out_a.weight"))?,
                wo_b: cpu_load_matrix(gguf, &format!("blk.{l}.attn_out_b.weight"))?,
                attn_comp_wkv: cpu_load_opt_matrix(gguf, &format!("blk.{l}.attn_comp_wkv.weight"))?,
                attn_comp_norm: opt_v(&format!("blk.{l}.attn_comp_norm.weight"))?,
                attn_comp_wgate: cpu_load_opt_matrix(gguf, &wgate_name)?,
                attn_comp_wgate_rows: wgate_rows,
                indexer_attn_k: cpu_load_opt_matrix(
                    gguf,
                    &format!("blk.{l}.indexer_attn_k.weight"),
                )?,
                indexer_k_norm: opt_v(&format!("blk.{l}.indexer_k_norm.weight"))?,
                indexer_attn_q_b: cpu_load_opt_matrix(
                    gguf,
                    &format!("blk.{l}.indexer_attn_q_b.weight"),
                )?,
                indexer_proj: cpu_load_opt_matrix(gguf, &format!("blk.{l}.indexer_proj.weight"))?,
                attn_mhc: cpu_load_mhc(gguf, &format!("blk.{l}.hc_attn"))?,
                ffn_mhc: cpu_load_mhc(gguf, &format!("blk.{l}.hc_ffn"))?,
                engram,
                ffn_norm: read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
            });
        }
        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            per_layer_tok_embd,
            layers,
        })
    }

    fn cpu_mhc_mixes(
        streams: &[f32],
        mhc: &CpuDeepSeekMhc,
        batch: usize,
        hc: usize,
        h: usize,
        eps: f32,
        hc_eps: f32,
        sinkhorn_iters: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut flat_n = vec![0.0f32; batch * hc * h];
        for t in 0..batch {
            flat_n[t * hc * h..(t + 1) * hc * h].copy_from_slice(&cpu_rms_norm_no_weight(
                &streams[t * hc * h..(t + 1) * hc * h],
                eps,
            ));
        }
        let mix_dim = (2 + hc) * hc;
        let raw = cpu_matmul(&flat_n, &mhc.fn_w, batch, mix_dim, hc * h);
        let mut pre = vec![0.0f32; batch * hc];
        let mut post = vec![0.0f32; batch * hc];
        let mut comb = vec![0.0f32; batch * hc * hc];
        for t in 0..batch {
            let r = &raw[t * mix_dim..(t + 1) * mix_dim];
            for s in 0..hc {
                pre[t * hc + s] = cpu_sigmoid(r[s] * mhc.scale[0] + mhc.base[s]) + hc_eps;
                post[t * hc + s] = 2.0 * cpu_sigmoid(r[hc + s] * mhc.scale[1] + mhc.base[hc + s]);
            }
            let mut mat = vec![0.0f32; hc * hc];
            for i in 0..hc * hc {
                mat[i] = r[2 * hc + i] * mhc.scale[2] + mhc.base[2 * hc + i];
            }
            for src in 0..hc {
                let row = &mut mat[src * hc..(src + 1) * hc];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
                let sm: f32 = ex.iter().sum();
                for dst in 0..hc {
                    row[dst] = ex[dst] / sm + hc_eps;
                }
            }
            let norm_cols = |m: &mut [f32]| {
                for dst in 0..hc {
                    let cs: f32 = (0..hc).map(|src| m[src * hc + dst]).sum::<f32>() + hc_eps;
                    for src in 0..hc {
                        m[src * hc + dst] /= cs;
                    }
                }
            };
            let norm_rows = |m: &mut [f32]| {
                for src in 0..hc {
                    let rs: f32 = m[src * hc..(src + 1) * hc].iter().sum::<f32>() + hc_eps;
                    for dst in 0..hc {
                        m[src * hc + dst] /= rs;
                    }
                }
            };
            norm_cols(&mut mat);
            for _ in 1..sinkhorn_iters {
                norm_rows(&mut mat);
                norm_cols(&mut mat);
            }
            comb[t * hc * hc..(t + 1) * hc * hc].copy_from_slice(&mat);
        }
        (pre, post, comb)
    }

    fn cpu_mhc_pre(streams: &[f32], pre: &[f32], batch: usize, hc: usize, h: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            for s in 0..hc {
                let w = pre[t * hc + s];
                for d in 0..h {
                    out[t * h + d] += streams[(t * hc + s) * h + d] * w;
                }
            }
        }
        out
    }

    fn cpu_mhc_post(
        block: &[f32],
        streams: &[f32],
        post: &[f32],
        comb: &[f32],
        batch: usize,
        hc: usize,
        h: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * hc * h];
        for t in 0..batch {
            for dst in 0..hc {
                let pw = post[t * hc + dst];
                for d in 0..h {
                    let mut v = block[t * h + d] * pw;
                    for src in 0..hc {
                        v += streams[(t * hc + src) * h + d] * comb[t * hc * hc + src * hc + dst];
                    }
                    out[(t * hc + dst) * h + d] = v;
                }
            }
        }
        out
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.n_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let ds = &self.cfg.frontier.deepseek41;
        let hc = ds.hc_mult;
        let n_nope = ds.n_nope;
        let rot_dim = self.cfg.frontier.rope_dim;
        let attn_scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());
        let local_win = self.cfg.frontier.sliding_window;

        let mut streams = vec![0.0f32; batch * hc * h];
        for (t, &tok) in tokens.iter().enumerate() {
            for s in 0..hc {
                streams[(t * hc + s) * h..(t * hc + s + 1) * h].copy_from_slice(
                    &self.token_embd[(tok as usize) * h..((tok as usize) + 1) * h],
                );
            }
        }

        let engram_emb = self.per_layer_tok_embd.as_ref().map(|(tbl, cols)| {
            let idx = compute_ngram_hash_indices(
                &[],
                tokens,
                if ds.engram_token_map.is_empty() {
                    None
                } else {
                    Some(&ds.engram_token_map)
                },
                ds.engram_ngram_size,
                ds.engram_n_heads,
                ds.engram_heads_per_ngram,
                &ds.engram_multipliers,
                &ds.engram_vocab_sizes,
                &ds.engram_offsets,
                ds.engram_eos_token,
            );
            let mut g = vec![0.0f32; batch * ds.engram_n_heads * cols];
            for (i, &r) in idx.iter().enumerate() {
                let ru = r as usize;
                g[i * cols..(i + 1) * cols].copy_from_slice(&tbl[ru * cols..(ru + 1) * cols]);
            }
            (g, *cols)
        });

        let mut raw_kv_caches: Vec<Option<Vec<f32>>> = vec![None; self.cfg.n_layers];
        let mut comp_caches: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; self.cfg.n_layers];
        let mut topk_cache: Vec<Option<Vec<Vec<usize>>>> = vec![None; self.cfg.n_layers];
        let mut pre_prev: Option<Vec<f32>> = None;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            if let (Some((eg_kv, eg_gate)), Some((erows, ecols))) = (&layer.engram, &engram_emb) {
                let kvh = cpu_matmul(erows, eg_kv, batch, (hc + 1) * h, ds.engram_n_heads * ecols);
                let inv_sh = 1.0 / (h as f32).sqrt();
                for t in 0..batch {
                    let row = &kvh[t * (hc + 1) * h..(t + 1) * (hc + 1) * h];
                    let val = &row[hc * h..];
                    for s in 0..hc {
                        let xn = cpu_rms_norm_no_weight(
                            &streams[(t * hc + s) * h..(t * hc + s + 1) * h],
                            eps,
                        );
                        let kn = cpu_rms_norm_no_weight(&row[s * h..(s + 1) * h], eps);
                        let dot: f32 = (0..h)
                            .map(|d| xn[d] * kn[d] * eg_gate[s * h + d])
                            .sum::<f32>()
                            * inv_sh;
                        let g = cpu_sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
                        for d in 0..h {
                            streams[(t * hc + s) * h + d] += val[d] * g;
                        }
                    }
                }
            }

            let (attn_pre, attn_post, attn_comb) = Self::cpu_mhc_mixes(
                &streams,
                &layer.attn_mhc,
                batch,
                hc,
                h,
                eps,
                ds.hc_eps,
                ds.hc_sinkhorn_iters,
            );
            let cur_in = Self::cpu_mhc_pre(
                &streams,
                pre_prev.as_deref().unwrap_or(&attn_pre),
                batch,
                hc,
                h,
            );
            let mut normed = vec![0.0f32; batch * h];
            for t in 0..batch {
                normed[t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &cur_in[t * h..(t + 1) * h],
                    &layer.attn_norm,
                    eps,
                ));
            }

            let qr = cpu_matmul(&normed, &layer.wq_a, batch, ds.q_lora_rank, h);
            let mut qr_n = vec![0.0f32; batch * ds.q_lora_rank];
            for t in 0..batch {
                qr_n[t * ds.q_lora_rank..(t + 1) * ds.q_lora_rank].copy_from_slice(&cpu_rms_norm(
                    &qr[t * ds.q_lora_rank..(t + 1) * ds.q_lora_rank],
                    &layer.attn_q_a_norm,
                    eps,
                ));
            }
            let mut q = cpu_matmul(&qr_n, &layer.wq_b, batch, nh * hd, ds.q_lora_rank);
            for t in 0..batch {
                for head in 0..nh {
                    let off = (t * nh + head) * hd;
                    cpu_rope_ex(
                        &mut q[off..off + hd],
                        t,
                        rot_dim,
                        n_nope,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
            }

            let kv_src = ds.csa2_kv_src.get(l_idx).copied().unwrap_or(-1);
            let writes_raw = kv_src < 0 || kv_src as usize == l_idx;
            let comp_slot = if kv_src >= 0 { kv_src as usize } else { l_idx };
            if writes_raw {
                let kvr = cpu_matmul(&normed, &layer.wkv, batch, hd, h);
                let mut kvn = vec![0.0f32; batch * hd];
                for t in 0..batch {
                    let mut nv = cpu_rms_norm(&kvr[t * hd..(t + 1) * hd], &layer.attn_kv_norm, eps);
                    cpu_rope_ex(
                        &mut nv,
                        t,
                        rot_dim,
                        n_nope,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                    kvn[t * hd..(t + 1) * hd].copy_from_slice(&nv);
                }
                raw_kv_caches[l_idx] = Some(kvn);
            }

            let ratio = ds.csa2_compress_ratios.get(l_idx).copied().unwrap_or(0);
            if ratio > 0
                && writes_raw
                && let (Some(cwkv), Some(cnorm), Some(ik_w), Some(ik_n)) = (
                    &layer.attn_comp_wkv,
                    &layer.attn_comp_norm,
                    &layer.indexer_attn_k,
                    &layer.indexer_k_norm,
                )
            {
                let st_kv = cpu_matmul(&normed, cwkv, batch, hd, h);
                let st_g = if let Some(wg) = &layer.attn_comp_wgate {
                    let gw = cpu_matmul(&normed, wg, batch, layer.attn_comp_wgate_rows, h);
                    (0..batch)
                        .map(|t| {
                            gw[t * layer.attn_comp_wgate_rows..(t + 1) * layer.attn_comp_wgate_rows]
                                .iter()
                                .sum::<f32>()
                                / (layer.attn_comp_wgate_rows as f32)
                        })
                        .collect()
                } else {
                    vec![0.0f32; batch]
                };
                let n_comp = batch / ratio;
                let idim = ds.csa2_indexer_dim;
                let mut ckv = vec![0.0f32; n_comp * hd];
                let mut cik = vec![0.0f32; n_comp * idim];
                for blk in 0..n_comp {
                    let mx = st_g[blk * ratio..(blk + 1) * ratio]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = st_g[blk * ratio..(blk + 1) * ratio]
                        .iter()
                        .map(|v| (v - mx).exp())
                        .collect();
                    let sm: f32 = ex.iter().sum();
                    let mut sum_v = vec![0.0f32; hd];
                    for r in 0..ratio {
                        let w = ex[r] / sm;
                        for d in 0..hd {
                            sum_v[d] += w * st_kv[(blk * ratio + r) * hd + d];
                        }
                    }
                    let mut comp_n = cpu_rms_norm(&sum_v, cnorm, eps);
                    let ik_r = cpu_matmul(&comp_n, ik_w, 1, idim, hd);
                    let mut ikn = cpu_rms_norm(&ik_r, ik_n, eps);
                    cpu_rope_ex(
                        &mut ikn,
                        blk * ratio,
                        rot_dim.min(idim),
                        idim.saturating_sub(rot_dim),
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                    cpu_rope_ex(
                        &mut comp_n,
                        blk * ratio,
                        rot_dim,
                        n_nope,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                    ckv[blk * hd..(blk + 1) * hd].copy_from_slice(&comp_n);
                    cik[blk * idim..(blk + 1) * idim].copy_from_slice(&ikn);
                }
                comp_caches[comp_slot] = Some((ckv, cik));
            }

            let raw_k = raw_kv_caches[comp_slot].as_ref().unwrap();
            let comp_entry = comp_caches.get(comp_slot).and_then(|o| o.as_ref());
            let topk_src = ds.csa2_topk_src.get(l_idx).copied().unwrap_or(-1);
            let topk_key = if topk_src >= 0 {
                topk_src as usize
            } else {
                l_idx
            };

            let sel_comp: Vec<Vec<usize>> = if ratio > 0
                && let Some((_, cik)) = comp_entry
                && !cik.is_empty()
            {
                if let Some(prev_sel) = topk_cache[topk_key].clone() {
                    prev_sel
                } else {
                    let n_ih = ds.csa2_indexer_heads;
                    let idim = ds.csa2_indexer_dim;
                    let n_comp = cik.len() / idim;
                    let iq_b = layer.indexer_attn_q_b.as_ref().unwrap();
                    let iproj = layer.indexer_proj.as_ref().unwrap();
                    let mut iq = cpu_matmul(&qr_n, iq_b, batch, n_ih * idim, ds.q_lora_rank);
                    let mut iw = cpu_matmul(&normed, iproj, batch, n_ih, h);
                    let iw_sc = 1.0 / ((idim * n_ih) as f32).sqrt();
                    for v in &mut iw {
                        *v *= iw_sc;
                    }
                    let mut res = Vec::with_capacity(batch);
                    for t in 0..batch {
                        for ih in 0..n_ih {
                            let off = (t * n_ih + ih) * idim;
                            cpu_rope_ex(
                                &mut iq[off..off + idim],
                                t,
                                rot_dim.min(idim),
                                idim.saturating_sub(rot_dim),
                                self.cfg.rope_theta,
                                self.cfg.rope_neox,
                                false,
                                None,
                            );
                        }
                        let mut scores = vec![f32::NEG_INFINITY; n_comp];
                        let lim = t.saturating_sub(local_win);
                        if t >= local_win {
                            for c in 0..n_comp {
                                if (c + 1) * ratio - 1 <= lim {
                                    let mut s = 0.0f32;
                                    for ih in 0..n_ih {
                                        let dot: f32 = iq
                                            [(t * n_ih + ih) * idim..(t * n_ih + ih + 1) * idim]
                                            .iter()
                                            .zip(&cik[c * idim..(c + 1) * idim])
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        s += iw[t * n_ih + ih] * dot.max(0.0);
                                    }
                                    scores[c] = s;
                                }
                            }
                        }
                        res.push(crate::arch::indexer_top_k(
                            &scores,
                            ds.csa2_top_k.min(n_comp).max(1),
                        ));
                    }
                    topk_cache[topk_key] = Some(res.clone());
                    res
                }
            } else {
                vec![Vec::new(); batch]
            };

            let mut attn = vec![0.0f32; batch * nh * hd];
            for t in 0..batch {
                let p0 = if local_win > 0 {
                    (t + 1).saturating_sub(local_win)
                } else {
                    0
                };
                for head in 0..nh {
                    let qh = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    let mut keys: Vec<&[f32]> =
                        (p0..=t).map(|p| &raw_k[p * hd..(p + 1) * hd]).collect();
                    if let Some((ckv, _)) = comp_entry {
                        for &c in &sel_comp[t] {
                            keys.push(&ckv[c * hd..(c + 1) * hd]);
                        }
                    }
                    let sc: Vec<f32> = keys
                        .iter()
                        .map(|kr| {
                            qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * attn_scale
                        })
                        .collect();
                    let sink = layer.attn_sinks.as_ref().map(|s| s[head]);
                    let mut mx = sink.unwrap_or(f32::NEG_INFINITY);
                    for &v in &sc {
                        mx = mx.max(v);
                    }
                    let ex: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 =
                        ex.iter().sum::<f32>() + sink.map(|s| (s - mx).exp()).unwrap_or(0.0);
                    for (i, kr) in keys.iter().enumerate() {
                        let w = ex[i] / sm;
                        for d in 0..hd {
                            attn[(t * nh + head) * hd + d] += w * kr[d];
                        }
                    }
                }
                for head in 0..nh {
                    let off = (t * nh + head) * hd;
                    cpu_rope_ex(
                        &mut attn[off..off + hd],
                        t,
                        rot_dim,
                        n_nope,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        true,
                        None,
                    );
                }
            }

            let ng = ds.o_groups.max(1);
            let g_rank = ds.o_group_rank;
            let g_in = (nh / ng) * hd;
            let mut oa_all = vec![0.0f32; batch * ng * g_rank];
            for g in 0..ng {
                let mut si = vec![0.0f32; batch * g_in];
                for t in 0..batch {
                    let src = t * nh * hd + g * g_in;
                    si[t * g_in..(t + 1) * g_in].copy_from_slice(&attn[src..src + g_in]);
                }
                let so = cpu_matmul(&si, &layer.wo_a[g], batch, g_rank, g_in);
                for t in 0..batch {
                    oa_all[t * ng * g_rank + g * g_rank..t * ng * g_rank + (g + 1) * g_rank]
                        .copy_from_slice(&so[t * g_rank..(t + 1) * g_rank]);
                }
            }
            let attn_out = cpu_matmul(&oa_all, &layer.wo_b, batch, h, ng * g_rank);
            streams = Self::cpu_mhc_post(&attn_out, &streams, &attn_post, &attn_comb, batch, hc, h);

            let (ffn_pre, ffn_post, ffn_comb) = Self::cpu_mhc_mixes(
                &streams,
                &layer.ffn_mhc,
                batch,
                hc,
                h,
                eps,
                ds.hc_eps,
                ds.hc_sinkhorn_iters,
            );
            let f_in = Self::cpu_mhc_pre(&streams, &attn_pre, batch, hc, h);
            let mut fn_in = vec![0.0f32; batch * h];
            for t in 0..batch {
                fn_in[t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &f_in[t * h..(t + 1) * h],
                    &layer.ffn_norm,
                    eps,
                ));
            }
            let fo = cpu_forward_ffn(&self.cfg, &layer.ffn, &fn_in, None, batch);
            streams = Self::cpu_mhc_post(&fo, &streams, &ffn_post, &ffn_comb, batch, hc, h);
            pre_prev = Some(ffn_pre);
        }

        let collapsed = Self::cpu_mhc_pre(&streams, pre_prev.as_ref().unwrap(), batch, hc, h);
        let last = cpu_rms_norm(&collapsed[(batch - 1) * h..], &self.output_norm, eps);
        cpu_matmul(&last, &self.output, 1, self.cfg.vocab_size, h)
    }
}
