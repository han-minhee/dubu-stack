use uma_gguf::GgufFile;
use uma_kernels::{GpuBuffer, UmaDevice, attention, indexer, norm, rope};
use uma_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rope_ex, load_frontier_ffn_weights, load_matrix, load_opt_matrix, load_opt_vec, load_vec,
};
use crate::config::{ModelConfig, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{LoadOptions, read_f32_vector};

pub struct MiniMaxM3LayerWeights {
    pub attn_norm: GpuBuffer,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub index_q_proj: Option<WeightMatrix>,
    pub index_k_proj: Option<WeightMatrix>,
    pub index_q_norm: Option<GpuBuffer>,
    pub index_k_norm: Option<GpuBuffer>,
    pub is_msa: bool,
    pub ffn_norm: GpuBuffer,
    pub ffn: FrontierFfnWeights,
}

pub struct MiniMaxM3Weights {
    pub layers: Vec<MiniMaxM3LayerWeights>,
}

impl MiniMaxM3Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            total += l.wq.gpu_bytes()
                + l.wk.gpu_bytes()
                + l.wv.gpu_bytes()
                + l.wo.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            if let Some(m) = &l.index_q_proj {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.index_k_proj {
                total += m.gpu_bytes();
            }
        }
        total
    }
}

pub fn load_minimax_m3_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<MiniMaxM3Weights> {
    let mm = &cfg.frontier.minimax_m3;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false)
            && gguf
                .tensors
                .contains_key(&format!("blk.{l}.index_q_proj.weight"));
        let iq = if is_msa {
            load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.index_q_proj.weight"),
                opts,
                bytes,
            )?
        } else {
            None
        };
        let ik = if is_msa {
            load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.index_k_proj.weight"),
                opts,
                bytes,
            )?
        } else {
            None
        };
        let iqn = if is_msa {
            load_opt_vec(dev, gguf, &format!("blk.{l}.index_q_norm.weight"), bytes)?
        } else {
            None
        };
        let ikn = if is_msa {
            load_opt_vec(dev, gguf, &format!("blk.{l}.index_k_norm.weight"), bytes)?
        } else {
            None
        };
        layers.push(MiniMaxM3LayerWeights {
            attn_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?,
            wq: load_matrix(dev, gguf, &format!("blk.{l}.attn_q.weight"), opts, bytes)?,
            wk: load_matrix(dev, gguf, &format!("blk.{l}.attn_k.weight"), opts, bytes)?,
            wv: load_matrix(dev, gguf, &format!("blk.{l}.attn_v.weight"), opts, bytes)?,
            wo: load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_output.weight"),
                opts,
                bytes,
            )?,
            q_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_q_norm.weight"), bytes)?,
            k_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_k_norm.weight"), bytes)?,
            index_q_proj: iq,
            index_k_proj: ik,
            index_q_norm: iqn,
            index_k_norm: ikn,
            is_msa,
            ffn_norm: load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?,
            ffn: load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?,
        });
    }
    Ok(MiniMaxM3Weights { layers })
}

pub fn gpu_forward_minimax_m3(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let mm = &cfg.frontier.minimax_m3;
    let max_len = kv.config.max_blocks * kv.config.block_size;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let tok_buf = dev.create_u32(tokens);
    token_embd.embed_gather(dev, &tok_buf, &scratch.residual, batch);
    let rot_dim = cfg.frontier.rope_dim.min(hd);
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        norm::rms_norm(
            dev,
            &scratch.residual,
            &layer.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        layer.wq.linear(
            dev,
            &scratch.normed,
            &scratch.q,
            &scratch.partial_scratch,
            batch,
        );
        layer.wk.linear(
            dev,
            &scratch.normed,
            &scratch.k,
            &scratch.partial_scratch,
            batch,
        );
        layer.wv.linear(
            dev,
            &scratch.normed,
            &scratch.v,
            &scratch.partial_scratch,
            batch,
        );

        let mut rcfg = rope::RopeConfig::standard(hd, cfg.rope_theta, cfg.rope_neox);
        rcfg.rot_dim = rot_dim;
        rope::fused_rope_kv_write_ex(
            dev,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            Some(&layer.q_norm),
            Some(&layer.k_norm),
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            start_pos,
            batch,
            nh,
            nkv,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[l_idx],
            eps,
            kv.config.dtype.is_q8(),
            rcfg,
        );

        if layer.is_msa
            && let (Some(iq_proj), Some(ik_proj)) = (&layer.index_q_proj, &layer.index_k_proj)
        {
            let idim = mm.msa_indexer_dim;
            let bsize = mm.msa_block_size.max(1);
            let iq_buf = dev.empty_f32(batch * nkv * idim);
            let ik_buf = dev.empty_f32(batch * idim);
            iq_proj.linear(
                dev,
                &scratch.normed,
                &iq_buf,
                &scratch.partial_scratch,
                batch,
            );
            ik_proj.linear(
                dev,
                &scratch.normed,
                &ik_buf,
                &scratch.partial_scratch,
                batch,
            );
            if let Some(iqn) = &layer.index_q_norm {
                let tmp = dev.empty_f32(batch * nkv * idim);
                norm::rms_norm(dev, &iq_buf, iqn, &tmp, batch * nkv, idim, eps);
                copy_slice(dev, &tmp, &iq_buf, 0, 0, batch * nkv * idim);
            }
            if let Some(ikn) = &layer.index_k_norm {
                let tmp = dev.empty_f32(batch * idim);
                norm::rms_norm(dev, &ik_buf, ikn, &tmp, batch, idim, eps);
                copy_slice(dev, &tmp, &ik_buf, 0, 0, batch * idim);
            }
            let mut idx_rcfg = rope::RopeConfig::standard(idim, cfg.rope_theta, cfg.rope_neox);
            idx_rcfg.rot_dim = rot_dim.min(idim);
            rope::rope_apply_inplace(dev, &iq_buf, start_pos, batch, nkv, idim, idx_rcfg);
            rope::rope_apply_inplace(dev, &ik_buf, start_pos, batch, 1, idim, idx_rcfg);

            let ik_cache = seq
                .indexer_k_raw
                .entry(l_idx)
                .or_insert_with(|| dev.zeros_f32(max_len * idim))
                .clone();
            copy_slice(dev, &ik_buf, &ik_cache, 0, start_pos * idim, batch * idim);

            let total_tokens = start_pos + batch;
            let n_blocks = total_tokens.div_ceil(bsize);
            let sbuf = dev.empty_f32(batch * nkv * n_blocks);
            indexer::msa_score_blocks(
                dev,
                &iq_buf,
                &ik_cache,
                &sbuf,
                batch,
                start_pos,
                nkv,
                idim,
                bsize,
                n_blocks,
                mm.msa_local_blocks,
            );
            let scores = dev.read_f32(&sbuf)?;

            let max_sel = (mm.msa_top_k.max(1) * bsize).min(total_tokens).max(1);
            let mut sel_pos = vec![0u32; batch * nkv * max_sel];
            let mut sel_cnt = vec![0u32; batch * nkv];
            for t in 0..batch {
                let pos_q = start_pos + t;
                for kh in 0..nkv {
                    let s_off = (t * nkv + kh) * n_blocks;
                    let top_blks = indexer::select_top_k_indices(
                        &scores[s_off..s_off + n_blocks],
                        mm.msa_top_k.max(1),
                    );
                    let mut chosen = Vec::new();
                    for blk in top_blks {
                        let p0 = blk * bsize;
                        let p1 = ((blk + 1) * bsize).min(pos_q + 1);
                        for p in p0..p1 {
                            chosen.push(p as u32);
                        }
                    }
                    let c = chosen.len().min(max_sel);
                    sel_cnt[t * nkv + kh] = c as u32;
                    let dst = (t * nkv + kh) * max_sel;
                    sel_pos[dst..dst + c].copy_from_slice(&chosen[..c]);
                }
            }
            let g_sel = dev.create_u32(&sel_pos);
            let g_cnt = dev.create_u32(&sel_cnt);
            attention::sparse_flash_attention(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &g_sel,
                &g_cnt,
                &scratch.attn_out,
                batch,
                nh,
                nkv,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                max_sel,
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            attention::flash_attention_ex(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                start_pos,
                batch,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        }

        layer.wo.linear(
            dev,
            &scratch.attn_out,
            &scratch.x,
            &scratch.partial_scratch,
            batch,
        );
        norm::fused_add_rms_norm(
            dev,
            &scratch.residual,
            &scratch.x,
            &layer.ffn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        let ffn_in = scratch.normed.clone();
        let ffn_out = scratch.x.clone();
        crate::arch::gpu_forward_ffn(
            dev, cfg, &layer.ffn, &ffn_in, None, &ffn_out, batch, scratch,
        )?;
        add_inplace(dev, &scratch.residual, &scratch.x, batch * h);
    }

    let last = dev.empty_f32(h);
    copy_slice(dev, &scratch.residual, &last, (batch - 1) * h, 0, h);
    norm::rms_norm(dev, &last, output_norm, &scratch.normed, 1, h, eps);
    output_head.linear(
        dev,
        &scratch.normed,
        &scratch.logits,
        &scratch.partial_scratch,
        1,
    );

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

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
            let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false)
                && gguf
                    .tensors
                    .contains_key(&format!("blk.{l}.index_q_proj.weight"));
            layers.push(CpuMiniMaxM3Layer {
                attn_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
                q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                index_q_proj: if is_msa {
                    cpu_load_opt_matrix(gguf, &format!("blk.{l}.index_q_proj.weight"))?
                } else {
                    None
                },
                index_k_proj: if is_msa {
                    cpu_load_opt_matrix(gguf, &format!("blk.{l}.index_k_proj.weight"))?
                } else {
                    None
                },
                index_q_norm: if is_msa
                    && gguf
                        .tensors
                        .contains_key(&format!("blk.{l}.index_q_norm.weight"))
                {
                    Some(read_f32_vector(
                        gguf,
                        &format!("blk.{l}.index_q_norm.weight"),
                    )?)
                } else {
                    None
                },
                index_k_norm: if is_msa
                    && gguf
                        .tensors
                        .contains_key(&format!("blk.{l}.index_k_norm.weight"))
                {
                    Some(read_f32_vector(
                        gguf,
                        &format!("blk.{l}.index_k_norm.weight"),
                    )?)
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
                let mut iq = cpu_matmul(&normed, iqp, batch, nkv * idim, h);
                let mut ik = cpu_matmul(&normed, ikp, batch, idim, h);
                for b in 0..batch {
                    for kh in 0..nkv {
                        let off = (b * nkv + kh) * idim;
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
                iq_opt = Some(iq);
                ik_opt = Some(ik);
            }

            let mut attn = vec![0.0f32; batch * nh * hd];
            let bsize = mm.msa_block_size.max(1);
            for b in 0..batch {
                for head in 0..nh {
                    let kh = head / gqa;
                    let sel: Vec<usize> = if let (Some(iq), Some(ik)) = (&iq_opt, &ik_opt) {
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
                                    let d: f32 = iq
                                        [(b * nkv + kh) * idim..(b * nkv + kh + 1) * idim]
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
