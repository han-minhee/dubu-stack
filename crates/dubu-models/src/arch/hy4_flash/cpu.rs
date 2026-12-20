#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, add_into, copy_slice, cpu_apply_ffn_act, cpu_dequant_slice,
    cpu_load_3d_slices, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, load_matrix,
    load_matrix_any, load_opt_vec, load_packed_moe_proj, load_vec, load_vec_any,
    scatter_strided_cols,
};
#[allow(unused_imports)]
use crate::arch::minimax_m3::{all_reduce_mm_comm_inplace, load_gguf_matrix_sharded};
#[allow(unused_imports)]
use crate::arch::offload_table::HostEmbeddingTable;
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
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    activation, attention,
    attention::AttnConfig,
    backend::{GpuBuffer, UmaDevice},
    gemv, hyperconn, indexer, moe, norm, rope,
    rope::RopeConfig,
    sampling, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{KvDType, PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

// ---------- Exact CPU Reference Model for Parity Tests ----------

pub struct CpuHy4Engram {
    pub kv: Vec<f32>,
    pub kv_rows: usize,
    pub kv_b: Vec<f32>,
    pub gate: Vec<f32>,
    pub lookup_norm: Vec<f32>,
    pub pre_gamma: Vec<f32>,
    pub hc_scale: Vec<f32>,
}

pub struct CpuHy4Indexer {
    pub attn_k: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub comp_val: Vec<f32>,
    pub comp_gate: Vec<f32>,
    pub comp_ape: Vec<f32>,
    pub comp_norm: Vec<f32>,
    pub attn_q_b: Vec<f32>,
    pub proj: Vec<f32>,
}

pub struct CpuHy4Mla {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub wq_a: Vec<f32>,
    pub q_a_norm: Vec<f32>,
    pub wq_b: Vec<f32>,
    pub wkv_a_mqa: Vec<f32>,
    pub kv_a_norm: Vec<f32>,
    pub wk_b: Vec<Vec<f32>>,
    pub wv_b: Vec<Vec<f32>>,
    pub wo: Vec<f32>,
    pub wqkv_gate: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub indexer: Option<CpuHy4Indexer>,
    pub n_heads: usize,
    pub is_swa: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum CpuHy4Ffn {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    LatentMoe {
        gate_inp: Vec<f32>,
        exp_probs_b: Option<Vec<f32>>,
        routed_down: Option<Vec<f32>>,
        routed_up: Option<Vec<f32>>,
        gate_exps: Vec<Vec<f32>>,
        up_exps: Vec<Vec<f32>>,
        down_exps: Vec<Vec<f32>>,
        d_ff_exp: usize,
        shexp_gate: Vec<f32>,
        shexp_up: Vec<f32>,
        shexp_down: Vec<f32>,
        shexp_inter: usize,
    },
}

pub struct CpuHy4Layer {
    pub hc_attn_fn: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    pub hc_ffn_fn: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    pub engram: Option<CpuHy4Engram>,
    pub mla: CpuHy4Mla,
    pub ffn_norm: Vec<f32>,
    pub ffn: CpuHy4Ffn,
    pub ffn_post_norm: Vec<f32>,
    pub swiglu_clamp: f32,
}

pub struct CpuHy4Mtp {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Vec<f32>,
    pub shared_head_norm: Vec<f32>,
    pub mla: CpuHy4Mla,
    pub ffn_norm: Vec<f32>,
    pub ffn: CpuHy4Ffn,
    pub ffn_post_norm: Vec<f32>,
    pub swiglu_clamp: f32,
}

/// Output tuple from [`CpuHy4FlashModel::forward_sequence_traced`]: `(logits, last_hidden, per_layer_hidden)`.
pub type Hy4TracedForward = (Vec<f32>, Vec<f32>, Vec<(usize, Vec<f32>)>);

pub struct CpuHy4FlashModel {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub hc_head_fn: Vec<f32>,
    pub hc_head_base: Vec<f32>,
    pub hc_head_scale: Vec<f32>,
    pub layers: Vec<CpuHy4Layer>,
    pub mtp: Option<CpuHy4Mtp>,
}

pub(super) fn cpu_load_hy4_mla(
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    nh: usize,
    is_swa: bool,
    has_idx: bool,
) -> Result<CpuHy4Mla> {
    let pfx = format!("blk.{l}");
    let indexer = if has_idx {
        Some(CpuHy4Indexer {
            attn_k: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
            k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
            comp_val: cpu_load_matrix(gguf, &format!("{pfx}.indexer_compressor_value.weight"))?,
            comp_gate: cpu_load_matrix(gguf, &format!("{pfx}.indexer_compressor_gate.weight"))?,
            comp_ape: read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_ape.weight"))?,
            comp_norm: read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_norm.weight"))?,
            attn_q_b: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_q_b.weight"))?,
            proj: cpu_load_matrix(gguf, &format!("{pfx}.indexer.proj.weight"))?,
        })
    } else {
        None
    };
    Ok(CpuHy4Mla {
        attn_norm: read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?,
        attn_sinks: read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?,
        wq_a: cpu_load_matrix(gguf, &format!("{pfx}.attn_q_a.weight"))?,
        q_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_q_a_norm.weight"))?,
        wq_b: cpu_load_matrix(gguf, &format!("{pfx}.attn_q_b.weight"))?,
        wkv_a_mqa: cpu_load_matrix(gguf, &format!("{pfx}.attn_kv_a_mqa.weight"))?,
        kv_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_kv_a_norm.weight"))?,
        wk_b: cpu_load_3d_slices(gguf, &format!("{pfx}.attn_k_b.weight"))?,
        wv_b: cpu_load_3d_slices(gguf, &format!("{pfx}.attn_v_b.weight"))?,
        wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
        wqkv_gate: cpu_load_matrix(gguf, &format!("{pfx}.attn_gate.weight"))?,
        post_norm: read_f32_vector(gguf, &format!("{pfx}.post_attention_norm.weight"))?,
        indexer,
        n_heads: nh,
        is_swa,
    })
}

pub(super) fn cpu_load_hy4_ffn(
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    is_dense: bool,
) -> Result<CpuHy4Ffn> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let g_info = gguf.tensor_info(&format!("{pfx}.ffn_gate.weight"))?;
        let (inter, _) = g_info.matrix_shape()?;
        return Ok(CpuHy4Ffn::Dense {
            gate: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate.weight"))?,
            up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up.weight"))?,
            down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down.weight"))?,
            inter,
        });
    }
    let g_info = gguf.tensor_info(&format!("{pfx}.ffn_gate_exps.weight"))?;
    let (_, d_ff_exp, _) = g_info.shape_3d()?;
    let sh_info = gguf.tensor_info(&format!("{pfx}.ffn_gate_shexp.weight"))?;
    let (shexp_inter, _) = sh_info.matrix_shape()?;
    Ok(CpuHy4Ffn::LatentMoe {
        gate_inp: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
        exp_probs_b: gguf
            .tensors
            .contains_key(&format!("{pfx}.exp_probs_b.bias"))
            .then(|| read_f32_vector(gguf, &format!("{pfx}.exp_probs_b.bias")))
            .transpose()?,
        routed_down: cpu_load_opt_matrix(gguf, &format!("{pfx}.ffn_routed_down.weight"))?,
        routed_up: cpu_load_opt_matrix(gguf, &format!("{pfx}.ffn_routed_up.weight"))?,
        gate_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_gate_exps.weight"))?,
        up_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_up_exps.weight"))?,
        down_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_down_exps.weight"))?,
        d_ff_exp,
        shexp_gate: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_shexp.weight"))?,
        shexp_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
        shexp_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
        shexp_inter,
    })
}

impl CpuHy4FlashModel {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let hy = &cfg.frontier.hy4;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output =
            cpu_load_opt_matrix(gguf, "output.weight")?.unwrap_or_else(|| token_embd.clone());
        let per_layer_tok_embd = HostEmbeddingTable::load_opt_any(
            gguf,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        )?;
        let hc_head_fn = cpu_load_opt_matrix(gguf, "output_hc_fn.weight")?
            .or(cpu_load_opt_matrix(gguf, "hc_head_fn.weight")?)
            .ok_or_else(|| ModelError::Unsupported("missing output_hc_fn.weight".into()))?;
        let hc_head_base = read_f32_vector(gguf, "output_hc_base.weight")?;
        let hc_head_scale = read_f32_vector(gguf, "output_hc_scale.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let pfx = format!("blk.{l}");
            let nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
            let engram = if hy.engram_layers.contains(&l)
                && gguf
                    .tensors
                    .contains_key(&format!("{pfx}.engram_kv.weight"))
            {
                let kv_info = gguf.tensor_info(&format!("{pfx}.engram_kv.weight"))?;
                let (kv_rows, _) = kv_info.matrix_shape()?;
                Some(CpuHy4Engram {
                    kv: cpu_load_matrix(gguf, &format!("{pfx}.engram_kv.weight"))?,
                    kv_rows,
                    kv_b: read_f32_vector(gguf, &format!("{pfx}.engram_kv_b.weight"))?,
                    gate: cpu_load_matrix(gguf, &format!("{pfx}.engram_gate.weight"))?,
                    lookup_norm: read_f32_vector(
                        gguf,
                        &format!("{pfx}.engram_lookup_norm.weight"),
                    )?,
                    pre_gamma: read_f32_vector(gguf, &format!("{pfx}.engram_pre_gamma.weight"))?,
                    hc_scale: cpu_load_matrix(gguf, &format!("{pfx}.engram_hc_scale.weight"))?,
                })
            } else {
                None
            };
            layers.push(CpuHy4Layer {
                hc_attn_fn: cpu_load_matrix(gguf, &format!("{pfx}.hc_attn_fn.weight"))?,
                hc_attn_base: read_f32_vector(gguf, &format!("{pfx}.hc_attn_base.weight"))?,
                hc_attn_scale: read_f32_vector(gguf, &format!("{pfx}.hc_attn_scale.weight"))?,
                hc_ffn_fn: cpu_load_matrix(gguf, &format!("{pfx}.hc_ffn_fn.weight"))?,
                hc_ffn_base: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_base.weight"))?,
                hc_ffn_scale: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_scale.weight"))?,
                engram,
                mla: cpu_load_hy4_mla(gguf, &cfg, l, nh, is_swa, has_idx)?,
                ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
                ffn: cpu_load_hy4_ffn(gguf, &cfg, l, l < cfg.frontier.n_layer_dense_lead)?,
                ffn_post_norm: read_f32_vector(gguf, &format!("{pfx}.post_ffw_norm.weight"))?,
                swiglu_clamp: hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0),
            });
        }

        let mtp = if hy.has_mtp {
            let ml = cfg.n_layers;
            let pfx = format!("blk.{ml}");
            let mtp_nh = if hy.nextn_head_count > 0 {
                hy.nextn_head_count
            } else {
                cfg.n_heads
            };
            Some(CpuHy4Mtp {
                enorm: read_f32_vector(gguf, &format!("{pfx}.nextn.enorm.weight"))?,
                hnorm: read_f32_vector(gguf, &format!("{pfx}.nextn.hnorm.weight"))?,
                eh_proj: cpu_load_matrix(gguf, &format!("{pfx}.nextn.eh_proj.weight"))?,
                shared_head_norm: read_f32_vector(
                    gguf,
                    &format!("{pfx}.nextn.shared_head_norm.weight"),
                )?,
                mla: cpu_load_hy4_mla(gguf, &cfg, ml, mtp_nh, hy.nextn_is_swa, !hy.nextn_is_swa)?,
                ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
                ffn: cpu_load_hy4_ffn(gguf, &cfg, ml, false)?,
                ffn_post_norm: read_f32_vector(gguf, &format!("{pfx}.post_ffw_norm.weight"))?,
                swiglu_clamp: hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0),
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            per_layer_tok_embd,
            hc_head_fn,
            hc_head_base,
            hc_head_scale,
            layers,
            mtp,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_mla_step(
        &self,
        mla: &CpuHy4Mla,
        cur: &[f32],
        pos: usize,
        kv_hist: &mut Vec<Vec<f32>>,
        idx_raw_hist: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Vec<f32> {
        let hy = &self.cfg.frontier.hy4;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let nh = mla.n_heads;
        let q_lora = hy.q_lora_rank;
        let kv_lora = hy.kv_lora_rank;
        let key_mla = hy.key_length_mla;
        let rdim = self.cfg.frontier.rope_dim;
        let qk_nope = key_mla - rdim;
        let v_mla = hy.value_length_mla;
        let abs_dim = kv_lora + rdim;
        let theta_l = if mla.is_swa {
            hy.rope_freq_base_swa
        } else {
            self.cfg.rope_theta
        };
        let scale = 1.0 / (key_mla as f32).sqrt();

        let qr_raw = cpu_matmul(cur, &mla.wq_a, 1, q_lora, h);
        let qr = cpu_rms_norm(&qr_raw, &mla.q_a_norm, eps);
        let q_all = cpu_matmul(&qr, &mla.wq_b, 1, nh * key_mla, q_lora);

        let mut q_abs = Vec::with_capacity(nh * abs_dim);
        for head in 0..nh {
            let qh = &q_all[head * key_mla..(head + 1) * key_mla];
            let qn = &qh[..qk_nope];
            let mut qp = qh[qk_nope..key_mla].to_vec();
            cpu_rope_ex(&mut qp, pos, rdim, 0, theta_l, false, false, None);
            let qn_abs = cpu_matmul(qn, &mla.wk_b[head], 1, kv_lora, qk_nope);
            q_abs.extend_from_slice(&qn_abs);
            q_abs.extend_from_slice(&qp);
        }

        let kv_a = cpu_matmul(cur, &mla.wkv_a_mqa, 1, abs_dim, h);
        let k_cmpr = cpu_rms_norm(&kv_a[..kv_lora], &mla.kv_a_norm, eps);
        let mut k_pe = kv_a[kv_lora..abs_dim].to_vec();
        cpu_rope_ex(&mut k_pe, pos, rdim, 0, theta_l, false, false, None);
        let mut k_full = Vec::with_capacity(abs_dim);
        k_full.extend_from_slice(&k_cmpr);
        k_full.extend_from_slice(&k_pe);
        kv_hist.push(k_full);

        // Selected positions for attention.
        let win = if mla.is_swa {
            self.cfg.frontier.sliding_window
        } else {
            0
        };
        let positions: Vec<usize> = if let Some(idx_w) = &mla.indexer {
            let idim = hy.indexer_dim;
            let inh = hy.indexer_heads;
            let kpool = hy.indexer_kpool.max(1);
            let mut iq = cpu_matmul(&qr, &idx_w.attn_q_b, 1, inh * idim, q_lora);
            for ih in 0..inh {
                cpu_rope_ex(
                    &mut iq[ih * idim..(ih + 1) * idim],
                    pos,
                    rdim,
                    idim - rdim,
                    theta_l,
                    false,
                    false,
                    None,
                );
            }
            let ik = cpu_rms_norm(
                &cpu_matmul(cur, &idx_w.attn_k, 1, idim, h),
                &idx_w.k_norm,
                eps,
            );
            let iv = cpu_matmul(&ik, &idx_w.comp_val, 1, idim, idim);
            let ig = cpu_matmul(&ik, &idx_w.comp_gate, 1, idim, idim);
            idx_raw_hist.push((iv, ig));

            let n_tok = pos + 1;
            let my_pool = pos / kpool;
            if n_tok <= hy.indexer_top_k || my_pool == 0 {
                (0..=pos).collect()
            } else {
                let mut w_raw = cpu_matmul(cur, &idx_w.proj, 1, inh, h);
                let w_s = 1.0 / ((idim * inh) as f32).sqrt();
                for v in &mut w_raw {
                    *v *= w_s;
                }
                let mut pool_scores = Vec::with_capacity(my_pool);
                for p_idx in 0..my_pool {
                    let mut pooled = vec![0.0f32; idim];
                    for d in 0..idim {
                        let mut mx = f32::NEG_INFINITY;
                        for m in 0..kpool {
                            let lg =
                                idx_raw_hist[p_idx * kpool + m].1[d] + idx_w.comp_ape[m * idim + d];
                            mx = mx.max(lg);
                        }
                        let mut es = 0.0f32;
                        let mut ws = 0.0f32;
                        for m in 0..kpool {
                            let lg =
                                idx_raw_hist[p_idx * kpool + m].1[d] + idx_w.comp_ape[m * idim + d];
                            let ex = (lg - mx).exp();
                            es += ex;
                            ws += ex * idx_raw_hist[p_idx * kpool + m].0[d];
                        }
                        pooled[d] = ws / es;
                    }
                    let mut pn = cpu_rms_norm(&pooled, &idx_w.comp_norm, eps);
                    cpu_rope_ex(
                        &mut pn,
                        p_idx * kpool,
                        rdim,
                        idim - rdim,
                        theta_l,
                        false,
                        false,
                        None,
                    );
                    let mut s_sum = 0.0f32;
                    for ih in 0..inh {
                        let qh = &iq[ih * idim..(ih + 1) * idim];
                        let dot: f32 = qh.iter().zip(pn.iter()).map(|(a, b)| a * b).sum();
                        s_sum += w_raw[ih] * dot.max(0.0);
                    }
                    pool_scores.push((s_sum, p_idx));
                }
                pool_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                let n_top = (hy.indexer_top_k / kpool)
                    .saturating_sub(usize::from(hy.indexer_kpool_select_tail));
                let mut sel = Vec::new();
                for &(_, p_idx) in pool_scores.iter().take(n_top.min(pool_scores.len())) {
                    for m in 0..kpool {
                        sel.push(p_idx * kpool + m);
                    }
                }
                if hy.indexer_kpool_select_tail {
                    for p in (my_pool * kpool)..=pos {
                        sel.push(p);
                    }
                }
                sel
            }
        } else if win > 0 {
            let start = (pos + 1).saturating_sub(win);
            (start..=pos).collect()
        } else {
            (0..=pos).collect()
        };

        let mut attn_latent = vec![0.0f32; nh * kv_lora];
        for head in 0..nh {
            let qh = &q_abs[head * abs_dim..(head + 1) * abs_dim];
            let mut mx = mla.attn_sinks[head];
            let mut logits = Vec::with_capacity(positions.len());
            for &p in &positions {
                let kh = &kv_hist[p];
                let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                mx = mx.max(dot);
                logits.push(dot);
            }
            let mut denom = (mla.attn_sinks[head] - mx).exp();
            let mut probs = Vec::with_capacity(positions.len());
            for lg in logits {
                let ex = (lg - mx).exp();
                denom += ex;
                probs.push(ex);
            }
            for (idx_p, &p) in positions.iter().enumerate() {
                let w = probs[idx_p] / denom;
                let vh = &kv_hist[p][..kv_lora];
                for d in 0..kv_lora {
                    attn_latent[head * kv_lora + d] += w * vh[d];
                }
            }
        }

        let mut attn_v = Vec::with_capacity(nh * v_mla);
        for head in 0..nh {
            let vh = cpu_matmul(
                &attn_latent[head * kv_lora..(head + 1) * kv_lora],
                &mla.wv_b[head],
                1,
                v_mla,
                kv_lora,
            );
            attn_v.extend_from_slice(&vh);
        }
        let gate = cpu_matmul(cur, &mla.wqkv_gate, 1, nh * v_mla, h);
        for (a, &g) in attn_v.iter_mut().zip(gate.iter()) {
            *a *= cpu_sigmoid(g);
        }
        let out = cpu_matmul(&attn_v, &mla.wo, 1, h, nh * v_mla);
        cpu_rms_norm(&out, &mla.post_norm, eps)
    }

    fn cpu_ffn_step(
        &self,
        ffn: &CpuHy4Ffn,
        clamp_limit: f32,
        cur: &[f32],
        post_norm: &[f32],
    ) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let raw = match ffn {
            CpuHy4Ffn::Dense {
                gate,
                up,
                down,
                inter,
            } => {
                let g = cpu_matmul(cur, gate, 1, *inter, h);
                let u = cpu_matmul(cur, up, 1, *inter, h);
                let act = cpu_apply_ffn_act(&self.cfg, &g, &u);
                cpu_matmul(&act, down, 1, h, *inter)
            }
            CpuHy4Ffn::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                d_ff_exp,
                shexp_gate,
                shexp_up,
                shexp_down,
                shexp_inter,
            } => {
                let n_exp = self.cfg.n_experts;
                let k_used = self.cfg.n_experts_used.min(n_exp).max(1);
                let logits = cpu_matmul(cur, gate_inp, 1, n_exp, h);
                let mut scores: Vec<(usize, f32, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &z)| {
                        let s = cpu_sigmoid(z);
                        let b = exp_probs_b.as_ref().map_or(0.0, |v| v[i]);
                        (i, s + b, s)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut top_w: Vec<f32> = scores.iter().take(k_used).map(|x| x.2).collect();
                if self.cfg.frontier.expert_weights_norm {
                    let sum: f32 = top_w.iter().sum();
                    if sum > 0.0 {
                        for w in &mut top_w {
                            *w /= sum;
                        }
                    }
                }
                for w in &mut top_w {
                    *w *= self.cfg.frontier.expert_weights_scale;
                }
                let lat_dim = if routed_down.is_some() {
                    self.cfg.frontier.hy4.expert_latent_length
                } else {
                    h
                };
                let exp_in = if let Some(rd) = routed_down {
                    cpu_matmul(cur, rd, 1, lat_dim, h)
                } else {
                    cur.to_vec()
                };
                let mut lat_out = vec![0.0f32; lat_dim];
                for (ki, &(ei, _, _)) in scores.iter().take(k_used).enumerate() {
                    let g = cpu_matmul(&exp_in, &gate_exps[ei], 1, *d_ff_exp, lat_dim);
                    let u = cpu_matmul(&exp_in, &up_exps[ei], 1, *d_ff_exp, lat_dim);
                    let mut act = Vec::with_capacity(*d_ff_exp);
                    for (&gv, &uv) in g.iter().zip(u.iter()) {
                        let gc = gv.min(clamp_limit);
                        let uc = uv.clamp(-clamp_limit, clamp_limit);
                        let silu = gc / (1.0 + (-gc).exp());
                        act.push(silu * uc);
                    }
                    let d_out = cpu_matmul(&act, &down_exps[ei], 1, lat_dim, *d_ff_exp);
                    for (acc, &dv) in lat_out.iter_mut().zip(d_out.iter()) {
                        *acc += top_w[ki] * dv;
                    }
                }
                let mut routed_full = if let Some(ru) = routed_up {
                    cpu_matmul(&lat_out, ru, 1, h, lat_dim)
                } else {
                    lat_out
                };
                let sg = cpu_matmul(cur, shexp_gate, 1, *shexp_inter, h);
                let su = cpu_matmul(cur, shexp_up, 1, *shexp_inter, h);
                let sact = cpu_apply_ffn_act(&self.cfg, &sg, &su);
                let sd = cpu_matmul(&sact, shexp_down, 1, h, *shexp_inter);
                for (r, &sv) in routed_full.iter_mut().zip(sd.iter()) {
                    *r += sv;
                }
                routed_full
            }
        };
        cpu_rms_norm(&raw, post_norm, eps)
    }

    pub fn forward_sequence(&self, tokens: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let (logits, h, _) = self.forward_sequence_traced(tokens);
        (logits, h)
    }

    pub fn forward_sequence_traced(&self, tokens: &[u32]) -> Hy4TracedForward {
        let h = self.cfg.hidden_size;
        let hy = &self.cfg.frontier.hy4;
        let hc = hy.hc_mult.max(1);
        let eps = self.cfg.rms_norm_eps;
        let mut kv_hists = vec![Vec::new(); self.layers.len()];
        let mut idx_hists = vec![Vec::new(); self.layers.len()];
        let mut last_h_nextn = vec![0.0f32; h];
        let mut last_logits = Vec::new();
        let mut layer_traces = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let emb = &self.token_embd[tok as usize * h..(tok as usize + 1) * h];
            let mut streams = vec![0.0f32; hc * h];
            for s in 0..hc {
                streams[s * h..(s + 1) * h].copy_from_slice(emb);
            }
            let mut e_idx = 0usize;
            for (l, lw) in self.layers.iter().enumerate() {
                if let Some(eng) = &lw.engram {
                    if let Some(ple_tbl) = &self.per_layer_tok_embd {
                        let (ids, valid) =
                            hy4_engram_hash(&self.cfg, e_idx, &tokens[..pos], &[tok], pos);
                        let n_cols = ids.len();
                        let pdim = hy.engram_ple_dim;
                        let ple_rows = ple_tbl.lookup_rows(&ids).unwrap();
                        let mut normed_rows = vec![0.0f32; n_cols * pdim];
                        for c in 0..n_cols {
                            let r = &ple_rows[c * pdim..(c + 1) * pdim];
                            let nrm = cpu_rms_norm(
                                r,
                                &eng.lookup_norm[c * pdim..(c + 1) * pdim],
                                1.1920929e-7,
                            );
                            for d in 0..pdim {
                                normed_rows[c * pdim + d] = nrm[d] * valid[c];
                            }
                        }
                        if valid.iter().any(|&v| v > 0.0) {
                            let kv_proj =
                                cpu_matmul(&normed_rows, &eng.kv, 1, eng.kv_rows, n_cols * pdim);
                            let val_raw: Vec<f32> = kv_proj[hc * h..(hc + 1) * h]
                                .iter()
                                .zip(eng.kv_b[hc * h..(hc + 1) * h].iter())
                                .map(|(a, b)| a + b)
                                .collect();
                            let val = cpu_rms_norm(&val_raw, &eng.pre_gamma, 1.1920929e-7);
                            let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                            for s in 0..hc {
                                let xs = &mut streams[s * h..(s + 1) * h];
                                let ks: Vec<f32> = kv_proj[s * h..(s + 1) * h]
                                    .iter()
                                    .zip(eng.kv_b[s * h..(s + 1) * h].iter())
                                    .map(|(a, b)| a + b)
                                    .collect();
                                let xn = cpu_rms_norm_no_weight(xs, 1.1920929e-7);
                                let kn = cpu_rms_norm_no_weight(&ks, 1.1920929e-7);
                                let eg = &eng.gate[s * h..(s + 1) * h];
                                let dot: f32 = xn
                                    .iter()
                                    .zip(kn.iter())
                                    .zip(eg.iter())
                                    .map(|((a, b), c)| a * b * c)
                                    .sum::<f32>()
                                    * inv_sqrt_h;
                                let g = cpu_sigmoid(dot.abs().max(1e-6).sqrt() * dot.signum());
                                let hcs = &eng.hc_scale[s * h..(s + 1) * h];
                                for d in 0..h {
                                    xs[d] += val[d] * (g + hcs[d]);
                                }
                            }
                        }
                    }
                    e_idx += 1;
                }

                // Attn HC + MLA
                let flat_n = cpu_rms_norm_no_weight(&streams, eps);
                let mix_a = cpu_matmul(&flat_n, &lw.hc_attn_fn, 1, 2 * hc, hc * h);
                let mut cur_a = vec![0.0f32; h];
                let mut post_a = vec![0.0f32; hc];
                for s in 0..hc {
                    let pre = cpu_sigmoid(mix_a[s] * lw.hc_attn_scale[0] + lw.hc_attn_base[s])
                        + hy.hc_eps;
                    post_a[s] =
                        cpu_sigmoid(mix_a[hc + s] * lw.hc_attn_scale[1] + lw.hc_attn_base[hc + s])
                            * hy.hc_magnitude
                            + hy.hc_eps;
                    for d in 0..h {
                        cur_a[d] += pre * streams[s * h + d];
                    }
                }
                let anorm = cpu_rms_norm(&cur_a, &lw.mla.attn_norm, eps);
                let aout =
                    self.cpu_mla_step(&lw.mla, &anorm, pos, &mut kv_hists[l], &mut idx_hists[l]);
                for s in 0..hc {
                    for d in 0..h {
                        streams[s * h + d] += post_a[s] * aout[d];
                    }
                }

                // FFN HC + FFN
                let flat_f = cpu_rms_norm_no_weight(&streams, eps);
                let mix_f = cpu_matmul(&flat_f, &lw.hc_ffn_fn, 1, 2 * hc, hc * h);
                let mut cur_f = vec![0.0f32; h];
                let mut post_f = vec![0.0f32; hc];
                for s in 0..hc {
                    let pre =
                        cpu_sigmoid(mix_f[s] * lw.hc_ffn_scale[0] + lw.hc_ffn_base[s]) + hy.hc_eps;
                    post_f[s] =
                        cpu_sigmoid(mix_f[hc + s] * lw.hc_ffn_scale[1] + lw.hc_ffn_base[hc + s])
                            * hy.hc_magnitude
                            + hy.hc_eps;
                    for d in 0..h {
                        cur_f[d] += pre * streams[s * h + d];
                    }
                }
                let fnorm = cpu_rms_norm(&cur_f, &lw.ffn_norm, eps);
                let fout = self.cpu_ffn_step(&lw.ffn, lw.swiglu_clamp, &fnorm, &lw.ffn_post_norm);
                for s in 0..hc {
                    for d in 0..h {
                        streams[s * h + d] += post_f[s] * fout[d];
                    }
                }
                if pos + 1 == tokens.len() {
                    layer_traces.push((l, streams[..h].to_vec()));
                }
            }

            let flat_h = cpu_rms_norm_no_weight(&streams, eps);
            let mix_h = cpu_matmul(&flat_h, &self.hc_head_fn, 1, hc, hc * h);
            let mut cur_h = vec![0.0f32; h];
            for s in 0..hc {
                let pre = cpu_sigmoid(mix_h[s] * self.hc_head_scale[0] + self.hc_head_base[s])
                    + hy.hc_eps;
                for d in 0..h {
                    cur_h[d] += pre * streams[s * h + d];
                }
            }
            last_h_nextn = cpu_rms_norm(&cur_h, &self.output_norm, eps);
            if pos + 1 == tokens.len() {
                last_logits = cpu_matmul(&last_h_nextn, &self.output, 1, self.cfg.vocab_size, h);
            }
        }
        (last_logits, last_h_nextn, layer_traces)
    }

    pub fn mtp_step(
        &self,
        next_tok: u32,
        prev_h: &[f32],
        pos: usize,
        kv_hist: &mut Vec<Vec<f32>>,
        idx_hist: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Unsupported("missing mtp".into()))?;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let emb = &self.token_embd[next_tok as usize * h..(next_tok as usize + 1) * h];
        let mut eh = cpu_rms_norm(emb, &mtp.enorm, eps);
        eh.extend_from_slice(&cpu_rms_norm(prev_h, &mtp.hnorm, eps));
        let mut cur = cpu_matmul(&eh, &mtp.eh_proj, 1, h, 2 * h);
        let an = cpu_rms_norm(&cur, &mtp.mla.attn_norm, eps);
        let ao = self.cpu_mla_step(&mtp.mla, &an, pos, kv_hist, idx_hist);
        for (c, &a) in cur.iter_mut().zip(ao.iter()) {
            *c += a;
        }
        let fnm = cpu_rms_norm(&cur, &mtp.ffn_norm, eps);
        let fo = self.cpu_ffn_step(&mtp.ffn, mtp.swiglu_clamp, &fnm, &mtp.ffn_post_norm);
        for (c, &f) in cur.iter_mut().zip(fo.iter()) {
            *c += f;
        }
        let next_h = cpu_rms_norm(&cur, &mtp.shared_head_norm, eps);
        let logits = cpu_matmul(&next_h, &self.output, 1, self.cfg.vocab_size, h);
        Ok((logits, next_h))
    }
}
