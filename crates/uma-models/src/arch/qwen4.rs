use uma_gguf::GgufFile;
use uma_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, hyperconn, indexer, norm, rope,
};
use uma_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, add_inplace, compute_ngram_hash_indices, copy_slice,
    cpu_forward_ffn, cpu_l2_norm, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rope_ex, cpu_sigmoid, interleave_pair, load_frontier_ffn_weights,
    load_matrix, load_opt_matrix, load_opt_vec, load_vec, signed_sqrt_dot_gate, split_deltanet_qkv,
    split_interleaved_q_gate,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{LoadOptions, read_f32_vector};

pub struct Qwen4HcMixWeights {
    pub norm: GpuBuffer,
    pub down: WeightMatrix,
    pub up: WeightMatrix,
    pub inject: WeightMatrix,
    pub down_inject: Option<WeightMatrix>,
}

#[allow(clippy::large_enum_variant)]
pub enum Qwen4AttnWeights {
    Linear {
        wqkv: WeightMatrix,
        wqkv_gate: WeightMatrix,
        ssm_beta: WeightMatrix,
        ssm_alpha: WeightMatrix,
        ssm_dt: GpuBuffer,
        ssm_a: GpuBuffer,
        ssm_conv1d: GpuBuffer,
        ssm_norm: GpuBuffer,
        ssm_out: WeightMatrix,
    },
    Qsa {
        wq: WeightMatrix, // interleaved [Q | gate] -> 2 * n_heads * head_dim
        wk: WeightMatrix,
        wv: WeightMatrix,
        wo: WeightMatrix,
        q_norm: GpuBuffer,
        k_norm: GpuBuffer,
        index_q_proj: Option<WeightMatrix>,
        index_k_proj: Option<WeightMatrix>,
        index_q_norm: Option<GpuBuffer>,
        index_k_norm: Option<GpuBuffer>,
    },
}

pub struct Qwen4PleLayerWeights {
    pub key: WeightMatrix,
    pub value: WeightMatrix,
    pub norm_key: GpuBuffer,
    pub norm_query: GpuBuffer,
    pub norm_conv: GpuBuffer,
    pub conv1d: GpuBuffer,
}

pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: FrontierFfnWeights,
    pub ple: Option<Qwen4PleLayerWeights>,
}

pub struct Qwen4MtpWeights {
    pub enorm: GpuBuffer,
    pub hnorm: GpuBuffer,
    pub eh_proj: WeightMatrix,
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: FrontierFfnWeights,
}

pub struct Qwen4Weights {
    pub layers: Vec<Qwen4LayerWeights>,
    pub per_layer_tok_embd: Option<WeightMatrix>,
    pub hc_head_norm: GpuBuffer,
    pub hc_head_down: WeightMatrix,
    pub hc_head_up: WeightMatrix,
    pub mtp: Option<Qwen4MtpWeights>,
}

impl Qwen4Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.hc_head_norm.byte_len() as u64
            + self.hc_head_down.gpu_bytes()
            + self.hc_head_up.gpu_bytes();
        if let Some(ple) = &self.per_layer_tok_embd {
            total += ple.gpu_bytes();
        }
        for l in &self.layers {
            total += l.ffn.gpu_bytes(n_experts_used);
            match &l.attn {
                Qwen4AttnWeights::Linear {
                    wqkv,
                    wqkv_gate,
                    ssm_beta,
                    ssm_alpha,
                    ssm_out,
                    ..
                } => {
                    total += wqkv.gpu_bytes()
                        + wqkv_gate.gpu_bytes()
                        + ssm_beta.gpu_bytes()
                        + ssm_alpha.gpu_bytes()
                        + ssm_out.gpu_bytes();
                }
                Qwen4AttnWeights::Qsa {
                    wq,
                    wk,
                    wv,
                    wo,
                    index_q_proj,
                    index_k_proj,
                    ..
                } => {
                    total += wq.gpu_bytes() + wk.gpu_bytes() + wv.gpu_bytes() + wo.gpu_bytes();
                    if let Some(iq) = index_q_proj {
                        total += iq.gpu_bytes();
                    }
                    if let Some(ik) = index_k_proj {
                        total += ik.gpu_bytes();
                    }
                }
            }
        }
        total
    }
}

fn load_hc_mix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    prefix: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4HcMixWeights> {
    Ok(Qwen4HcMixWeights {
        norm: load_vec(dev, gguf, &format!("{prefix}_norm.weight"), bytes)?,
        down: load_matrix(dev, gguf, &format!("{prefix}_down.weight"), opts, bytes)?,
        up: load_matrix(dev, gguf, &format!("{prefix}_up.weight"), opts, bytes)?,
        inject: load_matrix(dev, gguf, &format!("{prefix}_inject.weight"), opts, bytes)?,
        down_inject: load_opt_matrix(
            dev,
            gguf,
            &format!("{prefix}_down_inject.weight"),
            opts,
            bytes,
        )?,
    })
}

fn load_qsa_layer(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4AttnWeights> {
    Ok(Qwen4AttnWeights::Qsa {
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
        index_q_proj: load_opt_matrix(
            dev,
            gguf,
            &format!("blk.{l}.attn_indexer_q.weight"),
            opts,
            bytes,
        )?,
        index_k_proj: load_opt_matrix(
            dev,
            gguf,
            &format!("blk.{l}.attn_indexer_k.weight"),
            opts,
            bytes,
        )?,
        index_q_norm: load_opt_vec(
            dev,
            gguf,
            &format!("blk.{l}.attn_indexer_q_norm.weight"),
            bytes,
        )?,
        index_k_norm: load_opt_vec(
            dev,
            gguf,
            &format!("blk.{l}.attn_indexer_k_norm.weight"),
            bytes,
        )?,
    })
}

pub fn load_qwen4_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    let q4 = &cfg.frontier.qwen4;
    let interval = q4.full_attention_interval.max(1);
    let per_layer_tok_embd = load_opt_matrix(dev, gguf, "per_layer_tok_embd.weight", opts, bytes)?;
    let hc_head_norm = load_vec(dev, gguf, "hc_head_norm.weight", bytes)?;
    let hc_head_down = load_matrix(dev, gguf, "hc_head_down.weight", opts, bytes)?;
    let hc_head_up = load_matrix(dev, gguf, "hc_head_up.weight", opts, bytes)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let attn_hc = load_hc_mix(dev, gguf, &format!("blk.{l}.hc_attn"), opts, bytes)?;
        let ffn_hc = load_hc_mix(dev, gguf, &format!("blk.{l}.hc_ffn"), opts, bytes)?;
        let is_recr = (l + 1) % interval != 0;
        let attn = if is_recr {
            Qwen4AttnWeights::Linear {
                wqkv: load_matrix(dev, gguf, &format!("blk.{l}.attn_qkv.weight"), opts, bytes)?,
                wqkv_gate: load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_gate.weight"),
                    opts,
                    bytes,
                )?,
                ssm_beta: load_matrix(dev, gguf, &format!("blk.{l}.ssm_beta.weight"), opts, bytes)?,
                ssm_alpha: load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{l}.ssm_alpha.weight"),
                    opts,
                    bytes,
                )?,
                ssm_dt: load_vec(dev, gguf, &format!("blk.{l}.ssm_dt.bias"), bytes)?,
                ssm_a: load_vec(dev, gguf, &format!("blk.{l}.ssm_a"), bytes)?,
                ssm_conv1d: load_vec(dev, gguf, &format!("blk.{l}.ssm_conv1d.weight"), bytes)?,
                ssm_norm: load_vec(dev, gguf, &format!("blk.{l}.ssm_norm.weight"), bytes)?,
                ssm_out: load_matrix(dev, gguf, &format!("blk.{l}.ssm_out.weight"), opts, bytes)?,
            }
        } else {
            load_qsa_layer(dev, gguf, l, opts, bytes)?
        };
        let ple = if q4.ple_layers.contains(&l) {
            Some(Qwen4PleLayerWeights {
                key: load_matrix(dev, gguf, &format!("blk.{l}.ple_key.weight"), opts, bytes)?,
                value: load_matrix(dev, gguf, &format!("blk.{l}.ple_value.weight"), opts, bytes)?,
                norm_key: load_vec(dev, gguf, &format!("blk.{l}.ple_norm_key.weight"), bytes)?,
                norm_query: load_vec(dev, gguf, &format!("blk.{l}.ple_norm_query.weight"), bytes)?,
                norm_conv: load_vec(dev, gguf, &format!("blk.{l}.ple_norm_conv.weight"), bytes)?,
                conv1d: load_vec(dev, gguf, &format!("blk.{l}.ple_conv1d.weight"), bytes)?,
            })
        } else {
            None
        };
        let ffn = load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?;
        layers.push(Qwen4LayerWeights {
            attn_hc,
            attn,
            ffn_hc,
            ffn,
            ple,
        });
    }

    let mtp = if q4.has_mtp {
        let l = cfg.n_layers;
        Some(Qwen4MtpWeights {
            enorm: load_vec(dev, gguf, &format!("blk.{l}.nextn.enorm.weight"), bytes)?,
            hnorm: load_vec(dev, gguf, &format!("blk.{l}.nextn.hnorm.weight"), bytes)?,
            eh_proj: load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.nextn.eh_proj.weight"),
                opts,
                bytes,
            )?,
            attn_hc: load_hc_mix(dev, gguf, &format!("blk.{l}.hc_attn"), opts, bytes)?,
            attn: load_qsa_layer(dev, gguf, l, opts, bytes)?,
            ffn_hc: load_hc_mix(dev, gguf, &format!("blk.{l}.hc_ffn"), opts, bytes)?,
            ffn: load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?,
        })
    } else {
        None
    };

    Ok(Qwen4Weights {
        layers,
        per_layer_tok_embd,
        hc_head_norm,
        hc_head_down,
        hc_head_up,
        mtp,
    })
}

fn gpu_hc_mix(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    norm_w: &GpuBuffer,
    down: &WeightMatrix,
    up: &WeightMatrix,
    inject_w: Option<(&WeightMatrix, Option<&WeightMatrix>)>,
    cur_out: &GpuBuffer,
    inject_out: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    partial: &GpuBuffer,
) {
    let norm_buf = dev.empty_f32(batch * hc * h);
    norm::rms_norm(dev, streams, norm_w, &norm_buf, batch * hc, h, eps);
    activation::scale_inplace(dev, &norm_buf, batch * hc * h, 1.0 / (hc as f32));

    let down_buf = dev.empty_f32(batch * down.rows());
    down.linear(dev, &norm_buf, &down_buf, partial, batch);
    activation::silu_inplace(dev, &down_buf, batch * down.rows());

    let gate_logits = dev.empty_f32(batch * hc);
    up.linear(dev, &down_buf, &gate_logits, partial, batch);
    hyperconn::qwen4_hc_collapse(dev, streams, &gate_logits, cur_out, batch, hc, h);

    if let (Some((inj, down_inj)), Some(inj_out)) = (inject_w, inject_out) {
        if let Some(di) = down_inj {
            let inj_d = dev.empty_f32(batch * di.rows());
            di.linear(dev, &norm_buf, &inj_d, partial, batch);
            activation::silu_inplace(dev, &inj_d, batch * di.rows());
            inj.linear(dev, &inj_d, inj_out, partial, batch);
        } else {
            inj.linear(dev, &norm_buf, inj_out, partial, batch);
        }
    }
}

fn gpu_run_qsa_layer(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    layer_idx: usize,
    qsa: &Qwen4AttnWeights,
    cur: &GpuBuffer,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let Qwen4AttnWeights::Qsa {
        wq,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        index_q_proj,
        index_k_proj,
        index_q_norm,
        index_k_norm,
    } = qsa
    else {
        unreachable!();
    };
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let q4 = &cfg.frontier.qwen4;
    let rot_dim = cfg.frontier.rope_dim;

    // 1. Project Q_full (interleaved [Q_head | gate_head] of dim 2*hd), K, V — split 100% on GPU
    wq.linear(dev, cur, &scratch.q, &scratch.partial_scratch, batch);
    wk.linear(dev, cur, &scratch.k, &scratch.partial_scratch, batch);
    wv.linear(dev, cur, &scratch.v, &scratch.partial_scratch, batch);

    let q_buf = dev.empty_f32(batch * nh * hd);
    let gate_buf = dev.empty_f32(batch * nh * hd);
    split_interleaved_q_gate(dev, &scratch.q, &q_buf, &gate_buf, batch * nh * hd, hd);

    let mut rcfg = rope::RopeConfig::standard(hd, cfg.rope_theta, cfg.rope_neox);
    rcfg.rot_dim = rot_dim;
    rope::fused_rope_kv_write_ex(
        dev,
        &q_buf,
        &scratch.k,
        &scratch.v,
        Some(q_norm),
        Some(k_norm),
        &seq.gpu_table,
        &kv.k_layers[layer_idx],
        &kv.v_layers[layer_idx],
        start_pos,
        batch,
        nh,
        nkv,
        hd,
        kv.config.block_size,
        kv.layer_row_strides[layer_idx],
        eps,
        kv.config.dtype.is_q8(),
        rcfg,
    );

    let scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());

    // 2. Optional QSA Pooled Block Indexer + Sparse FlashAttention
    if let (Some(iq_proj), Some(ik_proj)) = (index_q_proj, index_k_proj) {
        let n_idx_h = q4.qsa_indexer_heads;
        let idx_dim = q4.qsa_indexer_dim;
        let ratio = q4.qsa_compress_ratio.max(1);
        let top_k = q4.qsa_top_k.max(ratio);
        let max_len = kv.config.max_blocks * kv.config.block_size;

        let iq_buf = dev.empty_f32(batch * n_idx_h * idx_dim);
        let ik_batch = dev.empty_f32(batch * idx_dim);
        iq_proj.linear(dev, cur, &iq_buf, &scratch.partial_scratch, batch);
        ik_proj.linear(dev, cur, &ik_batch, &scratch.partial_scratch, batch);
        if let Some(iqn) = index_q_norm {
            let tmp = dev.empty_f32(batch * n_idx_h * idx_dim);
            norm::rms_norm(dev, &iq_buf, iqn, &tmp, batch * n_idx_h, idx_dim, eps);
            copy_slice(dev, &tmp, &iq_buf, 0, 0, batch * n_idx_h * idx_dim);
        }
        if let Some(ikn) = index_k_norm {
            let tmp = dev.empty_f32(batch * idx_dim);
            norm::rms_norm(dev, &ik_batch, ikn, &tmp, batch, idx_dim, eps);
            copy_slice(dev, &tmp, &ik_batch, 0, 0, batch * idx_dim);
        }

        let ik_raw = seq
            .indexer_k_raw
            .entry(layer_idx)
            .or_insert_with(|| dev.zeros_f32(max_len * idx_dim))
            .clone();
        copy_slice(
            dev,
            &ik_batch,
            &ik_raw,
            0,
            start_pos * idx_dim,
            batch * idx_dim,
        );

        let total_tokens = start_pos + batch;
        let n_pools = total_tokens / ratio;
        let max_pools = max_len.div_ceil(ratio).max(1);
        let ik_pool = seq
            .indexer_k_pool
            .entry(layer_idx)
            .or_insert_with(|| dev.zeros_f32(max_pools * idx_dim))
            .clone();
        let done = *seq.indexer_k_pooled_blocks.get(&layer_idx).unwrap_or(&0);
        if n_pools > done {
            indexer::qsa_pool_keys(dev, &ik_raw, &ik_pool, done, n_pools - done, ratio, idx_dim);
            seq.indexer_k_pooled_blocks.insert(layer_idx, n_pools);
        }

        let scores = if n_pools > 0 {
            let sbuf = dev.empty_f32(batch * n_pools);
            indexer::qsa_score_blocks(
                dev, &iq_buf, &ik_pool, &sbuf, batch, start_pos, n_idx_h, idx_dim, n_pools, ratio,
            );
            dev.read_f32(&sbuf)?
        } else {
            Vec::new()
        };

        let n_top_pools = (top_k / ratio).max(1);
        let max_sel = (n_top_pools * ratio + ratio).min(total_tokens).max(1);
        let mut sel_pos = vec![0u32; batch * max_sel];
        let mut sel_cnt = vec![0u32; batch];

        for t in 0..batch {
            let pos_q = start_pos + t;
            let row_start = t * max_sel;
            let mut chosen = Vec::new();
            if n_pools > 0 {
                let row_scores = &scores[t * n_pools..(t + 1) * n_pools];
                for p in indexer::select_top_k_indices(row_scores, n_top_pools) {
                    for r in 0..ratio {
                        let p_idx = p * ratio + r;
                        if p_idx <= pos_q {
                            chosen.push(p_idx as u32);
                        }
                    }
                }
            }
            // Tail pin: unpooled tail tokens plus always the newest positions up to pos_q
            let tail_start = n_pools * ratio;
            for p_idx in tail_start..=pos_q {
                let u = p_idx as u32;
                if !chosen.contains(&u) {
                    chosen.push(u);
                }
            }
            chosen.sort_unstable();
            let c = chosen.len().min(max_sel);
            sel_cnt[t] = c as u32;
            sel_pos[row_start..row_start + c].copy_from_slice(&chosen[..c]);
        }

        let g_sel = dev.create_u32(&sel_pos);
        let g_cnt = dev.create_u32(&sel_cnt);
        attention::sparse_flash_attention(
            dev,
            &q_buf,
            &seq.gpu_table,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            &g_sel,
            &g_cnt,
            &scratch.attn_out,
            batch,
            nh,
            nkv,
            1,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[layer_idx],
            max_sel,
            kv.config.dtype.is_q8(),
            attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: None,
            },
        );
    } else {
        attention::flash_attention_ex(
            dev,
            &q_buf,
            &seq.gpu_table,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            &scratch.attn_out,
            start_pos,
            batch,
            nh,
            nkv,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[layer_idx],
            kv.config.dtype.is_q8(),
            attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: None,
            },
        );
    }

    // 3. Gate with sigmoid(gate) -> wo
    activation::sigmoid_mul(
        dev,
        &scratch.attn_out,
        &gate_buf,
        &scratch.attn_out,
        batch * nh * hd,
    );
    wo.linear(
        dev,
        &scratch.attn_out,
        &scratch.ffn_out,
        &scratch.partial_scratch,
        batch,
    );
    Ok(())
}

pub fn gpu_forward_qwen4(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult;
    let eps = cfg.rms_norm_eps;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let prev_hist = seq.token_history.clone();
    let tok_buf = dev.create_u32(tokens);
    let base_emb = dev.empty_f32(batch * h);
    token_embd.embed_gather(dev, &tok_buf, &base_emb, batch);
    hyperconn::hc_expand_init(dev, &base_emb, &scratch.residual, batch, hc, h);

    // Precompute PLE n-gram table lookup once if model has PLE layers
    let ple_emb_opt = if !q4.ple_layers.is_empty()
        && let Some(ple_table) = &weights.per_layer_tok_embd
    {
        let idx = compute_ngram_hash_indices(
            &prev_hist,
            tokens,
            None,
            q4.ple_ngram_size,
            q4.ple_n_heads,
            q4.ple_heads_per_ngram,
            &q4.ple_multipliers,
            &q4.ple_vocab_sizes,
            &q4.ple_offsets,
            q4.ple_eos_token,
        );
        let row_dim = ple_table.cols();
        let g_idx = dev.create_u32(&idx);
        let gathered = dev.empty_f32(batch * q4.ple_n_heads * row_dim);
        ple_table.embed_gather(dev, &g_idx, &gathered, batch * q4.ple_n_heads);
        Some(gathered)
    } else {
        None
    };

    let cur = dev.empty_f32(batch * h);
    let inject_logits = dev.empty_f32(batch * hc);
    let block_out = dev.empty_f32(batch * h);

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        // Optional PLE injection before HC attention mix
        if let (Some(ple_w), Some(ple_emb)) = (&layer.ple, &ple_emb_opt) {
            let hc_dim = hc * h;
            let key_buf = dev.empty_f32(batch * hc_dim);
            let val_buf = dev.empty_f32(batch * h);
            ple_w
                .key
                .linear(dev, ple_emb, &key_buf, &scratch.partial_scratch, batch);
            ple_w
                .value
                .linear(dev, ple_emb, &val_buf, &scratch.partial_scratch, batch);

            let key_norm = dev.empty_f32(batch * hc_dim);
            let qry_norm = dev.empty_f32(batch * hc_dim);
            norm::rms_norm(
                dev,
                &key_buf,
                &ple_w.norm_key,
                &key_norm,
                batch * hc,
                h,
                eps,
            );
            norm::rms_norm(
                dev,
                &scratch.residual,
                &ple_w.norm_query,
                &qry_norm,
                batch * hc,
                h,
                eps,
            );

            // Compute signed-sqrt dot gate across `h` 100% on GPU
            let gated_gpu = dev.empty_f32(batch * hc_dim);
            signed_sqrt_dot_gate(
                dev, &qry_norm, &key_norm, None, &val_buf, &gated_gpu, batch, hc, h, false,
            );
            let conv_in = dev.empty_f32(batch * hc_dim);
            norm::rms_norm(
                dev,
                &gated_gpu,
                &ple_w.norm_conv,
                &conv_in,
                batch * hc,
                h,
                eps,
            );

            let dil = q4.ple_ngram_size.max(1);
            let kern = q4.ple_conv_kernel.max(1);
            let hist = (kern - 1) * dil;
            let ple_slot = 10_000 + l_idx;
            let pstate = seq
                .conv_states
                .entry(ple_slot)
                .or_insert_with(|| dev.zeros_f32(hist.max(1) * hc_dim))
                .clone();
            let conv_out = dev.empty_f32(batch * hc_dim);
            deltanet::ssm_conv1d(
                dev,
                &conv_in,
                &pstate,
                &ple_w.conv1d,
                &conv_out,
                batch,
                hc_dim,
                kern,
                dil,
                true,
            );
            add_inplace(dev, &scratch.residual, &gated_gpu, batch * hc_dim);
            add_inplace(dev, &scratch.residual, &conv_out, batch * hc_dim);
        }

        // 1. Attn HC mix
        gpu_hc_mix(
            dev,
            &scratch.residual,
            &layer.attn_hc.norm,
            &layer.attn_hc.down,
            &layer.attn_hc.up,
            Some((&layer.attn_hc.inject, layer.attn_hc.down_inject.as_ref())),
            &cur,
            Some(&inject_logits),
            batch,
            hc,
            h,
            eps,
            &scratch.partial_scratch,
        );

        match &layer.attn {
            Qwen4AttnWeights::Linear {
                wqkv,
                wqkv_gate,
                ssm_beta,
                ssm_alpha,
                ssm_dt,
                ssm_a,
                ssm_conv1d,
                ssm_norm,
                ssm_out,
            } => {
                let dk = q4.ssm_d_k;
                let dv = q4.ssm_d_v;
                let nkh = q4.ssm_k_heads;
                let nvh = q4.ssm_v_heads;
                let conv_ch = dk * nkh * 2 + dv * nvh;
                let val_dim = dv * nvh;
                let d_conv = q4.ssm_d_conv;

                let qkv_raw = dev.empty_f32(batch * conv_ch);
                let z_buf = dev.empty_f32(batch * val_dim);
                let beta_raw = dev.empty_f32(batch * nvh);
                let alpha_raw = dev.empty_f32(batch * nvh);

                wqkv.linear(dev, &cur, &qkv_raw, &scratch.partial_scratch, batch);
                wqkv_gate.linear(dev, &cur, &z_buf, &scratch.partial_scratch, batch);
                ssm_beta.linear(dev, &cur, &beta_raw, &scratch.partial_scratch, batch);
                ssm_alpha.linear(dev, &cur, &alpha_raw, &scratch.partial_scratch, batch);

                let beta_buf = dev.empty_f32(batch * nvh);
                let g_buf = dev.empty_f32(batch * nvh);
                deltanet::deltanet_gates(
                    dev, &alpha_raw, &beta_raw, ssm_dt, ssm_a, &beta_buf, &g_buf, batch, nvh,
                );

                let cstate = seq
                    .conv_states
                    .entry(l_idx)
                    .or_insert_with(|| dev.zeros_f32((d_conv - 1).max(1) * conv_ch))
                    .clone();
                let conv_out = dev.empty_f32(batch * conv_ch);
                deltanet::ssm_conv1d(
                    dev, &qkv_raw, &cstate, ssm_conv1d, &conv_out, batch, conv_ch, d_conv, 1, true,
                );

                // Split conv_out [batch, conv_ch] -> q, k, v 100% on GPU
                let qg = dev.empty_f32(batch * nkh * dk);
                let kg = dev.empty_f32(batch * nkh * dk);
                let vg = dev.empty_f32(batch * val_dim);
                split_deltanet_qkv(dev, &conv_out, &qg, &kg, &vg, batch, nkh * dk, val_dim);
                let qn = dev.empty_f32(batch * nkh * dk);
                let kn = dev.empty_f32(batch * nkh * dk);
                norm::l2_norm_rows(dev, &qg, &qn, batch * nkh, dk, eps);
                norm::l2_norm_rows(dev, &kg, &kn, batch * nkh, dk, eps);

                let sstate = seq
                    .ssm_states
                    .entry(l_idx)
                    .or_insert_with(|| dev.zeros_f32(nvh * dk * dv))
                    .clone();
                let raw_out = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_step(
                    dev,
                    &qn,
                    &kn,
                    &vg,
                    &beta_buf,
                    &g_buf,
                    &sstate,
                    &raw_out,
                    batch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    1.0 / (dk as f32).sqrt(),
                );

                let gated_out = dev.empty_f32(batch * nvh * dv);
                norm::gated_rms_norm(
                    dev,
                    &raw_out,
                    ssm_norm,
                    &z_buf,
                    &gated_out,
                    batch * nvh,
                    dv,
                    eps,
                );
                ssm_out.linear(dev, &gated_out, &block_out, &scratch.partial_scratch, batch);
            }
            Qwen4AttnWeights::Qsa { .. } => {
                gpu_run_qsa_layer(
                    dev,
                    cfg,
                    l_idx,
                    &layer.attn,
                    &cur,
                    kv,
                    seq,
                    start_pos,
                    batch,
                    scratch,
                )?;
                copy_slice(dev, &scratch.ffn_out, &block_out, 0, 0, batch * h);
            }
        }

        hyperconn::qwen4_hc_inject(
            dev,
            &scratch.residual,
            &block_out,
            &inject_logits,
            batch,
            hc,
            h,
        );

        // 2. FFN HC mix + FFN + HC inject
        gpu_hc_mix(
            dev,
            &scratch.residual,
            &layer.ffn_hc.norm,
            &layer.ffn_hc.down,
            &layer.ffn_hc.up,
            Some((&layer.ffn_hc.inject, layer.ffn_hc.down_inject.as_ref())),
            &cur,
            Some(&inject_logits),
            batch,
            hc,
            h,
            eps,
            &scratch.partial_scratch,
        );
        crate::arch::gpu_forward_ffn(dev, cfg, &layer.ffn, &cur, None, &block_out, batch, scratch)?;
        hyperconn::qwen4_hc_inject(
            dev,
            &scratch.residual,
            &block_out,
            &inject_logits,
            batch,
            hc,
            h,
        );
    }

    // Save full residual streams for last token (for optional MTP head)
    let res_host = dev.read_f32(&scratch.residual)?;
    let last_hc_state = res_host[(batch - 1) * hc * h..batch * hc * h].to_vec();

    // Final HC head collapse -> logits for last token
    let last_streams = dev.create_f32(&last_hc_state);
    let head_cur = dev.empty_f32(h);
    gpu_hc_mix(
        dev,
        &last_streams,
        &weights.hc_head_norm,
        &weights.hc_head_down,
        &weights.hc_head_up,
        None,
        &head_cur,
        None,
        1,
        hc,
        h,
        eps,
        &scratch.partial_scratch,
    );
    output_head.linear(dev, &head_cur, &scratch.logits, &scratch.partial_scratch, 1);

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    let logits = dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec();
    Ok((logits, last_hc_state))
}

pub fn gpu_forward_qwen4_mtp(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    output_head: &WeightMatrix,
    next_token: u32,
    prev_h_streams: &[f32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| ModelError::Unsupported("qwen4 model has no MTP head".into()))?;
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult;
    let eps = cfg.rms_norm_eps;
    kv.ensure_capacity(dev, seq, pos + 1)?;

    let tok_buf = dev.create_u32(&[next_token]);
    let tok_e = dev.empty_f32(h);
    token_embd.embed_gather(dev, &tok_buf, &tok_e, 1);

    let e_norm = dev.empty_f32(h);
    norm::rms_norm(dev, &tok_e, &mtp.enorm, &e_norm, 1, h, eps);
    let h_in = dev.create_f32(prev_h_streams);
    let h_norm = dev.empty_f32(hc * h);
    norm::rms_norm(dev, &h_in, &mtp.hnorm, &h_norm, hc, h, eps);

    // Broadcast e_norm across hc streams & concatenate [e_norm; h_norm] along 2*h on GPU
    let e_broad = dev.empty_f32(hc * h);
    hyperconn::hc_expand_init(dev, &e_norm, &e_broad, 1, hc, h);
    let g_concat = dev.empty_f32(hc * 2 * h);
    interleave_pair(dev, &e_broad, &h_norm, &g_concat, hc, h);
    mtp.eh_proj.linear(
        dev,
        &g_concat,
        &scratch.residual,
        &scratch.partial_scratch,
        hc,
    );

    let cur = dev.empty_f32(h);
    let inject = dev.empty_f32(hc);
    let block_out = dev.empty_f32(h);

    gpu_hc_mix(
        dev,
        &scratch.residual,
        &mtp.attn_hc.norm,
        &mtp.attn_hc.down,
        &mtp.attn_hc.up,
        Some((&mtp.attn_hc.inject, mtp.attn_hc.down_inject.as_ref())),
        &cur,
        Some(&inject),
        1,
        hc,
        h,
        eps,
        &scratch.partial_scratch,
    );
    gpu_run_qsa_layer(
        dev,
        cfg,
        cfg.n_layers,
        &mtp.attn,
        &cur,
        kv,
        seq,
        pos,
        1,
        scratch,
    )?;
    hyperconn::qwen4_hc_inject(dev, &scratch.residual, &scratch.ffn_out, &inject, 1, hc, h);

    gpu_hc_mix(
        dev,
        &scratch.residual,
        &mtp.ffn_hc.norm,
        &mtp.ffn_hc.down,
        &mtp.ffn_hc.up,
        Some((&mtp.ffn_hc.inject, mtp.ffn_hc.down_inject.as_ref())),
        &cur,
        Some(&inject),
        1,
        hc,
        h,
        eps,
        &scratch.partial_scratch,
    );
    crate::arch::gpu_forward_ffn(dev, cfg, &mtp.ffn, &cur, None, &block_out, 1, scratch)?;
    hyperconn::qwen4_hc_inject(dev, &scratch.residual, &block_out, &inject, 1, hc, h);

    let out_streams = dev.read_f32(&scratch.residual)?[..hc * h].to_vec();
    let head_cur = dev.empty_f32(h);
    gpu_hc_mix(
        dev,
        &scratch.residual,
        &weights.hc_head_norm,
        &weights.hc_head_down,
        &weights.hc_head_up,
        None,
        &head_cur,
        None,
        1,
        hc,
        h,
        eps,
        &scratch.partial_scratch,
    );
    output_head.linear(dev, &head_cur, &scratch.logits, &scratch.partial_scratch, 1);
    let logits = dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec();
    Ok((logits, out_streams))
}

// ---------- CPU Reference for Qwen 4 ----------

pub struct CpuQwen4HcMix {
    norm: Vec<f32>,
    down: Vec<f32>,
    down_rows: usize,
    up: Vec<f32>,
    inject: Vec<f32>,
    down_inject: Option<(Vec<f32>, usize)>,
}

pub enum CpuQwen4Attn {
    Linear {
        wqkv: Vec<f32>,
        wqkv_gate: Vec<f32>,
        ssm_beta: Vec<f32>,
        ssm_alpha: Vec<f32>,
        ssm_dt: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_conv1d: Vec<f32>,
        ssm_norm: Vec<f32>,
        ssm_out: Vec<f32>,
    },
    Qsa {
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
    },
}

pub struct CpuQwen4Ple {
    key: Vec<f32>,
    value: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

pub struct CpuQwen4Layer {
    attn_hc: CpuQwen4HcMix,
    attn: CpuQwen4Attn,
    ffn_hc: CpuQwen4HcMix,
    ffn: CpuFrontierFfn,
    ple: Option<CpuQwen4Ple>,
}

pub struct CpuQwen4Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output: Vec<f32>,
    pub per_layer_tok_embd: Option<(Vec<f32>, usize)>,
    pub hc_head_norm: Vec<f32>,
    pub hc_head_down: Vec<f32>,
    pub hc_head_down_rows: usize,
    pub hc_head_up: Vec<f32>,
    pub layers: Vec<CpuQwen4Layer>,
    pub mtp: Option<CpuQwen4Mtp>,
}

pub struct CpuQwen4Mtp {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Vec<f32>,
    attn_hc: CpuQwen4HcMix,
    attn: CpuQwen4Attn,
    ffn_hc: CpuQwen4HcMix,
    ffn: CpuFrontierFfn,
}

fn cpu_load_hc_mix(gguf: &GgufFile, prefix: &str) -> Result<CpuQwen4HcMix> {
    let down_name = format!("{prefix}_down.weight");
    let (down_rows, _) = gguf.tensor_info(&down_name)?.matrix_shape()?;
    let down_inject = if gguf
        .tensors
        .contains_key(&format!("{prefix}_down_inject.weight"))
    {
        let name = format!("{prefix}_down_inject.weight");
        let (r, _) = gguf.tensor_info(&name)?.matrix_shape()?;
        Some((cpu_load_matrix(gguf, &name)?, r))
    } else {
        None
    };
    Ok(CpuQwen4HcMix {
        norm: read_f32_vector(gguf, &format!("{prefix}_norm.weight"))?,
        down: cpu_load_matrix(gguf, &down_name)?,
        down_rows,
        up: cpu_load_matrix(gguf, &format!("{prefix}_up.weight"))?,
        inject: cpu_load_matrix(gguf, &format!("{prefix}_inject.weight"))?,
        down_inject,
    })
}

fn cpu_load_qsa(gguf: &GgufFile, l: usize) -> Result<CpuQwen4Attn> {
    Ok(CpuQwen4Attn::Qsa {
        wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
        wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
        wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
        wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
        q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
        k_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
        index_q_proj: cpu_load_opt_matrix(gguf, &format!("blk.{l}.attn_indexer_q.weight"))?,
        index_k_proj: cpu_load_opt_matrix(gguf, &format!("blk.{l}.attn_indexer_k.weight"))?,
        index_q_norm: if gguf
            .tensors
            .contains_key(&format!("blk.{l}.attn_indexer_q_norm.weight"))
        {
            Some(read_f32_vector(
                gguf,
                &format!("blk.{l}.attn_indexer_q_norm.weight"),
            )?)
        } else {
            None
        },
        index_k_norm: if gguf
            .tensors
            .contains_key(&format!("blk.{l}.attn_indexer_k_norm.weight"))
        {
            Some(read_f32_vector(
                gguf,
                &format!("blk.{l}.attn_indexer_k_norm.weight"),
            )?)
        } else {
            None
        },
    })
}

impl CpuQwen4Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let q4 = &cfg.frontier.qwen4;
        let interval = q4.full_attention_interval.max(1);
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let per_layer_tok_embd = if gguf.tensors.contains_key("per_layer_tok_embd.weight") {
            let (_, cols) = gguf
                .tensor_info("per_layer_tok_embd.weight")?
                .matrix_shape()?;
            Some((cpu_load_matrix(gguf, "per_layer_tok_embd.weight")?, cols))
        } else {
            None
        };
        let hc_head_norm = read_f32_vector(gguf, "hc_head_norm.weight")?;
        let (hc_head_down_rows, _) = gguf.tensor_info("hc_head_down.weight")?.matrix_shape()?;
        let hc_head_down = cpu_load_matrix(gguf, "hc_head_down.weight")?;
        let hc_head_up = cpu_load_matrix(gguf, "hc_head_up.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let is_recr = (l + 1) % interval != 0;
            let attn = if is_recr {
                CpuQwen4Attn::Linear {
                    wqkv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_qkv.weight"))?,
                    wqkv_gate: cpu_load_matrix(gguf, &format!("blk.{l}.attn_gate.weight"))?,
                    ssm_beta: cpu_load_matrix(gguf, &format!("blk.{l}.ssm_beta.weight"))?,
                    ssm_alpha: cpu_load_matrix(gguf, &format!("blk.{l}.ssm_alpha.weight"))?,
                    ssm_dt: read_f32_vector(gguf, &format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_a: read_f32_vector(gguf, &format!("blk.{l}.ssm_a"))?,
                    ssm_conv1d: read_f32_vector(gguf, &format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_norm: read_f32_vector(gguf, &format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: cpu_load_matrix(gguf, &format!("blk.{l}.ssm_out.weight"))?,
                }
            } else {
                cpu_load_qsa(gguf, l)?
            };
            let ple = if q4.ple_layers.contains(&l) {
                Some(CpuQwen4Ple {
                    key: cpu_load_matrix(gguf, &format!("blk.{l}.ple_key.weight"))?,
                    value: cpu_load_matrix(gguf, &format!("blk.{l}.ple_value.weight"))?,
                    norm_key: read_f32_vector(gguf, &format!("blk.{l}.ple_norm_key.weight"))?,
                    norm_query: read_f32_vector(gguf, &format!("blk.{l}.ple_norm_query.weight"))?,
                    norm_conv: read_f32_vector(gguf, &format!("blk.{l}.ple_norm_conv.weight"))?,
                    conv1d: read_f32_vector(gguf, &format!("blk.{l}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(CpuQwen4Layer {
                attn_hc: cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_attn"))?,
                attn,
                ffn_hc: cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_ffn"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
                ple,
            });
        }
        let mtp = if q4.has_mtp {
            let l = cfg.n_layers;
            Some(CpuQwen4Mtp {
                enorm: read_f32_vector(gguf, &format!("blk.{l}.nextn.enorm.weight"))?,
                hnorm: read_f32_vector(gguf, &format!("blk.{l}.nextn.hnorm.weight"))?,
                eh_proj: cpu_load_matrix(gguf, &format!("blk.{l}.nextn.eh_proj.weight"))?,
                attn_hc: cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_attn"))?,
                attn: cpu_load_qsa(gguf, l)?,
                ffn_hc: cpu_load_hc_mix(gguf, &format!("blk.{l}.hc_ffn"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            token_embd,
            output,
            per_layer_tok_embd,
            hc_head_norm,
            hc_head_down,
            hc_head_down_rows,
            hc_head_up,
            layers,
            mtp,
        })
    }

    #[allow(clippy::type_complexity)]
    fn cpu_hc_mix(
        streams: &[f32],
        norm_w: &[f32],
        down: &[f32],
        down_rows: usize,
        up: &[f32],
        inject: Option<(&[f32], Option<&(Vec<f32>, usize)>)>,
        batch: usize,
        hc: usize,
        h: usize,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut normed = vec![0.0f32; batch * hc * h];
        for i in 0..batch * hc {
            let nv = cpu_rms_norm(&streams[i * h..(i + 1) * h], norm_w, eps);
            for d in 0..h {
                normed[i * h + d] = nv[d] / (hc as f32);
            }
        }
        let mut dw = cpu_matmul(&normed, down, batch, down_rows, hc * h);
        for v in &mut dw {
            *v = *v * cpu_sigmoid(*v);
        }
        let gl = cpu_matmul(&dw, up, batch, hc, down_rows);
        let mut cur = vec![0.0f32; batch * h];
        for t in 0..batch {
            for s in 0..hc {
                let sig = cpu_sigmoid(gl[t * hc + s]);
                for d in 0..h {
                    cur[t * h + d] += streams[(t * hc + s) * h + d] * sig;
                }
            }
            for d in 0..h {
                cur[t * h + d] /= hc as f32;
            }
        }
        let inj_out = if let Some((inj_w, down_inj)) = inject {
            if let Some((di, di_r)) = down_inj {
                let mut dv = cpu_matmul(&normed, di, batch, *di_r, hc * h);
                for v in &mut dv {
                    *v = *v * cpu_sigmoid(*v);
                }
                cpu_matmul(&dv, inj_w, batch, hc, *di_r)
            } else {
                cpu_matmul(&normed, inj_w, batch, hc, hc * h)
            }
        } else {
            Vec::new()
        };
        (cur, inj_out)
    }

    fn cpu_hc_inject(
        streams: &mut [f32],
        block: &[f32],
        inj: &[f32],
        batch: usize,
        hc: usize,
        h: usize,
    ) {
        for t in 0..batch {
            for s in 0..hc {
                let w = 2.0 * cpu_sigmoid(inj[t * hc + s]);
                for d in 0..h {
                    streams[(t * hc + s) * h + d] += block[t * h + d] * w;
                }
            }
        }
    }

    fn cpu_run_qsa(
        &self,
        qsa: &CpuQwen4Attn,
        cur: &[f32],
        tokens_len: usize,
        k_all: &mut Vec<Vec<f32>>,
        v_all: &mut Vec<Vec<f32>>,
        ik_raw: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let CpuQwen4Attn::Qsa {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            index_q_proj,
            index_k_proj,
            index_q_norm,
            index_k_norm,
        } = qsa
        else {
            unreachable!();
        };
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let q4 = &self.cfg.frontier.qwen4;
        let gqa = nh / nkv;
        let scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());

        let qfull = cpu_matmul(cur, wq, tokens_len, 2 * nh * hd, self.cfg.hidden_size);
        let k_cur = cpu_matmul(cur, wk, tokens_len, nkv * hd, self.cfg.hidden_size);
        let v_cur = cpu_matmul(cur, wv, tokens_len, nkv * hd, self.cfg.hidden_size);

        let mut q = vec![0.0f32; tokens_len * nh * hd];
        let mut gate = vec![0.0f32; tokens_len * nh * hd];
        for t in 0..tokens_len {
            for h_i in 0..nh {
                let src = ((t * nh + h_i) * 2) * hd;
                let dst = (t * nh + h_i) * hd;
                let qn = cpu_rms_norm(&qfull[src..src + hd], q_norm, eps);
                q[dst..dst + hd].copy_from_slice(&qn);
                cpu_rope_ex(
                    &mut q[dst..dst + hd],
                    t,
                    self.cfg.frontier.rope_dim,
                    0,
                    self.cfg.rope_theta,
                    self.cfg.rope_neox,
                    false,
                    None,
                );
                gate[dst..dst + hd].copy_from_slice(&qfull[src + hd..src + 2 * hd]);
            }
            let mut k_row = vec![0.0f32; nkv * hd];
            for kh in 0..nkv {
                let kn = cpu_rms_norm(
                    &k_cur[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd],
                    k_norm,
                    eps,
                );
                k_row[kh * hd..(kh + 1) * hd].copy_from_slice(&kn);
                cpu_rope_ex(
                    &mut k_row[kh * hd..(kh + 1) * hd],
                    t,
                    self.cfg.frontier.rope_dim,
                    0,
                    self.cfg.rope_theta,
                    self.cfg.rope_neox,
                    false,
                    None,
                );
            }
            k_all.push(k_row);
            v_all.push(v_cur[t * nkv * hd..(t + 1) * nkv * hd].to_vec());
        }

        // Indexer
        let mut iq_opt = None;
        if let (Some(iqp), Some(ikp)) = (index_q_proj, index_k_proj) {
            let n_ih = q4.qsa_indexer_heads;
            let idim = q4.qsa_indexer_dim;
            let mut iq = cpu_matmul(cur, iqp, tokens_len, n_ih * idim, self.cfg.hidden_size);
            let mut ik = cpu_matmul(cur, ikp, tokens_len, idim, self.cfg.hidden_size);
            for t in 0..tokens_len {
                if let Some(iqn) = index_q_norm {
                    for h_i in 0..n_ih {
                        let off = (t * n_ih + h_i) * idim;
                        let nv = cpu_rms_norm(&iq[off..off + idim], iqn, eps);
                        iq[off..off + idim].copy_from_slice(&nv);
                    }
                }
                if let Some(ikn) = index_k_norm {
                    let nv = cpu_rms_norm(&ik[t * idim..(t + 1) * idim], ikn, eps);
                    ik[t * idim..(t + 1) * idim].copy_from_slice(&nv);
                }
                ik_raw.push(ik[t * idim..(t + 1) * idim].to_vec());
            }
            iq_opt = Some(iq);
        }

        let mut attn = vec![0.0f32; tokens_len * nh * hd];
        let ratio = q4.qsa_compress_ratio.max(1);
        let top_k = q4.qsa_top_k.max(ratio);
        for t in 0..tokens_len {
            let sel_positions: Vec<usize> = if let Some(ref iq) = iq_opt {
                let n_ih = q4.qsa_indexer_heads;
                let idim = q4.qsa_indexer_dim;
                let n_pools = (t + 1) / ratio;
                let inv_sd = 1.0 / (idim as f32).sqrt();
                let mut scores = Vec::with_capacity(n_pools);
                for p in 0..n_pools {
                    let mut pool_k = vec![0.0f32; idim];
                    for r in 0..ratio {
                        for d in 0..idim {
                            pool_k[d] += ik_raw[p * ratio + r][d] / (ratio as f32);
                        }
                    }
                    let mut sum_h = 0.0f32;
                    for ih in 0..n_ih {
                        let dot: f32 = iq[(t * n_ih + ih) * idim..(t * n_ih + ih + 1) * idim]
                            .iter()
                            .zip(pool_k.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        sum_h += dot.max(0.0);
                    }
                    scores.push(sum_h * inv_sd);
                }
                let n_top = (top_k / ratio).max(1);
                let mut chosen = Vec::new();
                for p in crate::arch::indexer_top_k(&scores, n_top) {
                    for r in 0..ratio {
                        let pi = p * ratio + r;
                        if pi <= t {
                            chosen.push(pi);
                        }
                    }
                }
                for pi in (n_pools * ratio)..=t {
                    if !chosen.contains(&pi) {
                        chosen.push(pi);
                    }
                }
                chosen.sort_unstable();
                chosen
            } else {
                (0..=t).collect()
            };

            for h_i in 0..nh {
                let kh = h_i / gqa;
                let qh = &q[(t * nh + h_i) * hd..(t * nh + h_i + 1) * hd];
                let mut sc: Vec<f32> = sel_positions
                    .iter()
                    .map(|&p_i| {
                        let krow = &k_all[p_i][kh * hd..(kh + 1) * hd];
                        qh.iter().zip(krow.iter()).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.drain(..).map(|v| (v - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for (i, &p_i) in sel_positions.iter().enumerate() {
                    let w = ex[i] / sum;
                    for d in 0..hd {
                        attn[(t * nh + h_i) * hd + d] += w * v_all[p_i][kh * hd + d];
                    }
                }
            }
        }
        for i in 0..tokens_len * nh * hd {
            attn[i] *= cpu_sigmoid(gate[i]);
        }
        cpu_matmul(&attn, wo, tokens_len, self.cfg.hidden_size, nh * hd)
    }

    pub fn forward_with_mtp(
        &self,
        tokens: &[u32],
        next_tok: Option<u32>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let q4 = &self.cfg.frontier.qwen4;
        let hc = q4.hc_mult;
        let eps = self.cfg.rms_norm_eps;

        let mut streams = vec![0.0f32; batch * hc * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let off = (tok as usize) * h;
            for s in 0..hc {
                streams[(t * hc + s) * h..(t * hc + s + 1) * h]
                    .copy_from_slice(&self.token_embd[off..off + h]);
            }
        }

        let ple_emb = self.per_layer_tok_embd.as_ref().map(|(tbl, col_dim)| {
            let idx = compute_ngram_hash_indices(
                &[],
                tokens,
                None,
                q4.ple_ngram_size,
                q4.ple_n_heads,
                q4.ple_heads_per_ngram,
                &q4.ple_multipliers,
                &q4.ple_vocab_sizes,
                &q4.ple_offsets,
                q4.ple_eos_token,
            );
            let mut gathered = vec![0.0f32; batch * q4.ple_n_heads * col_dim];
            for (i, &row) in idx.iter().enumerate() {
                let r = row as usize;
                gathered[i * col_dim..(i + 1) * col_dim]
                    .copy_from_slice(&tbl[r * col_dim..(r + 1) * col_dim]);
            }
            (gathered, *col_dim)
        });

        for layer in &self.layers {
            if let (Some(ple), Some((pemb, pcols))) = (&layer.ple, &ple_emb) {
                let hc_dim = hc * h;
                let key = cpu_matmul(pemb, &ple.key, batch, hc_dim, q4.ple_n_heads * pcols);
                let val = cpu_matmul(pemb, &ple.value, batch, h, q4.ple_n_heads * pcols);
                let mut key_n = vec![0.0f32; batch * hc_dim];
                let mut qry_n = vec![0.0f32; batch * hc_dim];
                for i in 0..batch * hc {
                    key_n[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &key[i * h..(i + 1) * h],
                        &ple.norm_key,
                        eps,
                    ));
                    qry_n[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &streams[i * h..(i + 1) * h],
                        &ple.norm_query,
                        eps,
                    ));
                }
                let inv_sh = 1.0 / (h as f32).sqrt();
                let mut gated = vec![0.0f32; batch * hc_dim];
                for t in 0..batch {
                    for s in 0..hc {
                        let off = (t * hc + s) * h;
                        let dot: f32 = key_n[off..off + h]
                            .iter()
                            .zip(&qry_n[off..off + h])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * inv_sh;
                        let sig = cpu_sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
                        for d in 0..h {
                            gated[off + d] = val[t * h + d] * sig;
                        }
                    }
                }
                let mut conv_in = vec![0.0f32; batch * hc_dim];
                for i in 0..batch * hc {
                    conv_in[i * h..(i + 1) * h].copy_from_slice(&cpu_rms_norm(
                        &gated[i * h..(i + 1) * h],
                        &ple.norm_conv,
                        eps,
                    ));
                }
                let kern = q4.ple_conv_kernel.max(1);
                let dil = q4.ple_ngram_size.max(1);
                let mut conv_out = vec![0.0f32; batch * hc_dim];
                for t in 0..batch {
                    for c in 0..hc_dim {
                        let mut acc = 0.0f32;
                        for k in 0..kern {
                            let lag = (kern - 1 - k) * dil;
                            let xv = if t >= lag {
                                conv_in[(t - lag) * hc_dim + c]
                            } else {
                                0.0
                            };
                            acc += xv * ple.conv1d[c * kern + k];
                        }
                        conv_out[t * hc_dim + c] = acc * cpu_sigmoid(acc);
                    }
                }
                for i in 0..batch * hc_dim {
                    streams[i] += gated[i] + conv_out[i];
                }
            }

            let (cur, inj) = Self::cpu_hc_mix(
                &streams,
                &layer.attn_hc.norm,
                &layer.attn_hc.down,
                layer.attn_hc.down_rows,
                &layer.attn_hc.up,
                Some((&layer.attn_hc.inject, layer.attn_hc.down_inject.as_ref())),
                batch,
                hc,
                h,
                eps,
            );
            let attn_out = match &layer.attn {
                CpuQwen4Attn::Linear {
                    wqkv,
                    wqkv_gate,
                    ssm_beta,
                    ssm_alpha,
                    ssm_dt,
                    ssm_a,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                } => {
                    let dk = q4.ssm_d_k;
                    let dv = q4.ssm_d_v;
                    let nkh = q4.ssm_k_heads;
                    let nvh = q4.ssm_v_heads;
                    let conv_ch = dk * nkh * 2 + dv * nvh;
                    let val_dim = dv * nvh;
                    let d_conv = q4.ssm_d_conv;
                    let qkv = cpu_matmul(&cur, wqkv, batch, conv_ch, h);
                    let z = cpu_matmul(&cur, wqkv_gate, batch, val_dim, h);
                    let b_raw = cpu_matmul(&cur, ssm_beta, batch, nvh, h);
                    let a_raw = cpu_matmul(&cur, ssm_alpha, batch, nvh, h);

                    let mut conv_out = vec![0.0f32; batch * conv_ch];
                    for t in 0..batch {
                        for c in 0..conv_ch {
                            let mut acc = 0.0f32;
                            for k in 0..d_conv {
                                let lag = d_conv - 1 - k;
                                let xv = if t >= lag {
                                    qkv[(t - lag) * conv_ch + c]
                                } else {
                                    0.0
                                };
                                acc += xv * ssm_conv1d[c * d_conv + k];
                            }
                            conv_out[t * conv_ch + c] = acc * cpu_sigmoid(acc);
                        }
                    }

                    let mut state = vec![0.0f32; nvh * dk * dv];
                    let mut dn_out = vec![0.0f32; batch * val_dim];
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    for t in 0..batch {
                        let row = &conv_out[t * conv_ch..(t + 1) * conv_ch];
                        let kdim_t = nkh * dk;
                        let mut q_tok = vec![0.0f32; kdim_t];
                        let mut k_tok = vec![0.0f32; kdim_t];
                        for kh in 0..nkh {
                            q_tok[kh * dk..(kh + 1) * dk]
                                .copy_from_slice(&cpu_l2_norm(&row[kh * dk..(kh + 1) * dk], eps));
                            k_tok[kh * dk..(kh + 1) * dk].copy_from_slice(&cpu_l2_norm(
                                &row[kdim_t + kh * dk..kdim_t + (kh + 1) * dk],
                                eps,
                            ));
                        }
                        let v_tok = &row[2 * kdim_t..];
                        for vh in 0..nvh {
                            let kh = (vh * nkh) / nvh;
                            let beta_v = cpu_sigmoid(b_raw[t * nvh + vh]);
                            let a_in = a_raw[t * nvh + vh] + ssm_dt[vh];
                            let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                            let decay = (sp * ssm_a[vh]).exp();
                            let sb = vh * dk * dv;
                            for j in 0..dv {
                                let mut pred = 0.0f32;
                                for i in 0..dk {
                                    state[sb + i * dv + j] *= decay;
                                    pred += state[sb + i * dv + j] * k_tok[kh * dk + i];
                                }
                                let delta = beta_v * (v_tok[vh * dv + j] - pred);
                                let mut y = 0.0f32;
                                for i in 0..dk {
                                    state[sb + i * dv + j] += k_tok[kh * dk + i] * delta;
                                    y += state[sb + i * dv + j] * (q_tok[kh * dk + i] * q_scale);
                                }
                                dn_out[t * val_dim + vh * dv + j] = y;
                            }
                            let rn = cpu_rms_norm(
                                &dn_out[t * val_dim + vh * dv..t * val_dim + (vh + 1) * dv],
                                ssm_norm,
                                eps,
                            );
                            for j in 0..dv {
                                let zv = z[t * val_dim + vh * dv + j];
                                dn_out[t * val_dim + vh * dv + j] = rn[j] * zv * cpu_sigmoid(zv);
                            }
                        }
                    }
                    cpu_matmul(&dn_out, ssm_out, batch, h, val_dim)
                }
                CpuQwen4Attn::Qsa { .. } => {
                    let mut ka = Vec::new();
                    let mut va = Vec::new();
                    let mut ik = Vec::new();
                    self.cpu_run_qsa(&layer.attn, &cur, batch, &mut ka, &mut va, &mut ik)
                }
            };
            Self::cpu_hc_inject(&mut streams, &attn_out, &inj, batch, hc, h);

            let (cur_f, inj_f) = Self::cpu_hc_mix(
                &streams,
                &layer.ffn_hc.norm,
                &layer.ffn_hc.down,
                layer.ffn_hc.down_rows,
                &layer.ffn_hc.up,
                Some((&layer.ffn_hc.inject, layer.ffn_hc.down_inject.as_ref())),
                batch,
                hc,
                h,
                eps,
            );
            let ffn_out = cpu_forward_ffn(&self.cfg, &layer.ffn, &cur_f, None, batch);
            Self::cpu_hc_inject(&mut streams, &ffn_out, &inj_f, batch, hc, h);
        }

        let last_streams = &streams[(batch - 1) * hc * h..batch * hc * h];
        let (head_cur, _) = Self::cpu_hc_mix(
            last_streams,
            &self.hc_head_norm,
            &self.hc_head_down,
            self.hc_head_down_rows,
            &self.hc_head_up,
            None,
            1,
            hc,
            h,
            eps,
        );
        let logits = cpu_matmul(&head_cur, &self.output, 1, self.cfg.vocab_size, h);

        let mtp_logits = if let (Some(nt), Some(mtp)) = (next_tok, &self.mtp) {
            let te = &self.token_embd[(nt as usize) * h..((nt as usize) + 1) * h];
            let en = cpu_rms_norm(te, &mtp.enorm, eps);
            let mut hn = vec![0.0f32; hc * h];
            let mut eh_in = vec![0.0f32; hc * 2 * h];
            for s in 0..hc {
                let hr = cpu_rms_norm(&last_streams[s * h..(s + 1) * h], &mtp.hnorm, eps);
                hn[s * h..(s + 1) * h].copy_from_slice(&hr);
                eh_in[s * 2 * h..s * 2 * h + h].copy_from_slice(&en);
                eh_in[s * 2 * h + h..(s + 1) * 2 * h].copy_from_slice(&hr);
            }
            let mut mstreams = cpu_matmul(&eh_in, &mtp.eh_proj, hc, h, 2 * h);
            let (mc, mi) = Self::cpu_hc_mix(
                &mstreams,
                &mtp.attn_hc.norm,
                &mtp.attn_hc.down,
                mtp.attn_hc.down_rows,
                &mtp.attn_hc.up,
                Some((&mtp.attn_hc.inject, mtp.attn_hc.down_inject.as_ref())),
                1,
                hc,
                h,
                eps,
            );
            let mut ka = Vec::new();
            let mut va = Vec::new();
            let mut ik = Vec::new();
            let mao = self.cpu_run_qsa(&mtp.attn, &mc, 1, &mut ka, &mut va, &mut ik);
            Self::cpu_hc_inject(&mut mstreams, &mao, &mi, 1, hc, h);
            let (mcf, mif) = Self::cpu_hc_mix(
                &mstreams,
                &mtp.ffn_hc.norm,
                &mtp.ffn_hc.down,
                mtp.ffn_hc.down_rows,
                &mtp.ffn_hc.up,
                Some((&mtp.ffn_hc.inject, mtp.ffn_hc.down_inject.as_ref())),
                1,
                hc,
                h,
                eps,
            );
            let mfo = cpu_forward_ffn(&self.cfg, &mtp.ffn, &mcf, None, 1);
            Self::cpu_hc_inject(&mut mstreams, &mfo, &mif, 1, hc, h);
            let (mh, _) = Self::cpu_hc_mix(
                &mstreams,
                &self.hc_head_norm,
                &self.hc_head_down,
                self.hc_head_down_rows,
                &self.hc_head_up,
                None,
                1,
                hc,
                h,
                eps,
            );
            Some(cpu_matmul(&mh, &self.output, 1, self.cfg.vocab_size, h))
        } else {
            None
        };

        (logits, mtp_logits)
    }
}
