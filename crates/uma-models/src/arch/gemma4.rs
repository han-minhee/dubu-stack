use uma_gguf::{GgufFile, MappedTensorView};
use uma_kernels::{GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope};
use uma_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, add_into, copy_slice, cpu_dequant_slice, cpu_forward_ffn,
    cpu_gelu_tanh, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul,
    cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, load_frontier_ffn_weights, load_opt_matrix,
    load_opt_vec, load_vec, mul_broadcast_row,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, PreparedTensor, prepare_matrix_from_gguf, prepare_qkv_or_merge, read_f32_vector,
    upload_matrix,
};

/// Host-resident zero-copy mmap embedding table for huge PLE tables (`per_layer_token_embd.weight`)
/// that exceed iGPU single-buffer limits (`> 1 GiB` on WGPU) and only need `batch` row gathers/step.
pub struct HostEmbeddingTable {
    view: MappedTensorView,
    dtype: uma_core::DType,
    row_bytes: usize,
}

impl HostEmbeddingTable {
    fn load_opt_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Self>> {
        for &name in names {
            if gguf.tensors.contains_key(name) {
                let view = gguf.mapped_tensor_view(name)?;
                let dtype = view.ggml_type.to_dtype()?;
                let row_bytes = dtype.row_bytes(view.cols)?;
                return Ok(Some(Self {
                    view,
                    dtype,
                    row_bytes,
                }));
            }
        }
        Ok(None)
    }

    pub fn lookup_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let cols = self.view.cols;
        let raw = self.view.bytes();
        let mut out = Vec::with_capacity(tokens.len() * cols);
        for &tok in tokens {
            let r = (tok as usize).min(self.view.rows.saturating_sub(1));
            let slice = &raw[r * self.row_bytes..(r + 1) * self.row_bytes];
            out.extend_from_slice(&cpu_dequant_slice(self.dtype, slice, 1, cols)?);
        }
        Ok(out)
    }
}

fn load_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_vec(dev, gguf, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing tensor (tried: {})",
        names.join(", ")
    )))
}

fn load_opt_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_vec(dev, gguf, name, bytes);
        }
    }
    Ok(None)
}

fn load_opt_matrix_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_matrix(dev, gguf, name, opts, bytes);
        }
    }
    Ok(None)
}

fn cpu_load_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Vec<f32>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return read_f32_vector(gguf, name);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing tensor (tried: {})",
        names.join(", ")
    )))
}

fn cpu_load_opt_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return Ok(Some(read_f32_vector(gguf, name)?));
        }
    }
    Ok(None)
}

fn cpu_load_opt_matrix_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return cpu_load_opt_matrix(gguf, name);
        }
    }
    Ok(None)
}

pub struct Gemma4LayerWeights {
    pub is_swa: bool,
    pub has_kv_write: bool,
    pub tie_k_v: bool,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub attn_norm: GpuBuffer,
    pub wqkv: Option<WeightMatrix>,
    pub wq: Option<WeightMatrix>,
    pub wk: Option<WeightMatrix>,
    pub wv: Option<WeightMatrix>,
    pub wo: WeightMatrix,
    pub attn_q_norm: GpuBuffer,
    pub attn_k_norm: Option<GpuBuffer>,
    pub attn_post_norm: GpuBuffer,
    pub ffn_norm: GpuBuffer,
    pub ffn_dense_mlp: Option<(WeightMatrix, WeightMatrix, WeightMatrix)>, // (gate, up, down)
    pub ffn_moe: Option<FrontierFfnWeights>,
    pub ffn_pre_norm_2: Option<GpuBuffer>,
    pub ffn_post_norm_1: Option<GpuBuffer>,
    pub ffn_post_norm_2: Option<GpuBuffer>,
    pub ffn_gate_inp_s: Option<GpuBuffer>,
    pub ffn_post_norm: GpuBuffer,
    pub ple_inp_gate: Option<WeightMatrix>,
    pub ple_proj: Option<WeightMatrix>,
    pub ple_post_norm: Option<GpuBuffer>,
    pub out_scale: Option<f32>,
}

pub struct Gemma4Weights {
    pub layers: Vec<Gemma4LayerWeights>,
    pub rope_freqs: Option<GpuBuffer>,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub per_layer_model_proj: Option<WeightMatrix>,
    pub per_layer_proj_norm: Option<GpuBuffer>,
}

impl Gemma4Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        if let Some(rf) = &self.rope_freqs {
            total += rf.byte_len() as u64;
        }
        if let Some(m) = &self.per_layer_model_proj {
            total += m.gpu_bytes();
        }
        for l in &self.layers {
            total += l.wo.gpu_bytes();
            if let Some(wqkv) = &l.wqkv {
                total += wqkv.gpu_bytes();
            }
            if let Some(wq) = &l.wq {
                total += wq.gpu_bytes();
            }
            if let Some(wk) = &l.wk {
                total += wk.gpu_bytes();
            }
            if let Some(wv) = &l.wv {
                total += wv.gpu_bytes();
            }
            if let Some((g, u, d)) = &l.ffn_dense_mlp {
                total += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
            }
            if let Some(moe) = &l.ffn_moe {
                total += moe.gpu_bytes(n_experts_used);
            }
            if let Some(m) = &l.ple_inp_gate {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.ple_proj {
                total += m.gpu_bytes();
            }
        }
        total
    }
}

pub fn load_gemma4_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Gemma4Weights> {
    let g4 = &cfg.frontier.gemma4;
    let swa_start_shared = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let rope_freqs = load_opt_vec(dev, gguf, "rope_freqs.weight", bytes)?;
    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
    )?;
    let per_layer_model_proj =
        load_opt_matrix(dev, gguf, "per_layer_model_proj.weight", opts, bytes)?;
    let per_layer_proj_norm = load_opt_vec(dev, gguf, "per_layer_proj_norm.weight", bytes)?;

    struct PreparedGemma4Layer {
        qkv: (
            Option<PreparedTensor>,
            Option<PreparedTensor>,
            Option<PreparedTensor>,
            Option<PreparedTensor>,
            bool,
        ),
        wo: PreparedTensor,
        dense_mlp: Option<(PreparedTensor, PreparedTensor, PreparedTensor)>,
    }

    let mut layers = Vec::with_capacity(cfg.n_layers);

    dev.with_persistent_allocations(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<PreparedGemma4Layer>>(2);
        std::thread::scope(|scope| -> Result<()> {
            scope.spawn(move || {
                for l in 0..cfg.n_layers {
                    let has_kv_write = l < swa_start_shared;
                    let q_name = format!("blk.{l}.attn_q.weight");
                    let k_name = format!("blk.{l}.attn_k.weight");
                    let v_name = format!("blk.{l}.attn_v.weight");
                    let prep_layer = (|| -> Result<PreparedGemma4Layer> {
                        let qkv = prepare_qkv_or_merge(
                            gguf,
                            &q_name,
                            has_kv_write.then_some(k_name.as_str()),
                            has_kv_write.then_some(v_name.as_str()),
                            opts,
                        )?;
                        let wo = prepare_matrix_from_gguf(
                            gguf,
                            &format!("blk.{l}.attn_output.weight"),
                            opts.repack_soa,
                        )?;
                        let dense_mlp = if gguf
                            .tensors
                            .contains_key(&format!("blk.{l}.ffn_gate.weight"))
                        {
                            Some((
                                prepare_matrix_from_gguf(
                                    gguf,
                                    &format!("blk.{l}.ffn_gate.weight"),
                                    opts.repack_soa,
                                )?,
                                prepare_matrix_from_gguf(
                                    gguf,
                                    &format!("blk.{l}.ffn_up.weight"),
                                    opts.repack_soa,
                                )?,
                                prepare_matrix_from_gguf(
                                    gguf,
                                    &format!("blk.{l}.ffn_down.weight"),
                                    opts.repack_soa,
                                )?,
                            ))
                        } else {
                            None
                        };
                        Ok(PreparedGemma4Layer { qkv, wo, dense_mlp })
                    })();
                    if tx.send(prep_layer).is_err() {
                        break;
                    }
                }
            });

            for l in 0..cfg.n_layers {
                let prep = rx.recv().map_err(|_| {
                    ModelError::Unsupported(format!("weight preparation aborted before layer {l}"))
                })??;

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

                let attn_norm = load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?;
                let (mqkv, mq, mk, mv, tie_k_v) = prep.qkv;
                let up_opt =
                    |p: Option<PreparedTensor>, bytes_acc: &mut u64| -> Option<WeightMatrix> {
                        p.map(|pt| {
                            let wm = upload_matrix(dev, pt);
                            *bytes_acc += wm.gpu_bytes();
                            wm
                        })
                    };
                let wqkv = up_opt(mqkv, bytes);
                let wq = up_opt(mq, bytes);
                let wk = up_opt(mk, bytes);
                let wv = up_opt(mv, bytes);
                let wo = upload_matrix(dev, prep.wo);
                *bytes += wo.gpu_bytes();
                let attn_q_norm =
                    load_vec(dev, gguf, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
                let attn_k_norm = if has_kv_write {
                    load_opt_vec(dev, gguf, &format!("blk.{l}.attn_k_norm.weight"), bytes)?
                } else {
                    None
                };
                let attn_post_norm = load_vec_any(
                    dev,
                    gguf,
                    &[
                        &format!("blk.{l}.post_attention_norm.weight"),
                        &format!("blk.{l}.attn_post_norm.weight"),
                    ],
                    bytes,
                )?;

                let ffn_norm = load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?;
                let ffn_post_norm = load_vec_any(
                    dev,
                    gguf,
                    &[
                        &format!("blk.{l}.post_ffw_norm.weight"),
                        &format!("blk.{l}.ffn_post_norm.weight"),
                    ],
                    bytes,
                )?;
                let is_moe = cfg.n_experts > 0
                    && gguf
                        .tensors
                        .contains_key(&format!("blk.{l}.ffn_gate_inp.weight"));

                let ffn_dense_mlp = prep.dense_mlp.map(|(pg, pu, pd)| {
                    let g = upload_matrix(dev, pg);
                    let u = upload_matrix(dev, pu);
                    let d = upload_matrix(dev, pd);
                    *bytes += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
                    (g, u, d)
                });
                let ffn_moe = if is_moe {
                    Some(load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?)
                } else {
                    None
                };
                let ffn_pre_norm_2 =
                    load_opt_vec(dev, gguf, &format!("blk.{l}.ffn_pre_norm_2.weight"), bytes)?;
                let ffn_post_norm_1 =
                    load_opt_vec(dev, gguf, &format!("blk.{l}.ffn_post_norm_1.weight"), bytes)?;
                let ffn_post_norm_2 =
                    load_opt_vec(dev, gguf, &format!("blk.{l}.ffn_post_norm_2.weight"), bytes)?;
                let ffn_gate_inp_s =
                    load_opt_vec(dev, gguf, &format!("blk.{l}.ffn_gate_inp_s.weight"), bytes)?;

                let ple_inp_gate = load_opt_matrix_any(
                    dev,
                    gguf,
                    &[
                        &format!("blk.{l}.inp_gate.weight"),
                        &format!("blk.{l}.per_layer_inp_gate.weight"),
                    ],
                    opts,
                    bytes,
                )?;
                let ple_proj = load_opt_matrix_any(
                    dev,
                    gguf,
                    &[
                        &format!("blk.{l}.proj.weight"),
                        &format!("blk.{l}.per_layer_proj.weight"),
                    ],
                    opts,
                    bytes,
                )?;
                let ple_post_norm = load_opt_vec_any(
                    dev,
                    gguf,
                    &[
                        &format!("blk.{l}.post_norm.weight"),
                        &format!("blk.{l}.per_layer_post_norm.weight"),
                    ],
                    bytes,
                )?;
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

                layers.push(Gemma4LayerWeights {
                    is_swa,
                    has_kv_write,
                    tie_k_v,
                    n_kv_heads,
                    head_dim,
                    attn_norm,
                    wqkv,
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_q_norm,
                    attn_k_norm,
                    attn_post_norm,
                    ffn_norm,
                    ffn_dense_mlp,
                    ffn_moe,
                    ffn_pre_norm_2,
                    ffn_post_norm_1,
                    ffn_post_norm_2,
                    ffn_gate_inp_s,
                    ffn_post_norm,
                    ple_inp_gate,
                    ple_proj,
                    ple_post_norm,
                    out_scale,
                });
            }
            Ok(())
        })
    })?;

    Ok(Gemma4Weights {
        layers,
        rope_freqs,
        per_layer_tok_embd,
        per_layer_model_proj,
        per_layer_proj_norm,
    })
}

pub fn gpu_forward_gemma4(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_gemma4_into_scratch(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
fn apply_post_norm_and_chain_next(
    dev: &UmaDevice,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    normed: &GpuBuffer,
    next_pre_w: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> bool {
    if let Some(pre_w) = next_pre_w {
        norm::fused_post_add_scale_pre_rms_norm(
            dev,
            delta,
            post_w,
            residual,
            pre_w,
            normed,
            rows,
            cols,
            eps,
            out_scale.unwrap_or(1.0f32),
        );
        true
    } else if let Some(sc) = out_scale {
        norm::rms_norm_add_residual_and_scale(dev, delta, post_w, residual, rows, cols, eps, sc);
        false
    } else {
        norm::rms_norm_add_residual(dev, delta, post_w, residual, rows, cols, eps);
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let tok_buf = dev.create_u32(tokens);
    token_embd.embed_gather(dev, &tok_buf, &scratch.residual, batch);
    activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);

    // Precompute PLE projected per-layer inputs directly on GPU: `[batch, n_layers * ple_dim]`
    let ple_per_layer = if let (Some(tok_ple), Some(model_proj), Some(proj_norm)) = (
        &weights.per_layer_tok_embd,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let pdim = g4.ple_dim;
        let tot_p = cfg.n_layers * pdim;
        let ple_raw = tok_ple.lookup_rows(tokens)?;
        let ple_tok = dev.create_f32(&ple_raw);
        activation::scale_inplace(
            dev,
            &ple_tok,
            batch * tot_p,
            (pdim as f32).sqrt() / std::f32::consts::SQRT_2,
        );

        model_proj.linear(
            dev,
            &scratch.residual,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        let proj_scale = 1.0f32 / (h as f32).sqrt();
        let proj_eps = eps / (proj_scale * proj_scale);
        norm::rms_norm_scaled_add_residual(
            dev,
            &scratch.gate,
            proj_norm,
            &ple_tok,
            batch * cfg.n_layers,
            pdim,
            proj_eps,
            1.0 / std::f32::consts::SQRT_2,
        );
        Some(ple_tok)
    } else {
        None
    };

    // During prefill (batch > 1), layers at and after `shared_start` only read earlier KV caches
    // and only the last token's hidden state feeds the output logits.
    let shared_start = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let can_prune_shared = batch > 1
        && g4.n_kv_shared_layers > 0
        && shared_start < cfg.n_layers
        && weights.layers[shared_start..]
            .iter()
            .all(|l| !l.has_kv_write);
    let mut cur_batch = batch;
    let mut cur_start_pos = start_pos;
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        if can_prune_shared && l_idx == shared_start {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, h);
            cur_batch = 1;
            cur_start_pos = start_pos + batch - 1;
            cur_tok_offset = batch - 1;
            pre_normed_ready = false;
        }

        let hd = layer.head_dim;
        let nh = cfg.n_heads;
        let nkv = layer.n_kv_heads;
        let theta = if layer.is_swa {
            g4.rope_theta_swa
        } else {
            cfg.rope_theta
        };
        let rot_dim = if layer.is_swa {
            g4.rope_dim_swa.min(hd)
        } else {
            g4.rope_dim_global.min(hd)
        };
        let custom_freqs = if !layer.is_swa {
            weights.rope_freqs.as_ref()
        } else {
            None
        };

        if !pre_normed_ready {
            norm::rms_norm(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
        }
        pre_normed_ready = false;

        let rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: 0,
            theta,
            neox: cfg.rope_neox,
            inverse: false,
            custom_freqs,
            v_rms_norm: true,
            tie_k_v: layer.tie_k_v,
            write_kv: layer.has_kv_write,
        };

        if let Some(wqkv) = &layer.wqkv {
            wqkv.linear_with_q8_1(
                dev,
                &scratch.normed,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                cur_batch,
            );
            rope::fused_rope_kv_write_packed_qkv(
                dev,
                &scratch.gate,
                &scratch.q,
                Some(&layer.attn_q_norm),
                layer.attn_k_norm.as_ref(),
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                cur_start_pos,
                cur_batch,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                eps,
                kv.config.dtype.is_q8(),
                rcfg,
            );
        } else {
            if let Some(wq) = &layer.wq {
                wq.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
            }
            if layer.has_kv_write {
                if let Some(wk) = &layer.wk {
                    wk.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.k,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch,
                    );
                }
                if let Some(wv) = &layer.wv {
                    wv.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch,
                    );
                }
                rope::fused_rope_kv_write_ex(
                    dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    Some(&layer.attn_q_norm),
                    layer.attn_k_norm.as_ref(),
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    cur_start_pos,
                    cur_batch,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    eps,
                    kv.config.dtype.is_q8(),
                    rcfg,
                );
            } else {
                rope::rms_norm_rope_inplace(
                    dev,
                    &scratch.q,
                    &layer.attn_q_norm,
                    cur_start_pos,
                    cur_batch,
                    nh,
                    hd,
                    eps,
                    rcfg,
                );
            }
        }

        let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0);
        let window_size = if layer.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        attention::flash_attention_ex_with_split(
            dev,
            &scratch.q,
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            &scratch.attn_out,
            Some(&scratch.attn_split_out),
            cur_start_pos,
            cur_batch,
            nh,
            nkv,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[l_idx],
            kv.config.dtype.is_q8(),
            attention::AttnConfig {
                scale: attn_scale,
                window_size,
                sinks: None,
            },
        );

        layer.wo.linear_with_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.x,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            cur_batch,
        );
        let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
        if dense_only {
            norm::fused_post_add_pre_rms_norm(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
        } else {
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                cur_batch,
                h,
                eps,
            );
        }

        // FFN (Dense MLP and/or parallel Dense + MoE)
        if let Some(moe) = &layer.ffn_moe {
            // Parallel Shared MLP branch
            let mlp_norm = dev.empty_f32(cur_batch * h);
            if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    &layer.ffn_norm,
                    &scratch.normed,
                    cur_batch,
                    h,
                    eps,
                );
                let inter = dg.rows();
                dg.linear(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                du.linear(
                    dev,
                    &scratch.normed,
                    &scratch.up,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
                dd.linear(
                    dev,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                if let Some(pn1) = &layer.ffn_post_norm_1 {
                    norm::rms_norm(dev, &scratch.x, pn1, &mlp_norm, cur_batch, h, eps);
                } else {
                    copy_slice(dev, &scratch.x, &mlp_norm, 0, 0, cur_batch * h);
                }
            }

            // Router input on attn_out: rms_norm_no_weight(residual) / sqrt(h) * ffn_gate_inp_s (100% GPU)
            let router_in = dev.empty_f32(cur_batch * h);
            norm::rms_norm_no_weight(dev, &scratch.residual, &router_in, cur_batch, h, eps);
            activation::scale_inplace(dev, &router_in, cur_batch * h, 1.0 / (h as f32).sqrt());
            if let Some(gs) = &layer.ffn_gate_inp_s {
                mul_broadcast_row(dev, &router_in, gs, cur_batch, h);
            }

            let moe_in = dev.empty_f32(cur_batch * h);
            let pn_in = layer.ffn_pre_norm_2.as_ref().unwrap_or(&layer.ffn_norm);
            norm::rms_norm(dev, &scratch.residual, pn_in, &moe_in, cur_batch, h, eps);
            let moe_out = dev.empty_f32(cur_batch * h);
            crate::arch::gpu_forward_ffn(
                dev,
                cfg,
                moe,
                &moe_in,
                Some(&router_in),
                &moe_out,
                cur_batch,
                scratch,
            )?;
            let moe_norm = dev.empty_f32(cur_batch * h);
            if let Some(pn2) = &layer.ffn_post_norm_2 {
                norm::rms_norm(dev, &moe_out, pn2, &moe_norm, cur_batch, h, eps);
            } else {
                copy_slice(dev, &moe_out, &moe_norm, 0, 0, cur_batch * h);
            }

            if layer.ffn_dense_mlp.is_some() {
                add_into(dev, &mlp_norm, &moe_norm, &scratch.x, cur_batch * h);
            } else {
                copy_slice(dev, &moe_norm, &scratch.x, 0, 0, cur_batch * h);
            }
        } else if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            let inter = dg.rows();
            if cur_batch == 1
                && let (
                    WeightMatrix::Q4_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q4_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        scales_per_row_u32: u_spr,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && *g_spr == *u_spr
            {
                gemv::gemv_q4_0_soa_gate_up_geglu_b1(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.normed,
                    &scratch.gate,
                    inter,
                    h,
                    *g_spr,
                );
            } else if cur_batch == 1
                && scratch.normed.len.is_multiple_of(4)
                && h.is_multiple_of(32)
                && let (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        qs_row_stride_u32: g_qs_stride,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        qs_row_stride_u32: u_qs_stride,
                        scales_per_row_u32: u_spr,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
            {
                if dev.supports_native_dp4a && inter >= 64 {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        1,
                        h,
                    );
                    gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.gate,
                        inter,
                        h,
                        *g_qs_stride,
                        *g_spr,
                    );
                } else {
                    gemv::gemv_q8_0_soa_gate_up_geglu_b1_strided(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.normed,
                        &scratch.gate,
                        inter,
                        h,
                        *g_qs_stride,
                        *g_spr,
                    );
                }
            } else {
                dg.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
                du.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.up,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
            dd.linear_with_q8_1(
                dev,
                &scratch.gate,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                cur_batch,
            );
        }

        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let next_pre_w = if l_idx + 1 < weights.layers.len() {
            (!(can_prune_shared && l_idx + 1 == shared_start))
                .then(|| &weights.layers[l_idx + 1].attn_norm)
        } else if cur_batch == 1 {
            Some(output_norm)
        } else {
            None
        };
        if !has_ple {
            pre_normed_ready = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                &scratch.normed,
                next_pre_w,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        } else {
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                cur_batch,
                h,
                eps,
            );
        }

        // PLE per-layer injection (100% GPU-resident)
        if let (Some(ple_tok), Some(pgate), Some(pproj), Some(ppn)) = (
            &ple_per_layer,
            &layer.ple_inp_gate,
            &layer.ple_proj,
            &layer.ple_post_norm,
        ) {
            let pdim = g4.ple_dim;
            let tot_p = cfg.n_layers * pdim;
            if cur_batch == 1
                && let WeightMatrix::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } = pgate
                && *rows == pdim
                && *cols == h
            {
                gemv::gemv_q4_0_soa_ple_gate_mul_b1(
                    dev,
                    qs,
                    scales,
                    &scratch.residual,
                    ple_tok,
                    &scratch.up,
                    pdim,
                    h,
                    *scales_per_row_u32,
                    cur_tok_offset * tot_p + l_idx * pdim,
                );
            } else {
                pgate.linear(
                    dev,
                    &scratch.residual,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                activation::ple_gate_mul(
                    dev,
                    ple_tok,
                    &scratch.gate,
                    &scratch.up,
                    cur_batch,
                    tot_p,
                    cur_tok_offset,
                    l_idx * pdim,
                    pdim,
                );
            }
            pproj.linear(
                dev,
                &scratch.up,
                &scratch.x,
                &scratch.partial_scratch,
                cur_batch,
            );
            pre_normed_ready = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                ppn,
                &scratch.residual,
                &scratch.normed,
                next_pre_w,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        }
    }

    // Extract last token (already at offset 0 when cur_batch == 1), output_norm, lm_head, softcap
    if cur_batch == 1 {
        if !pre_normed_ready {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                1,
                h,
                eps,
            );
        }
    } else {
        copy_slice(
            dev,
            &scratch.residual,
            &scratch.x,
            (cur_batch - 1) * h,
            0,
            h,
        );
        norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, 1, h, eps);
    }
    output_head.linear_with_q8_1(
        dev,
        &scratch.normed,
        &scratch.logits,
        &scratch.partial_scratch,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        1,
    );
    if cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_tanh(
            dev,
            &scratch.logits,
            cfg.vocab_size,
            cfg.frontier.final_logit_softcap,
        );
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct Gemma4DecodeProfile {
    pub embed_and_ple_init_ms: f64,
    pub qkv_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub flash_attn_ms: f64,
    pub o_proj_ms: f64,
    pub ffn_ms: f64,
    pub ple_layer_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub kernel_launches: u64,
}

/// Synchronized per-operator GPU profile for Gemma 4 decoding (`batch=1`) or prefill (`batch>1`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Gemma4DecodeProfile> {
    use std::time::Instant;
    let mut prof = Gemma4DecodeProfile::default();
    dev.reset_launch_count();
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    dev.sync()?;
    let t_total = Instant::now();

    let t0 = Instant::now();
    let tok_buf = dev.create_u32(tokens);
    token_embd.embed_gather(dev, &tok_buf, &scratch.residual, batch);
    activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);
    let ple_per_layer = if let (Some(tok_ple), Some(model_proj), Some(proj_norm)) = (
        &weights.per_layer_tok_embd,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let pdim = g4.ple_dim;
        let tot_p = cfg.n_layers * pdim;
        let ple_raw = tok_ple.lookup_rows(tokens)?;
        let ple_tok = dev.create_f32(&ple_raw);
        activation::scale_inplace(
            dev,
            &ple_tok,
            batch * tot_p,
            (pdim as f32).sqrt() / std::f32::consts::SQRT_2,
        );
        model_proj.linear(
            dev,
            &scratch.residual,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        let proj_scale = 1.0f32 / (h as f32).sqrt();
        let proj_eps = eps / (proj_scale * proj_scale);
        norm::rms_norm_scaled_add_residual(
            dev,
            &scratch.gate,
            proj_norm,
            &ple_tok,
            batch * cfg.n_layers,
            pdim,
            proj_eps,
            1.0 / std::f32::consts::SQRT_2,
        );
        Some(ple_tok)
    } else {
        None
    };
    dev.sync()?;
    prof.embed_and_ple_init_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let shared_start = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let can_prune_shared = batch > 1
        && g4.n_kv_shared_layers > 0
        && shared_start < cfg.n_layers
        && weights.layers[shared_start..]
            .iter()
            .all(|l| !l.has_kv_write);
    let mut cur_batch = batch;
    let mut cur_start_pos = start_pos;
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        if can_prune_shared && l_idx == shared_start {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, h);
            cur_batch = 1;
            cur_start_pos = start_pos + batch - 1;
            cur_tok_offset = batch - 1;
            pre_normed_ready = false;
        }
        let hd = layer.head_dim;
        let nh = cfg.n_heads;
        let nkv = layer.n_kv_heads;
        let theta = if layer.is_swa {
            g4.rope_theta_swa
        } else {
            cfg.rope_theta
        };
        let rot_dim = if layer.is_swa {
            g4.rope_dim_swa.min(hd)
        } else {
            g4.rope_dim_global.min(hd)
        };
        let custom_freqs = if !layer.is_swa {
            weights.rope_freqs.as_ref()
        } else {
            None
        };

        let tq = Instant::now();
        if !pre_normed_ready {
            norm::rms_norm(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
        }
        pre_normed_ready = false;
        if let Some(wqkv) = &layer.wqkv {
            wqkv.linear_with_q8_1(
                dev,
                &scratch.normed,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                cur_batch,
            );
        } else {
            if let Some(wq) = &layer.wq {
                wq.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
            }
            if layer.has_kv_write {
                if let Some(wk) = &layer.wk {
                    wk.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.k,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch,
                    );
                }
                if let Some(wv) = &layer.wv {
                    wv.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        cur_batch,
                    );
                }
            }
        }
        dev.sync()?;
        prof.qkv_proj_ms += tq.elapsed().as_secs_f64() * 1000.0;

        let tr = Instant::now();
        let rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: 0,
            theta,
            neox: cfg.rope_neox,
            inverse: false,
            custom_freqs,
            v_rms_norm: true,
            tie_k_v: layer.tie_k_v,
            write_kv: layer.has_kv_write,
        };
        if layer.wqkv.is_some() {
            rope::fused_rope_kv_write_packed_qkv(
                dev,
                &scratch.gate,
                &scratch.q,
                Some(&layer.attn_q_norm),
                layer.attn_k_norm.as_ref(),
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                cur_start_pos,
                cur_batch,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                eps,
                kv.config.dtype.is_q8(),
                rcfg,
            );
        } else if layer.has_kv_write {
            rope::fused_rope_kv_write_ex(
                dev,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                Some(&layer.attn_q_norm),
                layer.attn_k_norm.as_ref(),
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                cur_start_pos,
                cur_batch,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                eps,
                kv.config.dtype.is_q8(),
                rcfg,
            );
        } else {
            rope::rms_norm_rope_inplace(
                dev,
                &scratch.q,
                &layer.attn_q_norm,
                cur_start_pos,
                cur_batch,
                nh,
                hd,
                eps,
                rcfg,
            );
        }
        dev.sync()?;
        prof.rope_kv_ms += tr.elapsed().as_secs_f64() * 1000.0;

        let ta = Instant::now();
        let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0);
        let window_size = if layer.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        attention::flash_attention_ex_with_split(
            dev,
            &scratch.q,
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            &scratch.attn_out,
            Some(&scratch.attn_split_out),
            cur_start_pos,
            cur_batch,
            nh,
            nkv,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[l_idx],
            kv.config.dtype.is_q8(),
            attention::AttnConfig {
                scale: attn_scale,
                window_size,
                sinks: None,
            },
        );
        dev.sync()?;
        prof.flash_attn_ms += ta.elapsed().as_secs_f64() * 1000.0;

        let to = Instant::now();
        layer.wo.linear_with_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.x,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            cur_batch,
        );
        let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
        if dense_only {
            norm::fused_post_add_pre_rms_norm(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
        } else {
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                cur_batch,
                h,
                eps,
            );
        }
        dev.sync()?;
        prof.o_proj_ms += to.elapsed().as_secs_f64() * 1000.0;

        let tf = Instant::now();
        if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            let inter = dg.rows();
            if cur_batch == 1
                && let (
                    WeightMatrix::Q4_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q4_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        scales_per_row_u32: u_spr,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && *g_spr == *u_spr
            {
                gemv::gemv_q4_0_soa_gate_up_geglu_b1(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.normed,
                    &scratch.gate,
                    inter,
                    h,
                    *g_spr,
                );
            } else if cur_batch == 1
                && scratch.normed.len.is_multiple_of(4)
                && h.is_multiple_of(32)
                && let (
                    WeightMatrix::Q8_0SoA {
                        qs: g_qs,
                        scales: g_sc,
                        rows: g_rows,
                        cols: g_cols,
                        qs_row_stride_u32: g_qs_stride,
                        scales_per_row_u32: g_spr,
                    },
                    WeightMatrix::Q8_0SoA {
                        qs: u_qs,
                        scales: u_sc,
                        rows: u_rows,
                        cols: u_cols,
                        qs_row_stride_u32: u_qs_stride,
                        scales_per_row_u32: u_spr,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
            {
                if dev.supports_native_dp4a && inter >= 64 {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        1,
                        h,
                    );
                    gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.gate,
                        inter,
                        h,
                        *g_qs_stride,
                        *g_spr,
                    );
                } else {
                    gemv::gemv_q8_0_soa_gate_up_geglu_b1_strided(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.normed,
                        &scratch.gate,
                        inter,
                        h,
                        *g_qs_stride,
                        *g_spr,
                    );
                }
            } else {
                dg.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
                du.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.up,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    cur_batch,
                );
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
            dd.linear_with_q8_1(
                dev,
                &scratch.gate,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                cur_batch,
            );
        }
        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let next_pre_w = if l_idx + 1 < weights.layers.len() {
            (!(can_prune_shared && l_idx + 1 == shared_start))
                .then(|| &weights.layers[l_idx + 1].attn_norm)
        } else if cur_batch == 1 {
            Some(output_norm)
        } else {
            None
        };
        if !has_ple {
            pre_normed_ready = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                &scratch.normed,
                next_pre_w,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        } else {
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                cur_batch,
                h,
                eps,
            );
        }
        dev.sync()?;
        prof.ffn_ms += tf.elapsed().as_secs_f64() * 1000.0;

        let tp = Instant::now();
        if let (Some(ple_tok), Some(pgate), Some(pproj), Some(ppn)) = (
            &ple_per_layer,
            &layer.ple_inp_gate,
            &layer.ple_proj,
            &layer.ple_post_norm,
        ) {
            let pdim = g4.ple_dim;
            let tot_p = cfg.n_layers * pdim;
            if cur_batch == 1
                && let WeightMatrix::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } = pgate
                && *rows == pdim
                && *cols == h
            {
                gemv::gemv_q4_0_soa_ple_gate_mul_b1(
                    dev,
                    qs,
                    scales,
                    &scratch.residual,
                    ple_tok,
                    &scratch.up,
                    pdim,
                    h,
                    *scales_per_row_u32,
                    cur_tok_offset * tot_p + l_idx * pdim,
                );
            } else {
                pgate.linear(
                    dev,
                    &scratch.residual,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                activation::ple_gate_mul(
                    dev,
                    ple_tok,
                    &scratch.gate,
                    &scratch.up,
                    cur_batch,
                    tot_p,
                    cur_tok_offset,
                    l_idx * pdim,
                    pdim,
                );
            }
            pproj.linear(
                dev,
                &scratch.up,
                &scratch.x,
                &scratch.partial_scratch,
                cur_batch,
            );
            pre_normed_ready = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                ppn,
                &scratch.residual,
                &scratch.normed,
                next_pre_w,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        }
        dev.sync()?;
        prof.ple_layer_ms += tp.elapsed().as_secs_f64() * 1000.0;
    }

    let tl = Instant::now();
    if cur_batch == 1 {
        if !pre_normed_ready {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                1,
                h,
                eps,
            );
        }
    } else {
        copy_slice(
            dev,
            &scratch.residual,
            &scratch.x,
            (cur_batch - 1) * h,
            0,
            h,
        );
        norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, 1, h, eps);
    }
    output_head.linear_with_q8_1(
        dev,
        &scratch.normed,
        &scratch.logits,
        &scratch.partial_scratch,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        1,
    );
    if cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_tanh(
            dev,
            &scratch.logits,
            cfg.vocab_size,
            cfg.frontier.final_logit_softcap,
        );
    }
    dev.sync()?;
    prof.lm_head_ms = tl.elapsed().as_secs_f64() * 1000.0;
    prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    prof.kernel_launches = dev.launch_count();
    Ok(prof)
}

/// Synchronized per-operator GPU decode breakdown (`batch=1`) for Gemma 4 profiling.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_decode(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Gemma4DecodeProfile> {
    gpu_profile_gemma4_batch(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        &[token],
        kv,
        seq,
        start_pos,
        scratch,
    )
}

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
