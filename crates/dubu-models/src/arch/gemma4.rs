use std::time::Instant;

use dubu_core::DubuShardFile;
use dubu_dist::CommBackend;
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope, uma_quant_kernels,
    uma_quant_v3_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, add_into, copy_slice, cpu_forward_ffn,
    cpu_gelu_tanh, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix,
    cpu_load_opt_matrix_any, cpu_load_opt_vec_any, cpu_load_vec_any, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, dist_exchange_gpu_bf16_peer, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights,
    load_opt_matrix, load_opt_matrix_any, load_opt_vec, load_opt_vec_any, load_vec, load_vec_any,
    mul_broadcast_row,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, PreparedTensor, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_vec, matrix_q8_0_repack_byte_sizes_tp, prepare_matrix_tp_into,
    prepare_qkv_or_merge_tp_into, qkv_q8_0_repack_byte_sizes_tp, read_f32_vector, upload_matrix,
};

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
    pub layer_offset: usize,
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
    load_gemma4_weights_dist(dev, gguf, cfg, opts, None, bytes)
}

pub fn load_gemma4_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Gemma4Weights> {
    let g4 = &cfg.frontier.gemma4;
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let layer_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());
    let (tp_rank, tp_ws) = dist
        .filter(|d| d.is_tp())
        .map_or((0, 1), |d| (d.rank(), d.world_size()));
    if tp_ws > 1 && g4.ple_dim > 0 {
        return Err(ModelError::Unsupported(
            "TP Gemma4 does not yet support PLE layers".into(),
        ));
    }
    let swa_start_shared = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    if is_pp && g4.n_kv_shared_layers > 0 {
        let mut last_swa_donor = None;
        let mut last_global_donor = None;
        for il in 0..cfg.n_layers {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(il)
                .copied()
                .unwrap_or(false);
            if il < swa_start_shared {
                if is_swa {
                    last_swa_donor = Some(il);
                } else {
                    last_global_donor = Some(il);
                }
            } else if layer_range.contains(&il) {
                let donor = if is_swa {
                    last_swa_donor
                } else {
                    last_global_donor
                };
                if let Some(d_layer) = donor
                    && !layer_range.contains(&d_layer)
                {
                    return Err(ModelError::Unsupported(format!(
                        "PP Gemma4 layer {il} shares KV cache with layer {d_layer}, which must reside on the same pipeline stage ({:?})",
                        layer_range
                    )));
                }
            }
        }
    }
    let rope_freqs = load_opt_vec(dev, gguf, "rope_freqs.weight", bytes)?;
    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any_with_opts(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
    )?;
    let per_layer_model_proj =
        load_opt_matrix(dev, gguf, "per_layer_model_proj.weight", opts, bytes)?;
    let per_layer_proj_norm = load_opt_vec(dev, gguf, "per_layer_proj_norm.weight", bytes)?;

    #[derive(Clone, Copy)]
    enum Gemma4TensorJob {
        Qkv { layer: usize, has_kv_write: bool },
        Wo { layer: usize },
        FfnGate { layer: usize },
        FfnUp { layer: usize },
        FfnDown { layer: usize },
    }

    type PreparedQkvResult = (
        Option<PreparedTensor>,
        Option<PreparedTensor>,
        Option<PreparedTensor>,
        Option<PreparedTensor>,
        bool,
    );

    #[allow(clippy::large_enum_variant)]
    enum PreparedGemma4Item {
        Qkv {
            layer: usize,
            qkv: PreparedQkvResult,
        },
        Wo {
            layer: usize,
            tensor: PreparedTensor,
        },
        FfnGate {
            layer: usize,
            tensor: PreparedTensor,
        },
        FfnUp {
            layer: usize,
            tensor: PreparedTensor,
        },
        FfnDown {
            layer: usize,
            tensor: PreparedTensor,
        },
    }

    let mut jobs = Vec::with_capacity(layer_range.len() * 5);
    let mut layer_dense_mlp = Vec::with_capacity(layer_range.len());
    for l in layer_range.clone() {
        let has_kv_write = l < swa_start_shared;
        jobs.push(Gemma4TensorJob::Qkv {
            layer: l,
            has_kv_write,
        });
        jobs.push(Gemma4TensorJob::Wo { layer: l });
        let dense = gguf
            .tensors
            .contains_key(&format!("blk.{l}.ffn_gate.weight"));
        layer_dense_mlp.push((l, dense));
        if dense {
            jobs.push(Gemma4TensorJob::FfnGate { layer: l });
            jobs.push(Gemma4TensorJob::FfnUp { layer: l });
            jobs.push(Gemma4TensorJob::FfnDown { layer: l });
        }
    }

    let mut layers = Vec::with_capacity(layer_range.len());

    dev.with_persistent_allocations(|| {
        std::thread::scope(|scope| -> Result<()> {
            let (req_tx, req_rx) =
                std::sync::mpsc::sync_channel::<(Gemma4TensorJob, Vec<u8>, Vec<u8>)>(4);
            let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<Result<PreparedGemma4Item>>(4);
            scope.spawn(move || {
                while let Ok((job, qs_buf, sc_buf)) = req_rx.recv() {
                    let item = match job {
                        Gemma4TensorJob::Qkv {
                            layer,
                            has_kv_write,
                        } => {
                            let q_name = format!("blk.{layer}.attn_q.weight");
                            let k_name = format!("blk.{layer}.attn_k.weight");
                            let v_name = format!("blk.{layer}.attn_v.weight");
                            prepare_qkv_or_merge_tp_into(
                                gguf,
                                &q_name,
                                has_kv_write.then_some(k_name.as_str()),
                                has_kv_write.then_some(v_name.as_str()),
                                tp_rank,
                                tp_ws,
                                opts,
                                qs_buf,
                                sc_buf,
                            )
                            .map(|qkv| PreparedGemma4Item::Qkv { layer, qkv })
                        }
                        Gemma4TensorJob::Wo { layer } => prepare_matrix_tp_into(
                            gguf,
                            &format!("blk.{layer}.attn_output.weight"),
                            tp_rank,
                            tp_ws,
                            true,
                            opts.repack_soa,
                            qs_buf,
                            sc_buf,
                        )
                        .map(|tensor| PreparedGemma4Item::Wo { layer, tensor }),
                        Gemma4TensorJob::FfnGate { layer } => prepare_matrix_tp_into(
                            gguf,
                            &format!("blk.{layer}.ffn_gate.weight"),
                            tp_rank,
                            tp_ws,
                            false,
                            opts.repack_soa,
                            qs_buf,
                            sc_buf,
                        )
                        .map(|tensor| PreparedGemma4Item::FfnGate { layer, tensor }),
                        Gemma4TensorJob::FfnUp { layer } => prepare_matrix_tp_into(
                            gguf,
                            &format!("blk.{layer}.ffn_up.weight"),
                            tp_rank,
                            tp_ws,
                            false,
                            opts.repack_soa,
                            qs_buf,
                            sc_buf,
                        )
                        .map(|tensor| PreparedGemma4Item::FfnUp { layer, tensor }),
                        Gemma4TensorJob::FfnDown { layer } => prepare_matrix_tp_into(
                            gguf,
                            &format!("blk.{layer}.ffn_down.weight"),
                            tp_rank,
                            tp_ws,
                            true,
                            opts.repack_soa,
                            qs_buf,
                            sc_buf,
                        )
                        .map(|tensor| PreparedGemma4Item::FfnDown { layer, tensor }),
                    };
                    if res_tx.send(item).is_err() {
                        break;
                    }
                }
            });

            const IN_FLIGHT: usize = 4;
            let mut next_submit = 0usize;
            let submit_one = |idx: usize| -> Result<()> {
                let job = jobs[idx];
                let (qs_bytes, sc_bytes) = match job {
                    Gemma4TensorJob::Qkv {
                        layer,
                        has_kv_write,
                    } => {
                        let q_name = format!("blk.{layer}.attn_q.weight");
                        let k_name = format!("blk.{layer}.attn_k.weight");
                        let v_name = format!("blk.{layer}.attn_v.weight");
                        qkv_q8_0_repack_byte_sizes_tp(
                            gguf,
                            &q_name,
                            has_kv_write.then_some(k_name.as_str()),
                            has_kv_write.then_some(v_name.as_str()),
                            tp_ws,
                            opts.repack_soa,
                        )
                    }
                    Gemma4TensorJob::Wo { layer } => matrix_q8_0_repack_byte_sizes_tp(
                        gguf,
                        &format!("blk.{layer}.attn_output.weight"),
                        tp_ws,
                        true,
                    ),
                    Gemma4TensorJob::FfnGate { layer } => matrix_q8_0_repack_byte_sizes_tp(
                        gguf,
                        &format!("blk.{layer}.ffn_gate.weight"),
                        tp_ws,
                        false,
                    ),
                    Gemma4TensorJob::FfnUp { layer } => matrix_q8_0_repack_byte_sizes_tp(
                        gguf,
                        &format!("blk.{layer}.ffn_up.weight"),
                        tp_ws,
                        false,
                    ),
                    Gemma4TensorJob::FfnDown { layer } => matrix_q8_0_repack_byte_sizes_tp(
                        gguf,
                        &format!("blk.{layer}.ffn_down.weight"),
                        tp_ws,
                        true,
                    ),
                };
                // Allocate per-tensor repack buffers on the main thread so glibc places them in
                // main_arena (brk) and reuses resident pages across tensors instead of mmap/munmap.
                let qs_buf = Vec::with_capacity(qs_bytes);
                let sc_buf = Vec::with_capacity(sc_bytes);
                req_tx.send((job, qs_buf, sc_buf)).map_err(|_| {
                    ModelError::Unsupported("weight preparation worker stopped".to_owned())
                })
            };

            while next_submit < IN_FLIGHT.min(jobs.len()) {
                submit_one(next_submit)?;
                next_submit += 1;
            }

            let mut recv_next = || -> Result<PreparedGemma4Item> {
                let item = res_rx.recv().map_err(|_| {
                    ModelError::Unsupported("weight preparation aborted".to_owned())
                })??;
                if next_submit < jobs.len() {
                    submit_one(next_submit)?;
                    next_submit += 1;
                }
                Ok(item)
            };

            for &(l, dense_mlp) in &layer_dense_mlp {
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
                } / tp_ws;
                let head_dim = if is_swa {
                    g4.head_dim_swa
                } else {
                    g4.head_dim_global
                };

                let attn_norm = load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?;
                let (mqkv, mq, mk, mv, tie_k_v) = match recv_next()? {
                    PreparedGemma4Item::Qkv { layer, qkv } if layer == l => qkv,
                    _ => {
                        return Err(ModelError::Unsupported(format!(
                            "unexpected prepared tensor for layer {l} qkv"
                        )));
                    }
                };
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
                let wo_pt = match recv_next()? {
                    PreparedGemma4Item::Wo { layer, tensor } if layer == l => tensor,
                    _ => {
                        return Err(ModelError::Unsupported(format!(
                            "unexpected prepared tensor for layer {l} wo"
                        )));
                    }
                };
                let wo = upload_matrix(dev, wo_pt);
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
                if is_moe && tp_ws > 1 {
                    return Err(ModelError::Unsupported(
                        "TP Gemma4 MoE is not supported yet".into(),
                    ));
                }

                let ffn_dense_mlp = if dense_mlp {
                    let pg = match recv_next()? {
                        PreparedGemma4Item::FfnGate { layer, tensor } if layer == l => tensor,
                        _ => {
                            return Err(ModelError::Unsupported(format!(
                                "unexpected prepared tensor for layer {l} ffn_gate"
                            )));
                        }
                    };
                    let g = upload_matrix(dev, pg);
                    let pu = match recv_next()? {
                        PreparedGemma4Item::FfnUp { layer, tensor } if layer == l => tensor,
                        _ => {
                            return Err(ModelError::Unsupported(format!(
                                "unexpected prepared tensor for layer {l} ffn_up"
                            )));
                        }
                    };
                    let u = upload_matrix(dev, pu);
                    let pd = match recv_next()? {
                        PreparedGemma4Item::FfnDown { layer, tensor } if layer == l => tensor,
                        _ => {
                            return Err(ModelError::Unsupported(format!(
                                "unexpected prepared tensor for layer {l} ffn_down"
                            )));
                        }
                    };
                    let d = upload_matrix(dev, pd);
                    *bytes += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
                    Some((g, u, d))
                } else {
                    None
                };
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
        layer_offset: layer_range.start,
        rope_freqs,
        per_layer_tok_embd,
        per_layer_model_proj,
        per_layer_proj_norm,
    })
}

fn read_shard_opt_vec_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &n in names {
        if shard.has_tensor(n) {
            return Ok(Some(load_shard_vec(dev, shard, n, bytes)?));
        }
    }
    Ok(None)
}

fn read_shard_vec_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    if let Some(v) = read_shard_opt_vec_any(dev, shard, names, bytes)? {
        Ok(v)
    } else {
        Err(ModelError::Unsupported(format!(
            "missing vector tensor in .dubu-shard (tried: {})",
            names.join(", ")
        )))
    }
}

fn read_shard_opt_matrix_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    for &n in names {
        if shard.has_tensor(n) {
            return Ok(Some(load_shard_matrix(dev, shard, n, bytes)?));
        }
    }
    Ok(None)
}

fn read_shard_f32_scalar(shard: &DubuShardFile, name: &str) -> Result<f32> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    match entry.dtype {
        dubu_core::DType::F32 if raw.len() >= 4 => {
            Ok(f32::from_le_bytes(raw[..4].try_into().unwrap()))
        }
        dubu_core::DType::BF16 if raw.len() >= 2 => {
            Ok(half::bf16::from_le_bytes(raw[..2].try_into().unwrap()).to_f32())
        }
        dubu_core::DType::F16 if raw.len() >= 2 => {
            Ok(half::f16::from_le_bytes(raw[..2].try_into().unwrap()).to_f32())
        }
        other => Err(ModelError::Unsupported(format!(
            "unsupported scalar dtype {other:?} for {name}"
        ))),
    }
}

pub fn load_gemma4_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Gemma4Weights> {
    let g4 = &cfg.frontier.gemma4;
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let layer_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());
    let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
    if tp_ws > 1 && g4.ple_dim > 0 {
        return Err(ModelError::Unsupported(
            "TP Gemma4 .dubu-shard does not yet support PLE layers".into(),
        ));
    }
    if is_pp && g4.n_kv_shared_layers > 0 {
        let swa_start_shared = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
        let mut last_swa_donor = None;
        let mut last_global_donor = None;
        for il in 0..cfg.n_layers {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(il)
                .copied()
                .unwrap_or(false);
            if il < swa_start_shared {
                if is_swa {
                    last_swa_donor = Some(il);
                } else {
                    last_global_donor = Some(il);
                }
            } else if layer_range.contains(&il) {
                let donor = if is_swa {
                    last_swa_donor
                } else {
                    last_global_donor
                };
                if let Some(d_layer) = donor
                    && !layer_range.contains(&d_layer)
                {
                    return Err(ModelError::Unsupported(format!(
                        "PP Gemma4 layer {il} shares KV cache with layer {d_layer}, which must reside on the same pipeline stage ({:?})",
                        layer_range
                    )));
                }
            }
        }
    }

    let rope_freqs = load_shard_opt_vec(dev, shard, "rope_freqs.weight", bytes)?;
    let per_layer_tok_embd = HostEmbeddingTable::load_shard_opt_any_with_opts(
        shard,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
    )?;
    let per_layer_model_proj =
        load_shard_opt_matrix(dev, shard, "per_layer_model_proj.weight", bytes)?;
    let per_layer_proj_norm = load_shard_opt_vec(dev, shard, "per_layer_proj_norm.weight", bytes)?;

    let swa_start_shared = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let mut layers = Vec::with_capacity(layer_range.len());
    dev.with_persistent_allocations(|| -> Result<()> {
        for l in layer_range.clone() {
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
            } / tp_ws;
            let head_dim = if is_swa {
                g4.head_dim_swa
            } else {
                g4.head_dim_global
            };

            let attn_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_norm.weight"), bytes)?;
            let wq = Some(load_shard_matrix(
                dev,
                shard,
                &format!("blk.{l}.attn_q.weight"),
                bytes,
            )?);
            let (wk, wv, tie_k_v) = if has_kv_write {
                let k_mat =
                    load_shard_opt_matrix(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?;
                let v_mat =
                    load_shard_opt_matrix(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?;
                let tied = v_mat.is_none();
                (k_mat, v_mat, tied)
            } else {
                (None, None, false)
            };
            let wo = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?;
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_q.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_output.weight"));
            let attn_q_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
            let attn_k_norm = if has_kv_write {
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.attn_k_norm.weight"), bytes)?
            } else {
                None
            };
            let attn_post_norm = read_shard_vec_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.post_attention_norm.weight"),
                    &format!("blk.{l}.attn_post_norm.weight"),
                ],
                bytes,
            )?;

            let ffn_norm = load_shard_vec(dev, shard, &format!("blk.{l}.ffn_norm.weight"), bytes)?;
            let ffn_post_norm = read_shard_vec_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.post_ffw_norm.weight"),
                    &format!("blk.{l}.ffn_post_norm.weight"),
                ],
                bytes,
            )?;

            let ffn_dense_mlp = if shard.has_tensor(&format!("blk.{l}.ffn_gate.weight")) {
                let g = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate.weight"), bytes)?;
                let u = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_up.weight"), bytes)?;
                let d = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_down.weight"), bytes)?;
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down.weight"));
                Some((g, u, d))
            } else {
                None
            };
            let ffn_moe = if cfg.n_experts > 0
                && shard.has_tensor(&format!("blk.{l}.ffn_gate_inp.weight"))
            {
                if tp_ws > 1 {
                    return Err(ModelError::Unsupported(
                        "TP Gemma4 MoE .dubu-shard is not supported yet".into(),
                    ));
                }
                let router =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
                let exp_probs_b =
                    load_shard_opt_vec(dev, shard, &format!("blk.{l}.exp_probs_b.bias"), bytes)?;
                let gate = crate::weights::load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    bytes,
                )?;
                let up = crate::weights::load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    bytes,
                )?;
                let down = crate::weights::load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    bytes,
                )?;
                let d_ff_local = gate.rows_per_expert();
                Some(FrontierFfnWeights::PackedMoe {
                    router,
                    exp_probs_b,
                    gate,
                    up,
                    down,
                    shared_gate: None,
                    shared_up: None,
                    shared_down: None,
                    shared_gate_inp: None,
                    d_ff_local,
                })
            } else {
                None
            };

            let ffn_pre_norm_2 =
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.ffn_pre_norm_2.weight"), bytes)?;
            let ffn_post_norm_1 = load_shard_opt_vec(
                dev,
                shard,
                &format!("blk.{l}.ffn_post_norm_1.weight"),
                bytes,
            )?;
            let ffn_post_norm_2 = load_shard_opt_vec(
                dev,
                shard,
                &format!("blk.{l}.ffn_post_norm_2.weight"),
                bytes,
            )?;
            let ffn_gate_inp_s =
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.ffn_gate_inp_s.weight"), bytes)?;

            let ple_inp_gate = read_shard_opt_matrix_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.inp_gate.weight"),
                    &format!("blk.{l}.per_layer_inp_gate.weight"),
                ],
                bytes,
            )?;
            let ple_proj = read_shard_opt_matrix_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.proj.weight"),
                    &format!("blk.{l}.per_layer_proj.weight"),
                ],
                bytes,
            )?;
            let ple_post_norm = read_shard_opt_vec_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.post_norm.weight"),
                    &format!("blk.{l}.per_layer_post_norm.weight"),
                ],
                bytes,
            )?;
            let out_scale = [
                format!("blk.{l}.layer_output_scale.weight"),
                format!("blk.{l}.layer_scalar.weight"),
                format!("blk.{l}.out_scale.weight"),
            ]
            .iter()
            .find(|n| shard.has_tensor(n))
            .map(|n| read_shard_f32_scalar(shard, n))
            .transpose()?;

            layers.push(Gemma4LayerWeights {
                is_swa,
                has_kv_write,
                tie_k_v,
                n_kv_heads,
                head_dim,
                attn_norm,
                wqkv: None,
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
    })?;

    Ok(Gemma4Weights {
        layers,
        layer_offset: layer_range.start,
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

fn can_gemv_dp4a_b1(dev: &UmaDevice, w: &WeightMatrix) -> bool {
    w.can_gemv_q8_0_b1() || (dev.supports_native_dp4a && w.can_gemv_q4k_q8_1_b1())
}

fn is_geglu_dp4a_eligible(layer: &Gemma4LayerWeights, h: usize) -> bool {
    if layer.ffn_moe.is_some() {
        return false;
    }
    match layer.ffn_dense_mlp.as_ref() {
        Some((
            WeightMatrix::Q8_0SoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                qs_row_stride_u32: g_qs_stride,
                scales_per_row_u32: g_spr,
                ..
            },
            WeightMatrix::Q8_0SoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                qs_row_stride_u32: u_qs_stride,
                scales_per_row_u32: u_spr,
                ..
            },
            _,
        )) => {
            h.is_multiple_of(32)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && g_qs_stride.is_multiple_of(4)
        }
        Some((
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                ..
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                ..
            },
            _,
        )) => {
            h >= 256
                && h.is_multiple_of(256)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_attn_post_norm_and_chain_ffn(
    dev: &UmaDevice,
    layer: &Gemma4LayerWeights,
    scratch: &crate::scratch::ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> bool {
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    if dense_only {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            true
        } else {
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
            false
        }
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
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_post_norm_and_chain_next(
    dev: &UmaDevice,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    normed: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> (bool, bool) {
    if let Some(pre_w) = next_pre_w {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1 && rows == 1 && cols.is_multiple_of(32) && x_q8_qs.len.is_multiple_of(4) {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                delta,
                post_w,
                residual,
                pre_w,
                x_q8_qs,
                x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            (false, true)
        } else {
            norm::fused_post_add_scale_pre_rms_norm(
                dev, delta, post_w, residual, pre_w, normed, rows, cols, eps, sc,
            );
            (true, false)
        }
    } else if let Some(sc) = out_scale {
        norm::rms_norm_add_residual_and_scale(dev, delta, post_w, residual, rows, cols, eps, sc);
        (false, false)
    } else {
        norm::rms_norm_add_residual(dev, delta, post_w, residual, rows, cols, eps);
        (false, false)
    }
}

fn use_fused_geglu_q8_1() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("UMA_FUSED_GEGLU_Q8")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

fn rms_norm_or_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    scratch: &ExecutionScratch,
    input: &GpuBuffer,
    weight: &GpuBuffer,
    cur_batch: usize,
    h: usize,
    eps: f32,
    wants_fwht_q8_1: bool,
) -> bool {
    if wants_fwht_q8_1
        && cur_batch == 1
        && h.is_multiple_of(32)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        norm::rms_norm_fwht_q8_1_blocksum(
            dev,
            input,
            weight,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            h,
            eps,
        );
        true
    } else {
        norm::rms_norm(dev, input, weight, &scratch.normed, cur_batch, h, eps);
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_qkv_sep_blocksum(
    dev: &UmaDevice,
    layer: &Gemma4LayerWeights,
    scratch: &ExecutionScratch,
    fused_qk: bool,
    qkv_fwht: bool,
    qkv_rot: &GpuBuffer,
    pre_fwht_q8_1_ready: bool,
    cur_batch: usize,
) {
    if !fused_qk && let Some(wq) = &layer.wq {
        if cur_batch == 1
            && pre_fwht_q8_1_ready
            && wq.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.q,
            )
        {
        } else if qkv_fwht && wq.expects_fwht_input() {
            wq.linear_pre_fwht(
                dev,
                qkv_rot,
                &scratch.q,
                &scratch.partial_scratch,
                cur_batch,
            );
        } else {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        }
    }
    if layer.has_kv_write {
        let wq_fwht = layer.wq.as_ref().map(|w| w.expects_fwht_input());
        if !fused_qk && let Some(wk) = &layer.wk {
            if qkv_fwht && wk.expects_fwht_input() {
                wk.linear_pre_fwht(
                    dev,
                    qkv_rot,
                    &scratch.k,
                    &scratch.partial_scratch,
                    cur_batch,
                );
            } else if !fused_qk && wq_fwht == Some(wk.expects_fwht_input()) {
                wk.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wk.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
        if let Some(wv) = &layer.wv {
            let can_reuse = (!fused_qk && wq_fwht == Some(wv.expects_fwht_input()))
                || (layer.has_kv_write
                    && !fused_qk
                    && layer
                        .wk
                        .as_ref()
                        .is_some_and(|w| w.expects_fwht_input() == wv.expects_fwht_input()));
            if qkv_fwht && wv.expects_fwht_input() {
                wv.linear_pre_fwht(
                    dev,
                    qkv_rot,
                    &scratch.v,
                    &scratch.partial_scratch,
                    cur_batch,
                );
            } else if can_reuse {
                wv.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
    }
}

fn tp_all_reduce_gpu_x_inplace(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    let x_buf = scratch.x.clone();
    dist_tp_allreduce_gpu_inplace(dev, comm, &x_buf, scratch, len)
}

#[allow(clippy::too_many_arguments)]
fn tp_all_reduce_and_attn_post_norm_chain_ffn(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    layer: &Gemma4LayerWeights,
    scratch: &mut ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> Result<bool> {
    let Some(d) = tp_dist else {
        return Ok(apply_attn_post_norm_and_chain_ffn(
            dev, layer, scratch, cur_batch, h, eps, use_dp4a,
        ));
    };
    let len = cur_batch * h;
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    let x_buf = scratch.x.clone();
    if dense_only
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            return Ok(true);
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            &layer.attn_post_norm,
            &scratch.residual,
            &layer.ffn_norm,
            &scratch.normed,
            cur_batch,
            h,
            eps,
            1.0f32,
        );
        return Ok(false);
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_attn_post_norm_and_chain_ffn(
        dev, layer, scratch, cur_batch, h, eps, use_dp4a,
    ))
}

#[allow(clippy::too_many_arguments)]
fn tp_all_reduce_and_post_norm_chain_next(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    post_w: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> Result<(bool, bool)> {
    let Some(d) = tp_dist else {
        return Ok(apply_post_norm_and_chain_next(
            dev,
            &scratch.x,
            post_w,
            &scratch.residual,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            next_pre_w,
            chain_q8_1,
            rows,
            cols,
            eps,
            out_scale,
        ));
    };
    let len = rows * cols;
    let x_buf = scratch.x.clone();
    if let Some(pre_w) = next_pre_w
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1
            && rows == 1
            && cols.is_multiple_of(32)
            && scratch.x_q8_qs.len.is_multiple_of(4)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                post_w,
                &scratch.residual,
                pre_w,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            return Ok((false, true));
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            post_w,
            &scratch.residual,
            pre_w,
            &scratch.normed,
            rows,
            cols,
            eps,
            sc,
        );
        return Ok((true, false));
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_post_norm_and_chain_next(
        dev,
        &scratch.x,
        post_w,
        &scratch.residual,
        &scratch.normed,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        next_pre_w,
        chain_q8_1,
        rows,
        cols,
        eps,
        out_scale,
    ))
}

/// Per-step batched multi-slot KV metadata (`B <= MAX_SPEC_VERIFY_K`).
pub struct BatchedDecodeInfo<'a> {
    pub block_tables: &'a GpuBuffer,
    pub positions: &'a GpuBuffer,
    pub seq_lens: &'a GpuBuffer,
    pub max_blocks: usize,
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
    gpu_forward_gemma4_into_scratch_dist(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_into_scratch_dist(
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
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_gemma4_into_scratch_dist_npu(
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
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_into_scratch_dist_npu(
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
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_gemma4_core(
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
        1,
        None,
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch(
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
    verify_k: usize,
) -> Result<()> {
    gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
    verify_k: usize,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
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
        verify_k,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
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
    verify_k: usize,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_gemma4_core(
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
        verify_k,
        None,
        None,
        dist,
        npu,
    )
}

/// Zero-allocation Gemma 4 verification forward: runs `tokens` (`1..=MAX_SPEC_VERIFY_K`)
/// without pruning shared-KV layers and returns greedy argmax token IDs for every token.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k(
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
) -> Result<Vec<u32>> {
    let k = tokens.len();
    assert!(
        (1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&k),
        "gemma4 verify_last_k batch {k} exceeds MAX_SPEC_VERIFY_K"
    );
    gpu_forward_gemma4_core(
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
        k,
        None,
        None,
        None,
        None,
    )?;
    let logits_buf = if k == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    dubu_kernels::sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        k,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..k].to_vec())
}

/// Batched multi-slot Gemma 4 decode logits step (`1..=MAX_SPEC_VERIFY_K` independent sequences).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_decode_batch_logits(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    if batch != seqs.len() || !(1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&batch) {
        return Err(ModelError::Unsupported(format!(
            "gemma4 batched decode requires matching batch in 1..={}, got tokens={batch} seqs={}",
            crate::scratch::MAX_SPEC_VERIFY_K,
            seqs.len()
        )));
    }
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(
            "gemma4 batched decode currently requires F16 or Q8_0 KV cache".into(),
        ));
    }
    let mut positions = Vec::with_capacity(batch);
    let mut seq_lens = Vec::with_capacity(batch);
    let mut max_blocks = 1usize;
    for s in seqs.iter_mut() {
        kv.ensure_capacity(dev, s, s.seq_len + 1)?;
        positions.push(s.seq_len as u32);
        seq_lens.push((s.seq_len + 1) as u32);
        max_blocks = max_blocks.max(s.block_table.len());
    }
    let mut flat_tables = vec![0u32; batch * max_blocks];
    for (b, s) in seqs.iter().enumerate() {
        let len = s.block_table.len();
        flat_tables[b * max_blocks..b * max_blocks + len].copy_from_slice(&s.block_table);
    }
    scratch.ensure_batch_kv(dev, flat_tables.len(), batch);
    dev.write_u32(&scratch.batch_block_tables, &flat_tables);
    dev.write_u32(&scratch.batch_positions, &positions);
    dev.write_u32(&scratch.batch_seq_lens, &seq_lens);
    let g_bt = scratch.batch_block_tables.clone();
    let g_pos = scratch.batch_positions.clone();
    let g_lens = scratch.batch_seq_lens.clone();
    let info = BatchedDecodeInfo {
        block_tables: &g_bt,
        positions: &g_pos,
        seq_lens: &g_lens,
        max_blocks,
    };

    gpu_forward_gemma4_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seqs[0],
        0,
        scratch,
        batch,
        None,
        Some(&info),
        dist,
        None,
    )?;
    for (b, s) in seqs.iter_mut().enumerate() {
        s.seq_len += 1;
        s.token_history.push(tokens[b]);
    }
    Ok(())
}

/// Batched multi-slot Gemma 4 decode step (`1..=MAX_SPEC_VERIFY_K` independent sequences),
/// advancing each sequence by 1 token and returning greedy argmax next-token IDs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_decode_batch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
) -> Result<Vec<u32>> {
    gpu_forward_gemma4_decode_batch_logits(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seqs,
        scratch,
        None,
    )?;
    let batch = tokens.len();
    let logits_buf = if batch == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    dubu_kernels::sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        batch,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..batch].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_scoped(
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
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_gemma4_scoped_dist(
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
        scoped,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_scoped_dist(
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
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_gemma4_scoped_dist_npu(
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
        scoped,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_scoped_dist_npu(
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
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_gemma4_core(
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
        1,
        Some(scoped),
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_gemma4_core(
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
    verify_k: usize,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    batched_decode: Option<&BatchedDecodeInfo<'_>>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let pp_dist = dist.filter(|d| d.is_pp());
    let pp_rank = pp_dist.map_or(0, DistContext::rank);
    let pp_ws = pp_dist.map_or(1, DistContext::world_size);
    const PP_TAG_GEMMA4: u64 = 0x4734_0001;
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let t_total = Instant::now();
    let launches_start = dev.launch_count();
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    if batched_decode.is_none() {
        kv.ensure_capacity(dev, seq, start_pos + batch)?;
    }

    let ple_prefetch = if let (Some(tok_ple), Some(_), Some(_)) = (
        &weights.per_layer_tok_embd,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let ple_scale = (g4.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
        Some(tok_ple.prefetch_rows_async(tokens.to_vec(), ple_scale))
    } else {
        None
    };

    let t_emb = Instant::now();
    if run_embed {
        if let Some(d) = pp_dist
            && pp_rank > 0
        {
            let res_buf = scratch.residual.clone();
            dist_pp_recv_residual(
                dev,
                &*d.comm,
                pp_rank - 1,
                PP_TAG_GEMMA4,
                &res_buf,
                scratch,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
            activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes += token_embd.gpu_bytes();
            }
        }
    }

    // Precompute PLE projected per-layer inputs directly on GPU: `[batch, n_layers * ple_dim]`
    let ple_per_layer = if let (Some(pf), Some(model_proj), Some(proj_norm)) = (
        ple_prefetch,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let pdim = g4.ple_dim;
        model_proj.linear(
            dev,
            &scratch.residual,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        let ple_raw = pf.wait()?;
        let ple_tok = dev.create_f32(&ple_raw);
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
    if run_embed && sync_prof {
        let _ = dev.sync();
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        }
    }

    // During prefill (batch > 1), layers at and after `shared_start` only read earlier KV caches
    // and only the last token's hidden state feeds the output logits.
    let shared_start = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let verify_k = verify_k.clamp(1, batch);
    let can_prune_shared = verify_k == 1
        && pp_dist.is_none()
        && batched_decode.is_none()
        && scoped.as_ref().is_none_or(|s| {
            s.opts.layer_indices.is_none() && !s.opts.capture_layer_hidden && s.opts.run_lm_head
        })
        && batch > 1
        && g4.n_kv_shared_layers > 0
        && shared_start < cfg.n_layers
        && weights.layers[shared_start..]
            .iter()
            .all(|l| !l.has_kv_write);
    let mut cur_batch = batch;
    let mut cur_start_pos = start_pos;
    let use_dp4a = crate::scratch::use_dp4a_gemv(dev);
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;
    let mut pre_q8_1_ready = false;

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l_idx)
        {
            pre_normed_ready = false;
            pre_q8_1_ready = false;
            continue;
        }
        let layer_t0 = Instant::now();
        let layer_launches_before = dev.launch_count();

        if can_prune_shared && l_idx == shared_start {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, h);
            cur_batch = 1;
            cur_start_pos = start_pos + batch - 1;
            cur_tok_offset = batch - 1;
            pre_normed_ready = false;
            pre_q8_1_ready = false;
        }

        let hd = layer.head_dim;
        let nh = cfg.n_heads / tp_ws;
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

        let t_qkv = Instant::now();
        let mut pre_fwht_q8_1_ready = false;
        if !pre_normed_ready && !pre_q8_1_ready {
            let wants_fwht_q8_1 = cur_batch == 1
                && if let Some(wqkv) = &layer.wqkv {
                    wqkv.supports_fwht_q8_1_dp4a(dev)
                } else {
                    layer
                        .wq
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev))
                };
            pre_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                dev,
                scratch,
                &scratch.residual,
                &layer.attn_norm,
                cur_batch,
                h,
                eps,
                wants_fwht_q8_1,
            );
        }
        let consume_pre_q8_1 = pre_q8_1_ready;
        pre_normed_ready = false;
        pre_q8_1_ready = false;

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

        let npu_prefill =
            npu.filter(|n| cur_batch > 1 && cur_batch >= n.config.effective_prefill_min_batch());
        let is_q4h = kv.config.dtype.uses_fwht();
        let v_q_bits = if layer.tie_k_v {
            4u32
        } else {
            kv.config.dtype.v_q_bits()
        };
        let kv_src_idx = kv
            .config
            .layer_specs
            .get(l_idx)
            .and_then(|s| s.shared_source)
            .unwrap_or(l_idx);
        let v_row_stride_u32 = if layer.tie_k_v {
            kv.layer_row_strides[l_idx]
        } else {
            kv.config.layer_v_row_stride_u32(kv_src_idx)
        };
        if let Some(wqkv) = &layer.wqkv {
            if !(npu_prefill.is_some_and(|n| {
                crate::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wqkv,
                    &scratch.normed,
                    &scratch.gate,
                    cur_batch,
                    false,
                )
            }) || (cur_batch == 1
                && ((pre_fwht_q8_1_ready
                    && wqkv.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.gate,
                    ))
                    || (consume_pre_q8_1
                        && wqkv.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                        )))))
            {
                wqkv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
            if is_q4h {
                rope::fused_rope_fwht_kv_asym_write_packed_qkv(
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
                    v_row_stride_u32,
                    eps,
                    rcfg,
                    v_q_bits,
                );
            } else if let Some(bd) = batched_decode {
                rope::fused_rope_kv_write_packed_qkv_batched(
                    dev,
                    &scratch.gate,
                    &scratch.q,
                    Some(&layer.attn_q_norm),
                    layer.attn_k_norm.as_ref(),
                    bd.block_tables,
                    bd.positions,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    cur_batch,
                    bd.max_blocks,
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
            }
        } else {
            let mut fused_qk = false;
            if layer.has_kv_write
                && cur_batch == 1
                && h >= 256
                && h.is_multiple_of(256)
                && scratch.normed.len.is_multiple_of(4)
                && let (
                    Some(WeightMatrix::Q4KSoA {
                        qs: q_qs,
                        scales_mins: q_sm,
                        rows: q_rows,
                        cols: q_cols,
                    }),
                    Some(WeightMatrix::Q4KSoA {
                        qs: k_qs,
                        scales_mins: k_sm,
                        rows: k_rows,
                        cols: k_cols,
                    }),
                ) = (&layer.wq, &layer.wk)
                && *q_cols == h
                && *k_cols == h
                && q_qs.len.is_multiple_of(4)
                && k_qs.len.is_multiple_of(4)
            {
                gemv::gemv_q4k_soa_dual(
                    dev,
                    q_qs,
                    q_sm,
                    *q_rows,
                    k_qs,
                    k_sm,
                    *k_rows,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.k,
                    h,
                    cur_batch,
                );
                fused_qk = true;
            }
            let mut npu_qkv_done = false;
            if !fused_qk
                && let Some(n) = npu_prefill
                && let (Some(wq), Some(wk), Some(wv)) = (&layer.wq, &layer.wk, &layer.wv)
                && (n.should_parallel_split_gemm(
                    dubu_core::DType::F16,
                    cur_batch,
                    wv.rows(),
                    wv.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    cur_batch,
                    wq.rows(),
                    wq.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    cur_batch,
                    wk.rows(),
                    wk.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    cur_batch,
                    wv.rows(),
                    wv.cols(),
                ))
            {
                let q_ok = crate::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wq,
                    &scratch.normed,
                    &scratch.q,
                    cur_batch,
                    false,
                );
                if q_ok {
                    if layer.has_kv_write {
                        crate::npu_bridge::linear_pair_gpu_npu(
                            dev,
                            Some(n),
                            wk,
                            wv,
                            &scratch.normed,
                            &scratch.k,
                            &scratch.v,
                            &scratch.partial_scratch,
                            cur_batch,
                            false,
                        );
                    }
                    npu_qkv_done = true;
                }
            }
            if !npu_qkv_done {
                let qkv_fwht = !fused_qk
                    && (cur_batch > 1 || !use_dp4a)
                    && layer
                        .wq
                        .as_ref()
                        .is_some_and(WeightMatrix::expects_fwht_input);
                let qkv_rot_owned = if qkv_fwht {
                    let needed = cur_batch * h;
                    if scratch.partial_scratch.len >= needed {
                        uma_quant_kernels::fwht_rows_block32(
                            dev,
                            &scratch.normed,
                            &scratch.partial_scratch,
                            needed,
                        );
                        None
                    } else {
                        let buf = dev.empty_f32(needed);
                        uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                        Some(buf)
                    }
                } else {
                    None
                };
                let qkv_rot = qkv_rot_owned.as_ref().unwrap_or(&scratch.partial_scratch);
                linear_qkv_sep_blocksum(
                    dev,
                    layer,
                    scratch,
                    fused_qk,
                    qkv_fwht,
                    qkv_rot,
                    pre_fwht_q8_1_ready,
                    cur_batch,
                );
            }
            if layer.has_kv_write {
                if is_q4h {
                    rope::fused_rope_fwht_kv_asym_write_ex(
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
                        v_row_stride_u32,
                        eps,
                        rcfg,
                        v_q_bits,
                    );
                } else if let Some(bd) = batched_decode {
                    rope::fused_rope_kv_write_ex_batched(
                        dev,
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        Some(&layer.attn_q_norm),
                        layer.attn_k_norm.as_ref(),
                        bd.block_tables,
                        bd.positions,
                        &kv.k_layers[l_idx],
                        &kv.v_layers[l_idx],
                        cur_batch,
                        bd.max_blocks,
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
                }
            } else {
                if let Some(bd) = batched_decode {
                    rope::rms_norm_rope_inplace_batched(
                        dev,
                        &scratch.q,
                        &layer.attn_q_norm,
                        bd.positions,
                        cur_batch,
                        nh,
                        hd,
                        eps,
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
                if is_q4h {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.q,
                        &scratch.q,
                        cur_batch * nh * hd,
                    );
                }
            }
        }

        let qkv_ms = if sync_prof {
            let _ = dev.sync();
            t_qkv.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let t_attn = Instant::now();
        let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0);
        let window_size = if layer.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        let attn_cfg = attention::AttnConfig {
            scale: attn_scale,
            window_size,
            sinks: None,
        };
        let wo_prequantized = if let Some(bd) = batched_decode {
            attention::flash_attention_decode_batched(
                dev,
                &scratch.q,
                bd.block_tables,
                bd.seq_lens,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                cur_batch,
                bd.max_blocks,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attn_cfg,
            );
            false
        } else if is_q4h {
            match v_q_bits {
                3 => uma_quant_v3_kernels::flash_attention_kv_k4v3h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                2 => uma_quant_v3_kernels::flash_attention_kv_k4v2h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                _ => uma_quant_kernels::flash_attention_kv_q4h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    attn_scale,
                    window_size,
                    None,
                ),
            }
            uma_quant_kernels::fwht_rows_block32(
                dev,
                &scratch.attn_out,
                &scratch.attn_out,
                cur_batch * nh * hd,
            );
            false
        } else {
            let preq = cur_batch == 1
                && use_dp4a
                && can_gemv_dp4a_b1(dev, &layer.wo)
                && attention::flash_attention_decode_q8_1(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    Some(&scratch.attn_split_out),
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    kv.config.dtype.is_q8(),
                    attn_cfg,
                );
            if !preq {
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
                    attn_cfg,
                );
            }
            preq
        };

        if !(npu_prefill.is_some_and(|n| {
            crate::npu_bridge::try_linear_npu(
                dev,
                n,
                &layer.wo,
                &scratch.attn_out,
                &scratch.x,
                cur_batch,
                layer.wo.expects_fwht_input(),
            )
        }) || (wo_prequantized
            && layer.wo.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x,
            )))
        {
            layer.wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        }
        let ffn_q8_1_ready = tp_all_reduce_and_attn_post_norm_chain_ffn(
            dev, tp_dist, layer, scratch, cur_batch, h, eps, use_dp4a,
        )?;

        let attn_ms = if sync_prof {
            let _ = dev.sync();
            t_attn.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let t_ffn = Instant::now();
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
                if let Some(n) = npu_prefill
                    && (n.should_parallel_split_gemm(
                        dubu_core::DType::F16,
                        cur_batch,
                        dg.rows(),
                        dg.cols(),
                    ) || n.should_offload_prefill_gemm(
                        dubu_core::DType::F16,
                        cur_batch,
                        dg.rows(),
                        dg.cols(),
                    ))
                {
                    n.record_shared_expert_op();
                    crate::npu_bridge::linear_pair_gpu_npu(
                        dev,
                        Some(n),
                        dg,
                        du,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                        false,
                    );
                } else if dg.expects_fwht_input() && du.expects_fwht_input() {
                    let needed = cur_batch * h;
                    let owned = if scratch.partial_scratch.len >= needed {
                        uma_quant_kernels::fwht_rows_block32(
                            dev,
                            &scratch.normed,
                            &scratch.partial_scratch,
                            needed,
                        );
                        None
                    } else {
                        let buf = dev.empty_f32(needed);
                        uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                        Some(buf)
                    };
                    let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                    dg.linear_pre_fwht(
                        dev,
                        rot,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        cur_batch,
                    );
                    du.linear_pre_fwht(dev, rot, &scratch.up, &scratch.partial_scratch, cur_batch);
                } else {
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
                }
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
                dd.linear_maybe_npu(
                    dev,
                    npu_prefill,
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
            let mut ffn_down_q8_1_ready = false;
            let mut ffn_down_fwht_q8_1_ready = false;
            if npu_prefill.is_some_and(|n| {
                n.should_parallel_split_gemm(dubu_core::DType::F16, cur_batch, dg.rows(), dg.cols())
                    || n.should_offload_prefill_gemm(
                        dubu_core::DType::F16,
                        cur_batch,
                        dg.rows(),
                        dg.cols(),
                    )
            }) {
                crate::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    dg,
                    du,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    cur_batch,
                    false,
                );
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            } else if cur_batch == 1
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
            } else if (1..=dev.profile.dense_gemv_max_batch.min(8)).contains(&cur_batch)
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
                && (cur_batch == 1
                    || (use_dp4a
                        && inter >= 64
                        && use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && dd.can_gemv_q8_0_b1()))
            {
                if use_dp4a && inter >= 64 {
                    if !ffn_q8_1_ready {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            cur_batch,
                            h,
                        );
                    }
                    if cur_batch == 1 {
                        if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && dd.supports_fwht_q8_1_dp4a(dev)
                            && scratch.x_q8_sums_alt.len >= inter / 32
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_fwht_q8_1_ready = true;
                        } else if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && can_gemv_dp4a_b1(dev, dd)
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_q8_1_ready = true;
                        } else {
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
                        }
                    } else {
                        gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                            cur_batch,
                        );
                        ffn_down_q8_1_ready = true;
                    }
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
            } else if dev.supports_f16
                && cur_batch == 1
                && let (
                    WeightMatrix::Q4KSoA {
                        qs: g_qs,
                        scales_mins: g_sm,
                        rows: g_rows,
                        cols: g_cols,
                    },
                    WeightMatrix::Q4KSoA {
                        qs: u_qs,
                        scales_mins: u_sm,
                        rows: u_rows,
                        cols: u_cols,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && h >= 256
                && h.is_multiple_of(256)
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && scratch.normed.len.is_multiple_of(4)
            {
                if use_dp4a
                    && dev.supports_native_dp4a
                    && inter >= 64
                    && scratch.x_q8_qs.len.is_multiple_of(4)
                {
                    if !ffn_q8_1_ready {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            1,
                            h,
                        );
                    }
                    if use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && can_gemv_dp4a_b1(dev, dd)
                    {
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                        );
                        ffn_down_q8_1_ready = true;
                    } else {
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                        );
                    }
                } else {
                    gemv::gemv_q4k_soa_gate_up_geglu(
                        dev,
                        g_qs,
                        g_sm,
                        u_qs,
                        u_sm,
                        &scratch.normed,
                        &scratch.gate,
                        inter,
                        h,
                        cur_batch,
                    );
                }
            } else if (cur_batch > 1 || !use_dp4a)
                && dg.expects_fwht_input()
                && du.expects_fwht_input()
            {
                let needed = cur_batch * h;
                let owned = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.normed,
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let buf = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                    Some(buf)
                };
                let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                dg.linear_pre_fwht(dev, rot, &scratch.gate, &scratch.partial_scratch, cur_batch);
                du.linear_pre_fwht(dev, rot, &scratch.up, &scratch.partial_scratch, cur_batch);
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            } else {
                dg.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
                if cur_batch == 1
                    && !dg.supports_fwht_q8_1_dp4a(dev)
                    && du.supports_fwht_q8_1_dp4a(dev)
                {
                    du.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                } else {
                    du.linear_with_q8_1_reuse_x_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                }
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
            if !(npu_prefill.is_some_and(|n| {
                crate::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    dd,
                    &scratch.gate,
                    &scratch.x,
                    cur_batch,
                    false,
                )
            }) || (ffn_down_fwht_q8_1_ready
                && cur_batch == 1
                && dd.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.x,
                ))
                || (ffn_down_q8_1_ready
                    && dd.linear_prequantized_q8_1_batch(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x,
                        cur_batch,
                    )))
            {
                dd.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }

        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let next_runs = local_l_idx + 1 < weights.layers.len()
            && scoped
                .as_ref()
                .is_none_or(|s| s.should_run_layer(l_idx + 1));
        let (next_pre_w, next_can_q8_1) = if local_l_idx + 1 < weights.layers.len() {
            if !next_runs || (can_prune_shared && l_idx + 1 == shared_start) {
                (None, false)
            } else {
                let nl = &weights.layers[local_l_idx + 1];
                (
                    Some(&nl.attn_norm),
                    nl.wqkv.as_ref().is_some_and(|w| can_gemv_dp4a_b1(dev, w)),
                )
            }
        } else if cur_batch == 1 && run_lm_head && !(pp_dist.is_some() && pp_rank + 1 < pp_ws) {
            (Some(output_norm), can_gemv_dp4a_b1(dev, output_head))
        } else {
            (None, false)
        };
        let chain_q8_1 = cur_batch == 1 && use_dp4a && next_can_q8_1;
        if !has_ple {
            (pre_normed_ready, pre_q8_1_ready) = tp_all_reduce_and_post_norm_chain_next(
                dev,
                tp_dist,
                &layer.ffn_post_norm,
                scratch,
                next_pre_w,
                chain_q8_1,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            )?;
        } else {
            if let Some(d) = tp_dist {
                tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
            }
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
            (pre_normed_ready, pre_q8_1_ready) = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                ppn,
                &scratch.residual,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                next_pre_w,
                chain_q8_1,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        }

        let layer_active_bytes = gemma4_layer_active_bytes(layer, cfg.n_experts_used);
        let layer_kind = if !layer.has_kv_write {
            "gemma4-shared-kv"
        } else if layer.is_swa {
            "gemma4-swa"
        } else {
            "gemma4-global"
        };
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if sync_prof {
                let _ = dev.sync();
                let ffn_ms = t_ffn.elapsed().as_secs_f64() * 1000.0;
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l_idx,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: qkv_ms,
                    rope_kv_ms: 0.0,
                    indexer_ms: 0.0,
                    attn_ms,
                    o_proj_ms: 0.0,
                    ffn_norm_ms: 0.0,
                    ffn_or_moe_ms: ffn_ms,
                    comm_ms: 0.0,
                    other_ms: (total_ms - qkv_ms - attn_ms - ffn_ms).max(0.0),
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (cur_batch - 1) * h;
                sc.layer_hidden
                    .push((l_idx, full[start..start + h].to_vec()));
            }
        }
        if batch > 1
            && !sync_prof
            && dev
                .profile
                .periodic_batch_sync_stride()
                .is_some_and(|n| (l_idx + 1).is_multiple_of(n))
        {
            let _ = dev.sync();
        }
    }

    if let Some(d) = pp_dist
        && pp_rank + 1 < pp_ws
    {
        let res_buf = scratch.residual.clone();
        dist_pp_send_residual(
            dev,
            &*d.comm,
            pp_rank + 1,
            PP_TAG_GEMMA4,
            &res_buf,
            scratch,
            cur_batch * h,
        )?;
        if batched_decode.is_none() {
            seq.seq_len = cur_start_pos + cur_batch;
        }
        if let Some(sc) = scoped.as_mut() {
            if sync_prof {
                let _ = dev.sync();
            }
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
        }
        return Ok(());
    }

    // Extract last `verify_k` token rows, output_norm, lm_head, softcap
    if run_lm_head {
        let t_lm = Instant::now();
        if verify_k == 1 {
            let mut lm_fwht_q8_1_ready = false;
            if cur_batch == 1 {
                if !pre_normed_ready && !pre_q8_1_ready {
                    lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                        dev,
                        scratch,
                        &scratch.residual,
                        output_norm,
                        1,
                        h,
                        eps,
                        output_head.supports_fwht_q8_1_dp4a(dev),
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
                lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                    dev,
                    scratch,
                    &scratch.x,
                    output_norm,
                    1,
                    h,
                    eps,
                    output_head.supports_fwht_q8_1_dp4a(dev),
                );
            }
            if !(cur_batch == 1
                && ((lm_fwht_q8_1_ready
                    && output_head.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.logits,
                    ))
                    || (pre_q8_1_ready
                        && output_head.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.logits,
                        ))))
            {
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.logits,
                    local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        } else {
            if cur_batch == verify_k {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            } else {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (cur_batch - verify_k) * h,
                    0,
                    verify_k * h,
                );
                norm::rms_norm(
                    dev,
                    &scratch.x,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            }
            scratch.ensure_verify_logits(dev, verify_k, local_vocab);
            output_head.linear_with_q8_1(
                dev,
                &scratch.normed,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                verify_k,
            );
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.verify_logits,
                    verify_k * local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
            if sync_prof {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }

    if let Some(sc) = scoped.as_mut() {
        if sync_prof {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }

    if batched_decode.is_none() {
        seq.seq_len = start_pos + batch;
        seq.token_history.extend_from_slice(tokens);
    }
    Ok(())
}

pub(crate) fn gemma4_layer_active_bytes(l: &Gemma4LayerWeights, n_experts_used: usize) -> u64 {
    let mut total = l.wo.gpu_bytes();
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
    total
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
    gpu_profile_gemma4_batch_dist(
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
        None,
    )
}

/// Synchronized per-operator GPU profile for Gemma 4 with optional distributed TP context.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch_dist(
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
    dist: Option<&DistContext>,
) -> Result<Gemma4DecodeProfile> {
    use std::time::Instant;
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let mut prof = Gemma4DecodeProfile::default();
    dev.reset_launch_count();
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    dev.sync()?;
    let t_total = Instant::now();

    let ple_prefetch = if let (Some(tok_ple), Some(_), Some(_)) = (
        &weights.per_layer_tok_embd,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let ple_scale = (g4.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
        Some(tok_ple.prefetch_rows_async(tokens.to_vec(), ple_scale))
    } else {
        None
    };

    let t0 = Instant::now();
    token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
    activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);
    let ple_per_layer = if let (Some(pf), Some(model_proj), Some(proj_norm)) = (
        ple_prefetch,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let pdim = g4.ple_dim;
        model_proj.linear(
            dev,
            &scratch.residual,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        let ple_raw = pf.wait()?;
        let ple_tok = dev.create_f32(&ple_raw);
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
    let use_dp4a = crate::scratch::use_dp4a_gemv(dev);
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;
    let mut pre_q8_1_ready = false;

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
        if can_prune_shared && l_idx == shared_start {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, h);
            cur_batch = 1;
            cur_start_pos = start_pos + batch - 1;
            cur_tok_offset = batch - 1;
            pre_normed_ready = false;
            pre_q8_1_ready = false;
        }
        let hd = layer.head_dim;
        let nh = cfg.n_heads / tp_ws;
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
        let mut pre_fwht_q8_1_ready = false;
        if !pre_normed_ready && !pre_q8_1_ready {
            let wants_fwht_q8_1 = cur_batch == 1
                && if let Some(wqkv) = &layer.wqkv {
                    wqkv.supports_fwht_q8_1_dp4a(dev)
                } else {
                    layer
                        .wq
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev))
                };
            pre_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                dev,
                scratch,
                &scratch.residual,
                &layer.attn_norm,
                cur_batch,
                h,
                eps,
                wants_fwht_q8_1,
            );
        }
        let consume_pre_q8_1 = pre_q8_1_ready;
        pre_normed_ready = false;
        pre_q8_1_ready = false;
        if let Some(wqkv) = &layer.wqkv {
            if !(cur_batch == 1
                && ((pre_fwht_q8_1_ready
                    && wqkv.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.gate,
                    ))
                    || (consume_pre_q8_1
                        && wqkv.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                        ))))
            {
                wqkv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        } else {
            let mut fused_qk = false;
            if layer.has_kv_write
                && cur_batch == 1
                && h >= 256
                && h.is_multiple_of(256)
                && scratch.normed.len.is_multiple_of(4)
                && let (
                    Some(WeightMatrix::Q4KSoA {
                        qs: q_qs,
                        scales_mins: q_sm,
                        rows: q_rows,
                        cols: q_cols,
                    }),
                    Some(WeightMatrix::Q4KSoA {
                        qs: k_qs,
                        scales_mins: k_sm,
                        rows: k_rows,
                        cols: k_cols,
                    }),
                ) = (&layer.wq, &layer.wk)
                && *q_cols == h
                && *k_cols == h
                && q_qs.len.is_multiple_of(4)
                && k_qs.len.is_multiple_of(4)
            {
                gemv::gemv_q4k_soa_dual(
                    dev,
                    q_qs,
                    q_sm,
                    *q_rows,
                    k_qs,
                    k_sm,
                    *k_rows,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.k,
                    h,
                    cur_batch,
                );
                fused_qk = true;
            }
            let qkv_fwht = !fused_qk
                && (cur_batch > 1 || !use_dp4a)
                && layer
                    .wq
                    .as_ref()
                    .is_some_and(WeightMatrix::expects_fwht_input);
            let qkv_rot_owned = if qkv_fwht {
                let needed = cur_batch * h;
                if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.normed,
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let buf = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                    Some(buf)
                }
            } else {
                None
            };
            let qkv_rot = qkv_rot_owned.as_ref().unwrap_or(&scratch.partial_scratch);
            linear_qkv_sep_blocksum(
                dev,
                layer,
                scratch,
                fused_qk,
                qkv_fwht,
                qkv_rot,
                pre_fwht_q8_1_ready,
                cur_batch,
            );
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
        let is_q4h = kv.config.dtype.uses_fwht();
        let v_q_bits = if layer.tie_k_v {
            4u32
        } else {
            kv.config.dtype.v_q_bits()
        };
        let kv_src_idx = kv
            .config
            .layer_specs
            .get(l_idx)
            .and_then(|s| s.shared_source)
            .unwrap_or(l_idx);
        let v_row_stride_u32 = if layer.tie_k_v {
            kv.layer_row_strides[l_idx]
        } else {
            kv.config.layer_v_row_stride_u32(kv_src_idx)
        };
        if layer.wqkv.is_some() {
            if is_q4h {
                rope::fused_rope_fwht_kv_asym_write_packed_qkv(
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
                    v_row_stride_u32,
                    eps,
                    rcfg,
                    v_q_bits,
                );
            } else {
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
            }
        } else if layer.has_kv_write {
            if is_q4h {
                rope::fused_rope_fwht_kv_asym_write_ex(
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
                    v_row_stride_u32,
                    eps,
                    rcfg,
                    v_q_bits,
                );
            } else {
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
            }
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
            if is_q4h {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q,
                    &scratch.q,
                    cur_batch * nh * hd,
                );
            }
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
        let attn_cfg = attention::AttnConfig {
            scale: attn_scale,
            window_size,
            sinks: None,
        };
        let wo_prequantized = if is_q4h {
            match v_q_bits {
                3 => uma_quant_v3_kernels::flash_attention_kv_k4v3h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                2 => uma_quant_v3_kernels::flash_attention_kv_k4v2h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                _ => uma_quant_kernels::flash_attention_kv_q4h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    attn_scale,
                    window_size,
                    None,
                ),
            }
            uma_quant_kernels::fwht_rows_block32(
                dev,
                &scratch.attn_out,
                &scratch.attn_out,
                cur_batch * nh * hd,
            );
            false
        } else {
            let preq = cur_batch == 1
                && use_dp4a
                && can_gemv_dp4a_b1(dev, &layer.wo)
                && attention::flash_attention_decode_q8_1(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    Some(&scratch.attn_split_out),
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    kv.config.dtype.is_q8(),
                    attn_cfg,
                );
            if !preq {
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
                    attn_cfg,
                );
            }
            preq
        };
        dev.sync()?;
        prof.flash_attn_ms += ta.elapsed().as_secs_f64() * 1000.0;

        let to = Instant::now();
        if !(wo_prequantized
            && layer.wo.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x,
            ))
        {
            layer.wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        }
        let ffn_q8_1_ready = tp_all_reduce_and_attn_post_norm_chain_ffn(
            dev, tp_dist, layer, scratch, cur_batch, h, eps, use_dp4a,
        )?;
        dev.sync()?;
        prof.o_proj_ms += to.elapsed().as_secs_f64() * 1000.0;

        let tf = Instant::now();
        if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            let inter = dg.rows();
            let mut ffn_down_q8_1_ready = false;
            let mut ffn_down_fwht_q8_1_ready = false;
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
            } else if (1..=dev.profile.dense_gemv_max_batch.min(8)).contains(&cur_batch)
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
                && (cur_batch == 1
                    || (use_dp4a
                        && inter >= 64
                        && use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && dd.can_gemv_q8_0_b1()))
            {
                if use_dp4a && inter >= 64 {
                    if !ffn_q8_1_ready {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            cur_batch,
                            h,
                        );
                    }
                    if cur_batch == 1 {
                        if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && dd.supports_fwht_q8_1_dp4a(dev)
                            && scratch.x_q8_sums_alt.len >= inter / 32
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_fwht_q8_1_ready = true;
                        } else if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && can_gemv_dp4a_b1(dev, dd)
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_q8_1_ready = true;
                        } else {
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
                        }
                    } else {
                        gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                            cur_batch,
                        );
                        ffn_down_q8_1_ready = true;
                    }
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
            } else if dev.supports_f16
                && cur_batch == 1
                && let (
                    WeightMatrix::Q4KSoA {
                        qs: g_qs,
                        scales_mins: g_sm,
                        rows: g_rows,
                        cols: g_cols,
                    },
                    WeightMatrix::Q4KSoA {
                        qs: u_qs,
                        scales_mins: u_sm,
                        rows: u_rows,
                        cols: u_cols,
                    },
                ) = (dg, du)
                && *g_rows == inter
                && *u_rows == inter
                && *g_cols == h
                && *u_cols == h
                && h >= 256
                && h.is_multiple_of(256)
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && scratch.normed.len.is_multiple_of(4)
            {
                if use_dp4a
                    && dev.supports_native_dp4a
                    && inter >= 64
                    && scratch.x_q8_qs.len.is_multiple_of(4)
                {
                    if !ffn_q8_1_ready {
                        gemv::quantize_f32_to_q8_1(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            1,
                            h,
                        );
                    }
                    if use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && can_gemv_dp4a_b1(dev, dd)
                    {
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                        );
                        ffn_down_q8_1_ready = true;
                    } else {
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                        );
                    }
                } else {
                    gemv::gemv_q4k_soa_gate_up_geglu(
                        dev,
                        g_qs,
                        g_sm,
                        u_qs,
                        u_sm,
                        &scratch.normed,
                        &scratch.gate,
                        inter,
                        h,
                        cur_batch,
                    );
                }
            } else if (cur_batch > 1 || !use_dp4a)
                && dg.expects_fwht_input()
                && du.expects_fwht_input()
            {
                let needed = cur_batch * h;
                let owned = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.normed,
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let buf = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                    Some(buf)
                };
                let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                dg.linear_pre_fwht(dev, rot, &scratch.gate, &scratch.partial_scratch, cur_batch);
                du.linear_pre_fwht(dev, rot, &scratch.up, &scratch.partial_scratch, cur_batch);
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            } else {
                dg.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
                if cur_batch == 1
                    && !dg.supports_fwht_q8_1_dp4a(dev)
                    && du.supports_fwht_q8_1_dp4a(dev)
                {
                    du.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                } else {
                    du.linear_with_q8_1_reuse_x_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                }
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            }
            if !(ffn_down_fwht_q8_1_ready
                && cur_batch == 1
                && dd.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.x,
                ))
                && !(ffn_down_q8_1_ready
                    && dd.linear_prequantized_q8_1_batch(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x,
                        cur_batch,
                    ))
            {
                dd.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
            if let Some(d) = tp_dist {
                tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
            }
        }
        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let (next_pre_w, next_can_q8_1) = if local_l_idx + 1 < weights.layers.len() {
            if can_prune_shared && l_idx + 1 == shared_start {
                (None, false)
            } else {
                let nl = &weights.layers[local_l_idx + 1];
                (
                    Some(&nl.attn_norm),
                    nl.wqkv.as_ref().is_some_and(|w| can_gemv_dp4a_b1(dev, w)),
                )
            }
        } else if cur_batch == 1 {
            (Some(output_norm), can_gemv_dp4a_b1(dev, output_head))
        } else {
            (None, false)
        };
        let chain_q8_1 = cur_batch == 1 && use_dp4a && next_can_q8_1;
        if !has_ple {
            (pre_normed_ready, pre_q8_1_ready) = tp_all_reduce_and_post_norm_chain_next(
                dev,
                tp_dist,
                &layer.ffn_post_norm,
                scratch,
                next_pre_w,
                chain_q8_1,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            )?;
        } else {
            if let Some(d) = tp_dist {
                tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
            }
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
            (pre_normed_ready, pre_q8_1_ready) = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                ppn,
                &scratch.residual,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                next_pre_w,
                chain_q8_1,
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
    let mut lm_fwht_q8_1_ready = false;
    if cur_batch == 1 {
        if !pre_normed_ready && !pre_q8_1_ready {
            lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                dev,
                scratch,
                &scratch.residual,
                output_norm,
                1,
                h,
                eps,
                output_head.supports_fwht_q8_1_dp4a(dev),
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
        lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
            dev,
            scratch,
            &scratch.x,
            output_norm,
            1,
            h,
            eps,
            output_head.supports_fwht_q8_1_dp4a(dev),
        );
    }
    if !(cur_batch == 1
        && ((lm_fwht_q8_1_ready
            && output_head.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.logits,
            ))
            || (pre_q8_1_ready
                && output_head.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.logits,
                ))))
    {
        output_head.linear_with_q8_1_blocksum(
            dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
        );
    }
    if cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_tanh(
            dev,
            &scratch.logits,
            local_vocab,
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
