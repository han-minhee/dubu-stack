use super::*;

use crate::core::ShardFile;
use crate::gguf::GgufFile;
use crate::kernels::{Device, GpuBuffer};
use crate::models::arch::{
    FrontierFfnWeights, HostEmbeddingTable, load_frontier_ffn_weights, load_opt_matrix,
    load_opt_matrix_any, load_opt_vec, load_opt_vec_any, load_vec, load_vec_any,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{
    LoadOptions, PreparedTensor, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_vec, matrix_q8_0_repack_byte_sizes_tp, prepare_matrix_tp_into,
    prepare_qkv_or_merge_tp_into, qkv_q8_0_repack_byte_sizes_tp, read_f32_vector, upload_matrix,
};

pub fn load_gemma4_weights(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Gemma4Weights> {
    load_gemma4_weights_dist(dev, gguf, cfg, opts, None, bytes)
}

pub fn load_gemma4_weights_dist(
    dev: &Device,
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
    let topo = crate::core::MemoryTopology::detect_with_override(opts.memory_channels.as_deref());
    let uma_budget = crate::core::MemoryBudget::for_topology(&topo);
    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any_with_policy(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        opts.memory_policy,
        *bytes,
        uma_budget.allocatable_bytes(),
        Some(&topo),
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
                gguf.advise_dontneed_tensor(&format!("blk.{l}.attn_q.weight"));
                if has_kv_write {
                    gguf.advise_dontneed_tensor(&format!("blk.{l}.attn_k.weight"));
                    gguf.advise_dontneed_tensor(&format!("blk.{l}.attn_v.weight"));
                }
                let wo_pt = match recv_next()? {
                    PreparedGemma4Item::Wo { layer, tensor } if layer == l => tensor,
                    _ => {
                        return Err(ModelError::Unsupported(format!(
                            "unexpected prepared tensor for layer {l} wo"
                        )));
                    }
                };
                let wo = upload_matrix(dev, wo_pt);
                gguf.advise_dontneed_tensor(&format!("blk.{l}.attn_output.weight"));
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
                    gguf.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate.weight"));
                    gguf.advise_dontneed_tensor(&format!("blk.{l}.ffn_up.weight"));
                    gguf.advise_dontneed_tensor(&format!("blk.{l}.ffn_down.weight"));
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

pub(super) fn read_shard_opt_vec_any(
    dev: &Device,
    shard: &ShardFile,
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

pub(super) fn read_shard_vec_any(
    dev: &Device,
    shard: &ShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    if let Some(v) = read_shard_opt_vec_any(dev, shard, names, bytes)? {
        Ok(v)
    } else {
        Err(ModelError::Unsupported(format!(
            "missing vector tensor in .dubu (tried: {})",
            names.join(", ")
        )))
    }
}

pub(super) fn read_shard_opt_matrix_any(
    dev: &Device,
    shard: &ShardFile,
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

pub(super) fn read_shard_f32_scalar(shard: &ShardFile, name: &str) -> Result<f32> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    match entry.dtype {
        crate::core::DType::F32 if raw.len() >= 4 => {
            Ok(f32::from_le_bytes(raw[..4].try_into().unwrap()))
        }
        crate::core::DType::BF16 if raw.len() >= 2 => {
            Ok(half::bf16::from_le_bytes(raw[..2].try_into().unwrap()).to_f32())
        }
        crate::core::DType::F16 if raw.len() >= 2 => {
            Ok(half::f16::from_le_bytes(raw[..2].try_into().unwrap()).to_f32())
        }
        other => Err(ModelError::Unsupported(format!(
            "unsupported scalar dtype {other:?} for {name}"
        ))),
    }
}

pub fn load_gemma4_weights_shard(
    dev: &Device,
    shard: &ShardFile,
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
            "TP Gemma4 .dubu does not yet support PLE layers".into(),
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
    let topo = crate::core::MemoryTopology::detect_with_override(opts.memory_channels.as_deref());
    let uma_budget = crate::core::MemoryBudget::for_topology(&topo);
    let per_layer_tok_embd = HostEmbeddingTable::load_shard_opt_any_with_policy(
        shard,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        opts.memory_policy,
        *bytes,
        uma_budget.allocatable_bytes(),
        Some(&topo),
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
                        "TP Gemma4 MoE .dubu is not supported yet".into(),
                    ));
                }
                let router =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
                let exp_probs_b =
                    load_shard_opt_vec(dev, shard, &format!("blk.{l}.exp_probs_b.bias"), bytes)?;
                let gate = crate::models::weights::load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    bytes,
                )?;
                let up = crate::models::weights::load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    bytes,
                )?;
                let down = crate::models::weights::load_shard_packed_moe(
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
