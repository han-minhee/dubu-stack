use super::*;

use crate::models::arch::{load_frontier_ffn_weights, load_opt_matrix, load_opt_vec, load_vec};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec,
};
use dubu_core::core::ShardFile;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::Device;

pub(super) fn gguf_indexer_names(l: usize) -> ([String; 2], [String; 2], [String; 2], [String; 2]) {
    (
        [
            format!("blk.{l}.indexer.q_proj.weight"),
            format!("blk.{l}.index_q_proj.weight"),
        ],
        [
            format!("blk.{l}.indexer.k_proj.weight"),
            format!("blk.{l}.index_k_proj.weight"),
        ],
        [
            format!("blk.{l}.indexer.q_norm.weight"),
            format!("blk.{l}.index_q_norm.weight"),
        ],
        [
            format!("blk.{l}.indexer.k_norm.weight"),
            format!("blk.{l}.index_k_norm.weight"),
        ],
    )
}

pub(super) fn first_gguf_key(gguf: &GgufFile, candidates: &[String; 2]) -> Option<String> {
    candidates
        .iter()
        .find(|k| gguf.tensors.contains_key(k.as_str()))
        .cloned()
}

pub(super) fn first_shard_key(shard: &ShardFile, candidates: &[String; 2]) -> Option<String> {
    candidates
        .iter()
        .find(|k| shard.has_tensor(k.as_str()))
        .cloned()
}

pub(super) use crate::models::arch::load_gguf_matrix_sharded_bf16 as load_gguf_matrix_sharded;

pub fn load_minimax_m3_weights_shard(
    dev: &Device,
    shard: &ShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MiniMaxM3Weights> {
    let mm = &cfg.frontier.minimax_m3;
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);
    let mut ordered_layers: Vec<(u64, usize, usize)> = layer_range
        .enumerate()
        .map(|(slot_idx, l)| {
            let off = [
                format!("blk.{l}.ffn_down_exps.weight"),
                format!("blk.{l}.ffn_down.weight"),
                format!("blk.{l}.attn_q.weight"),
            ]
            .iter()
            .map(|k| shard.tensor_start_offset(k))
            .min()
            .unwrap_or(u64::MAX);
            (off, slot_idx, l)
        })
        .collect();
    ordered_layers.sort_unstable_by_key(|&(off, slot_idx, _)| (off, slot_idx));

    let mut slots: Vec<Option<MiniMaxM3LayerWeights>> =
        (0..ordered_layers.len()).map(|_| None).collect();

    dev.with_persistent_allocations(|| -> Result<()> {
        for (_, slot_idx, l) in ordered_layers {
            let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
            let iq_key = first_shard_key(shard, &iq_names);
            let ik_key = first_shard_key(shard, &ik_names);
            let iqn_key = first_shard_key(shard, &iqn_names);
            let ikn_key = first_shard_key(shard, &ikn_names);

            let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();

            let index_q_proj = if is_msa {
                if let Some(k) = iq_key.as_deref() {
                    load_shard_opt_matrix(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_k_proj = if is_msa {
                if let Some(k) = ik_key.as_deref() {
                    load_shard_opt_matrix(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_q_norm = if is_msa {
                if let Some(k) = iqn_key.as_deref() {
                    load_shard_opt_vec(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_k_norm = if is_msa {
                if let Some(k) = ikn_key.as_deref() {
                    load_shard_opt_vec(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };

            let attn_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_norm.weight"), bytes)?;
            let wq = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_q.weight"), bytes)?;
            let wk = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?;
            let wv = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?;
            let wo = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?;
            let q_norm = load_shard_vec(dev, shard, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
            let k_norm = load_shard_vec(dev, shard, &format!("blk.{l}.attn_k_norm.weight"), bytes)?;
            let ffn_norm = load_shard_vec(dev, shard, &format!("blk.{l}.ffn_norm.weight"), bytes)?;

            let ffn = if cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead {
                let gate =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate.weight"), bytes)?;
                let up = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_up.weight"), bytes)?;
                let down =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_down.weight"), bytes)?;
                if down.cols() != gate.rows() || up.rows() != gate.rows() {
                    return Err(ModelError::Unsupported(format!(
                        "MiniMaxM3 dense layer {l} TP shard shape mismatch: gate={}x{}, up={}x{}, down={}x{}",
                        gate.rows(),
                        gate.cols(),
                        up.rows(),
                        up.cols(),
                        down.rows(),
                        down.cols()
                    )));
                }
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down.weight"));
                MiniMaxM3FfnWeights::Dense { gate, up, down }
            } else {
                let router =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
                let exp_probs_b =
                    load_shard_opt_vec(dev, shard, &format!("blk.{l}.exp_probs_b.bias"), bytes)?
                        .or(load_shard_opt_vec(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_exp_probs_b"),
                            bytes,
                        )?);
                let gate_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    bytes,
                )?;
                let up_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    bytes,
                )?;
                let down_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    bytes,
                )?;
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let shared_gate = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    bytes,
                )?;
                let shared_up = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    bytes,
                )?;
                let shared_down = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    bytes,
                )?;
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up_shexp.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down_shexp.weight"));
                MiniMaxM3FfnWeights::PackedMoe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    shared_down,
                }
            };
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_q.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_k.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_v.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_output.weight"));

            slots[slot_idx] = Some(MiniMaxM3LayerWeights {
                global_layer_idx: l,
                attn_norm,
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
                is_msa,
                ffn_norm,
                ffn,
            });
        }
        Ok(())
    })?;

    let layers = slots
        .into_iter()
        .map(|s| s.expect("layer slot populated"))
        .collect();
    Ok(MiniMaxM3Weights { layers })
}

pub fn load_minimax_m3_weights(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MiniMaxM3Weights> {
    let mm = &cfg.frontier.minimax_m3;
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);
    let is_tp = dist.is_some_and(|d| d.is_tp());
    let tp_rank = dist.filter(|d| d.is_tp()).map_or(0, |d| d.rank());
    let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());

    let mut layers = Vec::with_capacity(layer_range.len());
    for l in layer_range {
        let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
        let iq_key = first_gguf_key(gguf, &iq_names);
        let ik_key = first_gguf_key(gguf, &ik_names);
        let iqn_key = first_gguf_key(gguf, &iqn_names);
        let ikn_key = first_gguf_key(gguf, &ikn_names);

        let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();
        let iq = if is_msa {
            if let Some(k) = iq_key.as_deref() {
                load_opt_matrix(dev, gguf, k, opts, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let ik = if is_msa {
            if let Some(k) = ik_key.as_deref() {
                load_opt_matrix(dev, gguf, k, opts, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let iqn = if is_msa {
            if let Some(k) = iqn_key.as_deref() {
                load_opt_vec(dev, gguf, k, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let ikn = if is_msa {
            if let Some(k) = ikn_key.as_deref() {
                load_opt_vec(dev, gguf, k, bytes)?
            } else {
                None
            }
        } else {
            None
        };

        let axis0 = if is_tp { Some(0u8) } else { None };
        let axis1 = if is_tp { Some(1u8) } else { None };
        let wq = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_q.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wk = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_k.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wv = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_v.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wo = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_output.weight"),
            axis1,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;

        let ffn = if cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead {
            MiniMaxM3FfnWeights::Dense {
                gate: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_gate.weight"),
                    axis0,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                up: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_up.weight"),
                    axis0,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                down: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_down.weight"),
                    axis1,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
            }
        } else if is_tp {
            return Err(ModelError::Unsupported(
                "distributed TP MoE on GGUF requires pre-sharded .dubu files (`dubu quantize`)"
                    .into(),
            ));
        } else {
            MiniMaxM3FfnWeights::Legacy(load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?)
        };

        layers.push(MiniMaxM3LayerWeights {
            global_layer_idx: l,
            attn_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?,
            wq,
            wk,
            wv,
            wo,
            q_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_q_norm.weight"), bytes)?,
            k_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_k_norm.weight"), bytes)?,
            index_q_proj: iq,
            index_k_proj: ik,
            index_q_norm: iqn,
            index_k_norm: ikn,
            is_msa,
            ffn_norm: load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?,
            ffn,
        });
    }
    Ok(MiniMaxM3Weights { layers })
}
