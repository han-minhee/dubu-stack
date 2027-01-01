use super::*;

use crate::models::arch::{
    FrontierFfnWeights, HostEmbeddingTable, load_3d_matrix_slices, load_frontier_ffn_weights,
    load_matrix, load_opt_matrix, load_opt_vec, load_vec,
};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
use dubu_core::core::{ShardFile, SsdOffloadMode};
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::Device;

pub(super) fn load_mhc(
    dev: &Device,
    gguf: &GgufFile,
    prefix: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<DeepSeekMhcWeights> {
    Ok(DeepSeekMhcWeights {
        fn_w: load_matrix(dev, gguf, &format!("{prefix}_fn.weight"), opts, bytes)?,
        base: load_vec(dev, gguf, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_vec(dev, gguf, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

pub fn load_deepseek41_weights(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<DeepSeekV41Weights> {
    let ds = &cfg.frontier.deepseek41;
    let engram_names = ["per_layer_token_embd.weight", "per_layer_tok_embd.weight"];
    let per_layer_tok_embd = if opts.ssd_offload.mode == SsdOffloadMode::Off {
        let mut found = None;
        for name in engram_names {
            if let Some(m) = load_opt_matrix(dev, gguf, name, opts, bytes)? {
                found = Some(EngramTable::Gpu(Box::new(m)));
                break;
            }
        }
        found
    } else {
        let topo =
            dubu_core::core::MemoryTopology::detect_with_override(opts.memory_channels.as_deref());
        let uma_budget = dubu_core::core::MemoryBudget::for_topology(&topo);
        HostEmbeddingTable::load_opt_any_with_policy(
            gguf,
            &engram_names,
            &opts.ssd_offload,
            opts.memory_policy,
            *bytes,
            uma_budget.allocatable_bytes(),
            Some(&topo),
        )?
        .map(EngramTable::Offloaded)
    };
    let per_layer_tok_embd_scale = if gguf.tensors.contains_key("per_layer_token_embd.scale") {
        read_f32_vector(gguf, "per_layer_token_embd.scale")?
            .into_iter()
            .next()
            .unwrap_or(1.0)
    } else if gguf.tensors.contains_key("per_layer_tok_embd.scale") {
        read_f32_vector(gguf, "per_layer_tok_embd.scale")?
            .into_iter()
            .next()
            .unwrap_or(1.0)
    } else {
        1.0
    };
    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in 0..cfg.n_layers {
        let engram = if ds.engram_layers.contains(&l) {
            let layer_hash_idx = ds.engram_layers.iter().position(|&el| el == l).unwrap_or(0);
            Some(DeepSeekEngramWeights {
                engram_kv: load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{l}.engram_kv.weight"),
                    opts,
                    bytes,
                )?,
                engram_gate: load_vec(dev, gguf, &format!("blk.{l}.engram_gate.weight"), bytes)?,
                table: None,
                layer_hash_idx,
            })
        } else {
            None
        };
        layers.push(DeepSeekLayerWeights {
            attn_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?,
            attn_sinks: load_opt_vec(dev, gguf, &format!("blk.{l}.attn_sinks.weight"), bytes)?,
            wq_a: load_matrix(dev, gguf, &format!("blk.{l}.attn_q_a.weight"), opts, bytes)?,
            attn_q_a_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_q_a_norm.weight"), bytes)?,
            wq_b: load_matrix(dev, gguf, &format!("blk.{l}.attn_q_b.weight"), opts, bytes)?,
            wkv: load_matrix(dev, gguf, &format!("blk.{l}.attn_kv.weight"), opts, bytes)?,
            attn_kv_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_kv_norm.weight"), bytes)?,
            wo_a: load_3d_matrix_slices(
                dev,
                gguf,
                &format!("blk.{l}.attn_out_a.weight"),
                opts,
                bytes,
            )?,
            wo_b: load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_out_b.weight"),
                opts,
                bytes,
            )?,
            attn_comp_wkv: load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_comp_wkv.weight"),
                opts,
                bytes,
            )?,
            attn_comp_norm: load_opt_vec(
                dev,
                gguf,
                &format!("blk.{l}.attn_comp_norm.weight"),
                bytes,
            )?,
            attn_comp_wgate: load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_comp_wgate.weight"),
                opts,
                bytes,
            )?,
            indexer_attn_k: load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.indexer_attn_k.weight"),
                opts,
                bytes,
            )?,
            indexer_k_norm: load_opt_vec(
                dev,
                gguf,
                &format!("blk.{l}.indexer_k_norm.weight"),
                bytes,
            )?,
            indexer_attn_q_b: load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.indexer_attn_q_b.weight"),
                opts,
                bytes,
            )?,
            indexer_proj: load_opt_matrix(
                dev,
                gguf,
                &format!("blk.{l}.indexer_proj.weight"),
                opts,
                bytes,
            )?,
            attn_mhc: load_mhc(dev, gguf, &format!("blk.{l}.hc_attn"), opts, bytes)?,
            ffn_mhc: load_mhc(dev, gguf, &format!("blk.{l}.hc_ffn"), opts, bytes)?,
            engram,
            ffn_norm: load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?,
            ffn: load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?,
        });
    }

    Ok(DeepSeekV41Weights {
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
        layers,
    })
}

pub(super) fn load_mhc_shard(
    dev: &Device,
    shard: &ShardFile,
    prefix: &str,
    bytes: &mut u64,
) -> Result<DeepSeekMhcWeights> {
    Ok(DeepSeekMhcWeights {
        fn_w: load_shard_matrix(dev, shard, &format!("{prefix}_fn.weight"), bytes)?,
        base: load_shard_vec(dev, shard, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_shard_vec(dev, shard, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

pub(super) fn read_shard_opt_f32_scalar(shard: &ShardFile, name: &str) -> Result<Option<f32>> {
    if !shard.has_tensor(name) {
        return Ok(None);
    }
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    if raw.len() >= 4 {
        Ok(Some(f32::from_le_bytes(raw[..4].try_into().unwrap())))
    } else {
        Ok(None)
    }
}

pub fn load_deepseek41_weights_shard(
    dev: &Device,
    shard: &ShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<DeepSeekV41Weights> {
    let ds = &cfg.frontier.deepseek41;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let ws = if is_tp {
        dist.map_or(1, DistContext::world_size)
    } else {
        1
    };
    let local_o_groups = ds.o_groups.max(1) / ws.max(1);
    let d_ff_local = cfg.expert_intermediate_size / ws.max(1);

    let engram_shard = dubu_core::core::find_engram_path(shard.path())
        .map(ShardFile::open)
        .transpose()?;
    let eg_src = engram_shard.as_ref().unwrap_or(shard);

    let engram_names = ["per_layer_token_embd.weight", "per_layer_tok_embd.weight"];
    let per_layer_is_fp8 = engram_names.iter().any(|name| {
        eg_src
            .tensor(name)
            .is_ok_and(|t| t.dtype == dubu_core::core::DType::F8_E4M3)
    });
    let per_layer_tok_embd = if opts.ssd_offload.mode == SsdOffloadMode::Off && !per_layer_is_fp8 {
        let mut found = None;
        for name in engram_names {
            if let Some(m) = load_shard_opt_matrix(dev, eg_src, name, bytes)? {
                found = Some(EngramTable::Gpu(Box::new(m)));
                break;
            }
        }
        found
    } else {
        let topo =
            dubu_core::core::MemoryTopology::detect_with_override(opts.memory_channels.as_deref());
        let uma_budget = dubu_core::core::MemoryBudget::for_topology(&topo);
        HostEmbeddingTable::load_shard_opt_any_with_policy(
            eg_src,
            &engram_names,
            &opts.ssd_offload,
            opts.memory_policy,
            *bytes,
            uma_budget.allocatable_bytes(),
            Some(&topo),
        )?
        .map(EngramTable::Offloaded)
    };
    let per_layer_tok_embd_scale =
        if let Some(v) = read_shard_opt_f32_scalar(shard, "per_layer_token_embd.scale")? {
            v
        } else {
            read_shard_opt_f32_scalar(shard, "per_layer_tok_embd.scale")?.unwrap_or(1.0)
        };

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let engram = if ds.engram_layers.contains(&l)
            || shard.has_tensor(&format!("{pfx}.engram_kv.weight"))
        {
            let layer_hash_idx = ds.engram_layers.iter().position(|&el| el == l).unwrap_or(0);
            let tbl_name = format!("{pfx}.engram_embd.weight");
            let tbl_is_fp8 = eg_src
                .tensor(&tbl_name)
                .is_ok_and(|t| t.dtype == dubu_core::core::DType::F8_E4M3);
            let table = if eg_src.has_tensor(&tbl_name) {
                if opts.ssd_offload.mode == SsdOffloadMode::Off && !tbl_is_fp8 {
                    load_shard_opt_matrix(dev, eg_src, &tbl_name, bytes)?
                        .map(|m| EngramTable::Gpu(Box::new(m)))
                } else {
                    let topo = dubu_core::core::MemoryTopology::detect_with_override(
                        opts.memory_channels.as_deref(),
                    );
                    let uma_budget = dubu_core::core::MemoryBudget::for_topology(&topo);
                    HostEmbeddingTable::load_shard_opt_any_with_policy(
                        eg_src,
                        &[tbl_name.as_str()],
                        &opts.ssd_offload,
                        opts.memory_policy,
                        *bytes,
                        uma_budget.allocatable_bytes(),
                        Some(&topo),
                    )?
                    .map(EngramTable::Offloaded)
                }
            } else {
                None
            };
            Some(DeepSeekEngramWeights {
                engram_kv: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.engram_kv.weight"),
                    bytes,
                )?,
                engram_gate: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_gate.weight"),
                    bytes,
                )?,
                table,
                layer_hash_idx,
            })
        } else {
            None
        };

        let mut wo_a = Vec::with_capacity(local_o_groups);
        for g in 0..local_o_groups {
            wo_a.push(load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_out_a.{g}.weight"),
                bytes,
            )?);
        }

        let ffn = FrontierFfnWeights::PackedMoe {
            router: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate_inp.weight"), bytes)?,
            exp_probs_b: load_shard_opt_vec(dev, shard, &format!("{pfx}.exp_probs_b.bias"), bytes)?,
            gate: load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_gate_exps.weight"), bytes)?,
            up: load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_up_exps.weight"), bytes)?,
            down: load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_down_exps.weight"), bytes)?,
            shared_gate: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.ffn_gate_shexp.weight"),
                bytes,
            )?,
            shared_up: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.ffn_up_shexp.weight"),
                bytes,
            )?,
            shared_down: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.ffn_down_shexp.weight"),
                bytes,
            )?,
            shared_gate_inp: None,
            d_ff_local,
        };

        layers.push(DeepSeekLayerWeights {
            attn_norm: load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?,
            attn_sinks: load_shard_opt_vec(dev, shard, &format!("{pfx}.attn_sinks.weight"), bytes)?,
            wq_a: load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_a.weight"), bytes)?,
            attn_q_a_norm: load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.attn_q_a_norm.weight"),
                bytes,
            )?,
            wq_b: load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_b.weight"), bytes)?,
            wkv: load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv.weight"), bytes)?,
            attn_kv_norm: load_shard_vec(dev, shard, &format!("{pfx}.attn_kv_norm.weight"), bytes)?,
            wo_a,
            wo_b: load_shard_matrix(dev, shard, &format!("{pfx}.attn_out_b.weight"), bytes)?,
            attn_comp_wkv: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_comp_wkv.weight"),
                bytes,
            )?,
            attn_comp_norm: load_shard_opt_vec(
                dev,
                shard,
                &format!("{pfx}.attn_comp_norm.weight"),
                bytes,
            )?,
            attn_comp_wgate: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_comp_wgate.weight"),
                bytes,
            )?,
            indexer_attn_k: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_attn_k.weight"),
                bytes,
            )?,
            indexer_k_norm: load_shard_opt_vec(
                dev,
                shard,
                &format!("{pfx}.indexer_k_norm.weight"),
                bytes,
            )?,
            indexer_attn_q_b: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_attn_q_b.weight"),
                bytes,
            )?,
            indexer_proj: load_shard_opt_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_proj.weight"),
                bytes,
            )?,
            attn_mhc: load_mhc_shard(dev, shard, &format!("{pfx}.hc_attn"), bytes)?,
            ffn_mhc: load_mhc_shard(dev, shard, &format!("{pfx}.hc_ffn"), bytes)?,
            engram,
            ffn_norm: load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?,
            ffn,
        });
    }

    Ok(DeepSeekV41Weights {
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
        layers,
    })
}
