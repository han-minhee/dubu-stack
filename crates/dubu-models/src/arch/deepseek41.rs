use std::collections::HashMap;
use std::time::Instant;

use dubu_core::{DubuShardFile, SsdOffloadMode, SsdOffloadStats};
use dubu_gguf::GgufFile;
use dubu_kernels::{GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, norm, rope};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, RowPrefetchHandle,
    compute_ngram_hash_indices, copy_slice, cpu_forward_ffn, cpu_load_3d_slices,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, linear_blocksum,
    linear_normed_group, load_3d_matrix_slices, load_frontier_ffn_weights, load_matrix,
    load_opt_matrix, load_opt_vec, load_vec, mean_cols, scatter_strided_cols, signed_sqrt_dot_gate,
};
use crate::config::{ModelConfig, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};

pub struct DeepSeekEngramWeights {
    pub engram_kv: WeightMatrix, // [(hc + 1)*n_embd, ple_n_heads * ple_head_dim]
    pub engram_gate: GpuBuffer,  // [hc, n_embd]
    pub table: Option<EngramTable>,
    pub layer_hash_idx: usize,
}

pub struct DeepSeekMhcWeights {
    pub fn_w: WeightMatrix, // [(2 + hc)*hc, hc*n_embd]
    pub base: GpuBuffer,    // [(2 + hc)*hc]
    pub scale: GpuBuffer,   // [3]
}

pub struct DeepSeekLayerWeights {
    pub attn_norm: GpuBuffer,
    pub attn_sinks: Option<GpuBuffer>,
    pub wq_a: WeightMatrix,
    pub attn_q_a_norm: GpuBuffer,
    pub wq_b: WeightMatrix,
    pub wkv: WeightMatrix,
    pub attn_kv_norm: GpuBuffer,
    pub wo_a: Vec<WeightMatrix>, // `o_groups` slices
    pub wo_b: WeightMatrix,
    pub attn_comp_wkv: Option<WeightMatrix>,
    pub attn_comp_norm: Option<GpuBuffer>,
    pub attn_comp_wgate: Option<WeightMatrix>,
    pub indexer_attn_k: Option<WeightMatrix>,
    pub indexer_k_norm: Option<GpuBuffer>,
    pub indexer_attn_q_b: Option<WeightMatrix>,
    pub indexer_proj: Option<WeightMatrix>,
    pub attn_mhc: DeepSeekMhcWeights,
    pub ffn_mhc: DeepSeekMhcWeights,
    pub engram: Option<DeepSeekEngramWeights>,
    pub ffn_norm: GpuBuffer,
    pub ffn: FrontierFfnWeights,
}

pub enum EngramTable {
    Gpu(Box<WeightMatrix>),
    Offloaded(HostEmbeddingTable),
}

impl EngramTable {
    pub fn resident_ram_bytes(&self) -> u64 {
        match self {
            Self::Gpu(_) => 0,
            Self::Offloaded(t) => t.resident_ram_bytes(),
        }
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        match self {
            Self::Gpu(_) => 0,
            Self::Offloaded(t) => t.ssd_offload_bytes(),
        }
    }

    pub fn stats(&self) -> Option<SsdOffloadStats> {
        match self {
            Self::Gpu(_) => None,
            Self::Offloaded(t) => t.stats(),
        }
    }
}

pub struct DeepSeekV41Weights {
    pub per_layer_tok_embd: Option<EngramTable>,
    pub per_layer_tok_embd_scale: f32,
    pub layers: Vec<DeepSeekLayerWeights>,
}

impl DeepSeekV41Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        if let Some(EngramTable::Gpu(m)) = &self.per_layer_tok_embd {
            total += m.gpu_bytes();
        }
        for l in &self.layers {
            total += l.wq_a.gpu_bytes()
                + l.wq_b.gpu_bytes()
                + l.wkv.gpu_bytes()
                + l.wo_b.gpu_bytes()
                + l.attn_mhc.fn_w.gpu_bytes()
                + l.ffn_mhc.fn_w.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            for w in &l.wo_a {
                total += w.gpu_bytes();
            }
            if let Some(m) = &l.attn_comp_wkv {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.attn_comp_wgate {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_attn_k {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_attn_q_b {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_proj {
                total += m.gpu_bytes();
            }
            if let Some(eg) = &l.engram {
                total += eg.engram_kv.gpu_bytes();
                if let Some(EngramTable::Gpu(m)) = &eg.table {
                    total += m.gpu_bytes();
                }
            }
        }
        total
    }

    pub fn resident_ram_bytes(&self) -> u64 {
        let mut total = self
            .per_layer_tok_embd
            .as_ref()
            .map_or(0, EngramTable::resident_ram_bytes);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
            {
                total += t.resident_ram_bytes();
            }
        }
        total
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        let mut total = self
            .per_layer_tok_embd
            .as_ref()
            .map_or(0, EngramTable::ssd_offload_bytes);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
            {
                total += t.ssd_offload_bytes();
            }
        }
        total
    }

    pub fn ssd_offload_stats(&self) -> Option<SsdOffloadStats> {
        let mut acc = self
            .per_layer_tok_embd
            .as_ref()
            .and_then(EngramTable::stats);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
                && let Some(s) = t.stats()
            {
                if let Some(a) = &mut acc {
                    a.cache_hits += s.cache_hits;
                    a.cache_misses += s.cache_misses;
                    a.batch_dedup_hits += s.batch_dedup_hits;
                    a.ssd_reads += s.ssd_reads;
                    a.ssd_coalesced_reads += s.ssd_coalesced_reads;
                    a.ssd_bytes_read += s.ssd_bytes_read;
                    a.prefetch_calls += s.prefetch_calls;
                    a.prefetch_wait_us += s.prefetch_wait_us;
                    a.direct_io_active |= s.direct_io_active;
                    a.dram_cache_bytes += s.dram_cache_bytes;
                    a.ssd_table_bytes += s.ssd_table_bytes;
                } else {
                    acc = Some(s);
                }
            }
        }
        acc
    }
}

fn load_mhc(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<DeepSeekV41Weights> {
    let ds = &cfg.frontier.deepseek41;
    let engram_names = ["per_layer_token_embd.weight", "per_layer_tok_embd.weight"];
    let per_layer_tok_embd = if opts.ssd_offload.mode == SsdOffloadMode::Resident {
        let mut found = None;
        for name in engram_names {
            if let Some(m) = load_opt_matrix(dev, gguf, name, opts, bytes)? {
                found = Some(EngramTable::Gpu(Box::new(m)));
                break;
            }
        }
        found
    } else {
        HostEmbeddingTable::load_opt_any_with_opts(gguf, &engram_names, &opts.ssd_offload)?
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

fn load_mhc_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    prefix: &str,
    bytes: &mut u64,
) -> Result<DeepSeekMhcWeights> {
    Ok(DeepSeekMhcWeights {
        fn_w: load_shard_matrix(dev, shard, &format!("{prefix}_fn.weight"), bytes)?,
        base: load_shard_vec(dev, shard, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_shard_vec(dev, shard, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

fn read_shard_opt_f32_scalar(shard: &DubuShardFile, name: &str) -> Result<Option<f32>> {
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
    dev: &UmaDevice,
    shard: &DubuShardFile,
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

    let engram_shard = dubu_core::find_dubu_engram_path(shard.path())
        .map(DubuShardFile::open)
        .transpose()?;
    let eg_src = engram_shard.as_ref().unwrap_or(shard);

    let engram_names = ["per_layer_token_embd.weight", "per_layer_tok_embd.weight"];
    let per_layer_tok_embd = if opts.ssd_offload.mode == SsdOffloadMode::Resident {
        let mut found = None;
        for name in engram_names {
            if let Some(m) = load_shard_opt_matrix(dev, eg_src, name, bytes)? {
                found = Some(EngramTable::Gpu(Box::new(m)));
                break;
            }
        }
        found
    } else {
        HostEmbeddingTable::load_shard_opt_any_with_opts(eg_src, &engram_names, &opts.ssd_offload)?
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
            let table = if eg_src.has_tensor(&tbl_name) {
                if opts.ssd_offload.mode == SsdOffloadMode::Resident {
                    load_shard_opt_matrix(dev, eg_src, &tbl_name, bytes)?
                        .map(|m| EngramTable::Gpu(Box::new(m)))
                } else {
                    HostEmbeddingTable::load_shard_opt_any_with_opts(
                        eg_src,
                        &[tbl_name.as_str()],
                        &opts.ssd_offload,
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

fn gpu_mhc_mixes_into(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    mhc: &DeepSeekMhcWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    scratch: &mut ExecutionScratch,
    pre: &GpuBuffer,
    post: &GpuBuffer,
    comb: &GpuBuffer,
) {
    let mix_dim = (2 + hc) * hc;
    let hc_dim = hc * h;
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_ba, batch * mix_dim);
    let raw = scratch.q4_ba.clone();
    if batch == 1
        && hc_dim.is_multiple_of(32)
        && mhc.fn_w.supports_fwht_q8_1_dp4a(dev)
        && dev.plane_size_min >= 32
    {
        scratch.ensure_x_q8_1(dev, 1, hc_dim);
        norm::rms_norm_no_weight_fwht_q8_1_blocksum(
            dev,
            streams,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            hc_dim,
            eps,
        );
        if mhc.fn_w.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &raw,
        ) {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev,
                &raw,
                &mhc.scale,
                &mhc.base,
                pre,
                post,
                comb,
                batch,
                hc,
                hc_eps,
                sinkhorn_iters,
            );
            return;
        }
    }
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * hc_dim);
    let flat_norm = scratch.normed.clone();
    norm::rms_norm_no_weight(dev, streams, &flat_norm, batch, hc_dim, eps);
    linear_blocksum(dev, scratch, &mhc.fn_w, &flat_norm, &raw, batch);
    hyperconn::dsv41_mhc_split_sinkhorn(
        dev,
        &raw,
        &mhc.scale,
        &mhc.base,
        pre,
        post,
        comb,
        batch,
        hc,
        hc_eps,
        sinkhorn_iters,
    );
}

pub fn gpu_forward_deepseek41(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_dist(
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
pub fn gpu_forward_deepseek41_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_into_scratch_dist(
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
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
pub fn gpu_forward_deepseek41_scoped(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_deepseek41_core(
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
        Some(scoped),
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_deepseek41_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let batch = tokens.len();
    static DSV41_PROF_STEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let env_prof = batch == 1
        && tp_dist.is_none_or(|d| d.rank() == 0)
        && std::env::var_os("DUBU_DSV41_PROF").is_some()
        && DSV41_PROF_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 4;
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile) || env_prof;
    let mut sum_mhc_engram_ms = 0.0f64;
    let mut sum_attn_ms = 0.0f64;
    let mut sum_comm_attn_ms = 0.0f64;
    let mut sum_ffn_ms = 0.0f64;
    let mut sum_comm_ffn_ms = 0.0f64;
    let mut moe_prof = crate::arch::PackedMoeProf::default();
    let launches_total_start = dev.launch_count();
    let t_total_start = Instant::now();
    let h = cfg.hidden_size;
    let nh = cfg.n_heads;
    let local_nh = nh / tp_ws.max(1);
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let ds = &cfg.frontier.deepseek41;
    let hc = ds.hc_mult;
    let n_nope = ds.n_nope;
    let rot_dim = cfg.frontier.rope_dim;
    let max_len = kv.config.max_blocks * kv.config.block_size;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    seq.clear_step_caches();

    let prev_hist = seq.token_history.clone();

    if tp_ws > 1 {
        scratch.ensure_mm_comm_buf(dev, batch * h);
    }

    // Start async SSD lookahead prefetch for Engram rows BEFORE token_embd GPU work so I/O overlaps!
    let mut engram_prefetch: Option<RowPrefetchHandle> = None;
    let mut engram_emb_gpu: Option<GpuBuffer> = None;
    let mut layer_engram_prefetches: HashMap<usize, RowPrefetchHandle> = HashMap::new();
    let mut layer_engram_indices: HashMap<usize, Vec<u32>> = HashMap::new();
    let layer_hash_params = |layer_hash_idx: usize| {
        let mults = ds
            .engram_layer_multipliers
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_multipliers);
        let vsizes = ds
            .engram_layer_vocab_sizes
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_vocab_sizes);
        let offs = ds
            .engram_layer_offsets
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_offsets);
        (mults, vsizes, offs)
    };
    let tok_map_opt = if ds.engram_token_map.is_empty() {
        None
    } else {
        Some(ds.engram_token_map.as_slice())
    };
    for (l_idx, layer) in weights.layers.iter().enumerate() {
        if let Some(eg_w) = &layer.engram
            && let Some(tbl) = &eg_w.table
        {
            let (mults, vsizes, offs) = layer_hash_params(eg_w.layer_hash_idx);
            let idx = compute_ngram_hash_indices(
                &prev_hist,
                tokens,
                tok_map_opt,
                ds.engram_ngram_size,
                ds.engram_n_heads,
                ds.engram_heads_per_ngram,
                mults,
                vsizes,
                offs,
                ds.engram_eos_token,
            );
            match tbl {
                EngramTable::Offloaded(htbl) => {
                    layer_engram_prefetches.insert(
                        l_idx,
                        htbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale),
                    );
                }
                EngramTable::Gpu(_) => {
                    layer_engram_indices.insert(l_idx, idx);
                }
            }
        }
    }
    if !ds.engram_layers.is_empty()
        && let Some(eg_table) = &weights.per_layer_tok_embd
    {
        let idx = compute_ngram_hash_indices(
            &prev_hist,
            tokens,
            tok_map_opt,
            ds.engram_ngram_size,
            ds.engram_n_heads,
            ds.engram_heads_per_ngram,
            &ds.engram_multipliers,
            &ds.engram_vocab_sizes,
            &ds.engram_offsets,
            ds.engram_eos_token,
        );
        match eg_table {
            EngramTable::Offloaded(tbl) => {
                engram_prefetch =
                    Some(tbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale));
            }
            EngramTable::Gpu(mat) => {
                let row_dim = mat.cols();
                let n_rows = batch * ds.engram_n_heads;
                ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_sorted_tok, idx.len());
                dev.write_u32(&scratch.q4_moe_sorted_tok, &idx);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_rows,
                    n_rows * row_dim,
                );
                mat.embed_gather(
                    dev,
                    &scratch.q4_moe_sorted_tok,
                    &scratch.hy4_engram_rows,
                    n_rows,
                );
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_engram_rows,
                        n_rows * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                engram_emb_gpu = Some(scratch.hy4_engram_rows.clone());
            }
        }
    }

    let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
    let base_emb = scratch.x.clone();
    token_embd.embed_gather(dev, &tok_buf, &base_emb, batch);
    hyperconn::hc_expand_init(dev, &base_emb, &scratch.residual, batch, hc, h);

    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, batch * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_block_out, batch * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_xn, batch * hc * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_pre, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_post, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_mixes, batch * hc * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_inj, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_lo, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_gate, batch * hc * hc);

    let mut has_pre_prev = false;
    let mut res_alt = false;
    let res_base = scratch.residual.clone();
    let cur = scratch.hy4_cur.clone();
    let block_out = scratch.hy4_block_out.clone();
    let next_streams = scratch.q4_xn.clone();
    let attn_pre = scratch.hy4_hc_pre.clone();
    let attn_post = scratch.hy4_hc_post.clone();
    let attn_comb = scratch.hy4_hc_mixes.clone();
    let ffn_pre = scratch.q4_hc_inj.clone();
    let ffn_post = scratch.q4_hc_lo.clone();
    let ffn_comb = scratch.q4_hc_gate.clone();
    if batch == 1 {
        seq.sync_gpu_graph_gen(scratch.byte_len());
    }
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let local_win = cfg.frontier.sliding_window;

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        let l_start_launches = dev.launch_count();
        let t_layer = Instant::now();
        let t_engram_mhc = Instant::now();
        let res_cur = if res_alt { &next_streams } else { &res_base };
        // Resolve per-layer or shared Engram rows lazily at the Engram layer.
        let mut layer_eg_rows: Option<GpuBuffer> = None;
        if let Some(eg_w) = &layer.engram {
            if let Some(pf) = layer_engram_prefetches.remove(&l_idx) {
                let gathered = pf.wait()?;
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_normed,
                    gathered.len(),
                );
                dev.write_bytes(&scratch.hy4_engram_normed, bytemuck::cast_slice(&gathered));
                layer_eg_rows = Some(scratch.hy4_engram_normed.clone());
            } else if let Some(EngramTable::Gpu(mat)) = &eg_w.table
                && let Some(idx) = layer_engram_indices.get(&l_idx)
            {
                let row_dim = mat.cols();
                let n_rows = batch * ds.engram_n_heads;
                ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_sorted_tok, idx.len());
                dev.write_u32(&scratch.q4_moe_sorted_tok, idx);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_normed,
                    n_rows * row_dim,
                );
                mat.embed_gather(
                    dev,
                    &scratch.q4_moe_sorted_tok,
                    &scratch.hy4_engram_normed,
                    n_rows,
                );
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_engram_normed,
                        n_rows * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                layer_eg_rows = Some(scratch.hy4_engram_normed.clone());
            } else {
                if engram_emb_gpu.is_none()
                    && let Some(pf) = engram_prefetch.take()
                {
                    let gathered = pf.wait()?;
                    ExecutionScratch::ensure_gpu_f32(
                        dev,
                        &mut scratch.hy4_engram_rows,
                        gathered.len(),
                    );
                    dev.write_bytes(&scratch.hy4_engram_rows, bytemuck::cast_slice(&gathered));
                    engram_emb_gpu = Some(scratch.hy4_engram_rows.clone());
                }
                layer_eg_rows = engram_emb_gpu.clone();
            }
        }

        // Optional Engram conditional memory
        if let (Some(eg_w), Some(eg_rows)) = (&layer.engram, &layer_eg_rows) {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_kv, batch * (hc + 1) * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * hc * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * hc * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * hc * h);
            let eg_kv = scratch.hy4_engram_kv.clone();
            let keys = scratch.gate.clone();
            let vals = scratch.x.clone();
            let gx_n = scratch.normed.clone();
            let gk_n = scratch.up.clone();
            linear_blocksum(dev, scratch, &eg_w.engram_kv, eg_rows, &eg_kv, batch);
            extract_strided_cols(dev, &eg_kv, &keys, batch, (hc + 1) * h, 0, hc * h);
            extract_strided_cols(dev, &eg_kv, &vals, batch, (hc + 1) * h, hc * h, h);

            norm::rms_norm_no_weight(dev, res_cur, &gx_n, batch * hc, h, eps);
            norm::rms_norm_no_weight(dev, &keys, &gk_n, batch * hc, h, eps);
            signed_sqrt_dot_gate(
                dev,
                &gx_n,
                &gk_n,
                Some(&eg_w.engram_gate),
                &vals,
                res_cur,
                batch,
                hc,
                h,
                true,
            );
        }

        // Single-pass mHC attention sublayer
        gpu_mhc_mixes_into(
            dev,
            res_cur,
            &layer.attn_mhc,
            batch,
            hc,
            h,
            eps,
            ds.hc_eps,
            ds.hc_sinkhorn_iters,
            scratch,
            &attn_pre,
            &attn_post,
            &attn_comb,
        );
        let collapse_w = if has_pre_prev { &ffn_pre } else { &attn_pre };
        hyperconn::dsv41_mhc_pre(dev, res_cur, collapse_w, &cur, batch, hc, h);
        let attn_in_prequant = batch == 1
            && layer.wq_a.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && dev.plane_size_min >= 32;
        if attn_in_prequant {
            scratch.ensure_x_q8_1(dev, 1, h);
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &cur,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                h,
                eps,
            );
        } else {
            norm::rms_norm(dev, &cur, &layer.attn_norm, &scratch.normed, batch, h, eps);
        }
        if sync_prof {
            let _ = dev.sync();
        }
        let mhc_engram_ms = t_engram_mhc.elapsed().as_secs_f64() * 1e3;
        let t_attn = Instant::now();

        // Q low-rank + shared raw KV latent (+ optional grouped input quant/FWHT)
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_a, batch * ds.q_lora_rank);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_q_gate, batch * ds.q_lora_rank);
        let qr = scratch.hy4_q_a.clone();
        let qr_norm = scratch.q4_q_gate.clone();
        let normed_in = scratch.normed.clone();
        let q_out = scratch.q.clone();
        let kv_src = ds.csa2_kv_src.get(l_idx).copied().unwrap_or(-1);
        let writes_raw_kv = kv_src < 0 || kv_src as usize == l_idx;
        if attn_in_prequant
            && layer.wq_a.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &qr,
            )
        {
            if writes_raw_kv {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
                let kv_raw = scratch.k.clone();
                linear_blocksum(dev, scratch, &layer.wkv, &normed_in, &kv_raw, batch);
            }
        } else if writes_raw_kv {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
            let kv_raw = scratch.k.clone();
            linear_normed_group(
                dev,
                scratch,
                &normed_in,
                batch,
                h,
                &[(&layer.wq_a, &qr), (&layer.wkv, &kv_raw)],
            );
        } else {
            linear_blocksum(dev, scratch, &layer.wq_a, &normed_in, &qr, batch);
        }
        if batch == 1
            && layer.wq_b.supports_fwht_q8_1_dp4a(dev)
            && ds.q_lora_rank.is_multiple_of(32)
            && dev.plane_size_min >= 32
        {
            scratch.ensure_x_q8_1(dev, 1, ds.q_lora_rank);
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &qr,
                &layer.attn_q_a_norm,
                &qr_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                ds.q_lora_rank,
                eps,
            );
            if !layer.wq_b.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &q_out,
            ) {
                linear_blocksum(dev, scratch, &layer.wq_b, &qr_norm, &q_out, batch);
            }
        } else {
            norm::rms_norm(
                dev,
                &qr,
                &layer.attn_q_a_norm,
                &qr_norm,
                batch,
                ds.q_lora_rank,
                eps,
            );
            linear_blocksum(dev, scratch, &layer.wq_b, &qr_norm, &q_out, batch);
        }
        let ratio = ds.csa2_compress_ratios.get(l_idx).copied().unwrap_or(0);
        let layer_rope_theta = if ratio > 0 && ds.compress_rope_theta > 0.0 {
            ds.compress_rope_theta
        } else {
            cfg.rope_theta
        };
        let mla_rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: n_nope,
            theta: layer_rope_theta,
            neox: cfg.rope_neox,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: true,
            write_kv: true,
        };
        rope::rope_apply_inplace(dev, &scratch.q, start_pos, batch, local_nh, hd, mla_rcfg);

        // Shared raw KV latent (`K == V` tied in paged KV cache)
        if writes_raw_kv {
            let kv_raw = scratch.k.clone();
            let kv_norm = scratch.v.clone();
            norm::rms_norm(dev, &kv_raw, &layer.attn_kv_norm, &kv_norm, batch, hd, eps);
            rope::rope_apply_inplace(dev, &kv_norm, start_pos, batch, 1, hd, mla_rcfg);
            rope::kv_write_only(
                dev,
                &kv_norm,
                &kv_norm,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                start_pos,
                batch,
                1,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
            );
        }

        // CSA2 Compression + Lightning Indexer
        let total_tokens = start_pos + batch;
        let comp_src = ds.csa2_comp_src.get(l_idx).copied().unwrap_or(-1);
        let comp_slot = if comp_src >= 0 {
            comp_src as usize
        } else if kv_src >= 0 {
            kv_src as usize
        } else {
            l_idx
        };
        let writes_comp_kv = if !ds.csa2_comp_src.is_empty() {
            comp_src < 0 || comp_src as usize == l_idx
        } else {
            writes_raw_kv
        };
        if ratio > 0
            && writes_comp_kv
            && let (Some(comp_wkv), Some(comp_norm), Some(idx_k), Some(idx_kn)) = (
                &layer.attn_comp_wkv,
                &layer.attn_comp_norm,
                &layer.indexer_attn_k,
                &layer.indexer_k_norm,
            )
        {
            let per_dim_gate = layer
                .attn_comp_wgate
                .as_ref()
                .is_some_and(|w| w.rows() == hd);
            let st_kv = seq
                .comp_staging_kv
                .entry(comp_slot)
                .or_insert_with(|| dev.zeros_f32(max_len * hd))
                .clone();
            let st_g = seq
                .comp_staging_gates
                .entry(comp_slot)
                .or_insert_with(|| dev.zeros_f32(if per_dim_gate { max_len * hd } else { max_len }))
                .clone();
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
            let batch_ckv = scratch.k.clone();
            let normed_in = scratch.normed.clone();
            linear_blocksum(dev, scratch, comp_wkv, &normed_in, &batch_ckv, batch);
            copy_slice(dev, &batch_ckv, &st_kv, 0, start_pos * hd, batch * hd);

            if let Some(wgate) = &layer.attn_comp_wgate {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * wgate.rows());
                let gw = scratch.v.clone();
                linear_blocksum(dev, scratch, wgate, &normed_in, &gw, batch);
                if per_dim_gate {
                    copy_slice(dev, &gw, &st_g, 0, start_pos * hd, batch * hd);
                } else {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_g, batch);
                    mean_cols(dev, &gw, &scratch.q4_dn_g, batch, wgate.rows());
                    copy_slice(dev, &scratch.q4_dn_g, &st_g, 0, start_pos, batch);
                }
            }

            let done = *seq.comp_blocks_done.get(&comp_slot).unwrap_or(&0);
            let n_comp = total_tokens / ratio;
            if n_comp > done {
                let max_comp = max_len.div_ceil(ratio).max(1);
                let comp_kv_buf = seq
                    .comp_kv_cache
                    .entry(comp_slot)
                    .or_insert_with(|| dev.zeros_f32(max_comp * hd))
                    .clone();
                let comp_ik_buf = seq
                    .comp_ik_cache
                    .entry(comp_slot)
                    .or_insert_with(|| dev.zeros_f32(max_comp * ds.csa2_indexer_dim))
                    .clone();
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_in, max_comp * hd);
                let raw_comp = scratch.hy4_latent_in.clone();
                if per_dim_gate {
                    indexer::csa2_compress_block_perdim(
                        dev,
                        &st_kv,
                        &st_g,
                        &raw_comp,
                        done,
                        n_comp - done,
                        ratio,
                        hd,
                    );
                } else {
                    indexer::csa2_compress_block(
                        dev,
                        &st_kv,
                        &st_g,
                        &raw_comp,
                        done,
                        n_comp - done,
                        ratio,
                        hd,
                    );
                }
                let new_cnt = n_comp - done;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_out, new_cnt * hd);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_nope, new_cnt * hd);
                let new_slice = scratch.hy4_latent_out.clone();
                let new_norm = scratch.hy4_q_nope.clone();
                copy_slice(dev, &raw_comp, &new_slice, done * hd, 0, new_cnt * hd);
                norm::rms_norm(dev, &new_slice, comp_norm, &new_norm, new_cnt, hd, eps);

                // Project indexer K from RoPE-free normalized compressed latent, then RoPE both
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_iv,
                    new_cnt * ds.csa2_indexer_dim,
                );
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_k,
                    new_cnt * ds.csa2_indexer_dim,
                );
                let ik_raw = scratch.hy4_idx_iv.clone();
                let ik_norm = scratch.hy4_idx_k.clone();
                linear_blocksum(dev, scratch, idx_k, &new_norm, &ik_raw, new_cnt);
                norm::rms_norm(
                    dev,
                    &ik_raw,
                    idx_kn,
                    &ik_norm,
                    new_cnt,
                    ds.csa2_indexer_dim,
                    eps,
                );

                // Apply block-strided RoPE 100% on GPU for both `ik_norm` and `new_norm`
                let idim = ds.csa2_indexer_dim;
                let ik_rcfg = rope::RopeConfig {
                    rot_dim: rot_dim.min(idim),
                    rope_offset: idim.saturating_sub(rot_dim),
                    theta: layer_rope_theta,
                    neox: cfg.rope_neox,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };
                rope::rope_apply_inplace_strided(
                    dev,
                    &ik_norm,
                    done * ratio,
                    ratio,
                    new_cnt,
                    1,
                    idim,
                    ik_rcfg,
                );
                let ck_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: n_nope,
                    ..ik_rcfg
                };
                rope::rope_apply_inplace_strided(
                    dev,
                    &new_norm,
                    done * ratio,
                    ratio,
                    new_cnt,
                    1,
                    hd,
                    ck_rcfg,
                );
                copy_slice(dev, &new_norm, &comp_kv_buf, 0, done * hd, new_cnt * hd);
                copy_slice(dev, &ik_norm, &comp_ik_buf, 0, done * idim, new_cnt * idim);
                seq.comp_blocks_done.insert(comp_slot, n_comp);
            }
        }

        let n_comp_avail = *seq.comp_blocks_done.get(&comp_slot).unwrap_or(&0);
        let topk_src = ds.csa2_topk_src.get(l_idx).copied().unwrap_or(-1);
        let topk_key = if topk_src >= 0 {
            topk_src as usize
        } else {
            l_idx
        };

        if ratio > 0 && n_comp_avail > 0 && seq.comp_kv_cache.contains_key(&comp_slot) {
            let (sel_comp_buf, sel_cnt_buf, max_sel_comp) = if let Some(cached) =
                seq.shared_sparse_sel.get(&topk_key)
            {
                cached.clone()
            } else {
                let iq_b = layer.indexer_attn_q_b.as_ref().unwrap();
                let i_proj = layer.indexer_proj.as_ref().unwrap();
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_q, batch * n_ih * idim);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * n_ih);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_scores,
                    batch * n_comp_avail,
                );
                let iq_buf = scratch.hy4_idx_q.clone();
                let iw_buf = scratch.hy4_idx_w.clone();
                let sbuf = scratch.hy4_idx_scores.clone();
                let normed_in = scratch.normed.clone();
                linear_blocksum(dev, scratch, iq_b, &qr_norm, &iq_buf, batch);
                let iq_rcfg = rope::RopeConfig {
                    rot_dim: rot_dim.min(idim),
                    rope_offset: idim.saturating_sub(rot_dim),
                    theta: layer_rope_theta,
                    neox: cfg.rope_neox,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };
                rope::rope_apply_inplace(dev, &iq_buf, start_pos, batch, n_ih, idim, iq_rcfg);

                linear_blocksum(dev, scratch, i_proj, &normed_in, &iw_buf, batch);
                activation::scale_inplace(
                    dev,
                    &iw_buf,
                    batch * n_ih,
                    1.0 / ((idim * n_ih) as f32).sqrt(),
                );

                let ik_comp = seq.comp_ik_cache.get(&comp_slot).unwrap();
                indexer::csa2_lightning_score(
                    dev,
                    &iq_buf,
                    ik_comp,
                    &iw_buf,
                    &sbuf,
                    batch,
                    start_pos,
                    n_ih,
                    idim,
                    n_comp_avail,
                    ratio,
                    local_win,
                );
                let k_sel = ds.csa2_top_k.min(n_comp_avail).max(1);
                let (sel_ids_buf, sel_cnts_buf) =
                    seq.ensure_sparse_sel_buffers(dev, topk_key, batch * k_sel, batch);
                indexer::csa2_select_topk(
                    dev,
                    &sbuf,
                    &sel_ids_buf,
                    &sel_cnts_buf,
                    batch,
                    n_comp_avail,
                    k_sel,
                    ds.csa2_cand_block_size,
                    ds.csa2_cand_topk_blocks,
                );
                let entry = (sel_ids_buf, sel_cnts_buf, k_sel);
                seq.shared_sparse_sel.insert(topk_key, entry.clone());
                entry
            };

            let comp_kv = seq.comp_kv_cache.get(&comp_slot).unwrap();
            attention::csa2_flash_attention_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                comp_kv,
                &sel_comp_buf,
                &sel_cnt_buf,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                local_nh,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                max_sel_comp,
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: local_win,
                    sinks: layer.attn_sinks.as_ref(),
                },
            );
        } else {
            attention::flash_attention_ex_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                local_nh,
                1,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: local_win,
                    sinks: layer.attn_sinks.as_ref(),
                },
            );
        }

        // Inverse RoPE (derope) + grouped low-rank output projection (wo_a -> wo_b)
        let mut derope_cfg = mla_rcfg;
        derope_cfg.inverse = true;
        rope::rope_apply_inplace(
            dev,
            &scratch.attn_out,
            start_pos,
            batch,
            local_nh,
            hd,
            derope_cfg,
        );

        let local_ng = ds.o_groups.max(1) / tp_ws.max(1);
        let g_rank = ds.o_group_rank;
        let g_in = (local_nh / local_ng.max(1)) * hd;
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_abs, batch * local_ng * g_rank);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * g_in);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * g_rank);
        let oa_all = scratch.hy4_q_abs.clone();
        let g_in_buf = scratch.k.clone();
        let g_out_buf = scratch.v.clone();
        if local_ng == 1
            && let Some(wo_g) = layer.wo_a.first()
        {
            let attn_out_buf = scratch.attn_out.clone();
            linear_blocksum(dev, scratch, wo_g, &attn_out_buf, &oa_all, batch);
        } else if batch == 1
            && g_in.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && layer
                .wo_a
                .iter()
                .take(local_ng)
                .all(|w| matches!(w, WeightMatrix::UProg24 { plane_hi, plane_lo, .. } if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2)))
        {
            let total_in = local_ng * g_in;
            let blks_per_grp = g_in / 32;
            scratch.ensure_x_q8_1(dev, 1, total_in);
            dubu_kernels::uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                total_in,
            );
            for (g, wo_g) in layer.wo_a.iter().enumerate().take(local_ng) {
                wo_g.linear_prequantized_fwht_q8_1_blocksum_offset(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &oa_all,
                    g * blks_per_grp,
                    g * g_rank,
                );
            }
        } else {
            for (g, wo_g) in layer.wo_a.iter().enumerate().take(local_ng) {
                extract_strided_cols(
                    dev,
                    &scratch.attn_out,
                    &g_in_buf,
                    batch,
                    local_nh * hd,
                    g * g_in,
                    g_in,
                );
                linear_blocksum(dev, scratch, wo_g, &g_in_buf, &g_out_buf, batch);
                scatter_strided_cols(
                    dev,
                    &g_out_buf,
                    &oa_all,
                    batch,
                    local_ng * g_rank,
                    g * g_rank,
                    g_rank,
                );
            }
        }
        linear_blocksum(dev, scratch, &layer.wo_b, &oa_all, &block_out, batch);
        let t_comm_attn = sync_prof.then(|| {
            let _ = dev.sync();
            Instant::now()
        });
        crate::arch::tp_allreduce_f32_inplace(
            dev,
            tp_dist,
            &block_out,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            batch * h,
        )?;
        let comm_attn_ms = t_comm_attn.map_or(0.0, |t| {
            let _ = dev.sync();
            t.elapsed().as_secs_f64() * 1e3
        });

        {
            let (rc, rn) = if res_alt {
                (&next_streams, &res_base)
            } else {
                (&res_base, &next_streams)
            };
            hyperconn::dsv41_mhc_post(
                dev, &block_out, rc, &attn_post, &attn_comb, rn, batch, hc, h,
            );
            res_alt = !res_alt;
        }
        if sync_prof {
            let _ = dev.sync();
        }
        let attn_ms = t_attn.elapsed().as_secs_f64() * 1e3;
        let t_ffn = Instant::now();

        // Single-pass mHC FFN sublayer
        let ffn_in_prequant = batch == 1 && h.is_multiple_of(32) && dev.plane_size_min >= 32;
        let can_graph_ffn = (batch == 1
            && dev.supports_graph_capture()
            && std::env::var_os("DUBU_DSV41_GPU_GRAPH").is_some()
            && !seq.gpu_graph_disabled
            && !env_prof
            && !sync_prof
            && scoped.is_none()
            && matches!(
                &layer.ffn,
                FrontierFfnWeights::PackedMoe {
                    gate,
                    up,
                    down,
                    ..
                } if !matches!(gate, crate::arch::PackedMoeProj::HostSpilled(_))
                    && !matches!(up, crate::arch::PackedMoeProj::HostSpilled(_))
                    && !matches!(down, crate::arch::PackedMoeProj::HostSpilled(_))
            ))
            || (batch == 1
                && dev.supports_graph_capture()
                && std::env::var_os("DUBU_DSV41_GPU_GRAPH").is_some()
                && !seq.gpu_graph_disabled
                && !env_prof
                && !sync_prof
                && scoped.is_none()
                && matches!(&layer.ffn, FrontierFfnWeights::Dense { .. }));
        let rc = if res_alt { &next_streams } else { &res_base };
        let run_ffn_sublayer = |scratch: &mut ExecutionScratch,
                                moe_prof: Option<&mut crate::arch::PackedMoeProf>|
         -> Result<()> {
            gpu_mhc_mixes_into(
                dev,
                rc,
                &layer.ffn_mhc,
                batch,
                hc,
                h,
                eps,
                ds.hc_eps,
                ds.hc_sinkhorn_iters,
                scratch,
                &ffn_pre,
                &ffn_post,
                &ffn_comb,
            );
            hyperconn::dsv41_mhc_pre(dev, rc, &attn_pre, &cur, batch, hc, h);
            if ffn_in_prequant {
                scratch.ensure_x_q8_1(dev, 1, h);
                norm::rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &cur,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    h,
                    eps,
                );
            } else {
                norm::rms_norm(dev, &cur, &layer.ffn_norm, &scratch.normed, batch, h, eps);
            }
            let ffn_in = scratch.normed.clone();
            crate::arch::gpu_forward_ffn_ex(
                dev,
                cfg,
                &layer.ffn,
                &ffn_in,
                None,
                &block_out,
                batch,
                scratch,
                ffn_in_prequant,
                moe_prof,
            )?;
            Ok(())
        };
        if can_graph_ffn {
            let gkey = 0x10000usize | ((res_alt as usize) << 12) | l_idx;
            let cached = seq.gpu_graphs.get(&gkey).cloned();
            let mut ran = false;
            if let Some(g) = cached {
                match unsafe { g.replay() } {
                    Ok(()) => ran = true,
                    Err(e) => {
                        eprintln!(
                            "dubu: deepseek41 gpu graph replay failed at L{l_idx}: {e:?}; disabling graphs"
                        );
                        seq.gpu_graph_disabled = true;
                        seq.clear_gpu_graphs();
                    }
                }
            }
            if !ran {
                if !seq.gpu_graph_disabled && seq.gpu_graph_warmed.contains(&gkey) {
                    let before_gen = scratch.byte_len();
                    if let Err(e) = dev.graph_prepare() {
                        eprintln!("dubu: deepseek41 graph_prepare failed: {e}; disabling graphs");
                        seq.gpu_graph_disabled = true;
                        seq.clear_gpu_graphs();
                        run_ffn_sublayer(scratch, None)?;
                    } else {
                        run_ffn_sublayer(scratch, None)?;
                        if scratch.byte_len() != before_gen {
                            seq.sync_gpu_graph_gen(scratch.byte_len());
                        } else if let Err(e) = dev.start_capture() {
                            eprintln!(
                                "dubu: deepseek41 start_capture failed at L{l_idx}: {e}; disabling graphs"
                            );
                            seq.gpu_graph_disabled = true;
                            seq.clear_gpu_graphs();
                        } else {
                            let cap_res = run_ffn_sublayer(scratch, None);
                            match (cap_res, dev.stop_capture()) {
                                (Ok(()), Ok(g)) => {
                                    if scratch.byte_len() == before_gen {
                                        seq.gpu_graphs.insert(gkey, g);
                                    } else {
                                        seq.sync_gpu_graph_gen(scratch.byte_len());
                                    }
                                }
                                (Err(err), _) => {
                                    eprintln!(
                                        "dubu: deepseek41 capture body failed at L{l_idx}: {err}; disabling graphs"
                                    );
                                    seq.gpu_graph_disabled = true;
                                    seq.clear_gpu_graphs();
                                }
                                (Ok(()), Err(e)) => {
                                    eprintln!(
                                        "dubu: deepseek41 stop_capture failed at L{l_idx}: {e}; disabling graphs"
                                    );
                                    seq.gpu_graph_disabled = true;
                                    seq.clear_gpu_graphs();
                                }
                            }
                        }
                    }
                } else {
                    run_ffn_sublayer(scratch, None)?;
                    if !seq.gpu_graph_disabled {
                        let cur_gen = scratch.byte_len();
                        seq.sync_gpu_graph_gen(cur_gen);
                        seq.gpu_graph_warmed.insert(gkey);
                    }
                }
            }
        } else {
            run_ffn_sublayer(scratch, env_prof.then_some(&mut moe_prof))?;
        }
        let t_comm_ffn = sync_prof.then(|| {
            let _ = dev.sync();
            Instant::now()
        });
        crate::arch::tp_allreduce_f32_inplace(
            dev,
            tp_dist,
            &block_out,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            batch * h,
        )?;
        let comm_ffn_ms = t_comm_ffn.map_or(0.0, |t| {
            let _ = dev.sync();
            t.elapsed().as_secs_f64() * 1e3
        });
        {
            let (rc, rn) = if res_alt {
                (&next_streams, &res_base)
            } else {
                (&res_base, &next_streams)
            };
            hyperconn::dsv41_mhc_post(dev, &block_out, rc, &ffn_post, &ffn_comb, rn, batch, hc, h);
            res_alt = !res_alt;
        }
        has_pre_prev = true;
        if sync_prof {
            let _ = dev.sync();
        }
        let ffn_ms = t_ffn.elapsed().as_secs_f64() * 1e3;
        if env_prof {
            sum_mhc_engram_ms += mhc_engram_ms;
            sum_attn_ms += (attn_ms - comm_attn_ms).max(0.0);
            sum_comm_attn_ms += comm_attn_ms;
            sum_ffn_ms += (ffn_ms - comm_ffn_ms).max(0.0);
            sum_comm_ffn_ms += comm_ffn_ms;
        }
        if let Some(sc) = scoped.as_mut() {
            let launches = dev.launch_count().saturating_sub(l_start_launches);
            let comm_ms = comm_attn_ms + comm_ffn_ms;
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: l_idx,
                layer_kind: "dsv41".to_owned(),
                total_ms: t_layer.elapsed().as_secs_f64() * 1e3,
                attn_norm_qkv_ms: mhc_engram_ms,
                attn_ms: (attn_ms - comm_attn_ms).max(0.0),
                ffn_or_moe_ms: (ffn_ms - comm_ffn_ms).max(0.0),
                comm_ms,
                kernel_launches: launches,
                ..Default::default()
            });
        }
    }

    // Collapse residual streams using last FFN's pre_prev -> output_norm -> lm_head
    let t_lm_head = env_prof.then(|| {
        let _ = dev.sync();
        Instant::now()
    });
    if has_pre_prev {
        let rc = if res_alt { &next_streams } else { &res_base };
        hyperconn::dsv41_mhc_pre(dev, rc, &ffn_pre, &cur, batch, hc, h);
    }
    let last_h = scratch.x.clone();
    copy_slice(dev, &cur, &last_h, (batch - 1) * h, 0, h);
    if batch == 1
        && output_head.supports_fwht_q8_1_dp4a(dev)
        && h.is_multiple_of(32)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        norm::rms_norm_fwht_q8_1_blocksum(
            dev,
            &last_h,
            output_norm,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            h,
            eps,
        );
        output_head.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.logits,
        );
    } else {
        norm::rms_norm(dev, &last_h, output_norm, &scratch.normed, 1, h, eps);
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

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    if let Some(t_lh) = t_lm_head {
        let _ = dev.sync();
        let lm_head_ms = t_lh.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_total_start.elapsed().as_secs_f64() * 1e3;
        let total_launches = dev.launch_count().saturating_sub(launches_total_start);
        let ffn_kind = match &weights.layers[0].ffn {
            FrontierFfnWeights::PackedMoe {
                gate,
                up,
                down,
                d_ff_local,
                ..
            } => {
                let tag = |p: &crate::arch::PackedMoeProj| match p {
                    crate::arch::PackedMoeProj::UProg24 { .. } => "UProg24",
                    crate::arch::PackedMoeProj::U3Sliced { .. } => "U3Sliced",
                    crate::arch::PackedMoeProj::U2I8 { .. } => "U2I8",
                    crate::arch::PackedMoeProj::Q8_0SoA { .. } => "Q8_0SoA",
                    crate::arch::PackedMoeProj::F32 { .. } => "F32",
                    _ => "Other",
                };
                format!(
                    "g={} u={} d={} dff_loc={} k={}",
                    tag(gate),
                    tag(up),
                    tag(down),
                    d_ff_local,
                    cfg.n_experts_used
                )
            }
            _ => "non-packed".to_owned(),
        };
        eprintln!(
            "[dsv41-prof] step=4 total={total_ms:.2}ms mhc_engram={sum_mhc_engram_ms:.2}ms attn={sum_attn_ms:.2}ms comm_attn={sum_comm_attn_ms:.2}ms ffn_moe={sum_ffn_ms:.2}ms (router={:.2}ms shexp={:.2}ms s1={:.2}ms s2={:.2}ms) comm_ffn={sum_comm_ffn_ms:.2}ms lm_head={lm_head_ms:.2}ms launches={total_launches} {ffn_kind}",
            moe_prof.router_ms, moe_prof.shexp_ms, moe_prof.moe_s1_ms, moe_prof.moe_s2_ms
        );
    }
    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total_start.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_total_start);
    }
    Ok(())
}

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

fn cpu_load_mhc(gguf: &GgufFile, prefix: &str) -> Result<CpuDeepSeekMhc> {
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
