use std::collections::HashMap;

use dubu_core::{DubuShardFile, SsdOffloadMode, SsdOffloadStats};
use dubu_gguf::GgufFile;
use dubu_kernels::{GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, norm, rope};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, RowPrefetchHandle,
    compute_ngram_hash_indices, copy_slice, cpu_forward_ffn, cpu_load_3d_slices,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, load_3d_matrix_slices,
    load_frontier_ffn_weights, load_matrix, load_opt_matrix, load_opt_vec, load_vec, mean_cols,
    scatter_strided_cols, signed_sqrt_dot_gate,
};
use crate::config::{ModelConfig, Result};
use crate::dist::DistContext;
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

    let engram_shard = shard
        .path()
        .parent()
        .map(|p| p.join("engram.dubu-shard"))
        .filter(|p| p.exists())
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

fn gpu_mhc_mixes(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    mhc: &DeepSeekMhcWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    partial: &GpuBuffer,
) -> (GpuBuffer, GpuBuffer, GpuBuffer) {
    let flat_norm = dev.empty_f32(batch * hc * h);
    norm::rms_norm_no_weight(dev, streams, &flat_norm, batch, hc * h, eps);
    let mix_dim = (2 + hc) * hc;
    let raw = dev.empty_f32(batch * mix_dim);
    mhc.fn_w.linear(dev, &flat_norm, &raw, partial, batch);
    let pre = dev.empty_f32(batch * hc);
    let post = dev.empty_f32(batch * hc);
    let comb = dev.empty_f32(batch * hc * hc);
    hyperconn::dsv41_mhc_split_sinkhorn(
        dev,
        &raw,
        &mhc.scale,
        &mhc.base,
        &pre,
        &post,
        &comb,
        batch,
        hc,
        hc_eps,
        sinkhorn_iters,
    );
    (pre, post, comb)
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
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let batch = tokens.len();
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
                let g_idx = dev.create_u32(&idx);
                let gathered = dev.empty_f32(batch * ds.engram_n_heads * row_dim);
                mat.embed_gather(dev, &g_idx, &gathered, batch * ds.engram_n_heads);
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &gathered,
                        batch * ds.engram_n_heads * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                engram_emb_gpu = Some(gathered);
            }
        }
    }

    let tok_buf = dev.create_u32(tokens);
    let base_emb = dev.empty_f32(batch * h);
    token_embd.embed_gather(dev, &tok_buf, &base_emb, batch);
    hyperconn::hc_expand_init(dev, &base_emb, &scratch.residual, batch, hc, h);

    let mut pre_prev: Option<GpuBuffer> = None;
    let cur = dev.empty_f32(batch * h);
    let block_out = dev.empty_f32(batch * h);
    let next_streams = dev.empty_f32(batch * hc * h);
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let local_win = cfg.frontier.sliding_window;

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        // Resolve per-layer or shared Engram rows lazily at the Engram layer.
        let mut layer_eg_rows: Option<GpuBuffer> = None;
        if let Some(eg_w) = &layer.engram {
            if let Some(pf) = layer_engram_prefetches.remove(&l_idx) {
                let gathered = pf.wait()?;
                layer_eg_rows = Some(dev.create_f32(&gathered));
            } else if let Some(EngramTable::Gpu(mat)) = &eg_w.table
                && let Some(idx) = layer_engram_indices.get(&l_idx)
            {
                let row_dim = mat.cols();
                let g_idx = dev.create_u32(idx);
                let gathered = dev.empty_f32(batch * ds.engram_n_heads * row_dim);
                mat.embed_gather(dev, &g_idx, &gathered, batch * ds.engram_n_heads);
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &gathered,
                        batch * ds.engram_n_heads * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                layer_eg_rows = Some(gathered);
            } else {
                if engram_emb_gpu.is_none()
                    && let Some(pf) = engram_prefetch.take()
                {
                    let gathered = pf.wait()?;
                    engram_emb_gpu = Some(dev.create_f32(&gathered));
                }
                layer_eg_rows = engram_emb_gpu.clone();
            }
        }

        // Optional Engram conditional memory
        if let (Some(eg_w), Some(eg_rows)) = (&layer.engram, &layer_eg_rows) {
            let eg_kv = dev.empty_f32(batch * (hc + 1) * h);
            eg_w.engram_kv
                .linear(dev, eg_rows, &eg_kv, &scratch.partial_scratch, batch);
            let keys = dev.empty_f32(batch * hc * h);
            let vals = dev.empty_f32(batch * h);
            extract_strided_cols(dev, &eg_kv, &keys, batch, (hc + 1) * h, 0, hc * h);
            extract_strided_cols(dev, &eg_kv, &vals, batch, (hc + 1) * h, hc * h, h);

            let gx_n = dev.empty_f32(batch * hc * h);
            let gk_n = dev.empty_f32(batch * hc * h);
            norm::rms_norm_no_weight(dev, &scratch.residual, &gx_n, batch * hc, h, eps);
            norm::rms_norm_no_weight(dev, &keys, &gk_n, batch * hc, h, eps);
            signed_sqrt_dot_gate(
                dev,
                &gx_n,
                &gk_n,
                Some(&eg_w.engram_gate),
                &vals,
                &scratch.residual,
                batch,
                hc,
                h,
                true,
            );
        }

        // Single-pass mHC attention sublayer
        let (attn_pre, attn_post, attn_comb) = gpu_mhc_mixes(
            dev,
            &scratch.residual,
            &layer.attn_mhc,
            batch,
            hc,
            h,
            eps,
            ds.hc_eps,
            ds.hc_sinkhorn_iters,
            &scratch.partial_scratch,
        );
        let collapse_w = pre_prev.as_ref().unwrap_or(&attn_pre);
        hyperconn::dsv41_mhc_pre(dev, &scratch.residual, collapse_w, &cur, batch, hc, h);
        norm::rms_norm(dev, &cur, &layer.attn_norm, &scratch.normed, batch, h, eps);

        // Q low-rank + offset RoPE
        let qr = dev.empty_f32(batch * ds.q_lora_rank);
        let qr_norm = dev.empty_f32(batch * ds.q_lora_rank);
        layer.wq_a.linear_with_q8_1_blocksum(
            dev,
            &scratch.normed,
            &qr,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            batch,
        );
        norm::rms_norm(
            dev,
            &qr,
            &layer.attn_q_a_norm,
            &qr_norm,
            batch,
            ds.q_lora_rank,
            eps,
        );
        layer
            .wq_b
            .linear(dev, &qr_norm, &scratch.q, &scratch.partial_scratch, batch);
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
        let kv_src = ds.csa2_kv_src.get(l_idx).copied().unwrap_or(-1);
        let writes_raw_kv = kv_src < 0 || kv_src as usize == l_idx;
        if writes_raw_kv {
            let kv_raw = dev.empty_f32(batch * hd);
            layer.wkv.linear(
                dev,
                &scratch.normed,
                &kv_raw,
                &scratch.partial_scratch,
                batch,
            );
            let kv_norm = dev.empty_f32(batch * hd);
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
            let batch_ckv = dev.empty_f32(batch * hd);
            comp_wkv.linear(
                dev,
                &scratch.normed,
                &batch_ckv,
                &scratch.partial_scratch,
                batch,
            );
            copy_slice(dev, &batch_ckv, &st_kv, 0, start_pos * hd, batch * hd);

            if let Some(wgate) = &layer.attn_comp_wgate {
                let gw = dev.empty_f32(batch * wgate.rows());
                wgate.linear(dev, &scratch.normed, &gw, &scratch.partial_scratch, batch);
                if per_dim_gate {
                    copy_slice(dev, &gw, &st_g, 0, start_pos * hd, batch * hd);
                } else {
                    let g1 = dev.empty_f32(batch);
                    mean_cols(dev, &gw, &g1, batch, wgate.rows());
                    copy_slice(dev, &g1, &st_g, 0, start_pos, batch);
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
                let raw_comp = dev.empty_f32(max_comp * hd);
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
                let new_slice = dev.empty_f32(new_cnt * hd);
                copy_slice(dev, &raw_comp, &new_slice, done * hd, 0, new_cnt * hd);
                let new_norm = dev.empty_f32(new_cnt * hd);
                norm::rms_norm(dev, &new_slice, comp_norm, &new_norm, new_cnt, hd, eps);

                // Project indexer K from RoPE-free normalized compressed latent, then RoPE both
                let ik_raw = dev.empty_f32(new_cnt * ds.csa2_indexer_dim);
                idx_k.linear(dev, &new_norm, &ik_raw, &scratch.partial_scratch, new_cnt);
                let ik_norm = dev.empty_f32(new_cnt * ds.csa2_indexer_dim);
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
                let iq_buf = dev.empty_f32(batch * n_ih * idim);
                iq_b.linear(dev, &qr_norm, &iq_buf, &scratch.partial_scratch, batch);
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

                let iw_buf = dev.empty_f32(batch * n_ih);
                i_proj.linear(
                    dev,
                    &scratch.normed,
                    &iw_buf,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::scale_inplace(
                    dev,
                    &iw_buf,
                    batch * n_ih,
                    1.0 / ((idim * n_ih) as f32).sqrt(),
                );

                let sbuf = dev.empty_f32(batch * n_comp_avail);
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
                let scores = dev.read_f32(&sbuf)?;
                let k_sel = ds.csa2_top_k.min(n_comp_avail).max(1);
                let mut sel_ids = vec![0u32; batch * k_sel];
                let mut sel_cnts = vec![0u32; batch];
                let cand_bs = ds.csa2_cand_block_size;
                let cand_topk = ds.csa2_cand_topk_blocks;
                let use_cand = cand_bs > 0 && cand_topk > 0 && n_comp_avail > cand_bs * cand_topk;
                for t in 0..batch {
                    let row = &scores[t * n_comp_avail..(t + 1) * n_comp_avail];
                    let picked = if use_cand {
                        let n_macro = n_comp_avail.div_ceil(cand_bs);
                        let mut macro_scores = Vec::with_capacity(n_macro);
                        for b in 0..n_macro {
                            let lo = b * cand_bs;
                            let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                            let mx = row[lo..hi]
                                .iter()
                                .copied()
                                .fold(f32::NEG_INFINITY, f32::max);
                            macro_scores.push(mx);
                        }
                        let top_macro =
                            indexer::select_top_k_indices(&macro_scores, cand_topk.min(n_macro));
                        let mut filtered = vec![f32::NEG_INFINITY; n_comp_avail];
                        for b in top_macro {
                            let lo = b * cand_bs;
                            let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                            filtered[lo..hi].copy_from_slice(&row[lo..hi]);
                        }
                        indexer::select_top_k_indices(&filtered, k_sel)
                    } else {
                        indexer::select_top_k_indices(row, k_sel)
                    };
                    sel_cnts[t] = picked.len() as u32;
                    for (j, c) in picked.into_iter().enumerate() {
                        sel_ids[t * k_sel + j] = c as u32;
                    }
                }
                let entry = (dev.create_u32(&sel_ids), dev.create_u32(&sel_cnts), k_sel);
                seq.shared_sparse_sel.insert(topk_key, entry.clone());
                entry
            };

            let comp_kv = seq.comp_kv_cache.get(&comp_slot).unwrap();
            attention::csa2_flash_attention(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                comp_kv,
                &sel_comp_buf,
                &sel_cnt_buf,
                &scratch.attn_out,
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
            attention::flash_attention_ex(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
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
        let oa_all = dev.empty_f32(batch * local_ng * g_rank);
        let g_in_buf = dev.empty_f32(batch * g_in);
        let g_out_buf = dev.empty_f32(batch * g_rank);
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
            wo_g.linear(dev, &g_in_buf, &g_out_buf, &scratch.partial_scratch, batch);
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
        layer.wo_b.linear_with_q8_1_blocksum(
            dev,
            &oa_all,
            &block_out,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            batch,
        );
        crate::arch::tp_allreduce_f32_inplace(
            dev,
            tp_dist,
            &block_out,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            batch * h,
        )?;

        hyperconn::dsv41_mhc_post(
            dev,
            &block_out,
            &scratch.residual,
            &attn_post,
            &attn_comb,
            &next_streams,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &next_streams, &scratch.residual, 0, 0, batch * hc * h);

        // Single-pass mHC FFN sublayer
        let (ffn_pre, ffn_post, ffn_comb) = gpu_mhc_mixes(
            dev,
            &scratch.residual,
            &layer.ffn_mhc,
            batch,
            hc,
            h,
            eps,
            ds.hc_eps,
            ds.hc_sinkhorn_iters,
            &scratch.partial_scratch,
        );
        hyperconn::dsv41_mhc_pre(dev, &scratch.residual, &attn_pre, &cur, batch, hc, h);
        norm::rms_norm(dev, &cur, &layer.ffn_norm, &scratch.normed, batch, h, eps);
        let ffn_in = scratch.normed.clone();
        crate::arch::gpu_forward_ffn(
            dev, cfg, &layer.ffn, &ffn_in, None, &block_out, batch, scratch,
        )?;
        crate::arch::tp_allreduce_f32_inplace(
            dev,
            tp_dist,
            &block_out,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            batch * h,
        )?;
        hyperconn::dsv41_mhc_post(
            dev,
            &block_out,
            &scratch.residual,
            &ffn_post,
            &ffn_comb,
            &next_streams,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &next_streams, &scratch.residual, 0, 0, batch * hc * h);
        pre_prev = Some(ffn_pre);
    }

    // Collapse residual streams using last FFN's pre_prev -> output_norm -> lm_head
    if let Some(pp) = pre_prev {
        hyperconn::dsv41_mhc_pre(dev, &scratch.residual, &pp, &cur, batch, hc, h);
    }
    let last_h = dev.empty_f32(h);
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
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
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
