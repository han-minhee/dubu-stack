use super::*;
use crate::models::arch::{load_matrix, load_opt_vec, load_packed_moe_proj, load_vec};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec,
};
use dubu_core::core::ShardFile;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::backend::{Device, GpuBuffer};

fn load_gguf_vec_slice(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    if ws <= 1 {
        return load_vec(dev, gguf, name, bytes);
    }
    let full = crate::models::weights::read_f32_vector(gguf, name)?;
    if !full.len().is_multiple_of(ws) {
        return Err(ModelError::Unsupported(format!(
            "{name} len {} not divisible by TP={ws}",
            full.len()
        )));
    }
    let chunk = full.len() / ws;
    let slice = &full[rank * chunk..(rank + 1) * chunk];
    let buf = dev.create_f32(slice);
    *bytes += buf.byte_len() as u64;
    Ok(buf)
}

fn load_gguf_mat_sharded(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<u8>,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    if ws <= 1 || shard_axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes);
    }
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let (local_r, local_c, sharded) = match shard_axis.unwrap() {
        0 => {
            if !rows.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} rows={rows} not divisible by TP={ws}"
                )));
            }
            let lr = rows / ws;
            let rb = dt.row_bytes(cols)?;
            let start = rank * lr * rb;
            (lr, cols, raw[start..start + lr * rb].to_vec())
        }
        1 => {
            if !cols.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} cols={cols} not divisible by TP={ws}"
                )));
            }
            let lc = cols / ws;
            let rb = dt.row_bytes(cols)?;
            let lb = dt.row_bytes(lc)?;
            let mut out = Vec::with_capacity(rows * lb);
            for r in 0..rows {
                let s = r * rb + rank * lb;
                out.extend_from_slice(&raw[s..s + lb]);
            }
            (rows, lc, out)
        }
        _ => unreachable!(),
    };
    let prep = crate::models::weights::prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        info.ggml_type,
        local_r,
        local_c,
        &sharded,
        opts.repack_soa,
    )?;
    let wm = crate::models::weights::upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub fn load_ling3_weights_shard(
    dev: &Device,
    shard: &ShardFile,
    cfg: &ModelConfig,
    _opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ling3Weights> {
    let l3 = &cfg.frontier.ling3;
    let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
    let local_nh = cfg.n_heads / tp_ws;
    let layers_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());

    let mut layers = Vec::with_capacity(layers_range.len());
    for l in layers_range {
        let p = format!("blk.{l}");
        let attn_norm = load_shard_vec(dev, shard, &format!("{p}.attn_norm.weight"), bytes)?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{p}.ffn_norm.weight"), bytes)?;

        let attn = if l3.is_csa_layer(l) {
            Ling3AttnWeights::Csa(Ling3CsaWeights {
                wq_a: load_shard_matrix(dev, shard, &format!("{p}.attn_q_a.weight"), bytes)?,
                q_a_norm: load_shard_vec(dev, shard, &format!("{p}.attn_q_a_norm.weight"), bytes)?,
                wq_b: load_shard_matrix(dev, shard, &format!("{p}.attn_q_b.weight"), bytes)?,
                wkv_a_mqa: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{p}.attn_kv_a_mqa.weight"),
                    bytes,
                )?,
                kv_a_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{p}.attn_kv_a_norm.weight"),
                    bytes,
                )?,
                wk_b: load_shard_matrix(dev, shard, &format!("{p}.attn_k_b.weight"), bytes)?,
                wv_b: load_shard_matrix(dev, shard, &format!("{p}.attn_v_b.weight"), bytes)?,
                w_gate: load_shard_matrix(dev, shard, &format!("{p}.attn_gate.weight"), bytes)?,
                wo: load_shard_matrix(dev, shard, &format!("{p}.attn_output.weight"), bytes)?,
                indexer: Ling3CsaIndexerWeights {
                    attn_q_b: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{p}.indexer.attn_q_b.weight"),
                        bytes,
                    )?,
                    attn_k: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{p}.indexer.attn_k.weight"),
                        bytes,
                    )?,
                    attn_k_gate: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{p}.indexer.attn_k_gate.weight"),
                        bytes,
                    )?,
                    attn_k_gate_ape: load_shard_vec(
                        dev,
                        shard,
                        &format!("{p}.indexer.attn_k_gate_ape.weight"),
                        bytes,
                    )?,
                    proj: load_shard_matrix(
                        dev,
                        shard,
                        &format!("{p}.indexer.proj.weight"),
                        bytes,
                    )?,
                    k_norm_w: load_shard_vec(
                        dev,
                        shard,
                        &format!("{p}.indexer.k_norm.weight"),
                        bytes,
                    )?,
                    k_norm_b: load_shard_vec(
                        dev,
                        shard,
                        &format!("{p}.indexer.k_norm.bias"),
                        bytes,
                    )?,
                },
                local_nh,
            })
        } else {
            Ling3AttnWeights::Kda(Ling3KdaWeights {
                wq: load_shard_matrix(dev, shard, &format!("{p}.attn_q.weight"), bytes)?,
                wk: load_shard_matrix(dev, shard, &format!("{p}.attn_k.weight"), bytes)?,
                wv: load_shard_matrix(dev, shard, &format!("{p}.attn_v.weight"), bytes)?,
                wf: load_shard_matrix(dev, shard, &format!("{p}.attn_f.weight"), bytes)?,
                wg: load_shard_matrix(dev, shard, &format!("{p}.attn_g.weight"), bytes)?,
                wb: load_shard_matrix(dev, shard, &format!("{p}.attn_b.weight"), bytes)?,
                wo: load_shard_matrix(dev, shard, &format!("{p}.attn_output.weight"), bytes)?,
                q_conv1d: load_shard_vec(dev, shard, &format!("{p}.attn_q_conv1d.weight"), bytes)?,
                k_conv1d: load_shard_vec(dev, shard, &format!("{p}.attn_k_conv1d.weight"), bytes)?,
                v_conv1d: load_shard_vec(dev, shard, &format!("{p}.attn_v_conv1d.weight"), bytes)?,
                a_log: load_shard_vec(dev, shard, &format!("{p}.attn_a_log.weight"), bytes)?,
                dt_bias: load_shard_vec(dev, shard, &format!("{p}.attn_dt_bias.weight"), bytes)?,
                o_norm: load_shard_vec(dev, shard, &format!("{p}.attn_o_norm.weight"), bytes)?,
                local_nh,
                head_dim: l3.kda_head_dim,
                conv_k: l3.kda_conv_kernel,
            })
        };

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ling3FfnWeights::Dense {
                gate: load_shard_matrix(dev, shard, &format!("{p}.ffn_gate.weight"), bytes)?,
                up: load_shard_matrix(dev, shard, &format!("{p}.ffn_up.weight"), bytes)?,
                down: load_shard_matrix(dev, shard, &format!("{p}.ffn_down.weight"), bytes)?,
            }
        } else {
            let shexp_gate =
                load_shard_opt_matrix(dev, shard, &format!("{p}.ffn_gate_shexp.weight"), bytes)?;
            let shexp_up =
                load_shard_opt_matrix(dev, shard, &format!("{p}.ffn_up_shexp.weight"), bytes)?;
            let shexp_down =
                load_shard_opt_matrix(dev, shard, &format!("{p}.ffn_down_shexp.weight"), bytes)?;
            Ling3FfnWeights::Moe {
                gate_inp: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{p}.ffn_gate_inp.weight"),
                    bytes,
                )?,
                exp_bias: load_shard_opt_vec(dev, shard, &format!("{p}.ffn_gate_inp.bias"), bytes)?,
                gate_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{p}.ffn_gate_exps.weight"),
                    bytes,
                )?,
                up_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{p}.ffn_up_exps.weight"),
                    bytes,
                )?,
                down_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{p}.ffn_down_exps.weight"),
                    bytes,
                )?,
                shexp_gate,
                shexp_up,
                shexp_down,
            }
        };

        layers.push(Ling3LayerWeights {
            attn_norm,
            attn,
            ffn_norm,
            ffn,
            expert_swiglu_limit: l3.expert_swiglu_limit(l),
            shared_swiglu_limit: l3.shared_swiglu_limit(l),
        });
    }
    Ok(Ling3Weights { layers })
}

pub fn load_ling3_weights_with_dist(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ling3Weights> {
    let l3 = &cfg.frontier.ling3;
    let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
    let tp_rank = dist.filter(|d| d.is_tp()).map_or(0, |d| d.rank());
    let local_nh = cfg.n_heads / tp_ws;
    let layers_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());

    let mut layers = Vec::with_capacity(layers_range.len());
    for l in layers_range {
        let p = format!("blk.{l}");
        let attn_norm = load_vec(dev, gguf, &format!("{p}.attn_norm.weight"), bytes)?;
        let ffn_norm = load_vec(dev, gguf, &format!("{p}.ffn_norm.weight"), bytes)?;

        let attn = if l3.is_csa_layer(l) {
            Ling3AttnWeights::Csa(Ling3CsaWeights {
                wq_a: load_matrix(dev, gguf, &format!("{p}.attn_q_a.weight"), opts, bytes)?,
                q_a_norm: load_vec(dev, gguf, &format!("{p}.attn_q_a_norm.weight"), bytes)?,
                wq_b: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_q_b.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wkv_a_mqa: load_matrix(
                    dev,
                    gguf,
                    &format!("{p}.attn_kv_a_mqa.weight"),
                    opts,
                    bytes,
                )?,
                kv_a_norm: load_vec(dev, gguf, &format!("{p}.attn_kv_a_norm.weight"), bytes)?,
                wk_b: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_k_b.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wv_b: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_v_b.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                w_gate: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_gate.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wo: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_output.weight"),
                    Some(1),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                indexer: Ling3CsaIndexerWeights {
                    attn_q_b: load_matrix(
                        dev,
                        gguf,
                        &format!("{p}.indexer.attn_q_b.weight"),
                        opts,
                        bytes,
                    )?,
                    attn_k: load_matrix(
                        dev,
                        gguf,
                        &format!("{p}.indexer.attn_k.weight"),
                        opts,
                        bytes,
                    )?,
                    attn_k_gate: load_matrix(
                        dev,
                        gguf,
                        &format!("{p}.indexer.attn_k_gate.weight"),
                        opts,
                        bytes,
                    )?,
                    attn_k_gate_ape: load_vec(
                        dev,
                        gguf,
                        &format!("{p}.indexer.attn_k_gate_ape.weight"),
                        bytes,
                    )?,
                    proj: load_matrix(dev, gguf, &format!("{p}.indexer.proj.weight"), opts, bytes)?,
                    k_norm_w: load_vec(dev, gguf, &format!("{p}.indexer.k_norm.weight"), bytes)?,
                    k_norm_b: load_vec(dev, gguf, &format!("{p}.indexer.k_norm.bias"), bytes)?,
                },
                local_nh,
            })
        } else {
            Ling3AttnWeights::Kda(Ling3KdaWeights {
                wq: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_q.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wk: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_k.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wv: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_v.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wf: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_f.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wg: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_g.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wb: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_b.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                wo: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.attn_output.weight"),
                    Some(1),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                q_conv1d: load_gguf_vec_slice(
                    dev,
                    gguf,
                    &format!("{p}.attn_q_conv1d.weight"),
                    tp_rank,
                    tp_ws,
                    bytes,
                )?,
                k_conv1d: load_gguf_vec_slice(
                    dev,
                    gguf,
                    &format!("{p}.attn_k_conv1d.weight"),
                    tp_rank,
                    tp_ws,
                    bytes,
                )?,
                v_conv1d: load_gguf_vec_slice(
                    dev,
                    gguf,
                    &format!("{p}.attn_v_conv1d.weight"),
                    tp_rank,
                    tp_ws,
                    bytes,
                )?,
                a_log: load_gguf_vec_slice(
                    dev,
                    gguf,
                    &format!("{p}.attn_a_log.weight"),
                    tp_rank,
                    tp_ws,
                    bytes,
                )?,
                dt_bias: load_gguf_vec_slice(
                    dev,
                    gguf,
                    &format!("{p}.attn_dt_bias.weight"),
                    tp_rank,
                    tp_ws,
                    bytes,
                )?,
                o_norm: load_vec(dev, gguf, &format!("{p}.attn_o_norm.weight"), bytes)?,
                local_nh,
                head_dim: l3.kda_head_dim,
                conv_k: l3.kda_conv_kernel,
            })
        };

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ling3FfnWeights::Dense {
                gate: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_gate.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                up: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_up.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                down: load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_down.weight"),
                    Some(1),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
            }
        } else {
            let shexp_gate = if gguf
                .tensors
                .contains_key(&format!("{p}.ffn_gate_shexp.weight"))
            {
                Some(load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_gate_shexp.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?)
            } else {
                None
            };
            let shexp_up = if gguf
                .tensors
                .contains_key(&format!("{p}.ffn_up_shexp.weight"))
            {
                Some(load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_up_shexp.weight"),
                    Some(0),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?)
            } else {
                None
            };
            let shexp_down = if gguf
                .tensors
                .contains_key(&format!("{p}.ffn_down_shexp.weight"))
            {
                Some(load_gguf_mat_sharded(
                    dev,
                    gguf,
                    &format!("{p}.ffn_down_shexp.weight"),
                    Some(1),
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?)
            } else {
                None
            };
            if tp_ws > 1 {
                return Err(ModelError::Unsupported(
                    "TP>1 Ling3 MoE requires pre-sharded .dubu rank files".into(),
                ));
            }
            Ling3FfnWeights::Moe {
                gate_inp: load_matrix(dev, gguf, &format!("{p}.ffn_gate_inp.weight"), opts, bytes)?,
                exp_bias: load_opt_vec(dev, gguf, &format!("{p}.ffn_gate_inp.bias"), bytes)?,
                gate_exps: load_packed_moe_proj(
                    dev,
                    gguf,
                    &format!("{p}.ffn_gate_exps.weight"),
                    "",
                    cfg.n_experts,
                    bytes,
                )?,
                up_exps: load_packed_moe_proj(
                    dev,
                    gguf,
                    &format!("{p}.ffn_up_exps.weight"),
                    "",
                    cfg.n_experts,
                    bytes,
                )?,
                down_exps: load_packed_moe_proj(
                    dev,
                    gguf,
                    &format!("{p}.ffn_down_exps.weight"),
                    "",
                    cfg.n_experts,
                    bytes,
                )?,
                shexp_gate,
                shexp_up,
                shexp_down,
            }
        };

        layers.push(Ling3LayerWeights {
            attn_norm,
            attn,
            ffn_norm,
            ffn,
            expert_swiglu_limit: l3.expert_swiglu_limit(l),
            shared_swiglu_limit: l3.shared_swiglu_limit(l),
        });
    }
    Ok(Ling3Weights { layers })
}
