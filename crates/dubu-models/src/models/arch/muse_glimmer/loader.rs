use super::*;

use dubu_core::core::ShardFile;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::Device;

use crate::models::arch::{load_vec, load_vec_any};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::weights::{
    LoadOptions, load_shard_matrix, load_shard_vec, prepare_matrix_tp_into, upload_matrix,
};

fn load_shard_vec_any(
    dev: &Device,
    shard: &ShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if shard.tensor(name).is_ok() {
            return load_shard_vec(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing shard tensor (tried {})",
        names.join(", ")
    )))
}

fn load_tp_matrix(
    dev: &Device,
    gguf: &GgufFile,
    name: &str,
    tp_rank: usize,
    tp_ws: usize,
    row_parallel: bool,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let prep = prepare_matrix_tp_into(
        gguf,
        name,
        tp_rank,
        tp_ws,
        row_parallel,
        opts.repack_soa,
        Vec::new(),
        Vec::new(),
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub fn load_muse_glimmer_weights_dist(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MuseGlimmerWeights> {
    let (tp_rank, tp_ws, layer_range) = match dist {
        Some(d) if d.is_tp() => (d.rank(), d.world_size(), 0..cfg.n_layers),
        Some(d) if d.is_pp() => (0, 1, d.layer_range.clone()),
        _ => (0, 1, 0..cfg.n_layers),
    };
    if tp_ws > 1 && (!cfg.n_heads.is_multiple_of(tp_ws) || !cfg.n_kv_heads.is_multiple_of(tp_ws)) {
        return Err(ModelError::Unsupported(format!(
            "MuseGlimmer TP={tp_ws} requires n_heads ({}) and n_kv_heads ({}) divisible by TP",
            cfg.n_heads, cfg.n_kv_heads
        )));
    }
    let layer_offset = layer_range.start;
    let mut layers = Vec::with_capacity(layer_range.len());
    crate::models::weights::set_direct_q4k_device_default(dev);

    dev.with_persistent_allocations(|| -> Result<()> {
        for l in layer_range {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(l % 4 != 3);
            let attn_norm = load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?;
            let wq = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_q.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let wk = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_k.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let wv = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_v.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let wgate = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_gate.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let wo = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_output.weight"),
                tp_rank,
                tp_ws,
                true,
                opts,
                bytes,
            )?;
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
            ] {
                gguf.advise_dontneed_tensor(&format!("blk.{l}.{suffix}"));
            }
            let attn_q_norm = load_vec(dev, gguf, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
            let attn_k_norm = load_vec(dev, gguf, &format!("blk.{l}.attn_k_norm.weight"), bytes)?;
            let attn_post_norm = load_vec_any(
                dev,
                gguf,
                &[
                    &format!("blk.{l}.attn_post_norm.weight"),
                    &format!("blk.{l}.post_attention_norm.weight"),
                ],
                bytes,
            )?;
            let ffn_norm = load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?;
            let ffn_gate = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let ffn_up = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_up.weight"),
                tp_rank,
                tp_ws,
                false,
                opts,
                bytes,
            )?;
            let ffn_down = load_tp_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_down.weight"),
                tp_rank,
                tp_ws,
                true,
                opts,
                bytes,
            )?;
            for suffix in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                gguf.advise_dontneed_tensor(&format!("blk.{l}.{suffix}"));
            }
            let ffn_post_norm = load_vec_any(
                dev,
                gguf,
                &[
                    &format!("blk.{l}.ffn_post_norm.weight"),
                    &format!("blk.{l}.post_ffw_norm.weight"),
                ],
                bytes,
            )?;
            layers.push(MuseGlimmerLayerWeights {
                is_swa,
                n_kv_heads: cfg.n_kv_heads / tp_ws,
                head_dim: cfg.head_dim,
                attn_norm,
                wq,
                wk,
                wv,
                wgate,
                wo,
                attn_q_norm,
                attn_k_norm,
                attn_post_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_post_norm,
            });
        }
        Ok(())
    })?;

    Ok(MuseGlimmerWeights {
        layers,
        layer_offset,
    })
}

pub fn load_muse_glimmer_weights_shard(
    dev: &Device,
    shard: &ShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MuseGlimmerWeights> {
    let (tp_ws, layer_range) = match dist {
        Some(d) if d.is_tp() => (d.world_size(), 0..cfg.n_layers),
        Some(d) if d.is_pp() => (1, d.layer_range.clone()),
        _ => (1, 0..cfg.n_layers),
    };
    let layer_offset = layer_range.start;
    let mut layers = Vec::with_capacity(layer_range.len());
    crate::models::weights::set_direct_q4k_device_default(dev);

    dev.with_persistent_allocations(|| -> Result<()> {
        for l in layer_range {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(l % 4 != 3);
            let attn_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_norm.weight"), bytes)?;
            let wq = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_q.weight"), bytes)?;
            let wk = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?;
            let wv = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?;
            let wgate = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_gate.weight"), bytes)?;
            let wo = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?;
            let attn_q_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
            let attn_k_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_k_norm.weight"), bytes)?;
            let attn_post_norm = load_shard_vec_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.attn_post_norm.weight"),
                    &format!("blk.{l}.post_attention_norm.weight"),
                ],
                bytes,
            )?;
            let ffn_norm = load_shard_vec(dev, shard, &format!("blk.{l}.ffn_norm.weight"), bytes)?;
            let ffn_gate =
                load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate.weight"), bytes)?;
            let ffn_up = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_up.weight"), bytes)?;
            let ffn_down =
                load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_down.weight"), bytes)?;
            let ffn_post_norm = load_shard_vec_any(
                dev,
                shard,
                &[
                    &format!("blk.{l}.ffn_post_norm.weight"),
                    &format!("blk.{l}.post_ffw_norm.weight"),
                ],
                bytes,
            )?;
            layers.push(MuseGlimmerLayerWeights {
                is_swa,
                n_kv_heads: cfg.n_kv_heads / tp_ws,
                head_dim: cfg.head_dim,
                attn_norm,
                wq,
                wk,
                wv,
                wgate,
                wo,
                attn_q_norm,
                attn_k_norm,
                attn_post_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_post_norm,
            });
        }
        Ok(())
    })?;

    Ok(MuseGlimmerWeights {
        layers,
        layer_offset,
    })
}
