use std::time::Instant;

use dubu_core::ShardFile;
use dubu_gguf::GgufFile;
use dubu_kernels::{Device, GpuBuffer, activation, attention, gemm, norm, quant, rope};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    copy_slice, cpu_load_matrix, cpu_load_vec_any, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, dist_tp_allreduce_gpu_inplace,
    linear_blocksum, linear_normed_group, load_vec, load_vec_any,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_vec, prepare_matrix_tp_into, read_f32_vector,
    upload_matrix,
};

pub struct MuseGlimmerLayerWeights {
    pub is_swa: bool,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub attn_norm: GpuBuffer,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wgate: WeightMatrix,
    pub wo: WeightMatrix,
    pub attn_q_norm: GpuBuffer,
    pub attn_k_norm: GpuBuffer,
    pub attn_post_norm: GpuBuffer,
    pub ffn_norm: GpuBuffer,
    pub ffn_gate: WeightMatrix,
    pub ffn_up: WeightMatrix,
    pub ffn_down: WeightMatrix,
    pub ffn_post_norm: GpuBuffer,
}

impl MuseGlimmerLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.wq.gpu_bytes()
            + self.wk.gpu_bytes()
            + self.wv.gpu_bytes()
            + self.wgate.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.ffn_gate.gpu_bytes()
            + self.ffn_up.gpu_bytes()
            + self.ffn_down.gpu_bytes()
    }
}

pub struct MuseGlimmerWeights {
    pub layers: Vec<MuseGlimmerLayerWeights>,
    pub layer_offset: usize,
}

impl MuseGlimmerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(MuseGlimmerLayerWeights::gpu_bytes)
            .sum()
    }

    pub fn active_decode_bytes(&self) -> u64 {
        self.gpu_bytes()
    }
}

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
    crate::weights::set_direct_q4k_device_default(dev);
    crate::weights::set_direct_q6k_device_default(dev);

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
    crate::weights::set_direct_q4k_device_default(dev);
    crate::weights::set_direct_q6k_device_default(dev);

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

fn tp_allreduce_x(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if let Some(d) = tp_dist
        && len > 0
    {
        let x_buf = scratch.x.clone();
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &x_buf, scratch, len)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_muse_glimmer_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
) -> Result<()> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let post_eps = if cfg.frontier.post_norm_eps > 0.0 {
        cfg.frontier.post_norm_eps
    } else {
        1e-8
    };
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let nh = cfg.n_heads / tp_ws;
    let hd = cfg.head_dim;
    let q_dim_local = nh * hd;
    let inter_local = cfg.intermediate_size / tp_ws;
    let block_size = kv.config.block_size;
    let kv_q8 = kv.config.dtype == dubu_kv::KvDType::Q8;
    let row_stride_u32 = kv.config.row_stride_u32();
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    if scoped.as_ref().is_none_or(|s| s.opts.run_embed) {
        token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
        if cfg.frontier.embd_rms_norm {
            norm::rms_norm_no_weight(dev, &scratch.residual, &scratch.residual, batch, h, eps);
        }
        if let Some(sc) = scoped.as_deref_mut() {
            sc.record_embed_hidden(dev, &scratch.residual, batch, h)?;
        }
    }

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l_idx)
        {
            continue;
        }
        let layer_t0 = Instant::now();
        let launches_before = dev.launch_count();

        // 1-2. Pre-attention RMSNorm + Q / K / V (and early wgate when scratch.gate fits).
        let q_buf = scratch.q.clone();
        let k_buf = scratch.k.clone();
        let v_buf = scratch.v.clone();
        let gate_buf = scratch.gate.clone();
        let early_wgate = gate_buf.len >= batch * q_dim_local;
        let fuse_attn_norm_fwht = batch > 1
            && early_wgate
            && h.is_multiple_of(32)
            && dev.has_fixed_plane_dim(32)
            && layer.wq.expects_fwht_input()
            && layer.wk.expects_fwht_input()
            && layer.wv.expects_fwht_input()
            && layer.wgate.expects_fwht_input();
        if fuse_attn_norm_fwht {
            scratch.ensure_mm_normed_fwht(dev, batch * h);
            norm::rms_norm_fwht(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.mm_normed_fwht,
                batch,
                h,
                eps,
            );
            for (mat, out) in [
                (&layer.wq, &q_buf),
                (&layer.wk, &k_buf),
                (&layer.wv, &v_buf),
                (&layer.wgate, &gate_buf),
            ] {
                mat.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    out,
                    &scratch.partial_scratch,
                    batch,
                );
            }
        } else {
            let attn_plain_q8_ok = batch == 1
                && h.is_multiple_of(32)
                && layer.wq.supports_plain_q8_1_sums_b1(dev)
                && layer.wk.supports_plain_q8_1_sums_b1(dev)
                && layer.wv.supports_plain_q8_1_sums_b1(dev)
                && (!early_wgate || layer.wgate.supports_plain_q8_1_sums_b1(dev));
            if attn_plain_q8_ok {
                scratch.ensure_x_q8_1(dev, 1, h);
                norm::rms_norm_to_q8_1_sums(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    if early_wgate {
                        None
                    } else {
                        Some(&scratch.normed)
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    h,
                    eps,
                );
                layer.wq.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &q_buf,
                );
                layer.wk.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &k_buf,
                );
                layer.wv.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &v_buf,
                );
                if early_wgate {
                    layer.wgate.linear_prequantized_q8_1_sums(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &gate_buf,
                    );
                }
            } else {
                // Keep scratch.normed intact for wgate after attention when !early_wgate.
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
                let normed_in = scratch.normed.clone();
                if early_wgate {
                    linear_normed_group(
                        dev,
                        scratch,
                        &normed_in,
                        batch,
                        h,
                        &[
                            (&layer.wq, &q_buf),
                            (&layer.wk, &k_buf),
                            (&layer.wv, &v_buf),
                            (&layer.wgate, &gate_buf),
                        ],
                    );
                } else {
                    linear_normed_group(
                        dev,
                        scratch,
                        &normed_in,
                        batch,
                        h,
                        &[
                            (&layer.wq, &q_buf),
                            (&layer.wk, &k_buf),
                            (&layer.wv, &v_buf),
                        ],
                    );
                }
            }
        }

        // 3. QK-RMSNorm + conditional RoPE (SWA layers use interleaved RoPE; global layers are NoPE) + KV write.
        let rcfg = rope::RopeConfig {
            rot_dim: if layer.is_swa { hd } else { 0 },
            rope_offset: 0,
            theta: cfg.rope_theta,
            neox: false,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: true,
        };
        rope::fused_rope_kv_write_ex(
            dev,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            Some(&layer.attn_q_norm),
            Some(&layer.attn_k_norm),
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            start_pos,
            batch,
            nh,
            layer.n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            eps,
            kv_q8,
            rcfg,
        );

        // 4. Causal SDPA (with sliding window on local layers).
        let acfg = attention::AttnConfig {
            scale: 1.0f32 / (hd as f32).sqrt(),
            window_size: if layer.is_swa {
                cfg.frontier.sliding_window
            } else {
                0
            },
            sinks: None,
        };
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
            nh,
            layer.n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            kv_q8,
            acfg,
        );

        // 5-6. Attention output gate: sigmoid(wgate @ attn_inp) * attn_out (+ fused FWHT or Q8_1 sums for wo).
        let wo_key = format!("blk.{l_idx}.attn_output.weight");
        let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
        let hook_wo = has_lora_target(lora, &wo_key) || capture_io;
        let fuse_wo_fwht = !hook_wo
            && batch > 1
            && q_dim_local.is_multiple_of(32)
            && layer.wo.expects_fwht_input();
        let fuse_wo_q8_sums = !hook_wo
            && batch == 1
            && !fuse_wo_fwht
            && q_dim_local.is_multiple_of(32)
            && layer.wo.supports_plain_q8_1_sums_b1(dev);
        let x_buf = scratch.x.clone();
        if fuse_wo_q8_sums {
            let gate_src = if early_wgate {
                scratch.gate.clone()
            } else {
                let normed_in = scratch.normed.clone();
                let q_buf = scratch.q.clone();
                linear_blocksum(dev, scratch, &layer.wgate, &normed_in, &q_buf, 1);
                q_buf
            };
            scratch.ensure_x_q8_1(dev, 1, q_dim_local);
            activation::sigmoid_mul_q8_1_sums(
                dev,
                &scratch.attn_out,
                &gate_src,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                q_dim_local,
            );
            layer.wo.linear_prequantized_q8_1_sums(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &x_buf,
            );
        } else {
            if early_wgate {
                if fuse_wo_fwht {
                    activation::sigmoid_mul_fwht(
                        dev,
                        &scratch.attn_out,
                        &scratch.gate,
                        &scratch.attn_out,
                        batch * q_dim_local,
                    );
                } else {
                    activation::sigmoid_mul(
                        dev,
                        &scratch.attn_out,
                        &scratch.gate,
                        &scratch.attn_out,
                        batch * q_dim_local,
                    );
                }
            } else {
                let normed_in = scratch.normed.clone();
                let q_buf = scratch.q.clone();
                linear_blocksum(dev, scratch, &layer.wgate, &normed_in, &q_buf, batch);
                if fuse_wo_fwht {
                    activation::sigmoid_mul_fwht(
                        dev,
                        &scratch.attn_out,
                        &scratch.q,
                        &scratch.attn_out,
                        batch * q_dim_local,
                    );
                } else {
                    activation::sigmoid_mul(
                        dev,
                        &scratch.attn_out,
                        &scratch.q,
                        &scratch.attn_out,
                        batch * q_dim_local,
                    );
                }
            }

            // O-proj + post-attention RMSNorm (eps=1e-8) + residual add.
            let attn_out_buf = scratch.attn_out.clone();
            if fuse_wo_fwht {
                layer.wo.linear_pre_fwht(
                    dev,
                    &attn_out_buf,
                    &x_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                linear_blocksum(dev, scratch, &layer.wo, &attn_out_buf, &x_buf, batch);
            }
        }
        if hook_wo {
            if has_lora_target(lora, &wo_key) {
                apply_lora_2d(
                    dev,
                    lora,
                    &wo_key,
                    &scratch.attn_out,
                    &x_buf,
                    &scratch.lora_h,
                    batch,
                    h,
                );
            }
            if let Some(sc) = scoped.as_deref_mut() {
                sc.record_last_row_io(
                    dev,
                    wo_key,
                    &scratch.attn_out,
                    q_dim_local,
                    &x_buf,
                    h,
                    batch,
                )?;
            }
        }
        tp_allreduce_x(dev, tp_dist, scratch, batch * h)?;
        norm::rms_norm_add_residual(
            dev,
            &scratch.x,
            &layer.attn_post_norm,
            &scratch.residual,
            batch,
            h,
            post_eps,
        );

        // 7. Pre-FFN RMSNorm + dense SwiGLU FFN + post-FFN RMSNorm (eps=1e-8) + residual add.
        // Fused gate+up+SwiGLU GEMV only beats separate plane-wide GEMVs on smaller FFNs
        // (`inter <= 2048`) where launch overhead dominates DRAM saturation.
        let down_key = format!("blk.{l_idx}.ffn_down.weight");
        let hook_down = has_lora_target(lora, &down_key) || capture_io;
        let fused_ffn_ok = !hook_down
            && batch == 1
            && inter_local <= 2048
            && dev.has_fixed_plane_dim(32)
            && layer.ffn_down.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && inter_local.is_multiple_of(32)
            && matches!(
                (&layer.ffn_gate, &layer.ffn_up),
                (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                    | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                    | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
            );
        let ffn_plain_b1_graph_ok = !hook_down
            && batch == 1
            && !fused_ffn_ok
            && tp_dist.is_none()
            && scoped.is_none()
            && dev.supports_graph_capture()
            && !seq.gpu_graph_disabled
            && h.is_multiple_of(32)
            && inter_local.is_multiple_of(32)
            && layer.ffn_gate.supports_plain_q8_1_sums_b1(dev)
            && layer.ffn_up.supports_plain_q8_1_sums_b1(dev)
            && layer.ffn_down.supports_plain_q8_1_sums_b1(dev);
        if ffn_plain_b1_graph_ok {
            scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
            let gkey = 0x5150_0000usize | l_idx;
            let _ = crate::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                "muse-ffn",
                gkey,
                |sc| {
                    norm::rms_norm_to_q8_1_sums(
                        dev,
                        &sc.residual,
                        &layer.ffn_norm,
                        None,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                    layer.ffn_gate.linear_prequantized_q8_1_sums(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.gate,
                    );
                    layer.ffn_up.linear_prequantized_q8_1_sums(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.up,
                    );
                    activation::fused_swiglu_q8_1_sums(
                        dev,
                        &sc.gate,
                        &sc.up,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        1,
                        inter_local,
                    );
                    layer.ffn_down.linear_prequantized_q8_1_sums(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.x,
                    );
                    norm::rms_norm_add_residual(
                        dev,
                        &sc.x,
                        &layer.ffn_post_norm,
                        &sc.residual,
                        1,
                        h,
                        post_eps,
                    );
                    Ok(())
                },
            )?;
        } else if fused_ffn_ok {
            scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                h,
                eps,
            );
            let x_out_buf = scratch.x.clone();
            match (&layer.ffn_gate, &layer.ffn_up) {
                (
                    WeightMatrix::UProg24 {
                        plane_hi: g_hi,
                        plane_lo: g_lo,
                        scales: g_sc,
                        ..
                    },
                    WeightMatrix::UProg24 {
                        plane_hi: u_hi,
                        plane_lo: u_lo,
                        scales: u_sc,
                        ..
                    },
                ) => {
                    quant::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                        dev,
                        g_hi,
                        g_lo,
                        g_sc,
                        u_hi,
                        u_lo,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        inter_local,
                        h,
                    );
                }
                (
                    WeightMatrix::UProg45 {
                        plane_b4: g_b4,
                        plane_b1: g_b1,
                        scales: g_sc,
                        ..
                    },
                    WeightMatrix::UProg45 {
                        plane_b4: u_b4,
                        plane_b1: u_b1,
                        scales: u_sc,
                        ..
                    },
                ) => {
                    quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                        dev,
                        g_b4,
                        g_b1,
                        g_sc,
                        u_b4,
                        u_b1,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        inter_local,
                        h,
                        5,
                    );
                }
                (
                    WeightMatrix::UProg46 {
                        plane_b4: g_b4,
                        plane_b2: g_b2,
                        scales: g_sc,
                        ..
                    },
                    WeightMatrix::UProg46 {
                        plane_b4: u_b4,
                        plane_b2: u_b2,
                        scales: u_sc,
                        ..
                    },
                ) => {
                    quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                        dev,
                        g_b4,
                        g_b2,
                        g_sc,
                        u_b4,
                        u_b2,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        inter_local,
                        h,
                        6,
                    );
                }
                _ => unreachable!(),
            }
            layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                &x_out_buf,
            );
        } else {
            let normed_ffn = scratch.normed.clone();
            let ffn_gate_buf = scratch.gate.clone();
            let ffn_up_buf = scratch.up.clone();
            let x_out_buf = scratch.x.clone();
            let fuse_fwht = !hook_down && layer.ffn_down.expects_fwht_input();
            let can_fused_wmma = batch >= 32
                && dev.supports_cmma_f16_f32
                && dev.profile.plane_dim == 32
                && dev.plane_size_min >= 32
                && h.is_multiple_of(64)
                && inter_local.is_multiple_of(64);
            let is_fused_uma_pair = can_fused_wmma
                && ffn_up_buf.len >= batch * h
                && matches!(
                    (&layer.ffn_gate, &layer.ffn_up),
                    (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                        | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                        | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
                );
            let ffn_plain_q8_ok = batch == 1
                && h.is_multiple_of(32)
                && layer.ffn_gate.supports_plain_q8_1_sums_b1(dev)
                && layer.ffn_up.supports_plain_q8_1_sums_b1(dev);
            if ffn_plain_q8_ok {
                scratch.ensure_x_q8_1(dev, 1, h);
                norm::rms_norm_to_q8_1_sums(
                    dev,
                    &scratch.residual,
                    &layer.ffn_norm,
                    None,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    h,
                    eps,
                );
                layer.ffn_gate.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &ffn_gate_buf,
                );
                layer.ffn_up.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &ffn_up_buf,
                );
                if !hook_down
                    && inter_local.is_multiple_of(32)
                    && layer.ffn_down.supports_plain_q8_1_sums_b1(dev)
                {
                    scratch.ensure_x_q8_1(dev, 1, inter_local);
                    activation::fused_swiglu_q8_1_sums(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        inter_local,
                    );
                    layer.ffn_down.linear_prequantized_q8_1_sums(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &x_out_buf,
                    );
                } else {
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        inter_local,
                    );
                    linear_blocksum(dev, scratch, &layer.ffn_down, &ffn_gate_buf, &x_out_buf, 1);
                }
            } else {
                if is_fused_uma_pair {
                    norm::rms_norm_fwht(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        &scratch.normed,
                        &ffn_up_buf,
                        batch,
                        h,
                        eps,
                    );
                } else {
                    norm::rms_norm(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        &scratch.normed,
                        batch,
                        h,
                        eps,
                    );
                }
                let fused_prefill_ok = can_fused_wmma
                    && match (&layer.ffn_gate, &layer.ffn_up) {
                        (
                            WeightMatrix::Q8_0SoA {
                                qs: g_qs,
                                scales: g_sc,
                                qs_row_stride_u32: g_qst,
                                scales_per_row_u32: g_sst,
                                ..
                            },
                            WeightMatrix::Q8_0SoA {
                                qs: u_qs,
                                scales: u_sc,
                                qs_row_stride_u32: u_qst,
                                scales_per_row_u32: u_sst,
                                ..
                            },
                        ) if g_qst == u_qst && g_sst == u_sst => {
                            gemm::gemm_q8_0_gate_up_swiglu_wmma(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &normed_ffn,
                                &ffn_gate_buf,
                                batch,
                                inter_local,
                                h,
                                *g_qst,
                                *g_sst,
                                fuse_fwht,
                            )
                        }
                        (
                            WeightMatrix::Q4KDirect { raw_u32: g_raw, .. },
                            WeightMatrix::Q4KDirect { raw_u32: u_raw, .. },
                        ) if !fuse_fwht => gemm::gemm_q4k_direct_gate_up_swiglu_wmma(
                            dev,
                            g_raw,
                            u_raw,
                            &normed_ffn,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                        ),
                        (
                            WeightMatrix::Q6KDirect { raw_u32: g_raw, .. },
                            WeightMatrix::Q6KDirect { raw_u32: u_raw, .. },
                        ) if !fuse_fwht => gemm::gemm_q6k_direct_gate_up_swiglu_wmma(
                            dev,
                            g_raw,
                            u_raw,
                            &normed_ffn,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                        ),
                        (
                            WeightMatrix::Q6KSoA {
                                ql: g_ql,
                                qh: g_qh,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::Q6KSoA {
                                ql: u_ql,
                                qh: u_qh,
                                scales: u_sc,
                                ..
                            },
                        ) if !fuse_fwht => gemm::gemm_q6k_gate_up_swiglu_wmma(
                            dev,
                            g_ql,
                            g_qh,
                            g_sc,
                            u_ql,
                            u_qh,
                            u_sc,
                            &normed_ffn,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                        ),
                        (
                            WeightMatrix::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                ..
                            },
                        ) if is_fused_uma_pair => quant::gemm_uprog24_gate_up_swiglu_wmma(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &ffn_up_buf,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                            fuse_fwht,
                        ),
                        (
                            WeightMatrix::UProg45 {
                                plane_b4: g_b4,
                                plane_b1: g_b1,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg45 {
                                plane_b4: u_b4,
                                plane_b1: u_b1,
                                scales: u_sc,
                                ..
                            },
                        ) if is_fused_uma_pair => quant::gemm_rq_gate_up_swiglu_wmma(
                            dev,
                            g_b4,
                            g_b1,
                            g_sc,
                            g_sc,
                            u_b4,
                            u_b1,
                            u_sc,
                            u_sc,
                            &ffn_up_buf,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                            3,
                            fuse_fwht,
                        ),
                        (
                            WeightMatrix::UProg46 {
                                plane_b4: g_b4,
                                plane_b2: g_b2,
                                scales: g_sc,
                                ..
                            },
                            WeightMatrix::UProg46 {
                                plane_b4: u_b4,
                                plane_b2: u_b2,
                                scales: u_sc,
                                ..
                            },
                        ) if is_fused_uma_pair => quant::gemm_rq_gate_up_swiglu_wmma(
                            dev,
                            g_b4,
                            g_b2,
                            g_sc,
                            g_sc,
                            u_b4,
                            u_b2,
                            u_sc,
                            u_sc,
                            &ffn_up_buf,
                            &ffn_gate_buf,
                            batch,
                            inter_local,
                            h,
                            4,
                            fuse_fwht,
                        ),
                        _ => false,
                    };
                if fused_prefill_ok {
                    if fuse_fwht {
                        layer.ffn_down.linear_pre_fwht(
                            dev,
                            &ffn_gate_buf,
                            &x_out_buf,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else {
                        linear_blocksum(
                            dev,
                            scratch,
                            &layer.ffn_down,
                            &ffn_gate_buf,
                            &x_out_buf,
                            batch,
                        );
                    }
                } else {
                    linear_normed_group(
                        dev,
                        scratch,
                        &normed_ffn,
                        batch,
                        h,
                        &[
                            (&layer.ffn_gate, &ffn_gate_buf),
                            (&layer.ffn_up, &ffn_up_buf),
                        ],
                    );
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * inter_local,
                    );
                    linear_blocksum(
                        dev,
                        scratch,
                        &layer.ffn_down,
                        &ffn_gate_buf,
                        &x_out_buf,
                        batch,
                    );
                }
            }
        }
        if hook_down {
            if has_lora_target(lora, &down_key) {
                apply_lora_2d(
                    dev,
                    lora,
                    &down_key,
                    &scratch.gate,
                    &scratch.x,
                    &scratch.lora_h,
                    batch,
                    h,
                );
            }
            if let Some(sc) = scoped.as_deref_mut() {
                sc.record_last_row_io(
                    dev,
                    down_key,
                    &scratch.gate,
                    inter_local,
                    &scratch.x,
                    h,
                    batch,
                )?;
            }
        }
        if !ffn_plain_b1_graph_ok {
            tp_allreduce_x(dev, tp_dist, scratch, batch * h)?;
            norm::rms_norm_add_residual(
                dev,
                &scratch.x,
                &layer.ffn_post_norm,
                &scratch.residual,
                batch,
                h,
                post_eps,
            );
        }

        if let Some(sc) = scoped.as_deref_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
            }
            let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
            let launches = dev.launch_count().saturating_sub(launches_before);
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: l_idx,
                layer_kind: if layer.is_swa {
                    "muse-glimmer-swa"
                } else {
                    "muse-glimmer-global"
                }
                .to_owned(),
                total_ms,
                kernel_launches: launches,
                active_bytes: layer.gpu_bytes(),
                ..Default::default()
            });
            sc.profile.total_kernel_launches += launches;
            sc.profile.active_bytes += layer.gpu_bytes();
            if sc.opts.capture_layer_hidden {
                let row = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                sc.layer_hidden
                    .push((l_idx, row[start..start + h].to_vec()));
            }
        }
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);

    if !compute_logits || scoped.as_ref().is_some_and(|s| !s.opts.run_lm_head) {
        return Ok(());
    }

    if batch > 1 {
        copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
        norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, 1, h, eps);
    } else {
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
    let head_in = scratch.normed.clone();
    let logits_buf = scratch.logits.clone();
    linear_blocksum(dev, scratch, output_head, &head_in, &logits_buf, 1);
    let vocab_stride = output_head.rows();
    let logit_scale = cfg.frontier.logit_scale;
    if (logit_scale - 1.0).abs() > 1e-6 {
        activation::scale_inplace(dev, &scratch.logits, vocab_stride, logit_scale);
    }
    if cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_masked_batched(
            dev,
            &scratch.logits,
            1,
            vocab_stride,
            cfg.vocab_size,
            cfg.frontier.final_logit_softcap,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        None,
        compute_logits,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        compute_logits,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
) -> Result<()> {
    gpu_forward_muse_glimmer_scoped_with_lora(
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
        scoped,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        true,
    )
}

pub fn cpu_forward_muse_glimmer(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    tokens: &[u32],
) -> Result<Vec<f32>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let eps = cfg.rms_norm_eps;
    let post_eps = if cfg.frontier.post_norm_eps > 0.0 {
        cfg.frontier.post_norm_eps
    } else {
        1e-8
    };
    let seq_len = tokens.len();

    let embd = cpu_load_matrix(gguf, "token_embd.weight")?;
    let mut hidden = vec![0.0f32; seq_len * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let row = &embd[tok as usize * h..(tok as usize + 1) * h];
        let normed = if cfg.frontier.embd_rms_norm {
            cpu_rms_norm_no_weight(row, eps)
        } else {
            row.to_vec()
        };
        hidden[t * h..(t + 1) * h].copy_from_slice(&normed);
    }

    for l in 0..cfg.n_layers {
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(l % 4 != 3);
        let attn_norm_w = read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?;
        let wq = cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?;
        let wk = cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?;
        let wv = cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?;
        let wgate = cpu_load_matrix(gguf, &format!("blk.{l}.attn_gate.weight"))?;
        let wo = cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?;
        let qn_w = read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?;
        let kn_w = read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?;
        let attn_post_w = cpu_load_vec_any(
            gguf,
            &[
                &format!("blk.{l}.attn_post_norm.weight"),
                &format!("blk.{l}.post_attention_norm.weight"),
            ],
        )?;
        let ffn_norm_w = read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?;
        let w_fg = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate.weight"))?;
        let w_fu = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?;
        let w_fd = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?;
        let ffn_post_w = cpu_load_vec_any(
            gguf,
            &[
                &format!("blk.{l}.ffn_post_norm.weight"),
                &format!("blk.{l}.post_ffw_norm.weight"),
            ],
        )?;

        let mut attn_inp = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let n = cpu_rms_norm(&hidden[t * h..(t + 1) * h], &attn_norm_w, eps);
            attn_inp[t * h..(t + 1) * h].copy_from_slice(&n);
        }
        let mut q = cpu_matmul(&attn_inp, &wq, seq_len, q_dim, h);
        let mut k = cpu_matmul(&attn_inp, &wk, seq_len, kv_dim, h);
        let v = cpu_matmul(&attn_inp, &wv, seq_len, kv_dim, h);
        let gate = cpu_matmul(&attn_inp, &wgate, seq_len, q_dim, h);

        for t in 0..seq_len {
            for hi in 0..nh {
                let slice = &mut q[(t * nh + hi) * hd..(t * nh + hi + 1) * hd];
                let n = cpu_rms_norm(slice, &qn_w, eps);
                slice.copy_from_slice(&n);
                if is_swa {
                    cpu_rope_ex(slice, t, hd, 0, cfg.rope_theta, false, false, None);
                }
            }
            for kvi in 0..nkv {
                let slice = &mut k[(t * nkv + kvi) * hd..(t * nkv + kvi + 1) * hd];
                let n = cpu_rms_norm(slice, &kn_w, eps);
                slice.copy_from_slice(&n);
                if is_swa {
                    cpu_rope_ex(slice, t, hd, 0, cfg.rope_theta, false, false, None);
                }
            }
        }

        let scale = 1.0f32 / (hd as f32).sqrt();
        let gqa = nh / nkv;
        let win = if is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        let mut attn_out = vec![0.0f32; seq_len * q_dim];
        for t in 0..seq_len {
            let start_s = if win > 0 {
                t.saturating_sub(win.saturating_sub(1))
            } else {
                0
            };
            for hi in 0..nh {
                let kvi = hi / gqa;
                let q_vec = &q[(t * nh + hi) * hd..(t * nh + hi + 1) * hd];
                let mut scores = Vec::with_capacity(t - start_s + 1);
                let mut max_s = f32::NEG_INFINITY;
                for s in start_s..=t {
                    let k_vec = &k[(s * nkv + kvi) * hd..(s * nkv + kvi + 1) * hd];
                    let dot: f32 = q_vec
                        .iter()
                        .zip(k_vec.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale;
                    max_s = max_s.max(dot);
                    scores.push(dot);
                }
                let sum_exp: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (idx, s) in (start_s..=t).enumerate() {
                        let p = (scores[idx] - max_s).exp() / sum_exp;
                        acc += p * v[(s * nkv + kvi) * hd + d];
                    }
                    let gi = (t * nh + hi) * hd + d;
                    attn_out[gi] = acc * cpu_sigmoid(gate[gi]);
                }
            }
        }
        let proj = cpu_matmul(&attn_out, &wo, seq_len, h, q_dim);
        for t in 0..seq_len {
            let pn = cpu_rms_norm(&proj[t * h..(t + 1) * h], &attn_post_w, post_eps);
            for d in 0..h {
                hidden[t * h + d] += pn[d];
            }
        }

        let mut ffn_inp = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let n = cpu_rms_norm(&hidden[t * h..(t + 1) * h], &ffn_norm_w, eps);
            ffn_inp[t * h..(t + 1) * h].copy_from_slice(&n);
        }
        let fg = cpu_matmul(&ffn_inp, &w_fg, seq_len, inter, h);
        let fu = cpu_matmul(&ffn_inp, &w_fu, seq_len, inter, h);
        let mut fa = vec![0.0f32; seq_len * inter];
        for i in 0..seq_len * inter {
            fa[i] = fg[i] * cpu_sigmoid(fg[i]) * fu[i];
        }
        let ffn_out = cpu_matmul(&fa, &w_fd, seq_len, h, inter);
        for t in 0..seq_len {
            let pn = cpu_rms_norm(&ffn_out[t * h..(t + 1) * h], &ffn_post_w, post_eps);
            for d in 0..h {
                hidden[t * h + d] += pn[d];
            }
        }
    }

    let out_norm_w = read_f32_vector(gguf, "output_norm.weight")?;
    let output_w = cpu_load_matrix(gguf, "output.weight")?;
    let last_h = cpu_rms_norm(&hidden[(seq_len - 1) * h..seq_len * h], &out_norm_w, eps);
    let mut logits = cpu_matmul(&last_h, &output_w, 1, cfg.vocab_size, h);
    for l in &mut logits {
        *l *= cfg.frontier.logit_scale;
        if cfg.frontier.final_logit_softcap > 0.0 {
            let cap = cfg.frontier.final_logit_softcap;
            *l = cap * (*l / cap).tanh();
        }
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TransformerModel;
    use dubu_gguf::{GgmlType, GgufWriter};
    use dubu_kv::KvDType;

    fn pseudo_rand(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
        v * scale
    }

    fn write_f32_bytes(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&pseudo_rand(seed, scale).to_le_bytes());
        }
        out
    }

    fn write_pos_f32_bytes(seed: &mut u64, n: usize, base: f32, spread: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let v = base + pseudo_rand(seed, spread);
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub(crate) fn write_synthetic_muse_glimmer_gguf(tag: &str) -> std::path::PathBuf {
        let n_layers = 4usize;
        let h = 64usize;
        let inter = 128usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 32usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let vocab = 48usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "muse-glimmer");
        w.add_u32("muse-glimmer.block_count", n_layers as u32);
        w.add_u32("muse-glimmer.embedding_length", h as u32);
        w.add_u32("muse-glimmer.feed_forward_length", inter as u32);
        w.add_u32("muse-glimmer.attention.head_count", nh as u32);
        w.add_u32("muse-glimmer.attention.head_count_kv", nkv as u32);
        w.add_u32("muse-glimmer.attention.key_length", hd as u32);
        w.add_u32("muse-glimmer.context_length", 128);
        w.add_u32("muse-glimmer.attention.sliding_window", 3);
        w.add_bool_array(
            "muse-glimmer.attention.sliding_window_pattern",
            &[true, true, true, false],
        );
        w.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        w.add_f32("muse-glimmer.rope.freq_base", 500_000.0);
        w.add_f32("muse-glimmer.logit_scale", 0.19611613);
        w.add_f32("muse-glimmer.final_logit_softcapping", 20.0);

        let mut seed = 0x1500_0030_u64;
        let mut blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
        blobs.push((
            "token_embd.weight".into(),
            vec![h, vocab],
            GgmlType::F32,
            write_f32_bytes(&mut seed, vocab * h, 0.4),
        ));
        blobs.push((
            "output_norm.weight".into(),
            vec![h],
            GgmlType::F32,
            write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
        ));
        blobs.push((
            "output.weight".into(),
            vec![h, vocab],
            GgmlType::F32,
            write_f32_bytes(&mut seed, vocab * h, 0.25),
        ));

        for l in 0..n_layers {
            blobs.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.attn_post_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.attn_q_norm.weight"),
                vec![hd],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, hd, 3.87, 0.0),
            ));
            blobs.push((
                format!("blk.{l}.attn_k_norm.weight"),
                vec![hd],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, hd, 1.0, 0.0),
            ));
            blobs.push((
                format!("blk.{l}.attn_q.weight"),
                vec![h, q_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, q_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_k.weight"),
                vec![h, kv_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, kv_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_v.weight"),
                vec![h, kv_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, kv_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_gate.weight"),
                vec![h, q_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, q_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim, h],
                GgmlType::F32,
                write_f32_bytes(&mut seed, h * q_dim, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.ffn_post_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![h, inter],
                GgmlType::F32,
                write_f32_bytes(&mut seed, inter * h, 0.15),
            ));
            blobs.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![h, inter],
                GgmlType::F32,
                write_f32_bytes(&mut seed, inter * h, 0.15),
            ));
            blobs.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, h],
                GgmlType::F32,
                write_f32_bytes(&mut seed, h * inter, 0.15),
            ));
        }

        for (name, dims, gtype, bytes) in &blobs {
            w.add_tensor(name, dims.clone(), *gtype, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_muse_glimmer_{tag}_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();
        path
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb + 1e-12)
    }

    #[test]
    fn muse_glimmer_gpu_cpu_parity_prefill_and_decode() -> Result<()> {
        let path = write_synthetic_muse_glimmer_gguf("parity");
        let gguf = GgufFile::open(&path)?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        assert_eq!(cfg.arch, crate::config::ModelArch::MuseGlimmer);
        assert!(!cfg.rope_neox);
        assert!(cfg.frontier.embd_rms_norm);
        assert_eq!(
            cfg.frontier.sliding_window_pattern,
            vec![true, true, true, false]
        );

        let dev = Device::init(dubu_kernels::BackendPreference::Auto).expect("UMA device");
        let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())?;
        let kv_cfg = model
            .config
            .kv_cache_config(&model.dev.profile, 64, KvDType::F16)?;
        let mut kv = PagedKvCache::new(&model.dev, kv_cfg)?;
        let mut seq = kv.new_sequence(&model.dev);
        let mut scratch = ExecutionScratch::new(&model.dev, &model.config, 16);

        // Multi-token prefill exceeding sliding_window=3 so SWA masking is exercised.
        let prompt = [2u32, 7, 13, 19, 31, 5];
        let cpu_prefill = cpu_forward_muse_glimmer(&gguf, &cfg, &prompt)?;
        model.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)?;
        assert_eq!(seq.seq_len, prompt.len());
        let gpu_prefill = model.read_logits(&scratch)?[..cfg.vocab_size].to_vec();
        let max_abs_prefill = cpu_prefill
            .iter()
            .zip(&gpu_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_prefill = cosine(&cpu_prefill, &gpu_prefill);
        assert!(
            max_abs_prefill < 1e-3 && cos_prefill > 0.9999,
            "prefill mismatch: max_abs={max_abs_prefill}, cos={cos_prefill}"
        );

        // Autoregressive single-token decode continuing the KV cache via updated seq.seq_len.
        let mut full = prompt.to_vec();
        full.push(11);
        let cpu_decode = cpu_forward_muse_glimmer(&gguf, &cfg, &full)?;
        let dec_pos = seq.seq_len;
        model.forward_logits_gpu(&[11], &mut kv, &mut seq, dec_pos, &mut scratch)?;
        assert_eq!(seq.seq_len, prompt.len() + 1);
        let gpu_decode = model.read_logits(&scratch)?[..cfg.vocab_size].to_vec();
        let max_abs_decode = cpu_decode
            .iter()
            .zip(&gpu_decode)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_decode = cosine(&cpu_decode, &gpu_decode);
        assert!(
            max_abs_decode < 1e-3 && cos_decode > 0.9999,
            "decode mismatch: max_abs={max_abs_decode}, cos={cos_decode}"
        );

        let _ = std::fs::remove_file(path);
        Ok(())
    }
}
