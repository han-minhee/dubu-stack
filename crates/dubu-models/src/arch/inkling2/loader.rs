#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, PackedMoeProj, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_l2_clip, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul,
    cpu_rms_norm, cpu_rms_norm_no_weight, cpu_sigmoid, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights, load_matrix,
    load_opt_host_vec, load_opt_vec, load_vec, upload_q8_0_soa_moe,
};
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile, dequantize_row};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, hyperconn, moe, norm, rope, shortconv,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn token_norm_name(gguf: &GgufFile) -> &'static str {
    if gguf.tensors.contains_key("token_embd_norm.weight") {
        "token_embd_norm.weight"
    } else {
        "tok_norm.weight"
    }
}

pub(super) fn quantize_f32_rows_to_q8_0(src: &[f32], cols: usize) -> Vec<u8> {
    let rb = DType::Q8_0.row_bytes(cols).expect("cols % 32 == 0");
    let rows = src.len() / cols;
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for (b, blk) in out[r * rb..(r + 1) * rb]
            .as_chunks_mut::<34>()
            .0
            .iter_mut()
            .enumerate()
        {
            let sl = &row[b * 32..(b + 1) * 32];
            let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            blk[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for (j, &v) in sl.iter().enumerate() {
                blk[2 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    out
}

pub(super) fn load_inkling2_sharded_moe(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    rank: usize,
    tp_ws: usize,
    gu_scale: Option<&[f32]>,
    dn_scale: Option<&[f32]>,
    bytes: &mut u64,
) -> Result<Inkling2FfnWeights> {
    let h = cfg.hidden_size;
    let d_ff = cfg.expert_intermediate_size;
    let n_exp = cfg.n_experts;
    if !d_ff.is_multiple_of(tp_ws) {
        return Err(ModelError::Unsupported(format!(
            "Inkling2 layer {l}: expert_intermediate_size ({d_ff}) not divisible by TP={tp_ws}"
        )));
    }
    let local_d_ff = d_ff / tp_ws;
    let r0 = rank * local_d_ff;

    let router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let bias = load_opt_vec(dev, gguf, &format!("blk.{l}.exp_probs_b.bias"), bytes)?
        .or(load_opt_vec(
            dev,
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b.weight"),
            bytes,
        )?)
        .or(load_opt_vec(
            dev,
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b"),
            bytes,
        )?);

    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    let dn_info = gguf.tensor_info(&down_3d)?;
    let (dn_slices, dn_rows, dn_cols) = dn_info.shape_3d()?;
    let dn_dt = dn_info.ggml_type.to_dtype()?;
    if dn_slices != n_exp || dn_rows != h || dn_cols != d_ff {
        return Err(ModelError::Unsupported(format!(
            "invalid Inkling2 down_exps shape [{dn_slices}, {dn_rows}, {dn_cols}] at layer {l}"
        )));
    }
    let gu_dt = if gguf.tensors.contains_key(&gate_up_3d) {
        gguf.tensor_info(&gate_up_3d)?.ggml_type.to_dtype()?
    } else {
        gguf.tensor_info(&gate_3d)?.ggml_type.to_dtype()?
    };

    let use_f32_pack = !h.is_multiple_of(32)
        || !local_d_ff.is_multiple_of(32)
        || (matches!(gu_dt, DType::F32 | DType::F16 | DType::BF16)
            && matches!(dn_dt, DType::F32 | DType::F16 | DType::BF16)
            && h <= 1024
            && local_d_ff <= 1024);

    let (mut gate_q8, mut up_q8, mut gate_f32, mut up_f32) = if use_f32_pack {
        (
            Vec::new(),
            Vec::new(),
            Vec::with_capacity(n_exp * local_d_ff * h),
            Vec::with_capacity(n_exp * local_d_ff * h),
        )
    } else {
        let rb = DType::Q8_0.row_bytes(h)?;
        (
            Vec::with_capacity(n_exp * local_d_ff * rb),
            Vec::with_capacity(n_exp * local_d_ff * rb),
            Vec::new(),
            Vec::new(),
        )
    };

    if gguf.tensors.contains_key(&gate_up_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        if slices != n_exp || total_rows != 2 * d_ff || cols != h {
            return Err(ModelError::Unsupported(format!(
                "invalid Inkling2 gate_up_exps shape [{slices}, {total_rows}, {cols}] at layer {l}"
            )));
        }
        let rb = gu_dt.row_bytes(cols)?;
        let mut tmp_row = vec![0.0f32; cols];
        for e in 0..n_exp {
            let exp_bytes = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let sc = gu_scale.and_then(|s| s.get(e).copied()).unwrap_or(1.0);
            for (dst_q8, dst_f32, base_row) in [
                (&mut gate_q8, &mut gate_f32, r0),
                (&mut up_q8, &mut up_f32, d_ff + r0),
            ] {
                if !use_f32_pack && gu_dt == DType::Q8_0 && gu_scale.is_none() {
                    let s0 = base_row * rb;
                    let s1 = (base_row + local_d_ff) * rb;
                    dst_q8.extend_from_slice(&exp_bytes[s0..s1]);
                } else {
                    let mut exp_f32 = Vec::with_capacity(local_d_ff * cols);
                    for r in base_row..base_row + local_d_ff {
                        dequantize_row(gu_dt, &exp_bytes[r * rb..(r + 1) * rb], &mut tmp_row)?;
                        if sc != 1.0 {
                            for v in &mut tmp_row {
                                *v *= sc;
                            }
                        }
                        exp_f32.extend_from_slice(&tmp_row);
                    }
                    if use_f32_pack {
                        dst_f32.extend_from_slice(&exp_f32);
                    } else {
                        dst_q8.extend_from_slice(&quantize_f32_rows_to_q8_0(&exp_f32, cols));
                    }
                }
            }
        }
    } else if gguf.tensors.contains_key(&gate_3d) && gguf.tensors.contains_key(&up_3d) {
        for (name, dst_q8, dst_f32) in [
            (&gate_3d, &mut gate_q8, &mut gate_f32),
            (&up_3d, &mut up_q8, &mut up_f32),
        ] {
            let info = gguf.tensor_info(name)?;
            let (slices, rows, cols) = info.shape_3d()?;
            if slices != n_exp || rows != d_ff || cols != h {
                return Err(ModelError::Unsupported(format!(
                    "invalid Inkling2 {name} shape [{slices}, {rows}, {cols}]"
                )));
            }
            let dt = info.ggml_type.to_dtype()?;
            let rb = dt.row_bytes(cols)?;
            let mut tmp_row = vec![0.0f32; cols];
            for e in 0..n_exp {
                let exp_bytes = gguf.tensor_3d_slice_bytes(name, e)?;
                let sc = gu_scale.and_then(|s| s.get(e).copied()).unwrap_or(1.0);
                if !use_f32_pack && dt == DType::Q8_0 && gu_scale.is_none() {
                    dst_q8.extend_from_slice(&exp_bytes[r0 * rb..(r0 + local_d_ff) * rb]);
                } else {
                    let mut exp_f32 = Vec::with_capacity(local_d_ff * cols);
                    for r in r0..r0 + local_d_ff {
                        dequantize_row(dt, &exp_bytes[r * rb..(r + 1) * rb], &mut tmp_row)?;
                        if sc != 1.0 {
                            for v in &mut tmp_row {
                                *v *= sc;
                            }
                        }
                        exp_f32.extend_from_slice(&tmp_row);
                    }
                    if use_f32_pack {
                        dst_f32.extend_from_slice(&exp_f32);
                    } else {
                        dst_q8.extend_from_slice(&quantize_f32_rows_to_q8_0(&exp_f32, cols));
                    }
                }
            }
        }
    } else {
        return Err(ModelError::Unsupported(format!(
            "missing packed MoE expert tensors for layer {l}"
        )));
    }

    let (gate, up) = if use_f32_pack {
        (
            crate::arch::make_moe_proj_budgeted(
                dev,
                crate::arch::HostMoeLayout::F32,
                n_exp,
                local_d_ff,
                h,
                local_d_ff,
                vec![std::borrow::Cow::Owned(
                    bytemuck::cast_slice(&gate_f32).to_vec(),
                )],
                bytes,
            ),
            crate::arch::make_moe_proj_budgeted(
                dev,
                crate::arch::HostMoeLayout::F32,
                n_exp,
                local_d_ff,
                h,
                local_d_ff,
                vec![std::borrow::Cow::Owned(
                    bytemuck::cast_slice(&up_f32).to_vec(),
                )],
                bytes,
            ),
        )
    } else {
        (
            upload_q8_0_soa_moe(
                dev,
                &[(&gate_q8, n_exp * local_d_ff)],
                n_exp,
                local_d_ff,
                h,
                bytes,
            )?,
            upload_q8_0_soa_moe(
                dev,
                &[(&up_q8, n_exp * local_d_ff)],
                n_exp,
                local_d_ff,
                h,
                bytes,
            )?,
        )
    };

    let dn_rb = dn_dt.row_bytes(d_ff)?;
    let mut down_f32 = if use_f32_pack {
        Vec::with_capacity(n_exp * h * local_d_ff)
    } else {
        Vec::new()
    };
    let mut down_q8 = if !use_f32_pack {
        Vec::with_capacity(n_exp * h * DType::Q8_0.row_bytes(local_d_ff)?)
    } else {
        Vec::new()
    };
    let mut tmp_dn_row = vec![0.0f32; d_ff];
    let raw_slice_q8 =
        !use_f32_pack && dn_dt == DType::Q8_0 && dn_scale.is_none() && r0.is_multiple_of(32);
    for e in 0..n_exp {
        let exp_bytes = gguf.tensor_3d_slice_bytes(&down_3d, e)?;
        let sc = dn_scale.and_then(|s| s.get(e).copied()).unwrap_or(1.0);
        if raw_slice_q8 {
            let b0 = (r0 / 32) * 34;
            let bl = (local_d_ff / 32) * 34;
            for r in 0..h {
                let row_raw = &exp_bytes[r * dn_rb..(r + 1) * dn_rb];
                down_q8.extend_from_slice(&row_raw[b0..b0 + bl]);
            }
        } else {
            let mut exp_f32 = Vec::with_capacity(h * local_d_ff);
            for r in 0..h {
                dequantize_row(
                    dn_dt,
                    &exp_bytes[r * dn_rb..(r + 1) * dn_rb],
                    &mut tmp_dn_row,
                )?;
                if sc != 1.0 {
                    for &v in &tmp_dn_row[r0..r0 + local_d_ff] {
                        exp_f32.push(v * sc);
                    }
                } else {
                    exp_f32.extend_from_slice(&tmp_dn_row[r0..r0 + local_d_ff]);
                }
            }
            if use_f32_pack {
                down_f32.extend_from_slice(&exp_f32);
            } else {
                down_q8.extend_from_slice(&quantize_f32_rows_to_q8_0(&exp_f32, local_d_ff));
            }
        }
    }
    let down = if use_f32_pack {
        crate::arch::make_moe_proj_budgeted(
            dev,
            crate::arch::HostMoeLayout::F32,
            n_exp,
            h,
            local_d_ff,
            h,
            vec![std::borrow::Cow::Owned(
                bytemuck::cast_slice(&down_f32).to_vec(),
            )],
            bytes,
        )
    } else {
        upload_q8_0_soa_moe(dev, &[(&down_q8, n_exp * h)], n_exp, h, local_d_ff, bytes)?
    };

    Ok(Inkling2FfnWeights::PackedMoe {
        router,
        bias,
        gate,
        up,
        down,
        d_ff: local_d_ff,
    })
}

pub fn load_inkling2_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Inkling2Weights> {
    load_inkling2_weights_dist(dev, gguf, cfg, opts, None, bytes)
}

pub fn load_inkling2_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Inkling2Weights> {
    let ink = &cfg.frontier.inkling2;
    let is_tp = dist.is_some_and(|d| d.is_tp());
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let ws = dist.map_or(1, |d| d.world_size());
    if is_pp
        && (cfg.arch == ModelArch::Inkling2Loop
            || (ink.n_passes > 1 && ink.core_end > ink.core_start))
    {
        return Err(ModelError::Unsupported(
            "Pipeline Parallel is not supported for Inkling2Loop recurrent passes; use Tensor Parallel".to_owned(),
        ));
    }
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);

    let tok_norm = if !is_pp || rank == 0 {
        Some(load_vec(dev, gguf, token_norm_name(gguf), bytes)?)
    } else {
        None
    };
    let output_res_query = if !is_pp || rank + 1 == ws {
        load_opt_vec(dev, gguf, "output_res_query.weight", bytes)?
    } else {
        None
    };

    let load_conv_vec = |name: &str, bytes_out: &mut u64| -> Result<GpuBuffer> {
        if !is_tp {
            return load_vec(dev, gguf, name, bytes_out);
        }
        let v = read_f32_vector(gguf, name)?;
        if !v.len().is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "tensor {name} len {} not divisible by TP={ws}",
                v.len()
            )));
        }
        let slice_len = v.len() / ws;
        let buf = dev.create_f32(&v[rank * slice_len..(rank + 1) * slice_len]);
        *bytes_out += buf.byte_len() as u64;
        Ok(buf)
    };
    let sharded = |name: &str, axis: Option<u8>, bytes_out: &mut u64| -> Result<WeightMatrix> {
        crate::arch::minimax_m3::load_gguf_matrix_sharded(
            dev,
            gguf,
            name,
            if is_tp { axis } else { None },
            rank,
            ws,
            opts,
            bytes_out,
        )
    };
    let sharded_opt =
        |name: &str, axis: Option<u8>, bytes_out: &mut u64| -> Result<Option<WeightMatrix>> {
            if gguf.tensors.contains_key(name) {
                Ok(Some(crate::arch::minimax_m3::load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    name,
                    if is_tp { axis } else { None },
                    rank,
                    ws,
                    opts,
                    bytes_out,
                )?))
            } else {
                Ok(None)
            }
        };

    let mut layers = Vec::with_capacity(layer_range.len());
    for l in layer_range {
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let gu_scale = load_opt_host_vec(gguf, &format!("blk.{l}.ffn_gate_up_exps.scale"))?;
        let dn_scale = load_opt_host_vec(gguf, &format!("blk.{l}.ffn_down_exps.scale"))?;
        let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
        let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
        let up_3d = format!("blk.{l}.ffn_up_exps.weight");
        let down_3d = format!("blk.{l}.ffn_down_exps.weight");
        let use_q8_packed_moe = cfg.n_experts > 0
            && l >= cfg.frontier.n_layer_dense_lead
            && cfg.hidden_size.is_multiple_of(32)
            && cfg.expert_intermediate_size.is_multiple_of(32)
            && gguf.tensors.contains_key(&down_3d)
            && (gguf.tensors.contains_key(&gate_up_3d)
                || (gguf.tensors.contains_key(&gate_3d) && gguf.tensors.contains_key(&up_3d)))
            && gguf
                .tensor_info(&down_3d)
                .ok()
                .and_then(|i| i.ggml_type.to_dtype().ok())
                == Some(DType::Q8_0)
            && gguf
                .tensor_info(&gate_up_3d)
                .or_else(|_| gguf.tensor_info(&gate_3d))
                .ok()
                .and_then(|i| i.ggml_type.to_dtype().ok())
                == Some(DType::Q8_0);
        let ffn = if is_tp || gu_scale.is_some() || dn_scale.is_some() || use_q8_packed_moe {
            load_inkling2_sharded_moe(
                dev,
                gguf,
                l,
                cfg,
                opts,
                if is_tp { rank } else { 0 },
                if is_tp { ws } else { 1 },
                gu_scale.as_deref(),
                dn_scale.as_deref(),
                bytes,
            )?
        } else {
            Inkling2FfnWeights::Frontier(load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?)
        };
        layers.push(Inkling2LayerWeights {
            global_layer_idx: l,
            is_swa,
            wq: sharded(&format!("blk.{l}.attn_q.weight"), Some(0), bytes)?,
            wk: sharded(&format!("blk.{l}.attn_k.weight"), Some(0), bytes)?,
            wv: sharded(&format!("blk.{l}.attn_v.weight"), Some(0), bytes)?,
            wo: sharded(&format!("blk.{l}.attn_output.weight"), Some(1), bytes)?,
            wqkv_gate: sharded(&format!("blk.{l}.attn_gate.weight"), Some(0), bytes)?,
            attn_q_clip: load_opt_vec(dev, gguf, &format!("blk.{l}.attn_q_clip.weight"), bytes)?,
            attn_sink_proj: sharded(&format!("blk.{l}.attn_sink_proj.weight"), Some(0), bytes)?,
            attn_rel: sharded(&format!("blk.{l}.attn_rel.weight"), Some(0), bytes)?,
            attn_rel_bias: load_vec(dev, gguf, &format!("blk.{l}.attn_rel_bias.weight"), bytes)?,
            attn_rel_clip: load_opt_vec(
                dev,
                gguf,
                &format!("blk.{l}.attn_rel_clip.weight"),
                bytes,
            )?,
            attn_k_conv: load_conv_vec(&format!("blk.{l}.attn_k_conv.weight"), bytes)?,
            attn_v_conv: load_conv_vec(&format!("blk.{l}.attn_v_conv.weight"), bytes)?,
            attn_post_conv: load_vec(dev, gguf, &format!("blk.{l}.attn_post_conv.weight"), bytes)?,
            ffn_post_conv: load_vec(dev, gguf, &format!("blk.{l}.ffn_post_conv.weight"), bytes)?,
            attn_norm: if is_swa {
                Some(load_vec(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            },
            attn_q_inp_norm: if !is_swa {
                Some(load_vec(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_q_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            },
            attn_k_inp_norm: if !is_swa {
                Some(load_vec(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_k_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            },
            attn_v_inp_norm: if !is_swa {
                Some(load_vec(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_v_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            },
            attn_k_conv_proj: if !is_swa {
                sharded_opt(&format!("blk.{l}.attn_k_conv_proj.weight"), Some(0), bytes)?
            } else {
                None
            },
            attn_v_conv_proj: if !is_swa {
                sharded_opt(&format!("blk.{l}.attn_v_conv_proj.weight"), Some(0), bytes)?
            } else {
                None
            },
            attn_res_query: load_opt_vec(
                dev,
                gguf,
                &format!("blk.{l}.attn_res_query.weight"),
                bytes,
            )?,
            ffn_res_query: load_vec(dev, gguf, &format!("blk.{l}.ffn_res_query.weight"), bytes)?,
            ffn_norm: load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?,
            ffn,
        });
    }

    let mut loop_ctrls = Vec::new();
    if ink.n_passes > 1 && ink.core_end > ink.core_start {
        let names = ["q", "k", "v", "ffn"];
        for il in ink.core_start..ink.core_end {
            let msg_query = load_vec(dev, gguf, &format!("blk.{il}.loop_msg_query.weight"), bytes)?;
            let mut down = Vec::with_capacity(4);
            let mut gain = Vec::with_capacity(4);
            let mut forget = Vec::with_capacity(4);
            for nm in names {
                down.push(load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{il}.loop_{nm}_ctrl_down.weight"),
                    opts,
                    bytes,
                )?);
                gain.push(load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{il}.loop_{nm}_ctrl_gain.weight"),
                    opts,
                    bytes,
                )?);
                forget.push(load_matrix(
                    dev,
                    gguf,
                    &format!("blk.{il}.loop_{nm}_ctrl_forget.weight"),
                    opts,
                    bytes,
                )?);
            }
            loop_ctrls.push(Inkling2LoopCtrl {
                msg_query,
                ctrl_down: down.try_into().ok().unwrap(),
                ctrl_gain: gain.try_into().ok().unwrap(),
                ctrl_forget: forget.try_into().ok().unwrap(),
            });
        }
    }

    Ok(Inkling2Weights {
        tok_norm,
        layers,
        loop_ctrls,
        output_res_query,
    })
}

pub fn load_inkling2_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Inkling2Weights> {
    let ink = &cfg.frontier.inkling2;
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let ws = dist.map_or(1, |d| d.world_size());
    if is_pp
        && (cfg.arch == ModelArch::Inkling2Loop
            || (ink.n_passes > 1 && ink.core_end > ink.core_start))
    {
        return Err(ModelError::Unsupported(
            "Pipeline Parallel is not supported for Inkling2Loop recurrent passes; use Tensor Parallel".to_owned(),
        ));
    }
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);

    let tok_norm = if !is_pp || rank == 0 {
        let tn = load_shard_opt_vec(dev, shard, "token_embd_norm.weight", bytes)?
            .or(load_shard_opt_vec(dev, shard, "tok_norm.weight", bytes)?);
        if tn.is_none() {
            return Err(ModelError::Unsupported(
                "dubu file missing token_embd_norm.weight / tok_norm.weight".to_owned(),
            ));
        }
        tn
    } else {
        None
    };
    let output_res_query = if !is_pp || rank + 1 == ws {
        load_shard_opt_vec(dev, shard, "output_res_query.weight", bytes)?
    } else {
        None
    };

    let mut ordered_layers: Vec<(u64, usize, usize)> = layer_range
        .enumerate()
        .map(|(slot_idx, l)| {
            let off = [
                format!("blk.{l}.ffn_down_exps.weight"),
                format!("blk.{l}.ffn_gate_exps.weight"),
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

    let mut slots: Vec<Option<Inkling2LayerWeights>> =
        (0..ordered_layers.len()).map(|_| None).collect();

    dev.with_persistent_allocations(|| -> Result<()> {
        for (_, slot_idx, l) in ordered_layers {
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let wq = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_q.weight"), bytes)?;
            let wk = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?;
            let wv = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?;
            let wo = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?;
            let wqkv_gate =
                load_shard_matrix(dev, shard, &format!("blk.{l}.attn_gate.weight"), bytes)?;
            let attn_q_clip =
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.attn_q_clip.weight"), bytes)?;
            let attn_sink_proj =
                load_shard_matrix(dev, shard, &format!("blk.{l}.attn_sink_proj.weight"), bytes)?;
            let attn_rel =
                load_shard_matrix(dev, shard, &format!("blk.{l}.attn_rel.weight"), bytes)?;
            let attn_rel_bias =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_rel_bias.weight"), bytes)?;
            let attn_rel_clip =
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.attn_rel_clip.weight"), bytes)?;
            let attn_k_conv =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_k_conv.weight"), bytes)?;
            let attn_v_conv =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_v_conv.weight"), bytes)?;
            let attn_post_conv =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_post_conv.weight"), bytes)?;
            let ffn_post_conv =
                load_shard_vec(dev, shard, &format!("blk.{l}.ffn_post_conv.weight"), bytes)?;
            let attn_norm = if is_swa {
                Some(load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            };
            let attn_q_inp_norm = if !is_swa {
                Some(load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            };
            let attn_k_inp_norm = if !is_swa {
                Some(load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            };
            let attn_v_inp_norm = if !is_swa {
                Some(load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v_inp_norm.weight"),
                    bytes,
                )?)
            } else {
                None
            };
            let attn_k_conv_proj = if !is_swa {
                load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k_conv_proj.weight"),
                    bytes,
                )?
            } else {
                None
            };
            let attn_v_conv_proj = if !is_swa {
                load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v_conv_proj.weight"),
                    bytes,
                )?
            } else {
                None
            };
            let attn_res_query =
                load_shard_opt_vec(dev, shard, &format!("blk.{l}.attn_res_query.weight"), bytes)?;
            let ffn_res_query =
                load_shard_vec(dev, shard, &format!("blk.{l}.ffn_res_query.weight"), bytes)?;
            let ffn_norm = load_shard_vec(dev, shard, &format!("blk.{l}.ffn_norm.weight"), bytes)?;

            let router =
                load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
            let bias = load_shard_opt_vec(dev, shard, &format!("blk.{l}.exp_probs_b.bias"), bytes)?
                .or(load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_exp_probs_b.weight"),
                    bytes,
                )?)
                .or(load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_exp_probs_b"),
                    bytes,
                )?);
            let gate =
                load_shard_packed_moe(dev, shard, &format!("blk.{l}.ffn_gate_exps.weight"), bytes)?;
            let up =
                load_shard_packed_moe(dev, shard, &format!("blk.{l}.ffn_up_exps.weight"), bytes)?;
            let down =
                load_shard_packed_moe(dev, shard, &format!("blk.{l}.ffn_down_exps.weight"), bytes)?;
            let d_ff = gate.rows_per_expert();

            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_gate.weight",
                "attn_gate_exps.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                shard.advise_dontneed_tensor(&format!("blk.{l}.{suffix}"));
            }

            slots[slot_idx] = Some(Inkling2LayerWeights {
                global_layer_idx: l,
                is_swa,
                wq,
                wk,
                wv,
                wo,
                wqkv_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_post_conv,
                ffn_post_conv,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                ffn: Inkling2FfnWeights::PackedMoe {
                    router,
                    bias,
                    gate,
                    up,
                    down,
                    d_ff,
                },
            });
        }
        Ok(())
    })?;

    let mut loop_ctrls = Vec::new();
    if ink.n_passes > 1 && ink.core_end > ink.core_start {
        let names = ["q", "k", "v", "ffn"];
        for il in ink.core_start..ink.core_end {
            let msg_query = load_shard_vec(
                dev,
                shard,
                &format!("blk.{il}.loop_msg_query.weight"),
                bytes,
            )?;
            let mut down = Vec::with_capacity(4);
            let mut gain = Vec::with_capacity(4);
            let mut forget = Vec::with_capacity(4);
            for nm in names {
                down.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{il}.loop_{nm}_ctrl_down.weight"),
                    bytes,
                )?);
                gain.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{il}.loop_{nm}_ctrl_gain.weight"),
                    bytes,
                )?);
                forget.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{il}.loop_{nm}_ctrl_forget.weight"),
                    bytes,
                )?);
            }
            loop_ctrls.push(Inkling2LoopCtrl {
                msg_query,
                ctrl_down: down.try_into().ok().unwrap(),
                ctrl_gain: gain.try_into().ok().unwrap(),
                ctrl_forget: forget.try_into().ok().unwrap(),
            });
        }
    }

    Ok(Inkling2Weights {
        tok_norm,
        layers: slots.into_iter().map(Option::unwrap).collect(),
        loop_ctrls,
        output_res_query,
    })
}
