use dubu_core::{DType, DubuShardFile, dequantize_row};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, hyperconn, moe, norm, rope, shortconv,
    uma_quant_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, PackedMoeProj, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_l2_clip, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul,
    cpu_rms_norm, cpu_rms_norm_no_weight, cpu_sigmoid, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights, load_matrix,
    load_opt_host_vec, load_opt_vec, load_vec, upload_q8_0_soa_moe,
};
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};

#[allow(clippy::large_enum_variant)]
pub enum Inkling2FfnWeights {
    Frontier(FrontierFfnWeights),
    PackedMoe {
        router: WeightMatrix,
        bias: Option<GpuBuffer>,
        gate: PackedMoeProj,
        up: PackedMoeProj,
        down: PackedMoeProj,
        d_ff: usize,
    },
}

impl Inkling2FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::Frontier(f) => f.gpu_bytes(n_experts_used),
            Self::PackedMoe {
                router,
                bias,
                gate,
                up,
                down,
                ..
            } => {
                router.gpu_bytes()
                    + bias.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + gate.active_gpu_bytes(n_experts_used)
                    + up.active_gpu_bytes(n_experts_used)
                    + down.active_gpu_bytes(n_experts_used)
            }
        }
    }
}

pub struct Inkling2LoopCtrl {
    pub msg_query: GpuBuffer, // [4, hidden_size]
    pub ctrl_down: [WeightMatrix; 4],
    pub ctrl_gain: [WeightMatrix; 4],
    pub ctrl_forget: [WeightMatrix; 4],
}

impl Inkling2LoopCtrl {
    pub fn gpu_bytes(&self) -> u64 {
        let mut total = self.msg_query.byte_len() as u64;
        for k in 0..4 {
            total += self.ctrl_down[k].gpu_bytes()
                + self.ctrl_gain[k].gpu_bytes()
                + self.ctrl_forget[k].gpu_bytes();
        }
        total
    }
}

pub struct Inkling2LayerWeights {
    pub global_layer_idx: usize,
    pub is_swa: bool,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub wqkv_gate: WeightMatrix,
    pub attn_q_clip: Option<GpuBuffer>,
    pub attn_sink_proj: WeightMatrix,
    pub attn_rel: WeightMatrix,
    pub attn_rel_bias: GpuBuffer,
    pub attn_rel_clip: Option<GpuBuffer>,
    pub attn_k_conv: GpuBuffer,
    pub attn_v_conv: GpuBuffer,
    pub attn_post_conv: GpuBuffer,
    pub ffn_post_conv: GpuBuffer,
    pub attn_norm: Option<GpuBuffer>,
    pub attn_q_inp_norm: Option<GpuBuffer>,
    pub attn_k_inp_norm: Option<GpuBuffer>,
    pub attn_v_inp_norm: Option<GpuBuffer>,
    pub attn_k_conv_proj: Option<WeightMatrix>,
    pub attn_v_conv_proj: Option<WeightMatrix>,
    pub attn_res_query: Option<GpuBuffer>, // [1 or 3, hidden]
    pub ffn_res_query: GpuBuffer,          // [hidden]
    pub ffn_norm: GpuBuffer,
    pub ffn: Inkling2FfnWeights,
}

impl Inkling2LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.wq.gpu_bytes()
            + self.wk.gpu_bytes()
            + self.wv.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.attn_sink_proj.gpu_bytes()
            + self.attn_rel.gpu_bytes()
            + self.ffn.gpu_bytes(n_experts_used);
        if let Some(m) = &self.attn_k_conv_proj {
            total += m.gpu_bytes();
        }
        if let Some(m) = &self.attn_v_conv_proj {
            total += m.gpu_bytes();
        }
        total
    }
}

pub struct Inkling2Weights {
    pub tok_norm: Option<GpuBuffer>,
    pub layers: Vec<Inkling2LayerWeights>,
    pub loop_ctrls: Vec<Inkling2LoopCtrl>,
    pub output_res_query: Option<GpuBuffer>,
}

impl Inkling2Weights {
    pub fn gpu_bytes(
        &self,
        n_experts_used: usize,
        n_passes: usize,
        core_start: usize,
        core_end: usize,
    ) -> u64 {
        let is_loop = n_passes > 1 && core_end > core_start && core_end <= self.layers.len();
        let mut total = self.tok_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64;
        for (l_idx, l) in self.layers.iter().enumerate() {
            let passes = if is_loop && l_idx >= core_start && l_idx < core_end {
                n_passes as u64
            } else {
                1
            };
            total += l.gpu_bytes(n_experts_used) * passes;
        }
        if is_loop {
            let ctrl_passes = (n_passes - 1) as u64;
            for c in &self.loop_ctrls {
                total += c.gpu_bytes() * ctrl_passes;
            }
        }
        total
    }
}

fn token_norm_name(gguf: &GgufFile) -> &'static str {
    if gguf.tensors.contains_key("token_embd_norm.weight") {
        "token_embd_norm.weight"
    } else {
        "tok_norm.weight"
    }
}

fn quantize_f32_rows_to_q8_0(src: &[f32], cols: usize) -> Vec<u8> {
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

fn load_inkling2_sharded_moe(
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
            super::make_moe_proj_budgeted(
                dev,
                super::HostMoeLayout::F32,
                n_exp,
                local_d_ff,
                h,
                local_d_ff,
                vec![std::borrow::Cow::Owned(
                    bytemuck::cast_slice(&gate_f32).to_vec(),
                )],
                bytes,
            ),
            super::make_moe_proj_budgeted(
                dev,
                super::HostMoeLayout::F32,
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
        super::make_moe_proj_budgeted(
            dev,
            super::HostMoeLayout::F32,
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
                "dubu-shard missing token_embd_norm.weight / tok_norm.weight".to_owned(),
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

/// Completed blocks are immutable until the next residual boundary. Keep the
/// query order [newest .. oldest, current] without reassembling every layer.
#[derive(Default)]
struct DepthBank {
    blocks: Vec<GpuBuffer>,
    flat: Option<GpuBuffer>,
    flat_len: usize,
    flat_stride: usize,
}

impl DepthBank {
    fn from_blocks(blocks: Vec<GpuBuffer>) -> Self {
        Self {
            blocks,
            flat: None,
            flat_len: 0,
            flat_stride: 0,
        }
    }

    fn push(&mut self, dev: &UmaDevice, block: GpuBuffer, stride: usize) {
        if let Some(flat) = &self.flat
            && self.flat_stride == stride
            && self.flat_len == self.blocks.len()
            && (self.flat_len + 1) * stride <= flat.len
        {
            copy_slice(dev, &block, flat, 0, self.flat_len * stride, stride);
            self.flat_len += 1;
        }
        self.blocks.push(block);
    }

    fn push_into_slot(
        &mut self,
        dev: &UmaDevice,
        block: &GpuBuffer,
        stride: usize,
        pool: &mut Vec<GpuBuffer>,
    ) {
        let idx = self.blocks.len();
        while pool.len() <= idx {
            pool.push(dev.empty_f32(stride));
        }
        if pool[idx].len < stride {
            pool[idx] = dev.empty_f32(stride);
        }
        copy_slice(dev, block, &pool[idx], 0, 0, stride);
        self.push(dev, pool[idx].clone(), stride);
    }

    fn truncate(&mut self, new_len: usize) {
        self.blocks.truncate(new_len);
        self.flat_len = self.flat_len.min(new_len);
    }

    fn prepare(&mut self, dev: &UmaDevice, cur: &GpuBuffer, stride: usize) -> GpuBuffer {
        if self.blocks.is_empty() {
            return cur.clone();
        }
        let need_realloc = match &self.flat {
            Some(buf) => self.flat_stride != stride || (self.blocks.len() + 1) * stride > buf.len,
            None => true,
        };
        if need_realloc {
            let cap_blocks = (self.blocks.len() + 1).max(32);
            let buf = dev.empty_f32(cap_blocks * stride);
            for (idx, block) in self.blocks.iter().enumerate() {
                copy_slice(dev, block, &buf, 0, idx * stride, stride);
            }
            self.flat = Some(buf);
            self.flat_len = self.blocks.len();
            self.flat_stride = stride;
        } else if let Some(flat) = &self.flat
            && self.flat_len < self.blocks.len()
        {
            for (idx, block) in self.blocks.iter().enumerate().skip(self.flat_len) {
                copy_slice(dev, block, flat, 0, idx * stride, stride);
            }
            self.flat_len = self.blocks.len();
        }
        let flat = self.flat.as_ref().expect("allocated above");
        copy_slice(dev, cur, flat, 0, self.blocks.len() * stride, stride);
        flat.clone()
    }

    fn mix_into(
        &mut self,
        dev: &UmaDevice,
        cur: &GpuBuffer,
        query: &GpuBuffer,
        n_queries: usize,
        batch: usize,
        h: usize,
        eps: f32,
        out: &GpuBuffer,
    ) {
        let flat = self.prepare(dev, cur, batch * h);
        hyperconn::depth_mix(
            dev,
            &flat,
            query,
            out,
            self.blocks.len() + 1,
            n_queries,
            batch,
            h,
            eps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_loop_control_into(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    ctrl_down: &WeightMatrix,
    ctrl_gain: &WeightMatrix,
    ctrl_forget: &WeightMatrix,
    out: &GpuBuffer,
    out_off: usize,
    batch: usize,
    h: usize,
    eps: f32,
    lc_gcat: &GpuBuffer,
    lc_gate: &GpuBuffer,
    lc_gain: &GpuBuffer,
    lc_forget: &GpuBuffer,
    scratch: &ExecutionScratch,
) {
    let cols_rank = ctrl_down.rows();
    let has_q8_buf = scratch.x_q8_qs.len.is_multiple_of(4);
    let dp4a_b1 = batch == 1
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.profile.plane_dim == 32
        && has_q8_buf
        && (2 * h).is_multiple_of(32)
        && (2 * h) / 32 <= scratch.x_q8_scales.len
        && ctrl_down.can_gemv_q8_0_b1();

    if dp4a_b1 {
        hyperconn::fused_dual_rms_norm_interleave_q8_1_offset(
            dev,
            cur,
            cur_off,
            msg,
            msg_off,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            h,
            eps,
        );
        if !ctrl_down.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, lc_gate)
        {
            hyperconn::fused_dual_rms_norm_interleave_offset(
                dev, cur, cur_off, msg, msg_off, lc_gcat, 1, h, eps,
            );
            ctrl_down.linear(dev, lc_gcat, lc_gate, &scratch.partial_scratch, 1);
        }
        if let (
            WeightMatrix::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                rows: g_rows,
                cols: g_cols,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
            },
            WeightMatrix::Q8_0SoA {
                qs: f_qs,
                scales: f_sc,
                rows: f_rows,
                cols: f_cols,
                qs_row_stride_u32: f_qrs,
                scales_per_row_u32: f_spr,
            },
        ) = (ctrl_gain, ctrl_forget)
            && *g_rows == h
            && *f_rows == h
            && *g_cols == cols_rank
            && *f_cols == cols_rank
            && cols_rank <= 1024
            && cols_rank.is_multiple_of(32)
            && *g_qrs == *f_qrs
            && *g_spr == *f_spr
            && g_qs.len.is_multiple_of(4)
            && f_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q8_0_loop_blend_b1(
                dev, g_qs, g_sc, f_qs, f_sc, lc_gate, cur, cur_off, msg, msg_off, out, out_off, h,
                cols_rank, *g_qrs, *g_spr,
            );
            return;
        }
    } else {
        hyperconn::fused_dual_rms_norm_interleave_offset(
            dev, cur, cur_off, msg, msg_off, lc_gcat, batch, h, eps,
        );
        if has_q8_buf && (batch * 2 * h).div_ceil(32) <= scratch.x_q8_scales.len {
            ctrl_down.linear_with_q8_1(
                dev,
                lc_gcat,
                lc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else {
            ctrl_down.linear(dev, lc_gcat, lc_gate, &scratch.partial_scratch, batch);
        }
    }

    if ctrl_gain.expects_fwht_input() && ctrl_forget.expects_fwht_input() {
        let needed = batch * cols_rank;
        let rot = if scratch.partial_scratch.len >= needed {
            uma_quant_kernels::fwht_rows_block32(dev, lc_gate, &scratch.partial_scratch, needed);
            None
        } else {
            let b = dev.empty_f32(needed);
            uma_quant_kernels::fwht_rows_block32(dev, lc_gate, &b, needed);
            Some(b)
        };
        let rot_ref = rot.as_ref().unwrap_or(&scratch.partial_scratch);
        ctrl_gain.linear_pre_fwht(dev, rot_ref, lc_gain, &scratch.partial_scratch, batch);
        ctrl_forget.linear_pre_fwht(dev, rot_ref, lc_forget, &scratch.partial_scratch, batch);
    } else if has_q8_buf && (batch * cols_rank).div_ceil(32) <= scratch.x_q8_scales.len {
        ctrl_gain.linear_with_q8_1(
            dev,
            lc_gate,
            lc_gain,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            batch,
        );
        if batch == 1 && crate::scratch::use_dp4a_unfused_gemv(dev) && ctrl_gain.can_gemv_q8_0_b1()
        {
            ctrl_forget.linear_with_q8_1_reuse_x(
                dev,
                lc_gate,
                lc_forget,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else {
            ctrl_forget.linear_with_q8_1(
                dev,
                lc_gate,
                lc_forget,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        }
    } else {
        ctrl_gain.linear(dev, lc_gate, lc_gain, &scratch.partial_scratch, batch);
        ctrl_forget.linear(dev, lc_gate, lc_forget, &scratch.partial_scratch, batch);
    }
    hyperconn::loop_gate_blend_offset(
        dev,
        cur,
        cur_off,
        msg,
        msg_off,
        lc_forget,
        lc_gain,
        out,
        out_off,
        batch * h,
    );
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_inkling2_packed_moe(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    router: &WeightMatrix,
    bias: Option<&GpuBuffer>,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    d_ff_local: usize,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    prequantized_q8: bool,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let h = cfg.hidden_size;
    let k = cfg.n_experts_used;
    let ink = &cfg.frontier.inkling2;
    let renorm = cfg.frontier.expert_weights_norm && k > 1;
    let scale = cfg.frontier.expert_weights_scale;

    if batch == 1
        && cfg.n_experts * h <= 524_288
        && let WeightMatrix::F32 { buf, .. } = router
    {
        moe::moe_router_gemv_topk_sigmoid_bias_b1(
            dev,
            buf,
            ffn_in,
            bias,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            cfg.n_experts,
            h,
            k,
            renorm,
            scale,
        );
    } else {
        router.linear(
            dev,
            ffn_in,
            &scratch.moe_router_logits,
            &scratch.partial_scratch,
            batch,
        );
        moe::moe_topk_sigmoid_bias(
            dev,
            &scratch.moe_router_logits,
            bias,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            batch,
            cfg.n_experts,
            k,
            renorm,
            scale,
        );
    }

    let top_idx_gpu = scratch.q4_moe_top_idx.clone();
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        crate::arch::materialize_active_moe_trio(dev, gate, up, down, &top_idx_gpu, batch * k)?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if same_idx
        && let (
            PackedMoeProj::F32 { buf: g_f32, .. },
            PackedMoeProj::F32 { buf: u_f32, .. },
            PackedMoeProj::F32 { buf: d_f32, .. },
        ) = (gate, up, down)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            g_f32,
            u_f32,
            d_f32,
            ffn_in,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            h,
            d_ff_local,
            k,
            ink.situ_beta,
            ink.situ_linear_beta,
            2,
        );
        return Ok(());
    }
    if batch == 1
        && super::packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && h.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            h,
        );
        if super::try_moe_forward_v3_b1_blocksum(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            None,
            None,
            out_buf,
            scratch,
            h,
            d_ff_local,
            k,
            ink.situ_beta,
            ink.situ_linear_beta,
            2,
        ) {
            return Ok(());
        }
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * h);
    }
    let down_needs_fwht = down.expects_fwht_input();
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * h);
    }
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let mut stage1_built_tiles = false;

    match (gate, up) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_uprog24_act(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
                false,
            );
        }
        (
            PackedMoeProj::U3Tmac64 {
                bitplanes: g_bp,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Tmac64 {
                bitplanes: u_bp,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_u3_tmac_64_act(
                dev,
                g_bp,
                g_sc,
                u_bp,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
            );
            stage1_built_tiles = tiles_opt.is_some()
                && moe::moe_wmma_tile16_eligible(
                    dev,
                    batch,
                    h,
                    d_ff_local,
                    k,
                    scratch.mm_normed_fwht.len,
                );
        }
        (
            PackedMoeProj::U2Tmac {
                bitplanes: g_bp,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2Tmac {
                bitplanes: u_bp,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_u2_tmac_act_ex(
                dev,
                g_bp,
                g_sc,
                u_bp,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
            );
            stage1_built_tiles = tiles_opt.is_some()
                && moe::moe_wmma_tile16_eligible(
                    dev,
                    batch,
                    h,
                    d_ff_local,
                    k,
                    scratch.mm_normed_fwht.len,
                );
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                qs_row_stride_u32: u_qrs,
                scales_per_row_u32: u_spr,
                ..
            },
        ) => {
            if let PackedMoeProj::Q8_0SoA {
                qs: d_qs,
                scales: d_sc,
                qs_row_stride_u32: d_qrs,
                scales_per_row_u32: d_spr,
                ..
            } = down
                && dev.supports_f16
                && h.is_multiple_of(32)
                && d_ff_local.is_multiple_of(32)
                && *g_qrs == *u_qrs
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && d_qs.len.is_multiple_of(4)
                && g_qrs.is_multiple_of(4)
                && d_qrs.is_multiple_of(4)
                && (batch * h).div_ceil(32) <= scratch.x_q8_scales.len
                && scratch.x_q8_qs.len.is_multiple_of(4)
            {
                if !prequantized_q8 {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        ffn_in,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        h,
                    );
                }
                if batch <= 16 {
                    let act_sc_len = batch * k * (d_ff_local / 32);
                    let act_qs_len = (act_sc_len * 8).next_multiple_of(4);
                    if scratch.q4_moe_act_sc.len >= act_sc_len
                        && scratch.q4_moe_act_qs.len >= act_qs_len
                    {
                        moe::moe_forward_q8_0_direct_act(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            None,
                            out_buf,
                            batch,
                            h,
                            d_ff_local,
                            k,
                            *g_qrs,
                            *g_spr,
                            *d_qrs,
                            *d_spr,
                            2,
                            ink.situ_beta,
                            ink.situ_linear_beta,
                        );
                        return Ok(());
                    }
                } else {
                    scratch.ensure_q8_moe_grouped(dev, batch, cfg.n_experts, k, d_ff_local, h);
                    moe::moe_forward_q8_0_grouped_act(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        d_qs,
                        d_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_expert_offsets,
                        &scratch.q4_moe_sorted_tok,
                        &scratch.q4_moe_sorted_w,
                        &scratch.q4_moe_slot_to_sorted,
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.q4_moe_grouped_out,
                        None,
                        out_buf,
                        batch,
                        cfg.n_experts,
                        h,
                        d_ff_local,
                        k,
                        *g_qrs,
                        *g_spr,
                        *d_qrs,
                        *d_spr,
                        2,
                        ink.situ_beta,
                        ink.situ_linear_beta,
                    );
                    return Ok(());
                }
            }
            moe::moe_stage1_q8_0_soa_f32_situ(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                h,
                d_ff_local,
                k,
                *g_qrs,
                *g_spr,
                ink.situ_beta,
                ink.situ_linear_beta,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_u3_sliced_act(
                dev,
                g_b2,
                g_b1,
                g_sc,
                u_b2,
                u_b1,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
            );
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_u2_i8_act(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
            );
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Inkling2 PackedMoeProj gate/up combination".to_owned(),
            ));
        }
    }

    let slot_opt = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
                false,
            );
        }
        PackedMoeProj::U3Tmac64 {
            bitplanes: d_bp,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_tmac_64_ex(
                dev,
                d_bp,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                stage1_built_tiles,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2Tmac {
            bitplanes: d_bp,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_tmac_ex(
                dev,
                d_bp,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                stage1_built_tiles,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                d_qs,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_sliced(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_i8(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::F32 { .. }
        | PackedMoeProj::GgmlRaw { .. }
        | PackedMoeProj::HostSpilled(_) => {
            return Err(ModelError::Unsupported(
                "unsupported Inkling2 PackedMoeProj down format".to_owned(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_inkling2_visit(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    layer: &Inkling2LayerWeights,
    visit_idx: usize,
    phys_idx: usize,
    cur_gpu: GpuBuffer,
    blocks: &mut DepthBank,
    bank_slots: &mut Vec<GpuBuffer>,
    messages_opt: Option<&GpuBuffer>,
    loop_ctrl_opt: Option<&Inkling2LoopCtrl>,
    tau_gpu: &GpuBuffer,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<GpuBuffer> {
    let h = cfg.hidden_size;
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());
    let is_tp = dist.is_some_and(|d| d.is_tp());
    let tp_ws = if is_tp { dist.unwrap().world_size() } else { 1 };
    let nh = cfg.n_heads / tp_ws;
    let nkv = cfg.n_kv_heads / tp_ws;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    let k_conv = ink.shortconv_kernel.max(2);
    let hist = k_conv - 1;
    let kv_dim = nkv * hd;
    let conv_slot_base = visit_idx * 4;
    let ctrl_rank = loop_ctrl_opt.map_or(1, |lc| lc.ctrl_down[0].rows());

    let (
        depth_mix_out,
        ctrl_out,
        normed_inputs,
        k_raw,
        v_raw,
        k_dyn_buf,
        v_dyn_buf,
        k_conv_out,
        v_conv_out,
        q_clipped,
        k_clipped,
        v_normed,
        r_raw,
        r_clipped,
        sink_logits,
        attn_gate,
        attn_post_out,
        ffn_mixed,
        moe_raw,
        ffn_conv_out,
        lc_gcat,
        lc_gate,
        lc_gain,
        lc_forget,
    ) = {
        let s =
            scratch.ensure_inkling2_visit(dev, batch, h, nh, nkv, hd, ink.n_rel, k_conv, ctrl_rank);
        let ffn_out_slot = if visit_idx.is_multiple_of(2) {
            s.visit_out_a.clone()
        } else {
            s.visit_out_b.clone()
        };
        (
            s.depth_mix_out.clone(),
            s.ctrl_out.clone(),
            [
                s.normed[0].clone(),
                s.normed[1].clone(),
                s.normed[2].clone(),
            ],
            s.k_raw.clone(),
            s.v_raw.clone(),
            s.k_dyn.clone(),
            s.v_dyn.clone(),
            s.k_conv_out.clone(),
            s.v_conv_out.clone(),
            s.q_clipped.clone(),
            s.k_clipped.clone(),
            s.v_normed.clone(),
            s.r_raw.clone(),
            s.r_clipped.clone(),
            s.sink_logits.clone(),
            s.attn_gate.clone(),
            s.attn_post_out.clone(),
            s.ffn_mixed.clone(),
            s.moe_raw.clone(),
            ffn_out_slot,
            s.lc_gcat.clone(),
            s.lc_gate.clone(),
            s.lc_gain.clone(),
            s.lc_forget.clone(),
        )
    };

    let mut inp_bufs: [GpuBuffer; 3] = if let Some(res_q) = &layer.attn_res_query {
        let n_q = if layer.is_swa { 1 } else { 3 };
        blocks.mix_into(dev, &cur_gpu, res_q, n_q, batch, h, eps, &depth_mix_out);
        [
            depth_mix_out.clone(),
            depth_mix_out.clone(),
            depth_mix_out.clone(),
        ]
    } else {
        [cur_gpu.clone(), cur_gpu.clone(), cur_gpu.clone()]
    };
    let mut inp_offs: [usize; 3] = if layer.attn_res_query.is_some() && !layer.is_swa {
        [0, batch * h, 2 * batch * h]
    } else {
        [0, 0, 0]
    };

    if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt) {
        for j in 0..3 {
            let out_off = j * batch * h;
            gpu_loop_control_into(
                dev,
                &inp_bufs[j],
                inp_offs[j],
                msgs,
                out_off,
                &lc.ctrl_down[j],
                &lc.ctrl_gain[j],
                &lc.ctrl_forget[j],
                &ctrl_out,
                out_off,
                batch,
                h,
                eps,
                &lc_gcat,
                &lc_gate,
                &lc_gain,
                &lc_forget,
                scratch,
            );
            inp_bufs[j] = ctrl_out.clone();
            inp_offs[j] = out_off;
        }
    }

    // Fused RMSNorm (+ Q8_1 quantization on decode b=1 / eligible dp4a GEMV) and Q/K/V/QKV-Gate
    let shared_swa_norm = layer.is_swa && messages_opt.is_none();
    let same_qkv_in = shared_swa_norm;
    let (k_in_idx, v_in_idx) = if same_qkv_in {
        (0usize, 0usize)
    } else {
        (1usize, 2usize)
    };
    let can_rms_q8 = h.is_multiple_of(32)
        && scratch.x_q8_qs.len.is_multiple_of(4)
        && (batch * h) / 32 <= scratch.x_q8_scales.len;
    let can_dp4a_b1 = batch == 1
        && can_rms_q8
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_f16
        && !layer.wq.expects_fwht_input()
        && !layer.wk.expects_fwht_input()
        && !layer.wv.expects_fwht_input()
        && !layer.wqkv_gate.expects_fwht_input();

    let q_norm_w = if layer.is_swa {
        layer.attn_norm.as_ref().unwrap()
    } else {
        layer.attn_q_inp_norm.as_ref().unwrap()
    };

    let mut gate_done = false;
    let (has_k_dyn, has_v_dyn, n0_fwht_q8_ready, n0_rot_buf) = if can_dp4a_b1
        && layer.wq.can_gemv_q8_0_b1()
    {
        norm::rms_norm_to_q8_1_offset(
            dev,
            &inp_bufs[0],
            inp_offs[0],
            q_norm_w,
            Some(&normed_inputs[0]),
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            h,
            eps,
        );
        layer
            .wq
            .linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.q);
        if layer.wqkv_gate.can_gemv_q8_0_b1() {
            layer.wqkv_gate.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &attn_gate,
            );
            gate_done = true;
        }
        if same_qkv_in {
            if !layer.wk.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &k_raw,
            ) {
                layer.wk.linear_with_q8_1_reuse_x(
                    dev,
                    &normed_inputs[0],
                    &k_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                );
            }
            if !layer.wv.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &v_raw,
            ) {
                layer.wv.linear_with_q8_1_reuse_x(
                    dev,
                    &normed_inputs[0],
                    &v_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                );
            }
        } else {
            let k_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_k_inp_norm.as_ref().unwrap()
            };
            let k_need_f32 = layer.attn_k_conv_proj.is_some() || !layer.wk.can_gemv_q8_0_b1();
            if layer.wk.can_gemv_q8_0_b1() {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[1],
                    inp_offs[1],
                    k_nw,
                    if k_need_f32 {
                        Some(&normed_inputs[1])
                    } else {
                        None
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer.wk.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &k_raw,
                );
            } else {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[1],
                    inp_offs[1],
                    k_nw,
                    Some(&normed_inputs[1]),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer
                    .wk
                    .linear(dev, &normed_inputs[1], &k_raw, &scratch.partial_scratch, 1);
            }

            let v_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_v_inp_norm.as_ref().unwrap()
            };
            let v_need_f32 = layer.attn_v_conv_proj.is_some() || !layer.wv.can_gemv_q8_0_b1();
            if layer.wv.can_gemv_q8_0_b1() {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[2],
                    inp_offs[2],
                    v_nw,
                    if v_need_f32 {
                        Some(&normed_inputs[2])
                    } else {
                        None
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer.wv.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &v_raw,
                );
            } else {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[2],
                    inp_offs[2],
                    v_nw,
                    Some(&normed_inputs[2]),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer
                    .wv
                    .linear(dev, &normed_inputs[2], &v_raw, &scratch.partial_scratch, 1);
            }
        }
        let kd = if let Some(kp) = &layer.attn_k_conv_proj {
            kp.linear(
                dev,
                &normed_inputs[k_in_idx],
                &k_dyn_buf,
                &scratch.partial_scratch,
                1,
            );
            true
        } else {
            false
        };
        let vd = if let Some(vp) = &layer.attn_v_conv_proj {
            vp.linear(
                dev,
                &normed_inputs[v_in_idx],
                &v_dyn_buf,
                &scratch.partial_scratch,
                1,
            );
            true
        } else {
            false
        };
        (kd, vd, false, None)
    } else {
        let src0 = if inp_offs[0] == 0 {
            &inp_bufs[0]
        } else {
            copy_slice(dev, &inp_bufs[0], &moe_raw, inp_offs[0], 0, batch * h);
            &moe_raw
        };
        norm::rms_norm(dev, src0, q_norm_w, &normed_inputs[0], batch, h, eps);
        if !same_qkv_in {
            let k_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_k_inp_norm.as_ref().unwrap()
            };
            let v_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_v_inp_norm.as_ref().unwrap()
            };
            let src1 = if inp_offs[1] == 0 {
                &inp_bufs[1]
            } else {
                copy_slice(dev, &inp_bufs[1], &moe_raw, inp_offs[1], 0, batch * h);
                &moe_raw
            };
            norm::rms_norm(dev, src1, k_nw, &normed_inputs[1], batch, h, eps);
            let src2 = if inp_offs[2] == 0 {
                &inp_bufs[2]
            } else {
                copy_slice(dev, &inp_bufs[2], &moe_raw, inp_offs[2], 0, batch * h);
                &moe_raw
            };
            norm::rms_norm(dev, src2, v_nw, &normed_inputs[2], batch, h, eps);
        }

        let n0_fwht_q8_ready = if batch == 1
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales.len >= h / 32
            && scratch.x_q8_sums.len >= h / 32
            && (layer.wq.supports_fwht_q8_1_dp4a(dev)
                || layer.attn_rel.supports_fwht_q8_1_dp4a(dev)
                || layer.attn_sink_proj.supports_fwht_q8_1_dp4a(dev)
                || layer.wqkv_gate.supports_fwht_q8_1_dp4a(dev)
                || (shared_swa_norm
                    && (layer.wk.supports_fwht_q8_1_dp4a(dev)
                        || layer.wv.supports_fwht_q8_1_dp4a(dev))))
        {
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                &normed_inputs[0],
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                h,
            );
            true
        } else {
            false
        };
        let share_n0_fwht = [
            &layer.wq,
            &layer.attn_rel,
            &layer.attn_sink_proj,
            &layer.wqkv_gate,
        ]
        .into_iter()
        .any(|m| m.expects_fwht_input() && !(n0_fwht_q8_ready && m.supports_fwht_q8_1_dp4a(dev)))
            || (shared_swa_norm
                && [&layer.wk, &layer.wv].into_iter().any(|m| {
                    m.expects_fwht_input() && !(n0_fwht_q8_ready && m.supports_fwht_q8_1_dp4a(dev))
                }));
        let n0_rot_buf = if share_n0_fwht {
            let needed = batch * h;
            let b = dev.empty_f32(needed);
            uma_quant_kernels::fwht_rows_block32(dev, &normed_inputs[0], &b, needed);
            Some(b)
        } else {
            None
        };

        // Q, K+ShortConv, V+ShortConv
        if n0_fwht_q8_ready
            && layer.wq.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.q,
            )
        {
        } else if let Some(n0) = &n0_rot_buf
            && layer.wq.expects_fwht_input()
        {
            layer
                .wq
                .linear_pre_fwht(dev, n0, &scratch.q, &scratch.partial_scratch, batch);
        } else {
            layer.wq.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[0],
                &scratch.q,
                &scratch.partial_scratch,
                batch,
            );
        }
        let kd = if let Some(kp) = &layer.attn_k_conv_proj {
            if batch == 1
                && layer.wk.supports_fwht_q8_1_dp4a(dev)
                && kp.supports_fwht_q8_1_dp4a(dev)
            {
                layer.wk.linear_with_q8_1_blocksum(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
                kp.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_dyn_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
            } else if layer.wk.expects_fwht_input() && kp.expects_fwht_input() {
                let needed = batch * h;
                let n1 = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[k_in_idx],
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let b1 = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[k_in_idx],
                        &b1,
                        needed,
                    );
                    Some(b1)
                };
                let n1_ref = n1.as_ref().unwrap_or(&scratch.partial_scratch);
                layer
                    .wk
                    .linear_pre_fwht(dev, n1_ref, &k_raw, &scratch.partial_scratch, batch);
                kp.linear_pre_fwht(dev, n1_ref, &k_dyn_buf, &scratch.partial_scratch, batch);
            } else {
                layer.wk.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &normed_inputs[k_in_idx],
                    &k_raw,
                    &scratch.partial_scratch,
                    batch,
                );
                kp.linear(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_dyn_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            true
        } else if shared_swa_norm
            && n0_fwht_q8_ready
            && layer.wk.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &k_raw,
            )
        {
            false
        } else if shared_swa_norm
            && let Some(n0) = &n0_rot_buf
            && layer.wk.expects_fwht_input()
        {
            layer
                .wk
                .linear_pre_fwht(dev, n0, &k_raw, &scratch.partial_scratch, batch);
            false
        } else if batch == 1 && layer.wk.supports_fwht_q8_1_dp4a(dev) {
            layer.wk.linear_with_q8_1_blocksum(
                dev,
                &normed_inputs[k_in_idx],
                &k_raw,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
            false
        } else {
            layer.wk.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[k_in_idx],
                &k_raw,
                &scratch.partial_scratch,
                batch,
            );
            false
        };
        let vd = if let Some(vp) = &layer.attn_v_conv_proj {
            if batch == 1
                && layer.wv.supports_fwht_q8_1_dp4a(dev)
                && vp.supports_fwht_q8_1_dp4a(dev)
            {
                layer.wv.linear_with_q8_1_blocksum(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
                vp.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_dyn_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
            } else if layer.wv.expects_fwht_input() && vp.expects_fwht_input() {
                let needed = batch * h;
                let n2 = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[v_in_idx],
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let b2 = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[v_in_idx],
                        &b2,
                        needed,
                    );
                    Some(b2)
                };
                let n2_ref = n2.as_ref().unwrap_or(&scratch.partial_scratch);
                layer
                    .wv
                    .linear_pre_fwht(dev, n2_ref, &v_raw, &scratch.partial_scratch, batch);
                vp.linear_pre_fwht(dev, n2_ref, &v_dyn_buf, &scratch.partial_scratch, batch);
            } else {
                layer.wv.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &normed_inputs[v_in_idx],
                    &v_raw,
                    &scratch.partial_scratch,
                    batch,
                );
                vp.linear(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_dyn_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            true
        } else if shared_swa_norm
            && n0_fwht_q8_ready
            && layer.wv.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &v_raw,
            )
        {
            false
        } else if shared_swa_norm
            && let Some(n0) = &n0_rot_buf
            && layer.wv.expects_fwht_input()
        {
            layer
                .wv
                .linear_pre_fwht(dev, n0, &v_raw, &scratch.partial_scratch, batch);
            false
        } else if batch == 1 && layer.wv.supports_fwht_q8_1_dp4a(dev) {
            layer.wv.linear_with_q8_1_blocksum(
                dev,
                &normed_inputs[v_in_idx],
                &v_raw,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
            false
        } else {
            layer.wv.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[v_in_idx],
                &v_raw,
                &scratch.partial_scratch,
                batch,
            );
            false
        };
        (kd, vd, n0_fwht_q8_ready, n0_rot_buf)
    };
    let k_dyn = has_k_dyn.then_some(&k_dyn_buf);
    let v_dyn = has_v_dyn.then_some(&v_dyn_buf);

    let k_state = seq
        .conv_states
        .entry(conv_slot_base)
        .or_insert_with(|| dev.zeros_f32(hist * kv_dim))
        .clone();
    let v_state = seq
        .conv_states
        .entry(conv_slot_base + 1)
        .or_insert_with(|| dev.zeros_f32(hist * kv_dim))
        .clone();
    let k_res_scale = 1.0 / (((if k_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    let v_res_scale = 1.0 / (((if v_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    shortconv::causal_shortconv(
        dev,
        &k_raw,
        &k_state,
        &layer.attn_k_conv,
        k_dyn,
        &k_conv_out,
        batch,
        nkv,
        hd,
        k_conv,
        true,
        k_res_scale,
    );
    shortconv::causal_shortconv(
        dev,
        &v_raw,
        &v_state,
        &layer.attn_v_conv,
        v_dyn,
        &v_conv_out,
        batch,
        nkv,
        hd,
        k_conv,
        true,
        v_res_scale,
    );

    // L2-clip Q, K, R (with fused tau scale for full-attention layers); weightless V-RMSNorm
    let tau_opt = if !layer.is_swa { Some(tau_gpu) } else { None };
    norm::l2_clip_rows_tau(
        dev,
        &scratch.q,
        layer.attn_q_clip.as_ref(),
        tau_opt,
        &q_clipped,
        batch * nh,
        hd,
        nh,
        ink.q_clip,
        eps,
    );
    norm::l2_clip_rows(
        dev,
        &k_conv_out,
        None,
        &k_clipped,
        batch * nkv,
        hd,
        ink.k_clip,
        eps,
    );
    norm::rms_norm_no_weight(dev, &v_conv_out, &v_normed, batch * nkv, hd, eps);

    if n0_fwht_q8_ready
        && layer.attn_rel.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &r_raw,
        )
    {
    } else if let Some(n0) = &n0_rot_buf
        && layer.attn_rel.expects_fwht_input()
    {
        layer
            .attn_rel
            .linear_pre_fwht(dev, n0, &r_raw, &scratch.partial_scratch, batch);
    } else {
        layer.attn_rel.linear(
            dev,
            &normed_inputs[0],
            &r_raw,
            &scratch.partial_scratch,
            batch,
        );
    }
    norm::l2_clip_rows_tau(
        dev,
        &r_raw,
        layer.attn_rel_clip.as_ref(),
        tau_opt,
        &r_clipped,
        batch * nh,
        ink.n_rel,
        nh,
        ink.rel_clip,
        eps,
    );

    rope::kv_write_only(
        dev,
        &k_clipped,
        &v_normed,
        &seq.gpu_table,
        &kv.k_layers[visit_idx],
        &kv.v_layers[visit_idx],
        start_pos,
        batch,
        nkv,
        hd,
        kv.config.block_size,
        kv.layer_row_strides[visit_idx],
        kv.config.dtype.is_q8(),
    );

    if n0_fwht_q8_ready
        && layer.attn_sink_proj.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &sink_logits,
        )
    {
    } else if let Some(n0) = &n0_rot_buf
        && layer.attn_sink_proj.expects_fwht_input()
    {
        layer.attn_sink_proj.linear_pre_fwht(
            dev,
            n0,
            &sink_logits,
            &scratch.partial_scratch,
            batch,
        );
    } else {
        layer.attn_sink_proj.linear(
            dev,
            &normed_inputs[0],
            &sink_logits,
            &scratch.partial_scratch,
            batch,
        );
    }

    let win = if layer.is_swa {
        cfg.frontier.sliding_window
    } else {
        0
    };
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    attention::relpos_flash_attention_with_split(
        dev,
        &q_clipped,
        &r_clipped,
        &layer.attn_rel_bias,
        &sink_logits,
        &seq.gpu_table,
        &kv.k_layers[visit_idx],
        &kv.v_layers[visit_idx],
        &scratch.attn_out,
        Some(&scratch.attn_split_out),
        start_pos,
        batch,
        nh,
        nkv,
        hd,
        ink.n_rel,
        ink.rel_extent,
        kv.config.block_size,
        kv.layer_row_strides[visit_idx],
        win,
        attn_scale,
        kv.config.dtype.is_q8(),
    );

    if !gate_done {
        if n0_fwht_q8_ready
            && layer.wqkv_gate.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &attn_gate,
            )
        {
        } else if let Some(n0) = &n0_rot_buf
            && layer.wqkv_gate.expects_fwht_input()
        {
            layer
                .wqkv_gate
                .linear_pre_fwht(dev, n0, &attn_gate, &scratch.partial_scratch, batch);
        } else {
            layer.wqkv_gate.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[0],
                &attn_gate,
                &scratch.partial_scratch,
                batch,
            );
        }
    }
    if batch == 1
        && layer.wo.can_gemv_q8_0_b1()
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_f16
        && (nh * hd).is_multiple_of(32)
        && (nh * hd) / 32 <= scratch.x_q8_scales.len
        && scratch.x_q8_qs.len.is_multiple_of(4)
    {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &attn_gate,
            None,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            nh * hd,
        );
        if !layer.wo.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x,
        ) {
            activation::sigmoid_mul(
                dev,
                &scratch.attn_out,
                &attn_gate,
                &scratch.attn_out,
                nh * hd,
            );
            layer.wo.linear_with_q8_1(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
            );
        }
    } else {
        activation::sigmoid_mul(
            dev,
            &scratch.attn_out,
            &attn_gate,
            &scratch.attn_out,
            batch * nh * hd,
        );
        if batch == 1 && layer.wo.supports_fwht_q8_1_dp4a(dev) {
            layer.wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
        } else {
            layer.wo.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                batch,
            );
        }
    }
    if let Some(d) = dist
        && d.is_tp()
    {
        let x_buf = scratch.x.clone();
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &x_buf, scratch, batch * h)?;
    }

    let post_state = seq
        .conv_states
        .entry(conv_slot_base + 2)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    let post_scale = 1.0 / ((k_conv + 1) as f32).sqrt();
    shortconv::causal_shortconv(
        dev,
        &scratch.x,
        &post_state,
        &layer.attn_post_conv,
        None,
        &attn_post_out,
        batch,
        1,
        h,
        k_conv,
        true,
        post_scale,
    );

    if phys_idx.is_multiple_of(ink.attn_res_block_size.max(1)) {
        blocks.push_into_slot(dev, &cur_gpu, batch * h, bank_slots);
    } else {
        add_inplace(dev, &attn_post_out, &cur_gpu, batch * h);
    }

    // FFN Block Attention Residual + Optional Loop Control + SiTU MoE + Post ShortConv (100% GPU)
    let ffn_inp = attn_post_out;
    blocks.mix_into(
        dev,
        &ffn_inp,
        &layer.ffn_res_query,
        1,
        batch,
        h,
        eps,
        &ffn_mixed,
    );
    let (ffn_ctrl_buf, ffn_ctrl_off) = if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt)
    {
        let off3 = 3 * batch * h;
        gpu_loop_control_into(
            dev,
            &ffn_mixed,
            0,
            msgs,
            off3,
            &lc.ctrl_down[3],
            &lc.ctrl_gain[3],
            &lc.ctrl_forget[3],
            &ctrl_out,
            off3,
            batch,
            h,
            eps,
            &lc_gcat,
            &lc_gate,
            &lc_gain,
            &lc_forget,
            scratch,
        );
        (&ctrl_out, off3)
    } else {
        (&ffn_mixed, 0)
    };
    let prequantized_moe_q8 = if can_rms_q8 {
        norm::rms_norm_to_q8_1_offset(
            dev,
            ffn_ctrl_buf,
            ffn_ctrl_off,
            &layer.ffn_norm,
            Some(&scratch.normed),
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            batch,
            h,
            eps,
        );
        true
    } else {
        let src_f = if ffn_ctrl_off == 0 {
            ffn_ctrl_buf
        } else {
            copy_slice(dev, ffn_ctrl_buf, &moe_raw, ffn_ctrl_off, 0, batch * h);
            &moe_raw
        };
        norm::rms_norm(dev, src_f, &layer.ffn_norm, &scratch.normed, batch, h, eps);
        false
    };
    let ffn_in = scratch.normed.clone();
    match &layer.ffn {
        Inkling2FfnWeights::Frontier(f) => {
            crate::arch::gpu_forward_ffn(dev, cfg, f, &ffn_in, None, &moe_raw, batch, scratch)?;
        }
        Inkling2FfnWeights::PackedMoe {
            router,
            bias,
            gate,
            up,
            down,
            d_ff,
        } => {
            gpu_forward_inkling2_packed_moe(
                dev,
                cfg,
                router,
                bias.as_ref(),
                gate,
                up,
                down,
                *d_ff,
                &ffn_in,
                &moe_raw,
                batch,
                prequantized_moe_q8,
                scratch,
            )?;
        }
    }
    if let Some(d) = dist
        && d.is_tp()
    {
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &moe_raw, scratch, batch * h)?;
    }

    let ffn_state = seq
        .conv_states
        .entry(conv_slot_base + 3)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    shortconv::causal_shortconv(
        dev,
        &moe_raw,
        &ffn_state,
        &layer.ffn_post_conv,
        None,
        &ffn_conv_out,
        batch,
        1,
        h,
        k_conv,
        true,
        post_scale,
    );
    add_inplace(dev, &ffn_conv_out, &ffn_inp, batch * h);
    Ok(ffn_conv_out)
}

pub fn gpu_forward_inkling2(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_inkling2_into_scratch_dist(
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
    )?;
    let out_v = cfg.frontier.inkling2.vocab_unpadded.min(cfg.vocab_size);
    Ok(dev.read_f32(&scratch.logits)?[..out_v].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    gpu_forward_inkling2_into_scratch_dist_npu(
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
pub(crate) fn gpu_forward_inkling2_into_scratch_dist_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    gpu_forward_inkling2_core(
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
        0,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_verify_last_k_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
) -> Result<()> {
    gpu_forward_inkling2_verify_last_k_into_scratch_npu(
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
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_verify_last_k_into_scratch_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_inkling2_core(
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
        verify_k,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_scoped_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_inkling2_core(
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
        0,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_inkling2_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    verify_k: usize,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(format!(
            "KvDType::{:?} is not supported for Inkling2/Inkling2Loop; use Q8_0 or F16 to preserve relative-position and gate accuracy",
            kv.config.dtype
        )));
    }

    let t_total = Instant::now();
    let launch_start = dev.launch_count();
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let is_tp = dist.is_some_and(|d| d.is_tp());
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let world_size = dist.map_or(1, |d| d.world_size());
    let is_loop = ink.n_passes > 1 && ink.core_end > ink.core_start;
    if is_pp && (is_loop || cfg.arch == ModelArch::Inkling2Loop) {
        return Err(ModelError::Unsupported(
            "Pipeline Parallel is not supported for Inkling2Loop recurrent passes; use Tensor Parallel".to_owned(),
        ));
    }

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);
    let attn_res_block_size = ink.attn_res_block_size.max(1);
    let ctrl_rank = weights
        .loop_ctrls
        .first()
        .map_or(1, |lc| lc.ctrl_down[0].rows());
    let k_conv = ink.shortconv_kernel.max(2);
    let tp_ws_s = if is_tp { dist.unwrap().world_size() } else { 1 };
    let (init_embed_out, lc_msgs_buf, prelude_cur_buf, final_cur_buf, last_h_buf, mut bank_slots) = {
        let s = scratch.ensure_inkling2_visit(
            dev,
            batch,
            h,
            cfg.n_heads / tp_ws_s,
            cfg.n_kv_heads / tp_ws_s,
            cfg.head_dim,
            ink.n_rel,
            k_conv,
            ctrl_rank,
        );
        (
            s.visit_out_b.clone(),
            s.lc_msgs.clone(),
            s.prelude_cur.clone(),
            s.final_cur.clone(),
            s.last_h.clone(),
            std::mem::take(&mut s.bank_slots),
        )
    };

    let mut blocks = DepthBank::default();
    let mut cur = if !run_embed {
        scratch.residual.clone()
    } else if is_pp && rank > 0 {
        let d = dist.unwrap();
        let start_layer = weights.layers.first().map_or(0, |l| l.global_layer_idx);
        let expected_blocks = (0..start_layer)
            .filter(|g| g.is_multiple_of(attn_res_block_size))
            .count();
        for b_idx in 0..expected_blocks {
            let blk_buf = dev.empty_f32(batch * h);
            dist_pp_recv_residual(
                dev,
                &*d.comm,
                rank - 1,
                0x494B_0001 + b_idx as u64,
                &blk_buf,
                scratch,
                batch * h,
            )?;
            blocks.push(dev, blk_buf, batch * h);
        }
        let cur_buf = init_embed_out.clone();
        dist_pp_recv_residual(
            dev,
            &*d.comm,
            rank - 1,
            0x494B_0001 + expected_blocks as u64,
            &cur_buf,
            scratch,
            batch * h,
        )?;
        cur_buf
    } else {
        let t_emb = Instant::now();
        let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
        let raw_emb = last_h_buf.clone();
        if let Some(d) = dist
            && d.vocab_sharded
        {
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &raw_emb,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &raw_emb, scratch, batch * h)?;
        } else {
            token_embd.embed_gather(dev, &tok_buf, &raw_emb, batch);
        }
        let tok_norm = weights.tok_norm.as_ref().ok_or_else(|| {
            ModelError::Unsupported("missing tok_norm on initial Inkling2 stage".to_owned())
        })?;
        norm::rms_norm(dev, &raw_emb, tok_norm, &init_embed_out, batch, h, eps);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t_emb.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
        init_embed_out
    };

    let tau_host: Vec<f32> = (0..batch)
        .map(|b| {
            let p = (start_pos + b + 1) as f32;
            1.0 + ink.tau_alpha * (p / ink.tau_floor.max(1.0)).max(1.0).ln()
        })
        .collect();
    let tau_gpu = dev.create_f32(&tau_host);

    if !is_loop {
        for (local_l, layer_w) in weights.layers.iter().enumerate() {
            let gl = layer_w.global_layer_idx;
            if let Some(sc) = scoped.as_ref()
                && !sc.should_run_layer(gl)
            {
                continue;
            }
            let layer_t0 = Instant::now();
            let launches_before = dev.launch_count();
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                gl,
                gl,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            let active_bytes = layer_w.gpu_bytes(cfg.n_experts_used);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes += active_bytes;
                if sc.opts.sync_profile {
                    let _ = dev.sync();
                    sc.profile.layers.push(LayerOpBreakdown {
                        layer_idx: gl,
                        layer_kind: "inkling2".to_owned(),
                        total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                        kernel_launches: dev.launch_count().saturating_sub(launches_before),
                        active_bytes,
                        ..LayerOpBreakdown::default()
                    });
                }
                if capture_hidden {
                    let full = dev.read_f32(&cur)?;
                    let off = (batch - 1) * h;
                    sc.layer_hidden.push((gl, full[off..off + h].to_vec()));
                }
            }
            if batch > 1
                && !scoped.as_ref().is_some_and(|s| s.opts.sync_profile)
                && dev.profile.needs_periodic_batch_sync()
                && (local_l + 1).is_multiple_of(4)
            {
                let _ = dev.sync();
            }
        }
    } else {
        let mut visit = 0usize;
        for (l, layer_w) in weights.layers.iter().enumerate().take(ink.core_start) {
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit,
                l,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            visit += 1;
            if batch > 1 && dev.profile.needs_periodic_batch_sync() && visit.is_multiple_of(4) {
                let _ = dev.sync();
            }
        }
        copy_slice(dev, &cur, &prelude_cur_buf, 0, 0, batch * h);
        let prelude_len = blocks.blocks.len();
        for pass in 0..ink.n_passes {
            // All message queries in a pass use the same prior-pass states.
            let previous = if pass > 0 {
                let mut bank = DepthBank::from_blocks(
                    blocks.blocks.get(prelude_len + 1..).unwrap_or(&[]).to_vec(),
                );
                let flat = bank.prepare(dev, &cur, batch * h);
                cur = prelude_cur_buf.clone();
                blocks.truncate(prelude_len);
                Some((flat, bank.blocks.len() + 1))
            } else {
                None
            };
            for ip in ink.core_start..ink.core_end {
                let lc = &weights.loop_ctrls[ip - ink.core_start];
                let msgs = previous.as_ref().map(|(flat, count)| {
                    hyperconn::depth_mix(
                        dev,
                        flat,
                        &lc.msg_query,
                        &lc_msgs_buf,
                        *count,
                        4,
                        batch,
                        h,
                        eps,
                    );
                    &lc_msgs_buf
                });
                cur = gpu_inkling2_visit(
                    dev,
                    cfg,
                    &weights.layers[ip],
                    visit,
                    ip,
                    cur,
                    &mut blocks,
                    &mut bank_slots,
                    msgs,
                    if pass > 0 { Some(lc) } else { None },
                    &tau_gpu,
                    kv,
                    seq,
                    start_pos,
                    batch,
                    scratch,
                    dist,
                    npu,
                )?;
                visit += 1;
                if batch > 1 && dev.profile.needs_periodic_batch_sync() && visit.is_multiple_of(4) {
                    let _ = dev.sync();
                }
            }
        }
        for (l, layer_w) in weights
            .layers
            .iter()
            .enumerate()
            .take(cfg.n_layers)
            .skip(ink.core_end)
        {
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit,
                l,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            visit += 1;
            if batch > 1 && dev.profile.needs_periodic_batch_sync() && visit.is_multiple_of(4) {
                let _ = dev.sync();
            }
        }
    }

    if let Some(s) = scratch.inkling2_visit.as_mut() {
        s.bank_slots = bank_slots;
    }

    if is_pp && rank + 1 < world_size {
        let d = dist.unwrap();
        let n_blocks = blocks.blocks.len();
        for (b_idx, blk) in blocks.blocks.iter().enumerate() {
            dist_pp_send_residual(
                dev,
                &*d.comm,
                rank + 1,
                0x494B_0001 + b_idx as u64,
                blk,
                scratch,
                batch * h,
            )?;
        }
        dist_pp_send_residual(
            dev,
            &*d.comm,
            rank + 1,
            0x494B_0001 + n_blocks as u64,
            &cur,
            scratch,
            batch * h,
        )?;
        seq.seq_len = start_pos + batch;
        seq.token_history.extend_from_slice(tokens);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
        }
        return Ok(());
    }

    let final_cur = if let Some(orq) = &weights.output_res_query {
        blocks.mix_into(dev, &cur, orq, 1, batch, h, eps, &final_cur_buf);
        final_cur_buf
    } else {
        cur
    };

    if run_lm_head {
        let t_lm = Instant::now();
        let lm_batch = if verify_k > 0 { verify_k.min(batch) } else { 1 };
        let local_vocab = output_head.rows();
        let logits_dst = if lm_batch > 1 {
            scratch.ensure_verify_logits(dev, lm_batch, local_vocab);
            &scratch.verify_logits
        } else {
            &scratch.logits
        };
        if lm_batch == 1
            && output_head.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales.len >= h / 32
            && scratch.x_q8_sums.len >= h / 32
        {
            copy_slice(dev, &final_cur, &last_h_buf, (batch - 1) * h, 0, h);
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &last_h_buf,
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
                logits_dst,
            );
        } else if lm_batch == 1
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && h / 32 <= scratch.x_q8_scales.len
            && output_head.can_gemv_q8_0_b1()
            && crate::scratch::use_dp4a_unfused_gemv(dev)
            && dev.supports_f16
        {
            norm::rms_norm_to_q8_1_offset(
                dev,
                &final_cur,
                (batch - 1) * h,
                output_norm,
                None,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
            );
            if !output_head.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                logits_dst,
            ) {
                copy_slice(dev, &final_cur, &last_h_buf, (batch - 1) * h, 0, h);
                norm::rms_norm(dev, &last_h_buf, output_norm, &scratch.normed, 1, h, eps);
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    logits_dst,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
        } else {
            copy_slice(
                dev,
                &final_cur,
                &last_h_buf,
                (batch - lm_batch) * h,
                0,
                lm_batch * h,
            );
            norm::rms_norm(
                dev,
                &last_h_buf,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
            output_head.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                logits_dst,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                lm_batch,
            );
        }
        let vocab_offset = if is_tp {
            dist.filter(|d| d.vocab_sharded)
                .map_or(0, |d| d.vocab_offset)
        } else {
            0
        };
        let valid_global = ink.vocab_unpadded.min(cfg.vocab_size);
        let local_valid = valid_global.saturating_sub(vocab_offset).min(local_vocab);
        if local_valid < local_vocab || cfg.frontier.final_logit_softcap > 0.0 {
            activation::softcap_masked_batched(
                dev,
                logits_dst,
                lm_batch,
                local_vocab,
                local_valid,
                cfg.frontier.final_logit_softcap,
            );
        }
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    } else {
        copy_slice(dev, &final_cur, &scratch.residual, 0, 0, batch * h);
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
    }
    Ok(())
}

// ---------- CPU Reference for Inkling 2 & Inkling 2 Loop ----------

pub struct CpuInkling2LoopCtrl {
    msg_query: Vec<f32>,
    ctrl_down: [Vec<f32>; 4],
    ctrl_gain: [Vec<f32>; 4],
    ctrl_forget: [Vec<f32>; 4],
    gate_rank: usize,
}

pub struct CpuInkling2Layer {
    is_swa: bool,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    wqkv_gate: Vec<f32>,
    attn_q_clip: Option<Vec<f32>>,
    attn_sink_proj: Vec<f32>,
    attn_rel: Vec<f32>,
    attn_rel_bias: Vec<f32>,
    attn_rel_clip: Option<Vec<f32>>,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    attn_k_conv_proj: Option<Vec<f32>>,
    attn_v_conv_proj: Option<Vec<f32>>,
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn: CpuFrontierFfn,
}

pub struct CpuInkling2Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub tok_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub output_res_query: Option<Vec<f32>>,
    pub layers: Vec<CpuInkling2Layer>,
    pub loop_ctrls: Vec<CpuInkling2LoopCtrl>,
}

impl CpuInkling2Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let ink = &cfg.frontier.inkling2;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let tok_norm = read_f32_vector(gguf, token_norm_name(gguf))?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let output_res_query = if gguf.tensors.contains_key("output_res_query.weight") {
            Some(read_f32_vector(gguf, "output_res_query.weight")?)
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
            let opt_v = |s: &str| -> Result<Option<Vec<f32>>> {
                if gguf.tensors.contains_key(s) {
                    Ok(Some(read_f32_vector(gguf, s)?))
                } else {
                    Ok(None)
                }
            };
            layers.push(CpuInkling2Layer {
                is_swa,
                wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
                wqkv_gate: cpu_load_matrix(gguf, &format!("blk.{l}.attn_gate.weight"))?,
                attn_q_clip: opt_v(&format!("blk.{l}.attn_q_clip.weight"))?,
                attn_sink_proj: cpu_load_matrix(gguf, &format!("blk.{l}.attn_sink_proj.weight"))?,
                attn_rel: cpu_load_matrix(gguf, &format!("blk.{l}.attn_rel.weight"))?,
                attn_rel_bias: read_f32_vector(gguf, &format!("blk.{l}.attn_rel_bias.weight"))?,
                attn_rel_clip: opt_v(&format!("blk.{l}.attn_rel_clip.weight"))?,
                attn_k_conv: read_f32_vector(gguf, &format!("blk.{l}.attn_k_conv.weight"))?,
                attn_v_conv: read_f32_vector(gguf, &format!("blk.{l}.attn_v_conv.weight"))?,
                attn_post_conv: read_f32_vector(gguf, &format!("blk.{l}.attn_post_conv.weight"))?,
                ffn_post_conv: read_f32_vector(gguf, &format!("blk.{l}.ffn_post_conv.weight"))?,
                attn_norm: if is_swa {
                    opt_v(&format!("blk.{l}.attn_norm.weight"))?
                } else {
                    None
                },
                attn_q_inp_norm: opt_v(&format!("blk.{l}.attn_q_inp_norm.weight"))?,
                attn_k_inp_norm: opt_v(&format!("blk.{l}.attn_k_inp_norm.weight"))?,
                attn_v_inp_norm: opt_v(&format!("blk.{l}.attn_v_inp_norm.weight"))?,
                attn_k_conv_proj: cpu_load_opt_matrix(
                    gguf,
                    &format!("blk.{l}.attn_k_conv_proj.weight"),
                )?,
                attn_v_conv_proj: cpu_load_opt_matrix(
                    gguf,
                    &format!("blk.{l}.attn_v_conv_proj.weight"),
                )?,
                attn_res_query: opt_v(&format!("blk.{l}.attn_res_query.weight"))?,
                ffn_res_query: read_f32_vector(gguf, &format!("blk.{l}.ffn_res_query.weight"))?,
                ffn_norm: read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
            });
        }
        let mut loop_ctrls = Vec::new();
        if ink.n_passes > 1 && ink.core_end > ink.core_start {
            let names = ["q", "k", "v", "ffn"];
            for il in ink.core_start..ink.core_end {
                let (rank, _) = gguf
                    .tensor_info(&format!("blk.{il}.loop_q_ctrl_down.weight"))?
                    .matrix_shape()?;
                let msg_query = read_f32_vector(gguf, &format!("blk.{il}.loop_msg_query.weight"))?;
                let mut down = Vec::new();
                let mut gain = Vec::new();
                let mut forget = Vec::new();
                for nm in names {
                    down.push(cpu_load_matrix(
                        gguf,
                        &format!("blk.{il}.loop_{nm}_ctrl_down.weight"),
                    )?);
                    gain.push(cpu_load_matrix(
                        gguf,
                        &format!("blk.{il}.loop_{nm}_ctrl_gain.weight"),
                    )?);
                    forget.push(cpu_load_matrix(
                        gguf,
                        &format!("blk.{il}.loop_{nm}_ctrl_forget.weight"),
                    )?);
                }
                loop_ctrls.push(CpuInkling2LoopCtrl {
                    msg_query,
                    ctrl_down: down.try_into().ok().unwrap(),
                    ctrl_gain: gain.try_into().ok().unwrap(),
                    ctrl_forget: forget.try_into().ok().unwrap(),
                    gate_rank: rank,
                });
            }
        }
        Ok(Self {
            cfg,
            token_embd,
            tok_norm,
            output_norm,
            output,
            output_res_query,
            layers,
            loop_ctrls,
        })
    }

    fn cpu_mix(
        blocks: &[Vec<f32>],
        cur: &[f32],
        queries: &[f32],
        n_q: usize,
        batch: usize,
        h: usize,
        eps: f32,
    ) -> Vec<Vec<f32>> {
        let mut stack: Vec<&[f32]> = blocks.iter().rev().map(|v| v.as_slice()).collect();
        stack.push(cur);
        let scale = 1.0 / (h as f32).sqrt();
        let mut out = vec![vec![0.0f32; batch * h]; n_q];
        for q_i in 0..n_q {
            let qv = &queries[q_i * h..(q_i + 1) * h];
            for t in 0..batch {
                let mut normed_s = Vec::with_capacity(stack.len());
                let mut scores = Vec::with_capacity(stack.len());
                for s in &stack {
                    let ns = cpu_rms_norm_no_weight(&s[t * h..(t + 1) * h], eps);
                    let dot: f32 =
                        ns.iter().zip(qv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    normed_s.push(ns);
                    scores.push(dot);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|v| (v - mx).exp()).collect();
                let sm: f32 = ex.iter().sum();
                for (si, ns) in normed_s.iter().enumerate() {
                    let w = ex[si] / sm;
                    for d in 0..h {
                        out[q_i][t * h + d] += w * ns[d];
                    }
                }
            }
        }
        out
    }

    fn cpu_shortconv(
        x: &[f32],
        static_w: &[f32],
        dyn_taps: Option<&[f32]>,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
        k_conv: usize,
        res_scale: f32,
    ) -> Vec<f32> {
        let ch = n_heads * head_dim;
        let mut out = vec![0.0f32; batch * ch];
        for t in 0..batch {
            for c in 0..ch {
                let head = c / head_dim;
                let mut acc = 0.0f32;
                for k in 0..k_conv {
                    let lag = k_conv - 1 - k;
                    let xv = if t >= lag { x[(t - lag) * ch + c] } else { 0.0 };
                    acc += xv * static_w[c * k_conv + k];
                    if let Some(dt) = dyn_taps {
                        acc += xv * dt[(t * n_heads + head) * k_conv + lag];
                    }
                }
                out[t * ch + c] = (x[t * ch + c] + acc) * res_scale;
            }
        }
        out
    }

    fn cpu_ctrl(
        cur: &[f32],
        msg: &[f32],
        lc: &CpuInkling2LoopCtrl,
        c: usize,
        batch: usize,
        h: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut cat = vec![0.0f32; batch * 2 * h];
        for t in 0..batch {
            cat[t * 2 * h..t * 2 * h + h]
                .copy_from_slice(&cpu_rms_norm_no_weight(&cur[t * h..(t + 1) * h], eps));
            cat[t * 2 * h + h..(t + 1) * 2 * h]
                .copy_from_slice(&cpu_rms_norm_no_weight(&msg[t * h..(t + 1) * h], eps));
        }
        let g = cpu_matmul(&cat, &lc.ctrl_down[c], batch, lc.gate_rank, 2 * h);
        let gain = cpu_matmul(&g, &lc.ctrl_gain[c], batch, h, lc.gate_rank);
        let forget = cpu_matmul(&g, &lc.ctrl_forget[c], batch, h, lc.gate_rank);
        (0..batch * h)
            .map(|i| (1.0 - forget[i].tanh()) * cur[i] + gain[i].tanh() * msg[i])
            .collect()
    }

    fn cpu_visit(
        &self,
        layer: &CpuInkling2Layer,
        phys_idx: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        msgs: Option<&[Vec<f32>]>,
        lc: Option<&CpuInkling2LoopCtrl>,
        tau: &[f32],
        batch: usize,
    ) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let ink = &self.cfg.frontier.inkling2;
        let k_conv = ink.shortconv_kernel.max(2);

        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(rq) = &layer.attn_res_query {
            let n_q = if layer.is_swa { 1 } else { 3 };
            let m = Self::cpu_mix(blocks, &cur, rq, n_q, batch, h, eps);
            for j in 0..3 {
                inputs[j] = m[if layer.is_swa { 0 } else { j }].clone();
            }
        }
        if let (Some(ms), Some(lctrl)) = (msgs, lc) {
            for j in 0..3 {
                inputs[j] = Self::cpu_ctrl(&inputs[j], &ms[j], lctrl, j, batch, h, eps);
            }
        }
        let mut norm_in = vec![vec![0.0f32; batch * h]; 3];
        for j in 0..3 {
            let nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                match j {
                    0 => layer.attn_q_inp_norm.as_ref().unwrap(),
                    1 => layer.attn_k_inp_norm.as_ref().unwrap(),
                    _ => layer.attn_v_inp_norm.as_ref().unwrap(),
                }
            };
            for t in 0..batch {
                norm_in[j][t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &inputs[j][t * h..(t + 1) * h],
                    nw,
                    eps,
                ));
            }
        }

        let mut q = cpu_matmul(&norm_in[0], &layer.wq, batch, nh * hd, h);
        let k_raw = cpu_matmul(&norm_in[1], &layer.wk, batch, nkv * hd, h);
        let v_raw = cpu_matmul(&norm_in[2], &layer.wv, batch, nkv * hd, h);
        let k_dyn = layer
            .attn_k_conv_proj
            .as_ref()
            .map(|p| cpu_matmul(&norm_in[1], p, batch, nkv * k_conv, h));
        let v_dyn = layer
            .attn_v_conv_proj
            .as_ref()
            .map(|p| cpu_matmul(&norm_in[2], p, batch, nkv * k_conv, h));
        let k_conv_out = Self::cpu_shortconv(
            &k_raw,
            &layer.attn_k_conv,
            k_dyn.as_deref(),
            batch,
            nkv,
            hd,
            k_conv,
            1.0 / (((if k_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt(),
        );
        let v_conv_out = Self::cpu_shortconv(
            &v_raw,
            &layer.attn_v_conv,
            v_dyn.as_deref(),
            batch,
            nkv,
            hd,
            k_conv,
            1.0 / (((if v_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt(),
        );

        let mut k = vec![0.0f32; batch * nkv * hd];
        let mut v = vec![0.0f32; batch * nkv * hd];
        let mut r = cpu_matmul(&norm_in[0], &layer.attn_rel, batch, nh * ink.n_rel, h);
        for (t, &tau_val) in tau.iter().enumerate().take(batch) {
            let tv = if layer.is_swa { 1.0 } else { tau_val };
            for head in 0..nh {
                let qoff = (t * nh + head) * hd;
                let qc = cpu_l2_clip(
                    &q[qoff..qoff + hd],
                    layer.attn_q_clip.as_deref(),
                    ink.q_clip,
                    eps,
                );
                for d in 0..hd {
                    q[qoff + d] = qc[d] * tv;
                }
                let roff = (t * nh + head) * ink.n_rel;
                let rc = cpu_l2_clip(
                    &r[roff..roff + ink.n_rel],
                    layer.attn_rel_clip.as_deref(),
                    ink.rel_clip,
                    eps,
                );
                for ri in 0..ink.n_rel {
                    r[roff + ri] = rc[ri] * tv;
                }
            }
            for kh in 0..nkv {
                let koff = (t * nkv + kh) * hd;
                k[koff..koff + hd].copy_from_slice(&cpu_l2_clip(
                    &k_conv_out[koff..koff + hd],
                    None,
                    ink.k_clip,
                    eps,
                ));
                v[koff..koff + hd]
                    .copy_from_slice(&cpu_rms_norm_no_weight(&v_conv_out[koff..koff + hd], eps));
            }
        }

        let sinks = cpu_matmul(&norm_in[0], &layer.attn_sink_proj, batch, nh, h);
        let win = if layer.is_swa {
            self.cfg.frontier.sliding_window
        } else {
            0
        };
        let scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());
        let gqa = nh / nkv;
        let mut attn = vec![0.0f32; batch * nh * hd];
        for t in 0..batch {
            let p0 = if win > 0 {
                (t + 1).saturating_sub(win)
            } else {
                0
            };
            for head in 0..nh {
                let kh = head / gqa;
                let qh = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let rh = &r[(t * nh + head) * ink.n_rel..(t * nh + head + 1) * ink.n_rel];
                let sb = sinks[t * nh + head];
                let rel_rows = (layer.attn_rel_bias.len() / ink.n_rel.max(1)).min(ink.rel_extent);
                let sc: Vec<f32> = (p0..=t)
                    .map(|p| {
                        let kr = &k[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd];
                        let qk = qh.iter().zip(kr.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        let dist = t - p;
                        let rb = if dist < rel_rows {
                            (0..ink.n_rel)
                                .map(|ri| rh[ri] * layer.attn_rel_bias[dist * ink.n_rel + ri])
                                .sum()
                        } else {
                            0.0
                        };
                        qk + rb - sb
                    })
                    .collect();
                let mx = sc.iter().copied().fold(0.0f32, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let denom = (0.0 - mx).exp() + ex.iter().sum::<f32>();
                for (i, p) in (p0..=t).enumerate() {
                    let w = ex[i] / denom;
                    for d in 0..hd {
                        attn[(t * nh + head) * hd + d] += w * v[(p * nkv + kh) * hd + d];
                    }
                }
            }
        }

        let ag = cpu_matmul(&norm_in[0], &layer.wqkv_gate, batch, nh * hd, h);
        for i in 0..batch * nh * hd {
            attn[i] *= cpu_sigmoid(ag[i]);
        }
        let ao = cpu_matmul(&attn, &layer.wo, batch, h, nh * hd);
        let pscale = 1.0 / ((k_conv + 1) as f32).sqrt();
        let mut after_attn = Self::cpu_shortconv(
            &ao,
            &layer.attn_post_conv,
            None,
            batch,
            1,
            h,
            k_conv,
            pscale,
        );
        if phys_idx.is_multiple_of(ink.attn_res_block_size.max(1)) {
            blocks.push(cur);
        } else {
            for i in 0..batch * h {
                after_attn[i] += cur[i];
            }
        }

        let ffn_inp = after_attn.clone();
        let mut fc =
            Self::cpu_mix(blocks, &ffn_inp, &layer.ffn_res_query, 1, batch, h, eps).remove(0);
        if let (Some(ms), Some(lctrl)) = (msgs, lc) {
            fc = Self::cpu_ctrl(&fc, &ms[3], lctrl, 3, batch, h, eps);
        }
        let mut fn_in = vec![0.0f32; batch * h];
        for t in 0..batch {
            fn_in[t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(
                &fc[t * h..(t + 1) * h],
                &layer.ffn_norm,
                eps,
            ));
        }
        let moe_raw = cpu_forward_ffn(&self.cfg, &layer.ffn, &fn_in, None, batch);
        let mut fo = Self::cpu_shortconv(
            &moe_raw,
            &layer.ffn_post_conv,
            None,
            batch,
            1,
            h,
            k_conv,
            pscale,
        );
        for i in 0..batch * h {
            fo[i] += ffn_inp[i];
        }
        fo
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let ink = &self.cfg.frontier.inkling2;

        let mut cur = vec![0.0f32; batch * h];
        for (t, &tok) in tokens.iter().enumerate() {
            cur[t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(
                &self.token_embd[(tok as usize) * h..((tok as usize) + 1) * h],
                &self.tok_norm,
                eps,
            ));
        }
        let tau: Vec<f32> = (0..batch)
            .map(|b| {
                1.0 + ink.tau_alpha * (((b + 1) as f32) / ink.tau_floor.max(1.0)).max(1.0).ln()
            })
            .collect();
        let mut blocks = Vec::new();
        let is_loop = ink.n_passes > 1 && ink.core_end > ink.core_start;
        if !is_loop {
            for l in 0..self.cfg.n_layers {
                cur = self.cpu_visit(
                    &self.layers[l],
                    l,
                    cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    batch,
                );
            }
        } else {
            for l in 0..ink.core_start {
                cur = self.cpu_visit(
                    &self.layers[l],
                    l,
                    cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    batch,
                );
            }
            let prelude = cur.clone();
            let prelude_blks = blocks.clone();
            let mut bank = Vec::new();
            let mut bank_out = Vec::new();
            for pass in 0..ink.n_passes {
                if pass > 0 {
                    bank = blocks.get(prelude_blks.len() + 1..).unwrap_or(&[]).to_vec();
                    bank_out = cur;
                    cur = prelude.clone();
                    blocks = prelude_blks.clone();
                }
                for ip in ink.core_start..ink.core_end {
                    let lc = &self.loop_ctrls[ip - ink.core_start];
                    let msgs = if pass > 0 {
                        Some(Self::cpu_mix(
                            &bank,
                            &bank_out,
                            &lc.msg_query,
                            4,
                            batch,
                            h,
                            eps,
                        ))
                    } else {
                        None
                    };
                    cur = self.cpu_visit(
                        &self.layers[ip],
                        ip,
                        cur,
                        &mut blocks,
                        msgs.as_deref(),
                        if pass > 0 { Some(lc) } else { None },
                        &tau,
                        batch,
                    );
                }
            }
            for l in ink.core_end..self.cfg.n_layers {
                cur = self.cpu_visit(
                    &self.layers[l],
                    l,
                    cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    batch,
                );
            }
        }

        let final_cur = if let Some(ref orq) = self.output_res_query {
            Self::cpu_mix(&blocks, &cur, orq, 1, batch, h, eps).remove(0)
        } else {
            cur
        };
        let last = cpu_rms_norm(&final_cur[(batch - 1) * h..], &self.output_norm, eps);
        let mut logits = cpu_matmul(&last, &self.output, 1, self.cfg.vocab_size, h);
        let out_v = ink.vocab_unpadded.min(self.cfg.vocab_size);
        logits.truncate(out_v);
        if self.cfg.frontier.final_logit_softcap > 0.0 {
            let cap = self.cfg.frontier.final_logit_softcap;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        logits
    }
}
