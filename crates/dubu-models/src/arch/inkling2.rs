use dubu_gguf::GgufFile;
use dubu_kernels::{GpuBuffer, UmaDevice, activation, attention, hyperconn, norm, rope, shortconv};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, add_inplace, copy_slice, cpu_forward_ffn, cpu_l2_clip,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_sigmoid, interleave_pair, load_frontier_ffn_weights, load_matrix,
    load_opt_matrix, load_opt_vec, load_vec, scale_rows_by_vec,
};
use crate::config::{ModelConfig, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{LoadOptions, read_f32_vector};

pub struct Inkling2LoopCtrl {
    pub msg_query: GpuBuffer, // [4, hidden_size]
    pub ctrl_down: [WeightMatrix; 4],
    pub ctrl_gain: [WeightMatrix; 4],
    pub ctrl_forget: [WeightMatrix; 4],
}

pub struct Inkling2LayerWeights {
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
    pub ffn: FrontierFfnWeights,
}

pub struct Inkling2Weights {
    pub tok_norm: GpuBuffer,
    pub layers: Vec<Inkling2LayerWeights>,
    pub loop_ctrls: Vec<Inkling2LoopCtrl>,
    pub output_res_query: Option<GpuBuffer>,
}

impl Inkling2Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.tok_norm.byte_len() as u64;
        for l in &self.layers {
            total += l.wq.gpu_bytes()
                + l.wk.gpu_bytes()
                + l.wv.gpu_bytes()
                + l.wo.gpu_bytes()
                + l.wqkv_gate.gpu_bytes()
                + l.attn_sink_proj.gpu_bytes()
                + l.attn_rel.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            if let Some(m) = &l.attn_k_conv_proj {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.attn_v_conv_proj {
                total += m.gpu_bytes();
            }
        }
        for c in &self.loop_ctrls {
            for k in 0..4 {
                total += c.ctrl_down[k].gpu_bytes()
                    + c.ctrl_gain[k].gpu_bytes()
                    + c.ctrl_forget[k].gpu_bytes();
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

pub fn load_inkling2_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Inkling2Weights> {
    let ink = &cfg.frontier.inkling2;
    let tok_norm = load_vec(dev, gguf, token_norm_name(gguf), bytes)?;
    let output_res_query = load_opt_vec(dev, gguf, "output_res_query.weight", bytes)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        layers.push(Inkling2LayerWeights {
            is_swa,
            wq: load_matrix(dev, gguf, &format!("blk.{l}.attn_q.weight"), opts, bytes)?,
            wk: load_matrix(dev, gguf, &format!("blk.{l}.attn_k.weight"), opts, bytes)?,
            wv: load_matrix(dev, gguf, &format!("blk.{l}.attn_v.weight"), opts, bytes)?,
            wo: load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_output.weight"),
                opts,
                bytes,
            )?,
            wqkv_gate: load_matrix(dev, gguf, &format!("blk.{l}.attn_gate.weight"), opts, bytes)?,
            attn_q_clip: load_opt_vec(dev, gguf, &format!("blk.{l}.attn_q_clip.weight"), bytes)?,
            attn_sink_proj: load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.attn_sink_proj.weight"),
                opts,
                bytes,
            )?,
            attn_rel: load_matrix(dev, gguf, &format!("blk.{l}.attn_rel.weight"), opts, bytes)?,
            attn_rel_bias: load_vec(dev, gguf, &format!("blk.{l}.attn_rel_bias.weight"), bytes)?,
            attn_rel_clip: load_opt_vec(
                dev,
                gguf,
                &format!("blk.{l}.attn_rel_clip.weight"),
                bytes,
            )?,
            attn_k_conv: load_vec(dev, gguf, &format!("blk.{l}.attn_k_conv.weight"), bytes)?,
            attn_v_conv: load_vec(dev, gguf, &format!("blk.{l}.attn_v_conv.weight"), bytes)?,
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
                load_opt_matrix(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_k_conv_proj.weight"),
                    opts,
                    bytes,
                )?
            } else {
                None
            },
            attn_v_conv_proj: if !is_swa {
                load_opt_matrix(
                    dev,
                    gguf,
                    &format!("blk.{l}.attn_v_conv_proj.weight"),
                    opts,
                    bytes,
                )?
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
            ffn: load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?,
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

/// Completed blocks are immutable until the next residual boundary. Keep the
/// query order [newest .. oldest, current] without reassembling every layer.
#[derive(Default)]
struct DepthBank {
    blocks: Vec<GpuBuffer>,
    flat: Option<GpuBuffer>,
}

impl DepthBank {
    fn push(&mut self, block: GpuBuffer) {
        self.flat = None;
        self.blocks.push(block);
    }

    fn prepare(&mut self, dev: &UmaDevice, cur: &GpuBuffer, stride: usize) -> GpuBuffer {
        if self.blocks.is_empty() {
            return cur.clone();
        }
        let flat = self.flat.get_or_insert_with(|| {
            let buf = dev.empty_f32((self.blocks.len() + 1) * stride);
            for (idx, block) in self.blocks.iter().rev().enumerate() {
                copy_slice(dev, block, &buf, 0, idx * stride, stride);
            }
            buf
        });
        copy_slice(dev, cur, flat, 0, self.blocks.len() * stride, stride);
        flat.clone()
    }

    fn mix(
        &mut self,
        dev: &UmaDevice,
        cur: &GpuBuffer,
        query: &GpuBuffer,
        n_queries: usize,
        batch: usize,
        h: usize,
        eps: f32,
    ) -> GpuBuffer {
        let flat = self.prepare(dev, cur, batch * h);
        let out = dev.empty_f32(n_queries * batch * h);
        hyperconn::depth_mix(
            dev,
            &flat,
            query,
            &out,
            self.blocks.len() + 1,
            n_queries,
            batch,
            h,
            eps,
        );
        out
    }
}

fn gpu_loop_control(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    msg: &GpuBuffer,
    ctrl_down: &WeightMatrix,
    ctrl_gain: &WeightMatrix,
    ctrl_forget: &WeightMatrix,
    batch: usize,
    h: usize,
    eps: f32,
    partial: &GpuBuffer,
) -> GpuBuffer {
    let cur_n = dev.empty_f32(batch * h);
    let msg_n = dev.empty_f32(batch * h);
    norm::rms_norm_no_weight(dev, cur, &cur_n, batch, h, eps);
    norm::rms_norm_no_weight(dev, msg, &msg_n, batch, h, eps);
    let gcat = dev.empty_f32(batch * 2 * h);
    interleave_pair(dev, &cur_n, &msg_n, &gcat, batch, h);
    let gate = dev.empty_f32(batch * ctrl_down.rows());
    ctrl_down.linear(dev, &gcat, &gate, partial, batch);
    let gain = dev.empty_f32(batch * h);
    let forget = dev.empty_f32(batch * h);
    ctrl_gain.linear(dev, &gate, &gain, partial, batch);
    ctrl_forget.linear(dev, &gate, &forget, partial, batch);
    let out = dev.empty_f32(batch * h);
    hyperconn::loop_gate_blend(dev, cur, msg, &forget, &gain, &out, batch * h);
    out
}

fn gpu_inkling2_visit(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    layer: &Inkling2LayerWeights,
    visit_idx: usize,
    phys_idx: usize,
    cur_gpu: GpuBuffer,
    blocks: &mut DepthBank,
    messages_opt: Option<&GpuBuffer>,
    loop_ctrl_opt: Option<&Inkling2LoopCtrl>,
    tau_gpu: &GpuBuffer,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
) -> Result<GpuBuffer> {
    let h = cfg.hidden_size;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    let k_conv = ink.shortconv_kernel.max(2);
    let hist = k_conv - 1;
    let kv_dim = nkv * hd;
    let conv_slot_base = visit_idx * 4;

    let mut inputs = [cur_gpu.clone(), cur_gpu.clone(), cur_gpu.clone()];
    if let Some(res_q) = &layer.attn_res_query {
        let n_q = if layer.is_swa { 1 } else { 3 };
        let mixed = blocks.mix(dev, &cur_gpu, res_q, n_q, batch, h, eps);
        if layer.is_swa {
            inputs = [mixed.clone(), mixed.clone(), mixed];
        } else {
            for (j, slot) in inputs.iter_mut().enumerate() {
                let buf = dev.empty_f32(batch * h);
                copy_slice(dev, &mixed, &buf, j * batch * h, 0, batch * h);
                *slot = buf;
            }
        }
    }

    if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt) {
        for j in 0..3 {
            let m_buf = dev.empty_f32(batch * h);
            copy_slice(dev, msgs, &m_buf, j * batch * h, 0, batch * h);
            inputs[j] = gpu_loop_control(
                dev,
                &inputs[j],
                &m_buf,
                &lc.ctrl_down[j],
                &lc.ctrl_gain[j],
                &lc.ctrl_forget[j],
                batch,
                h,
                eps,
                &scratch.partial_scratch,
            );
        }
    }

    let normed_inputs = if layer.is_swa && messages_opt.is_none() {
        let shared = dev.empty_f32(batch * h);
        [shared.clone(), shared.clone(), shared]
    } else {
        std::array::from_fn(|_| dev.empty_f32(batch * h))
    };
    if layer.is_swa {
        let an = layer.attn_norm.as_ref().unwrap();
        if messages_opt.is_some() {
            for j in 0..3 {
                norm::rms_norm(dev, &inputs[j], an, &normed_inputs[j], batch, h, eps);
            }
        } else {
            norm::rms_norm(dev, &inputs[0], an, &normed_inputs[0], batch, h, eps);
        }
    } else {
        norm::rms_norm(
            dev,
            &inputs[0],
            layer.attn_q_inp_norm.as_ref().unwrap(),
            &normed_inputs[0],
            batch,
            h,
            eps,
        );
        norm::rms_norm(
            dev,
            &inputs[1],
            layer.attn_k_inp_norm.as_ref().unwrap(),
            &normed_inputs[1],
            batch,
            h,
            eps,
        );
        norm::rms_norm(
            dev,
            &inputs[2],
            layer.attn_v_inp_norm.as_ref().unwrap(),
            &normed_inputs[2],
            batch,
            h,
            eps,
        );
    }

    // Q, K+ShortConv, V+ShortConv, Rel, Sinks
    layer.wq.linear(
        dev,
        &normed_inputs[0],
        &scratch.q,
        &scratch.partial_scratch,
        batch,
    );
    let k_raw = dev.empty_f32(batch * kv_dim);
    let v_raw = dev.empty_f32(batch * kv_dim);
    layer.wk.linear(
        dev,
        &normed_inputs[1],
        &k_raw,
        &scratch.partial_scratch,
        batch,
    );
    layer.wv.linear(
        dev,
        &normed_inputs[2],
        &v_raw,
        &scratch.partial_scratch,
        batch,
    );

    let k_dyn = if let Some(kp) = &layer.attn_k_conv_proj {
        let b = dev.empty_f32(batch * nkv * k_conv);
        kp.linear(dev, &normed_inputs[1], &b, &scratch.partial_scratch, batch);
        Some(b)
    } else {
        None
    };
    let v_dyn = if let Some(vp) = &layer.attn_v_conv_proj {
        let b = dev.empty_f32(batch * nkv * k_conv);
        vp.linear(dev, &normed_inputs[2], &b, &scratch.partial_scratch, batch);
        Some(b)
    } else {
        None
    };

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
    let k_conv_out = dev.empty_f32(batch * kv_dim);
    let v_conv_out = dev.empty_f32(batch * kv_dim);
    let k_res_scale = 1.0 / (((if k_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    let v_res_scale = 1.0 / (((if v_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    shortconv::causal_shortconv(
        dev,
        &k_raw,
        &k_state,
        &layer.attn_k_conv,
        k_dyn.as_ref(),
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
        v_dyn.as_ref(),
        &v_conv_out,
        batch,
        nkv,
        hd,
        k_conv,
        true,
        v_res_scale,
    );

    // L2-clip Q, K, R; weightless V-RMSNorm
    let q_clipped = dev.empty_f32(batch * nh * hd);
    let k_clipped = dev.empty_f32(batch * kv_dim);
    let v_normed = dev.empty_f32(batch * kv_dim);
    norm::l2_clip_rows(
        dev,
        &scratch.q,
        layer.attn_q_clip.as_ref(),
        &q_clipped,
        batch * nh,
        hd,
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

    let r_raw = dev.empty_f32(batch * nh * ink.n_rel);
    layer.attn_rel.linear(
        dev,
        &normed_inputs[0],
        &r_raw,
        &scratch.partial_scratch,
        batch,
    );
    let r_clipped = dev.empty_f32(batch * nh * ink.n_rel);
    norm::l2_clip_rows(
        dev,
        &r_raw,
        layer.attn_rel_clip.as_ref(),
        &r_clipped,
        batch * nh,
        ink.n_rel,
        ink.rel_clip,
        eps,
    );

    if !layer.is_swa {
        // Multiply Q and R by log-position scale tau 100% on GPU
        scale_rows_by_vec(dev, &q_clipped, tau_gpu, batch, nh * hd);
        scale_rows_by_vec(dev, &r_clipped, tau_gpu, batch, nh * ink.n_rel);
    }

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

    let sink_logits = dev.empty_f32(batch * nh);
    layer.attn_sink_proj.linear(
        dev,
        &normed_inputs[0],
        &sink_logits,
        &scratch.partial_scratch,
        batch,
    );

    let win = if layer.is_swa {
        cfg.frontier.sliding_window
    } else {
        0
    };
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    attention::relpos_flash_attention(
        dev,
        &q_clipped,
        &r_clipped,
        &layer.attn_rel_bias,
        &sink_logits,
        &seq.gpu_table,
        &kv.k_layers[visit_idx],
        &kv.v_layers[visit_idx],
        &scratch.attn_out,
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

    let attn_gate = dev.empty_f32(batch * nh * hd);
    layer.wqkv_gate.linear(
        dev,
        &normed_inputs[0],
        &attn_gate,
        &scratch.partial_scratch,
        batch,
    );
    activation::sigmoid_mul(
        dev,
        &scratch.attn_out,
        &attn_gate,
        &scratch.attn_out,
        batch * nh * hd,
    );
    layer.wo.linear(
        dev,
        &scratch.attn_out,
        &scratch.x,
        &scratch.partial_scratch,
        batch,
    );

    let post_state = seq
        .conv_states
        .entry(conv_slot_base + 2)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    let attn_post_out = dev.empty_f32(batch * h);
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
        blocks.push(cur_gpu);
    } else {
        add_inplace(dev, &attn_post_out, &cur_gpu, batch * h);
    }

    // FFN Block Attention Residual + Optional Loop Control + SiTU MoE + Post ShortConv (100% GPU)
    let ffn_inp = attn_post_out;
    let ffn_mixed = blocks.mix(dev, &ffn_inp, &layer.ffn_res_query, 1, batch, h, eps);
    let ffn_ctrl = if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt) {
        let m_buf = dev.empty_f32(batch * h);
        copy_slice(dev, msgs, &m_buf, 3 * batch * h, 0, batch * h);
        gpu_loop_control(
            dev,
            &ffn_mixed,
            &m_buf,
            &lc.ctrl_down[3],
            &lc.ctrl_gain[3],
            &lc.ctrl_forget[3],
            batch,
            h,
            eps,
            &scratch.partial_scratch,
        )
    } else {
        ffn_mixed
    };
    norm::rms_norm(
        dev,
        &ffn_ctrl,
        &layer.ffn_norm,
        &scratch.normed,
        batch,
        h,
        eps,
    );
    let moe_raw = dev.empty_f32(batch * h);
    let ffn_in = scratch.normed.clone();
    crate::arch::gpu_forward_ffn(
        dev, cfg, &layer.ffn, &ffn_in, None, &moe_raw, batch, scratch,
    )?;

    let ffn_state = seq
        .conv_states
        .entry(conv_slot_base + 3)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    let ffn_conv_out = dev.empty_f32(batch * h);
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
    gpu_forward_inkling2_into_scratch(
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
    )?;
    let out_v = cfg.frontier.inkling2.vocab_unpadded.min(cfg.vocab_size);
    Ok(dev.read_f32(&scratch.logits)?[..out_v].to_vec())
}

pub(crate) fn gpu_forward_inkling2_into_scratch(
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
) -> Result<()> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let tok_buf = dev.create_u32(tokens);
    let raw_emb = dev.empty_f32(batch * h);
    token_embd.embed_gather(dev, &tok_buf, &raw_emb, batch);
    let mut cur = dev.empty_f32(batch * h);
    norm::rms_norm(dev, &raw_emb, &weights.tok_norm, &cur, batch, h, eps);

    let tau_host: Vec<f32> = (0..batch)
        .map(|b| {
            let p = (start_pos + b + 1) as f32;
            1.0 + ink.tau_alpha * (p / ink.tau_floor.max(1.0)).max(1.0).ln()
        })
        .collect();
    let tau_gpu = dev.create_f32(&tau_host);

    let mut blocks = DepthBank::default();
    let is_loop = ink.n_passes > 1 && ink.core_end > ink.core_start;
    let mut visit = 0usize;

    if !is_loop {
        for (l, layer_w) in weights.layers.iter().enumerate().take(cfg.n_layers) {
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit,
                l,
                cur,
                &mut blocks,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
            )?;
            visit += 1;
        }
    } else {
        for (l, layer_w) in weights.layers.iter().enumerate().take(ink.core_start) {
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit,
                l,
                cur,
                &mut blocks,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
            )?;
            visit += 1;
        }
        let prelude_cur = cur.clone();
        let prelude_len = blocks.blocks.len();
        for pass in 0..ink.n_passes {
            // All message queries in a pass use the same prior-pass states.
            let previous = if pass > 0 {
                let mut bank = DepthBank {
                    blocks: blocks.blocks.get(prelude_len + 1..).unwrap_or(&[]).to_vec(),
                    flat: None,
                };
                let flat = bank.prepare(dev, &cur, batch * h);
                cur = prelude_cur.clone();
                blocks.blocks.truncate(prelude_len);
                blocks.flat = None;
                Some((flat, bank.blocks.len() + 1))
            } else {
                None
            };
            for ip in ink.core_start..ink.core_end {
                let lc = &weights.loop_ctrls[ip - ink.core_start];
                let msgs = previous.as_ref().map(|(flat, count)| {
                    let out = dev.empty_f32(4 * batch * h);
                    hyperconn::depth_mix(dev, flat, &lc.msg_query, &out, *count, 4, batch, h, eps);
                    out
                });
                cur = gpu_inkling2_visit(
                    dev,
                    cfg,
                    &weights.layers[ip],
                    visit,
                    ip,
                    cur,
                    &mut blocks,
                    msgs.as_ref(),
                    if pass > 0 { Some(lc) } else { None },
                    &tau_gpu,
                    kv,
                    seq,
                    start_pos,
                    batch,
                    scratch,
                )?;
                visit += 1;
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
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
            )?;
            visit += 1;
        }
    }

    let final_cur = if let Some(orq) = &weights.output_res_query {
        blocks.mix(dev, &cur, orq, 1, batch, h, eps)
    } else {
        cur
    };
    let last_h = dev.empty_f32(h);
    copy_slice(dev, &final_cur, &last_h, (batch - 1) * h, 0, h);
    norm::rms_norm(dev, &last_h, output_norm, &scratch.normed, 1, h, eps);
    output_head.linear(
        dev,
        &scratch.normed,
        &scratch.logits,
        &scratch.partial_scratch,
        1,
    );
    let valid = ink.vocab_unpadded.min(cfg.vocab_size);
    if valid < cfg.vocab_size || cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_masked(
            dev,
            &scratch.logits,
            cfg.vocab_size,
            valid,
            cfg.frontier.final_logit_softcap,
        );
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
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
                let sc: Vec<f32> = (p0..=t)
                    .map(|p| {
                        let kr = &k[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd];
                        let qk = qh.iter().zip(kr.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        let dist = t - p;
                        let rb = if dist < ink.rel_extent - 1 {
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
