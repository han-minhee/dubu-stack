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
