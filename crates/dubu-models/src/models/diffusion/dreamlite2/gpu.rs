use std::sync::Arc;

use anyhow::{Result, ensure};

use super::cpu::{
    DreamLite2BlockWeights, DreamLite2HostModel, build_dreamlite2_3d_mrope_tables, conv2d_1x1_cpu,
    dreamlite2_elu_linear_attention_cpu, gelu_exact, layer_norm_rows,
};
use super::{DreamLite2Config, DreamLite2Variant};
use crate::models::WeightMatrix;
use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuLinearBacking, GpuWeightFormat, bidirectional_attention_gpu,
    forward_shared_input, rms_norm_rotary_tables_inplace_gpu,
};
use crate::models::diffusion::teacache::{TeaCacheConfig, TeaCacheGpuState};
use crate::models::npu_bridge::diffusion::{
    prewarm_diffusion_f32_weights, try_diffusion_linear_f32_npu,
};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_npu::npu::NpuSession;

struct GpuDreamLite2Block {
    use_full_attention: bool,
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    norm_q_cpu: Vec<f32>,
    norm_k_cpu: Vec<f32>,
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    cross_norm_q: GpuBuffer,
    cross_norm_k: GpuBuffer,
    cross_q: GpuLinear,
    cross_k: GpuLinear,
    cross_v: GpuLinear,
    cross_out: GpuLinear,
    ff_fc1: GpuLinear,
    ff_fc2: GpuLinear,
    scale_shift_table: Vec<f32>,
}

fn raw_f32_weight(lin: &GpuLinear) -> Option<&GpuBuffer> {
    match &lin.backing {
        GpuLinearBacking::Matrix(WeightMatrix::F32 { buf, .. }) => Some(buf),
        _ => None,
    }
}

/// CubeCL GPU + optional NPU-bridged executor for `ByteDance/DreamLite2`.
pub struct DreamLite2GpuModel {
    dev: Arc<Device>,
    pub config: DreamLite2Config,
    pub format: GpuWeightFormat,
    host_cond: DreamLite2HostModel,
    blocks: Vec<GpuDreamLite2Block>,
    teacache: Option<TeaCacheGpuState>,
}

impl DreamLite2GpuModel {
    /// Upload a `DreamLite2HostModel` to GPU using `format` (`F32`, `F16`, `BF16`, `W8A8`, `FP8`, `Q8_0`).
    pub fn from_host(
        dev: Arc<Device>,
        host: &DreamLite2HostModel,
        format: GpuWeightFormat,
    ) -> Result<Self> {
        let cfg = &host.config;
        let h = cfg.hidden_size();
        let ch = cfg.cross_attention_dim();
        let mlp = cfg.mlp_hidden_size();
        let up_lin =
            |out_d: usize, in_d: usize, w: &[f32], b: Option<&[f32]>| -> Result<GpuLinear> {
                GpuLinear::from_f32(&dev, out_d, in_d, w, b, format)
            };
        let upload_blk = |b: &DreamLite2BlockWeights| -> Result<GpuDreamLite2Block> {
            Ok(GpuDreamLite2Block {
                use_full_attention: b.use_full_attention,
                norm_q: dev.create_f32(&b.norm_q),
                norm_k: dev.create_f32(&b.norm_k),
                norm_q_cpu: b.norm_q.clone(),
                norm_k_cpu: b.norm_k.clone(),
                to_q: up_lin(h, h, &b.to_q, None)?,
                to_k: up_lin(h, h, &b.to_k, None)?,
                to_v: up_lin(h, h, &b.to_v, None)?,
                to_out: up_lin(h, h, &b.to_out_w, Some(&b.to_out_b))?,
                cross_norm_q: dev.create_f32(&b.cross_norm_q),
                cross_norm_k: dev.create_f32(&b.cross_norm_k),
                cross_q: up_lin(ch, h, &b.cross_q_w, Some(&b.cross_q_b))?,
                cross_k: up_lin(ch, h, &b.cross_k_w, Some(&b.cross_k_b))?,
                cross_v: up_lin(ch, h, &b.cross_v_w, Some(&b.cross_v_b))?,
                cross_out: up_lin(h, ch, &b.cross_out_w, Some(&b.cross_out_b))?,
                ff_fc1: up_lin(mlp, h, &b.ff_fc1_w, Some(&b.ff_fc1_b))?,
                ff_fc2: up_lin(h, mlp, &b.ff_fc2_w, Some(&b.ff_fc2_b))?,
                scale_shift_table: b.scale_shift_table.clone(),
            })
        };

        let mut blocks = Vec::with_capacity(host.blocks.len());
        for b in &host.blocks {
            blocks.push(upload_blk(b)?);
        }
        let teacache = if matches!(cfg.variant, DreamLite2Variant::Base) {
            Some(TeaCacheGpuState::new(TeaCacheConfig::balanced()))
        } else {
            None
        };
        Ok(Self {
            dev,
            config: cfg.clone(),
            format,
            host_cond: host.clone(),
            blocks,
            teacache,
        })
    }

    pub fn set_teacache(&mut self, cfg: TeaCacheConfig) {
        self.teacache = if cfg.is_active() {
            Some(TeaCacheGpuState::new(cfg))
        } else {
            None
        };
    }

    pub fn has_teacache(&self) -> bool {
        self.teacache.is_some()
    }

    /// Pre-warm F32 linear projection matrices into an active `NpuSession` weight cache.
    pub fn prewarm_npu(&self, npu: &NpuSession) -> usize {
        let mut list: Vec<(&GpuBuffer, usize, usize)> = Vec::new();
        for blk in &self.blocks {
            for lin in [
                &blk.to_q,
                &blk.to_k,
                &blk.to_v,
                &blk.to_out,
                &blk.cross_q,
                &blk.cross_k,
                &blk.cross_v,
                &blk.cross_out,
                &blk.ff_fc1,
                &blk.ff_fc2,
            ] {
                if let Some(buf) = raw_f32_weight(lin) {
                    list.push((buf, lin.out_dim, lin.in_dim));
                }
            }
        }
        prewarm_diffusion_f32_weights(&self.dev, npu, &list)
    }

    fn run_linear(
        &self,
        lin: &GpuLinear,
        x: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        scratch: &GpuGemmScratch,
        npu: Option<&NpuSession>,
    ) {
        if lin.bias.is_none()
            && let Some(w_buf) = raw_f32_weight(lin)
            && try_diffusion_linear_f32_npu(
                &self.dev,
                npu,
                w_buf,
                x,
                out,
                batch,
                lin.out_dim,
                lin.in_dim,
            )
        {
            return;
        }
        lin.forward(&self.dev, x, out, scratch, batch);
    }

    pub fn forward_host(
        &self,
        latent: &[f32],
        height: usize,
        width: usize,
        sigma: f32,
        caption: &[f32],
        t_index: usize,
    ) -> Result<Vec<f32>> {
        self.forward_host_with_npu(latent, height, width, sigma, caption, t_index, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_with_npu(
        &self,
        latent: &[f32],
        height: usize,
        width: usize,
        sigma: f32,
        caption: &[f32],
        t_index: usize,
        npu: Option<&NpuSession>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let hw = height * width;
        ensure!(
            latent.len() == cfg.in_channels * hw,
            "latent length mismatch"
        );
        let h = cfg.hidden_size();
        let ch = cfg.cross_attention_dim();
        let mlp = cfg.mlp_hidden_size();
        let dw = cfg.down_width;
        let (temb, tmod, ctx_cpu) = self.host_cond.compute_conditioning(sigma, caption);
        let ctx_len = ctx_cpu.len() / h;
        let ctx_gpu = self.dev.create_f32(&ctx_cpu);
        let (cos_tbl, sin_tbl) = build_dreamlite2_3d_mrope_tables(
            height,
            width,
            t_index,
            cfg.attention_head_dim,
            cfg.rope_axes_dim,
            cfg.rope_theta,
        );
        let cos_gpu = self.dev.create_f32(&cos_tbl);
        let sin_gpu = self.dev.create_f32(&sin_tbl);

        let embedded = conv2d_1x1_cpu(
            latent,
            cfg.in_channels,
            h,
            height,
            width,
            &self.host_cond.patch_embed_w,
            &self.host_cond.patch_embed_b,
        );
        let mut x_tokens = vec![0.0f32; hw * h];
        for p in 0..hw {
            for c in 0..h {
                x_tokens[p * h + c] = embedded[c * hw + p];
            }
        }
        if dw <= h && !self.host_cond.down_blocks.is_empty() {
            let mut stem = vec![0.0f32; dw * hw];
            for c in 0..dw {
                stem[c * hw..(c + 1) * hw].copy_from_slice(&embedded[c * hw..(c + 1) * hw]);
            }
            for cn in &self.host_cond.down_blocks {
                stem = self.host_cond.run_convnext(cn, &stem, height, width, &temb);
            }
            for p in 0..hw {
                for c in 0..dw {
                    x_tokens[p * h + c] = stem[c * hw + p];
                }
            }
        }

        let max_d = h.max(ch).max(mlp);
        let max_seq = hw.max(ctx_len);
        let scratch = GpuGemmScratch::new(&self.dev, max_seq, max_d, max_d);
        let q_buf = self.dev.empty_f32(hw * h);
        let k_buf = self.dev.empty_f32(hw * h);
        let v_buf = self.dev.empty_f32(hw * h);
        let attn_buf = self.dev.empty_f32(hw * h);
        let o_buf = self.dev.empty_f32(hw * h);
        let cq_buf = self.dev.empty_f32(hw * ch);
        let ck_buf = self.dev.empty_f32(ctx_len * ch);
        let cv_buf = self.dev.empty_f32(ctx_len * ch);
        let ca_buf = self.dev.empty_f32(hw * ch);
        let tmp_norm = self.dev.empty_f32(max_seq * h.max(ch));
        let ff1_buf = self.dev.empty_f32(hw * mlp);
        let ff2_buf = self.dev.empty_f32(hw * h);
        let zero_cos = self
            .dev
            .create_f32(&vec![1.0f32; max_seq * cfg.cross_attention_head_dim]);
        let zero_sin = self.dev.zeros_f32(max_seq * cfg.cross_attention_head_dim);
        let self_scale = (cfg.attention_head_dim as f32).sqrt().recip();
        let cross_scale = (cfg.cross_attention_head_dim as f32).sqrt().recip();

        for blk in &self.blocks {
            let mod_v =
                |slot: usize, c: usize| blk.scale_shift_table[slot * h + c] + tmod[slot * h + c];
            let n1 = layer_norm_rows(&x_tokens, hw, h, None, None, cfg.norm_eps);
            let mut x1 = vec![0.0f32; hw * h];
            for p in 0..hw {
                for c in 0..h {
                    x1[p * h + c] = n1[p * h + c] * (1.0 + mod_v(1, c)) + mod_v(0, c);
                }
            }
            let x1_gpu = self.dev.create_f32(&x1);
            if npu.is_some() {
                self.run_linear(&blk.to_q, &x1_gpu, &q_buf, hw, &scratch, npu);
                self.run_linear(&blk.to_k, &x1_gpu, &k_buf, hw, &scratch, npu);
                self.run_linear(&blk.to_v, &x1_gpu, &v_buf, hw, &scratch, npu);
            } else {
                forward_shared_input(
                    &self.dev,
                    &x1_gpu,
                    &[
                        (&blk.to_q, &q_buf),
                        (&blk.to_k, &k_buf),
                        (&blk.to_v, &v_buf),
                    ],
                    &scratch,
                    hw,
                );
            }
            let attn_host = if blk.use_full_attention {
                rms_norm_rotary_tables_inplace_gpu(
                    &self.dev,
                    &q_buf,
                    &blk.norm_q,
                    &cos_gpu,
                    &sin_gpu,
                    &tmp_norm,
                    hw,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    cfg.norm_eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    &self.dev,
                    &k_buf,
                    &blk.norm_k,
                    &cos_gpu,
                    &sin_gpu,
                    &tmp_norm,
                    hw,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    cfg.norm_eps,
                );
                bidirectional_attention_gpu(
                    &self.dev,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    &attn_buf,
                    hw,
                    hw,
                    cfg.num_attention_heads,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    self_scale,
                );
                self.run_linear(&blk.to_out, &attn_buf, &o_buf, hw, &scratch, npu);
                self.dev.read_f32(&o_buf)?
            } else {
                // O(N) ELU(x)+1 linear attention (avoids [H, N, N] matrix).
                let qh = self.dev.read_f32(&q_buf)?;
                let kh = self.dev.read_f32(&k_buf)?;
                let vh = self.dev.read_f32(&v_buf)?;
                let lin_out = dreamlite2_elu_linear_attention_cpu(
                    &qh,
                    &kh,
                    &vh,
                    &blk.norm_q_cpu,
                    &blk.norm_k_cpu,
                    &cos_tbl,
                    &sin_tbl,
                    hw,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    cfg.norm_eps,
                );
                let lin_gpu = self.dev.create_f32(&lin_out);
                self.run_linear(&blk.to_out, &lin_gpu, &o_buf, hw, &scratch, npu);
                self.dev.read_f32(&o_buf)?
            };
            for p in 0..hw {
                for c in 0..h {
                    x_tokens[p * h + c] += mod_v(2, c) * attn_host[p * h + c];
                }
            }

            // Cross-attention on GPU
            let cur_gpu = self.dev.create_f32(&x_tokens);
            self.run_linear(&blk.cross_q, &cur_gpu, &cq_buf, hw, &scratch, npu);
            self.run_linear(&blk.cross_k, &ctx_gpu, &ck_buf, ctx_len, &scratch, npu);
            self.run_linear(&blk.cross_v, &ctx_gpu, &cv_buf, ctx_len, &scratch, npu);

            rms_norm_rotary_tables_inplace_gpu(
                &self.dev,
                &cq_buf,
                &blk.cross_norm_q,
                &zero_cos,
                &zero_sin,
                &tmp_norm,
                hw,
                cfg.num_cross_attention_heads,
                cfg.cross_attention_head_dim,
                cfg.norm_eps,
            );
            rms_norm_rotary_tables_inplace_gpu(
                &self.dev,
                &ck_buf,
                &blk.cross_norm_k,
                &zero_cos,
                &zero_sin,
                &tmp_norm,
                ctx_len,
                cfg.num_cross_attention_heads,
                cfg.cross_attention_head_dim,
                cfg.norm_eps,
            );
            bidirectional_attention_gpu(
                &self.dev,
                &cq_buf,
                &ck_buf,
                &cv_buf,
                &ca_buf,
                hw,
                ctx_len,
                cfg.num_cross_attention_heads,
                cfg.num_cross_attention_heads,
                cfg.cross_attention_head_dim,
                cross_scale,
            );
            self.run_linear(&blk.cross_out, &ca_buf, &o_buf, hw, &scratch, npu);
            let ca_host = self.dev.read_f32(&o_buf)?;
            for i in 0..x_tokens.len() {
                x_tokens[i] += ca_host[i];
            }

            // Modulated norm + FFN
            let n2 = layer_norm_rows(&x_tokens, hw, h, None, None, cfg.norm_eps);
            let mut x2 = vec![0.0f32; hw * h];
            for p in 0..hw {
                for c in 0..h {
                    x2[p * h + c] = n2[p * h + c] * (1.0 + mod_v(4, c)) + mod_v(3, c);
                }
            }
            let x2_gpu = self.dev.create_f32(&x2);
            self.run_linear(&blk.ff_fc1, &x2_gpu, &ff1_buf, hw, &scratch, npu);
            let mut ff1_h = self.dev.read_f32(&ff1_buf)?;
            for v in &mut ff1_h {
                *v = gelu_exact(*v);
            }
            let ff1_act = self.dev.create_f32(&ff1_h);
            self.run_linear(&blk.ff_fc2, &ff1_act, &ff2_buf, hw, &scratch, npu);
            let ff2_h = self.dev.read_f32(&ff2_buf)?;
            for p in 0..hw {
                for c in 0..h {
                    x_tokens[p * h + c] += mod_v(5, c) * ff2_h[p * h + c];
                }
            }
        }

        let mut out_nchw = vec![0.0f32; h * hw];
        for p in 0..hw {
            for c in 0..h {
                out_nchw[c * hw + p] = x_tokens[p * h + c];
            }
        }
        if dw <= h && !self.host_cond.up_blocks.is_empty() {
            let mut tail = vec![0.0f32; dw * hw];
            for c in 0..dw {
                tail[c * hw..(c + 1) * hw].copy_from_slice(&out_nchw[c * hw..(c + 1) * hw]);
            }
            for cn in &self.host_cond.up_blocks {
                tail = self.host_cond.run_convnext(cn, &tail, height, width, &temb);
            }
            for c in 0..dw {
                out_nchw[c * hw..(c + 1) * hw].copy_from_slice(&tail[c * hw..(c + 1) * hw]);
            }
        }
        Ok(conv2d_1x1_cpu(
            &out_nchw,
            h,
            cfg.out_channels,
            height,
            width,
            &self.host_cond.unpatch_w,
            &self.host_cond.unpatch_b,
        ))
    }
}
