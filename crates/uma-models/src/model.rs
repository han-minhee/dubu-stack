#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use cubecl::prelude::*;
use uma_kernels::{GpuBuffer, UmaDevice, activation, attention, norm, rope, sampling};
use uma_kv::{PagedKvCache, SequenceKv};

use crate::config::{ModelConfig, Result};
use crate::scratch::ExecutionScratch;
use crate::weights::{FfnWeights, LoadOptions, ModelWeightsVariant, TransformerWeights};

#[cube(launch_unchecked)]
fn add_bias_rows_kernel(buf: &mut [f32], bias: &[f32], cols: u32, batch: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let total = (batch as usize) * cols_u;
    if idx < total {
        buf[idx] = buf[idx] + bias[idx % cols_u];
    }
}

#[cube(launch_unchecked)]
fn add_residual_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = dst[idx] + src[idx];
    }
}

#[cube(launch_unchecked)]
fn slice_last_row_kernel(src: &[f32], dst: &mut [f32], last_row: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    if idx < cols_u {
        dst[idx] = src[(last_row as usize) * cols_u + idx];
    }
}

#[cube(launch_unchecked)]
fn mean_pool_rows_kernel(src: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
    let col = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    if col < cols_u {
        let mut sum = 0.0f32;
        for b in 0..batch_u {
            sum += src[b * cols_u + col];
        }
        dst[col] = sum / f32::cast_from(batch);
    }
}

fn add_bias_rows(dev: &UmaDevice, buf: &GpuBuffer, bias: &GpuBuffer, batch: usize, cols: usize) {
    let total = batch * cols;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        add_bias_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            bias.as_arg(),
            cols as u32,
            batch as u32,
        );
    }
    dev.record_launch();
}

fn add_residual(dev: &UmaDevice, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        add_residual_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            dst.as_arg(),
            src.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

/// Complete Transformer model running end-to-end on CubeCL UMA kernels.
pub struct TransformerModel {
    pub dev: UmaDevice,
    pub config: ModelConfig,
    pub weights: TransformerWeights,
}

impl TransformerModel {
    pub fn from_gguf(
        dev: UmaDevice,
        gguf: &uma_gguf::GgufFile,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let config = ModelConfig::from_gguf(gguf)?;
        let weights = TransformerWeights::load(&dev, gguf, &config, opts)?;
        Ok(Self {
            dev,
            config,
            weights,
        })
    }

    /// Approximate bytes streamed from UMA RAM per generated token (for bandwidth telemetry).
    pub fn bytes_per_decode_token(&self) -> u64 {
        let mut total = match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                let mut t = 0u64;
                for l in &self.weights.layers {
                    t += l.q_proj.gpu_bytes()
                        + l.k_proj.gpu_bytes()
                        + l.v_proj.gpu_bytes()
                        + l.o_proj.gpu_bytes();
                    match &l.ffn {
                        FfnWeights::Dense { gate, up, down } => {
                            t += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
                        }
                        FfnWeights::Moe { router, experts } => {
                            t += router.gpu_bytes();
                            if let Some(ex) = experts.first() {
                                let per_expert =
                                    ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes();
                                t += per_expert * (self.config.n_experts_used as u64);
                            }
                        }
                    }
                }
                t
            }
            ModelWeightsVariant::Qwen4(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::Gemma4(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::DeepSeekV41(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::Inkling2(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::MiniMaxM3(w) => w.gpu_bytes(self.config.n_experts_used),
        };
        total += self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd)
            .gpu_bytes();
        total
    }

    fn run_layers(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let batch = tokens.len();
        assert!(batch > 0 && batch <= scratch.max_batch);
        kv.ensure_capacity(&self.dev, seq, start_pos + batch)?;

        let token_buf = self.dev.create_u32(tokens);
        self.weights
            .token_embd
            .embed_gather(&self.dev, &token_buf, &scratch.residual, batch);

        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let kv_q8 = kv.config.dtype.is_q8();
        let block_size = kv.config.block_size;
        let row_stride_u32 = kv.row_stride_u32;

        for (l_idx, layer) in self.weights.layers.iter().enumerate() {
            // 1. Attention RMSNorm
            norm::rms_norm(
                &self.dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );

            // 2. Q, K, V projections
            layer.q_proj.linear(
                &self.dev,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                batch,
            );
            layer.k_proj.linear(
                &self.dev,
                &scratch.normed,
                &scratch.k,
                &scratch.partial_scratch,
                batch,
            );
            layer.v_proj.linear(
                &self.dev,
                &scratch.normed,
                &scratch.v,
                &scratch.partial_scratch,
                batch,
            );

            if let Some(qb) = &layer.q_bias {
                add_bias_rows(&self.dev, &scratch.q, qb, batch, q_dim);
            }
            if let Some(kb) = &layer.k_bias {
                add_bias_rows(&self.dev, &scratch.k, kb, batch, kv_dim);
            }
            if let Some(vb) = &layer.v_bias {
                add_bias_rows(&self.dev, &scratch.v, vb, batch, kv_dim);
            }

            // 3. Fused (optional QK-RMSNorm) + RoPE + KV write
            rope::fused_rope_kv_write(
                &self.dev,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                start_pos,
                batch,
                self.config.n_heads,
                self.config.n_kv_heads,
                self.config.head_dim,
                block_size,
                row_stride_u32,
                self.config.rope_theta,
                eps,
                self.config.rope_neox,
                kv_q8,
            );

            // 4. FlashAttention
            attention::flash_attention(
                &self.dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                start_pos,
                batch,
                self.config.n_heads,
                self.config.n_kv_heads,
                self.config.head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            // 5. O_proj + Fused Residual Add & FFN RMSNorm
            layer.o_proj.linear(
                &self.dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                batch,
            );
            norm::fused_add_rms_norm(
                &self.dev,
                &scratch.residual,
                &scratch.x,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );

            // 6. FFN (Dense SwiGLU or MoE top-k SwiGLU)
            match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    gate.linear(
                        &self.dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        batch,
                    );
                    up.linear(
                        &self.dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        batch,
                    );
                    activation::fused_swiglu(
                        &self.dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * self.config.intermediate_size,
                    );
                    down.linear(
                        &self.dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                    add_residual(&self.dev, &scratch.residual, &scratch.ffn_out, batch * h);
                }
                FfnWeights::Moe { router, experts } => {
                    // Process MoE token-by-token using top-k routed experts.
                    for t in 0..batch {
                        let tok_norm = if batch == 1 {
                            scratch.normed.clone()
                        } else {
                            let tmp = self.dev.empty_f32(h);
                            unsafe {
                                slice_last_row_kernel::launch_unchecked(
                                    &self.dev.client,
                                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                                    CubeDim::new_1d(256),
                                    scratch.normed.as_arg(),
                                    tmp.as_arg(),
                                    t as u32,
                                    h as u32,
                                );
                            }
                            tmp
                        };
                        router.linear(
                            &self.dev,
                            &tok_norm,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        activation::softmax_rows(
                            &self.dev,
                            &scratch.moe_router_logits,
                            &scratch.moe_probs,
                            1,
                            experts.len(),
                        );
                        let probs = self.dev.read_f32(&scratch.moe_probs)?;
                        let mut indexed: Vec<(usize, f32)> =
                            probs.into_iter().enumerate().collect();
                        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let k = self.config.n_experts_used.min(experts.len()).max(1);
                        let weight_sum: f32 =
                            indexed[..k].iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);

                        sampling::zero_f32(&self.dev, &scratch.moe_accum, h);
                        for &(ex_id, raw_w) in &indexed[..k] {
                            let w = raw_w / weight_sum;
                            let ex = &experts[ex_id];
                            ex.gate.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                1,
                            );
                            ex.up.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.up,
                                &scratch.partial_scratch,
                                1,
                            );
                            activation::fused_swiglu(
                                &self.dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                self.config.expert_intermediate_size,
                            );
                            ex.down.linear(
                                &self.dev,
                                &scratch.gate,
                                &scratch.ffn_out,
                                &scratch.partial_scratch,
                                1,
                            );
                            sampling::scale_add_f32(
                                &self.dev,
                                &scratch.moe_accum,
                                &scratch.ffn_out,
                                w,
                                h,
                            );
                        }
                        if batch == 1 {
                            add_residual(&self.dev, &scratch.residual, &scratch.moe_accum, h);
                        } else {
                            // Add into row `t` of residual via host slice update for simplicity.
                            let mut res_host = self.dev.read_f32(&scratch.residual)?;
                            let acc_host = self.dev.read_f32(&scratch.moe_accum)?;
                            for i in 0..h {
                                res_host[t * h + i] += acc_host[i];
                            }
                            scratch.residual = self.dev.create_f32(&res_host);
                        }
                    }
                }
            }
        }

        seq.seq_len = start_pos + batch;
        Ok(())
    }

    /// Run transformer forward pass and compute `logits` on GPU for the last token in `tokens`.
    pub fn forward_logits_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {}
            ModelWeightsVariant::Qwen4(w) => {
                let (logits, _) = crate::arch::qwen4::gpu_forward_qwen4(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )?;
                let up = self.dev.create_f32(&logits);
                crate::arch::copy_slice(&self.dev, &up, &scratch.logits, 0, 0, logits.len());
                return Ok(());
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_into_scratch(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )?;
                return Ok(());
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                let logits = crate::arch::deepseek41::gpu_forward_deepseek41(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )?;
                let up = self.dev.create_f32(&logits);
                crate::arch::copy_slice(&self.dev, &up, &scratch.logits, 0, 0, logits.len());
                return Ok(());
            }
            ModelWeightsVariant::Inkling2(w) => {
                let mut logits = crate::arch::inkling2::gpu_forward_inkling2(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )?;
                logits.resize(self.config.vocab_size, -1.0e30);
                let up = self.dev.create_f32(&logits);
                crate::arch::copy_slice(&self.dev, &up, &scratch.logits, 0, 0, logits.len());
                return Ok(());
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                let logits = crate::arch::minimax_m3::gpu_forward_minimax_m3(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )?;
                let up = self.dev.create_f32(&logits);
                crate::arch::copy_slice(&self.dev, &up, &scratch.logits, 0, 0, logits.len());
                return Ok(());
            }
        }

        let batch = tokens.len();
        self.run_layers(tokens, kv, seq, start_pos, scratch)?;

        let h = self.config.hidden_size;
        if batch == 1 {
            norm::rms_norm(
                &self.dev,
                &scratch.residual,
                &self.weights.output_norm,
                &scratch.normed,
                1,
                h,
                self.config.rms_norm_eps,
            );
        } else {
            // Extract last token row from residual into `x[0..h]`, then RMSNorm -> `normed[0..h]`.
            unsafe {
                slice_last_row_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                    CubeDim::new_1d(256),
                    scratch.residual.as_arg(),
                    scratch.x.as_arg(),
                    (batch - 1) as u32,
                    h as u32,
                );
            }
            self.dev.record_launch();
            norm::rms_norm(
                &self.dev,
                &scratch.x,
                &self.weights.output_norm,
                &scratch.normed,
                1,
                h,
                self.config.rms_norm_eps,
            );
        }

        lm_head.linear(
            &self.dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
        Ok(())
    }

    /// Run Qwen 4 forward pass returning `(logits, last_hc_stream_state)` for Multi-Token Prediction.
    pub fn forward_qwen4_with_mtp_state(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Err(crate::config::ModelError::Unsupported(
                "forward_qwen4_with_mtp_state requires a Qwen4 model".into(),
            ));
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        crate::arch::qwen4::gpu_forward_qwen4(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
        )
    }

    /// Run Qwen 4's embedded MTP (Multi-Token Prediction) head on `next_token` + `prev_hc_streams`.
    pub fn forward_mtp_logits_gpu(
        &self,
        next_token: u32,
        prev_hc_streams: &[f32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Err(crate::config::ModelError::Unsupported(
                "MTP head is currently implemented for Qwen4".into(),
            ));
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        crate::arch::qwen4::gpu_forward_qwen4_mtp(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            lm_head,
            next_token,
            prev_hc_streams,
            kv,
            seq,
            pos,
            scratch,
        )
    }

    /// Greedy next token ID via GPU argmax (only 4 bytes transferred back from UMA!).
    pub fn argmax_next_token(&self, scratch: &ExecutionScratch) -> Result<u32> {
        sampling::argmax_f32(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_out,
            self.config.vocab_size,
        );
        let id = self.dev.read_u32(&scratch.argmax_out)?;
        Ok(id[0])
    }

    pub fn read_logits(&self, scratch: &ExecutionScratch) -> Result<Vec<f32>> {
        Ok(self.dev.read_f32(&scratch.logits)?)
    }

    /// Synchronized per-operator GPU batch profile for supported frontier architectures (Gemma 4).
    pub fn profile_gemma4_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::gemma4::Gemma4DecodeProfile>> {
        let ModelWeightsVariant::Gemma4(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let prof = crate::arch::gemma4::gpu_profile_gemma4_batch(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            &self.weights.output_norm,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for supported frontier architectures (Gemma 4).
    pub fn profile_gemma4_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::gemma4::Gemma4DecodeProfile>> {
        self.profile_gemma4_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Compute L2-normalized mean-pooled embedding for `/v1/embeddings`.
    pub fn forward_embeddings(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<f32>> {
        let batch = tokens.len();
        self.run_layers(tokens, kv, seq, 0, scratch)?;
        let h = self.config.hidden_size;
        norm::rms_norm(
            &self.dev,
            &scratch.residual,
            &self.weights.output_norm,
            &scratch.normed,
            batch,
            h,
            self.config.rms_norm_eps,
        );
        unsafe {
            mean_pool_rows_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                CubeDim::new_1d(256),
                scratch.normed.as_arg(),
                scratch.x.as_arg(),
                batch as u32,
                h as u32,
            );
        }
        self.dev.record_launch();
        let mut emb = self.dev.read_f32(&scratch.x)?[..h].to_vec();
        let norm_val = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm_val > 0.0 {
            for v in &mut emb {
                *v /= norm_val;
            }
        }
        Ok(emb)
    }
}
