use super::super::*;

use crate::kernels::gemm::{Q4kPrefillModel, Q4kPrefillModelGuard, Q4kPrefillProj, Q4kPrefillSite};
use crate::kernels::{GpuBuffer, activation, attention, norm, rope, sampling};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::config::{ModelArch, Result};
use crate::models::lora::{LoraAdapter, LoraDtype, LoraExecMode, LoraRuntimeContext};
use crate::models::scope::{ScopedForwardOptions, ScopedForwardOutput, ScopedRunControl};
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::{FfnWeights, ModelWeightsVariant};

impl TransformerModel {
    pub(super) fn run_layers(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let _q4k_model = Q4kPrefillModelGuard::enter(Q4kPrefillModel::from_gemma4(
            self.config.arch == ModelArch::Gemma4,
        ));
        let batch = tokens.len();
        assert!(batch > 0 && batch <= scratch.max_batch);
        kv.ensure_capacity(&self.dev, seq, start_pos + batch)?;

        self.weights
            .token_embd
            .embed_gather_tokens(&self.dev, tokens, &scratch.residual);

        if kv.config.dtype.uses_fwht() {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "Standard architecture does not support rotated KV dtype {:?}; use f16 or q8",
                kv.config.dtype
            )));
        }
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let kv_q8 = kv.config.dtype.is_q8();
        let block_size = kv.config.block_size;
        let row_stride_u32 = kv.row_stride_u32;
        let npu_ref = self
            .npu
            .as_deref()
            .filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());
        let batch_sync_stride = self.dev.effective_periodic_batch_sync_stride();
        let mut attn_norm_ready = false;

        for (local_l_idx, layer) in self.weights.layers.iter().enumerate() {
            let l_idx = self.weights.layer_offset + local_l_idx;
            // 1. Attention RMSNorm (skipped when fused with previous layer's post-FFN residual add)
            if !attn_norm_ready {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            attn_norm_ready = false;

            // 2. Q, K, V projections
            if !try_fused_qk_proj(
                &self.dev,
                &layer.q_proj,
                &layer.k_proj,
                &scratch.normed,
                &scratch.q,
                &scratch.k,
                batch,
                h,
            ) {
                layer.q_proj.linear_q4k_dp4a_prefill_maybe_npu(
                    &self.dev,
                    npu_ref,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnQ),
                );
                layer.k_proj.linear_q4k_dp4a_prefill_maybe_npu(
                    &self.dev,
                    npu_ref,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnK),
                );
            }
            layer.v_proj.linear_q4k_dp4a_prefill_maybe_npu(
                &self.dev,
                npu_ref,
                &scratch.normed,
                &scratch.v,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
                Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnV),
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
            attention::flash_attention_with_split(
                &self.dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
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
            layer.o_proj.linear_q4k_dp4a_prefill_maybe_npu(
                &self.dev,
                npu_ref,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
                Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnO),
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
                    if !try_fused_dense_gate_up_swiglu(
                        &self.dev,
                        gate,
                        up,
                        &scratch.normed,
                        &scratch.gate,
                        batch,
                        h,
                    ) {
                        gate.linear_q4k_dp4a_prefill_maybe_npu(
                            &self.dev,
                            npu_ref,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                            Q4kPrefillSite::layer(
                                l_idx,
                                self.config.n_layers,
                                Q4kPrefillProj::FfnGate,
                            ),
                        );
                        up.linear_q4k_dp4a_prefill_maybe_npu(
                            &self.dev,
                            npu_ref,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                            Q4kPrefillSite::layer(
                                l_idx,
                                self.config.n_layers,
                                Q4kPrefillProj::FfnUp,
                            ),
                        );
                        activation::fused_swiglu(
                            &self.dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * self.config.intermediate_size,
                        );
                    }
                    down.linear_q4k_dp4a_prefill_maybe_npu(
                        &self.dev,
                        npu_ref,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                        Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::FfnDown),
                    );
                    if let Some(next_layer) = self.weights.layers.get(local_l_idx + 1) {
                        norm::fused_add_rms_norm(
                            &self.dev,
                            &scratch.residual,
                            &scratch.ffn_out,
                            &next_layer.attn_norm,
                            &scratch.normed,
                            batch,
                            h,
                            eps,
                        );
                        attn_norm_ready = true;
                    } else {
                        add_residual(&self.dev, &scratch.residual, &scratch.ffn_out, batch * h);
                    }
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
                            // Accumulate token row directly on GPU (avoids full residual round-trip).
                            let row_slice = scratch.residual.slice_elems(t * h, h);
                            add_residual(&self.dev, &row_slice, &scratch.moe_accum, h);
                        }
                    }
                }
            }
            if batch > 1
                && let Some(stride) = batch_sync_stride
                && (local_l_idx + 1).is_multiple_of(stride)
            {
                let _ = self.dev.sync();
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
        let lora_ctx = self
            .lora
            .active_default
            .as_deref()
            .and_then(|n| self.lora.get(n))
            .filter(|a| !a.exec_mode.is_merged())
            .map(LoraRuntimeContext::Single);
        self.forward_tokens_gpu_with_lora(tokens, kv, seq, start_pos, scratch, true, lora_ctx)
    }

    pub fn load_lora(
        &mut self,
        path: &std::path::Path,
        name: Option<String>,
        user_scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        let adapter = LoraAdapter::load(&self.dev, path, name, user_scale, mode, dtype)?;
        let adapter_name = adapter.name.clone();
        if mode.is_merged()
            && let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant
        {
            w.merge_lora(&self.dev, &adapter, mode)?;
        }
        self.lora.insert(&self.dev, adapter)?;
        self.lora.active_default = Some(adapter_name.clone());
        Ok(adapter_name)
    }

    pub fn unload_lora(&mut self, name: &str) -> Result<bool> {
        if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant
            && w.merged_lora_name.as_deref() == Some(name)
        {
            w.unmerge_lora();
        }
        Ok(self.lora.remove(&self.dev, name)?.is_some())
    }

    pub fn set_active_lora(
        &mut self,
        name: Option<String>,
        mode: Option<LoraExecMode>,
    ) -> Result<()> {
        if let Some(n) = &name {
            let m = mode
                .unwrap_or_else(|| self.lora.get(n).map_or(LoraExecMode::Auto, |a| a.exec_mode));
            if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant {
                if m.is_merged() {
                    if let Some(ad) = self.lora.get(n) {
                        w.merge_lora(&self.dev, ad, m)?;
                    }
                } else {
                    w.unmerge_lora();
                }
            }
            if let Some(ad) = self.lora.adapters.get_mut(n) {
                ad.exec_mode = m;
            }
        } else if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant {
            w.unmerge_lora();
        }
        self.lora.active_default = name;
        Ok(())
    }

    pub fn forward_tokens_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        compute_logits: bool,
    ) -> Result<()> {
        let lora_ctx = self
            .lora
            .active_default
            .as_deref()
            .and_then(|n| self.lora.get(n))
            .filter(|a| !a.exec_mode.is_merged())
            .map(LoraRuntimeContext::Single);
        self.forward_tokens_gpu_with_lora(
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            compute_logits,
            lora_ctx,
        )
    }

    /// Run transformer forward pass with optional explicit [`LoraRuntimeContext`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_gpu_with_lora(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        compute_logits: bool,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<()> {
        if !compute_logits
            && matches!(
                self.weights.variant,
                ModelWeightsVariant::Standard
                    | ModelWeightsVariant::Qwen4(_)
                    | ModelWeightsVariant::Gemma4(_)
                    | ModelWeightsVariant::Inkling2(_)
                    | ModelWeightsVariant::MiniMaxM3(_)
                    | ModelWeightsVariant::Hy4Flash(_)
                    | ModelWeightsVariant::Ernie55(_)
                    | ModelWeightsVariant::NemoChonk(_)
                    | ModelWeightsVariant::MuseGlimmer(_)
                    | ModelWeightsVariant::Ling3(_)
                    | ModelWeightsVariant::DeepSeekV41(_)
            )
        {
            if lora.is_some()
                && matches!(
                    self.weights.variant,
                    ModelWeightsVariant::Standard
                        | ModelWeightsVariant::Qwen4(_)
                        | ModelWeightsVariant::Gemma4(_)
                        | ModelWeightsVariant::MuseGlimmer(_)
                        | ModelWeightsVariant::NemoChonk(_)
                )
            {
                let opts = ScopedForwardOptions {
                    run_lm_head: false,
                    ..ScopedForwardOptions::default()
                };
                let _ = self
                    .forward_scoped_with_lora(tokens, kv, seq, start_pos, scratch, &opts, lora)?;
                return Ok(());
            }
            let opts = ScopedForwardOptions {
                run_lm_head: false,
                ..ScopedForwardOptions::default()
            };
            let _ = self.forward_scoped(tokens, kv, seq, start_pos, scratch, &opts)?;
            return Ok(());
        }
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                if self.dist.is_some() || lora.is_some() {
                    let opts = ScopedForwardOptions::default();
                    let mut ctrl = ScopedRunControl::new(&opts);
                    return self.forward_standard_scoped(
                        tokens, kv, seq, start_pos, scratch, &mut ctrl, false, None, lora,
                    );
                }
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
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
                    None,
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_into_scratch_with_lora_dist_npu(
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
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                crate::models::arch::deepseek41::gpu_forward_deepseek41_into_scratch_dist_npu(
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
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::models::arch::inkling2::gpu_forward_inkling2_into_scratch_dist_npu(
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
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::models::arch::minimax_m3::gpu_forward_minimax_m3_into_scratch_npu(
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
                    self.dist.as_ref(),
                    None,
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::models::arch::hy4_flash::gpu_forward_hy4_flash_into_scratch_npu(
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
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Ernie55(w) => {
                crate::models::arch::ernie55::gpu_forward_ernie55_into_scratch_dist_npu(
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
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::NemoChonk(w) => {
                crate::models::arch::nemochonk::gpu_forward_nemochonk_into_scratch_with_lora_dist_npu(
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
                    self.dist.as_ref(),
                    lora,
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Ling3(w) => {
                crate::models::arch::ling3::gpu_forward_ling3_into_scratch_dist_npu(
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
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                crate::models::arch::muse_glimmer::gpu_forward_muse_glimmer_into_scratch_with_lora_dist_npu(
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
                    self.dist.as_ref(),
                    lora,
                    compute_logits,
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
        }

        let batch = tokens.len();
        let standard_graph_on = self.dev.recipe_gpu_graph()
            && crate::kernels::cuda::should_enable_standard_gpu_graph(&self.dev);
        let can_graph_standard = batch == 1
            && self.dev.supports_graph_capture()
            && !seq.gpu_graph_disabled
            && self.dist.is_none()
            && standard_graph_on
            && matches!(self.config.head_dim, 64 | 128 | 256)
            && self.dev.plane_size_min == 32
            && self.weights.layers.iter().all(|l| {
                matches!(l.ffn, FfnWeights::Dense { .. })
                    && l.q_bias.is_none()
                    && l.k_bias.is_none()
                    && l.v_bias.is_none()
            });
        if can_graph_standard {
            kv.ensure_capacity(&self.dev, seq, start_pos + 1)?;
            let h = self.config.hidden_size;
            let eps = self.config.rms_norm_eps;
            let kv_q8 = kv.config.dtype.is_q8();
            let block_size = kv.config.block_size;
            let row_stride_u32 = kv.row_stride_u32;
            let need_split = self.config.n_heads * 8 * (self.config.head_dim + 2);
            ExecutionScratch::ensure_gpu_f32(&self.dev, &mut scratch.attn_split_out, need_split);
            let max_in = h
                .max(self.config.q_dim())
                .max(self.config.intermediate_size);
            let use_hip_q8_1 =
                matches!(self.dev.profile.backend_name.as_str(), "rocm-hip" | "cuda")
                    && self.dev.supports_native_dp4a
                    && self.dev.supports_f16
                    && h.is_multiple_of(32);
            if self.dev.supports_f16 && max_in.is_multiple_of(32) {
                scratch.ensure_x_q8_1(&self.dev, 1, max_in);
            }
            seq.sync_gpu_graph_gen(scratch.byte_len());
            self.weights
                .token_embd
                .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
            sampling::write_u32_at(&self.dev, &scratch.step_meta, 0, start_pos as u32);
            let gkey = 0x50000usize | (compute_logits as usize);
            let dev = &self.dev;
            let cfg = &self.config;
            let weights = &self.weights;
            let kv_ref = &*kv;
            let seq_bt = seq.gpu_table.clone();
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                "standard-full",
                gkey,
                |scratch| {
                    let mut attn_norm_ready = false;
                    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
                        let l_idx = weights.layer_offset + local_l_idx;
                        let mut did_qkv = false;
                        if use_hip_q8_1 && !attn_norm_ready {
                            norm::rms_norm_to_q8_1_sums(
                                dev,
                                &scratch.residual,
                                &layer.attn_norm,
                                Some(&scratch.normed),
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                1,
                                h,
                                eps,
                            );
                            did_qkv = try_fused_qkv_proj_q8_1(
                                dev,
                                &layer.q_proj,
                                &layer.k_proj,
                                &layer.v_proj,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                &scratch.q,
                                &scratch.k,
                                &scratch.v,
                                h,
                            );
                        } else if use_hip_q8_1 && attn_norm_ready {
                            crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                dev,
                                &scratch.normed,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                h,
                            );
                            did_qkv = try_fused_qkv_proj_q8_1(
                                dev,
                                &layer.q_proj,
                                &layer.k_proj,
                                &layer.v_proj,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                &scratch.q,
                                &scratch.k,
                                &scratch.v,
                                h,
                            );
                        } else if !attn_norm_ready {
                            norm::rms_norm(
                                dev,
                                &scratch.residual,
                                &layer.attn_norm,
                                &scratch.normed,
                                1,
                                h,
                                eps,
                            );
                        }
                        attn_norm_ready = false;
                        if !did_qkv {
                            if !try_fused_qk_proj(
                                dev,
                                &layer.q_proj,
                                &layer.k_proj,
                                &scratch.normed,
                                &scratch.q,
                                &scratch.k,
                                1,
                                h,
                            ) {
                                layer.q_proj.linear(
                                    dev,
                                    &scratch.normed,
                                    &scratch.q,
                                    &scratch.partial_scratch,
                                    1,
                                );
                                layer.k_proj.linear(
                                    dev,
                                    &scratch.normed,
                                    &scratch.k,
                                    &scratch.partial_scratch,
                                    1,
                                );
                            }
                            layer.v_proj.linear(
                                dev,
                                &scratch.normed,
                                &scratch.v,
                                &scratch.partial_scratch,
                                1,
                            );
                        }
                        rope::fused_rope_kv_write_indirect(
                            dev,
                            &scratch.q,
                            &scratch.k,
                            &scratch.v,
                            layer.q_norm.as_ref(),
                            layer.k_norm.as_ref(),
                            &seq_bt,
                            &scratch.step_meta,
                            &kv_ref.k_layers[l_idx],
                            &kv_ref.v_layers[l_idx],
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            block_size,
                            row_stride_u32,
                            cfg.rope_theta,
                            eps,
                            cfg.rope_neox,
                            kv_q8,
                        );
                        attention::flash_attention_with_split_indirect(
                            dev,
                            &scratch.q,
                            &seq_bt,
                            &scratch.step_meta,
                            &kv_ref.k_layers[l_idx],
                            &kv_ref.v_layers[l_idx],
                            &scratch.attn_out,
                            &scratch.attn_split_out,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            block_size,
                            row_stride_u32,
                            kv_q8,
                        );
                        if use_hip_q8_1 && cfg.q_dim().is_multiple_of(32) {
                            crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                dev,
                                &scratch.attn_out,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                cfg.q_dim(),
                            );
                            if !layer.o_proj.linear_prequantized_q8_1_sums(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                &scratch.x,
                            ) && !layer.o_proj.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x,
                            ) {
                                layer.o_proj.linear(
                                    dev,
                                    &scratch.attn_out,
                                    &scratch.x,
                                    &scratch.partial_scratch,
                                    1,
                                );
                            }
                        } else {
                            layer.o_proj.linear(
                                dev,
                                &scratch.attn_out,
                                &scratch.x,
                                &scratch.partial_scratch,
                                1,
                            );
                        }
                        norm::fused_add_rms_norm(
                            dev,
                            &scratch.residual,
                            &scratch.x,
                            &layer.ffn_norm,
                            &scratch.normed,
                            1,
                            h,
                            eps,
                        );
                        if let FfnWeights::Dense { gate, up, down } = &layer.ffn {
                            let mut did_gu = false;
                            if use_hip_q8_1 {
                                crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                    dev,
                                    &scratch.normed,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    h,
                                );
                                did_gu = try_fused_dense_gate_up_swiglu_q8_1(
                                    dev,
                                    gate,
                                    up,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    h,
                                );
                            }
                            if !did_gu
                                && !try_fused_dense_gate_up_swiglu(
                                    dev,
                                    gate,
                                    up,
                                    &scratch.normed,
                                    &scratch.gate,
                                    1,
                                    h,
                                )
                            {
                                gate.linear(
                                    dev,
                                    &scratch.normed,
                                    &scratch.gate,
                                    &scratch.partial_scratch,
                                    1,
                                );
                                up.linear(
                                    dev,
                                    &scratch.normed,
                                    &scratch.up,
                                    &scratch.partial_scratch,
                                    1,
                                );
                                activation::fused_swiglu(
                                    dev,
                                    &scratch.gate,
                                    &scratch.up,
                                    &scratch.gate,
                                    cfg.intermediate_size,
                                );
                            }
                            if use_hip_q8_1 && cfg.intermediate_size.is_multiple_of(32) {
                                crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                    dev,
                                    &scratch.gate,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    cfg.intermediate_size,
                                );
                                if !down.linear_prequantized_q8_1_sums(
                                    dev,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.ffn_out,
                                ) && !down.linear_prequantized_q8_1(
                                    dev,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.ffn_out,
                                ) {
                                    down.linear(
                                        dev,
                                        &scratch.gate,
                                        &scratch.ffn_out,
                                        &scratch.partial_scratch,
                                        1,
                                    );
                                }
                            } else {
                                down.linear(
                                    dev,
                                    &scratch.gate,
                                    &scratch.ffn_out,
                                    &scratch.partial_scratch,
                                    1,
                                );
                            }
                            if let Some(next_layer) = weights.layers.get(local_l_idx + 1) {
                                norm::fused_add_rms_norm(
                                    dev,
                                    &scratch.residual,
                                    &scratch.ffn_out,
                                    &next_layer.attn_norm,
                                    &scratch.normed,
                                    1,
                                    h,
                                    eps,
                                );
                                attn_norm_ready = true;
                            } else {
                                add_residual(dev, &scratch.residual, &scratch.ffn_out, h);
                            }
                        }
                    }
                    if compute_logits {
                        if use_hip_q8_1 {
                            norm::rms_norm_to_q8_1_sums(
                                dev,
                                &scratch.residual,
                                &weights.output_norm,
                                Some(&scratch.normed),
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                1,
                                h,
                                eps,
                            );
                            if !lm_head.linear_prequantized_q8_1_sums(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                &scratch.logits,
                            ) && !lm_head.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.logits,
                            ) {
                                lm_head.linear(
                                    dev,
                                    &scratch.normed,
                                    &scratch.logits,
                                    &scratch.partial_scratch,
                                    1,
                                );
                            }
                        } else {
                            norm::rms_norm(
                                dev,
                                &scratch.residual,
                                &weights.output_norm,
                                &scratch.normed,
                                1,
                                h,
                                eps,
                            );
                            lm_head.linear(
                                dev,
                                &scratch.normed,
                                &scratch.logits,
                                &scratch.partial_scratch,
                                1,
                            );
                        }
                    }
                    Ok(())
                },
            )?;
            seq.seq_len = start_pos + 1;
            return Ok(());
        }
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

    /// Returns whether the loaded model includes an embedded Qwen4 Multi-Token Prediction (MTP) head.
    pub fn has_mtp(&self) -> bool {
        matches!(
            &self.weights.variant,
            ModelWeightsVariant::Qwen4(w) if w.mtp.is_some()
        ) || matches!(
            &self.weights.variant,
            ModelWeightsVariant::Hy4Flash(w) if w.mtp.is_some()
        )
    }

    /// True when the loaded model supports zero-VRAM self-draft forward steps (e.g. `UProg24` hi-plane
    /// / reduced-topK routing on MiniMax M3 or Qwen 4).
    pub fn supports_self_draft(&self) -> bool {
        match &self.weights.variant {
            ModelWeightsVariant::MiniMaxM3(w) => w.supports_self_draft(),
            ModelWeightsVariant::Qwen4(w) => w.supports_self_draft(),
            _ => false,
        }
    }

    /// Draft-mode single-token/batch forward pass: on `MiniMaxM3` / `Qwen4`, reads only `UProg24`
    /// hi-planes and reduced MoE experts for faster speculative drafting with zero extra VRAM;
    /// falls back to normal `forward_logits_gpu` on other architectures.
    pub fn forward_draft_token_gpu(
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
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::models::arch::minimax_m3::gpu_forward_minimax_m3_draft_into_scratch(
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
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_draft_into_scratch(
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
            _ => self.forward_logits_gpu(tokens, kv, seq, start_pos, scratch),
        }
    }

    pub(super) fn resolve_verify_argmax(
        &self,
        logits_buf: &GpuBuffer,
        k: usize,
        scratch: &ExecutionScratch,
    ) -> Result<Vec<u32>> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut flat = vec![0u32; k];
                if d.rank() == last_rank {
                    sampling::argmax_f32_batch_with_scratch(
                        &self.dev,
                        logits_buf,
                        &scratch.argmax_stage1_vals,
                        &scratch.argmax_stage1_idxs,
                        &scratch.batch_argmax_out,
                        k,
                        self.config.vocab_size,
                    );
                    let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
                    flat.copy_from_slice(&ids[..k]);
                }
                d.comm
                    .broadcast_bytes(last_rank, bytemuck::cast_slice_mut(&mut flat))
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(flat);
            }
            if d.vocab_sharded {
                sampling::argmax_f32_batch_val_idx_with_scratch(
                    &self.dev,
                    logits_buf,
                    &scratch.argmax_stage1_vals,
                    &scratch.argmax_stage1_idxs,
                    &scratch.batch_argmax_out,
                    k,
                    d.local_vocab,
                );
                let raw = self.dev.read_u32(&scratch.batch_argmax_out)?;
                let mut vals = Vec::with_capacity(k);
                let mut idxs = Vec::with_capacity(k);
                for i in 0..k {
                    vals.push(f32::from_bits(raw[i * 2]));
                    idxs.push(raw[i * 2 + 1] + d.vocab_offset as u32);
                }
                let mut reduced = vec![(0.0f32, 0u32); k];
                d.comm
                    .all_reduce_argmax_batch(&vals, &idxs, &mut reduced)
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(reduced.into_iter().map(|(_, idx)| idx).collect());
            }
        }
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            logits_buf,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            k,
            self.config.vocab_size,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..k].to_vec())
    }

    /// Forward pass returning greedy argmax token IDs for the last `verify_k` positions
    /// (`1..=MAX_SPEC_VERIFY.min(tokens.len())`) for batched speculative verification.
    pub fn forward_logits_last_k_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        verify_k: usize,
    ) -> Result<Vec<u32>> {
        let batch = tokens.len();
        let verify_k = verify_k
            .clamp(1, batch)
            .min(crate::models::scratch::MAX_SPEC_VERIFY);
        if verify_k == 1 || self.dist.is_some() {
            if verify_k == 1 {
                self.forward_logits_gpu(tokens, kv, seq, start_pos, scratch)?;
                return Ok(vec![self.argmax_next_token(scratch)?]);
            }
            return Err(crate::models::config::ModelError::Unsupported(
                "multi-position speculative verification requires single-rank execution".into(),
            ));
        }

        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let vocab = self.config.vocab_size;

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                self.run_layers(tokens, kv, seq, start_pos, scratch)?;
                let h = self.config.hidden_size;
                if batch == verify_k {
                    norm::rms_norm(
                        &self.dev,
                        &scratch.residual,
                        &self.weights.output_norm,
                        &scratch.normed,
                        verify_k,
                        h,
                        self.config.rms_norm_eps,
                    );
                } else {
                    crate::models::arch::copy_slice(
                        &self.dev,
                        &scratch.residual,
                        &scratch.x,
                        (batch - verify_k) * h,
                        0,
                        verify_k * h,
                    );
                    norm::rms_norm(
                        &self.dev,
                        &scratch.x,
                        &self.weights.output_norm,
                        &scratch.normed,
                        verify_k,
                        h,
                        self.config.rms_norm_eps,
                    );
                }
                scratch.ensure_verify_logits(&self.dev, verify_k, vocab);
                lm_head.linear_q4k_dp4a_prefill(
                    &self.dev,
                    &scratch.normed,
                    &scratch.verify_logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    verify_k,
                    Q4kPrefillSite::lm_head(self.config.n_layers),
                );
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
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
                    verify_k,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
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
                    verify_k,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::models::arch::minimax_m3::gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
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
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::models::arch::hy4_flash::gpu_forward_hy4_flash_verify_last_k_npu(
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
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::models::arch::inkling2::gpu_forward_inkling2_verify_last_k_into_scratch_npu(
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
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                crate::models::arch::deepseek41::gpu_forward_deepseek41_verify_last_k_into_scratch_dist(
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
                    self.dist.as_ref(),
                    verify_k,
                )?;
            }
            ModelWeightsVariant::NemoChonk(w) => {
                crate::models::arch::nemochonk::gpu_forward_nemochonk_verify_last_k_into_scratch_dist(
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
                    self.dist.as_ref(),
                    verify_k,
                )?;
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                crate::models::arch::muse_glimmer::gpu_forward_muse_glimmer_verify_last_k_into_scratch_dist(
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
                    self.dist.as_ref(),
                    verify_k,
                )?;
            }
            ModelWeightsVariant::Ling3(w) => {
                crate::models::arch::ling3::gpu_forward_ling3_verify_last_k_into_scratch_dist(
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
                    self.dist.as_ref(),
                    verify_k,
                )?;
            }
            ModelWeightsVariant::Ernie55(_) => {
                return Err(crate::models::config::ModelError::Unsupported(
                    "multi-position speculative verification not implemented for this architecture"
                        .into(),
                ));
            }
        }

        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            &scratch.verify_logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            verify_k,
            vocab,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..verify_k].to_vec())
    }

    /// Execute a scoped forward pass over a single layer, partial layer subset, or full model,
    /// optionally returning operator-level breakdowns and per-layer hidden activations.
    pub fn forward_scoped(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        opts: &ScopedForwardOptions,
    ) -> Result<ScopedForwardOutput> {
        self.forward_scoped_with_lora(tokens, kv, seq, start_pos, scratch, opts, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_scoped_with_lora(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        opts: &ScopedForwardOptions,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<ScopedForwardOutput> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut ctrl = ScopedRunControl::new(opts);

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                self.forward_standard_scoped(
                    tokens, kv, seq, start_pos, scratch, &mut ctrl, false, None, lora,
                )?;
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::models::arch::minimax_m3::gpu_forward_minimax_m3_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::models::arch::hy4_flash::gpu_forward_hy4_flash_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_scoped_dist_lora_npu(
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
                    &mut ctrl,
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_scoped_dist_lora_npu(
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
                    &mut ctrl,
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::models::arch::inkling2::gpu_forward_inkling2_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Ernie55(w) => {
                crate::models::arch::ernie55::gpu_forward_ernie55_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::NemoChonk(w) => {
                crate::models::arch::nemochonk::gpu_forward_nemochonk_scoped_with_lora_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    lora,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Ling3(w) => {
                crate::models::arch::ling3::gpu_forward_ling3_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                crate::models::arch::muse_glimmer::gpu_forward_muse_glimmer_scoped_with_lora_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    lora,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                let is_full_layers = opts.layer_indices.as_ref().is_none_or(|idx| {
                    idx.len() == self.config.n_layers
                        && idx.iter().enumerate().all(|(i, &l)| l == i)
                });
                if !is_full_layers || !opts.run_embed || opts.capture_layer_hidden {
                    return Err(crate::models::config::ModelError::Unsupported(format!(
                        "per-layer slicing and hidden capture are not yet supported for {:?}",
                        self.config.arch
                    )));
                }
                crate::models::arch::deepseek41::gpu_forward_deepseek41_scoped_npu(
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
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
                ctrl.profile.active_bytes = self.bytes_per_decode_token();
            }
        }

        Ok(ScopedForwardOutput {
            profile: ctrl.profile,
            embed_hidden: ctrl.embed_hidden,
            layer_hidden: ctrl.layer_hidden,
            module_io: ctrl.module_io,
        })
    }
}
