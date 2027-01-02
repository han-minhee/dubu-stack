use super::super::super::*;

use crate::models::config::Result;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::ModelWeightsVariant;
use dubu_kernels::kernels::gemm::Q4kPrefillSite;
use dubu_kernels::kernels::{GpuBuffer, norm, sampling};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

impl TransformerModel {
    /// Returns whether the loaded model includes an embedded Qwen4 Multi-Token Prediction (MTP) head.
    pub fn has_mtp(&self) -> bool {
        match &self.weights.variant {
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => w.mtp.is_some(),
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(w) => w.mtp.is_some(),
            _ => false,
        }
    }

    /// True when the loaded model supports zero-VRAM self-draft forward steps (e.g. `UProg24` hi-plane
    /// / reduced-topK routing on MiniMax M3 or Qwen 4).
    pub fn supports_self_draft(&self) -> bool {
        match &self.weights.variant {
            #[cfg(feature = "model-minimax-m3")]
            ModelWeightsVariant::MiniMaxM3(w) => w.supports_self_draft(),
            #[cfg(feature = "model-qwen4")]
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
        #[allow(unused_variables)]
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            #[cfg(feature = "model-minimax-m3")]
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
            #[cfg(feature = "model-qwen4")]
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

    pub(in crate::models::model::forward) fn resolve_verify_argmax(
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
        if batch == 0 {
            return Err(crate::models::config::ModelError::Unsupported(
                "forward_logits_last_k_gpu requires non-empty tokens".into(),
            ));
        }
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

        #[allow(unused_variables)]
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
            #[cfg(feature = "model-gemma4")]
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
            #[cfg(feature = "model-qwen4")]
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
            #[cfg(feature = "model-minimax-m3")]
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
            #[cfg(feature = "model-hy4-flash")]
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
            #[cfg(feature = "model-inkling2")]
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
            #[cfg(feature = "model-deepseek41")]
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
            #[cfg(feature = "model-nemochonk")]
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
            #[cfg(feature = "model-muse-glimmer")]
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
            #[cfg(feature = "model-ling3")]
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
            #[cfg(feature = "model-ernie55")]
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
}
