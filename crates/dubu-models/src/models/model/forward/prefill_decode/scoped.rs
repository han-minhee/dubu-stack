use super::super::super::*;

use crate::models::config::Result;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::{ScopedForwardOptions, ScopedForwardOutput, ScopedRunControl};
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::ModelWeightsVariant;
use dubu_kv::kv::{PagedKvCache, SequenceKv};

impl TransformerModel {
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
        #[allow(unused_variables)]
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
            #[cfg(feature = "model-minimax-m3")]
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
            #[cfg(feature = "model-hy4-flash")]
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
            #[cfg(feature = "model-qwen4")]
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
            #[cfg(feature = "model-gemma4")]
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
            #[cfg(feature = "model-inkling2")]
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
            #[cfg(feature = "model-ernie55")]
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
            #[cfg(feature = "model-nemochonk")]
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
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(w) => {
                crate::models::arch::ling3::gpu_forward_ling3_scoped_with_lora_npu(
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
            #[cfg(feature = "model-muse-glimmer")]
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
            #[cfg(feature = "model-deepseek41")]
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
