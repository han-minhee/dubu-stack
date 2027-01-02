use super::super::*;

use crate::models::config::Result;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::{ScopedForwardOptions, ScopedRunControl};
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::ModelWeightsVariant;
use dubu_kernels::kernels::{norm, sampling};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

impl TransformerModel {
    /// Copy Qwen 4 / HY4-Flash pre-head HC stream for token `tok_idx` on GPU into `scratch.q4_mtp_prev_hc`.
    #[allow(unused_variables)]
    pub fn copy_qwen4_hc_stream_to_mtp(&self, scratch: &ExecutionScratch, tok_idx: usize) {
        #[cfg(feature = "model-qwen4")]
        if matches!(self.weights.variant, ModelWeightsVariant::Qwen4(_)) {
            crate::models::arch::qwen4::copy_qwen4_hc_stream_to_mtp(
                &self.dev,
                &self.config,
                scratch,
                tok_idx,
            );
            return;
        }
        #[cfg(feature = "model-hy4-flash")]
        if matches!(self.weights.variant, ModelWeightsVariant::Hy4Flash(_)) {
            crate::models::arch::hy4_flash::copy_hy4_hc_stream_to_mtp(
                &self.dev,
                &self.config,
                scratch,
                tok_idx,
            );
        }
    }

    /// Single-rank speculative verification pass returning full logits `[k][vocab_size]` for
    /// exact stochastic rejection sampling (`temperature > 0`).
    pub fn forward_verify_logits_last_k(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<Vec<f32>>> {
        let k = tokens.len();
        if !(1..=crate::models::scratch::MAX_SPEC_VERIFY_K).contains(&k) {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_verify_logits_last_k batch {k} outside 1..={}",
                crate::models::scratch::MAX_SPEC_VERIFY_K
            )));
        }
        if self.dist.is_some() {
            return Err(crate::models::config::ModelError::Unsupported(
                "forward_verify_logits_last_k requires single-rank execution".into(),
            ));
        }
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let vocab = self.config.vocab_size;
        let stride = lm_head.rows();
        match &self.weights.variant {
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
                    k,
                    None,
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
                    None,
                    k,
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
                    None,
                    k,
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
                    None,
                    k,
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
                    None,
                    k,
                )?;
            }
            ModelWeightsVariant::Standard => {
                let opts = ScopedForwardOptions::default();
                let mut ctrl = ScopedRunControl::new(&opts);
                self.forward_standard_scoped(
                    tokens, kv, seq, start_pos, scratch, &mut ctrl, true, None, None,
                )?;
            }
            #[allow(unreachable_patterns)]
            _ => {
                return Err(crate::models::config::ModelError::Unsupported(format!(
                    "forward_verify_logits_last_k is not supported for {:?}",
                    self.config.arch
                )));
            }
        }
        let logits_buf = if k == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        let flat = self.dev.read_f32(logits_buf)?;
        let eff_stride = if flat.len() >= k * stride {
            stride
        } else {
            vocab
        };
        let mut rows = Vec::with_capacity(k);
        for i in 0..k {
            let start = i * eff_stride;
            rows.push(flat[start..start + vocab].to_vec());
        }
        Ok(rows)
    }

    /// Zero-allocation speculative verification pass over `tokens` (`1..=MAX_SPEC_VERIFY_K`),
    /// returning the greedy argmax token ID predicted at every position in `tokens`.
    pub fn forward_verify_last_k(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<u32>> {
        self.forward_verify_last_k_with_ckpts(tokens, kv, seq, start_pos, scratch, None)
    }

    /// Speculative verification forward pass with optional per-step GPU D2D recurrent state
    /// checkpoints (`verify_ckpts[0..draft_len]`) so partial rejections roll back without re-prefill.
    pub fn forward_verify_last_k_with_ckpts(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        #[allow(unused_variables)] verify_ckpts: Option<&mut [dubu_kv::kv::RecurrentStateSnapshot]>,
    ) -> Result<Vec<u32>> {
        let k = tokens.len();
        if !(1..=crate::models::scratch::MAX_SPEC_VERIFY_K).contains(&k) {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_verify_last_k batch {k} outside 1..={}",
                crate::models::scratch::MAX_SPEC_VERIFY_K
            )));
        }
        #[allow(unused_variables)]
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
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
                    verify_ckpts,
                    self.dist.as_ref(),
                )
            }
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
                    k,
                    self.dist.as_ref(),
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            #[cfg(feature = "model-minimax-m3")]
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::models::arch::minimax_m3::gpu_forward_minimax_m3_verify_last_k_into_scratch(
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::models::arch::hy4_flash::gpu_forward_hy4_flash_verify_last_k(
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            #[cfg(feature = "model-inkling2")]
            ModelWeightsVariant::Inkling2(w) => {
                crate::models::arch::inkling2::gpu_forward_inkling2_verify_last_k_into_scratch(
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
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
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            ModelWeightsVariant::Standard => {
                let opts = ScopedForwardOptions::default();
                let mut ctrl = ScopedRunControl::new(&opts);
                self.forward_standard_scoped(
                    tokens, kv, seq, start_pos, scratch, &mut ctrl, true, None, None,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            #[allow(unreachable_patterns)]
            _ => Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_verify_last_k is not supported for {:?}",
                self.config.arch
            ))),
        }
    }

    /// Zero-allocation GPU-resident MTP draft step on Qwen 4: reads and updates
    /// `scratch.q4_mtp_prev_hc` in place and returns the greedy draft token ID.
    #[allow(unused_variables)]
    pub fn forward_mtp_token_gpu(
        &self,
        next_token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<u32> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_mtp_token_gpu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    next_token,
                    kv,
                    seq,
                    pos,
                    scratch,
                )
            }
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::models::arch::hy4_flash::gpu_forward_hy4_flash_mtp_token_gpu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    next_token,
                    kv,
                    seq,
                    pos,
                    scratch,
                    self.dist.as_ref(),
                )
            }
            _ => Err(crate::models::config::ModelError::Unsupported(
                "forward_mtp_token_gpu requires a Qwen4 or Hy4Flash model".into(),
            )),
        }
    }

    /// Whether continuous batched decode (`1..=MAX_DECODE_BATCH`) with logits readout is supported.
    pub fn supports_decode_batch(&self) -> bool {
        self.dist.is_none()
            && match self.weights.variant {
                ModelWeightsVariant::Standard => true,
                #[cfg(feature = "model-qwen4")]
                ModelWeightsVariant::Qwen4(_) => true,
                #[cfg(feature = "model-gemma4")]
                ModelWeightsVariant::Gemma4(_) => true,
                #[allow(unreachable_patterns)]
                _ => false,
            }
    }

    /// Whether continuous batched decode is supported for the active KV cache dtype.
    pub fn supports_decode_batch_for_kv(&self, kv_dtype: dubu_kv::kv::KvDType) -> bool {
        #[cfg(feature = "model-gemma4")]
        let is_gemma4 = matches!(self.weights.variant, ModelWeightsVariant::Gemma4(_));
        #[cfg(not(feature = "model-gemma4"))]
        let is_gemma4 = false;
        self.supports_decode_batch() && !(is_gemma4 && kv_dtype.uses_fwht())
    }

    /// Largest `1 + draft_tokens` verification batch that can replay a captured decode graph.
    ///
    /// Every architecture that captures decode graphs specializes captured layers to
    /// `batch == 1` (`can_graph_*` guards in `qwen4`, `gemma4`, `nemochonk`), so any
    /// speculative verify pass (`batch >= 2`) is ungraphed. `Standard` has no decode
    /// graph capture at all (`0`).
    pub fn max_graphed_verify_batch(&self) -> usize {
        match &self.weights.variant {
            ModelWeightsVariant::Standard => 0,
            #[allow(unreachable_patterns)]
            _ => 1,
        }
    }

    /// Multi-slot batched decode logits step (`1..=MAX_DECODE_BATCH` concurrent sequences).
    /// Writes `[batch, vocab_size]` logits into `scratch.logits` (`batch == 1`) or
    /// `scratch.verify_logits` (`batch > 1`) and advances each `seqs[b]`.
    pub fn forward_decode_batch_logits_gpu_with_lora(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seqs: &mut [&mut SequenceKv],
        scratch: &mut ExecutionScratch,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<()> {
        let batch = tokens.len();
        let max_supported = crate::models::scratch::MAX_DECODE_BATCH.min(scratch.max_batch.max(1));
        if batch != seqs.len() || !(1..=max_supported).contains(&batch) {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_decode_batch_logits_gpu_with_lora requires matching batch in 1..={max_supported}, got tokens={batch} seqs={}",
                seqs.len()
            )));
        }
        #[allow(unused_variables)]
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => {
                crate::models::arch::gemma4::gpu_forward_gemma4_decode_batch_logits(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seqs,
                    scratch,
                    self.dist.as_ref(),
                )
            }
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => {
                crate::models::arch::qwen4::gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seqs,
                    scratch,
                    lora,
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Standard => {
                let mut positions = Vec::with_capacity(batch);
                let mut seq_lens = Vec::with_capacity(batch);
                let mut max_blocks = 1usize;
                for s in seqs.iter_mut() {
                    kv.ensure_capacity(&self.dev, s, s.seq_len + 1)?;
                    positions.push(s.seq_len as u32);
                    seq_lens.push((s.seq_len + 1) as u32);
                    max_blocks = max_blocks.max(s.block_table.len());
                }
                let mut flat_tables = vec![0u32; batch * max_blocks];
                for (b, s) in seqs.iter().enumerate() {
                    let len = s.block_table.len();
                    flat_tables[b * max_blocks..b * max_blocks + len]
                        .copy_from_slice(&s.block_table);
                }
                scratch.upload_batch_decode_tables(&self.dev, &flat_tables, &positions, &seq_lens);
                let g_bt = scratch.batch_block_tables.clone();
                let g_pos = scratch.batch_positions.clone();
                let g_lens = scratch.batch_seq_lens.clone();
                let info = crate::models::model::BatchedDecodeInfo {
                    block_tables: &g_bt,
                    positions: &g_pos,
                    seq_lens: &g_lens,
                    max_blocks,
                };
                let opts = ScopedForwardOptions::default();
                let mut ctrl = ScopedRunControl::new(&opts);
                self.forward_standard_scoped(
                    tokens,
                    kv,
                    seqs[0],
                    0,
                    scratch,
                    &mut ctrl,
                    true,
                    Some(&info),
                    lora,
                )?;
                for (b, s) in seqs.iter_mut().enumerate() {
                    s.seq_len += 1;
                    s.token_history.push(tokens[b]);
                }
                Ok(())
            }
            #[allow(unreachable_patterns)]
            _ => Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_decode_batch_logits_gpu_with_lora not yet supported for {:?}",
                self.config.arch
            ))),
        }
    }

    /// Greedy argmax over the batched decode logits buffer (`batch` rows of `vocab_size`).
    pub fn argmax_batch_logits(
        &self,
        scratch: &ExecutionScratch,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        self.resolve_verify_argmax(logits_buf, batch, scratch)
    }

    /// Local GPU argmax over `[batch, vocab_size]` logits without distributed broadcast.
    pub fn argmax_batch_logits_local(
        &self,
        scratch: &ExecutionScratch,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        if self.dev.profile.backend_name == "cpu" {
            return Ok(crate::models::scratch::batch_sample::batch_argmax_cpu_f32(
                &self.dev,
                logits_buf,
                &scratch.batch_argmax_out,
                batch,
                self.config.vocab_size,
            )?);
        }
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            logits_buf,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            batch,
            self.config.vocab_size,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..batch].to_vec())
    }

    /// Batched GPU-side greedy (`inv_temps[b] <= 0.0`) + temperature/Gumbel-max sampling across
    /// `[batch, vocab_size]` logits without copying the vocabulary back to CPU (`batch * 4 B`).
    /// Returns `Ok(None)` when distributed vocab sharding is active.
    pub fn sample_batch_gumbel_logits(
        &self,
        scratch: &mut ExecutionScratch,
        inv_temps: &[f32],
        seeds: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        let batch = inv_temps.len();
        if batch == 0 {
            return Ok(Some(Vec::new()));
        }
        scratch.ensure_batch_sample_buffers(&self.dev, batch);
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        let ids = crate::models::scratch::batch_sample::batch_gumbel_argmax_f32(
            &self.dev,
            logits_buf,
            &scratch.batch_sample_inv_temps,
            &scratch.batch_sample_seeds,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            inv_temps,
            seeds,
            self.config.vocab_size,
        )?;
        Ok(Some(ids))
    }

    /// Batched GPU top-candidate window pre-filter across `[batch, vocab_size]` logits.
    /// Transfers only compact candidate tiles (`<= 512` pairs/slot) instead of full `[B, vocab]`
    /// logits. Returns `Ok(None)` when distributed vocab sharding is active.
    pub fn filter_batch_top_candidates(
        &self,
        scratch: &mut ExecutionScratch,
        windows: &[f32],
    ) -> Result<Option<crate::models::scratch::batch_sample::BatchCandidateFilterOutput>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        let batch = windows.len();
        if batch == 0 {
            return Ok(Some(
                crate::models::scratch::batch_sample::BatchCandidateFilterOutput {
                    max_ids: Vec::new(),
                    candidates: Vec::new(),
                },
            ));
        }
        scratch.ensure_batch_sample_buffers(&self.dev, batch);
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        let out = crate::models::scratch::batch_sample::batch_filter_top_candidates_f32(
            &self.dev,
            logits_buf,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            &scratch.batch_sample_windows,
            &scratch.batch_sample_wg_counts,
            &scratch.batch_sample_cand_ids,
            &scratch.batch_sample_cand_vals,
            windows,
            self.config.vocab_size,
        )?;
        Ok(Some(out))
    }

    /// Read back `[batch * vocab_size]` logits written by `forward_decode_batch_logits_gpu_with_lora`.
    pub fn read_batch_logits(&self, scratch: &ExecutionScratch, batch: usize) -> Result<Vec<f32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        if let Some(d) = &self.dist
            && d.vocab_sharded
        {
            let local = self.dev.read_f32(logits_buf)?;
            let lv = d.local_vocab;
            let row_chunk = batch * lv;
            let mut gathered = vec![0.0f32; row_chunk * d.world_size()];
            d.comm
                .all_gather_f32(&local[..row_chunk], &mut gathered)
                .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
            let vocab = self.config.vocab_size;
            let mut full = vec![0.0f32; batch * vocab];
            for r in 0..d.world_size() {
                let col_start = r * lv;
                if col_start >= vocab {
                    continue;
                }
                let copy_cols = lv.min(vocab - col_start);
                for b in 0..batch {
                    let src = r * row_chunk + b * lv;
                    let dst = b * vocab + col_start;
                    full[dst..dst + copy_cols].copy_from_slice(&gathered[src..src + copy_cols]);
                }
            }
            return Ok(full);
        }
        let v = self.dev.read_f32(logits_buf)?;
        Ok(v[..batch * self.config.vocab_size].to_vec())
    }

    /// Multi-slot batched greedy decode step (`1..=MAX_DECODE_BATCH` concurrent sequences),
    /// returning one greedy next-token ID per sequence slot.
    pub fn forward_decode_batch_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seqs: &mut [&mut SequenceKv],
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<u32>> {
        let batch = tokens.len();
        let max_supported = crate::models::scratch::MAX_DECODE_BATCH.min(scratch.max_batch.max(1));
        if batch != seqs.len() || !(1..=max_supported).contains(&batch) {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_decode_batch_gpu requires matching batch in 1..={max_supported}, got tokens={batch} seqs={}",
                seqs.len()
            )));
        }
        let can_batch_decode = match &self.weights.variant {
            ModelWeightsVariant::Standard => true,
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(_) => true,
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(_) => true,
            #[allow(unreachable_patterns)]
            _ => false,
        };
        if can_batch_decode {
            let default_lora = self
                .lora
                .active_default
                .as_deref()
                .and_then(|n| self.lora.get(n))
                .map(LoraRuntimeContext::Single);
            self.forward_decode_batch_logits_gpu_with_lora(
                tokens,
                kv,
                seqs,
                scratch,
                default_lora,
            )?;
            self.argmax_batch_logits(scratch, batch)
        } else {
            Err(crate::models::config::ModelError::Unsupported(format!(
                "forward_decode_batch_gpu not yet supported for {:?}",
                self.config.arch
            )))
        }
    }

    /// Run Qwen 4 forward pass returning `(logits, last_hc_stream_state)` for Multi-Token Prediction.
    #[cfg(feature = "model-qwen4")]
    pub fn forward_qwen4_with_mtp_state(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Err(crate::models::config::ModelError::Unsupported(
                "forward_qwen4_with_mtp_state requires a Qwen4 model".into(),
            ));
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        crate::models::arch::qwen4::gpu_forward_qwen4(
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
    #[allow(unused_variables)]
    pub fn forward_mtp_logits_gpu(
        &self,
        next_token: u32,
        prev_hc_streams: &[f32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        #[cfg(feature = "model-qwen4")]
        if let ModelWeightsVariant::Qwen4(w) = &self.weights.variant {
            let lm_head = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd);
            return crate::models::arch::qwen4::gpu_forward_qwen4_mtp(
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
            );
        }
        Err(crate::models::config::ModelError::Unsupported(
            "MTP head is currently implemented for Qwen4".into(),
        ))
    }

    /// Greedy next token ID via GPU argmax (only 4-8 bytes transferred back from UMA!).
    pub fn argmax_next_token(&self, scratch: &ExecutionScratch) -> Result<u32> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut tok_bytes = if d.rank() == last_rank {
                    sampling::argmax_f32_batch_with_scratch(
                        &self.dev,
                        &scratch.logits,
                        &scratch.argmax_stage1_vals,
                        &scratch.argmax_stage1_idxs,
                        &scratch.argmax_out,
                        1,
                        self.config.vocab_size,
                    );
                    let id = self.dev.read_u32(&scratch.argmax_out)?;
                    id[0].to_le_bytes()
                } else {
                    [0u8; 4]
                };
                d.comm
                    .broadcast_bytes(last_rank, &mut tok_bytes)
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(u32::from_le_bytes(tok_bytes));
            }
            if d.vocab_sharded {
                sampling::argmax_f32_val_idx(
                    &self.dev,
                    &scratch.logits,
                    &scratch.argmax_out,
                    d.local_vocab,
                    d.vocab_offset,
                );
                let pair = self.dev.read_u32(&scratch.argmax_out)?;
                let local_val = f32::from_bits(pair[0]);
                let local_idx = pair[1];
                let (_best_v, best_idx) = d
                    .comm
                    .all_reduce_argmax(local_val, local_idx)
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(best_idx);
            }
        }
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            1,
            self.config.vocab_size,
        );
        let id = self.dev.read_u32(&scratch.argmax_out)?;
        Ok(id[0])
    }

    /// GPU-side temperature + Gumbel-max sampling when `top_k == 0 && top_p >= 1.0`.
    pub fn sample_gumbel_next_token(
        &self,
        scratch: &ExecutionScratch,
        temperature: f32,
        seed: u32,
    ) -> Result<Option<u32>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        sampling::sample_gumbel_argmax_f32(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            self.config.vocab_size,
            temperature,
            seed,
        );
        let id = self.dev.read_u32(&scratch.argmax_out)?;
        Ok(Some(id[0]))
    }

    /// GPU-side candidate pre-filtering (`logits >= max_logit - window`) for fast top-k/top-p sampling.
    pub fn filter_top_candidates(
        &self,
        scratch: &ExecutionScratch,
        window: f32,
    ) -> Result<Option<Vec<(u32, f32)>>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        let Some(count) = sampling::filter_top_candidates_f32(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            &scratch.cand_wg_counts,
            &scratch.cand_wg_offsets,
            &scratch.cand_total,
            &scratch.cand_ids,
            &scratch.cand_vals,
            self.config.vocab_size,
            window,
        )?
        else {
            return Ok(None);
        };
        let ids = self.dev.read_u32(&scratch.cand_ids)?;
        let vals = self.dev.read_f32(&scratch.cand_vals)?;
        Ok(Some(
            ids[..count]
                .iter()
                .copied()
                .zip(vals[..count].iter().copied())
                .collect(),
        ))
    }

    pub fn read_logits(&self, scratch: &ExecutionScratch) -> Result<Vec<f32>> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut buf = if d.rank() == last_rank {
                    let v = self.dev.read_f32(&scratch.logits)?;
                    bytemuck::cast_slice(&v[..self.config.vocab_size]).to_vec()
                } else {
                    vec![0u8; self.config.vocab_size * 4]
                };
                d.comm
                    .broadcast_bytes(last_rank, &mut buf)
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(bytemuck::cast_slice(&buf).to_vec());
            }
            if d.vocab_sharded {
                let local = self.dev.read_f32(&scratch.logits)?;
                let mut full = vec![0.0f32; d.local_vocab * d.world_size()];
                d.comm
                    .all_gather_f32(&local[..d.local_vocab], &mut full)
                    .map_err(|e| crate::models::config::ModelError::Unsupported(e.to_string()))?;
                full.truncate(self.config.vocab_size);
                return Ok(full);
            }
        }
        Ok(self.dev.read_f32(&scratch.logits)?)
    }

    /// Synchronized per-operator GPU batch profile for supported frontier architectures (Gemma 4).
    #[cfg(feature = "model-gemma4")]
    pub fn profile_gemma4_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::gemma4::Gemma4DecodeProfile>> {
        let ModelWeightsVariant::Gemma4(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let prof = crate::models::arch::gemma4::gpu_profile_gemma4_batch_dist(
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
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for supported frontier architectures (Gemma 4).
    #[cfg(feature = "model-gemma4")]
    pub fn profile_gemma4_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::gemma4::Gemma4DecodeProfile>> {
        self.profile_gemma4_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for Qwen 4 (`qwen4exp`).
    #[cfg(feature = "model-qwen4")]
    pub fn profile_qwen4_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::qwen4::Qwen4DecodeProfile>> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::models::arch::qwen4::Qwen4DecodeProfile::default();
        crate::models::arch::qwen4::gpu_forward_qwen4_into_scratch_dist(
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
            Some(&mut prof),
            self.dist.as_ref(),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for Qwen 4 (`qwen4exp`).
    #[cfg(feature = "model-qwen4")]
    pub fn profile_qwen4_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::qwen4::Qwen4DecodeProfile>> {
        self.profile_qwen4_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for MiniMax M3 (`minimax-m3`).
    #[cfg(feature = "model-minimax-m3")]
    pub fn profile_minimax_m3_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::minimax_m3::MiniMaxM3DecodeProfile>> {
        let ModelWeightsVariant::MiniMaxM3(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::models::arch::minimax_m3::MiniMaxM3DecodeProfile::default();
        crate::models::arch::minimax_m3::gpu_forward_minimax_m3_into_scratch(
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
            Some(&mut prof),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for MiniMax M3 (`minimax-m3`).
    #[cfg(feature = "model-minimax-m3")]
    pub fn profile_minimax_m3_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::minimax_m3::MiniMaxM3DecodeProfile>> {
        self.profile_minimax_m3_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for HY4-Flash (`hy_v4_flash`).
    #[cfg(feature = "model-hy4-flash")]
    pub fn profile_hy4_flash_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::hy4_flash::Hy4FlashDecodeProfile>> {
        let ModelWeightsVariant::Hy4Flash(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::models::arch::hy4_flash::Hy4FlashDecodeProfile::default();
        crate::models::arch::hy4_flash::gpu_forward_hy4_flash_into_scratch_with_prof(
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
            Some(&mut prof),
            self.dist.as_ref(),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for HY4-Flash (`hy_v4_flash`).
    #[cfg(feature = "model-hy4-flash")]
    pub fn profile_hy4_flash_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::models::arch::hy4_flash::Hy4FlashDecodeProfile>> {
        self.profile_hy4_flash_batch(&[token], kv, seq, start_pos, scratch)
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
