use dubu_dist::dist::WorkerCommand;
use dubu_models::models::MAX_SPEC_VERIFY_K;
use std::time::Instant;

use crate::engine::*;

impl Engine {
    /// Multi-slot batched greedy generation (`B <= MAX_SPEC_VERIFY_K`) sharing a single model weight read
    /// per decode step across all active requests (continuous batching for UMA throughput scaling).
    pub fn generate_batch_greedy(
        &self,
        prompts: &[Vec<u32>],
        max_tokens: usize,
    ) -> Result<(Vec<Vec<u32>>, BatchGenerationStats)> {
        if prompts.is_empty() {
            return Ok((
                Vec::new(),
                BatchGenerationStats {
                    slots: 0,
                    total_prompt_tokens: 0,
                    total_decode_tokens: 0,
                    prefill_tok_s: 0.0,
                    aggregate_decode_tok_s: 0.0,
                    per_slot_decode_tok_s: 0.0,
                    effective_bandwidth_gbs: 0.0,
                },
            ));
        }
        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0 {
            for prompt in prompts {
                if let Some(&bad_tok) = prompt.iter().find(|&&t| (t as usize) >= vocab_size) {
                    return Err(EngineError::Kernel(
                        dubu_kernels::kernels::KernelError::InvalidArg(format!(
                            "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
                        )),
                    ));
                }
            }
        }
        let resolved_lora = self.resolve_lora(None)?;
        let lora_ctx = resolved_lora.context();
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        for prompt in prompts {
            let prompt_len = prompt.len().max(1);
            if prompt_len > max_len {
                return Err(EngineError::Kernel(
                    dubu_kernels::kernels::KernelError::InvalidArg(format!(
                        "prompt length {prompt_len} exceeds max context length {max_len}"
                    )),
                ));
            }
        }
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let max_slots = MAX_SPEC_VERIFY_K.min(scratch.max_batch).max(1);
        let bos = self.tokenizer.bos_token_id.unwrap_or(0);
        let mut results = vec![Vec::new(); prompts.len()];
        let mut total_prompt_tokens = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut total_prefill_secs = 0.0f64;
        let mut total_decode_secs = 0.0f64;

        let dist = self.model.dist.as_ref();
        let is_dist = dist.is_some();

        for (base_idx, chunk_prompts) in prompts.chunks(max_slots).enumerate() {
            let slot_offset = base_idx * max_slots;
            let n = chunk_prompts.len();
            if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchInit { n_slots: n })?;
            }
            let mut seqs: Vec<_> = (0..n).map(|_| kv.new_sequence(&self.dev)).collect();
            let chunk_res = (|| -> Result<()> {
                let mut last_toks = vec![0u32; n];
                let mut stopped = vec![max_tokens == 0; n];

                let t_prefill = Instant::now();
                if let Some(d) = dist.filter(|d| d.is_pp())
                    && n >= 2
                {
                    let norm_prompts: Vec<Vec<u32>> = chunk_prompts
                        .iter()
                        .map(|p| {
                            total_prompt_tokens += p.len().max(1);
                            if p.is_empty() { vec![bos] } else { p.clone() }
                        })
                        .collect();
                    let need_argmax = max_tokens > 0;
                    self.broadcast_cmd(&WorkerCommand::BatchPrefillPpPipeline {
                        prompts: norm_prompts.clone(),
                        need_argmax,
                    })?;
                    let is_last_rank = d.rank() + 1 == d.world_size();
                    let prefill_chunk = cluster_min_batch(&*d.comm, scratch.max_batch)?;
                    let mut first_toks = vec![0u32; n];
                    for (s_idx, toks) in norm_prompts.iter().enumerate() {
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + prefill_chunk).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            self.model.forward_tokens_gpu_with_lora(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
                                pos,
                                &mut scratch,
                                is_last,
                                lora_ctx,
                            )?;
                            pos = chunk_end;
                        }
                        if is_last_rank && need_argmax {
                            first_toks[s_idx] =
                                self.model.argmax_batch_logits_local(&scratch, 1)?[0];
                        }
                    }
                    if need_argmax {
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut first_toks)?;
                        for (s_idx, &first_tok) in first_toks.iter().enumerate() {
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                } else {
                    for (s_idx, prompt) in chunk_prompts.iter().enumerate() {
                        let toks: Vec<u32> = if prompt.is_empty() {
                            vec![bos]
                        } else {
                            prompt.clone()
                        };
                        total_prompt_tokens += prompt.len().max(1);
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + scratch.max_batch).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            let need_argmax = is_last && max_tokens > 0;
                            if is_dist {
                                self.broadcast_cmd(&WorkerCommand::BatchPrefillSlot {
                                    slot: s_idx,
                                    tokens: toks[pos..chunk_end].to_vec(),
                                    start_pos: pos,
                                    is_last,
                                    need_argmax,
                                })?;
                            }
                            self.model.forward_tokens_gpu_with_lora(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
                                pos,
                                &mut scratch,
                                is_last,
                                lora_ctx,
                            )?;
                            pos = chunk_end;
                        }
                        if max_tokens > 0 {
                            let first_tok = self.model.argmax_next_token(&scratch)?;
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                }
                total_prefill_secs += t_prefill.elapsed().as_secs_f64();

                let t_decode = Instant::now();
                while (0..n).any(|i| {
                    !stopped[i]
                        && results[slot_offset + i].len() < max_tokens
                        && seqs[i].seq_len < max_len
                }) {
                    let active_mask: Vec<bool> = (0..n)
                        .map(|i| {
                            !stopped[i]
                                && results[slot_offset + i].len() < max_tokens
                                && seqs[i].seq_len < max_len
                        })
                        .collect();
                    let active_indices: Vec<usize> = active_mask
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &on)| on.then_some(i))
                        .collect();
                    let active_toks: Vec<u32> =
                        active_indices.iter().map(|&i| last_toks[i]).collect();

                    if let Some(d) = dist.filter(|d| d.is_pp() && d.world_size() == 2)
                        && active_indices.len() >= 2
                    {
                        let stream_steps = active_indices
                            .iter()
                            .map(|&i| {
                                (max_tokens - results[slot_offset + i].len())
                                    .min(max_len - seqs[i].seq_len)
                            })
                            .min()
                            .unwrap_or(0);
                        if stream_steps >= 2 {
                            let mid = active_indices.len() / 2;
                            let (m0_slots, m1_slots) = active_indices.split_at(mid);
                            let (m0_toks, m1_toks) = active_toks.split_at(mid);
                            self.broadcast_cmd(&WorkerCommand::BatchDecodePpStream {
                                micro0_slots: m0_slots.to_vec(),
                                micro0_tokens: m0_toks.to_vec(),
                                micro1_slots: m1_slots.to_vec(),
                                micro1_tokens: m1_toks.to_vec(),
                                max_steps: stream_steps,
                            })?;
                            {
                                let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m0_toks,
                                    &mut kv,
                                    &mut s0,
                                    &mut scratch,
                                    None,
                                )?;
                            }
                            {
                                let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m1_toks,
                                    &mut kv,
                                    &mut s1,
                                    &mut scratch,
                                    None,
                                )?;
                            }

                            let mut next0 = vec![0u32; m0_slots.len()];
                            let mut next1 = vec![0u32; m1_slots.len()];
                            let mut drained = false;
                            let mut record_micro = |seqs_ref: &[dubu_kv::kv::SequenceKv],
                                                    slots: &[usize],
                                                    toks: &[u32]|
                             -> bool {
                                let mut any_eos = false;
                                for (&s_idx, &nt) in slots.iter().zip(toks.iter()) {
                                    results[slot_offset + s_idx].push(nt);
                                    last_toks[s_idx] = nt;
                                    let is_eos = self.tokenizer.is_stop_token(nt);
                                    if is_eos {
                                        any_eos = true;
                                    }
                                    if is_eos
                                        || results[slot_offset + s_idx].len() >= max_tokens
                                        || seqs_ref[s_idx].seq_len >= max_len
                                    {
                                        stopped[s_idx] = true;
                                    }
                                    total_decode_tokens += 1;
                                }
                                any_eos
                            };

                            for _step in 1..stream_steps {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                if record_micro(&seqs, m0_slots, &next0) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                    record_micro(&seqs, m1_slots, &next1);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next0,
                                        &mut kv,
                                        &mut s0,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                if record_micro(&seqs, m1_slots, &next1) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                    record_micro(&seqs, m0_slots, &next0);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next1,
                                        &mut kv,
                                        &mut s1,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                            }
                            if !drained {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                record_micro(&seqs, m0_slots, &next0);
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                record_micro(&seqs, m1_slots, &next1);
                            }
                            continue;
                        }
                    }

                    let next_toks = if let Some(d) = dist.filter(|d| d.is_pp())
                        && active_indices.len() >= 2
                    {
                        let mid = active_indices.len() / 2;
                        let (m0_slots, m1_slots) = active_indices.split_at(mid);
                        let (m0_toks, m1_toks) = active_toks.split_at(mid);
                        self.broadcast_cmd(&WorkerCommand::BatchDecodePpMicro {
                            micro0_slots: m0_slots.to_vec(),
                            micro0_tokens: m0_toks.to_vec(),
                            micro1_slots: m1_slots.to_vec(),
                            micro1_tokens: m1_toks.to_vec(),
                        })?;
                        let is_last = d.rank() + 1 == d.world_size();
                        {
                            let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m0_toks,
                                &mut kv,
                                &mut s0,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next0 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m0_toks.len())?
                        } else {
                            Vec::new()
                        };
                        {
                            let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m1_toks,
                                &mut kv,
                                &mut s1,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next1 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m1_toks.len())?
                        } else {
                            Vec::new()
                        };
                        let mut combined = vec![0u32; active_toks.len()];
                        if is_last {
                            combined[..m0_toks.len()].copy_from_slice(&next0);
                            combined[m0_toks.len()..].copy_from_slice(&next1);
                        }
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut combined)?;
                        combined
                    } else {
                        if is_dist {
                            self.broadcast_cmd(&WorkerCommand::BatchDecodeStep {
                                active_slots: active_indices.clone(),
                                tokens: active_toks.clone(),
                            })?;
                        }
                        let mut active_seqs = collect_slot_seqs_mut(&mut seqs, &active_indices)?;
                        self.model.forward_decode_batch_logits_gpu_with_lora(
                            &active_toks,
                            &mut kv,
                            &mut active_seqs,
                            &mut scratch,
                            lora_ctx,
                        )?;
                        self.model
                            .argmax_batch_logits(&scratch, active_toks.len())?
                    };
                    for (&s_idx, &nt) in active_indices.iter().zip(next_toks.iter()) {
                        results[slot_offset + s_idx].push(nt);
                        last_toks[s_idx] = nt;
                        if self.tokenizer.is_stop_token(nt)
                            || results[slot_offset + s_idx].len() >= max_tokens
                            || seqs[s_idx].seq_len >= max_len
                        {
                            stopped[s_idx] = true;
                        }
                        total_decode_tokens += 1;
                    }
                }
                total_decode_secs += t_decode.elapsed().as_secs_f64();
                Ok(())
            })();

            for s in &mut seqs {
                kv.free_sequence(s);
            }
            let batch_free_res = if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchFree)
            } else {
                Ok(())
            };
            chunk_res?;
            batch_free_res?;
        }

        let prefill_tok_s = if total_prefill_secs > 0.0 {
            total_prompt_tokens as f64 / total_prefill_secs
        } else {
            0.0
        };
        let aggregate_decode_tok_s = if total_decode_tokens > 0 && total_decode_secs > 0.0 {
            total_decode_tokens as f64 / total_decode_secs
        } else {
            0.0
        };
        let per_slot_decode_tok_s = aggregate_decode_tok_s / (prompts.len().max(1) as f64);
        let bytes_per_tok = self.model.cluster_bytes_per_decode_token() as f64;
        let effective_bandwidth_gbs = (aggregate_decode_tok_s * bytes_per_tok) / 1.0e9;

        Ok((
            results,
            BatchGenerationStats {
                slots: prompts.len(),
                total_prompt_tokens,
                total_decode_tokens,
                prefill_tok_s,
                aggregate_decode_tok_s,
                per_slot_decode_tok_s,
                effective_bandwidth_gbs,
            },
        ))
    }

    /// Greedy generation over multiple prompts respecting active runtime LoRA with per-prompt
    /// early stopping (`should_stop(prompt_idx, generated_tokens)`). Uses continuous batched
    /// decode when supported by the architecture (`Standard`, `Qwen4`, `Gemma4`), otherwise
    /// falls back cleanly to single-sequence greedy decode.
    pub fn generate_batch_greedy_with_early_stop(
        &self,
        prompts: &[Vec<u32>],
        max_tokens: usize,
        mut should_stop: impl FnMut(usize, &[u32]) -> bool,
    ) -> Result<Vec<Vec<u32>>> {
        if prompts.is_empty() || max_tokens == 0 {
            return Ok(vec![Vec::new(); prompts.len()]);
        }
        let resolved_lora = self.resolve_lora(None)?;
        let lora_ctx = resolved_lora.context();
        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0 {
            for prompt in prompts {
                if let Some(&bad_tok) = prompt.iter().find(|&&t| (t as usize) >= vocab_size) {
                    return Err(EngineError::Kernel(
                        dubu_kernels::kernels::KernelError::InvalidArg(format!(
                            "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
                        )),
                    ));
                }
            }
        }
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bos = self.tokenizer.bos_token_id.unwrap_or(0);
        let mut results = vec![Vec::new(); prompts.len()];
        let is_dist = self.model.dist.is_some();
        let use_batched = !is_dist
            && self.model.supports_decode_batch_for_kv(kv.config.dtype)
            && (lora_ctx.is_none() || self.model.supports_decode_batch_lora());

        if !use_batched {
            for (p_idx, prompt) in prompts.iter().enumerate() {
                let toks: &[u32] = if prompt.is_empty() {
                    std::slice::from_ref(&bos)
                } else {
                    prompt.as_slice()
                };
                if toks.len() > max_len {
                    return Err(EngineError::Kernel(
                        dubu_kernels::kernels::KernelError::InvalidArg(format!(
                            "prompt length {} exceeds max context length {max_len}",
                            toks.len()
                        )),
                    ));
                }
                let mut seq = kv.new_sequence(&self.dev);
                let run_res = (|| -> Result<()> {
                    kv.ensure_capacity(&self.dev, &mut seq, toks.len())?;
                    let mut pos = 0usize;
                    while pos < toks.len() {
                        let end = (pos + scratch.max_batch).min(toks.len());
                        let is_last = end == toks.len();
                        let chunk = &toks[pos..end];
                        if is_dist {
                            self.broadcast_cmd(&WorkerCommand::Forward {
                                tokens: chunk.to_vec(),
                                start_pos: pos,
                                need_logits: false,
                                need_argmax: is_last,
                            })?;
                        }
                        self.model.forward_tokens_gpu_with_lora(
                            chunk,
                            &mut kv,
                            &mut seq,
                            pos,
                            &mut scratch,
                            is_last,
                            lora_ctx,
                        )?;
                        pos = end;
                    }
                    let mut next_tok = self.model.argmax_next_token(&scratch)?;
                    results[p_idx].push(next_tok);
                    while !self.tokenizer.is_stop_token(next_tok)
                        && results[p_idx].len() < max_tokens
                        && seq.seq_len < max_len
                        && !should_stop(p_idx, &results[p_idx])
                    {
                        let cur_pos = seq.seq_len;
                        if is_dist {
                            self.broadcast_cmd(&WorkerCommand::Forward {
                                tokens: vec![next_tok],
                                start_pos: cur_pos,
                                need_logits: false,
                                need_argmax: true,
                            })?;
                        }
                        self.model.forward_tokens_gpu_with_lora(
                            &[next_tok],
                            &mut kv,
                            &mut seq,
                            cur_pos,
                            &mut scratch,
                            true,
                            lora_ctx,
                        )?;
                        next_tok = self.model.argmax_next_token(&scratch)?;
                        results[p_idx].push(next_tok);
                    }
                    Ok(())
                })();
                kv.free_sequence(&mut seq);
                if is_dist {
                    let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
                    run_res?;
                    reset_res?;
                } else {
                    run_res?;
                }
            }
            return Ok(results);
        }

        let max_slots = MAX_SPEC_VERIFY_K.min(scratch.max_batch).max(1);
        for (base_idx, chunk_prompts) in prompts.chunks(max_slots).enumerate() {
            let slot_offset = base_idx * max_slots;
            let n = chunk_prompts.len();
            let mut seqs: Vec<_> = (0..n).map(|_| kv.new_sequence(&self.dev)).collect();
            let chunk_res = (|| -> Result<()> {
                let mut last_toks = vec![0u32; n];
                let mut stopped = vec![false; n];
                for (s_idx, prompt) in chunk_prompts.iter().enumerate() {
                    let toks: &[u32] = if prompt.is_empty() {
                        std::slice::from_ref(&bos)
                    } else {
                        prompt.as_slice()
                    };
                    if toks.len() > max_len {
                        return Err(EngineError::Kernel(
                            dubu_kernels::kernels::KernelError::InvalidArg(format!(
                                "prompt length {} exceeds max context length {max_len}",
                                toks.len()
                            )),
                        ));
                    }
                    kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                    let mut pos = 0usize;
                    while pos < toks.len() {
                        let chunk_end = (pos + scratch.max_batch).min(toks.len());
                        let is_last = chunk_end == toks.len();
                        self.model.forward_tokens_gpu_with_lora(
                            &toks[pos..chunk_end],
                            &mut kv,
                            &mut seqs[s_idx],
                            pos,
                            &mut scratch,
                            is_last,
                            lora_ctx,
                        )?;
                        pos = chunk_end;
                    }
                    let first_tok = self.model.argmax_next_token(&scratch)?;
                    let g_idx = slot_offset + s_idx;
                    results[g_idx].push(first_tok);
                    last_toks[s_idx] = first_tok;
                    stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                        || results[g_idx].len() >= max_tokens
                        || seqs[s_idx].seq_len >= max_len
                        || should_stop(g_idx, &results[g_idx]);
                }
                while (0..n).any(|i| !stopped[i]) {
                    let active_indices: Vec<usize> = (0..n).filter(|&i| !stopped[i]).collect();
                    let active_toks: Vec<u32> =
                        active_indices.iter().map(|&i| last_toks[i]).collect();
                    let mut active_seqs = collect_slot_seqs_mut(&mut seqs, &active_indices)?;
                    self.model.forward_decode_batch_logits_gpu_with_lora(
                        &active_toks,
                        &mut kv,
                        &mut active_seqs,
                        &mut scratch,
                        lora_ctx,
                    )?;
                    let next_toks = self
                        .model
                        .argmax_batch_logits(&scratch, active_toks.len())?;
                    for (&s_idx, &nt) in active_indices.iter().zip(next_toks.iter()) {
                        let g_idx = slot_offset + s_idx;
                        results[g_idx].push(nt);
                        last_toks[s_idx] = nt;
                        if self.tokenizer.is_stop_token(nt)
                            || results[g_idx].len() >= max_tokens
                            || seqs[s_idx].seq_len >= max_len
                            || should_stop(g_idx, &results[g_idx])
                        {
                            stopped[s_idx] = true;
                        }
                    }
                }
                Ok(())
            })();
            for s in &mut seqs {
                kv.free_sequence(s);
            }
            chunk_res?;
        }
        Ok(results)
    }
}
