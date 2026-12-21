use dubu_dist::WorkerCommand;
use dubu_kv::KvCompactionPolicy;
use dubu_models::{ModelArch, ScopedForwardOptions};
use dubu_npu::NpuSession;
use std::sync::Arc;

use crate::*;

impl Engine {
    pub(crate) fn ensure_coordinator_rank(&self) -> Result<()> {
        if let Some(d) = &self.model.dist
            && d.rank() > 0
        {
            return Err(EngineError::Dist(dubu_dist::DistError::InvalidArg(
                "distributed worker ranks (rank > 0) must run run_worker_loop()".into(),
            )));
        }
        Ok(())
    }

    pub fn set_npu_session(&mut self, npu: Arc<NpuSession>) {
        self.model.set_npu_session(Some(Arc::clone(&npu)));
        self.npu = npu;
    }

    pub(crate) fn broadcast_cmd(&self, cmd: &WorkerCommand) -> Result<()> {
        self.ensure_coordinator_rank()?;
        if let Some(d) = &self.model.dist
            && d.rank() == 0
        {
            d.comm.broadcast_cmd_vec(0, cmd.encode())?;
        }
        Ok(())
    }

    /// Lockstep worker loop for `rank > 0` nodes receiving `WorkerCommand`s from rank 0.
    pub fn run_worker_loop(&self) -> Result<()> {
        let Some(d) = self.model.dist.as_ref() else {
            return Err(EngineError::Dist(dubu_dist::DistError::InvalidArg(
                "run_worker_loop requires distributed Engine".into(),
            )));
        };
        let comm = d.comm.clone();
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let mut batch_seqs: Vec<dubu_kv::SequenceKv> = Vec::new();

        loop {
            let raw = comm.broadcast_cmd_vec(0, Vec::new())?;
            match WorkerCommand::decode(&raw)? {
                WorkerCommand::Forward {
                    tokens,
                    start_pos,
                    need_logits,
                    need_argmax,
                } => {
                    self.model.forward_tokens_gpu(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                        need_logits || need_argmax,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    } else if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::ForwardVerify {
                    tokens,
                    start_pos,
                    k_return: _,
                    need_logits,
                } => {
                    let _ = self.model.forward_verify_last_k(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                    )?;
                    if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::ForwardDraft {
                    tokens,
                    start_pos,
                    need_logits,
                    need_argmax,
                } => {
                    self.model.forward_draft_token_gpu(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    } else if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::RollbackKv { target_len } => {
                    kv.rollback(&mut seq, target_len);
                }
                WorkerCommand::MatchPrefix { hashes } => {
                    let _ = kv.prepare_for_prefix_hashes(&self.dev, &mut seq, &hashes)?;
                }
                WorkerCommand::CommitPrefix { tokens } => {
                    kv.commit_prefix_blocks(&mut seq, &tokens);
                }
                WorkerCommand::CopyMtpHidden { tok_idx } => {
                    self.model.copy_qwen4_hc_stream_to_mtp(&scratch, tok_idx);
                }
                WorkerCommand::ForwardMtp {
                    prev_token,
                    mtp_pos,
                } => {
                    let _ = self.model.forward_mtp_token_gpu(
                        prev_token,
                        &mut kv,
                        &mut seq,
                        mtp_pos,
                        &mut scratch,
                    )?;
                }
                WorkerCommand::ForwardScoped {
                    tokens,
                    layer_indices,
                    run_embed,
                    run_lm_head,
                } => {
                    let worker_opts = ScopedForwardOptions {
                        layer_indices,
                        run_embed,
                        run_lm_head,
                        sync_profile: false,
                        capture_layer_hidden: false,
                        capture_embed_hidden: false,
                        capture_module_io: false,
                    };
                    let _ = self.model.forward_scoped(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        0,
                        &mut scratch,
                        &worker_opts,
                    )?;
                }
                WorkerCommand::ProfileDecode { token, start_pos } => match self.model.config.arch {
                    ModelArch::MiniMaxM3 => {
                        let _ = self.model.profile_minimax_m3_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Qwen4 => {
                        let _ = self.model.profile_qwen4_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Hy4Flash => {
                        let _ = self.model.profile_hy4_flash_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    _ => {
                        let _ = self.model.profile_gemma4_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                },
                WorkerCommand::ProfilePrefill { tokens, start_pos } => match self.model.config.arch
                {
                    ModelArch::MiniMaxM3 => {
                        let _ = self.model.profile_minimax_m3_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Qwen4 => {
                        let _ = self.model.profile_qwen4_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Hy4Flash => {
                        let _ = self.model.profile_hy4_flash_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    _ => {
                        let _ = self.model.profile_gemma4_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                },
                WorkerCommand::ResetKv => {
                    kv.free_sequence(&mut seq);
                    seq = kv.new_sequence(&self.dev);
                }
                WorkerCommand::CompactKv {
                    sink_tokens,
                    recent_tokens,
                    budget_tokens,
                    policy,
                } => {
                    let pol = if policy == 0 {
                        KvCompactionPolicy::SinkSliding {
                            sink_tokens,
                            recent_tokens,
                        }
                    } else {
                        KvCompactionPolicy::AttentionMatching {
                            sink_tokens,
                            recent_tokens,
                            budget_tokens,
                        }
                    };
                    let _ = kv.compact_sequence(
                        &self.dev,
                        &mut seq,
                        pol,
                        self.kv_rope_shift_spec(),
                        None,
                    )?;
                }
                WorkerCommand::BatchInit { n_slots } => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                    batch_seqs = (0..n_slots).map(|_| kv.new_sequence(&self.dev)).collect();
                }
                WorkerCommand::BatchPrefillSlot {
                    slot,
                    tokens,
                    start_pos,
                    is_last,
                    need_argmax,
                } => {
                    let batch_len = batch_seqs.len();
                    let s = batch_seqs.get_mut(slot).ok_or_else(|| {
                        EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(format!(
                            "BatchPrefillSlot slot {slot} out of range (len={batch_len})"
                        )))
                    })?;
                    kv.ensure_capacity(&self.dev, s, start_pos + tokens.len())?;
                    self.model.forward_tokens_gpu(
                        &tokens,
                        &mut kv,
                        s,
                        start_pos,
                        &mut scratch,
                        is_last,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    }
                }
                WorkerCommand::BatchDecodeStep {
                    active_slots,
                    tokens,
                } => {
                    let mut active_seqs = collect_slot_seqs_mut(&mut batch_seqs, &active_slots)?;
                    let _ = self.model.forward_decode_batch_gpu(
                        &tokens,
                        &mut kv,
                        &mut active_seqs,
                        &mut scratch,
                    )?;
                }
                WorkerCommand::BatchDecodePpMicro {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                } => {
                    let is_last = d.rank() + 1 == d.world_size();
                    {
                        let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                        self.model.forward_decode_batch_logits_gpu_with_lora(
                            &micro0_tokens,
                            &mut kv,
                            &mut s0,
                            &mut scratch,
                            None,
                        )?;
                    }
                    let next0 = if is_last && !micro0_tokens.is_empty() {
                        self.model
                            .argmax_batch_logits_local(&scratch, micro0_tokens.len())?
                    } else {
                        Vec::new()
                    };
                    if !micro1_tokens.is_empty() {
                        let mut s1 = collect_slot_seqs_mut(&mut batch_seqs, &micro1_slots)?;
                        self.model.forward_decode_batch_logits_gpu_with_lora(
                            &micro1_tokens,
                            &mut kv,
                            &mut s1,
                            &mut scratch,
                            None,
                        )?;
                    }
                    let next1 = if is_last && !micro1_tokens.is_empty() {
                        self.model
                            .argmax_batch_logits_local(&scratch, micro1_tokens.len())?
                    } else {
                        Vec::new()
                    };
                    let total_b = micro0_tokens.len() + micro1_tokens.len();
                    let mut combined = vec![0u32; total_b];
                    if is_last {
                        combined[..micro0_tokens.len()].copy_from_slice(&next0);
                        combined[micro0_tokens.len()..].copy_from_slice(&next1);
                    }
                    broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut combined)?;
                }
                WorkerCommand::BatchFree => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                }
                WorkerCommand::BatchPrefillPpPipeline {
                    prompts,
                    need_argmax,
                } => {
                    let is_last_rank = d.rank() + 1 == d.world_size();
                    let prefill_chunk = cluster_min_batch(&*d.comm, scratch.max_batch)?;
                    let mut first_toks = vec![0u32; prompts.len()];
                    for (s_idx, toks) in prompts.iter().enumerate() {
                        let batch_len = batch_seqs.len();
                        let s = batch_seqs.get_mut(s_idx).ok_or_else(|| {
                            EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(format!(
                                "BatchPrefillPpPipeline slot {s_idx} out of range (len={batch_len})"
                            )))
                        })?;
                        kv.ensure_capacity(&self.dev, s, toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + prefill_chunk).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                s,
                                pos,
                                &mut scratch,
                                is_last,
                            )?;
                            pos = chunk_end;
                        }
                        if is_last_rank && need_argmax {
                            first_toks[s_idx] =
                                self.model.argmax_batch_logits_local(&scratch, 1)?[0];
                        }
                    }
                    if need_argmax && !first_toks.is_empty() {
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut first_toks)?;
                    }
                }
                WorkerCommand::BatchDecodePpStream {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                    max_steps,
                } => {
                    let mut cur0 = micro0_tokens;
                    let mut cur1 = micro1_tokens;
                    for step in 0..max_steps {
                        {
                            let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                &cur0,
                                &mut kv,
                                &mut s0,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next0 = self.model.argmax_batch_logits_local(&scratch, cur0.len())?;
                        send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK0, &next0)?;
                        let stop0 = next0.iter().any(|&t| self.tokenizer.is_stop_token(t));
                        cur0 = next0;

                        {
                            let mut s1 = collect_slot_seqs_mut(&mut batch_seqs, &micro1_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                &cur1,
                                &mut kv,
                                &mut s1,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next1 = self.model.argmax_batch_logits_local(&scratch, cur1.len())?;
                        send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK1, &next1)?;
                        let stop1 = next1.iter().any(|&t| self.tokenizer.is_stop_token(t));
                        cur1 = next1;

                        if stop0 {
                            break;
                        }
                        if stop1 && step + 1 < max_steps {
                            {
                                let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    &cur0,
                                    &mut kv,
                                    &mut s0,
                                    &mut scratch,
                                    None,
                                )?;
                            }
                            let next0 =
                                self.model.argmax_batch_logits_local(&scratch, cur0.len())?;
                            send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK0, &next0)?;
                            break;
                        }
                    }
                }
                WorkerCommand::Shutdown => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                    kv.free_sequence(&mut seq);
                    break;
                }
            }
        }
        Ok(())
    }

    pub fn shutdown_workers(&self) -> Result<()> {
        self.broadcast_cmd(&WorkerCommand::Shutdown)
    }
}
