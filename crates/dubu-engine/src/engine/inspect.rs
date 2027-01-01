use dubu_core::core::{DeviceProfile, SsdOffloadStats};
use dubu_dist::dist::WorkerCommand;
use dubu_kv::kv::{
    KvCompactionStats, KvDType, KvOffloadStats, KvPersistStats, KvRopeShiftSpec, PrefixMatchInfo,
};
#[cfg(feature = "model-gemma4")]
use dubu_models::models::Gemma4DecodeProfile;
#[cfg(feature = "model-hy4-flash")]
use dubu_models::models::Hy4FlashDecodeProfile;
#[cfg(feature = "model-minimax-m3")]
use dubu_models::models::MiniMaxM3DecodeProfile;
#[cfg(feature = "model-qwen4")]
use dubu_models::models::Qwen4DecodeProfile;
use dubu_models::models::{
    HereticTargetSpec, LayerSpec, ModelArch, ScopedForwardOptions, ScopedForwardOutput,
    ScopedForwardProfile,
};
use dubu_tokenizer::tokenizer::ChatMessage;
use std::time::Instant;

use crate::engine::*;

impl Engine {
    pub fn profile(&self) -> &DeviceProfile {
        &self.dev.profile
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.tokenizer.apply_chat_template(messages, true)
    }

    pub fn format_chat_with_reasoning(&self, messages: &[ChatMessage], reasoning: bool) -> String {
        self.tokenizer
            .apply_chat_template_with_reasoning(messages, true, reasoning)
    }

    /// Number of currently allocated KV blocks across active requests and prefix cache.
    pub fn kv_used_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .used_blocks()
    }

    /// Number of KV blocks immediately available for new allocations (free + evictable prefix blocks).
    pub fn kv_available_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .available_block_count()
    }

    /// Total physical KV blocks configured for this engine.
    pub fn kv_max_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .max_blocks()
    }

    pub fn kv_cache_bytes(&self) -> u64 {
        let kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.config.total_bytes()
    }

    pub fn kv_dtype(&self) -> KvDType {
        let kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.config.dtype
    }

    pub fn max_context_len(&self) -> usize {
        self.context_len
    }

    /// Reserve whole KV pages for the lifetime of a full-context chat request.
    pub fn try_reserve_chat(&self, tokens: usize) -> Option<tokio::sync::OwnedSemaphorePermit> {
        let pages = u32::try_from(tokens.div_ceil(self.kv_block_size)).ok()?;
        self.chat_blocks.clone().try_acquire_many_owned(pages).ok()
    }

    /// A long prefill owns the KV lock. Model discovery must remain responsive.
    pub fn try_kv_compaction_stats(&self) -> Option<KvCompactionStats> {
        self.kv.try_lock().ok().map(|kv| kv.compaction_stats())
    }

    pub fn kv_compaction_stats(&self) -> KvCompactionStats {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .compaction_stats()
    }

    /// Snapshot the validated topology graph, dual-quota ledger, and residency state.
    pub fn topology_summary(&self) -> TopologyRuntimeSummary {
        self.topology.summary()
    }

    /// Snapshot paged KV offload, TBW suppression, stale-CQE, and retirement counters.
    pub fn kv_offload_stats(&self) -> KvOffloadStats {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .offload_stats()
    }

    /// Read-only contiguous prefix match against the LoRA-scoped radix index.
    pub fn match_prefix_len(&self, tokens: &[u32], lora_scope: u64) -> PrefixMatchInfo {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .match_prefix_len(tokens, lora_scope)
    }

    /// Flush RAM-resident committed prefix blocks and recurrent checkpoints to persistent storage.
    pub fn flush_kv_cache(&self) -> Result<usize> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(kv.flush_kv_cache(&self.dev)?)
    }

    /// Atomically persist the KV manifest to disk (no-op when persistence is disabled).
    pub fn save_kv_manifest(&self) -> Result<()> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(kv.save_kv_manifest()?)
    }

    /// Snapshot persistent NVMe KV cache telemetry.
    pub fn kv_persist_stats(&self) -> KvPersistStats {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .persist_stats()
    }

    /// Re-evaluate NPU prefill throttling against the host memory controller contention group.
    pub fn refresh_npu_contention_throttle(
        &self,
        decode_itl_base_ms: f64,
        decode_itl_p99_target_ms: f64,
        requested_npu_bw_bytes_per_sec: f64,
    ) -> dubu_core::plan::NpuThrottleDecision {
        self.topology.refresh_npu_contention_throttle(
            &self.npu,
            decode_itl_base_ms,
            decode_itl_p99_target_ms,
            requested_npu_bw_bytes_per_sec,
        )
    }

    /// Forward a 1 Hz cgroup v2 memory accounting sample to the KV spill store controller.
    pub fn observe_cgroup_sample(
        &self,
        sample: dubu_core::ledger::CgroupMemorySample,
    ) -> Option<dubu_core::ledger::DualPathRoutingAdvice> {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe_cgroup_sample(sample)
    }

    pub fn count_chat_tokens(&self, messages: &[ChatMessage]) -> usize {
        let prompt = self.format_chat(messages);
        self.tokenizer
            .encode(&prompt, self.tokenizer.add_bos_token)
            .len()
    }

    pub fn kv_rope_shift_spec(&self) -> Option<KvRopeShiftSpec> {
        match self.model.config.arch {
            ModelArch::DeepSeekV41
            | ModelArch::MiniMaxM3
            | ModelArch::Gemma4
            | ModelArch::MuseGlimmer => None,
            _ => {
                let raw_rot = self.model.config.frontier.rope_dim;
                let rot_dim = if raw_rot == 0 {
                    self.model.config.head_dim
                } else {
                    raw_rot.min(self.model.config.head_dim)
                };
                Some(KvRopeShiftSpec {
                    rot_dim,
                    rope_offset: self.model.config.frontier.rope_offset,
                    theta: self.model.config.rope_theta,
                    neox: self.model.config.rope_neox,
                })
            }
        }
    }

    pub fn scratch_bytes(&self) -> u64 {
        let scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.byte_len()
    }

    pub fn max_batch(&self) -> usize {
        let scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.max_batch
    }

    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        self.model.layer_specs()
    }

    pub fn original_n_layers(&self) -> usize {
        self.model.original_n_layers
    }

    pub fn loaded_n_layers(&self) -> usize {
        self.model.config.n_layers
    }

    /// Benchmark a scoped forward pass (`layer`, `partial`, or `full`) at context depth `kv_pos`.
    /// Returns `(pipelined_latency_samples_ms, synced_operator_profile)`.
    pub fn bench_scoped_forward(
        &self,
        tokens: &[u32],
        kv_pos: usize,
        opts: &ScopedForwardOptions,
        warmup_iters: usize,
        iters: usize,
    ) -> Result<(Vec<f64>, ScopedForwardProfile)> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);

        let is_dist = self.model.dist.is_some();
        let res = (|| -> Result<(Vec<f64>, ScopedForwardProfile)> {
            kv.ensure_capacity(&self.dev, &mut seq, kv_pos + tokens.len())?;
            let vocab = self.tokenizer.vocab_size().max(1);
            let mut pos = 0usize;
            while pos < kv_pos {
                let chunk_end = (pos + scratch.max_batch).min(kv_pos);
                let chunk: Vec<u32> = (pos..chunk_end)
                    .map(|i| ((i * 7 + 3) % vocab) as u32)
                    .collect();
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::Forward {
                        tokens: chunk.clone(),
                        start_pos: pos,
                        need_logits: false,
                        need_argmax: false,
                    })?;
                }
                self.model.forward_tokens_gpu(
                    &chunk,
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                    false,
                )?;
                pos = chunk_end;
            }
            self.dev.sync()?;

            if !opts.run_embed {
                self.model.seed_residual_from_tokens(tokens, &mut scratch)?;
            }

            let pipe_opts = ScopedForwardOptions {
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
                sync_profile: false,
                capture_layer_hidden: false,
                capture_embed_hidden: false,
                capture_module_io: false,
            };

            let scoped_cmd = WorkerCommand::ForwardScoped {
                tokens: tokens.to_vec(),
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
            };

            for _ in 0..warmup_iters {
                if is_dist {
                    self.broadcast_cmd(&scoped_cmd)?;
                }
                self.model.forward_scoped(
                    tokens,
                    &mut kv,
                    &mut seq,
                    kv_pos,
                    &mut scratch,
                    &pipe_opts,
                )?;
                self.dev.sync()?;
                kv.rollback(&mut seq, kv_pos);
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::RollbackKv { target_len: kv_pos })?;
                }
            }

            let mut samples = Vec::with_capacity(iters.max(1));
            for _ in 0..iters.max(1) {
                self.dev.sync()?;
                let t0 = Instant::now();
                if is_dist {
                    self.broadcast_cmd(&scoped_cmd)?;
                }
                self.model.forward_scoped(
                    tokens,
                    &mut kv,
                    &mut seq,
                    kv_pos,
                    &mut scratch,
                    &pipe_opts,
                )?;
                self.dev.sync()?;
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                kv.rollback(&mut seq, kv_pos);
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::RollbackKv { target_len: kv_pos })?;
                }
            }

            let sync_opts = ScopedForwardOptions {
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
                sync_profile: true,
                capture_layer_hidden: false,
                capture_embed_hidden: false,
                capture_module_io: false,
            };
            self.dev.reset_launch_count();
            if is_dist {
                self.broadcast_cmd(&scoped_cmd)?;
            }
            let out = self.model.forward_scoped(
                tokens,
                &mut kv,
                &mut seq,
                kv_pos,
                &mut scratch,
                &sync_opts,
            )?;
            Ok((samples, out.profile))
        })();

        kv.free_sequence(&mut seq);
        if is_dist {
            let _ = self.broadcast_cmd(&WorkerCommand::ResetKv);
        }
        res
    }

    /// Capture per-layer hidden activations for `tokens` across the requested scope.
    pub fn capture_scoped_activations(
        &self,
        tokens: &[u32],
        opts: &ScopedForwardOptions,
    ) -> Result<ScopedForwardOutput> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let cap_opts = ScopedForwardOptions {
            layer_indices: opts.layer_indices.clone(),
            run_embed: opts.run_embed,
            run_lm_head: opts.run_lm_head,
            sync_profile: false,
            capture_layer_hidden: true,
            capture_embed_hidden: false,
            capture_module_io: false,
        };
        let is_dist = self.model.dist.is_some();
        if is_dist {
            self.broadcast_cmd(&WorkerCommand::ForwardScoped {
                tokens: tokens.to_vec(),
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
            })?;
        }
        let res = self
            .model
            .forward_scoped(tokens, &mut kv, &mut seq, 0, &mut scratch, &cap_opts);
        kv.free_sequence(&mut seq);
        if is_dist {
            self.broadcast_cmd(&WorkerCommand::ResetKv)?;
        }
        Ok(res?)
    }

    /// Enumerate all Heretic-modifiable targets with full unsharded global dimensions.
    pub fn heretic_targets(&self) -> Vec<HereticTargetSpec> {
        let mut specs = self.model.heretic_targets();
        if let Some(d) = self
            .model
            .dist
            .as_ref()
            .filter(|d| d.is_tp() && d.world_size() > 1)
        {
            let ws = d.world_size();
            for s in &mut specs {
                if s.tp_col_sharded {
                    s.in_dim *= ws;
                }
            }
        }
        specs
    }

    /// Dequantize a Heretic target weight to full unsharded row-major `[out_dim, in_dim]` `f32`,
    /// gathering column shards across TP ranks when distributed.
    pub fn dequantize_heretic_target(&self, tensor_name: &str) -> Result<(usize, usize, Vec<f32>)> {
        let Some(d) = self
            .model
            .dist
            .as_ref()
            .filter(|d| d.is_tp() && d.world_size() > 1)
        else {
            return Ok(self.model.dequantize_heretic_target(tensor_name)?);
        };
        if !self.model.is_heretic_target_tp_col_sharded(tensor_name) {
            return Ok(self.model.dequantize_heretic_target(tensor_name)?);
        }
        self.ensure_coordinator_rank()?;
        self.broadcast_cmd(&WorkerCommand::DequantizeHereticTarget {
            tensor_name: tensor_name.to_owned(),
        })?;
        let ws = d.world_size();
        let (rows, local_cols, local_vals) = self.model.dequantize_heretic_target(tensor_name)?;
        let full_cols = local_cols * ws;
        let mut full = vec![0.0f32; rows * full_cols];
        for r in 0..rows {
            let src = &local_vals[r * local_cols..(r + 1) * local_cols];
            full[r * full_cols..r * full_cols + local_cols].copy_from_slice(src);
        }
        let mut peer_bytes = vec![0u8; rows * local_cols * 4];
        for peer in 1..ws {
            recv_chunked_bytes(&*d.comm, peer, HERETIC_DEQUANT_TAG, &mut peer_bytes)?;
            let col0 = peer * local_cols;
            for r in 0..rows {
                let row_off = r * local_cols * 4;
                let dst = &mut full[r * full_cols + col0..r * full_cols + col0 + local_cols];
                for (out, chunk) in dst.iter_mut().zip(
                    peer_bytes[row_off..row_off + local_cols * 4]
                        .as_chunks::<4>()
                        .0,
                ) {
                    *out = f32::from_le_bytes(*chunk);
                }
            }
        }
        Ok((rows, full_cols, full))
    }

    /// Capture post-embedding/per-layer residual hidden states and/or modifiable module I/O
    /// for a single prompt sequence without running the LM head (used by pure-Rust Heretic).
    pub fn capture_heretic_io(
        &self,
        tokens: &[u32],
        capture_residuals: bool,
        capture_module_io: bool,
    ) -> Result<ScopedForwardOutput> {
        let is_dist = self.model.dist.is_some();
        if is_dist {
            self.broadcast_cmd(&WorkerCommand::CaptureHereticIo {
                tokens: tokens.to_vec(),
                capture_residuals,
                capture_module_io,
            })?;
        }
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let opts = ScopedForwardOptions {
            layer_indices: None,
            run_embed: true,
            run_lm_head: false,
            sync_profile: false,
            capture_layer_hidden: capture_residuals,
            capture_embed_hidden: capture_residuals,
            capture_module_io,
        };
        let res = (|| -> Result<ScopedForwardOutput> {
            kv.ensure_capacity(&self.dev, &mut seq, tokens.len().max(1))?;
            let max_chunk = scratch.max_batch.max(1);
            let mut pos = 0usize;
            let last_start = tokens.len().saturating_sub(max_chunk);
            while pos < last_start {
                let end = (pos + max_chunk).min(last_start);
                self.model.forward_tokens_gpu_with_lora(
                    &tokens[pos..end],
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                    false,
                    None,
                )?;
                pos = end;
            }
            Ok(self.model.forward_scoped(
                &tokens[pos..],
                &mut kv,
                &mut seq,
                pos,
                &mut scratch,
                &opts,
            )?)
        })();
        kv.free_sequence(&mut seq);
        let mut out = res?;
        if capture_module_io
            && let Some(d) = self
                .model
                .dist
                .as_ref()
                .filter(|d| d.is_tp() && d.world_size() > 1)
        {
            let ws = d.world_size();
            let mut by_name = std::collections::HashMap::with_capacity(out.module_io.len());
            for (idx, (name, _, _)) in out.module_io.iter().enumerate() {
                by_name.insert(name.clone(), idx);
            }
            for peer in 1..ws {
                let raw = recv_len_prefixed_bytes(&*d.comm, peer, HERETIC_IO_TAG)?;
                let entries = unpack_heretic_io_frame(&raw)?;
                for (name, peer_x, peer_y) in entries {
                    let Some(&idx) = by_name.get(&name) else {
                        return Err(EngineError::Dist(dubu_dist::dist::DistError::Protocol(
                            format!("heretic IO mismatch: rank {peer} sent unknown target {name}"),
                        )));
                    };
                    let (_, x_row, y_row) = &mut out.module_io[idx];
                    if y_row.len() != peer_y.len() {
                        return Err(EngineError::Dist(dubu_dist::dist::DistError::Protocol(
                            format!(
                                "heretic IO y_row length mismatch for {name}: {} vs {}",
                                y_row.len(),
                                peer_y.len()
                            ),
                        )));
                    }
                    x_row.extend_from_slice(&peer_x);
                    for (dst, &pv) in y_row.iter_mut().zip(peer_y.iter()) {
                        *dst += pv;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Prefill `tokens` respecting the active runtime LoRA and return final-position logits.
    pub fn eval_prompt_first_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let vocab_size = self.model.config.vocab_size;
        let toks: &[u32] = if tokens.is_empty() { &[0] } else { tokens };
        if vocab_size > 0
            && let Some(&bad) = toks.iter().find(|&&t| (t as usize) >= vocab_size)
        {
            return Err(EngineError::Kernel(
                dubu_kernels::kernels::KernelError::InvalidArg(format!(
                    "prompt token id {bad} out of vocab bounds (vocab_size={vocab_size})"
                )),
            ));
        }
        let is_dist = self.model.dist.is_some();
        let lora = self.resolve_lora(None)?;
        let lora_ctx = lora.context();
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Vec<f32>> {
            kv.ensure_capacity(&self.dev, &mut seq, toks.len())?;
            let max_chunk = scratch.max_batch.max(1);
            let mut pos = 0usize;
            while pos < toks.len() {
                let end = (pos + max_chunk).min(toks.len());
                let is_last = end == toks.len();
                let chunk = &toks[pos..end];
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::Forward {
                        tokens: chunk.to_vec(),
                        start_pos: pos,
                        need_logits: is_last,
                        need_argmax: false,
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
            let mut logits = self.model.read_logits(&scratch)?;
            if vocab_size > 0 && logits.len() > vocab_size {
                logits.truncate(vocab_size);
            }
            Ok(logits)
        })();
        kv.free_sequence(&mut seq);
        if is_dist {
            let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
            let logits = res?;
            reset_res?;
            return Ok(logits);
        }
        res
    }

    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.tokenizer.encode(text, self.tokenizer.add_bos_token);
        let tokens = if tokens.is_empty() {
            vec![self.tokenizer.bos_token_id.unwrap_or(0)]
        } else {
            tokens
        };
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let max_len = (kv.config.max_blocks * kv.config.block_size).max(1);
        let chunk = &tokens[..tokens.len().min(scratch.max_batch).min(max_len).max(1)];
        let res = self
            .model
            .forward_embeddings(chunk, &mut kv, &mut seq, &mut scratch);
        kv.free_sequence(&mut seq);
        Ok(res?)
    }

    #[cfg(feature = "model-gemma4")]
    pub fn profile_decode(&self) -> Result<Option<Gemma4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        // Warm up once at pos=0, then profile pos=1 decode step.
        let res = (|| -> Result<Option<Gemma4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_gemma4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-gemma4")]
    pub fn profile_prefill(&self, n_tokens: usize) -> Result<Option<Gemma4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Gemma4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_gemma4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-qwen4")]
    pub fn profile_qwen4_decode(&self) -> Result<Option<Qwen4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<Qwen4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_qwen4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-qwen4")]
    pub fn profile_qwen4_prefill(&self, n_tokens: usize) -> Result<Option<Qwen4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Qwen4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_qwen4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-minimax-m3")]
    pub fn profile_minimax_m3_decode(&self) -> Result<Option<MiniMaxM3DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<MiniMaxM3DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_minimax_m3_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-minimax-m3")]
    pub fn profile_minimax_m3_prefill(
        &self,
        n_tokens: usize,
    ) -> Result<Option<MiniMaxM3DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<MiniMaxM3DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_minimax_m3_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-hy4-flash")]
    pub fn profile_hy4_flash_decode(&self) -> Result<Option<Hy4FlashDecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<Hy4FlashDecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_hy4_flash_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "model-hy4-flash")]
    pub fn profile_hy4_flash_prefill(
        &self,
        n_tokens: usize,
    ) -> Result<Option<Hy4FlashDecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Hy4FlashDecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_hy4_flash_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn ssd_offload_stats(&self) -> Option<SsdOffloadStats> {
        self.model.weights.ssd_offload_stats()
    }

    pub fn profile_scoped_decode(&self) -> Result<ScopedForwardProfile> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<ScopedForwardProfile> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.dev.sync()?;
            let opts = ScopedForwardOptions {
                layer_indices: None,
                run_embed: true,
                run_lm_head: true,
                sync_profile: true,
                capture_layer_hidden: false,
                capture_embed_hidden: false,
                capture_module_io: false,
            };
            self.dev.reset_launch_count();
            Ok(self
                .model
                .forward_scoped(&[2u32], &mut kv, &mut seq, 1, &mut scratch, &opts)?
                .profile)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_scoped_prefill(&self, n_tokens: usize) -> Result<ScopedForwardProfile> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<ScopedForwardProfile> {
            let opts = ScopedForwardOptions {
                layer_indices: None,
                run_embed: true,
                run_lm_head: true,
                sync_profile: true,
                capture_layer_hidden: false,
                capture_embed_hidden: false,
                capture_module_io: false,
            };
            self.dev.reset_launch_count();
            Ok(self
                .model
                .forward_scoped(&tokens, &mut kv, &mut seq, 0, &mut scratch, &opts)?
                .profile)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }
}
