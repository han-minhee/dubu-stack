use super::*;

impl GpuMiniMaxH3DitModel {
    /// Execute one transformer block in-place on `hidden` (`[seq_len, hidden_size]`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_gpu(
        &self,
        hidden: &GpuBuffer,
        seq_len: usize,
        blk: &GpuMiniMaxH3Block,
        coords_u32: Option<&GpuBuffer>,
        adaln_emb_gpu: Option<&GpuBuffer>,
        scratch: &MiniMaxH3GpuScratch,
    ) {
        self.run_block_gpu_with_npu(
            hidden,
            seq_len,
            blk,
            coords_u32,
            adaln_emb_gpu,
            scratch,
            None,
        );
    }

    /// Execute one transformer block in-place with optional unified GPU||NPU linear offload.
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_gpu_with_npu(
        &self,
        hidden: &GpuBuffer,
        seq_len: usize,
        blk: &GpuMiniMaxH3Block,
        coords_u32: Option<&GpuBuffer>,
        adaln_emb_gpu: Option<&GpuBuffer>,
        scratch: &MiniMaxH3GpuScratch,
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) {
        self.run_block_gpu_with_options(
            hidden,
            seq_len,
            blk,
            coords_u32,
            adaln_emb_gpu,
            scratch,
            npu,
            None,
            0,
        );
    }

    /// Execute one transformer block in-place with optional NPU offload and block-sparse
    /// Radial Attention schedule (prefix tokens attend densely and act as sinks).
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_gpu_with_options(
        &self,
        hidden: &GpuBuffer,
        seq_len: usize,
        blk: &GpuMiniMaxH3Block,
        coords_u32: Option<&GpuBuffer>,
        adaln_emb_gpu: Option<&GpuBuffer>,
        scratch: &MiniMaxH3GpuScratch,
        npu: Option<&dubu_npu::npu::NpuSession>,
        radial: Option<&GpuRadialSchedule>,
        prefix_tokens: usize,
    ) {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let attn_dim = cfg.num_heads * cfg.head_dim;
        let mlp = cfg.mlp_hidden;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let has_adaln = if let (Some(proj), Some(emb)) = (&blk.adaln_proj, adaln_emb_gpu) {
            proj.forward(dev, emb, &scratch.mod_params, &scratch.gemm, 1);
            true
        } else {
            false
        };

        if has_adaln {
            let shift1 = scratch.mod_params.slice_elems(0, d);
            let scale1 = scratch.mod_params.slice_elems(d, d);
            rms_norm_modulate_gpu(
                dev,
                hidden,
                &blk.norm1,
                &scale1,
                &shift1,
                &scratch.normed,
                seq_len,
                d,
                1e-6,
                true,
            );
        } else {
            norm::rms_norm(dev, hidden, &blk.norm1, &scratch.normed, seq_len, d, 1e-6);
        }

        if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
            dev,
            npu,
            &blk.qkv_proj,
            &scratch.normed,
            &scratch.qkv,
            &scratch.gemm.partial,
            seq_len,
        ) {
            blk.qkv_proj
                .forward(dev, &scratch.normed, &scratch.qkv, &scratch.gemm, seq_len);
        }
        split_qkv_gpu(
            dev,
            &scratch.qkv,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            seq_len,
            attn_dim,
        );

        // Per-head QK RMSNorm ([seq_len * num_heads, head_dim]).
        let total_heads = seq_len * cfg.num_heads;
        if let Some(coords) = coords_u32 {
            rms_norm_3d_rope_inplace_gpu(
                dev,
                &scratch.q,
                &blk.q_norm,
                coords,
                &self.rope_inv_freq,
                &scratch.q_normed,
                seq_len,
                cfg.num_heads,
                cfg.head_dim,
                self.rope_inv_freq_len,
                1e-6,
            );
            rms_norm_3d_rope_inplace_gpu(
                dev,
                &scratch.k,
                &blk.k_norm,
                coords,
                &self.rope_inv_freq,
                &scratch.k_normed,
                seq_len,
                cfg.num_heads,
                cfg.head_dim,
                self.rope_inv_freq_len,
                1e-6,
            );
            if let Some(sched) = radial {
                radial_bidirectional_attention_gpu(
                    dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    &scratch.attn,
                    seq_len,
                    seq_len,
                    prefix_tokens,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                    sched,
                );
            } else {
                bidirectional_attention_gpu(
                    dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    &scratch.attn,
                    seq_len,
                    seq_len,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                );
            }
        } else {
            norm::rms_norm(
                dev,
                &scratch.q,
                &blk.q_norm,
                &scratch.q_normed,
                total_heads,
                cfg.head_dim,
                1e-6,
            );
            norm::rms_norm(
                dev,
                &scratch.k,
                &blk.k_norm,
                &scratch.k_normed,
                total_heads,
                cfg.head_dim,
                1e-6,
            );
            bidirectional_attention_gpu(
                dev,
                &scratch.q_normed,
                &scratch.k_normed,
                &scratch.v,
                &scratch.attn,
                seq_len,
                seq_len,
                cfg.num_heads,
                cfg.num_heads,
                cfg.head_dim,
                scale,
            );
        }

        if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
            dev,
            npu,
            &blk.out_proj,
            &scratch.attn,
            &scratch.proj_out,
            &scratch.gemm.partial,
            seq_len,
        ) {
            blk.out_proj.forward(
                dev,
                &scratch.attn,
                &scratch.proj_out,
                &scratch.gemm,
                seq_len,
            );
        }
        if has_adaln {
            let gate1 = scratch.mod_params.slice_elems(2 * d, d);
            norm::residual_gated_add(dev, hidden, &gate1, &scratch.proj_out, seq_len, d, true);
        } else {
            add_inplace_gpu(dev, hidden, &scratch.proj_out, seq_len * d);
        }

        if has_adaln {
            let shift2 = scratch.mod_params.slice_elems(3 * d, d);
            let scale2 = scratch.mod_params.slice_elems(4 * d, d);
            rms_norm_modulate_gpu(
                dev,
                hidden,
                &blk.norm2,
                &scale2,
                &shift2,
                &scratch.normed,
                seq_len,
                d,
                1e-6,
                true,
            );
        } else {
            norm::rms_norm(dev, hidden, &blk.norm2, &scratch.normed, seq_len, d, 1e-6);
        }

        if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
            dev,
            npu,
            &blk.mlp_fc1,
            &scratch.normed,
            &scratch.fc1_out,
            &scratch.gemm.partial,
            seq_len,
        ) {
            blk.mlp_fc1.forward(
                dev,
                &scratch.normed,
                &scratch.fc1_out,
                &scratch.gemm,
                seq_len,
            );
        }
        split_gate_up_swiglu_gpu(dev, &scratch.fc1_out, &scratch.swiglu_act, seq_len, mlp);
        if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
            dev,
            npu,
            &blk.mlp_fc2,
            &scratch.swiglu_act,
            &scratch.proj_out,
            &scratch.gemm.partial,
            seq_len,
        ) {
            blk.mlp_fc2.forward(
                dev,
                &scratch.swiglu_act,
                &scratch.proj_out,
                &scratch.gemm,
                seq_len,
            );
        }
        if has_adaln {
            let gate2 = scratch.mod_params.slice_elems(5 * d, d);
            norm::residual_gated_add(dev, hidden, &gate2, &scratch.proj_out, seq_len, d, true);
        } else {
            add_inplace_gpu(dev, hidden, &scratch.proj_out, seq_len * d);
        }
    }

    /// Total GPU VRAM bytes occupied by all model weights on device.
    pub fn weight_vram_bytes(&self) -> u64 {
        let refiner: u64 = self
            .token_refiner_blocks
            .iter()
            .map(GpuMiniMaxH3Block::vram_bytes)
            .sum();
        let blocks: u64 = self.blocks.iter().map(GpuMiniMaxH3Block::vram_bytes).sum();
        let vecs = ((self.rope_inv_freq.len
            + self.token_refiner_final_norm.len
            + self.final_norm.len) as u64)
            * 4;
        self.condition_proj.vram_bytes()
            + self.video_patch_proj.vram_bytes()
            + refiner
            + blocks
            + self.final_adaln_proj.vram_bytes()
            + self.final_video_out.vram_bytes()
            + vecs
    }

    /// Run a single GPU flow-matching DiT forward step predicting velocity over `shape`.
    pub fn forward_step_gpu(
        &self,
        noisy_latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached(noisy_latent, shape, sigma, text_cond, plan, 0, 1, None)
    }

    /// Run a single GPU flow-matching DiT forward step with optional TeaCache residual reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached(
        &self,
        noisy_latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
        step_idx: usize,
        total_steps: usize,
        cache: Option<&mut TeaCacheGpuState>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_with_options(
            noisy_latent,
            shape,
            sigma,
            text_cond,
            plan,
            step_idx,
            total_steps,
            cache,
            None,
        )
    }

    /// Run a single GPU flow-matching DiT forward step with optional TeaCache/TaylorSeer
    /// residual caching and optional block-sparse Radial Attention.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_with_options(
        &self,
        noisy_latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheGpuState>,
        radial: Option<&GpuRadialSchedule>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let patch = cfg.patch_size as usize;
        let text_len = plan.text_token_count;
        ensure!(
            text_cond.len() == text_len * cfg.condition_dim,
            "text_cond len ({}) != {text_len}*{}",
            text_cond.len(),
            cfg.condition_dim
        );
        let patches = patchify_latent(noisy_latent, shape, patch)?;
        let target_len = patches.len() / cfg.patch_in_dim;
        ensure!(
            target_len == plan.target_token_count,
            "target token count ({target_len}) != plan ({})",
            plan.target_token_count
        );

        let total_len = text_len + target_len;
        let d = cfg.hidden_size;
        let scratch = MiniMaxH3GpuScratch::new(dev, cfg, total_len.max(1));

        // 1. Project & refine text conditioning tokens on GPU.
        let text_in_gpu = dev.create_f32(text_cond);
        let text_hidden = dev.empty_f32(text_len * d);
        self.condition_proj
            .forward(dev, &text_in_gpu, &text_hidden, &scratch.gemm, text_len);
        for blk in &self.token_refiner_blocks {
            self.run_block_gpu(&text_hidden, text_len, blk, None, None, &scratch);
        }
        let text_refined = dev.empty_f32(text_len * d);
        norm::rms_norm(
            dev,
            &text_hidden,
            &self.token_refiner_final_norm,
            &text_refined,
            text_len,
            d,
            1e-6,
        );

        // 2. Project patchified latent tokens & concatenate `[text, image]` on GPU.
        let patches_gpu = dev.create_f32(&patches);
        let img_hidden = dev.empty_f32(target_len * d);
        self.video_patch_proj
            .forward(dev, &patches_gpu, &img_hidden, &scratch.gemm, target_len);

        let hidden = dev.empty_f32(total_len * d);
        concat_rows_gpu(
            dev,
            &text_refined,
            &img_hidden,
            &hidden,
            text_len,
            target_len,
            d,
        );

        // 3. Interpolate timestep embedding & upload 3D RoPE coords.
        let adaln_emb = lookup_adaln_embedding(
            &self.adaln_t_table,
            cfg.adaln_table_size,
            cfg.adaln_embed_dim,
            sigma,
        )?;
        let adaln_emb_gpu = dev.create_f32(&adaln_emb);
        self.final_adaln_proj
            .forward(dev, &adaln_emb_gpu, &scratch.mod_params, &scratch.gemm, 1);

        // 4. Decide TeaCache reuse vs executing all DiT blocks on GPU.
        let decision = if let Some(st) = cache.as_deref_mut() {
            let fp_buf = scratch.mod_params.slice_elems(0, 2 * d);
            let fp = dev
                .read_f32(&fp_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 teacache fingerprint: {e}"))?;
            st.decide(step_idx, total_steps, &fp)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            if let Some(st) = cache.as_deref() {
                st.apply_residual_gpu(dev, &hidden, total_len * d)?;
            }
        } else {
            let hidden_in_snap = if cache.is_some() {
                let snap = dev.empty_f32(total_len * d);
                copy_gpu(dev, &hidden, &snap, total_len * d);
                Some(snap)
            } else {
                None
            };
            let coords_gpu = if plan.rope_coords.len() == total_len {
                Some(upload_rope_coords_3d(dev, &plan.rope_coords))
            } else {
                None
            };
            for blk in &self.blocks {
                self.run_block_gpu_with_options(
                    &hidden,
                    total_len,
                    blk,
                    coords_gpu.as_ref(),
                    Some(&adaln_emb_gpu),
                    &scratch,
                    None,
                    radial,
                    text_len,
                );
            }
            if let (Some(st), Some(snap)) = (cache, hidden_in_snap.as_ref()) {
                st.store_residual_gpu(dev, &hidden, snap, total_len * d);
            }
            // Refresh `final_adaln_proj` in `scratch.mod_params` (overwritten by block adaln_proj).
            self.final_adaln_proj.forward(
                dev,
                &adaln_emb_gpu,
                &scratch.mod_params,
                &scratch.gemm,
                1,
            );
        }

        // 5. Final AdaLN modulation + output projection on target image tokens.
        let target_slice = hidden.slice_elems(text_len * d, target_len * d);
        let f_shift = scratch.mod_params.slice_elems(0, d);
        let f_scale = scratch.mod_params.slice_elems(d, d);
        rms_norm_modulate_gpu(
            dev,
            &target_slice,
            &self.final_norm,
            &f_scale,
            &f_shift,
            &scratch.normed,
            target_len,
            d,
            1e-6,
            true,
        );
        let pred_gpu = dev.empty_f32(target_len * cfg.video_out_dim);
        self.final_video_out
            .forward(dev, &scratch.normed, &pred_gpu, &scratch.gemm, target_len);

        let pred_tokens = dev
            .read_f32(&pred_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 pred_tokens: {e}"))?;
        unpatchify_latent(&pred_tokens, shape, patch)
    }

    /// Execute a full Rectified Flow Euler denoising pass on GPU using `pdd_sigmas` when available.
    pub fn denoise_gpu(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
    ) -> Result<Vec<f32>> {
        let (out, _) = self.denoise_gpu_with_teacache(
            initial_latent,
            shape,
            text_cond,
            plan,
            TeaCacheConfig::disabled(),
        )?;
        Ok(out)
    }

    /// Execute a full Rectified Flow Euler denoising pass on GPU with TeaCache residual caching.
    pub fn denoise_gpu_with_teacache(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
        cache_cfg: TeaCacheConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats)> {
        let sigmas = match &self.config.pdd_sigmas {
            Some(s) if s.len() >= 2 => s.clone(),
            _ => RectifiedFlowSchedule::new(self.config.default_steps, self.config.default_shift)?
                .sigmas(),
        };
        let total_steps = sigmas.len().saturating_sub(1);
        let mut cache_state = TeaCacheGpuState::new(cache_cfg);
        let mut sample = initial_latent.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step_gpu_cached(
                &sample,
                shape,
                pair[0],
                text_cond,
                plan,
                step_idx,
                total_steps,
                if cache_cfg.is_active() {
                    Some(&mut cache_state)
                } else {
                    None
                },
            )?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        Ok((sample, cache_state.stats()))
    }

    /// Execute a full Rectified Flow Euler denoising pass on GPU with opt-in TaylorSeer
    /// forecast-gated residual caching over the configured (optionally non-uniform)
    /// `pdd_sigmas` schedule. Auto-disables cleanly on 1-4 step distilled runs.
    pub fn denoise_gpu_with_taylorseer(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
        taylor_cfg: TaylorSeerConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats, TaylorSeerStats)> {
        self.denoise_gpu_with_radial_and_taylorseer(
            initial_latent,
            shape,
            text_cond,
            plan,
            taylor_cfg,
            None,
        )
    }

    /// Execute a full Rectified Flow Euler denoising pass on GPU combining optional
    /// block-sparse Radial Attention with opt-in TaylorSeer forecast-gated residual caching.
    pub fn denoise_gpu_with_radial_and_taylorseer(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
        taylor_cfg: TaylorSeerConfig,
        radial: Option<&GpuRadialSchedule>,
    ) -> Result<(Vec<f32>, TeaCacheStats, TaylorSeerStats)> {
        let sigmas = match &self.config.pdd_sigmas {
            Some(s) if s.len() >= 2 => s.clone(),
            _ => RectifiedFlowSchedule::new(self.config.default_steps, self.config.default_shift)?
                .sigmas(),
        };
        let total_steps = sigmas.len().saturating_sub(1);
        let (enabled, resolved_taylor, cache_cfg) =
            resolve_taylorseer_cache(taylor_cfg, total_steps);
        let mut cache_state = TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_latent.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            if enabled {
                cache_state.set_step_coordinate(Some(-(pair[0] as f64)));
            }
            let vel = self.forward_step_gpu_with_options(
                &sample,
                shape,
                pair[0],
                text_cond,
                plan,
                step_idx,
                total_steps,
                enabled.then_some(&mut cache_state),
                radial,
            )?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        let taylor_stats = if enabled {
            cache_state.taylor_stats()
        } else {
            TaylorSeerStats::auto_disabled(total_steps)
        };
        Ok((sample, cache_state.stats(), taylor_stats))
    }
}

impl DiffusionBackend for GpuMiniMaxH3DitModel {
    fn name(&self) -> &'static str {
        "minimax-h3-dit-gpu"
    }

    fn modality(&self) -> DiffusionModality {
        self.config.modality
    }

    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>> {
        ensure!(
            conditioning.len().is_multiple_of(self.config.condition_dim),
            "conditioning len not divisible by condition_dim"
        );
        let text_tokens = conditioning.len() / self.config.condition_dim;
        let pixel_h = (shape.height as u32) * self.config.spatial_downsample;
        let pixel_w = (shape.width as u32) * self.config.spatial_downsample;
        let plan = MiniMaxH3ConditioningPlan::build(
            &self.config,
            text_tokens,
            &[],
            pixel_w,
            pixel_h,
            shape.frames as u32,
        )?;
        self.forward_step_gpu(latent, shape, sigma, conditioning, &plan)
    }
}

// ============================================================================
// GPU-Accelerated MiniMax H3 2D ViT Image VAE Decoder
// ============================================================================
