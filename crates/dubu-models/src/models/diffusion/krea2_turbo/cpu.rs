use super::*;

pub(super) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Bidirectional GQA scaled dot-product attention on CPU (`num_q_heads % num_kv_heads == 0`).
pub fn gqa_bidirectional_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(
        num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0,
        "GQA dimensions must be positive"
    );
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_q_heads
        .checked_mul(head_dim)
        .context("GQA q_dim overflow")?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .context("GQA kv_dim overflow")?;
    let q_len = seq_len
        .checked_mul(q_dim)
        .context("GQA query buffer overflow")?;
    let kv_len = seq_len
        .checked_mul(kv_dim)
        .context("GQA key/value buffer overflow")?;
    ensure!(
        q.len() == q_len && k.len() == kv_len && v.len() == kv_len,
        "GQA Q/K/V length mismatch"
    );
    let group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; q_len];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_q_heads {
        let kv_h = h / group;
        for qi in 0..seq_len {
            let q_base = (qi * num_q_heads + h) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let k_base = (ki * num_kv_heads + kv_h) * head_dim;
                let k_slice = &k[k_base..k_base + head_dim];
                let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let o_base = (qi * num_q_heads + h) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (ki, &w) in scores.iter().enumerate() {
                    let v_base = (ki * num_kv_heads + kv_h) * head_dim;
                    acc += w * inv_denom * v[v_base + d];
                }
                out[o_base + d] = acc;
            }
        }
    }
    Ok(out)
}

pub(super) fn apply_rms_mod_cpu(
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    dim: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let mut out = rms_norm(x, weight, eps)?;
    for t in 0..seq_len {
        for c in 0..dim {
            out[t * dim + c] = out[t * dim + c] * (1.0 + scale[c]) + shift[c];
        }
    }
    Ok(out)
}

/// Host-executable reference `krea-2-turbo` DiT model.
#[derive(Debug, Clone)]
pub struct Krea2TurboDitModel {
    pub config: Krea2TurboConfig,
    pub weights: Krea2TurboWeights,
}

impl Krea2TurboDitModel {
    pub fn new(config: Krea2TurboConfig, weights: Krea2TurboWeights) -> Self {
        Self { config, weights }
    }

    /// Execute one denoising step on CPU.
    ///
    /// - `img_patches`: `[grid_h * grid_w, patch_channels]`
    /// - `txt_tokens`: `[txt_len, txt_dim]`
    pub fn forward_step(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        self.forward_step_cached(
            img_patches,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one denoising step on CPU with optional TeaCache residual reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_cached(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheHostState>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("krea2 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("krea2 sequence length overflow")?;
        let d = cfg.hidden_size;
        let td = cfg.txt_dim;
        let eps = cfg.norm_eps;
        let expected_img = img_len
            .checked_mul(cfg.patch_channels)
            .context("krea2 img_patches size overflow")?;
        let expected_txt = txt_len
            .checked_mul(td)
            .context("krea2 txt_tokens size overflow")?;
        let total_elems = total_len
            .checked_mul(d)
            .context("krea2 hidden size overflow")?;

        ensure!(
            img_patches.len() == expected_img,
            "img_patches len mismatch"
        );
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");

        // 1. Refine text conditioning through `txtfusion.refiner_blocks`.
        let mut txt = txt_tokens.to_vec();
        for rblk in &self.weights.txt_refiner_blocks {
            let h = rms_norm(&txt, &rblk.prenorm, eps)?;
            let q = rms_norm(&rblk.wq.forward(&h, txt_len)?, &rblk.qnorm, eps)?;
            let k = rms_norm(&rblk.wk.forward(&h, txt_len)?, &rblk.knorm, eps)?;
            let v = rblk.wv.forward(&h, txt_len)?;
            let g = rblk.attn_gate.forward(&h, txt_len)?;
            let mut attn = gqa_bidirectional_attention_cpu(
                &q,
                &k,
                &v,
                txt_len,
                cfg.txt_num_heads,
                cfg.txt_num_heads,
                cfg.head_dim,
            )?;
            for (a, gv) in attn.iter_mut().zip(g.iter()) {
                *a *= sigmoid_f32(*gv);
            }
            let ao = rblk.wo.forward(&attn, txt_len)?;
            for (dst, src) in txt.iter_mut().zip(ao.iter()) {
                *dst += *src;
            }
            let h2 = rms_norm(&txt, &rblk.postnorm, eps)?;
            let mg = rblk.mlp_gate.forward(&h2, txt_len)?;
            let mu = rblk.mlp_up.forward(&h2, txt_len)?;
            let act: Vec<f32> = mg
                .iter()
                .zip(mu.iter())
                .map(|(&gv, &uv)| silu_f32(gv) * uv)
                .collect();
            let mo = rblk.mlp_down.forward(&act, txt_len)?;
            for (dst, src) in txt.iter_mut().zip(mo.iter()) {
                *dst += *src;
            }
        }

        // Project refined text `txt_dim -> hidden_size` via `txtmlp`.
        let txt_n = rms_norm(&txt, &self.weights.txtmlp_norm, eps)?;
        let txt_h: Vec<f32> = self
            .weights
            .txtmlp_1
            .forward(&txt_n, txt_len)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let txt_proj = self.weights.txtmlp_3.forward(&txt_h, txt_len)?;

        // 2. Timestep MLP (`tmlp` + `tproj`).
        let t_sin = sinusoidal_timestep_embedding(timestep, cfg.time_embed_dim, 10000.0);
        let t_h: Vec<f32> = self
            .weights
            .tmlp_0
            .forward(&t_sin, 1)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let t_emb: Vec<f32> = self
            .weights
            .tmlp_2
            .forward(&t_h, 1)?
            .into_iter()
            .map(silu_f32)
            .collect();
        let t_mod_base = self.weights.tproj_1.forward(&t_emb, 1)?;

        // 3. Embed image patches (`first`) & concatenate `[txt, img]`.
        let img_proj = self.weights.first.forward(img_patches, img_len)?;
        let mut x = Vec::with_capacity(total_elems);
        x.extend_from_slice(&txt_proj);
        x.extend_from_slice(&img_proj);

        let decision = if let Some(st) = cache.as_deref_mut() {
            st.decide(step_idx, total_steps, &t_mod_base)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            if let Some(st) = cache.as_deref() {
                st.apply_residual(&mut x)?;
            }
        } else {
            let x_in_snap = if cache.is_some() {
                x.clone()
            } else {
                Vec::new()
            };
            let (cos_tab, sin_tab) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);

            // 4. Execute `num_blocks` GQA gated-attention DiT blocks.
            let mod6 = d.checked_mul(6).context("krea2 modulation size overflow")?;
            ensure!(
                t_mod_base.len() == mod6,
                "krea2 t_mod_base len mismatch ({} != {mod6})",
                t_mod_base.len()
            );
            let mut m = vec![0.0f32; mod6];
            for blk in &self.weights.blocks {
                ensure!(
                    blk.mod_lin.len() == mod6,
                    "krea2 block mod_lin len mismatch ({} != {mod6})",
                    blk.mod_lin.len()
                );
                for ((dst, &a), &b) in m.iter_mut().zip(t_mod_base.iter()).zip(blk.mod_lin.iter()) {
                    *dst = a + b;
                }
                let shift1 = &m[0..d];
                let scale1 = &m[d..2 * d];
                let gate1 = &m[2 * d..3 * d];
                let shift2 = &m[3 * d..4 * d];
                let scale2 = &m[4 * d..5 * d];
                let gate2 = &m[5 * d..6 * d];

                let h = apply_rms_mod_cpu(&x, &blk.prenorm, total_len, d, scale1, shift1, eps)?;
                let mut q = rms_norm(&blk.wq.forward(&h, total_len)?, &blk.qnorm, eps)?;
                let mut k = rms_norm(&blk.wk.forward(&h, total_len)?, &blk.knorm, eps)?;
                let v = blk.wv.forward(&h, total_len)?;
                let ag = blk.attn_gate.forward(&h, total_len)?;

                apply_rotary_tables_cpu(
                    &mut q,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_q_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut k,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                )?;

                let mut attn = gqa_bidirectional_attention_cpu(
                    &q,
                    &k,
                    &v,
                    total_len,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                )?;
                for (a, gv) in attn.iter_mut().zip(ag.iter()) {
                    *a *= sigmoid_f32(*gv);
                }
                let ao = blk.wo.forward(&attn, total_len)?;
                for t in 0..total_len {
                    for c in 0..d {
                        x[t * d + c] += gate1[c] * ao[t * d + c];
                    }
                }

                let h2 = apply_rms_mod_cpu(&x, &blk.postnorm, total_len, d, scale2, shift2, eps)?;
                let mg = blk.mlp_gate.forward(&h2, total_len)?;
                let mu = blk.mlp_up.forward(&h2, total_len)?;
                let act: Vec<f32> = mg
                    .iter()
                    .zip(mu.iter())
                    .map(|(&gv, &uv)| silu_f32(gv) * uv)
                    .collect();
                let mo = blk.mlp_down.forward(&act, total_len)?;
                for t in 0..total_len {
                    for c in 0..d {
                        x[t * d + c] += gate2[c] * mo[t * d + c];
                    }
                }
            }
            if let Some(st) = cache {
                st.store_residual(&x, &x_in_snap)?;
            }
        }

        // 5. Final RMSNorm + modulation + `last.linear` over image tokens.
        let mod2 = d
            .checked_mul(2)
            .context("krea2 last_modulation size overflow")?;
        ensure!(
            self.weights.last_modulation.len() == mod2,
            "krea2 last_modulation len mismatch ({} != {mod2})",
            self.weights.last_modulation.len()
        );
        let img_final = apply_rms_mod_cpu(
            &x[txt_len * d..],
            &self.weights.last_norm,
            img_len,
            d,
            &self.weights.last_modulation[d..2 * d],
            &self.weights.last_modulation[0..d],
            eps,
        )?;
        self.weights.last_linear.forward(&img_final, img_len)
    }

    /// Execute a multi-step CPU Rectified Flow denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_taylorseer(
        &self,
        initial_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        schedule: RectifiedFlowSchedule,
        taylor_cfg: TaylorSeerConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats, TaylorSeerStats)> {
        let sigmas = schedule.sigmas();
        let total_steps = sigmas.len().saturating_sub(1);
        let (enabled, resolved_taylor, cache_cfg) =
            resolve_taylorseer_cache(taylor_cfg, total_steps);
        let mut cache_state = TeaCacheHostState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_patches.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            if enabled {
                cache_state.set_step_coordinate(Some(-(pair[0] as f64)));
            }
            let vel = self.forward_step_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
                step_idx,
                total_steps,
                enabled.then_some(&mut cache_state),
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
