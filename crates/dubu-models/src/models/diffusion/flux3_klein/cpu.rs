use super::*;

pub(super) fn silu_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

pub(super) fn layer_norm_adaln_cpu(
    x: &[f32],
    seq_len: usize,
    dim: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean = src.iter().sum::<f32>() / (dim as f32);
        let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            dst[c] = ((src[c] - mean) * inv_std) * (1.0 + scale[c]) + shift[c];
        }
    }
    out
}

pub(super) fn gated_add_cpu(x: &mut [f32], y: &[f32], seq_len: usize, dim: usize, gate: &[f32]) {
    for t in 0..seq_len {
        for c in 0..dim {
            x[t * dim + c] += gate[c] * y[t * dim + c];
        }
    }
}

/// Host-executable reference `flux-3-image-klein` DiT model.
#[derive(Debug, Clone)]
pub struct Flux3KleinDitModel {
    pub config: Flux3KleinConfig,
    pub weights: Flux3KleinWeights,
}

impl Flux3KleinDitModel {
    pub fn new(config: Flux3KleinConfig, weights: Flux3KleinWeights) -> Self {
        Self { config, weights }
    }

    /// Execute one flow-matching / flow-map denoising step on CPU.
    ///
    /// - `img_tokens`: `[grid_h * grid_w, in_channels]`
    /// - `txt_tokens`: `[txt_len, context_dim]`
    /// - `timestep`: current diffusion timestep `t`
    /// - `ref_timestep`: reference target timestep `r` (used when `config.flow_map == true`)
    pub fn forward_step(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
    ) -> Result<Vec<f32>> {
        self.forward_step_cached(
            img_tokens,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            ref_timestep,
            0,
            1,
            None,
        )
    }

    /// Execute one flow-matching / flow-map denoising step on CPU with optional TeaCache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_cached(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheHostState>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("flux3 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("flux3 sequence length overflow")?;
        let d = cfg.hidden_size;
        let eps = cfg.norm_eps;
        let expected_img = img_len
            .checked_mul(cfg.in_channels)
            .context("flux3 img_tokens size overflow")?;
        let expected_txt = txt_len
            .checked_mul(cfg.context_dim)
            .context("flux3 txt_tokens size overflow")?;
        let total_elems = total_len
            .checked_mul(d)
            .context("flux3 hidden size overflow")?;

        ensure!(img_tokens.len() == expected_img, "img_tokens len mismatch");
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");
        ensure!(
            self.weights.dual_image_blocks.len() == self.weights.dual_txt_blocks.len()
                && self.weights.dual_image_blocks.len() == cfg.dual_depth,
            "flux3 dual block count mismatch"
        );

        // 1. Timestep (+ flow-map reference timestep) embedding.
        let t_sin = sinusoidal_timestep_embedding(timestep, cfg.time_embed_dim, 10000.0);
        let t_h = silu_vec(&self.weights.time_in_1.forward(&t_sin, 1)?);
        let mut t_emb = self.weights.time_in_2.forward(&t_h, 1)?;
        if cfg.flow_map {
            let (Some(r1), Some(r2)) = (&self.weights.ref_time_in_1, &self.weights.ref_time_in_2)
            else {
                anyhow::bail!("flux3 flow_map enabled but ref_time_in weights are incomplete");
            };
            let rt = ref_timestep.unwrap_or(timestep);
            let r_sin = sinusoidal_timestep_embedding(rt, cfg.time_embed_dim, 10000.0);
            let r_h = silu_vec(&r1.forward(&r_sin, 1)?);
            let r_emb = r2.forward(&r_h, 1)?;
            for (a, b) in t_emb.iter_mut().zip(r_emb.iter()) {
                *a += *b;
            }
        }
        let t_silu = silu_vec(&t_emb);

        let early_img_mod = self.weights.early_mod_image.forward(&t_silu, 1)?;
        let early_txt_mod = self.weights.early_mod_txt.forward(&t_silu, 1)?;
        let single_img_mod = self.weights.single_mod_image.forward(&t_silu, 1)?;
        let single_txt_mod = self.weights.single_mod_txt.forward(&t_silu, 1)?;
        let mod3 = d.checked_mul(3).context("flux3 modulation size overflow")?;
        ensure!(
            early_img_mod.len() == mod3 && early_txt_mod.len() == mod3,
            "flux3 early modulation size mismatch"
        );

        // 2. Project input streams + build joint 2D rotary tables.
        let mut img = self.weights.emb_in_image.forward(img_tokens, img_len)?;
        let mut txt = self.weights.txt_in.forward(txt_tokens, txt_len)?;

        let decision = if let Some(st) = cache.as_deref_mut() {
            st.decide(step_idx, total_steps, &early_img_mod)
        } else {
            TeaCacheDecision::Compute
        };

        let mut joint = Vec::with_capacity(total_elems);
        if decision == TeaCacheDecision::ReuseCached {
            joint.extend_from_slice(&txt);
            joint.extend_from_slice(&img);
            if let Some(st) = cache.as_deref() {
                st.apply_residual(&mut joint)?;
            }
        } else {
            let mut joint_in_snap = Vec::new();
            if cache.is_some() {
                joint_in_snap.reserve(total_elems);
                joint_in_snap.extend_from_slice(&txt);
                joint_in_snap.extend_from_slice(&img);
            }
            let (cos_tab, sin_tab) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
            let half = cfg.head_dim / 2;
            let txt_cos = &cos_tab[..txt_len * half];
            let txt_sin = &sin_tab[..txt_len * half];
            let img_cos = &cos_tab[txt_len * half..];
            let img_sin = &sin_tab[txt_len * half..];

            // 3. Dual-stream blocks (`content_mode_blocks.image` + `txt_mode_blocks`).
            for (iblk, tblk) in self
                .weights
                .dual_image_blocks
                .iter()
                .zip(self.weights.dual_txt_blocks.iter())
            {
                let img_n = layer_norm_adaln_cpu(
                    &img,
                    img_len,
                    d,
                    &early_img_mod[d..2 * d],
                    &early_img_mod[0..d],
                    eps,
                );
                let txt_n = layer_norm_adaln_cpu(
                    &txt,
                    txt_len,
                    d,
                    &early_txt_mod[d..2 * d],
                    &early_txt_mod[0..d],
                    eps,
                );

                let mut iq = rms_norm(
                    &iblk.q_proj.forward(&img_n, img_len)?,
                    &iblk.query_norm,
                    eps,
                )?;
                let mut ik = rms_norm(&iblk.k_proj.forward(&img_n, img_len)?, &iblk.key_norm, eps)?;
                let iv = iblk.v_proj.forward(&img_n, img_len)?;
                apply_rotary_tables_cpu(
                    &mut iq,
                    img_cos,
                    img_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut ik,
                    img_cos,
                    img_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let mut tq = rms_norm(
                    &tblk.q_proj.forward(&txt_n, txt_len)?,
                    &tblk.query_norm,
                    eps,
                )?;
                let mut tk = rms_norm(&tblk.k_proj.forward(&txt_n, txt_len)?, &tblk.key_norm, eps)?;
                let tv = tblk.v_proj.forward(&txt_n, txt_len)?;
                apply_rotary_tables_cpu(
                    &mut tq,
                    txt_cos,
                    txt_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut tk,
                    txt_cos,
                    txt_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let mut jq = Vec::with_capacity(total_len * d);
                jq.extend_from_slice(&tq);
                jq.extend_from_slice(&iq);
                let mut jk = Vec::with_capacity(total_len * d);
                jk.extend_from_slice(&tk);
                jk.extend_from_slice(&ik);
                let mut jv = Vec::with_capacity(total_len * d);
                jv.extend_from_slice(&tv);
                jv.extend_from_slice(&iv);

                let j_attn =
                    single_stream_attention(&jq, &jk, &jv, total_len, cfg.num_heads, cfg.head_dim)?;
                let txt_attn = tblk.attn_out.forward(&j_attn[..txt_len * d], txt_len)?;
                let img_attn = iblk.attn_out.forward(&j_attn[txt_len * d..], img_len)?;

                gated_add_cpu(
                    &mut txt,
                    &txt_attn,
                    txt_len,
                    d,
                    &early_txt_mod[2 * d..3 * d],
                );
                gated_add_cpu(
                    &mut img,
                    &img_attn,
                    img_len,
                    d,
                    &early_img_mod[2 * d..3 * d],
                );

                let txt_m = layer_norm_adaln_cpu(
                    &txt,
                    txt_len,
                    d,
                    &early_txt_mod[d..2 * d],
                    &early_txt_mod[0..d],
                    eps,
                );
                let img_m = layer_norm_adaln_cpu(
                    &img,
                    img_len,
                    d,
                    &early_img_mod[d..2 * d],
                    &early_img_mod[0..d],
                    eps,
                );
                let txt_mlp = swiglu_mlp(&txt_m, txt_len, &tblk.mlp_in, &tblk.mlp_out)?;
                let img_mlp = swiglu_mlp(&img_m, img_len, &iblk.mlp_in, &iblk.mlp_out)?;
                gated_add_cpu(&mut txt, &txt_mlp, txt_len, d, &early_txt_mod[2 * d..3 * d]);
                gated_add_cpu(&mut img, &img_mlp, img_len, d, &early_img_mod[2 * d..3 * d]);
            }

            // 4. Single-stream blocks (`single_blocks.0..single_depth`) over `[txt, img]`.
            joint.extend_from_slice(&txt);
            joint.extend_from_slice(&img);

            for sblk in &self.weights.single_blocks {
                let mut x_mod = vec![0.0f32; total_len * d];
                let tn = layer_norm_adaln_cpu(
                    &joint[..txt_len * d],
                    txt_len,
                    d,
                    &single_txt_mod[d..2 * d],
                    &single_txt_mod[0..d],
                    eps,
                );
                let in_ = layer_norm_adaln_cpu(
                    &joint[txt_len * d..],
                    img_len,
                    d,
                    &single_img_mod[d..2 * d],
                    &single_img_mod[0..d],
                    eps,
                );
                x_mod[..txt_len * d].copy_from_slice(&tn);
                x_mod[txt_len * d..].copy_from_slice(&in_);

                let mut q = rms_norm(
                    &sblk.q_proj.forward(&x_mod, total_len)?,
                    &sblk.query_norm,
                    eps,
                )?;
                let mut k = rms_norm(
                    &sblk.k_proj.forward(&x_mod, total_len)?,
                    &sblk.key_norm,
                    eps,
                )?;
                let v = sblk.v_proj.forward(&x_mod, total_len)?;
                apply_rotary_tables_cpu(
                    &mut q,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;
                apply_rotary_tables_cpu(
                    &mut k,
                    &cos_tab,
                    &sin_tab,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                )?;

                let attn =
                    single_stream_attention(&q, &k, &v, total_len, cfg.num_heads, cfg.head_dim)?;
                let attn_out = sblk.attn_out.forward(&attn, total_len)?;
                let mlp_out = swiglu_mlp(&x_mod, total_len, &sblk.mlp_in, &sblk.mlp_out)?;

                for t in 0..total_len {
                    let gate = if t < txt_len {
                        &single_txt_mod[2 * d..3 * d]
                    } else {
                        &single_img_mod[2 * d..3 * d]
                    };
                    for c in 0..d {
                        joint[t * d + c] += gate[c] * (attn_out[t * d + c] + mlp_out[t * d + c]);
                    }
                }
            }
            if let Some(st) = cache {
                st.store_residual(&joint, &joint_in_snap)?;
            }
        }

        // 5. Final AdaLN modulation + output projection on image tokens.
        let final_m = self.weights.final_mod.forward(&t_silu, 1)?;
        let img_final = layer_norm_adaln_cpu(
            &joint[txt_len * d..],
            img_len,
            d,
            &final_m[d..2 * d],
            &final_m[0..d],
            eps,
        );
        self.weights.final_linear.forward(&img_final, img_len)
    }

    /// Execute a multi-step CPU Rectified Flow denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_taylorseer(
        &self,
        initial_img_tokens: &[f32],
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
        let mut sample = initial_img_tokens.to_vec();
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
                Some(pair[1]),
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
