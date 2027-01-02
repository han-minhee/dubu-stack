use super::cpu::Magi2Model;
use super::gpu_kernels::{
    GpuGroupedLinear, GpuMagi2Attention, GpuMagi2DenseMlp, GpuMagi2Layer, GpuMagi2Mhc, GpuMagi2Mlp,
    GpuMagi2MoeLayer, grid_2d, magi2_attention_with_sinks_kernel, magi2_gate_and_permute_kernel,
    magi2_mhc_post_kernel, magi2_mhc_sinkhorn_mix_kernel, magi2_moe_forward_kernel,
    magi2_permute_rows_kernel, magi2_rms_norm_kernel, magi2_rope_kernel, magi2_split_qkv_kernel,
    norm_cube_dim,
};
use super::*;

/// GPU-accelerated MAGI-2 DiT engine reusing `dubu`'s CubeCL `Device` and `GpuLinear`.
pub struct GpuMagi2Model {
    pub dev: Arc<Device>,
    pub config: Magi2Config,
    pub video_embedder: GpuLinear,
    pub audio_embedder: GpuLinear,
    pub text_embedder: GpuLinear,
    pub final_linear_video: GpuLinear,
    pub final_linear_audio: GpuLinear,
    pub layers: Vec<GpuMagi2Layer>,
}

impl GpuMagi2Model {
    /// Upload a host [`Magi2Model`] onto `dev` using `weight_fmt` for heavy projections.
    pub fn from_host(
        dev: Arc<Device>,
        model: &Magi2Model,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let cfg = &model.config;
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let d = cfg.head_dim;

        let video_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.video_in_channels,
            &model.weights.video_embedder_w,
            Some(&model.weights.video_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let audio_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.audio_in_channels,
            &model.weights.audio_embedder_w,
            Some(&model.weights.audio_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let text_embedder = GpuLinear::from_f32(
            &dev,
            w,
            cfg.text_in_channels,
            &model.weights.text_embedder_w,
            Some(&model.weights.text_embedder_b),
            GpuWeightFormat::F32,
        )?;
        let final_linear_video = GpuLinear::from_f32(
            &dev,
            cfg.video_in_channels,
            w,
            &model.weights.final_linear_video,
            None,
            GpuWeightFormat::F32,
        )?;
        let final_linear_audio = GpuLinear::from_f32(
            &dev,
            cfg.audio_in_channels,
            w,
            &model.weights.final_linear_audio,
            None,
            GpuWeightFormat::F32,
        )?;

        let mut layers = Vec::with_capacity(model.weights.layers.len());
        for l in &model.weights.layers {
            let attn = GpuMagi2Attention {
                pre_norm: dev.create_f32(&l.attention.pre_norm),
                pre_norm_per_mod: l.attention.pre_norm.len() == NUM_MODALITIES * c,
                linear_g: GpuGroupedLinear::from_host(
                    &dev,
                    &l.attention.linear_g,
                    GpuWeightFormat::F32,
                )?,
                linear_qkv: GpuGroupedLinear::from_host(&dev, &l.attention.linear_qkv, weight_fmt)?,
                linear_proj: GpuGroupedLinear::from_host(
                    &dev,
                    &l.attention.linear_proj,
                    weight_fmt,
                )?,
                sinks: dev.create_f32(&l.attention.sinks),
                q_norm: dev.create_f32(&l.attention.q_norm),
                k_norm: dev.create_f32(&l.attention.k_norm),
                qk_norm_per_mod: l.attention.q_norm.len() == NUM_MODALITIES * d,
            };
            let mlp = match &l.mlp {
                Magi2MlpWeights::Dense(dense) => GpuMagi2Mlp::Dense(GpuMagi2DenseMlp {
                    pre_norm: dev.create_f32(&dense.pre_norm),
                    pre_norm_per_mod: dense.pre_norm.len() == NUM_MODALITIES * c,
                    gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &dense.gate_up_proj,
                        weight_fmt,
                    )?,
                    down_proj: GpuGroupedLinear::from_host(&dev, &dense.down_proj, weight_fmt)?,
                }),
                Magi2MlpWeights::Moe(moe) => GpuMagi2Mlp::Moe(GpuMagi2MoeLayer {
                    pre_norm: dev.create_f32(&moe.pre_norm),
                    split_linear: GpuGroupedLinear::from_host(&dev, &moe.split_linear, weight_fmt)?,
                    merge_linear: GpuGroupedLinear::from_host(&dev, &moe.merge_linear, weight_fmt)?,
                    router_weight: dev.create_f32(&moe.router_weight),
                    expert_bias: dev.create_f32(&moe.expert_bias),
                    w_gate_up: dev.create_f32(&moe.w_gate_up),
                    w_down: dev.create_f32(&moe.w_down),
                    shared_gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.shared_gate_up_proj,
                        weight_fmt,
                    )?,
                    shared_down_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.shared_down_proj,
                        weight_fmt,
                    )?,
                    modality_gate_up_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.modality_gate_up_proj,
                        weight_fmt,
                    )?,
                    modality_down_proj: GpuGroupedLinear::from_host(
                        &dev,
                        &moe.modality_down_proj,
                        weight_fmt,
                    )?,
                }),
            };
            let mhc_attn = GpuMagi2Mhc {
                num_stream: l.mhc_attn.num_stream,
                proj: GpuGroupedLinear::from_host(&dev, &l.mhc_attn.proj, GpuWeightFormat::F32)?,
                bias: dev.create_f32(&l.mhc_attn.bias),
            };
            let mhc_mlp = GpuMagi2Mhc {
                num_stream: l.mhc_mlp.num_stream,
                proj: GpuGroupedLinear::from_host(&dev, &l.mhc_mlp.proj, GpuWeightFormat::F32)?,
                bias: dev.create_f32(&l.mhc_mlp.bias),
            };
            layers.push(GpuMagi2Layer {
                attention: attn,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
        }

        Ok(Self {
            dev,
            config: cfg.clone(),
            video_embedder,
            audio_embedder,
            text_embedder,
            final_linear_video,
            final_linear_audio,
            layers,
        })
    }

    pub(super) fn launch_rms_norm(
        &self,
        x: &GpuBuffer,
        weight: Option<&GpuBuffer>,
        row_mod: &GpuBuffer,
        out: &GpuBuffer,
        rows: usize,
        cols: usize,
        per_mod: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let dim = norm_cube_dim(&self.dev, cols);
        let dummy = weight.unwrap_or(x);
        unsafe {
            magi2_rms_norm_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(dim),
                x.as_arg(),
                dummy.as_arg(),
                row_mod.as_arg(),
                out.as_arg(),
                cols as u32,
                MAGI2_NORM_EPS,
                weight.is_some(),
                per_mod,
            );
        }
        self.dev.record_launch();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mhc_pre(
        &self,
        mhc: &GpuMagi2Mhc,
        streams: &GpuBuffer,
        row_mod: &GpuBuffer,
        h_norm: &GpuBuffer,
        h_raw: &GpuBuffer,
        h_post: &GpuBuffer,
        h_res: &GpuBuffer,
        mixed: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) {
        let n = mhc.num_stream;
        let c = self.config.hidden_size;
        self.launch_rms_norm(streams, None, row_mod, h_norm, rows, n * c, false);
        mhc.proj
            .forward(&self.dev, h_norm, h_raw, scratch, rows, sizes);
        let wg = self.dev.cube_dim_1d(c.clamp(32, 256) as u32);
        unsafe {
            magi2_mhc_sinkhorn_mix_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(wg),
                streams.as_arg(),
                h_raw.as_arg(),
                mhc.bias.as_arg(),
                h_post.as_arg(),
                h_res.as_arg(),
                mixed.as_arg(),
                n as u32,
                c as u32,
                SINKHORN_ITERS as u32,
            );
        }
        self.dev.record_launch();
    }

    pub(super) fn launch_mhc_post(
        &self,
        streams: &GpuBuffer,
        branch_out: &GpuBuffer,
        h_post: &GpuBuffer,
        h_res: &GpuBuffer,
        next_streams: &GpuBuffer,
        rows: usize,
        n: usize,
        c: usize,
    ) {
        let total = rows * n * c;
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            magi2_mhc_post_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                streams.as_arg(),
                branch_out.as_arg(),
                h_post.as_arg(),
                h_res.as_arg(),
                next_streams.as_arg(),
                total as u32,
                n as u32,
                c as u32,
            );
        }
        self.dev.record_launch();
    }

    pub(super) fn launch_permute_rows(
        &self,
        src: &GpuBuffer,
        perm: &GpuBuffer,
        dst: &GpuBuffer,
        rows: usize,
        row_dim: usize,
    ) {
        let total = rows * row_dim;
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            magi2_permute_rows_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                src.as_arg(),
                perm.as_arg(),
                dst.as_arg(),
                total as u32,
                row_dim as u32,
            );
        }
        self.dev.record_launch();
    }

    /// Execute one denoising forward step on GPU and return `[seq_len, max(video_ch, audio_ch)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let seq_len = modality.len();
        let w = cfg.wide_dim();
        let c = cfg.hidden_size;
        let n = cfg.mhc_config.num_stream;
        let nh_q = cfg.num_heads_q;
        let nh_kv = cfg.num_heads_kv;
        let hd = cfg.head_dim;
        let q_sz = nh_q * hd;
        let kv_sz = nh_kv * hd;
        let qkv_sz = q_sz + 2 * kv_sz;
        let out_c = cfg.out_channels();
        let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();

        ensure!(latents.len() == seq_len * out_c, "latents len mismatch");
        ensure!(
            text.len() == text_rows * cfg.text_in_channels,
            "text len mismatch"
        );
        ensure!(
            time_channel_dim <= w && time_features.len() == seq_len * time_channel_dim,
            "time_features len mismatch"
        );

        let ctx = ForwardContext::new(modality, valid)?;
        let rope_host = compute_fourier_rope(coords, seq_len, hd, cfg.use_multimodal_rope)?;
        let rope_dim = cfg.rope_dim();

        // PreAdapter on host->GPU buffer (single upload; negligible compared to 40 layers)
        let mut hidden_seq = vec![0.0f32; seq_len * w];
        let scratch = GpuGemmScratch::new(
            &self.dev,
            seq_len,
            w.max(cfg.intermediate_size)
                .max(q_sz)
                .max(cfg.moe_mid_dim()),
            w.max(qkv_sz).max(2 * cfg.intermediate_size),
        );
        // Group tokens by modality and execute 3 batched GEMMs (video, audio, text) instead of
        // per-token synchronous GPU roundtrips.
        let mut vid_pos = Vec::new();
        let mut aud_pos = Vec::new();
        let mut txt_pos = Vec::new();
        for (r, &m) in modality.iter().enumerate() {
            match m {
                MODALITY_VIDEO => vid_pos.push(r),
                MODALITY_AUDIO => aud_pos.push(r),
                MODALITY_TEXT => txt_pos.push(r),
                other => bail!("invalid modality {other}"),
            }
        }
        if !vid_pos.is_empty() {
            let n_v = vid_pos.len();
            let vc = cfg.video_in_channels;
            let mut x_v = Vec::with_capacity(n_v * vc);
            for &r in &vid_pos {
                x_v.extend_from_slice(&latents[r * out_c..r * out_c + vc]);
            }
            let x_buf = self.dev.create_f32(&x_v);
            let o_buf = self.dev.empty_f32(n_v * w);
            self.video_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_v);
            let y_v = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 video_embedder: {e}"))?;
            for (i, &r) in vid_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_v[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }
        if !aud_pos.is_empty() {
            let n_a = aud_pos.len();
            let ac = cfg.audio_in_channels;
            let mut x_a = Vec::with_capacity(n_a * ac);
            for &r in &aud_pos {
                x_a.extend_from_slice(&latents[r * out_c..r * out_c + ac]);
            }
            let x_buf = self.dev.create_f32(&x_a);
            let o_buf = self.dev.empty_f32(n_a * w);
            self.audio_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_a);
            let y_a = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 audio_embedder: {e}"))?;
            for (i, &r) in aud_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_a[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }
        if !txt_pos.is_empty() {
            let n_t = txt_pos.len();
            let tc = cfg.text_in_channels;
            let x_buf = self.dev.create_f32(&text[..n_t * tc]);
            let o_buf = self.dev.empty_f32(n_t * w);
            self.text_embedder
                .forward(&self.dev, &x_buf, &o_buf, &scratch, n_t);
            let y_t = self
                .dev
                .read_f32(&o_buf)
                .map_err(|e| anyhow::anyhow!("read_f32 text_embedder: {e}"))?;
            for (i, &r) in txt_pos.iter().enumerate() {
                hidden_seq[r * w..(r + 1) * w].copy_from_slice(&y_t[i * w..(i + 1) * w]);
                hidden_seq[r * w..r * w + time_channel_dim].copy_from_slice(
                    &time_features[r * time_channel_dim..(r + 1) * time_channel_dim],
                );
            }
        }

        let mut hidden_mod = vec![0.0f32; seq_len * w];
        let mut row_mod_host = vec![0u32; seq_len];
        let mut row_mod_q_host = Vec::with_capacity(seq_len * nh_q);
        let mut row_mod_kv_host = Vec::with_capacity(seq_len * nh_kv);
        for (sp, &op) in ctx.perm.iter().enumerate() {
            hidden_mod[sp * w..(sp + 1) * w].copy_from_slice(&hidden_seq[op * w..(op + 1) * w]);
            let m = modality[op];
            row_mod_host[sp] = m;
            row_mod_q_host.extend(std::iter::repeat_n(m, nh_q));
            row_mod_kv_host.extend(std::iter::repeat_n(m, nh_kv));
        }

        let mut streams = self.dev.create_f32(&hidden_mod);
        let mut next_streams = self.dev.empty_f32(seq_len * w);
        let perm_buf = self
            .dev
            .create_u32(&ctx.perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let inv_perm_buf = self
            .dev
            .create_u32(&ctx.inv_perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
        let rope_buf = self.dev.create_f32(&rope_host);
        let row_mod_buf = self.dev.create_u32(&row_mod_host);
        let row_mod_q_buf = self.dev.create_u32(&row_mod_q_host);
        let row_mod_kv_buf = self.dev.create_u32(&row_mod_kv_host);

        let h_dim = 2 * n + n * n;
        let h_norm = self.dev.empty_f32(seq_len * w);
        let h_raw = self.dev.empty_f32(seq_len * h_dim);
        let h_post = self.dev.empty_f32(seq_len * n);
        let h_res = self.dev.empty_f32(seq_len * n * n);
        let mixed = self.dev.empty_f32(seq_len * c);
        let xn = self.dev.empty_f32(seq_len * c);
        let g_buf = self.dev.empty_f32(seq_len * nh_q);
        let qkv_buf = self.dev.empty_f32(seq_len * qkv_sz);
        let q_mod = self.dev.empty_f32(seq_len * q_sz);
        let k_mod = self.dev.empty_f32(seq_len * kv_sz);
        let v_mod = self.dev.empty_f32(seq_len * kv_sz);
        let q_n = self.dev.empty_f32(seq_len * q_sz);
        let k_n = self.dev.empty_f32(seq_len * kv_sz);
        let q_seq = self.dev.empty_f32(seq_len * q_sz);
        let k_seq = self.dev.empty_f32(seq_len * kv_sz);
        let v_seq = self.dev.empty_f32(seq_len * kv_sz);
        let attn_seq = self.dev.empty_f32(seq_len * q_sz);
        let gated_mod = self.dev.empty_f32(seq_len * q_sz);
        let branch_out = self.dev.empty_f32(seq_len * c);
        // Hoist Dense / MoE MLP scratch buffers once outside the layer loop.
        let has_dense_mlp = self
            .layers
            .iter()
            .any(|l| matches!(l.mlp, GpuMagi2Mlp::Dense(_)));
        let has_moe_mlp = self
            .layers
            .iter()
            .any(|l| matches!(l.mlp, GpuMagi2Mlp::Moe(_)));
        let mc = &cfg.moe_config;
        let max_mlp_d = if has_dense_mlp {
            cfg.intermediate_size
        } else {
            0
        }
        .max(if has_moe_mlp {
            mc.shared_expert_intermediate_size
                .max(mc.modality_specific_expert_intermediate_size)
        } else {
            0
        });
        let mlp_gu_buf = (max_mlp_d > 0).then(|| self.dev.empty_f32(seq_len * 2 * max_mlp_d));
        let mlp_act_buf = (max_mlp_d > 0).then(|| self.dev.empty_f32(seq_len * max_mlp_d));
        let moe_mid_dim = cfg.moe_mid_dim();
        let moe_split_buf =
            (has_moe_mlp && moe_mid_dim > 0).then(|| self.dev.empty_f32(seq_len * moe_mid_dim));
        let moe_mid_buf =
            (has_moe_mlp && moe_mid_dim > 0).then(|| self.dev.empty_f32(seq_len * moe_mid_dim));
        let moe_exp_out_buf = has_moe_mlp.then(|| self.dev.empty_f32(seq_len * c));

        let wg = self.dev.cube_dim_1d(256);
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in &self.layers {
            // 1. Attention
            self.launch_mhc_pre(
                &layer.mhc_attn,
                &streams,
                &row_mod_buf,
                &h_norm,
                &h_raw,
                &h_post,
                &h_res,
                &mixed,
                &scratch,
                seq_len,
                &ctx.sizes,
            );
            self.launch_rms_norm(
                &mixed,
                Some(&layer.attention.pre_norm),
                &row_mod_buf,
                &xn,
                seq_len,
                c,
                layer.attention.pre_norm_per_mod,
            );
            layer
                .attention
                .linear_g
                .forward(&self.dev, &xn, &g_buf, &scratch, seq_len, &ctx.sizes);
            layer
                .attention
                .linear_qkv
                .forward(&self.dev, &xn, &qkv_buf, &scratch, seq_len, &ctx.sizes);

            let (sx, sy) = grid_2d(seq_len * qkv_sz, wg);
            unsafe {
                magi2_split_qkv_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(sx, sy, 1),
                    CubeDim::new_1d(wg),
                    qkv_buf.as_arg(),
                    q_mod.as_arg(),
                    k_mod.as_arg(),
                    v_mod.as_arg(),
                    seq_len as u32,
                    q_sz as u32,
                    kv_sz as u32,
                );
            }
            self.dev.record_launch();

            self.launch_rms_norm(
                &q_mod,
                Some(&layer.attention.q_norm),
                &row_mod_q_buf,
                &q_n,
                seq_len * nh_q,
                hd,
                layer.attention.qk_norm_per_mod,
            );
            self.launch_rms_norm(
                &k_mod,
                Some(&layer.attention.k_norm),
                &row_mod_kv_buf,
                &k_n,
                seq_len * nh_kv,
                hd,
                layer.attention.qk_norm_per_mod,
            );

            self.launch_permute_rows(&q_n, &inv_perm_buf, &q_seq, seq_len, q_sz);
            self.launch_permute_rows(&k_n, &inv_perm_buf, &k_seq, seq_len, kv_sz);
            self.launch_permute_rows(&v_mod, &inv_perm_buf, &v_seq, seq_len, kv_sz);

            let half_rope = rope_dim / 2;
            let (rqx, rqy) = grid_2d(seq_len * half_rope, wg);
            unsafe {
                magi2_rope_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rqx, rqy, 1),
                    CubeDim::new_1d(wg),
                    q_seq.as_arg(),
                    rope_buf.as_arg(),
                    (seq_len * half_rope) as u32,
                    nh_q as u32,
                    hd as u32,
                    rope_dim as u32,
                );
            }
            self.dev.record_launch();

            let (rkx, rky) = grid_2d(seq_len * half_rope, wg);
            unsafe {
                magi2_rope_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rkx, rky, 1),
                    CubeDim::new_1d(wg),
                    k_seq.as_arg(),
                    rope_buf.as_arg(),
                    (seq_len * half_rope) as u32,
                    nh_kv as u32,
                    hd as u32,
                    rope_dim as u32,
                );
            }
            self.dev.record_launch();

            let adim = (hd as u32)
                .max(self.dev.profile.plane_dim.min(32))
                .min(self.dev.max_units_per_cube);
            unsafe {
                magi2_attention_with_sinks_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(seq_len as u32, nh_q as u32, 1),
                    CubeDim::new_1d(adim),
                    q_seq.as_arg(),
                    k_seq.as_arg(),
                    v_seq.as_arg(),
                    layer.attention.sinks.as_arg(),
                    attn_seq.as_arg(),
                    seq_len as u32,
                    valid as u32,
                    nh_q as u32,
                    nh_kv as u32,
                    hd as u32,
                    scale,
                );
            }
            self.dev.record_launch();

            let (gx, gy) = grid_2d(seq_len * q_sz, wg);
            unsafe {
                magi2_gate_and_permute_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(wg),
                    attn_seq.as_arg(),
                    g_buf.as_arg(),
                    perm_buf.as_arg(),
                    gated_mod.as_arg(),
                    (seq_len * q_sz) as u32,
                    nh_q as u32,
                    hd as u32,
                );
            }
            self.dev.record_launch();

            layer.attention.linear_proj.forward(
                &self.dev,
                &gated_mod,
                &branch_out,
                &scratch,
                seq_len,
                &ctx.sizes,
            );
            self.launch_mhc_post(
                &streams,
                &branch_out,
                &h_post,
                &h_res,
                &next_streams,
                seq_len,
                n,
                c,
            );
            std::mem::swap(&mut streams, &mut next_streams);

            // 2. MLP / MoE
            self.launch_mhc_pre(
                &layer.mhc_mlp,
                &streams,
                &row_mod_buf,
                &h_norm,
                &h_raw,
                &h_post,
                &h_res,
                &mixed,
                &scratch,
                seq_len,
                &ctx.sizes,
            );

            match &layer.mlp {
                GpuMagi2Mlp::Dense(dense) => {
                    self.launch_rms_norm(
                        &mixed,
                        Some(&dense.pre_norm),
                        &row_mod_buf,
                        &xn,
                        seq_len,
                        c,
                        dense.pre_norm_per_mod,
                    );
                    let gu = mlp_gu_buf.as_ref().expect("hoisted mlp_gu_buf");
                    let act = mlp_act_buf.as_ref().expect("hoisted mlp_act_buf");
                    dense
                        .gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, cfg.intermediate_size);
                    dense.down_proj.forward(
                        &self.dev,
                        act,
                        &branch_out,
                        &scratch,
                        seq_len,
                        &ctx.sizes,
                    );
                }
                GpuMagi2Mlp::Moe(moe) => {
                    let mc = &cfg.moe_config;
                    let mid = cfg.moe_mid_dim();
                    ensure!(
                        mc.top_k <= 16 && mc.expert_intermediate_size <= 64,
                        "GPU fused MoE kernel currently supports top_k <= 16 and expert_intermediate_size <= 64 (got top_k={}, d_exp={}); use grouped-GEMM dispatch for 482B shards",
                        mc.top_k,
                        mc.expert_intermediate_size
                    );
                    self.launch_rms_norm(
                        &mixed,
                        Some(&moe.pre_norm),
                        &row_mod_buf,
                        &xn,
                        seq_len,
                        c,
                        true,
                    );
                    let split = moe_split_buf.as_ref().expect("hoisted moe_split_buf");
                    let moe_mid = moe_mid_buf.as_ref().expect("hoisted moe_mid_buf");
                    moe.split_linear
                        .forward(&self.dev, &xn, split, &scratch, seq_len, &ctx.sizes);

                    let moe_dim = self
                        .dev
                        .profile
                        .plane_dim
                        .min(32)
                        .min(self.dev.max_units_per_cube)
                        .max(1);
                    unsafe {
                        magi2_moe_forward_kernel::launch_unchecked(
                            &self.dev.client,
                            CubeCount::Static(seq_len as u32, mc.num_heads as u32, 1),
                            CubeDim::new_1d(moe_dim),
                            split.as_arg(),
                            moe.router_weight.as_arg(),
                            moe.expert_bias.as_arg(),
                            moe.w_gate_up.as_arg(),
                            moe.w_down.as_arg(),
                            moe_mid.as_arg(),
                            seq_len as u32,
                            mc.num_heads as u32,
                            mc.num_experts as u32,
                            mc.top_k as u32,
                            (mid / mc.num_heads) as u32,
                            mc.expert_intermediate_size as u32,
                            mc.route_scale,
                        );
                    }
                    self.dev.record_launch();

                    moe.merge_linear.forward(
                        &self.dev,
                        moe_mid,
                        &branch_out,
                        &scratch,
                        seq_len,
                        &ctx.sizes,
                    );

                    let sh_d = mc.shared_expert_intermediate_size;
                    let gu = mlp_gu_buf.as_ref().expect("hoisted mlp_gu_buf");
                    let act = mlp_act_buf.as_ref().expect("hoisted mlp_act_buf");
                    let exp_out = moe_exp_out_buf.as_ref().expect("hoisted moe_exp_out_buf");
                    moe.shared_gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, sh_d);
                    moe.shared_down_proj
                        .forward(&self.dev, act, exp_out, &scratch, seq_len, &ctx.sizes);
                    add_inplace_gpu(&self.dev, &branch_out, exp_out, seq_len * c);

                    let sp_d = mc.modality_specific_expert_intermediate_size;
                    moe.modality_gate_up_proj
                        .forward(&self.dev, &xn, gu, &scratch, seq_len, &ctx.sizes);
                    magi2_swiglu7_gpu(&self.dev, gu, act, seq_len, sp_d);
                    moe.modality_down_proj
                        .forward(&self.dev, act, exp_out, &scratch, seq_len, &ctx.sizes);
                    add_inplace_gpu(&self.dev, &branch_out, exp_out, seq_len * c);
                }
            }

            self.launch_mhc_post(
                &streams,
                &branch_out,
                &h_post,
                &h_res,
                &next_streams,
                seq_len,
                n,
                c,
            );
            std::mem::swap(&mut streams, &mut next_streams);
        }

        // Unpermute + unscaled RMSNorm + PostAdapter
        let final_seq = self.dev.empty_f32(seq_len * w);
        self.launch_permute_rows(&streams, &inv_perm_buf, &final_seq, seq_len, w);
        let normed_out = self.dev.empty_f32(seq_len * w);
        self.launch_rms_norm(
            &final_seq,
            None,
            &row_mod_buf,
            &normed_out,
            seq_len,
            w,
            false,
        );

        let normed_host = self
            .dev
            .read_f32(&normed_out)
            .map_err(|e| anyhow::anyhow!("read_f32 post_norm: {e}"))?;
        let mut out = vec![0.0f32; seq_len * out_c];
        if !vid_pos.is_empty() {
            let n_v = vid_pos.len();
            let vc = cfg.video_in_channels;
            let mut x_v = Vec::with_capacity(n_v * w);
            for &r in &vid_pos {
                x_v.extend_from_slice(&normed_host[r * w..(r + 1) * w]);
            }
            let xb = self.dev.create_f32(&x_v);
            let ob = self.dev.empty_f32(n_v * vc);
            self.final_linear_video
                .forward(&self.dev, &xb, &ob, &scratch, n_v);
            let y_v = self
                .dev
                .read_f32(&ob)
                .map_err(|e| anyhow::anyhow!("read_f32 final_video: {e}"))?;
            for (i, &r) in vid_pos.iter().enumerate() {
                out[r * out_c..r * out_c + vc].copy_from_slice(&y_v[i * vc..(i + 1) * vc]);
            }
        }
        if !aud_pos.is_empty() {
            let n_a = aud_pos.len();
            let ac = cfg.audio_in_channels;
            let mut x_a = Vec::with_capacity(n_a * w);
            for &r in &aud_pos {
                x_a.extend_from_slice(&normed_host[r * w..(r + 1) * w]);
            }
            let xb = self.dev.create_f32(&x_a);
            let ob = self.dev.empty_f32(n_a * ac);
            self.final_linear_audio
                .forward(&self.dev, &xb, &ob, &scratch, n_a);
            let y_a = self
                .dev
                .read_f32(&ob)
                .map_err(|e| anyhow::anyhow!("read_f32 final_audio: {e}"))?;
            for (i, &r) in aud_pos.iter().enumerate() {
                out[r * out_c..r * out_c + ac].copy_from_slice(&y_a[i * ac..(i + 1) * ac]);
            }
        }
        Ok(out)
    }

    /// Execute one denoising step with `TeaCacheHostState` residual-delta step reuse.
    /// Returns `(output, reused_cached_step)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_teacache(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
        step_idx: usize,
        total_steps: usize,
        cache: &mut crate::models::diffusion::teacache::TeaCacheHostState,
    ) -> Result<(Vec<f32>, bool)> {
        let decision = cache.decide(step_idx, total_steps, time_features);
        if decision == crate::models::diffusion::teacache::TeaCacheDecision::ReuseCached {
            let mut reused = latents.to_vec();
            cache.apply_residual(&mut reused)?;
            return Ok((reused, true));
        }
        let out = self.forward(
            latents,
            text,
            coords,
            modality,
            time_features,
            time_channel_dim,
            valid,
        )?;
        cache.store_residual(&out, latents)?;
        Ok((out, false))
    }

    /// Execute one denoising step with TaylorSeer finite-difference forecast gating.
    /// Automatically disables forecasting on distilled `<= 4`-step trajectories.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_taylorseer(
        &self,
        latents: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u32],
        time_features: &[f32],
        time_channel_dim: usize,
        valid: usize,
        step_idx: usize,
        total_steps: usize,
        sigma: f32,
        cache: &mut crate::models::diffusion::teacache::TeaCacheHostState,
    ) -> Result<(Vec<f32>, bool)> {
        if total_steps <= 4 {
            let out = self.forward(
                latents,
                text,
                coords,
                modality,
                time_features,
                time_channel_dim,
                valid,
            )?;
            return Ok((out, false));
        }
        cache.set_step_coordinate(Some(-(sigma as f64)));
        self.forward_with_teacache(
            latents,
            text,
            coords,
            modality,
            time_features,
            time_channel_dim,
            valid,
            step_idx,
            total_steps,
            cache,
        )
    }
}
