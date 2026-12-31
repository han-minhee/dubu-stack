use super::*;

/// GPU-resident weights for a single MiniMax H3 ViT VAE decoder block.
pub struct GpuMiniMaxH3VaeBlock {
    pub norm1: GpuBuffer,
    pub to_qkv: GpuLinear,
    pub to_out: GpuLinear,
    pub scale1: GpuBuffer,
    pub norm2: GpuBuffer,
    pub ff_w1: GpuLinear,
    pub ff_w2: GpuLinear,
    pub scale2: GpuBuffer,
}

impl GpuMiniMaxH3VaeBlock {
    pub fn from_host(
        dev: &Device,
        blk: &MiniMaxH3VaeBlockWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            norm1: dev.create_f32(&blk.norm1),
            to_qkv: GpuLinear::from_linear_layer(dev, &blk.to_qkv, weight_fmt)?,
            to_out: GpuLinear::from_linear_layer(dev, &blk.to_out, weight_fmt)?,
            scale1: dev.create_f32(&blk.scale1),
            norm2: dev.create_f32(&blk.norm2),
            ff_w1: GpuLinear::from_linear_layer(dev, &blk.ff_w1, weight_fmt)?,
            ff_w2: GpuLinear::from_linear_layer(dev, &blk.ff_w2, weight_fmt)?,
            scale2: dev.create_f32(&blk.scale2),
        })
    }
}

/// GPU-accelerated MiniMax H3 2D ViT Image VAE decoder (24 ViT blocks + 4 register tokens).
pub struct GpuMiniMaxH3ImageVae {
    pub device: Arc<Device>,
    pub config: MiniMaxH3VaeConfig,
    pub post_quant_conv: GpuLinear,
    pub x_embedder: GpuLinear,
    pub register_tokens: GpuBuffer,
    pub blocks: Vec<GpuMiniMaxH3VaeBlock>,
    pub norm_out: GpuBuffer,
    pub proj_out: GpuLinear,
}

impl GpuMiniMaxH3ImageVae {
    /// Upload host [`MiniMaxH3ImageVaeWeights`] onto `device`.
    pub fn from_host_weights(
        device: Arc<Device>,
        config: MiniMaxH3VaeConfig,
        weights: &MiniMaxH3ImageVaeWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let blocks = weights
            .blocks
            .iter()
            .map(|b| GpuMiniMaxH3VaeBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            post_quant_conv: GpuLinear::from_linear_layer(
                dev,
                &weights.post_quant_conv,
                GpuWeightFormat::F32,
            )?,
            x_embedder: GpuLinear::from_linear_layer(
                dev,
                &weights.x_embedder,
                GpuWeightFormat::F32,
            )?,
            register_tokens: dev.create_f32(&weights.register_tokens),
            blocks,
            norm_out: dev.create_f32(&weights.norm_out),
            proj_out: GpuLinear::from_linear_layer(dev, &weights.proj_out, weight_fmt)?,
            config,
            device,
        })
    }

    /// Load `minimax_h3_image_vae_fp16.safetensors` directly onto GPU.
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: MiniMaxH3VaeConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;
        let post_quant_conv = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "post_quant_conv.weight",
            Some("post_quant_conv.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let x_embedder = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "decoder.x_embedder.weight",
            Some("decoder.x_embedder.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let reg_vec = read_st_f32(&mut file, data_base, &tensors, "decoder.register_tokens")?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            blocks.push(GpuMiniMaxH3VaeBlock {
                norm1: dev.create_f32(&read_st_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.norm1.weight"),
                )?),
                to_qkv: GpuLinear::from_safetensors_tensor(
                    dev,
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_qkv.weight"),
                    Some(&format!("{p}.attn.to_qkv.bias")),
                    None,
                    override_fmt,
                )?,
                to_out: GpuLinear::from_safetensors_tensor(
                    dev,
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_out.weight"),
                    Some(&format!("{p}.attn.to_out.bias")),
                    None,
                    override_fmt,
                )?,
                scale1: dev.create_f32(&read_st_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.scale1"),
                )?),
                norm2: dev.create_f32(&read_st_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.norm2.weight"),
                )?),
                ff_w1: GpuLinear::from_safetensors_tensor(
                    dev,
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.ff.w1.weight"),
                    Some(&format!("{p}.ff.w1.bias")),
                    None,
                    override_fmt,
                )?,
                ff_w2: GpuLinear::from_safetensors_tensor(
                    dev,
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.ff.w2.weight"),
                    Some(&format!("{p}.ff.w2.bias")),
                    None,
                    override_fmt,
                )?,
                scale2: dev.create_f32(&read_st_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.scale2"),
                )?),
            });
        }
        let norm_out = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "decoder.norm_out.weight",
        )?);
        let proj_out = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "decoder.proj_out.weight",
            Some("decoder.proj_out.bias"),
            None,
            override_fmt,
        )?;
        let register_tokens = dev.create_f32(&reg_vec);
        Ok(Self {
            device,
            config,
            post_quant_conv,
            x_embedder,
            register_tokens,
            blocks,
            norm_out,
            proj_out,
        })
    }

    /// Decode `[C, lat_h, lat_w]` latent tensor on GPU into `[lat_h * s, lat_w * s, 3]` RGB in `[0, 1]`.
    pub fn decode_gpu(&self, latent_chw: &[f32], lat_h: usize, lat_w: usize) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let lc = cfg.latent_channels;
        let hw = lat_h * lat_w;
        ensure!(
            latent_chw.len() == lc * hw,
            "latent_chw len ({}) != {lc}*{lat_h}*{lat_w}",
            latent_chw.len()
        );

        let mut hwc = vec![0.0f32; hw * lc];
        for y in 0..lat_h {
            for x in 0..lat_w {
                let p = y * lat_w + x;
                for c in 0..lc {
                    hwc[p * lc + c] = latent_chw[c * hw + p];
                }
            }
        }

        let reg_n = cfg.num_register_tokens;
        let seq_len = reg_n + hw;
        let d = cfg.hidden_size;
        let m = cfg.mlp_hidden;
        let s = cfg.spatial_downsample;
        let patch_dim = 3 * s * s;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let gemm = GpuGemmScratch::new(
            dev,
            seq_len,
            d.max(m).max(lc),
            (3 * d).max(2 * m).max(patch_dim),
        );
        let hwc_gpu = dev.create_f32(&hwc);
        let pq_gpu = dev.empty_f32(hw * lc);
        self.post_quant_conv
            .forward(dev, &hwc_gpu, &pq_gpu, &gemm, hw);

        let emb_gpu = dev.empty_f32(hw * d);
        self.x_embedder.forward(dev, &pq_gpu, &emb_gpu, &gemm, hw);

        let hidden = dev.empty_f32(seq_len * d);
        concat_rows_gpu(dev, &self.register_tokens, &emb_gpu, &hidden, reg_n, hw, d);

        let normed = dev.empty_f32(seq_len * d);
        let qkv = dev.empty_f32(seq_len * 3 * d);
        let q = dev.empty_f32(seq_len * d);
        let k = dev.empty_f32(seq_len * d);
        let v = dev.empty_f32(seq_len * d);
        let attn = dev.empty_f32(seq_len * d);
        let proj = dev.empty_f32(seq_len * d);
        let fc1_out = dev.empty_f32(seq_len * 2 * m);
        let act = dev.empty_f32(seq_len * m);

        for blk in &self.blocks {
            norm::rms_norm(dev, &hidden, &blk.norm1, &normed, seq_len, d, 1e-6);
            blk.to_qkv.forward(dev, &normed, &qkv, &gemm, seq_len);
            split_qkv_gpu(dev, &qkv, &q, &k, &v, seq_len, d);
            bidirectional_attention_gpu(
                dev,
                &q,
                &k,
                &v,
                &attn,
                seq_len,
                seq_len,
                cfg.num_heads,
                cfg.num_heads,
                cfg.head_dim,
                scale,
            );
            blk.to_out.forward(dev, &attn, &proj, &gemm, seq_len);
            norm::residual_gated_add(dev, &hidden, &blk.scale1, &proj, seq_len, d, true);

            norm::rms_norm(dev, &hidden, &blk.norm2, &normed, seq_len, d, 1e-6);
            blk.ff_w1.forward(dev, &normed, &fc1_out, &gemm, seq_len);
            split_gate_up_swiglu_gpu(dev, &fc1_out, &act, seq_len, m);
            blk.ff_w2.forward(dev, &act, &proj, &gemm, seq_len);
            norm::residual_gated_add(dev, &hidden, &blk.scale2, &proj, seq_len, d, true);
        }

        let spatial = hidden.slice_elems(reg_n * d, hw * d);
        norm::rms_norm(dev, &spatial, &self.norm_out, &normed, hw, d, 1e-6);
        let patches_gpu = dev.empty_f32(hw * patch_dim);
        self.proj_out.forward(dev, &normed, &patches_gpu, &gemm, hw);

        let patches = dev
            .read_f32(&patches_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 vae patches: {e}"))?;

        let out_h = lat_h * s;
        let out_w = lat_w * s;
        let mut rgb = vec![0.0f32; out_h * out_w * 3];
        for py in 0..lat_h {
            for px in 0..lat_w {
                let p_idx = py * lat_w + px;
                let src = &patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                for dy in 0..s {
                    for dx in 0..s {
                        let oy = py * s + dy;
                        let ox = px * s + dx;
                        for c in 0..3 {
                            let val = src[(c * s + dy) * s + dx];
                            rgb[(oy * out_w + ox) * 3 + c] = (val * 0.5 + 0.5).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        Ok(rgb)
    }
}
