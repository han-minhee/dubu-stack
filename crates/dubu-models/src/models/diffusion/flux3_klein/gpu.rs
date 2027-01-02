use super::*;

// ============================================================================
// GPU-Accelerated `flux-3-image-klein` DiT Engine
// ============================================================================

/// GPU-resident Flux-3 stream block (dual or single stream).
pub struct GpuFlux3StreamBlock {
    pub q_proj: GpuLinear,
    pub k_proj: GpuLinear,
    pub v_proj: GpuLinear,
    pub attn_out: GpuLinear,
    pub mlp_in: GpuLinear,
    pub mlp_out: GpuLinear,
    pub query_norm: GpuBuffer,
    pub key_norm: GpuBuffer,
}

impl GpuFlux3StreamBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Flux3StreamBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_linear_layer(dev, &blk.q_proj, fmt)?,
            k_proj: GpuLinear::from_linear_layer(dev, &blk.k_proj, fmt)?,
            v_proj: GpuLinear::from_linear_layer(dev, &blk.v_proj, fmt)?,
            attn_out: GpuLinear::from_linear_layer(dev, &blk.attn_out, fmt)?,
            mlp_in: GpuLinear::from_linear_layer(dev, &blk.mlp_in, fmt)?,
            mlp_out: GpuLinear::from_linear_layer(dev, &blk.mlp_out, fmt)?,
            query_norm: dev.create_f32(&blk.query_norm),
            key_norm: dev.create_f32(&blk.key_norm),
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.q_proj.weight"),
                None,
                override_fmt,
            )?,
            k_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.k_proj.weight"),
                None,
                override_fmt,
            )?,
            v_proj: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.v_proj.weight"),
                None,
                override_fmt,
            )?,
            attn_out: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.attn_out.weight"),
                None,
                override_fmt,
            )?,
            mlp_in: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.mlp_in.weight"),
                None,
                override_fmt,
            )?,
            mlp_out: GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.mlp_out.weight"),
                None,
                override_fmt,
            )?,
            query_norm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.norm.query_norm.scale"),
            )?),
            key_norm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.norm.key_norm.scale"),
            )?),
        })
    }

    fn from_safetensors(
        dev: &Device,
        file: &mut File,
        data_base: u64,
        tensors: &BTreeMap<String, StTensorMeta>,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.q_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            k_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.k_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            v_proj: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.v_proj.weight"),
                None,
                None,
                override_fmt,
            )?,
            attn_out: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn_out.weight"),
                None,
                None,
                override_fmt,
            )?,
            mlp_in: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.mlp_in.weight"),
                None,
                None,
                override_fmt,
            )?,
            mlp_out: GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.mlp_out.weight"),
                None,
                None,
                override_fmt,
            )?,
            query_norm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.norm.query_norm.scale"),
            )?),
            key_norm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.norm.key_norm.scale"),
            )?),
        })
    }
    /// GPU VRAM bytes occupied by this block's weights and QK norms.
    pub fn vram_bytes(&self) -> u64 {
        self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.attn_out.vram_bytes()
            + self.mlp_in.vram_bytes()
            + self.mlp_out.vram_bytes()
            + ((self.query_norm.len + self.key_norm.len) as u64) * 4
    }
}

/// GPU-accelerated `flux-3-image-klein` DiT engine.
pub struct GpuFlux3KleinDitModel {
    pub device: Arc<Device>,
    pub config: Flux3KleinConfig,
    pub time_in_1: GpuLinear,
    pub time_in_2: GpuLinear,
    pub ref_time_in_1: Option<GpuLinear>,
    pub ref_time_in_2: Option<GpuLinear>,
    pub emb_in_image: GpuLinear,
    pub txt_in: GpuLinear,
    pub early_mod_image: GpuLinear,
    pub early_mod_txt: GpuLinear,
    pub single_mod_image: GpuLinear,
    pub single_mod_txt: GpuLinear,
    pub dual_image_blocks: Vec<GpuFlux3StreamBlock>,
    pub dual_txt_blocks: Vec<GpuFlux3StreamBlock>,
    pub single_blocks: Vec<GpuFlux3StreamBlock>,
    pub final_mod: GpuLinear,
    pub final_linear: GpuLinear,
}

impl GpuFlux3KleinDitModel {
    /// Upload host [`Flux3KleinWeights`] to GPU in the requested [`GpuWeightFormat`].
    pub fn from_host_weights(
        device: Arc<Device>,
        config: Flux3KleinConfig,
        weights: &Flux3KleinWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let dual_image_blocks = weights
            .dual_image_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let dual_txt_blocks = weights
            .dual_txt_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let single_blocks = weights
            .single_blocks
            .iter()
            .map(|b| GpuFlux3StreamBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            time_in_1: GpuLinear::from_linear_layer(dev, &weights.time_in_1, GpuWeightFormat::F32)?,
            time_in_2: GpuLinear::from_linear_layer(dev, &weights.time_in_2, GpuWeightFormat::F32)?,
            ref_time_in_1: match &weights.ref_time_in_1 {
                Some(l) => Some(GpuLinear::from_linear_layer(dev, l, GpuWeightFormat::F32)?),
                None => None,
            },
            ref_time_in_2: match &weights.ref_time_in_2 {
                Some(l) => Some(GpuLinear::from_linear_layer(dev, l, GpuWeightFormat::F32)?),
                None => None,
            },
            emb_in_image: GpuLinear::from_linear_layer(
                dev,
                &weights.emb_in_image,
                GpuWeightFormat::F32,
            )?,
            txt_in: GpuLinear::from_linear_layer(dev, &weights.txt_in, weight_fmt)?,
            early_mod_image: GpuLinear::from_linear_layer(
                dev,
                &weights.early_mod_image,
                GpuWeightFormat::F32,
            )?,
            early_mod_txt: GpuLinear::from_linear_layer(
                dev,
                &weights.early_mod_txt,
                GpuWeightFormat::F32,
            )?,
            single_mod_image: GpuLinear::from_linear_layer(
                dev,
                &weights.single_mod_image,
                GpuWeightFormat::F32,
            )?,
            single_mod_txt: GpuLinear::from_linear_layer(
                dev,
                &weights.single_mod_txt,
                GpuWeightFormat::F32,
            )?,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod: GpuLinear::from_linear_layer(dev, &weights.final_mod, GpuWeightFormat::F32)?,
            final_linear: GpuLinear::from_linear_layer(
                dev,
                &weights.final_linear,
                GpuWeightFormat::F32,
            )?,
            config,
            device,
        })
    }

    /// Load `flux-3-image-klein` directly from a GGUF file (preserving native `Q8_0` -> `Q8_0SoA`
    /// and `BF16` -> `Bf16Packed` weights on GPU).
    pub fn from_gguf(
        device: Arc<Device>,
        path: &Path,
        config: Flux3KleinConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let gguf =
            GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
        let time_in_1 =
            GpuLinear::from_gguf_tensor(dev, &gguf, "time_in.in_layer.weight", None, override_fmt)?;
        let time_in_2 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "time_in.out_layer.weight",
            None,
            override_fmt,
        )?;
        let (ref_time_in_1, ref_time_in_2) =
            if config.flow_map && gguf.tensors.contains_key("ref_time_in.in_layer.weight") {
                (
                    Some(GpuLinear::from_gguf_tensor(
                        dev,
                        &gguf,
                        "ref_time_in.in_layer.weight",
                        None,
                        override_fmt,
                    )?),
                    Some(GpuLinear::from_gguf_tensor(
                        dev,
                        &gguf,
                        "ref_time_in.out_layer.weight",
                        None,
                        override_fmt,
                    )?),
                )
            } else {
                (None, None)
            };
        let emb_in_image =
            GpuLinear::from_gguf_tensor(dev, &gguf, "emb_in.image.weight", None, override_fmt)?;
        let txt_in = GpuLinear::from_gguf_tensor(dev, &gguf, "txt_in.weight", None, override_fmt)?;
        let early_mod_image = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "early_stream_modulations.image.lin.weight",
            None,
            override_fmt,
        )?;
        let early_mod_txt = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "early_stream_modulations.txt.lin.weight",
            None,
            override_fmt,
        )?;
        let single_mod_image = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "single_stream_modulations.image.lin.weight",
            None,
            override_fmt,
        )?;
        let single_mod_txt = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "single_stream_modulations.txt.lin.weight",
            None,
            override_fmt,
        )?;

        let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
        let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
        for i in 0..config.dual_depth {
            dual_image_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("content_mode_blocks.image.{i}"),
                override_fmt,
            )?);
            dual_txt_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("txt_mode_blocks.{i}"),
                override_fmt,
            )?);
        }
        let mut single_blocks = Vec::with_capacity(config.single_depth);
        for i in 0..config.single_depth {
            single_blocks.push(GpuFlux3StreamBlock::from_gguf(
                dev,
                &gguf,
                &format!("single_blocks.{i}"),
                override_fmt,
            )?);
        }
        let final_mod = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "final_layer.image.adaLN_modulation.1.weight",
            None,
            override_fmt,
        )?;
        let final_linear = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "final_layer.image.linear.weight",
            None,
            override_fmt,
        )?;

        Ok(Self {
            device,
            config,
            time_in_1,
            time_in_2,
            ref_time_in_1,
            ref_time_in_2,
            emb_in_image,
            txt_in,
            early_mod_image,
            early_mod_txt,
            single_mod_image,
            single_mod_txt,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod,
            final_linear,
        })
    }

    /// Load `flux-3-image-klein` directly from a safetensors file (`BF16`/`F16`/`F32`/`I8` W8A8).
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: Flux3KleinConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;
        let time_in_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "time_in.in_layer.weight",
            None,
            None,
            override_fmt,
        )?;
        let time_in_2 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "time_in.out_layer.weight",
            None,
            None,
            override_fmt,
        )?;
        let (ref_time_in_1, ref_time_in_2) =
            if config.flow_map && tensors.contains_key("ref_time_in.in_layer.weight") {
                (
                    Some(GpuLinear::from_safetensors_tensor(
                        dev,
                        &mut file,
                        data_base,
                        &tensors,
                        "ref_time_in.in_layer.weight",
                        None,
                        None,
                        override_fmt,
                    )?),
                    Some(GpuLinear::from_safetensors_tensor(
                        dev,
                        &mut file,
                        data_base,
                        &tensors,
                        "ref_time_in.out_layer.weight",
                        None,
                        None,
                        override_fmt,
                    )?),
                )
            } else {
                (None, None)
            };
        let emb_in_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "emb_in.image.weight",
            None,
            None,
            override_fmt,
        )?;
        let txt_in = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txt_in.weight",
            None,
            None,
            override_fmt,
        )?;
        let early_mod_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "early_stream_modulations.image.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let early_mod_txt = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "early_stream_modulations.txt.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let single_mod_image = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "single_stream_modulations.image.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let single_mod_txt = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "single_stream_modulations.txt.lin.weight",
            None,
            None,
            override_fmt,
        )?;
        let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
        let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
        for i in 0..config.dual_depth {
            dual_image_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("content_mode_blocks.image.{i}"),
                override_fmt,
            )?);
            dual_txt_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("txt_mode_blocks.{i}"),
                override_fmt,
            )?);
        }
        let mut single_blocks = Vec::with_capacity(config.single_depth);
        for i in 0..config.single_depth {
            single_blocks.push(GpuFlux3StreamBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("single_blocks.{i}"),
                override_fmt,
            )?);
        }
        let final_mod = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.image.adaLN_modulation.1.weight",
            None,
            None,
            override_fmt,
        )?;
        let final_linear = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.image.linear.weight",
            None,
            None,
            override_fmt,
        )?;
        Ok(Self {
            device,
            config,
            time_in_1,
            time_in_2,
            ref_time_in_1,
            ref_time_in_2,
            emb_in_image,
            txt_in,
            early_mod_image,
            early_mod_txt,
            single_mod_image,
            single_mod_txt,
            dual_image_blocks,
            dual_txt_blocks,
            single_blocks,
            final_mod,
            final_linear,
        })
    }

    /// Total GPU VRAM bytes occupied by all `flux-3-image-klein` weights on device.
    pub fn weight_vram_bytes(&self) -> u64 {
        let dual_i: u64 = self
            .dual_image_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        let dual_t: u64 = self
            .dual_txt_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        let single: u64 = self
            .single_blocks
            .iter()
            .map(GpuFlux3StreamBlock::vram_bytes)
            .sum();
        self.time_in_1.vram_bytes()
            + self.time_in_2.vram_bytes()
            + self.ref_time_in_1.as_ref().map_or(0, GpuLinear::vram_bytes)
            + self.ref_time_in_2.as_ref().map_or(0, GpuLinear::vram_bytes)
            + self.emb_in_image.vram_bytes()
            + self.txt_in.vram_bytes()
            + self.early_mod_image.vram_bytes()
            + self.early_mod_txt.vram_bytes()
            + self.single_mod_image.vram_bytes()
            + self.single_mod_txt.vram_bytes()
            + dual_i
            + dual_t
            + single
            + self.final_mod.vram_bytes()
            + self.final_linear.vram_bytes()
    }

    /// Execute one flow-matching / flow-map denoising step on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu(
        &self,
        img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        ref_timestep: Option<f32>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached(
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

    /// Execute one flow-matching / flow-map denoising step on GPU with optional TeaCache reuse
    /// and shared-input `W8A8 INT8 convrot` pre-rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached(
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
        cache: Option<&mut TeaCacheGpuState>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached_with_npu(
            img_tokens,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            ref_timestep,
            step_idx,
            total_steps,
            cache,
            None,
        )
    }

    /// Execute one flow-matching / flow-map denoising step on GPU with optional TeaCache reuse
    /// and unified GPU||NPU linear offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached_with_npu(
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
        mut cache: Option<&mut TeaCacheGpuState>,
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("flux3 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("flux3 sequence length overflow")?;
        let d = cfg.hidden_size;
        let mlp = cfg.mlp_hidden;
        let eps = cfg.norm_eps;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let expected_img = img_len
            .checked_mul(cfg.in_channels)
            .context("flux3 img_tokens size overflow")?;
        let expected_txt = txt_len
            .checked_mul(cfg.context_dim)
            .context("flux3 txt_tokens size overflow")?;

        ensure!(img_tokens.len() == expected_img, "img_tokens len mismatch");
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");
        ensure!(
            self.dual_image_blocks.len() == self.dual_txt_blocks.len()
                && self.dual_image_blocks.len() == cfg.dual_depth,
            "flux3 dual block count mismatch"
        );

        let gemm = GpuGemmScratch::new(
            dev,
            total_len,
            d.max(mlp).max(cfg.context_dim).max(cfg.in_channels),
            (2 * mlp).max(3 * d),
        );

        // 1. Timestep + optional flow_map reference timestep embedding on GPU.
        let t_sin = dev.create_f32(&sinusoidal_timestep_embedding(
            timestep,
            cfg.time_embed_dim,
            10000.0,
        ));
        let t_h = dev.empty_f32(d);
        let t_emb = dev.empty_f32(d);
        self.time_in_1.forward(dev, &t_sin, &t_h, &gemm, 1);
        activation::silu_inplace(dev, &t_h, d);
        self.time_in_2.forward(dev, &t_h, &t_emb, &gemm, 1);

        if cfg.flow_map {
            let (Some(r1), Some(r2)) = (&self.ref_time_in_1, &self.ref_time_in_2) else {
                anyhow::bail!("flux3 flow_map enabled but ref_time_in weights are incomplete");
            };
            let rt = ref_timestep.unwrap_or(timestep);
            let r_sin = dev.create_f32(&sinusoidal_timestep_embedding(
                rt,
                cfg.time_embed_dim,
                10000.0,
            ));
            let r_emb = dev.empty_f32(d);
            r1.forward(dev, &r_sin, &t_h, &gemm, 1);
            activation::silu_inplace(dev, &t_h, d);
            r2.forward(dev, &t_h, &r_emb, &gemm, 1);
            crate::models::diffusion::gpu_ops::add_inplace_gpu(dev, &t_emb, &r_emb, d);
        }
        activation::silu_inplace(dev, &t_emb, d);

        let early_img_mod = dev.empty_f32(3 * d);
        let early_txt_mod = dev.empty_f32(3 * d);
        let single_img_mod = dev.empty_f32(3 * d);
        let single_txt_mod = dev.empty_f32(3 * d);
        self.early_mod_image
            .forward(dev, &t_emb, &early_img_mod, &gemm, 1);
        self.early_mod_txt
            .forward(dev, &t_emb, &early_txt_mod, &gemm, 1);
        self.single_mod_image
            .forward(dev, &t_emb, &single_img_mod, &gemm, 1);
        self.single_mod_txt
            .forward(dev, &t_emb, &single_txt_mod, &gemm, 1);

        // 2. Embed input tokens & upload joint 2D rotary tables.
        let img_in_gpu = dev.create_f32(img_tokens);
        let txt_in_gpu = dev.create_f32(txt_tokens);
        let img = dev.empty_f32(img_len * d);
        let txt = dev.empty_f32(txt_len * d);
        self.emb_in_image
            .forward(dev, &img_in_gpu, &img, &gemm, img_len);
        self.txt_in.forward(dev, &txt_in_gpu, &txt, &gemm, txt_len);

        let (cos_host, sin_host) =
            build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
        let cos_gpu = dev.create_f32(&cos_host);
        let sin_gpu = dev.create_f32(&sin_host);
        let half = cfg.head_dim / 2;
        let txt_cos = cos_gpu.slice_elems(0, txt_len * half);
        let txt_sin = sin_gpu.slice_elems(0, txt_len * half);
        let img_cos = cos_gpu.slice_elems(txt_len * half, img_len * half);
        let img_sin = sin_gpu.slice_elems(txt_len * half, img_len * half);

        // Reusable activation scratch (zero per-block allocations).
        let img_norm = dev.empty_f32(img_len * d);
        let txt_norm = dev.empty_f32(txt_len * d);
        let joint = dev.empty_f32(total_len * d);

        let decision = if let Some(st) = cache.as_deref_mut() {
            let fp = dev
                .read_f32(&early_img_mod)
                .map_err(|e| anyhow::anyhow!("read_f32 flux3 teacache fingerprint: {e}"))?;
            st.decide(step_idx, total_steps, &fp)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            concat_rows_gpu(dev, &txt, &img, &joint, txt_len, img_len, d);
            if let Some(st) = cache.as_deref() {
                st.apply_residual_gpu(dev, &joint, total_len * d)?;
            }
        } else {
            let joint_in_snap = if cache.is_some() {
                let snap = dev.empty_f32(total_len * d);
                concat_rows_gpu(dev, &txt, &img, &snap, txt_len, img_len, d);
                Some(snap)
            } else {
                None
            };

            let iq = dev.empty_f32(img_len * d);
            let ik = dev.empty_f32(img_len * d);
            let iv = dev.empty_f32(img_len * d);
            let iq_n = dev.empty_f32(img_len * d);
            let ik_n = dev.empty_f32(img_len * d);
            let tq = dev.empty_f32(txt_len * d);
            let tk = dev.empty_f32(txt_len * d);
            let tv = dev.empty_f32(txt_len * d);
            let tq_n = dev.empty_f32(txt_len * d);
            let tk_n = dev.empty_f32(txt_len * d);

            let jq = dev.empty_f32(total_len * d);
            let jk = dev.empty_f32(total_len * d);
            let jv = dev.empty_f32(total_len * d);
            let jq_n = dev.empty_f32(total_len * d);
            let jk_n = dev.empty_f32(total_len * d);
            let j_attn = dev.empty_f32(total_len * d);
            let j_norm = dev.empty_f32(total_len * d);
            let j_proj = dev.empty_f32(total_len * d);
            let j_mlp_in = dev.empty_f32(total_len * 2 * mlp);
            let j_mlp_act = dev.empty_f32(total_len * mlp);
            let j_mlp_out = dev.empty_f32(total_len * d);

            let e_img_shift = early_img_mod.slice_elems(0, d);
            let e_img_scale = early_img_mod.slice_elems(d, d);
            let e_img_gate = early_img_mod.slice_elems(2 * d, d);
            let e_txt_shift = early_txt_mod.slice_elems(0, d);
            let e_txt_scale = early_txt_mod.slice_elems(d, d);
            let e_txt_gate = early_txt_mod.slice_elems(2 * d, d);

            // 3. Dual-stream blocks (`content_mode_blocks.image` + `txt_mode_blocks`).
            for (iblk, tblk) in self
                .dual_image_blocks
                .iter()
                .zip(self.dual_txt_blocks.iter())
            {
                norm::layer_norm_adaln_modulate(
                    dev,
                    &img,
                    &e_img_scale,
                    &e_img_shift,
                    &img_norm,
                    img_len,
                    d,
                    eps,
                    true,
                );
                norm::layer_norm_adaln_modulate(
                    dev,
                    &txt,
                    &e_txt_scale,
                    &e_txt_shift,
                    &txt_norm,
                    txt_len,
                    d,
                    eps,
                    true,
                );

                forward_shared_input(
                    dev,
                    &img_norm,
                    &[
                        (&iblk.q_proj, &iq),
                        (&iblk.k_proj, &ik),
                        (&iblk.v_proj, &iv),
                    ],
                    &gemm,
                    img_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &iq,
                    &iblk.query_norm,
                    &img_cos,
                    &img_sin,
                    &iq_n,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &ik,
                    &iblk.key_norm,
                    &img_cos,
                    &img_sin,
                    &ik_n,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );

                forward_shared_input(
                    dev,
                    &txt_norm,
                    &[
                        (&tblk.q_proj, &tq),
                        (&tblk.k_proj, &tk),
                        (&tblk.v_proj, &tv),
                    ],
                    &gemm,
                    txt_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &tq,
                    &tblk.query_norm,
                    &txt_cos,
                    &txt_sin,
                    &tq_n,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &tk,
                    &tblk.key_norm,
                    &txt_cos,
                    &txt_sin,
                    &tk_n,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );

                concat_rows_gpu(dev, &tq, &iq, &jq, txt_len, img_len, d);
                concat_rows_gpu(dev, &tk, &ik, &jk, txt_len, img_len, d);
                concat_rows_gpu(dev, &tv, &iv, &jv, txt_len, img_len, d);

                dispatch_bidirectional_attention_gpu(
                    dev,
                    &jq,
                    &jk,
                    &jv,
                    &j_attn,
                    total_len,
                    total_len,
                    0,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                    DiffusionAttentionMode::from_env(),
                    None,
                );

                split_rows_gpu(dev, &j_attn, &tq, &iq, txt_len, img_len, d);
                tblk.attn_out.forward(dev, &tq, &tk, &gemm, txt_len);
                iblk.attn_out.forward(dev, &iq, &ik, &gemm, img_len);
                norm::residual_gated_add(dev, &txt, &e_txt_gate, &tk, txt_len, d, true);
                norm::residual_gated_add(dev, &img, &e_img_gate, &ik, img_len, d, true);

                norm::layer_norm_adaln_modulate(
                    dev,
                    &txt,
                    &e_txt_scale,
                    &e_txt_shift,
                    &txt_norm,
                    txt_len,
                    d,
                    eps,
                    true,
                );
                norm::layer_norm_adaln_modulate(
                    dev,
                    &img,
                    &e_img_scale,
                    &e_img_shift,
                    &img_norm,
                    img_len,
                    d,
                    eps,
                    true,
                );

                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &tblk.mlp_in,
                    &txt_norm,
                    &j_mlp_in,
                    &gemm.partial,
                    txt_len,
                ) {
                    tblk.mlp_in
                        .forward(dev, &txt_norm, &j_mlp_in, &gemm, txt_len);
                }
                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, txt_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &tblk.mlp_out,
                    &j_mlp_act,
                    &tk,
                    &gemm.partial,
                    txt_len,
                ) {
                    tblk.mlp_out.forward(dev, &j_mlp_act, &tk, &gemm, txt_len);
                }
                norm::residual_gated_add(dev, &txt, &e_txt_gate, &tk, txt_len, d, true);

                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &iblk.mlp_in,
                    &img_norm,
                    &j_mlp_in,
                    &gemm.partial,
                    img_len,
                ) {
                    iblk.mlp_in
                        .forward(dev, &img_norm, &j_mlp_in, &gemm, img_len);
                }
                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, img_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &iblk.mlp_out,
                    &j_mlp_act,
                    &ik,
                    &gemm.partial,
                    img_len,
                ) {
                    iblk.mlp_out.forward(dev, &j_mlp_act, &ik, &gemm, img_len);
                }
                norm::residual_gated_add(dev, &img, &e_img_gate, &ik, img_len, d, true);
            }

            // 4. Single-stream blocks (`single_blocks.0..single_depth`) over `[txt, img]`.
            concat_rows_gpu(dev, &txt, &img, &joint, txt_len, img_len, d);

            let s_txt_shift = single_txt_mod.slice_elems(0, d);
            let s_txt_scale = single_txt_mod.slice_elems(d, d);
            let s_txt_gate = single_txt_mod.slice_elems(2 * d, d);
            let s_img_shift = single_img_mod.slice_elems(0, d);
            let s_img_scale = single_img_mod.slice_elems(d, d);
            let s_img_gate = single_img_mod.slice_elems(2 * d, d);

            for sblk in &self.single_blocks {
                layer_norm_dual_stream_modulate_gpu(
                    dev,
                    &joint,
                    &s_txt_scale,
                    &s_txt_shift,
                    &s_img_scale,
                    &s_img_shift,
                    &j_norm,
                    total_len,
                    txt_len,
                    d,
                    eps,
                );
                forward_shared_input(
                    dev,
                    &j_norm,
                    &[
                        (&sblk.q_proj, &jq),
                        (&sblk.k_proj, &jk),
                        (&sblk.v_proj, &jv),
                        (&sblk.mlp_in, &j_mlp_in),
                    ],
                    &gemm,
                    total_len,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &jq,
                    &sblk.query_norm,
                    &cos_gpu,
                    &sin_gpu,
                    &jq_n,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &jk,
                    &sblk.key_norm,
                    &cos_gpu,
                    &sin_gpu,
                    &jk_n,
                    total_len,
                    cfg.num_heads,
                    cfg.head_dim,
                    eps,
                );
                dispatch_bidirectional_attention_gpu(
                    dev,
                    &jq,
                    &jk,
                    &jv,
                    &j_attn,
                    total_len,
                    total_len,
                    0,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                    DiffusionAttentionMode::from_env(),
                    None,
                );
                sblk.attn_out
                    .forward(dev, &j_attn, &j_proj, &gemm, total_len);

                split_gate_up_swiglu_gpu(dev, &j_mlp_in, &j_mlp_act, total_len, mlp);
                if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                    dev,
                    npu,
                    &sblk.mlp_out,
                    &j_mlp_act,
                    &j_mlp_out,
                    &gemm.partial,
                    total_len,
                ) {
                    sblk.mlp_out
                        .forward(dev, &j_mlp_act, &j_mlp_out, &gemm, total_len);
                }
                crate::models::diffusion::gpu_ops::add_inplace_gpu(
                    dev,
                    &j_proj,
                    &j_mlp_out,
                    total_len * d,
                );
                residual_dual_stream_gated_add_gpu(
                    dev,
                    &joint,
                    &s_txt_gate,
                    &s_img_gate,
                    &j_proj,
                    total_len,
                    txt_len,
                    d,
                );
            }

            if let (Some(st), Some(snap)) = (cache, joint_in_snap.as_ref()) {
                st.store_residual_gpu(dev, &joint, snap, total_len * d);
            }
        }

        // 5. Final AdaLN modulation + output projection on image tokens.
        let final_m = dev.empty_f32(2 * d);
        self.final_mod.forward(dev, &t_emb, &final_m, &gemm, 1);
        let f_shift = final_m.slice_elems(0, d);
        let f_scale = final_m.slice_elems(d, d);
        let img_final_in = joint.slice_elems(txt_len * d, img_len * d);
        norm::layer_norm_adaln_modulate(
            dev,
            &img_final_in,
            &f_scale,
            &f_shift,
            &img_norm,
            img_len,
            d,
            eps,
            true,
        );
        let out_gpu = dev.empty_f32(img_len * cfg.in_channels);
        self.final_linear
            .forward(dev, &img_norm, &out_gpu, &gemm, img_len);
        dev.read_f32(&out_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 flux3 out: {e}"))
    }

    /// Execute a multi-step Rectified Flow Euler denoising pass on GPU with TeaCache.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_teacache(
        &self,
        initial_img_tokens: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        schedule: RectifiedFlowSchedule,
        cache_cfg: TeaCacheConfig,
    ) -> Result<(Vec<f32>, TeaCacheStats)> {
        let sigmas = schedule.sigmas();
        let total_steps = sigmas.len().saturating_sub(1);
        let mut cache_state = TeaCacheGpuState::new(cache_cfg);
        let mut sample = initial_img_tokens.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step_gpu_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
                Some(pair[1]),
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

    /// Execute a multi-step GPU Rectified Flow Euler denoising pass with opt-in TaylorSeer
    /// forecast-gated residual reuse. Auto-disables cleanly on 1-4 step distilled runs.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_taylorseer(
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
        let mut cache_state = TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_img_tokens.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            if enabled {
                cache_state.set_step_coordinate(Some(-(pair[0] as f64)));
            }
            let vel = self.forward_step_gpu_cached(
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

/// Helper to load a host [`Flux3KleinWeights`] from GGUF (primarily for parity tests & tooling).
pub fn load_flux3_klein_gguf_host(
    path: &Path,
    config: &Flux3KleinConfig,
) -> Result<Flux3KleinWeights> {
    let gguf = GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
    let read_lin = |name: &str| -> Result<LinearLayer> {
        let info = gguf
            .tensor_info(name)
            .map_err(|e| anyhow::anyhow!("gguf '{name}': {e}"))?;
        let (rows, cols) = info
            .matrix_shape()
            .map_err(|e| anyhow::anyhow!("shape '{name}': {e}"))?;
        let raw = gguf
            .tensor_bytes(name)
            .map_err(|e| anyhow::anyhow!("bytes '{name}': {e}"))?;
        let w = dequant_gguf_matrix_f32(info.ggml_type, raw, rows, cols)?;
        LinearLayer::new(rows, cols, w, None)
    };
    let read_blk = |prefix: &str| -> Result<Flux3StreamBlockWeights> {
        Ok(Flux3StreamBlockWeights {
            q_proj: read_lin(&format!("{prefix}.q_proj.weight"))?,
            k_proj: read_lin(&format!("{prefix}.k_proj.weight"))?,
            v_proj: read_lin(&format!("{prefix}.v_proj.weight"))?,
            attn_out: read_lin(&format!("{prefix}.attn_out.weight"))?,
            mlp_in: read_lin(&format!("{prefix}.mlp_in.weight"))?,
            mlp_out: read_lin(&format!("{prefix}.mlp_out.weight"))?,
            query_norm: read_gguf_f32_vec(&gguf, &format!("{prefix}.norm.query_norm.scale"))?,
            key_norm: read_gguf_f32_vec(&gguf, &format!("{prefix}.norm.key_norm.scale"))?,
        })
    };
    let mut dual_image_blocks = Vec::with_capacity(config.dual_depth);
    let mut dual_txt_blocks = Vec::with_capacity(config.dual_depth);
    for i in 0..config.dual_depth {
        dual_image_blocks.push(read_blk(&format!("content_mode_blocks.image.{i}"))?);
        dual_txt_blocks.push(read_blk(&format!("txt_mode_blocks.{i}"))?);
    }
    let mut single_blocks = Vec::with_capacity(config.single_depth);
    for i in 0..config.single_depth {
        single_blocks.push(read_blk(&format!("single_blocks.{i}"))?);
    }
    let (ref_time_in_1, ref_time_in_2) =
        if config.flow_map && gguf.tensors.contains_key("ref_time_in.in_layer.weight") {
            (
                Some(read_lin("ref_time_in.in_layer.weight")?),
                Some(read_lin("ref_time_in.out_layer.weight")?),
            )
        } else {
            (None, None)
        };
    Ok(Flux3KleinWeights {
        time_in_1: read_lin("time_in.in_layer.weight")?,
        time_in_2: read_lin("time_in.out_layer.weight")?,
        ref_time_in_1,
        ref_time_in_2,
        emb_in_image: read_lin("emb_in.image.weight")?,
        txt_in: read_lin("txt_in.weight")?,
        early_mod_image: read_lin("early_stream_modulations.image.lin.weight")?,
        early_mod_txt: read_lin("early_stream_modulations.txt.lin.weight")?,
        single_mod_image: read_lin("single_stream_modulations.image.lin.weight")?,
        single_mod_txt: read_lin("single_stream_modulations.txt.lin.weight")?,
        dual_image_blocks,
        dual_txt_blocks,
        single_blocks,
        final_mod: read_lin("final_layer.image.adaLN_modulation.1.weight")?,
        final_linear: read_lin("final_layer.image.linear.weight")?,
    })
}
