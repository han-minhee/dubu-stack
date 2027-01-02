use super::*;

// ============================================================================
// GPU-Accelerated `krea-2-turbo` DiT Engine
// ============================================================================

/// GPU-resident Krea-2 text refiner block.
pub struct GpuKrea2TextRefinerBlock {
    pub prenorm: GpuBuffer,
    pub postnorm: GpuBuffer,
    pub qnorm: GpuBuffer,
    pub knorm: GpuBuffer,
    pub wq: GpuLinear,
    pub wk: GpuLinear,
    pub wv: GpuLinear,
    pub wo: GpuLinear,
    pub attn_gate: GpuLinear,
    pub mlp_gate: GpuLinear,
    pub mlp_up: GpuLinear,
    pub mlp_down: GpuLinear,
}

impl GpuKrea2TextRefinerBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Krea2TextRefinerBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            prenorm: dev.create_f32(&blk.prenorm),
            postnorm: dev.create_f32(&blk.postnorm),
            qnorm: dev.create_f32(&blk.qnorm),
            knorm: dev.create_f32(&blk.knorm),
            wq: GpuLinear::from_linear_layer(dev, &blk.wq, fmt)?,
            wk: GpuLinear::from_linear_layer(dev, &blk.wk, fmt)?,
            wv: GpuLinear::from_linear_layer(dev, &blk.wv, fmt)?,
            wo: GpuLinear::from_linear_layer(dev, &blk.wo, fmt)?,
            attn_gate: GpuLinear::from_linear_layer(dev, &blk.attn_gate, fmt)?,
            mlp_gate: GpuLinear::from_linear_layer(dev, &blk.mlp_gate, fmt)?,
            mlp_up: GpuLinear::from_linear_layer(dev, &blk.mlp_up, fmt)?,
            mlp_down: GpuLinear::from_linear_layer(dev, &blk.mlp_down, fmt)?,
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
        let load = |file: &mut File, suffix: &str| {
            GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.{suffix}"),
                None,
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.postnorm.scale"),
            )?),
            qnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load(file, "attn.wq.weight")?,
            wk: load(file, "attn.wk.weight")?,
            wv: load(file, "attn.wv.weight")?,
            wo: load(file, "attn.wo.weight")?,
            attn_gate: load(file, "attn.gate.weight")?,
            mlp_gate: load(file, "mlp.gate.weight")?,
            mlp_up: load(file, "mlp.up.weight")?,
            mlp_down: load(file, "mlp.down.weight")?,
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let load = |suffix: &str| {
            GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.{suffix}"),
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.postnorm.scale"),
            )?),
            qnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load("attn.wq.weight")?,
            wk: load("attn.wk.weight")?,
            wv: load("attn.wv.weight")?,
            wo: load("attn.wo.weight")?,
            attn_gate: load("attn.gate.weight")?,
            mlp_gate: load("mlp.gate.weight")?,
            mlp_up: load("mlp.up.weight")?,
            mlp_down: load("mlp.down.weight")?,
        })
    }
    /// GPU VRAM bytes occupied by this refiner block's weights and norms.
    pub fn vram_bytes(&self) -> u64 {
        ((self.prenorm.len + self.postnorm.len + self.qnorm.len + self.knorm.len) as u64) * 4
            + self.wq.vram_bytes()
            + self.wk.vram_bytes()
            + self.wv.vram_bytes()
            + self.wo.vram_bytes()
            + self.attn_gate.vram_bytes()
            + self.mlp_gate.vram_bytes()
            + self.mlp_up.vram_bytes()
            + self.mlp_down.vram_bytes()
    }
}

/// GPU-resident Krea-2 DiT block (GQA `48/12`, gated attention, SwiGLU).
pub struct GpuKrea2DitBlock {
    pub prenorm: GpuBuffer,
    pub postnorm: GpuBuffer,
    pub mod_lin: GpuBuffer,
    pub qnorm: GpuBuffer,
    pub knorm: GpuBuffer,
    pub wq: GpuLinear,
    pub wk: GpuLinear,
    pub wv: GpuLinear,
    pub wo: GpuLinear,
    pub attn_gate: GpuLinear,
    pub mlp_gate: GpuLinear,
    pub mlp_up: GpuLinear,
    pub mlp_down: GpuLinear,
}

impl GpuKrea2DitBlock {
    pub fn from_host(
        dev: &Device,
        blk: &Krea2DitBlockWeights,
        fmt: GpuWeightFormat,
    ) -> Result<Self> {
        Ok(Self {
            prenorm: dev.create_f32(&blk.prenorm),
            postnorm: dev.create_f32(&blk.postnorm),
            mod_lin: dev.create_f32(&blk.mod_lin),
            qnorm: dev.create_f32(&blk.qnorm),
            knorm: dev.create_f32(&blk.knorm),
            wq: GpuLinear::from_linear_layer(dev, &blk.wq, fmt)?,
            wk: GpuLinear::from_linear_layer(dev, &blk.wk, fmt)?,
            wv: GpuLinear::from_linear_layer(dev, &blk.wv, fmt)?,
            wo: GpuLinear::from_linear_layer(dev, &blk.wo, fmt)?,
            attn_gate: GpuLinear::from_linear_layer(dev, &blk.attn_gate, fmt)?,
            mlp_gate: GpuLinear::from_linear_layer(dev, &blk.mlp_gate, fmt)?,
            mlp_up: GpuLinear::from_linear_layer(dev, &blk.mlp_up, fmt)?,
            mlp_down: GpuLinear::from_linear_layer(dev, &blk.mlp_down, fmt)?,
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
        let load = |file: &mut File, suffix: &str| {
            GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.{suffix}"),
                None,
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.postnorm.scale"),
            )?),
            mod_lin: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.mod.lin"),
            )?),
            qnorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_st_f32(
                file,
                data_base,
                tensors,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load(file, "attn.wq.weight")?,
            wk: load(file, "attn.wk.weight")?,
            wv: load(file, "attn.wv.weight")?,
            wo: load(file, "attn.wo.weight")?,
            attn_gate: load(file, "attn.gate.weight")?,
            mlp_gate: load(file, "mlp.gate.weight")?,
            mlp_up: load(file, "mlp.up.weight")?,
            mlp_down: load(file, "mlp.down.weight")?,
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let load = |suffix: &str| {
            GpuLinear::from_gguf_tensor(
                dev,
                gguf,
                &format!("{prefix}.{suffix}"),
                None,
                override_fmt,
            )
        };
        Ok(Self {
            prenorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.prenorm.scale"),
            )?),
            postnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.postnorm.scale"),
            )?),
            mod_lin: dev.create_f32(&read_gguf_f32_vec(gguf, &format!("{prefix}.mod.lin"))?),
            qnorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.qnorm.scale"),
            )?),
            knorm: dev.create_f32(&read_gguf_f32_vec(
                gguf,
                &format!("{prefix}.attn.qknorm.knorm.scale"),
            )?),
            wq: load("attn.wq.weight")?,
            wk: load("attn.wk.weight")?,
            wv: load("attn.wv.weight")?,
            wo: load("attn.wo.weight")?,
            attn_gate: load("attn.gate.weight")?,
            mlp_gate: load("mlp.gate.weight")?,
            mlp_up: load("mlp.up.weight")?,
            mlp_down: load("mlp.down.weight")?,
        })
    }
    /// GPU VRAM bytes occupied by this DiT block's weights and norms.
    pub fn vram_bytes(&self) -> u64 {
        ((self.prenorm.len + self.postnorm.len + self.mod_lin.len + self.qnorm.len + self.knorm.len)
            as u64)
            * 4
            + self.wq.vram_bytes()
            + self.wk.vram_bytes()
            + self.wv.vram_bytes()
            + self.wo.vram_bytes()
            + self.attn_gate.vram_bytes()
            + self.mlp_gate.vram_bytes()
            + self.mlp_up.vram_bytes()
            + self.mlp_down.vram_bytes()
    }
}

/// GPU-accelerated `krea-2-turbo` DiT engine.
pub struct GpuKrea2TurboDitModel {
    pub device: Arc<Device>,
    pub config: Krea2TurboConfig,
    pub first: GpuLinear,
    pub tmlp_0: GpuLinear,
    pub tmlp_2: GpuLinear,
    pub tproj_1: GpuLinear,
    pub txt_refiner_blocks: Vec<GpuKrea2TextRefinerBlock>,
    pub txtmlp_norm: GpuBuffer,
    pub txtmlp_1: GpuLinear,
    pub txtmlp_3: GpuLinear,
    pub blocks: Vec<GpuKrea2DitBlock>,
    pub last_norm: GpuBuffer,
    pub last_modulation: GpuBuffer,
    pub last_linear: GpuLinear,
}

impl GpuKrea2TurboDitModel {
    /// Upload host [`Krea2TurboWeights`] to GPU in the requested [`GpuWeightFormat`].
    pub fn from_host_weights(
        device: Arc<Device>,
        config: Krea2TurboConfig,
        weights: &Krea2TurboWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let txt_refiner_blocks = weights
            .txt_refiner_blocks
            .iter()
            .map(|b| GpuKrea2TextRefinerBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let blocks = weights
            .blocks
            .iter()
            .map(|b| GpuKrea2DitBlock::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            first: GpuLinear::from_linear_layer(dev, &weights.first, GpuWeightFormat::F32)?,
            tmlp_0: GpuLinear::from_linear_layer(dev, &weights.tmlp_0, GpuWeightFormat::F32)?,
            tmlp_2: GpuLinear::from_linear_layer(dev, &weights.tmlp_2, GpuWeightFormat::F32)?,
            tproj_1: GpuLinear::from_linear_layer(dev, &weights.tproj_1, GpuWeightFormat::F32)?,
            txt_refiner_blocks,
            txtmlp_norm: dev.create_f32(&weights.txtmlp_norm),
            txtmlp_1: GpuLinear::from_linear_layer(dev, &weights.txtmlp_1, GpuWeightFormat::F32)?,
            txtmlp_3: GpuLinear::from_linear_layer(dev, &weights.txtmlp_3, GpuWeightFormat::F32)?,
            blocks,
            last_norm: dev.create_f32(&weights.last_norm),
            last_modulation: dev.create_f32(&weights.last_modulation),
            last_linear: GpuLinear::from_linear_layer(
                dev,
                &weights.last_linear,
                GpuWeightFormat::F32,
            )?,
            config,
            device,
        })
    }

    /// Load `krea-2-turbo` directly from safetensors (`BF16`, `I8` W8A8, `F16`, or `F32`).
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: Krea2TurboConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;

        let first = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "first.weight",
            Some("first.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_0 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tmlp.0.weight",
            Some("tmlp.0.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_2 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tmlp.2.weight",
            Some("tmlp.2.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let tproj_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "tproj.1.weight",
            Some("tproj.1.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let mut txt_refiner_blocks = Vec::with_capacity(config.txt_refiner_blocks);
        for i in 0..config.txt_refiner_blocks {
            txt_refiner_blocks.push(GpuKrea2TextRefinerBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("txtfusion.refiner_blocks.{i}"),
                override_fmt,
            )?);
        }
        let txtmlp_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "txtmlp.0.scale",
        )?);
        let txtmlp_1 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txtmlp.1.weight",
            Some("txtmlp.1.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let txtmlp_3 = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "txtmlp.3.weight",
            Some("txtmlp.3.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        for i in 0..config.num_blocks {
            blocks.push(GpuKrea2DitBlock::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("blocks.{i}"),
                override_fmt,
            )?);
        }
        let last_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "last.norm.scale",
        )?);
        let last_modulation = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "last.modulation.lin",
        )?);
        let last_linear = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "last.linear.weight",
            Some("last.linear.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;

        Ok(Self {
            device,
            config,
            first,
            tmlp_0,
            tmlp_2,
            tproj_1,
            txt_refiner_blocks,
            txtmlp_norm,
            txtmlp_1,
            txtmlp_3,
            blocks,
            last_norm,
            last_modulation,
            last_linear,
        })
    }

    /// Load `krea-2-turbo` directly from GGUF (`Q8_0`, `BF16`, `F16`, or `F32`).
    pub fn from_gguf(
        device: Arc<Device>,
        path: &Path,
        config: Krea2TurboConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let gguf =
            GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
        let first = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "first.weight",
            Some("first.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_0 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tmlp.0.weight",
            Some("tmlp.0.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tmlp_2 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tmlp.2.weight",
            Some("tmlp.2.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let tproj_1 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "tproj.1.weight",
            Some("tproj.1.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let mut txt_refiner_blocks = Vec::with_capacity(config.txt_refiner_blocks);
        for i in 0..config.txt_refiner_blocks {
            txt_refiner_blocks.push(GpuKrea2TextRefinerBlock::from_gguf(
                dev,
                &gguf,
                &format!("txtfusion.refiner_blocks.{i}"),
                override_fmt,
            )?);
        }
        let txtmlp_norm = dev.create_f32(&read_gguf_f32_vec(&gguf, "txtmlp.0.scale")?);
        let txtmlp_1 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "txtmlp.1.weight",
            Some("txtmlp.1.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let txtmlp_3 = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "txtmlp.3.weight",
            Some("txtmlp.3.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        for i in 0..config.num_blocks {
            blocks.push(GpuKrea2DitBlock::from_gguf(
                dev,
                &gguf,
                &format!("blocks.{i}"),
                override_fmt,
            )?);
        }
        let last_norm = dev.create_f32(&read_gguf_f32_vec(&gguf, "last.norm.scale")?);
        let last_modulation = dev.create_f32(&read_gguf_f32_vec(&gguf, "last.modulation.lin")?);
        let last_linear = GpuLinear::from_gguf_tensor(
            dev,
            &gguf,
            "last.linear.weight",
            Some("last.linear.bias"),
            Some(GpuWeightFormat::F32),
        )?;
        Ok(Self {
            device,
            config,
            first,
            tmlp_0,
            tmlp_2,
            tproj_1,
            txt_refiner_blocks,
            txtmlp_norm,
            txtmlp_1,
            txtmlp_3,
            blocks,
            last_norm,
            last_modulation,
            last_linear,
        })
    }

    /// Total GPU VRAM bytes occupied by all `krea-2-turbo` weights on device.
    pub fn weight_vram_bytes(&self) -> u64 {
        let refiner: u64 = self
            .txt_refiner_blocks
            .iter()
            .map(GpuKrea2TextRefinerBlock::vram_bytes)
            .sum();
        let blocks: u64 = self.blocks.iter().map(GpuKrea2DitBlock::vram_bytes).sum();
        let vecs =
            ((self.txtmlp_norm.len + self.last_norm.len + self.last_modulation.len) as u64) * 4;
        self.first.vram_bytes()
            + self.tmlp_0.vram_bytes()
            + self.tmlp_2.vram_bytes()
            + self.tproj_1.vram_bytes()
            + refiner
            + self.txtmlp_1.vram_bytes()
            + self.txtmlp_3.vram_bytes()
            + blocks
            + self.last_linear.vram_bytes()
            + vecs
    }

    /// Execute one denoising step on GPU (text refiner + 28 GQA gated-attention DiT blocks).
    pub fn forward_step_gpu(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached(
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

    /// Execute one denoising step on GPU with optional TeaCache residual reuse and
    /// shared-input `W8A8 INT8 convrot` pre-rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        cache: Option<&mut TeaCacheGpuState>,
    ) -> Result<Vec<f32>> {
        self.forward_step_gpu_cached_with_npu(
            img_patches,
            grid_h,
            grid_w,
            txt_tokens,
            txt_len,
            timestep,
            step_idx,
            total_steps,
            cache,
            None,
        )
    }

    /// Execute one denoising step on GPU with optional TeaCache residual reuse and
    /// unified GPU||NPU linear/FFN offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_gpu_cached_with_npu(
        &self,
        img_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
        txt_tokens: &[f32],
        txt_len: usize,
        timestep: f32,
        step_idx: usize,
        total_steps: usize,
        mut cache: Option<&mut TeaCacheGpuState>,
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_ref();
        let cfg = &self.config;
        let img_len = grid_h
            .checked_mul(grid_w)
            .context("krea2 image grid size overflow")?;
        let total_len = txt_len
            .checked_add(img_len)
            .context("krea2 sequence length overflow")?;
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let mlp = cfg.mlp_hidden;
        let td = cfg.txt_dim;
        let t_mlp = cfg.txt_mlp_hidden;
        let eps = cfg.norm_eps;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let expected_img = img_len
            .checked_mul(cfg.patch_channels)
            .context("krea2 img_patches size overflow")?;
        let expected_txt = txt_len
            .checked_mul(td)
            .context("krea2 txt_tokens size overflow")?;

        ensure!(
            img_patches.len() == expected_img,
            "img_patches len mismatch"
        );
        ensure!(txt_tokens.len() == expected_txt, "txt_tokens len mismatch");

        let gemm = GpuGemmScratch::new(
            dev,
            total_len,
            d.max(mlp).max(td).max(t_mlp),
            (6 * d).max(mlp).max(t_mlp),
        );

        // 1. Text refiner (`txtfusion.refiner_blocks`) on GPU.
        let txt = dev.create_f32(txt_tokens);
        let t_norm = dev.empty_f32(txt_len * td);
        let tq = dev.empty_f32(txt_len * td);
        let tk = dev.empty_f32(txt_len * td);
        let tv = dev.empty_f32(txt_len * td);
        let tq_n = dev.empty_f32(txt_len * td);
        let tk_n = dev.empty_f32(txt_len * td);
        let tg = dev.empty_f32(txt_len * td);
        let t_attn = dev.empty_f32(txt_len * td);
        let t_gated = dev.empty_f32(txt_len * td);
        let t_proj = dev.empty_f32(txt_len * td);
        let t_mg = dev.empty_f32(txt_len * t_mlp);
        let t_mu = dev.empty_f32(txt_len * t_mlp);
        let t_act = dev.empty_f32(txt_len * t_mlp);

        for rblk in &self.txt_refiner_blocks {
            norm::rms_norm(dev, &txt, &rblk.prenorm, &t_norm, txt_len, td, eps);
            forward_shared_input(
                dev,
                &t_norm,
                &[
                    (&rblk.wq, &tq),
                    (&rblk.wk, &tk),
                    (&rblk.wv, &tv),
                    (&rblk.attn_gate, &tg),
                ],
                &gemm,
                txt_len,
            );
            norm::rms_norm(
                dev,
                &tq,
                &rblk.qnorm,
                &tq_n,
                txt_len * cfg.txt_num_heads,
                cfg.head_dim,
                eps,
            );
            norm::rms_norm(
                dev,
                &tk,
                &rblk.knorm,
                &tk_n,
                txt_len * cfg.txt_num_heads,
                cfg.head_dim,
                eps,
            );
            dispatch_bidirectional_attention_gpu(
                dev,
                &tq_n,
                &tk_n,
                &tv,
                &t_attn,
                txt_len,
                txt_len,
                0,
                cfg.txt_num_heads,
                cfg.txt_num_heads,
                cfg.head_dim,
                scale,
                DiffusionAttentionMode::from_env(),
                None,
            );
            sigmoid_mul_chunked(dev, &t_attn, &tg, &t_gated, txt_len * td);
            if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                dev,
                npu,
                &rblk.wo,
                &t_gated,
                &t_proj,
                &gemm.partial,
                txt_len,
            ) {
                rblk.wo.forward(dev, &t_gated, &t_proj, &gemm, txt_len);
            }
            add_inplace_gpu(dev, &txt, &t_proj, txt_len * td);

            norm::rms_norm(dev, &txt, &rblk.postnorm, &t_norm, txt_len, td, eps);
            if !crate::models::npu_bridge::try_diffusion_gpu_ffn_npu(
                dev,
                npu,
                &rblk.mlp_gate,
                &rblk.mlp_up,
                &rblk.mlp_down,
                &t_norm,
                &t_proj,
                txt_len,
                false,
            ) {
                forward_swiglu_pair(
                    dev,
                    &t_norm,
                    &rblk.mlp_gate,
                    &rblk.mlp_up,
                    &t_mg,
                    &t_mu,
                    &t_act,
                    &gemm,
                    txt_len,
                );
                rblk.mlp_down.forward(dev, &t_act, &t_proj, &gemm, txt_len);
            }
            add_inplace_gpu(dev, &txt, &t_proj, txt_len * td);
        }

        // `txtmlp`: RMSNorm -> Linear(td -> d) -> SiLU -> Linear(d -> d).
        norm::rms_norm(dev, &txt, &self.txtmlp_norm, &t_norm, txt_len, td, eps);
        let txt_h = dev.empty_f32(txt_len * d);
        let txt_proj = dev.empty_f32(txt_len * d);
        self.txtmlp_1.forward(dev, &t_norm, &txt_h, &gemm, txt_len);
        activation::silu_inplace(dev, &txt_h, txt_len * d);
        self.txtmlp_3
            .forward(dev, &txt_h, &txt_proj, &gemm, txt_len);

        // 2. Timestep MLP (`tmlp` + `tproj`).
        let t_sin = dev.create_f32(&sinusoidal_timestep_embedding(
            timestep,
            cfg.time_embed_dim,
            10000.0,
        ));
        let t_emb0 = dev.empty_f32(d);
        let t_emb = dev.empty_f32(d);
        let t_mod_base = dev.empty_f32(6 * d);
        self.tmlp_0.forward(dev, &t_sin, &t_emb0, &gemm, 1);
        activation::silu_inplace(dev, &t_emb0, d);
        self.tmlp_2.forward(dev, &t_emb0, &t_emb, &gemm, 1);
        activation::silu_inplace(dev, &t_emb, d);
        self.tproj_1.forward(dev, &t_emb, &t_mod_base, &gemm, 1);

        // 3. Embed image patches (`first`) & concatenate `[txt, img]`.
        let img_in = dev.create_f32(img_patches);
        let img_proj = dev.empty_f32(img_len * d);
        self.first.forward(dev, &img_in, &img_proj, &gemm, img_len);

        let x = dev.empty_f32(total_len * d);
        concat_rows_gpu(dev, &txt_proj, &img_proj, &x, txt_len, img_len, d);
        let x_norm = dev.empty_f32(total_len * d);

        let decision = if let Some(st) = cache.as_deref_mut() {
            let fp = dev
                .read_f32(&t_mod_base)
                .map_err(|e| anyhow::anyhow!("read_f32 krea2 teacache fingerprint: {e}"))?;
            st.decide(step_idx, total_steps, &fp)
        } else {
            TeaCacheDecision::Compute
        };

        if decision == TeaCacheDecision::ReuseCached {
            if let Some(st) = cache.as_deref() {
                st.apply_residual_gpu(dev, &x, total_len * d)?;
            }
        } else {
            let x_in_snap = if cache.is_some() {
                let snap = dev.empty_f32(total_len * d);
                copy_gpu(dev, &x, &snap, total_len * d);
                Some(snap)
            } else {
                None
            };

            let (cos_host, sin_host) =
                build_joint_2d_rope_tables(txt_len, grid_h, grid_w, cfg.head_dim, cfg.rope_theta);
            let cos_gpu = dev.create_f32(&cos_host);
            let sin_gpu = dev.create_f32(&sin_host);

            // Reusable DiT scratch buffers (zero per-block allocations).
            let q = dev.empty_f32(total_len * d);
            let k = dev.empty_f32(total_len * kv_d);
            let v = dev.empty_f32(total_len * kv_d);
            let q_n = dev.empty_f32(total_len * d);
            let k_n = dev.empty_f32(total_len * kv_d);
            let ag = dev.empty_f32(total_len * d);
            let attn = dev.empty_f32(total_len * d);
            let attn_gated = dev.empty_f32(total_len * d);
            let proj_out = dev.empty_f32(total_len * d);
            let mlp_g = dev.empty_f32(total_len * mlp);
            let mlp_u = dev.empty_f32(total_len * mlp);
            let mlp_act = dev.empty_f32(total_len * mlp);
            let blk_mod = dev.empty_f32(6 * d);
            let zeros_6d = dev.zeros_f32(6 * d);

            // 4. Execute `num_blocks` GQA gated-attention DiT blocks on GPU.
            for blk in &self.blocks {
                // `blk_mod = t_mod_base + blk.mod_lin`
                concat_rows_gpu(dev, &t_mod_base, &zeros_6d, &blk_mod, 6 * d, 0, 1);
                add_inplace_gpu(dev, &blk_mod, &blk.mod_lin, 6 * d);

                let shift1 = blk_mod.slice_elems(0, d);
                let scale1 = blk_mod.slice_elems(d, d);
                let gate1 = blk_mod.slice_elems(2 * d, d);
                let shift2 = blk_mod.slice_elems(3 * d, d);
                let scale2 = blk_mod.slice_elems(4 * d, d);
                let gate2 = blk_mod.slice_elems(5 * d, d);

                rms_norm_modulate_gpu(
                    dev,
                    &x,
                    &blk.prenorm,
                    &scale1,
                    &shift1,
                    &x_norm,
                    total_len,
                    d,
                    eps,
                    true,
                );
                forward_shared_input(
                    dev,
                    &x_norm,
                    &[
                        (&blk.wq, &q),
                        (&blk.wk, &k),
                        (&blk.wv, &v),
                        (&blk.attn_gate, &ag),
                    ],
                    &gemm,
                    total_len,
                );

                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &q,
                    &blk.qnorm,
                    &cos_gpu,
                    &sin_gpu,
                    &q_n,
                    total_len,
                    cfg.num_q_heads,
                    cfg.head_dim,
                    eps,
                );
                rms_norm_rotary_tables_inplace_gpu(
                    dev,
                    &k,
                    &blk.knorm,
                    &cos_gpu,
                    &sin_gpu,
                    &k_n,
                    total_len,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    eps,
                );

                dispatch_bidirectional_attention_gpu(
                    dev,
                    &q,
                    &k,
                    &v,
                    &attn,
                    total_len,
                    total_len,
                    0,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    scale,
                    DiffusionAttentionMode::from_env(),
                    None,
                );
                sigmoid_mul_chunked(dev, &attn, &ag, &attn_gated, total_len * d);
                blk.wo
                    .forward(dev, &attn_gated, &proj_out, &gemm, total_len);
                norm::residual_gated_add(dev, &x, &gate1, &proj_out, total_len, d, true);

                rms_norm_modulate_gpu(
                    dev,
                    &x,
                    &blk.postnorm,
                    &scale2,
                    &shift2,
                    &x_norm,
                    total_len,
                    d,
                    eps,
                    true,
                );
                if !crate::models::npu_bridge::try_diffusion_gpu_ffn_npu(
                    dev,
                    npu,
                    &blk.mlp_gate,
                    &blk.mlp_up,
                    &blk.mlp_down,
                    &x_norm,
                    &proj_out,
                    total_len,
                    false,
                ) {
                    forward_swiglu_pair(
                        dev,
                        &x_norm,
                        &blk.mlp_gate,
                        &blk.mlp_up,
                        &mlp_g,
                        &mlp_u,
                        &mlp_act,
                        &gemm,
                        total_len,
                    );
                    blk.mlp_down
                        .forward(dev, &mlp_act, &proj_out, &gemm, total_len);
                }
                norm::residual_gated_add(dev, &x, &gate2, &proj_out, total_len, d, true);
            }

            if let (Some(st), Some(snap)) = (cache, x_in_snap.as_ref()) {
                st.store_residual_gpu(dev, &x, snap, total_len * d);
            }
        }

        // 5. Final RMSNorm + modulation + `last.linear` over image tokens.
        let img_slice = x.slice_elems(txt_len * d, img_len * d);
        let l_shift = self.last_modulation.slice_elems(0, d);
        let l_scale = self.last_modulation.slice_elems(d, d);
        rms_norm_modulate_gpu(
            dev,
            &img_slice,
            &self.last_norm,
            &l_scale,
            &l_shift,
            &x_norm,
            img_len,
            d,
            eps,
            true,
        );
        let out_gpu = dev.empty_f32(img_len * cfg.patch_channels);
        self.last_linear
            .forward(dev, &x_norm, &out_gpu, &gemm, img_len);
        dev.read_f32(&out_gpu)
            .map_err(|e| anyhow::anyhow!("read_f32 krea2 out: {e}"))
    }

    /// Execute a multi-step Rectified Flow Euler denoising pass on GPU with TeaCache.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_gpu_with_teacache(
        &self,
        initial_patches: &[f32],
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
        let mut sample = initial_patches.to_vec();
        for (step_idx, pair) in sigmas.windows(2).enumerate() {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step_gpu_cached(
                &sample,
                grid_h,
                grid_w,
                txt_tokens,
                txt_len,
                pair[0],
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
        let mut cache_state = TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved_taylor);
        let mut sample = initial_patches.to_vec();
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
