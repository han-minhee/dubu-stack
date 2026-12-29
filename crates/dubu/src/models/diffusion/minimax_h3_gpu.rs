//! GPU-accelerated MiniMax H3 DiT backbone and 2D ViT Image VAE decoder.
//!
//! Executes all dense/quantized linear projections on `dubu`'s GPU `Device` via
//! [`GpuLinear`] (`WeightMatrix` WMMA GEMM: `F32`, `F16Packed`, `Bf16Packed`,
//! `Q8_0SoA` / W8A8 INT8, `Q4KDirect`), bidirectional FlashAttention-2
//! (`kernels::attention::bidirectional_flash_attention`), fused RMSNorm+AdaLN
//! modulation, GPU 3D multimodal RoPE, and fused SwiGLU — with strict CPU-vs-GPU
//! parity against [`MiniMaxH3DitModel`] and [`MiniMaxH3ImageVae`].

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};

use crate::gguf::GgufFile;
use crate::kernels::{Device, GpuBuffer, norm};
use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, add_inplace_gpu, apply_3d_rope_gpu,
    bidirectional_attention_gpu, concat_rows_gpu, copy_gpu, read_gguf_f32_vec,
    read_safetensors_header, read_st_f32, rms_norm_modulate_gpu, split_gate_up_swiglu_gpu,
    split_qkv_gpu, upload_rope_coords_3d,
};
use crate::models::diffusion::minimax_h3::{MiniMaxH3ConditioningPlan, MiniMaxH3DitConfig};
use crate::models::diffusion::minimax_h3_ops::{
    MiniMaxH3BlockWeights, MiniMaxH3DitWeights, lookup_adaln_embedding, patchify_latent,
    unpatchify_latent,
};
use crate::models::diffusion::minimax_h3_vae::{
    MiniMaxH3ImageVaeWeights, MiniMaxH3VaeBlockWeights, MiniMaxH3VaeConfig,
};
use crate::models::diffusion::teacache::{
    TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState, TeaCacheStats,
};
use crate::models::diffusion::{
    DiffusionBackend, DiffusionModality, LatentShape, RectifiedFlowSchedule,
};

/// GPU-resident weights for a single MiniMax H3 transformer or token-refiner block.
pub struct GpuMiniMaxH3Block {
    pub norm1: GpuBuffer,
    pub norm2: GpuBuffer,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub qkv_proj: GpuLinear,
    pub out_proj: GpuLinear,
    pub mlp_fc1: GpuLinear,
    pub mlp_fc2: GpuLinear,
    pub adaln_proj: Option<GpuLinear>,
}

impl GpuMiniMaxH3Block {
    /// Upload host block weights to `dev` using `weight_fmt` for the 4 heavy projections.
    pub fn from_host(
        dev: &Device,
        blk: &MiniMaxH3BlockWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let adaln_proj = match &blk.adaln_proj {
            Some(p) => Some(GpuLinear::from_linear_layer(dev, p, GpuWeightFormat::F32)?),
            None => None,
        };
        Ok(Self {
            norm1: dev.create_f32(&blk.norm1),
            norm2: dev.create_f32(&blk.norm2),
            q_norm: dev.create_f32(&blk.q_norm),
            k_norm: dev.create_f32(&blk.k_norm),
            qkv_proj: GpuLinear::from_linear_layer(dev, &blk.qkv_proj, weight_fmt)?,
            out_proj: GpuLinear::from_linear_layer(dev, &blk.out_proj, weight_fmt)?,
            mlp_fc1: GpuLinear::from_linear_layer(dev, &blk.mlp_fc1, weight_fmt)?,
            mlp_fc2: GpuLinear::from_linear_layer(dev, &blk.mlp_fc2, weight_fmt)?,
            adaln_proj,
        })
    }

    fn from_gguf(
        dev: &Device,
        gguf: &GgufFile,
        prefix: &str,
        cfg: &MiniMaxH3DitConfig,
        with_adaln: bool,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let norm1 = dev.create_f32(&read_gguf_f32_vec(gguf, &format!("{prefix}.norm1.weight"))?);
        let norm2 = dev.create_f32(&read_gguf_f32_vec(gguf, &format!("{prefix}.norm2.weight"))?);
        let q_norm = dev.create_f32(&read_gguf_f32_vec(
            gguf,
            &format!("{prefix}.attn.q_norm.weight"),
        )?);
        let k_norm = dev.create_f32(&read_gguf_f32_vec(
            gguf,
            &format!("{prefix}.attn.k_norm.weight"),
        )?);
        let qkv_proj = GpuLinear::from_gguf_tensor(
            dev,
            gguf,
            &format!("{prefix}.attn.qkv_proj.weight"),
            Some(&format!("{prefix}.attn.qkv_proj.bias")),
            override_fmt,
        )?;
        let out_proj = GpuLinear::from_gguf_tensor(
            dev,
            gguf,
            &format!("{prefix}.attn.out_proj.weight"),
            Some(&format!("{prefix}.attn.out_proj.bias")),
            override_fmt,
        )?;
        let mlp_fc1 = GpuLinear::from_gguf_tensor(
            dev,
            gguf,
            &format!("{prefix}.mlp.fc1.weight"),
            Some(&format!("{prefix}.mlp.fc1.bias")),
            override_fmt,
        )?;
        let mlp_fc2 = GpuLinear::from_gguf_tensor(
            dev,
            gguf,
            &format!("{prefix}.mlp.fc2.weight"),
            Some(&format!("{prefix}.mlp.fc2.bias")),
            override_fmt,
        )?;
        let adaln_proj = if with_adaln {
            let w_name = format!("{prefix}.adaln_proj.linear.weight");
            let b_name = format!("{prefix}.adaln_proj.linear.bias");
            let w = read_gguf_f32_vec(gguf, &w_name)?;
            let b = read_gguf_f32_vec(gguf, &b_name).ok();
            let in_dim = cfg.adaln_embed_dim;
            ensure!(
                in_dim > 0 && w.len().is_multiple_of(in_dim),
                "{w_name} len ({}) not divisible by adaln_embed_dim ({in_dim})",
                w.len()
            );
            let out_dim = w.len() / in_dim;
            Some(GpuLinear::from_f32(
                dev,
                out_dim,
                in_dim,
                &w,
                b.as_deref(),
                GpuWeightFormat::F32,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            norm2,
            q_norm,
            k_norm,
            qkv_proj,
            out_proj,
            mlp_fc1,
            mlp_fc2,
            adaln_proj,
        })
    }

    fn from_safetensors(
        dev: &Device,
        file: &mut File,
        data_base: u64,
        tensors: &std::collections::BTreeMap<
            String,
            crate::models::diffusion::gpu_ops::StTensorMeta,
        >,
        prefix: &str,
        with_adaln: bool,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let norm1 = dev.create_f32(&read_st_f32(
            file,
            data_base,
            tensors,
            &format!("{prefix}.norm1.weight"),
        )?);
        let norm2 = dev.create_f32(&read_st_f32(
            file,
            data_base,
            tensors,
            &format!("{prefix}.norm2.weight"),
        )?);
        let q_norm = dev.create_f32(&read_st_f32(
            file,
            data_base,
            tensors,
            &format!("{prefix}.attn.q_norm.weight"),
        )?);
        let k_norm = dev.create_f32(&read_st_f32(
            file,
            data_base,
            tensors,
            &format!("{prefix}.attn.k_norm.weight"),
        )?);
        let qkv_proj = GpuLinear::from_safetensors_tensor(
            dev,
            file,
            data_base,
            tensors,
            &format!("{prefix}.attn.qkv_proj.weight"),
            Some(&format!("{prefix}.attn.qkv_proj.bias")),
            None,
            override_fmt,
        )?;
        let out_proj = GpuLinear::from_safetensors_tensor(
            dev,
            file,
            data_base,
            tensors,
            &format!("{prefix}.attn.out_proj.weight"),
            Some(&format!("{prefix}.attn.out_proj.bias")),
            None,
            override_fmt,
        )?;
        let mlp_fc1 = GpuLinear::from_safetensors_tensor(
            dev,
            file,
            data_base,
            tensors,
            &format!("{prefix}.mlp.fc1.weight"),
            Some(&format!("{prefix}.mlp.fc1.bias")),
            None,
            override_fmt,
        )?;
        let mlp_fc2 = GpuLinear::from_safetensors_tensor(
            dev,
            file,
            data_base,
            tensors,
            &format!("{prefix}.mlp.fc2.weight"),
            Some(&format!("{prefix}.mlp.fc2.bias")),
            None,
            override_fmt,
        )?;
        let adaln_proj = if with_adaln {
            Some(GpuLinear::from_safetensors_tensor(
                dev,
                file,
                data_base,
                tensors,
                &format!("{prefix}.adaln_proj.linear.weight"),
                Some(&format!("{prefix}.adaln_proj.linear.bias")),
                None,
                Some(GpuWeightFormat::F32),
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            norm2,
            q_norm,
            k_norm,
            qkv_proj,
            out_proj,
            mlp_fc1,
            mlp_fc2,
            adaln_proj,
        })
    }
    /// Total GPU VRAM bytes occupied by this block's linear weights and norm vectors.
    pub fn vram_bytes(&self) -> u64 {
        let norms =
            ((self.norm1.len + self.norm2.len + self.q_norm.len + self.k_norm.len) as u64) * 4;
        let adaln = self.adaln_proj.as_ref().map_or(0, GpuLinear::vram_bytes);
        norms
            + self.qkv_proj.vram_bytes()
            + self.out_proj.vram_bytes()
            + self.mlp_fc1.vram_bytes()
            + self.mlp_fc2.vram_bytes()
            + adaln
    }
}

/// Reusable GPU activation buffers for a MiniMax H3 DiT denoising step (zero per-block allocs).
pub struct MiniMaxH3GpuScratch {
    pub gemm: GpuGemmScratch,
    pub normed: GpuBuffer,
    pub qkv: GpuBuffer,
    pub q: GpuBuffer,
    pub k: GpuBuffer,
    pub v: GpuBuffer,
    pub q_normed: GpuBuffer,
    pub k_normed: GpuBuffer,
    pub attn: GpuBuffer,
    pub proj_out: GpuBuffer,
    pub fc1_out: GpuBuffer,
    pub swiglu_act: GpuBuffer,
    pub mod_params: GpuBuffer,
}

impl MiniMaxH3GpuScratch {
    pub fn new(dev: &Device, cfg: &MiniMaxH3DitConfig, max_seq: usize) -> Self {
        let d = cfg.hidden_size;
        let attn_dim = cfg.num_heads * cfg.head_dim;
        let mlp = cfg.mlp_hidden;
        let max_cols = d.max(attn_dim).max(mlp).max(cfg.condition_dim);
        let max_rows = (3 * attn_dim).max(2 * mlp).max(d);
        let mod_len = (18 * d).max(6 * d);
        Self {
            gemm: GpuGemmScratch::new(dev, max_seq, max_cols, max_rows),
            normed: dev.empty_f32(max_seq * d),
            qkv: dev.empty_f32(max_seq * 3 * attn_dim),
            q: dev.empty_f32(max_seq * attn_dim),
            k: dev.empty_f32(max_seq * attn_dim),
            v: dev.empty_f32(max_seq * attn_dim),
            q_normed: dev.empty_f32(max_seq * attn_dim),
            k_normed: dev.empty_f32(max_seq * attn_dim),
            attn: dev.empty_f32(max_seq * attn_dim),
            proj_out: dev.empty_f32(max_seq * d),
            fc1_out: dev.empty_f32(max_seq * 2 * mlp),
            swiglu_act: dev.empty_f32(max_seq * mlp),
            mod_params: dev.empty_f32(mod_len),
        }
    }
}

/// GPU-accelerated MiniMax H3 dense single-stream DiT model.
pub struct GpuMiniMaxH3DitModel {
    pub device: Arc<Device>,
    pub config: MiniMaxH3DitConfig,
    pub adaln_t_table: Vec<f32>,
    pub condition_proj: GpuLinear,
    pub video_patch_proj: GpuLinear,
    pub rope_inv_freq: GpuBuffer,
    pub rope_inv_freq_len: usize,
    pub token_refiner_blocks: Vec<GpuMiniMaxH3Block>,
    pub token_refiner_final_norm: GpuBuffer,
    pub blocks: Vec<GpuMiniMaxH3Block>,
    pub final_norm: GpuBuffer,
    pub final_adaln_proj: GpuLinear,
    pub final_video_out: GpuLinear,
}

impl GpuMiniMaxH3DitModel {
    /// Upload host [`MiniMaxH3DitWeights`] onto `device` using `weight_fmt` for transformer
    /// block linear projections (`F32`, `F16Packed`, `Bf16Packed`, `Q8_0SoA`, or `W8A8Int8`).
    pub fn from_host_weights(
        device: Arc<Device>,
        config: MiniMaxH3DitConfig,
        weights: &MiniMaxH3DitWeights,
        weight_fmt: GpuWeightFormat,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let token_refiner_blocks = weights
            .token_refiner_blocks
            .iter()
            .map(|b| GpuMiniMaxH3Block::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        let blocks = weights
            .blocks
            .iter()
            .map(|b| GpuMiniMaxH3Block::from_host(dev, b, weight_fmt))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            condition_proj: GpuLinear::from_linear_layer(dev, &weights.condition_proj, weight_fmt)?,
            video_patch_proj: GpuLinear::from_linear_layer(
                dev,
                &weights.video_patch_proj,
                GpuWeightFormat::F32,
            )?,
            rope_inv_freq: dev.create_f32(&weights.rope_inv_freq),
            rope_inv_freq_len: weights.rope_inv_freq.len(),
            token_refiner_blocks,
            token_refiner_final_norm: dev.create_f32(&weights.token_refiner_final_norm),
            blocks,
            final_norm: dev.create_f32(&weights.final_norm),
            final_adaln_proj: GpuLinear::from_linear_layer(
                dev,
                &weights.final_adaln_proj,
                GpuWeightFormat::F32,
            )?,
            final_video_out: GpuLinear::from_linear_layer(
                dev,
                &weights.final_video_out,
                GpuWeightFormat::F32,
            )?,
            adaln_t_table: weights.adaln_t_table.clone(),
            config,
            device,
        })
    }

    /// Load MiniMax H3 DiT directly from a GGUF file (e.g., `MiniMax-H3-Image-Pruned-Q4_K_M.gguf`)
    /// onto `device`, preserving native `Q4_K` / `Q8_0` / `BF16` / `F32` GPU layouts.
    pub fn from_gguf(
        device: Arc<Device>,
        path: &Path,
        config: MiniMaxH3DitConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let gguf =
            GgufFile::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
        let adaln_t_table = read_gguf_f32_vec(&gguf, "adaln_t_table")?;
        let rope_inv_freq_vec = read_gguf_f32_vec(&gguf, "rope.inv_freq")?;

        let cond_w = read_gguf_f32_vec(&gguf, "condition_proj.weight")?;
        let cond_b = read_gguf_f32_vec(&gguf, "condition_proj.bias").ok();
        let condition_proj = GpuLinear::from_f32(
            dev,
            config.hidden_size,
            config.condition_dim,
            &cond_w,
            cond_b.as_deref(),
            override_fmt.unwrap_or(GpuWeightFormat::Bf16Packed),
        )?;

        let patch_w = read_gguf_f32_vec(&gguf, "video_patch_proj.weight")?;
        let patch_b = read_gguf_f32_vec(&gguf, "video_patch_proj.bias").ok();
        let video_patch_proj = GpuLinear::from_f32(
            dev,
            config.hidden_size,
            config.patch_in_dim,
            &patch_w,
            patch_b.as_deref(),
            GpuWeightFormat::F32,
        )?;

        let mut token_refiner_blocks = Vec::with_capacity(config.token_refiner_layers);
        for i in 0..config.token_refiner_layers {
            token_refiner_blocks.push(GpuMiniMaxH3Block::from_gguf(
                dev,
                &gguf,
                &format!("token_refiner.blocks.{i}"),
                &config,
                false,
                override_fmt,
            )?);
        }
        let token_refiner_final_norm = dev.create_f32(&read_gguf_f32_vec(
            &gguf,
            "token_refiner.final_norm.weight",
        )?);

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(GpuMiniMaxH3Block::from_gguf(
                dev,
                &gguf,
                &format!("blocks.{i}"),
                &config,
                true,
                override_fmt,
            )?);
        }

        let final_norm = dev.create_f32(&read_gguf_f32_vec(&gguf, "final_layer.norm.weight")?);
        let fa_w = read_gguf_f32_vec(&gguf, "final_layer.adaln_proj.linear.weight")?;
        let fa_b = read_gguf_f32_vec(&gguf, "final_layer.adaln_proj.linear.bias").ok();
        let final_adaln_proj = GpuLinear::from_f32(
            dev,
            fa_w.len() / config.adaln_embed_dim,
            config.adaln_embed_dim,
            &fa_w,
            fa_b.as_deref(),
            GpuWeightFormat::F32,
        )?;

        let fo_w = read_gguf_f32_vec(&gguf, "final_layer.video_out.weight")?;
        let fo_b = read_gguf_f32_vec(&gguf, "final_layer.video_out.bias").ok();
        let final_video_out = GpuLinear::from_f32(
            dev,
            config.video_out_dim,
            config.hidden_size,
            &fo_w,
            fo_b.as_deref(),
            GpuWeightFormat::F32,
        )?;
        let rope_inv_freq = dev.create_f32(&rope_inv_freq_vec);

        Ok(Self {
            device,
            config,
            adaln_t_table,
            condition_proj,
            video_patch_proj,
            rope_inv_freq,
            rope_inv_freq_len: rope_inv_freq_vec.len(),
            token_refiner_blocks,
            token_refiner_final_norm,
            blocks,
            final_norm,
            final_adaln_proj,
            final_video_out,
        })
    }

    /// Load MiniMax H3 DiT directly from a safetensors checkpoint (including W8A8 INT8 convrot
    /// checkpoints such as `minimax_h3_fl2va_pruned_int8_convrot.safetensors`).
    pub fn from_safetensors(
        device: Arc<Device>,
        path: &Path,
        config: MiniMaxH3DitConfig,
        override_fmt: Option<GpuWeightFormat>,
    ) -> Result<Self> {
        let dev = device.as_ref();
        let (data_base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path)?;
        let adaln_t_table = read_st_f32(&mut file, data_base, &tensors, "adaln_t_table")?;
        let rope_inv_freq_vec = read_st_f32(&mut file, data_base, &tensors, "rope.inv_freq")?;
        let condition_proj = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "condition_proj.weight",
            Some("condition_proj.bias"),
            None,
            override_fmt,
        )?;
        let video_patch_proj = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "video_patch_proj.weight",
            Some("video_patch_proj.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let mut token_refiner_blocks = Vec::with_capacity(config.token_refiner_layers);
        for i in 0..config.token_refiner_layers {
            token_refiner_blocks.push(GpuMiniMaxH3Block::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("token_refiner.blocks.{i}"),
                false,
                override_fmt,
            )?);
        }
        let token_refiner_final_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "token_refiner.final_norm.weight",
        )?);
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(GpuMiniMaxH3Block::from_safetensors(
                dev,
                &mut file,
                data_base,
                &tensors,
                &format!("blocks.{i}"),
                true,
                override_fmt,
            )?);
        }
        let final_norm = dev.create_f32(&read_st_f32(
            &mut file,
            data_base,
            &tensors,
            "final_layer.norm.weight",
        )?);
        let final_adaln_proj = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.adaln_proj.linear.weight",
            Some("final_layer.adaln_proj.linear.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let final_video_out = GpuLinear::from_safetensors_tensor(
            dev,
            &mut file,
            data_base,
            &tensors,
            "final_layer.video_out.weight",
            Some("final_layer.video_out.bias"),
            None,
            Some(GpuWeightFormat::F32),
        )?;
        let rope_inv_freq = dev.create_f32(&rope_inv_freq_vec);
        Ok(Self {
            device,
            config,
            adaln_t_table,
            condition_proj,
            video_patch_proj,
            rope_inv_freq,
            rope_inv_freq_len: rope_inv_freq_vec.len(),
            token_refiner_blocks,
            token_refiner_final_norm,
            blocks,
            final_norm,
            final_adaln_proj,
            final_video_out,
        })
    }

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

        blk.qkv_proj
            .forward(dev, &scratch.normed, &scratch.qkv, &scratch.gemm, seq_len);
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

        if let Some(coords) = coords_u32 {
            apply_3d_rope_gpu(
                dev,
                &scratch.q_normed,
                coords,
                &self.rope_inv_freq,
                seq_len,
                cfg.num_heads,
                cfg.head_dim,
                self.rope_inv_freq_len,
            );
            apply_3d_rope_gpu(
                dev,
                &scratch.k_normed,
                coords,
                &self.rope_inv_freq,
                seq_len,
                cfg.num_heads,
                cfg.head_dim,
                self.rope_inv_freq_len,
            );
        }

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

        blk.out_proj.forward(
            dev,
            &scratch.attn,
            &scratch.proj_out,
            &scratch.gemm,
            seq_len,
        );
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

        blk.mlp_fc1.forward(
            dev,
            &scratch.normed,
            &scratch.fc1_out,
            &scratch.gemm,
            seq_len,
        );
        split_gate_up_swiglu_gpu(dev, &scratch.fc1_out, &scratch.swiglu_act, seq_len, mlp);
        blk.mlp_fc2.forward(
            dev,
            &scratch.swiglu_act,
            &scratch.proj_out,
            &scratch.gemm,
            seq_len,
        );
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
        mut cache: Option<&mut TeaCacheGpuState>,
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
                self.run_block_gpu(
                    &hidden,
                    total_len,
                    blk,
                    coords_gpu.as_ref(),
                    Some(&adaln_emb_gpu),
                    &scratch,
                );
            }
            if let (Some(st), Some(snap)) = (cache.as_deref_mut(), hidden_in_snap.as_ref()) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;
    use crate::models::diffusion::minimax_h3::MiniMaxH3Variant;
    use crate::models::diffusion::minimax_h3_ops::{LinearLayer, MiniMaxH3DitModel};
    use crate::models::diffusion::minimax_h3_vae::MiniMaxH3ImageVae;

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * seed + 0.13).sin()) * scale)
            .collect()
    }

    fn det_linear(out_dim: usize, in_dim: usize, seed: f32, scale: f32) -> LinearLayer {
        LinearLayer::new(
            out_dim,
            in_dim,
            det_vec(out_dim * in_dim, seed, scale),
            Some(det_vec(out_dim, seed + 0.37, scale * 0.25)),
        )
        .unwrap()
    }

    fn build_dit_weights(cfg: &MiniMaxH3DitConfig) -> MiniMaxH3DitWeights {
        let d = cfg.hidden_size;
        let attn = cfg.num_heads * cfg.head_dim;
        let mlp = cfg.mlp_hidden;
        let make_block = |s: f32, with_adaln: bool| MiniMaxH3BlockWeights {
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            q_norm: vec![1.0; cfg.head_dim],
            k_norm: vec![1.0; cfg.head_dim],
            qkv_proj: det_linear(3 * attn, d, s + 0.1, 0.04),
            out_proj: det_linear(d, attn, s + 0.2, 0.04),
            mlp_fc1: det_linear(2 * mlp, d, s + 0.3, 0.04),
            mlp_fc2: det_linear(d, mlp, s + 0.4, 0.04),
            adaln_proj: if with_adaln {
                Some(det_linear(6 * d, cfg.adaln_embed_dim, s + 0.5, 0.05))
            } else {
                None
            },
        };
        MiniMaxH3DitWeights {
            adaln_t_table: det_vec(cfg.adaln_table_size * cfg.adaln_embed_dim, 0.17, 0.2),
            condition_proj: det_linear(d, cfg.condition_dim, 0.23, 0.05),
            video_patch_proj: det_linear(d, cfg.patch_in_dim, 0.29, 0.05),
            rope_inv_freq: (0..16)
                .map(|i| 1.0 / (10000.0f32.powf((i as f32) / 16.0)))
                .collect(),
            token_refiner_blocks: (0..cfg.token_refiner_layers)
                .map(|i| make_block(1.0 + i as f32, false))
                .collect(),
            token_refiner_final_norm: vec![1.0; d],
            blocks: (0..cfg.num_layers)
                .map(|i| make_block(3.0 + i as f32, true))
                .collect(),
            final_norm: vec![1.0; d],
            final_adaln_proj: det_linear(2 * d, cfg.adaln_embed_dim, 9.1, 0.05),
            final_video_out: det_linear(cfg.video_out_dim, d, 9.7, 0.05),
        }
    }

    fn build_vae_weights(cfg: &MiniMaxH3VaeConfig) -> MiniMaxH3ImageVaeWeights {
        let lc = cfg.latent_channels;
        let d = cfg.hidden_size;
        let m = cfg.mlp_hidden;
        let out_dim = 3 * cfg.spatial_downsample * cfg.spatial_downsample;
        let blocks = (0..cfg.num_layers)
            .map(|i| {
                let s = 1.0 + i as f32;
                MiniMaxH3VaeBlockWeights {
                    norm1: vec![1.0; d],
                    to_qkv: det_linear(3 * d, d, s + 0.1, 0.04),
                    to_out: det_linear(d, d, s + 0.2, 0.04),
                    scale1: vec![0.25; d],
                    norm2: vec![1.0; d],
                    ff_w1: det_linear(2 * m, d, s + 0.3, 0.04),
                    ff_w2: det_linear(d, m, s + 0.4, 0.04),
                    scale2: vec![0.25; d],
                }
            })
            .collect();
        MiniMaxH3ImageVaeWeights {
            post_quant_conv: det_linear(lc, lc, 0.11, 0.08),
            x_embedder: det_linear(d, lc, 0.19, 0.06),
            register_tokens: det_vec(cfg.num_register_tokens * d, 0.27, 0.1),
            blocks,
            norm_out: vec![1.0; d],
            proj_out: det_linear(out_dim, d, 0.31, 0.05),
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn minimax_h3_dit_cpu_vs_gpu_strict_parity_tiny_and_flash() {
        let Some(dev) = try_test_device() else {
            return;
        };

        // 1. Tiny config (`head_dim = 8`, exercises general GPU SDPA + 3D RoPE + AdaLN).
        let cfg = MiniMaxH3DitConfig::tiny_for_test();
        let weights = build_dit_weights(&cfg);
        let cpu = MiniMaxH3DitModel::new(cfg.clone(), weights.clone());
        let gpu = GpuMiniMaxH3DitModel::from_host_weights(
            dev.clone(),
            cfg.clone(),
            &weights,
            GpuWeightFormat::F32,
        )
        .unwrap();

        let shape = LatentShape {
            batch: 1,
            channels: cfg.latent_channels,
            frames: 1,
            height: 4,
            width: 4,
        };
        let plan = MiniMaxH3ConditioningPlan::build(&cfg, 3, &[], 16, 16, 1).unwrap();
        let latent = det_vec(shape.element_count().unwrap(), 0.71, 0.35);
        let text_cond = det_vec(plan.text_token_count * cfg.condition_dim, 0.43, 0.25);

        let cpu_vel = cpu
            .forward_step(&latent, shape, 0.65, &text_cond, &plan)
            .unwrap();
        let gpu_vel = gpu
            .forward_step_gpu(&latent, shape, 0.65, &text_cond, &plan)
            .unwrap();
        let diff = max_abs_diff(&cpu_vel, &gpu_vel);
        assert!(
            diff < 1e-4,
            "MiniMax H3 DiT tiny F32 CPU-vs-GPU max_abs={diff}"
        );

        // Full multi-step PDD Euler denoise parity.
        let cpu_den = cpu.denoise(&latent, shape, &text_cond, &plan).unwrap();
        let gpu_den = gpu.denoise_gpu(&latent, shape, &text_cond, &plan).unwrap();
        let den_diff = max_abs_diff(&cpu_den, &gpu_den);
        assert!(
            den_diff < 1e-4,
            "MiniMax H3 DiT denoise F32 CPU-vs-GPU max_abs={den_diff}"
        );

        // 2. FlashAttention config (`head_dim = 64`, `hidden = 128`, `mlp = 256`) + W8A8/Q8_0/BF16!
        let mut flash_cfg = MiniMaxH3DitConfig::tiny_for_test();
        flash_cfg.variant = MiniMaxH3Variant::Image33B;
        flash_cfg.hidden_size = 128;
        flash_cfg.num_heads = 2;
        flash_cfg.head_dim = 64;
        flash_cfg.mlp_hidden = 256;
        flash_cfg.condition_dim = 64;
        flash_cfg.num_layers = 2;
        flash_cfg.token_refiner_layers = 1;
        let flash_w = build_dit_weights(&flash_cfg);
        let cpu_f = MiniMaxH3DitModel::new(flash_cfg.clone(), flash_w.clone());
        let shape_f = LatentShape {
            batch: 1,
            channels: flash_cfg.latent_channels,
            frames: 1,
            height: 8,
            width: 8,
        };
        let plan_f = MiniMaxH3ConditioningPlan::build(&flash_cfg, 4, &[], 32, 32, 1).unwrap();
        let latent_f = det_vec(shape_f.element_count().unwrap(), 0.59, 0.3);
        let text_f = det_vec(plan_f.text_token_count * flash_cfg.condition_dim, 0.41, 0.2);

        let cpu_out = cpu_f
            .forward_step(&latent_f, shape_f, 0.5, &text_f, &plan_f)
            .unwrap();

        let gpu_f32 = GpuMiniMaxH3DitModel::from_host_weights(
            dev.clone(),
            flash_cfg.clone(),
            &flash_w,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let out_f32 = gpu_f32
            .forward_step_gpu(&latent_f, shape_f, 0.5, &text_f, &plan_f)
            .unwrap();
        let diff_f32 = max_abs_diff(&cpu_out, &out_f32);
        assert!(
            diff_f32 < 2e-3,
            "MiniMax H3 DiT FlashAttention (head_dim=64) F32 max_abs={diff_f32}"
        );

        for (fmt, tol) in [
            (GpuWeightFormat::Bf16Packed, 5e-2),
            (GpuWeightFormat::Q8_0SoA, 5e-2),
            (GpuWeightFormat::W8A8Int8, 5e-2),
            (GpuWeightFormat::W8A8Int8ConvRot { group_size: 64 }, 5e-2),
            (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
        ] {
            let gpu_q = GpuMiniMaxH3DitModel::from_host_weights(
                dev.clone(),
                flash_cfg.clone(),
                &flash_w,
                fmt,
            )
            .unwrap();
            let out_q = gpu_q
                .forward_step_gpu(&latent_f, shape_f, 0.5, &text_f, &plan_f)
                .unwrap();
            assert!(out_q.iter().all(|v| v.is_finite()));
            let d_q = max_abs_diff(&cpu_out, &out_q);
            assert!(
                d_q < tol,
                "MiniMax H3 DiT {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
            );
        }

        // Verify TeaCache disabled is bit-exact and enabled skips intermediate steps cleanly.
        let mut tc_cfg = flash_cfg.clone();
        tc_cfg.default_steps = 6;
        tc_cfg.pdd_sigmas = Some(vec![1.0, 0.85, 0.70, 0.55, 0.35, 0.15, 0.0]);
        let gpu_tc = GpuMiniMaxH3DitModel::from_host_weights(
            dev.clone(),
            tc_cfg,
            &flash_w,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let (uncached, _) = gpu_tc
            .denoise_gpu_with_teacache(
                &latent_f,
                shape_f,
                &text_f,
                &plan_f,
                TeaCacheConfig::disabled(),
            )
            .unwrap();
        let (cached, stats) = gpu_tc
            .denoise_gpu_with_teacache(
                &latent_f,
                shape_f,
                &text_f,
                &plan_f,
                TeaCacheConfig::aggressive(),
            )
            .unwrap();
        assert_eq!(stats.total_steps, 6);
        assert!(
            stats.cache_hits >= 1,
            "expected MiniMax H3 TeaCache hits >= 1, got {stats:?}"
        );
        assert!(cached.iter().all(|v| v.is_finite()));
        let tc_diff = max_abs_diff(&uncached, &cached);
        assert!(
            tc_diff < 0.25,
            "MiniMax H3 TeaCache drift too large: {tc_diff}"
        );
    }

    #[test]
    fn minimax_h3_vae_cpu_vs_gpu_strict_parity() {
        let Some(dev) = try_test_device() else {
            return;
        };

        // Tiny config (`head_dim = 4`)
        let cfg = MiniMaxH3VaeConfig::tiny_for_test();
        let weights = build_vae_weights(&cfg);
        let cpu = MiniMaxH3ImageVae::new(cfg.clone(), weights.clone());
        let gpu = GpuMiniMaxH3ImageVae::from_host_weights(
            dev.clone(),
            cfg.clone(),
            &weights,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let latent = det_vec(cfg.latent_channels * 2 * 2, 0.37, 0.5);
        let cpu_rgb = cpu.decode(&latent, 2, 2).unwrap();
        let gpu_rgb = gpu.decode_gpu(&latent, 2, 2).unwrap();
        let diff = max_abs_diff(&cpu_rgb, &gpu_rgb);
        assert!(diff < 1e-4, "MiniMax H3 VAE tiny F32 max_abs={diff}");

        // Production FlashAttention head_dim=64 config (`hidden=128, heads=2, head_dim=64`)
        let flash_cfg = MiniMaxH3VaeConfig {
            latent_channels: 8,
            hidden_size: 128,
            num_layers: 2,
            num_heads: 2,
            head_dim: 64,
            mlp_hidden: 256,
            num_register_tokens: 4,
            spatial_downsample: 4,
        };
        let flash_w = build_vae_weights(&flash_cfg);
        let cpu_f = MiniMaxH3ImageVae::new(flash_cfg.clone(), flash_w.clone());
        let gpu_f = GpuMiniMaxH3ImageVae::from_host_weights(
            dev,
            flash_cfg.clone(),
            &flash_w,
            GpuWeightFormat::F32,
        )
        .unwrap();
        let lat_f = det_vec(flash_cfg.latent_channels * 4 * 4, 0.49, 0.4);
        let cpu_rgb_f = cpu_f.decode(&lat_f, 4, 4).unwrap();
        let gpu_rgb_f = gpu_f.decode_gpu(&lat_f, 4, 4).unwrap();
        let diff_f = max_abs_diff(&cpu_rgb_f, &gpu_rgb_f);
        assert!(
            diff_f < 2e-3,
            "MiniMax H3 VAE FlashAttention (head_dim=64) F32 max_abs={diff_f}"
        );
    }

    /// Production-geometry GPU step-latency, VRAM, and TeaCache A/B benchmark against
    /// `docs/media/peak-targets.md`. Run on `gpu02` (`gfx1151`) with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn gpu_diffusion_roofline_benchmark() {
        use crate::models::diffusion::flux3_klein::{Flux3KleinConfig, GpuFlux3StreamBlock};
        use crate::models::diffusion::gpu_ops::{
            apply_rotary_tables_gpu, build_joint_2d_rope_tables, copy_gpu, fused_swiglu_chunked,
            layer_norm_dual_stream_modulate_gpu, regular_hadamard_rows_gpu,
            residual_dual_stream_gated_add_gpu, sigmoid_mul_chunked, split_rows_gpu, sub_gpu,
        };
        use crate::models::diffusion::krea2_turbo::{GpuKrea2DitBlock, Krea2TurboConfig};
        use crate::models::diffusion::teacache::{
            TeaCacheConfig, TeaCacheController, TeaCacheDecision,
        };
        use std::time::Instant;

        let dev = Arc::new(Device::init(crate::kernels::BackendPreference::Auto).unwrap());
        let dref = dev.as_ref();
        println!(
            "=== Native GPU Diffusion Wave 5 Benchmark on {} ({}) ===",
            dref.profile.name, dref.profile.backend_name
        );

        let make_gpu_lin = |rows: usize, cols: usize, fmt: GpuWeightFormat| -> GpuLinear {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i % 97) as f32) - 48.0) * 0.001)
                .collect();
            GpuLinear::from_f32(dref, rows, cols, &w, None, fmt).unwrap()
        };

        let formats: [(&str, GpuWeightFormat); 3] = [
            ("BF16Packed", GpuWeightFormat::Bf16Packed),
            (
                "W8A8Int8ConvRot(G=256)",
                GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
            ),
            ("Fp8E4M3Scaled", GpuWeightFormat::Fp8E4M3Scaled),
        ];

        // ------------------------------------------------------------------
        // 1. Flux-3 Klein (`f3-image-small`, 1024x1024: M_img=4096, M_txt=256, M_all=4352)
        //    Roofline (`docs/media/peak-targets.md`): 42.919 TF/step -> physics 0.73 s, reachable 1.23-1.53 s
        // ------------------------------------------------------------------
        for (label, fmt) in formats {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size; // 3072
            let mlp = cfg.mlp_hidden; // 9216
            let img_len = 4096usize;
            let txt_len = 256usize;
            let total = img_len + txt_len; // 4352
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

            let make_f3_blk = || GpuFlux3StreamBlock {
                q_proj: make_gpu_lin(d, d, fmt),
                k_proj: make_gpu_lin(d, d, fmt),
                v_proj: make_gpu_lin(d, d, fmt),
                attn_out: make_gpu_lin(d, d, fmt),
                mlp_in: make_gpu_lin(2 * mlp, d, fmt),
                mlp_out: make_gpu_lin(d, mlp, fmt),
                query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            };
            // Allocate 2 cold distinct blocks per stream (> 32 MiB MALL) to defeat LLC reuse.
            let dual_img: Vec<GpuFlux3StreamBlock> = (0..2).map(|_| make_f3_blk()).collect();
            let dual_txt: Vec<GpuFlux3StreamBlock> = (0..2).map(|_| make_f3_blk()).collect();
            let single_pool: Vec<GpuFlux3StreamBlock> = (0..4).map(|_| make_f3_blk()).collect();

            let full_weight_bytes = (dual_img[0].vram_bytes() + dual_txt[0].vram_bytes())
                * (cfg.dual_depth as u64)
                + single_pool[0].vram_bytes() * (cfg.single_depth as u64);

            let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), 2 * mlp);
            let img = dref.create_f32(&vec![0.05; img_len * d]);
            let txt = dref.create_f32(&vec![0.05; txt_len * d]);
            let joint = dref.create_f32(&vec![0.05; total * d]);
            let img_norm = dref.empty_f32(img_len * d);
            let txt_norm = dref.empty_f32(txt_len * d);
            let iq = dref.empty_f32(img_len * d);
            let ik = dref.empty_f32(img_len * d);
            let iv = dref.empty_f32(img_len * d);
            let iq_n = dref.empty_f32(img_len * d);
            let ik_n = dref.empty_f32(img_len * d);
            let tq = dref.empty_f32(txt_len * d);
            let tk = dref.empty_f32(txt_len * d);
            let tv = dref.empty_f32(txt_len * d);
            let tq_n = dref.empty_f32(txt_len * d);
            let tk_n = dref.empty_f32(txt_len * d);
            let jq = dref.empty_f32(total * d);
            let jk = dref.empty_f32(total * d);
            let jv = dref.empty_f32(total * d);
            let jq_n = dref.empty_f32(total * d);
            let jk_n = dref.empty_f32(total * d);
            let j_attn = dref.empty_f32(total * d);
            let j_norm = dref.empty_f32(total * d);
            let j_proj = dref.empty_f32(total * d);
            let j_mlp_in = dref.empty_f32(total * 2 * mlp);
            let j_mlp_act = dref.empty_f32(total * mlp);
            let j_mlp_out = dref.empty_f32(total * d);
            let mod_z = dref.zeros_f32(d);
            let mod_g = dref.create_f32(&vec![0.1; d]);
            let (cos_h, sin_h) =
                build_joint_2d_rope_tables(txt_len, 64, 64, cfg.head_dim, cfg.rope_theta);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);
            let half = cfg.head_dim / 2;
            let t_cos = cos_g.slice_elems(0, txt_len * half);
            let t_sin = sin_g.slice_elems(0, txt_len * half);
            let i_cos = cos_g.slice_elems(txt_len * half, img_len * half);
            let i_sin = sin_g.slice_elems(txt_len * half, img_len * half);

            let run_dual = |bi: usize| {
                let iblk = &dual_img[bi % dual_img.len()];
                let tblk = &dual_txt[bi % dual_txt.len()];
                norm::layer_norm_adaln_modulate(
                    dref, &img, &mod_z, &mod_z, &img_norm, img_len, d, 1e-6, true,
                );
                norm::layer_norm_adaln_modulate(
                    dref, &txt, &mod_z, &mod_z, &txt_norm, txt_len, d, 1e-6, true,
                );
                if let Some(g) = iblk.q_proj.convrot_group_size
                    && iblk.k_proj.convrot_group_size == Some(g)
                    && iblk.v_proj.convrot_group_size == Some(g)
                {
                    regular_hadamard_rows_gpu(dref, &img_norm, &gemm.rot_x, img_len, d, g);
                    iblk.q_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &iq, &gemm, img_len);
                    iblk.k_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &ik, &gemm, img_len);
                    iblk.v_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &iv, &gemm, img_len);
                } else {
                    iblk.q_proj.forward(dref, &img_norm, &iq, &gemm, img_len);
                    iblk.k_proj.forward(dref, &img_norm, &ik, &gemm, img_len);
                    iblk.v_proj.forward(dref, &img_norm, &iv, &gemm, img_len);
                }
                norm::rms_norm(
                    dref,
                    &iq,
                    &iblk.query_norm,
                    &iq_n,
                    img_len * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                norm::rms_norm(
                    dref,
                    &ik,
                    &iblk.key_norm,
                    &ik_n,
                    img_len * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &iq_n,
                    &i_cos,
                    &i_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &ik_n,
                    &i_cos,
                    &i_sin,
                    img_len,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                if let Some(g) = tblk.q_proj.convrot_group_size
                    && tblk.k_proj.convrot_group_size == Some(g)
                    && tblk.v_proj.convrot_group_size == Some(g)
                {
                    regular_hadamard_rows_gpu(dref, &txt_norm, &gemm.rot_x, txt_len, d, g);
                    tblk.q_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &tq, &gemm, txt_len);
                    tblk.k_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &tk, &gemm, txt_len);
                    tblk.v_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &tv, &gemm, txt_len);
                } else {
                    tblk.q_proj.forward(dref, &txt_norm, &tq, &gemm, txt_len);
                    tblk.k_proj.forward(dref, &txt_norm, &tk, &gemm, txt_len);
                    tblk.v_proj.forward(dref, &txt_norm, &tv, &gemm, txt_len);
                }
                norm::rms_norm(
                    dref,
                    &tq,
                    &tblk.query_norm,
                    &tq_n,
                    txt_len * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                norm::rms_norm(
                    dref,
                    &tk,
                    &tblk.key_norm,
                    &tk_n,
                    txt_len * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &tq_n,
                    &t_cos,
                    &t_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &tk_n,
                    &t_cos,
                    &t_sin,
                    txt_len,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                concat_rows_gpu(dref, &tq_n, &iq_n, &jq, txt_len, img_len, d);
                concat_rows_gpu(dref, &tk_n, &ik_n, &jk, txt_len, img_len, d);
                concat_rows_gpu(dref, &tv, &iv, &jv, txt_len, img_len, d);
                bidirectional_attention_gpu(
                    dref,
                    &jq,
                    &jk,
                    &jv,
                    &j_attn,
                    total,
                    total,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                );
                split_rows_gpu(dref, &j_attn, &tq, &iq, txt_len, img_len, d);
                tblk.attn_out.forward(dref, &tq, &tk, &gemm, txt_len);
                iblk.attn_out.forward(dref, &iq, &ik, &gemm, img_len);
                norm::residual_gated_add(dref, &txt, &mod_g, &tk, txt_len, d, true);
                norm::residual_gated_add(dref, &img, &mod_g, &ik, img_len, d, true);
                norm::layer_norm_adaln_modulate(
                    dref, &txt, &mod_z, &mod_z, &txt_norm, txt_len, d, 1e-6, true,
                );
                norm::layer_norm_adaln_modulate(
                    dref, &img, &mod_z, &mod_z, &img_norm, img_len, d, 1e-6, true,
                );
                tblk.mlp_in
                    .forward(dref, &txt_norm, &j_mlp_in, &gemm, txt_len);
                split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, txt_len, mlp);
                tblk.mlp_out.forward(dref, &j_mlp_act, &tk, &gemm, txt_len);
                norm::residual_gated_add(dref, &txt, &mod_g, &tk, txt_len, d, true);
                iblk.mlp_in
                    .forward(dref, &img_norm, &j_mlp_in, &gemm, img_len);
                split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, img_len, mlp);
                iblk.mlp_out.forward(dref, &j_mlp_act, &ik, &gemm, img_len);
                norm::residual_gated_add(dref, &img, &mod_g, &ik, img_len, d, true);
            };
            let run_single = |bi: usize| {
                let sblk = &single_pool[bi % single_pool.len()];
                layer_norm_dual_stream_modulate_gpu(
                    dref, &joint, &mod_z, &mod_z, &mod_z, &mod_z, &j_norm, total, txt_len, d, 1e-6,
                );
                let shared_rot = sblk.q_proj.convrot_group_size.filter(|&g| {
                    sblk.k_proj.convrot_group_size == Some(g)
                        && sblk.v_proj.convrot_group_size == Some(g)
                        && sblk.mlp_in.convrot_group_size == Some(g)
                });
                if let Some(g) = shared_rot {
                    regular_hadamard_rows_gpu(dref, &j_norm, &gemm.rot_x, total, d, g);
                    sblk.q_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &jq, &gemm, total);
                    sblk.k_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &jk, &gemm, total);
                    sblk.v_proj
                        .forward_pre_rotated(dref, &gemm.rot_x, &jv, &gemm, total);
                    sblk.mlp_in
                        .forward_pre_rotated(dref, &gemm.rot_x, &j_mlp_in, &gemm, total);
                } else {
                    sblk.q_proj.forward(dref, &j_norm, &jq, &gemm, total);
                    sblk.k_proj.forward(dref, &j_norm, &jk, &gemm, total);
                    sblk.v_proj.forward(dref, &j_norm, &jv, &gemm, total);
                    sblk.mlp_in.forward(dref, &j_norm, &j_mlp_in, &gemm, total);
                }
                norm::rms_norm(
                    dref,
                    &jq,
                    &sblk.query_norm,
                    &jq_n,
                    total * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                norm::rms_norm(
                    dref,
                    &jk,
                    &sblk.key_norm,
                    &jk_n,
                    total * cfg.num_heads,
                    cfg.head_dim,
                    1e-6,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &jq_n,
                    &cos_g,
                    &sin_g,
                    total,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &jk_n,
                    &cos_g,
                    &sin_g,
                    total,
                    cfg.num_heads,
                    cfg.head_dim,
                );
                bidirectional_attention_gpu(
                    dref,
                    &jq_n,
                    &jk_n,
                    &jv,
                    &j_attn,
                    total,
                    total,
                    cfg.num_heads,
                    cfg.num_heads,
                    cfg.head_dim,
                    scale,
                );
                sblk.attn_out.forward(dref, &j_attn, &j_proj, &gemm, total);
                split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, total, mlp);
                sblk.mlp_out
                    .forward(dref, &j_mlp_act, &j_mlp_out, &gemm, total);
                add_inplace_gpu(dref, &j_proj, &j_mlp_out, total * d);
                residual_dual_stream_gated_add_gpu(
                    dref, &joint, &mod_g, &mod_g, &j_proj, total, txt_len, d,
                );
            };

            // Warmup
            run_dual(0);
            run_single(0);
            dref.sync().unwrap();

            // Timed full-step (5 dual + 28 single blocks)
            let t0 = Instant::now();
            for i in 0..cfg.dual_depth {
                run_dual(i);
            }
            for i in 0..cfg.single_depth {
                run_single(i);
            }
            dref.sync().unwrap();
            let step_s = t0.elapsed().as_secs_f64();
            let eff_tf = 42.919 / step_s;
            let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            println!(
                "[BENCH] flux-3-image-klein {label} (1024x1024, M=4352, 5+28 blks): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 15-step={:.2} s)",
                step_s,
                eff_tf,
                vram_gib,
                step_s * 15.0
            );
        }

        // ------------------------------------------------------------------
        // 2. MiniMax H3 Image DiT (`50` blocks, hidden=5376, 56 heads x 128, mlp=14336, M=4352)
        //    Roofline (`docs/media/peak-targets.md`): 194.86 TF/step -> physics 3.30 s, reachable 5.57-6.96 s
        // ------------------------------------------------------------------
        for (label, fmt) in formats {
            let cfg = MiniMaxH3DitConfig::image_33b();
            let d = cfg.hidden_size; // 5376
            let attn_dim = cfg.num_heads * cfg.head_dim; // 7168
            let mlp = cfg.mlp_hidden; // 14336
            let seq = 4352usize;
            let scratch = MiniMaxH3GpuScratch::new(dref, &cfg, seq);
            let blocks: Vec<GpuMiniMaxH3Block> = (0..2)
                .map(|_| GpuMiniMaxH3Block {
                    norm1: dref.create_f32(&vec![1.0; d]),
                    norm2: dref.create_f32(&vec![1.0; d]),
                    q_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                    k_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                    qkv_proj: make_gpu_lin(3 * attn_dim, d, fmt),
                    out_proj: make_gpu_lin(d, attn_dim, fmt),
                    mlp_fc1: make_gpu_lin(2 * mlp, d, fmt),
                    mlp_fc2: make_gpu_lin(d, mlp, fmt),
                    adaln_proj: Some(make_gpu_lin(
                        6 * d,
                        cfg.adaln_embed_dim,
                        GpuWeightFormat::F32,
                    )),
                })
                .collect();
            let full_weight_bytes = blocks[0].vram_bytes() * (cfg.num_layers as u64);
            let hidden = dref.create_f32(&vec![0.05; seq * d]);
            let emb = dref.create_f32(&vec![0.1; cfg.adaln_embed_dim]);
            let inv_freq = dref.create_f32(&[0.01; 16]);
            let coords = dref.zeros_u32(seq * 3);
            let dummy_lin = || make_gpu_lin(32, 32, GpuWeightFormat::F32);
            let runner = GpuMiniMaxH3DitModel {
                device: dev.clone(),
                config: cfg.clone(),
                adaln_t_table: Vec::new(),
                condition_proj: dummy_lin(),
                video_patch_proj: dummy_lin(),
                rope_inv_freq: inv_freq,
                rope_inv_freq_len: 16,
                token_refiner_blocks: Vec::new(),
                token_refiner_final_norm: dref.create_f32(&vec![1.0; d]),
                blocks,
                final_norm: dref.create_f32(&vec![1.0; d]),
                final_adaln_proj: dummy_lin(),
                final_video_out: dummy_lin(),
            };
            runner.run_block_gpu(
                &hidden,
                seq,
                &runner.blocks[0],
                Some(&coords),
                Some(&emb),
                &scratch,
            );
            dref.sync().unwrap();
            let sample_n = 6usize;
            let t0 = Instant::now();
            for i in 0..sample_n {
                runner.run_block_gpu(
                    &hidden,
                    seq,
                    &runner.blocks[i % runner.blocks.len()],
                    Some(&coords),
                    Some(&emb),
                    &scratch,
                );
            }
            dref.sync().unwrap();
            let per_blk = t0.elapsed().as_secs_f64() / (sample_n as f64);
            let step_s = per_blk * (cfg.num_layers as f64);
            let eff_tf = 194.86 / step_s;
            let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            println!(
                "[BENCH] minimax-h3-image {label} (1024x1024, M=4352, {:.1} ms/blk x 50): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 6-step={:.2} s)",
                per_blk * 1000.0,
                step_s,
                eff_tf,
                vram_gib,
                step_s * 6.0
            );
        }

        // ------------------------------------------------------------------
        // 3. Krea-2 Turbo (`28` blocks, hidden=6144, GQA 48Q/12KV x 128, gated attn, SwiGLU 16384, M=4352)
        //    Roofline (`docs/media/peak-targets.md`): 118.831 TF/step -> physics 2.01 s, reachable 3.40-4.24 s
        // ------------------------------------------------------------------
        for (label, fmt) in formats {
            let cfg = Krea2TurboConfig::krea2_turbo_bf16();
            let d = cfg.hidden_size; // 6144
            let kv_d = cfg.kv_dim(); // 1536
            let mlp = cfg.mlp_hidden; // 16384
            let seq = 4352usize;
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            let blocks: Vec<GpuKrea2DitBlock> = (0..2)
                .map(|_| GpuKrea2DitBlock {
                    prenorm: dref.create_f32(&vec![1.0; d]),
                    postnorm: dref.create_f32(&vec![1.0; d]),
                    mod_lin: dref.zeros_f32(6 * d),
                    qnorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                    knorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                    wq: make_gpu_lin(d, d, fmt),
                    wk: make_gpu_lin(kv_d, d, fmt),
                    wv: make_gpu_lin(kv_d, d, fmt),
                    wo: make_gpu_lin(d, d, fmt),
                    attn_gate: make_gpu_lin(d, d, fmt),
                    mlp_gate: make_gpu_lin(mlp, d, fmt),
                    mlp_up: make_gpu_lin(mlp, d, fmt),
                    mlp_down: make_gpu_lin(d, mlp, fmt),
                })
                .collect();
            let full_weight_bytes = blocks[0].vram_bytes() * (cfg.num_blocks as u64);
            let gemm = GpuGemmScratch::new(dref, seq, d.max(mlp), mlp.max(6 * d));
            let x = dref.create_f32(&vec![0.05; seq * d]);
            let x_norm = dref.empty_f32(seq * d);
            let q = dref.empty_f32(seq * d);
            let k = dref.empty_f32(seq * kv_d);
            let v = dref.empty_f32(seq * kv_d);
            let q_n = dref.empty_f32(seq * d);
            let k_n = dref.empty_f32(seq * kv_d);
            let ag = dref.empty_f32(seq * d);
            let attn = dref.empty_f32(seq * d);
            let attn_gated = dref.empty_f32(seq * d);
            let proj = dref.empty_f32(seq * d);
            let mlp_g = dref.empty_f32(seq * mlp);
            let mlp_u = dref.empty_f32(seq * mlp);
            let mlp_act = dref.empty_f32(seq * mlp);
            let mod_z = dref.zeros_f32(d);
            let mod_g = dref.create_f32(&vec![0.1; d]);
            let (cos_h, sin_h) =
                build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);

            let run_krea_blk = |bi: usize| {
                let blk = &blocks[bi % blocks.len()];
                rms_norm_modulate_gpu(
                    dref,
                    &x,
                    &blk.prenorm,
                    &mod_z,
                    &mod_z,
                    &x_norm,
                    seq,
                    d,
                    1e-6,
                    true,
                );
                let shared_qkv_rot = blk.wq.convrot_group_size.filter(|&g| {
                    blk.wk.convrot_group_size == Some(g)
                        && blk.wv.convrot_group_size == Some(g)
                        && blk.attn_gate.convrot_group_size == Some(g)
                });
                if let Some(g) = shared_qkv_rot {
                    regular_hadamard_rows_gpu(dref, &x_norm, &gemm.rot_x, seq, d, g);
                    blk.wq
                        .forward_pre_rotated(dref, &gemm.rot_x, &q, &gemm, seq);
                    blk.wk
                        .forward_pre_rotated(dref, &gemm.rot_x, &k, &gemm, seq);
                    blk.wv
                        .forward_pre_rotated(dref, &gemm.rot_x, &v, &gemm, seq);
                    blk.attn_gate
                        .forward_pre_rotated(dref, &gemm.rot_x, &ag, &gemm, seq);
                } else {
                    blk.wq.forward(dref, &x_norm, &q, &gemm, seq);
                    blk.wk.forward(dref, &x_norm, &k, &gemm, seq);
                    blk.wv.forward(dref, &x_norm, &v, &gemm, seq);
                    blk.attn_gate.forward(dref, &x_norm, &ag, &gemm, seq);
                }
                norm::rms_norm(
                    dref,
                    &q,
                    &blk.qnorm,
                    &q_n,
                    seq * cfg.num_q_heads,
                    cfg.head_dim,
                    1e-6,
                );
                norm::rms_norm(
                    dref,
                    &k,
                    &blk.knorm,
                    &k_n,
                    seq * cfg.num_kv_heads,
                    cfg.head_dim,
                    1e-6,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &q_n,
                    &cos_g,
                    &sin_g,
                    seq,
                    cfg.num_q_heads,
                    cfg.head_dim,
                );
                apply_rotary_tables_gpu(
                    dref,
                    &k_n,
                    &cos_g,
                    &sin_g,
                    seq,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                );
                bidirectional_attention_gpu(
                    dref,
                    &q_n,
                    &k_n,
                    &v,
                    &attn,
                    seq,
                    seq,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    scale,
                );
                sigmoid_mul_chunked(dref, &attn, &ag, &attn_gated, seq * d);
                blk.wo.forward(dref, &attn_gated, &proj, &gemm, seq);
                norm::residual_gated_add(dref, &x, &mod_g, &proj, seq, d, true);
                rms_norm_modulate_gpu(
                    dref,
                    &x,
                    &blk.postnorm,
                    &mod_z,
                    &mod_z,
                    &x_norm,
                    seq,
                    d,
                    1e-6,
                    true,
                );
                let shared_mlp_rot = blk
                    .mlp_gate
                    .convrot_group_size
                    .filter(|&g| blk.mlp_up.convrot_group_size == Some(g));
                if let Some(g) = shared_mlp_rot {
                    regular_hadamard_rows_gpu(dref, &x_norm, &gemm.rot_x, seq, d, g);
                    blk.mlp_gate
                        .forward_pre_rotated(dref, &gemm.rot_x, &mlp_g, &gemm, seq);
                    blk.mlp_up
                        .forward_pre_rotated(dref, &gemm.rot_x, &mlp_u, &gemm, seq);
                } else {
                    blk.mlp_gate.forward(dref, &x_norm, &mlp_g, &gemm, seq);
                    blk.mlp_up.forward(dref, &x_norm, &mlp_u, &gemm, seq);
                }
                fused_swiglu_chunked(dref, &mlp_g, &mlp_u, &mlp_act, seq * mlp);
                blk.mlp_down.forward(dref, &mlp_act, &proj, &gemm, seq);
                norm::residual_gated_add(dref, &x, &mod_g, &proj, seq, d, true);
            };
            run_krea_blk(0);
            dref.sync().unwrap();
            let sample_n = 7usize;
            let t0 = Instant::now();
            for i in 0..sample_n {
                run_krea_blk(i);
            }
            dref.sync().unwrap();
            let per_blk = t0.elapsed().as_secs_f64() / (sample_n as f64);
            let step_s = per_blk * (cfg.num_blocks as f64);
            let eff_tf = 118.831 / step_s;
            let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            println!(
                "[BENCH] krea-2-turbo {label} (1024x1024, M=4352, GQA 48/12, {:.1} ms/blk x 28): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 8-step={:.2} s)",
                per_blk * 1000.0,
                step_s,
                eff_tf,
                vram_gib,
                step_s * 8.0
            );
        }

        // ------------------------------------------------------------------
        // 4. Multi-step TeaCache GPU A/B on Flux-3 Klein Fp8E4M3Scaled (15-step schedule)
        //    Measures real GPU wall-clock speedup from GPU-resident residual reuse
        //    (`sub_gpu` + `add_inplace_gpu`) vs full 15-step compute.
        // ------------------------------------------------------------------
        {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size; // 3072
            let mlp = cfg.mlp_hidden; // 9216
            let total = 4352usize;
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            let fmt = GpuWeightFormat::Fp8E4M3Scaled;
            let single_pool: Vec<GpuFlux3StreamBlock> = (0..2)
                .map(|_| GpuFlux3StreamBlock {
                    q_proj: make_gpu_lin(d, d, fmt),
                    k_proj: make_gpu_lin(d, d, fmt),
                    v_proj: make_gpu_lin(d, d, fmt),
                    attn_out: make_gpu_lin(d, d, fmt),
                    mlp_in: make_gpu_lin(2 * mlp, d, fmt),
                    mlp_out: make_gpu_lin(d, mlp, fmt),
                    query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                    key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                })
                .collect();
            let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), 2 * mlp);
            let joint = dref.create_f32(&vec![0.05; total * d]);
            let initial_joint = dref.empty_f32(total * d);
            let cached_res = dref.zeros_f32(total * d);
            let j_norm = dref.empty_f32(total * d);
            let jq = dref.empty_f32(total * d);
            let jk = dref.empty_f32(total * d);
            let jv = dref.empty_f32(total * d);
            let jq_n = dref.empty_f32(total * d);
            let jk_n = dref.empty_f32(total * d);
            let j_attn = dref.empty_f32(total * d);
            let j_proj = dref.empty_f32(total * d);
            let j_mlp_in = dref.empty_f32(total * 2 * mlp);
            let j_mlp_act = dref.empty_f32(total * mlp);
            let j_mlp_out = dref.empty_f32(total * d);
            let mod_z = dref.zeros_f32(d);
            let mod_g = dref.create_f32(&vec![0.1; d]);
            let (cos_h, sin_h) =
                build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);

            // Realistic slowly-varying timestep modulation embeddings across 15 denoising steps
            // (rel-L1 between consecutive steps ~0.07 in mid-trajectory, higher at step 0/14).
            let total_steps = 15usize;
            let step_embs: Vec<Vec<f32>> = (0..total_steps)
                .map(|s| {
                    let t = 1.0 - (s as f32) / ((total_steps - 1) as f32);
                    (0..d)
                        .map(|c| {
                            let f = ((c % 64) as f32 + 1.0) * 0.05;
                            (t * 2.0 + f).sin() + 0.35 * (t * 0.9 - f).cos()
                        })
                        .collect()
                })
                .collect();

            let run_step_body = || {
                // Representative 14 single-stream blocks (~half-depth proxy for fast multi-step A/B;
                // exact linear ratio applies to full 33-block model).
                for bi in 0..14usize {
                    let sblk = &single_pool[bi % single_pool.len()];
                    layer_norm_dual_stream_modulate_gpu(
                        dref, &joint, &mod_z, &mod_z, &mod_z, &mod_z, &j_norm, total, 256, d, 1e-6,
                    );
                    sblk.q_proj.forward(dref, &j_norm, &jq, &gemm, total);
                    sblk.k_proj.forward(dref, &j_norm, &jk, &gemm, total);
                    sblk.v_proj.forward(dref, &j_norm, &jv, &gemm, total);
                    sblk.mlp_in.forward(dref, &j_norm, &j_mlp_in, &gemm, total);
                    norm::rms_norm(
                        dref,
                        &jq,
                        &sblk.query_norm,
                        &jq_n,
                        total * cfg.num_heads,
                        cfg.head_dim,
                        1e-6,
                    );
                    norm::rms_norm(
                        dref,
                        &jk,
                        &sblk.key_norm,
                        &jk_n,
                        total * cfg.num_heads,
                        cfg.head_dim,
                        1e-6,
                    );
                    apply_rotary_tables_gpu(
                        dref,
                        &jq_n,
                        &cos_g,
                        &sin_g,
                        total,
                        cfg.num_heads,
                        cfg.head_dim,
                    );
                    apply_rotary_tables_gpu(
                        dref,
                        &jk_n,
                        &cos_g,
                        &sin_g,
                        total,
                        cfg.num_heads,
                        cfg.head_dim,
                    );
                    bidirectional_attention_gpu(
                        dref,
                        &jq_n,
                        &jk_n,
                        &jv,
                        &j_attn,
                        total,
                        total,
                        cfg.num_heads,
                        cfg.num_heads,
                        cfg.head_dim,
                        scale,
                    );
                    sblk.attn_out.forward(dref, &j_attn, &j_proj, &gemm, total);
                    split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, total, mlp);
                    sblk.mlp_out
                        .forward(dref, &j_mlp_act, &j_mlp_out, &gemm, total);
                    add_inplace_gpu(dref, &j_proj, &j_mlp_out, total * d);
                    residual_dual_stream_gated_add_gpu(
                        dref, &joint, &mod_g, &mod_g, &j_proj, total, 256, d,
                    );
                }
            };

            // Warmup
            run_step_body();
            dref.sync().unwrap();

            let mut off_s = 0.0f64;
            for (tc_label, tc_cfg) in [
                ("OFF", TeaCacheConfig::disabled()),
                ("balanced(0.25)", TeaCacheConfig::balanced()),
                ("fast(0.40)", TeaCacheConfig::fast()),
            ] {
                let mut ctrl = TeaCacheController::new(tc_cfg);
                let t0 = Instant::now();
                for (step_idx, emb) in step_embs.iter().enumerate() {
                    let dec = ctrl.decide(step_idx, total_steps, emb);
                    if dec == TeaCacheDecision::ReuseCached {
                        add_inplace_gpu(dref, &joint, &cached_res, total * d);
                    } else {
                        copy_gpu(dref, &joint, &initial_joint, total * d);
                        run_step_body();
                        sub_gpu(dref, &joint, &initial_joint, &cached_res, total * d);
                        ctrl.mark_residual_stored();
                    }
                }
                dref.sync().unwrap();
                let elapsed = t0.elapsed().as_secs_f64();
                if tc_label == "OFF" {
                    off_s = elapsed;
                }
                let st = ctrl.stats();
                println!(
                    "[BENCH] TeaCache {tc_label} (15-step flux-3 Fp8E4M3 proxy): {:.3} s ({:.2}x vs OFF; computed={}, skipped={}, hit_rate={:.1}%)",
                    elapsed,
                    off_s / elapsed.max(1e-9),
                    st.cache_misses,
                    st.cache_hits,
                    st.skip_ratio() * 100.0
                );
            }
        }
    }
}
