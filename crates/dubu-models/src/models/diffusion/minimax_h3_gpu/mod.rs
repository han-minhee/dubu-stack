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

use crate::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuRadialSchedule, GpuWeightFormat, add_inplace_gpu,
    bidirectional_attention_gpu, concat_rows_gpu, copy_gpu, read_gguf_f32_vec,
    read_safetensors_header, read_st_f32, rms_norm_3d_rope_inplace_gpu, rms_norm_modulate_gpu,
    split_gate_up_swiglu_gpu, split_qkv_gpu, upload_rope_coords_3d,
};
use crate::models::diffusion::minimax_h3::{MiniMaxH3ConditioningPlan, MiniMaxH3DitConfig};
use crate::models::diffusion::minimax_h3_ops::{
    MiniMaxH3BlockWeights, MiniMaxH3DitWeights, lookup_adaln_embedding, patchify_latent,
    unpatchify_latent,
};
use crate::models::diffusion::minimax_h3_vae::{
    MiniMaxH3ImageVaeWeights, MiniMaxH3VaeBlockWeights, MiniMaxH3VaeConfig,
};
use crate::models::diffusion::sol_attn2::{
    DiffusionAttentionMode, dispatch_bidirectional_attention_gpu,
};
use crate::models::diffusion::teacache::{
    TaylorSeerConfig, TaylorSeerStats, TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState,
    TeaCacheStats, resolve_taylorseer_cache,
};
use crate::models::diffusion::{
    DiffusionBackend, DiffusionModality, LatentShape, RectifiedFlowSchedule,
};
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::{Device, GpuBuffer, norm};

mod dit_forward;
#[cfg(test)]
mod tests;
mod vae;

pub use vae::{GpuMiniMaxH3ImageVae, GpuMiniMaxH3VaeBlock};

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
}
