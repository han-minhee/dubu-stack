//! Native CPU & CubeCL GPU implementation of the `earlab/EAR_VAE` 44.1 kHz stereo audio decoder.
//!
//! Matches upstream `SandAI-org/MAGI-2/inference/model/ear_vae.py` and `earlab/EAR_VAE`:
//! - Per-channel audio latent denormalization (`z = z * std + mean`, 64 channels from
//!   `audio_latent_stats.safetensors`).
//! - 2-layer `ContinuousTransformer` (`dim = 64`, `num_heads = 2`, `dim_heads = 32`) with
//!   bias-less `LayerNorm` (`eps = 1e-5`), half-split rotary embeddings (`rotate_half`,
//!   `rot_dim = max(dim_heads / 2, 32)`), bidirectional MHA, and SwiGLU FFN (`x * silu(gate)`).
//! - `OobleckDecoder` (`channels = 128`, `c_mults = [1, 2, 4, 8, 16]`,
//!   `strides = [2, 4, 4, 4, 8]`, total upsample `1024×`):
//!   `Conv1d(64 -> 2048, k=7)` -> 5 `DecoderBlock`s (`SnakeBeta` ->
//!   `ConvTranspose1d(k=2s, stride=s, pad=ceil(s/2))` -> 3 dilated `ResidualUnit`s with
//!   dilations `1, 3, 9` and shared `SnakeBeta`) -> `SnakeBeta` -> `Conv1d(128 -> 2, k=7, no bias)`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

use crate::kernels::{Device, GpuBuffer};
use crate::models::diffusion::gpu_ops::{read_safetensors_header, read_st_f32};

pub const EAR_VAE_SAMPLE_RATE: u32 = 44_100;
pub const EAR_VAE_HOP_SIZE: usize = 1024;
pub const EAR_VAE_LATENT_DIM: usize = 64;
pub const EAR_VAE_NORM_EPS: f32 = 1e-5;
pub const SNAKE_EPS: f32 = 1e-9;

/// Exact 64-channel audio latent mean from `sand-ai/MAGI-2/audio_latent_stats.safetensors`.
#[allow(clippy::excessive_precision)]
pub const MAGI2_AUDIO_LATENT_MEAN: [f32; 64] = [
    0.2814280, -0.3705930, -0.4375350, 0.3778200, -0.0954420, 0.5017490, -0.3158310, 0.5697520,
    -0.0117510, -0.3096540, 0.1896020, 0.3801650, 2.9254160, 0.0369170, 0.0766270, 0.0329910,
    -0.4013730, -0.0535900, -1.1409080, -0.4764510, 0.0853010, 0.0514480, -0.1694460, 0.0211560,
    0.1389300, 0.0108540, 0.0500700, 0.0945500, -0.1077730, -0.1056320, -0.9967230, -0.1266400,
    -0.0076540, -0.3565610, 0.0662030, -0.2112190, -0.2360350, 0.1453780, 0.3859070, 0.3833490,
    0.0548710, 0.2029340, -0.0286440, 0.3019090, 0.3881150, 0.4168130, 0.2133280, -0.0866920,
    -0.3124860, 0.1262210, -0.0078000, -0.3270860, -0.0048270, 0.1821600, 0.0221980, -0.0507230,
    0.2708220, 0.1211300, 0.1304610, -0.1013010, -0.0755270, 0.2834840, -0.0732290, 0.0931230,
];

/// Exact 64-channel audio latent std from `sand-ai/MAGI-2/audio_latent_stats.safetensors`.
#[allow(clippy::excessive_precision)]
pub const MAGI2_AUDIO_LATENT_STD: [f32; 64] = [
    0.5912320, 0.7088130, 0.6448710, 0.6446120, 0.6647140, 0.9037700, 0.5531410, 0.8874940,
    0.5471170, 0.7302130, 0.9252450, 0.6852700, 1.5995170, 0.5661480, 0.6276910, 0.6261370,
    0.7071550, 0.6773080, 0.9374250, 0.7253580, 0.8191090, 1.0223100, 0.6832860, 0.8743120,
    0.6431970, 0.6979920, 0.6987270, 0.7311270, 0.8439270, 0.6774140, 0.8603230, 0.6774410,
    0.4411640, 0.6837700, 0.6182790, 0.7122700, 0.7717860, 0.7824460, 0.8023320, 0.7989080,
    0.6139930, 0.7782590, 0.4989890, 0.5719950, 1.2160530, 0.7859060, 0.7315370, 0.6070210,
    0.7071770, 0.6285680, 0.6328500, 0.9233360, 0.7117420, 0.6728490, 0.6539550, 0.5816740,
    0.5526240, 0.6495430, 0.6716090, 0.7470890, 0.6337370, 0.6996870, 0.6447730, 0.6173910,
];

/// Configuration for the `EAR_VAE` audio decoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EarVaeConfig {
    pub sample_rate: u32,
    pub io_channels: usize,
    pub channels: usize,
    pub latent_dim: usize,
    pub c_mults: Vec<usize>,
    pub strides: Vec<usize>,
    pub transformer_depth: usize,
    pub transformer_dim_heads: usize,
    pub ff_mult: usize,
}

impl EarVaeConfig {
    /// Production `earlab/EAR_VAE` 44.1 kHz stereo configuration (`1024×` upsample).
    pub fn ear_vae_44k() -> Self {
        Self {
            sample_rate: EAR_VAE_SAMPLE_RATE,
            io_channels: 2,
            channels: 128,
            latent_dim: 64,
            c_mults: vec![1, 2, 4, 8, 16],
            strides: vec![2, 4, 4, 4, 8],
            transformer_depth: 2,
            transformer_dim_heads: 32,
            ff_mult: 4,
        }
    }

    /// Compact synthetic configuration for unit and CPU-vs-GPU parity tests.
    pub fn tiny_for_test() -> Self {
        Self {
            sample_rate: EAR_VAE_SAMPLE_RATE,
            io_channels: 2,
            channels: 8,
            latent_dim: 16,
            c_mults: vec![1, 2],
            strides: vec![2, 4],
            transformer_depth: 2,
            transformer_dim_heads: 8,
            ff_mult: 2,
        }
    }

    /// Parse `earlab/EAR_VAE/config/model_config.json`.
    pub fn from_model_config_json(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).context("parse EAR_VAE model_config.json")?;
        let dec = v
            .get("decoder")
            .and_then(|d| d.get("config"))
            .context("missing decoder.config")?;
        let tr = v.get("transformer").context("missing transformer")?;
        let tr_cfg = tr.get("config").context("missing transformer.config")?;

        let c_mults: Vec<usize> = dec
            .get("c_mults")
            .and_then(serde_json::Value::as_array)
            .context("missing decoder.config.c_mults")?
            .iter()
            .map(|x| {
                x.as_u64()
                    .context("c_mults entry not u64")
                    .map(|u| u as usize)
            })
            .collect::<Result<_>>()?;
        let strides: Vec<usize> = dec
            .get("strides")
            .and_then(serde_json::Value::as_array)
            .context("missing decoder.config.strides")?
            .iter()
            .map(|x| {
                x.as_u64()
                    .context("strides entry not u64")
                    .map(|u| u as usize)
            })
            .collect::<Result<_>>()?;

        let cfg = Self {
            sample_rate: EAR_VAE_SAMPLE_RATE,
            io_channels: dec
                .get("out_channels")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(2) as usize,
            channels: dec
                .get("channels")
                .and_then(serde_json::Value::as_u64)
                .context("missing decoder.config.channels")? as usize,
            latent_dim: v
                .get("latent_dim")
                .and_then(serde_json::Value::as_u64)
                .context("missing latent_dim")? as usize,
            c_mults,
            strides,
            transformer_depth: tr
                .get("depth")
                .and_then(serde_json::Value::as_u64)
                .context("missing transformer.depth")? as usize,
            transformer_dim_heads: tr_cfg
                .get("dim_heads")
                .and_then(serde_json::Value::as_u64)
                .context("missing transformer.config.dim_heads")?
                as usize,
            ff_mult: 4,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.io_channels > 0, "io_channels must be > 0");
        ensure!(self.channels > 0, "channels must be > 0");
        ensure!(self.latent_dim > 0, "latent_dim must be > 0");
        ensure!(
            self.c_mults.len() == self.strides.len() && !self.strides.is_empty(),
            "c_mults and strides must be non-empty and equal length"
        );
        ensure!(
            self.transformer_dim_heads > 0
                && self.latent_dim.is_multiple_of(self.transformer_dim_heads),
            "latent_dim ({}) must be divisible by transformer_dim_heads ({})",
            self.latent_dim,
            self.transformer_dim_heads
        );
        Ok(())
    }

    /// Total temporal upsampling factor (`prod(strides)`, `1024` for production 44.1 kHz).
    pub fn hop_size(&self) -> usize {
        self.strides.iter().copied().product()
    }

    /// Rotary embedding dimension matching `ContinuousTransformer`: `max(dim_heads / 2, 32)`
    /// clamped to `dim_heads` for tiny synthetic tests.
    pub fn rot_dim(&self) -> usize {
        (self.transformer_dim_heads / 2)
            .max(32)
            .min(self.transformer_dim_heads)
    }

    pub fn widths(&self) -> Vec<usize> {
        let mut w = Vec::with_capacity(self.c_mults.len() + 1);
        w.push(self.channels);
        for &m in &self.c_mults {
            w.push(self.channels * m);
        }
        w
    }
}

/// Load exact per-channel audio latent `mean` / `std` from `audio_latent_stats.safetensors`.
pub fn load_audio_latent_stats_safetensors(path: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let (base, tensors) = read_safetensors_header(path)?;
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mean = read_st_f32(&mut file, base, &tensors, "mean")?;
    let std = read_st_f32(&mut file, base, &tensors, "std")?;
    ensure!(
        mean.len() == std.len() && !mean.is_empty(),
        "audio latent stats mean/std length mismatch"
    );
    Ok((mean, std))
}

/// Reconstruct a PyTorch `torch.nn.utils.weight_norm` weight tensor:
/// `w[o, i] = g[o] * v[o, i] / ||v[o, :]||_2`.
pub fn weight_norm_combine(
    g: &[f32],
    v: &[f32],
    out_dim: usize,
    inner_len: usize,
) -> Result<Vec<f32>> {
    ensure!(g.len() == out_dim, "weight_norm g len mismatch");
    ensure!(v.len() == out_dim * inner_len, "weight_norm v len mismatch");
    let mut out = vec![0.0f32; v.len()];
    for o in 0..out_dim {
        let row = &v[o * inner_len..(o + 1) * inner_len];
        let norm = row.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
        let scale = g[o] / norm;
        let dst = &mut out[o * inner_len..(o + 1) * inner_len];
        for i in 0..inner_len {
            dst[i] = row[i] * scale;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct SnakeBetaWeights {
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Conv1dWeights {
    pub out_c: usize,
    pub in_c: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub pad: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct ConvTranspose1dWeights {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub weight: Vec<f32>, // PyTorch layout [in_c, out_c, kernel]
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct EarVaeResidualUnitWeights {
    pub act: SnakeBetaWeights,
    pub conv1: Conv1dWeights,
    pub conv2: Conv1dWeights,
}

#[derive(Debug, Clone)]
pub struct EarVaeDecoderBlockWeights {
    pub act: SnakeBetaWeights,
    pub upsample: ConvTranspose1dWeights,
    pub res_units: Vec<EarVaeResidualUnitWeights>,
}

#[derive(Debug, Clone)]
pub struct EarVaeTransformerLayerWeights {
    pub pre_norm_gamma: Vec<f32>,
    pub to_qkv: Vec<f32>, // [3 * dim, dim]
    pub to_out: Vec<f32>, // [dim, dim]
    pub ff_norm_gamma: Vec<f32>,
    pub ff_proj_w: Vec<f32>, // [2 * inner, dim]
    pub ff_proj_b: Vec<f32>, // [2 * inner]
    pub ff_out_w: Vec<f32>,  // [dim, inner]
    pub ff_out_b: Vec<f32>,  // [dim]
}

#[derive(Debug, Clone)]
pub struct EarVaeWeights {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub transformer_layers: Vec<EarVaeTransformerLayerWeights>,
    pub conv_in: Conv1dWeights,
    pub blocks: Vec<EarVaeDecoderBlockWeights>,
    pub final_act: SnakeBetaWeights,
    pub conv_out: Conv1dWeights,
}

/// Complete CPU reference `EAR_VAE` audio decoder.
#[derive(Debug, Clone)]
pub struct EarVaeDecoder {
    pub config: EarVaeConfig,
    pub weights: EarVaeWeights,
}

impl EarVaeDecoder {
    pub fn new(config: EarVaeConfig, weights: EarVaeWeights) -> Result<Self> {
        config.validate()?;
        ensure!(
            weights.transformer_layers.len() == config.transformer_depth,
            "transformer layer count mismatch"
        );
        ensure!(
            weights.blocks.len() == config.strides.len(),
            "decoder block count mismatch"
        );
        Ok(Self { config, weights })
    }

    /// Load pretrained `earlab/EAR_VAE` decoder weights directly from a PyTorch
    /// `.pyt` (uncompressed STORE ZIP + Pickle v2) checkpoint and optional
    /// `audio_latent_stats.safetensors` file (defaults to `MAGI2_AUDIO_LATENT_{MEAN,STD}`).
    pub fn load_pyt(
        pyt_path: &Path,
        stats_path: Option<&Path>,
        config: EarVaeConfig,
    ) -> Result<Self> {
        config.validate()?;
        let (mean, std) = if let Some(sp) = stats_path {
            load_audio_latent_stats_safetensors(sp)?
        } else if config.latent_dim == 64 {
            (
                MAGI2_AUDIO_LATENT_MEAN.to_vec(),
                MAGI2_AUDIO_LATENT_STD.to_vec(),
            )
        } else {
            (vec![0.0; config.latent_dim], vec![1.0; config.latent_dim])
        };
        ensure!(
            mean.len() == config.latent_dim && std.len() == config.latent_dim,
            "audio latent stats dim mismatch"
        );

        let mut reader = PytZipReader::open(pyt_path)?;
        let mut transformer_layers = Vec::with_capacity(config.transformer_depth);
        for i in 0..config.transformer_depth {
            let p = format!("transformers.layers.{i}");
            transformer_layers.push(EarVaeTransformerLayerWeights {
                pre_norm_gamma: reader.read_f32(&format!("{p}.pre_norm.gamma"))?.0,
                to_qkv: reader.read_f32(&format!("{p}.self_attn.to_qkv.weight"))?.0,
                to_out: reader.read_f32(&format!("{p}.self_attn.to_out.weight"))?.0,
                ff_norm_gamma: reader.read_f32(&format!("{p}.ff_norm.gamma"))?.0,
                ff_proj_w: reader.read_f32(&format!("{p}.ff.ff.0.proj.weight"))?.0,
                ff_proj_b: reader.read_f32(&format!("{p}.ff.ff.0.proj.bias"))?.0,
                ff_out_w: reader.read_f32(&format!("{p}.ff.ff.2.weight"))?.0,
                ff_out_b: reader.read_f32(&format!("{p}.ff.ff.2.bias"))?.0,
            });
        }

        let conv_in = reader.read_wn_conv1d("decoder.layers.0", 7, 1, 3, true)?;
        let n_blocks = config.strides.len();
        let mut blocks = Vec::with_capacity(n_blocks);
        for bi in 0..n_blocks {
            let stride = config.strides[n_blocks - 1 - bi];
            let p = format!("decoder.layers.{}", 1 + bi);
            let act = SnakeBetaWeights {
                alpha: reader.read_f32(&format!("{p}.layers.0.alpha"))?.0,
                beta: reader.read_f32(&format!("{p}.layers.0.beta"))?.0,
            };
            let upsample = reader.read_wn_conv_t1d(&format!("{p}.layers.1"), stride)?;
            let mut res_units = Vec::with_capacity(3);
            for (ri, dilation) in [1usize, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.layers.{}", 2 + ri);
                let r_act = SnakeBetaWeights {
                    alpha: reader.read_f32(&format!("{rp}.layers.0.alpha"))?.0,
                    beta: reader.read_f32(&format!("{rp}.layers.0.beta"))?.0,
                };
                let c1 = reader.read_wn_conv1d(
                    &format!("{rp}.layers.1"),
                    7,
                    dilation,
                    3 * dilation,
                    true,
                )?;
                let c2 = reader.read_wn_conv1d(&format!("{rp}.layers.3"), 1, 1, 0, true)?;
                res_units.push(EarVaeResidualUnitWeights {
                    act: r_act,
                    conv1: c1,
                    conv2: c2,
                });
            }
            blocks.push(EarVaeDecoderBlockWeights {
                act,
                upsample,
                res_units,
            });
        }
        let final_idx = 1 + n_blocks;
        let final_act = SnakeBetaWeights {
            alpha: reader
                .read_f32(&format!("decoder.layers.{final_idx}.alpha"))?
                .0,
            beta: reader
                .read_f32(&format!("decoder.layers.{final_idx}.beta"))?
                .0,
        };
        let conv_out =
            reader.read_wn_conv1d(&format!("decoder.layers.{}", final_idx + 1), 7, 1, 3, false)?;

        Self::new(
            config,
            EarVaeWeights {
                mean,
                std,
                transformer_layers,
                conv_in,
                blocks,
                final_act,
                conv_out,
            },
        )
    }

    /// Generate a deterministic synthetic model for unit and CPU-vs-GPU parity tests.
    pub fn synthetic_for_test(config: EarVaeConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        struct Rng(u64);
        impl Rng {
            fn f(&mut self, scale: f32) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((self.0 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
            }
            fn v(&mut self, n: usize, scale: f32) -> Vec<f32> {
                (0..n).map(|_| self.f(scale)).collect()
            }
            fn snake(&mut self, c: usize) -> SnakeBetaWeights {
                SnakeBetaWeights {
                    alpha: self.v(c, 0.3),
                    beta: self.v(c, 0.3),
                }
            }
            fn conv1d(
                &mut self,
                out_c: usize,
                in_c: usize,
                kernel: usize,
                dilation: usize,
                pad: usize,
                with_bias: bool,
            ) -> Conv1dWeights {
                let scale = 0.25 / ((in_c * kernel) as f32).sqrt().max(1.0);
                Conv1dWeights {
                    out_c,
                    in_c,
                    kernel,
                    dilation,
                    pad,
                    weight: self.v(out_c * in_c * kernel, scale),
                    bias: with_bias.then(|| self.v(out_c, 0.05)),
                }
            }
            fn conv_t1d(
                &mut self,
                in_c: usize,
                out_c: usize,
                stride: usize,
            ) -> ConvTranspose1dWeights {
                let kernel = 2 * stride;
                let pad = stride.div_ceil(2);
                let scale = 0.25 / ((in_c * kernel) as f32).sqrt().max(1.0);
                ConvTranspose1dWeights {
                    in_c,
                    out_c,
                    kernel,
                    stride,
                    pad,
                    weight: self.v(in_c * out_c * kernel, scale),
                    bias: self.v(out_c, 0.05),
                }
            }
        }
        let mut rng = Rng(seed.wrapping_add(0x517C_C1B7_2722_0A95));
        let dim = config.latent_dim;
        let inner = dim * config.ff_mult;
        let mut tr_layers = Vec::with_capacity(config.transformer_depth);
        for _ in 0..config.transformer_depth {
            tr_layers.push(EarVaeTransformerLayerWeights {
                pre_norm_gamma: (0..dim).map(|_| 1.0 + rng.f(0.1)).collect(),
                to_qkv: rng.v(3 * dim * dim, 0.12),
                to_out: rng.v(dim * dim, 0.12),
                ff_norm_gamma: (0..dim).map(|_| 1.0 + rng.f(0.1)).collect(),
                ff_proj_w: rng.v(2 * inner * dim, 0.1),
                ff_proj_b: rng.v(2 * inner, 0.02),
                ff_out_w: rng.v(dim * inner, 0.1),
                ff_out_b: rng.v(dim, 0.02),
            });
        }

        let widths = config.widths();
        let conv_in = rng.conv1d(
            *widths.last().unwrap_or(&config.channels),
            dim,
            7,
            1,
            3,
            true,
        );
        let mut blocks = Vec::with_capacity(config.strides.len());
        for i in (1..=config.strides.len()).rev() {
            let in_c = widths[i];
            let out_c = widths[i - 1];
            let stride = config.strides[i - 1];
            let act = rng.snake(in_c);
            let upsample = rng.conv_t1d(in_c, out_c, stride);
            let mut res_units = Vec::with_capacity(3);
            for dilation in [1usize, 3, 9] {
                res_units.push(EarVaeResidualUnitWeights {
                    act: rng.snake(out_c),
                    conv1: rng.conv1d(out_c, out_c, 7, dilation, 3 * dilation, true),
                    conv2: rng.conv1d(out_c, out_c, 1, 1, 0, true),
                });
            }
            blocks.push(EarVaeDecoderBlockWeights {
                act,
                upsample,
                res_units,
            });
        }
        let final_act = rng.snake(widths[0]);
        let conv_out = rng.conv1d(config.io_channels, widths[0], 7, 1, 3, false);
        let mean = if dim == 64 {
            MAGI2_AUDIO_LATENT_MEAN.to_vec()
        } else {
            rng.v(dim, 0.2)
        };
        let std = if dim == 64 {
            MAGI2_AUDIO_LATENT_STD.to_vec()
        } else {
            (0..dim).map(|_| 0.8 + rng.f(0.2)).collect()
        };

        Self::new(
            config,
            EarVaeWeights {
                mean,
                std,
                transformer_layers: tr_layers,
                conv_in,
                blocks,
                final_act,
                conv_out,
            },
        )
    }

    /// Decode normalized audio latents `[B, A, latent_dim]` (MAGI-2 row order)
    /// into stereo waveform `[B, io_channels, A * hop_size]`.
    pub fn decode_cpu(&self, latents: &[f32], batch: usize, frames: usize) -> Result<Vec<f32>> {
        let dim = self.config.latent_dim;
        ensure!(
            latents.len() == batch * frames * dim,
            "latents len mismatch"
        );
        // Denormalize `[B, A, dim]`
        let mut x = vec![0.0f32; latents.len()];
        for b in 0..batch {
            for t in 0..frames {
                for c in 0..dim {
                    let idx = (b * frames + t) * dim + c;
                    x[idx] = latents[idx] * self.weights.std[c] + self.weights.mean[c];
                }
            }
        }

        // ContinuousTransformer on `[B, A, dim]`
        let num_heads = dim / self.config.transformer_dim_heads;
        let hd = self.config.transformer_dim_heads;
        let rot_dim = self.config.rot_dim();
        let inner = dim * self.config.ff_mult;
        let (cos_tab, sin_tab) = build_earvae_rope_tables(frames, rot_dim);

        for layer in &self.weights.transformer_layers {
            // Self-attention
            let xn = layernorm_cpu(
                &x,
                batch * frames,
                dim,
                &layer.pre_norm_gamma,
                EAR_VAE_NORM_EPS,
            );
            let qkv = linear_cpu(&xn, &layer.to_qkv, None, batch * frames, 3 * dim, dim);
            let mut q = vec![0.0f32; batch * frames * dim];
            let mut k = vec![0.0f32; batch * frames * dim];
            let mut v = vec![0.0f32; batch * frames * dim];
            for row in 0..(batch * frames) {
                q[row * dim..(row + 1) * dim]
                    .copy_from_slice(&qkv[row * 3 * dim..row * 3 * dim + dim]);
                k[row * dim..(row + 1) * dim]
                    .copy_from_slice(&qkv[row * 3 * dim + dim..row * 3 * dim + 2 * dim]);
                v[row * dim..(row + 1) * dim]
                    .copy_from_slice(&qkv[row * 3 * dim + 2 * dim..row * 3 * dim + 3 * dim]);
            }
            apply_rotate_half_rope_cpu(
                &mut q, &cos_tab, &sin_tab, batch, frames, num_heads, hd, rot_dim,
            );
            apply_rotate_half_rope_cpu(
                &mut k, &cos_tab, &sin_tab, batch, frames, num_heads, hd, rot_dim,
            );
            let attn = bidirectional_mha_cpu(&q, &k, &v, batch, frames, num_heads, hd);
            let ao = linear_cpu(&attn, &layer.to_out, None, batch * frames, dim, dim);
            for (dst, &d) in x.iter_mut().zip(&ao) {
                *dst += d;
            }

            // SwiGLU FFN: `x_lin * silu(gate)` (`x_lin` first, `gate` second)
            let xf = layernorm_cpu(
                &x,
                batch * frames,
                dim,
                &layer.ff_norm_gamma,
                EAR_VAE_NORM_EPS,
            );
            let proj = linear_cpu(
                &xf,
                &layer.ff_proj_w,
                Some(&layer.ff_proj_b),
                batch * frames,
                2 * inner,
                dim,
            );
            let mut glu = vec![0.0f32; batch * frames * inner];
            for r in 0..(batch * frames) {
                for j in 0..inner {
                    let xv = proj[r * 2 * inner + j];
                    let gv = proj[r * 2 * inner + inner + j];
                    glu[r * inner + j] = xv * silu(gv);
                }
            }
            let fo = linear_cpu(
                &glu,
                &layer.ff_out_w,
                Some(&layer.ff_out_b),
                batch * frames,
                dim,
                inner,
            );
            for (dst, &d) in x.iter_mut().zip(&fo) {
                *dst += d;
            }
        }

        // Transpose `[B, A, dim]` -> `[B, dim, A]` for OobleckDecoder
        let mut h = vec![0.0f32; batch * dim * frames];
        for b in 0..batch {
            for t in 0..frames {
                for c in 0..dim {
                    h[(b * dim + c) * frames + t] = x[(b * frames + t) * dim + c];
                }
            }
        }

        let mut cur_t = frames;
        h = conv1d_cpu(&h, batch, cur_t, &self.weights.conv_in);
        let mut cur_c = self.weights.conv_in.out_c;
        for blk in &self.weights.blocks {
            snake_beta_cpu(&mut h, batch, cur_c, cur_t, &blk.act);
            let (up, next_t) = conv_transpose1d_cpu(&h, batch, cur_t, &blk.upsample);
            h = up;
            cur_c = blk.upsample.out_c;
            cur_t = next_t;
            for ru in &blk.res_units {
                let mut r = h.clone();
                snake_beta_cpu(&mut r, batch, cur_c, cur_t, &ru.act);
                r = conv1d_cpu(&r, batch, cur_t, &ru.conv1);
                snake_beta_cpu(&mut r, batch, cur_c, cur_t, &ru.act);
                r = conv1d_cpu(&r, batch, cur_t, &ru.conv2);
                for (dst, &rv) in h.iter_mut().zip(&r) {
                    *dst += rv;
                }
            }
        }
        snake_beta_cpu(&mut h, batch, cur_c, cur_t, &self.weights.final_act);
        h = conv1d_cpu(&h, batch, cur_t, &self.weights.conv_out);
        Ok(h)
    }
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust PyTorch `.pyt` (STORE ZIP + Pickle v2) reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ZipEntry {
    data_offset: u64,
    size: u64,
    method: u16,
}

#[derive(Debug, Clone)]
struct PytTensorEntry {
    storage_key: String,
    dtype: String,
    offset_elems: usize,
    shape: Vec<usize>,
}

struct PytZipReader {
    file: File,
    prefix: String,
    entries: BTreeMap<String, ZipEntry>,
    tensors: BTreeMap<String, PytTensorEntry>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16> {
    let s = buf.get(off..off + 2).context("zip u16 oob")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let s = buf.get(off..off + 4).context("zip u32 oob")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_zip_store_entries(file: &mut File) -> Result<BTreeMap<String, ZipEntry>> {
    let file_len = file.seek(SeekFrom::End(0)).context("zip seek end")?;
    let tail_len = file_len.min(65558) as usize;
    file.seek(SeekFrom::End(-(tail_len as i64)))
        .context("zip seek tail")?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail).context("zip read tail")?;

    let mut eocd_pos = None;
    if tail.len() >= 22 {
        for i in (0..=tail.len() - 22).rev() {
            if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let eocd = eocd_pos.context("zip EOCD signature not found")?;
    let cd_entries = read_u16_le(&tail, eocd + 10)? as usize;
    let cd_size = read_u32_le(&tail, eocd + 12)? as usize;
    let cd_offset = read_u32_le(&tail, eocd + 16)? as u64;

    file.seek(SeekFrom::Start(cd_offset))
        .context("zip seek central directory")?;
    let mut cd = vec![0u8; cd_size];
    file.read_exact(&mut cd).context("zip read central dir")?;

    let mut entries = BTreeMap::new();
    let mut pos = 0usize;
    for _ in 0..cd_entries {
        ensure!(
            cd.get(pos..pos + 4) == Some(&[0x50, 0x4b, 0x01, 0x02]),
            "invalid zip central directory header"
        );
        let method = read_u16_le(&cd, pos + 10)?;
        let uncomp_size = read_u32_le(&cd, pos + 24)? as u64;
        let name_len = read_u16_le(&cd, pos + 28)? as usize;
        let extra_len = read_u16_le(&cd, pos + 30)? as usize;
        let comment_len = read_u16_le(&cd, pos + 32)? as usize;
        let local_off = read_u32_le(&cd, pos + 42)? as u64;
        let name_bytes = cd
            .get(pos + 46..pos + 46 + name_len)
            .context("zip entry name oob")?;
        let name = String::from_utf8(name_bytes.to_vec()).context("zip entry name utf8")?;
        pos += 46 + name_len + extra_len + comment_len;

        // Resolve local header to find exact payload offset.
        file.seek(SeekFrom::Start(local_off))
            .context("zip seek local header")?;
        let mut lhdr = [0u8; 30];
        file.read_exact(&mut lhdr).context("zip read local hdr")?;
        ensure!(
            lhdr[0..4] == [0x50, 0x4b, 0x03, 0x04],
            "invalid zip local header for {name}"
        );
        let l_name_len = read_u16_le(&lhdr, 26)? as u64;
        let l_extra_len = read_u16_le(&lhdr, 28)? as u64;
        entries.insert(
            name,
            ZipEntry {
                data_offset: local_off + 30 + l_name_len + l_extra_len,
                size: uncomp_size,
                method,
            },
        );
    }
    Ok(entries)
}

#[derive(Debug, Clone)]
enum PklVal {
    None,
    #[allow(dead_code)]
    Bool(bool),
    Int(i64),
    Str(String),
    Global(#[allow(dead_code)] String, String),
    Tuple(Vec<PklVal>),
    Dict(BTreeMap<String, PklVal>),
    Storage {
        dtype: String,
        key: String,
    },
    Tensor(PytTensorEntry),
}

fn parse_pytorch_pickle_v2(data: &[u8]) -> Result<BTreeMap<String, PytTensorEntry>> {
    let mut pos = 0usize;
    let mut stack: Vec<PklVal> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: BTreeMap<u32, PklVal> = BTreeMap::new();

    let read_line = |p: &mut usize| -> Result<String> {
        let start = *p;
        let end = data[start..]
            .iter()
            .position(|&b| b == b'\n')
            .context("unterminated pickle line")?
            + start;
        *p = end + 1;
        String::from_utf8(data[start..end].to_vec()).context("pickle line utf8")
    };

    let result = loop {
        let op = *data.get(pos).context("unexpected EOF in pickle")?;
        pos += 1;
        match op {
            0x80 => {
                // PROTO
                let ver = *data.get(pos).context("pickle PROTO eof")?;
                pos += 1;
                ensure!(ver <= 4, "unsupported pickle protocol {ver}");
            }
            b'c' => {
                // GLOBAL
                let module = read_line(&mut pos)?;
                let name = read_line(&mut pos)?;
                stack.push(PklVal::Global(module, name));
            }
            b'}' => stack.push(PklVal::Dict(BTreeMap::new())),
            b')' => stack.push(PklVal::Tuple(Vec::new())),
            b'(' => marks.push(stack.len()),
            b't' => {
                let m = marks.pop().context("pickle TUPLE missing mark")?;
                let items = stack.split_off(m);
                stack.push(PklVal::Tuple(items));
            }
            0x85 => {
                let a = stack.pop().context("pickle TUPLE1 underflow")?;
                stack.push(PklVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().context("pickle TUPLE2 underflow")?;
                let a = stack.pop().context("pickle TUPLE2 underflow")?;
                stack.push(PklVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().context("pickle TUPLE3 underflow")?;
                let b = stack.pop().context("pickle TUPLE3 underflow")?;
                let a = stack.pop().context("pickle TUPLE3 underflow")?;
                stack.push(PklVal::Tuple(vec![a, b, c]));
            }
            b'J' => {
                let s = data.get(pos..pos + 4).context("pickle BININT oob")?;
                pos += 4;
                stack.push(PklVal::Int(
                    i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64
                ));
            }
            b'K' => {
                let v = *data.get(pos).context("pickle BININT1 oob")?;
                pos += 1;
                stack.push(PklVal::Int(v as i64));
            }
            b'M' => {
                let v = read_u16_le(data, pos)?;
                pos += 2;
                stack.push(PklVal::Int(v as i64));
            }
            0x88 => stack.push(PklVal::Bool(true)),
            0x89 => stack.push(PklVal::Bool(false)),
            b'N' => stack.push(PklVal::None),
            b'X' => {
                let len = read_u32_le(data, pos)? as usize;
                pos += 4;
                let s = data.get(pos..pos + len).context("pickle BINUNICODE oob")?;
                pos += len;
                stack.push(PklVal::Str(
                    String::from_utf8(s.to_vec()).context("pickle BINUNICODE utf8")?,
                ));
            }
            b'q' => {
                let idx = *data.get(pos).context("pickle BINPUT oob")? as u32;
                pos += 1;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            b'r' => {
                let idx = read_u32_le(data, pos)?;
                pos += 4;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            b'h' => {
                let idx = *data.get(pos).context("pickle BINGET oob")? as u32;
                pos += 1;
                let v = memo.get(&idx).cloned().context("pickle BINGET missing")?;
                stack.push(v);
            }
            b'j' => {
                let idx = read_u32_le(data, pos)?;
                pos += 4;
                let v = memo
                    .get(&idx)
                    .cloned()
                    .context("pickle LONG_BINGET missing")?;
                stack.push(v);
            }
            b'Q' => {
                // BINPERSID: ("storage", Global(_, dtype), key, location, numel)
                let pid = stack.pop().context("pickle BINPERSID underflow")?;
                if let PklVal::Tuple(items) = pid
                    && items.len() >= 3
                    && let PklVal::Global(_, dtype) = &items[1]
                    && let PklVal::Str(key) = &items[2]
                {
                    stack.push(PklVal::Storage {
                        dtype: dtype.clone(),
                        key: key.clone(),
                    });
                } else {
                    stack.push(PklVal::None);
                }
            }
            b'R' => {
                let args = stack.pop().context("pickle REDUCE args underflow")?;
                let func = stack.pop().context("pickle REDUCE func underflow")?;
                let PklVal::Tuple(arg_list) = args else {
                    stack.push(PklVal::None);
                    continue;
                };
                match func {
                    PklVal::Global(_, name) if name == "OrderedDict" => {
                        stack.push(PklVal::Dict(BTreeMap::new()));
                    }
                    PklVal::Global(_, name) if name == "_rebuild_tensor_v2" => {
                        if arg_list.len() >= 3
                            && let PklVal::Storage { dtype, key } = &arg_list[0]
                            && let PklVal::Int(off) = arg_list[1]
                            && let PklVal::Tuple(sz) = &arg_list[2]
                        {
                            let mut shape = Vec::with_capacity(sz.len());
                            for d in sz {
                                if let PklVal::Int(v) = *d {
                                    shape.push(v.max(0) as usize);
                                }
                            }
                            stack.push(PklVal::Tensor(PytTensorEntry {
                                storage_key: key.clone(),
                                dtype: dtype.clone(),
                                offset_elems: off.max(0) as usize,
                                shape,
                            }));
                        } else {
                            stack.push(PklVal::None);
                        }
                    }
                    PklVal::Global(_, name) if name == "_rebuild_parameter" => {
                        stack.push(arg_list.into_iter().next().unwrap_or(PklVal::None));
                    }
                    _ => stack.push(PklVal::None),
                }
            }
            b's' => {
                let val = stack.pop().context("pickle SETITEM val")?;
                let key = stack.pop().context("pickle SETITEM key")?;
                if let (Some(PklVal::Dict(d)), PklVal::Str(k)) = (stack.last_mut(), key) {
                    d.insert(k, val);
                }
            }
            b'u' => {
                let m = marks.pop().context("pickle SETITEMS missing mark")?;
                let items = stack.split_off(m);
                if let Some(PklVal::Dict(d)) = stack.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        if let PklVal::Str(ks) = k {
                            d.insert(ks, v);
                        }
                    }
                }
            }
            b'b' => {
                // BUILD (ignore state for OrderedDict)
                let _ = stack.pop();
            }
            b'.' => {
                break stack.pop().context("pickle STOP empty stack")?;
            }
            other => {
                anyhow::bail!(
                    "unsupported pickle opcode 0x{other:02x} at byte {}",
                    pos - 1
                );
            }
        }
    };

    let PklVal::Dict(dict) = result else {
        anyhow::bail!("expected top-level dict in PyTorch state_dict");
    };
    let mut tensors = BTreeMap::new();
    for (k, v) in dict {
        if let PklVal::Tensor(t) = v {
            tensors.insert(k, t);
        }
    }
    Ok(tensors)
}

impl PytZipReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let entries = parse_zip_store_entries(&mut file)?;
        let pkl_name = entries
            .keys()
            .find(|k| k.ends_with("/data.pkl") || k.as_str() == "data.pkl")
            .cloned()
            .context("data.pkl not found in .pyt archive")?;
        let prefix = pkl_name.strip_suffix("data.pkl").unwrap_or("").to_string();
        let bo_name = format!("{prefix}byteorder");
        if let Some(bo_entry) = entries.get(&bo_name) {
            ensure!(bo_entry.method == 0, "compressed byteorder unsupported");
            file.seek(SeekFrom::Start(bo_entry.data_offset))?;
            let mut bo = vec![0u8; bo_entry.size as usize];
            file.read_exact(&mut bo)?;
            ensure!(
                bo.trim_ascii() == b"little",
                "only little-endian .pyt checkpoints are supported"
            );
        }
        let pkl_entry = entries
            .get(&pkl_name)
            .cloned()
            .context("missing data.pkl entry")?;
        ensure!(pkl_entry.method == 0, "compressed data.pkl unsupported");
        file.seek(SeekFrom::Start(pkl_entry.data_offset))?;
        let mut pkl_bytes = vec![0u8; pkl_entry.size as usize];
        file.read_exact(&mut pkl_bytes)?;
        let tensors = parse_pytorch_pickle_v2(&pkl_bytes)?;
        Ok(Self {
            file,
            prefix,
            entries,
            tensors,
        })
    }

    fn read_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor '{name}' in .pyt"))?
            .clone();
        ensure!(
            meta.dtype == "FloatStorage",
            "unsupported dtype '{}' for '{name}' (expected FloatStorage)",
            meta.dtype
        );
        let entry_name = format!("{}data/{}", self.prefix, meta.storage_key);
        let entry = self
            .entries
            .get(&entry_name)
            .with_context(|| format!("missing zip storage '{entry_name}'"))?;
        ensure!(
            entry.method == 0,
            "compressed zip storage '{entry_name}' unsupported"
        );
        let numel: usize = meta.shape.iter().product();
        let byte_off = entry.data_offset + (meta.offset_elems as u64) * 4;
        let byte_len = numel * 4;
        ensure!(
            byte_off + byte_len as u64 <= entry.data_offset + entry.size,
            "storage read out of bounds for '{name}'"
        );
        self.file.seek(SeekFrom::Start(byte_off))?;
        let mut raw = vec![0u8; byte_len];
        self.file.read_exact(&mut raw)?;
        let mut vals = Vec::with_capacity(numel);
        for &chunk in raw.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        Ok((vals, meta.shape))
    }

    fn read_wn_conv1d(
        &mut self,
        prefix: &str,
        kernel: usize,
        dilation: usize,
        pad: usize,
        with_bias: bool,
    ) -> Result<Conv1dWeights> {
        let (g, _) = self.read_f32(&format!("{prefix}.weight_g"))?;
        let (v, v_shape) = self.read_f32(&format!("{prefix}.weight_v"))?;
        ensure!(v_shape.len() == 3, "expected 3D weight_v for {prefix}");
        let (out_c, in_c, k) = (v_shape[0], v_shape[1], v_shape[2]);
        ensure!(k == kernel, "kernel mismatch for {prefix}: {k} != {kernel}");
        let weight = weight_norm_combine(&g, &v, out_c, in_c * k)?;
        let bias = if with_bias {
            Some(self.read_f32(&format!("{prefix}.bias"))?.0)
        } else {
            None
        };
        Ok(Conv1dWeights {
            out_c,
            in_c,
            kernel: k,
            dilation,
            pad,
            weight,
            bias,
        })
    }

    fn read_wn_conv_t1d(&mut self, prefix: &str, stride: usize) -> Result<ConvTranspose1dWeights> {
        let (g, _) = self.read_f32(&format!("{prefix}.weight_g"))?;
        let (v, v_shape) = self.read_f32(&format!("{prefix}.weight_v"))?;
        ensure!(v_shape.len() == 3, "expected 3D weight_v for {prefix}");
        let (in_c, out_c, k) = (v_shape[0], v_shape[1], v_shape[2]);
        let weight = weight_norm_combine(&g, &v, in_c, out_c * k)?;
        let bias = self.read_f32(&format!("{prefix}.bias"))?.0;
        Ok(ConvTranspose1dWeights {
            in_c,
            out_c,
            kernel: k,
            stride,
            pad: stride.div_ceil(2),
            weight,
            bias,
        })
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact `SnakeBeta` activation: `x + (1 / (exp(beta) + 1e-9)) * sin(x * exp(alpha))^2`.
#[inline]
pub fn snake_beta_scalar(x: f32, alpha_log: f32, beta_log: f32) -> f32 {
    let a = alpha_log.exp();
    let b = beta_log.exp();
    let s = (x * a).sin();
    x + (1.0 / (b + SNAKE_EPS)) * (s * s)
}

fn snake_beta_cpu(
    x: &mut [f32],
    batch: usize,
    channels: usize,
    len: usize,
    act: &SnakeBetaWeights,
) {
    for b in 0..batch {
        for c in 0..channels {
            let a = act.alpha[c];
            let be = act.beta[c];
            let off = (b * channels + c) * len;
            for t in 0..len {
                x[off + t] = snake_beta_scalar(x[off + t], a, be);
            }
        }
    }
}

fn layernorm_cpu(x: &[f32], rows: usize, cols: usize, gamma: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = (row[c] - mean) * inv * gamma[c];
        }
    }
    out
}

fn linear_cpu(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    crate::kernels::cpu_dense::linear(x, w, b, &mut out, out_dim, in_dim);
    out
}

fn build_earvae_rope_tables(seq_len: usize, rot_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos_tab = vec![1.0f32; seq_len * rot_dim];
    let mut sin_tab = vec![0.0f32; seq_len * rot_dim];
    for t in 0..seq_len {
        for j in 0..half {
            let inv_freq = 1.0 / 10000.0f32.powf((2 * j) as f32 / rot_dim as f32);
            let angle = t as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos_tab[t * rot_dim + j] = c;
            cos_tab[t * rot_dim + half + j] = c;
            sin_tab[t * rot_dim + j] = s;
            sin_tab[t * rot_dim + half + j] = s;
        }
    }
    (cos_tab, sin_tab)
}

#[allow(clippy::too_many_arguments)]
fn apply_rotate_half_rope_cpu(
    x: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rot_dim: usize,
) {
    let half = rot_dim / 2;
    for b in 0..batch {
        for t in 0..seq_len {
            let cs = &cos_tab[t * rot_dim..(t + 1) * rot_dim];
            let sn = &sin_tab[t * rot_dim..(t + 1) * rot_dim];
            for h in 0..num_heads {
                let base = ((b * seq_len + t) * num_heads + h) * head_dim;
                for j in 0..half {
                    let x1 = x[base + j];
                    let x2 = x[base + half + j];
                    x[base + j] = x1 * cs[j] - x2 * sn[j];
                    x[base + half + j] = x2 * cs[half + j] + x1 * sn[half + j];
                }
            }
        }
    }
}

fn bidirectional_mha_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let dim = num_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; batch * seq_len * dim];
    for b in 0..batch {
        for qi in 0..seq_len {
            for h in 0..num_heads {
                let qb = (b * seq_len + qi) * dim + h * head_dim;
                let mut scores = vec![0.0f32; seq_len];
                let mut mx = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kb = (b * seq_len + ki) * dim + h * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[qb + d] * k[kb + d];
                    }
                    *sc = dot * scale;
                    mx = mx.max(*sc);
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum_e += *sc;
                }
                let inv = 1.0 / sum_e.max(1e-30);
                for (ki, &p) in scores.iter().enumerate() {
                    let vb = (b * seq_len + ki) * dim + h * head_dim;
                    let w = p * inv;
                    for d in 0..head_dim {
                        out[qb + d] += w * v[vb + d];
                    }
                }
            }
        }
    }
    out
}

fn conv1d_cpu(x: &[f32], batch: usize, len: usize, conv: &Conv1dWeights) -> Vec<f32> {
    let (oc, ic, k, dil, pad) = (conv.out_c, conv.in_c, conv.kernel, conv.dilation, conv.pad);
    let out_len = len + 2 * pad - dil * (k - 1);
    let mut out = vec![0.0f32; batch * oc * out_len];
    for b in 0..batch {
        for o in 0..oc {
            let bias = conv.bias.as_ref().map_or(0.0, |bv| bv[o]);
            for ot in 0..out_len {
                let mut acc = bias;
                for i in 0..ic {
                    for dk in 0..k {
                        let it = ot as isize + (dk * dil) as isize - pad as isize;
                        if it >= 0 && it < len as isize {
                            let x_idx = (b * ic + i) * len + it as usize;
                            let w_idx = (o * ic + i) * k + dk;
                            acc += x[x_idx] * conv.weight[w_idx];
                        }
                    }
                }
                out[(b * oc + o) * out_len + ot] = acc;
            }
        }
    }
    out
}

fn conv_transpose1d_cpu(
    x: &[f32],
    batch: usize,
    len: usize,
    conv: &ConvTranspose1dWeights,
) -> (Vec<f32>, usize) {
    let (ic, oc, k, stride, pad) = (conv.in_c, conv.out_c, conv.kernel, conv.stride, conv.pad);
    let out_len = ((len - 1) * stride + k) - 2 * pad;
    let mut out = vec![0.0f32; batch * oc * out_len];
    for b in 0..batch {
        for (o, &bias) in conv.bias.iter().enumerate().take(oc) {
            let base = (b * oc + o) * out_len;
            out[base..base + out_len].fill(bias);
        }
        for i in 0..ic {
            for it in 0..len {
                let xv = x[(b * ic + i) * len + it];
                for o in 0..oc {
                    let w_base = (i * oc + o) * k;
                    let o_base = (b * oc + o) * out_len;
                    for dk in 0..k {
                        let ot = (it * stride + dk) as isize - pad as isize;
                        if ot >= 0 && ot < out_len as isize {
                            out[o_base + ot as usize] += xv * conv.weight[w_base + dk];
                        }
                    }
                }
            }
        }
    }
    (out, out_len)
}

// ---------------------------------------------------------------------------
// CubeCL GPU kernels & GpuEarVaeDecoder
// ---------------------------------------------------------------------------

fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

#[cube(launch_unchecked)]
fn earvae_denorm_kernel(
    inp: &[f32],
    mean: &[f32],
    std: &[f32],
    out: &mut [f32],
    total: u32,
    dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (dim as usize);
        out[idx] = inp[idx] * std[c] + mean[c];
    }
}

#[cube(launch_unchecked)]
fn earvae_layernorm_kernel(
    x: &[f32],
    gamma: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    eps: f32,
) {
    let r = CUBE_POS_X as usize;
    if r < (rows as usize) && UNIT_POS_X == 0u32 {
        let c_u = cols as usize;
        let off = r * c_u;
        let mut sum = 0.0f32;
        for c in 0..c_u {
            sum += x[off + c];
        }
        let mean = sum / f32::cast_from(cols);
        let mut var = 0.0f32;
        for c in 0..c_u {
            let d = x[off + c] - mean;
            var += d * d;
        }
        let inv = 1.0f32 / f32::sqrt(var / f32::cast_from(cols) + eps);
        for c in 0..c_u {
            out[off + c] = (x[off + c] - mean) * inv * gamma[c];
        }
    }
}

#[cube(launch_unchecked)]
fn earvae_linear_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    #[comptime] use_bias: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (rows as usize) * (out_dim as usize);
    if idx < total {
        let od = out_dim as usize;
        let id = in_dim as usize;
        let r = idx / od;
        let o = idx % od;
        let mut acc = 0.0f32;
        if use_bias {
            acc = bias[o];
        }
        for i in 0..id {
            acc += x[r * id + i] * w[o * id + i];
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_rope_mha_kernel(
    qkv: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    out: &mut [f32],
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    scale: f32,
) {
    let bt = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let s = seq_len as usize;
    let nh = num_heads as usize;
    let hd = head_dim as usize;
    let rd = rot_dim as usize;
    let half = rd / 2usize;
    let dim = nh * hd;
    if bt < (batch as usize) * s && h < nh && UNIT_POS_X == 0u32 {
        let b = bt / s;
        let qi = bt % s;
        let q_base = (b * s + qi) * 3usize * dim + h * hd;

        // Compute rotated q into local buffer (head_dim <= 64)
        let mut q_rot = Array::<f32>::new(64usize);
        for d in 0..hd {
            q_rot[d] = qkv[q_base + d];
        }
        for j in 0..half {
            let x1 = q_rot[j];
            let x2 = q_rot[half + j];
            let c = cos_tab[qi * rd + j];
            let sn = sin_tab[qi * rd + j];
            q_rot[j] = x1 * c - x2 * sn;
            q_rot[half + j] = x2 * c + x1 * sn;
        }

        // Pass 1: max logit
        let mut m_max = f32::new(-1.0e30);
        for ki in 0..s {
            let k_base = (b * s + ki) * 3usize * dim + dim + h * hd;
            let mut dot = 0.0f32;
            for j in 0..half {
                let k1 = qkv[k_base + j];
                let k2 = qkv[k_base + half + j];
                let c = cos_tab[ki * rd + j];
                let sn = sin_tab[ki * rd + j];
                dot += q_rot[j] * (k1 * c - k2 * sn);
                dot += q_rot[half + j] * (k2 * c + k1 * sn);
            }
            for d in rd..hd {
                dot += q_rot[d] * qkv[k_base + d];
            }
            let sc = dot * scale;
            if ki == 0usize || sc > m_max {
                m_max = sc;
            }
        }
        // Pass 2: sum & output
        let mut sum_e = 0.0f32;
        let out_base = (b * s + qi) * dim + h * hd;
        for d in 0..hd {
            out[out_base + d] = 0.0f32;
        }
        for ki in 0..s {
            let k_base = (b * s + ki) * 3usize * dim + dim + h * hd;
            let v_base = (b * s + ki) * 3usize * dim + 2usize * dim + h * hd;
            let mut dot = 0.0f32;
            for j in 0..half {
                let k1 = qkv[k_base + j];
                let k2 = qkv[k_base + half + j];
                let c = cos_tab[ki * rd + j];
                let sn = sin_tab[ki * rd + j];
                dot += q_rot[j] * (k1 * c - k2 * sn);
                dot += q_rot[half + j] * (k2 * c + k1 * sn);
            }
            for d in rd..hd {
                dot += q_rot[d] * qkv[k_base + d];
            }
            let p = f32::exp(dot * scale - m_max);
            sum_e += p;
            for d in 0..hd {
                out[out_base + d] += p * qkv[v_base + d];
            }
        }
        let inv = 1.0f32 / f32::max(sum_e, 1.0e-30f32);
        for d in 0..hd {
            out[out_base + d] *= inv;
        }
    }
}

#[cube(launch_unchecked)]
fn earvae_glu_silu_kernel(proj: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let r = idx / d;
        let j = idx % d;
        let xv = proj[r * 2usize * d + j];
        let gv = proj[r * 2usize * d + d + j];
        out[idx] = xv * (gv / (1.0f32 + f32::exp(-gv)));
    }
}

#[cube(launch_unchecked)]
fn earvae_add_kernel(dst: &mut [f32], src: &[f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] += src[idx];
    }
}

#[cube(launch_unchecked)]
fn earvae_transpose_btd_to_bdt_kernel(
    inp: &[f32],
    out: &mut [f32],
    total: u32,
    dim: u32,
    frames: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let f = frames as usize;
        let d = dim as usize;
        let t = idx % f;
        let r = idx / f;
        let c = r % d;
        let b = r / d;
        out[idx] = inp[(b * f + t) * d + c];
    }
}

#[cube(launch_unchecked)]
fn earvae_snake_beta_kernel(
    inp: &[f32],
    exp_alpha: &[f32],
    inv_exp_beta: &[f32],
    out: &mut [f32],
    total: u32,
    channels: u32,
    len: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let l = len as usize;
        let c = (idx / l) % (channels as usize);
        let x = inp[idx];
        let s = f32::sin(x * exp_alpha[c]);
        out[idx] = x + inv_exp_beta[c] * (s * s);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_conv1d_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
    in_c: u32,
    len: u32,
    out_len: u32,
    kernel: u32,
    dilation: u32,
    pad: u32,
    #[comptime] use_bias: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ol = out_len as usize;
        let l = len as usize;
        let oc = out_c as usize;
        let ic = in_c as usize;
        let k = kernel as usize;
        let dil = dilation as usize;
        let p = pad as i32;
        let ot = idx % ol;
        let r = idx / ol;
        let o = r % oc;
        let b = r / oc;

        let mut acc = 0.0f32;
        if use_bias {
            acc = bias[o];
        }
        for i in 0..ic {
            for dk in 0..k {
                let it = ot as i32 + (dk * dil) as i32 - p;
                if it >= 0 && it < (l as i32) {
                    acc += x[(b * ic + i) * l + (it as usize)] * w[(o * ic + i) * k + dk];
                }
            }
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_conv_transpose1d_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    in_c: u32,
    out_c: u32,
    len: u32,
    out_len: u32,
    kernel: u32,
    stride: u32,
    pad: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ol = out_len as usize;
        let l = len as usize;
        let oc = out_c as usize;
        let ic = in_c as usize;
        let k = kernel as usize;
        let st = stride as usize;
        let p = pad as usize;
        let ot = idx % ol;
        let r = idx / ol;
        let o = r % oc;
        let b = r / oc;

        let mut acc = bias[o];
        let ot_p = ot + p;
        for dk in 0..k {
            if ot_p >= dk {
                let num = ot_p - dk;
                if num.is_multiple_of(st) {
                    let it = num / st;
                    if it < l {
                        for i in 0..ic {
                            acc += x[(b * ic + i) * l + it] * w[(i * oc + o) * k + dk];
                        }
                    }
                }
            }
        }
        out[idx] = acc;
    }
}

struct GpuSnake {
    exp_alpha: GpuBuffer,
    inv_exp_beta: GpuBuffer,
}

struct GpuConv1d {
    w: GpuBuffer,
    b: Option<GpuBuffer>,
    out_c: usize,
    in_c: usize,
    kernel: usize,
    dilation: usize,
    pad: usize,
}

struct GpuConvT1d {
    w: GpuBuffer,
    b: GpuBuffer,
    in_c: usize,
    out_c: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
}

struct GpuResUnit {
    act: GpuSnake,
    conv1: GpuConv1d,
    conv2: GpuConv1d,
}

struct GpuDecBlock {
    act: GpuSnake,
    upsample: GpuConvT1d,
    res_units: Vec<GpuResUnit>,
}

struct GpuTrLayer {
    pre_norm_gamma: GpuBuffer,
    to_qkv: GpuBuffer,
    to_out: GpuBuffer,
    ff_norm_gamma: GpuBuffer,
    ff_proj_w: GpuBuffer,
    ff_proj_b: GpuBuffer,
    ff_proj_b_host: Vec<f32>,
    ff_out_w: GpuBuffer,
    ff_out_b: GpuBuffer,
    ff_out_b_host: Vec<f32>,
}

/// GPU-accelerated `earlab/EAR_VAE` 44.1 kHz stereo audio decoder.
pub struct GpuEarVaeDecoder {
    pub dev: Arc<Device>,
    pub config: EarVaeConfig,
    pub npu: Option<Arc<crate::npu::NpuSession>>,
    mean: GpuBuffer,
    std: GpuBuffer,
    tr_layers: Vec<GpuTrLayer>,
    conv_in: GpuConv1d,
    blocks: Vec<GpuDecBlock>,
    final_act: GpuSnake,
    conv_out: GpuConv1d,
}

impl GpuEarVaeDecoder {
    /// Attach an optional NPU session so transformer linear projections can run on the `Audio` lane.
    pub fn with_npu_session(mut self, npu: Option<Arc<crate::npu::NpuSession>>) -> Self {
        self.npu = npu;
        self
    }

    pub fn from_host(dev: Arc<Device>, cpu: &EarVaeDecoder) -> Self {
        let up_c1 = |c: &Conv1dWeights| GpuConv1d {
            w: dev.create_f32(&c.weight),
            b: c.bias.as_deref().map(|b| dev.create_f32(b)),
            out_c: c.out_c,
            in_c: c.in_c,
            kernel: c.kernel,
            dilation: c.dilation,
            pad: c.pad,
        };
        let up_sn = |s: &SnakeBetaWeights| {
            let exp_a: Vec<f32> = s.alpha.iter().map(|&a| a.exp()).collect();
            let inv_b: Vec<f32> = s.beta.iter().map(|&b| 1.0 / (b.exp() + 1.0e-9)).collect();
            GpuSnake {
                exp_alpha: dev.create_f32(&exp_a),
                inv_exp_beta: dev.create_f32(&inv_b),
            }
        };
        let tr_layers = cpu
            .weights
            .transformer_layers
            .iter()
            .map(|l| GpuTrLayer {
                pre_norm_gamma: dev.create_f32(&l.pre_norm_gamma),
                to_qkv: dev.create_f32(&l.to_qkv),
                to_out: dev.create_f32(&l.to_out),
                ff_norm_gamma: dev.create_f32(&l.ff_norm_gamma),
                ff_proj_w: dev.create_f32(&l.ff_proj_w),
                ff_proj_b: dev.create_f32(&l.ff_proj_b),
                ff_proj_b_host: l.ff_proj_b.clone(),
                ff_out_w: dev.create_f32(&l.ff_out_w),
                ff_out_b: dev.create_f32(&l.ff_out_b),
                ff_out_b_host: l.ff_out_b.clone(),
            })
            .collect();
        let blocks = cpu
            .weights
            .blocks
            .iter()
            .map(|b| GpuDecBlock {
                act: up_sn(&b.act),
                upsample: GpuConvT1d {
                    w: dev.create_f32(&b.upsample.weight),
                    b: dev.create_f32(&b.upsample.bias),
                    in_c: b.upsample.in_c,
                    out_c: b.upsample.out_c,
                    kernel: b.upsample.kernel,
                    stride: b.upsample.stride,
                    pad: b.upsample.pad,
                },
                res_units: b
                    .res_units
                    .iter()
                    .map(|ru| GpuResUnit {
                        act: up_sn(&ru.act),
                        conv1: up_c1(&ru.conv1),
                        conv2: up_c1(&ru.conv2),
                    })
                    .collect(),
            })
            .collect();
        Self {
            mean: dev.create_f32(&cpu.weights.mean),
            std: dev.create_f32(&cpu.weights.std),
            tr_layers,
            conv_in: up_c1(&cpu.weights.conv_in),
            blocks,
            final_act: up_sn(&cpu.weights.final_act),
            conv_out: up_c1(&cpu.weights.conv_out),
            dev,
            config: cpu.config.clone(),
            npu: None,
        }
    }

    fn snake(
        &self,
        inp: &GpuBuffer,
        act: &GpuSnake,
        batch: usize,
        c: usize,
        len: usize,
    ) -> GpuBuffer {
        let total = batch * c * len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            earvae_snake_beta_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                act.exp_alpha.as_arg(),
                act.inv_exp_beta.as_arg(),
                out.as_arg(),
                total as u32,
                c as u32,
                len as u32,
            );
        }
        self.dev.record_launch();
        out
    }

    fn conv1d(
        &self,
        inp: &GpuBuffer,
        c: &GpuConv1d,
        batch: usize,
        len: usize,
    ) -> (GpuBuffer, usize) {
        let out_len = len + 2 * c.pad - c.dilation * (c.kernel - 1);
        let total = batch * c.out_c * out_len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        let dummy = c.b.as_ref().unwrap_or(inp);
        unsafe {
            earvae_conv1d_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                c.w.as_arg(),
                dummy.as_arg(),
                out.as_arg(),
                total as u32,
                c.out_c as u32,
                c.in_c as u32,
                len as u32,
                out_len as u32,
                c.kernel as u32,
                c.dilation as u32,
                c.pad as u32,
                c.b.is_some(),
            );
        }
        self.dev.record_launch();
        (out, out_len)
    }

    fn conv_t1d(
        &self,
        inp: &GpuBuffer,
        c: &GpuConvT1d,
        batch: usize,
        len: usize,
    ) -> (GpuBuffer, usize) {
        let out_len = ((len - 1) * c.stride + c.kernel) - 2 * c.pad;
        let total = batch * c.out_c * out_len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            earvae_conv_transpose1d_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                c.w.as_arg(),
                c.b.as_arg(),
                out.as_arg(),
                total as u32,
                c.in_c as u32,
                c.out_c as u32,
                len as u32,
                out_len as u32,
                c.kernel as u32,
                c.stride as u32,
                c.pad as u32,
            );
        }
        self.dev.record_launch();
        (out, out_len)
    }

    fn linear(
        &self,
        x: &GpuBuffer,
        w: &GpuBuffer,
        b: Option<&GpuBuffer>,
        b_host: Option<&[f32]>,
        rows: usize,
        od: usize,
        id: usize,
    ) -> GpuBuffer {
        if let Some(ref session) = self.npu
            && rows >= 16
            && session.supports_f16_gemm()
            && crate::npu::lane::can_dispatch_lane(
                session,
                crate::npu::lane::NpuLaneKind::Audio,
                crate::core::DType::F16,
            )
            && let Ok(x_h) = self.dev.read_f32(x)
            && x_h.len() == rows * id
        {
            // Cache transposed [K, N] FP16 weight inside NpuSession instead of reading & transposing every call.
            let w_key = (w as *const GpuBuffer as usize as u64)
                ^ ((od as u64).rotate_left(17))
                ^ ((id as u64).rotate_left(37));
            let expected_bytes = (od as u64).saturating_mul(id as u64).saturating_mul(2);
            let w_kn_opt = session
                .get_or_pin_f16_object(crate::objects::ObjectId(w_key), expected_bytes, || {
                    let w_h = self.dev.read_f32(w).map_err(|e| e.to_string())?;
                    if w_h.len() != od * id {
                        return Err("ear_vae weight length mismatch".into());
                    }
                    let mut w_kn = vec![0u16; id * od];
                    for r in 0..od {
                        for c in 0..id {
                            w_kn[c * od + r] = half::f16::from_f32(w_h[r * id + c]).to_bits();
                        }
                    }
                    Ok(w_kn)
                })
                .ok()
                .flatten();
            if let Some(w_kn) = w_kn_opt
                && let Some(mut y) = try_earvae_linear_npu(session, &x_h, &w_kn, rows, od, id)
            {
                if let Some(bias) = b_host
                    && bias.len() == od
                {
                    for row in y.chunks_exact_mut(od) {
                        for (dst, &bv) in row.iter_mut().zip(bias) {
                            *dst += bv;
                        }
                    }
                } else if let Some(bias_buf) = b
                    && let Ok(bias) = self.dev.read_f32(bias_buf)
                    && bias.len() == od
                {
                    for row in y.chunks_exact_mut(od) {
                        for (dst, &bv) in row.iter_mut().zip(&bias) {
                            *dst += bv;
                        }
                    }
                }
                return self.dev.create_f32(&y);
            }
        }
        let total = rows * od;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        let dummy = b.unwrap_or(x);
        unsafe {
            earvae_linear_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                w.as_arg(),
                dummy.as_arg(),
                out.as_arg(),
                rows as u32,
                od as u32,
                id as u32,
                b.is_some(),
            );
        }
        self.dev.record_launch();
        out
    }

    /// Decode normalized audio latents `[B, A, latent_dim]` on GPU to `[B, io_channels, A * hop_size]`.
    pub fn decode_gpu(&self, latents: &[f32], batch: usize, frames: usize) -> Result<Vec<f32>> {
        let dim = self.config.latent_dim;
        ensure!(
            latents.len() == batch * frames * dim,
            "latents len mismatch"
        );
        let rows = batch * frames;
        let total_lat = rows * dim;
        let wg = self.dev.cube_dim_1d(256);
        let (lx, ly) = grid_2d(total_lat, wg);

        let inp = self.dev.create_f32(latents);
        let x = self.dev.empty_f32(total_lat);
        unsafe {
            earvae_denorm_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(lx, ly, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                self.mean.as_arg(),
                self.std.as_arg(),
                x.as_arg(),
                total_lat as u32,
                dim as u32,
            );
        }
        self.dev.record_launch();

        let hd = self.config.transformer_dim_heads;
        let nh = dim / hd;
        let rot_dim = self.config.rot_dim();
        let inner = dim * self.config.ff_mult;
        let (cos_h, sin_h) = build_earvae_rope_tables(frames, rot_dim);
        let cos_buf = self.dev.create_f32(&cos_h);
        let sin_buf = self.dev.create_f32(&sin_h);
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in &self.tr_layers {
            let xn = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_layernorm_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_arg(),
                    layer.pre_norm_gamma.as_arg(),
                    xn.as_arg(),
                    rows as u32,
                    dim as u32,
                    EAR_VAE_NORM_EPS,
                );
            }
            self.dev.record_launch();
            let qkv = self.linear(&xn, &layer.to_qkv, None, None, rows, 3 * dim, dim);
            let attn = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_rope_mha_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, nh as u32, 1),
                    CubeDim::new_1d(1),
                    qkv.as_arg(),
                    cos_buf.as_arg(),
                    sin_buf.as_arg(),
                    attn.as_arg(),
                    batch as u32,
                    frames as u32,
                    nh as u32,
                    hd as u32,
                    rot_dim as u32,
                    scale,
                );
            }
            self.dev.record_launch();
            let ao = self.linear(&attn, &layer.to_out, None, None, rows, dim, dim);
            unsafe {
                earvae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(lx, ly, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    ao.as_arg(),
                    total_lat as u32,
                );
            }
            self.dev.record_launch();

            let xf = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_layernorm_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_arg(),
                    layer.ff_norm_gamma.as_arg(),
                    xf.as_arg(),
                    rows as u32,
                    dim as u32,
                    EAR_VAE_NORM_EPS,
                );
            }
            self.dev.record_launch();
            let proj = self.linear(
                &xf,
                &layer.ff_proj_w,
                Some(&layer.ff_proj_b),
                Some(&layer.ff_proj_b_host),
                rows,
                2 * inner,
                dim,
            );
            let glu = self.dev.empty_f32(rows * inner);
            let (gx, gy) = grid_2d(rows * inner, wg);
            unsafe {
                earvae_glu_silu_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(wg),
                    proj.as_arg(),
                    glu.as_arg(),
                    (rows * inner) as u32,
                    inner as u32,
                );
            }
            self.dev.record_launch();
            let fo = self.linear(
                &glu,
                &layer.ff_out_w,
                Some(&layer.ff_out_b),
                Some(&layer.ff_out_b_host),
                rows,
                dim,
                inner,
            );
            unsafe {
                earvae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(lx, ly, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    fo.as_arg(),
                    total_lat as u32,
                );
            }
            self.dev.record_launch();
        }

        // Transpose `[B, A, dim]` -> `[B, dim, A]`
        let h0 = self.dev.empty_f32(total_lat);
        unsafe {
            earvae_transpose_btd_to_bdt_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(lx, ly, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                h0.as_arg(),
                total_lat as u32,
                dim as u32,
                frames as u32,
            );
        }
        self.dev.record_launch();

        let (mut h, mut cur_t) = self.conv1d(&h0, &self.conv_in, batch, frames);
        let mut cur_c = self.conv_in.out_c;
        for blk in &self.blocks {
            let sa = self.snake(&h, &blk.act, batch, cur_c, cur_t);
            let (up, next_t) = self.conv_t1d(&sa, &blk.upsample, batch, cur_t);
            h = up;
            cur_c = blk.upsample.out_c;
            cur_t = next_t;
            let total_h = batch * cur_c * cur_t;
            let (hx, hy) = grid_2d(total_h, wg);
            for ru in &blk.res_units {
                let r1 = self.snake(&h, &ru.act, batch, cur_c, cur_t);
                let (c1, _) = self.conv1d(&r1, &ru.conv1, batch, cur_t);
                let r2 = self.snake(&c1, &ru.act, batch, cur_c, cur_t);
                let (c2, _) = self.conv1d(&r2, &ru.conv2, batch, cur_t);
                unsafe {
                    earvae_add_kernel::launch_unchecked(
                        &self.dev.client,
                        CubeCount::Static(hx, hy, 1),
                        CubeDim::new_1d(wg),
                        h.as_arg(),
                        c2.as_arg(),
                        total_h as u32,
                    );
                }
                self.dev.record_launch();
            }
        }
        let fa = self.snake(&h, &self.final_act, batch, cur_c, cur_t);
        let (out, _) = self.conv1d(&fa, &self.conv_out, batch, cur_t);
        self.dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 ear_vae: {e}"))
    }
}

/// Optional NPU `Audio` co-processing lane helper for EAR_VAE linear projections.
/// Returns `None` when NPU is unavailable or throttled so callers fall back cleanly to GPU.
pub fn try_earvae_linear_npu(
    session: &crate::npu::NpuSession,
    x_f32: &[f32],
    w_kn_f16: &[u16],
    batch: usize,
    rows: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    crate::npu::lane::try_gemm_on_lane(
        session,
        crate::npu::lane::NpuLaneKind::Audio,
        x_f32,
        w_kn_f16,
        batch,
        rows,
        cols,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;

    const UPSTREAM_MODEL_CONFIG: &str = r#"{
      "transformer": {
        "depth": 2,
        "config": { "rotary_pos_emb": true, "dim_heads": 32 }
      },
      "encoder": {
        "config": {
          "in_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
          "strides": [2, 4, 4, 4, 8], "latent_dim": 128, "use_snake": true
        }
      },
      "decoder": {
        "config": {
          "out_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
          "strides": [2, 4, 4, 4, 8], "latent_dim": 64,
          "use_nearest_upsample": false, "use_snake": true, "final_tanh": false
        }
      },
      "latent_dim": 64,
      "downsampling_ratio": 1024,
      "io_channels": 2
    }"#;

    #[test]
    fn parses_exact_upstream_ear_vae_config() {
        let cfg = EarVaeConfig::from_model_config_json(UPSTREAM_MODEL_CONFIG).unwrap();
        assert_eq!(cfg, EarVaeConfig::ear_vae_44k());
        assert_eq!(cfg.hop_size(), 1024);
        assert_eq!(cfg.rot_dim(), 32);
        assert_eq!(cfg.widths(), vec![128, 128, 256, 512, 1024, 2048]);
    }

    #[test]
    fn weight_norm_and_snake_beta_match_pytorch() {
        let w = weight_norm_combine(&[5.0], &[3.0, 4.0], 1, 2).unwrap();
        assert!((w[0] - 3.0).abs() < 1e-6);
        assert!((w[1] - 4.0).abs() < 1e-6);

        let y = snake_beta_scalar(0.5, 0.2, -0.3);
        let expected =
            0.5 + (1.0 / ((-0.3f32).exp() + SNAKE_EPS)) * ((0.5 * 0.2f32.exp()).sin().powi(2));
        assert!((y - expected).abs() < 1e-6);
    }

    #[test]
    fn loads_audio_latent_stats_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("audio_latent_stats.safetensors");
        let mut payload = Vec::with_capacity(512);
        for &v in &MAGI2_AUDIO_LATENT_MEAN {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &MAGI2_AUDIO_LATENT_STD {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = serde_json::to_vec(&serde_json::json!({
            "mean": { "dtype": "F32", "shape": [64], "data_offsets": [0, 256] },
            "std": { "dtype": "F32", "shape": [64], "data_offsets": [256, 512] }
        }))
        .unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr);
        raw.extend_from_slice(&payload);
        std::fs::write(&path, &raw).unwrap();
        let (m, s) = load_audio_latent_stats_safetensors(&path).unwrap();
        assert_eq!(m.len(), 64);
        assert_eq!(s.len(), 64);
        assert!((m[0] - MAGI2_AUDIO_LATENT_MEAN[0]).abs() < 1e-7);
        assert!((s[63] - MAGI2_AUDIO_LATENT_STD[63]).abs() < 1e-7);
    }

    #[test]
    fn ear_vae_synthetic_cpu_vs_gpu_parity() {
        let cfg = EarVaeConfig::tiny_for_test();
        let cpu = EarVaeDecoder::synthetic_for_test(cfg.clone(), 0x2026_1229).unwrap();
        let (batch, frames) = (1, 5);
        let latents: Vec<f32> = (0..batch * frames * cfg.latent_dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let cpu_wav = cpu.decode_cpu(&latents, batch, frames).unwrap();
        assert_eq!(
            cpu_wav.len(),
            batch * cfg.io_channels * frames * cfg.hop_size()
        );
        assert!(cpu_wav.iter().all(|v| v.is_finite()));
        assert!(cpu_wav.iter().any(|&v| v.abs() > 1e-4));

        let Some(dev) = try_test_device() else {
            return;
        };
        let gpu = GpuEarVaeDecoder::from_host(dev, &cpu);
        let gpu_wav = gpu.decode_gpu(&latents, batch, frames).unwrap();
        assert_eq!(gpu_wav.len(), cpu_wav.len());
        let mut max_diff = 0.0f32;
        for (i, (&cv, &gv)) in cpu_wav.iter().zip(gpu_wav.iter()).enumerate() {
            let d = (cv - gv).abs();
            max_diff = max_diff.max(d);
            assert!(
                d < 1e-4,
                "EAR_VAE CPU-vs-GPU mismatch at {i}: cpu={cv} gpu={gv} diff={d}"
            );
        }
        eprintln!("EAR_VAE synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
    }

    #[test]
    fn ear_vae_live_checkpoint_gpu_decode_when_staged() {
        let Ok(model_dir) = std::env::var("DUBU_MAGI2_EARVAE_DIR") else {
            return;
        };
        let Some(dev) = try_test_device() else {
            return;
        };
        let dir = Path::new(&model_dir);
        let cfg_str = std::fs::read_to_string(dir.join("model_config.json")).unwrap();
        let cfg = EarVaeConfig::from_model_config_json(&cfg_str).unwrap();
        let stats_path = dir.join("audio_latent_stats.safetensors");
        let stats_opt = stats_path.exists().then_some(stats_path.as_path());
        let pyt_path = dir.join("ear_vae_44k.pyt");

        let t_load = std::time::Instant::now();
        let cpu = EarVaeDecoder::load_pyt(&pyt_path, stats_opt, cfg.clone()).unwrap();
        let gpu = GpuEarVaeDecoder::from_host(dev, &cpu);
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // Decode 1 latent frame (1024 stereo samples) on CPU vs GPU for exact real-weight parity.
        let lat1: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let cpu_wav1 = cpu.decode_cpu(&lat1, 1, 1).unwrap();
        let t_g1 = std::time::Instant::now();
        let gpu_wav1 = gpu.decode_gpu(&lat1, 1, 1).unwrap();
        let g1_ms = t_g1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(gpu_wav1.len(), 2 * 1024);
        assert!(gpu_wav1.iter().all(|v| v.is_finite()));
        let max_diff = cpu_wav1
            .iter()
            .zip(&gpu_wav1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let min_v = gpu_wav1.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = gpu_wav1.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rms = (gpu_wav1.iter().map(|v| v * v).sum::<f32>() / gpu_wav1.len() as f32).sqrt();
        assert!(max_v > min_v, "decoded audio is degenerate constant");
        assert!(
            max_diff < 1e-3,
            "EAR_VAE real-weight CPU-vs-GPU diff={max_diff}"
        );
        eprintln!(
            "EAR_VAE-44k real [1,2,1024]: load={load_ms:.1}ms decode={g1_ms:.1}ms cpu_vs_gpu_diff={max_diff:.3e} min={min_v:.4} max={max_v:.4} rms={rms:.4}"
        );

        // Benchmark 8 latent frames (~0.186s stereo 44.1 kHz = 8192 samples/ch).
        let lat8: Vec<f32> = (0..8 * 64)
            .map(|i| ((i as f32) * 0.09).sin() * 0.4)
            .collect();
        let t_cold = std::time::Instant::now();
        let wav8 = gpu.decode_gpu(&lat8, 1, 8).unwrap();
        let cold8_ms = t_cold.elapsed().as_secs_f64() * 1e3;
        assert_eq!(wav8.len(), 2 * 8 * 1024);
        assert!(wav8.iter().all(|v| v.is_finite()));
        let min8 = wav8.iter().copied().fold(f32::INFINITY, f32::min);
        let max8 = wav8.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max8 > min8, "decoded 8-frame audio is degenerate");
        eprintln!("EAR_VAE-44k real [1,2,8192]: cold={cold8_ms:.1}ms min={min8:.4} max={max8:.4}");
    }
}
