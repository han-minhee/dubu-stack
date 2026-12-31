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

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::{read_safetensors_header, read_st_f32};

mod cpu;
mod gpu;
mod pytorch;
#[cfg(test)]
mod tests;

use crate::models::diffusion::gpu_ops::silu_f32 as silu;
pub use cpu::snake_beta_scalar;
use cpu::*;
pub use gpu::{GpuEarVaeDecoder, try_earvae_linear_npu};
use pytorch::PytZipReader;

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
