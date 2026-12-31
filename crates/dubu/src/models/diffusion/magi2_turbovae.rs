//! Native CPU & CubeCL GPU implementation of `sand-ai/MAGI-2-TurboVAED`.
//!
//! Matches upstream `SandAI-org/MAGI-2/inference/model/turbo_vaed.py`:
//! - 80-tensor 3D Conv ResNet decoder for Wan2.2 VAE 48-channel latents (`4×16×16`).
//! - Channel-wise affine-less RMSNorm (`eps = 1e-8` for `norm1`/`norm2`/final,
//!   `eps = 1e-6` for `norm3` shortcuts).
//! - Reversed block lists: `conv_in` (`48 -> 512`), `mid_block` (`3` resnets),
//!   `up_blocks[0..4]` (`512 -> 512 -> 256 -> 128 -> 64`) with `upsample3d`
//!   (temporal `time_conv` + frame-0 drop on first chunk, 2× spatial nearest-exact + 3×3 Conv2d)
//!   and `upsample2d` (`spatio_only`), final RMSNorm + SiLU + `conv_out` (`64 -> 12`),
//!   and exact `2×2` unpatchify (`c_patch = c * p * p + pw * p + ph`).
//! - Overlapping temporal sliding windows (`first_chunk_size = 7`, `step_size = 7`,
//!   1 latent frame / 4 pixel frames overlap).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

use crate::core::f32_to_f16_bits;
use crate::kernels::{Device, GpuBuffer, gemm};
use crate::models::diffusion::gpu_ops::{StTensorMeta, read_safetensors_header, read_st_f32};

/// Exact 48-channel Wan2.2 VAE latent mean hardcoded in `turbo_vaed.py`.
pub const WAN22_LATENT_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];

/// Exact 48-channel Wan2.2 VAE latent std hardcoded in `turbo_vaed.py`.
pub const WAN22_LATENT_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Architectural configuration matching `sand-ai/MAGI-2-TurboVAED/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2TurboVaedConfig {
    pub decoder_block_out_channels: Vec<usize>,
    pub decoder_causal: bool,
    pub latent_channels: usize,
    pub decoder_layers_per_block: Vec<usize>,
    pub out_channels: usize,
    pub patch_size: usize,
    pub patch_size_t: usize,
    pub resnet_norm_eps: f32,
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    pub decoder_spatio_only: Vec<bool>,
    pub decoder_is_dw_conv: Vec<bool>,
    pub decoder_dw_kernel_size: usize,
    pub spatial_compression_ratio: usize,
    pub temporal_compression_ratio: usize,
    pub first_chunk_size: usize,
    pub step_size: usize,
    pub use_unpatchify: bool,
}

impl Magi2TurboVaedConfig {
    /// Production `sand-ai/MAGI-2-TurboVAED` configuration (80 tensors, ~428 MB FP32).
    pub fn magi2_turbovae() -> Self {
        Self {
            decoder_block_out_channels: vec![64, 128, 256, 512],
            decoder_causal: false,
            latent_channels: 48,
            decoder_layers_per_block: vec![2, 2, 2, 3, 3],
            out_channels: 3,
            patch_size: 2,
            patch_size_t: 1,
            resnet_norm_eps: 1e-6,
            decoder_spatio_temporal_scaling: vec![false, true, true, true],
            decoder_spatio_only: vec![false, true, false, false],
            decoder_is_dw_conv: vec![false, false, false, false, false],
            decoder_dw_kernel_size: 5,
            spatial_compression_ratio: 16,
            temporal_compression_ratio: 4,
            first_chunk_size: 7,
            step_size: 7,
            use_unpatchify: true,
        }
    }

    /// Compact synthetic configuration exercising `conv_in`, `mid_block`,
    /// `upsample3d`, `upsample2d`, `conv_shortcut`, `conv_out`, and `2×2` unpatchify.
    pub fn tiny_for_test() -> Self {
        Self {
            decoder_block_out_channels: vec![4, 8],
            decoder_causal: false,
            latent_channels: 4,
            decoder_layers_per_block: vec![1, 1, 1],
            out_channels: 3,
            patch_size: 2,
            patch_size_t: 1,
            resnet_norm_eps: 1e-6,
            decoder_spatio_temporal_scaling: vec![true, true],
            decoder_spatio_only: vec![true, false],
            decoder_is_dw_conv: vec![false, false, false],
            decoder_dw_kernel_size: 3,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 2,
            first_chunk_size: 2,
            step_size: 2,
            use_unpatchify: true,
        }
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json).context("parse MAGI-2-TurboVAED config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.decoder_causal,
            "TurboVAED requires decoder_causal=false"
        );
        ensure!(self.patch_size == 2, "TurboVAED requires patch_size=2");
        ensure!(
            self.use_unpatchify,
            "native TurboVAED supports use_unpatchify=true"
        );
        let n = self.decoder_block_out_channels.len();
        ensure!(n >= 1, "decoder_block_out_channels cannot be empty");
        ensure!(
            self.decoder_layers_per_block.len() == n + 1,
            "decoder_layers_per_block len must be n_blocks + 1"
        );
        ensure!(
            self.decoder_spatio_temporal_scaling.len() == n && self.decoder_spatio_only.len() == n,
            "scaling/spatio_only length mismatch"
        );
        ensure!(
            self.first_chunk_size >= 1 && self.step_size >= 1,
            "chunk parameters must be >= 1"
        );
        Ok(())
    }

    /// Output pixel frames produced for `latent_frames` input latents.
    pub fn output_frames(&self, latent_frames: usize) -> usize {
        if latent_frames == 0 {
            return 0;
        }
        let n_t_up = self
            .decoder_spatio_temporal_scaling
            .iter()
            .zip(self.decoder_spatio_only.iter())
            .filter(|&(&sc, &so)| sc && !so)
            .count();
        let factor = 1usize << n_t_up;
        1 + (latent_frames - 1) * factor
    }
}

/// Header-only validation report for `sand-ai/MAGI-2-TurboVAED/model.safetensors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurboVaedHeaderReport {
    pub path: String,
    pub total_tensors: usize,
    pub has_conv_in: bool,
    pub has_conv_out: bool,
    pub mid_resnets: usize,
    pub up_blocks: usize,
}

#[derive(Debug, Clone)]
pub struct Conv3dWeights {
    pub out_c: usize,
    pub in_c: usize,
    pub kt: usize,
    pub kh: usize,
    pub kw: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Conv2dWeights {
    pub out_c: usize,
    pub in_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ResNet3dWeights {
    pub conv1: Conv3dWeights,
    pub conv2: Conv3dWeights,
    pub conv_shortcut: Option<Conv3dWeights>,
    pub use_relu_before_conv1: bool,
    pub norm3_eps: f32,
}

#[derive(Debug, Clone)]
pub struct WanResampleWeights {
    pub spatio_only: bool,
    pub resample_conv: Conv2dWeights,
    pub time_conv: Option<Conv3dWeights>,
}

#[derive(Debug, Clone)]
pub struct UpBlock3dWeights {
    pub conv_in: Option<ResNet3dWeights>,
    pub upsampler: Option<WanResampleWeights>,
    pub resnets: Vec<ResNet3dWeights>,
}

#[derive(Debug, Clone)]
pub struct TurboVaedWeights {
    pub conv_in: Conv3dWeights,
    pub mid_resnets: Vec<ResNet3dWeights>,
    pub up_blocks: Vec<UpBlock3dWeights>,
    pub conv_out: Conv3dWeights,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

fn load_conv3d(
    file: &mut File,
    base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    prefix: &str,
) -> Result<Conv3dWeights> {
    let w_name = format!("{prefix}.conv.weight");
    let b_name = format!("{prefix}.conv.bias");
    let meta = tensors
        .get(&w_name)
        .with_context(|| format!("missing tensor '{w_name}'"))?;
    ensure!(
        meta.shape.len() == 5,
        "expected 5D conv3d weight for {w_name}"
    );
    let weight = read_st_f32(file, base, tensors, &w_name)?;
    let bias = read_st_f32(file, base, tensors, &b_name)?;
    Ok(Conv3dWeights {
        out_c: meta.shape[0],
        in_c: meta.shape[1],
        kt: meta.shape[2],
        kh: meta.shape[3],
        kw: meta.shape[4],
        weight,
        bias,
    })
}

fn load_conv2d(
    file: &mut File,
    base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    prefix: &str,
) -> Result<Conv2dWeights> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let meta = tensors
        .get(&w_name)
        .with_context(|| format!("missing tensor '{w_name}'"))?;
    ensure!(
        meta.shape.len() == 4,
        "expected 4D conv2d weight for {w_name}"
    );
    let weight = read_st_f32(file, base, tensors, &w_name)?;
    let bias = read_st_f32(file, base, tensors, &b_name)?;
    Ok(Conv2dWeights {
        out_c: meta.shape[0],
        in_c: meta.shape[1],
        kh: meta.shape[2],
        kw: meta.shape[3],
        weight,
        bias,
    })
}

fn load_resnet3d(
    file: &mut File,
    base: u64,
    tensors: &BTreeMap<String, StTensorMeta>,
    prefix: &str,
    use_relu: bool,
    norm3_eps: f32,
) -> Result<ResNet3dWeights> {
    let conv1 = load_conv3d(file, base, tensors, &format!("{prefix}.conv1"))?;
    let conv2 = load_conv3d(file, base, tensors, &format!("{prefix}.conv2"))?;
    let sc_key = format!("{prefix}.conv_shortcut.conv.weight");
    let conv_shortcut = if tensors.contains_key(&sc_key) {
        Some(load_conv3d(
            file,
            base,
            tensors,
            &format!("{prefix}.conv_shortcut"),
        )?)
    } else {
        None
    };
    Ok(ResNet3dWeights {
        conv1,
        conv2,
        conv_shortcut,
        use_relu_before_conv1: use_relu,
        norm3_eps,
    })
}

/// CPU reference TurboVAED decoder.
#[derive(Debug, Clone)]
pub struct Magi2TurboVaed {
    pub config: Magi2TurboVaedConfig,
    pub weights: TurboVaedWeights,
}

impl Magi2TurboVaed {
    /// Inspect header metadata without reading tensor payloads.
    pub fn inspect_safetensors_header(path: &Path) -> Result<TurboVaedHeaderReport> {
        let (_, tensors) = read_safetensors_header(path)?;
        let mut mid = 0usize;
        let mut ups = 0usize;
        for k in tensors.keys() {
            if let Some(rest) = k.strip_prefix("decoder.mid_block.resnets.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                mid = mid.max(idx + 1);
            }
            if let Some(rest) = k.strip_prefix("decoder.up_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                ups = ups.max(idx + 1);
            }
        }
        Ok(TurboVaedHeaderReport {
            path: path.display().to_string(),
            total_tensors: tensors.len(),
            has_conv_in: tensors.contains_key("decoder.conv_in.conv.weight"),
            has_conv_out: tensors.contains_key("decoder.conv_out.conv.weight"),
            mid_resnets: mid,
            up_blocks: ups,
        })
    }

    /// Load weights (`F32`/`F16`/`BF16`) from `sand-ai/MAGI-2-TurboVAED/model.safetensors`.
    pub fn load_safetensors(path: &Path, config: Magi2TurboVaedConfig) -> Result<Self> {
        config.validate()?;
        let (base, tensors) = read_safetensors_header(path)?;
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;

        let block_ch: Vec<usize> = config
            .decoder_block_out_channels
            .iter()
            .copied()
            .rev()
            .collect();
        let scaling: Vec<bool> = config
            .decoder_spatio_temporal_scaling
            .iter()
            .copied()
            .rev()
            .collect();
        let spatio_only: Vec<bool> = config.decoder_spatio_only.iter().copied().rev().collect();
        let layers_per_block: Vec<usize> = config
            .decoder_layers_per_block
            .iter()
            .copied()
            .rev()
            .collect();

        let conv_in = load_conv3d(&mut file, base, &tensors, "decoder.conv_in")?;
        let mut mid_resnets = Vec::with_capacity(layers_per_block[0]);
        for i in 0..layers_per_block[0] {
            mid_resnets.push(load_resnet3d(
                &mut file,
                base,
                &tensors,
                &format!("decoder.mid_block.resnets.{i}"),
                false,
                config.resnet_norm_eps,
            )?);
        }

        let mut up_blocks = Vec::with_capacity(block_ch.len());
        let mut in_ch = block_ch[0];
        for i in 0..block_ch.len() {
            let out_ch = block_ch[i];
            let pfx = format!("decoder.up_blocks.{i}");
            let conv_in_blk = if in_ch != out_ch {
                Some(load_resnet3d(
                    &mut file,
                    base,
                    &tensors,
                    &format!("{pfx}.conv_in"),
                    false,
                    config.resnet_norm_eps,
                )?)
            } else {
                None
            };
            let upsampler = if scaling[i] {
                let resample_conv = load_conv2d(
                    &mut file,
                    base,
                    &tensors,
                    &format!("{pfx}.upsamplers.0.resample.1"),
                )?;
                let time_conv = if spatio_only[i] {
                    None
                } else {
                    Some(load_conv3d(
                        &mut file,
                        base,
                        &tensors,
                        &format!("{pfx}.upsamplers.0.time_conv"),
                    )?)
                };
                Some(WanResampleWeights {
                    spatio_only: spatio_only[i],
                    resample_conv,
                    time_conv,
                })
            } else {
                None
            };
            let mut resnets = Vec::with_capacity(layers_per_block[i + 1]);
            for j in 0..layers_per_block[i + 1] {
                resnets.push(load_resnet3d(
                    &mut file,
                    base,
                    &tensors,
                    &format!("{pfx}.resnets.{j}"),
                    scaling[i],
                    config.resnet_norm_eps,
                )?);
            }
            up_blocks.push(UpBlock3dWeights {
                conv_in: conv_in_blk,
                upsampler,
                resnets,
            });
            in_ch = out_ch;
        }

        let conv_out = load_conv3d(&mut file, base, &tensors, "decoder.conv_out")?;
        let mean = if config.latent_channels == 48 {
            WAN22_LATENT_MEAN.to_vec()
        } else {
            vec![0.0f32; config.latent_channels]
        };
        let std = if config.latent_channels == 48 {
            WAN22_LATENT_STD.to_vec()
        } else {
            vec![1.0f32; config.latent_channels]
        };

        Ok(Self {
            config,
            weights: TurboVaedWeights {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
                mean,
                std,
            },
        })
    }

    /// Generate a compact deterministic model for CPU-vs-GPU parity testing.
    pub fn synthetic_for_test(config: Magi2TurboVaedConfig, seed: u64) -> Result<Self> {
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
            fn mk3d(
                &mut self,
                out_c: usize,
                in_c: usize,
                kt: usize,
                kh: usize,
                kw: usize,
            ) -> Conv3dWeights {
                let n = out_c * in_c * kt * kh * kw;
                let scale = 0.25 / ((in_c * kt * kh * kw) as f32).sqrt().max(1.0);
                Conv3dWeights {
                    out_c,
                    in_c,
                    kt,
                    kh,
                    kw,
                    weight: (0..n).map(|_| self.f(scale)).collect(),
                    bias: (0..out_c).map(|_| self.f(0.05)).collect(),
                }
            }
            fn mk2d(&mut self, out_c: usize, in_c: usize, kh: usize, kw: usize) -> Conv2dWeights {
                let n = out_c * in_c * kh * kw;
                let scale = 0.25 / ((in_c * kh * kw) as f32).sqrt().max(1.0);
                Conv2dWeights {
                    out_c,
                    in_c,
                    kh,
                    kw,
                    weight: (0..n).map(|_| self.f(scale)).collect(),
                    bias: (0..out_c).map(|_| self.f(0.05)).collect(),
                }
            }
            fn mk_res(
                &mut self,
                in_c: usize,
                out_c: usize,
                use_relu: bool,
                eps: f32,
            ) -> ResNet3dWeights {
                ResNet3dWeights {
                    conv1: self.mk3d(out_c, in_c, 3, 3, 3),
                    conv2: self.mk3d(out_c, out_c, 3, 3, 3),
                    conv_shortcut: (in_c != out_c).then(|| self.mk3d(out_c, in_c, 1, 1, 1)),
                    use_relu_before_conv1: use_relu,
                    norm3_eps: eps,
                }
            }
        }
        let mut rng = Rng(seed.wrapping_add(0xD1B5_4A32_D192_ED03));

        let block_ch: Vec<usize> = config
            .decoder_block_out_channels
            .iter()
            .copied()
            .rev()
            .collect();
        let scaling: Vec<bool> = config
            .decoder_spatio_temporal_scaling
            .iter()
            .copied()
            .rev()
            .collect();
        let spatio_only: Vec<bool> = config.decoder_spatio_only.iter().copied().rev().collect();
        let layers_per_block: Vec<usize> = config
            .decoder_layers_per_block
            .iter()
            .copied()
            .rev()
            .collect();

        let eps = config.resnet_norm_eps;
        let conv_in = rng.mk3d(block_ch[0], config.latent_channels, 3, 3, 3);
        let mid_resnets = (0..layers_per_block[0])
            .map(|_| rng.mk_res(block_ch[0], block_ch[0], false, eps))
            .collect();
        let mut up_blocks = Vec::with_capacity(block_ch.len());
        let mut in_ch = block_ch[0];
        for i in 0..block_ch.len() {
            let out_ch = block_ch[i];
            let conv_in_blk = (in_ch != out_ch).then(|| rng.mk_res(in_ch, out_ch, false, eps));
            let upsampler = scaling[i].then(|| WanResampleWeights {
                spatio_only: spatio_only[i],
                resample_conv: rng.mk2d(out_ch, out_ch, 3, 3),
                time_conv: (!spatio_only[i]).then(|| rng.mk3d(out_ch * 2, out_ch, 3, 1, 1)),
            });
            let resnets = (0..layers_per_block[i + 1])
                .map(|_| rng.mk_res(out_ch, out_ch, scaling[i], eps))
                .collect();
            up_blocks.push(UpBlock3dWeights {
                conv_in: conv_in_blk,
                upsampler,
                resnets,
            });
            in_ch = out_ch;
        }
        let conv_out = rng.mk3d(
            config.out_channels * config.patch_size * config.patch_size,
            in_ch,
            3,
            3,
            3,
        );
        let mean = (0..config.latent_channels).map(|_| rng.f(0.2)).collect();
        let std = (0..config.latent_channels)
            .map(|_| 0.8 + rng.f(0.2))
            .collect();

        Ok(Self {
            config,
            weights: TurboVaedWeights {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
                mean,
                std,
            },
        })
    }

    fn decode_chunk_cpu(
        &self,
        z: &[f32],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        is_first_chunk: bool,
    ) -> (Vec<f32>, usize, usize, usize, usize) {
        let mut x = conv3d_rep_t_cpu(z, b, t, h, w, &self.weights.conv_in);
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (self.weights.conv_in.out_c, t, h, w);
        for res in &self.weights.mid_resnets {
            x = resnet3d_cpu(&x, b, cur_c, cur_t, cur_h, cur_w, res);
        }
        for up in &self.weights.up_blocks {
            if let Some(res_in) = &up.conv_in {
                x = resnet3d_cpu(&x, b, cur_c, cur_t, cur_h, cur_w, res_in);
                cur_c = res_in.conv2.out_c;
            }
            if let Some(us) = &up.upsampler {
                if let Some(tc) = &us.time_conv {
                    let y = conv3d_rep_t_cpu(&x, b, cur_t, cur_h, cur_w, tc);
                    let raw_t = cur_t * 2;
                    let drop = usize::from(is_first_chunk);
                    let next_t = raw_t - drop;
                    let mut zt = vec![0.0f32; b * cur_c * next_t * cur_h * cur_w];
                    for bi in 0..b {
                        for ci in 0..cur_c {
                            for ot in 0..next_t {
                                let src_t = ot + drop;
                                let split = src_t & 1;
                                let it = src_t >> 1;
                                let s_off = ((((bi * (2 * cur_c) + (split * cur_c + ci)) * cur_t)
                                    + it)
                                    * cur_h)
                                    * cur_w;
                                let d_off = ((((bi * cur_c + ci) * next_t) + ot) * cur_h) * cur_w;
                                zt[d_off..d_off + cur_h * cur_w]
                                    .copy_from_slice(&y[s_off..s_off + cur_h * cur_w]);
                            }
                        }
                    }
                    x = zt;
                    cur_t = next_t;
                }
                x = upsample2x_conv2d_cpu(&x, b, cur_c, cur_t, cur_h, cur_w, &us.resample_conv);
                cur_c = us.resample_conv.out_c;
                cur_h *= 2;
                cur_w *= 2;
            }
            for res in &up.resnets {
                x = resnet3d_cpu(&x, b, cur_c, cur_t, cur_h, cur_w, res);
            }
        }
        x = rmsnorm_ch_cpu(&x, b, cur_c, cur_t, cur_h, cur_w, 1e-8);
        silu_inplace(&mut x);
        x = conv3d_rep_t_cpu(&x, b, cur_t, cur_h, cur_w, &self.weights.conv_out);
        let p = self.config.patch_size;
        let out_c = self.weights.conv_out.out_c / (p * p);
        let unp = unpatchify_cpu(&x, b, out_c, cur_t, cur_h, cur_w, p);
        (unp, out_c, cur_t, cur_h * p, cur_w * p)
    }

    /// Decode `[B, C_latent, T, H, W]` Wan2.2 latents to `[B, 3, T_out, H*16, W*16]`.
    pub fn decode_cpu(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let c = self.config.latent_channels;
        ensure!(
            latents.len() == b * c * frames * h * w,
            "latent buffer len mismatch"
        );
        // Denormalize: z = z * std + mean
        let mut z = vec![0.0f32; latents.len()];
        for bi in 0..b {
            for ci in 0..c {
                let m = self.weights.mean[ci];
                let s = self.weights.std[ci];
                let off = (bi * c + ci) * frames * h * w;
                for i in 0..(frames * h * w) {
                    z[off + i] = latents[off + i] * s + m;
                }
            }
        }

        let first = self.config.first_chunk_size;
        let step = self.config.step_size;
        let t_ratio = self.config.temporal_compression_ratio;
        let overlap_px = t_ratio;

        let pad_frames = if frames < first {
            first - frames
        } else if !(frames - first).is_multiple_of(step) {
            step - (frames - first) % step
        } else {
            0
        };
        let total_t = frames + pad_frames;
        let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

        if total_t == first {
            let (mut out, oc, ot, oh, ow) = self.decode_chunk_cpu(&z_pad, b, total_t, h, w, true);
            if pad_frames > 0 {
                let keep_t = ot.saturating_sub(pad_frames * t_ratio);
                out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
                return Ok((out, oc, keep_t, oh, ow));
            }
            return Ok((out, oc, ot, oh, ow));
        }

        let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
        let (c0, oc, t0, oh, ow) = {
            let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
            self.decode_chunk_cpu(&sub, b, first + 1, h, w, true)
        };
        let keep0 = t0 - overlap_px;
        chunks.push((slice_time(&c0, b, oc, t0, oh, ow, 0, keep0), keep0));

        let mut i = first;
        while i < total_t {
            let is_last = i + step == total_t;
            let left = i - 1;
            let right = if is_last { i + step } else { i + step + 1 };
            let sub_t = right - left;
            let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
            let (ck, _, tk, _, _) = self.decode_chunk_cpu(&sub, b, sub_t, h, w, false);
            let end_t = if is_last { tk } else { tk - overlap_px };
            let keep = end_t - overlap_px;
            chunks.push((slice_time(&ck, b, oc, tk, oh, ow, overlap_px, end_t), keep));
            i += step;
        }

        let mut out_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
        let mut out = concat_time(&chunks, b, oc, oh, ow);
        if pad_frames > 0 {
            let trim = pad_frames * t_ratio;
            let keep_t = out_t.saturating_sub(trim);
            out = slice_time(&out, b, oc, out_t, oh, ow, 0, keep_t);
            out_t = keep_t;
        }
        Ok((out, oc, out_t, oh, ow))
    }

    /// Stream-decode `[B, C_latent, T, H, W]` latents, invoking `on_chunk` for each
    /// overlap- and pad-trimmed video chunk `(chunk_idx, pixels, out_c, chunk_t, out_h, out_w)`.
    pub fn decode_chunked_with_callback<F>(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize, usize)>
    where
        F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
    {
        decode_sliding_chunks(
            &self.config,
            &self.weights.mean,
            &self.weights.std,
            latents,
            b,
            frames,
            h,
            w,
            |sub, b, sub_t, h, w, is_first| Ok(self.decode_chunk_cpu(sub, b, sub_t, h, w, is_first)),
            &mut on_chunk,
        )
    }
}

/// Shared overlap- and trailing-pad-trimmed sliding-chunk driver for CPU and GPU TurboVAED.
#[allow(clippy::too_many_arguments)]
fn decode_sliding_chunks<D, F>(
    config: &Magi2TurboVaedConfig,
    mean: &[f32],
    std: &[f32],
    latents: &[f32],
    b: usize,
    frames: usize,
    h: usize,
    w: usize,
    mut decode_one: D,
    on_chunk: &mut F,
) -> Result<(usize, usize, usize, usize)>
where
    D: FnMut(
        &[f32],
        usize,
        usize,
        usize,
        usize,
        bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)>,
    F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
{
    let c = config.latent_channels;
    ensure!(
        latents.len() == b * c * frames * h * w,
        "latent buffer len mismatch"
    );
    let mut z = vec![0.0f32; latents.len()];
    for bi in 0..b {
        for ci in 0..c {
            let m = mean[ci];
            let s = std[ci];
            let off = (bi * c + ci) * frames * h * w;
            for i in 0..(frames * h * w) {
                z[off + i] = latents[off + i] * s + m;
            }
        }
    }

    let first = config.first_chunk_size;
    let step = config.step_size;
    let overlap_px = config.temporal_compression_ratio;
    let target_t = config.output_frames(frames);
    let pad_frames = if frames < first {
        first - frames
    } else if !(frames - first).is_multiple_of(step) {
        step - (frames - first) % step
    } else {
        0
    };
    let total_t = frames + pad_frames;
    let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

    if total_t == first {
        let (mut out, oc, ot, oh, ow) = decode_one(&z_pad, b, total_t, h, w, true)?;
        let keep_t = ot.min(target_t);
        if keep_t < ot {
            out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
        }
        on_chunk(0, out, oc, keep_t, oh, ow)?;
        return Ok((oc, keep_t, oh, ow));
    }

    let mut emitted_t = 0usize;
    let mut chunk_idx = 0usize;
    let (c0, oc, t0, oh, ow) = {
        let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
        decode_one(&sub, b, first + 1, h, w, true)?
    };
    let keep0 = (t0 - overlap_px).min(target_t);
    on_chunk(
        chunk_idx,
        slice_time(&c0, b, oc, t0, oh, ow, 0, keep0),
        oc,
        keep0,
        oh,
        ow,
    )?;
    emitted_t += keep0;
    chunk_idx += 1;

    let mut i = first;
    while i < total_t && emitted_t < target_t {
        let is_last = i + step == total_t;
        let left = i - 1;
        let right = if is_last { i + step } else { i + step + 1 };
        let sub_t = right - left;
        let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
        let (ck, _, tk, _, _) = decode_one(&sub, b, sub_t, h, w, false)?;
        let end_t = if is_last { tk } else { tk - overlap_px };
        let raw_keep = end_t - overlap_px;
        let keep = raw_keep.min(target_t - emitted_t);
        on_chunk(
            chunk_idx,
            slice_time(&ck, b, oc, tk, oh, ow, overlap_px, overlap_px + keep),
            oc,
            keep,
            oh,
            ow,
        )?;
        emitted_t += keep;
        chunk_idx += 1;
        i += step;
    }

    Ok((oc, emitted_t, oh, ow))
}

/// Concatenate `[B, C, chunk_t, H, W]` streamed video chunks along the time axis.
#[cfg(test)]
pub(crate) fn concat_video_chunks(
    chunks: &[(Vec<f32>, usize)],
    b: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    concat_time(chunks, b, c, h, w)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

fn rmsnorm_ch_cpu(
    x: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let sp = t * h * w;
    for bi in 0..b {
        for pos in 0..sp {
            let mut sq = 0.0f32;
            for ci in 0..c {
                let v = x[(bi * c + ci) * sp + pos];
                sq += v * v;
            }
            let inv = 1.0 / (sq / c as f32 + eps).sqrt();
            for ci in 0..c {
                let idx = (bi * c + ci) * sp + pos;
                out[idx] = x[idx] * inv;
            }
        }
    }
    out
}

fn conv3d_rep_t_cpu(
    x: &[f32],
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    conv: &Conv3dWeights,
) -> Vec<f32> {
    let (oc, ic, kt, kh, kw) = (conv.out_c, conv.in_c, conv.kt, conv.kh, conv.kw);
    let pad_t = kt / 2;
    let pad_h = kh / 2;
    let pad_w = kw / 2;
    let mut out = vec![0.0f32; b * oc * t * h * w];
    for bi in 0..b {
        for o in 0..oc {
            let bias = conv.bias[o];
            for ot in 0..t {
                for oh in 0..h {
                    for ow in 0..w {
                        let mut acc = bias;
                        for i in 0..ic {
                            for dt in 0..kt {
                                let it = ((ot as isize + dt as isize - pad_t as isize)
                                    .clamp(0, (t - 1) as isize))
                                    as usize;
                                for dh in 0..kh {
                                    let ih = oh as isize + dh as isize - pad_h as isize;
                                    if ih < 0 || ih >= h as isize {
                                        continue;
                                    }
                                    for dw in 0..kw {
                                        let iw = ow as isize + dw as isize - pad_w as isize;
                                        if iw < 0 || iw >= w as isize {
                                            continue;
                                        }
                                        let x_idx = ((((bi * ic + i) * t + it) * h + ih as usize)
                                            * w)
                                            + iw as usize;
                                        let w_idx =
                                            ((((o * ic + i) * kt + dt) * kh + dh) * kw) + dw;
                                        acc += x[x_idx] * conv.weight[w_idx];
                                    }
                                }
                            }
                        }
                        out[(((bi * oc + o) * t + ot) * h + oh) * w + ow] = acc;
                    }
                }
            }
        }
    }
    out
}

fn upsample2x_conv2d_cpu(
    x: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    conv: &Conv2dWeights,
) -> Vec<f32> {
    let (oc, ic, kh, kw) = (conv.out_c, conv.in_c, conv.kh, conv.kw);
    debug_assert_eq!(ic, c);
    let nh = h * 2;
    let nw = w * 2;
    let pad_h = kh / 2;
    let pad_w = kw / 2;
    let mut out = vec![0.0f32; b * oc * t * nh * nw];
    for bi in 0..b {
        for o in 0..oc {
            let bias = conv.bias[o];
            for ti in 0..t {
                for oh in 0..nh {
                    for ow in 0..nw {
                        let mut acc = bias;
                        for i in 0..ic {
                            for dh in 0..kh {
                                let ih = oh as isize + dh as isize - pad_h as isize;
                                if ih < 0 || ih >= nh as isize {
                                    continue;
                                }
                                let src_h = (ih as usize) >> 1;
                                for dw in 0..kw {
                                    let iw = ow as isize + dw as isize - pad_w as isize;
                                    if iw < 0 || iw >= nw as isize {
                                        continue;
                                    }
                                    let src_w = (iw as usize) >> 1;
                                    let x_idx = (((bi * ic + i) * t + ti) * h + src_h) * w + src_w;
                                    let w_idx = ((o * ic + i) * kh + dh) * kw + dw;
                                    acc += x[x_idx] * conv.weight[w_idx];
                                }
                            }
                        }
                        out[(((bi * oc + o) * t + ti) * nh + oh) * nw + ow] = acc;
                    }
                }
            }
        }
    }
    out
}

fn resnet3d_cpu(
    inputs: &[f32],
    b: usize,
    in_c: usize,
    t: usize,
    h: usize,
    w: usize,
    res: &ResNet3dWeights,
) -> Vec<f32> {
    let mut hid = rmsnorm_ch_cpu(inputs, b, in_c, t, h, w, 1e-8);
    if res.use_relu_before_conv1 {
        relu_inplace(&mut hid);
    } else {
        silu_inplace(&mut hid);
    }
    hid = conv3d_rep_t_cpu(&hid, b, t, h, w, &res.conv1);
    let out_c = res.conv1.out_c;
    hid = rmsnorm_ch_cpu(&hid, b, out_c, t, h, w, 1e-8);
    silu_inplace(&mut hid);
    hid = conv3d_rep_t_cpu(&hid, b, t, h, w, &res.conv2);

    let skip = if let Some(sc) = &res.conv_shortcut {
        let sn = rmsnorm_ch_cpu(inputs, b, in_c, t, h, w, res.norm3_eps);
        conv3d_rep_t_cpu(&sn, b, t, h, w, sc)
    } else {
        inputs.to_vec()
    };
    for (d, s) in hid.iter_mut().zip(skip.iter()) {
        *d += *s;
    }
    hid
}

/// Exact `_turbo_unpatchify` permutation: `c_patch = c * p * p + pw * p + ph`.
pub fn unpatchify_cpu(
    x: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    p: usize,
) -> Vec<f32> {
    let cp = c * p * p;
    let nh = h * p;
    let nw = w * p;
    let mut out = vec![0.0f32; b * c * t * nh * nw];
    for bi in 0..b {
        for ci in 0..c {
            for ti in 0..t {
                for hi in 0..h {
                    for ph in 0..p {
                        for wi in 0..w {
                            for pw in 0..p {
                                let c_in = (ci * p + pw) * p + ph;
                                let s_idx = (((bi * cp + c_in) * t + ti) * h + hi) * w + wi;
                                let d_idx = (((bi * c + ci) * t + ti) * nh + (hi * p + ph)) * nw
                                    + (wi * p + pw);
                                out[d_idx] = x[s_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn pad_last_latent_frame(
    z: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    pad: usize,
) -> Vec<f32> {
    if pad == 0 {
        return z.to_vec();
    }
    let nt = t + pad;
    let hw = h * w;
    let mut out = vec![0.0f32; b * c * nt * hw];
    for bi in 0..b {
        for ci in 0..c {
            let src_base = (bi * c + ci) * t * hw;
            let dst_base = (bi * c + ci) * nt * hw;
            out[dst_base..dst_base + t * hw].copy_from_slice(&z[src_base..src_base + t * hw]);
            let last = &z[src_base + (t - 1) * hw..src_base + t * hw];
            for p in 0..pad {
                out[dst_base + (t + p) * hw..dst_base + (t + p + 1) * hw].copy_from_slice(last);
            }
        }
    }
    out
}

fn slice_time(
    x: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    start: usize,
    end: usize,
) -> Vec<f32> {
    let nt = end - start;
    let hw = h * w;
    let mut out = vec![0.0f32; b * c * nt * hw];
    for bi in 0..b {
        for ci in 0..c {
            let s_off = ((bi * c + ci) * t + start) * hw;
            let d_off = (bi * c + ci) * nt * hw;
            out[d_off..d_off + nt * hw].copy_from_slice(&x[s_off..s_off + nt * hw]);
        }
    }
    out
}

fn concat_time(chunks: &[(Vec<f32>, usize)], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let total_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
    let hw = h * w;
    let mut out = vec![0.0f32; b * c * total_t * hw];
    for bi in 0..b {
        for ci in 0..c {
            let mut t_cur = 0usize;
            for (ck, tk) in chunks {
                let s_off = (bi * c + ci) * tk * hw;
                let d_off = ((bi * c + ci) * total_t + t_cur) * hw;
                out[d_off..d_off + tk * hw].copy_from_slice(&ck[s_off..s_off + tk * hw]);
                t_cur += tk;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Channel-last im2col + GEMM CubeCL GPU kernels & GpuMagi2TurboVaed
// ---------------------------------------------------------------------------

const MAX_PLANES_PER_CUBE: usize = 256;
/// Max spatial-temporal tokens processed per GEMM tile to cap im2col scratch memory.
const MAX_IM2COL_TOKENS: usize = 4096;

/// Compute precision mode for [`GpuMagi2TurboVaed`] convolution GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTurboVaedPrecision {
    /// Full FP32 weights and GEMMs (strict `< 1e-4` parity vs CPU reference).
    F32,
    /// Packed FP16 weights (`2×f16` per `u32`); uses direct implicit-GEMM WMMA
    /// on RDNA HIP (`F16` activations, `F32` accumulators/norms/bias/skip) and
    /// `gemm_f16_packed` elsewhere.
    F16Packed,
    /// Per-output-channel FP8 E4M3FN weights (`4×fp8` per `u32` + `w_scale`,
    /// ~50% smaller VRAM vs `F16Packed`, ~75% vs `F32`); uses bit-exact
    /// `2^-8 * FP16` decode (`sc * 256.0` epilogue) in direct implicit-GEMM WMMA
    /// on RDNA HIP.
    Fp8E4M3,
    /// Per-output-channel INT8 weights + dynamic per-tensor INT8 activations
    /// (`4×i8` per `u32` + `w_scale`, ~50% smaller VRAM vs `F16Packed`, ~75% vs `F32`);
    /// uses `WmmaI8Ops` (`i32` accumulate) direct implicit-GEMM on RDNA HIP.
    W8A8Int8,
}

fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

fn norm_cube_dim(dev: &Device, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

/// Reorder Conv3d weights from `[out_c, in_c, kt, kh, kw]` to `[out_c, kt * kh * kw, in_c]`
/// so channel-last `im2col` copies contiguous `in_c`-wide token vectors.
fn reorder_conv3d_to_okc(c: &Conv3dWeights) -> Vec<f32> {
    let k_pos = c.kt * c.kh * c.kw;
    let mut out = vec![0.0f32; c.out_c * k_pos * c.in_c];
    for o in 0..c.out_c {
        for dt in 0..c.kt {
            for dh in 0..c.kh {
                for dw in 0..c.kw {
                    let kp = (dt * c.kh + dh) * c.kw + dw;
                    for i in 0..c.in_c {
                        let s_idx = (((o * c.in_c + i) * c.kt + dt) * c.kh + dh) * c.kw + dw;
                        let d_idx = (o * k_pos + kp) * c.in_c + i;
                        out[d_idx] = c.weight[s_idx];
                    }
                }
            }
        }
    }
    out
}

/// Reorder Conv2d weights from `[out_c, in_c, kh, kw]` to `[out_c, kh * kw, in_c]`.
fn reorder_conv2d_to_okc(c: &Conv2dWeights) -> Vec<f32> {
    let k_pos = c.kh * c.kw;
    let mut out = vec![0.0f32; c.out_c * k_pos * c.in_c];
    for o in 0..c.out_c {
        for dh in 0..c.kh {
            for dw in 0..c.kw {
                let kp = dh * c.kw + dw;
                for i in 0..c.in_c {
                    let s_idx = ((o * c.in_c + i) * c.kh + dh) * c.kw + dw;
                    let d_idx = (o * k_pos + kp) * c.in_c + i;
                    out[d_idx] = c.weight[s_idx];
                }
            }
        }
    }
    out
}

fn pack_f16_u32(vals: &[f32]) -> Vec<u32> {
    let mut words = Vec::with_capacity(vals.len().div_ceil(2));
    let mut i = 0usize;
    while i < vals.len() {
        let lo = f32_to_f16_bits(vals[i]) as u32;
        let hi = if i + 1 < vals.len() {
            f32_to_f16_bits(vals[i + 1]) as u32
        } else {
            0
        };
        words.push(lo | (hi << 16));
        i += 2;
    }
    words
}

/// Transpose `[B, C, T, H, W]` -> channel-last `[B * T * H * W, C]`.
#[cube(launch_unchecked)]
fn turbovae_ncthw_to_cl_kernel(inp: &[f32], out: &mut [f32], total: u32, ch: u32, sp: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c_u = ch as usize;
        let sp_u = sp as usize;
        let ci = idx % c_u;
        let n = idx / c_u;
        let bi = n / sp_u;
        let pos = n % sp_u;
        out[idx] = inp[(bi * c_u + ci) * sp_u + pos];
    }
}

/// Fused channel-last RMSNorm + optional activation (`0=none, 1=SiLU, 2=ReLU`).
#[cube(launch_unchecked)]
fn turbovae_rmsnorm_act_cl_kernel(
    x: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] act_mode: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;

    let mut local_sq = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        let v = x[row_off + c];
        local_sq += v * v;
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sq);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();
    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sq = 0.0f32;
    for p in 0..n_planes {
        total_sq += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_sq / f32::cast_from(cols) + eps);
    let mut c2 = tid;
    while c2 < cols_u {
        let mut v = x[row_off + c2] * inv_rms;
        if act_mode == 1u32 {
            v = v / (1.0f32 + f32::exp(-v));
        } else if act_mode == 2u32 {
            v = f32::max(v, 0.0f32);
        }
        out[row_off + c2] = v;
        c2 += cube_dim;
    }
}

/// Channel-last 3D im2col with replicate temporal padding and zero spatial padding.
/// Writes `[n_count, kt * kh * kw * in_c]` for tokens `[n_start .. n_start + n_count)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_im2col_3d_cl_kernel(
    x: &[f32],
    col: &mut [f32],
    total: u32,
    n_start: u32,
    in_c: u32,
    t_sz: u32,
    h_sz: u32,
    w_sz: u32,
    kt: u32,
    kh: u32,
    kw: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ic = in_c as usize;
        let kt_u = kt as usize;
        let kh_u = kh as usize;
        let kw_u = kw as usize;
        let k_pos = kt_u * kh_u * kw_u;
        let k_tot = k_pos * ic;
        let ww = w_sz as usize;
        let hh = h_sz as usize;
        let tt = t_sz as usize;
        let pt = (kt_u / 2usize) as i32;
        let ph = (kh_u / 2usize) as i32;
        let pw = (kw_u / 2usize) as i32;

        let local_n = idx / k_tot;
        let rem_k = idx % k_tot;
        let ci = rem_k % ic;
        let kp = rem_k / ic;
        let dw = kp % kw_u;
        let r_kp = kp / kw_u;
        let dh = r_kp % kh_u;
        let dt = r_kp / kh_u;

        let gn = (n_start as usize) + local_n;
        let ow = gn % ww;
        let r1 = gn / ww;
        let oh = r1 % hh;
        let r2 = r1 / hh;
        let ot = r2 % tt;
        let bi = r2 / tt;

        let ih = oh as i32 + dh as i32 - ph;
        let iw = ow as i32 + dw as i32 - pw;
        if ih >= 0 && ih < (hh as i32) && iw >= 0 && iw < (ww as i32) {
            let mut it = ot as i32 + dt as i32 - pt;
            let t_max = (tt - 1usize) as i32;
            if it < 0 {
                it = 0;
            }
            if it > t_max {
                it = t_max;
            }
            let src_n = (((bi * tt) + (it as usize)) * hh + (ih as usize)) * ww + (iw as usize);
            col[idx] = x[src_n * ic + ci];
        } else {
            col[idx] = 0.0f32;
        }
    }
}

/// Fused nearest-exact 2× spatial upsample + 3×3 channel-last im2col.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_upsample2x_im2col_cl_kernel(
    x: &[f32],
    col: &mut [f32],
    total: u32,
    n_start: u32,
    in_c: u32,
    t_sz: u32,
    in_h: u32,
    in_w: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ic = in_c as usize;
        let k_tot = 9usize * ic;
        let ih_sz = in_h as usize;
        let iw_sz = in_w as usize;
        let nh = ih_sz * 2usize;
        let nw = iw_sz * 2usize;
        let tt = t_sz as usize;

        let local_n = idx / k_tot;
        let rem_k = idx % k_tot;
        let ci = rem_k % ic;
        let kp = rem_k / ic;
        let dw = kp % 3usize;
        let dh = kp / 3usize;

        let gn = (n_start as usize) + local_n;
        let ow = gn % nw;
        let r1 = gn / nw;
        let oh = r1 % nh;
        let r2 = r1 / nh;
        let ti = r2 % tt;
        let bi = r2 / tt;

        let ih = oh as i32 + dh as i32 - 1;
        let iw = ow as i32 + dw as i32 - 1;
        if ih >= 0 && ih < (nh as i32) && iw >= 0 && iw < (nw as i32) {
            let sh = (ih as usize) >> 1usize;
            let sw = (iw as usize) >> 1usize;
            let src_n = ((bi * tt + ti) * ih_sz + sh) * iw_sz + sw;
            col[idx] = x[src_n * ic + ci];
        } else {
            col[idx] = 0.0f32;
        }
    }
}

/// Add `[cols]` bias to every row of `[rows, cols]` and optionally fuse residual add `+= skip`.
#[cube(launch_unchecked)]
fn turbovae_bias_add_cl_kernel(
    out: &mut [f32],
    bias: &[f32],
    skip: &[f32],
    total: u32,
    cols: u32,
    #[comptime] add_skip: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (cols as usize);
        let mut v = out[idx] + bias[c];
        if add_skip {
            v += skip[idx];
        }
        out[idx] = v;
    }
}

/// Channel-last temporal split upsample (`[B, T, H, W, 2*C]` -> `[B, 2*T - drop, H, W, C]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_time_upsample_cl_kernel(
    x: &[f32],
    out: &mut [f32],
    total: u32,
    ch: u32,
    in_t: u32,
    out_t: u32,
    hw: u32,
    drop: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c_u = ch as usize;
        let hw_u = hw as usize;
        let ot_u = out_t as usize;
        let it_u = in_t as usize;

        let ci = idx % c_u;
        let n = idx / c_u;
        let sp = n % hw_u;
        let r1 = n / hw_u;
        let ot = r1 % ot_u;
        let bi = r1 / ot_u;

        let src_t = ot + (drop as usize);
        let split = src_t & 1usize;
        let it = src_t >> 1usize;
        let src_n = (bi * it_u + it) * hw_u + sp;
        out[idx] = x[src_n * (2usize * c_u) + split * c_u + ci];
    }
}

/// Direct channel-last unpatchify `[B*T*H*W, C*p*p]` -> `[B, C, T, H*p, W*p]`.
/// Exact Wan2.2 order: `c_in = (ci * p + pw) * p + ph`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_unpatchify_cl_to_ncthw_kernel(
    x: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
    t_sz: u32,
    in_h: u32,
    in_w: u32,
    patch: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let p = patch as usize;
        let ih_sz = in_h as usize;
        let iw_sz = in_w as usize;
        let nh = ih_sz * p;
        let nw = iw_sz * p;
        let tt = t_sz as usize;
        let oc = out_c as usize;

        let ow = idx % nw;
        let r1 = idx / nw;
        let oh = r1 % nh;
        let r2 = r1 / nh;
        let ti = r2 % tt;
        let r3 = r2 / tt;
        let ci = r3 % oc;
        let bi = r3 / oc;

        let hi = oh / p;
        let ph = oh % p;
        let wi = ow / p;
        let pw = ow % p;
        let c_in = (ci * p + pw) * p + ph;
        let src_n = ((bi * tt + ti) * ih_sz + hi) * iw_sz + wi;
        out[idx] = x[src_n * (oc * p * p) + c_in];
    }
}

/// Barrier-free 1D GEMM (`out[m, n] = x[m, k] @ w[n, k]^T`) for the CubeCL CPU backend,
/// avoiding `gemm_f32_kernel`'s 256-thread `sync_cube()` spin-barrier oversubscription.
#[cube(launch_unchecked)]
fn turbovae_gemm_f32_simple_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    m_sz: u32,
    n_sz: u32,
    k_sz: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = m_sz as usize;
    let n = n_sz as usize;
    let k = k_sz as usize;
    if idx < m * n {
        let row = idx / n;
        let col = idx % n;
        let x_off = row * k;
        let w_off = col * k;
        let mut acc = 0.0f32;
        for i in 0..k {
            acc += x[x_off + i] * w[w_off + i];
        }
        out[idx] = acc;
    }
}

enum GpuConvWeight {
    F32(GpuBuffer),
    F16Packed(GpuBuffer),
}

impl GpuConvWeight {
    fn upload(dev: &Device, data: &[f32], precision: GpuTurboVaedPrecision, k: usize) -> Self {
        match precision {
            GpuTurboVaedPrecision::F16Packed
            | GpuTurboVaedPrecision::Fp8E4M3
            | GpuTurboVaedPrecision::W8A8Int8
                if k.is_multiple_of(2) =>
            {
                Self::F16Packed(dev.create_u32(&pack_f16_u32(data)))
            }
            _ => Self::F32(dev.create_f32(data)),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(w) | Self::F16Packed(w) => w.byte_len(),
        }
    }

    fn gemm(&self, dev: &Device, x: &GpuBuffer, out: &GpuBuffer, m: usize, n: usize, k: usize) {
        if dev.profile.backend_name == "cpu"
            && let Self::F32(w) = self
        {
            let total = m * n;
            let wg = dev.cube_dim_1d(256);
            let (cx, cy) = grid_2d(total, wg);
            unsafe {
                turbovae_gemm_f32_simple_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    w.as_arg(),
                    x.as_arg(),
                    out.as_arg(),
                    m as u32,
                    n as u32,
                    k as u32,
                );
            }
            dev.record_launch();
            return;
        }
        match self {
            Self::F32(w) => gemm::gemm_f32(dev, w, x, out, m, n, k),
            Self::F16Packed(w) => gemm::gemm_f16_packed(dev, w, x, out, m, n, k),
        }
    }
}

struct GpuConv3dCl {
    w: GpuConvWeight,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    k_total: usize,
}

impl GpuConv3dCl {
    fn from_host(dev: &Device, c: &Conv3dWeights, precision: GpuTurboVaedPrecision) -> Self {
        let reord = reorder_conv3d_to_okc(c);
        let k_total = c.kt * c.kh * c.kw * c.in_c;
        Self {
            w: GpuConvWeight::upload(dev, &reord, precision, k_total),
            b: dev.create_f32(&c.bias),
            out_c: c.out_c,
            in_c: c.in_c,
            kt: c.kt,
            kh: c.kh,
            kw: c.kw,
            k_total,
        }
    }

    fn forward_cl(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        skip: Option<&GpuBuffer>,
    ) -> GpuBuffer {
        let n_tot = b * t * h * w;
        let out = dev.empty_f32(n_tot * self.out_c);
        let wg = dev.cube_dim_1d(256);

        if self.kt == 1 && self.kh == 1 && self.kw == 1 {
            // Pointwise 1×1×1 shortcut: zero im2col copy.
            let mut off = 0usize;
            while off < n_tot {
                let cnt = (n_tot - off).min(MAX_IM2COL_TOKENS);
                let x_s = x.slice_elems(off * self.in_c, cnt * self.in_c);
                let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
                self.w.gemm(dev, &x_s, &o_s, cnt, self.out_c, self.in_c);
                off += cnt;
            }
        } else {
            let max_cnt = n_tot.min(MAX_IM2COL_TOKENS);
            let col = dev.empty_f32(max_cnt * self.k_total);
            let mut off = 0usize;
            while off < n_tot {
                let cnt = (n_tot - off).min(max_cnt);
                let col_elems = cnt * self.k_total;
                let col_s = col.slice_elems(0, col_elems);
                let (cx, cy) = grid_2d(col_elems, wg);
                unsafe {
                    turbovae_im2col_3d_cl_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(cx, cy, 1),
                        CubeDim::new_1d(wg),
                        x.as_arg(),
                        col_s.as_arg(),
                        col_elems as u32,
                        off as u32,
                        self.in_c as u32,
                        t as u32,
                        h as u32,
                        w as u32,
                        self.kt as u32,
                        self.kh as u32,
                        self.kw as u32,
                    );
                }
                dev.record_launch();
                let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
                self.w
                    .gemm(dev, &col_s, &o_s, cnt, self.out_c, self.k_total);
                off += cnt;
            }
        }

        let total_o = n_tot * self.out_c;
        let (bx, by) = grid_2d(total_o, wg);
        let skip_buf = skip.unwrap_or(&out);
        let dummy_skip = if skip.is_some() { skip_buf } else { x };
        unsafe {
            turbovae_bias_add_cl_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(bx, by, 1),
                CubeDim::new_1d(wg),
                out.as_arg(),
                self.b.as_arg(),
                dummy_skip.as_arg(),
                total_o as u32,
                self.out_c as u32,
                skip.is_some(),
            );
        }
        dev.record_launch();
        out
    }
}

struct GpuConv2dCl {
    w: GpuConvWeight,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
    k_total: usize,
}

impl GpuConv2dCl {
    fn from_host(dev: &Device, c: &Conv2dWeights, precision: GpuTurboVaedPrecision) -> Self {
        let reord = reorder_conv2d_to_okc(c);
        let k_total = c.kh * c.kw * c.in_c;
        Self {
            w: GpuConvWeight::upload(dev, &reord, precision, k_total),
            b: dev.create_f32(&c.bias),
            out_c: c.out_c,
            in_c: c.in_c,
            k_total,
        }
    }

    fn upsample2x_forward_cl(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        b: usize,
        t: usize,
        in_h: usize,
        in_w: usize,
    ) -> GpuBuffer {
        let nh = in_h * 2;
        let nw = in_w * 2;
        let n_tot = b * t * nh * nw;
        let out = dev.empty_f32(n_tot * self.out_c);
        let wg = dev.cube_dim_1d(256);
        let max_cnt = n_tot.min(MAX_IM2COL_TOKENS);
        let col = dev.empty_f32(max_cnt * self.k_total);
        let mut off = 0usize;
        while off < n_tot {
            let cnt = (n_tot - off).min(max_cnt);
            let col_elems = cnt * self.k_total;
            let col_s = col.slice_elems(0, col_elems);
            let (cx, cy) = grid_2d(col_elems, wg);
            unsafe {
                turbovae_upsample2x_im2col_cl_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    col_s.as_arg(),
                    col_elems as u32,
                    off as u32,
                    self.in_c as u32,
                    t as u32,
                    in_h as u32,
                    in_w as u32,
                );
            }
            dev.record_launch();
            let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
            self.w
                .gemm(dev, &col_s, &o_s, cnt, self.out_c, self.k_total);
            off += cnt;
        }
        let total_o = n_tot * self.out_c;
        let (bx, by) = grid_2d(total_o, wg);
        unsafe {
            turbovae_bias_add_cl_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(bx, by, 1),
                CubeDim::new_1d(wg),
                out.as_arg(),
                self.b.as_arg(),
                x.as_arg(),
                total_o as u32,
                self.out_c as u32,
                false,
            );
        }
        dev.record_launch();
        out
    }
}

struct GpuResNet3d {
    conv1: GpuConv3dCl,
    conv2: GpuConv3dCl,
    conv_shortcut: Option<GpuConv3dCl>,
    use_relu: bool,
    norm3_eps: f32,
}

impl GpuResNet3d {
    fn from_host(dev: &Device, r: &ResNet3dWeights, precision: GpuTurboVaedPrecision) -> Self {
        Self {
            conv1: GpuConv3dCl::from_host(dev, &r.conv1, precision),
            conv2: GpuConv3dCl::from_host(dev, &r.conv2, precision),
            conv_shortcut: r
                .conv_shortcut
                .as_ref()
                .map(|c| GpuConv3dCl::from_host(dev, c, precision)),
            use_relu: r.use_relu_before_conv1,
            norm3_eps: r.norm3_eps,
        }
    }
}

struct GpuUpBlock3d {
    conv_in: Option<GpuResNet3d>,
    resample: Option<(GpuConv2dCl, Option<GpuConv3dCl>)>,
    resnets: Vec<GpuResNet3d>,
}

// ---------------------------------------------------------------------------
// Direct implicit-GEMM FP16 WMMA HIPRTC backend (zero im2col, FP16 activations)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip_wmma {
    use std::ffi::{CString, c_int, c_uint, c_void};
    use std::sync::{Arc, OnceLock};

    use anyhow::{Result, ensure};
    use cubecl::hip::compute::HipServer;
    use cubecl::server::ServerError;

    use super::{
        Conv2dWeights, Conv3dWeights, GpuTurboVaedPrecision, Magi2TurboVaed, Magi2TurboVaedConfig,
        ResNet3dWeights, concat_time, pack_f16_u32, pad_last_latent_frame, reorder_conv2d_to_okc,
        reorder_conv3d_to_okc, slice_time,
    };
    use crate::kernels::hiprtc::ffi::{HipApi, HipDevicePtr, HipFunction, HipModule, HipStream};
    use crate::kernels::{Device, GpuBuffer};
    use crate::models::diffusion::magi2::{encode_fp8_e4m3_rows, encode_w8_int8_rows};

    const HIP_SUCCESS: c_int = 0;

    const KERNEL_BODY: &str = r#"
// Direct channel-last implicit-GEMM FP16 WMMA kernels for MAGI-2-TurboVAED.
// Zero im2col global memory traffic, FP16 activations/weights, FP32 accumulate,
// fused nearest-exact 2x spatial upsample, and fused bias + residual add.

extern "C" __global__ void __launch_bounds__(256)
turbovae_ncthw_f32_to_cl_f16(
    const float* __restrict__ inp,
    _Float16* __restrict__ out,
    uint32_t total,
    uint32_t ch,
    uint32_t sp)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t ci = idx % ch;
    const uint32_t n = idx / ch;
    const uint32_t bi = n / sp;
    const uint32_t pos = n % sp;
    out[idx] = static_cast<_Float16>(inp[(static_cast<int64_t>(bi) * ch + ci) * sp + pos]);
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_unpatchify_cl_f16_to_ncthw_f32(
    const _Float16* __restrict__ x,
    float* __restrict__ out,
    uint32_t total,
    uint32_t out_c,
    uint32_t t_sz,
    uint32_t in_h,
    uint32_t in_w,
    uint32_t patch)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t nh = in_h * patch;
    const uint32_t nw = in_w * patch;
    const uint32_t ow = idx % nw;
    const uint32_t r1 = idx / nw;
    const uint32_t oh = r1 % nh;
    const uint32_t r2 = r1 / nh;
    const uint32_t ti = r2 % t_sz;
    const uint32_t r3 = r2 / t_sz;
    const uint32_t ci = r3 % out_c;
    const uint32_t bi = r3 / out_c;

    const uint32_t hi = oh / patch;
    const uint32_t ph = oh % patch;
    const uint32_t wi = ow / patch;
    const uint32_t pw = ow % patch;
    const uint32_t c_in = (ci * patch + pw) * patch + ph;
    const int64_t src_n = ((static_cast<int64_t>(bi) * t_sz + ti) * in_h + hi) * in_w + wi;
    out[idx] = static_cast<float>(x[src_n * (out_c * patch * patch) + c_in]);
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_time_upsample_cl_f16(
    const _Float16* __restrict__ x,
    _Float16* __restrict__ out,
    uint32_t total_vec4,
    uint32_t ch_vec4,
    uint32_t in_t,
    uint32_t out_t,
    uint32_t hw,
    uint32_t drop)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    const uint32_t cv = idx % ch_vec4;
    const uint32_t n = idx / ch_vec4;
    const uint32_t sp = n % hw;
    const uint32_t r1 = n / hw;
    const uint32_t ot = r1 % out_t;
    const uint32_t bi = r1 / out_t;

    const uint32_t src_t = ot + drop;
    const uint32_t split = src_t & 1u;
    const uint32_t it = src_t >> 1u;
    const int64_t src_n = (static_cast<int64_t>(bi) * in_t + it) * hw + sp;
    const uint2* x_v = reinterpret_cast<const uint2*>(x);
    uint2* o_v = reinterpret_cast<uint2*>(out);
    o_v[idx] = x_v[src_n * (2u * ch_vec4) + split * ch_vec4 + cv];
}

// Warp-per-row channel-last RMSNorm + optional SiLU (1) / ReLU (2) for FP16 activations.
// 8 waves per block (256 threads) process 8 rows concurrently with zero LDS / barriers.
extern "C" __global__ void __launch_bounds__(256)
turbovae_rmsnorm_act_cl_f16(
    const _Float16* __restrict__ x,
    _Float16* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    float eps,
    uint32_t act_mode)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t row = blockIdx.x * 8u + wave;
    if (row >= rows) return;

    const uint32_t cols_u4 = cols >> 3u;
    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * cols);
    uint4* ov = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * cols);

    float sum_sq = 0.0f;
    for (uint32_t c = lane; c < cols_u4; c += 32u) {
        const uint4 raw = xv[c];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = static_cast<float>(h[i]);
            sum_sq += v * v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

    for (uint32_t c = lane; c < cols_u4; c += 32u) {
        const uint4 raw = xv[c];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = static_cast<float>(h[i]) * inv_rms;
            if (act_mode == 1u) {
                v = v / (1.0f + __expf(-v));
            } else if (act_mode == 2u) {
                v = v > 0.0f ? v : 0.0f;
            }
            h[i] = static_cast<_Float16>(v);
        }
        uint4 packed;
        __builtin_memcpy(&packed, h, 16);
        ov[c] = packed;
    }
}

// Compute source channel-last row index for output token `gn` at kernel tap `(dt, dh, dw)`.
// Returns -1 when spatially out of zero-padded bounds.
template <bool UPSAMPLE2X>
static __device__ __forceinline__ int64_t resolve_src_row(
    int gn, int M,
    int t_sz, int in_h, int in_w,
    int dt, int dh, int dw,
    int pt, int ph, int pw)
{
    if (gn >= M) return -1;
    const int out_h = UPSAMPLE2X ? (in_h << 1) : in_h;
    const int out_w = UPSAMPLE2X ? (in_w << 1) : in_w;
    const int ow = gn % out_w;
    const int r1 = gn / out_w;
    const int oh = r1 % out_h;
    const int r2 = r1 / out_h;
    const int ot = r2 % t_sz;
    const int bi = r2 / t_sz;

    const int ih = oh + dh - ph;
    const int iw = ow + dw - pw;
    if (ih < 0 || ih >= out_h || iw < 0 || iw >= out_w) return -1;

    int it = ot + dt - pt;
    if (it < 0) it = 0;
    if (it >= t_sz) it = t_sz - 1;

    const int sh = UPSAMPLE2X ? (ih >> 1) : ih;
    const int sw = UPSAMPLE2X ? (iw >> 1) : iw;
    return ((static_cast<int64_t>(bi) * t_sz + it) * in_h + sh) * in_w + sw;
}

// Bit-exact 2-op/byte FP8 E4M3FN -> 2^-8 * FP16 unpack (scale * 256.0f in epilogue).
static __device__ __forceinline__ uint4 decode_fp8_u2_to_f16_u4(uint2 packed) {
    uint16_t h[8];
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t raw = static_cast<uint16_t>(bytes[i]);
        const uint16_t bits = ((raw & 0x80u) << 8) | ((raw & 0x7Fu) << 7);
        h[i] = ((raw & 0x7Fu) == 0x7Fu) ? 0u : bits;
    }
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

// Single-CTA max-abs reduction of FP16 activations into x_scale[0] = max(|x|) / 127.0f.
extern "C" __global__ void __launch_bounds__(256)
turbovae_amax_f16_to_scale(const _Float16* __restrict__ x, float* __restrict__ x_scale, uint32_t total) {
    __shared__ float smax[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const uint32_t n_u4 = total >> 3u;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float m = 0.0f;
    for (uint32_t i = tid; i < n_u4; i += 256u) {
        const uint4 raw = xv[i];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            m = fmaxf(m, fabsf(static_cast<float>(h[k])));
        }
    }
    for (uint32_t i = (n_u4 << 3u) + tid; i < total; i += 256u) {
        m = fmaxf(m, fabsf(static_cast<float>(x[i])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor(m, off, 32));
    }
    if (lane == 0u) smax[wave] = m;
    __syncthreads();
    if (wave == 0u) {
        float v = (lane < 8u) ? smax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor(v, off, 32));
        }
        if (lane == 0u) {
            x_scale[0] = (v > 0.0f) ? (v / 127.0f) : 1.0f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_quant_f16_to_i8(
    const _Float16* __restrict__ x,
    const float* __restrict__ x_scale,
    int8_t* __restrict__ q,
    uint32_t total)
{
    const float inv = 1.0f / x_scale[0];
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_u4 = total >> 3u;
    if (idx < n_u4) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[idx];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16);
        int8_t out_q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            out_q[k] = static_cast<int8_t>(
                fmaxf(-127.0f, fminf(127.0f, rintf(static_cast<float>(h[k]) * inv))));
        }
        uint2 packed;
        __builtin_memcpy(&packed, out_q, 8);
        reinterpret_cast<uint2*>(q)[idx] = packed;
        return;
    }
    const uint32_t rem_start = n_u4 << 3u;
    const uint32_t tail_idx = rem_start + (idx - n_u4);
    if (tail_idx < total) {
        q[tail_idx] = static_cast<int8_t>(
            fmaxf(-127.0f, fminf(127.0f, rintf(static_cast<float>(x[tail_idx]) * inv))));
    }
}

template <int BM, int BN, int WM_CNT, int WN_CNT, bool UPSAMPLE2X, bool ADD_SKIP, bool EXACT_K64, bool FP8_W>
static __device__ __forceinline__ void turbovae_conv_wmma_impl(
    const _Float16* __restrict__ X,
    const _Float16* __restrict__ W,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    const _Float16* __restrict__ skip,
    _Float16* __restrict__ Y,
    int M, int N, int in_c,
    int t_sz, int in_h, int in_w,
    int kt, int kh, int kw)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, GM = 8;
    constexpr int TILE_M_W = BM / WM_CNT;      // rows per wave
    constexpr int TILE_N_W = BN / WN_CNT;      // cols per wave
    constexpr int M_FRAGS = TILE_M_W / 16;
    constexpr int N_FRAGS = TILE_N_W / 16;

    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & (WM_CNT - 1);
    const int wn = wave / WM_CNT;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7 (8 f16 = 16 B)
    const int c_off = 8 * sq;

    const int pt = kt >> 1;
    const int ph = kh >> 1;
    const int pw = kw >> 1;
    const int k_pos = kt * kh * kw;
    const int c_tiles = EXACT_K64 ? (in_c >> 6) : ((in_c + 63) >> 6);
    const int total_steps = k_pos * c_tiles;
    constexpr int THREADS = WM_CNT * WN_CNT * 32;
    constexpr int ROW_STEP = THREADS >> 3;  // 32 for 256 threads, 16 for 128 threads
    constexpr int A_ITERS = BM / ROW_STEP;
    constexpr int B_ITERS = BN / ROW_STEP;

    const int64_t w_pos_stride = static_cast<int64_t>(in_c);
    const int64_t w_n_stride = static_cast<int64_t>(k_pos) * in_c;

    // Decode step -> (kp, c0) and precompute source rows per thread's A rows.
    const uint8_t* W_fp8 = reinterpret_cast<const uint8_t*>(W);
    auto decode_and_load = [&](int step, uint4 ra[A_ITERS], uint4 rb[B_ITERS], uint2 rb8[B_ITERS]) {
        const int kp = step / c_tiles;
        const int c0 = (step - kp * c_tiles) << 6;
        const int dw = kp % kw;
        const int r_kp = kp / kw;
        const int dh = r_kp % kh;
        const int dt = r_kp / kh;
        const int c = c0 + c_off;
        const bool c_ok = EXACT_K64 ? true : (c < in_c);

#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int64_t src_row = resolve_src_row<UPSAMPLE2X>(
                m0 + sr + i * ROW_STEP, M, t_sz, in_h, in_w, dt, dh, dw, pt, ph, pw);
            if (src_row >= 0 && c_ok) {
                ra[i] = *reinterpret_cast<const uint4*>(X + src_row * in_c + c);
            } else {
                ra[i] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < B_ITERS; ++j) {
            const int n_row = n0 + sr + j * ROW_STEP;
            if (n_row < N && c_ok) {
                const int64_t w_off =
                    static_cast<int64_t>(n_row) * w_n_stride + static_cast<int64_t>(kp) * w_pos_stride + c;
                if (FP8_W) {
                    rb8[j] = *reinterpret_cast<const uint2*>(W_fp8 + w_off);
                } else {
                    rb[j] = *reinterpret_cast<const uint4*>(W + w_off);
                }
            } else if (FP8_W) {
                rb8[j] = make_uint2(0, 0);
            } else {
                rb[j] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto store_tile = [&](const uint4 ra[A_ITERS], const uint4 rb[B_ITERS], const uint2 rb8[B_ITERS]) {
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            *reinterpret_cast<uint4*>(&sA[sr + i * ROW_STEP][c_off]) = ra[i];
        }
#pragma unroll
        for (int j = 0; j < B_ITERS; ++j) {
            if (FP8_W) {
                *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = decode_fp8_u2_to_f16_u4(rb8[j]);
            } else {
                *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = rb[j];
            }
        }
    };

    f32x8_t acc[M_FRAGS][N_FRAGS];
#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 ra[A_ITERS], rb[B_ITERS];
    uint2 rb8[B_ITERS];
    if (total_steps > 0) {
        decode_and_load(0, ra, rb, rb8);
        store_tile(ra, rb, rb8);
        lds_barrier();
    }

    const int ar = TILE_M_W * wm + l16;
    const int br = TILE_N_W * wn + l16;

    for (int step = 0; step < total_steps; ++step) {
        const bool more = (step + 1) < total_steps;
        if (more) {
            decode_and_load(step + 1, ra, rb, rb8);
        }

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            frag_t af[M_FRAGS];
            frag_t bf[N_FRAGS];
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i) {
                af[i] = Ops::load_frag(&sA[ar + 16 * i][ks + k_sub]);
            }
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) {
                bf[j] = Ops::load_frag(&sB[br + 16 * j][ks + k_sub]);
            }
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
                for (int j = 0; j < N_FRAGS; ++j) {
                    acc[i][j] = Ops::mma(af[i], bf[j], acc[i][j]);
                }
            }
        }

        if (more) {
            lds_barrier();
            store_tile(ra, rb, rb8);
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j) {
            const int n = n0 + TILE_N_W * wn + 16 * j + l16;
            if (n >= N) continue;
            const float bv = bias[n];
            const float sc = FP8_W ? (w_scale[n] * 256.0f) : 1.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + TILE_M_W * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    const int64_t o_idx = static_cast<int64_t>(m) * N + n;
                    float v = acc[i][j][e] * sc + bv;
                    if (ADD_SKIP) {
                        v += static_cast<float>(skip[o_idx]);
                    }
                    Y[o_idx] = static_cast<_Float16>(v);
                }
            }
        }
    }
#endif
}

// Pure-i32 W8A8 INT8 implicit-GEMM WMMA (LDK=80, 20 KiB LDS -> high occupancy on gfx1151).
template <int BM, int BN, int WM_CNT, int WN_CNT, bool UPSAMPLE2X, bool ADD_SKIP, bool EXACT_K64>
static __device__ __forceinline__ void turbovae_conv_wmma_w8a8_impl(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    const _Float16* __restrict__ skip,
    _Float16* __restrict__ Y,
    int M, int N, int in_c,
    int t_sz, int in_h, int in_w,
    int kt, int kh, int kw)
{
#if DUBU_HAS_WMMA
    using frag_t = typename WmmaI8Ops::frag_t;

    constexpr int BK = 64, LDK = 80, GM = 8;
    constexpr int TILE_M_W = BM / WM_CNT;
    constexpr int TILE_N_W = BN / WN_CNT;
    constexpr int M_FRAGS = TILE_M_W / 16;
    constexpr int N_FRAGS = TILE_N_W / 16;

    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & (WM_CNT - 1);
    const int wn = wave / WM_CNT;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 2;  // 0..63 (256t) or 0..31 (128t)
    const int sq = tid & 3;   // 0..3 (16 i8 = 16 B uint4)
    const int c_off = 16 * sq;

    const int pt = kt >> 1;
    const int ph = kh >> 1;
    const int pw = kw >> 1;
    const int k_pos = kt * kh * kw;
    const int c_tiles = EXACT_K64 ? (in_c >> 6) : ((in_c + 63) >> 6);
    const int total_steps = k_pos * c_tiles;
    constexpr int THREADS = WM_CNT * WN_CNT * 32;
    constexpr int ROW_STEP = THREADS >> 2;  // 64 for 256t, 32 for 128t
    constexpr int A_ITERS = BM / ROW_STEP;
    constexpr int B_ITERS = BN / ROW_STEP;

    const int64_t w_pos_stride = static_cast<int64_t>(in_c);
    const int64_t w_n_stride = static_cast<int64_t>(k_pos) * in_c;

    auto decode_and_load = [&](int step, uint4 ra[A_ITERS], uint4 rb[B_ITERS]) {
        const int kp = step / c_tiles;
        const int c0 = (step - kp * c_tiles) << 6;
        const int dw = kp % kw;
        const int r_kp = kp / kw;
        const int dh = r_kp % kh;
        const int dt = r_kp / kh;
        const int c = c0 + c_off;
        const bool c_ok = EXACT_K64 ? true : (c < in_c);

#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int64_t src_row = resolve_src_row<UPSAMPLE2X>(
                m0 + sr + i * ROW_STEP, M, t_sz, in_h, in_w, dt, dh, dw, pt, ph, pw);
            if (src_row >= 0 && c_ok) {
                ra[i] = *reinterpret_cast<const uint4*>(X_i8 + src_row * in_c + c);
            } else {
                ra[i] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < B_ITERS; ++j) {
            const int n_row = n0 + sr + j * ROW_STEP;
            if (n_row < N && c_ok) {
                rb[j] = *reinterpret_cast<const uint4*>(
                    W_i8 + static_cast<int64_t>(n_row) * w_n_stride + static_cast<int64_t>(kp) * w_pos_stride + c);
            } else {
                rb[j] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto store_tile = [&](const uint4 ra[A_ITERS], const uint4 rb[B_ITERS]) {
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            *reinterpret_cast<uint4*>(&sA[sr + i * ROW_STEP][c_off]) = ra[i];
        }
#pragma unroll
        for (int j = 0; j < B_ITERS; ++j) {
            *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = rb[j];
        }
    };

    i32x8_t acc[M_FRAGS][N_FRAGS];
#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            acc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 ra[A_ITERS], rb[B_ITERS];
    if (total_steps > 0) {
        decode_and_load(0, ra, rb);
        store_tile(ra, rb);
        lds_barrier();
    }

    const int ar = TILE_M_W * wm + l16;
    const int br = TILE_N_W * wn + l16;

    for (int step = 0; step < total_steps; ++step) {
        const bool more = (step + 1) < total_steps;
        if (more) {
            decode_and_load(step + 1, ra, rb);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            frag_t af[M_FRAGS];
            frag_t bf[N_FRAGS];
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i) {
                af[i] = WmmaI8Ops::load_frag(&sA[ar + 16 * i][ks + k_sub]);
            }
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) {
                bf[j] = WmmaI8Ops::load_frag(&sB[br + 16 * j][ks + k_sub]);
            }
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
                for (int j = 0; j < N_FRAGS; ++j) {
                    acc[i][j] = WmmaI8Ops::mma(af[i], bf[j], acc[i][j]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_tile(ra, rb);
            lds_barrier();
        }
    }

    const float xs = x_scale[0];
#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j) {
            const int n = n0 + TILE_N_W * wn + 16 * j + l16;
            if (n >= N) continue;
            const float bv = bias[n];
            const float sc = xs * w_scale[n];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + TILE_M_W * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    const int64_t o_idx = static_cast<int64_t>(m) * N + n;
                    float v = static_cast<float>(acc[i][j][e]) * sc + bv;
                    if (ADD_SKIP) {
                        v += static_cast<float>(skip[o_idx]);
                    }
                    Y[o_idx] = static_cast<_Float16>(v);
                }
            }
        }
    }
#endif
}

#define DECL_TURBOVAE_CONV_SET(SUFFIX, FP8_FLAG)                                                      \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64##SUFFIX(                                                                    \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 128, 2, 4, false, false, true, FP8_FLAG>(                            \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64_skip##SUFFIX(                                                               \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 128, 2, 4, false, true, true, FP8_FLAG>(                             \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64_up2x##SUFFIX(                                                               \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 128, 2, 4, true, false, true, FP8_FLAG>(                             \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_tail##SUFFIX(                                                                   \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 128, 2, 4, false, false, false, FP8_FLAG>(                           \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64##SUFFIX(                                                                     \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 64, 4, 2, false, false, true, FP8_FLAG>(                             \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64_skip##SUFFIX(                                                                \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 64, 4, 2, false, true, true, FP8_FLAG>(                              \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64_up2x##SUFFIX(                                                                \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<128, 64, 4, 2, true, false, true, FP8_FLAG>(                              \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(128)                                                     \
turbovae_conv_64x64_k64##SUFFIX(                                                                      \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<64, 64, 2, 2, false, false, true, FP8_FLAG>(                              \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(128)                                                     \
turbovae_conv_64x64_k64_skip##SUFFIX(                                                                 \
    const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
    _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
    turbovae_conv_wmma_impl<64, 64, 2, 2, false, true, true, FP8_FLAG>(                               \
        X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}

DECL_TURBOVAE_CONV_SET(, false)
DECL_TURBOVAE_CONV_SET(_fp8, true)

extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, false, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_skip_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, true, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_up2x_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, true, false, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_tail_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, false, false>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, false, false, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_skip_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, false, true, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_up2x_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, true, false, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(128)
turbovae_conv_64x64_k64_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<64, 64, 2, 2, false, false, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(128)
turbovae_conv_64x64_k64_skip_w8(
    const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
    const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
    turbovae_conv_wmma_w8a8_impl<64, 64, 2, 2, false, true, true>(
        X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
"#;

    struct ConvFnSet {
        c128x128: HipFunction,
        c128x128_skip: HipFunction,
        c128x128_up2x: HipFunction,
        c128x128_tail: HipFunction,
        c128x64: HipFunction,
        c128x64_skip: HipFunction,
        c128x64_up2x: HipFunction,
        c64x64: HipFunction,
        c64x64_skip: HipFunction,
    }

    impl ConvFnSet {
        fn load(api: &HipApi, module: HipModule, suffix: &str) -> Result<Self, String> {
            Ok(Self {
                c128x128: get_fn(api, module, &format!("turbovae_conv_128x128_k64{suffix}"))?,
                c128x128_skip: get_fn(
                    api,
                    module,
                    &format!("turbovae_conv_128x128_k64_skip{suffix}"),
                )?,
                c128x128_up2x: get_fn(
                    api,
                    module,
                    &format!("turbovae_conv_128x128_k64_up2x{suffix}"),
                )?,
                c128x128_tail: get_fn(api, module, &format!("turbovae_conv_128x128_tail{suffix}"))?,
                c128x64: get_fn(api, module, &format!("turbovae_conv_128x64_k64{suffix}"))?,
                c128x64_skip: get_fn(
                    api,
                    module,
                    &format!("turbovae_conv_128x64_k64_skip{suffix}"),
                )?,
                c128x64_up2x: get_fn(
                    api,
                    module,
                    &format!("turbovae_conv_128x64_k64_up2x{suffix}"),
                )?,
                c64x64: get_fn(api, module, &format!("turbovae_conv_64x64_k64{suffix}"))?,
                c64x64_skip: get_fn(
                    api,
                    module,
                    &format!("turbovae_conv_64x64_k64_skip{suffix}"),
                )?,
            })
        }

        fn select(
            &self,
            rows: usize,
            out_c: usize,
            in_c: usize,
            upsample2x: bool,
            has_skip: bool,
        ) -> (HipFunction, c_uint, c_uint) {
            if !in_c.is_multiple_of(64) {
                let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
                (self.c128x128_tail, 256, g)
            } else if upsample2x {
                if out_c >= 128 {
                    let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
                    (self.c128x128_up2x, 256, g)
                } else {
                    let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
                    (self.c128x64_up2x, 256, g)
                }
            } else if rows <= 1024 && out_c >= 64 {
                let g = (rows.div_ceil(64) * out_c.div_ceil(64)) as c_uint;
                if has_skip {
                    (self.c64x64_skip, 128, g)
                } else {
                    (self.c64x64, 128, g)
                }
            } else if out_c >= 128 {
                let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
                if has_skip {
                    (self.c128x128_skip, 256, g)
                } else {
                    (self.c128x128, 256, g)
                }
            } else {
                let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
                if has_skip {
                    (self.c128x64_skip, 256, g)
                } else {
                    (self.c128x64, 256, g)
                }
            }
        }
    }

    struct TurboVaeHipModule {
        api: &'static HipApi,
        _module: HipModule,
        ncthw_to_cl_f16: HipFunction,
        unpatchify_cl_f16: HipFunction,
        time_upsample_f16: HipFunction,
        rmsnorm_act_f16: HipFunction,
        amax_f16_to_scale: HipFunction,
        quant_f16_to_i8: HipFunction,
        f16_convs: ConvFnSet,
        fp8_convs: ConvFnSet,
        w8_convs: ConvFnSet,
    }

    // SAFETY: Compiled HIP module and function handles are process-global and immutable.
    unsafe impl Send for TurboVaeHipModule {}
    unsafe impl Sync for TurboVaeHipModule {}

    fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
        if rc != HIP_SUCCESS || func.is_null() {
            return Err(format!("hipModuleGetFunction({name}) failed ({rc})"));
        }
        Ok(func)
    }

    fn get_module() -> Option<&'static TurboVaeHipModule> {
        static MOD: OnceLock<Option<TurboVaeHipModule>> = OnceLock::new();
        MOD.get_or_init(|| {
            let api = crate::kernels::hiprtc::ffi::get_api()?;
            let arch = crate::kernels::hiprtc::ffi::detect_gfx_arch()?;
            if !arch.starts_with("gfx11") && !arch.starts_with("gfx120") {
                return None;
            }
            let prelude = include_str!("../../kernels/hiprtc/src/01_prelude.hip");
            let full_src = format!("{prelude}\n{KERNEL_BODY}");
            let hsaco = match api.compile_hsaco(&full_src, "magi2_turbovae_wmma.hip", &arch) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!("magi2_turbovae hiprtc compile failed: {e}");
                    return None;
                }
            };
            let mut module: HipModule = std::ptr::null_mut();
            let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
            if rc != HIP_SUCCESS || module.is_null() {
                tracing::warn!("magi2_turbovae hipModuleLoadData failed ({rc})");
                return None;
            }
            let loaded = (|| -> Result<TurboVaeHipModule, String> {
                Ok(TurboVaeHipModule {
                    api,
                    _module: module,
                    ncthw_to_cl_f16: get_fn(api, module, "turbovae_ncthw_f32_to_cl_f16")?,
                    unpatchify_cl_f16: get_fn(
                        api,
                        module,
                        "turbovae_unpatchify_cl_f16_to_ncthw_f32",
                    )?,
                    time_upsample_f16: get_fn(api, module, "turbovae_time_upsample_cl_f16")?,
                    rmsnorm_act_f16: get_fn(api, module, "turbovae_rmsnorm_act_cl_f16")?,
                    amax_f16_to_scale: get_fn(api, module, "turbovae_amax_f16_to_scale")?,
                    quant_f16_to_i8: get_fn(api, module, "turbovae_quant_f16_to_i8")?,
                    f16_convs: ConvFnSet::load(api, module, "")?,
                    fp8_convs: ConvFnSet::load(api, module, "_fp8")?,
                    w8_convs: ConvFnSet::load(api, module, "_w8")?,
                })
            })();
            match loaded {
                Ok(m) => Some(m),
                Err(e) => {
                    tracing::warn!("magi2_turbovae kernel load failed: {e}");
                    None
                }
            }
        })
        .as_ref()
    }

    fn hip_err(msg: &'static str) -> ServerError {
        ServerError::Generic {
            reason: msg.to_string(),
            backtrace: cubecl::backtrace::BackTrace::capture(),
        }
    }

    unsafe fn launch_hip<const N: usize>(
        dev: &Device,
        inputs: &[cubecl::server::Handle; N],
        output: &GpuBuffer,
        f: impl FnOnce(HipStream, [HipDevicePtr; N], HipDevicePtr) -> Result<(), ServerError>
        + Send
        + 'static,
    ) -> bool {
        let outs = [output.handle.clone()];
        unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                inputs,
                &outs,
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("turbovae hip_wmma unsupported in graph capture"));
                    }
                    let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                    let out = writes[0].ptr.cast::<c_void>();
                    if ins.iter().any(|p| p.is_null()) || out.is_null() {
                        return Err(hip_err("turbovae hip_wmma null ptr"));
                    }
                    f(stream.cast(), ins, out)
                },
            )
        }
        .is_ok()
    }

    pub fn is_supported(
        dev: &Device,
        cpu: &Magi2TurboVaed,
        precision: GpuTurboVaedPrecision,
    ) -> bool {
        if !crate::kernels::hiprtc::can_use_hiprtc(dev) {
            return false;
        }
        let ok_arch = match precision {
            GpuTurboVaedPrecision::F16Packed | GpuTurboVaedPrecision::Fp8E4M3 => {
                dev.supports_cmma_f16_f32
            }
            GpuTurboVaedPrecision::W8A8Int8 => dev.supports_cmma_i8_i32,
            GpuTurboVaedPrecision::F32 => false,
        };
        if !ok_arch {
            return false;
        }
        let align = if precision == GpuTurboVaedPrecision::W8A8Int8 {
            16
        } else {
            8
        };
        if !cpu.weights.conv_in.in_c.is_multiple_of(align) {
            return false;
        }
        for up in &cpu.weights.up_blocks {
            if let Some(us) = &up.upsampler
                && !us.resample_conv.in_c.is_multiple_of(64)
            {
                return false;
            }
            for r in &up.resnets {
                if !r.conv1.in_c.is_multiple_of(64) || !r.conv2.in_c.is_multiple_of(64) {
                    return false;
                }
            }
        }
        get_module().is_some()
    }

    struct HipConv {
        w_q: GpuBuffer,
        w_scale: Option<GpuBuffer>,
        bias: GpuBuffer,
        precision: GpuTurboVaedPrecision,
        out_c: usize,
        in_c: usize,
        kt: usize,
        kh: usize,
        kw: usize,
    }

    impl HipConv {
        fn upload(
            dev: &Device,
            reord: &[f32],
            bias: &[f32],
            precision: GpuTurboVaedPrecision,
            out_c: usize,
            in_c: usize,
            kt: usize,
            kh: usize,
            kw: usize,
        ) -> Option<Self> {
            let k_total = kt * kh * kw * in_c;
            let (w_q, w_scale) = match precision {
                GpuTurboVaedPrecision::Fp8E4M3 => {
                    let (p, s) = encode_fp8_e4m3_rows(reord, out_c, k_total).ok()?;
                    (dev.create_u32(&p), Some(dev.create_f32(&s)))
                }
                GpuTurboVaedPrecision::W8A8Int8 => {
                    let (p, s) = encode_w8_int8_rows(reord, out_c, k_total).ok()?;
                    (dev.create_u32(&p), Some(dev.create_f32(&s)))
                }
                _ => (dev.create_u32(&pack_f16_u32(reord)), None),
            };
            Some(Self {
                w_q,
                w_scale,
                bias: dev.create_f32(bias),
                precision,
                out_c,
                in_c,
                kt,
                kh,
                kw,
            })
        }

        fn from_3d(
            dev: &Device,
            c: &Conv3dWeights,
            precision: GpuTurboVaedPrecision,
        ) -> Option<Self> {
            let reord = reorder_conv3d_to_okc(c);
            Self::upload(
                dev, &reord, &c.bias, precision, c.out_c, c.in_c, c.kt, c.kh, c.kw,
            )
        }

        fn from_2d(
            dev: &Device,
            c: &Conv2dWeights,
            precision: GpuTurboVaedPrecision,
        ) -> Option<Self> {
            let reord = reorder_conv2d_to_okc(c);
            Self::upload(
                dev, &reord, &c.bias, precision, c.out_c, c.in_c, 1, c.kh, c.kw,
            )
        }

        fn weight_bytes(&self) -> usize {
            self.w_q.byte_len()
                + self.w_scale.as_ref().map_or(0, GpuBuffer::byte_len)
                + self.bias.byte_len()
        }

        #[allow(clippy::too_many_arguments)]
        fn forward(
            &self,
            dev: &Device,
            m: &'static TurboVaeHipModule,
            x_f16: &GpuBuffer,
            b: usize,
            t: usize,
            in_h: usize,
            in_w: usize,
            upsample2x: bool,
            skip_f16: Option<&GpuBuffer>,
        ) -> Result<GpuBuffer> {
            let out_h = if upsample2x { in_h * 2 } else { in_h };
            let out_w = if upsample2x { in_w * 2 } else { in_w };
            let rows = b * t * out_h * out_w;
            let out_elems_f16 = rows * self.out_c;
            let out = dev.empty_u32(out_elems_f16.div_ceil(2));
            let has_skip = skip_f16.is_some();
            let api = m.api;
            let (m_i, n_i, c_i) = (rows as c_int, self.out_c as c_int, self.in_c as c_int);
            let (t_i, h_i, w_i) = (t as c_int, in_h as c_int, in_w as c_int);
            let (kt_i, kh_i, kw_i) = (self.kt as c_int, self.kh as c_int, self.kw as c_int);
            let skip_handle = skip_f16.unwrap_or(x_f16).handle.clone();

            if self.precision == GpuTurboVaedPrecision::W8A8Int8 {
                let x_elems = (b * t * in_h * in_w * self.in_c) as c_uint;
                let x_scale = dev.empty_f32(1);
                let x_i8 = dev.empty_u32((x_elems as usize).div_ceil(4));
                let f_amax = m.amax_f16_to_scale as usize;
                let ok_a = unsafe {
                    launch_hip(
                        dev,
                        &[x_f16.handle.clone()],
                        &x_scale,
                        move |stream, [xp], sp| {
                            let mut px = xp;
                            let mut ps = sp;
                            let mut pn = x_elems;
                            let mut params: [*mut c_void; 3] = [
                                (&mut px as *mut HipDevicePtr).cast(),
                                (&mut ps as *mut HipDevicePtr).cast(),
                                (&mut pn as *mut c_uint).cast(),
                            ];
                            let rc = (api.hip_module_launch_kernel)(
                                f_amax as HipFunction,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            );
                            if rc != HIP_SUCCESS {
                                return Err(hip_err("turbovae_amax_f16_to_scale failed"));
                            }
                            Ok(())
                        },
                    )
                };
                ensure!(ok_a, "turbovae_amax_f16_to_scale enqueue failed");
                dev.record_launch();

                let f_q = m.quant_f16_to_i8 as usize;
                let total_work = (x_elems / 8) + (x_elems & 7);
                let gx_q = total_work.div_ceil(256).max(1);
                let ok_q = unsafe {
                    launch_hip(
                        dev,
                        &[x_f16.handle.clone(), x_scale.handle.clone()],
                        &x_i8,
                        move |stream, [xp, sp], qp| {
                            let mut px = xp;
                            let mut ps = sp;
                            let mut pq = qp;
                            let mut pn = x_elems;
                            let mut params: [*mut c_void; 4] = [
                                (&mut px as *mut HipDevicePtr).cast(),
                                (&mut ps as *mut HipDevicePtr).cast(),
                                (&mut pq as *mut HipDevicePtr).cast(),
                                (&mut pn as *mut c_uint).cast(),
                            ];
                            let rc = (api.hip_module_launch_kernel)(
                                f_q as HipFunction,
                                gx_q,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            );
                            if rc != HIP_SUCCESS {
                                return Err(hip_err("turbovae_quant_f16_to_i8 failed"));
                            }
                            Ok(())
                        },
                    )
                };
                ensure!(ok_q, "turbovae_quant_f16_to_i8 enqueue failed");
                dev.record_launch();

                let (func, bx, gx) = m
                    .w8_convs
                    .select(rows, self.out_c, self.in_c, upsample2x, has_skip);
                let f_addr = func as usize;
                let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
                let inputs = [
                    x_i8.handle.clone(),
                    x_scale.handle.clone(),
                    self.w_q.handle.clone(),
                    ws_handle,
                    self.bias.handle.clone(),
                    skip_handle,
                ];
                let ok = unsafe {
                    launch_hip(
                        dev,
                        &inputs,
                        &out,
                        move |stream, [xp, xsp, wp, wsp, bp, sp], yp| {
                            let mut p_x = xp;
                            let mut p_xs = xsp;
                            let mut p_w = wp;
                            let mut p_ws = wsp;
                            let mut p_b = bp;
                            let mut p_s = sp;
                            let mut p_y = yp;
                            let mut pm = m_i;
                            let mut pn = n_i;
                            let mut pc = c_i;
                            let mut pt = t_i;
                            let mut ph = h_i;
                            let mut pw = w_i;
                            let mut pkt = kt_i;
                            let mut pkh = kh_i;
                            let mut pkw = kw_i;
                            let mut params: [*mut c_void; 16] = [
                                (&mut p_x as *mut HipDevicePtr).cast(),
                                (&mut p_xs as *mut HipDevicePtr).cast(),
                                (&mut p_w as *mut HipDevicePtr).cast(),
                                (&mut p_ws as *mut HipDevicePtr).cast(),
                                (&mut p_b as *mut HipDevicePtr).cast(),
                                (&mut p_s as *mut HipDevicePtr).cast(),
                                (&mut p_y as *mut HipDevicePtr).cast(),
                                (&mut pm as *mut c_int).cast(),
                                (&mut pn as *mut c_int).cast(),
                                (&mut pc as *mut c_int).cast(),
                                (&mut pt as *mut c_int).cast(),
                                (&mut ph as *mut c_int).cast(),
                                (&mut pw as *mut c_int).cast(),
                                (&mut pkt as *mut c_int).cast(),
                                (&mut pkh as *mut c_int).cast(),
                                (&mut pkw as *mut c_int).cast(),
                            ];
                            let rc = (api.hip_module_launch_kernel)(
                                f_addr as HipFunction,
                                gx.max(1),
                                1,
                                1,
                                bx,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            );
                            if rc != HIP_SUCCESS {
                                return Err(hip_err("turbovae_conv_wmma_w8 launch failed"));
                            }
                            Ok(())
                        },
                    )
                };
                ensure!(ok, "turbovae_conv_wmma_w8 enqueue failed");
                dev.record_launch();
                return Ok(out);
            }

            let fn_set = if self.precision == GpuTurboVaedPrecision::Fp8E4M3 {
                &m.fp8_convs
            } else {
                &m.f16_convs
            };
            let (func, bx, gx) = fn_set.select(rows, self.out_c, self.in_c, upsample2x, has_skip);
            let f_addr = func as usize;
            let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
            let inputs = [
                x_f16.handle.clone(),
                self.w_q.handle.clone(),
                ws_handle,
                self.bias.handle.clone(),
                skip_handle,
            ];
            let ok = unsafe {
                launch_hip(
                    dev,
                    &inputs,
                    &out,
                    move |stream, [xp, wp, wsp, bp, sp], yp| {
                        let mut p_x = xp;
                        let mut p_w = wp;
                        let mut p_ws = wsp;
                        let mut p_b = bp;
                        let mut p_s = sp;
                        let mut p_y = yp;
                        let mut pm = m_i;
                        let mut pn = n_i;
                        let mut pc = c_i;
                        let mut pt = t_i;
                        let mut ph = h_i;
                        let mut pw = w_i;
                        let mut pkt = kt_i;
                        let mut pkh = kh_i;
                        let mut pkw = kw_i;
                        let mut params: [*mut c_void; 15] = [
                            (&mut p_x as *mut HipDevicePtr).cast(),
                            (&mut p_w as *mut HipDevicePtr).cast(),
                            (&mut p_ws as *mut HipDevicePtr).cast(),
                            (&mut p_b as *mut HipDevicePtr).cast(),
                            (&mut p_s as *mut HipDevicePtr).cast(),
                            (&mut p_y as *mut HipDevicePtr).cast(),
                            (&mut pm as *mut c_int).cast(),
                            (&mut pn as *mut c_int).cast(),
                            (&mut pc as *mut c_int).cast(),
                            (&mut pt as *mut c_int).cast(),
                            (&mut ph as *mut c_int).cast(),
                            (&mut pw as *mut c_int).cast(),
                            (&mut pkt as *mut c_int).cast(),
                            (&mut pkh as *mut c_int).cast(),
                            (&mut pkw as *mut c_int).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_addr as HipFunction,
                            gx.max(1),
                            1,
                            1,
                            bx,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_conv_wmma launch failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok, "turbovae_conv_wmma enqueue failed");
            dev.record_launch();
            Ok(out)
        }
    }

    struct HipResNet {
        conv1: HipConv,
        conv2: HipConv,
        shortcut: Option<HipConv>,
        use_relu: bool,
        norm3_eps: f32,
    }

    impl HipResNet {
        fn from_host(
            dev: &Device,
            r: &ResNet3dWeights,
            precision: GpuTurboVaedPrecision,
        ) -> Option<Self> {
            let shortcut = match r.conv_shortcut.as_ref() {
                Some(c) => Some(HipConv::from_3d(dev, c, precision)?),
                None => None,
            };
            Some(Self {
                conv1: HipConv::from_3d(dev, &r.conv1, precision)?,
                conv2: HipConv::from_3d(dev, &r.conv2, precision)?,
                shortcut,
                use_relu: r.use_relu_before_conv1,
                norm3_eps: r.norm3_eps,
            })
        }

        fn weight_bytes(&self) -> usize {
            self.conv1.weight_bytes()
                + self.conv2.weight_bytes()
                + self.shortcut.as_ref().map_or(0, HipConv::weight_bytes)
        }
    }

    struct HipUpBlock {
        conv_in: Option<HipResNet>,
        resample: Option<(HipConv, Option<HipConv>)>,
        resnets: Vec<HipResNet>,
    }

    impl HipUpBlock {
        fn weight_bytes(&self) -> usize {
            self.conv_in.as_ref().map_or(0, HipResNet::weight_bytes)
                + self.resample.as_ref().map_or(0, |(c2, tc)| {
                    c2.weight_bytes() + tc.as_ref().map_or(0, HipConv::weight_bytes)
                })
                + self
                    .resnets
                    .iter()
                    .map(HipResNet::weight_bytes)
                    .sum::<usize>()
        }
    }

    pub struct HipTurboVaedWmma {
        dev: Arc<Device>,
        module: &'static TurboVaeHipModule,
        config: Magi2TurboVaedConfig,
        conv_in: HipConv,
        mid_resnets: Vec<HipResNet>,
        up_blocks: Vec<HipUpBlock>,
        conv_out: HipConv,
        mean: Vec<f32>,
        std: Vec<f32>,
    }

    impl HipTurboVaedWmma {
        pub fn try_new(
            dev: Arc<Device>,
            cpu: &Magi2TurboVaed,
            precision: GpuTurboVaedPrecision,
        ) -> Option<Self> {
            if !is_supported(&dev, cpu, precision) {
                return None;
            }
            let module = get_module()?;
            let conv_in = HipConv::from_3d(&dev, &cpu.weights.conv_in, precision)?;
            let mut mid_resnets = Vec::with_capacity(cpu.weights.mid_resnets.len());
            for r in &cpu.weights.mid_resnets {
                mid_resnets.push(HipResNet::from_host(&dev, r, precision)?);
            }
            let mut up_blocks = Vec::with_capacity(cpu.weights.up_blocks.len());
            for u in &cpu.weights.up_blocks {
                let conv_in_u = match u.conv_in.as_ref() {
                    Some(r) => Some(HipResNet::from_host(&dev, r, precision)?),
                    None => None,
                };
                let resample = match u.upsampler.as_ref() {
                    Some(us) => {
                        let c2 = HipConv::from_2d(&dev, &us.resample_conv, precision)?;
                        let tc = match us.time_conv.as_ref() {
                            Some(c) => Some(HipConv::from_3d(&dev, c, precision)?),
                            None => None,
                        };
                        Some((c2, tc))
                    }
                    None => None,
                };
                let mut resnets = Vec::with_capacity(u.resnets.len());
                for r in &u.resnets {
                    resnets.push(HipResNet::from_host(&dev, r, precision)?);
                }
                up_blocks.push(HipUpBlock {
                    conv_in: conv_in_u,
                    resample,
                    resnets,
                });
            }
            let conv_out = HipConv::from_3d(&dev, &cpu.weights.conv_out, precision)?;
            Some(Self {
                dev,
                module,
                config: cpu.config.clone(),
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
                mean: cpu.weights.mean.clone(),
                std: cpu.weights.std.clone(),
            })
        }

        pub fn weight_bytes(&self) -> usize {
            self.conv_in.weight_bytes()
                + self
                    .mid_resnets
                    .iter()
                    .map(HipResNet::weight_bytes)
                    .sum::<usize>()
                + self
                    .up_blocks
                    .iter()
                    .map(HipUpBlock::weight_bytes)
                    .sum::<usize>()
                + self.conv_out.weight_bytes()
        }

        fn rmsnorm_act_f16(
            &self,
            x_f16: &GpuBuffer,
            rows: usize,
            cols: usize,
            eps: f32,
            act_mode: u32,
        ) -> Result<GpuBuffer> {
            let out = self.dev.empty_u32((rows * cols).div_ceil(2));
            let api = self.module.api;
            let f_addr = self.module.rmsnorm_act_f16 as usize;
            let gx = rows.div_ceil(8).max(1) as c_uint;
            let (rows_u, cols_u, mode_u) = (rows as c_uint, cols as c_uint, act_mode as c_uint);
            let inputs = [x_f16.handle.clone()];
            let ok = unsafe {
                launch_hip(&self.dev, &inputs, &out, move |stream, [xp], yp| {
                    let mut p_x = xp;
                    let mut p_y = yp;
                    let mut pr = rows_u;
                    let mut pc = cols_u;
                    let mut pe = eps;
                    let mut pm = mode_u;
                    let mut params: [*mut c_void; 6] = [
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut p_y as *mut HipDevicePtr).cast(),
                        (&mut pr as *mut c_uint).cast(),
                        (&mut pc as *mut c_uint).cast(),
                        (&mut pe as *mut f32).cast(),
                        (&mut pm as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_addr as HipFunction,
                        gx,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("turbovae_rmsnorm_act_cl_f16 launch failed"));
                    }
                    Ok(())
                })
            };
            ensure!(ok, "turbovae_rmsnorm_act_cl_f16 enqueue failed");
            self.dev.record_launch();
            Ok(out)
        }

        fn resnet(
            &self,
            inputs: &GpuBuffer,
            b: usize,
            c: usize,
            t: usize,
            h: usize,
            w: usize,
            res: &HipResNet,
        ) -> Result<GpuBuffer> {
            let rows = b * t * h * w;
            let act1 = if res.use_relu { 2u32 } else { 1u32 };
            let n1 = self.rmsnorm_act_f16(inputs, rows, c, 1e-8, act1)?;
            let h1 = res
                .conv1
                .forward(&self.dev, self.module, &n1, b, t, h, w, false, None)?;
            let out_c = res.conv1.out_c;
            let n2 = self.rmsnorm_act_f16(&h1, rows, out_c, 1e-8, 1u32)?;
            let skip_buf = if let Some(sc) = &res.shortcut {
                let ns = self.rmsnorm_act_f16(inputs, rows, c, res.norm3_eps, 0u32)?;
                sc.forward(&self.dev, self.module, &ns, b, t, h, w, false, None)?
            } else {
                inputs.clone()
            };
            res.conv2.forward(
                &self.dev,
                self.module,
                &n2,
                b,
                t,
                h,
                w,
                false,
                Some(&skip_buf),
            )
        }

        fn decode_chunk(
            &self,
            z: &[f32],
            b: usize,
            t: usize,
            h: usize,
            w: usize,
            is_first_chunk: bool,
        ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
            let profile = std::env::var_os("DUBU_MAGI2_PROFILE").is_some();
            let sync_ms = |t0: std::time::Instant, dev: &Device, label: &str| {
                if profile {
                    let _ = cubecl::future::block_on(dev.client.sync());
                    eprintln!(
                        "  [turbovae-wmma] {label}: {:.2} ms",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
            };

            let api = self.module.api;
            let in_c = self.config.latent_channels;
            let z_ncthw = self.dev.create_f32(z);
            let total_in = b * in_c * t * h * w;
            let x_cl = self.dev.empty_u32(total_in.div_ceil(2));
            let f_in = self.module.ncthw_to_cl_f16 as usize;
            let (tot_u, ch_u, sp_u) = (total_in as c_uint, in_c as c_uint, (t * h * w) as c_uint);
            let ok_in = unsafe {
                launch_hip(
                    &self.dev,
                    &[z_ncthw.handle.clone()],
                    &x_cl,
                    move |stream, [zp], xp| {
                        let mut p_z = zp;
                        let mut p_x = xp;
                        let mut pt = tot_u;
                        let mut pc = ch_u;
                        let mut ps = sp_u;
                        let mut params: [*mut c_void; 5] = [
                            (&mut p_z as *mut HipDevicePtr).cast(),
                            (&mut p_x as *mut HipDevicePtr).cast(),
                            (&mut pt as *mut c_uint).cast(),
                            (&mut pc as *mut c_uint).cast(),
                            (&mut ps as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_in as HipFunction,
                            tot_u.div_ceil(256).max(1),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_ncthw_f32_to_cl_f16 launch failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok_in, "turbovae_ncthw_f32_to_cl_f16 enqueue failed");
            self.dev.record_launch();

            let t_stage = std::time::Instant::now();
            let mut x =
                self.conv_in
                    .forward(&self.dev, self.module, &x_cl, b, t, h, w, false, None)?;
            let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (self.conv_in.out_c, t, h, w);
            for res in &self.mid_resnets {
                x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
            }
            sync_ms(t_stage, &self.dev, "conv_in+mid");

            for (bi, up) in self.up_blocks.iter().enumerate() {
                let tb = std::time::Instant::now();
                if let Some(res_in) = &up.conv_in {
                    x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res_in)?;
                    cur_c = res_in.conv2.out_c;
                }
                if let Some((c2, tc_opt)) = &up.resample {
                    if let Some(tc) = tc_opt {
                        let y = tc.forward(
                            &self.dev,
                            self.module,
                            &x,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            false,
                            None,
                        )?;
                        let drop = usize::from(is_first_chunk);
                        let next_t = cur_t * 2 - drop;
                        let total_t = b * cur_c * next_t * cur_h * cur_w;
                        let zt = self.dev.empty_u32(total_t.div_ceil(2));
                        let total_v4 = (total_t / 4) as c_uint;
                        let ch_v4 = (cur_c / 4) as c_uint;
                        let (it_u, ot_u, hw_u, d_u) = (
                            cur_t as c_uint,
                            next_t as c_uint,
                            (cur_h * cur_w) as c_uint,
                            drop as c_uint,
                        );
                        let f_tu = self.module.time_upsample_f16 as usize;
                        let ok_tu = unsafe {
                            launch_hip(
                                &self.dev,
                                &[y.handle.clone()],
                                &zt,
                                move |stream, [yp], op| {
                                    let mut p_y = yp;
                                    let mut p_o = op;
                                    let mut ptv = total_v4;
                                    let mut pcv = ch_v4;
                                    let mut pit = it_u;
                                    let mut pot = ot_u;
                                    let mut phw = hw_u;
                                    let mut pd = d_u;
                                    let mut params: [*mut c_void; 8] = [
                                        (&mut p_y as *mut HipDevicePtr).cast(),
                                        (&mut p_o as *mut HipDevicePtr).cast(),
                                        (&mut ptv as *mut c_uint).cast(),
                                        (&mut pcv as *mut c_uint).cast(),
                                        (&mut pit as *mut c_uint).cast(),
                                        (&mut pot as *mut c_uint).cast(),
                                        (&mut phw as *mut c_uint).cast(),
                                        (&mut pd as *mut c_uint).cast(),
                                    ];
                                    let rc = (api.hip_module_launch_kernel)(
                                        f_tu as HipFunction,
                                        total_v4.div_ceil(256).max(1),
                                        1,
                                        1,
                                        256,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        params.as_mut_ptr(),
                                        std::ptr::null_mut(),
                                    );
                                    if rc != HIP_SUCCESS {
                                        return Err(hip_err(
                                            "turbovae_time_upsample_cl_f16 launch failed",
                                        ));
                                    }
                                    Ok(())
                                },
                            )
                        };
                        ensure!(ok_tu, "turbovae_time_upsample_cl_f16 enqueue failed");
                        self.dev.record_launch();
                        x = zt;
                        cur_t = next_t;
                    }
                    x = c2.forward(
                        &self.dev,
                        self.module,
                        &x,
                        b,
                        cur_t,
                        cur_h,
                        cur_w,
                        true,
                        None,
                    )?;
                    cur_c = c2.out_c;
                    cur_h *= 2;
                    cur_w *= 2;
                }
                for res in &up.resnets {
                    x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
                }
                sync_ms(
                    tb,
                    &self.dev,
                    &format!("up_block[{bi}] c={cur_c} t={cur_t} {cur_h}x{cur_w}"),
                );
            }

            let t_out = std::time::Instant::now();
            let rows = b * cur_t * cur_h * cur_w;
            x = self.rmsnorm_act_f16(&x, rows, cur_c, 1e-8, 1u32)?;
            x = self.conv_out.forward(
                &self.dev,
                self.module,
                &x,
                b,
                cur_t,
                cur_h,
                cur_w,
                false,
                None,
            )?;

            let p = self.config.patch_size;
            let out_c = self.conv_out.out_c / (p * p);
            let nh = cur_h * p;
            let nw = cur_w * p;
            let total_p = b * out_c * cur_t * nh * nw;
            let out = self.dev.empty_f32(total_p);
            let f_up = self.module.unpatchify_cl_f16 as usize;
            let (tp_u, oc_u, t_u, h_u, w_u, p_u) = (
                total_p as c_uint,
                out_c as c_uint,
                cur_t as c_uint,
                cur_h as c_uint,
                cur_w as c_uint,
                p as c_uint,
            );
            let ok_up = unsafe {
                launch_hip(
                    &self.dev,
                    &[x.handle.clone()],
                    &out,
                    move |stream, [xp], op| {
                        let mut p_x = xp;
                        let mut p_o = op;
                        let mut ptp = tp_u;
                        let mut poc = oc_u;
                        let mut pt = t_u;
                        let mut ph = h_u;
                        let mut pw = w_u;
                        let mut pp = p_u;
                        let mut params: [*mut c_void; 8] = [
                            (&mut p_x as *mut HipDevicePtr).cast(),
                            (&mut p_o as *mut HipDevicePtr).cast(),
                            (&mut ptp as *mut c_uint).cast(),
                            (&mut poc as *mut c_uint).cast(),
                            (&mut pt as *mut c_uint).cast(),
                            (&mut ph as *mut c_uint).cast(),
                            (&mut pw as *mut c_uint).cast(),
                            (&mut pp as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_up as HipFunction,
                            tp_u.div_ceil(256).max(1),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err(
                                "turbovae_unpatchify_cl_f16_to_ncthw_f32 launch failed",
                            ));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(
                ok_up,
                "turbovae_unpatchify_cl_f16_to_ncthw_f32 enqueue failed"
            );
            self.dev.record_launch();
            sync_ms(t_out, &self.dev, "conv_out+unpatchify");

            let host = self
                .dev
                .read_f32(&out)
                .map_err(|e| anyhow::anyhow!("read_f32 turbovae hip_wmma: {e}"))?;
            Ok((host, out_c, cur_t, nh, nw))
        }

        pub fn decode(
            &self,
            latents: &[f32],
            b: usize,
            frames: usize,
            h: usize,
            w: usize,
        ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
            let c = self.config.latent_channels;
            ensure!(
                latents.len() == b * c * frames * h * w,
                "latent buffer len mismatch"
            );
            let mut z = vec![0.0f32; latents.len()];
            for bi in 0..b {
                for ci in 0..c {
                    let m = self.mean[ci];
                    let s = self.std[ci];
                    let off = (bi * c + ci) * frames * h * w;
                    for i in 0..(frames * h * w) {
                        z[off + i] = latents[off + i] * s + m;
                    }
                }
            }
            let first = self.config.first_chunk_size;
            let step = self.config.step_size;
            let t_ratio = self.config.temporal_compression_ratio;
            let overlap_px = t_ratio;
            let pad_frames = if frames < first {
                first - frames
            } else if !(frames - first).is_multiple_of(step) {
                step - (frames - first) % step
            } else {
                0
            };
            let total_t = frames + pad_frames;
            let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

            if total_t == first {
                let (mut out, oc, ot, oh, ow) =
                    self.decode_chunk(&z_pad, b, total_t, h, w, true)?;
                if pad_frames > 0 {
                    let keep_t = ot.saturating_sub(pad_frames * t_ratio);
                    out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
                    return Ok((out, oc, keep_t, oh, ow));
                }
                return Ok((out, oc, ot, oh, ow));
            }

            let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
            let (c0, oc, t0, oh, ow) = {
                let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
                self.decode_chunk(&sub, b, first + 1, h, w, true)?
            };
            let keep0 = t0 - overlap_px;
            chunks.push((slice_time(&c0, b, oc, t0, oh, ow, 0, keep0), keep0));

            let mut i = first;
            while i < total_t {
                let is_last = i + step == total_t;
                let left = i - 1;
                let right = if is_last { i + step } else { i + step + 1 };
                let sub_t = right - left;
                let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
                let (ck, _, tk, _, _) = self.decode_chunk(&sub, b, sub_t, h, w, false)?;
                let end_t = if is_last { tk } else { tk - overlap_px };
                let keep = end_t - overlap_px;
                chunks.push((slice_time(&ck, b, oc, tk, oh, ow, overlap_px, end_t), keep));
                i += step;
            }

            let mut out_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
            let mut out = concat_time(&chunks, b, oc, oh, ow);
            if pad_frames > 0 {
                let trim = pad_frames * t_ratio;
                let keep_t = out_t.saturating_sub(trim);
                out = slice_time(&out, b, oc, out_t, oh, ow, 0, keep_t);
                out_t = keep_t;
            }
            Ok((out, oc, out_t, oh, ow))
        }

        pub fn decode_chunked_with_callback<F>(
            &self,
            latents: &[f32],
            b: usize,
            frames: usize,
            h: usize,
            w: usize,
            mut on_chunk: F,
        ) -> Result<(usize, usize, usize, usize)>
        where
            F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
        {
            super::decode_sliding_chunks(
                &self.config,
                &self.mean,
                &self.std,
                latents,
                b,
                frames,
                h,
                w,
                |sub, b, sub_t, h, w, is_first| self.decode_chunk(sub, b, sub_t, h, w, is_first),
                &mut on_chunk,
            )
        }
    }
}

/// GPU-accelerated channel-last `sand-ai/MAGI-2-TurboVAED` decoder using direct
/// implicit-GEMM FP16 WMMA on RDNA HIP (zero `im2col`, FP16 activations, fused
/// bias/residual/upsample) and tiled `im2col + GEMM` elsewhere.
enum TurboVaedGpuBackend {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    HipWmma(Box<hip_wmma::HipTurboVaedWmma>),
    CubeCl {
        conv_in: GpuConv3dCl,
        mid_resnets: Vec<GpuResNet3d>,
        up_blocks: Vec<GpuUpBlock3d>,
        conv_out: GpuConv3dCl,
    },
}

pub struct GpuMagi2TurboVaed {
    pub dev: Arc<Device>,
    pub config: Magi2TurboVaedConfig,
    pub precision: GpuTurboVaedPrecision,
    backend: TurboVaedGpuBackend,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl GpuMagi2TurboVaed {
    pub fn from_host(dev: Arc<Device>, cpu: &Magi2TurboVaed) -> Self {
        Self::from_host_with_precision(dev, cpu, GpuTurboVaedPrecision::F32)
    }

    pub fn from_host_with_precision(
        dev: Arc<Device>,
        cpu: &Magi2TurboVaed,
        precision: GpuTurboVaedPrecision,
    ) -> Self {
        // Try direct implicit-GEMM HIP WMMA first so we never upload a duplicate CubeCL weight copy.
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if matches!(
            precision,
            GpuTurboVaedPrecision::F16Packed
                | GpuTurboVaedPrecision::Fp8E4M3
                | GpuTurboVaedPrecision::W8A8Int8
        ) && std::env::var_os("DUBU_MAGI2_NO_IMPLICIT_WMMA").is_none()
            && let Some(hw) = hip_wmma::HipTurboVaedWmma::try_new(dev.clone(), cpu, precision)
        {
            return Self {
                dev,
                config: cpu.config.clone(),
                precision,
                backend: TurboVaedGpuBackend::HipWmma(Box::new(hw)),
                mean: cpu.weights.mean.clone(),
                std: cpu.weights.std.clone(),
            };
        }
        let conv_in = GpuConv3dCl::from_host(&dev, &cpu.weights.conv_in, precision);
        let mid_resnets = cpu
            .weights
            .mid_resnets
            .iter()
            .map(|r| GpuResNet3d::from_host(&dev, r, precision))
            .collect();
        let up_blocks = cpu
            .weights
            .up_blocks
            .iter()
            .map(|u| GpuUpBlock3d {
                conv_in: u
                    .conv_in
                    .as_ref()
                    .map(|r| GpuResNet3d::from_host(&dev, r, precision)),
                resample: u.upsampler.as_ref().map(|us| {
                    let c2 = GpuConv2dCl::from_host(&dev, &us.resample_conv, precision);
                    let tc = us
                        .time_conv
                        .as_ref()
                        .map(|c| GpuConv3dCl::from_host(&dev, c, precision));
                    (c2, tc)
                }),
                resnets: u
                    .resnets
                    .iter()
                    .map(|r| GpuResNet3d::from_host(&dev, r, precision))
                    .collect(),
            })
            .collect();
        let conv_out = GpuConv3dCl::from_host(&dev, &cpu.weights.conv_out, precision);
        Self {
            dev,
            config: cpu.config.clone(),
            precision,
            backend: TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            },
            mean: cpu.weights.mean.clone(),
            std: cpu.weights.std.clone(),
        }
    }

    /// Exact device-resident weight (+ scale + bias) byte count for the active backend.
    pub fn weight_bytes(&self) -> usize {
        match &self.backend {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            TurboVaedGpuBackend::HipWmma(hw) => hw.weight_bytes(),
            TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            } => {
                let conv3 = |c: &GpuConv3dCl| c.w.bytes() + c.b.byte_len();
                let conv2 = |c: &GpuConv2dCl| c.w.bytes() + c.b.byte_len();
                let res = |r: &GpuResNet3d| {
                    conv3(&r.conv1) + conv3(&r.conv2) + r.conv_shortcut.as_ref().map_or(0, conv3)
                };
                conv3(conv_in)
                    + mid_resnets.iter().map(res).sum::<usize>()
                    + up_blocks
                        .iter()
                        .map(|u| {
                            u.conv_in.as_ref().map_or(0, res)
                                + u.resample
                                    .as_ref()
                                    .map_or(0, |(c2, tc)| conv2(c2) + tc.as_ref().map_or(0, conv3))
                                + u.resnets.iter().map(res).sum::<usize>()
                        })
                        .sum::<usize>()
                    + conv3(conv_out)
            }
        }
    }

    /// Returns true when the direct implicit-GEMM RDNA HIP WMMA backend is active.
    pub fn uses_implicit_wmma(&self) -> bool {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            matches!(&self.backend, TurboVaedGpuBackend::HipWmma(_))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            false
        }
    }

    fn rmsnorm_act_cl(
        &self,
        x: &GpuBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
        act_mode: u32,
    ) -> GpuBuffer {
        let out = self.dev.empty_f32(rows * cols);
        let dim = norm_cube_dim(&self.dev, cols);
        unsafe {
            turbovae_rmsnorm_act_cl_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(dim),
                x.as_arg(),
                out.as_arg(),
                cols as u32,
                eps,
                act_mode,
            );
        }
        self.dev.record_launch();
        out
    }

    fn resnet3d_cl(
        &self,
        inputs: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        res: &GpuResNet3d,
    ) -> GpuBuffer {
        let rows = b * t * h * w;
        let act1 = if res.use_relu { 2u32 } else { 1u32 };
        let n1 = self.rmsnorm_act_cl(inputs, rows, c, 1e-8, act1);
        let h1 = res.conv1.forward_cl(&self.dev, &n1, b, t, h, w, None);
        let out_c = res.conv1.out_c;
        let n2 = self.rmsnorm_act_cl(&h1, rows, out_c, 1e-8, 1u32);
        let skip_buf = if let Some(sc) = &res.conv_shortcut {
            let ns = self.rmsnorm_act_cl(inputs, rows, c, res.norm3_eps, 0u32);
            sc.forward_cl(&self.dev, &ns, b, t, h, w, None)
        } else {
            inputs.clone()
        };
        res.conv2
            .forward_cl(&self.dev, &n2, b, t, h, w, Some(&skip_buf))
    }

    fn decode_chunk_gpu(
        &self,
        z: &[f32],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        is_first_chunk: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let wg = self.dev.cube_dim_1d(256);
        let in_c = self.config.latent_channels;
        let z_ncthw = self.dev.create_f32(z);
        let total_in = b * in_c * t * h * w;
        let x_cl = self.dev.empty_f32(total_in);
        let (ix, iy) = grid_2d(total_in, wg);
        unsafe {
            turbovae_ncthw_to_cl_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(ix, iy, 1),
                CubeDim::new_1d(wg),
                z_ncthw.as_arg(),
                x_cl.as_arg(),
                total_in as u32,
                in_c as u32,
                (t * h * w) as u32,
            );
        }
        self.dev.record_launch();

        let (conv_in, mid_resnets, up_blocks, conv_out) = match &self.backend {
            TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            } => (conv_in, mid_resnets, up_blocks, conv_out),
            #[cfg(all(feature = "hip", target_os = "linux"))]
            TurboVaedGpuBackend::HipWmma(_) => {
                unreachable!("decode_chunk_gpu called on HipWmma backend")
            }
        };
        let mut x = conv_in.forward_cl(&self.dev, &x_cl, b, t, h, w, None);
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (conv_in.out_c, t, h, w);
        for res in mid_resnets {
            x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res);
        }
        for up in up_blocks {
            if let Some(res_in) = &up.conv_in {
                x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res_in);
                cur_c = res_in.conv2.out_c;
            }
            if let Some((c2, tc_opt)) = &up.resample {
                if let Some(tc) = tc_opt {
                    let y = tc.forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w, None);
                    let drop = usize::from(is_first_chunk);
                    let next_t = cur_t * 2 - drop;
                    let total_t = b * cur_c * next_t * cur_h * cur_w;
                    let zt = self.dev.empty_f32(total_t);
                    let (cx, cy) = grid_2d(total_t, wg);
                    unsafe {
                        turbovae_time_upsample_cl_kernel::launch_unchecked(
                            &self.dev.client,
                            CubeCount::Static(cx, cy, 1),
                            CubeDim::new_1d(wg),
                            y.as_arg(),
                            zt.as_arg(),
                            total_t as u32,
                            cur_c as u32,
                            cur_t as u32,
                            next_t as u32,
                            (cur_h * cur_w) as u32,
                            drop as u32,
                        );
                    }
                    self.dev.record_launch();
                    x = zt;
                    cur_t = next_t;
                }
                x = c2.upsample2x_forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w);
                cur_c = c2.out_c;
                cur_h *= 2;
                cur_w *= 2;
            }
            for res in &up.resnets {
                x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res);
            }
        }
        let rows = b * cur_t * cur_h * cur_w;
        x = self.rmsnorm_act_cl(&x, rows, cur_c, 1e-8, 1u32);
        x = conv_out.forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w, None);

        let p = self.config.patch_size;
        let out_c = conv_out.out_c / (p * p);
        let nh = cur_h * p;
        let nw = cur_w * p;
        let total_p = b * out_c * cur_t * nh * nw;
        let out = self.dev.empty_f32(total_p);
        let (cx, cy) = grid_2d(total_p, wg);
        unsafe {
            turbovae_unpatchify_cl_to_ncthw_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                out.as_arg(),
                total_p as u32,
                out_c as u32,
                cur_t as u32,
                cur_h as u32,
                cur_w as u32,
                p as u32,
            );
        }
        self.dev.record_launch();
        let host = self
            .dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 turbovae: {e}"))?;
        Ok((host, out_c, cur_t, nh, nw))
    }

    /// Decode `[B, C_latent, T, H, W]` latents on GPU with exact chunked sliding windows.
    pub fn decode_gpu(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let TurboVaedGpuBackend::HipWmma(hw) = &self.backend {
            return hw.decode(latents, b, frames, h, w);
        }
        let c = self.config.latent_channels;
        ensure!(
            latents.len() == b * c * frames * h * w,
            "latent buffer len mismatch"
        );
        let mut z = vec![0.0f32; latents.len()];
        for bi in 0..b {
            for ci in 0..c {
                let m = self.mean[ci];
                let s = self.std[ci];
                let off = (bi * c + ci) * frames * h * w;
                for i in 0..(frames * h * w) {
                    z[off + i] = latents[off + i] * s + m;
                }
            }
        }
        let first = self.config.first_chunk_size;
        let step = self.config.step_size;
        let t_ratio = self.config.temporal_compression_ratio;
        let overlap_px = t_ratio;
        let pad_frames = if frames < first {
            first - frames
        } else if !(frames - first).is_multiple_of(step) {
            step - (frames - first) % step
        } else {
            0
        };
        let total_t = frames + pad_frames;
        let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

        if total_t == first {
            let (mut out, oc, ot, oh, ow) =
                self.decode_chunk_gpu(&z_pad, b, total_t, h, w, true)?;
            if pad_frames > 0 {
                let keep_t = ot.saturating_sub(pad_frames * t_ratio);
                out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
                return Ok((out, oc, keep_t, oh, ow));
            }
            return Ok((out, oc, ot, oh, ow));
        }

        let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
        let (c0, oc, t0, oh, ow) = {
            let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
            self.decode_chunk_gpu(&sub, b, first + 1, h, w, true)?
        };
        let keep0 = t0 - overlap_px;
        chunks.push((slice_time(&c0, b, oc, t0, oh, ow, 0, keep0), keep0));

        let mut i = first;
        while i < total_t {
            let is_last = i + step == total_t;
            let left = i - 1;
            let right = if is_last { i + step } else { i + step + 1 };
            let sub_t = right - left;
            let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
            let (ck, _, tk, _, _) = self.decode_chunk_gpu(&sub, b, sub_t, h, w, false)?;
            let end_t = if is_last { tk } else { tk - overlap_px };
            let keep = end_t - overlap_px;
            chunks.push((slice_time(&ck, b, oc, tk, oh, ow, overlap_px, end_t), keep));
            i += step;
        }

        let mut out_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
        let mut out = concat_time(&chunks, b, oc, oh, ow);
        if pad_frames > 0 {
            let trim = pad_frames * t_ratio;
            let keep_t = out_t.saturating_sub(trim);
            out = slice_time(&out, b, oc, out_t, oh, ow, 0, keep_t);
            out_t = keep_t;
        }
        Ok((out, oc, out_t, oh, ow))
    }

    /// Stream-decode `[B, C_latent, T, H, W]` latents on GPU, invoking `on_chunk` for each
    /// overlap- and pad-trimmed video chunk `(chunk_idx, pixels, out_c, chunk_t, out_h, out_w)`.
    pub fn decode_chunked_with_callback<F>(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize, usize)>
    where
        F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
    {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let TurboVaedGpuBackend::HipWmma(hw) = &self.backend {
            return hw.decode_chunked_with_callback(latents, b, frames, h, w, on_chunk);
        }
        decode_sliding_chunks(
            &self.config,
            &self.mean,
            &self.std,
            latents,
            b,
            frames,
            h,
            w,
            |sub, b, sub_t, h, w, is_first| self.decode_chunk_gpu(sub, b, sub_t, h, w, is_first),
            &mut on_chunk,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;

    const UPSTREAM_TURBOVAE_CONFIG: &str = r#"{
      "decoder_block_out_channels": [64, 128, 256, 512],
      "decoder_causal": false,
      "latent_channels": 48,
      "decoder_layers_per_block": [2, 2, 2, 3, 3],
      "out_channels": 3,
      "patch_size": 2,
      "patch_size_t": 1,
      "resnet_norm_eps": 1e-06,
      "decoder_spatio_temporal_scaling": [false, true, true, true],
      "decoder_spatio_only": [false, true, false, false],
      "decoder_is_dw_conv": [false, false, false, false, false],
      "decoder_dw_kernel_size": 5,
      "spatial_compression_ratio": 16,
      "temporal_compression_ratio": 4,
      "first_chunk_size": 7,
      "step_size": 7,
      "use_unpatchify": true
    }"#;

    #[test]
    fn parses_exact_upstream_turbovae_config_json() {
        let cfg = Magi2TurboVaedConfig::from_json_str(UPSTREAM_TURBOVAE_CONFIG).unwrap();
        assert_eq!(cfg, Magi2TurboVaedConfig::magi2_turbovae());
        assert_eq!(cfg.first_chunk_size, 7);
        assert_eq!(cfg.step_size, 7);
        assert_eq!(cfg.output_frames(1), 1);
        assert_eq!(cfg.output_frames(63), 249);
    }

    #[test]
    fn unpatchify_matches_wan22_pw_ph_order() {
        let y = unpatchify_cpu(&[0.0, 1.0, 2.0, 3.0], 1, 1, 1, 1, 1, 2);
        assert_eq!(y, vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn turbovae_synthetic_cpu_vs_gpu_parity_and_chunking() {
        let cfg = Magi2TurboVaedConfig::tiny_for_test();
        let cpu = Magi2TurboVaed::synthetic_for_test(cfg.clone(), 0xABCD_1234).unwrap();
        let (b, t, h, w) = (1, 5, 2, 2);
        let latents: Vec<f32> = (0..b * cfg.latent_channels * t * h * w)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();

        let (c_out, oc, ot, oh, ow) = cpu.decode_cpu(&latents, b, t, h, w).unwrap();
        assert_eq!(oc, 3);
        assert_eq!(ot, cfg.output_frames(t));
        assert_eq!(oh, h * 8);
        assert_eq!(ow, w * 8);
        assert!(c_out.iter().all(|v| v.is_finite()));

        let Some(dev) = try_test_device() else {
            return;
        };
        let gpu = GpuMagi2TurboVaed::from_host(dev, &cpu);
        let (g_out, goc, got, goh, gow) = gpu.decode_gpu(&latents, b, t, h, w).unwrap();
        assert_eq!((goc, got, goh, gow), (oc, ot, oh, ow));
        let mut max_diff = 0.0f32;
        for (i, (&cv, &gv)) in c_out.iter().zip(g_out.iter()).enumerate() {
            let d = (cv - gv).abs();
            max_diff = max_diff.max(d);
            assert!(
                d < 1e-4,
                "TurboVAED CPU-vs-GPU mismatch at {i}: cpu={cv} gpu={gv} diff={d}"
            );
        }
        eprintln!("TurboVAED synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
    }

    #[test]
    fn turbovae_live_checkpoint_gpu_decode_when_staged() {
        let Ok(model_dir) = std::env::var("DUBU_MAGI2_TURBOVAE_DIR") else {
            return;
        };
        let Some(dev) = try_test_device() else {
            return;
        };
        let dir = Path::new(&model_dir);
        let cfg_str = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let cfg = Magi2TurboVaedConfig::from_json_str(&cfg_str).unwrap();
        let weights_path = dir.join("model.safetensors");
        let rep = Magi2TurboVaed::inspect_safetensors_header(&weights_path).unwrap();
        assert_eq!(rep.total_tensors, 80);
        assert!(rep.has_conv_in && rep.has_conv_out);
        assert_eq!(rep.mid_resnets, 3);
        assert_eq!(rep.up_blocks, 4);

        let t_load = std::time::Instant::now();
        let cpu = Magi2TurboVaed::load_safetensors(&weights_path, cfg.clone()).unwrap();
        let gpu_f32 = GpuMagi2TurboVaed::from_host_with_precision(
            dev.clone(),
            &cpu,
            GpuTurboVaedPrecision::F32,
        );
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // 1. Small latent [1, 48, 2, 4, 4] -> [1, 3, 5, 64, 64]: cold + 3 warmed runs
        let (b, t, h, w) = (1, 2, 4, 4);
        let latents: Vec<f32> = (0..b * 48 * t * h * w)
            .map(|i| ((i as f32) * 0.037).sin() * 0.6)
            .collect();
        let t_cold = std::time::Instant::now();
        let (out_f32, oc, ot, oh, ow) = gpu_f32.decode_gpu(&latents, b, t, h, w).unwrap();
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;
        let mut warm_ms = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let _ = gpu_f32.decode_gpu(&latents, b, t, h, w).unwrap();
            warm_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        warm_ms.sort_by(f64::total_cmp);
        assert_eq!((oc, ot, oh, ow), (3, 5, 64, 64));
        assert!(out_f32.iter().all(|v| v.is_finite()));
        let min_v = out_f32.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = out_f32.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean_v = out_f32.iter().sum::<f32>() / out_f32.len() as f32;
        assert!(max_v > min_v, "decoded video is degenerate constant");
        eprintln!(
            "MAGI-2-TurboVAED F32 [1,3,5,64,64]: load={load_ms:.1}ms cold={cold_ms:.1}ms warm_med={:.1}ms min={min_v:.4} max={max_v:.4} mean={mean_v:.4}",
            warm_ms[1]
        );

        // 2. Compare F16Packed / Fp8E4M3 / W8A8Int8 vs F32 on [1, 48, 2, 4, 4] and [1, 48, 2, 16, 16]
        let f32_mb = gpu_f32.weight_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!("MAGI-2-TurboVAED F32 weights={f32_mb:.2} MB");

        let (h2, w2) = (16usize, 16usize);
        let lat2: Vec<f32> = (0..b * 48 * t * h2 * w2)
            .map(|i| ((i as f32) * 0.019).sin() * 0.5)
            .collect();
        let t_f32_lg = std::time::Instant::now();
        let (o2, oc2, ot2, oh2, ow2) = gpu_f32.decode_gpu(&lat2, b, t, h2, w2).unwrap();
        let f32_lg_ms = t_f32_lg.elapsed().as_secs_f64() * 1e3;
        assert_eq!((oc2, ot2, oh2, ow2), (3, 5, 256, 256));
        assert!(o2.iter().all(|v| v.is_finite()));
        eprintln!("MAGI-2-TurboVAED F32 [1,3,5,256,256]: {f32_lg_ms:.1}ms");

        for (label, prec, err_lim_64, err_lim_256) in [
            (
                "F16Packed",
                GpuTurboVaedPrecision::F16Packed,
                5e-2f32,
                5e-2f32,
            ),
            ("Fp8E4M3", GpuTurboVaedPrecision::Fp8E4M3, 0.25f32, 0.35f32),
            (
                "W8A8Int8",
                GpuTurboVaedPrecision::W8A8Int8,
                0.50f32,
                0.60f32,
            ),
        ] {
            let gpu_q = GpuMagi2TurboVaed::from_host_with_precision(dev.clone(), &cpu, prec);
            let q_mb = gpu_q.weight_bytes() as f64 / (1024.0 * 1024.0);
            let saved_pct = (1.0 - q_mb / f32_mb) * 100.0;
            let wmma = gpu_q.uses_implicit_wmma();

            let (out_q, _, _, _, _) = gpu_q.decode_gpu(&latents, b, t, h, w).unwrap();
            let mut warm_s = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ = gpu_q.decode_gpu(&latents, b, t, h, w).unwrap();
                warm_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            warm_s.sort_by(f64::total_cmp);
            let n_nan = out_q.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(
                n_nan, 0,
                "{label} [64,64] produced {n_nan} non-finite values"
            );
            let min_q = out_q.iter().copied().fold(f32::INFINITY, f32::min);
            let max_q = out_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(max_q > min_q, "{label} [64,64] degenerate");
            let max_err = out_f32
                .iter()
                .zip(&out_q)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ref_norm = out_f32
                .iter()
                .map(|v| (*v as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let rel_l2 = out_f32
                .iter()
                .zip(&out_q)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / ref_norm;
            eprintln!(
                "MAGI-2-TurboVAED {label} (wmma={wmma}, {q_mb:.2} MB, -{saved_pct:.1}% vs F32) [1,3,5,64,64]: warm_med={:.1}ms max_abs_err_vs_f32={max_err:.6} rel_l2={rel_l2:.4} min={min_q:.4} max={max_q:.4}",
                warm_s[1]
            );
            assert!(
                max_err < err_lim_64,
                "{label} [64,64] err={max_err} >= {err_lim_64}"
            );

            let t_lg = std::time::Instant::now();
            let (o2_q, _, _, _, _) = gpu_q.decode_gpu(&lat2, b, t, h2, w2).unwrap();
            let lg_cold_ms = t_lg.elapsed().as_secs_f64() * 1e3;
            let mut warm_lg = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ = gpu_q.decode_gpu(&lat2, b, t, h2, w2).unwrap();
                warm_lg.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            warm_lg.sort_by(f64::total_cmp);
            assert!(
                o2_q.iter().all(|v| v.is_finite()),
                "{label} [256,256] produced non-finite values"
            );
            let min2 = o2_q.iter().copied().fold(f32::INFINITY, f32::min);
            let max2 = o2_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(max2 > min2, "{label} [256,256] degenerate");
            let max_lg_err = o2
                .iter()
                .zip(&o2_q)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ref2_norm = o2
                .iter()
                .map(|v| (*v as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let rel2_l2 = o2
                .iter()
                .zip(&o2_q)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / ref2_norm;
            eprintln!(
                "MAGI-2-TurboVAED {label} [1,3,5,256,256]: cold={lg_cold_ms:.1}ms warm_med={:.1}ms speedup_vs_f32={:.2}x max_abs_err_vs_f32={max_lg_err:.6} rel_l2={rel2_l2:.4} min={min2:.4} max={max2:.4}",
                warm_lg[1],
                f32_lg_ms / warm_lg[1].max(1e-6)
            );
            assert!(
                max_lg_err < err_lim_256,
                "{label} [256,256] err={max_lg_err} >= {err_lim_256}"
            );
        }
    }
}
