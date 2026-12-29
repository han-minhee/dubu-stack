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

use crate::kernels::{Device, GpuBuffer};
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
// CubeCL GPU kernels & GpuMagi2TurboVaed
// ---------------------------------------------------------------------------

fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

#[cube(launch_unchecked)]
fn turbovae_rmsnorm_ch_kernel(
    x: &[f32],
    out: &mut [f32],
    total_pos: u32,
    b_cnt: u32,
    ch: u32,
    sp: u32,
    eps: f32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pos as usize) {
        let sp_u = sp as usize;
        let c_u = ch as usize;
        let _ = b_cnt;
        let bi = idx / sp_u;
        let pos = idx % sp_u;
        let mut sq = 0.0f32;
        for ci in 0..c_u {
            let v = x[(bi * c_u + ci) * sp_u + pos];
            sq += v * v;
        }
        let inv = 1.0f32 / f32::sqrt(sq / f32::cast_from(ch) + eps);
        for ci in 0..c_u {
            let off = (bi * c_u + ci) * sp_u + pos;
            out[off] = x[off] * inv;
        }
    }
}

#[cube(launch_unchecked)]
fn turbovae_act_kernel(x: &mut [f32], total: u32, #[comptime] is_relu: bool) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let v = x[idx];
        if is_relu {
            x[idx] = f32::max(v, 0.0f32);
        } else {
            x[idx] = v / (1.0f32 + f32::exp(-v));
        }
    }
}

#[cube(launch_unchecked)]
fn turbovae_add_kernel(a: &mut [f32], b: &[f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        a[idx] += b[idx];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_conv3d_rep_t_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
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
    if idx >= (total as usize) {
        return;
    }
    let ww = w_sz as usize;
    let hh = h_sz as usize;
    let tt = t_sz as usize;
    let oc = out_c as usize;
    let ic = in_c as usize;
    let kt_u = kt as usize;
    let kh_u = kh as usize;
    let kw_u = kw as usize;
    let pt = (kt_u / 2usize) as i32;
    let ph = (kh_u / 2usize) as i32;
    let pw = (kw_u / 2usize) as i32;

    let ow = idx % ww;
    let r1 = idx / ww;
    let oh = r1 % hh;
    let r2 = r1 / hh;
    let ot = r2 % tt;
    let r3 = r2 / tt;
    let o = r3 % oc;
    let bi = r3 / oc;

    let mut acc = bias[o];
    let t_max = (tt - 1usize) as i32;
    for i in 0..ic {
        for dt in 0..kt_u {
            let mut it = ot as i32 + dt as i32 - pt;
            if it < 0 {
                it = 0;
            }
            if it > t_max {
                it = t_max;
            }
            let it_u = it as usize;
            for dh in 0..kh_u {
                let ih = oh as i32 + dh as i32 - ph;
                if ih >= 0 && ih < (hh as i32) {
                    let ih_u = ih as usize;
                    for dw in 0..kw_u {
                        let iw = ow as i32 + dw as i32 - pw;
                        if iw >= 0 && iw < (ww as i32) {
                            let iw_u = iw as usize;
                            let x_idx = (((bi * ic + i) * tt + it_u) * hh + ih_u) * ww + iw_u;
                            let w_idx = ((((o * ic + i) * kt_u + dt) * kh_u + dh) * kw_u) + dw;
                            acc += x[x_idx] * w[w_idx];
                        }
                    }
                }
            }
        }
    }
    out[idx] = acc;
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_time_upsample_kernel(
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
    if idx >= (total as usize) {
        return;
    }
    let hw_u = hw as usize;
    let ot_u = out_t as usize;
    let it_u = in_t as usize;
    let c_u = ch as usize;
    let sp = idx % hw_u;
    let r1 = idx / hw_u;
    let ot = r1 % ot_u;
    let r2 = r1 / ot_u;
    let ci = r2 % c_u;
    let bi = r2 / c_u;
    let src_t = ot + (drop as usize);
    let split = src_t & 1usize;
    let it = src_t >> 1usize;
    let s_idx = ((bi * 2usize * c_u + split * c_u + ci) * it_u + it) * hw_u + sp;
    out[idx] = x[s_idx];
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_upsample2x_conv2d_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
    in_c: u32,
    t_sz: u32,
    in_h: u32,
    in_w: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx >= (total as usize) {
        return;
    }
    let ih_sz = in_h as usize;
    let iw_sz = in_w as usize;
    let nh = ih_sz * 2usize;
    let nw = iw_sz * 2usize;
    let tt = t_sz as usize;
    let oc = out_c as usize;
    let ic = in_c as usize;

    let ow = idx % nw;
    let r1 = idx / nw;
    let oh = r1 % nh;
    let r2 = r1 / nh;
    let ti = r2 % tt;
    let r3 = r2 / tt;
    let o = r3 % oc;
    let bi = r3 / oc;

    let mut acc = bias[o];
    for i in 0..ic {
        for dh in 0..3usize {
            let ih = oh as i32 + dh as i32 - 1;
            if ih >= 0 && ih < (nh as i32) {
                let sh = (ih as usize) >> 1usize;
                for dw in 0..3usize {
                    let iw = ow as i32 + dw as i32 - 1;
                    if iw >= 0 && iw < (nw as i32) {
                        let sw = (iw as usize) >> 1usize;
                        let x_idx = (((bi * ic + i) * tt + ti) * ih_sz + sh) * iw_sz + sw;
                        let w_idx = ((o * ic + i) * 3usize + dh) * 3usize + dw;
                        acc += x[x_idx] * w[w_idx];
                    }
                }
            }
        }
    }
    out[idx] = acc;
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_unpatchify_kernel(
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
    if idx >= (total as usize) {
        return;
    }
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
    let s_idx = (((bi * (oc * p * p) + c_in) * tt + ti) * ih_sz + hi) * iw_sz + wi;
    out[idx] = x[s_idx];
}

struct GpuConv3d {
    w: GpuBuffer,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl GpuConv3d {
    fn from_host(dev: &Device, c: &Conv3dWeights) -> Self {
        Self {
            w: dev.create_f32(&c.weight),
            b: dev.create_f32(&c.bias),
            out_c: c.out_c,
            in_c: c.in_c,
            kt: c.kt,
            kh: c.kh,
            kw: c.kw,
        }
    }

    fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        b: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> GpuBuffer {
        let total = b * self.out_c * t * h * w;
        let out = dev.empty_f32(total);
        let wg = dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            turbovae_conv3d_rep_t_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                self.w.as_arg(),
                self.b.as_arg(),
                out.as_arg(),
                total as u32,
                self.out_c as u32,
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
        out
    }
}

struct GpuConv2d {
    w: GpuBuffer,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
}

struct GpuResNet3d {
    conv1: GpuConv3d,
    conv2: GpuConv3d,
    conv_shortcut: Option<GpuConv3d>,
    use_relu: bool,
    norm3_eps: f32,
}

impl GpuResNet3d {
    fn from_host(dev: &Device, r: &ResNet3dWeights) -> Self {
        Self {
            conv1: GpuConv3d::from_host(dev, &r.conv1),
            conv2: GpuConv3d::from_host(dev, &r.conv2),
            conv_shortcut: r
                .conv_shortcut
                .as_ref()
                .map(|c| GpuConv3d::from_host(dev, c)),
            use_relu: r.use_relu_before_conv1,
            norm3_eps: r.norm3_eps,
        }
    }
}

struct GpuUpBlock3d {
    conv_in: Option<GpuResNet3d>,
    resample: Option<(GpuConv2d, Option<GpuConv3d>)>,
    resnets: Vec<GpuResNet3d>,
}

/// GPU-accelerated `sand-ai/MAGI-2-TurboVAED` decoder.
pub struct GpuMagi2TurboVaed {
    pub dev: Arc<Device>,
    pub config: Magi2TurboVaedConfig,
    conv_in: GpuConv3d,
    mid_resnets: Vec<GpuResNet3d>,
    up_blocks: Vec<GpuUpBlock3d>,
    conv_out: GpuConv3d,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl GpuMagi2TurboVaed {
    pub fn from_host(dev: Arc<Device>, cpu: &Magi2TurboVaed) -> Self {
        let conv_in = GpuConv3d::from_host(&dev, &cpu.weights.conv_in);
        let mid_resnets = cpu
            .weights
            .mid_resnets
            .iter()
            .map(|r| GpuResNet3d::from_host(&dev, r))
            .collect();
        let up_blocks = cpu
            .weights
            .up_blocks
            .iter()
            .map(|u| GpuUpBlock3d {
                conv_in: u.conv_in.as_ref().map(|r| GpuResNet3d::from_host(&dev, r)),
                resample: u.upsampler.as_ref().map(|us| {
                    let c2 = GpuConv2d {
                        w: dev.create_f32(&us.resample_conv.weight),
                        b: dev.create_f32(&us.resample_conv.bias),
                        out_c: us.resample_conv.out_c,
                        in_c: us.resample_conv.in_c,
                    };
                    let tc = us.time_conv.as_ref().map(|c| GpuConv3d::from_host(&dev, c));
                    (c2, tc)
                }),
                resnets: u
                    .resnets
                    .iter()
                    .map(|r| GpuResNet3d::from_host(&dev, r))
                    .collect(),
            })
            .collect();
        let conv_out = GpuConv3d::from_host(&dev, &cpu.weights.conv_out);
        Self {
            dev,
            config: cpu.config.clone(),
            conv_in,
            mid_resnets,
            up_blocks,
            conv_out,
            mean: cpu.weights.mean.clone(),
            std: cpu.weights.std.clone(),
        }
    }

    fn rmsnorm_ch(
        &self,
        x: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        eps: f32,
    ) -> GpuBuffer {
        let sp = t * h * w;
        let total_pos = b * sp;
        let out = self.dev.empty_f32(b * c * sp);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total_pos, wg);
        unsafe {
            turbovae_rmsnorm_ch_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                out.as_arg(),
                total_pos as u32,
                b as u32,
                c as u32,
                sp as u32,
                eps,
            );
        }
        self.dev.record_launch();
        out
    }

    fn act_inplace(&self, x: &GpuBuffer, total: usize, is_relu: bool) {
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            turbovae_act_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                total as u32,
                is_relu,
            );
        }
        self.dev.record_launch();
    }

    fn resnet3d(
        &self,
        inputs: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        res: &GpuResNet3d,
    ) -> GpuBuffer {
        let n1 = self.rmsnorm_ch(inputs, b, c, t, h, w, 1e-8);
        self.act_inplace(&n1, b * c * t * h * w, res.use_relu);
        let h1 = res.conv1.forward(&self.dev, &n1, b, t, h, w);
        let out_c = res.conv1.out_c;
        let n2 = self.rmsnorm_ch(&h1, b, out_c, t, h, w, 1e-8);
        self.act_inplace(&n2, b * out_c * t * h * w, false);
        let h2 = res.conv2.forward(&self.dev, &n2, b, t, h, w);

        let total = b * out_c * t * h * w;
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        if let Some(sc) = &res.conv_shortcut {
            let ns = self.rmsnorm_ch(inputs, b, c, t, h, w, res.norm3_eps);
            let skip = sc.forward(&self.dev, &ns, b, t, h, w);
            unsafe {
                turbovae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    h2.as_arg(),
                    skip.as_arg(),
                    total as u32,
                );
            }
        } else {
            unsafe {
                turbovae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    h2.as_arg(),
                    inputs.as_arg(),
                    total as u32,
                );
            }
        }
        self.dev.record_launch();
        h2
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
        let x0 = self.dev.create_f32(z);
        let mut x = self.conv_in.forward(&self.dev, &x0, b, t, h, w);
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (self.conv_in.out_c, t, h, w);
        for res in &self.mid_resnets {
            x = self.resnet3d(&x, b, cur_c, cur_t, cur_h, cur_w, res);
        }
        let wg = self.dev.cube_dim_1d(256);
        for up in &self.up_blocks {
            if let Some(res_in) = &up.conv_in {
                x = self.resnet3d(&x, b, cur_c, cur_t, cur_h, cur_w, res_in);
                cur_c = res_in.conv2.out_c;
            }
            if let Some((c2, tc_opt)) = &up.resample {
                if let Some(tc) = tc_opt {
                    let y = tc.forward(&self.dev, &x, b, cur_t, cur_h, cur_w);
                    let drop = usize::from(is_first_chunk);
                    let next_t = cur_t * 2 - drop;
                    let total_t = b * cur_c * next_t * cur_h * cur_w;
                    let zt = self.dev.empty_f32(total_t);
                    let (cx, cy) = grid_2d(total_t, wg);
                    unsafe {
                        turbovae_time_upsample_kernel::launch_unchecked(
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
                let nh = cur_h * 2;
                let nw = cur_w * 2;
                let total_u = b * c2.out_c * cur_t * nh * nw;
                let yu = self.dev.empty_f32(total_u);
                let (cx, cy) = grid_2d(total_u, wg);
                unsafe {
                    turbovae_upsample2x_conv2d_kernel::launch_unchecked(
                        &self.dev.client,
                        CubeCount::Static(cx, cy, 1),
                        CubeDim::new_1d(wg),
                        x.as_arg(),
                        c2.w.as_arg(),
                        c2.b.as_arg(),
                        yu.as_arg(),
                        total_u as u32,
                        c2.out_c as u32,
                        c2.in_c as u32,
                        cur_t as u32,
                        cur_h as u32,
                        cur_w as u32,
                    );
                }
                self.dev.record_launch();
                x = yu;
                cur_c = c2.out_c;
                cur_h = nh;
                cur_w = nw;
            }
            for res in &up.resnets {
                x = self.resnet3d(&x, b, cur_c, cur_t, cur_h, cur_w, res);
            }
        }
        x = self.rmsnorm_ch(&x, b, cur_c, cur_t, cur_h, cur_w, 1e-8);
        self.act_inplace(&x, b * cur_c * cur_t * cur_h * cur_w, false);
        x = self.conv_out.forward(&self.dev, &x, b, cur_t, cur_h, cur_w);

        let p = self.config.patch_size;
        let out_c = self.conv_out.out_c / (p * p);
        let nh = cur_h * p;
        let nw = cur_w * p;
        let total_p = b * out_c * cur_t * nh * nw;
        let out = self.dev.empty_f32(total_p);
        let (cx, cy) = grid_2d(total_p, wg);
        unsafe {
            turbovae_unpatchify_kernel::launch_unchecked(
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
        // [B=1, C=1*4, T=1, H=1, W=1] with values [0, 1, 2, 3]
        // pw*2 + ph: (ph=0,pw=0)=0, (ph=1,pw=0)=1, (ph=0,pw=1)=2, (ph=1,pw=1)=3
        let y = unpatchify_cpu(&[0.0, 1.0, 2.0, 3.0], 1, 1, 1, 1, 1, 2);
        assert_eq!(y, vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn turbovae_synthetic_cpu_vs_gpu_parity_and_chunking() {
        let cfg = Magi2TurboVaedConfig::tiny_for_test();
        let cpu = Magi2TurboVaed::synthetic_for_test(cfg.clone(), 0xABCD_1234).unwrap();
        // 5 latent frames (> first_chunk_size=2, non-multiple of step_size=2) exercises
        // first chunk, middle chunk, last chunk, overlap trimming, and tail padding!
        let (b, t, h, w) = (1, 5, 2, 2);
        let latents: Vec<f32> = (0..b * cfg.latent_channels * t * h * w)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();

        let (c_out, oc, ot, oh, ow) = cpu.decode_cpu(&latents, b, t, h, w).unwrap();
        assert_eq!(oc, 3);
        assert_eq!(ot, cfg.output_frames(t)); // 1 + 4*2 = 9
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
        let gpu = GpuMagi2TurboVaed::from_host(dev, &cpu);
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // Decode a real 48-channel [1, 48, 2, 4, 4] latent -> [1, 3, 5, 64, 64]
        let (b, t, h, w) = (1, 2, 4, 4);
        let latents: Vec<f32> = (0..b * 48 * t * h * w)
            .map(|i| ((i as f32) * 0.037).sin() * 0.6)
            .collect();
        let t_dec = std::time::Instant::now();
        let (out, oc, ot, oh, ow) = gpu.decode_gpu(&latents, b, t, h, w).unwrap();
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;

        assert_eq!((oc, ot, oh, ow), (3, 5, 64, 64));
        assert!(out.iter().all(|v| v.is_finite()));
        let min_v = out.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean_v = out.iter().sum::<f32>() / out.len() as f32;
        assert!(max_v > min_v, "decoded video is degenerate constant");
        eprintln!(
            "MAGI-2-TurboVAED live GPU decode: load={load_ms:.1}ms decode={dec_ms:.1}ms shape=[1,{oc},{ot},{oh},{ow}] min={min_v:.4} max={max_v:.4} mean={mean_v:.4}"
        );
    }
}
