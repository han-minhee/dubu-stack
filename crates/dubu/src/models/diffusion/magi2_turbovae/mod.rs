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

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::{StTensorMeta, read_safetensors_header, read_st_f32};

/// Exact 48-channel Wan2.2 VAE latent mean hardcoded in `turbo_vaed.py`.
mod cpu;
mod gpu;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip_wmma;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use cpu::concat_video_chunks;
pub use cpu::unpatchify_cpu;
use cpu::*;
pub use gpu::{GpuMagi2TurboVaed, GpuTurboVaedPrecision};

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
pub(super) fn decode_sliding_chunks<D, F>(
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
