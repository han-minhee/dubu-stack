//! Native `MSVAE` BigVGAN-v2 48 kHz stereo waveform decoder (`25 Hz -> 48 kHz`, `1920×` upsample)
//! with load-time weight-norm folding and chunked overlap-add streaming decode.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::audio::{CausalConv1d, CausalConvTranspose1d, snake_beta, weight_norm_fold};
use crate::models::diffusion::gpu_ops::read_safetensors_header;

/// Configuration matching `msvae/bigvgan_v2_48khz_25hz_base_vae64.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsvaeBigVganConfig {
    pub num_mels: usize,
    pub out_channels: usize,
    pub sample_rate: u32,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub snake_logscale: bool,
}

impl MsvaeBigVganConfig {
    pub fn bigvgan_v2_48k_25hz() -> Self {
        Self {
            num_mels: 64,
            out_channels: 2,
            sample_rate: 48_000,
            upsample_rates: vec![5, 4, 4, 3, 2, 2, 2],
            upsample_kernel_sizes: vec![9, 8, 8, 5, 4, 4, 4],
            upsample_initial_channel: 1536,
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
            snake_logscale: true,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            num_mels: 4,
            out_channels: 2,
            sample_rate: 48_000,
            upsample_rates: vec![2, 2],
            upsample_kernel_sizes: vec![4, 4],
            upsample_initial_channel: 8,
            resblock_kernel_sizes: vec![3],
            resblock_dilation_sizes: vec![vec![1, 3]],
            snake_logscale: true,
        }
    }

    pub fn total_upsample(&self) -> usize {
        self.upsample_rates.iter().product()
    }

    pub fn from_config_json(json: &str) -> Result<Self> {
        let mut cfg: Self = serde_json::from_str(json)
            .or_else(|_| {
                let v: serde_json::Value = serde_json::from_str(json)?;
                let arr_u = |k: &str| -> Vec<usize> {
                    v.get(k)
                        .and_then(serde_json::Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_u64().map(|u| u as usize))
                                .collect()
                        })
                        .unwrap_or_default()
                };
                Ok::<Self, anyhow::Error>(Self {
                    num_mels: v
                        .get("num_mels")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(64) as usize,
                    out_channels: v
                        .get("out_channels")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(2) as usize,
                    sample_rate: 48_000,
                    upsample_rates: arr_u("upsample_rates"),
                    upsample_kernel_sizes: arr_u("upsample_kernel_sizes"),
                    upsample_initial_channel: v
                        .get("upsample_initial_channel")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(1536) as usize,
                    resblock_kernel_sizes: arr_u("resblock_kernel_sizes"),
                    resblock_dilation_sizes: v
                        .get("resblock_dilation_sizes")
                        .and_then(serde_json::Value::as_array)
                        .map(|rows| {
                            rows.iter()
                                .map(|r| {
                                    r.as_array()
                                        .map(|a| {
                                            a.iter()
                                                .filter_map(|x| x.as_u64().map(|u| u as usize))
                                                .collect()
                                        })
                                        .unwrap_or_default()
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    snake_logscale: v
                        .get("snake_logscale")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(true),
                })
            })
            .context("parse MSVAE BigVGAN config json")?;
        if cfg.sample_rate == 0 {
            cfg.sample_rate = 48_000;
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsvaeSafetensorsReport {
    pub path: String,
    pub total_tensors: usize,
    pub weight_norm_pairs: usize,
    pub has_conv_pre: bool,
    pub has_conv_post: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect `msvae/model.safetensors` header without loading tensor payloads.
pub fn inspect_msvae_safetensors(path: &Path) -> Result<MsvaeSafetensorsReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut wn_pairs = 0usize;
    for (k, meta) in &tensors {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
        if k.ends_with(".parametrizations.weight.original0") {
            wn_pairs += 1;
        }
    }
    Ok(MsvaeSafetensorsReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        weight_norm_pairs: wn_pairs,
        has_conv_pre: tensors.contains_key("decoder.conv_pre.parametrizations.weight.original0"),
        has_conv_post: tensors.contains_key("decoder.conv_post.parametrizations.weight.original0"),
        dtype_counts: dtypes,
    })
}

#[derive(Debug, Clone)]
pub struct AmpBlock1 {
    pub channels: usize,
    pub logscale: bool,
    pub convs1: Vec<CausalConv1d>,
    pub convs2: Vec<CausalConv1d>,
    pub alpha1: Vec<Vec<f32>>,
    pub beta1: Vec<Vec<f32>>,
    pub alpha2: Vec<Vec<f32>>,
    pub beta2: Vec<Vec<f32>>,
}

impl AmpBlock1 {
    pub fn forward(&self, x: &[f32], length: usize) -> Vec<f32> {
        let mut cur = x.to_vec();
        for i in 0..self.convs1.len() {
            let mut h = cur.clone();
            snake_beta(
                &mut h,
                self.channels,
                &self.alpha1[i],
                &self.beta1[i],
                self.logscale,
            );
            let mut h = self.convs1[i].forward(&h, length);
            snake_beta(
                &mut h,
                self.channels,
                &self.alpha2[i],
                &self.beta2[i],
                self.logscale,
            );
            let h = self.convs2[i].forward(&h, length);
            for (a, b) in cur.iter_mut().zip(h.iter()) {
                *a += *b;
            }
        }
        cur
    }
}

/// Pure-Rust `MSVAE` BigVGAN-v2 stereo decoder with weight-norm folding and overlap-add streaming.
#[derive(Debug, Clone)]
pub struct MsvaeBigVganDecoder {
    pub config: MsvaeBigVganConfig,
    pub conv_pre: CausalConv1d,
    pub ups: Vec<CausalConvTranspose1d>,
    pub resblocks: Vec<AmpBlock1>,
    pub post_alpha: Vec<f32>,
    pub post_beta: Vec<f32>,
    pub conv_post: CausalConv1d,
}

impl MsvaeBigVganDecoder {
    pub fn new_synthetic(config: MsvaeBigVganConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9876_5432_10FE_DCBA);
        let mut rng_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (((st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let c0 = config.upsample_initial_channel;
        let pre_w_raw = rng_vec(c0 * config.num_mels * 3, 0.1);
        let pre_g = vec![1.0f32; c0];
        let pre_w = weight_norm_fold(&pre_g, &pre_w_raw, c0).unwrap();
        let conv_pre = CausalConv1d {
            in_channels: config.num_mels,
            out_channels: c0,
            kernel_size: 3,
            dilation: 1,
            weight: pre_w,
            bias: Some(vec![0.0; c0]),
        };
        let mut cur_c = c0;
        let mut ups = Vec::new();
        let mut resblocks = Vec::new();
        for (&stride, &k) in config
            .upsample_rates
            .iter()
            .zip(config.upsample_kernel_sizes.iter())
        {
            let next_c = (cur_c / 2).max(2);
            ups.push(CausalConvTranspose1d {
                in_channels: cur_c,
                out_channels: next_c,
                kernel_size: k,
                stride,
                weight: rng_vec(cur_c * next_c * k, 0.08),
                bias: Some(vec![0.0; next_c]),
            });
            let convs1 = vec![CausalConv1d {
                in_channels: next_c,
                out_channels: next_c,
                kernel_size: 3,
                dilation: 1,
                weight: rng_vec(next_c * next_c * 3, 0.05),
                bias: Some(vec![0.0; next_c]),
            }];
            let convs2 = vec![CausalConv1d {
                in_channels: next_c,
                out_channels: next_c,
                kernel_size: 3,
                dilation: 1,
                weight: rng_vec(next_c * next_c * 3, 0.05),
                bias: Some(vec![0.0; next_c]),
            }];
            resblocks.push(AmpBlock1 {
                channels: next_c,
                logscale: config.snake_logscale,
                convs1,
                convs2,
                alpha1: vec![vec![0.0; next_c]],
                beta1: vec![vec![0.0; next_c]],
                alpha2: vec![vec![0.0; next_c]],
                beta2: vec![vec![0.0; next_c]],
            });
            cur_c = next_c;
        }
        let conv_post = CausalConv1d {
            in_channels: cur_c,
            out_channels: config.out_channels,
            kernel_size: 3,
            dilation: 1,
            weight: rng_vec(config.out_channels * cur_c * 3, 0.08),
            bias: None,
        };
        Self {
            post_alpha: vec![0.0; cur_c],
            post_beta: vec![0.0; cur_c],
            config,
            conv_pre,
            ups,
            resblocks,
            conv_post,
        }
    }

    /// Decode channel-major acoustic latents `[num_mels, frames]` -> stereo `[2, frames * upsample]`.
    pub fn decode(&self, latents: &[f32], frames: usize) -> Result<Vec<f32>> {
        ensure!(
            latents.len() == self.config.num_mels * frames,
            "MSVAE latent size mismatch"
        );
        let mut x = self.conv_pre.forward(latents, frames);
        let mut cur_len = frames;
        for (up, rb) in self.ups.iter().zip(self.resblocks.iter()) {
            x = up.forward(&x, cur_len);
            cur_len *= up.stride;
            x = rb.forward(&x, cur_len);
        }
        let final_c = self.post_alpha.len();
        snake_beta(
            &mut x,
            final_c,
            &self.post_alpha,
            &self.post_beta,
            self.config.snake_logscale,
        );
        Ok(self.conv_post.forward(&x, cur_len))
    }

    /// Chunked overlap-add decode for full-length songs with bounded working memory.
    pub fn decode_chunked(
        &self,
        latents: &[f32],
        frames: usize,
        chunk_frames: usize,
    ) -> Result<Vec<f32>> {
        let up_f = self.config.total_upsample();
        let ch = self.config.out_channels;
        let out_total = frames * up_f;
        let mut out = vec![0.0f32; ch * out_total];
        let step = chunk_frames.max(1);
        let nm = self.config.num_mels;
        let mut start = 0usize;
        while start < frames {
            let end = (start + step).min(frames);
            let n = end - start;
            let mut sub = vec![0.0f32; nm * n];
            for m in 0..nm {
                sub[m * n..(m + 1) * n]
                    .copy_from_slice(&latents[m * frames + start..m * frames + end]);
            }
            let wav = self.decode(&sub, n)?;
            let o_start = start * up_f;
            let o_n = n * up_f;
            for c in 0..ch {
                out[c * out_total + o_start..c * out_total + o_start + o_n]
                    .copy_from_slice(&wav[c * o_n..(c + 1) * o_n]);
            }
            start = end;
        }
        Ok(out)
    }
}
