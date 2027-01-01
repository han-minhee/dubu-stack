//! Streaming `24 kHz` `Code2Wav` decoder (`12.5 Hz` frames -> `1920` samples/`80 ms` per frame)
//! matching `talker/modeling_code2wav_decoder.py`.

use serde::{Deserialize, Serialize};

use crate::models::audio::{CausalConv1d, CausalConvTranspose1d, snake_beta};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Code2WavConfig {
    pub sample_rate: u32,
    pub num_quantizers: usize,
    pub semantic_codebook_size: usize,
    pub codebook_size: usize,
    pub hidden_size: usize,
    pub sliding_window: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    pub decoder_dim: usize,
}

impl Code2WavConfig {
    pub fn production() -> Self {
        Self {
            sample_rate: 24_000,
            num_quantizers: 16,
            semantic_codebook_size: 4096,
            codebook_size: 2048,
            hidden_size: 512,
            sliding_window: 72,
            upsample_rates: vec![8, 5, 4, 3],
            upsampling_ratios: vec![2, 2],
            decoder_dim: 1536,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            sample_rate: 24_000,
            num_quantizers: 4,
            semantic_codebook_size: 16,
            codebook_size: 16,
            hidden_size: 8,
            sliding_window: 8,
            upsample_rates: vec![4, 2],
            upsampling_ratios: vec![2],
            decoder_dim: 8,
        }
    }

    /// Total sample upsampling factor (`8*5*4*3 * 2*2 = 1920` samples per 80 ms frame at 24 kHz).
    pub fn samples_per_frame(&self) -> usize {
        self.upsample_rates.iter().product::<usize>()
            * self.upsampling_ratios.iter().product::<usize>()
    }
}

/// Pure-Rust RVQ -> causal `ConvTranspose1d` + `SnakeBeta` streaming waveform decoder.
#[derive(Debug, Clone)]
pub struct Code2WavDecoder {
    pub config: Code2WavConfig,
    pub semantic_embed: Vec<f32>,
    pub acoustic_embeds: Vec<Vec<f32>>,
    pub ups: Vec<CausalConvTranspose1d>,
    pub alphas: Vec<Vec<f32>>,
    pub betas: Vec<Vec<f32>>,
    pub conv_out: CausalConv1d,
}

impl Code2WavDecoder {
    pub fn new_synthetic(config: Code2WavConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xC24A_0080_1920_0007);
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
        let d = config.decoder_dim;
        let semantic_embed = rng_vec(config.semantic_codebook_size * d, 0.1);
        let acoustic_embeds = (1..config.num_quantizers)
            .map(|_| rng_vec(config.codebook_size * d, 0.08))
            .collect();
        let mut all_rates = config.upsampling_ratios.clone();
        all_rates.extend_from_slice(&config.upsample_rates);
        let mut cur_c = d;
        let mut ups = Vec::new();
        let mut alphas = Vec::new();
        let mut betas = Vec::new();
        for &r in &all_rates {
            let next_c = (cur_c / 2).max(2);
            ups.push(CausalConvTranspose1d {
                in_channels: cur_c,
                out_channels: next_c,
                kernel_size: r * 2,
                stride: r,
                weight: rng_vec(cur_c * next_c * r * 2, 0.08),
                bias: Some(vec![0.0; next_c]),
            });
            alphas.push(vec![0.0; next_c]);
            betas.push(vec![0.0; next_c]);
            cur_c = next_c;
        }
        let conv_out = CausalConv1d {
            in_channels: cur_c,
            out_channels: 1,
            kernel_size: 3,
            dilation: 1,
            weight: rng_vec(cur_c * 3, 0.1),
            bias: None,
        };
        Self {
            config,
            semantic_embed,
            acoustic_embeds,
            ups,
            alphas,
            betas,
            conv_out,
        }
    }

    /// Decode `[frames][num_quantizers]` RVQ tokens into mono 24 kHz waveform samples.
    pub fn decode_codes(&self, frames: &[Vec<u32>]) -> Vec<f32> {
        let t = frames.len();
        if t == 0 {
            return Vec::new();
        }
        let d = self.config.decoder_dim;
        let mut x = vec![0.0f32; d * t];
        for (fi, codes) in frames.iter().enumerate() {
            if let Some(&sc) = codes.first() {
                let id = (sc as usize) % self.config.semantic_codebook_size;
                for c in 0..d {
                    x[c * t + fi] += self.semantic_embed[id * d + c];
                }
            }
            for (qi, &ac) in codes.iter().skip(1).enumerate() {
                if let Some(tbl) = self.acoustic_embeds.get(qi) {
                    let id = (ac as usize) % self.config.codebook_size;
                    for c in 0..d {
                        x[c * t + fi] += tbl[id * d + c];
                    }
                }
            }
        }
        let mut cur_len = t;
        for (i, up) in self.ups.iter().enumerate() {
            x = up.forward(&x, cur_len);
            cur_len *= up.stride;
            snake_beta(
                &mut x,
                up.out_channels,
                &self.alphas[i],
                &self.betas[i],
                true,
            );
        }
        self.conv_out.forward(&x, cur_len)
    }
}
