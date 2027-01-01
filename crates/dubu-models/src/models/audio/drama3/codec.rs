//! Fish Audio Drama 3 44.1 kHz RVQ/DAC audio codec decoder (`codec.pth`).

use serde::{Deserialize, Serialize};

use crate::models::audio::{CausalConv1d, CausalConvTranspose1d, snake_beta};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drama3CodecConfig {
    pub sample_rate: u32,
    pub num_codebooks: usize,
    pub codebook_vocab: usize,
    pub latent_dim: usize,
    pub upsample_rates: Vec<usize>,
}

impl Drama3CodecConfig {
    pub fn fish_dac_44k() -> Self {
        Self {
            sample_rate: 44_100,
            num_codebooks: 10,
            codebook_vocab: 4096,
            latent_dim: 1024,
            upsample_rates: vec![8, 8, 4, 2, 2],
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            sample_rate: 44_100,
            num_codebooks: 4,
            codebook_vocab: 16,
            latent_dim: 8,
            upsample_rates: vec![4, 2],
        }
    }

    pub fn hop_size(&self) -> usize {
        self.upsample_rates.iter().product()
    }
}

/// Pure-Rust RVQ sum + causal `ConvTranspose1d` + `SnakeBeta` DAC waveform decoder.
#[derive(Debug, Clone)]
pub struct Drama3CodecDecoder {
    pub config: Drama3CodecConfig,
    pub codebooks: Vec<Vec<f32>>,
    pub ups: Vec<CausalConvTranspose1d>,
    pub alphas: Vec<Vec<f32>>,
    pub betas: Vec<Vec<f32>>,
    pub conv_out: CausalConv1d,
}

impl Drama3CodecDecoder {
    pub fn new_synthetic(config: Drama3CodecConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xDAC4_4100_0000_0010);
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
        let d = config.latent_dim;
        let codebooks = (0..config.num_codebooks)
            .map(|_| rng_vec(config.codebook_vocab * d, 0.08))
            .collect();
        let mut cur_c = d;
        let mut ups = Vec::new();
        let mut alphas = Vec::new();
        let mut betas = Vec::new();
        for &r in &config.upsample_rates {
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
            codebooks,
            ups,
            alphas,
            betas,
            conv_out,
        }
    }

    /// Decode `[frames][num_codebooks]` RVQ tokens into mono 44.1 kHz waveform samples.
    pub fn decode(&self, frames: &[Vec<u32>]) -> Vec<f32> {
        let t = frames.len();
        if t == 0 {
            return Vec::new();
        }
        let d = self.config.latent_dim;
        let mut x = vec![0.0f32; d * t];
        for (fi, codes) in frames.iter().enumerate() {
            for (qi, &code) in codes.iter().enumerate() {
                if let Some(cb) = self.codebooks.get(qi) {
                    let id = (code as usize) % self.config.codebook_vocab;
                    for c in 0..d {
                        x[c * t + fi] += cb[id * d + c];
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
