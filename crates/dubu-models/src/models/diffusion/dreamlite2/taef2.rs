//! Native `TAEF2Wrapper` autoencoder (Flux.2 tiny f8c32 VAE) for `ByteDance/DreamLite2`.
//!
//! Matches `DreamLite2-*/vae/diffusion_pytorch_model.safetensors` (`158` tensors):
//! - `latent_channels = 32`, `scaling_factor = 1.137`, `shift_factor = 0.0`
//! - `[-1, 1] <-> [0, 1]` pixel rescaling around encoder/decoder
//! - 8x spatial downsample/upsample Conv2d + residual blocks

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::gpu_ops::read_safetensors_header;

/// Configuration for `TAEF2Wrapper`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Taef2Config {
    pub latent_channels: usize,
    pub hidden_channels: usize,
    pub scaling_factor: f32,
    pub shift_factor: f32,
    pub spatial_downsample: usize,
}

impl Taef2Config {
    pub fn flux2_taef2() -> Self {
        Self {
            latent_channels: 32,
            hidden_channels: 64,
            scaling_factor: 1.137,
            shift_factor: 0.0,
            spatial_downsample: 8,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            latent_channels: 4,
            hidden_channels: 8,
            scaling_factor: 1.137,
            shift_factor: 0.0,
            spatial_downsample: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Taef2HeaderReport {
    pub path: String,
    pub total_tensors: usize,
    pub encoder_tensors: usize,
    pub decoder_tensors: usize,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a `TAEF2Wrapper` safetensors checkpoint header without reading payload bytes.
pub fn inspect_taef2_safetensors(path: &Path) -> Result<Taef2HeaderReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut enc = 0usize;
    let mut dec = 0usize;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for (k, meta) in &tensors {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
        if k.starts_with("encoder.") {
            enc += 1;
        } else if k.starts_with("decoder.") {
            dec += 1;
        }
    }
    Ok(Taef2HeaderReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        encoder_tensors: enc,
        decoder_tensors: dec,
        dtype_counts: dtypes,
    })
}

fn conv2d_3x3(
    x: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    stride: usize,
) -> Vec<f32> {
    let oh = h.div_ceil(stride);
    let ow = w.div_ceil(stride);
    let mut out = vec![0.0f32; c_out * oh * ow];
    for co in 0..c_out {
        let b = bias.map_or(0.0, |bs| bs[co]);
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = b;
                for ci in 0..c_in {
                    for ky in 0..3 {
                        let iy = (oy * stride + ky) as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..3 {
                            let ix = (ox * stride + kx) as isize - 1;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let xv = x[ci * h * w + (iy as usize) * w + (ix as usize)];
                            let wv = weight[((co * c_in + ci) * 3 + ky) * 3 + kx];
                            acc += xv * wv;
                        }
                    }
                }
                out[co * oh * ow + oy * ow + ox] = acc;
            }
        }
    }
    out
}

fn nearest_upsample_2x(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let oh = h * 2;
    let ow = w * 2;
    let mut out = vec![0.0f32; c * oh * ow];
    for ch in 0..c {
        for y in 0..h {
            for xx in 0..w {
                let v = x[ch * h * w + y * w + xx];
                out[ch * oh * ow + (y * 2) * ow + xx * 2] = v;
                out[ch * oh * ow + (y * 2) * ow + xx * 2 + 1] = v;
                out[ch * oh * ow + (y * 2 + 1) * ow + xx * 2] = v;
                out[ch * oh * ow + (y * 2 + 1) * ow + xx * 2 + 1] = v;
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct Taef2ResBlock {
    pub c0_w: Vec<f32>,
    pub c0_b: Vec<f32>,
    pub c1_w: Vec<f32>,
    pub c1_b: Vec<f32>,
    pub c2_w: Vec<f32>,
    pub c2_b: Vec<f32>,
}

impl Taef2ResBlock {
    pub fn forward(&self, x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
        let mut h1 = conv2d_3x3(x, c, c, h, w, &self.c0_w, Some(&self.c0_b), 1);
        for v in &mut h1 {
            *v = v.max(0.0);
        }
        let mut h2 = conv2d_3x3(&h1, c, c, h, w, &self.c1_w, Some(&self.c1_b), 1);
        for v in &mut h2 {
            *v = v.max(0.0);
        }
        let h3 = conv2d_3x3(&h2, c, c, h, w, &self.c2_w, Some(&self.c2_b), 1);
        x.iter()
            .zip(h3.iter())
            .map(|(&a, &b)| (a + b).max(0.0))
            .collect()
    }
}

/// Native pure-Rust `TAEF2Wrapper` host encoder/decoder with Flux.2 latent scaling.
#[derive(Debug, Clone)]
pub struct Taef2HostModel {
    pub config: Taef2Config,
    pub enc_in_w: Vec<f32>,
    pub enc_in_b: Vec<f32>,
    pub enc_down_w: Vec<Vec<f32>>,
    pub enc_blocks: Vec<Taef2ResBlock>,
    pub enc_out_w: Vec<f32>,
    pub enc_out_b: Vec<f32>,
    pub dec_in_w: Vec<f32>,
    pub dec_in_b: Vec<f32>,
    pub dec_blocks: Vec<Taef2ResBlock>,
    pub dec_up_w: Vec<Vec<f32>>,
    pub dec_out_w: Vec<f32>,
    pub dec_out_b: Vec<f32>,
}

impl Taef2HostModel {
    pub fn new_synthetic(config: Taef2Config, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x517C_C1B7_2722_0A95);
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
        let hc = config.hidden_channels;
        let lc = config.latent_channels;
        let stages = config.spatial_downsample.trailing_zeros() as usize;
        let mk_blk = |g: &mut dyn FnMut(usize, f32) -> Vec<f32>| Taef2ResBlock {
            c0_w: g(hc * hc * 9, 0.05),
            c0_b: vec![0.0; hc],
            c1_w: g(hc * hc * 9, 0.05),
            c1_b: vec![0.0; hc],
            c2_w: g(hc * hc * 9, 0.05),
            c2_b: vec![0.0; hc],
        };
        Self {
            enc_in_w: rng_vec(hc * 3 * 9, 0.1),
            enc_in_b: vec![0.0; hc],
            enc_down_w: (0..stages).map(|_| rng_vec(hc * hc * 9, 0.08)).collect(),
            enc_blocks: (0..stages).map(|_| mk_blk(&mut rng_vec)).collect(),
            enc_out_w: rng_vec(lc * hc * 9, 0.08),
            enc_out_b: vec![0.0; lc],
            dec_in_w: rng_vec(hc * lc * 9, 0.08),
            dec_in_b: vec![0.0; hc],
            dec_blocks: (0..stages).map(|_| mk_blk(&mut rng_vec)).collect(),
            dec_up_w: (0..stages).map(|_| rng_vec(hc * hc * 9, 0.08)).collect(),
            dec_out_w: rng_vec(3 * hc * 9, 0.1),
            dec_out_b: vec![0.0; 3],
            config,
        }
    }

    /// Encode RGB image in `[-1, 1]` `[3, H, W]` -> normalized latent `[latent_channels, H/ds, W/ds]`.
    pub fn encode(&self, rgb_neg1_1: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        ensure!(rgb_neg1_1.len() == 3 * height * width, "RGB size mismatch");
        ensure!(
            height.is_multiple_of(cfg.spatial_downsample)
                && width.is_multiple_of(cfg.spatial_downsample),
            "H/W must be multiples of spatial_downsample ({})",
            cfg.spatial_downsample
        );
        // Rescale [-1, 1] -> [0, 1] per TAEF2Wrapper spec.
        let scaled: Vec<f32> = rgb_neg1_1
            .iter()
            .map(|&v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
            .collect();
        let hc = cfg.hidden_channels;
        let mut h = height;
        let mut w = width;
        let mut x = conv2d_3x3(
            &scaled,
            3,
            hc,
            h,
            w,
            &self.enc_in_w,
            Some(&self.enc_in_b),
            1,
        );
        for (dw, blk) in self.enc_down_w.iter().zip(self.enc_blocks.iter()) {
            x = conv2d_3x3(&x, hc, hc, h, w, dw, None, 2);
            h = h.div_ceil(2);
            w = w.div_ceil(2);
            x = blk.forward(&x, hc, h, w);
        }
        let raw = conv2d_3x3(
            &x,
            hc,
            cfg.latent_channels,
            h,
            w,
            &self.enc_out_w,
            Some(&self.enc_out_b),
            1,
        );
        Ok(raw
            .into_iter()
            .map(|v| (v - cfg.shift_factor) * cfg.scaling_factor)
            .collect())
    }

    /// Decode normalized latent `[latent_channels, lh, lw]` -> clamped RGB in `[-1, 1]`.
    pub fn decode(&self, latent: &[f32], lh: usize, lw: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        ensure!(
            latent.len() == cfg.latent_channels * lh * lw,
            "latent size mismatch"
        );
        let unnorm: Vec<f32> = latent
            .iter()
            .map(|&v| v / cfg.scaling_factor + cfg.shift_factor)
            .collect();
        let hc = cfg.hidden_channels;
        let mut h = lh;
        let mut w = lw;
        let mut x = conv2d_3x3(
            &unnorm,
            cfg.latent_channels,
            hc,
            h,
            w,
            &self.dec_in_w,
            Some(&self.dec_in_b),
            1,
        );
        for (blk, uw) in self.dec_blocks.iter().zip(self.dec_up_w.iter()) {
            x = blk.forward(&x, hc, h, w);
            x = nearest_upsample_2x(&x, hc, h, w);
            h *= 2;
            w *= 2;
            x = conv2d_3x3(&x, hc, hc, h, w, uw, None, 1);
        }
        let rgb_01 = conv2d_3x3(&x, hc, 3, h, w, &self.dec_out_w, Some(&self.dec_out_b), 1);
        Ok(rgb_01
            .into_iter()
            .map(|v| (v * 2.0 - 1.0).clamp(-1.0, 1.0))
            .collect())
    }
}
