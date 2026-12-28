//! MiniMax H3 2D ViT Image VAE decoder and safetensors loader.
//!
//! Verified against `minimax_h3_image_vae_fp16.safetensors`:
//! - `post_quant_conv = [24, 24, 1, 1]`
//! - `decoder.x_embedder = [1024, 24]`, `decoder.register_tokens = [1, 4, 1024]`
//! - 24 ViT blocks (`dim=1024`, `to_qkv=[3072,1024]`, `to_out=[1024,1024]`, SwiGLU `ff.w1=[8192,1024]`, `ff.w2=[1024,4096]`, LayerScale `scale1/scale2=[1024]`)
//! - `decoder.norm_out = [1024]`, `decoder.proj_out = [768, 1024]` (`3 * 16 * 16` RGB patch)

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::minimax_h3_ops::{
    LinearLayer, rms_norm, single_stream_attention, swiglu_mlp,
};

/// Architectural configuration for the MiniMax H3 2D ViT Image VAE decoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiniMaxH3VaeConfig {
    pub latent_channels: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub num_register_tokens: usize,
    pub spatial_downsample: usize,
}

impl MiniMaxH3VaeConfig {
    pub fn default_image_vae() -> Self {
        Self {
            latent_channels: 24,
            hidden_size: 1024,
            num_layers: 24,
            num_heads: 16,
            head_dim: 64,
            mlp_hidden: 4096,
            num_register_tokens: 4,
            spatial_downsample: 16,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            latent_channels: 4,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            head_dim: 4,
            mlp_hidden: 32,
            num_register_tokens: 2,
            spatial_downsample: 4,
        }
    }
}

/// Weights for one ViT decoder block.
#[derive(Debug, Clone)]
pub struct MiniMaxH3VaeBlockWeights {
    pub norm1: Vec<f32>,
    pub to_qkv: LinearLayer,
    pub to_out: LinearLayer,
    pub scale1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub ff_w1: LinearLayer,
    pub ff_w2: LinearLayer,
    pub scale2: Vec<f32>,
}

/// Complete MiniMax H3 Image VAE decoder weights.
#[derive(Debug, Clone)]
pub struct MiniMaxH3ImageVaeWeights {
    pub post_quant_conv: LinearLayer,
    pub x_embedder: LinearLayer,
    pub register_tokens: Vec<f32>,
    pub blocks: Vec<MiniMaxH3VaeBlockWeights>,
    pub norm_out: Vec<f32>,
    pub proj_out: LinearLayer,
}

/// Header-only validation report for the Image VAE safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeHeaderReport {
    pub path: String,
    pub total_tensors: usize,
    pub decoder_blocks: usize,
    pub has_post_quant_conv: bool,
    pub has_x_embedder: bool,
    pub has_register_tokens: bool,
    pub has_norm_out: bool,
    pub has_proj_out: bool,
}

#[derive(Debug, Deserialize)]
struct StTensorEntry {
    dtype: String,
    data_offsets: [usize; 2],
}

fn read_safetensors_meta(path: &Path) -> Result<(u64, BTreeMap<String, StTensorEntry>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len <= 64 * 1024 * 1024,
        "safetensors header length exceeds 64 MiB"
    );
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let mut tensors = BTreeMap::new();
    for (k, v) in raw {
        if k == "__metadata__" {
            continue;
        }
        let entry: StTensorEntry =
            serde_json::from_value(v).with_context(|| format!("parse safetensors entry '{k}'"))?;
        tensors.insert(k, entry);
    }
    Ok((8 + header_len, tensors))
}

fn read_tensor_f32(
    file: &mut File,
    data_base: u64,
    tensors: &BTreeMap<String, StTensorEntry>,
    name: &str,
) -> Result<Vec<f32>> {
    let entry = tensors
        .get(name)
        .with_context(|| format!("missing tensor '{name}'"))?;
    let [start, end] = entry.data_offsets;
    ensure!(end >= start, "invalid offsets for tensor '{name}'");
    let byte_len = end - start;
    file.seek(SeekFrom::Start(data_base + start as u64))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)?;
    match entry.dtype.as_str() {
        "F32" => {
            ensure!(
                byte_len.is_multiple_of(4),
                "F32 byte len mismatch for {name}"
            );
            Ok(buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        "F16" => {
            ensure!(
                byte_len.is_multiple_of(2),
                "F16 byte len mismatch for {name}"
            );
            Ok(buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect())
        }
        "BF16" => {
            ensure!(
                byte_len.is_multiple_of(2),
                "BF16 byte len mismatch for {name}"
            );
            Ok(buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect())
        }
        other => bail!("unsupported safetensors dtype '{other}' for tensor '{name}'"),
    }
}

/// Host-executable MiniMax H3 2D ViT Image VAE decoder.
#[derive(Debug, Clone)]
pub struct MiniMaxH3ImageVae {
    pub config: MiniMaxH3VaeConfig,
    pub weights: MiniMaxH3ImageVaeWeights,
}

impl MiniMaxH3ImageVae {
    pub fn new(config: MiniMaxH3VaeConfig, weights: MiniMaxH3ImageVaeWeights) -> Self {
        Self { config, weights }
    }

    /// Inspect a VAE safetensors header without reading tensor weights.
    pub fn inspect_safetensors_header(path: &Path) -> Result<VaeHeaderReport> {
        let (_, tensors) = read_safetensors_meta(path)?;
        let mut block_ids = BTreeSet::new();
        for key in tensors.keys() {
            if let Some(rest) = key.strip_prefix("decoder.transformer_blocks.")
                && let Some((idx, _)) = rest.split_once('.')
                && let Ok(n) = idx.parse::<usize>()
            {
                block_ids.insert(n);
            }
        }
        Ok(VaeHeaderReport {
            path: path.display().to_string(),
            total_tensors: tensors.len(),
            decoder_blocks: block_ids.len(),
            has_post_quant_conv: tensors.contains_key("post_quant_conv.weight"),
            has_x_embedder: tensors.contains_key("decoder.x_embedder.weight"),
            has_register_tokens: tensors.contains_key("decoder.register_tokens"),
            has_norm_out: tensors.contains_key("decoder.norm_out.weight"),
            has_proj_out: tensors.contains_key("decoder.proj_out.weight"),
        })
    }

    /// Load decoder weights (`F32`/`F16`/`BF16`) from a safetensors file.
    pub fn load_safetensors(path: &Path, cfg: MiniMaxH3VaeConfig) -> Result<Self> {
        let (data_base, tensors) = read_safetensors_meta(path)?;
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let lc = cfg.latent_channels;
        let d = cfg.hidden_size;
        let m = cfg.mlp_hidden;
        let s = cfg.spatial_downsample;
        let out_dim = 3 * s * s;

        let post_quant_conv = LinearLayer::new(
            lc,
            lc,
            read_tensor_f32(&mut file, data_base, &tensors, "post_quant_conv.weight")?,
            read_tensor_f32(&mut file, data_base, &tensors, "post_quant_conv.bias").ok(),
        )?;
        let x_embedder = LinearLayer::new(
            d,
            lc,
            read_tensor_f32(&mut file, data_base, &tensors, "decoder.x_embedder.weight")?,
            read_tensor_f32(&mut file, data_base, &tensors, "decoder.x_embedder.bias").ok(),
        )?;
        let register_tokens =
            read_tensor_f32(&mut file, data_base, &tensors, "decoder.register_tokens")?;
        ensure!(
            register_tokens.len() == cfg.num_register_tokens * d,
            "register_tokens len mismatch"
        );

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            let norm1 =
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.norm1.weight"))?;
            let to_qkv = LinearLayer::new(
                3 * d,
                d,
                read_tensor_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_qkv.weight"),
                )?,
                read_tensor_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_qkv.bias"),
                )
                .ok(),
            )?;
            let to_out = LinearLayer::new(
                d,
                d,
                read_tensor_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_out.weight"),
                )?,
                read_tensor_f32(
                    &mut file,
                    data_base,
                    &tensors,
                    &format!("{p}.attn.to_out.bias"),
                )
                .ok(),
            )?;
            let scale1 = read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.scale1"))?;
            let norm2 =
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.norm2.weight"))?;
            let ff_w1 = LinearLayer::new(
                2 * m,
                d,
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.ff.w1.weight"))?,
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.ff.w1.bias")).ok(),
            )?;
            let ff_w2 = LinearLayer::new(
                d,
                m,
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.ff.w2.weight"))?,
                read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.ff.w2.bias")).ok(),
            )?;
            let scale2 = read_tensor_f32(&mut file, data_base, &tensors, &format!("{p}.scale2"))?;
            blocks.push(MiniMaxH3VaeBlockWeights {
                norm1,
                to_qkv,
                to_out,
                scale1,
                norm2,
                ff_w1,
                ff_w2,
                scale2,
            });
        }

        let norm_out = read_tensor_f32(&mut file, data_base, &tensors, "decoder.norm_out.weight")?;
        let proj_out = LinearLayer::new(
            out_dim,
            d,
            read_tensor_f32(&mut file, data_base, &tensors, "decoder.proj_out.weight")?,
            read_tensor_f32(&mut file, data_base, &tensors, "decoder.proj_out.bias").ok(),
        )?;

        Ok(Self {
            config: cfg,
            weights: MiniMaxH3ImageVaeWeights {
                post_quant_conv,
                x_embedder,
                register_tokens,
                blocks,
                norm_out,
                proj_out,
            },
        })
    }

    /// Decode a `[C, lat_h, lat_w]` latent tensor into `[lat_h * s, lat_w * s, 3]` RGB in `[0, 1]`.
    pub fn decode(&self, latent_chw: &[f32], lat_h: usize, lat_w: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let lc = cfg.latent_channels;
        let hw = lat_h * lat_w;
        ensure!(
            latent_chw.len() == lc * hw,
            "latent_chw len ({}) != {lc}*{lat_h}*{lat_w}",
            latent_chw.len()
        );

        // Convert CHW -> HW,C for 1x1 post_quant_conv + x_embedder.
        let mut hwc = vec![0.0f32; hw * lc];
        for y in 0..lat_h {
            for x in 0..lat_w {
                let p = y * lat_w + x;
                for c in 0..lc {
                    hwc[p * lc + c] = latent_chw[c * hw + p];
                }
            }
        }
        let pq = self.weights.post_quant_conv.forward(&hwc, hw)?;
        let embedded = self.weights.x_embedder.forward(&pq, hw)?;

        let reg_n = cfg.num_register_tokens;
        let seq_len = reg_n + hw;
        let d = cfg.hidden_size;
        let mut hidden = Vec::with_capacity(seq_len * d);
        hidden.extend_from_slice(&self.weights.register_tokens);
        hidden.extend_from_slice(&embedded);

        for blk in &self.weights.blocks {
            let n1 = rms_norm(&hidden, &blk.norm1, 1e-6)?;
            let qkv = blk.to_qkv.forward(&n1, seq_len)?;
            let mut q = vec![0.0f32; seq_len * d];
            let mut k = vec![0.0f32; seq_len * d];
            let mut v = vec![0.0f32; seq_len * d];
            for t in 0..seq_len {
                let src = &qkv[t * 3 * d..(t + 1) * 3 * d];
                q[t * d..(t + 1) * d].copy_from_slice(&src[0..d]);
                k[t * d..(t + 1) * d].copy_from_slice(&src[d..2 * d]);
                v[t * d..(t + 1) * d].copy_from_slice(&src[2 * d..3 * d]);
            }
            let attn = single_stream_attention(&q, &k, &v, seq_len, cfg.num_heads, cfg.head_dim)?;
            let attn_out = blk.to_out.forward(&attn, seq_len)?;
            for t in 0..seq_len {
                for j in 0..d {
                    hidden[t * d + j] += attn_out[t * d + j] * blk.scale1[j];
                }
            }
            let n2 = rms_norm(&hidden, &blk.norm2, 1e-6)?;
            let mlp = swiglu_mlp(&n2, seq_len, &blk.ff_w1, &blk.ff_w2)?;
            for t in 0..seq_len {
                for j in 0..d {
                    hidden[t * d + j] += mlp[t * d + j] * blk.scale2[j];
                }
            }
        }

        // Drop register tokens, normalize, project to RGB patch pixels, and unpatchify.
        let spatial = &hidden[reg_n * d..];
        let normed = rms_norm(spatial, &self.weights.norm_out, 1e-6)?;
        let patches = self.weights.proj_out.forward(&normed, hw)?;

        let s = cfg.spatial_downsample;
        let out_h = lat_h * s;
        let out_w = lat_w * s;
        let patch_dim = 3 * s * s;
        let mut rgb = vec![0.0f32; out_h * out_w * 3];
        for py in 0..lat_h {
            for px in 0..lat_w {
                let p_idx = py * lat_w + px;
                let src = &patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                for dy in 0..s {
                    for dx in 0..s {
                        let oy = py * s + dy;
                        let ox = px * s + dx;
                        for c in 0..3 {
                            let val = src[(c * s + dy) * s + dx];
                            // Map decoder output from [-1, 1] into [0, 1].
                            rgb[(oy * out_w + ox) * 3 + c] = (val * 0.5 + 0.5).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        Ok(rgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * seed + 0.11).cos()) * scale)
            .collect()
    }

    fn write_test_safetensors(path: &Path, items: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, shape, data) in items {
            let start = blob.len();
            for v in data {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let end = blob.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&blob).unwrap();
    }

    #[test]
    fn tiny_vit_vae_decodes_latent_to_rgb_pixels() {
        let cfg = MiniMaxH3VaeConfig::tiny_for_test();
        let lc = cfg.latent_channels;
        let d = cfg.hidden_size;
        let m = cfg.mlp_hidden;
        let s = cfg.spatial_downsample;
        let out_dim = 3 * s * s;

        let mut items: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "post_quant_conv.weight".into(),
                vec![lc, lc, 1, 1],
                det_vec(lc * lc, 0.1, 0.1),
            ),
            ("post_quant_conv.bias".into(), vec![lc], vec![0.0; lc]),
            (
                "decoder.x_embedder.weight".into(),
                vec![d, lc],
                det_vec(d * lc, 0.2, 0.1),
            ),
            ("decoder.x_embedder.bias".into(), vec![d], vec![0.0; d]),
            (
                "decoder.register_tokens".into(),
                vec![1, cfg.num_register_tokens, d],
                det_vec(cfg.num_register_tokens * d, 0.3, 0.05),
            ),
            ("decoder.norm_out.weight".into(), vec![d], vec![1.0; d]),
            (
                "decoder.proj_out.weight".into(),
                vec![out_dim, d],
                det_vec(out_dim * d, 0.4, 0.1),
            ),
            (
                "decoder.proj_out.bias".into(),
                vec![out_dim],
                vec![0.0; out_dim],
            ),
        ];
        for i in 0..cfg.num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            let seed = 0.5 + (i as f32) * 0.1;
            items.push((format!("{p}.norm1.weight"), vec![d], vec![1.0; d]));
            items.push((
                format!("{p}.attn.to_qkv.weight"),
                vec![3 * d, d],
                det_vec(3 * d * d, seed, 0.05),
            ));
            items.push((
                format!("{p}.attn.to_out.weight"),
                vec![d, d],
                det_vec(d * d, seed + 0.02, 0.05),
            ));
            items.push((format!("{p}.scale1"), vec![d], vec![0.1; d]));
            items.push((format!("{p}.norm2.weight"), vec![d], vec![1.0; d]));
            items.push((
                format!("{p}.ff.w1.weight"),
                vec![2 * m, d],
                det_vec(2 * m * d, seed + 0.04, 0.05),
            ));
            items.push((
                format!("{p}.ff.w2.weight"),
                vec![d, m],
                det_vec(d * m, seed + 0.06, 0.05),
            ));
            items.push((format!("{p}.scale2"), vec![d], vec![0.1; d]));
        }

        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = items
            .iter()
            .map(|(k, sh, v)| (k.as_str(), sh.clone(), v.clone()))
            .collect();
        let tmp = tempfile::tempdir().unwrap();
        let st_path = tmp.path().join("vae.safetensors");
        write_test_safetensors(&st_path, &refs);

        let hdr = MiniMaxH3ImageVae::inspect_safetensors_header(&st_path).unwrap();
        assert_eq!(hdr.decoder_blocks, 2);
        assert!(hdr.has_post_quant_conv && hdr.has_x_embedder && hdr.has_proj_out);

        let vae = MiniMaxH3ImageVae::load_safetensors(&st_path, cfg).unwrap();
        let latent = det_vec(lc * 2 * 2, 0.9, 0.5);
        let rgb = vae.decode(&latent, 2, 2).unwrap();
        assert_eq!(rgb.len(), (2 * s) * (2 * s) * 3);
        assert!(rgb.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}
