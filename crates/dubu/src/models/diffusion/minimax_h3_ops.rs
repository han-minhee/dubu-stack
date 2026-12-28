//! Dense single-stream MiniMax H3 DiT block operations and host forward engine.
//!
//! Tensor dimensions match the verified 50-block MiniMax H3 checkpoints:
//! - `hidden_size = 5376`, `num_heads = 56`, `head_dim = 128` (`attn_dim = 7168`)
//! - `qkv_proj = [21504, 5376]`, `out_proj = [5376, 7168]`, `q_norm/k_norm = [128]`
//! - SwiGLU MLP `fc1 = [28672, 5376]`, `fc2 = [5376, 14336]`
//! - `adaln_t_table = [1025, 8]`, `blocks.i.adaln_proj = [96768, 8]` (18 * hidden_size)
//! - `condition_proj = [5376, 5120]`, `token_refiner.blocks.0..1` + `final_norm`
//! - `rope.inv_freq = [16]`

use anyhow::{Result, ensure};

use crate::models::diffusion::minimax_h3::{
    MiniMaxH3ConditioningPlan, MiniMaxH3DitConfig, RopeCoord3D,
};
use crate::models::diffusion::{
    DiffusionBackend, DiffusionModality, LatentShape, RectifiedFlowSchedule,
};

/// Row-major dense linear layer (`weight` shape `[out_dim, in_dim]`).
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    pub fn new(
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        ensure!(
            weight.len() == out_dim * in_dim,
            "linear weight len ({}) != {out_dim}*{in_dim}",
            weight.len()
        );
        if let Some(b) = &bias {
            ensure!(
                b.len() == out_dim,
                "linear bias len ({}) != {out_dim}",
                b.len()
            );
        }
        Ok(Self {
            out_dim,
            in_dim,
            weight,
            bias,
        })
    }

    /// Forward pass over `[seq_len, in_dim]` returning `[seq_len, out_dim]`.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        ensure!(
            x.len() == seq_len * self.in_dim,
            "linear input len ({}) != {seq_len}*{}",
            x.len(),
            self.in_dim
        );
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        for t in 0..seq_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let o_row = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
            for (o_idx, dst) in o_row.iter_mut().enumerate() {
                let w_row = &self.weight[o_idx * self.in_dim..(o_idx + 1) * self.in_dim];
                let mut acc = self.bias.as_ref().map_or(0.0f32, |b| b[o_idx]);
                for (xv, wv) in x_row.iter().zip(w_row.iter()) {
                    acc += xv * wv;
                }
                *dst = acc;
            }
        }
        Ok(out)
    }
}

/// Weights for one MiniMax H3 transformer block (or token-refiner block when `adaln_proj` is `None`).
#[derive(Debug, Clone)]
pub struct MiniMaxH3BlockWeights {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub qkv_proj: LinearLayer,
    pub out_proj: LinearLayer,
    pub mlp_fc1: LinearLayer,
    pub mlp_fc2: LinearLayer,
    pub adaln_proj: Option<LinearLayer>,
}

/// Complete MiniMax H3 DiT weight container.
#[derive(Debug, Clone)]
pub struct MiniMaxH3DitWeights {
    pub adaln_t_table: Vec<f32>,
    pub condition_proj: LinearLayer,
    pub video_patch_proj: LinearLayer,
    pub rope_inv_freq: Vec<f32>,
    pub token_refiner_blocks: Vec<MiniMaxH3BlockWeights>,
    pub token_refiner_final_norm: Vec<f32>,
    pub blocks: Vec<MiniMaxH3BlockWeights>,
    pub final_norm: Vec<f32>,
    pub final_adaln_proj: LinearLayer,
    pub final_video_out: LinearLayer,
}

/// RMS normalization over the last dimension of `[seq_len, dim]`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    let dim = weight.len();
    ensure!(
        dim > 0 && x.len().is_multiple_of(dim),
        "rms_norm shape mismatch"
    );
    let seq_len = x.len() / dim;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..seq_len {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean_sq = src.iter().map(|v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for ((d, s), w) in dst.iter_mut().zip(src.iter()).zip(weight.iter()) {
            *d = s * inv_rms * w;
        }
    }
    Ok(out)
}

/// Linearly interpolate the AdaLN timestep table `[table_size, embed_dim]` at `sigma in [0, 1]`.
pub fn lookup_adaln_embedding(
    table: &[f32],
    table_size: usize,
    embed_dim: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    ensure!(
        table_size >= 2 && table.len() == table_size * embed_dim,
        "adaln_t_table len ({}) != {table_size}*{embed_dim}",
        table.len()
    );
    let pos = sigma.clamp(0.0, 1.0) * ((table_size - 1) as f32);
    let i0 = (pos.floor() as usize).min(table_size - 1);
    let i1 = (i0 + 1).min(table_size - 1);
    let frac = pos - (i0 as f32);
    let mut out = vec![0.0f32; embed_dim];
    for k in 0..embed_dim {
        let a = table[i0 * embed_dim + k];
        let b = table[i1 * embed_dim + k];
        out[k] = a + frac * (b - a);
    }
    Ok(out)
}

/// Apply 3D multimodal RoPE `(t, y, x)` across heads in-place on `[seq_len, num_heads * head_dim]`.
/// Preserves L2 norm of every head vector.
pub fn apply_3d_rope(
    tensor: &mut [f32],
    coords: &[RopeCoord3D],
    num_heads: usize,
    head_dim: usize,
    inv_freq: &[f32],
) -> Result<()> {
    let seq_len = coords.len();
    let attn_dim = num_heads * head_dim;
    ensure!(
        tensor.len() == seq_len * attn_dim,
        "rope tensor len ({}) != {seq_len}*{attn_dim}",
        tensor.len()
    );
    ensure!(head_dim.is_multiple_of(2), "head_dim must be even for RoPE");
    ensure!(!inv_freq.is_empty(), "rope inv_freq must be non-empty");

    let half_dim = head_dim / 2;
    let pairs_per_axis = (half_dim / 3).max(1);
    for (t, coord) in coords.iter().enumerate() {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for p in 0..half_dim {
                let axis_val = if p < pairs_per_axis {
                    coord.t as f32
                } else if p < pairs_per_axis * 2 {
                    coord.y as f32
                } else {
                    coord.x as f32
                };
                let freq = inv_freq[p % inv_freq.len()];
                let angle = axis_val * freq;
                let (s, c) = angle.sin_cos();
                let x0 = tensor[base + 2 * p];
                let x1 = tensor[base + 2 * p + 1];
                tensor[base + 2 * p] = x0 * c - x1 * s;
                tensor[base + 2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

/// Multi-head scaled dot-product attention over `[seq_len, num_heads * head_dim]`.
pub fn single_stream_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let attn_dim = num_heads * head_dim;
    ensure!(
        q.len() == seq_len * attn_dim
            && k.len() == seq_len * attn_dim
            && v.len() == seq_len * attn_dim,
        "attention Q/K/V length mismatch"
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * attn_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        for qi in 0..seq_len {
            let q_base = (qi * num_heads + h) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let k_base = (ki * num_heads + h) * head_dim;
                let k_slice = &k[k_base..k_base + head_dim];
                let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let o_base = (qi * num_heads + h) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (ki, &w) in scores.iter().enumerate() {
                    let v_base = (ki * num_heads + h) * head_dim;
                    acc += w * inv_denom * v[v_base + d];
                }
                out[o_base + d] = acc;
            }
        }
    }
    Ok(out)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU MLP: `fc2(silu(gate) * up)` where `[gate, up] = fc1(x)`.
pub fn swiglu_mlp(
    x: &[f32],
    seq_len: usize,
    fc1: &LinearLayer,
    fc2: &LinearLayer,
) -> Result<Vec<f32>> {
    ensure!(
        fc1.out_dim.is_multiple_of(2) && fc1.out_dim / 2 == fc2.in_dim,
        "SwiGLU dimension mismatch: fc1.out_dim={}, fc2.in_dim={}",
        fc1.out_dim,
        fc2.in_dim
    );
    let inner = fc2.in_dim;
    let h = fc1.forward(x, seq_len)?;
    let mut act = vec![0.0f32; seq_len * inner];
    for t in 0..seq_len {
        let row = &h[t * fc1.out_dim..(t + 1) * fc1.out_dim];
        let dst = &mut act[t * inner..(t + 1) * inner];
        for i in 0..inner {
            dst[i] = silu(row[i]) * row[inner + i];
        }
    }
    fc2.forward(&act, seq_len)
}

fn apply_modulation(
    x: &[f32],
    seq_len: usize,
    dim: usize,
    shift: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        for d in 0..dim {
            out[t * dim + d] = x[t * dim + d] * (1.0 + scale[d]) + shift[d];
        }
    }
    out
}

fn apply_residual_gate(x: &mut [f32], delta: &[f32], seq_len: usize, dim: usize, gate: &[f32]) {
    for t in 0..seq_len {
        for d in 0..dim {
            x[t * dim + d] += delta[t * dim + d] * gate[d];
        }
    }
}

fn run_transformer_block(
    hidden: &mut [f32],
    seq_len: usize,
    cfg: &MiniMaxH3DitConfig,
    blk: &MiniMaxH3BlockWeights,
    coords: Option<&[RopeCoord3D]>,
    rope_inv_freq: &[f32],
    adaln_emb: Option<&[f32]>,
) -> Result<()> {
    let d = cfg.hidden_size;
    let attn_dim = cfg.num_heads * cfg.head_dim;

    // Derive shift/scale/gate parameters when AdaLN is active.
    let mod_params = if let (Some(proj), Some(emb)) = (&blk.adaln_proj, adaln_emb) {
        let full = proj.forward(emb, 1)?;
        ensure!(full.len() >= 6 * d, "adaln_proj output too small");
        Some(full)
    } else {
        None
    };

    let n1 = rms_norm(hidden, &blk.norm1, 1e-6)?;
    let x1 = if let Some(m) = &mod_params {
        apply_modulation(&n1, seq_len, d, &m[0..d], &m[d..2 * d])
    } else {
        n1
    };

    let qkv = blk.qkv_proj.forward(&x1, seq_len)?;
    ensure!(
        qkv.len() == seq_len * 3 * attn_dim,
        "qkv_proj output len mismatch"
    );
    let mut q = vec![0.0f32; seq_len * attn_dim];
    let mut k = vec![0.0f32; seq_len * attn_dim];
    let mut v = vec![0.0f32; seq_len * attn_dim];
    for t in 0..seq_len {
        let src = &qkv[t * 3 * attn_dim..(t + 1) * 3 * attn_dim];
        q[t * attn_dim..(t + 1) * attn_dim].copy_from_slice(&src[0..attn_dim]);
        k[t * attn_dim..(t + 1) * attn_dim].copy_from_slice(&src[attn_dim..2 * attn_dim]);
        v[t * attn_dim..(t + 1) * attn_dim].copy_from_slice(&src[2 * attn_dim..3 * attn_dim]);
    }
    q = rms_norm(&q, &blk.q_norm, 1e-6)?;
    k = rms_norm(&k, &blk.k_norm, 1e-6)?;
    if let Some(c) = coords {
        apply_3d_rope(&mut q, c, cfg.num_heads, cfg.head_dim, rope_inv_freq)?;
        apply_3d_rope(&mut k, c, cfg.num_heads, cfg.head_dim, rope_inv_freq)?;
    }

    let attn = single_stream_attention(&q, &k, &v, seq_len, cfg.num_heads, cfg.head_dim)?;
    let attn_out = blk.out_proj.forward(&attn, seq_len)?;
    if let Some(m) = &mod_params {
        apply_residual_gate(hidden, &attn_out, seq_len, d, &m[2 * d..3 * d]);
    } else {
        for (dst, src) in hidden.iter_mut().zip(attn_out.iter()) {
            *dst += src;
        }
    }

    let n2 = rms_norm(hidden, &blk.norm2, 1e-6)?;
    let x2 = if let Some(m) = &mod_params {
        apply_modulation(&n2, seq_len, d, &m[3 * d..4 * d], &m[4 * d..5 * d])
    } else {
        n2
    };
    let mlp_out = swiglu_mlp(&x2, seq_len, &blk.mlp_fc1, &blk.mlp_fc2)?;
    if let Some(m) = &mod_params {
        apply_residual_gate(hidden, &mlp_out, seq_len, d, &m[5 * d..6 * d]);
    } else {
        for (dst, src) in hidden.iter_mut().zip(mlp_out.iter()) {
            *dst += src;
        }
    }
    Ok(())
}

/// Patchify `[C, F, H, W]` latent into `[F * (H/p) * (W/p), C * p * p]`.
pub fn patchify_latent(latent: &[f32], shape: LatentShape, patch: usize) -> Result<Vec<f32>> {
    ensure!(
        shape.height.is_multiple_of(patch) && shape.width.is_multiple_of(patch),
        "latent spatial dims must be divisible by patch size {patch}"
    );
    let expected = shape.element_count()?;
    ensure!(latent.len() == expected, "latent len mismatch");
    let ph = shape.height / patch;
    let pw = shape.width / patch;
    let patch_dim = shape.channels * patch * patch;
    let mut tokens = vec![0.0f32; shape.frames * ph * pw * patch_dim];
    let mut tok = 0usize;
    for f in 0..shape.frames {
        for py in 0..ph {
            for px in 0..pw {
                let dst = &mut tokens[tok * patch_dim..(tok + 1) * patch_dim];
                let mut k = 0usize;
                for c in 0..shape.channels {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            let y = py * patch + dy;
                            let x = px * patch + dx;
                            let idx = ((c * shape.frames + f) * shape.height + y) * shape.width + x;
                            dst[k] = latent[idx];
                            k += 1;
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    Ok(tokens)
}

/// Unpatchify `[F * (H/p) * (W/p), C * p * p]` back to `[C, F, H, W]`.
pub fn unpatchify_latent(tokens: &[f32], shape: LatentShape, patch: usize) -> Result<Vec<f32>> {
    let ph = shape.height / patch;
    let pw = shape.width / patch;
    let patch_dim = shape.channels * patch * patch;
    ensure!(
        tokens.len() == shape.frames * ph * pw * patch_dim,
        "patch token len mismatch"
    );
    let mut out = vec![0.0f32; shape.element_count()?];
    let mut tok = 0usize;
    for f in 0..shape.frames {
        for py in 0..ph {
            for px in 0..pw {
                let src = &tokens[tok * patch_dim..(tok + 1) * patch_dim];
                let mut k = 0usize;
                for c in 0..shape.channels {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            let y = py * patch + dy;
                            let x = px * patch + dx;
                            let idx = ((c * shape.frames + f) * shape.height + y) * shape.width + x;
                            out[idx] = src[k];
                            k += 1;
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    Ok(out)
}

/// Host-executable MiniMax H3 dense single-stream DiT model.
#[derive(Debug, Clone)]
pub struct MiniMaxH3DitModel {
    pub config: MiniMaxH3DitConfig,
    pub weights: MiniMaxH3DitWeights,
}

impl MiniMaxH3DitModel {
    pub fn new(config: MiniMaxH3DitConfig, weights: MiniMaxH3DitWeights) -> Self {
        Self { config, weights }
    }

    /// Run a single flow-matching DiT forward step predicting velocity over `shape`.
    pub fn forward_step(
        &self,
        noisy_latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let patch = cfg.patch_size as usize;
        let text_len = plan.text_token_count;
        ensure!(
            text_cond.len() == text_len * cfg.condition_dim,
            "text_cond len ({}) != {text_len}*{}",
            text_cond.len(),
            cfg.condition_dim
        );
        let patches = patchify_latent(noisy_latent, shape, patch)?;
        let target_len = patches.len() / cfg.patch_in_dim;
        ensure!(
            target_len == plan.target_token_count,
            "target token count ({target_len}) != plan ({})",
            plan.target_token_count
        );

        let mut text_hidden = self.weights.condition_proj.forward(text_cond, text_len)?;
        for blk in &self.weights.token_refiner_blocks {
            run_transformer_block(
                &mut text_hidden,
                text_len,
                cfg,
                blk,
                None,
                &self.weights.rope_inv_freq,
                None,
            )?;
        }
        text_hidden = rms_norm(&text_hidden, &self.weights.token_refiner_final_norm, 1e-6)?;

        let img_hidden = self
            .weights
            .video_patch_proj
            .forward(&patches, target_len)?;
        let total_len = text_len + target_len;
        let mut hidden = Vec::with_capacity(total_len * cfg.hidden_size);
        hidden.extend_from_slice(&text_hidden);
        hidden.extend_from_slice(&img_hidden);

        let adaln_emb = lookup_adaln_embedding(
            &self.weights.adaln_t_table,
            cfg.adaln_table_size,
            cfg.adaln_embed_dim,
            sigma,
        )?;
        let coords = if plan.rope_coords.len() == total_len {
            Some(plan.rope_coords.as_slice())
        } else {
            None
        };
        for blk in &self.weights.blocks {
            run_transformer_block(
                &mut hidden,
                total_len,
                cfg,
                blk,
                coords,
                &self.weights.rope_inv_freq,
                Some(&adaln_emb),
            )?;
        }

        let target_start = text_len * cfg.hidden_size;
        let target_hidden = rms_norm(&hidden[target_start..], &self.weights.final_norm, 1e-6)?;
        let final_mod = self.weights.final_adaln_proj.forward(&adaln_emb, 1)?;
        let d = cfg.hidden_size;
        let modulated = apply_modulation(
            &target_hidden,
            target_len,
            d,
            &final_mod[0..d],
            &final_mod[d..2 * d],
        );
        let pred_tokens = self
            .weights
            .final_video_out
            .forward(&modulated, target_len)?;
        unpatchify_latent(&pred_tokens, shape, patch)
    }

    /// Execute a full Rectified Flow Euler denoising pass using `pdd_sigmas` when available.
    pub fn denoise(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        text_cond: &[f32],
        plan: &MiniMaxH3ConditioningPlan,
    ) -> Result<Vec<f32>> {
        let sigmas = match &self.config.pdd_sigmas {
            Some(s) if s.len() >= 2 => s.clone(),
            _ => RectifiedFlowSchedule::new(self.config.default_steps, self.config.default_shift)?
                .sigmas(),
        };
        let mut sample = initial_latent.to_vec();
        for pair in sigmas.windows(2) {
            let dt = pair[1] - pair[0];
            let vel = self.forward_step(&sample, shape, pair[0], text_cond, plan)?;
            RectifiedFlowSchedule::euler_step(&mut sample, &vel, dt)?;
        }
        Ok(sample)
    }
}

impl DiffusionBackend for MiniMaxH3DitModel {
    fn name(&self) -> &'static str {
        "minimax-h3-dit-host"
    }

    fn modality(&self) -> DiffusionModality {
        self.config.modality
    }

    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>> {
        ensure!(
            conditioning.len().is_multiple_of(self.config.condition_dim),
            "conditioning len not divisible by condition_dim"
        );
        let text_tokens = conditioning.len() / self.config.condition_dim;
        let pixel_h = (shape.height as u32) * self.config.spatial_downsample;
        let pixel_w = (shape.width as u32) * self.config.spatial_downsample;
        let plan = MiniMaxH3ConditioningPlan::build(
            &self.config,
            text_tokens,
            &[],
            pixel_w,
            pixel_h,
            shape.frames as u32,
        )?;
        self.forward_step(latent, shape, sigma, conditioning, &plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * seed + 0.17).sin()) * scale)
            .collect()
    }

    fn make_block(cfg: &MiniMaxH3DitConfig, with_adaln: bool, seed: f32) -> MiniMaxH3BlockWeights {
        let d = cfg.hidden_size;
        let attn_dim = cfg.num_heads * cfg.head_dim;
        let m = cfg.mlp_hidden;
        MiniMaxH3BlockWeights {
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            q_norm: vec![1.0; cfg.head_dim],
            k_norm: vec![1.0; cfg.head_dim],
            qkv_proj: LinearLayer::new(
                3 * attn_dim,
                d,
                det_vec(3 * attn_dim * d, seed, 0.05),
                None,
            )
            .unwrap(),
            out_proj: LinearLayer::new(d, attn_dim, det_vec(d * attn_dim, seed + 0.1, 0.05), None)
                .unwrap(),
            mlp_fc1: LinearLayer::new(2 * m, d, det_vec(2 * m * d, seed + 0.2, 0.05), None)
                .unwrap(),
            mlp_fc2: LinearLayer::new(d, m, det_vec(d * m, seed + 0.3, 0.05), None).unwrap(),
            adaln_proj: with_adaln.then(|| {
                LinearLayer::new(
                    6 * d,
                    cfg.adaln_embed_dim,
                    det_vec(6 * d * cfg.adaln_embed_dim, seed + 0.4, 0.02),
                    Some(vec![0.0; 6 * d]),
                )
                .unwrap()
            }),
        }
    }

    #[test]
    fn rms_norm_and_3d_rope_preserve_norm() {
        let coords = vec![
            RopeCoord3D { t: 0, y: 0, x: 0 },
            RopeCoord3D { t: 1, y: 2, x: 3 },
        ];
        let mut x = det_vec(2 * 4 * 8, 0.31, 1.0);
        let before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let inv_freq = vec![1.0, 0.5, 0.25, 0.125];
        apply_3d_rope(&mut x, &coords, 4, 8, &inv_freq).unwrap();
        let after: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (before - after).abs() < 1e-5,
            "3D RoPE altered L2 norm: {before} vs {after}"
        );

        let normed = rms_norm(&x, &[1.0; 8], 1e-6).unwrap();
        assert_eq!(normed.len(), x.len());
        assert!(normed.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tiny_dit_model_end_to_end_rectified_flow_step() {
        let cfg = MiniMaxH3DitConfig::tiny_for_test();
        let d = cfg.hidden_size;
        let weights = MiniMaxH3DitWeights {
            adaln_t_table: det_vec(cfg.adaln_table_size * cfg.adaln_embed_dim, 0.13, 0.2),
            condition_proj: LinearLayer::new(
                d,
                cfg.condition_dim,
                det_vec(d * cfg.condition_dim, 0.19, 0.05),
                None,
            )
            .unwrap(),
            video_patch_proj: LinearLayer::new(
                d,
                cfg.patch_in_dim,
                det_vec(d * cfg.patch_in_dim, 0.23, 0.05),
                None,
            )
            .unwrap(),
            rope_inv_freq: vec![1.0, 0.5, 0.25, 0.125],
            token_refiner_blocks: vec![make_block(&cfg, false, 0.27)],
            token_refiner_final_norm: vec![1.0; d],
            blocks: vec![make_block(&cfg, true, 0.31), make_block(&cfg, true, 0.41)],
            final_norm: vec![1.0; d],
            final_adaln_proj: LinearLayer::new(
                2 * d,
                cfg.adaln_embed_dim,
                det_vec(2 * d * cfg.adaln_embed_dim, 0.47, 0.02),
                Some(vec![0.0; 2 * d]),
            )
            .unwrap(),
            final_video_out: LinearLayer::new(
                cfg.video_out_dim,
                d,
                det_vec(cfg.video_out_dim * d, 0.53, 0.05),
                None,
            )
            .unwrap(),
        };
        let model = MiniMaxH3DitModel::new(cfg.clone(), weights);
        let shape = LatentShape {
            batch: 1,
            channels: cfg.latent_channels,
            frames: 1,
            height: 4,
            width: 4,
        };
        let text_tokens = 3;
        let plan = MiniMaxH3ConditioningPlan::build(&cfg, text_tokens, &[], 16, 16, 1).unwrap();
        let init = det_vec(shape.element_count().unwrap(), 0.61, 0.5);
        let cond = det_vec(text_tokens * cfg.condition_dim, 0.67, 0.4);
        let out = model.denoise(&init, shape, &cond, &plan).unwrap();
        assert_eq!(out.len(), init.len());
        assert!(out.iter().all(|v| v.is_finite()));
        let diff: f32 = out
            .iter()
            .zip(init.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-4, "expected non-trivial update from DiT loop");
    }
}
