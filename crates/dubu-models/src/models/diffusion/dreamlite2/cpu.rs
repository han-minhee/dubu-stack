use anyhow::{Result, ensure};

use super::DreamLite2Config;
use crate::models::diffusion::gpu_ops::{silu_f32, sinusoidal_timestep_embedding};
use crate::models::diffusion::teacache::{TeaCacheDecision, TeaCacheHostState};

#[inline]
pub(super) fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044_715 * x * x * x)).tanh())
}

pub(super) fn linear_rows(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let or = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for c in 0..in_dim {
                acc += xr[c] * wr[c];
            }
            or[o] = acc;
        }
    }
    out
}

pub(super) fn layer_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().sum::<f32>() / (dim as f32);
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = (var + eps).sqrt().recip();
        let or = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            let mut v = (xr[c] - mean) * inv;
            if let Some(w) = weight {
                v *= w[c];
            }
            if let Some(b) = bias {
                v += b[c];
            }
            or[c] = v;
        }
    }
    out
}

pub(super) fn rms_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let ms = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = (ms + eps).sqrt().recip();
        let or = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            or[c] = xr[c] * inv * weight[c];
        }
    }
    out
}

/// Depthwise 2D convolution on NCHW `[C, H, W]` with zero padding.
pub(super) fn depthwise_conv2d_cpu(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
    k: usize,
) -> Vec<f32> {
    let pad = k / 2;
    let mut out = vec![0.0f32; c * h * w];
    for ch in 0..c {
        let x_ch = &x[ch * h * w..(ch + 1) * h * w];
        let w_ch = &weight[ch * k * k..(ch + 1) * k * k];
        let o_ch = &mut out[ch * h * w..(ch + 1) * h * w];
        let b = bias[ch];
        for y in 0..h {
            for xx in 0..w {
                let mut acc = b;
                for ky in 0..k {
                    let iy = (y + ky) as isize - pad as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..k {
                        let ix = (xx + kx) as isize - pad as isize;
                        if ix < 0 || ix >= w as isize {
                            continue;
                        }
                        acc += x_ch[(iy as usize) * w + (ix as usize)] * w_ch[ky * k + kx];
                    }
                }
                o_ch[y * w + xx] = acc;
            }
        }
    }
    out
}

/// Pointwise 1x1 Conv2d on NCHW `[C_in, H, W]` -> `[C_out, H, W]`.
pub(super) fn conv2d_1x1_cpu(
    x: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c_out * hw];
    for co in 0..c_out {
        let b = bias[co];
        let o_ch = &mut out[co * hw..(co + 1) * hw];
        o_ch.fill(b);
        for ci in 0..c_in {
            let wt = weight[co * c_in + ci];
            let x_ch = &x[ci * hw..(ci + 1) * hw];
            for i in 0..hw {
                o_ch[i] += wt * x_ch[i];
            }
        }
    }
    out
}

/// Build 3D M-RoPE `(cos, sin)` tables `[seq, head_dim]` matching `dreamlite2/models/rope.py`.
pub fn build_dreamlite2_3d_mrope_tables(
    height: usize,
    width: usize,
    t_index: usize,
    head_dim: usize,
    axes_dim: [usize; 3],
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    debug_assert_eq!(axes_dim[0] + axes_dim[1] + axes_dim[2], half);
    let seq = height * width;
    let mut cos_tbl = vec![0.0f32; seq * head_dim];
    let mut sin_tbl = vec![0.0f32; seq * head_dim];

    let inv_axis = |dim: usize| -> Vec<f32> {
        (0..dim)
            .map(|i| 1.0 / theta.powf((i as f32) / (dim.max(1) as f32)))
            .collect()
    };
    let inv_t = inv_axis(axes_dim[0]);
    let inv_h = inv_axis(axes_dim[1]);
    let inv_w = inv_axis(axes_dim[2]);

    for y in 0..height {
        for x in 0..width {
            let tok = y * width + x;
            let row_cos = &mut cos_tbl[tok * head_dim..(tok + 1) * head_dim];
            let row_sin = &mut sin_tbl[tok * head_dim..(tok + 1) * head_dim];
            let mut off = 0usize;
            for &inv in &inv_t {
                let a = (t_index as f32) * inv;
                let (s, c) = a.sin_cos();
                row_cos[off] = c;
                row_cos[off + half] = c;
                row_sin[off] = s;
                row_sin[off + half] = s;
                off += 1;
            }
            for &inv in &inv_h {
                let a = (y as f32) * inv;
                let (s, c) = a.sin_cos();
                row_cos[off] = c;
                row_cos[off + half] = c;
                row_sin[off] = s;
                row_sin[off + half] = s;
                off += 1;
            }
            for &inv in &inv_w {
                let a = (x as f32) * inv;
                let (s, c) = a.sin_cos();
                row_cos[off] = c;
                row_cos[off + half] = c;
                row_sin[off] = s;
                row_sin[off + half] = s;
                off += 1;
            }
        }
    }
    (cos_tbl, sin_tbl)
}

fn apply_half_rope(x: &[f32], cos: &[f32], sin: &[f32], d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut out = vec![0.0f32; d];
    for i in 0..half {
        let a = x[i];
        let b = x[i + half];
        out[i] = a * cos[i] - b * sin[i];
        out[i + half] = b * cos[i + half] + a * sin[i + half];
    }
    out
}

/// `O(N)` RoPE linear attention matching `DreamLite2RoPELinearAttnProcessor`.
///
/// Uses `phi(x) = ELU(x) + 1.0` with RoPE applied to `Q`/`K` in the numerator and raw
/// unrotated `phi(Q)`/`phi(K)` in the denominator (`clamp_min(1e-6)`).
#[allow(clippy::too_many_arguments)]
pub fn dreamlite2_elu_linear_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let hidden = heads * head_dim;
    let mut out = vec![0.0f32; seq * hidden];

    let elu_p1 = |x: f32| if x > 0.0 { x + 1.0 } else { x.exp() };

    for h in 0..heads {
        let mut q_raw = vec![0.0f32; seq * head_dim];
        let mut k_raw = vec![0.0f32; seq * head_dim];
        let mut q_rot = vec![0.0f32; seq * head_dim];
        let mut k_rot = vec![0.0f32; seq * head_dim];

        for t in 0..seq {
            let base = t * hidden + h * head_dim;
            let qn = rms_norm_rows(&q[base..base + head_dim], 1, head_dim, q_norm, eps);
            let kn = rms_norm_rows(&k[base..base + head_dim], 1, head_dim, k_norm, eps);
            let qr: Vec<f32> = qn.into_iter().map(elu_p1).collect();
            let kr: Vec<f32> = kn.into_iter().map(elu_p1).collect();
            let c_row = &cos_tbl[t * head_dim..(t + 1) * head_dim];
            let s_row = &sin_tbl[t * head_dim..(t + 1) * head_dim];
            let q_r = apply_half_rope(&qr, c_row, s_row, head_dim);
            let k_r = apply_half_rope(&kr, c_row, s_row, head_dim);
            q_raw[t * head_dim..(t + 1) * head_dim].copy_from_slice(&qr);
            k_raw[t * head_dim..(t + 1) * head_dim].copy_from_slice(&kr);
            q_rot[t * head_dim..(t + 1) * head_dim].copy_from_slice(&q_r);
            k_rot[t * head_dim..(t + 1) * head_dim].copy_from_slice(&k_r);
        }

        // KV summary: [D, D] = sum_t v_t * k_rot_t^T
        let mut kv = vec![0.0f32; head_dim * head_dim];
        let mut k_sum = vec![0.0f32; head_dim];
        for t in 0..seq {
            let vt = &v[t * hidden + h * head_dim..t * hidden + (h + 1) * head_dim];
            let kr = &k_rot[t * head_dim..(t + 1) * head_dim];
            let k0 = &k_raw[t * head_dim..(t + 1) * head_dim];
            for dv in 0..head_dim {
                let row = &mut kv[dv * head_dim..(dv + 1) * head_dim];
                let val = vt[dv];
                for dk in 0..head_dim {
                    row[dk] += val * kr[dk];
                }
            }
            for dk in 0..head_dim {
                k_sum[dk] += k0[dk];
            }
        }

        for t in 0..seq {
            let qr = &q_rot[t * head_dim..(t + 1) * head_dim];
            let q0 = &q_raw[t * head_dim..(t + 1) * head_dim];
            let den = q0
                .iter()
                .zip(k_sum.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .max(1e-6);
            let inv_den = den.recip();
            let o = &mut out[t * hidden + h * head_dim..t * hidden + (h + 1) * head_dim];
            for dv in 0..head_dim {
                let row = &kv[dv * head_dim..(dv + 1) * head_dim];
                let mut acc = 0.0f32;
                for dk in 0..head_dim {
                    acc += row[dk] * qr[dk];
                }
                o[dv] = acc * inv_den;
            }
        }
    }
    out
}

/// Full bidirectional scaled dot-product attention with QK RMSNorm and optional 3D M-RoPE.
#[allow(clippy::too_many_arguments)]
pub(super) fn full_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    rope: Option<(&[f32], &[f32])>,
    seq_q: usize,
    seq_k: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let dim = heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; seq_q * dim];
    let mut scores = vec![0.0f32; seq_k];

    let mut qn = vec![0.0f32; seq_q * dim];
    let mut kn = vec![0.0f32; seq_k * dim];
    for t in 0..seq_q {
        for h in 0..heads {
            let s = t * dim + h * head_dim;
            let mut vq = rms_norm_rows(&q[s..s + head_dim], 1, head_dim, q_norm, eps);
            if let Some((cos, sin)) = rope {
                vq = apply_half_rope(
                    &vq,
                    &cos[t * head_dim..(t + 1) * head_dim],
                    &sin[t * head_dim..(t + 1) * head_dim],
                    head_dim,
                );
            }
            qn[s..s + head_dim].copy_from_slice(&vq);
        }
    }
    for t in 0..seq_k {
        for h in 0..heads {
            let s = t * dim + h * head_dim;
            let mut vk = rms_norm_rows(&k[s..s + head_dim], 1, head_dim, k_norm, eps);
            if let Some((cos, sin)) = rope {
                vk = apply_half_rope(
                    &vk,
                    &cos[t * head_dim..(t + 1) * head_dim],
                    &sin[t * head_dim..(t + 1) * head_dim],
                    head_dim,
                );
            }
            kn[s..s + head_dim].copy_from_slice(&vk);
        }
    }

    for h in 0..heads {
        for tq in 0..seq_q {
            let qr = &qn[tq * dim + h * head_dim..tq * dim + (h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (tk, slot) in scores.iter_mut().enumerate().take(seq_k) {
                let kr = &kn[tk * dim + h * head_dim..tk * dim + (h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qr[d] * kr[d];
                }
                let sc = dot * scale;
                *slot = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for sc in &mut scores {
                let e = (*sc - max_s).exp();
                *sc = e;
                denom += e;
            }
            let inv = denom.recip();
            let o = &mut out[tq * dim + h * head_dim..tq * dim + (h + 1) * head_dim];
            for (tk, &p) in scores.iter().enumerate() {
                let w = p * inv;
                let vr = &v[tk * dim + h * head_dim..tk * dim + (h + 1) * head_dim];
                for d in 0..head_dim {
                    o[d] += w * vr[d];
                }
            }
        }
    }
    out
}

/// 2-branch Classifier-Free Guidance for text-to-image (`DreamLite2-base`).
pub fn apply_cfg_2branch(uncond: &[f32], cond: &[f32], guidance_scale: f32) -> Result<Vec<f32>> {
    ensure!(uncond.len() == cond.len(), "CFG branch length mismatch");
    Ok(uncond
        .iter()
        .zip(cond.iter())
        .map(|(&u, &c)| u + guidance_scale * (c - u))
        .collect())
}

/// 3-branch Classifier-Free Guidance for instruction-guided editing (`DreamLite2-base`).
pub fn apply_cfg_3branch(
    uncond: &[f32],
    img_cond: &[f32],
    full_cond: &[f32],
    img_scale: f32,
    text_scale: f32,
) -> Result<Vec<f32>> {
    ensure!(
        uncond.len() == img_cond.len() && img_cond.len() == full_cond.len(),
        "3-branch CFG length mismatch"
    );
    Ok(uncond
        .iter()
        .zip(img_cond.iter())
        .zip(full_cond.iter())
        .map(|((&u, &ic), &fc)| u + img_scale * (ic - u) + text_scale * (fc - ic))
        .collect())
}

#[derive(Debug, Clone)]
pub struct DreamLite2ConvNeXtWeights {
    pub dwconv_w: Vec<f32>,
    pub dwconv_b: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub pw1_w: Vec<f32>,
    pub pw1_b: Vec<f32>,
    pub pw2_w: Vec<f32>,
    pub pw2_b: Vec<f32>,
    pub film_w: Vec<f32>,
    pub film_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DreamLite2BlockWeights {
    pub use_full_attention: bool,
    pub norm_q: Vec<f32>,
    pub norm_k: Vec<f32>,
    pub to_q: Vec<f32>,
    pub to_k: Vec<f32>,
    pub to_v: Vec<f32>,
    pub to_out_w: Vec<f32>,
    pub to_out_b: Vec<f32>,
    pub cross_norm_q: Vec<f32>,
    pub cross_norm_k: Vec<f32>,
    pub cross_q_w: Vec<f32>,
    pub cross_q_b: Vec<f32>,
    pub cross_k_w: Vec<f32>,
    pub cross_k_b: Vec<f32>,
    pub cross_v_w: Vec<f32>,
    pub cross_v_b: Vec<f32>,
    pub cross_out_w: Vec<f32>,
    pub cross_out_b: Vec<f32>,
    pub ff_fc1_w: Vec<f32>,
    pub ff_fc1_b: Vec<f32>,
    pub ff_fc2_w: Vec<f32>,
    pub ff_fc2_b: Vec<f32>,
    pub scale_shift_table: Vec<f32>, // [6, hidden]
}

#[derive(Debug, Clone)]
pub struct DreamLite2HostModel {
    pub config: DreamLite2Config,
    pub patch_embed_w: Vec<f32>,
    pub patch_embed_b: Vec<f32>,
    pub unpatch_w: Vec<f32>,
    pub unpatch_b: Vec<f32>,
    pub time_mlp_1_w: Vec<f32>,
    pub time_mlp_1_b: Vec<f32>,
    pub time_mlp_2_w: Vec<f32>,
    pub time_mlp_2_b: Vec<f32>,
    pub time_linear_w: Vec<f32>,
    pub time_linear_b: Vec<f32>,
    pub caption_l1_w: Vec<f32>,
    pub caption_l1_b: Vec<f32>,
    pub caption_l2_w: Vec<f32>,
    pub caption_l2_b: Vec<f32>,
    pub caption_norm_w: Vec<f32>,
    pub down_blocks: Vec<DreamLite2ConvNeXtWeights>,
    pub up_blocks: Vec<DreamLite2ConvNeXtWeights>,
    pub blocks: Vec<DreamLite2BlockWeights>,
}

impl DreamLite2HostModel {
    /// Construct a deterministic synthetic host model for parity testing.
    pub fn new_synthetic(config: DreamLite2Config, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut rng_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    let u = ((st & 0xFFFF) as f32 / 32768.0) - 1.0;
                    u * scale
                })
                .collect()
        };
        let dw = config.down_width;
        let h = config.hidden_size();
        let ch = config.cross_attention_dim();
        let mlp = config.mlp_hidden_size();
        let k = config.down_kernel_size;
        let ffn_d = dw * config.down_ffn_ratio;
        let make_cn = |g: &mut dyn FnMut(usize, f32) -> Vec<f32>| DreamLite2ConvNeXtWeights {
            dwconv_w: g(dw * k * k, 0.08),
            dwconv_b: g(dw, 0.01),
            norm_w: vec![1.0; dw],
            norm_b: vec![0.0; dw],
            pw1_w: g(ffn_d * dw, 0.08),
            pw1_b: g(ffn_d, 0.01),
            pw2_w: g(dw * ffn_d, 0.05),
            pw2_b: vec![0.0; dw],
            film_w: g(2 * dw * h, 0.03),
            film_b: vec![0.0; 2 * dw],
        };
        let make_blk =
            |use_full: bool, g: &mut dyn FnMut(usize, f32) -> Vec<f32>| DreamLite2BlockWeights {
                use_full_attention: use_full,
                norm_q: vec![1.0; config.attention_head_dim],
                norm_k: vec![1.0; config.attention_head_dim],
                to_q: g(h * h, 0.08),
                to_k: g(h * h, 0.08),
                to_v: g(h * h, 0.08),
                to_out_w: g(h * h, 0.08),
                to_out_b: g(h, 0.01),
                cross_norm_q: vec![1.0; config.cross_attention_head_dim],
                cross_norm_k: vec![1.0; config.cross_attention_head_dim],
                cross_q_w: g(ch * h, 0.08),
                cross_q_b: g(ch, 0.01),
                cross_k_w: g(ch * h, 0.08),
                cross_k_b: g(ch, 0.01),
                cross_v_w: g(ch * h, 0.08),
                cross_v_b: g(ch, 0.01),
                cross_out_w: g(h * ch, 0.08),
                cross_out_b: g(h, 0.01),
                ff_fc1_w: g(mlp * h, 0.08),
                ff_fc1_b: g(mlp, 0.01),
                ff_fc2_w: g(h * mlp, 0.08),
                ff_fc2_b: g(h, 0.01),
                scale_shift_table: g(6 * h, 0.05),
            };
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let is_full = i < config.full_attention_layers_before
                || i >= config
                    .num_layers
                    .saturating_sub(config.full_attention_layers_after);
            blocks.push(make_blk(is_full, &mut rng_vec));
        }
        Self {
            patch_embed_w: rng_vec(h * config.in_channels, 0.08),
            patch_embed_b: rng_vec(h, 0.01),
            unpatch_w: rng_vec(config.out_channels * h, 0.08),
            unpatch_b: rng_vec(config.out_channels, 0.01),
            time_mlp_1_w: rng_vec(h * config.time_embed_dim, 0.08),
            time_mlp_1_b: rng_vec(h, 0.01),
            time_mlp_2_w: rng_vec(h * h, 0.08),
            time_mlp_2_b: rng_vec(h, 0.01),
            time_linear_w: rng_vec(6 * h * h, 0.05),
            time_linear_b: rng_vec(6 * h, 0.01),
            caption_l1_w: rng_vec(h * config.caption_channels, 0.08),
            caption_l1_b: rng_vec(h, 0.01),
            caption_l2_w: rng_vec(h * h, 0.08),
            caption_l2_b: rng_vec(h, 0.01),
            caption_norm_w: vec![1.0; h],
            down_blocks: (0..config.down_blocks)
                .map(|_| make_cn(&mut rng_vec))
                .collect(),
            up_blocks: (0..config.up_blocks)
                .map(|_| make_cn(&mut rng_vec))
                .collect(),
            config,
            blocks,
        }
    }

    pub(super) fn run_convnext(
        &self,
        cn: &DreamLite2ConvNeXtWeights,
        x_nchw: &[f32],
        h: usize,
        w: usize,
        temb: &[f32],
    ) -> Vec<f32> {
        let dw = self.config.down_width;
        let hw = h * w;
        let ffn_d = dw * self.config.down_ffn_ratio;
        let spatial = depthwise_conv2d_cpu(
            x_nchw,
            dw,
            h,
            w,
            &cn.dwconv_w,
            &cn.dwconv_b,
            self.config.down_kernel_size,
        );
        // NCHW -> NHWC
        let mut nhwc = vec![0.0f32; hw * dw];
        for c in 0..dw {
            for p in 0..hw {
                nhwc[p * dw + c] = spatial[c * hw + p];
            }
        }
        let n = layer_norm_rows(
            &nhwc,
            hw,
            dw,
            Some(&cn.norm_w),
            Some(&cn.norm_b),
            self.config.norm_eps,
        );
        let mut mid = linear_rows(&n, hw, dw, &cn.pw1_w, ffn_d, Some(&cn.pw1_b));
        for v in &mut mid {
            *v = gelu_exact(*v);
        }
        let out_nhwc = linear_rows(&mid, hw, ffn_d, &cn.pw2_w, dw, Some(&cn.pw2_b));
        let t_silu: Vec<f32> = temb.iter().map(|&v| silu_f32(v)).collect();
        let film = linear_rows(&t_silu, 1, temb.len(), &cn.film_w, 2 * dw, Some(&cn.film_b));
        let mut out = vec![0.0f32; dw * hw];
        for c in 0..dw {
            let scale = 1.0 + film[c];
            let shift = film[dw + c];
            for p in 0..hw {
                out[c * hw + p] = x_nchw[c * hw + p] + out_nhwc[p * dw + c] * scale + shift;
            }
        }
        out
    }

    pub(super) fn compute_conditioning(
        &self,
        sigma: f32,
        caption: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = self.config.hidden_size();
        let cap_in = self.config.caption_channels;
        let cap_len = caption.len() / cap_in;
        let t_sin =
            sinusoidal_timestep_embedding(sigma * 1000.0, self.config.time_embed_dim, 10_000.0);
        let mut t1 = linear_rows(
            &t_sin,
            1,
            self.config.time_embed_dim,
            &self.time_mlp_1_w,
            h,
            Some(&self.time_mlp_1_b),
        );
        for v in &mut t1 {
            *v = silu_f32(*v);
        }
        let temb = linear_rows(&t1, 1, h, &self.time_mlp_2_w, h, Some(&self.time_mlp_2_b));
        let temb_silu: Vec<f32> = temb.iter().map(|&v| silu_f32(v)).collect();
        let tmod = linear_rows(
            &temb_silu,
            1,
            h,
            &self.time_linear_w,
            6 * h,
            Some(&self.time_linear_b),
        );

        let mut c1 = linear_rows(
            caption,
            cap_len,
            cap_in,
            &self.caption_l1_w,
            h,
            Some(&self.caption_l1_b),
        );
        for v in &mut c1 {
            *v = gelu_exact(*v);
        }
        let c2 = linear_rows(
            &c1,
            cap_len,
            h,
            &self.caption_l2_w,
            h,
            Some(&self.caption_l2_b),
        );
        let ctx = rms_norm_rows(&c2, cap_len, h, &self.caption_norm_w, self.config.norm_eps);
        (temb, tmod, ctx)
    }

    /// Run a forward velocity prediction on a latent `[in_channels, height, width]`.
    pub fn forward(
        &self,
        latent: &[f32],
        height: usize,
        width: usize,
        sigma: f32,
        caption: &[f32],
        t_index: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let hw = height * width;
        ensure!(
            latent.len() == cfg.in_channels * hw,
            "expected latent len {}, got {}",
            cfg.in_channels * hw,
            latent.len()
        );
        let h = cfg.hidden_size();
        let dw = cfg.down_width;
        let (temb, tmod, ctx) = self.compute_conditioning(sigma, caption);
        let ctx_len = ctx.len() / h;
        let (cos_tbl, sin_tbl) = build_dreamlite2_3d_mrope_tables(
            height,
            width,
            t_index,
            cfg.attention_head_dim,
            cfg.rope_axes_dim,
            cfg.rope_theta,
        );

        // Patch embed: [in_channels, H, W] -> [hidden, H, W] -> tokens [HW, hidden]
        let embedded = conv2d_1x1_cpu(
            latent,
            cfg.in_channels,
            h,
            height,
            width,
            &self.patch_embed_w,
            &self.patch_embed_b,
        );
        // Optional ConvNeXt residual stage operates on first `down_width` channels when dw <= h.
        let mut x_tokens = vec![0.0f32; hw * h];
        for p in 0..hw {
            for c in 0..h {
                x_tokens[p * h + c] = embedded[c * hw + p];
            }
        }
        if dw <= h && !self.down_blocks.is_empty() {
            let mut stem = vec![0.0f32; dw * hw];
            for c in 0..dw {
                stem[c * hw..(c + 1) * hw].copy_from_slice(&embedded[c * hw..(c + 1) * hw]);
            }
            for cn in &self.down_blocks {
                stem = self.run_convnext(cn, &stem, height, width, &temb);
            }
            for p in 0..hw {
                for c in 0..dw {
                    x_tokens[p * h + c] = stem[c * hw + p];
                }
            }
        }

        // Hybrid transformer blocks
        for blk in &self.blocks {
            x_tokens = self.run_block(blk, &x_tokens, hw, &tmod, &ctx, ctx_len, &cos_tbl, &sin_tbl);
        }

        // Convert tokens -> NCHW -> optional up ConvNeXt -> unpatch
        let mut out_nchw = vec![0.0f32; h * hw];
        for p in 0..hw {
            for c in 0..h {
                out_nchw[c * hw + p] = x_tokens[p * h + c];
            }
        }
        if dw <= h && !self.up_blocks.is_empty() {
            let mut tail = vec![0.0f32; dw * hw];
            for c in 0..dw {
                tail[c * hw..(c + 1) * hw].copy_from_slice(&out_nchw[c * hw..(c + 1) * hw]);
            }
            for cn in &self.up_blocks {
                tail = self.run_convnext(cn, &tail, height, width, &temb);
            }
            for c in 0..dw {
                out_nchw[c * hw..(c + 1) * hw].copy_from_slice(&tail[c * hw..(c + 1) * hw]);
            }
        }
        Ok(conv2d_1x1_cpu(
            &out_nchw,
            h,
            cfg.out_channels,
            height,
            width,
            &self.unpatch_w,
            &self.unpatch_b,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        blk: &DreamLite2BlockWeights,
        x: &[f32],
        seq: usize,
        tmod: &[f32],
        ctx: &[f32],
        ctx_len: usize,
        cos_tbl: &[f32],
        sin_tbl: &[f32],
    ) -> Vec<f32> {
        let cfg = &self.config;
        let h = cfg.hidden_size();
        let ch = cfg.cross_attention_dim();
        let mlp = cfg.mlp_hidden_size();

        let mod_v =
            |slot: usize, c: usize| blk.scale_shift_table[slot * h + c] + tmod[slot * h + c];

        // 1. Modulated norm + Self-Attention (Full or O(N) ELU+1 Linear)
        let n1 = layer_norm_rows(x, seq, h, None, None, cfg.norm_eps);
        let mut x1 = vec![0.0f32; seq * h];
        for p in 0..seq {
            for c in 0..h {
                x1[p * h + c] = n1[p * h + c] * (1.0 + mod_v(1, c)) + mod_v(0, c);
            }
        }
        let q = linear_rows(&x1, seq, h, &blk.to_q, h, None);
        let k = linear_rows(&x1, seq, h, &blk.to_k, h, None);
        let v = linear_rows(&x1, seq, h, &blk.to_v, h, None);
        let attn = if blk.use_full_attention {
            full_attention_cpu(
                &q,
                &k,
                &v,
                &blk.norm_q,
                &blk.norm_k,
                Some((cos_tbl, sin_tbl)),
                seq,
                seq,
                cfg.num_attention_heads,
                cfg.attention_head_dim,
                cfg.norm_eps,
            )
        } else {
            dreamlite2_elu_linear_attention_cpu(
                &q,
                &k,
                &v,
                &blk.norm_q,
                &blk.norm_k,
                cos_tbl,
                sin_tbl,
                seq,
                cfg.num_attention_heads,
                cfg.attention_head_dim,
                cfg.norm_eps,
            )
        };
        let attn_out = linear_rows(&attn, seq, h, &blk.to_out_w, h, Some(&blk.to_out_b));
        let mut cur = vec![0.0f32; seq * h];
        for p in 0..seq {
            for c in 0..h {
                cur[p * h + c] = x[p * h + c] + mod_v(2, c) * attn_out[p * h + c];
            }
        }

        // 2. Cross-attention to Qwen3.5 caption embeddings
        let cq = linear_rows(&cur, seq, h, &blk.cross_q_w, ch, Some(&blk.cross_q_b));
        let ck = linear_rows(ctx, ctx_len, h, &blk.cross_k_w, ch, Some(&blk.cross_k_b));
        let cv = linear_rows(ctx, ctx_len, h, &blk.cross_v_w, ch, Some(&blk.cross_v_b));
        let ca = full_attention_cpu(
            &cq,
            &ck,
            &cv,
            &blk.cross_norm_q,
            &blk.cross_norm_k,
            None,
            seq,
            ctx_len,
            cfg.num_cross_attention_heads,
            cfg.cross_attention_head_dim,
            cfg.norm_eps,
        );
        let ca_out = linear_rows(&ca, seq, ch, &blk.cross_out_w, h, Some(&blk.cross_out_b));
        for i in 0..cur.len() {
            cur[i] += ca_out[i];
        }

        // 3. Modulated norm + FFN
        let n2 = layer_norm_rows(&cur, seq, h, None, None, cfg.norm_eps);
        let mut x2 = vec![0.0f32; seq * h];
        for p in 0..seq {
            for c in 0..h {
                x2[p * h + c] = n2[p * h + c] * (1.0 + mod_v(4, c)) + mod_v(3, c);
            }
        }
        let mut ff1 = linear_rows(&x2, seq, h, &blk.ff_fc1_w, mlp, Some(&blk.ff_fc1_b));
        for v in &mut ff1 {
            *v = gelu_exact(*v);
        }
        let ff2 = linear_rows(&ff1, seq, mlp, &blk.ff_fc2_w, h, Some(&blk.ff_fc2_b));
        for p in 0..seq {
            for c in 0..h {
                cur[p * h + c] += mod_v(5, c) * ff2[p * h + c];
            }
        }
        cur
    }

    /// Forward pass with optional TeaCache residual reuse across denoising steps.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_teacache(
        &self,
        latent: &[f32],
        height: usize,
        width: usize,
        sigma: f32,
        caption: &[f32],
        t_index: usize,
        step_idx: usize,
        total_steps: usize,
        cache: Option<&mut TeaCacheHostState>,
    ) -> Result<Vec<f32>> {
        let Some(state) = cache else {
            return self.forward(latent, height, width, sigma, caption, t_index);
        };
        let (_temb, tmod, _ctx) = self.compute_conditioning(sigma, caption);
        let decision = state.decide(step_idx, total_steps, &tmod);
        if decision == TeaCacheDecision::ReuseCached {
            let mut out = latent.to_vec();
            if state.apply_residual(&mut out).is_ok() {
                return Ok(out);
            }
        }
        let out = self.forward(latent, height, width, sigma, caption, t_index)?;
        state.store_residual(&out, latent)?;
        Ok(out)
    }
}
