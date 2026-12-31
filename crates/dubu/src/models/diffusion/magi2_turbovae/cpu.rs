use super::{Conv2dWeights, Conv3dWeights, ResNet3dWeights};
use crate::models::diffusion::gpu_ops::silu_f32 as silu;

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
pub(super) fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

pub(super) fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

pub(super) fn rmsnorm_ch_cpu(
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

pub(super) fn conv3d_rep_t_cpu(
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

pub(super) fn upsample2x_conv2d_cpu(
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

pub(super) fn resnet3d_cpu(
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

pub(super) fn pad_last_latent_frame(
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
    if t == 0 {
        return Vec::new();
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

pub(super) fn slice_time(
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

pub(super) fn concat_time(
    chunks: &[(Vec<f32>, usize)],
    b: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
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
