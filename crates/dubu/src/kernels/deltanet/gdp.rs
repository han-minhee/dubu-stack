use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_split_l2norm_expand_kernel(
    mixed: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    v_exp: &mut [f32],
    g_exp: &mut [f32],
    beta_exp: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
    decay_min: f32,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if t >= (batch as usize) || h >= nh {
        terminate!();
    }

    let channels = nh * (dk + r_u * (dk + dv));
    let m_base = t * channels;
    let q_off = m_base + h * dk;
    let k_base = m_base + nh * dk;
    let v_base = m_base + nh * dk * (1usize + r_u);

    // L2-normalize q[t, h, :] and write into u == r_u - 1 (zeros elsewhere).
    let mut q_sq = 0.0f32;
    let mut iq = lane;
    while iq < dk {
        let qv = mixed[q_off + iq];
        q_sq += qv * qv;
        iq += stride;
    }
    let q_inv = 1.0f32 / f32::sqrt(plane_sum(q_sq) + eps);
    let mut iq2 = lane;
    while iq2 < dk {
        let qn = mixed[q_off + iq2] * q_inv;
        for u in 0..r_u {
            let dst = ((t * r_u + u) * nh + h) * dk + iq2;
            q_exp[dst] = if u == r_u - 1usize { qn } else { 0.0f32 };
        }
        iq2 += stride;
    }

    // L2-normalize k[t, u, h, :] and copy v[t, u, h, :] for u in 0..r_u.
    for u in 0..r_u {
        let exp_step = t * r_u + u;
        let k_src = k_base + (u * nh + h) * dk;
        let mut k_sq = 0.0f32;
        let mut ik = lane;
        while ik < dk {
            let kv = mixed[k_src + ik];
            k_sq += kv * kv;
            ik += stride;
        }
        let k_inv = 1.0f32 / f32::sqrt(plane_sum(k_sq) + eps);
        let mut ik2 = lane;
        while ik2 < dk {
            k_exp[(exp_step * nh + h) * dk + ik2] = mixed[k_src + ik2] * k_inv;
            ik2 += stride;
        }

        let v_src = v_base + (u * nh + h) * dv;
        let mut iv = lane;
        while iv < dv {
            v_exp[(exp_step * nh + h) * dv + iv] = mixed[v_src + iv];
            iv += stride;
        }
    }

    // Expand g (decay on u == 0, 0.0 on u > 0) and beta = sigmoid(beta_raw).
    let mut iu = lane;
    while iu < r_u {
        let exp_idx = (t * r_u + iu) * nh + h;
        let braw = beta_raw[(t * r_u + iu) * nh + h];
        beta_exp[exp_idx] = 1.0f32 / (1.0f32 + f32::exp(-braw));
        if iu == 0usize {
            let a_in = alpha[t * nh + h] + dt_bias[h];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            let mut g_val = sp * ssm_a[h];
            if decay_min < 0.0f32 {
                g_val = f32::clamp(g_val, decay_min, 0.0f32);
            }
            g_exp[exp_idx] = g_val;
        } else {
            g_exp[exp_idx] = 0.0f32;
        }
        iu += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_extract_gate_rmsnorm_kernel(
    dn_out_exp: &[f32],
    gate_proj: &[f32],
    ssm_norm: &[f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if t >= (batch as usize) || h >= nh {
        terminate!();
    }

    let src_base = ((t * r_u + (r_u - 1usize)) * nh + h) * dv;
    let dst_off = h * dv;
    let dst_base = t * nh * dv + dst_off;

    let mut sum_sq = 0.0f32;
    let mut iv = lane;
    while iv < dv {
        let g = gate_proj[dst_base + iv];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv] * silu_g;
        sum_sq += y * y;
        iv += stride;
    }
    let inv_rms = 1.0f32 / f32::sqrt(plane_sum(sum_sq) / f32::cast_from(dv) + eps);
    let mut iv2 = lane;
    while iv2 < dv {
        let g = gate_proj[dst_base + iv2];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv2] * silu_g;
        out[dst_base + iv2] = y * inv_rms * ssm_norm[dst_off + iv2];
        iv2 += stride;
    }
}

/// Split post-conv1d+SiLU GDP buffer (`[batch, n_heads * (d_k + r*(d_k+d_v))]`) into
/// expanded `[batch * r, n_heads, ...]` tensors for Householder-`r` Gated DeltaProduct.
#[allow(clippy::too_many_arguments)]
pub fn gdp_split_l2norm_expand(
    dev: &Device,
    mixed: &GpuBuffer,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    q_exp: &GpuBuffer,
    k_exp: &GpuBuffer,
    v_exp: &GpuBuffer,
    g_exp: &GpuBuffer,
    beta_exp: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
    decay_min: f32,
) {
    if batch == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim;
    unsafe {
        gdp_split_l2norm_expand_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(pdim),
            mixed.as_arg(),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            q_exp.as_arg(),
            k_exp.as_arg(),
            v_exp.as_arg(),
            g_exp.as_arg(),
            beta_exp.as_arg(),
            batch as u32,
            n_heads as u32,
            d_k as u32,
            d_v as u32,
            r_steps as u32,
            eps,
            decay_min,
        );
    }
    dev.record_launch();
}

/// Extract the final Householder step (`u = r - 1`) from `dn_out_exp`, multiply by `silu(gate_proj)`,
/// apply per-head RMSNorm across `d_v`, and scale by full `[n_heads * d_v]` `ssm_norm`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_extract_gate_rmsnorm(
    dev: &Device,
    dn_out_exp: &GpuBuffer,
    gate_proj: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
) {
    if batch == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim;
    unsafe {
        gdp_extract_gate_rmsnorm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(pdim),
            dn_out_exp.as_arg(),
            gate_proj.as_arg(),
            ssm_norm.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            d_v as u32,
            r_steps as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// Fused `batch == 1` Wave32 GDP Conv1d + SiLU + state update + split + L2-norm + Householder-`r` expand.
/// Reads `q_proj`, `k_proj`, `v_proj` directly, eliminating all 3 `scatter_strided_cols` + `ssm_conv1d`
/// + `gdp_split_l2norm_expand` launches.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_conv1d_split_l2norm_expand_b1_kernel(
    q_proj: &[f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    v_exp: &mut [f32],
    g_exp: &mut [f32],
    beta_exp: &mut [f32],
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    r_steps: u32,
    conv_k: u32,
    eps: f32,
    decay_min: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    let ksize = conv_k as usize;
    let hist = ksize - 1usize;
    if h >= nh {
        terminate!();
    }

    let ch = nh * (dk + r_u * (dk + dv));
    let mut sh_buf = Shared::<[f32]>::new_slice(512usize);

    // 1. Q conv1d + SiLU + state shift + L2-norm -> q_exp[r_u - 1, h, :] (zeros elsewhere)
    let mut q_sq = 0.0f32;
    let mut iq = lane;
    while iq < dk {
        let p_idx = h * dk + iq;
        let x_new = q_proj[p_idx];
        let c = p_idx;
        let w_base = c * ksize;
        let mut acc = 0.0f32;
        for k in 0..hist {
            acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
        }
        acc = fma(x_new, conv_weight[w_base + hist], acc);
        let qv = acc / (1.0f32 + f32::exp(-acc));
        for s in 0..hist {
            let nxt = if s + 1usize < hist {
                conv_state[(s + 1usize) * ch + c]
            } else {
                x_new
            };
            conv_state[s * ch + c] = nxt;
        }
        sh_buf[iq] = qv;
        q_sq = fma(qv, qv, q_sq);
        iq += 32usize;
    }
    let q_inv = 1.0f32 / f32::sqrt(plane_sum(q_sq) + eps);
    let mut iq2 = lane;
    while iq2 < dk {
        let qn = sh_buf[iq2] * q_inv;
        for u in 0..r_u {
            q_exp[(u * nh + h) * dk + iq2] = if u == r_u - 1usize { qn } else { 0.0f32 };
        }
        iq2 += 32usize;
    }

    // 2. K and V conv1d + SiLU + state shift (+ K L2-norm) for u in 0..r_u
    let k_ch_base = nh * dk;
    let v_ch_base = nh * dk * (1usize + r_u);
    for u in 0..r_u {
        let mut k_sq = 0.0f32;
        let mut ik = lane;
        while ik < dk {
            let p_idx = (u * nh + h) * dk + ik;
            let x_new = k_proj[p_idx];
            let c = k_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
            }
            acc = fma(x_new, conv_weight[w_base + hist], acc);
            let kv = acc / (1.0f32 + f32::exp(-acc));
            for s in 0..hist {
                let nxt = if s + 1usize < hist {
                    conv_state[(s + 1usize) * ch + c]
                } else {
                    x_new
                };
                conv_state[s * ch + c] = nxt;
            }
            sh_buf[ik] = kv;
            k_sq = fma(kv, kv, k_sq);
            ik += 32usize;
        }
        let k_inv = 1.0f32 / f32::sqrt(plane_sum(k_sq) + eps);
        let mut ik2 = lane;
        while ik2 < dk {
            k_exp[(u * nh + h) * dk + ik2] = sh_buf[ik2] * k_inv;
            ik2 += 32usize;
        }

        let mut iv = lane;
        while iv < dv {
            let p_idx = (u * nh + h) * dv + iv;
            let x_new = v_proj[p_idx];
            let c = v_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
            }
            acc = fma(x_new, conv_weight[w_base + hist], acc);
            let vv = acc / (1.0f32 + f32::exp(-acc));
            for s in 0..hist {
                let nxt = if s + 1usize < hist {
                    conv_state[(s + 1usize) * ch + c]
                } else {
                    x_new
                };
                conv_state[s * ch + c] = nxt;
            }
            v_exp[p_idx] = vv;
            iv += 32usize;
        }
    }

    // 3. Expand g and beta = sigmoid(beta_raw)
    let mut iu = lane;
    while iu < r_u {
        let exp_idx = iu * nh + h;
        let braw = beta_raw[exp_idx];
        beta_exp[exp_idx] = 1.0f32 / (1.0f32 + f32::exp(-braw));
        if iu == 0usize {
            let a_in = alpha[h] + dt_bias[h];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            let mut g_val = sp * ssm_a[h];
            if decay_min < 0.0f32 {
                g_val = f32::clamp(g_val, decay_min, 0.0f32);
            }
            g_exp[exp_idx] = g_val;
        } else {
            g_exp[exp_idx] = 0.0f32;
        }
        iu += 32usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_conv1d_split_l2norm_expand_b1_par_kernel(
    q_proj: &[f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    v_exp: &mut [f32],
    g_exp: &mut [f32],
    beta_exp: &mut [f32],
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    r_steps: u32,
    conv_k: u32,
    eps: f32,
    decay_min: f32,
) {
    let h = CUBE_POS_X as usize;
    let job = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    let ksize = conv_k as usize;
    let hist = ksize - 1usize;
    if h >= nh {
        terminate!();
    }

    let ch = nh * (dk + r_u * (dk + dv));
    let mut sh_buf = Shared::<[f32]>::new_slice(512usize);

    if job == 0usize {
        let mut q_sq = 0.0f32;
        let mut iq = lane;
        while iq < dk {
            let p_idx = h * dk + iq;
            let x_new = q_proj[p_idx];
            let c = p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            if hist == 3usize {
                let s0 = conv_state[c];
                let s1 = conv_state[ch + c];
                let s2 = conv_state[2usize * ch + c];
                acc = fma(s0, conv_weight[w_base], acc);
                acc = fma(s1, conv_weight[w_base + 1usize], acc);
                acc = fma(s2, conv_weight[w_base + 2usize], acc);
                acc = fma(x_new, conv_weight[w_base + 3usize], acc);
                conv_state[c] = s1;
                conv_state[ch + c] = s2;
                conv_state[2usize * ch + c] = x_new;
            } else {
                for k in 0..hist {
                    acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
                }
                acc = fma(x_new, conv_weight[w_base + hist], acc);
                for s in 0..hist {
                    let nxt = if s + 1usize < hist {
                        conv_state[(s + 1usize) * ch + c]
                    } else {
                        x_new
                    };
                    conv_state[s * ch + c] = nxt;
                }
            }
            let qv = acc / (1.0f32 + f32::exp(-acc));
            sh_buf[iq] = qv;
            q_sq = fma(qv, qv, q_sq);
            iq += 32usize;
        }
        let q_inv = 1.0f32 / f32::sqrt(plane_sum(q_sq) + eps);
        let mut iq2 = lane;
        while iq2 < dk {
            let qn = sh_buf[iq2] * q_inv;
            for u in 0..r_u {
                q_exp[(u * nh + h) * dk + iq2] = if u == r_u - 1usize { qn } else { 0.0f32 };
            }
            iq2 += 32usize;
        }
        let mut iu = lane;
        while iu < r_u {
            let exp_idx = iu * nh + h;
            let braw = beta_raw[exp_idx];
            beta_exp[exp_idx] = 1.0f32 / (1.0f32 + f32::exp(-braw));
            if iu == 0usize {
                let a_in = alpha[h] + dt_bias[h];
                let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
                let mut g_val = sp * ssm_a[h];
                if decay_min < 0.0f32 {
                    g_val = f32::clamp(g_val, decay_min, 0.0f32);
                }
                g_exp[exp_idx] = g_val;
            } else {
                g_exp[exp_idx] = 0.0f32;
            }
            iu += 32usize;
        }
    } else if job <= r_u {
        let u = job - 1usize;
        let k_ch_base = nh * dk;
        let mut k_sq = 0.0f32;
        let mut ik = lane;
        while ik < dk {
            let p_idx = (u * nh + h) * dk + ik;
            let x_new = k_proj[p_idx];
            let c = k_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            if hist == 3usize {
                let s0 = conv_state[c];
                let s1 = conv_state[ch + c];
                let s2 = conv_state[2usize * ch + c];
                acc = fma(s0, conv_weight[w_base], acc);
                acc = fma(s1, conv_weight[w_base + 1usize], acc);
                acc = fma(s2, conv_weight[w_base + 2usize], acc);
                acc = fma(x_new, conv_weight[w_base + 3usize], acc);
                conv_state[c] = s1;
                conv_state[ch + c] = s2;
                conv_state[2usize * ch + c] = x_new;
            } else {
                for k in 0..hist {
                    acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
                }
                acc = fma(x_new, conv_weight[w_base + hist], acc);
                for s in 0..hist {
                    let nxt = if s + 1usize < hist {
                        conv_state[(s + 1usize) * ch + c]
                    } else {
                        x_new
                    };
                    conv_state[s * ch + c] = nxt;
                }
            }
            let kv = acc / (1.0f32 + f32::exp(-acc));
            sh_buf[ik] = kv;
            k_sq = fma(kv, kv, k_sq);
            ik += 32usize;
        }
        let k_inv = 1.0f32 / f32::sqrt(plane_sum(k_sq) + eps);
        let mut ik2 = lane;
        while ik2 < dk {
            k_exp[(u * nh + h) * dk + ik2] = sh_buf[ik2] * k_inv;
            ik2 += 32usize;
        }
    } else {
        let u = job - 1usize - r_u;
        let v_ch_base = nh * dk * (1usize + r_u);
        let mut iv = lane;
        while iv < dv {
            let p_idx = (u * nh + h) * dv + iv;
            let x_new = v_proj[p_idx];
            let c = v_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            if hist == 3usize {
                let s0 = conv_state[c];
                let s1 = conv_state[ch + c];
                let s2 = conv_state[2usize * ch + c];
                acc = fma(s0, conv_weight[w_base], acc);
                acc = fma(s1, conv_weight[w_base + 1usize], acc);
                acc = fma(s2, conv_weight[w_base + 2usize], acc);
                acc = fma(x_new, conv_weight[w_base + 3usize], acc);
                conv_state[c] = s1;
                conv_state[ch + c] = s2;
                conv_state[2usize * ch + c] = x_new;
            } else {
                for k in 0..hist {
                    acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
                }
                acc = fma(x_new, conv_weight[w_base + hist], acc);
                for s in 0..hist {
                    let nxt = if s + 1usize < hist {
                        conv_state[(s + 1usize) * ch + c]
                    } else {
                        x_new
                    };
                    conv_state[s * ch + c] = nxt;
                }
            }
            v_exp[p_idx] = acc / (1.0f32 + f32::exp(-acc));
            iv += 32usize;
        }
    }
}

/// Fused `batch == 1` Wave32 GDP Conv1d + SiLU + split + L2-norm + expand.
#[allow(clippy::too_many_arguments)]
pub fn gdp_conv1d_split_l2norm_expand_b1(
    dev: &Device,
    q_proj: &GpuBuffer,
    k_proj: &GpuBuffer,
    v_proj: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    q_exp: &GpuBuffer,
    k_exp: &GpuBuffer,
    v_exp: &GpuBuffer,
    g_exp: &GpuBuffer,
    beta_exp: &GpuBuffer,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    r_steps: usize,
    conv_k: usize,
    eps: f32,
    decay_min: f32,
) {
    assert!(
        dev.has_fixed_plane_dim(32) && d_k <= 512 && conv_k >= 2,
        "gdp_conv1d_split_l2norm_expand_b1 requires Wave32, d_k<=512, conv_k>=2"
    );
    if dev.profile.backend_name == "rocm-hip" && r_steps >= 1 {
        unsafe {
            gdp_conv1d_split_l2norm_expand_b1_par_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, (1 + 2 * r_steps) as u32, 1),
                CubeDim::new_1d(32),
                q_proj.as_arg(),
                k_proj.as_arg(),
                v_proj.as_arg(),
                conv_state.as_arg(),
                conv_weight.as_arg(),
                alpha.as_arg(),
                beta_raw.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                q_exp.as_arg(),
                k_exp.as_arg(),
                v_exp.as_arg(),
                g_exp.as_arg(),
                beta_exp.as_arg(),
                n_heads as u32,
                d_k as u32,
                d_v as u32,
                r_steps as u32,
                conv_k as u32,
                eps,
                decay_min,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        gdp_conv1d_split_l2norm_expand_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(32),
            q_proj.as_arg(),
            k_proj.as_arg(),
            v_proj.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            q_exp.as_arg(),
            k_exp.as_arg(),
            v_exp.as_arg(),
            g_exp.as_arg(),
            beta_exp.as_arg(),
            n_heads as u32,
            d_k as u32,
            d_v as u32,
            r_steps as u32,
            conv_k as u32,
            eps,
            decay_min,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1_kernel(
    dn_out_exp: &[f32],
    gate_proj: &[f32],
    ssm_norm: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    n_heads: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
    #[comptime] apply_fwht: bool,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if h >= nh {
        terminate!();
    }

    let src_base = ((r_u - 1usize) * nh + h) * dv;
    let dst_off = h * dv;
    let mut sh_y = Shared::<[f32]>::new_slice(512usize);

    let mut sum_sq = 0.0f32;
    let mut iv = lane;
    while iv < dv {
        let g = gate_proj[dst_off + iv];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv] * silu_g;
        sh_y[iv] = y;
        sum_sq = fma(y, y, sum_sq);
        iv += 32usize;
    }
    let inv_rms = 1.0f32 / f32::sqrt(plane_sum(sum_sq) / f32::cast_from(dv) + eps);

    let blks_per_h = dv / 32usize;
    let h_blk_base = h * blks_per_h;
    for b in 0..blks_per_h {
        let i = b * 32usize + lane;
        let val = sh_y[i] * inv_rms * ssm_norm[dst_off + i];
        let rot = if apply_fwht {
            crate::kernels::norm::shuffle_fwht32_lane(val, lane as u32)
        } else {
            val
        };
        crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            h_blk_base + b,
            0usize,
            1usize,
            q8_qs,
            q8_scales,
            q8_sums,
            true,
        );
    }
}

/// Fused `batch == 1` Wave32 GDP final-step extract + `silu(gate)` + per-head RMSNorm +
/// block-32 FWHT + `Q8_1_BlockSum` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
    dev: &Device,
    dn_out_exp: &GpuBuffer,
    gate_proj: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_heads: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
) {
    assert!(
        dev.has_fixed_plane_dim(32) && d_v.is_multiple_of(32) && d_v <= 512,
        "gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1 requires Wave32, d_v%32==0, d_v<=512"
    );
    unsafe {
        gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(32),
            dn_out_exp.as_arg(),
            gate_proj.as_arg(),
            ssm_norm.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            n_heads as u32,
            d_v as u32,
            r_steps as u32,
            eps,
            true,
        );
    }
    dev.record_launch();
}

/// Fused `batch == 1` Wave32 GDP final-step extract + `silu(gate)` + per-head RMSNorm +
/// plain (non-FWHT) `Q8_1_BlockSum` quantization for raw GGUF `Q4KDirect` / `Q5KSoA` / `Q6KSoA`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_extract_gate_rmsnorm_q8_1_sums_b1(
    dev: &Device,
    dn_out_exp: &GpuBuffer,
    gate_proj: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_heads: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
) {
    assert!(
        dev.has_fixed_plane_dim(32) && d_v.is_multiple_of(32) && d_v <= 512,
        "gdp_extract_gate_rmsnorm_q8_1_sums_b1 requires Wave32, d_v%32==0, d_v<=512"
    );
    unsafe {
        gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(32),
            dn_out_exp.as_arg(),
            gate_proj.as_arg(),
            ssm_norm.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            n_heads as u32,
            d_v as u32,
            r_steps as u32,
            eps,
            false,
        );
    }
    dev.record_launch();
}
