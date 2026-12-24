use super::super::*;

/// Causal dilated depthwise 1D convolution with persistent state ring + optional SiLU activation.
/// Used for Qwen 4 Gated DeltaNet (`dilation = 1, apply_silu = true`) and Qwen 4 PLE conv
/// (`dilation = ple_ngram_size, apply_silu = true`).
///
/// Layout:
/// - `x`: `[batch, channels]`
/// - `conv_state`: `[hist_len, channels]` where `hist_len = (kernel_size - 1) * dilation` (`<= 16`)
/// - `conv_weight`: `[channels, kernel_size]` (row-major: `conv_weight[c * kernel_size + k]`)
/// - `out`: `[batch, channels]`
#[cube(launch_unchecked)]
pub(crate) fn ssm_conv1d_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    x_stride: u32,
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    #[comptime] apply_silu: bool,
) {
    let tid = UNIT_POS_X as usize;
    let c = (CUBE_POS_X as usize) * MAX_CHANNELS_PER_CUBE + tid;
    let xs = x_stride as usize;
    let ch = channels as usize;
    let ksize = kernel_size as usize;
    let dil = dilation as usize;
    let hist = (ksize - 1usize) * dil;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let mut sh_state = Shared::<[f32]>::new_slice(MAX_CHANNELS_PER_CUBE * MAX_CONV_HIST);
    if c < ch {
        for s in 0..hist {
            sh_state[tid * MAX_CONV_HIST + s] = conv_state[s * ch + c];
        }
    }

    if c < ch {
        for t in 0..batch_u {
            let mut acc = 0.0f32;
            for k in 0..ksize {
                let src_pos = t + hist - (ksize - 1usize - k) * dil;
                let xv = if src_pos < hist {
                    sh_state[tid * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c]
                };
                acc += xv * conv_weight[c * ksize + k];
            }
            if apply_silu {
                acc = acc / (1.0f32 + f32::exp(-acc));
            }
            out[(roff + t) * ch + c] = acc;
        }

        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_state[tid * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c]
            };
            conv_state[s * ch + c] = val;
        }
    }
}
/// Fused DeltaNet Conv1D + SiLU + Q/K/V split + head L2-normalization.
/// Reads `[0..conv_ch]` from strided `qkv_gate [batch, x_stride]`, applies depthwise causal conv1d
/// (`hist = d_conv - 1`) with SiLU using and updating `conv_state [hist, conv_ch]`, then normalizes
/// each Q and K head (`x / sqrt(sum(x^2) + eps)`) in-wave before writing `q_out`, `k_out`, `v_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn deltanet_conv1d_split_l2norm_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    batch: u32,
    row_offset: u32,
    x_stride: u32,
    conv_ch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    kernel_size: u32,
    eps: f32,
) {
    let h_idx = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let pdim = PLANE_DIM as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let ch = conv_ch as usize;
    let xs = x_stride as usize;
    let ksize = kernel_size as usize;
    let hist = ksize - 1usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let is_q = h_idx < nkh;
    let is_k = !is_q && (h_idx < 2usize * nkh);
    let head_dim = if is_q || is_k { dk } else { dv };
    let head_local = if is_q {
        h_idx
    } else if is_k {
        h_idx - nkh
    } else {
        h_idx - 2usize * nkh
    };
    let ch_base = if is_q {
        head_local * dk
    } else if is_k {
        nkh * dk + head_local * dk
    } else {
        2usize * nkh * dk + head_local * dv
    };

    let c0_local = lane;
    let c1_local = lane + pdim;
    let c2_local = lane + 2usize * pdim;
    let c3_local = lane + 3usize * pdim;
    let c0 = ch_base + c0_local;
    let c1 = ch_base + c1_local;
    let c2 = ch_base + c2_local;
    let c3 = ch_base + c3_local;
    let act0 = c0_local < head_dim;
    let act1 = c1_local < head_dim;
    let act2 = c2_local < head_dim;
    let act3 = c3_local < head_dim;

    let mut sh_hist = Shared::<[f32]>::new_slice(MAX_CHANNELS_PER_CUBE * MAX_CONV_HIST);
    if act0 {
        for s in 0..hist {
            sh_hist[c0_local * MAX_CONV_HIST + s] = conv_state[s * ch + c0];
        }
    }
    if act1 {
        for s in 0..hist {
            sh_hist[c1_local * MAX_CONV_HIST + s] = conv_state[s * ch + c1];
        }
    }
    if act2 {
        for s in 0..hist {
            sh_hist[c2_local * MAX_CONV_HIST + s] = conv_state[s * ch + c2];
        }
    }
    if act3 {
        for s in 0..hist {
            sh_hist[c3_local * MAX_CONV_HIST + s] = conv_state[s * ch + c3];
        }
    }

    for t in 0..batch_u {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        if act0 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c0_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c0]
                };
                acc0 += xv * conv_weight[c0 * ksize + k];
            }
            acc0 = acc0 / (1.0f32 + f32::exp(-acc0));
        }
        if act1 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c1_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c1]
                };
                acc1 += xv * conv_weight[c1 * ksize + k];
            }
            acc1 = acc1 / (1.0f32 + f32::exp(-acc1));
        }
        if act2 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c2_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c2]
                };
                acc2 += xv * conv_weight[c2 * ksize + k];
            }
            acc2 = acc2 / (1.0f32 + f32::exp(-acc2));
        }
        if act3 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c3_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c3]
                };
                acc3 += xv * conv_weight[c3 * ksize + k];
            }
            acc3 = acc3 / (1.0f32 + f32::exp(-acc3));
        }

        if is_q {
            let ss = plane_sum(fma(
                acc0,
                acc0,
                fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
            ));
            let inv = 1.0f32 / f32::sqrt(ss + eps);
            let out_base = ((roff + t) * nkh + head_local) * dk;
            if act0 {
                q_out[out_base + c0_local] = acc0 * inv;
            }
            if act1 {
                q_out[out_base + c1_local] = acc1 * inv;
            }
            if act2 {
                q_out[out_base + c2_local] = acc2 * inv;
            }
            if act3 {
                q_out[out_base + c3_local] = acc3 * inv;
            }
        } else if is_k {
            let ss = plane_sum(fma(
                acc0,
                acc0,
                fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
            ));
            let inv = 1.0f32 / f32::sqrt(ss + eps);
            let out_base = ((roff + t) * nkh + head_local) * dk;
            if act0 {
                k_out[out_base + c0_local] = acc0 * inv;
            }
            if act1 {
                k_out[out_base + c1_local] = acc1 * inv;
            }
            if act2 {
                k_out[out_base + c2_local] = acc2 * inv;
            }
            if act3 {
                k_out[out_base + c3_local] = acc3 * inv;
            }
        } else {
            let out_base = ((roff + t) * nvh + head_local) * dv;
            if act0 {
                v_out[out_base + c0_local] = acc0;
            }
            if act1 {
                v_out[out_base + c1_local] = acc1;
            }
            if act2 {
                v_out[out_base + c2_local] = acc2;
            }
            if act3 {
                v_out[out_base + c3_local] = acc3;
            }
        }
    }

    if act0 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c0_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c0]
            };
            conv_state[s * ch + c0] = val;
        }
    }
    if act1 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c1_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c1]
            };
            conv_state[s * ch + c1] = val;
        }
    }
    if act2 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c2_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c2]
            };
            conv_state[s * ch + c2] = val;
        }
    }
    if act3 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c3_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c3]
            };
            conv_state[s * ch + c3] = val;
        }
    }
}
/// Token-chunked parallel Conv1D + SiLU + Q/K/V split + head L2-normalization (`batch > 16`).
/// Grid: `(2 * n_k_heads + n_v_heads, batch.div_ceil(32), 1)`, reads initial `conv_state` without mutating it.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn deltanet_conv1d_split_l2norm_parallel_kernel(
    x: &[f32],
    conv_state: &[f32],
    conv_weight: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    batch: u32,
    x_stride: u32,
    conv_ch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    kernel_size: u32,
    eps: f32,
) {
    let h_idx = CUBE_POS_X as usize;
    let t_start = (CUBE_POS_Y as usize) * 32usize;
    let t_end_raw = t_start + 32usize;
    let batch_u = batch as usize;
    let t_end = select(t_end_raw < batch_u, t_end_raw, batch_u);

    let lane = UNIT_POS_X as usize;
    let pdim = PLANE_DIM as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let ch = conv_ch as usize;
    let xs = x_stride as usize;
    let ksize = kernel_size as usize;
    let hist = ksize - 1usize;

    let is_q = h_idx < nkh;
    let is_k = !is_q && (h_idx < 2usize * nkh);
    let head_dim = if is_q || is_k { dk } else { dv };
    let head_local = if is_q {
        h_idx
    } else if is_k {
        h_idx - nkh
    } else {
        h_idx - 2usize * nkh
    };
    let ch_base = if is_q {
        head_local * dk
    } else if is_k {
        nkh * dk + head_local * dk
    } else {
        2usize * nkh * dk + head_local * dv
    };

    let c0_local = lane;
    let c1_local = lane + pdim;
    let c2_local = lane + 2usize * pdim;
    let c3_local = lane + 3usize * pdim;
    let c0 = ch_base + c0_local;
    let c1 = ch_base + c1_local;
    let c2 = ch_base + c2_local;
    let c3 = ch_base + c3_local;
    let act0 = c0_local < head_dim;
    let act1 = c1_local < head_dim;
    let act2 = c2_local < head_dim;
    let act3 = c3_local < head_dim;

    if ksize == 4usize {
        let mut w0_0 = 0.0f32;
        let mut w0_1 = 0.0f32;
        let mut w0_2 = 0.0f32;
        let mut w0_3 = 0.0f32;
        let mut h0_0 = 0.0f32;
        let mut h0_1 = 0.0f32;
        let mut h0_2 = 0.0f32;
        if act0 {
            w0_0 = conv_weight[c0 * 4usize];
            w0_1 = conv_weight[c0 * 4usize + 1usize];
            w0_2 = conv_weight[c0 * 4usize + 2usize];
            w0_3 = conv_weight[c0 * 4usize + 3usize];
            h0_0 = if t_start < 3usize {
                conv_state[t_start * ch + c0]
            } else {
                x[(t_start - 3usize) * xs + c0]
            };
            h0_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c0]
            } else {
                x[(t_start - 2usize) * xs + c0]
            };
            h0_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c0]
            } else {
                x[(t_start - 1usize) * xs + c0]
            };
        }

        let mut w1_0 = 0.0f32;
        let mut w1_1 = 0.0f32;
        let mut w1_2 = 0.0f32;
        let mut w1_3 = 0.0f32;
        let mut h1_0 = 0.0f32;
        let mut h1_1 = 0.0f32;
        let mut h1_2 = 0.0f32;
        if act1 {
            w1_0 = conv_weight[c1 * 4usize];
            w1_1 = conv_weight[c1 * 4usize + 1usize];
            w1_2 = conv_weight[c1 * 4usize + 2usize];
            w1_3 = conv_weight[c1 * 4usize + 3usize];
            h1_0 = if t_start < 3usize {
                conv_state[t_start * ch + c1]
            } else {
                x[(t_start - 3usize) * xs + c1]
            };
            h1_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c1]
            } else {
                x[(t_start - 2usize) * xs + c1]
            };
            h1_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c1]
            } else {
                x[(t_start - 1usize) * xs + c1]
            };
        }

        let mut w2_0 = 0.0f32;
        let mut w2_1 = 0.0f32;
        let mut w2_2 = 0.0f32;
        let mut w2_3 = 0.0f32;
        let mut h2_0 = 0.0f32;
        let mut h2_1 = 0.0f32;
        let mut h2_2 = 0.0f32;
        if act2 {
            w2_0 = conv_weight[c2 * 4usize];
            w2_1 = conv_weight[c2 * 4usize + 1usize];
            w2_2 = conv_weight[c2 * 4usize + 2usize];
            w2_3 = conv_weight[c2 * 4usize + 3usize];
            h2_0 = if t_start < 3usize {
                conv_state[t_start * ch + c2]
            } else {
                x[(t_start - 3usize) * xs + c2]
            };
            h2_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c2]
            } else {
                x[(t_start - 2usize) * xs + c2]
            };
            h2_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c2]
            } else {
                x[(t_start - 1usize) * xs + c2]
            };
        }

        let mut w3_0 = 0.0f32;
        let mut w3_1 = 0.0f32;
        let mut w3_2 = 0.0f32;
        let mut w3_3 = 0.0f32;
        let mut h3_0 = 0.0f32;
        let mut h3_1 = 0.0f32;
        let mut h3_2 = 0.0f32;
        if act3 {
            w3_0 = conv_weight[c3 * 4usize];
            w3_1 = conv_weight[c3 * 4usize + 1usize];
            w3_2 = conv_weight[c3 * 4usize + 2usize];
            w3_3 = conv_weight[c3 * 4usize + 3usize];
            h3_0 = if t_start < 3usize {
                conv_state[t_start * ch + c3]
            } else {
                x[(t_start - 3usize) * xs + c3]
            };
            h3_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c3]
            } else {
                x[(t_start - 2usize) * xs + c3]
            };
            h3_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c3]
            } else {
                x[(t_start - 1usize) * xs + c3]
            };
        }

        for t in t_start..t_end {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            if act0 {
                let x0_new = x[t * xs + c0];
                let raw0 = fma(h0_0, w0_0, fma(h0_1, w0_1, fma(h0_2, w0_2, x0_new * w0_3)));
                acc0 = raw0 / (1.0f32 + f32::exp(-raw0));
                h0_0 = h0_1;
                h0_1 = h0_2;
                h0_2 = x0_new;
            }
            if act1 {
                let x1_new = x[t * xs + c1];
                let raw1 = fma(h1_0, w1_0, fma(h1_1, w1_1, fma(h1_2, w1_2, x1_new * w1_3)));
                acc1 = raw1 / (1.0f32 + f32::exp(-raw1));
                h1_0 = h1_1;
                h1_1 = h1_2;
                h1_2 = x1_new;
            }
            if act2 {
                let x2_new = x[t * xs + c2];
                let raw2 = fma(h2_0, w2_0, fma(h2_1, w2_1, fma(h2_2, w2_2, x2_new * w2_3)));
                acc2 = raw2 / (1.0f32 + f32::exp(-raw2));
                h2_0 = h2_1;
                h2_1 = h2_2;
                h2_2 = x2_new;
            }
            if act3 {
                let x3_new = x[t * xs + c3];
                let raw3 = fma(h3_0, w3_0, fma(h3_1, w3_1, fma(h3_2, w3_2, x3_new * w3_3)));
                acc3 = raw3 / (1.0f32 + f32::exp(-raw3));
                h3_0 = h3_1;
                h3_1 = h3_2;
                h3_2 = x3_new;
            }

            if is_q {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    q_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    q_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    q_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    q_out[out_base + c3_local] = acc3 * inv;
                }
            } else if is_k {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    k_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    k_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    k_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    k_out[out_base + c3_local] = acc3 * inv;
                }
            } else {
                let out_base = (t * nvh + head_local) * dv;
                if act0 {
                    v_out[out_base + c0_local] = acc0;
                }
                if act1 {
                    v_out[out_base + c1_local] = acc1;
                }
                if act2 {
                    v_out[out_base + c2_local] = acc2;
                }
                if act3 {
                    v_out[out_base + c3_local] = acc3;
                }
            }
        }
    } else {
        for t in t_start..t_end {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            if act0 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c0]
                    } else {
                        x[(src_pos - hist) * xs + c0]
                    };
                    acc0 += xv * conv_weight[c0 * ksize + k];
                }
                acc0 = acc0 / (1.0f32 + f32::exp(-acc0));
            }
            if act1 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c1]
                    } else {
                        x[(src_pos - hist) * xs + c1]
                    };
                    acc1 += xv * conv_weight[c1 * ksize + k];
                }
                acc1 = acc1 / (1.0f32 + f32::exp(-acc1));
            }
            if act2 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c2]
                    } else {
                        x[(src_pos - hist) * xs + c2]
                    };
                    acc2 += xv * conv_weight[c2 * ksize + k];
                }
                acc2 = acc2 / (1.0f32 + f32::exp(-acc2));
            }
            if act3 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c3]
                    } else {
                        x[(src_pos - hist) * xs + c3]
                    };
                    acc3 += xv * conv_weight[c3 * ksize + k];
                }
                acc3 = acc3 / (1.0f32 + f32::exp(-acc3));
            }

            if is_q {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    q_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    q_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    q_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    q_out[out_base + c3_local] = acc3 * inv;
                }
            } else if is_k {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    k_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    k_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    k_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    k_out[out_base + c3_local] = acc3 * inv;
                }
            } else {
                let out_base = (t * nvh + head_local) * dv;
                if act0 {
                    v_out[out_base + c0_local] = acc0;
                }
                if act1 {
                    v_out[out_base + c1_local] = acc1;
                }
                if act2 {
                    v_out[out_base + c2_local] = acc2;
                }
                if act3 {
                    v_out[out_base + c3_local] = acc3;
                }
            }
        }
    }
}
/// Persist trailing `hist = kernel_size - 1` tokens into `conv_state` after parallel Conv1D (`batch > hist`).
#[cube(launch_unchecked)]
pub(crate) fn deltanet_conv1d_update_state_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    batch: u32,
    x_stride: u32,
    conv_ch: u32,
    hist: u32,
) {
    let c = ABSOLUTE_POS as usize;
    let ch = conv_ch as usize;
    if c < ch {
        let batch_u = batch as usize;
        let xs = x_stride as usize;
        let h_u = hist as usize;
        for s in 0..h_u {
            let src_t = s + batch_u - h_u;
            conv_state[s * ch + c] = x[src_t * xs + c];
        }
    }
}
/// Softplus + negative log-decay computation for Gated DeltaNet `g` and sigmoid `beta`:
/// `beta_out[i] = sigmoid(beta_raw[i])`
/// `g_out[i] = softplus(alpha[i] + dt_bias[i % n_v_heads]) * ssm_a[i % n_v_heads]`
#[cube(launch_unchecked)]
pub(crate) fn deltanet_gates_kernel(
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta_out: &mut [f32],
    g_out: &mut [f32],
    total: u32,
    n_v_heads: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let b = beta_raw[idx];
        beta_out[idx] = 1.0f32 / (1.0f32 + f32::exp(-b));

        let vh = idx % (n_v_heads as usize);
        let a_in = alpha[idx] + dt_bias[vh];
        // Numerically stable softplus: max(x, 0) + ln(1 + exp(-|x|))
        let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
        g_out[idx] = sp * ssm_a[vh];
    }
}
/// Fused DeltaNet gate precompute from interleaved `[beta_raw, alpha_raw]` (`[batch, 2 * n_v_heads]`):
/// writes `beta_out = sigmoid(beta_raw)` and `g_exp_out = exp(softplus(alpha_raw + dt_bias) * ssm_a)`.
#[cube(launch_unchecked)]
pub(crate) fn deltanet_ba_exp_gates_kernel(
    beta_alpha: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta_out: &mut [f32],
    g_exp_out: &mut [f32],
    total: u32,
    n_v_heads: u32,
    ba_offset: u32,
    ba_stride: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let nvh = n_v_heads as usize;
    if idx < (total as usize) {
        let t = idx / nvh;
        let vh = idx % nvh;
        let base = t * (ba_stride as usize) + (ba_offset as usize);
        let b_raw = beta_alpha[base + vh];
        beta_out[idx] = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
        let a_in = beta_alpha[base + nvh + vh] + dt_bias[vh];
        let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
        g_exp_out[idx] = f32::exp(sp * ssm_a[vh]);
    }
}
