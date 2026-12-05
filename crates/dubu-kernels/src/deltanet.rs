use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_CHANNELS_PER_CUBE: usize = 128;
const MAX_CONV_HIST: usize = 16;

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
fn ssm_conv1d_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    out: &mut [f32],
    batch: u32,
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
                    x[(src_pos - hist) * xs + c]
                };
                acc += xv * conv_weight[c * ksize + k];
            }
            if apply_silu {
                acc = acc / (1.0f32 + f32::exp(-acc));
            }
            out[t * ch + c] = acc;
        }

        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_state[tid * MAX_CONV_HIST + next_pos]
            } else {
                x[(next_pos - hist) * xs + c]
            };
            conv_state[s * ch + c] = val;
        }
    }
}

/// Gated DeltaNet recurrence across `batch` steps on GPU:
/// Generic fallback for arbitrary `(d_k, d_v)`. Internal `ssm_state` layout is `[n_v_heads, d_v, d_k]`
/// (`state_base + j * dk + i`, contiguous along `d_k`) so Wave64 lanes access coalesced memory.
#[cube(launch_unchecked)]
fn gated_delta_rule_step_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let j = UNIT_POS_X as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let kh = vh % nkh;
    let nvh = n_v_heads as usize;
    let batch_u = batch as usize;
    let state_base = vh * dk * dv;

    for t in 0..batch_u {
        let q_row = (t * nkh + kh) * dk;
        let k_row = (t * nkh + kh) * dk;
        let v_row = (t * nvh + vh) * dv;
        let g_val = f32::exp(g[t * nvh + vh]);
        let b_val = beta[t * nvh + vh];

        if j < dv {
            let row_s = state_base + j * dk;
            let mut pred = 0.0f32;
            for i in 0..dk {
                let s_ij = ssm_state[row_s + i] * g_val;
                pred += s_ij * k[k_row + i];
                ssm_state[row_s + i] = s_ij;
            }
            let delta = b_val * (v[v_row + j] - pred);

            let mut y = 0.0f32;
            for i in 0..dk {
                let updated = ssm_state[row_s + i] + k[k_row + i] * delta;
                ssm_state[row_s + i] = updated;
                y += updated * (q[q_row + i] * q_scale);
            }
            out[v_row + j] = y;
        }
        sync_cube();
    }
}

/// Register-resident Wave64 Gated DeltaNet recurrence for `d_k == 128` (`d_v % 8 == 0`).
/// Grid: `(n_v_heads * (d_v / 8), 1, 1)`, CubeDim: `(64, 4, 1)` -> 4 Wave64 waves/WG,
/// 2 output columns `j0, j1` per wave, 2 key floats `(lane, lane + 64)` per thread held
/// in registers across the entire `batch` loop with zero `sync_cube()` barriers and hardware
/// `plane_sum` reductions.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_128_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    #[comptime] fused_gates: bool,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 8usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 8usize + wave * 2usize;
    let j1 = j0 + 1usize;
    let batch_u = batch as usize;

    let state_base = vh * 128usize * dv;
    let p0 = state_base + j0 * 128usize;
    let p1 = state_base + j1 * 128usize;
    let mut s0_a = ssm_state[p0 + lane];
    let mut s1_a = ssm_state[p0 + lane + 64usize];
    let mut s0_b = ssm_state[p1 + lane];
    let mut s1_b = ssm_state[p1 + lane + 64usize];

    let ba_stride = 2usize * nvh;
    for t in 0..batch_u {
        let q_row = (t * nkh + kh) * 128usize;
        let k_row = (t * nkh + kh) * 128usize;
        let v_row = (t * nvh + vh) * dv;

        let b_val = if fused_gates {
            let b_raw = beta_in[t * ba_stride + vh];
            1.0f32 / (1.0f32 + f32::exp(-b_raw))
        } else {
            beta_in[t * nvh + vh]
        };
        let g_val = if fused_gates {
            let a_raw = beta_in[t * ba_stride + nvh + vh];
            let a_in = a_raw + g_or_dt[vh];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            f32::exp(sp * ssm_a[vh])
        } else {
            f32::exp(g_or_dt[t * nvh + vh])
        };

        let k0 = k[k_row + lane];
        let k1 = k[k_row + lane + 64usize];
        let q0 = q[q_row + lane] * q_scale;
        let q1 = q[q_row + lane + 64usize] * q_scale;

        s0_a *= g_val;
        s1_a *= g_val;
        s0_b *= g_val;
        s1_b *= g_val;

        let pred_a = plane_sum(fma(s0_a, k0, s1_a * k1));
        let pred_b = plane_sum(fma(s0_b, k0, s1_b * k1));
        let delta_a = b_val * (v[v_row + j0] - pred_a);
        let delta_b = b_val * (v[v_row + j1] - pred_b);

        s0_a = fma(k0, delta_a, s0_a);
        s1_a = fma(k1, delta_a, s1_a);
        s0_b = fma(k0, delta_b, s0_b);
        s1_b = fma(k1, delta_b, s1_b);

        let y_a = plane_sum(fma(s0_a, q0, s1_a * q1));
        let y_b = plane_sum(fma(s0_b, q0, s1_b * q1));
        if lane == 0usize {
            out[v_row + j0] = y_a;
            out[v_row + j1] = y_b;
        }
    }

    ssm_state[p0 + lane] = s0_a;
    ssm_state[p0 + lane + 64usize] = s1_a;
    ssm_state[p1 + lane] = s0_b;
    ssm_state[p1 + lane + 64usize] = s1_b;
}

/// Higher-ILP Wave64 Gated DeltaNet recurrence for prefill (`d_k == 128`, `d_v % 16 == 0`) using precomputed `exp(g)`.
/// 4 output columns (`j0..j3`) per wave (`16` columns per WG) halve `q/k` loads and eliminate `exp/ln` inside the loop.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_128_4col_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g_exp: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 16usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 16usize + wave * 4usize;
    let j1 = j0 + 1usize;
    let j2 = j0 + 2usize;
    let j3 = j0 + 3usize;
    let batch_u = batch as usize;

    let state_base = vh * 128usize * dv;
    let p0 = state_base + j0 * 128usize;
    let p1 = state_base + j1 * 128usize;
    let p2 = state_base + j2 * 128usize;
    let p3 = state_base + j3 * 128usize;
    let mut s0_a = ssm_state[p0 + lane];
    let mut s1_a = ssm_state[p0 + lane + 64usize];
    let mut s0_b = ssm_state[p1 + lane];
    let mut s1_b = ssm_state[p1 + lane + 64usize];
    let mut s0_c = ssm_state[p2 + lane];
    let mut s1_c = ssm_state[p2 + lane + 64usize];
    let mut s0_d = ssm_state[p3 + lane];
    let mut s1_d = ssm_state[p3 + lane + 64usize];

    for t in 0..batch_u {
        let qk_row = (t * nkh + kh) * 128usize;
        let v_row = (t * nvh + vh) * dv;
        let b_val = beta[t * nvh + vh];
        let g_val = g_exp[t * nvh + vh];

        let k0 = k[qk_row + lane];
        let k1 = k[qk_row + lane + 64usize];
        let q0 = q[qk_row + lane] * q_scale;
        let q1 = q[qk_row + lane + 64usize] * q_scale;

        s0_a *= g_val;
        s1_a *= g_val;
        s0_b *= g_val;
        s1_b *= g_val;
        s0_c *= g_val;
        s1_c *= g_val;
        s0_d *= g_val;
        s1_d *= g_val;

        let pred_a = plane_sum(fma(s0_a, k0, s1_a * k1));
        let pred_b = plane_sum(fma(s0_b, k0, s1_b * k1));
        let pred_c = plane_sum(fma(s0_c, k0, s1_c * k1));
        let pred_d = plane_sum(fma(s0_d, k0, s1_d * k1));

        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);
        let dc = b_val * (v[v_row + j2] - pred_c);
        let dd = b_val * (v[v_row + j3] - pred_d);

        s0_a = fma(k0, da, s0_a);
        s1_a = fma(k1, da, s1_a);
        s0_b = fma(k0, db, s0_b);
        s1_b = fma(k1, db, s1_b);
        s0_c = fma(k0, dc, s0_c);
        s1_c = fma(k1, dc, s1_c);
        s0_d = fma(k0, dd, s0_d);
        s1_d = fma(k1, dd, s1_d);

        let ya = plane_sum(fma(s0_a, q0, s1_a * q1));
        let yb = plane_sum(fma(s0_b, q0, s1_b * q1));
        let yc = plane_sum(fma(s0_c, q0, s1_c * q1));
        let yd = plane_sum(fma(s0_d, q0, s1_d * q1));
        if lane == 0usize {
            out[v_row + j0] = ya;
            out[v_row + j1] = yb;
            out[v_row + j2] = yc;
            out[v_row + j3] = yd;
        }
    }

    ssm_state[p0 + lane] = s0_a;
    ssm_state[p0 + lane + 64usize] = s1_a;
    ssm_state[p1 + lane] = s0_b;
    ssm_state[p1 + lane + 64usize] = s1_b;
    ssm_state[p2 + lane] = s0_c;
    ssm_state[p2 + lane + 64usize] = s1_c;
    ssm_state[p3 + lane] = s0_d;
    ssm_state[p3 + lane + 64usize] = s1_d;
}

#[cube]
fn shuffle_sum_8(val: f32) -> f32 {
    let mut x = val;
    x += plane_shuffle_xor(x, 4u32);
    x += plane_shuffle_xor(x, 2u32);
    x += plane_shuffle_xor(x, 1u32);
    x
}

#[cube]
fn dn_vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    fma(
        a.extract(0usize),
        b.extract(0usize),
        fma(
            a.extract(1usize),
            b.extract(1usize),
            fma(
                a.extract(2usize),
                b.extract(2usize),
                a.extract(3usize) * b.extract(3usize),
            ),
        ),
    )
}

/// Sub-wave8 (`8` lanes/column, `4` vec4/lane along `d_k=128`, `32` columns/WG) Gated DeltaNet recurrence.
/// Replaces full-Wave64 `plane_sum` (eliminating `ds_bpermute`) with 3-step `shuffle_sum_8` (`xor 4,2,1`)
/// and coalesced `vec4` reads/writes along contiguous 128-byte sub-wave lines.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_128_sub8_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta: &[f32],
    g_exp: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let tile_id = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let d_grp = tid % 8usize;

    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 32usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let col = (tile_id % n_tiles_v) * 32usize + tid / 8usize;
    let batch_u = batch as usize;

    let p_state = (vh * dv + col) * 32usize + d_grp;
    let mut s0 = ssm_state[p_state];
    let mut s1 = ssm_state[p_state + 8usize];
    let mut s2 = ssm_state[p_state + 16usize];
    let mut s3 = ssm_state[p_state + 24usize];

    for t in 0..batch_u {
        let qk_v4 = (t * nkh + kh) * 32usize + d_grp;
        let v_row = (t * nvh + vh) * dv;
        let b_val = beta[t * nvh + vh];
        let g_val = g_exp[t * nvh + vh];
        let gv = Vector::<f32, Const<4>>::new(g_val);

        let k0 = k[qk_v4];
        let k1 = k[qk_v4 + 8usize];
        let k2 = k[qk_v4 + 16usize];
        let k3 = k[qk_v4 + 24usize];

        let q0 = q[qk_v4];
        let q1 = q[qk_v4 + 8usize];
        let q2 = q[qk_v4 + 16usize];
        let q3 = q[qk_v4 + 24usize];

        s0 *= gv;
        s1 *= gv;
        s2 *= gv;
        s3 *= gv;

        let pred = shuffle_sum_8(
            dn_vec4_dot(s0, k0) + dn_vec4_dot(s1, k1) + dn_vec4_dot(s2, k2) + dn_vec4_dot(s3, k3),
        );
        let delta = b_val * (v[v_row + col] - pred);
        let dv4 = Vector::<f32, Const<4>>::new(delta);

        s0 = fma(k0, dv4, s0);
        s1 = fma(k1, dv4, s1);
        s2 = fma(k2, dv4, s2);
        s3 = fma(k3, dv4, s3);

        let y = shuffle_sum_8(
            dn_vec4_dot(s0, q0) + dn_vec4_dot(s1, q1) + dn_vec4_dot(s2, q2) + dn_vec4_dot(s3, q3),
        ) * q_scale;
        if d_grp == 0usize {
            out[v_row + col] = y;
        }
    }

    ssm_state[p_state] = s0;
    ssm_state[p_state + 8usize] = s1;
    ssm_state[p_state + 16usize] = s2;
    ssm_state[p_state + 24usize] = s3;
}

/// Fused DeltaNet Conv1D + SiLU + Q/K/V split + head L2-normalization.
/// Reads `[0..conv_ch]` from strided `qkv_gate [batch, x_stride]`, applies depthwise causal conv1d
/// (`hist = d_conv - 1`) with SiLU using and updating `conv_state [hist, conv_ch]`, then normalizes
/// each Q and K head (`x / sqrt(sum(x^2) + eps)`) in-wave before writing `q_out`, `k_out`, `v_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_conv1d_split_l2norm_kernel(
    x: &[f32],
    conv_state: &mut [f32],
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
                    sh_hist[c1_local * MAX_CONV_HIST + src_pos]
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
                    sh_hist[c2_local * MAX_CONV_HIST + src_pos]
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
                    sh_hist[c3_local * MAX_CONV_HIST + src_pos]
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

    if act0 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c0_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(next_pos - hist) * xs + c0]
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
                x[(next_pos - hist) * xs + c1]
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
                x[(next_pos - hist) * xs + c2]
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
                x[(next_pos - hist) * xs + c3]
            };
            conv_state[s * ch + c3] = val;
        }
    }
}

/// Token-chunked parallel Conv1D + SiLU + Q/K/V split + head L2-normalization (`batch > 16`).
/// Grid: `(2 * n_k_heads + n_v_heads, batch.div_ceil(32), 1)`, reads initial `conv_state` without mutating it.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_conv1d_split_l2norm_parallel_kernel(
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
fn deltanet_conv1d_update_state_kernel(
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
fn deltanet_gates_kernel(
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
fn deltanet_ba_exp_gates_kernel(
    beta_alpha: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta_out: &mut [f32],
    g_exp_out: &mut [f32],
    total: u32,
    n_v_heads: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let nvh = n_v_heads as usize;
    if idx < (total as usize) {
        let t = idx / nvh;
        let vh = idx % nvh;
        let base = t * 2usize * nvh;
        let b_raw = beta_alpha[base + vh];
        beta_out[idx] = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
        let a_in = beta_alpha[base + nvh + vh] + dt_bias[vh];
        let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
        g_exp_out[idx] = f32::exp(sp * ssm_a[vh]);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_strided(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    let hist = (kernel_size - 1) * dilation;
    assert!(
        hist <= MAX_CONV_HIST,
        "conv history (kernel_size-1)*dilation={hist} exceeds MAX_CONV_HIST={MAX_CONV_HIST}"
    );
    let cubes = (channels as u32).div_ceil(MAX_CHANNELS_PER_CUBE as u32);
    unsafe {
        ssm_conv1d_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(MAX_CHANNELS_PER_CUBE as u32),
            x.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            out.as_arg(),
            batch as u32,
            x_stride as u32,
            channels as u32,
            kernel_size as u32,
            dilation as u32,
            apply_silu,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        batch,
        channels,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    if d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64 {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(64, 4),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (d_v as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        gated_delta_rule_step_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}

/// Fast path fusing `[beta_raw, alpha_raw]` gate calculation into `gated_delta_rule_step`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    assert!(
        d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64,
        "gated_delta_rule_step_fused_gates requires dk=128, dv%8==0, plane_dim=64"
    );
    let tiles_v = d_v / 8;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    unsafe {
        gated_delta_rule_step_128_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm(
    dev: &UmaDevice,
    qkv_gate: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    let pdim = dev.profile.plane_dim as usize;
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    assert!(
        d_k <= 4 * pdim
            && d_v <= 4 * pdim
            && d_k <= MAX_CHANNELS_PER_CUBE
            && d_v <= MAX_CHANNELS_PER_CUBE
            && kernel_size >= 1
            && (kernel_size - 1) <= MAX_CONV_HIST,
        "deltanet_conv1d_split_l2norm shape unsupported: dk={d_k}, dv={d_v}, k={kernel_size}, plane_dim={pdim}"
    );
    let total_heads = (2 * n_k_heads + n_v_heads) as u32;
    let hist = kernel_size - 1;
    if batch > 16 && batch > hist {
        let t_chunks = batch.div_ceil(32) as u32;
        unsafe {
            deltanet_conv1d_split_l2norm_parallel_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_heads, t_chunks, 1),
                CubeDim::new_1d(pdim as u32),
                qkv_gate.as_arg(),
                conv_state.as_arg(),
                conv_weight.as_arg(),
                q_out.as_arg(),
                k_out.as_arg(),
                v_out.as_arg(),
                batch as u32,
                x_stride as u32,
                conv_ch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_k as u32,
                d_v as u32,
                kernel_size as u32,
                eps,
            );
        }
        dev.record_launch();
        if hist > 0 {
            let st_cubes = (conv_ch as u32).div_ceil(256);
            unsafe {
                deltanet_conv1d_update_state_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(st_cubes, 1, 1),
                    CubeDim::new_1d(256),
                    qkv_gate.as_arg(),
                    conv_state.as_arg(),
                    batch as u32,
                    x_stride as u32,
                    conv_ch as u32,
                    hist as u32,
                );
            }
            dev.record_launch();
        }
        return;
    }
    unsafe {
        deltanet_conv1d_split_l2norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_heads, 1, 1),
            CubeDim::new_1d(pdim as u32),
            qkv_gate.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            batch as u32,
            x_stride as u32,
            conv_ch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            kernel_size as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_gates(
    dev: &UmaDevice,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_out: &GpuBuffer,
    g_out: &GpuBuffer,
    batch: usize,
    n_v_heads: usize,
) {
    let total = batch * n_v_heads;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        deltanet_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_out.as_arg(),
            g_out.as_arg(),
            total as u32,
            n_v_heads as u32,
        );
    }
    dev.record_launch();
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from interleaved `beta_alpha` (`batch > 1`, `d_k == 128`, `d_v % 16 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    let can_sub8 = d_v.is_multiple_of(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
        && dev.profile.plane_dim >= 8;
    assert!(
        d_k == 128 && (can_sub8 || (d_v.is_multiple_of(16) && dev.profile.plane_dim == 64)),
        "gated_delta_rule_prefill_4col requires dk=128 and sub8 or plane_dim=64"
    );
    let total_gates = batch * n_v_heads;
    let gate_cubes = (total_gates as u32).div_ceil(256);
    unsafe {
        deltanet_ba_exp_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gate_cubes, 1, 1),
            CubeDim::new_1d(256),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            total_gates as u32,
            n_v_heads as u32,
        );
    }
    dev.record_launch();

    if can_sub8 {
        let tiles_v = d_v / 32;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_sub8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_tmp.as_arg(),
                g_exp_tmp.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        return;
    }

    let tiles_v = d_v / 16;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    unsafe {
        gated_delta_rule_step_128_4col_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}
