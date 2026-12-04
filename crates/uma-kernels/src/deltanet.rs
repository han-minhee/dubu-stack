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
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    #[comptime] apply_silu: bool,
) {
    let tid = UNIT_POS_X as usize;
    let c = (CUBE_POS_X as usize) * MAX_CHANNELS_PER_CUBE + tid;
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
                    x[(src_pos - hist) * ch + c]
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
                x[(next_pos - hist) * ch + c]
            };
            conv_state[s * ch + c] = val;
        }
    }
}

/// Gated DeltaNet recurrence across `batch` steps on GPU:
/// Per head `vh` (grid `n_v_heads`, threads `d_v <= 256`), each thread owns column `j`
/// across keys `i in 0..d_k` in `state [n_v_heads, d_k, d_v]`:
///   `decay = exp(g[t, vh])`
///   `S[:, j] *= decay`
///   `pred_j = sum_i S[i, j] * k[t, kh, i]`
///   `delta_j = beta[t, vh] * (v[t, vh, j] - pred_j)`
///   `S[:, j] += k[t, kh, i] * delta_j`
///   `out[t, vh, j] = sum_i S[i, j] * (q[t, kh, i] * q_scale)`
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
    let nvh = n_v_heads as usize;
    let kh = (vh * nkh) / nvh;
    let batch_u = batch as usize;
    let state_base = vh * dk * dv;

    for t in 0..batch_u {
        let q_row = (t * nkh + kh) * dk;
        let k_row = (t * nkh + kh) * dk;
        let v_row = (t * nvh + vh) * dv;
        let g_val = f32::exp(g[t * nvh + vh]);
        let b_val = beta[t * nvh + vh];

        if j < dv {
            // Pass 1: decay state + predict k^T S[:, j]
            let mut pred = 0.0f32;
            for i in 0..dk {
                let s_ij = ssm_state[state_base + i * dv + j] * g_val;
                pred += s_ij * k[k_row + i];
                ssm_state[state_base + i * dv + j] = s_ij;
            }
            let delta = b_val * (v[v_row + j] - pred);

            // Pass 2: rank-1 update + query readout
            let mut y = 0.0f32;
            for i in 0..dk {
                let updated = ssm_state[state_base + i * dv + j] + k[k_row + i] * delta;
                ssm_state[state_base + i * dv + j] = updated;
                y += updated * (q[q_row + i] * q_scale);
            }
            out[v_row + j] = y;
        }
        sync_cube();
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
            channels as u32,
            kernel_size as u32,
            dilation as u32,
            apply_silu,
        );
    }
    dev.record_launch();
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
