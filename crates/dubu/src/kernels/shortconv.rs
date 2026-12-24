use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};

const MAX_CHANNELS_PER_CUBE: usize = 128;
const MAX_CONV_HIST: usize = 16;

/// Causal ShortConv (Inkling 2): depthwise causal conv over `[state; x]` plus optional
/// per-head input-dependent dynamic taps (`dyn_taps: [batch, n_heads, kernel_size]`)
/// and residual scaling `out = (x + conv_out) * res_scale`.
#[cube(launch_unchecked)]
fn causal_shortconv_kernel(
    x: &[f32],
    state: &mut [f32],
    static_weight: &[f32],
    dyn_taps: &[f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    head_dim: u32,
    kernel_size: u32,
    res_scale: f32,
    #[comptime] has_dyn_taps: bool,
    #[comptime] add_residual: bool,
) {
    let tid = UNIT_POS_X as usize;
    let c = (CUBE_POS_X as usize) * MAX_CHANNELS_PER_CUBE + tid;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let ch = nh * hd;
    let ksize = kernel_size as usize;
    let hist = ksize - 1usize;
    let batch_u = batch as usize;

    let mut sh_state = Shared::<[f32]>::new_slice(MAX_CHANNELS_PER_CUBE * MAX_CONV_HIST);
    if c < ch {
        for s in 0..hist {
            sh_state[tid * MAX_CONV_HIST + s] = state[s * ch + c];
        }
    }

    if c < ch {
        let h = c / hd;
        for t in 0..batch_u {
            let mut acc = 0.0f32;
            for k in 0..ksize {
                // tap index k=0 multiplies oldest (hist back), k=ksize-1 multiplies current x[t]
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_state[tid * MAX_CONV_HIST + src_pos]
                } else {
                    x[(src_pos - hist) * ch + c]
                };
                let sw = static_weight[c * ksize + k];
                acc += xv * sw;

                if has_dyn_taps {
                    // In inkling2.cpp, lag 0 aligns with x[t] (src_pos = t + hist), lag = ksize-1 with oldest.
                    let lag = ksize - 1usize - k;
                    let dw = dyn_taps[(t * nh + h) * ksize + lag];
                    acc += xv * dw;
                }
            }
            let x_cur = x[t * ch + c];
            out[t * ch + c] = if add_residual {
                (x_cur + acc) * res_scale
            } else {
                acc * res_scale
            };
        }

        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_state[tid * MAX_CONV_HIST + next_pos]
            } else {
                x[(next_pos - hist) * ch + c]
            };
            state[s * ch + c] = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn causal_shortconv(
    dev: &Device,
    x: &GpuBuffer,
    state: &GpuBuffer,
    static_weight: &GpuBuffer,
    dyn_taps: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    kernel_size: usize,
    add_residual: bool,
    res_scale: f32,
) {
    let hist = kernel_size.saturating_sub(1);
    assert!(
        hist <= MAX_CONV_HIST,
        "ShortConv history {hist} exceeds MAX_CONV_HIST={MAX_CONV_HIST}"
    );
    let channels = n_heads * head_dim;
    let has_dyn = dyn_taps.is_some();
    let dyn_buf = dyn_taps.unwrap_or(x);
    let cubes = (channels as u32).div_ceil(MAX_CHANNELS_PER_CUBE as u32);
    unsafe {
        causal_shortconv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(MAX_CHANNELS_PER_CUBE as u32),
            x.as_arg(),
            state.as_arg(),
            static_weight.as_arg(),
            dyn_buf.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            head_dim as u32,
            kernel_size as u32,
            res_scale,
            has_dyn,
            add_residual,
        );
    }
    dev.record_launch();
}
