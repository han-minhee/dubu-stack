use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

mod dispatch_inject_silu;
mod dispatch_norm;
pub use dispatch_inject_silu::qwen4_hc_collapse_gated_q8_1;
pub use dispatch_inject_silu::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht;
pub use dispatch_inject_silu::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum;
pub use dispatch_inject_silu::qwen4_hc_inject_and_grouped_rms_norm_q8_1;
pub use dispatch_inject_silu::qwen4_hc_silu_scale_fwht_f32;
pub use dispatch_inject_silu::qwen4_hc_silu_scale_fwht_q8_1_blocksum;
pub use dispatch_inject_silu::qwen4_hc_silu_scale_q8_1;
pub use dispatch_norm::grouped_rms_norm_f32_fwht;
pub use dispatch_norm::grouped_rms_norm_f32_fwht_slim;
pub use dispatch_norm::grouped_rms_norm_fwht_q8_1_blocksum;
pub use dispatch_norm::grouped_rms_norm_q8_1;
pub use dispatch_norm::hc_expand_init;
pub use dispatch_norm::qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum;
pub use dispatch_norm::qwen4_hc_add2_and_grouped_rms_norm_q8_1;
pub use dispatch_norm::qwen4_hc_collapse;
pub use dispatch_norm::qwen4_hc_inject;
pub use dispatch_norm::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim;
pub use dispatch_norm::qwen4_ple_gated_norm_conv_in;

/// Fused Qwen4 PLE key/query RMSNorm + signed-sqrt dot gate * value + conv RMSNorm:
/// Replaces 3x `grouped_rms_norm_q8_1` + `signed_sqrt_dot_gate` (4 launches -> 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_ple_gated_norm_conv_in_kernel(
    ple_k: &[f32],
    streams: &[f32],
    ple_v: &[f32],
    norm_key: &[f32],
    norm_query: &[f32],
    norm_conv: &[f32],
    hc_gate_out: &mut [f32],
    ple_conv_out: &mut [f32],
    hc: u32,
    h: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let t = row / hc_u;
    let s = row % hc_u;
    let row_off = row * h_u;
    let w_off = s * h_u;
    let v_base = t * h_u;

    let mut local_k_ss = 0.0f32;
    let mut local_q_ss = 0.0f32;
    let mut local_dot_kq = 0.0f32;
    let use_reg_cache = cube_dim == 256usize && h_u <= 2048usize;
    let mut cached_v = Array::<f32>::new(8usize);

    if use_reg_cache {
        #[unroll]
        for it in 0..8usize {
            let c = it * 256usize + tid;
            if c < h_u {
                let kv = ple_k[row_off + c];
                let qv = streams[row_off + c];
                local_k_ss += kv * kv;
                local_q_ss += qv * qv;
                local_dot_kq += (kv * norm_key[w_off + c]) * (qv * norm_query[w_off + c]);
                cached_v[it] = ple_v[v_base + c];
            } else {
                cached_v[it] = 0.0f32;
            }
        }
    } else {
        let mut c = tid;
        while c < h_u {
            let kv = ple_k[row_off + c];
            let qv = streams[row_off + c];
            local_k_ss += kv * kv;
            local_q_ss += qv * qv;
            local_dot_kq += (kv * norm_key[w_off + c]) * (qv * norm_query[w_off + c]);
            c += cube_dim;
        }
    }

    let pk = plane_sum(local_k_ss);
    let pq = plane_sum(local_q_ss);
    let pdot = plane_sum(local_dot_kq);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_q = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_d = Shared::<[f32]>::new_slice(MAX_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        let p = PLANE_POS as usize;
        sh_k[p] = pk;
        sh_q[p] = pq;
        sh_d[p] = pdot;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut tot_k = 0.0f32;
    let mut tot_q = 0.0f32;
    let mut tot_d = 0.0f32;
    for p in 0..n_planes {
        tot_k += sh_k[p];
        tot_q += sh_q[p];
        tot_d += sh_d[p];
    }
    let inv_k = 1.0f32 / f32::sqrt(tot_k / f32::cast_from(h) + eps);
    let inv_q = 1.0f32 / f32::sqrt(tot_q / f32::cast_from(h) + eps);
    let dot = (tot_d * inv_k * inv_q) / f32::sqrt(f32::cast_from(h));
    let mag = f32::sqrt(f32::max(f32::abs(dot), 1.0e-6_f32));
    let signed_mag = select(dot < 0.0f32, -mag, mag);
    let gate = 1.0f32 / (1.0f32 + f32::exp(-signed_mag));

    let mut local_conv_ss = 0.0f32;
    if use_reg_cache {
        #[unroll]
        for it in 0..8usize {
            let c = it * 256usize + tid;
            if c < h_u {
                let gv = cached_v[it] * gate;
                hc_gate_out[row_off + c] = gv;
                local_conv_ss += gv * gv;
                cached_v[it] = gv;
            }
        }
    } else {
        let mut c = tid;
        while c < h_u {
            let gv = ple_v[v_base + c] * gate;
            hc_gate_out[row_off + c] = gv;
            local_conv_ss += gv * gv;
            c += cube_dim;
        }
    }

    let pconv = plane_sum(local_conv_ss);
    if UNIT_POS_PLANE == 0u32 {
        sh_k[PLANE_POS as usize] = pconv;
    }
    sync_cube();

    let mut tot_conv = 0.0f32;
    for p in 0..n_planes {
        tot_conv += sh_k[p];
    }
    let inv_conv = 1.0f32 / f32::sqrt(tot_conv / f32::cast_from(h) + eps);

    if use_reg_cache {
        #[unroll]
        for it in 0..8usize {
            let c = it * 256usize + tid;
            if c < h_u {
                ple_conv_out[row_off + c] = cached_v[it] * inv_conv * norm_conv[w_off + c];
            }
        }
    } else {
        let mut c = tid;
        while c < h_u {
            ple_conv_out[row_off + c] = hc_gate_out[row_off + c] * inv_conv * norm_conv[w_off + c];
            c += cube_dim;
        }
    }
}

/// Fused Qwen4 PLE two-buffer residual accumulate + grouped RMSNorm (+ optional Q8_1 quantization):
/// Replaces `add_inplace(streams, a)` + `add_inplace(streams, b)` + `grouped_rms_norm_q8_1(streams, w)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_add2_and_grouped_rms_norm_kernel(
    streams: &mut [f32],
    add_a: &[f32],
    add_b: &[f32],
    weight: &[f32],
    xn_out: &mut [f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    hc: u32,
    h: u32,
    eps: f32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] apply_fwht: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let s = row % hc_u;
    let row_off = row * h_u;
    let w_off = s * h_u;

    let mut local_ss = 0.0f32;
    let use_reg_cache = cube_dim == 256usize && h_u <= 2048usize;
    let mut cached = Array::<f32>::new(8usize);
    if use_reg_cache {
        #[unroll]
        for it in 0..8usize {
            let c = it * 256usize + tid;
            let v = if c < h_u {
                let updated = streams[row_off + c] + add_a[row_off + c] + add_b[row_off + c];
                streams[row_off + c] = updated;
                local_ss += updated * updated;
                updated
            } else {
                0.0f32
            };
            cached[it] = v;
        }
    } else {
        let mut c = tid;
        while c < h_u {
            let updated = streams[row_off + c] + add_a[row_off + c] + add_b[row_off + c];
            streams[row_off + c] = updated;
            local_ss += updated * updated;
            c += cube_dim;
        }
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(h) + eps);

    if write_f32 && !write_q8_1 {
        if use_reg_cache {
            #[unroll]
            for it in 0..8usize {
                let c2 = it * 256usize + tid;
                if c2 < h_u {
                    xn_out[row_off + c2] = cached[it] * inv_rms * weight[w_off + c2];
                }
            }
        } else {
            let mut c2 = tid;
            while c2 < h_u {
                xn_out[row_off + c2] = streams[row_off + c2] * inv_rms * weight[w_off + c2];
                c2 += cube_dim;
            }
        }
    }

    if write_q8_1 {
        let blocks_per_row = h_u / 32usize;
        let n_iters = blocks_per_row.div_ceil(8usize);
        let blk_group = tid / 32usize;
        let blk_lane = tid % 32usize;

        for it in 0..n_iters {
            let b = it * 8usize + blk_group;
            let active = b < blocks_per_row;
            let c_off = b * 32usize + blk_lane;
            let val = if active {
                let src_v = if use_reg_cache {
                    cached[it]
                } else {
                    streams[row_off + c_off]
                };
                let v = src_v * inv_rms * weight[w_off + c_off];
                if write_f32 {
                    xn_out[row_off + c_off] = v;
                }
                v
            } else {
                0.0f32
            };
            quantize_subblock32_maybe_fwht(
                val,
                active,
                tid,
                blk_lane,
                b,
                row,
                blocks_per_row,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                &mut sh_amax,
                apply_fwht,
            );
        }
    }
}

/// Fused Qwen 4 HC inject + next block's grouped RMSNorm (+ optional Q8_1 quantization):
/// 1. `streams[t, s, c] += block_out[t, c] * 2.0 * sigmoid(inject_logits[t, s])`
/// 2. `xn_out[t, s, c] = rms_norm(streams[t, s, :], weight[s, :], eps)`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_inject_and_grouped_rms_norm_kernel(
    streams: &mut [f32],
    block_out: &[f32],
    inject_logits: &[f32],
    weight: &[f32],
    xn_out: &mut [f32],
    xn_fwht_out: &mut [f32],
    inv_rms_out: &mut [f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    hc: u32,
    h: u32,
    eps: f32,
    #[comptime] write_f32: bool,
    #[comptime] write_f32_fwht: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] apply_fwht: bool,
    #[comptime] write_inv_rms: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let t = row / hc_u;
    let s = row % hc_u;
    let row_off = row * h_u;
    let w_off = s * h_u;
    let inj_w = 2.0f32 / (1.0f32 + f32::exp(-inject_logits[row]));

    let mut local_ss = 0.0f32;
    let use_reg_cache = cube_dim == 256usize && h_u <= 2048usize;
    let mut cached = Array::<f32>::new(8usize);
    if use_reg_cache {
        #[unroll]
        for it in 0..8usize {
            let c = it * 256usize + tid;
            let v = if c < h_u {
                let updated = streams[row_off + c] + block_out[t * h_u + c] * inj_w;
                streams[row_off + c] = updated;
                local_ss += updated * updated;
                updated
            } else {
                0.0f32
            };
            cached[it] = v;
        }
    } else {
        let mut c = tid;
        while c < h_u {
            let updated = streams[row_off + c] + block_out[t * h_u + c] * inj_w;
            streams[row_off + c] = updated;
            local_ss += updated * updated;
            c += cube_dim;
        }
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(h) + eps);
    if comptime!(write_inv_rms) {
        inv_rms_out[row] = inv_rms;
    }

    if (write_f32 || write_f32_fwht) && !write_q8_1 {
        if write_f32_fwht {
            let blocks_per_row = h_u / 32usize;
            let n_iters = blocks_per_row.div_ceil(8usize);
            let blk_group = tid / 32usize;
            let blk_lane = tid % 32usize;
            let blk_lane_u32 = blk_lane as u32;
            for it in 0..n_iters {
                let b = it * 8usize + blk_group;
                if b < blocks_per_row {
                    let c2 = b * 32usize + blk_lane;
                    let src_v = if use_reg_cache {
                        cached[it]
                    } else {
                        streams[row_off + c2]
                    };
                    let v = src_v * inv_rms * weight[w_off + c2];
                    if write_f32 {
                        xn_out[row_off + c2] = v;
                    }
                    let rv = crate::kernels::quant::shuffle_fwht32_lane(v, blk_lane_u32);
                    xn_fwht_out[row_off + c2] = rv;
                }
            }
        } else if use_reg_cache {
            #[unroll]
            for it in 0..8usize {
                let c2 = it * 256usize + tid;
                if c2 < h_u {
                    xn_out[row_off + c2] = cached[it] * inv_rms * weight[w_off + c2];
                }
            }
        } else {
            let mut c2 = tid;
            while c2 < h_u {
                xn_out[row_off + c2] = streams[row_off + c2] * inv_rms * weight[w_off + c2];
                c2 += cube_dim;
            }
        }
    }

    if write_q8_1 {
        let blocks_per_row = h_u / 32usize;
        let n_iters = blocks_per_row.div_ceil(8usize);
        let blk_group = tid / 32usize;
        let blk_lane = tid % 32usize;

        for it in 0..n_iters {
            let b = it * 8usize + blk_group;
            let active = b < blocks_per_row;
            let c_off = b * 32usize + blk_lane;
            let val = if active {
                let src_v = if use_reg_cache {
                    cached[it]
                } else {
                    streams[row_off + c_off]
                };
                let v = src_v * inv_rms * weight[w_off + c_off];
                if write_f32 {
                    xn_out[row_off + c_off] = v;
                }
                v
            } else {
                0.0f32
            };
            quantize_subblock32_maybe_fwht(
                val,
                active,
                tid,
                blk_lane,
                b,
                row,
                blocks_per_row,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                &mut sh_amax,
                apply_fwht,
            );
        }
    }
}

/// Fused scale `(1/hc)` + split `lo_inject [batch, hc_lr + inj_dim]` ->
/// `lo_out = silu(scaled[..hc_lr])` (+ optional `Q8_1`), `inj_out = scaled[hc_lr..]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_silu_scale_q8_1_kernel(
    lo_inject: &[f32],
    lo_out: &mut [f32],
    inj_out: &mut [f32],
    lo_q8_qs: &mut [u32],
    lo_q8_scales: &mut [f32],
    lo_q8_sums: &mut [u32],
    hc_lr: u32,
    inj_dim: u32,
    inv_hc: f32,
    #[comptime] write_f32: bool,
    #[comptime] write_f32_fwht: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] apply_fwht: bool,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lr = hc_lr as usize;
    let inj = inj_dim as usize;
    let in_stride = lr + inj;
    let in_base = t * in_stride;

    if tid < inj {
        inj_out[t * inj + tid] = lo_inject[in_base + lr + tid] * inv_hc;
    }

    if write_f32_fwht && !write_q8_1 {
        let blocks_per_row = lr / 32usize;
        let n_iters = blocks_per_row.div_ceil(8usize);
        let blk_group = tid / 32usize;
        let blk_lane = tid % 32usize;
        let blk_lane_u32 = blk_lane as u32;
        for it in 0..n_iters {
            let b = it * 8usize + blk_group;
            if b < blocks_per_row {
                let c_off = b * 32usize + blk_lane;
                let raw = lo_inject[in_base + c_off] * inv_hc;
                let s = raw / (1.0f32 + f32::exp(-raw));
                let rv = crate::kernels::quant::shuffle_fwht32_lane(s, blk_lane_u32);
                lo_out[t * lr + c_off] = rv;
            }
        }
    } else if write_f32 && !write_q8_1 {
        let mut c = tid;
        while c < lr {
            let v = lo_inject[in_base + c] * inv_hc;
            lo_out[t * lr + c] = v / (1.0f32 + f32::exp(-v));
            c += CUBE_DIM_X as usize;
        }
    }

    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    if write_q8_1 {
        let blocks_per_row = lr / 32usize;
        let n_iters = blocks_per_row.div_ceil(8usize);
        let blk_group = tid / 32usize;
        let blk_lane = tid % 32usize;

        for it in 0..n_iters {
            let b = it * 8usize + blk_group;
            let active = b < blocks_per_row;
            let c_off = b * 32usize + blk_lane;
            let val = if active {
                let raw = lo_inject[in_base + c_off] * inv_hc;
                let s = raw / (1.0f32 + f32::exp(-raw));
                if write_f32 {
                    lo_out[t * lr + c_off] = s;
                }
                s
            } else {
                0.0f32
            };
            quantize_subblock32_maybe_fwht(
                val,
                active,
                tid,
                blk_lane,
                b,
                t,
                blocks_per_row,
                lo_q8_qs,
                lo_q8_scales,
                lo_q8_sums,
                &mut sh_amax,
                apply_fwht,
            );
        }
    }
}

/// Qwen 4 HC collapse on normalized `xn`:
/// `out[t, d] = (1/hc) * sum_s xn[t, s, d] * sigmoid(gate[...])`,
/// supporting both full-channel gates `[batch, hc, h]` and scalar stream gates `[batch, hc]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_collapse_gated_kernel(
    xn: &[f32],
    gate: &[f32],
    out: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
    #[comptime] full_channel_gate: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            let gl = if full_channel_gate {
                gate[(t * hc_u + s) * h_u + d]
            } else {
                gate[t * hc_u + s]
            };
            let sig = 1.0f32 / (1.0f32 + f32::exp(-gl));
            acc += xn[(t * hc_u + s) * h_u + d] * sig;
        }
        out[idx] = acc / f32::cast_from(hc);
    }
}

/// Qwen 4 HC collapse on `xn` + optional `Q8_1` output quantization (`CubeDim::new_1d(256)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_collapse_gated_q8_1_kernel(
    xn: &[f32],
    gate: &[f32],
    out: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    hc: u32,
    hidden: u32,
    #[comptime] full_channel_gate: bool,
    #[comptime] write_f32: bool,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);

    let blocks_per_row = h_u / 32usize;
    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let d = b * 32usize + blk_lane;
        let val = if active {
            let mut acc = 0.0f32;
            for s in 0..hc_u {
                let gl = if full_channel_gate {
                    gate[(t * hc_u + s) * h_u + d]
                } else {
                    gate[t * hc_u + s]
                };
                let sig = 1.0f32 / (1.0f32 + f32::exp(-gl));
                acc += xn[(t * hc_u + s) * h_u + d] * sig;
            }
            let v = acc * inv_hc;
            if write_f32 {
                out[t * h_u + d] = v;
            }
            v
        } else {
            0.0f32
        };
        quantize_subblock32_q8_1_sh(
            val,
            active,
            tid,
            blk_lane,
            b,
            t,
            blocks_per_row,
            out_q8_qs,
            out_q8_scales,
            &mut sh_amax,
        );
    }
}

/// Qwen 4 HC collapse:
/// `out[t, d] = (1/hc) * sum_s streams[t, s, d] * sigmoid(gate_logits[t, s])`.
#[cube(launch_unchecked)]
pub(super) fn qwen4_hc_collapse_kernel(
    streams: &[f32],
    gate_logits: &[f32],
    out: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_logits[t * hc_u + s]));
            acc += streams[(t * hc_u + s) * h_u + d] * sig;
        }
        out[idx] = acc / f32::cast_from(hc);
    }
}

/// Qwen 4 HC inject:
/// `streams[t, s, d] += block_out[t, d] * (2.0 * sigmoid(inject_logits[t, s]))`.
#[cube(launch_unchecked)]
pub(super) fn qwen4_hc_inject_kernel(
    streams: &mut [f32],
    block_out: &[f32],
    inject_logits: &[f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let total = (batch as usize) * hc_u * h_u;
    if idx < total {
        let d = idx % h_u;
        let ts = idx / h_u;
        let t = ts / hc_u;
        let s = ts % hc_u;
        let w = 2.0f32 / (1.0f32 + f32::exp(-inject_logits[t * hc_u + s]));
        streams[idx] = streams[idx] + block_out[t * h_u + d] * w;
    }
}
