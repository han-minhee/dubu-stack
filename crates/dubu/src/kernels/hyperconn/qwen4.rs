use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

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

pub fn hc_expand_init(
    dev: &Device,
    embd: &GpuBuffer,
    streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        hc_expand_init_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            embd.as_arg(),
            streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

pub fn qwen4_hc_collapse(
    dev: &Device,
    streams: &GpuBuffer,
    gate_logits: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_collapse_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            gate_logits.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

pub fn qwen4_hc_inject(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_inject_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        weight,
        xn_out,
        x_q8_qs,
        x_q8_scales,
        None,
        batch,
        hc,
        h,
        eps,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32,
        "grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        weight,
        xn_out,
        Some(x_q8_qs),
        Some(x_q8_scales),
        Some(x_q8_sums),
        batch,
        hc,
        h,
        eps,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_f32_fwht(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    xn_fwht_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "grouped_rms_norm_f32_fwht requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let xn = xn_out.unwrap_or(xn_fwht_out);
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            true,
            false,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) {
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let write_q8_1 = x_q8_qs.is_some() && x_q8_scales.is_some();
    let xn = xn_out.unwrap_or(streams);
    let qs = x_q8_qs.unwrap_or(streams);
    let sc = x_q8_scales.unwrap_or(streams);
    let sm = x_q8_sums.unwrap_or(streams);
    let cube_dim = if write_q8_1 {
        assert!(
            h.is_multiple_of(32),
            "grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            false,
            write_q8_1,
            apply_fwht,
            false,
        );
    }
    dev.record_launch();
}

/// Slim fast-path grouped RMSNorm: writes only block-32 FWHT output plus per-row
/// `inv_rms` (the normalized f32 `xn` buffer is reconstructed inside the fused
/// up/collapse epilogue from `streams * inv_rms * weight`).
#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_f32_fwht_slim(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_fwht_out: &GpuBuffer,
    inv_rms_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "grouped_rms_norm_f32_fwht_slim requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weight.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            inv_rms_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            false,
            true,
            false,
            false,
            true,
        );
    }
    dev.record_launch();
}

/// Slim fast-path inject + grouped RMSNorm: updates `streams`, writes block-32 FWHT
/// output and per-row `inv_rms`; skips the normalized f32 `xn` write.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_fwht_out: &GpuBuffer,
    inv_rms_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            weight.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            inv_rms_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            false,
            true,
            false,
            false,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_ple_gated_norm_conv_in(
    dev: &Device,
    ple_k: &GpuBuffer,
    streams: &GpuBuffer,
    ple_v: &GpuBuffer,
    norm_key: &GpuBuffer,
    norm_query: &GpuBuffer,
    norm_conv: &GpuBuffer,
    hc_gate_out: &GpuBuffer,
    ple_conv_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    let rows = (batch * hc) as u32;
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        qwen4_ple_gated_norm_conv_in_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            ple_k.as_arg(),
            streams.as_arg(),
            ple_v.as_arg(),
            norm_key.as_arg(),
            norm_query.as_arg(),
            norm_conv.as_arg(),
            hc_gate_out.as_arg(),
            ple_conv_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_add2_and_grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        add_a,
        add_b,
        weight,
        xn_out,
        x_q8_qs,
        x_q8_scales,
        None,
        batch,
        hc,
        h,
        eps,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32,
        "qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        add_a,
        add_b,
        weight,
        xn_out,
        Some(x_q8_qs),
        Some(x_q8_scales),
        Some(x_q8_sums),
        batch,
        hc,
        h,
        eps,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) {
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let write_q8_1 = x_q8_qs.is_some() && x_q8_scales.is_some();
    let xn = xn_out.unwrap_or(streams);
    let qs = x_q8_qs.unwrap_or(streams);
    let sc = x_q8_scales.unwrap_or(streams);
    let sm = x_q8_sums.unwrap_or(streams);
    let cube_dim = if write_q8_1 {
        assert!(
            h.is_multiple_of(32),
            "qwen4_hc_add2_and_grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        qwen4_hc_add2_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            add_a.as_arg(),
            add_b.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            write_q8_1,
            apply_fwht,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        block_out,
        inject_logits,
        weight,
        xn_out,
        x_q8_qs,
        x_q8_scales,
        None,
        batch,
        hc,
        h,
        eps,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32,
        "qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        block_out,
        inject_logits,
        weight,
        xn_out,
        Some(x_q8_qs),
        Some(x_q8_scales),
        Some(x_q8_sums),
        batch,
        hc,
        h,
        eps,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    xn_fwht_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "qwen4_hc_inject_and_grouped_rms_norm_f32_fwht requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let xn = xn_out.unwrap_or(xn_fwht_out);
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            true,
            false,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) {
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let write_q8_1 = x_q8_qs.is_some() && x_q8_scales.is_some();
    let xn = xn_out.unwrap_or(streams);
    let qs = x_q8_qs.unwrap_or(streams);
    let sc = x_q8_scales.unwrap_or(streams);
    let sm = x_q8_sums.unwrap_or(streams);
    let cube_dim = if write_q8_1 {
        assert!(
            h.is_multiple_of(32),
            "qwen4_hc_inject_and_grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            false,
            write_q8_1,
            apply_fwht,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_q8_1(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    qwen4_hc_silu_scale_q8_1_impl(
        dev,
        lo_inject,
        lo_out,
        inj_out,
        lo_q8_qs,
        lo_q8_scales,
        None,
        batch,
        hc_lr,
        inj_dim,
        hc,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_fwht_q8_1_blocksum(
    dev: &Device,
    lo_inject: &GpuBuffer,
    inj_out: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    lo_q8_sums: &GpuBuffer,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    assert!(
        dev.plane_size_min >= 32,
        "qwen4_hc_silu_scale_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_silu_scale_q8_1_impl(
        dev,
        lo_inject,
        None,
        inj_out,
        Some(lo_q8_qs),
        Some(lo_q8_scales),
        Some(lo_q8_sums),
        batch,
        hc_lr,
        inj_dim,
        hc,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_fwht_f32(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_fwht_out: &GpuBuffer,
    inj_out: &GpuBuffer,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    assert!(
        dev.plane_size_min >= 32 && hc_lr.is_multiple_of(32),
        "qwen4_hc_silu_scale_fwht_f32 requires plane_size_min >= 32 and hc_lr % 32 == 0"
    );
    unsafe {
        qwen4_hc_silu_scale_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            lo_inject.as_arg(),
            lo_fwht_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            1.0f32 / (hc as f32),
            false,
            true,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_hc_silu_scale_q8_1_impl(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    lo_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
    apply_fwht: bool,
) {
    let write_f32 = lo_out.is_some();
    let write_q8_1 = lo_q8_qs.is_some() && lo_q8_scales.is_some();
    let lo = lo_out.unwrap_or(inj_out);
    let qs = lo_q8_qs.unwrap_or(inj_out);
    let sc = lo_q8_scales.unwrap_or(inj_out);
    let sm = lo_q8_sums.unwrap_or(inj_out);
    if write_q8_1 {
        assert!(
            hc_lr.is_multiple_of(32),
            "qwen4_hc_silu_scale_q8_1 requires hc_lr % 32 == 0"
        );
    }
    unsafe {
        qwen4_hc_silu_scale_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            lo_inject.as_arg(),
            lo.as_arg(),
            inj_out.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            1.0f32 / (hc as f32),
            write_f32,
            false,
            write_q8_1,
            apply_fwht,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_collapse_gated_q8_1(
    dev: &Device,
    xn: &GpuBuffer,
    gate: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    hidden: usize,
    full_channel_gate: bool,
) {
    if let (Some(qs), Some(sc)) = (out_q8_qs, out_q8_scales) {
        assert!(
            hidden.is_multiple_of(32),
            "qwen4_hc_collapse_gated_q8_1 requires hidden % 32 == 0"
        );
        let write_f32 = out_opt.is_some();
        let out = out_opt.unwrap_or(xn);
        unsafe {
            qwen4_hc_collapse_gated_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(256),
                xn.as_arg(),
                gate.as_arg(),
                out.as_arg(),
                qs.as_arg(),
                sc.as_arg(),
                hc as u32,
                hidden as u32,
                full_channel_gate,
                write_f32,
            );
        }
        dev.record_launch();
        return;
    }

    let out = out_opt.expect("qwen4_hc_collapse_gated_q8_1 needs out_opt when Q8_1 is None");
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_collapse_gated_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            xn.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
            full_channel_gate,
        );
    }
    dev.record_launch();
}
