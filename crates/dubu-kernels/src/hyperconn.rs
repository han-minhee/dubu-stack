use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_HC: usize = 16;
const MAX_DEPTH_BLOCKS: usize = 32;
const MAX_PLANES: usize = 32;

#[cube]
fn tanh_safe(x: f32) -> f32 {
    let ax = f32::abs(x);
    let e = f32::exp(-2.0f32 * ax);
    let mag = (1.0f32 - e) / (1.0f32 + e);
    select(x < 0.0f32, -mag, mag)
}

/// Replicate `[batch, hidden]` into `hc` identical streams `[batch, hc, hidden]`.
#[cube(launch_unchecked)]
fn hc_expand_init_kernel(embd: &[f32], streams: &mut [f32], batch: u32, hc: u32, hidden: u32) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let total = (batch as usize) * hc_u * h_u;
    if idx < total {
        let d = idx % h_u;
        let t = idx / (hc_u * h_u);
        streams[idx] = embd[t * h_u + d];
    }
}

/// Per-stream grouped RMSNorm + optional Q8_1 quantization (`[batch * hc, h]`).
/// Weight has shape `[hc, h]` (per-stream normalized row `s`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn grouped_rms_norm_kernel(
    streams: &[f32],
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
                let val = streams[row_off + c];
                local_ss += val * val;
                val
            } else {
                0.0f32
            };
            cached[it] = v;
        }
    } else {
        let mut c = tid;
        while c < h_u {
            let v = streams[row_off + c];
            local_ss += v * v;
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn quantize_subblock32_maybe_fwht(
    val: f32,
    active: bool,
    tid: usize,
    blk_lane: usize,
    b: usize,
    row: usize,
    blocks_per_row: usize,
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    sh_amax: &mut Shared<[f32]>,
    #[comptime] apply_fwht: bool,
) {
    if comptime!(apply_fwht) {
        let qval = crate::norm::shuffle_fwht32_lane(val, (blk_lane as u32) & 31u32);
        quantize_subblock32_q8_1_inner(
            qval,
            active,
            blk_lane,
            b,
            row,
            blocks_per_row,
            q8_qs,
            q8_scales,
            q8_sums,
            true,
        );
    } else {
        quantize_subblock32_q8_1_sh(
            val,
            active,
            tid,
            blk_lane,
            b,
            row,
            blocks_per_row,
            q8_qs,
            q8_scales,
            sh_amax,
        );
    }
}

/// Subgroup-shuffle Q8_1 quantization over 32-element sub-blocks (`tid = 0..255`, `PLANE_DIM >= 32`).
/// Zero shared memory and zero `sync_cube()` barriers.
#[cube]
#[allow(clippy::too_many_arguments)]
fn quantize_subblock32_q8_1_pack(
    val: f32,
    active: bool,
    blk_lane: usize,
    b: usize,
    row: usize,
    blocks_per_row: usize,
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
) -> i32 {
    let mut amax = select(active, f32::abs(val), 0.0f32);
    amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));

    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
    let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
    let b0 = u32::reinterpret(q) & 0xFFu32;
    let b1 = plane_shuffle_xor(b0, 1u32);
    let pair = b0 | (b1 << 8u32);
    let pair_hi = plane_shuffle_xor(pair, 2u32);

    if active && (blk_lane % 4usize) == 0usize {
        if blk_lane == 0usize {
            q8_scales[row * blocks_per_row + b] = d;
        }
        q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane / 4usize] = pair | (pair_hi << 16u32);
    }
    q
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_subblock32_q8_1_inner(
    val: f32,
    active: bool,
    blk_lane: usize,
    b: usize,
    row: usize,
    blocks_per_row: usize,
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    #[comptime] write_sums: bool,
) {
    let q = quantize_subblock32_q8_1_pack(
        val,
        active,
        blk_lane,
        b,
        row,
        blocks_per_row,
        q8_qs,
        q8_scales,
    );
    if comptime!(write_sums) {
        let mut q_sum = select(active, q, 0i32);
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        q_sum += plane_shuffle_xor(q_sum, 16u32);
        if active && blk_lane == 0usize {
            q8_sums[row * blocks_per_row + b] = u32::reinterpret(q_sum);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_subblock32_q8_1(
    val: f32,
    active: bool,
    blk_lane: usize,
    b: usize,
    row: usize,
    blocks_per_row: usize,
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
) {
    let _ = quantize_subblock32_q8_1_pack(
        val,
        active,
        blk_lane,
        b,
        row,
        blocks_per_row,
        q8_qs,
        q8_scales,
    );
}

/// Subgroup-invariant Q8_1 quantization over 32-element sub-blocks (`CubeDim = 256`, `plane_size_min >= 16`).
/// Uses zero barriers when runtime `PLANE_DIM >= 32` and a 16-float shared exchange when `PLANE_DIM < 32`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_subblock32_q8_1_sh(
    val: f32,
    active: bool,
    tid: usize,
    blk_lane: usize,
    b: usize,
    row: usize,
    blocks_per_row: usize,
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    sh_amax: &mut Shared<[f32]>,
) {
    let mut amax = select(active, f32::abs(val), 0.0f32);
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    if PLANE_DIM >= 32u32 {
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
    } else {
        let half_slot = tid / 16usize;
        if (tid % 16usize) == 0usize {
            sh_amax[half_slot] = amax;
        }
        sync_cube();
        amax = f32::max(amax, sh_amax[half_slot ^ 1usize]);
        sync_cube();
    }

    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
    let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
    let b0 = u32::reinterpret(q) & 0xFFu32;
    let b1 = plane_shuffle_xor(b0, 1u32);
    let pair = b0 | (b1 << 8u32);
    let pair_hi = plane_shuffle_xor(pair, 2u32);

    if active && (blk_lane % 4usize) == 0usize {
        if blk_lane == 0usize {
            q8_scales[row * blocks_per_row + b] = d;
        }
        q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane / 4usize] = pair | (pair_hi << 16u32);
    }
}

/// Fused Qwen4 PLE key/query RMSNorm + signed-sqrt dot gate * value + conv RMSNorm:
/// Replaces 3x `grouped_rms_norm_q8_1` + `signed_sqrt_dot_gate` (4 launches -> 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qwen4_ple_gated_norm_conv_in_kernel(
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
fn qwen4_hc_add2_and_grouped_rms_norm_kernel(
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
fn qwen4_hc_inject_and_grouped_rms_norm_kernel(
    streams: &mut [f32],
    block_out: &[f32],
    inject_logits: &[f32],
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

/// Fused scale `(1/hc)` + split `lo_inject [batch, hc_lr + inj_dim]` ->
/// `lo_out = silu(scaled[..hc_lr])` (+ optional `Q8_1`), `inj_out = scaled[hc_lr..]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qwen4_hc_silu_scale_q8_1_kernel(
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

    if write_f32 && !write_q8_1 {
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
fn qwen4_hc_collapse_gated_kernel(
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
fn qwen4_hc_collapse_gated_q8_1_kernel(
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
fn qwen4_hc_collapse_kernel(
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
fn qwen4_hc_inject_kernel(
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

/// DeepSeek V4.1 mHC split + Sinkhorn doubly-stochastic manifold projection:
/// For each token `t` (`CUBE_POS_X`):
///   `raw_mixes[t]` has `2*hc + hc*hc` floats (`[pre, post, comb]`)
///   `hc_scale` has `[s_pre, s_post, s_comb]`
///   `hc_base` has `2*hc + hc*hc` floats
#[cube(launch_unchecked)]
fn dsv41_mhc_split_sinkhorn_kernel(
    raw_mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    pre_out: &mut [f32],
    post_out: &mut [f32],
    comb_out: &mut [f32],
    hc: u32,
    eps: f32,
    sinkhorn_iters: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let hc_u = hc as usize;
    let mix_dim = (2usize + hc_u) * hc_u;
    let raw_base = t * mix_dim;

    let s_pre = hc_scale[0];
    let s_post = hc_scale[1];
    let s_comb = hc_scale[2];

    if tid < hc_u {
        let p_in = raw_mixes[raw_base + tid] * s_pre + hc_base[tid];
        pre_out[t * hc_u + tid] = 1.0f32 / (1.0f32 + f32::exp(-p_in)) + eps;

        let q_in = raw_mixes[raw_base + hc_u + tid] * s_post + hc_base[hc_u + tid];
        post_out[t * hc_u + tid] = 2.0f32 / (1.0f32 + f32::exp(-q_in));
    }

    // Comb matrix [dst_hc (fastest? ne0), src_hc (ne1)] in flattened hc*hc
    // Stored as comb[src * hc + dst] matching ggml ne0=dst, ne1=src!
    let mut mat = Shared::<[f32]>::new_slice(MAX_HC * MAX_HC);
    let comb_off = 2usize * hc_u;
    let n_mat = hc_u * hc_u;
    if tid < n_mat {
        mat[tid] = raw_mixes[raw_base + comb_off + tid] * s_comb + hc_base[comb_off + tid];
    }
    sync_cube();

    // Row-wise softmax over dst (`src` fixed, `dst` in 0..hc) then + eps
    if tid < hc_u {
        let src = tid;
        let row = src * hc_u;
        let mut mx = f32::new(-1.0e30_f32);
        for dst in 0..hc_u {
            mx = f32::max(mx, mat[row + dst]);
        }
        let mut s = 0.0f32;
        for dst in 0..hc_u {
            let e = f32::exp(mat[row + dst] - mx);
            mat[row + dst] = e;
            s += e;
        }
        for dst in 0..hc_u {
            mat[row + dst] = mat[row + dst] / s + eps;
        }
    }
    sync_cube();

    // Sinkhorn: norm_cols once, then (iters - 1) times (norm_rows, norm_cols).
    if tid < hc_u {
        let dst = tid;
        let mut col_sum = 0.0f32;
        for src in 0..hc_u {
            col_sum += mat[src * hc_u + dst];
        }
        col_sum += eps;
        for src in 0..hc_u {
            mat[src * hc_u + dst] = mat[src * hc_u + dst] / col_sum;
        }
    }
    sync_cube();

    let extra_iters = (sinkhorn_iters as usize).saturating_sub(1usize);
    for _it in 0..extra_iters {
        if tid < hc_u {
            let src = tid;
            let row = src * hc_u;
            let mut row_sum = 0.0f32;
            for dst in 0..hc_u {
                row_sum += mat[row + dst];
            }
            row_sum += eps;
            for dst in 0..hc_u {
                mat[row + dst] = mat[row + dst] / row_sum;
            }
        }
        sync_cube();

        if tid < hc_u {
            let dst = tid;
            let mut col_sum = 0.0f32;
            for src in 0..hc_u {
                col_sum += mat[src * hc_u + dst];
            }
            col_sum += eps;
            for src in 0..hc_u {
                mat[src * hc_u + dst] = mat[src * hc_u + dst] / col_sum;
            }
        }
        sync_cube();
    }

    if tid < n_mat {
        comb_out[t * n_mat + tid] = mat[tid];
    }
}

/// DeepSeek V4.1 mHC pre collapse: `out[t, d] = sum_s streams[t, s, d] * pre_w[t, s]`.
#[cube(launch_unchecked)]
fn dsv41_mhc_pre_kernel(
    streams: &[f32],
    pre_w: &[f32],
    out: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    if idx < (batch as usize) * h_u {
        let t = idx / h_u;
        let d = idx % h_u;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            acc += streams[(t * hc_u + s) * h_u + d] * pre_w[t * hc_u + s];
        }
        out[idx] = acc;
    }
}

/// DeepSeek V4.1 mHC post update:
/// `out_streams[t, dst, d] = block_out[t, d] * post_w[t, dst] + sum_src residual[t, src, d] * comb[t, src * hc + dst]`.
#[cube(launch_unchecked)]
fn dsv41_mhc_post_kernel(
    block_out: &[f32],
    residual: &[f32],
    post_w: &[f32],
    comb_w: &[f32],
    out_streams: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    if idx < (batch as usize) * hc_u * h_u {
        let d = idx % h_u;
        let ts = idx / h_u;
        let t = ts / hc_u;
        let dst = ts % hc_u;
        let mut acc = block_out[t * h_u + d] * post_w[t * hc_u + dst];
        for src in 0..hc_u {
            acc += residual[(t * hc_u + src) * h_u + d] * comb_w[(t * hc_u + src) * hc_u + dst];
        }
        out_streams[idx] = acc;
    }
}

/// Inkling 2 Block Attention Residuals (`mix` over depth bank `[n_states, batch, hidden]`):
/// Normalizes each state in the bank along `hidden`, dots with `queries[n_queries, hidden]`,
/// softmaxes across depth with `1 / sqrt(hidden)`, and sums weighted normalized states into `out[n_queries, batch, hidden]`.
#[cube(launch_unchecked)]
fn depth_mix_kernel(
    states_flat: &[f32],
    queries: &[f32],
    out: &mut [f32],
    n_states: u32,
    _n_queries: u32,
    batch: u32,
    hidden: u32,
    eps: f32,
) {
    let q_idx = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let ns = n_states as usize;
    let h_u = hidden as usize;
    let b_u = batch as usize;
    let scale = 1.0f32 / f32::sqrt(f32::cast_from(hidden));

    let mut sh_inv = Shared::<[f32]>::new_slice(MAX_DEPTH_BLOCKS);
    let mut sh_logits = Shared::<[f32]>::new_slice(MAX_DEPTH_BLOCKS);
    let mut sh_ss = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    // 1. Compute inv_rms and dot(norm(state[s, t]), query[q_idx]) for every state s.
    for s in 0..ns {
        let row_off = (s * b_u + t) * h_u;
        let mut ss_local = 0.0f32;
        let mut dot_local = 0.0f32;
        let mut c = tid;
        while c < h_u {
            let v = states_flat[row_off + c];
            ss_local += v * v;
            dot_local += v * queries[q_idx * h_u + c];
            c += cdim;
        }
        // Keep both reductions live until the entire workgroup has read them.
        let p_ss = plane_sum(ss_local);
        let p_dot = plane_sum(dot_local);
        if UNIT_POS_PLANE == 0u32 {
            sh_ss[PLANE_POS as usize] = p_ss;
            sh_dot[PLANE_POS as usize] = p_dot;
        }
        sync_cube();
        let mut ss_tot = 0.0f32;
        let mut dot_tot = 0.0f32;
        for p in 0..n_planes {
            ss_tot += sh_ss[p];
            dot_tot += sh_dot[p];
        }
        let inv_rms = 1.0f32 / f32::sqrt(ss_tot / f32::cast_from(hidden) + eps);
        if tid == 0usize {
            sh_inv[s] = inv_rms;
            sh_logits[s] = dot_tot * inv_rms * scale;
        }
        sync_cube();
    }

    // 2. Softmax across s in 0..ns (tiny array, compute identically across threads from sh_logits).
    let mut mx = f32::new(-1.0e30_f32);
    for s in 0..ns {
        mx = f32::max(mx, sh_logits[s]);
    }
    let mut sum_w = 0.0f32;
    for s in 0..ns {
        sum_w += f32::exp(sh_logits[s] - mx);
    }
    sync_cube();
    if tid < ns {
        sh_logits[tid] = f32::exp(sh_logits[tid] - mx) / sum_w;
    }
    sync_cube();

    // 3. Accumulate weighted normalized states into out[(q_idx * batch + t) * hidden + c]
    let out_off = (q_idx * b_u + t) * h_u;
    let mut c2 = tid;
    while c2 < h_u {
        let mut acc = 0.0f32;
        for s in 0..ns {
            let v = states_flat[(s * b_u + t) * h_u + c2] * sh_inv[s];
            acc += sh_logits[s] * v;
        }
        out[out_off + c2] = acc;
        c2 += cdim;
    }
}

/// Inkling 2 Looped cross-pass gated control with offsets:
/// `out[out_off + i] = (1 - tanh(forget[i])) * cur[cur_off + i] + tanh(gain[i]) * msg[msg_off + i]`.
#[cube(launch_unchecked)]
fn loop_gate_blend_kernel(
    cur: &[f32],
    msg: &[f32],
    forget: &[f32],
    gain: &[f32],
    out: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    out_off: u32,
    total: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let f_w = tanh_safe(forget[idx]);
        let g_w = tanh_safe(gain[idx]);
        out[(out_off as usize) + idx] =
            (1.0f32 - f_w) * cur[(cur_off as usize) + idx] + g_w * msg[(msg_off as usize) + idx];
    }
}

pub fn hc_expand_init(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
pub fn dsv41_mhc_split_sinkhorn(
    dev: &UmaDevice,
    raw_mixes: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    pre_out: &GpuBuffer,
    post_out: &GpuBuffer,
    comb_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    eps: f32,
    sinkhorn_iters: usize,
) {
    assert!(hc <= MAX_HC, "hc={hc} exceeds MAX_HC={MAX_HC}");
    let cube_dim = ((hc * hc) as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        dsv41_mhc_split_sinkhorn_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_mixes.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            pre_out.as_arg(),
            post_out.as_arg(),
            comb_out.as_arg(),
            hc as u32,
            eps,
            sinkhorn_iters as u32,
        );
    }
    dev.record_launch();
}

pub fn dsv41_mhc_pre(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    pre_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        dsv41_mhc_pre_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            pre_w.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn dsv41_mhc_post(
    dev: &UmaDevice,
    block_out: &GpuBuffer,
    residual: &GpuBuffer,
    post_w: &GpuBuffer,
    comb_w: &GpuBuffer,
    out_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        dsv41_mhc_post_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            block_out.as_arg(),
            residual.as_arg(),
            post_w.as_arg(),
            comb_w.as_arg(),
            out_streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn depth_mix(
    dev: &UmaDevice,
    states_flat: &GpuBuffer,
    queries: &GpuBuffer,
    out: &GpuBuffer,
    n_states: usize,
    n_queries: usize,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(
        n_states <= MAX_DEPTH_BLOCKS,
        "depth_mix n_states={n_states} exceeds MAX_DEPTH_BLOCKS={MAX_DEPTH_BLOCKS}"
    );
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        depth_mix_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_queries as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            states_flat.as_arg(),
            queries.as_arg(),
            out.as_arg(),
            n_states as u32,
            n_queries as u32,
            batch as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn loop_gate_blend_offset(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    forget: &GpuBuffer,
    gain: &GpuBuffer,
    out: &GpuBuffer,
    out_off: usize,
    total_elems: usize,
) {
    let cubes = (total_elems as u32).div_ceil(256);
    unsafe {
        loop_gate_blend_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            cur.as_arg(),
            msg.as_arg(),
            forget.as_arg(),
            gain.as_arg(),
            out.as_arg(),
            cur_off as u32,
            msg_off as u32,
            out_off as u32,
            total_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn loop_gate_blend(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    msg: &GpuBuffer,
    forget: &GpuBuffer,
    gain: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    loop_gate_blend_offset(dev, cur, 0, msg, 0, forget, gain, out, 0, total_elems);
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_q8_1(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
fn grouped_rms_norm_q8_1_impl(
    dev: &UmaDevice,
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
pub fn qwen4_ple_gated_norm_conv_in(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
fn qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
fn qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
    dev: &UmaDevice,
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
pub fn qwen4_hc_silu_scale_q8_1(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
fn qwen4_hc_silu_scale_q8_1_impl(
    dev: &UmaDevice,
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
            write_q8_1,
            apply_fwht,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_collapse_gated_q8_1(
    dev: &UmaDevice,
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

// ============================================================================
// HY4-Flash Identity-Comb HyperConnections & DeepSeek-style Engram Kernels
// ============================================================================

const HY4_ENGRAM_EPS: f32 = 1.1920929e-7;
const MAX_HY4_ENGRAM_H: usize = 4096;

#[cube(launch_unchecked)]
fn hy4_hc_mix_params_kernel(
    mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    pre_out: &mut [f32],
    post_out: &mut [f32],
    hc: u32,
    eps: f32,
    magnitude: f32,
    #[comptime] is_head: bool,
) {
    let t = CUBE_POS_X as usize;
    let s = UNIT_POS_X as usize;
    let hc_u = hc as usize;
    if s >= hc_u {
        terminate!();
    }
    let m_stride = if is_head { hc_u } else { hc_u * 2usize };
    let pre_raw = mixes[t * m_stride + s] * hc_scale[0usize] + hc_base[s];
    pre_out[t * hc_u + s] = 1.0f32 / (1.0f32 + f32::exp(-pre_raw)) + eps;
    if !is_head {
        let post_raw = mixes[t * m_stride + hc_u + s] * hc_scale[1usize] + hc_base[hc_u + s];
        post_out[t * hc_u + s] = (1.0f32 / (1.0f32 + f32::exp(-post_raw))) * magnitude + eps;
    }
}

/// HY4-Flash HC parameter activation (no Sinkhorn/comb):
/// `pre = sigmoid(mix[..hc] * scale[0] + base[..hc]) + eps`,
/// `post = sigmoid(mix[hc..] * scale[1] + base[hc..]) * magnitude + eps`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_hc_mix_params(
    dev: &UmaDevice,
    mixes: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    pre_out: &GpuBuffer,
    post_out: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    eps: f32,
    magnitude: f32,
) {
    let is_head = post_out.is_none();
    let p_out = post_out.unwrap_or(pre_out);
    unsafe {
        hy4_hc_mix_params_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(hc.max(1) as u32),
            mixes.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            pre_out.as_arg(),
            p_out.as_arg(),
            hc as u32,
            eps,
            magnitude,
            is_head,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn hy4_hc_post_add_kernel(
    block_out: &[f32],
    post_w: &[f32],
    streams: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = hidden as usize;
    let total = b_u * hc_u * h_u;
    if idx < total {
        let d = idx % h_u;
        let ts = idx / h_u;
        let t = ts / hc_u;
        streams[idx] += block_out[t * h_u + d] * post_w[ts];
    }
}

/// In-place identity-comb HY4 HC post update: `streams[t, s, d] += block_out[t, d] * post[t, s]`.
pub fn hy4_hc_post_add(
    dev: &UmaDevice,
    block_out: &GpuBuffer,
    post_w: &GpuBuffer,
    streams: &mut GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256).max(1);
    unsafe {
        hy4_hc_post_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            block_out.as_arg(),
            post_w.as_arg(),
            streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn hy4_engram_norm_rows_kernel(
    rows: &[f32],
    lookup_norm: &[f32],
    valid: &[f32],
    out: &mut [f32],
    n_cols: u32,
    head_dim: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nc = n_cols as usize;
    let hd = head_dim as usize;
    let col = row % nc;
    let row_off = row * hd;
    let w_off = col * hd;
    let v_mask = valid[row];

    let mut local_ss = 0.0f32;
    let mut d = tid;
    while d < hd {
        let x = rows[row_off + d];
        local_ss += x * x;
        d += cdim;
    }
    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(head_dim) + HY4_ENGRAM_EPS);

    let mut d2 = tid;
    while d2 < hd {
        out[row_off + d2] = rows[row_off + d2] * inv_rms * lookup_norm[w_off + d2] * v_mask;
        d2 += cdim;
    }
}

/// Normalize looked-up Engram rows `[batch, n_cols, head_dim]` with `lookup_norm [n_cols, head_dim]`
/// and mask with `valid [batch, n_cols]`, emitting `[batch, n_cols * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_engram_norm_rows(
    dev: &UmaDevice,
    rows: &GpuBuffer,
    lookup_norm: &GpuBuffer,
    valid: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_cols: usize,
    head_dim: usize,
) {
    let p = dev.profile.plane_dim.max(1);
    let desired = (head_dim as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        hy4_engram_norm_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((batch * n_cols) as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            rows.as_arg(),
            lookup_norm.as_arg(),
            valid.as_arg(),
            out.as_arg(),
            n_cols as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn hy4_engram_gate_delta_add_kernel(
    streams: &mut [f32],
    kv: &[f32],
    kv_bias: &[f32],
    egate: &[f32],
    pre_gamma: &[f32],
    hc_scale: &[f32],
    valid: &[f32],
    hc: u32,
    h: u32,
    n_cols: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let nc = n_cols as usize;
    let kv_stride = (hc_u + 1usize) * h_u;
    let kv_base = t * kv_stride;
    let val_off = kv_base + hc_u * h_u;
    let vb_off = hc_u * h_u;

    let mut sh_sig = Shared::<[f32]>::new_slice(MAX_HY4_ENGRAM_H);
    let mut sh_red = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_red2 = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_red3 = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut any_v = 0.0f32;
    if tid == 0usize {
        for c in 0..nc {
            any_v += valid[t * nc + c];
        }
        sh_red3[0usize] = select(any_v > 0.0f32, 1.0f32, 0.0f32);
    }
    let mut val_ss = 0.0f32;
    let mut d = tid;
    while d < h_u {
        let v = kv[val_off + d] + kv_bias[vb_off + d];
        sh_sig[d] = v;
        val_ss += v * v;
        d += cdim;
    }
    let p_vss = plane_sum(val_ss);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = p_vss;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut tot_vss = 0.0f32;
    for p in 0..n_planes {
        tot_vss += sh_red[p];
    }
    let any_mask = sh_red3[0usize];
    if any_mask == 0.0f32 {
        terminate!();
    }
    let inv_rms_val = 1.0f32 / f32::sqrt(tot_vss / f32::cast_from(h) + HY4_ENGRAM_EPS);
    let mut d2 = tid;
    while d2 < h_u {
        sh_sig[d2] = sh_sig[d2] * inv_rms_val * pre_gamma[d2];
        d2 += cdim;
    }
    sync_cube();

    let inv_sqrt_h = 1.0f32 / f32::sqrt(f32::cast_from(h));
    for s in 0..hc_u {
        let s_off = s * h_u;
        let x_off = (t * hc_u + s) * h_u;
        let k_off = kv_base + s_off;

        let mut x_ss = 0.0f32;
        let mut k_ss = 0.0f32;
        let mut i = tid;
        while i < h_u {
            let xv = streams[x_off + i];
            let kv_v = kv[k_off + i] + kv_bias[s_off + i];
            x_ss += xv * xv;
            k_ss += kv_v * kv_v;
            i += cdim;
        }
        let px = plane_sum(x_ss);
        let pk = plane_sum(k_ss);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = px;
            sh_red2[PLANE_POS as usize] = pk;
        }
        sync_cube();
        let mut tx = 0.0f32;
        let mut tk = 0.0f32;
        for p in 0..n_planes {
            tx += sh_red[p];
            tk += sh_red2[p];
        }
        let inv_rx = 1.0f32 / f32::sqrt(tx / f32::cast_from(h) + HY4_ENGRAM_EPS);
        let inv_rk = 1.0f32 / f32::sqrt(tk / f32::cast_from(h) + HY4_ENGRAM_EPS);

        let mut local_dot = 0.0f32;
        let mut i2 = tid;
        while i2 < h_u {
            let xn = streams[x_off + i2] * inv_rx;
            let kn = (kv[k_off + i2] + kv_bias[s_off + i2]) * inv_rk;
            local_dot += xn * kn * egate[s_off + i2];
            i2 += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for p in 0..n_planes {
            full_dot += sh_red[p];
        }
        full_dot *= inv_sqrt_h;
        let mag = f32::sqrt(f32::max(f32::abs(full_dot), 1.0e-6_f32));
        let sgn = select(full_dot < 0.0f32, -1.0f32, 1.0f32);
        let gate = 1.0f32 / (1.0f32 + f32::exp(-(mag * sgn)));

        let mut i3 = tid;
        while i3 < h_u {
            streams[x_off + i3] += sh_sig[i3] * (gate + hc_scale[s_off + i3]);
            i3 += cdim;
        }
        sync_cube();
    }
}

/// Fused HY4 Engram gate + delta residual addition on GPU.
#[allow(clippy::too_many_arguments)]
pub fn hy4_engram_gate_delta_add(
    dev: &UmaDevice,
    streams: &mut GpuBuffer,
    kv: &GpuBuffer,
    kv_bias: &GpuBuffer,
    egate: &GpuBuffer,
    pre_gamma: &GpuBuffer,
    hc_scale: &GpuBuffer,
    valid: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    n_cols: usize,
) {
    assert!(
        h <= MAX_HY4_ENGRAM_H,
        "hy4_engram_gate_delta_add requires h <= {MAX_HY4_ENGRAM_H}, got {h}"
    );
    unsafe {
        hy4_engram_gate_delta_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            kv.as_arg(),
            kv_bias.as_arg(),
            egate.as_arg(),
            pre_gamma.as_arg(),
            hc_scale.as_arg(),
            valid.as_arg(),
            hc as u32,
            h as u32,
            n_cols as u32,
        );
    }
    dev.record_launch();
}

/// Fused dual no-weight RMSNorm + horizontal pair interleave for `gpu_loop_control`:
/// writes `norm(cur[cur_off + t*h])` into `out_gcat[t*(2*h) .. +h]` and `norm(msg[msg_off + t*h])` into `+h..+2*h`.
#[cube(launch_unchecked)]
fn fused_dual_rms_norm_interleave_kernel(
    cur: &[f32],
    msg: &[f32],
    out_gcat: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    hidden: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let in_cur = (cur_off as usize) + t * h_u;
    let in_msg = (msg_off as usize) + t * h_u;
    let out_base = t * 2usize * h_u;

    let mut sh_cur = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_msg = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut ss_cur = 0.0f32;
    let mut ss_msg = 0.0f32;
    let mut c = tid;
    while c < h_u {
        let vc = cur[in_cur + c];
        let vm = msg[in_msg + c];
        ss_cur += vc * vc;
        ss_msg += vm * vm;
        c += cdim;
    }
    let pc = plane_sum(ss_cur);
    let pm = plane_sum(ss_msg);
    if UNIT_POS_PLANE == 0u32 {
        sh_cur[PLANE_POS as usize] = pc;
        sh_msg[PLANE_POS as usize] = pm;
    }
    sync_cube();

    let mut tot_cur = 0.0f32;
    let mut tot_msg = 0.0f32;
    for p in 0..n_planes {
        tot_cur += sh_cur[p];
        tot_msg += sh_msg[p];
    }
    let inv_cur = 1.0f32 / f32::sqrt(tot_cur / f32::cast_from(hidden) + eps);
    let inv_msg = 1.0f32 / f32::sqrt(tot_msg / f32::cast_from(hidden) + eps);

    let mut c2 = tid;
    while c2 < h_u {
        out_gcat[out_base + c2] = cur[in_cur + c2] * inv_cur;
        out_gcat[out_base + h_u + c2] = msg[in_msg + c2] * inv_msg;
        c2 += cdim;
    }
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation (`[norm(cur), norm(msg)]`) with buffer offsets.
#[allow(clippy::too_many_arguments)]
pub fn fused_dual_rms_norm_interleave_offset(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out_gcat: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_dual_rms_norm_interleave_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            cur.as_arg(),
            msg.as_arg(),
            out_gcat.as_arg(),
            cur_off as u32,
            msg_off as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation (`[norm(cur), norm(msg)]`).
pub fn fused_dual_rms_norm_interleave(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    msg: &GpuBuffer,
    out_gcat: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    fused_dual_rms_norm_interleave_offset(dev, cur, 0, msg, 0, out_gcat, batch, hidden, eps);
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation directly quantized to `Q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_dual_rms_norm_interleave_q8_1_offset_kernel(
    cur: &[f32],
    msg: &[f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    hidden: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let in_cur = (cur_off as usize) + t * h_u;
    let in_msg = (msg_off as usize) + t * h_u;

    let mut sh_cur = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_msg = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut ss_cur = 0.0f32;
    let mut ss_msg = 0.0f32;
    let mut c = tid;
    while c < h_u {
        let vc = cur[in_cur + c];
        let vm = msg[in_msg + c];
        ss_cur += vc * vc;
        ss_msg += vm * vm;
        c += cdim;
    }
    let pc = plane_sum(ss_cur);
    let pm = plane_sum(ss_msg);
    if UNIT_POS_PLANE == 0u32 {
        sh_cur[PLANE_POS as usize] = pc;
        sh_msg[PLANE_POS as usize] = pm;
    }
    sync_cube();

    let mut tot_cur = 0.0f32;
    let mut tot_msg = 0.0f32;
    for p in 0..n_planes {
        tot_cur += sh_cur[p];
        tot_msg += sh_msg[p];
    }
    let inv_cur = 1.0f32 / f32::sqrt(tot_cur / f32::cast_from(hidden) + eps);
    let inv_msg = 1.0f32 / f32::sqrt(tot_msg / f32::cast_from(hidden) + eps);

    let blocks_per_row = (2usize * h_u) / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + blk_lane;
        sh_vals[tid] = if active {
            if c_off < h_u {
                cur[in_cur + c_off] * inv_cur
            } else {
                msg[in_msg + (c_off - h_u)] * inv_msg
            }
        } else {
            0.0f32
        };
        sync_cube();

        if blk_lane < 8usize {
            let base = blk_group * 32usize + blk_lane * 4usize;
            let m0 = f32::abs(sh_vals[base]);
            let m1 = f32::abs(sh_vals[base + 1usize]);
            let m2 = f32::abs(sh_vals[base + 2usize]);
            let m3 = f32::abs(sh_vals[base + 3usize]);
            sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
        }
        sync_cube();

        if active && blk_lane < 8usize {
            let mbase = blk_group * 8usize;
            let mut amax = sh_max[mbase];
            #[unroll]
            for j in 1usize..8usize {
                amax = f32::max(amax, sh_max[mbase + j]);
            }
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if blk_lane == 0usize {
                out_q8_scales[t * blocks_per_row + b] = d;
            }
            let base = blk_group * 32usize + blk_lane * 4usize;
            let q0 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 1usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 2usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 3usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[(t * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
        sync_cube();
    }
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation + `Q8_1` quantization with offsets.
#[allow(clippy::too_many_arguments)]
pub fn fused_dual_rms_norm_interleave_q8_1_offset(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(
        (2 * hidden).is_multiple_of(32),
        "fused_dual_rms_norm_interleave_q8_1_offset requires (2*hidden) % 32 == 0"
    );
    unsafe {
        fused_dual_rms_norm_interleave_q8_1_offset_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            cur.as_arg(),
            msg.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            cur_off as u32,
            msg_off as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn wide_res_read_kernel(
    streams: &[f32],
    weights: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    n_stream: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let i = idx % h_u;
        let base = t * ns * h_u + i;
        let mut acc = 0.0f32;
        for s in 0..ns {
            acc = fma(weights[s], streams[base + s * h_u], acc);
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
fn wide_res_write_inplace_kernel(
    streams: &mut [f32],
    mix: &[f32],
    write_w: &[f32],
    update: &[f32],
    batch: u32,
    h: u32,
    n_stream: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let i = idx % h_u;
        let base = t * ns * h_u + i;
        let u = update[idx];
        let mut cur = Array::<f32>::new(4usize);
        for s in 0..ns {
            cur[s] = streams[base + s * h_u];
        }
        for s in 0..ns {
            let mut acc = write_w[s] * u;
            let m_row = s * ns;
            for k in 0..ns {
                acc = fma(mix[m_row + k], cur[k], acc);
            }
            streams[base + s * h_u] = acc;
        }
    }
}

/// Wide-residual stream read: `out[t, i] = sum_s weights[s] * streams[t, s, i]`.
pub fn wide_res_read(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    weights: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    n_stream: usize,
) {
    if batch == 0 || h == 0 {
        return;
    }
    assert!(
        n_stream <= 4
            && streams.len >= batch * n_stream * h
            && weights.len >= n_stream
            && out.len >= batch * h,
        "wide_res_read buffer/stream mismatch"
    );
    let total = batch * h;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        wide_res_read_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weights.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            n_stream as u32,
        );
    }
    dev.record_launch();
}

/// Fused wide-residual stream read + RMSNorm + optional block-32 FWHT + `Q8_1_BlockSum`
/// (`batch == 1` Wave32). Eliminates separate `wide_res_read` -> `rms_norm` -> `fwht_q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn wide_res_read_rms_norm_fwht_q8_1_blocksum_kernel(
    streams: &[f32],
    read_w: &[f32],
    norm_w: &[f32],
    out_normed: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    h: u32,
    n_stream: u32,
    eps: f32,
    #[comptime] emit_q8_1: bool,
) {
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p_id = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let bpr = h_u / 32usize;

    let mut sh_x = Shared::<[f32]>::new_slice(8192usize);
    let mut sh_sum = Shared::<[f32]>::new_slice(32usize);

    let mut local_sq = 0.0f32;
    let mut i = tid;
    while i < h_u {
        let mut acc = 0.0f32;
        for s in 0..ns {
            acc = fma(read_w[s], streams[s * h_u + i], acc);
        }
        sh_x[i] = acc;
        local_sq = fma(acc, acc, local_sq);
        i += cdim;
    }
    let p_sq = plane_sum(local_sq);
    if lane == 0usize {
        sh_sum[p_id] = p_sq;
    }
    sync_cube();
    let mut tot_sq = 0.0f32;
    for k in 0..n_planes {
        tot_sq += sh_sum[k];
    }
    let inv_rms = 1.0f32 / f32::sqrt(tot_sq / f32::cast_from(h) + eps);

    if comptime!(emit_q8_1) {
        let mut blk = p_id;
        while blk < bpr {
            let d = blk * 32usize + lane;
            let normed = sh_x[d] * inv_rms * norm_w[d];
            out_normed[d] = normed;
            let rot = crate::norm::shuffle_fwht32_lane(normed, lane as u32);
            quantize_subblock32_q8_1_inner(
                rot, true, lane, blk, 0usize, bpr, q8_qs, q8_scales, q8_sums, true,
            );
            blk += n_planes;
        }
    } else {
        let mut j = tid;
        while j < h_u {
            out_normed[j] = sh_x[j] * inv_rms * norm_w[j];
            j += cdim;
        }
    }
}

/// Fused wide-residual stream read + RMSNorm (+ optional block-32 FWHT + `Q8_1_BlockSum` for `batch == 1`).
#[allow(clippy::too_many_arguments)]
pub fn wide_res_read_rms_norm_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    read_w: &GpuBuffer,
    norm_w: &GpuBuffer,
    out_normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    h: usize,
    n_stream: usize,
    eps: f32,
    emit_q8_1: bool,
) {
    assert!(
        n_stream <= 4
            && h <= 8192
            && (!emit_q8_1 || (h.is_multiple_of(32) && dev.has_fixed_plane_dim(32))),
        "wide_res_read_rms_norm_fwht_q8_1_blocksum requirements not met"
    );
    let cube_dim = 256u32;
    unsafe {
        wide_res_read_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            read_w.as_arg(),
            norm_w.as_arg(),
            out_normed.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            h as u32,
            n_stream as u32,
            eps,
            emit_q8_1,
        );
    }
    dev.record_launch();
}

/// Wide-residual stream write: `streams[t, s, i] = sum_k mix[s, k] * streams[t, k, i] + write_w[s] * update[t, i]`.
#[allow(clippy::too_many_arguments)]
pub fn wide_res_write_inplace(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    mix: &GpuBuffer,
    write_w: &GpuBuffer,
    update: &GpuBuffer,
    batch: usize,
    h: usize,
    n_stream: usize,
) {
    if batch == 0 || h == 0 {
        return;
    }
    assert!(
        n_stream <= 4
            && streams.len >= batch * n_stream * h
            && mix.len >= n_stream * n_stream
            && write_w.len >= n_stream
            && update.len >= batch * h,
        "wide_res_write_inplace buffer/stream mismatch"
    );
    let total = batch * h;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        wide_res_write_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            mix.as_arg(),
            write_w.as_arg(),
            update.as_arg(),
            batch as u32,
            h as u32,
            n_stream as u32,
        );
    }
    dev.record_launch();
}
