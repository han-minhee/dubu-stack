use cubecl::prelude::*;

mod dsv41_hy4;
mod qwen4;
mod wide_res;

pub use dsv41_hy4::depth_mix;
pub use dsv41_hy4::dsv41_mhc_pre;
pub use dsv41_hy4::dsv41_mhc_split_sinkhorn;
pub use dsv41_hy4::fused_dual_rms_norm_interleave;
pub use dsv41_hy4::fused_dual_rms_norm_interleave_offset;
pub use dsv41_hy4::fused_dual_rms_norm_interleave_q8_1_offset;
pub use dsv41_hy4::hy4_engram_gate_delta_add;
pub use dsv41_hy4::hy4_engram_norm_rows;
pub use dsv41_hy4::hy4_hc_mix_params;
pub use dsv41_hy4::hy4_hc_post_add;
pub use dsv41_hy4::loop_gate_blend;
pub use dsv41_hy4::loop_gate_blend_offset;
pub use dsv41_hy4::{dsv41_mhc_post, dsv41_mhc_post_with_peer};
pub use qwen4::grouped_rms_norm_f32_fwht;
pub use qwen4::grouped_rms_norm_f32_fwht_slim;
pub use qwen4::grouped_rms_norm_fwht_q8_1_blocksum;
pub use qwen4::grouped_rms_norm_q8_1;
pub use qwen4::hc_expand_init;
pub use qwen4::qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum;
pub use qwen4::qwen4_hc_add2_and_grouped_rms_norm_q8_1;
pub use qwen4::qwen4_hc_collapse;
pub use qwen4::qwen4_hc_collapse_gated_q8_1;
pub use qwen4::qwen4_hc_inject;
pub use qwen4::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht;
pub use qwen4::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim;
pub use qwen4::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum;
pub use qwen4::qwen4_hc_inject_and_grouped_rms_norm_q8_1;
pub use qwen4::qwen4_hc_silu_scale_fwht_f32;
pub use qwen4::qwen4_hc_silu_scale_fwht_q8_1_blocksum;
pub use qwen4::qwen4_hc_silu_scale_q8_1;
pub use qwen4::qwen4_ple_gated_norm_conv_in;
pub use wide_res::wide_res_read;
pub use wide_res::wide_res_read_rms_norm_fwht_q8_1_blocksum;
pub use wide_res::wide_res_write_inplace;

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
        let qval = crate::kernels::norm::shuffle_fwht32_lane(val, (blk_lane as u32) & 31u32);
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

const MAX_HC: usize = 16;
const MAX_DEPTH_BLOCKS: usize = 32;
const MAX_PLANES: usize = 32;
const MAX_HY4_ENGRAM_H: usize = 4096;

const HY4_ENGRAM_EPS: f32 = 1.1920929e-7;
