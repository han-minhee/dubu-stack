#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::q8_0_wmma::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use super::*;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use crate::gemv::q8_0_q8_1_vec4_dot_acc;
use half::f16;

/// Fused MoE Gate + Up + SwiGLU `Q8_0 x Q8_1` (`batch <= 16` via `CUBE_POS_Z = tok`) emitting
/// quantized `Q8_1` into `act_qs[(t * k + slot) * blocks_ff + blk, ..]` and `act_sc[...]`.
/// Grid: `(d_ff / 32, k_used, batch)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_gate_up_swiglu_q8_0_q8_1_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    top_idx: &[u32],
    act_qs: &mut [u32],
    act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_used: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;
    let ex = top_idx[t * k_u + slot] as usize;

    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let blocks_per_row = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let x_vec_base = t * blocks_per_row * 2usize;
    let x_sc_base = t * blocks_per_row;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    let mut off = plane_pos * 2usize;
    while off < 32usize {
        let r0 = exp_row_base + off;
        let r1 = r0 + 1usize;
        let mut sg0 = 0.0f32;
        let mut su0 = 0.0f32;
        let mut sg1 = 0.0f32;
        let mut su1 = 0.0f32;

        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let xq_lo = x_qs[x_vec_base + qb];
            let xq_hi = x_qs[x_vec_base + qb + 1usize];
            let xd = x_scales[x_sc_base + b];

            let p0 = r0 * vec4s_stride + qb;
            let p1 = r1 * vec4s_stride + qb;

            let qg0_lo = gate_qs[p0];
            let qg0_hi = gate_qs[p0 + 1usize];
            let dg0 = f32::cast_from(gate_scales[r0 * spr_f16 + b]);
            let qu0_lo = up_qs[p0];
            let qu0_hi = up_qs[p0 + 1usize];
            let du0 = f32::cast_from(up_scales[r0 * spr_f16 + b]);

            let qg1_lo = gate_qs[p1];
            let qg1_hi = gate_qs[p1 + 1usize];
            let dg1 = f32::cast_from(gate_scales[r1 * spr_f16 + b]);
            let qu1_lo = up_qs[p1];
            let qu1_hi = up_qs[p1 + 1usize];
            let du1 = f32::cast_from(up_scales[r1 * spr_f16 + b]);

            let dot_g0 =
                q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
            let dot_u0 =
                q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
            let dot_g1 =
                q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
            let dot_u1 =
                q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

            sg0 = fma(dg0 * xd, f32::cast_from(dot_g0), sg0);
            su0 = fma(du0 * xd, f32::cast_from(dot_u0), su0);
            sg1 = fma(dg1 * xd, f32::cast_from(dot_g1), sg1);
            su1 = fma(du1 * xd, f32::cast_from(dot_u1), su1);

            b += stride;
        }

        let fg0 = plane_sum(sg0);
        let fu0 = plane_sum(su0);
        let fg1 = plane_sum(sg1);
        let fu1 = plane_sum(su1);
        if UNIT_POS_PLANE == 0u32 {
            sh_act[off] = moe_act_val(fg0, fu0, situ_beta, situ_linear_beta, act_kind);
            sh_act[off + 1usize] = moe_act_val(fg1, fu1, situ_beta, situ_linear_beta, act_kind);
        }
        off += n_planes * 2usize;
    }
    sync_cube();

    if plane_pos == 0usize {
        let idx = select(lane < 8usize, lane, 0usize);
        let base4 = idx * 4usize;
        let v0 = sh_act[base4];
        let v1 = sh_act[base4 + 1usize];
        let v2 = sh_act[base4 + 2usize];
        let v3 = sh_act[base4 + 3usize];
        let mut amax = f32::max(
            f32::max(f32::abs(v0), f32::abs(v1)),
            f32::max(f32::abs(v2), f32::abs(v3)),
        );
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

        if lane < 8usize {
            let out_blk = (t * k_u + slot) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if lane == 0usize {
                act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            act_qs[out_blk * 8usize + lane] = packed;
        }
    }
}

/// Fused MoE Down + weighted reduction + optional Shared Expert gated add for `d_ff == 512` (`16` blocks).
/// Grid: `(h.div_ceil(16), batch, 1)`, `CubeDim: (256, 1, 1)` -> 4 Wave64 waves/WG, 4 rows/wave, 16 lanes/row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_down_weighted_512_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    act_qs: &[Vector<u32, Const<4>>],
    act_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] has_shared: bool,
) {
    let h_u = h as usize;
    let k_u = k_used as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let row = (CUBE_POS_X as usize) * 16usize + wave * sub_rows_per_wave + sub_row;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut row_acc = 0.0f32;
    if row < h_u {
        let qb_local = b_idx * 2usize;
        for slot in 0..k_u {
            let w_ex = top_w[t * k_u + slot];
            if w_ex > 0.0f32 {
                let ex = top_idx[t * k_u + slot] as usize;
                let exp_row = ex * h_u + row;
                let p = exp_row * vec4s_stride + qb_local;
                let q_lo = down_qs[p];
                let q_hi = down_qs[p + 1usize];
                let d = f32::cast_from(down_scales[exp_row * spr_f16 + b_idx]);

                let act_blk = (t * k_u + slot) * 16usize + b_idx;
                let xq_lo = act_qs[act_blk * 2usize];
                let xq_hi = act_qs[act_blk * 2usize + 1usize];
                let xd = act_scales[act_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                row_acc = fma(w_ex * d * xd, f32::cast_from(dot), row_acc);
            }
        }
    }

    row_acc += plane_shuffle_xor(row_acc, 8u32);
    row_acc += plane_shuffle_xor(row_acc, 4u32);
    row_acc += plane_shuffle_xor(row_acc, 2u32);
    row_acc += plane_shuffle_xor(row_acc, 1u32);

    if row < h_u && b_idx == 0usize {
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            row_acc += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = row_acc;
    }
}

/// Generic-`d_ff` MoE Down + weighted reduction + optional Shared Expert gated add (`d_ff % 32 == 0`).
/// Grid: `(h.div_ceil(4), batch, 1)`, `CubeDim: (256, 1, 1)` -> 1 Wave64 per output row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_down_weighted_generic_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    act_qs: &[Vector<u32, Const<4>>],
    act_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] has_shared: bool,
) {
    let h_u = h as usize;
    let blk_per_row = (d_ff as usize) / 32usize;
    let k_u = k_used as usize;
    let t = CUBE_POS_Y as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut row_acc = 0.0f32;
    if row < h_u {
        for slot in 0..k_u {
            let w_ex = top_w[t * k_u + slot];
            if w_ex > 0.0f32 {
                let ex = top_idx[t * k_u + slot] as usize;
                let exp_row = ex * h_u + row;
                let act_blk_base = (t * k_u + slot) * blk_per_row;
                let mut b = lane;
                while b < blk_per_row {
                    let qb = b * 2usize;
                    let p = exp_row * vec4s_stride + qb;
                    let q_lo = down_qs[p];
                    let q_hi = down_qs[p + 1usize];
                    let d = f32::cast_from(down_scales[exp_row * spr_f16 + b]);
                    let act_blk = act_blk_base + b;
                    let xq_lo = act_qs[act_blk * 2usize];
                    let xq_hi = act_qs[act_blk * 2usize + 1usize];
                    let xd = act_scales[act_blk];
                    let dot = q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32),
                    );
                    row_acc = fma(w_ex * d * xd, f32::cast_from(dot), row_acc);
                    b += PLANE_DIM as usize;
                }
            }
        }
    }

    let reduced = plane_sum(row_acc);
    if row < h_u && lane == 0usize {
        let mut total = reduced;
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            total += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = total;
    }
}

/// Atomic-free scatter-reduce `[batch * k_used, h] -> [batch, h]` + optional shared expert gated add.
#[cube(launch_unchecked)]
pub(super) fn moe_scatter_reduce_shared_kernel(
    grouped_out: &[f32],
    slot_to_sorted: &[u32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let k_u = k_used as usize;
        let mut acc = 0.0f32;
        for s in 0..k_u {
            let sp = slot_to_sorted[t * k_u + s] as usize;
            acc += grouped_out[sp * h_u + d];
        }
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            acc += shared_out[t * h_u + d] * sg;
        }
        out[idx] = acc;
    }
}

/// F32 packed MoE fallback Stage 1: Gate + Up + SwiGLU for arbitrary `[d_ff, h]`.
/// Grid: `(d_ff, k_used, batch)`, `CubeDim::new_1d(64)` (1 Wave64 per output row).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_gate_up_swiglu_f32_kernel(
    gate_w: &[f32],
    up_w: &[f32],
    x: &[f32],
    top_idx: &[u32],
    act_f32: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    p0: f32,
    p1: f32,
    #[comptime] act_kind: u32,
) {
    let row = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;
    let lane = UNIT_POS_PLANE as usize;
    let ex = top_idx[t * k_u + slot] as usize;
    let w_off = (ex * d_ff_u + row) * h_u;
    let x_off = t * h_u;

    let mut sg = 0.0f32;
    let mut su = 0.0f32;
    let mut c = lane;
    while c < h_u {
        let xv = x[x_off + c];
        if comptime!(act_kind != 4u32) {
            sg = fma(gate_w[w_off + c], xv, sg);
        }
        su = fma(up_w[w_off + c], xv, su);
        c += PLANE_DIM as usize;
    }
    let mut fg = 0.0f32;
    if comptime!(act_kind != 4u32) {
        fg = plane_sum(sg);
    }
    let fu = plane_sum(su);
    if lane == 0usize {
        act_f32[(t * k_u + slot) * d_ff_u + row] = moe_act_val(fg, fu, p0, p1, act_kind);
    }
}

/// F32 packed MoE fallback Stage 2: Down + weighted reduce + optional shared expert.
/// Grid: `(h, batch, 1)`, `CubeDim::new_1d(64)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_down_weighted_f32_kernel(
    down_w: &[f32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let row = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let h_u = h as usize;
    let d_ff_u = d_ff as usize;
    let k_u = k_used as usize;
    let lane = UNIT_POS_PLANE as usize;

    let mut acc = 0.0f32;
    for slot in 0..k_u {
        let w_ex = top_w[t * k_u + slot];
        let mut partial = 0.0f32;
        if w_ex > 0.0f32 {
            let ex = top_idx[t * k_u + slot] as usize;
            let w_off = (ex * h_u + row) * d_ff_u;
            let a_off = (t * k_u + slot) * d_ff_u;
            let mut c = lane;
            while c < d_ff_u {
                partial = fma(down_w[w_off + c], act_f32[a_off + c], partial);
                c += PLANE_DIM as usize;
            }
        }
        acc += w_ex * plane_sum(partial);
    }

    if lane == 0usize {
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            acc += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = acc;
    }
}

/// Direct batched (`1 <= batch <= 16`) GPU Q8_0 x Q8_1 MoE forward + optional fused gated shared expert add.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_direct(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_qs: &GpuBuffer,
    act_scales: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_direct_act(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        act_qs,
        act_scales,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        0,
        0.0,
        0.0,
    );
}

/// Direct batched (`1 <= batch <= 16`) GPU Q8_0 x Q8_1 MoE forward with configurable activation (`0`=SwiGLU, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_direct_act(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_qs: &GpuBuffer,
    act_scales: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    assert!(
        d_ff.is_multiple_of(32) && h.is_multiple_of(32),
        "moe_forward_q8_0_direct requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let blocks_ff = (d_ff / 32) as u32;
    unsafe {
        moe_gate_up_swiglu_q8_0_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(blocks_ff, k_used as u32, batch as u32),
            CubeDim::new_1d(256),
            gate_qs.as_vec4_arg(),
            gate_scales.as_f16_arg(),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            top_idx.as_arg(),
            act_qs.as_arg(),
            act_scales.as_arg(),
            d_ff as u32,
            h as u32,
            gu_qs_row_stride_u32 as u32,
            gu_scales_per_row_u32 as u32,
            k_used as u32,
            situ_beta,
            situ_linear_beta,
            act_kind,
        );
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };

    if d_ff == 512 && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32) {
        let h_blocks = h.div_ceil(16) as u32;
        unsafe {
            moe_down_weighted_512_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_blocks, batch as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                act_qs.as_vec4_arg(),
                act_scales.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_out.as_arg(),
                sh_gate.as_arg(),
                out.as_arg(),
                h as u32,
                k_used as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
                has_shared,
            );
        }
        dev.record_launch();
    } else {
        let n_planes = (256u32 / dev.profile.plane_dim) as usize;
        let h_blocks = h.div_ceil(n_planes) as u32;
        unsafe {
            moe_down_weighted_generic_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_blocks, batch as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                act_qs.as_vec4_arg(),
                act_scales.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_out.as_arg(),
                sh_gate.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
                has_shared,
            );
        }
        dev.record_launch();
    }
}

/// F32 packed MoE forward (zero CPU sync, used for F32/BF16/F16 synthetic unit tests).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_f32_packed(
    dev: &UmaDevice,
    gate_w: &GpuBuffer,
    up_w: &GpuBuffer,
    down_w: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_f32: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_forward_f32_packed_act(
        dev, gate_w, up_w, down_w, x, top_idx, top_w, act_f32, shared_out, out, batch, h, d_ff,
        k_used, 0.0f32, 0.0f32, 0u32,
    );
}

/// F32 packed MoE forward with selectable Stage-1 activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_f32_packed_act(
    dev: &UmaDevice,
    gate_w: &GpuBuffer,
    up_w: &GpuBuffer,
    down_w: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_f32: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    let pdim = dev.profile.plane_dim;
    unsafe {
        moe_gate_up_swiglu_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_w.as_arg(),
            up_w.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_f32.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            p0,
            p1,
            act_kind,
        );
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };
    unsafe {
        moe_down_weighted_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_w.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_out.as_arg(),
            sh_gate.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Portable Q8_0SoA (f32 ALU) & Direct packed GGML MoE kernels
// ============================================================================

#[cube]
pub(super) fn moe_q8_0_soa_row_dot(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    blocks_per_row: usize,
    vec4s_stride: usize,
    scales_stride_u32: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let mut b = lane;
    while b < blocks_per_row {
        let p = exp_row * vec4s_stride + b * 2usize;
        let q_lo = qs[p];
        let q_hi = qs[p + 1usize];
        let sw = scales[exp_row * scales_stride_u32 + b / 2usize];
        let d = select((b % 2usize) != 0usize, unpack_f16_hi(sw), unpack_f16_lo(sw));
        let xb = x_base + b * 32usize;
        let mut blk_dot = 0.0f32;
        #[unroll]
        for w in 0..4usize {
            let w0 = q_lo.extract(w);
            let w1 = q_hi.extract(w);
            let k0 = xb + w * 4usize;
            let k1 = xb + 16usize + w * 4usize;
            blk_dot = fma(sign_extend_i8(w0), x[k0], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 8u32), x[k0 + 1usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 16u32), x[k0 + 2usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 24u32), x[k0 + 3usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1), x[k1], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 8u32), x[k1 + 1usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 16u32), x[k1 + 2usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 24u32), x[k1 + 3usize], blk_dot);
        }
        partial = fma(d, blk_dot, partial);
        b += stride;
    }
    partial
}

/// Portable (`f32` ALU) `Q8_0SoA` MoE Stage 1: Gate + Up + SwiGLU -> `out_act[batch * k_used * d_ff]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_q8_0_soa_f32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_qs: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x: &[f32],
    top_idx: &[u32],
    out_act: &mut [f32],
    out_up: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    clamp_limit: f32,
    beta: f32,
    linear_beta: f32,
    #[comptime] split_gate_up: bool,
    #[comptime] act_kind: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let blocks_per_row = h_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    if row < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let exp_row = exp_id * dff_u + row;
        let x_base = t * h_u;
        let mut g_val = 0.0f32;
        if comptime!(act_kind != 4u32) {
            let g_p = moe_q8_0_soa_row_dot(
                gate_qs,
                gate_sc,
                x,
                exp_row,
                x_base,
                blocks_per_row,
                vec4s_stride,
                sc_stride,
                lane,
                stride,
            );
            g_val = plane_sum(g_p);
        }
        let u_p = moe_q8_0_soa_row_dot(
            up_qs,
            up_sc,
            x,
            exp_row,
            x_base,
            blocks_per_row,
            vec4s_stride,
            sc_stride,
            lane,
            stride,
        );
        let u_val = plane_sum(u_p);
        if lane == 0usize {
            let slot_off = (t * ku + slot) * dff_u + row;
            if split_gate_up {
                out_act[slot_off] = g_val;
                out_up[slot_off] = u_val;
            } else if act_kind == 2u32 || act_kind == 4u32 {
                out_act[slot_off] = moe_act_val(g_val, u_val, beta, linear_beta, act_kind);
            } else if clamp_limit > 0.0f32 {
                let gc = f32::min(g_val, clamp_limit);
                let uc = f32::clamp(u_val, -clamp_limit, clamp_limit);
                let silu = gc / (1.0f32 + f32::exp(-gc));
                out_act[slot_off] = silu * uc;
            } else {
                let silu = g_val / (1.0f32 + f32::exp(-g_val));
                out_act[slot_off] = silu * u_val;
            }
        }
    }
}

/// Portable (`f32` ALU) `Q8_0SoA` MoE Stage 2: Down-proj weighted reduction -> `out[batch * h]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_q8_0_soa_f32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let blocks_per_row = dff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    if row < h_u {
        let mut acc = 0.0f32;
        for slot in 0..ku {
            let w_ex = top_w[t * ku + slot];
            if w_ex > 0.0f32 {
                let exp_id = top_idx[t * ku + slot] as usize;
                let exp_row = exp_id * h_u + row;
                let a_base = (t * ku + slot) * dff_u;
                let p = moe_q8_0_soa_row_dot(
                    down_qs,
                    down_sc,
                    act_f32,
                    exp_row,
                    a_base,
                    blocks_per_row,
                    vec4s_stride,
                    sc_stride,
                    lane,
                    stride,
                );
                acc = fma(w_ex, plane_sum(p), acc);
            }
        }
        if lane == 0usize {
            out[t * h_u + row] = acc;
        }
    }
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 (`Gate + Up + SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    moe_stage1_q8_0_soa_f32_clamped(
        dev,
        gate_qs,
        gate_sc,
        up_qs,
        up_sc,
        x,
        top_idx,
        act_out,
        batch,
        h,
        d_ff,
        k_used,
        qs_row_stride_u32,
        scales_per_row_u32,
        0.0f32,
    );
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 (`Gate + Up + clamped SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32_clamped(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_q8_0_soa_f32 requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            clamp_limit,
            0.0f32,
            0.0f32,
            false,
            0u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 with selectable `act_kind` (`4` = ungated ReluSqrTanhClamp).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32_act(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_q8_0_soa_f32_act requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            0.0f32,
            p0,
            p1,
            false,
            act_kind,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32_situ(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    beta: f32,
    linear_beta: f32,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_q8_0_soa_f32_situ requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            0.0f32,
            beta,
            linear_beta,
            false,
            2u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 writing separate pre-SwiGLU `gate_out` and `up_out`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_split_q8_0_soa_f32(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    gate_out: &GpuBuffer,
    up_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_split_q8_0_soa_f32 requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            gate_out.as_arg(),
            up_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            0.0f32,
            0.0f32,
            0.0f32,
            true,
            0u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 2 (`Down weighted -> out`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_q8_0_soa_f32(
    dev: &UmaDevice,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        d_ff.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage2_q8_0_soa_f32 requires d_ff % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage2_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_qs.as_vec4_arg(),
            down_sc.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}
